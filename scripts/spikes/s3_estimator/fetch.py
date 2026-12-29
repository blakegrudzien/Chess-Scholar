"""Throwaway spike S3, step 1: choose validation players and download their games.

Who counts as a validation player (decided before any results):
- Rated standard games in the window Sep 1 to Nov 30, 2026 (UTC), after
  Maia-3's training data (Lichess blitz, Jan 2023 to Jul 2025), so no
  validation game can have been seen in training.
- At least 200 such games in the time control being tested.
- Stable rating: the player's rating in their first and last game of the
  window differ by 200 or less, so one "real rating" describes the whole span.
- Not a bot, not closed, not marked for a terms-of-service violation.
- Real rating: the player's average rating over the 200 games used. Players
  are spread evenly across seven 200-point bands from 800 to 2200.

Finding players. The Lichess API cannot list players by rating, so candidates
come from the results of recent arena tournaments (including rating-capped
ones, which reach the low bands), shuffled so a tournament's top finishers,
who are likely playing above their rating, are not preferred. If a band runs
short, opponents of already accepted players are added (snowball sampling).

Cost control. Each candidate is screened cheaply first (a bulk profile lookup,
then two one-game requests for the first and last game in the window) before
the full download. The full download keeps at most the newest MAX_FETCH games
of the window, and 200 of those are chosen at random with a fixed seed.

Resumable: every decision is saved to data/processed/s3_players.json after
each candidate, and accepted players' games to data/raw/s3_games/<perf>/
(both git-ignored), so a rerun continues where it stopped.

Two samples share this file. The S3 validation run used 43 blitz and 5 rapid
players per band; those records have no "batch" field. The blitz target was
then raised to 170 per band to measure the typical category gaps at each
rating (rating norms) more precisely; players accepted after that carry
batch "norms-1". Players first turned away only because their band was full
("surplus") are promoted when the target leaves room, since their games are
already saved.

    python scripts/spikes/s3_estimator/fetch.py
"""

from __future__ import annotations

import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[3]
RAW_DIR = REPO / "data" / "raw" / "s3_games"
STATE = REPO / "data" / "processed" / "s3_players.json"
USER_AGENT = "chess-scholar-spike/0.1 (github.com/blakegrudzien/Chess-Scholar)"
API = "https://lichess.org/api"

WINDOW_START = datetime(2026, 9, 1, tzinfo=UTC)
WINDOW_END = datetime(2026, 12, 1, tzinfo=UTC)
GAMES_PER_PLAYER = 200
MAX_FETCH = 400
STABLE_RANGE = 200
BANDS = [(lo, lo + 200) for lo in range(800, 2200, 200)]  # 800-1000 ... 2000-2200
TARGETS = {"blitz": 170, "rapid": 5}  # players per band (S3 validation: blitz 43)
BATCH = "norms-1"  # tag for players accepted after the targets were raised
SNOWBALL_ROUNDS = 10  # stops earlier once bands are full or no new opponents appear
SEED = 2026


def ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def band_of(rating: float) -> int | None:
    for index, (lo, hi) in enumerate(BANDS):
        if lo <= rating < hi or (index == len(BANDS) - 1 and rating == hi):
            return index
    return None


class Lichess:
    """One request at a time, with a pause on rate limiting, as the API asks.
    Network failures (timeouts, dropped connections) are retried with a growing
    wait; a long unattended run should not stop on one slow response."""

    def __init__(self) -> None:
        self.client = httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=180)

    def request(self, method: str, url: str, **kwargs) -> httpx.Response:
        for attempt in range(5):
            try:
                response = self.client.request(method, url, **kwargs)
            except httpx.TransportError as error:
                wait = 30 * (attempt + 1)
                print(f"  network error ({type(error).__name__}), retrying in {wait} s", flush=True)
                time.sleep(wait)
                continue
            if response.status_code == 429:
                print("  rate limited, waiting 70 s", flush=True)
                time.sleep(70)
                continue
            response.raise_for_status()
            return response
        raise SystemExit(f"request still failing after 5 tries: {url}")

    def ndjson(self, url: str, params: dict | None = None) -> list[dict]:
        headers = {"Accept": "application/x-ndjson"}
        text = self.request("GET", url, params=params, headers=headers).text
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def games(self, username: str, perf: str, max_games: int, oldest_first: bool = False):
        params = {
            "since": ms(WINDOW_START),
            "until": ms(WINDOW_END),
            "perfType": perf,
            "rated": "true",
            "max": max_games,
            "moves": "true",
            "clocks": "true",
            "opening": "true",
        }
        if oldest_first:
            params["sort"] = "dateAsc"
        return self.ndjson(f"{API}/games/user/{username}", params)

    def profiles(self, usernames: list[str]) -> list[dict]:
        found = []
        for i in range(0, len(usernames), 300):
            body = ",".join(usernames[i : i + 300])
            found += self.request("POST", f"{API}/users", content=body).json()
        return found


def player_rating(game: dict, user_id: str) -> int | None:
    for side in ("white", "black"):
        player = game["players"][side]
        if player.get("user", {}).get("id") == user_id:
            return player.get("rating")
    return None


def usable(game: dict) -> bool:
    return bool(
        game.get("variant") == "standard"
        and not game.get("initialFen")
        and game.get("rated")
        and bool(game.get("clocks"))
        and game.get("status") not in ("aborted", "noStart", "unknownFinish")
    )


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"blitz": {}, "rapid": {}, "candidates": {}}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(STATE)  # atomic, so an interrupted run never leaves half a file


def arena_candidates(api: Lichess) -> dict[str, list[str]]:
    """Usernames from recent finished arenas, per time control."""
    listing = api.request("GET", f"{API}/tournament").json()
    pool: dict[str, set[str]] = {"blitz": set(), "rapid": set()}
    for arena in listing.get("finished", []):
        perf = arena.get("perf", {}).get("key")
        if perf not in pool or arena.get("variant", {}).get("key", "standard") != "standard":
            continue
        for row in api.ndjson(f"{API}/tournament/{arena['id']}/results", {"nb": 1000}):
            pool[perf].add(row["username"])
    return {perf: sorted(names) for perf, names in pool.items()}


def screen_profiles(api: Lichess, usernames: list[str], perf: str) -> dict[str, int]:
    """Cheap filter: active, not flagged, not a bot, enough games ever. Returns current rating."""
    keep = {}
    for profile in api.profiles(usernames):
        stats = profile.get("perfs", {}).get(perf, {})
        if (
            profile.get("tosViolation")
            or profile.get("disabled")
            or profile.get("closed")
            or profile.get("title") == "BOT"
            or stats.get("prov")
            or stats.get("games", 0) < GAMES_PER_PLAYER
            or profile.get("seenAt", 0) < ms(WINDOW_START)
        ):
            continue
        keep[profile["id"]] = stats["rating"]
    return keep


def consider(api: Lichess, user_id: str, perf: str) -> dict:
    """Full check of one candidate. Returns the decision to record."""
    first = api.games(user_id, perf, 1, oldest_first=True)
    last = api.games(user_id, perf, 1)
    if not first or not last:
        return {"status": "rejected", "reason": "no games in window"}
    start, end = player_rating(first[0], user_id), player_rating(last[0], user_id)
    if start is None or end is None or abs(end - start) > STABLE_RANGE:
        return {"status": "rejected", "reason": f"unstable rating {start} -> {end}"}

    fetched = api.games(user_id, perf, MAX_FETCH)
    games = [g for g in fetched if usable(g) and player_rating(g, user_id) is not None]
    if len(games) < GAMES_PER_PLAYER:
        return {"status": "rejected", "reason": f"only {len(games)} usable games"}
    rng = random.Random(f"{SEED}:{perf}:{user_id}")  # noqa: S311 -- reproducible sample, not a secret
    chosen = rng.sample(games, GAMES_PER_PLAYER)
    ratings = [r for g in chosen if (r := player_rating(g, user_id)) is not None]
    real = sum(ratings) / len(ratings)
    band = band_of(real)
    if band is None:
        return {"status": "rejected", "reason": f"real rating {real:.0f} outside 800-2200"}

    out = RAW_DIR / perf / f"{user_id}.ndjson"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(g) + "\n" for g in games))
    return {
        "status": "accepted",
        "band": band,
        "real_rating": round(real, 1),
        "first_rating": start,
        "last_rating": end,
        "usable_games_fetched": len(games),
        "game_ids": [g["id"] for g in chosen],
    }


def opponents_in_band(perf: str, state: dict, band: int) -> list[str]:
    """Snowball: opponents of accepted players whose rating fell in this band."""
    names = set()
    for user_id, record in state[perf].items():
        if record["status"] != "accepted":
            continue
        for line in (RAW_DIR / perf / f"{user_id}.ndjson").read_text().splitlines():
            game = json.loads(line)
            for side in ("white", "black"):
                player = game["players"][side]
                opponent = player.get("user", {}).get("id")
                if opponent and opponent != user_id and band_of(player.get("rating", 0)) == band:
                    names.add(opponent)
    return sorted(names)


def counts(state: dict, perf: str) -> list[int]:
    filled = [0] * len(BANDS)
    for record in state[perf].values():
        if record["status"] == "accepted":
            filled[record["band"]] += 1
    return filled


def promote_surplus(state: dict, perf: str) -> None:
    """Accept earlier surplus players into bands that now have room."""
    promoted = 0
    for record in state[perf].values():
        if record["status"] == "surplus" and counts(state, perf)[record["band"]] < TARGETS[perf]:
            record["status"] = "accepted"
            record["batch"] = BATCH
            promoted += 1
    save_state(state)
    print(f"{perf}: promoted {promoted} surplus players  bands {counts(state, perf)}", flush=True)


def fill(api: Lichess, state: dict, perf: str, pool: list[str]) -> None:
    target = TARGETS[perf]
    if all(n >= target for n in counts(state, perf)):
        return
    rng = random.Random(f"{SEED}:{perf}:order")  # noqa: S311 -- reproducible order
    pending = [u for u in pool if u.lower() not in state[perf]]
    rng.shuffle(pending)
    screened = screen_profiles(api, [u.lower() for u in pending], perf)
    for user_id, current in screened.items():
        band = band_of(current)
        filled = counts(state, perf)
        if all(n >= target for n in filled):
            return
        # Real rating decides the final band; current rating only skips full bands.
        if band is None or filled[band] >= target:
            continue
        decision = consider(api, user_id, perf)
        if decision["status"] == "accepted" and counts(state, perf)[decision["band"]] >= target:
            decision["status"] = "surplus"  # real rating landed in a band already full
        decision["batch"] = BATCH
        state[perf][user_id] = decision
        save_state(state)
        print(
            f"  {perf} {user_id}: {decision['status']} "
            f"{decision.get('reason', decision.get('real_rating'))}  bands {counts(state, perf)}",
            flush=True,
        )


def main() -> None:
    api = Lichess()
    state = load_state()
    if not state["candidates"]:
        state["candidates"] = arena_candidates(api)
        save_state(state)
    for perf in ("blitz", "rapid"):
        promote_surplus(state, perf)
        print(f"{perf}: {len(state['candidates'][perf])} arena candidates", flush=True)
        fill(api, state, perf, state["candidates"][perf])
        for _ in range(SNOWBALL_ROUNDS):  # snowball rounds for bands still short
            short = [b for b, n in enumerate(counts(state, perf)) if n < TARGETS[perf]]
            if not short:
                break
            extra = sorted({u for b in short for u in opponents_in_band(perf, state, b)})
            new = [u for u in extra if u not in state[perf]]
            print(f"{perf}: snowball, {len(new)} new opponents for bands {short}", flush=True)
            if not new:
                break
            fill(api, state, perf, new)
        print(f"{perf}: final band counts {counts(state, perf)}", flush=True)


if __name__ == "__main__":
    main()
