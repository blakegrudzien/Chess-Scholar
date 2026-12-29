"""Throwaway spike S3, step 4: the analysis of the scored tables.

Part a: overall rating estimates and their error.

For every validation player, every scored run (model size, time control) and
every grid (41, 21 and 9 points), the overall estimate is the grid rating
whose column of log-probabilities has the largest sum over all the player's
scored positions: the maximum-likelihood rating. Decided positions are
included here; step 4d reports the estimate without them.

An estimate on the grid's first or last point is capped: the best fit may lie
beyond the grid, so it is reported as "<600" or ">2600" rather than as a
number. Capped estimates still enter the error figures at the edge value,
which understates their error, so each summary row also counts them.

Reported per run and grid:
- mean absolute error against the real rating (the gate bar is 150 or less)
- signed mean error per band: positive means the estimate is too high. A
  pattern of positive errors in low bands and negative errors in high bands
  means estimates are squashed toward the middle, which the overall mean
  absolute error hides.

Writes data/processed/s3_analysis/overall.json (one row per player, run and
grid) and overall.png (estimate against real rating, 41-point grid).

Part b: per-category estimates and split-half reliability (41-point grid).

Categories are the three phases and, within the endgame, the endgame types.
Each player's 200 games are split into two random halves (fixed seed). For
each category where the player has at least 300 scored positions, two
numbers are computed in each half:
- raw: the category's estimate.
- gap: the category's estimate minus the same half's overall estimate. This
  is what the scorecard ranks, so it is the gate: categories pass when the
  gap estimates of the two halves correlate at 0.7 or more across players.
Raw estimates correlate highly even when a category adds nothing beyond the
player's overall strength, because players range from 800 to 2200; reporting
both shows how much of the raw figure is overall strength alone.

The bar applies to the half-length correlation (each half has 100 games). The
full-length figure (Spearman-Brown: 2r / (1 + r), the expected correlation
between two sets of 200 games) is printed for information only.

Writes categories.json (every player's full-sample category estimates, with
the number of positions behind each) and reliability.json.

Part c: 90% bootstrap intervals and the "Not enough data" rate (41-point grid).

Each of 1,000 resamples draws the player's games with replacement, whole
games at a time: positions within a game share the player's form, the
opening and the clock, so resampling single positions would treat them as
independent and make intervals too narrow. Each resample re-estimates every
category, and the gap is taken within the same resample. The interval is the
5th to 95th percentile of the resampled estimates.

A category shows "Not enough data" for a player when it has fewer than 300
positions or its interval is wider than plus or minus 150. The precision gate
(decided before results): most core categories (the three phases) have a
median interval no wider than plus or minus 150 at 200 games.

Writes intervals.json (one row per player, run and category).

    python scripts/spikes/s3_estimator/analyze.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch import BANDS, SEED  # noqa: E402
from positions import accepted_players, table_path  # noqa: E402
from score import GRID, out_path  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "data" / "processed" / "s3_analysis"
GATE_MAE = 150
GATE_RELIABILITY = 0.7
MIN_POSITIONS = 300
RESAMPLES = 1000
HALF_WIDTH_LIMIT = 150
PHASES = ("opening", "middlegame", "endgame")
ENDGAME_TYPES = ("pawn", "rook", "minor", "queen", "rook_and_minor", "other")

# Coarser grids are every second and every fifth point of the 41-point grid:
# 600 to 2600 in steps of 100 and of 250.
GRIDS = {41: slice(None), 21: slice(None, None, 2), 9: slice(None, None, 5)}
RUNS = [("blitz", "5m"), ("blitz", "23m"), ("rapid", "5m"), ("rapid", "23m")]


@dataclass
class Estimate:
    rating: int
    capped: str | None  # "below" or "above" when the best fit is a grid edge

    def label(self) -> str:
        if self.capped == "below":
            return f"<{self.rating}"
        if self.capped == "above":
            return f">{self.rating}"
        return str(self.rating)


def estimate(logp: np.ndarray, grid: np.ndarray) -> Estimate:
    """Maximum-likelihood rating from a [positions, grid] log-probability table."""
    totals = logp.sum(axis=0, dtype=np.float64)  # float64: thousands of small terms
    best = int(totals.argmax())
    capped = "below" if best == 0 else "above" if best == len(grid) - 1 else None
    return Estimate(int(grid[best]), capped)


@dataclass
class Row:
    player: str
    perf: str
    size: str
    grid_points: int
    band: int
    real_rating: float
    estimate: int
    capped: str | None
    positions: int

    @property
    def error(self) -> float:
        return self.estimate - self.real_rating


def overall_rows() -> list[Row]:
    rows = []
    for perf, size in RUNS:
        for player, record in accepted_players(perf).items():
            path = out_path(perf, size, "real", player)
            if not path.exists():
                continue
            logp = np.load(path)["logp"]
            for points, columns in GRIDS.items():
                found = estimate(logp[:, columns], GRID[columns])
                rows.append(
                    Row(
                        player=player,
                        perf=perf,
                        size=size,
                        grid_points=points,
                        band=record["band"],
                        real_rating=record["real_rating"],
                        estimate=found.rating,
                        capped=found.capped,
                        positions=len(logp),
                    )
                )
    return rows


def band_label(band: int) -> str:
    lo, hi = BANDS[band]
    return f"{lo}-{hi}"


def summarize(rows: list[Row]) -> None:
    for perf, size in RUNS:
        for points in GRIDS:
            group = [r for r in rows if (r.perf, r.size, r.grid_points) == (perf, size, points)]
            if not group:
                continue
            mae = float(np.mean([abs(r.error) for r in group]))
            capped = sum(r.capped is not None for r in group)
            verdict = "meets" if mae <= GATE_MAE else "misses"
            print(
                f"{perf} {size} {points:2}-point grid: {len(group)} players, "
                f"mean absolute error {mae:.0f} ({verdict} the {GATE_MAE} bar), {capped} capped"
            )
            for band in range(len(BANDS)):
                in_band = [r for r in group if r.band == band]
                if not in_band:
                    continue
                signed = np.mean([r.error for r in in_band])
                absolute = np.mean([abs(r.error) for r in in_band])
                print(
                    f"    {band_label(band):9}  n={len(in_band):2}  "
                    f"signed {signed:+5.0f}  absolute {absolute:4.0f}"
                )


def plot(rows: list[Row], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharex=True, sharey=True)
    for ax, (perf, size) in zip(axes.flat, RUNS, strict=True):
        group = [r for r in rows if (r.perf, r.size, r.grid_points) == (perf, size, 41)]
        ax.plot([600, 2600], [600, 2600], color="grey", linewidth=1, label="estimate = real")
        ax.scatter([r.real_rating for r in group], [r.estimate for r in group], s=10)
        ax.set_title(f"{perf}, Maia-3 {size.upper()} ({len(group)} players)")
        ax.set_xlabel("real rating (mean over the 200 games)")
        ax.set_ylabel("estimated rating (41-point grid)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def scored_positions(perf: str) -> dict[str, pd.DataFrame]:
    """Category columns of every scored position, per player (step 2 table)."""
    frame = pd.read_parquet(
        table_path(perf),
        columns=["player", "game_id", "ply", "phase", "endgame_type", "scored"],
    )
    frame = frame[frame["scored"]].drop(columns="scored")
    return {player: group for player, group in frame.groupby("player")}


def player_table(perf: str, size: str, player: str, positions: pd.DataFrame):
    """The player's log-probability table with each row's category columns.
    Rows are matched on (game, ply) rather than trusting both files' order."""
    saved = np.load(out_path(perf, size, "real", player))
    rows = pd.DataFrame({"game_id": saved["game_id"], "ply": saved["ply"]})
    rows["row"] = np.arange(len(rows))
    joined = rows.merge(positions, on=["game_id", "ply"], how="left", validate="one_to_one")
    if joined["phase"].isna().any():
        raise SystemExit(f"{player}: scored rows missing from the position table")
    return saved["logp"][joined["row"].to_numpy()], joined


def category_masks(joined: pd.DataFrame) -> dict[str, np.ndarray]:
    masks = {"overall": np.ones(len(joined), dtype=bool)}
    for phase in PHASES:
        masks[phase] = (joined["phase"] == phase).to_numpy()
    for kind in ENDGAME_TYPES:
        masks[f"endgame: {kind}"] = (joined["endgame_type"] == kind).to_numpy()
    return masks


def player_rng(key: str) -> np.random.Generator:
    """A generator seeded from a player-specific key, so every run of this
    script draws the same splits and resamples."""
    digest = hashlib.sha256(f"{SEED}:{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def half_a(game_ids: np.ndarray, player: str) -> np.ndarray:
    """True for rows whose game is in the player's first random half of games."""
    games = np.unique(game_ids)
    first = set(player_rng(player).permutation(games)[: len(games) // 2])
    return np.array([g in first for g in game_ids])


def full_length(r: float) -> float:
    """Spearman-Brown: the correlation expected with twice as many games."""
    return 2 * r / (1 + r) if r > 0 else float("nan")


def category_analysis() -> tuple[list[dict], list[dict]]:
    estimates, reliability = [], []
    grid = GRID
    for perf, size in RUNS:
        positions = scored_positions(perf)
        halves: dict[str, dict[str, list[float]]] = {}
        for player, record in accepted_players(perf).items():
            logp, joined = player_table(perf, size, player, positions[player])
            masks = category_masks(joined)
            in_a = half_a(joined["game_id"].to_numpy(), player)
            overall = estimate(logp, grid)
            overall_a = estimate(logp[in_a], grid).rating
            overall_b = estimate(logp[~in_a], grid).rating
            for category, mask in masks.items():
                found = estimate(logp[mask], grid) if mask.any() else None
                estimates.append(
                    {
                        "player": player,
                        "perf": perf,
                        "size": size,
                        "band": record["band"],
                        "real_rating": record["real_rating"],
                        "category": category,
                        "positions": int(mask.sum()),
                        "estimate": found.rating if found else None,
                        "capped": found.capped if found else None,
                        "gap": found.rating - overall.rating if found else None,
                    }
                )
                if category == "overall" or mask.sum() < MIN_POSITIONS:
                    continue
                if not (mask & in_a).any() or not (mask & ~in_a).any():
                    continue
                a = estimate(logp[mask & in_a], grid).rating
                b = estimate(logp[mask & ~in_a], grid).rating
                pairs = halves.setdefault(
                    category, {"raw_a": [], "raw_b": [], "gap_a": [], "gap_b": []}
                )
                pairs["raw_a"].append(a)
                pairs["raw_b"].append(b)
                pairs["gap_a"].append(a - overall_a)
                pairs["gap_b"].append(b - overall_b)
        for category, pairs in halves.items():
            n = len(pairs["raw_a"])
            if n < 3:
                continue
            raw = float(np.corrcoef(pairs["raw_a"], pairs["raw_b"])[0, 1])
            gap = float(np.corrcoef(pairs["gap_a"], pairs["gap_b"])[0, 1])
            reliability.append(
                {
                    "perf": perf,
                    "size": size,
                    "category": category,
                    "players": n,
                    "raw_r": round(raw, 3),
                    "gap_r": round(gap, 3),
                    "gap_r_full_length": round(full_length(gap), 3),
                    "gap_sd": round(float(np.std(pairs["gap_a"] + pairs["gap_b"])), 1),
                    "passes": gap >= GATE_RELIABILITY,
                }
            )
    return estimates, reliability


def print_reliability(reliability: list[dict], player_counts: dict[str, int]) -> None:
    print()
    print(
        f"Split-half reliability, 41-point grid, categories with {MIN_POSITIONS}+ positions "
        f"(gate: gap r >= {GATE_RELIABILITY})"
    )
    for perf, size in RUNS:
        group = [r for r in reliability if (r["perf"], r["size"]) == (perf, size)]
        if not group:
            continue
        print(f"  {perf} {size}  ({player_counts[perf]} players)")
        print(f"    {'category':24} players  raw r  gap r  full length  gap sd  verdict")
        for r in group:
            verdict = "passes" if r["passes"] else "fails"
            print(
                f"    {r['category']:24} {r['players']:7}  {r['raw_r']:5.2f}  {r['gap_r']:5.2f}"
                f"  {r['gap_r_full_length']:11.2f}  {r['gap_sd']:6.0f}  {verdict}"
            )


def per_game_sums(logp: np.ndarray, game_ids: np.ndarray, masks: dict[str, np.ndarray]):
    """[games, categories, grid] sums of log-probabilities. A bootstrap
    resample of games is then one weighted sum over games, not a pass over
    every position."""
    _, codes = np.unique(game_ids, return_inverse=True)
    sums = np.zeros((codes.max() + 1, len(masks), logp.shape[1]))
    for column, mask in enumerate(masks.values()):
        np.add.at(sums[:, column, :], codes[mask], logp[mask])
    return sums


def bootstrap(sums: np.ndarray, player: str) -> np.ndarray:
    """[resamples, categories] estimated ratings, resampling whole games."""
    games, categories, points = sums.shape
    rng = player_rng(f"{player}:bootstrap")
    weights = rng.multinomial(games, np.full(games, 1 / games), size=RESAMPLES)
    totals = (weights.astype(np.float64) @ sums.reshape(games, -1)).reshape(
        RESAMPLES, categories, points
    )
    return GRID[totals.argmax(axis=2)]


def interval(samples: np.ndarray) -> tuple[float, float, float]:
    lo, hi = np.percentile(samples, [5, 95])
    return float(lo), float(hi), float(hi - lo) / 2


def interval_analysis() -> list[dict]:
    rows = []
    for perf, size in RUNS:
        positions = scored_positions(perf)
        for player in accepted_players(perf):
            logp, joined = player_table(perf, size, player, positions[player])
            masks = category_masks(joined)
            resampled = bootstrap(per_game_sums(logp, joined["game_id"].to_numpy(), masks), player)
            overall = resampled[:, 0]  # "overall" is the first category
            for column, (category, mask) in enumerate(masks.items()):
                count = int(mask.sum())
                row = {"player": player, "perf": perf, "size": size, "category": category}
                row["positions"] = count
                if count == 0:
                    rows.append(row | {"not_enough_data": True})
                    continue
                lo, hi, half = interval(resampled[:, column])
                gap_lo, gap_hi, gap_half = interval(resampled[:, column] - overall)
                rows.append(
                    row
                    | {
                        "lo": lo,
                        "hi": hi,
                        "half_width": half,
                        "gap_lo": gap_lo,
                        "gap_hi": gap_hi,
                        "gap_half_width": gap_half,
                        "not_enough_data": count < MIN_POSITIONS or half > HALF_WIDTH_LIMIT,
                    }
                )
    return rows


def print_intervals(rows: list[dict]) -> None:
    print()
    print(
        f"90% bootstrap intervals, 41-point grid, {RESAMPLES} resamples of games "
        f"(Not enough data: under {MIN_POSITIONS} positions or wider than "
        f"+-{HALF_WIDTH_LIMIT})"
    )
    for perf, size in RUNS:
        group = [r for r in rows if (r["perf"], r["size"]) == (perf, size)]
        if not group:
            continue
        print(f"  {perf} {size}")
        print(
            f"    {'category':24} median +-  gap median +-  within +-{HALF_WIDTH_LIMIT}"
            f"  Not enough data"
        )
        core_passing = 0
        for category in ("overall", *PHASES, *(f"endgame: {k}" for k in ENDGAME_TYPES)):
            in_cat = [r for r in group if r["category"] == category]
            measured = [r for r in in_cat if "half_width" in r]
            if not measured:
                continue
            half = float(np.median([r["half_width"] for r in measured]))
            gap_half = float(np.median([r["gap_half_width"] for r in measured]))
            within = np.mean([r["half_width"] <= HALF_WIDTH_LIMIT for r in measured])
            missing = np.mean([r["not_enough_data"] for r in in_cat])
            if category in PHASES and half <= HALF_WIDTH_LIMIT:
                core_passing += 1
            print(
                f"    {category:24} {half:9.0f}  {gap_half:13.0f}  {within:13.0%}  {missing:15.0%}"
            )
        verdict = "passes" if core_passing >= 2 else "fails"
        print(
            f"    precision gate: {core_passing} of 3 phases within +-{HALF_WIDTH_LIMIT}, {verdict}"
        )


def main() -> None:
    rows = overall_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    records = [asdict(r) | {"error": round(r.error, 1)} for r in rows]
    (OUT / "overall.json").write_text(json.dumps(records, indent=1))
    summarize(rows)
    plot(rows, OUT / "overall.png")
    print(f"wrote {OUT / 'overall.json'} and {OUT / 'overall.png'}")

    estimates, reliability = category_analysis()
    (OUT / "categories.json").write_text(json.dumps(estimates, indent=1))
    (OUT / "reliability.json").write_text(json.dumps(reliability, indent=1))
    print_reliability(reliability, {perf: len(accepted_players(perf)) for perf, _ in RUNS})
    print(f"wrote {OUT / 'categories.json'} and {OUT / 'reliability.json'}")

    intervals = interval_analysis()
    (OUT / "intervals.json").write_text(json.dumps(intervals, indent=1))
    print_intervals(intervals)
    print(f"wrote {OUT / 'intervals.json'}")


if __name__ == "__main__":
    main()
