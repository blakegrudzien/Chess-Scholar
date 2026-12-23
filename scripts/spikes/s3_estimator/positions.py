"""Throwaway spike S3, step 2: every position where a validation player was to
move, tagged with its category and with the exclusion flags.

Categories:
- Phase: Lichess's Divider for the start of the middlegame and this project's
  28-point non-pawn material rule for the endgame (scripts/spikes/game_phase.py,
  the same rules as the structure survey). In a game with no middlegame (the
  endgame starts first, or no position qualifies), positions before the
  endgame count as opening.
- Endgame type, for endgame positions: which non-pawn pieces are left on the
  board (pawn, rook, minor, queen, rook and minor, other).

Exclusions (decided before any results):
- forced: only one legal move. Every rating plays it, so it carries no
  information about rating.
- theory: the move is part of the game's named opening line (Lichess's opening
  tag and its ply count, from the public lichess-org/chess-openings list).
  Book moves measure memory, not calculation.
- low_clock: under 30 seconds on the player's clock before the move. Maia-3's
  training data dropped these moves, so it has no model of them.
- Positions where one side leads by 5 or more points of material are not
  excluded: they are kept and flagged (decided), so the analysis can report
  every estimate with and without them. Material is a cheap stand-in for an
  engine evaluation and misses positions decided by tactics.

Positions with any of the first three flags are never scored by Maia. The
table is written to data/processed/s3_positions_<perf>.parquet (git-ignored);
step 3 replays the saved games to rebuild each scored position's history.

    python scripts/spikes/s3_estimator/positions.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch import RAW_DIR, STATE  # noqa: E402
from game_phase import is_endgame, is_middlegame_start, phase_span  # noqa: E402

REPO = HERE.parents[2]
HISTORY = 8  # boards per Maia-3 input, current board last
LOW_CLOCK_CENTISECONDS = 3000
DECIDED_MATERIAL = 5

_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


@dataclass
class Tagged:
    player: str
    game_id: str
    ply: int
    played_uci: str
    self_elo: int
    opponent_elo: int
    phase: str  # opening, middlegame, endgame
    endgame_type: str | None
    legal_moves: int
    material_lead: int  # the player's material minus the opponent's, in pawns
    forced: bool
    theory: bool
    low_clock: bool
    decided: bool

    @property
    def scored(self) -> bool:
        return not (self.forced or self.theory or self.low_clock)


def material_lead(board: chess.Board, color: chess.Color) -> int:
    def side(c: chess.Color) -> int:
        return sum(v * len(board.pieces(p, c)) for p, v in _VALUES.items())

    return side(color) - side(not color)


def endgame_type(board: chess.Board) -> str:
    rooks = bool(board.rooks)
    minors = bool(board.knights | board.bishops)
    queens = bool(board.queens)
    if not (rooks or minors or queens):
        return "pawn"
    if queens:
        return "queen" if not (rooks or minors) else "other"
    if rooks and minors:
        return "rook_and_minor"
    return "rook" if rooks else "minor"


def player_color(game: dict, user_id: str) -> chess.Color:
    white = game["players"]["white"].get("user", {}).get("id")
    return chess.WHITE if white == user_id else chess.BLACK


def walk(game: dict, user_id: str) -> Iterator[tuple[Tagged, list[str]]]:
    """Every position where the player was to move, tagged, with up to HISTORY
    FENs of history (current board last)."""
    color = player_color(game, user_id)
    mine = game["players"]["white" if color == chess.WHITE else "black"]
    theirs = game["players"]["black" if color == chess.WHITE else "white"]
    initial_cs = game["clock"]["initial"] * 100
    clocks = game["clocks"]  # each mover's remaining time after each ply, centiseconds
    theory_plies = game.get("opening", {}).get("ply", 0)

    board = chess.Board()
    boards, moves = [], []
    for san in game["moves"].split():
        boards.append(board.copy(stack=False))
        move = board.parse_san(san)
        moves.append(move)
        board.push(move)

    span = phase_span([is_middlegame_start(b) for b in boards], [is_endgame(b) for b in boards])
    end_flags = [is_endgame(b) for b in boards]
    if span is None:
        middle = end = next((i for i, flag in enumerate(end_flags) if flag), len(boards))
    else:
        middle, end = span

    history: deque[str] = deque(maxlen=HISTORY)
    for ply, (before, move) in enumerate(zip(boards, moves, strict=True)):
        history.append(before.fen())
        if before.turn != color:
            continue
        clock_before = clocks[ply - 2] if ply >= 2 and ply - 2 < len(clocks) else initial_cs
        phase = "opening" if ply < middle else "middlegame" if ply < end else "endgame"
        lead = material_lead(before, color)
        legal = before.legal_moves.count()
        yield (
            Tagged(
                player=user_id,
                game_id=game["id"],
                ply=ply,
                played_uci=move.uci(),
                self_elo=mine["rating"],
                opponent_elo=theirs["rating"],
                phase=phase,
                endgame_type=endgame_type(before) if phase == "endgame" else None,
                legal_moves=legal,
                material_lead=lead,
                forced=legal == 1,
                theory=ply < theory_plies,
                low_clock=clock_before < LOW_CLOCK_CENTISECONDS,
                decided=abs(lead) >= DECIDED_MATERIAL,
            ),
            list(history),
        )


def chosen_games(perf: str, user_id: str, game_ids: list[str]) -> list[dict]:
    wanted = set(game_ids)
    lines = (RAW_DIR / perf / f"{user_id}.ndjson").read_text().splitlines()
    return [g for g in map(json.loads, lines) if g["id"] in wanted]


def accepted_players(perf: str) -> dict[str, dict]:
    state = json.loads(STATE.read_text())
    return {u: r for u, r in state[perf].items() if r["status"] == "accepted"}


def table_path(perf: str) -> Path:
    return REPO / "data" / "processed" / f"s3_positions_{perf}.parquet"


def build(perf: str) -> pa.Table:
    rows = []
    for user_id, record in accepted_players(perf).items():
        for game in chosen_games(perf, user_id, record["game_ids"]):
            for tagged, _ in walk(game, user_id):
                row = asdict(tagged)
                row.update(
                    scored=tagged.scored,
                    real_rating=record["real_rating"],
                    band=record["band"],
                )
                rows.append(row)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, table_path(perf))
    return table


def summarize(perf: str, table: pa.Table) -> None:
    rows = table.to_pylist()
    players = {r["player"] for r in rows}
    n = len(rows)
    print(f"{perf}: {len(players)} players, {n} positions with the player to move")
    for flag in ("forced", "theory", "low_clock", "decided", "scored"):
        share = sum(r[flag] for r in rows) / n
        print(f"  {flag:10} {share:6.1%}")
    scored = [r for r in rows if r["scored"]]
    for phase in ("opening", "middlegame", "endgame"):
        counts = Counter(r["player"] for r in scored if r["phase"] == phase)
        per_player = sorted(counts.get(p, 0) for p in players)
        median = per_player[len(per_player) // 2]
        under_300 = sum(c < 300 for c in per_player) / len(per_player)
        print(f"  scored {phase:10} median per player {median:5}, under 300: {under_300:.0%}")
    totals = sorted(Counter(r["player"] for r in scored).values())
    print(f"  scored per player: median {totals[len(totals) // 2]}, total {len(scored)}")


if __name__ == "__main__":
    for perf_name in ("blitz", "rapid"):
        if accepted_players(perf_name):
            summarize(perf_name, build(perf_name))
