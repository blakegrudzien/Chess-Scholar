"""Throwaway spike for the structure survey: in middlegame positions only,
which reviewed pawn structures do club and master games reach, how does
White score in each, and which pawn moves are played from inside them (with
the result for the side that played the move)?

Club games come from a Lichess monthly export piped through stdin and are
never stored; master games come from the moves table. Output is a markdown
report plus a JSON dump. Nothing is written to the database.

Run from the repo root, for example:
    curl -s https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst \\
      | zstd -dc \\
      | .venv/bin/python -m scripts.spikes.structure_survey --club-pgn - \\
          --report structure-survey-report.md --json data/processed/structure_survey.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import chess

from scripts.spikes.game_phase import (
    ENDGAME_MATERIAL,
    is_endgame,
    is_middlegame_start,
    phase_span,
)
from scripts.spikes.pawn_keys import MIN_STRUCTURE_PLIES, owner_result
from scripts.spikes.structure_discovery import _read_club, _read_masters
from scripts.spikes.structure_masks import ALL_MASKS, Mask
from src.ingestion.db_loader import get_connection_pool

STDIN_FD = 0


@contextmanager
def open_club_input(path: str):
    """The club PGN stream. For "-" this opens file descriptor 0 itself so
    that closing it really closes the pipe and lets curl and zstd exit;
    closing a wrapper around sys.stdin would leave the descriptor open."""
    if path == "-":
        stream = open(STDIN_FD, encoding="utf-8", errors="replace", closefd=True)
    else:
        stream = open(path, encoding="utf-8", errors="replace")
    with stream:
        yield stream


def replay(sans: list[str]) -> list[tuple[int, int, bool, bool]]:
    """White pawns, Black pawns, middlegame flag and endgame flag for the
    position after each ply. The middlegame test stops once it first passes,
    since only its first position matters. Raises ValueError on an illegal
    move."""
    board = chess.Board()
    positions = []
    middle_seen = False
    for san in sans:
        board.push_san(san)
        if not middle_seen:
            middle_seen = is_middlegame_start(board)
        positions.append(
            (
                board.pieces_mask(chess.PAWN, chess.WHITE),
                board.pieces_mask(chess.PAWN, chess.BLACK),
                middle_seen,
                is_endgame(board),
            )
        )
    return positions


def mask_runs(positions, m: Mask, middle: int, end: int) -> list[tuple[int, int]]:
    """Stretches of at least MIN_STRUCTURE_PLIES consecutive middlegame
    positions (indexes middle to end - 1) matching the mask."""
    runs = []
    start = None
    for i in range(middle, end):
        white, black = positions[i][0], positions[i][1]
        if m.matches(white, black):
            if start is None:
                start = i
        elif start is not None:
            if i - start >= MIN_STRUCTURE_PLIES:
                runs.append((start, i))
            start = None
    if start is not None and end - start >= MIN_STRUCTURE_PLIES:
        runs.append((start, end))
    return runs


@dataclass
class StructureStats:
    games: int = 0
    runs: int = 0
    plies: int = 0
    results: Counter = field(default_factory=Counter)  # White's point of view, once per game
    move_games: Counter = field(default_factory=Counter)  # games in which each pawn move was played
    move_results: defaultdict = field(default_factory=lambda: defaultdict(Counter))  # mover's view


@dataclass
class SurveyTally:
    games: int = 0
    skipped: int = 0
    no_middlegame: int = 0
    middle_starts: Counter = field(default_factory=Counter)  # ply index where the middlegame begins
    end_starts: Counter = field(default_factory=Counter)  # ply index where the endgame begins
    stats: dict[str, StructureStats] = field(default_factory=dict)
    # Games in which both structures of a pair had a qualifying run, keyed
    # "A | B" with the two names in sorted order.
    co_matches: Counter = field(default_factory=Counter)

    def add_game(self, sans: list[str], result: str) -> bool:
        try:
            positions = replay(sans)
        except Exception:
            self.skipped += 1
            return False
        self.games += 1
        span = phase_span([p[2] for p in positions], [p[3] for p in positions])
        if span is None:
            self.no_middlegame += 1
            return True
        middle, end = span
        self.middle_starts[middle] += 1
        if end < len(positions):
            self.end_starts[end] += 1
        white_outcome = owner_result(result, "white")
        matched: list[str] = []
        for m in ALL_MASKS:
            runs = mask_runs(positions, m, middle, end)
            if not runs:
                continue
            matched.append(m.name)
            stats = self.stats.setdefault(m.name, StructureStats())
            stats.games += 1
            stats.runs += len(runs)
            stats.plies += sum(stop - begin for begin, stop in runs)
            if white_outcome is not None:
                stats.results[white_outcome] += 1
            seen: set[str] = set()
            for begin, stop in runs:
                for i in range(begin, stop):
                    j = i + 1  # the move played from position i
                    if j >= len(sans) or sans[j][0] not in "abcdefgh":
                        continue  # not a pawn move
                    mover = "W" if j % 2 == 0 else "B"
                    label = f"{mover} {sans[j].rstrip('+#')}"
                    if label in seen:
                        continue
                    seen.add(label)
                    stats.move_games[label] += 1
                    outcome = owner_result(result, "white" if mover == "W" else "black")
                    if outcome is not None:
                        stats.move_results[label][outcome] += 1
        for first, second in combinations(sorted(matched), 2):
            self.co_matches[f"{first} | {second}"] += 1
        return True

    def to_json(self) -> dict:
        return {
            "games": self.games,
            "skipped": self.skipped,
            "no_middlegame": self.no_middlegame,
            "middle_starts": dict(self.middle_starts),
            "end_starts": dict(self.end_starts),
            "stats": {
                name: {
                    "games": s.games,
                    "runs": s.runs,
                    "plies": s.plies,
                    "results": dict(s.results),
                    "move_games": dict(s.move_games),
                    "move_results": {k: dict(v) for k, v in s.move_results.items()},
                }
                for name, s in self.stats.items()
            },
            "co_matches": dict(self.co_matches),
        }


def _pct(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "-"


def _wdl(results: Counter) -> str:
    known = sum(results.values())
    if not known:
        return "-"
    return " / ".join(f"{results[o] / known:.0%}" for o in ("win", "draw", "loss"))


def _score(results: Counter) -> str:
    known = sum(results.values())
    if not known:
        return "-"
    return f"{(results['win'] + 0.5 * results['draw']) / known:.0%} ({known})"


def _avg_plies(stats: StructureStats) -> str:
    return f"{stats.plies / stats.games:.1f}" if stats.games else "-"


def _games(count: int) -> str:
    return f"{count} game" if count == 1 else f"{count} games"


def _baseline(label: str, stats: StructureStats) -> str:
    """One sentence on how White and Black score in a structure, so a move's
    score can be read against its own side's baseline. Scores are
    (wins + half the draws) / games with a known result, from White's point
    of view; Black's is the rest of 100%."""
    if not stats.games:
        return f"{label}: 0 games."
    known = sum(stats.results.values())
    if not known:
        return f"{label}: {_games(stats.games)}, no known results."
    white = round(100 * (stats.results["win"] + 0.5 * stats.results["draw"]) / known)
    return f"{label}: {_games(stats.games)}, White scores {white}%, Black {100 - white}%."


def _median_ply(starts: Counter) -> str:
    values = [index + 1 for index, count in starts.items() for _ in range(count)]
    return str(int(statistics.median(values))) if values else "-"


def _top_counts(counts: Counter, n: int) -> list[tuple[str, int]]:
    """The n highest counts, with ties broken by key so the cut at the
    boundary does not depend on insertion order."""
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def _top_labels(counts: Counter, n: int) -> list[str]:
    return [label for label, _ in _top_counts(counts, n)]


def _overlap_lines(co_matches: Counter, n: int = 10) -> list[str]:
    if not co_matches:
        return ["- none"]
    return [f"- {pair}: {_games(count)}" for pair, count in _top_counts(co_matches, n)]


def _move_rows(club: StructureStats, masters: StructureStats, top_moves: int) -> list[str]:
    """Pawn moves to list for one structure: the union of each sample's own
    top moves, so a move masters play often is not pushed out by the larger
    club sample. Ordered by the larger of the two shares, then by label."""
    labels = set(_top_labels(club.move_games, top_moves))
    labels |= set(_top_labels(masters.move_games, top_moves))

    def share(label: str) -> float:
        club_share = club.move_games[label] / club.games if club.games else 0.0
        masters_share = masters.move_games[label] / masters.games if masters.games else 0.0
        return max(club_share, masters_share)

    return sorted(labels, key=lambda label: (-share(label), label))


def render_survey(
    club: SurveyTally,
    masters: SurveyTally,
    notes: list[str],
    masters_complete: bool = True,
    top_moves: int = 15,
) -> str:
    lines = ["# Pawn structure survey (middlegame only)", ""]
    if not masters_complete:
        lines += ["Warning: the master tally is incomplete, so master columns are not final.", ""]
    lines += [f"- {note}" for note in notes]
    lines += [
        "- Middlegame starts by Lichess's rule (10 or fewer queens, rooks, bishops and "
        "knights, a back rank with fewer than 4 pieces, or mixed pieces); the endgame "
        f"starts when non-pawn material of both sides is {ENDGAME_MATERIAL} points or less.",
        f"- A structure counts in a game when its mask matches for at least "
        f"{MIN_STRUCTURE_PLIES} consecutive middlegame plies. A position can count "
        "for several structures.",
        "- Structure W/D/L is from White's point of view. Move scores are for the "
        "side that played the move: (wins + half the draws) / games, with the "
        "number of games in brackets.",
        "- A move is counted once per game, when played from a position inside the "
        "structure, including the move that ends it (a break).",
        "- A move is played inside a structure when it is played from a middlegame "
        f"position that belongs to a stretch of at least {MIN_STRUCTURE_PLIES} plies "
        "matching the structure's mask.",
        "- Read each move's score against its side's baseline score in that structure, "
        "shown under each heading.",
        "- Structure-table percentages are shares of all analyzed games in that sample; "
        "move-table shares are shares of the games in that sample that had the structure.",
        "- Move rows are each sample's most played pawn moves, ordered by the larger of "
        "the two shares.",
        "",
        "## Game phases",
        "",
        "| | Club | Masters |",
        "|---|---|---|",
        f"| Games analyzed | {club.games} | {masters.games} |",
        f"| Skipped (unreadable) | {club.skipped} | {masters.skipped} |",
        f"| No middlegame | {_pct(club.no_middlegame, club.games)} "
        f"| {_pct(masters.no_middlegame, masters.games)} |",
        f"| Median middlegame start (ply) | {_median_ply(club.middle_starts)} "
        f"| {_median_ply(masters.middle_starts)} |",
        f"| Middlegame then endgame | {_pct(sum(club.end_starts.values()), club.games)} "
        f"| {_pct(sum(masters.end_starts.values()), masters.games)} |",
        f"| Median endgame start (ply) | {_median_ply(club.end_starts)} "
        f"| {_median_ply(masters.end_starts)} |",
        "",
        "## Structures",
        "",
        "| Structure | Club games (% of all analyzed) | Master games (% of all analyzed) "
        "| Club W/D/L | Master W/D/L | Club avg plies | Master avg plies |",
        "|---|---|---|---|---|---|---|",
    ]
    empty = StructureStats()
    names = sorted(
        {*club.stats, *masters.stats},
        key=lambda n: (
            -club.stats.get(n, empty).games,
            -masters.stats.get(n, empty).games,
            n,
        ),
    )
    for name in names:
        c, m = club.stats.get(name, empty), masters.stats.get(name, empty)
        lines.append(
            f"| {name} | {c.games} ({_pct(c.games, club.games)}) "
            f"| {m.games} ({_pct(m.games, masters.games)}) "
            f"| {_wdl(c.results)} | {_wdl(m.results)} "
            f"| {_avg_plies(c)} | {_avg_plies(m)} |"
        )
    lines += [
        "",
        "## Overlaps",
        "",
        "Games in which both structures of a pair had a qualifying run, most common "
        "pairs first. A game can count under several structures.",
        "",
        "Club (10 most common pairs):",
        "",
        *_overlap_lines(club.co_matches),
        "",
        "Masters (10 most common pairs):",
        "",
        *_overlap_lines(masters.co_matches),
        "",
    ]
    for name in names:
        c, m = club.stats.get(name, empty), masters.stats.get(name, empty)
        lines += [
            f"### {name}",
            "",
            f"{_baseline('Club', c)} {_baseline('Masters', m)}",
            "",
            "| Pawn move | Club: share of games with this structure | Club: mover's score "
            "| Masters: share of games with this structure | Masters: mover's score |",
            "|---|---|---|---|---|",
        ]
        for label in _move_rows(c, m, top_moves):
            lines.append(
                f"| {label} | {_pct(c.move_games[label], c.games)} "
                f"| {_score(c.move_results.get(label, Counter()))} "
                f"| {_pct(m.move_games[label], m.games)} "
                f"| {_score(m.move_results.get(label, Counter()))} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Middlegame pawn structure survey spike")
    parser.add_argument("--club-pgn", help="Lichess PGN export to read; '-' reads stdin")
    parser.add_argument("--club-games", type=int, default=200_000)
    parser.add_argument("--skip-masters", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)

    notes: list[str] = []
    pool = None
    if not args.skip_masters:
        # Fail before streaming, not after, if the database is unreachable.
        pool = get_connection_pool()
        pool.putconn(pool.getconn())
    try:
        club = SurveyTally()
        if args.club_pgn:
            with open_club_input(args.club_pgn) as stream:
                _read_club(stream, args.club_games, notes, tally=club)
        masters, masters_complete = SurveyTally(), True
        if pool is not None:
            masters, masters_complete = _read_masters(pool, notes, tally=SurveyTally())
        else:
            notes.append("Master games were skipped in this run, so master columns are empty.")
    finally:
        if pool is not None:
            pool.closeall()

    if args.json:
        payload = {
            "club": club.to_json(),
            "masters": masters.to_json(),
            "masters_complete": masters_complete,
            "notes": notes,
        }
        with args.json.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    args.report.write_text(
        render_survey(club, masters, notes, masters_complete=masters_complete), encoding="utf-8"
    )
    print(f"Wrote {args.report}", file=sys.stderr)


if __name__ == "__main__":
    main()
