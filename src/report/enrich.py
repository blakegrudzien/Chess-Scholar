"""Enrichment: turn one Lichess game into one row per move the player made.

Each row is keyed by (site, game_id, ply) and holds the columns later stages
filter and score on. The columns come from a list of named, versioned
enrichers. Adding an enricher is a new list entry; changing what one computes
means raising its version, so stored rows show which definition produced
them and can be re-enriched from the raw game.

Definitions match the spike that produced the rating norms
(scripts/spikes/s3_estimator/positions.py), so stored spike data and norms
stay valid:
- forced: only one legal move. Every rating plays it, so it says nothing
  about rating.
- theory: the move is part of the game's named opening line (Lichess's
  opening tag and its ply count). Book moves measure memory, not calculation.
- low clock: under 30 seconds on the player's clock before the move. Maia-3's
  training data dropped these moves, so it has no model of them.
- decided: one side leads by 5 or more points of material. Flagged, not
  excluded, so estimates can be reported with and without these positions.
Positions flagged forced, theory or low clock are never scored by Maia.

Only the player's own moves get rows. Maia's input history (the previous
boards, including the opponent's moves) is rebuilt from the raw game when
scoring, so it is not stored here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import chess

from src.report.phase import ENDGAME, game_phases

SITE = "lichess"
LOW_CLOCK_CENTISECONDS = 3000
DECIDED_MATERIAL = 5

_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


@dataclass(frozen=True)
class Move:
    """Everything an enricher may look at for one of the player's moves."""

    board: chess.Board  # the position before the move
    move: chess.Move
    ply: int
    color: chess.Color  # the player's colour
    phase: str
    clock_before: int  # the player's remaining time before the move, centiseconds
    theory_plies: int  # length of the game's named opening line


@dataclass(frozen=True)
class Enricher:
    name: str
    version: int
    compute: Callable[[Move], dict]


def material_lead(board: chess.Board, color: chess.Color) -> int:
    """The side's material minus the other side's, in pawns."""

    def side(c: chess.Color) -> int:
        return sum(v * len(board.pieces(p, c)) for p, v in _VALUES.items())

    return side(color) - side(not color)


def endgame_type(board: chess.Board) -> str:
    """The pieces left besides kings and pawns, both sides together."""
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


def _board(m: Move) -> dict:
    # Pawns never stand on the first or last rank, so each bitboard uses at
    # most bits 8 to 55 and fits a signed 64-bit column.
    return {
        "fen_before": m.board.fen(),
        "white_pawns": int(m.board.pawns & m.board.occupied_co[chess.WHITE]),
        "black_pawns": int(m.board.pawns & m.board.occupied_co[chess.BLACK]),
        "legal_moves": m.board.legal_moves.count(),
    }


def _phase(m: Move) -> dict:
    return {
        "phase": m.phase,
        "endgame_type": endgame_type(m.board) if m.phase == ENDGAME else None,
    }


def _material(m: Move) -> dict:
    lead = material_lead(m.board, m.color)
    return {"material_lead": lead, "decided": abs(lead) >= DECIDED_MATERIAL}


def _flags(m: Move) -> dict:
    forced = m.board.legal_moves.count() == 1
    theory = m.ply < m.theory_plies
    low_clock = m.clock_before < LOW_CLOCK_CENTISECONDS
    return {
        "clock_before": m.clock_before,
        "forced": forced,
        "theory": theory,
        "low_clock": low_clock,
        "scored": not (forced or theory or low_clock),
    }


ENRICHERS: tuple[Enricher, ...] = (
    Enricher("board", 1, _board),
    Enricher("phase", 1, _phase),
    Enricher("material", 1, _material),
    Enricher("flags", 1, _flags),
)


def player_color(game: dict, player: str) -> chess.Color:
    """The player's colour in a Lichess game, from the lowercase user ID."""
    for name, color in (("white", chess.WHITE), ("black", chess.BLACK)):
        if game["players"][name].get("user", {}).get("id") == player:
            return color
    raise ValueError(f"{player} did not play game {game.get('id')}")


def enrich_game(game: dict, player: str) -> list[dict]:
    """One row per move the player made in a game from the Lichess export
    (exported with clocks and openings, as fetch requests them)."""
    if "clocks" not in game or "clock" not in game:
        raise ValueError(f"game {game.get('id')} has no clock data")
    color = player_color(game, player)
    mine = game["players"]["white" if color == chess.WHITE else "black"]
    theirs = game["players"]["black" if color == chess.WHITE else "white"]
    initial = game["clock"]["initial"] * 100
    clocks = game["clocks"]  # each mover's remaining time after each ply, centiseconds
    theory_plies = game.get("opening", {}).get("ply", 0)

    board = chess.Board()
    boards, moves = [], []
    for san in game["moves"].split():
        boards.append(board.copy(stack=False))
        move = board.parse_san(san)
        moves.append(move)
        board.push(move)
    phases = game_phases(boards)

    rows = []
    for ply, (before, move) in enumerate(zip(boards, moves, strict=True)):
        if before.turn != color:
            continue
        # The player's last move was two plies ago; before that, the full
        # starting time.
        clock_before = clocks[ply - 2] if 2 <= ply < len(clocks) + 2 else initial
        m = Move(before, move, ply, color, phases[ply], clock_before, theory_plies)
        row = {
            "site": SITE,
            "game_id": game["id"],
            "ply": ply,
            "player": player,
            "color": "white" if color == chess.WHITE else "black",
            "played_uci": move.uci(),
            "self_elo": mine["rating"],
            "opponent_elo": theirs["rating"],
        }
        for enricher in ENRICHERS:
            row |= enricher.compute(m)
            row[f"version_{enricher.name}"] = enricher.version
        rows.append(row)
    return rows
