"""Split a game into opening, middlegame and endgame.

The middlegame rule is a port of Lichess's Divider (lichess-org/scalachess,
core/src/main/scala/Divider.scala), MIT license, Copyright (c) 2012-2014
Thibault Duplessis. The endgame rule is this project's own: the non-pawn
material of both sides together is 28 points or less, so a queen and rook
each is the most material that still counts as an endgame.

Ported unchanged from the spike (scripts/spikes/game_phase.py, with the
phase assignment from scripts/spikes/s3_estimator/positions.py), because the
rating norms were fitted on phases defined this way. Changing the rule means
a new enricher version and new norms.

The ported middlegame rule is used under this permission notice:

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the
    "Software"), to deal in the Software without restriction, including
    without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to
    the following conditions:

    The above copyright notice and this permission notice shall be included
    in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
    OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
    IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
    CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
    TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
    SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

import chess

OPENING, MIDDLEGAME, ENDGAME = "opening", "middlegame", "endgame"
PHASES = (OPENING, MIDDLEGAME, ENDGAME)

ENDGAME_MATERIAL = 28

_PIECE_POINTS = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

# 2x2 regions covering the board, built in the same order as Lichess's
# (rank-wise outer loop, file-wise inner loop), so region i sits on row i // 7.
_MIXEDNESS_REGIONS = [0x0303 << (x + 8 * y) for y in range(7) for x in range(7)]


def _score(y: int, white: int, black: int) -> int:
    """Lichess's mixedness score for one region on row y (1 to 7) holding
    `white` and `black` pieces."""
    if white == 0:
        if black == 1:
            return 1 + y
        if black == 2:
            return 2 + (6 - y) if y < 6 else 0
        if black in (3, 4):
            return 3 + (7 - y) if y < 7 else 0
        return 0
    if white == 1:
        if black == 0:
            return 1 + (8 - y)
        if black == 1:
            return 5 + abs(4 - y)
        if black == 2:
            return 4 + (7 - y)
        if black == 3:
            return 5 + (7 - y)
        return 0
    if white == 2:
        if black == 0:
            return 2 + (y - 2) if y > 2 else 0
        if black == 1:
            return 4 + (y - 1)
        if black == 2:
            return 7
        return 0
    if white == 3:
        if black == 0:
            return 3 + (y - 1) if y > 1 else 0
        if black == 1:
            return 5 + (y - 1)
        return 0
    if white == 4 and black == 0:
        return 3 + (y - 1) if y > 1 else 0
    return 0


def mixedness(board: chess.Board) -> int:
    """How far the two sides' pieces have moved into each other's territory."""
    white = board.occupied_co[chess.WHITE]
    black = board.occupied_co[chess.BLACK]
    return sum(
        _score(i // 7 + 1, chess.popcount(white & region), chess.popcount(black & region))
        for i, region in enumerate(_MIXEDNESS_REGIONS)
    )


def majors_and_minors(board: chess.Board) -> int:
    """Pieces on the board other than kings and pawns, both sides."""
    return chess.popcount(board.occupied & ~(board.kings | board.pawns))


def backrank_sparse(board: chess.Board) -> bool:
    """Fewer than 4 pieces left on a side's own back rank: development done."""
    return (
        chess.popcount(chess.BB_RANK_1 & board.occupied_co[chess.WHITE]) < 4
        or chess.popcount(chess.BB_RANK_8 & board.occupied_co[chess.BLACK]) < 4
    )


def is_middlegame_start(board: chess.Board) -> bool:
    return majors_and_minors(board) <= 10 or backrank_sparse(board) or mixedness(board) > 150


def non_pawn_material(board: chess.Board) -> int:
    """Knights and bishops 3, rooks 5, queens 9, both sides together."""
    return sum(
        points
        * chess.popcount(
            board.pieces_mask(piece, chess.WHITE) | board.pieces_mask(piece, chess.BLACK)
        )
        for piece, points in _PIECE_POINTS.items()
    )


def is_endgame(board: chess.Board) -> bool:
    return non_pawn_material(board) <= ENDGAME_MATERIAL


def phase_span(middle_flags: list[bool], end_flags: list[bool]) -> tuple[int, int] | None:
    """The first middlegame index and the index where the endgame starts (the
    list length if it never does). As in Lichess, there is no middlegame when
    none of the positions qualifies or when the endgame starts first."""
    middle = next((i for i, flag in enumerate(middle_flags) if flag), None)
    if middle is None:
        return None
    end = next((i for i, flag in enumerate(end_flags) if flag), len(end_flags))
    if middle >= end:
        return None
    return middle, end


def game_phases(boards: list[chess.Board]) -> list[str]:
    """The phase of every position in a game, in order (the position before
    each move). A game with no middlegame goes straight from opening to
    endgame at the first endgame position."""
    end_flags = [is_endgame(b) for b in boards]
    span = phase_span([is_middlegame_start(b) for b in boards], end_flags)
    if span is None:
        middle = end = next((i for i, flag in enumerate(end_flags) if flag), len(boards))
    else:
        middle, end = span
    return [
        OPENING if i < middle else MIDDLEGAME if i < end else ENDGAME for i in range(len(boards))
    ]
