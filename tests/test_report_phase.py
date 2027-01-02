"""Tests for the game report's phase rule (src/report/phase.py)."""

import chess

from src.report.phase import (
    ENDGAME,
    MIDDLEGAME,
    OPENING,
    backrank_sparse,
    game_phases,
    is_endgame,
    is_middlegame_start,
    majors_and_minors,
    non_pawn_material,
    phase_span,
)

START = chess.Board()
# All pieces still on the board, but White's back rank holds only 3 pieces
# (rook, king, rook): development counts as done.
SPARSE_BACK_RANK = chess.Board("rnbqkbnr/pppppppp/8/8/3Q4/2NBBN2/PPPPPPPP/R3K2R w - - 0 1")
# Queen and rook each: 28 points of non-pawn material, the most that counts.
QUEEN_AND_ROOK_EACH = chess.Board("3qk2r/pp6/8/8/8/8/PP6/3QK2R w - - 0 1")
# The same plus one white knight: 31 points, not an endgame.
QUEEN_ROOK_AND_KNIGHT = chess.Board("3qk2r/pp6/8/8/8/8/PP6/3QKN1R w - - 0 1")


def test_start_position_is_not_a_middlegame():
    assert majors_and_minors(START) == 14
    assert not backrank_sparse(START)
    assert not is_middlegame_start(START)


def test_sparse_back_rank_starts_the_middlegame():
    assert majors_and_minors(SPARSE_BACK_RANK) == 14
    assert backrank_sparse(SPARSE_BACK_RANK)
    assert is_middlegame_start(SPARSE_BACK_RANK)


def test_ten_or_fewer_pieces_start_the_middlegame():
    board = chess.Board("r3k2r/pppppppp/2n2n2/8/8/2N2N2/PPPPPPPP/R3K2R w - - 0 1")
    assert majors_and_minors(board) == 8
    assert is_middlegame_start(board)


def test_endgame_threshold_is_inclusive():
    assert non_pawn_material(QUEEN_AND_ROOK_EACH) == 28
    assert is_endgame(QUEEN_AND_ROOK_EACH)
    assert non_pawn_material(QUEEN_ROOK_AND_KNIGHT) == 31
    assert not is_endgame(QUEEN_ROOK_AND_KNIGHT)


def test_phase_span_normal_game():
    assert phase_span([False, True, True, True], [False, False, True, True]) == (1, 2)


def test_phase_span_endgame_never_starts():
    assert phase_span([False, True, True], [False, False, False]) == (1, 3)


def test_phase_span_without_middlegame():
    assert phase_span([False, False], [False, True]) is None


def test_phase_span_endgame_first():
    assert phase_span([False, False, True], [False, True, True]) is None


def test_game_phases_in_order():
    boards = [START, START, SPARSE_BACK_RANK, QUEEN_AND_ROOK_EACH]
    assert game_phases(boards) == [OPENING, OPENING, MIDDLEGAME, ENDGAME]


def test_game_phases_straight_to_endgame():
    # No position qualifies as a middlegame before the endgame starts.
    boards = [START, QUEEN_AND_ROOK_EACH, QUEEN_AND_ROOK_EACH]
    assert game_phases(boards) == [OPENING, ENDGAME, ENDGAME]


def test_game_phases_opening_only():
    assert game_phases([START, START]) == [OPENING, OPENING]


def test_game_phases_empty_game():
    assert game_phases([]) == []
