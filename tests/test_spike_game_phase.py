import chess

from scripts.spikes.game_phase import (
    backrank_sparse,
    is_endgame,
    is_middlegame_start,
    majors_and_minors,
    mixedness,
    non_pawn_material,
    phase_span,
)

KINGS_ONLY = "4k3/8/8/8/8/8/8/4K3 w - - 0 1"
QUEEN_AND_ROOK_EACH = "r2qk3/8/8/8/8/8/8/R2QK3 w - - 0 1"
QUEEN_AND_TWO_MINORS_EACH = "1n1qkb2/8/8/8/8/8/8/1N1QKB2 w - - 0 1"
SPARSE_WHITE_BACK_RANK = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/4K2R w Kkq - 0 1"


def test_starting_position_is_still_the_opening():
    board = chess.Board()
    assert majors_and_minors(board) == 14
    assert not backrank_sparse(board)
    assert mixedness(board) == 0
    assert not is_middlegame_start(board)
    assert non_pawn_material(board) == 62
    assert not is_endgame(board)


def test_mixedness_of_two_kings():
    # Each king touches two 2x2 regions; a lone White king on rank 1 scores
    # 1 + (8 - 1) = 8 per region and a lone Black king on rank 8 scores
    # 1 + 7 = 8 per region, so 4 x 8 = 32.
    assert mixedness(chess.Board(KINGS_ONLY)) == 32


def test_few_pieces_or_a_sparse_back_rank_start_the_middlegame():
    assert is_middlegame_start(chess.Board(KINGS_ONLY))
    assert backrank_sparse(chess.Board(SPARSE_WHITE_BACK_RANK))
    assert is_middlegame_start(chess.Board(SPARSE_WHITE_BACK_RANK))


def test_queen_and_rook_each_is_the_largest_endgame():
    assert non_pawn_material(chess.Board(QUEEN_AND_ROOK_EACH)) == 28
    assert is_endgame(chess.Board(QUEEN_AND_ROOK_EACH))
    assert non_pawn_material(chess.Board(QUEEN_AND_TWO_MINORS_EACH)) == 30
    assert not is_endgame(chess.Board(QUEEN_AND_TWO_MINORS_EACH))


def test_phase_span():
    F, T = False, True
    assert phase_span([F, F, T, T, T], [F, F, F, F, T]) == (2, 4)
    assert phase_span([F, T, T], [F, F, F]) == (1, 3)
    assert phase_span([F, F], [F, F]) is None
    # The endgame arriving first means there was no middlegame, as in Lichess.
    assert phase_span([F, F, T], [F, T, T]) is None
