import chess

from scripts.spikes.structure_masks import ALL_MASKS, CATALOG, mirror

CARO = "r1bqkb1r/pp1n1ppp/2p1pn2/8/3P4/2PB1N2/PP3PPP/R1BQK2R w KQkq - 0 8"
CARO_WITH_C2 = "r1bqkb1r/pp1n1ppp/2p1pn2/8/3P4/3B1N2/PPP2PPP/R1BQK2R w KQkq - 0 8"
SLAV = "rnbqkb1r/pp3ppp/2p1pn2/8/2BP4/2N1PN2/PP3PPP/R1BQK2R b KQkq - 0 7"
CARLSBAD = "rnbqkb1r/pp3ppp/2p2n2/3p4/3P4/2N1P3/PP3PPP/R1BQKBNR b KQkq - 0 6"
REVERSED_CARLSBAD = "rnbqkbnr/pp3ppp/4p3/3p4/3P4/2P5/PP3PPP/RNBQKBNR w KQkq - 0 6"
ISOLANI = "r1bq1rk1/pp2bppp/2n1pn2/8/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10"
HEDGEHOG = "r1bqkb1r/3n1ppp/pp1ppn2/8/2P1P3/2N2N2/PP3PPP/R1BQKB1R w KQkq - 0 8"


def _matching(fen):
    board = chess.Board(fen)
    white = board.pieces_mask(chess.PAWN, chess.WHITE)
    black = board.pieces_mask(chess.PAWN, chess.BLACK)
    return {m.name for m in ALL_MASKS if m.matches(white, black)}


def _pawns(*names):
    bb = 0
    for name in names:
        bb |= chess.BB_SQUARES[chess.parse_square(name)]
    return bb


BY_NAME = {m.name: m for m in ALL_MASKS}


def test_catalog_has_sixteen_masks_and_a_mirror_each():
    assert len(CATALOG) == 16
    assert len(ALL_MASKS) == 32
    assert len({m.name for m in ALL_MASKS}) == 32


def test_starting_position_matches_nothing():
    assert _matching(chess.STARTING_FEN) == set()


def test_caro_needs_the_c_pawn_on_c3_c4_or_c5():
    assert "Caro" in _matching(CARO)
    assert "Slav" not in _matching(CARO)
    assert "Caro" not in _matching(CARO_WITH_C2)


def test_caro_forbids_a_white_pawn_on_c2_even_beside_a_c3_pawn():
    caro = BY_NAME["Caro"]
    black = _pawns("c6", "e6")
    # Positive control: the same setup without the c2 pawn matches.
    assert caro.matches(_pawns("c3", "d4"), black)
    assert not caro.matches(_pawns("c2", "c3", "d4"), black)


def test_slav_and_carlsbad():
    assert "Slav" in _matching(SLAV)
    assert "Caro" not in _matching(SLAV)
    assert "Carlsbad" in _matching(CARLSBAD)


def test_mirror_matches_the_colour_reversed_structure_only():
    assert "Carlsbad (reversed colors)" in _matching(REVERSED_CARLSBAD)
    assert "Carlsbad" not in _matching(REVERSED_CARLSBAD)
    assert "Carlsbad (reversed colors)" not in _matching(CARLSBAD)


def test_isolani():
    assert "Isolani" in _matching(ISOLANI)


def test_hedgehog_is_credited_to_both_masks():
    assert {"Maroczy Bind", "Hedgehog"} <= _matching(HEDGEHOG)


def test_hedgehog_and_maroczy_forbid_a_black_pawn_on_d5():
    white = _pawns("c4", "e4")
    black = _pawns("a6", "b6", "d6", "e6")
    # Positive control: without the d5 pawn both masks match.
    assert BY_NAME["Hedgehog"].matches(white, black)
    assert BY_NAME["Maroczy Bind"].matches(white, black)
    black_with_d5 = black | _pawns("d5")
    assert not BY_NAME["Hedgehog"].matches(white, black_with_d5)
    assert not BY_NAME["Maroczy Bind"].matches(white, black_with_d5)


def test_mirroring_twice_gives_the_same_mask():
    for m in CATALOG:
        twice = mirror(mirror(m))
        assert (twice.white_required, twice.white_forbidden, twice.white_any_of) == (
            m.white_required,
            m.white_forbidden,
            m.white_any_of,
        )
        assert (twice.black_required, twice.black_forbidden, twice.black_any_of) == (
            m.black_required,
            m.black_forbidden,
            m.black_any_of,
        )


def test_mirror_swaps_colors_and_flips_the_board():
    # Mirroring twice cannot catch a wrong single mirror, so check the fields directly.
    carlsbad = BY_NAME["Carlsbad"]
    reversed_carlsbad = mirror(carlsbad)
    assert reversed_carlsbad.white_required == chess.flip_vertical(carlsbad.black_required)
    assert reversed_carlsbad.black_required == chess.flip_vertical(carlsbad.white_required)
    assert reversed_carlsbad.white_required != carlsbad.white_required
