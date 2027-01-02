"""Tests for the game report's enrichers (src/report/enrich.py)."""

import chess
import pytest

from src.report.enrich import (
    ENRICHERS,
    endgame_type,
    enrich_game,
    material_lead,
    player_color,
)


def lichess_game(
    moves: str,
    clocks: list[int] | None = None,
    opening_ply: int = 0,
    initial_seconds: int = 180,
) -> dict:
    """A game shaped like the Lichess export (with clocks and openings):
    alice has White, bob has Black."""
    n = len(moves.split())
    return {
        "id": "g1",
        "moves": moves,
        "clock": {"initial": initial_seconds, "increment": 0},
        "clocks": clocks if clocks is not None else [initial_seconds * 100] * n,
        "opening": {"name": "Test Opening", "ply": opening_ply},
        "players": {
            "white": {"user": {"id": "alice"}, "rating": 1500},
            "black": {"user": {"id": "bob"}, "rating": 1600},
        },
    }


def test_rows_only_for_the_players_moves():
    game = lichess_game("e4 e5 Nf3 Nc6 Bc4")
    assert [r["ply"] for r in enrich_game(game, "alice")] == [0, 2, 4]
    assert [r["ply"] for r in enrich_game(game, "bob")] == [1, 3]


def test_row_key_and_ratings():
    row = enrich_game(lichess_game("e4 e5"), "bob")[0]
    assert (row["site"], row["game_id"], row["ply"]) == ("lichess", "g1", 1)
    assert (row["color"], row["played_uci"]) == ("black", "e7e5")
    assert (row["self_elo"], row["opponent_elo"]) == (1600, 1500)


def test_forced_move_is_not_scored():
    # After 1. e4 f5 2. Qh5+ Black's only legal move is g6.
    rows = enrich_game(lichess_game("e4 f5 Qh5+ g6"), "bob")
    forced = rows[1]
    assert forced["ply"] == 3
    assert forced["legal_moves"] == 1
    assert forced["forced"] and not forced["scored"]
    assert not rows[0]["forced"]


def test_theory_covers_the_named_opening_line():
    rows = enrich_game(lichess_game("e4 e5 Nf3 Nc6 Bc4", opening_ply=3), "alice")
    assert [r["theory"] for r in rows] == [True, True, False]
    assert [r["scored"] for r in rows] == [False, False, True]


def test_clock_before_each_move():
    # Remaining time after each ply: White's after plies 0 and 2, Black's after 1.
    clocks = [18000, 17500, 2900, 17000, 2500]
    rows = enrich_game(lichess_game("e4 e5 Nf3 Nc6 Bc4", clocks=clocks), "alice")
    # Before the first move the full 180 s; then the clock after the player's
    # previous move.
    assert [r["clock_before"] for r in rows] == [18000, 18000, 2900]
    assert [r["low_clock"] for r in rows] == [False, False, True]
    assert not rows[2]["scored"]


def test_thirty_seconds_exactly_is_not_low_clock():
    rows = enrich_game(lichess_game("e4 e5 Nf3", clocks=[3000, 3000, 3000]), "alice")
    assert rows[1]["clock_before"] == 3000
    assert not rows[1]["low_clock"]


def test_pawn_bitboards_at_the_start():
    row = enrich_game(lichess_game("e4 e5"), "alice")[0]
    assert row["white_pawns"] == chess.BB_RANK_2
    assert row["black_pawns"] == chess.BB_RANK_7
    assert row["fen_before"] == chess.STARTING_FEN


def test_every_enricher_records_its_version():
    row = enrich_game(lichess_game("e4 e5"), "alice")[0]
    for enricher in ENRICHERS:
        assert row[f"version_{enricher.name}"] == enricher.version


def test_opening_phase_has_no_endgame_type():
    row = enrich_game(lichess_game("e4 e5"), "alice")[0]
    assert row["phase"] == "opening"
    assert row["endgame_type"] is None


@pytest.mark.parametrize(
    ("fen", "expected"),
    [
        ("4k3/pp6/8/8/8/8/PP6/4K3 w - - 0 1", "pawn"),
        ("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1", "queen"),
        ("4k3/8/8/8/8/8/8/QR2K3 w - - 0 1", "other"),
        ("r3k3/8/8/8/8/8/8/4KN2 w - - 0 1", "rook_and_minor"),
        ("r3k3/8/8/8/8/8/8/R3K3 w - - 0 1", "rook"),
        ("4kb2/8/8/8/8/8/8/4KN2 w - - 0 1", "minor"),
    ],
)
def test_endgame_types(fen, expected):
    assert endgame_type(chess.Board(fen)) == expected


def test_material_lead_in_pawns():
    # White has an extra rook: +5 for White, -5 for Black.
    board = chess.Board("4k3/pppp4/8/8/8/8/PPPP4/R3K3 w - - 0 1")
    assert material_lead(board, chess.WHITE) == 5
    assert material_lead(board, chess.BLACK) == -5


def test_decided_at_five_points():
    # 1. e4 d5 2. exd5 Qxd5 3. Nc3 Qxd2+ 4. Qxd2: Black won a pawn, then lost
    # the queen, so Black is 8 points down.
    rows = enrich_game(lichess_game("e4 d5 exd5 Qxd5 Nc3 Qxd2+ Qxd2 e6"), "bob")
    last = rows[-1]
    assert last["material_lead"] == -8
    assert last["decided"]
    assert last["scored"]  # decided positions are flagged, still scored
    assert not rows[0]["decided"]


def test_player_not_in_game():
    with pytest.raises(ValueError, match="did not play"):
        player_color(lichess_game("e4"), "carol")


def test_game_without_clocks_is_rejected():
    game = lichess_game("e4 e5")
    del game["clocks"]
    with pytest.raises(ValueError, match="no clock data"):
        enrich_game(game, "alice")
