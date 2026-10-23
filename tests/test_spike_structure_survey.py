import json
import os
import sys
from collections import Counter

import pytest

from scripts.spikes import structure_survey
from scripts.spikes.structure_masks import mask
from scripts.spikes.structure_survey import (
    StructureStats,
    SurveyTally,
    mask_runs,
    render_survey,
    replay,
)

# A legal game that enters a Caro structure at ply 14 (7...e6). After 11.Bg5
# (ply 21) White has only 3 pieces on its back rank, so the middlegame has
# started by then at the latest; a bishop shuffle keeps the Caro for 13 more
# positions, then ...c5 (ply 34) breaks it.
CARO_GAME = (
    "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nd7 Nf3 Ngf6 Nxf6+ Nxf6 c3 e6 Bd3 Bd6 O-O O-O "
    "Qe2 Qc7 Bg5 Be7 Bc2 Bd6 Bd3 Be7 Bc2 Bd6 Bd3 Be7 Bc2 Bd6 Bd3 c5"
).split()


def test_replay_reports_pawns_and_phase_flags():
    positions = replay(["e4", "e5"])
    assert len(positions) == 2
    white_pawns, black_pawns, middle, end = positions[0]
    assert white_pawns & (1 << 28)  # e4
    assert not middle and not end


def test_mask_runs_respect_the_middlegame_window():
    always = mask("Anything")
    positions = [(0, 0, False, False)] * 30
    assert mask_runs(positions, always, 5, 30) == [(5, 30)]
    assert mask_runs(positions, always, 25, 30) == []  # only 5 plies, too short


def test_survey_counts_the_caro_and_the_break_from_inside_it():
    tally = SurveyTally()
    assert tally.add_game(CARO_GAME, "0-1")
    caro = tally.stats["Caro"]
    assert caro.games == 1
    assert caro.results["loss"] == 1  # White's point of view
    assert caro.move_games["B c5"] == 1
    assert caro.move_results["B c5"]["win"] == 1  # Black played it and won


def test_games_without_a_middlegame_are_counted_separately():
    tally = SurveyTally()
    assert tally.add_game(["e4", "e5", "Nf3", "Nc6"], "1-0")
    assert tally.no_middlegame == 1
    assert tally.stats == {}


def test_illegal_games_are_skipped():
    tally = SurveyTally()
    assert not tally.add_game(["e4", "e4"], "1-0")
    assert tally.skipped == 1


def test_report_lists_structures_and_moves():
    club, masters = SurveyTally(), SurveyTally()
    club.add_game(CARO_GAME, "0-1")
    masters.add_game(CARO_GAME, "1-0")
    report = render_survey(club, masters, notes=["note line"])
    assert "note line" in report
    assert "| Caro |" in report
    assert "B c5" in report


def test_reading_stdin_closes_the_real_pipe(monkeypatch, tmp_path):
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"")
    os.close(write_fd)
    monkeypatch.setattr(structure_survey, "STDIN_FD", read_fd)
    with structure_survey.open_club_input("-") as stream:
        assert stream.read() == ""
    try:
        os.fstat(read_fd)
        still_open = True
    except OSError:
        still_open = False
    assert not still_open


def _hand_built(games: int, move_games: dict[str, int]) -> SurveyTally:
    """A tally whose only structure, Caro, has the given game and move counts."""
    tally = SurveyTally(games=games)
    tally.stats["Caro"] = StructureStats(games=games, move_games=Counter(move_games))
    return tally


def _move_table_labels(report: str, structure: str) -> list[str]:
    """The pawn-move labels listed under a structure's heading, in row order."""
    section = report.split(f"### {structure}\n", 1)[1].split("\n### ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")][2:]  # skip header
    return [row.split("|")[1].strip() for row in rows]


def test_report_says_what_each_percentage_is_a_share_of():
    club, masters = SurveyTally(), SurveyTally()
    club.add_game(CARO_GAME, "0-1")
    masters.add_game(CARO_GAME, "1-0")
    report = render_survey(club, masters, notes=[])
    assert "% of all analyzed" in report
    assert "share of games with this structure" in report
    assert "Middlegame then endgame" in report
    assert "Reached the endgame" not in report
    assert "ordered by the larger of the two shares" in report


def test_master_heavy_moves_are_not_hidden_by_the_larger_club_sample():
    # Club: 100 Caro games spread over moves A..J, K almost never played.
    club_moves = {f"B {letter}": 50 - 4 * i for i, letter in enumerate("abcdefghij")}
    club_moves["B k"] = 1
    club = _hand_built(100, club_moves)
    # Masters: 10 Caro games, K played in 8 of them, two other rare moves.
    masters = _hand_built(10, {"B k": 8, "B a": 1, "B b": 1})
    report = render_survey(club, masters, notes=[], top_moves=3)
    labels = _move_table_labels(report, "Caro")
    # K is the masters' own top move; its 80% share also makes it the first row.
    assert labels[0] == "B k"
    # The club's own top three are still listed, ordered by their shares.
    assert labels[1:4] == ["B a", "B b", "B c"]
    assert "B j" not in labels


def test_move_rows_with_equal_shares_are_ordered_by_label():
    club = _hand_built(10, {"W d4": 5, "W c4": 5, "W b3": 5})
    masters = _hand_built(10, {})
    report = render_survey(club, masters, notes=[], top_moves=3)
    assert _move_table_labels(report, "Caro") == ["W b3", "W c4", "W d4"]


def test_structure_rows_are_ordered_by_club_games_then_master_games_then_name():
    club, masters = SurveyTally(games=10), SurveyTally(games=10)
    club.stats = {name: StructureStats(games=5) for name in ("Zeta", "Alpha", "Beta")}
    masters.stats = {"Beta": StructureStats(games=7), "Zeta": StructureStats(games=3)}
    report = render_survey(club, masters, notes=[])
    table = report.split("## Structures\n", 1)[1].split("\n### ", 1)[0]
    rows = [line for line in table.splitlines() if line.startswith("|")][2:]  # skip header
    names = [row.split("|")[1].strip() for row in rows]
    assert names == ["Beta", "Zeta", "Alpha"]


def test_main_writes_the_json_with_completeness_into_a_new_directory(tmp_path, monkeypatch):
    club_pgn = tmp_path / "club.pgn"
    club_pgn.write_text("", encoding="utf-8")
    json_path = tmp_path / "new" / "dir" / "survey.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "structure_survey",
            "--club-pgn",
            str(club_pgn),
            "--report",
            str(tmp_path / "out" / "report.md"),
            "--json",
            str(json_path),
            "--skip-masters",
        ],
    )
    structure_survey.main()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["masters_complete"] is True
    assert set(payload) == {"club", "masters", "masters_complete", "notes"}


def test_main_creates_the_output_directories_before_streaming(tmp_path, monkeypatch):
    # A failure during the long read must not be the first time the output
    # paths are checked, so the directories exist by the time the read starts.
    club_pgn = tmp_path / "club.pgn"
    club_pgn.write_text("", encoding="utf-8")
    json_path = tmp_path / "json_dir" / "survey.json"
    report_path = tmp_path / "report_dir" / "report.md"

    def failing_read(*args, **kwargs):
        raise RuntimeError("stream failed")

    monkeypatch.setattr(structure_survey, "_read_club", failing_read)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "structure_survey",
            "--club-pgn",
            str(club_pgn),
            "--report",
            str(report_path),
            "--json",
            str(json_path),
            "--skip-masters",
        ],
    )
    with pytest.raises(RuntimeError):
        structure_survey.main()
    assert json_path.parent.is_dir()
    assert report_path.parent.is_dir()


def _section(report: str, structure: str) -> str:
    return report.split(f"### {structure}\n", 1)[1].split("\n### ", 1)[0]


def test_each_structure_heading_is_followed_by_a_baseline_line_per_sample():
    club = SurveyTally(games=100)
    # 30 wins + 7 draws + 37 losses for White: (30 + 3.5) / 74 = 45%, so Black 55%.
    club.stats["Caro"] = StructureStats(
        games=74, results=Counter({"win": 30, "draw": 7, "loss": 37})
    )
    masters = SurveyTally(games=20)
    report = render_survey(club, masters, notes=[])
    section = _section(report, "Caro")
    assert "Club: 74 games, White scores 45%, Black 55%." in section
    assert "Masters: 0 games." in section
    # The baseline sits directly under the heading, before the move table.
    assert section.index("Club: 74 games") < section.index("| Pawn move |")
    assert "Read each move's score against its side's baseline score" in report


def test_baseline_line_uses_only_games_with_a_known_result():
    club = SurveyTally(games=10)
    club.stats["Caro"] = StructureStats(games=4, results=Counter({"win": 1, "loss": 1}))
    masters = SurveyTally(games=10)
    masters.stats["Caro"] = StructureStats(games=3)  # results all unknown
    section = _section(render_survey(club, masters, notes=[]), "Caro")
    assert "Club: 4 games, White scores 50%, Black 50%." in section
    assert "Masters: 3 games, no known results." in section


def test_games_with_two_structures_are_counted_once_per_pair(monkeypatch):
    monkeypatch.setattr(structure_survey, "ALL_MASKS", [mask("A"), mask("B")])
    tally = SurveyTally()
    assert tally.add_game(CARO_GAME, "1-0")
    assert tally.co_matches == Counter({"A | B": 1})
    assert tally.to_json()["co_matches"] == {"A | B": 1}
    assert tally.add_game(CARO_GAME, "0-1")
    assert tally.co_matches["A | B"] == 2


def test_a_game_with_a_single_structure_adds_no_pair(monkeypatch):
    monkeypatch.setattr(structure_survey, "ALL_MASKS", [mask("A")])
    tally = SurveyTally()
    tally.add_game(CARO_GAME, "1-0")
    assert tally.co_matches == Counter()


def test_report_lists_the_most_common_overlaps_for_each_sample():
    club, masters = SurveyTally(), SurveyTally()
    club.co_matches = Counter({"A | B": 5, "A | C": 9})
    report = render_survey(club, masters, notes=[])
    overlaps = report.split("## Overlaps\n", 1)[1].split("\n## ", 1)[0]
    club_part, masters_part = overlaps.split("Masters", 1)
    assert club_part.index("A | C: 9 games") < club_part.index("A | B: 5 games")
    assert "none" in masters_part


def test_overlaps_are_cut_to_the_ten_most_common_pairs():
    club = SurveyTally()
    club.co_matches = Counter({f"P{i:02d} | Q": 100 - i for i in range(12)})
    report = render_survey(club, SurveyTally(), notes=[])
    assert "P09 | Q" in report
    assert "P10 | Q" not in report


def test_structures_table_has_average_plies_columns():
    club, masters = SurveyTally(games=10), SurveyTally(games=10)
    club.stats["Caro"] = StructureStats(games=2, plies=31)
    report = render_survey(club, masters, notes=[])
    table = report.split("## Structures\n", 1)[1]
    header = next(line for line in table.splitlines() if line.startswith("| Structure"))
    assert "Club avg plies" in header
    assert "Master avg plies" in header
    row = next(line for line in table.splitlines() if line.startswith("| Caro |"))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[-2:] == ["15.5", "-"]  # club average, then no master games


def test_default_move_table_lists_fifteen_moves():
    club = _hand_built(100, {f"B m{i:02d}": 60 - i for i in range(20)})
    report = render_survey(club, _hand_built(0, {}), notes=[])
    assert len(_move_table_labels(report, "Caro")) == 15


def test_notes_define_the_phases_and_a_move_inside_a_structure():
    report = render_survey(SurveyTally(), SurveyTally(), notes=[])
    assert "Middlegame starts by Lichess's rule (10 or fewer queens, rooks, bishops" in report
    assert "the endgame starts when non-pawn material of both sides is 28 points or less" in report
    assert (
        "A move is played inside a structure when it is played from a middlegame position "
        "that belongs to a stretch of at least 10 plies matching the structure's mask" in report
    )
