"""Check the game report's enrichers against the spike that fitted the norms.

Replays every game of the 1,190 scored blitz spike players through
src.report.enrich and compares each row with the spike's position table
(data/processed/s3_positions_blitz.parquet), column by column. The rating
norms and the stored Maia scores were built from that table, so they stay
valid only if production enrichment reproduces it exactly.

Passes when every spike row has a production row with equal values and
there are no extra rows. Exits with status 1 otherwise.

Needs the git-ignored spike data (data/raw/s3_games/, data/processed/).
Run as a module from the repo root:
    python -m scripts.report.check_enrichers
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

from src.report.enrich import enrich_game

REPO = Path(__file__).resolve().parents[2]
SPIKE_TABLE = REPO / "data" / "processed" / "s3_positions_blitz.parquet"
PLAYERS = REPO / "data" / "processed" / "s3_players.json"
RAW_GAMES = REPO / "data" / "raw" / "s3_games" / "blitz"
# Spike columns that describe the sample, not the position.
SAMPLE_ONLY = {"real_rating", "band"}
EXAMPLES = 5


def check_player(player: str, game_ids: list[str]) -> dict:
    """Mismatch counts for one player, with a few examples."""
    # Each worker reads only its player's rows. Passing a slice of the whole
    # table instead would pickle the entire table behind it (about 116 MB for
    # a 7,000-row slice), for every player.
    spike = pq.read_table(SPIKE_TABLE, filters=[("player", "==", player)])
    wanted = set(game_ids)
    lines = (RAW_GAMES / f"{player}.ndjson").read_text().splitlines()
    games = [g for g in map(json.loads, lines) if g["id"] in wanted]
    produced = {(r["game_id"], r["ply"]): r for g in games for r in enrich_game(g, player)}

    # Compared as Python values, not through pandas: pandas turns a missing
    # endgame type into NaN, which never equals None.
    columns = Counter()
    examples = []
    missing = 0
    for row in spike.to_pylist():
        mine = produced.pop((row["game_id"], row["ply"]), None)
        if mine is None:
            missing += 1
            continue
        for column, value in row.items():
            if column in SAMPLE_ONLY or mine[column] == value:
                continue
            columns[column] += 1
            if len(examples) < EXAMPLES:
                examples.append((player, row["game_id"], row["ply"], column, value, mine[column]))
    return {
        "rows": spike.num_rows,
        "columns": columns,
        "missing": missing,
        "extra": len(produced),
        "examples": examples,
    }


def main() -> int:
    start = time.perf_counter()
    names = sorted(set(pq.read_table(SPIKE_TABLE, columns=["player"]).column(0).to_pylist()))
    players = json.loads(PLAYERS.read_text())["blitz"]

    total = {"rows": 0, "columns": Counter(), "missing": 0, "extra": 0, "examples": []}
    with ProcessPoolExecutor(8, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(check_player, p, players[p]["game_ids"]) for p in names]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            for key in ("rows", "missing", "extra"):
                total[key] += result[key]
            total["columns"] += result["columns"]
            total["examples"] += result["examples"][: EXAMPLES - len(total["examples"])]
            if done % 200 == 0:
                print(f"  {done} of {len(futures)} players", flush=True)

    seconds = time.perf_counter() - start
    print(f"{len(names)} players, {total['rows']:,} spike rows, {seconds:.0f} s")
    print(f"  rows missing from production: {total['missing']:,}")
    print(f"  extra production rows: {total['extra']:,}")
    if total["columns"]:
        print("  mismatched values by column:")
        for column, count in total["columns"].most_common():
            print(f"    {column:16} {count:,}")
        for player, game, ply, column, spike_value, value in total["examples"]:
            where = f"{player} {game} ply {ply}"
            print(f"    e.g. {where}: {column} spike={spike_value!r} got={value!r}")
    ok = not (total["missing"] or total["extra"] or total["columns"])
    print("PASS: production enrichment reproduces the spike table" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
