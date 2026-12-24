"""Throwaway spike S3, step 3: score every kept position at every grid rating.

For each validation player, each scored position (see positions.py), and each
self rating on the grid (600 to 2600 in steps of 50, 41 points), this stores
the log-probability Maia-3 gives the move the player actually played, as a
table with one row per position and one column per rating.

That table is all the estimator needs. Maia is deterministic, so every later
estimate (overall, per category, bootstrap resamples, split halves, with or
without decided positions, the coarser 21- and 9-point grids, which are
subsets of this one) is a choice of rows and columns, a column sum, and the
best column. No estimate ever reruns the model.

Run layout, from the S2 and S3 step 0 measurements: separate processes with
one ONNX Runtime thread each, batch 64; each process takes one player at a
time. Each player's table is written to its own file, and a rerun skips
players whose file exists, so an interrupted run resumes where it stopped.

    python scripts/spikes/s3_estimator/score.py --size 5m
    python scripts/spikes/s3_estimator/score.py --size 23m --players 100
    python scripts/spikes/s3_estimator/score.py --size 5m --players 30 --opponent 1500
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "s2_maia"))
sys.path.insert(0, str(HERE))

from positions import accepted_players, chosen_games, table_path, walk  # noqa: E402


def _load_s2_inputs():
    """S2's Maia-3 input builder. Loaded by path: S2 and S3 both have a
    positions.py, so a plain import would find this folder's."""
    spec = importlib.util.spec_from_file_location(
        "s2_positions", HERE.parent / "s2_maia" / "positions.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["s2_positions"] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module.Position, module.build_inputs


REPO = HERE.parents[2]
GRID = np.arange(600, 2601, 50, dtype=np.int64)  # 41 self ratings
BATCH = 64
SCORES = REPO / "data" / "processed" / "s3_scores"

_worker: dict = {}

# Measured total rates with 8 one-thread processes (S3 step 0), for --dry-run.
EIGHT_PROCESS_RATE = {"5m": 2211, "23m": 872}


def scored_counts(perf: str) -> dict[str, int]:
    """Scored positions per player, from the step 2 table (run positions.py first)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(table_path(perf), columns=["player", "scored"])
    kept = table.filter(pc.field("scored"))
    counts = kept.group_by("player").aggregate([("scored", "count")])
    return dict(zip(counts["player"].to_pylist(), counts["scored_count"].to_pylist(), strict=True))


def out_path(perf: str, size: str, opponent: str, player: str) -> Path:
    return SCORES / perf / f"{size}_opp-{opponent}" / f"{player}.npz"


def subset(players: dict[str, dict], n: int | None) -> list[str]:
    """The same number of players from every band (n divided by the number of
    bands, rounded up), in a fixed pseudo-random order, so a subset run covers
    the whole rating range. A larger subset contains every smaller one."""
    names = sorted(players, key=lambda u: hashlib.sha256(u.encode()).hexdigest())
    if n is None or n >= len(names):
        return names
    bands = sorted({players[u]["band"] for u in names})
    per_band = -(-n // len(bands))  # ceiling division
    picked = []
    for band in bands:
        picked += [u for u in names if players[u]["band"] == band][:per_band]
    return picked


def init_worker(size: str) -> None:
    import torch

    torch.set_num_threads(1)  # torch is only used by Maia-3's tokenizer here
    from maia_models import load_onnx_session, model_config

    _worker["session"] = load_onnx_session(size, threads=1)
    _worker["cfg"] = model_config(size)
    _worker["Position"], _worker["build_inputs"] = _load_s2_inputs()


def log_probs(tokens, opponent_elo, legal_mask, played) -> np.ndarray:
    """[positions, grid] log-probability of the played move among legal moves."""
    session = _worker["session"]
    rows = np.arange(len(played))
    out = np.empty((len(played), len(GRID)), dtype=np.float32)
    for column, elo in enumerate(GRID):
        for i in range(0, len(played), BATCH):
            batch = slice(i, i + BATCH)
            (logits,) = session.run(
                ["move_logits"],
                {
                    "tokens": tokens[batch],
                    "self_elo": np.full(len(played[batch]), elo, dtype=np.int64),
                    "opponent_elo": opponent_elo[batch],
                },
            )
            masked = np.where(legal_mask[batch], logits.astype(np.float64), -np.inf)
            top = masked.max(axis=1, keepdims=True)
            log_total = np.log(np.exp(masked - top).sum(axis=1)) + top[:, 0]
            out[batch, column] = masked[rows[: len(played[batch])], played[batch]] - log_total
    return out


def score_player(job: tuple[str, str, str, str, dict]) -> tuple[str, int, float]:
    perf, size, opponent, player, record = job
    start = time.perf_counter()
    Position, build_inputs = _worker["Position"], _worker["build_inputs"]
    kept, game_ids, plies = [], [], []
    for game in chosen_games(perf, player, record["game_ids"]):
        for tagged, history in walk(game, player):
            if not tagged.scored:
                continue
            kept.append(
                Position(
                    game_id=tagged.game_id,
                    ply=tagged.ply,
                    history_fens=history,
                    played_uci=tagged.played_uci,
                    self_elo=tagged.self_elo,
                    opponent_elo=tagged.opponent_elo if opponent == "real" else int(opponent),
                )
            )
            game_ids.append(tagged.game_id)
            plies.append(tagged.ply)
    inputs = build_inputs(kept, _worker["cfg"], use_history=True)
    table = log_probs(inputs.tokens, inputs.opponent_elo, inputs.legal_mask, inputs.played_index)

    out = out_path(perf, size, opponent, player)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, game_id=np.array(game_ids), ply=np.array(plies), grid=GRID, logp=table)
    tmp.replace(out)  # atomic, so a crash never leaves a half-written table
    return player, len(kept), time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--perf", default="blitz", choices=["blitz", "rapid"])
    parser.add_argument("--size", required=True, choices=["5m", "23m"])
    parser.add_argument("--players", type=int, default=None, help="subset size, spread by band")
    parser.add_argument("--opponent", default="real", help="'real' or a fixed rating")
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="print the work and time only")
    args = parser.parse_args()

    players = accepted_players(args.perf)
    chosen = subset(players, args.players)
    todo = [
        (args.perf, args.size, args.opponent, u, players[u])
        for u in chosen
        if not out_path(args.perf, args.size, args.opponent, u).exists()
    ]
    print(f"{len(chosen)} players chosen, {len(todo)} still to score", flush=True)
    if not todo:
        return
    scored = scored_counts(args.perf)
    missing = [job[3] for job in todo if job[3] not in scored]
    if missing:
        print(f"  {len(missing)} players are not in the position table; run positions.py")
    total_positions = max(sum(scored.get(job[3], 0) for job in todo), 1)
    hours = total_positions * len(GRID) / EIGHT_PROCESS_RATE[args.size] / 3600
    print(
        f"  {total_positions:,} positions x {len(GRID)} ratings, "
        f"about {hours:.1f} h at 8 processes (step 0 rate)",
        flush=True,
    )
    if args.dry_run:
        return

    started = time.time()
    print(f"  {clock()} starting {args.processes} processes (loading the model)", flush=True)
    ctx = mp.get_context("spawn")
    done_positions = 0
    with ctx.Pool(args.processes, initializer=init_worker, initargs=(args.size,)) as pool:
        for done, (player, n, seconds) in enumerate(pool.imap_unordered(score_player, todo), 1):
            done_positions += n
            elapsed = time.time() - started
            # Players run 8 at a time, so the rate settles after the first round.
            left = max(total_positions - done_positions, 0) * elapsed / done_positions
            print(
                f"  {clock()} {done}/{len(todo)} players ({done_positions / total_positions:.0%} "
                f"of positions)  {player}: {n} positions in {seconds / 60:.1f} min  "
                f"elapsed {hms(elapsed)}, about {hms(left)} left",
                flush=True,
            )
    print(f"  {clock()} finished in {hms(time.time() - started)}", flush=True)


def clock() -> str:
    return time.strftime("%H:%M")


def hms(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}h{rest // 60:02d}m"


if __name__ == "__main__":
    main()
