"""Throwaway spike S3, step 0: total Maia-3 throughput when several ONNX
Runtime processes run at once.

S2 found that threads inside one process scale poorly (at most 2.2 times
faster with 8 threads). The likely better layout is many 1-thread processes,
but processes share memory bandwidth and caches, so that has to be measured,
not assumed. This sets the process count for the S3 scoring run.

Method:
- Each process loads its own ONNX session (1 intra-op thread, batch 64, the
  best setting in S2) and scores the same saved S2 benchmark positions.
- Each process runs one untimed warm-up batch, then waits at a barrier so all
  processes start timing together.
- Total throughput is all evaluations from all processes divided by the wall
  time from the first start to the last finish. A process that finishes early
  does not inflate the number.

    python scripts/spikes/s3_estimator/throughput.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "s2_maia"))

INPUTS = REPO / "data" / "processed" / "s2_bench_inputs.npz"
OUT = REPO / "data" / "processed" / "s3_throughput.json"

SIZES = ["5m", "23m"]
PROCESS_COUNTS = [1, 4, 8]
BATCH = 64
PASSES = 3  # passes over the 4,096 saved positions per process


def worker(size: str, barrier, results) -> None:
    from maia_models import load_onnx_session

    data = np.load(INPUTS)
    tokens, self_elo, opp_elo = data["tokens"], data["self_elo"], data["opponent_elo"]
    session = load_onnx_session(size, threads=1)

    def run(i: int) -> None:
        session.run(
            ["move_logits"],
            {
                "tokens": tokens[i : i + BATCH],
                "self_elo": self_elo[i : i + BATCH],
                "opponent_elo": opp_elo[i : i + BATCH],
            },
        )

    run(0)  # warm-up, not timed
    barrier.wait()
    start = time.time()  # wall clock: comparable across processes
    for _ in range(PASSES):
        for i in range(0, len(tokens), BATCH):
            run(i)
    results.put((start, time.time(), PASSES * len(tokens)))


def measure(size: str, processes: int) -> dict:
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(processes)
    results = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(size, barrier, results)) for _ in range(processes)]
    for proc in procs:
        proc.start()
    rows = [results.get() for _ in procs]
    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise SystemExit(f"a worker process failed (exit code {proc.exitcode})")

    wall = max(end for _, end, _ in rows) - min(start for start, _, _ in rows)
    evals = sum(n for _, _, n in rows)
    per_process = [n / (end - start) for start, end, n in rows]
    return {
        "size": size,
        "processes": processes,
        "total_evals_per_second": evals / wall,
        "slowest_process_evals_per_second": min(per_process),
        "fastest_process_evals_per_second": max(per_process),
        "wall_seconds": wall,
    }


def main() -> None:
    report = []
    for size in SIZES:
        base = None
        for processes in PROCESS_COUNTS:
            row = measure(size, processes)
            base = base or row["total_evals_per_second"]
            row["speedup_vs_1"] = row["total_evals_per_second"] / base
            report.append(row)
            print(
                f"  {size:3} {processes:2} processes: "
                f"{row['total_evals_per_second']:7.0f} evals/s total, "
                f"{row['speedup_vs_1']:.1f}x vs 1, "
                f"per process {row['slowest_process_evals_per_second']:.0f} to "
                f"{row['fastest_process_evals_per_second']:.0f}",
                flush=True,
            )
    OUT.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
