"""Throwaway spike S2: Maia-3 speed and memory on CPU, PyTorch against ONNX
Runtime, for the 5M and 23M models.

Timing rules (fixed before results):
- Every run scores the same positions, recomputed from scratch.
- The first batch is a warm-up and is not timed.
- Thread counts are fixed and equal across runtimes. Phase A compares the
  runtimes at 1 thread over batch sizes; phase B sweeps thread counts for both
  runtimes at each one's best batch size from phase A.
- Each setting runs in its own process, so peak memory is that setting's alone
  (the ONNX process never imports PyTorch). Each is repeated and the median kept.
- Run on an otherwise idle machine.

One "evaluation" is one position scored at one rating (one row of a batch).
Tokenizing a position is timed separately: it happens once per position, and
the same tokens are reused for every rating on the grid.

    python scripts/spikes/s2_maia/benchmark.py
"""

from __future__ import annotations

import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
INPUTS = REPO / "data" / "processed" / "s2_bench_inputs.npz"
OUT = REPO / "data" / "processed" / "s2_benchmark.json"

SIZES = ["5m", "23m"]
RUNTIMES = ["torch", "onnx"]
BATCHES = [1, 64, 512, 1024]
THREADS = [1, 2, 4, 8, 14]
N_POSITIONS = 4096
REPEATS = 3
GRIDS = [9, 21, 41]


def prepare_inputs() -> dict:
    """Tokenize once and save, so every child process times only the model."""
    sys.path.insert(0, str(HERE))
    from maia_models import model_config
    from positions import build_inputs, load_positions, sample

    positions, games = load_positions()
    chosen = sample(positions, N_POSITIONS, seed=1)
    start = time.perf_counter()
    inputs = build_inputs(chosen, model_config("5m"), use_history=True)
    tokenize_seconds = time.perf_counter() - start
    np.savez(
        INPUTS,
        tokens=inputs.tokens,
        self_elo=np.array([p.self_elo for p in chosen], dtype=np.int64),
        opponent_elo=inputs.opponent_elo,
    )
    return {
        "games": games,
        "report_positions": len(positions),
        "tokenize_positions_per_second": len(chosen) / tokenize_seconds,
    }


def child(runtime: str, size: str, batch: int, threads: int) -> None:
    """Runs in its own process; prints one JSON line."""
    data = np.load(INPUTS)
    tokens, self_elo, opp_elo = data["tokens"], data["self_elo"], data["opponent_elo"]
    sys.path.insert(0, str(HERE))
    load_start = time.perf_counter()
    if runtime == "torch":
        import torch

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        from maia_models import load_torch_model

        model = load_torch_model(size)

        def run(i: int) -> None:
            with torch.inference_mode():
                model(
                    torch.from_numpy(tokens[i : i + batch]),
                    torch.from_numpy(self_elo[i : i + batch]),
                    torch.from_numpy(opp_elo[i : i + batch]),
                )
    else:
        from maia_models import load_onnx_session

        session = load_onnx_session(size, threads=threads)

        def run(i: int) -> None:
            session.run(
                ["move_logits"],
                {
                    "tokens": tokens[i : i + batch],
                    "self_elo": self_elo[i : i + batch],
                    "opponent_elo": opp_elo[i : i + batch],
                },
            )

    load_seconds = time.perf_counter() - load_start
    run(0)  # warm-up, not timed
    rates = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for i in range(0, len(tokens), batch):
            run(i)
        rates.append(len(tokens) / (time.perf_counter() - start))
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # bytes on macOS
    print(
        json.dumps(
            {
                "runtime": runtime,
                "size": size,
                "batch": batch,
                "threads": threads,
                "evals_per_second": statistics.median(rates),
                "repeat_spread": (max(rates) - min(rates)) / statistics.median(rates),
                "load_seconds": load_seconds,
                "peak_rss_mb": peak_mb,
            }
        )
    )


def measure(runtime: str, size: str, batch: int, threads: int) -> dict:
    args = [sys.executable, __file__, "--child", runtime, size, str(batch), str(threads)]
    out = subprocess.run(args, capture_output=True, text=True, check=True)  # noqa: S603
    result = json.loads(out.stdout.strip().splitlines()[-1])
    print(
        f"  {runtime:5} {size:3} batch {batch:4} threads {threads:2}: "
        f"{result['evals_per_second']:9.1f} evals/s, peak {result['peak_rss_mb']:6.0f} MB, "
        f"spread {result['repeat_spread']:.1%}",
        flush=True,
    )
    return result


def main() -> None:
    meta = prepare_inputs()
    print(f"prepared {N_POSITIONS} positions; {json.dumps(meta)}", flush=True)

    print("Phase A: 1 thread, batch sizes", flush=True)
    phase_a = [measure(r, s, b, 1) for s in SIZES for r in RUNTIMES for b in BATCHES]

    print("Phase B: thread sweep at each runtime and size's best batch", flush=True)
    phase_b = []
    for size in SIZES:
        for runtime in RUNTIMES:
            rows = [r for r in phase_a if r["runtime"] == runtime and r["size"] == size]
            best = max(rows, key=lambda r: r["evals_per_second"])
            phase_b.append(best)
            for threads in THREADS[1:]:
                phase_b.append(measure(runtime, size, best["batch"], threads))

    grid_cost = []
    tokenize_seconds = meta["report_positions"] / meta["tokenize_positions_per_second"]
    for size in SIZES:
        for runtime in RUNTIMES:
            for threads in THREADS:
                row = next(
                    r
                    for r in phase_b
                    if r["runtime"] == runtime and r["size"] == size and r["threads"] == threads
                )
                for grid in GRIDS:
                    evals = meta["report_positions"] * grid
                    grid_cost.append(
                        {
                            "runtime": runtime,
                            "size": size,
                            "threads": threads,
                            "batch": row["batch"],
                            "grid": grid,
                            "evaluations": evals,
                            "minutes": (evals / row["evals_per_second"] + tokenize_seconds) / 60,
                        }
                    )

    report = {"meta": meta, "phase_a": phase_a, "phase_b": phase_b, "grid": grid_cost}
    OUT.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        main()
