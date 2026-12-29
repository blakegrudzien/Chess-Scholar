"""Throwaway spike S3, step 4a: overall rating estimates and their error.

For every validation player, every scored run (model size, time control) and
every grid (41, 21 and 9 points), the overall estimate is the grid rating
whose column of log-probabilities has the largest sum over all the player's
scored positions: the maximum-likelihood rating. Decided positions are
included here; step 4d reports the estimate without them.

An estimate on the grid's first or last point is capped: the best fit may lie
beyond the grid, so it is reported as "<600" or ">2600" rather than as a
number. Capped estimates still enter the error figures at the edge value,
which understates their error, so each summary row also counts them.

Reported per run and grid:
- mean absolute error against the real rating (the gate bar is 150 or less)
- signed mean error per band: positive means the estimate is too high. A
  pattern of positive errors in low bands and negative errors in high bands
  means estimates are squashed toward the middle, which the overall mean
  absolute error hides.

Writes data/processed/s3_analysis/overall.json (one row per player, run and
grid) and overall.png (estimate against real rating, 41-point grid).

    python scripts/spikes/s3_estimator/analyze.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch import BANDS  # noqa: E402
from positions import accepted_players  # noqa: E402
from score import GRID, out_path  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "data" / "processed" / "s3_analysis"
GATE_MAE = 150

# Coarser grids are every second and every fifth point of the 41-point grid:
# 600 to 2600 in steps of 100 and of 250.
GRIDS = {41: slice(None), 21: slice(None, None, 2), 9: slice(None, None, 5)}
RUNS = [("blitz", "5m"), ("blitz", "23m"), ("rapid", "5m"), ("rapid", "23m")]


@dataclass
class Estimate:
    rating: int
    capped: str | None  # "below" or "above" when the best fit is a grid edge

    def label(self) -> str:
        if self.capped == "below":
            return f"<{self.rating}"
        if self.capped == "above":
            return f">{self.rating}"
        return str(self.rating)


def estimate(logp: np.ndarray, grid: np.ndarray) -> Estimate:
    """Maximum-likelihood rating from a [positions, grid] log-probability table."""
    totals = logp.sum(axis=0, dtype=np.float64)  # float64: thousands of small terms
    best = int(totals.argmax())
    capped = "below" if best == 0 else "above" if best == len(grid) - 1 else None
    return Estimate(int(grid[best]), capped)


@dataclass
class Row:
    player: str
    perf: str
    size: str
    grid_points: int
    band: int
    real_rating: float
    estimate: int
    capped: str | None
    positions: int

    @property
    def error(self) -> float:
        return self.estimate - self.real_rating


def overall_rows() -> list[Row]:
    rows = []
    for perf, size in RUNS:
        for player, record in accepted_players(perf).items():
            path = out_path(perf, size, "real", player)
            if not path.exists():
                continue
            logp = np.load(path)["logp"]
            for points, columns in GRIDS.items():
                found = estimate(logp[:, columns], GRID[columns])
                rows.append(
                    Row(
                        player=player,
                        perf=perf,
                        size=size,
                        grid_points=points,
                        band=record["band"],
                        real_rating=record["real_rating"],
                        estimate=found.rating,
                        capped=found.capped,
                        positions=len(logp),
                    )
                )
    return rows


def band_label(band: int) -> str:
    lo, hi = BANDS[band]
    return f"{lo}-{hi}"


def summarize(rows: list[Row]) -> None:
    for perf, size in RUNS:
        for points in GRIDS:
            group = [r for r in rows if (r.perf, r.size, r.grid_points) == (perf, size, points)]
            if not group:
                continue
            mae = float(np.mean([abs(r.error) for r in group]))
            capped = sum(r.capped is not None for r in group)
            verdict = "meets" if mae <= GATE_MAE else "misses"
            print(
                f"{perf} {size} {points:2}-point grid: {len(group)} players, "
                f"mean absolute error {mae:.0f} ({verdict} the {GATE_MAE} bar), {capped} capped"
            )
            for band in range(len(BANDS)):
                in_band = [r for r in group if r.band == band]
                if not in_band:
                    continue
                signed = np.mean([r.error for r in in_band])
                absolute = np.mean([abs(r.error) for r in in_band])
                print(
                    f"    {band_label(band):9}  n={len(in_band):2}  "
                    f"signed {signed:+5.0f}  absolute {absolute:4.0f}"
                )


def plot(rows: list[Row], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharex=True, sharey=True)
    for ax, (perf, size) in zip(axes.flat, RUNS, strict=True):
        group = [r for r in rows if (r.perf, r.size, r.grid_points) == (perf, size, 41)]
        ax.plot([600, 2600], [600, 2600], color="grey", linewidth=1, label="estimate = real")
        ax.scatter([r.real_rating for r in group], [r.estimate for r in group], s=10)
        ax.set_title(f"{perf}, Maia-3 {size.upper()} ({len(group)} players)")
        ax.set_xlabel("real rating (mean over the 200 games)")
        ax.set_ylabel("estimated rating (41-point grid)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    rows = overall_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    records = [asdict(r) | {"error": round(r.error, 1)} for r in rows]
    (OUT / "overall.json").write_text(json.dumps(records, indent=1))
    summarize(rows)
    plot(rows, OUT / "overall.png")
    print(f"wrote {OUT / 'overall.json'} and {OUT / 'overall.png'}")


if __name__ == "__main__":
    main()
