"""Throwaway spike S3, step 3b: rating norms for the per-category gaps.

A category's gap is the player's Maia estimate on that category's moves minus
their estimate on the rest of their moves. S3 found the typical gap depends on
rating (the opening sits below a player's own level for most players under
2000), so a raw gap mostly describes the typical player at that rating. A
norm curve gives the typical gap at each rating; a player's gap compared with
the norm is what is specific to them.

Two samples, kept apart:
- fit set: the players fetched for the norms (batch "norms-1"), 5M only.
- test set: the 301 S3 validation players, never used to fit a curve.

For each category (the three phases and the six endgame types) several
candidate curves of gap against mean Lichess rating are fitted on the fit set
by least squares, and each is scored by its mean absolute error predicting the
test set's gaps. The curve with the lowest error becomes that category's norm.
The constant curve is one candidate: if it wins, rating does not matter for
that category. A reference row predicts a gap of zero (no norm at all) and is
reported for comparison, never chosen.

A player enters a category's fit or test only with at least MIN_POSITIONS
positions in it. Estimates on a grid edge enter at the edge value, as in the
rest of S3, and are counted.

For each test player and category the script then reports two numbers, each
with a 90% range from 1,000 resamples of whole games:
- the raw estimate on the category's moves
- the gap compared with the norm for their rating (gap minus norm; the norm is
  held fixed, its own uncertainty is small next to a player's)
Players outside the measured range (800 to 2200) get no norm comparison. It
also records which phase is lowest by each number, listing every phase when
several tie on the 50-point grid. Endgame types are computed but not ranked.

Writes data/processed/s3_norms/curves.json, players.json and norms.png.
Runs on whatever norms players are scored so far, and says how many.

    python scripts/spikes/s3_estimator/norms.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import (  # noqa: E402
    ENDGAME_TYPES,
    MIN_POSITIONS,
    PHASES,
    bootstrap,
    category_masks,
    estimate,
    interval,
    per_game_sums,
    player_table,
    scored_positions,
)
from fetch import BANDS, BATCH  # noqa: E402
from positions import accepted_players  # noqa: E402
from score import GRID, out_path  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "data" / "processed" / "s3_norms"
PERF, SIZE = "blitz", "5m"
CATEGORIES = PHASES + tuple(f"endgame: {kind}" for kind in ENDGAME_TYPES)
MEASURED = (BANDS[0][0], BANDS[-1][1])  # 800 to 2200
MIN_PLAYERS = 20  # per category, in each of the fit and test sets
NORM_TABLE = range(MEASURED[0], MEASURED[1] + 1, 50)

Predictor = Callable[[np.ndarray], np.ndarray]


# Candidate curves. Each takes the fit set's ratings and gaps and returns a
# function from ratings to predicted gaps.


def constant(x: np.ndarray, y: np.ndarray) -> Predictor:
    mean = float(y.mean())
    return lambda q: np.full(len(q), mean)


def polynomial(degree: int):
    def fit(x: np.ndarray, y: np.ndarray) -> Predictor:
        # Centred and scaled so the quadratic's terms are of similar size.
        coefficients = np.polyfit((x - 1500) / 100, y, degree)
        return lambda q: np.polyval(coefficients, (np.asarray(q) - 1500) / 100)

    return fit


def band_means(x: np.ndarray, y: np.ndarray) -> Predictor:
    edges = [lo for lo, _ in BANDS[1:]]
    bands = np.digitize(x, edges)
    means = np.array(
        [y[bands == b].mean() if (bands == b).any() else y.mean() for b in range(len(BANDS))]
    )
    return lambda q: means[np.digitize(q, edges)]


def local_average(width: float):
    """A weighted mean of the fit set's gaps, weighted by a normal curve of the
    rating distance, so nearby players count most."""

    def fit(x: np.ndarray, y: np.ndarray) -> Predictor:
        def predict(q: np.ndarray) -> np.ndarray:
            weights = np.exp(-0.5 * ((np.asarray(q)[:, None] - x[None, :]) / width) ** 2)
            return (weights @ y) / weights.sum(axis=1)

        return predict

    return fit


CANDIDATES = {
    "constant": constant,
    "line": polynomial(1),
    "quadratic": polynomial(2),
    "band means": band_means,
    "local average, width 100": local_average(100),
    "local average, width 200": local_average(200),
}


def masks_with_rest(joined) -> dict[str, np.ndarray]:
    """Each category's mask followed by the mask of the player's other moves."""
    base = category_masks(joined)
    masks = {}
    for category in CATEGORIES:
        masks[category] = base[category]
        masks[f"rest: {category}"] = ~base[category]
    return masks


def player_record(player: str, record: dict, positions, with_ranges: bool) -> dict:
    logp, joined = player_table(PERF, SIZE, player, positions)
    masks = masks_with_rest(joined)
    found = {
        "player": player,
        "batch": record.get("batch"),
        "band": record["band"],
        "rating": record["real_rating"],
        "categories": {},
    }
    resampled = None
    if with_ranges:
        resampled = bootstrap(per_game_sums(logp, joined["game_id"].to_numpy(), masks), player)
    for i, category in enumerate(CATEGORIES):
        mask = masks[category]
        entry = {"positions": int(mask.sum())}
        found["categories"][category] = entry
        if entry["positions"] < MIN_POSITIONS:
            entry["not_enough_data"] = True
            continue
        own, rest = estimate(logp[mask], GRID), estimate(logp[~mask], GRID)
        entry |= {
            "estimate": own.rating,
            "estimate_label": own.label(),
            "rest": rest.rating,
            "gap": own.rating - rest.rating,
            "on_grid_edge": bool(own.capped or rest.capped),
        }
        if resampled is not None:
            lo, hi, _ = interval(resampled[:, 2 * i])
            gap_lo, gap_hi, _ = interval(resampled[:, 2 * i] - resampled[:, 2 * i + 1])
            entry |= {"estimate_range": [lo, hi], "gap_range": [gap_lo, gap_hi]}
    return found


def load_players() -> tuple[list[dict], list[dict], int]:
    """(fit set, test set, norms players fetched). Only players with a 5M
    score file are loaded, so a partial scoring run gives a partial fit set."""
    players = accepted_players(PERF)
    positions = scored_positions(PERF)
    fit, test = [], []
    for player, record in sorted(players.items()):
        if not out_path(PERF, SIZE, "real", player).exists():
            continue
        if record.get("batch") == BATCH:
            fit.append(player_record(player, record, positions[player], with_ranges=False))
        elif "batch" not in record:
            test.append(player_record(player, record, positions[player], with_ranges=True))
    fetched = sum(1 for r in players.values() if r.get("batch") == BATCH)
    return fit, test, fetched


def gaps(rows: list[dict], category: str) -> tuple[np.ndarray, np.ndarray]:
    kept = [r for r in rows if "gap" in r["categories"][category]]
    x = np.array([r["rating"] for r in kept], dtype=np.float64)
    y = np.array([r["categories"][category]["gap"] for r in kept], dtype=np.float64)
    return x, y


def fit_curves(fit: list[dict], test: list[dict]) -> tuple[dict, dict[str, Predictor]]:
    curves, chosen = {}, {}
    for category in CATEGORIES:
        x_fit, y_fit = gaps(fit, category)
        x_test, y_test = gaps(test, category)
        row = {"fit_players": len(x_fit), "test_players": len(x_test)}
        curves[category] = row
        if min(len(x_fit), len(x_test)) < MIN_PLAYERS:
            row["not_enough_players"] = True
            continue
        predictors = {name: make(x_fit, y_fit) for name, make in CANDIDATES.items()}
        errors = {
            name: float(np.abs(y_test - predict(x_test)).mean())
            for name, predict in predictors.items()
        }
        best = min(errors, key=errors.get)
        chosen[category] = predictors[best]
        row |= {
            "held_out_mae": {name: round(e, 1) for name, e in errors.items()},
            "reference_zero_mae": round(float(np.abs(y_test).mean()), 1),
            "chosen": best,
            "norm": {
                rating: round(float(v), 1)
                for rating, v in zip(
                    NORM_TABLE, predictors[best](np.array(NORM_TABLE)), strict=True
                )
            },
            "fit_on_grid_edge": sum(
                r["categories"][category].get("on_grid_edge", False) for r in fit
            ),
        }
    return curves, chosen


def lowest(values: dict[str, float]) -> list[str]:
    """Every phase sharing the lowest value; ties are common on a 50-point grid."""
    if not values:
        return []
    low = min(values.values())
    return [phase for phase, v in values.items() if v == low]


def compare_with_norms(test: list[dict], chosen: dict[str, Predictor]) -> None:
    for row in test:
        in_range = MEASURED[0] <= row["rating"] <= MEASURED[1]
        row["in_measured_range"] = in_range
        for category, entry in row["categories"].items():
            if "gap" not in entry or category not in chosen or not in_range:
                continue
            norm = float(chosen[category](np.array([row["rating"]]))[0])
            entry["norm"] = round(norm, 1)
            entry["versus_norm"] = round(entry["gap"] - norm, 1)
            entry["versus_norm_range"] = [round(v - norm, 1) for v in entry["gap_range"]]
        phases = {p: row["categories"][p] for p in PHASES}
        row["lowest_phase_raw"] = lowest(
            {p: e["estimate"] for p, e in phases.items() if "estimate" in e}
        )
        row["lowest_phase_versus_norm"] = lowest(
            {p: e["versus_norm"] for p, e in phases.items() if "versus_norm" in e}
        )


def print_summary(curves: dict, test: list[dict], fit_count: int, fetched: int) -> None:
    print(f"fit set: {fit_count} of {fetched} norms players scored; test set: {len(test)}")
    print("\nheld-out mean absolute error of the gap, per candidate curve")
    names = list(CANDIDATES)
    print(f"  {'category':24}" + "".join(f"{n[:14]:>15}" for n in names) + f"{'zero':>8}  chosen")
    for category, row in curves.items():
        if row.get("not_enough_players"):
            counts = f"{row['fit_players']} fit, {row['test_players']} test"
            print(f"  {category:24}not enough players ({counts})")
            continue
        maes = "".join(f"{row['held_out_mae'][n]:>15}" for n in names)
        print(f"  {category:24}{maes}{row['reference_zero_mae']:>8}  {row['chosen']}")

    print("\nnorm (typical gap) at selected ratings")
    shown = (800, 1200, 1600, 2000, 2200)
    print(f"  {'category':24}" + "".join(f"{r:>8}" for r in shown))
    for category, row in curves.items():
        if "norm" in row:
            print(f"  {category:24}" + "".join(f"{row['norm'][r]:>8}" for r in shown))

    print("\nlowest phase among the test players (ties counted as 'tie')")
    for key, label in (
        ("lowest_phase_raw", "raw estimate"),
        ("lowest_phase_versus_norm", "versus norm"),
    ):
        counts = Counter(r[key][0] if len(r[key]) == 1 else "tie" for r in test if r[key])
        print(f"  {label:14}" + "  ".join(f"{k} {v}" for k, v in sorted(counts.items())))

    print("\nmedian range half-width among the test players")
    for category in PHASES:
        entries = [r["categories"][category] for r in test]
        raw = [
            (e["estimate_range"][1] - e["estimate_range"][0]) / 2
            for e in entries
            if "estimate_range" in e
        ]
        versus = [
            (e["versus_norm_range"][1] - e["versus_norm_range"][0]) / 2
            for e in entries
            if "versus_norm_range" in e
        ]
        if raw and versus:
            widths = f"raw estimate +-{np.median(raw):.0f}   versus norm +-{np.median(versus):.0f}"
            print(f"  {category:12} {widths}")


def plot(fit: list[dict], test: list[dict], curves: dict, chosen: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(13, 12), sharex=True)
    line = np.arange(MEASURED[0], MEASURED[1] + 1, 10)
    for ax, category in zip(axes.flat, CATEGORIES, strict=True):
        x_fit, y_fit = gaps(fit, category)
        x_test, y_test = gaps(test, category)
        ax.axhline(0, color="#52514e", linewidth=0.8)
        ax.scatter(x_fit, y_fit, s=8, color="#b5b4ad", alpha=0.6, label="fit set (norms-1)")
        ax.scatter(x_test, y_test, s=10, color="#2a78d6", alpha=0.7, label="test set (S3)")
        title = category
        if category in chosen:
            ax.plot(line, chosen[category](line), color="#eb6834", linewidth=2, label="chosen norm")
            title += f"  ({curves[category]['chosen']})"
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("mean Lichess rating over the 200 games")
    for ax in axes[:, 0]:
        ax.set_ylabel("gap: category minus rest of moves")
    axes.flat[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    fit, test, fetched = load_players()
    curves, chosen = fit_curves(fit, test)
    compare_with_norms(test, chosen)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"fit_players": len(fit), "norms_players_fetched": fetched, "test_players": len(test)}
    (OUT / "curves.json").write_text(json.dumps({"meta": meta, "curves": curves}, indent=1))
    (OUT / "players.json").write_text(json.dumps(test, indent=1))
    print_summary(curves, test, len(fit), fetched)
    plot(fit, test, curves, chosen, OUT / "norms.png")
    print(f"\nwrote {OUT / 'curves.json'}, {OUT / 'players.json'} and {OUT / 'norms.png'}")


if __name__ == "__main__":
    main()
