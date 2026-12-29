"""Throwaway spike S3, step 4: the analysis of the scored tables.

Every part uses the S3 validation sample only (see s3_sample): 301 blitz and
35 rapid players.

Part a: overall rating estimates and their error.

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

Part b: per-category estimates and split-half reliability (41-point grid).

Categories are the three phases and, within the endgame, the endgame types.
Each player's 200 games are split into two random halves (fixed seed). For
each category where the player has at least 300 scored positions, two
numbers are computed in each half:
- raw: the category's estimate.
- gap: the category's estimate minus the same half's overall estimate. This
  is what the scorecard ranks, so it is the gate: categories pass when the
  gap estimates of the two halves correlate at 0.7 or more across players.
Raw estimates correlate highly even when a category adds nothing beyond the
player's overall strength, because players range from 800 to 2200; reporting
both shows how much of the raw figure is overall strength alone.

The bar applies to the half-length correlation (each half has 100 games). The
full-length figure (Spearman-Brown: 2r / (1 + r), the expected correlation
between two sets of 200 games) is printed for information only.

Writes categories.json (every player's full-sample category estimates, with
the number of positions behind each) and reliability.json.

Part c: 90% bootstrap intervals and the "Not enough data" rate (41-point grid).

Each of 1,000 resamples draws the player's games with replacement, whole
games at a time: positions within a game share the player's form, the
opening and the clock, so resampling single positions would treat them as
independent and make intervals too narrow. Each resample re-estimates every
category, and the gap is taken within the same resample. The interval is the
5th to 95th percentile of the resampled estimates.

A category shows "Not enough data" for a player when it has fewer than 300
positions or its interval is wider than plus or minus 150. The precision gate
(decided before results): most core categories (the three phases) have a
median interval no wider than plus or minus 150 at 200 games.

Writes intervals.json (one row per player, run and category).

Part d: checks on what drives the estimates (41-point grid).
- Position filters: the overall estimate's bias and error with decided
  positions removed, with the first 20 plies removed (moves past the named
  opening line can still be memorized preparation), and with both removed.
  Comparing rapid with blitz on the same rows shows whether the estimator,
  from a model trained on blitz, transfers. The two groups share no players.
- Gap definitions: split-half reliability of each category's gap measured
  against the player's overall estimate (which contains the category itself)
  and against the rest of the player's moves (which does not).
- Opening from ply 20: the opening gap's reliability without the first 20
  plies. If the opening is reliable only because of memorized early moves,
  this drops well below the full opening's figure.
- Opponent test: the same players scored with the opponent's rating fixed at
  1500 instead of the real one. If the estimate mostly copies the opponent's
  rating, the fixed-opponent estimates bunch up around one value and stop
  tracking the real rating.

Writes checks.json.

Part e: offset calibration (41-point grid).

The estimates are too high by a roughly constant amount at every rating
(slope near 1), so one offset per model corrects them: the median error of
the blitz players, which minimizes mean absolute error, the yardstick here.
The corrected error is reported three ways, because an offset measured on the
players it was fitted to rewards it for fitting their noise:
- in-sample: fitted and measured on the same blitz players (optimistic).
- cross-validated: blitz players split into 10 folds, balanced by band; each
  fold is corrected by an offset fitted on the other nine.
- rapid: the blitz offset applied to the rapid players, who share no players
  or time control with the fit.

Writes calibration.json.

    python scripts/spikes/s3_estimator/analyze.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch import BANDS, SEED  # noqa: E402
from positions import accepted_players, table_path  # noqa: E402
from score import GRID, out_path  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "data" / "processed" / "s3_analysis"
GATE_MAE = 150
GATE_RELIABILITY = 0.7
MIN_POSITIONS = 300
RESAMPLES = 1000
HALF_WIDTH_LIMIT = 150
PHASES = ("opening", "middlegame", "endgame")
ENDGAME_TYPES = ("pawn", "rook", "minor", "queen", "rook_and_minor", "other")

# Coarser grids are every second and every fifth point of the 41-point grid:
# 600 to 2600 in steps of 100 and of 250.
GRIDS = {41: slice(None), 21: slice(None, None, 2), 9: slice(None, None, 5)}
RUNS = [("blitz", "5m"), ("blitz", "23m"), ("rapid", "5m"), ("rapid", "23m")]


def s3_sample(perf: str) -> dict[str, dict]:
    """The S3 validation players: accepted players without a batch tag. Players
    added later for rating norms carry a batch and are scored with 5M only, so
    every part of this analysis keeps to the original sample."""
    return {u: r for u, r in accepted_players(perf).items() if "batch" not in r}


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
        for player, record in s3_sample(perf).items():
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


def scored_positions(perf: str) -> dict[str, pd.DataFrame]:
    """Category columns of every scored position, per player (step 2 table)."""
    frame = pd.read_parquet(
        table_path(perf),
        columns=["player", "game_id", "ply", "phase", "endgame_type", "decided", "scored"],
    )
    frame = frame[frame["scored"]].drop(columns="scored")
    return {player: group for player, group in frame.groupby("player")}


def player_table(perf: str, size: str, player: str, positions: pd.DataFrame):
    """The player's log-probability table with each row's category columns.
    Rows are matched on (game, ply) rather than trusting both files' order."""
    saved = np.load(out_path(perf, size, "real", player))
    rows = pd.DataFrame({"game_id": saved["game_id"], "ply": saved["ply"]})
    rows["row"] = np.arange(len(rows))
    joined = rows.merge(positions, on=["game_id", "ply"], how="left", validate="one_to_one")
    if joined["phase"].isna().any():
        raise SystemExit(f"{player}: scored rows missing from the position table")
    return saved["logp"][joined["row"].to_numpy()], joined


def category_masks(joined: pd.DataFrame) -> dict[str, np.ndarray]:
    masks = {"overall": np.ones(len(joined), dtype=bool)}
    for phase in PHASES:
        masks[phase] = (joined["phase"] == phase).to_numpy()
    for kind in ENDGAME_TYPES:
        masks[f"endgame: {kind}"] = (joined["endgame_type"] == kind).to_numpy()
    return masks


def player_rng(key: str) -> np.random.Generator:
    """A generator seeded from a player-specific key, so every run of this
    script draws the same splits and resamples."""
    digest = hashlib.sha256(f"{SEED}:{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def half_a(game_ids: np.ndarray, player: str) -> np.ndarray:
    """True for rows whose game is in the player's first random half of games."""
    games = np.unique(game_ids)
    first = set(player_rng(player).permutation(games)[: len(games) // 2])
    return np.array([g in first for g in game_ids])


def full_length(r: float) -> float:
    """Spearman-Brown: the correlation expected with twice as many games."""
    return 2 * r / (1 + r) if r > 0 else float("nan")


def category_analysis() -> tuple[list[dict], list[dict]]:
    estimates, reliability = [], []
    grid = GRID
    for perf, size in RUNS:
        positions = scored_positions(perf)
        halves: dict[str, dict[str, list[float]]] = {}
        for player, record in s3_sample(perf).items():
            logp, joined = player_table(perf, size, player, positions[player])
            masks = category_masks(joined)
            in_a = half_a(joined["game_id"].to_numpy(), player)
            overall = estimate(logp, grid)
            overall_a = estimate(logp[in_a], grid).rating
            overall_b = estimate(logp[~in_a], grid).rating
            for category, mask in masks.items():
                found = estimate(logp[mask], grid) if mask.any() else None
                estimates.append(
                    {
                        "player": player,
                        "perf": perf,
                        "size": size,
                        "band": record["band"],
                        "real_rating": record["real_rating"],
                        "category": category,
                        "positions": int(mask.sum()),
                        "estimate": found.rating if found else None,
                        "capped": found.capped if found else None,
                        "gap": found.rating - overall.rating if found else None,
                    }
                )
                if category == "overall" or mask.sum() < MIN_POSITIONS:
                    continue
                if not (mask & in_a).any() or not (mask & ~in_a).any():
                    continue
                a = estimate(logp[mask & in_a], grid).rating
                b = estimate(logp[mask & ~in_a], grid).rating
                pairs = halves.setdefault(
                    category, {"raw_a": [], "raw_b": [], "gap_a": [], "gap_b": []}
                )
                pairs["raw_a"].append(a)
                pairs["raw_b"].append(b)
                pairs["gap_a"].append(a - overall_a)
                pairs["gap_b"].append(b - overall_b)
        for category, pairs in halves.items():
            n = len(pairs["raw_a"])
            if n < 3:
                continue
            raw = float(np.corrcoef(pairs["raw_a"], pairs["raw_b"])[0, 1])
            gap = float(np.corrcoef(pairs["gap_a"], pairs["gap_b"])[0, 1])
            reliability.append(
                {
                    "perf": perf,
                    "size": size,
                    "category": category,
                    "players": n,
                    "raw_r": round(raw, 3),
                    "gap_r": round(gap, 3),
                    "gap_r_full_length": round(full_length(gap), 3),
                    "gap_sd": round(float(np.std(pairs["gap_a"] + pairs["gap_b"])), 1),
                    "passes": gap >= GATE_RELIABILITY,
                }
            )
    return estimates, reliability


def print_reliability(reliability: list[dict], player_counts: dict[str, int]) -> None:
    print()
    print(
        f"Split-half reliability, 41-point grid, categories with {MIN_POSITIONS}+ positions "
        f"(gate: gap r >= {GATE_RELIABILITY})"
    )
    for perf, size in RUNS:
        group = [r for r in reliability if (r["perf"], r["size"]) == (perf, size)]
        if not group:
            continue
        print(f"  {perf} {size}  ({player_counts[perf]} players)")
        print(f"    {'category':24} players  raw r  gap r  full length  gap sd  verdict")
        for r in group:
            verdict = "passes" if r["passes"] else "fails"
            print(
                f"    {r['category']:24} {r['players']:7}  {r['raw_r']:5.2f}  {r['gap_r']:5.2f}"
                f"  {r['gap_r_full_length']:11.2f}  {r['gap_sd']:6.0f}  {verdict}"
            )


def per_game_sums(logp: np.ndarray, game_ids: np.ndarray, masks: dict[str, np.ndarray]):
    """[games, categories, grid] sums of log-probabilities. A bootstrap
    resample of games is then one weighted sum over games, not a pass over
    every position."""
    _, codes = np.unique(game_ids, return_inverse=True)
    sums = np.zeros((codes.max() + 1, len(masks), logp.shape[1]))
    for column, mask in enumerate(masks.values()):
        np.add.at(sums[:, column, :], codes[mask], logp[mask])
    return sums


def bootstrap(sums: np.ndarray, player: str) -> np.ndarray:
    """[resamples, categories] estimated ratings, resampling whole games."""
    games, categories, points = sums.shape
    rng = player_rng(f"{player}:bootstrap")
    weights = rng.multinomial(games, np.full(games, 1 / games), size=RESAMPLES)
    totals = (weights.astype(np.float64) @ sums.reshape(games, -1)).reshape(
        RESAMPLES, categories, points
    )
    return GRID[totals.argmax(axis=2)]


def interval(samples: np.ndarray) -> tuple[float, float, float]:
    lo, hi = np.percentile(samples, [5, 95])
    return float(lo), float(hi), float(hi - lo) / 2


def interval_analysis() -> list[dict]:
    rows = []
    for perf, size in RUNS:
        positions = scored_positions(perf)
        for player in s3_sample(perf):
            logp, joined = player_table(perf, size, player, positions[player])
            masks = category_masks(joined)
            resampled = bootstrap(per_game_sums(logp, joined["game_id"].to_numpy(), masks), player)
            overall = resampled[:, 0]  # "overall" is the first category
            for column, (category, mask) in enumerate(masks.items()):
                count = int(mask.sum())
                row = {"player": player, "perf": perf, "size": size, "category": category}
                row["positions"] = count
                if count == 0:
                    rows.append(row | {"not_enough_data": True})
                    continue
                lo, hi, half = interval(resampled[:, column])
                gap_lo, gap_hi, gap_half = interval(resampled[:, column] - overall)
                rows.append(
                    row
                    | {
                        "lo": lo,
                        "hi": hi,
                        "half_width": half,
                        "gap_lo": gap_lo,
                        "gap_hi": gap_hi,
                        "gap_half_width": gap_half,
                        "not_enough_data": count < MIN_POSITIONS or half > HALF_WIDTH_LIMIT,
                    }
                )
    return rows


def print_intervals(rows: list[dict]) -> None:
    print()
    print(
        f"90% bootstrap intervals, 41-point grid, {RESAMPLES} resamples of games "
        f"(Not enough data: under {MIN_POSITIONS} positions or wider than "
        f"+-{HALF_WIDTH_LIMIT})"
    )
    for perf, size in RUNS:
        group = [r for r in rows if (r["perf"], r["size"]) == (perf, size)]
        if not group:
            continue
        print(f"  {perf} {size}")
        print(
            f"    {'category':24} median +-  gap median +-  within +-{HALF_WIDTH_LIMIT}"
            f"  Not enough data"
        )
        core_passing = 0
        for category in ("overall", *PHASES, *(f"endgame: {k}" for k in ENDGAME_TYPES)):
            in_cat = [r for r in group if r["category"] == category]
            measured = [r for r in in_cat if "half_width" in r]
            if not measured:
                continue
            half = float(np.median([r["half_width"] for r in measured]))
            gap_half = float(np.median([r["gap_half_width"] for r in measured]))
            within = np.mean([r["half_width"] <= HALF_WIDTH_LIMIT for r in measured])
            missing = np.mean([r["not_enough_data"] for r in in_cat])
            if category in PHASES and half <= HALF_WIDTH_LIMIT:
                core_passing += 1
            print(
                f"    {category:24} {half:9.0f}  {gap_half:13.0f}  {within:13.0%}  {missing:15.0%}"
            )
        verdict = "passes" if core_passing >= 2 else "fails"
        print(
            f"    precision gate: {core_passing} of 3 phases within +-{HALF_WIDTH_LIMIT}, {verdict}"
        )


FILTERS = {
    "all scored": lambda j: np.ones(len(j), dtype=bool),
    "without decided": lambda j: ~j["decided"].to_numpy(),
    "from ply 20": lambda j: j["ply"].to_numpy() >= 20,
    "both removed": lambda j: ~j["decided"].to_numpy() & (j["ply"].to_numpy() >= 20),
}


def accuracy(estimates: list[float], real: list[float]) -> dict:
    errors = np.array(estimates) - np.array(real)
    return {
        "players": len(errors),
        "bias": round(float(errors.mean()), 1),
        "mae": round(float(np.abs(errors).mean()), 1),
        "slope": round(float(np.polyfit(real, estimates, 1)[0]), 3),
        "r": round(float(np.corrcoef(real, estimates)[0, 1]), 3),
    }


def reliability_row(pairs: dict[str, list[float]]) -> dict:
    """Split-half correlation of each gap definition collected in pairs."""
    row = {"players": len(pairs["overall_a"])}
    for name in ("overall", "rest"):
        r = float(np.corrcoef(pairs[f"{name}_a"], pairs[f"{name}_b"])[0, 1])
        row[f"gap_vs_{name}_r"] = round(r, 3)
    return row


def run_checks(perf: str, size: str) -> dict:
    positions = scored_positions(perf)
    filtered: dict[str, list[float]] = {name: [] for name in FILTERS}
    real = []
    pairs: dict[str, dict[str, list[float]]] = {}
    for player, record in s3_sample(perf).items():
        logp, joined = player_table(perf, size, player, positions[player])
        real.append(record["real_rating"])
        for name, keep in FILTERS.items():
            filtered[name].append(estimate(logp[keep(joined)], GRID).rating)

        masks = category_masks(joined)
        masks["opening from ply 20"] = masks["opening"] & (joined["ply"].to_numpy() >= 20)
        in_a = half_a(joined["game_id"].to_numpy(), player)
        for category, mask in masks.items():
            if category == "overall" or mask.sum() < MIN_POSITIONS:
                continue
            collected = pairs.setdefault(category, {})
            for half, rows in (("a", in_a), ("b", ~in_a)):
                own = estimate(logp[mask & rows], GRID).rating
                overall = estimate(logp[rows], GRID).rating
                rest = estimate(logp[~mask & rows], GRID).rating
                collected.setdefault(f"overall_{half}", []).append(own - overall)
                collected.setdefault(f"rest_{half}", []).append(own - rest)
    return {
        "filters": {name: accuracy(found, real) for name, found in filtered.items()},
        "reliability": {
            category: reliability_row(collected)
            for category, collected in pairs.items()
            if len(collected["overall_a"]) >= 3
        },
    }


def opponent_check() -> dict:
    """Blitz 5M players scored twice: real opponent ratings and a fixed 1500."""
    perf, size = "blitz", "5m"
    positions = scored_positions(perf)
    real, with_real, with_fixed, gap_real, gap_fixed = [], [], [], [], []
    for player, record in s3_sample(perf).items():
        fixed_path = out_path(perf, size, "1500", player)
        if not fixed_path.exists():
            continue
        logp, joined = player_table(perf, size, player, positions[player])
        fixed = np.load(fixed_path)
        same_rows = np.array_equal(
            fixed["game_id"], np.load(out_path(perf, size, "real", player))["game_id"]
        )
        if not same_rows:
            raise SystemExit(f"{player}: the two score tables list different positions")
        fixed_logp = fixed["logp"][joined["row"].to_numpy()]
        real.append(record["real_rating"])
        with_real.append(estimate(logp, GRID).rating)
        with_fixed.append(estimate(fixed_logp, GRID).rating)
        for phase in PHASES:
            mask = (joined["phase"] == phase).to_numpy()
            gap_real.append(estimate(logp[mask], GRID).rating - with_real[-1])
            gap_fixed.append(estimate(fixed_logp[mask], GRID).rating - with_fixed[-1])
    shift = np.array(with_fixed) - np.array(with_real)
    return {
        "real opponent": accuracy(with_real, real),
        "opponent 1500": accuracy(with_fixed, real),
        "mean shift": round(float(shift.mean()), 1),
        "phase gaps r": round(float(np.corrcoef(gap_real, gap_fixed)[0, 1]), 3),
    }


def print_checks(checks: dict) -> None:
    print()
    print("Checks, 41-point grid")
    print("  Overall estimate by position filter")
    print(f"    {'run':10} {'filter':16} bias  error  slope      r")
    for run, found in checks["runs"].items():
        for name, a in found["filters"].items():
            print(
                f"    {run:10} {name:16} {a['bias']:+4.0f}  {a['mae']:5.0f}  {a['slope']:5.2f}"
                f"  {a['r']:5.3f}"
            )
    print("  Gap reliability: against overall and against the rest of the player's moves")
    print(f"    {'run':10} {'category':24} players  vs overall  vs rest")
    for run, found in checks["runs"].items():
        for category, row in found["reliability"].items():
            print(
                f"    {run:10} {category:24} {row['players']:7}"
                f"  {row['gap_vs_overall_r']:10.2f}  {row['gap_vs_rest_r']:7.2f}"
            )
    opponent = checks["opponent"]
    print(f"  Opponent test, blitz 5M, {opponent['real opponent']['players']} players")
    for name in ("real opponent", "opponent 1500"):
        a = opponent[name]
        print(
            f"    {name:14} bias {a['bias']:+4.0f}  error {a['mae']:4.0f}  slope {a['slope']:.2f}"
            f"  r {a['r']:.3f}"
        )
    print(
        f"    mean shift from fixing the opponent: {opponent['mean shift']:+.0f}; "
        f"phase gaps correlate at {opponent['phase gaps r']:.2f} between the two"
    )


FOLDS = 10


def fold_of(rows: list[Row]) -> np.ndarray:
    """Fold number per player: within each band, players in a fixed
    pseudo-random order are dealt round the folds, so every fold spans the
    whole rating range."""
    folds = np.empty(len(rows), dtype=int)
    for band in {r.band for r in rows}:
        members = [i for i, r in enumerate(rows) if r.band == band]
        members.sort(key=lambda i: hashlib.sha256(rows[i].player.encode()).hexdigest())
        for position, i in enumerate(members):
            folds[i] = position % FOLDS
    return folds


def error_summary(errors: np.ndarray) -> dict:
    return {"bias": round(float(errors.mean()), 1), "mae": round(float(np.abs(errors).mean()), 1)}


def calibration(rows: list[Row]) -> dict:
    found = {}
    for size in ("5m", "23m"):
        blitz = [r for r in rows if (r.perf, r.size, r.grid_points) == ("blitz", size, 41)]
        rapid = [r for r in rows if (r.perf, r.size, r.grid_points) == ("rapid", size, 41)]
        errors = np.array([r.error for r in blitz])
        offset = float(np.median(errors))

        folds = fold_of(blitz)
        held_out = np.empty_like(errors)
        for fold in range(FOLDS):
            test = folds == fold
            held_out[test] = errors[test] - np.median(errors[~test])
        fold_offsets = [float(np.median(errors[folds != k])) for k in range(FOLDS)]

        bands = np.array([r.band for r in blitz])
        per_band = {
            band_label(b): round(float(held_out[bands == b].mean()), 1) for b in sorted(set(bands))
        }
        rapid_errors = np.array([r.error for r in rapid])
        found[size] = {
            "offset": offset,
            "fold_offsets_range": [min(fold_offsets), max(fold_offsets)],
            "blitz_before": error_summary(errors),
            "blitz_in_sample": error_summary(errors - offset),
            "blitz_cross_validated": error_summary(held_out),
            "blitz_cross_validated_bias_by_band": per_band,
            "rapid_before": error_summary(rapid_errors),
            "rapid_with_blitz_offset": error_summary(rapid_errors - offset),
        }
    return found


def print_calibration(found: dict) -> None:
    print()
    print(f"Offset calibration, 41-point grid ({FOLDS}-fold cross-validation, balanced by band)")
    for size, c in found.items():
        lo, hi = c["fold_offsets_range"]
        print(f"  {size}: offset {c['offset']:+.0f} (folds fitted {lo:+.0f} to {hi:+.0f})")
        for name in (
            "blitz_before",
            "blitz_in_sample",
            "blitz_cross_validated",
            "rapid_before",
            "rapid_with_blitz_offset",
        ):
            e = c[name]
            print(f"    {name.replace('_', ' '):24} bias {e['bias']:+5.0f}  error {e['mae']:4.0f}")
        bands = "  ".join(
            f"{b} {v:+.0f}" for b, v in c["blitz_cross_validated_bias_by_band"].items()
        )
        print(f"    cross-validated bias by band: {bands}")


def main() -> None:
    rows = overall_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    records = [asdict(r) | {"error": round(r.error, 1)} for r in rows]
    (OUT / "overall.json").write_text(json.dumps(records, indent=1))
    summarize(rows)
    plot(rows, OUT / "overall.png")
    print(f"wrote {OUT / 'overall.json'} and {OUT / 'overall.png'}")

    estimates, reliability = category_analysis()
    (OUT / "categories.json").write_text(json.dumps(estimates, indent=1))
    (OUT / "reliability.json").write_text(json.dumps(reliability, indent=1))
    print_reliability(reliability, {perf: len(s3_sample(perf)) for perf, _ in RUNS})
    print(f"wrote {OUT / 'categories.json'} and {OUT / 'reliability.json'}")

    intervals = interval_analysis()
    (OUT / "intervals.json").write_text(json.dumps(intervals, indent=1))
    print_intervals(intervals)
    print(f"wrote {OUT / 'intervals.json'}")

    checks = {
        "runs": {f"{perf} {size}": run_checks(perf, size) for perf, size in RUNS},
        "opponent": opponent_check(),
    }
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1))
    print_checks(checks)
    print(f"wrote {OUT / 'checks.json'}")

    calibrated = calibration(rows)
    (OUT / "calibration.json").write_text(json.dumps(calibrated, indent=1))
    print_calibration(calibrated)
    print(f"wrote {OUT / 'calibration.json'}")


if __name__ == "__main__":
    main()
