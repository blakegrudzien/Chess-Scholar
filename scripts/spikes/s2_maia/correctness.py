"""Throwaway spike S2: does the ONNX export give the same move probabilities as
the official Maia-3 PyTorch model?

Bars (set before results, docs/specs/game-report-spike-plan.md S2):
- Played move: official probability / ONNX probability within 1% of 1, for
  every position at every tested rating.
- Top-1: at most 0.01% of comparisons pick a different top move. A swap is not
  counted when the official model's top two moves are within 1% of each other
  (a near-tie that rounding alone can flip).

Each self rating in SELF_ELOS is tested with the opponent set to the real
opponent, because an export can agree near one rating and drift at the ends.

Also measures, with the official model only, how much real history changes the
probability of the played move compared with the current board repeated 8
times (the official engine's default).

    python scripts/spikes/s2_maia/correctness.py
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from maia_models import REPO, load_onnx_session, load_torch_model, model_config
from positions import build_inputs, load_positions, sample

SIZES = ["5m", "23m"]
SELF_ELOS = [600, 1000, 1400, 1800, 2200, 2600]
N_POSITIONS = 3000
BATCH = 256
RATIO_BAR = 0.01
TOP1_BAR = 0.0001
NEAR_TIE = 0.01
OUT = REPO / "data" / "processed" / "s2_correctness.json"


def legal_probs(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Softmax over legal moves only, in float64 (as upstream masks before softmax)."""
    masked = np.where(mask, logits.astype(np.float64), -np.inf)
    exp = np.exp(masked - masked.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def torch_logits(model, tokens, self_elo, opponent_elo) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for i in range(0, len(tokens), BATCH):
            logits, _, _ = model(
                torch.from_numpy(tokens[i : i + BATCH]),
                torch.from_numpy(self_elo[i : i + BATCH]),
                torch.from_numpy(opponent_elo[i : i + BATCH]),
            )
            out.append(logits.numpy())
    return np.concatenate(out)


def onnx_logits(session, tokens, self_elo, opponent_elo) -> np.ndarray:
    out = []
    for i in range(0, len(tokens), BATCH):
        (logits, _, _) = session.run(
            None,
            {
                "tokens": tokens[i : i + BATCH],
                "self_elo": self_elo[i : i + BATCH],
                "opponent_elo": opponent_elo[i : i + BATCH],
            },
        )
        out.append(logits)
    return np.concatenate(out)


def compare(ref: np.ndarray, onnx: np.ndarray, played: np.ndarray) -> dict:
    rows = np.arange(len(played))
    ratio = ref[rows, played] / onnx[rows, played]
    deviation = np.abs(ratio - 1)
    ref_top, onnx_top = ref.argmax(1), onnx.argmax(1)
    disagree = ref_top != onnx_top
    top2 = np.sort(ref, axis=1)[:, -2:]
    near_tie = (top2[:, 1] - top2[:, 0]) <= NEAR_TIE * top2[:, 1]
    return {
        "comparisons": len(played),
        "max_ratio_deviation": float(deviation.max()),
        "median_ratio_deviation": float(np.median(deviation)),
        "max_abs_prob_diff_legal": float(np.abs(ref - onnx).max()),
        "top1_disagreements": int(disagree.sum()),
        "top1_excused_near_ties": int((disagree & near_tie).sum()),
        "top1_counted": int((disagree & ~near_tie).sum()),
    }


def main() -> None:
    positions, _ = load_positions()
    chosen = sample(positions, N_POSITIONS)
    results: dict = {"n_positions": len(chosen), "self_elos": SELF_ELOS, "sizes": {}}

    for size in SIZES:
        cfg = model_config(size)
        inputs = build_inputs(chosen, cfg, use_history=True)
        model = load_torch_model(size)
        session = load_onnx_session(size)
        per_elo = {}
        start = time.perf_counter()
        for elo in SELF_ELOS:
            self_elo = np.full(len(chosen), elo, dtype=np.int64)
            ref = legal_probs(
                torch_logits(model, inputs.tokens, self_elo, inputs.opponent_elo),
                inputs.legal_mask,
            )
            onnx = legal_probs(
                onnx_logits(session, inputs.tokens, self_elo, inputs.opponent_elo),
                inputs.legal_mask,
            )
            per_elo[elo] = compare(ref, onnx, inputs.played_index)

        total = sum(r["comparisons"] for r in per_elo.values())
        counted = sum(r["top1_counted"] for r in per_elo.values())
        max_dev = max(r["max_ratio_deviation"] for r in per_elo.values())
        summary = {
            "comparisons": total,
            "max_ratio_deviation": max_dev,
            "top1_counted_disagreements": counted,
            "top1_excused_near_ties": sum(r["top1_excused_near_ties"] for r in per_elo.values()),
            "top1_disagreement_rate": counted / total,
            "ratio_bar_pass": max_dev <= RATIO_BAR,
            "top1_bar_pass": counted / total <= TOP1_BAR,
            "seconds": round(time.perf_counter() - start, 1),
        }

        # History effect, official model only, at each position's real ratings.
        real_self = np.array([p.self_elo for p in chosen], dtype=np.int64)
        no_hist = build_inputs(chosen, cfg, use_history=False)
        rows = np.arange(len(chosen))
        played = inputs.played_index
        p_hist = legal_probs(
            torch_logits(model, inputs.tokens, real_self, inputs.opponent_elo),
            inputs.legal_mask,
        )
        p_none = legal_probs(
            torch_logits(model, no_hist.tokens, real_self, no_hist.opponent_elo),
            no_hist.legal_mask,
        )
        log_change = np.abs(np.log(p_hist[rows, played]) - np.log(p_none[rows, played]))
        history_effect = {
            "median_abs_log_change_played": float(np.median(log_change)),
            "p90_abs_log_change_played": float(np.percentile(log_change, 90)),
            "share_played_prob_changed_over_10pct": float((log_change > np.log(1.1)).mean()),
            "top1_agreement_with_vs_without": float((p_hist.argmax(1) == p_none.argmax(1)).mean()),
            "mean_log_prob_played_with_history": float(np.log(p_hist[rows, played]).mean()),
            "mean_log_prob_played_without": float(np.log(p_none[rows, played]).mean()),
        }

        results["sizes"][size] = {
            "per_self_elo": per_elo,
            "summary": summary,
            "history_effect": history_effect,
        }
        print(f"== {size}: {json.dumps(summary)}")
        print(f"   history effect: {json.dumps(history_effect)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
