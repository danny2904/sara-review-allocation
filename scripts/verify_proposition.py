#!/usr/bin/env python3
"""Verify VERA's Proposition 1 (closed form of review value) against the simulated review model.

Proposition 1 (binary case). With cost matrix C = [[0, c_FN], [c_FP, 0]] (rows = decision, columns =
ground truth), a pluralistic reviewer who supplies one annotator draw, and an item whose annotation
distribution is Bernoulli(f):

    dL(pred = normal) = f * (c_FN - (c_FN + c_FP) * (1 - f))
    dL(pred = toxic)  = (1 - f) * (c_FP - (c_FN + c_FP) * f)

so the review is worth a slot **iff f lies on the opposite side of the cost-ratio threshold**

    f* = c_FP / (c_FN + c_FP)

from the model's decision:  dL > 0  <=>  (pred = toxic and f < f*) or (pred = normal and f > f*).

Consequences: review value is *not* monotone in annotator ambiguity — it is negative at maximal
ambiguity (f = 0.5 for a 5:1 matrix) while it is *largest* on unanimous items the model got wrong
(f = 1 with pred = normal is worth the full c_FN). Any triage rule that ranks by uncertainty or by
disagreement spends budget where value <= 0.

This script checks both the closed form and the threshold against the Monte-Carlo review model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera.review_cc import review_value_cc  # noqa: E402

C_FN, C_FP = 10.0, 2.0
COST = np.array([[0.0, C_FN], [C_FP, 0.0]])
F_STAR = C_FP / (C_FN + C_FP)


def closed_form(f: float, pred: int) -> float:
    if pred == 0:
        return f * (C_FN - (C_FN + C_FP) * (1 - f))
    return (1 - f) * (C_FP - (C_FN + C_FP) * f)


def main() -> None:
    grid = np.round(np.arange(0.0, 1.0001, 1 / 12), 6)  # annotation fractions a 12-annotator item can take
    bad = 0
    print(f"threshold f* = c_FP / (c_FN + c_FP) = {F_STAR:.4f}")
    print(f"{'f':>7} {'pred':>6} {'closed form':>12} {'simulated dL':>13} {'sign match':>10}")
    for pred in (0, 1):
        for f in grid:
            # probs index 1 = toxic (see data_cc.LABELS), so the one-hot follows the decision
            probs = np.array([[0.0, 1.0]]) if pred == 1 else np.array([[1.0, 0.0]])
            rv = review_value_cc(probs, np.array([f]), items=[{"tox_frac": f}], cost=COST, draws=4000, seed=0)
            sim = float(rv["dL_mc"][0])
            cf = closed_form(float(f), pred)
            n_sim = float(rv["dL"][0])
            ok = abs(cf - n_sim) < 1e-9 and abs(sim - n_sim) < 0.2
            ok = ok and (abs(cf) < 1e-9 or np.sign(cf) == np.sign(n_sim))
            bad += 0 if ok else 1
            print(f"{f:7.4f} {'toxic' if pred else 'normal':>6} {cf:12.4f} {n_sim:13.4f} {str(ok):>10}")

    # the proposition's two claims, stated as testable statements
    f_mid = 0.5
    probs_toxic = np.array([[0.0, 1.0]])
    probs_normal = np.array([[1.0, 0.0]])
    at_mid_toxic = float(review_value_cc(probs_toxic, np.array([f_mid]), items=[{"tox_frac": f_mid}], cost=COST)["dL"][0])
    at_one_normal = float(review_value_cc(probs_normal, np.array([1.0]), items=[{"tox_frac": 1.0}], cost=COST)["dL"][0])
    at_one_toxic = float(review_value_cc(probs_toxic, np.array([1.0]), items=[{"tox_frac": 1.0}], cost=COST)["dL"][0])
    at_zero_toxic = float(review_value_cc(probs_toxic, np.array([0.0]), items=[{"tox_frac": 0.0}], cost=COST)["dL"][0])

    print()
    print(f"[claim 1] maximal ambiguity f=0.5, pred=toxic -> dL = {at_mid_toxic:+.4f} (negative: the slot is worse than useless)")
    print(f"[claim 2] unanimous item the model got wrong, f=1, pred=normal -> dL = {at_one_normal:+.4f} (= c_FN = {C_FN})")
    print(f"[claim 3] unanimous item the model got right, f=1, pred=toxic -> dL = {at_one_toxic:+.4f} (exactly zero)")
    print(f"[claim 4] unanimous item the model got wrong the other way, f=0, pred=toxic -> dL = {at_zero_toxic:+.4f} (= c_FP = {C_FP})")
    print()
    print(f"mismatches between closed form and the exact review model: {bad}")
    print("VERDICT:", "PROPOSITION HOLDS on the checked grid" if bad == 0 else "PROPOSITION FAILS")


if __name__ == "__main__":
    main()
