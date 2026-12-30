#!/usr/bin/env python3
"""verify_prop1_kclass.py — numerical check of Proposition 1 in its K-class form (review 2, D-3 vii).

Statement (general cost matrix C, K x K, non-negative, zero diagonal; annotation distribution p on
{0..K-1}; a review returns one draw a ~ p and that draw becomes the decision):

    ΔL(l) := L_model(l; p) - L_review(p) = Σ_y p(y) C(l, y) - Σ_a p(a) Σ_y p(y) C(a, y)

  (1)  ΔL(l) > 0  ⟺  L_model(l; p) > L_review(p):  a review pays exactly when the expected loss of the
       decision in force exceeds the expected loss of acting on one independent draw.
  (2)  Hence ΔL(l) ≤ 0 whenever l is cost-optimal for p (the Bayes decision):  if l* minimises
       L_model(·; p) then L_model(l*; p) ≤ L_model(a; p) for all a, so L_model(l*) ≤ E_a[L_model(a; p)] = L_review.
       A queue that decides at the cost threshold never pays for a slot in expectation (by Proposition 1).
  (3)  Binary case: ΔL(0) = f(c_FN + c_FP)(f - f*) and ΔL(1) = (1 - f)(c_FN + c_FP)(f* - f) with
       f* = c_FP / (c_FN + c_FP); the sign agrees with (1) at every point of a grid.
  (4)  K-class 0-1 cost: ΔL(l) > 0 ⟺ p(l) < Σ_a p(a)^2 (the decision class is less likely than the
       probability that two independent draws collide).
  (5)  Worked K = 3 example with the paper's HateXplain matrix (ratio 10:2 on the missed-harmful vs
       false-flag entries) on a grid of distributions: sign(ΔL) == (1) everywhere.

  python3 scripts/verify_prop1_kclass.py
"""
from __future__ import annotations
import numpy as np


def delta_L(p: np.ndarray, cost: np.ndarray, l: int) -> float:
    L_model = (cost[l] * p).sum()
    L = cost @ p           # L[a] = Σ_y p(y) c(a, y)
    L_review = (p * L).sum()
    return float(L_model - L_review)


def main() -> int:
    rng = np.random.default_rng(0)
    fails = 0
    checks = 0

    # (1) + (2): random K, cost matrices with zero diagonal, arbitrary p and l
    for K in (2, 3, 4, 5, 7):
        for _ in range(400):
            C = rng.uniform(0.1, 10.0, size=(K, K))
            np.fill_diagonal(C, 0.0)
            p = rng.dirichlet(np.ones(K) * 0.7)
            for l in range(K):
                L_model = float((C[l] * p).sum())
                L = C @ p
                L_rev = float((p * L).sum())
                d = delta_L(p, C, l)
                checks += 1
                if not (abs(d - (L_model - L_rev)) < 1e-12):
                    fails += 1
                if (d > 1e-12) != (L_model > L_rev + 1e-12) and abs(d) > 1e-12:
                    fails += 1
            l_star = int(np.argmin(C @ p))
            if delta_L(p, C, l_star) > 1e-10:
                fails += 1

    # (3) binary closed forms
    grid = np.linspace(0.0, 1.0, 101)
    for cfp in (0.5, 2.0, 3.7):
        for cfn in (1.0, 10.0):
            C = np.array([[0.0, cfn], [cfp, 0.0]])
            fstar = cfp / (cfn + cfp)
            for f in grid:
                p = np.array([1.0 - f, f])
                d0 = delta_L(p, C, 0)
                d1 = delta_L(p, C, 1)
                checks += 2
                if not abs(d0 - f * (cfn + cfp) * (f - fstar)) < 1e-12:
                    fails += 1
                if not abs(d1 - (1 - f) * (cfn + cfp) * (fstar - f)) < 1e-12:
                    fails += 1

    # (4) 0-1 cost, K classes
    for K in (2, 3, 6):
        C = np.ones((K, K)) - np.eye(K)
        for _ in range(400):
            p = rng.dirichlet(np.ones(K) * 0.8)
            l = int(rng.integers(K))
            d = delta_L(p, C, l)
            checks += 1
            if (d > 1e-12) != (p[l] < (p ** 2).sum() - 1e-12) and abs(d) > 1e-12:
                fails += 1

    # (5) HateXplain 3-class matrix on a grid of distributions
    C = np.array([[0.0, 1.5, 10.0], [1.0, 0.0, 4.0], [2.0, 1.0, 0.0]])
    n_ok = 0
    for a in np.linspace(0, 1, 21):
        for b in np.linspace(0, 1 - a, 21):
            p = np.array([1 - a - b, a, b])
            for l in range(3):
                d = delta_L(p, C, l)
                L_model = float((C[l] * p).sum())
                L_rev = float((p * (C @ p)).sum())
                checks += 1
                if (d > 1e-12) == (L_model > L_rev + 1e-12) or abs(d) <= 1e-12:
                    n_ok += 1
                else:
                    fails += 1

    print(f"checks: {checks}  fails: {fails}  (HateXplain grid cells confirmed: {n_ok})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
