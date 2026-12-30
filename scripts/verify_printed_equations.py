#!/usr/bin/env python3
"""Independent check of the nine displayed equations against the model they claim to describe.

Enumerates the two expectations exactly (no sampling) and compares them with the closed forms as they are
printed in the manuscript, on a grid over (f, pred). Also runs a Monte-Carlo reviewer as a second opinion.
Pure numpy: it does not import the `vera` package, whose __init__ needs torch (CONTEXT: numpy-only checks run
anywhere; anything that imports vera runs on ubuntu-2).
"""
import numpy as np

C_FN, C_FP = 10.0, 2.0                      # the reported 5:1 matrix of Section 4.1
FSTAR = C_FP / (C_FN + C_FP)


def cost(pred, y):
    return 0.0 if pred == y else (C_FN if y == 1 else C_FP)


def exact(f, pred):
    """Equation (1)-(3) by exact enumeration over y and the draw a."""
    ys = [0, 1]
    L_model = sum((f if y == 1 else 1 - f) * cost(pred, y) for y in ys)
    L_review = sum((f if a == 1 else 1 - f) * sum((f if y == 1 else 1 - f) * cost(a, y) for y in ys)
                   for a in ys)
    return L_model, L_review, L_model - L_review


def closed(f, pred):
    """Equation (4) for pred = 0, Equation (5) for pred = 1 (and Equations (8)-(9) in the appendix)."""
    if pred == 0:
        return f * (C_FN + C_FP) * (f - FSTAR)
    return (1 - f) * (C_FN + C_FP) * (FSTAR - f)


def closed_appendix(f, pred):
    """Equation (6): L_model(p) = (1-p) f c_FN + p (1-f) c_FP; Equation (7): L_review = f(1-f)(c_FN+c_FP)."""
    L_model = (1 - pred) * f * C_FN + pred * (1 - f) * C_FP
    L_review = f * (1 - f) * (C_FN + C_FP)
    return L_model, L_review, L_model - L_review


def monte_carlo(f, pred, n=400_000, seed=0):
    """Sample the truth and the reviewer's draw independently; the reviewer never sees the truth."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < f
    a = rng.random(n) < f
    l_model = np.where(pred == 0, np.where(y, C_FN, 0.0), np.where(y, 0.0, C_FP))
    l_review = np.where(a == 1, np.where(y, 0.0, C_FP), np.where(y, C_FN, 0.0))
    return l_model.mean(), l_review.mean(), l_model.mean() - l_review.mean()


grid = np.round(np.linspace(0, 1, 26), 6)
worst_form = worst_app = worst_mc = 0.0
sign_flips = []
for f in grid:
    for pred in (0, 1):
        L, R, d_exact = exact(f, pred)
        d_form = closed(f, pred)
        L2, R2, d_app = closed_appendix(f, pred)
        worst_form = max(worst_form, abs(d_form - d_exact))
        worst_app = max(worst_app, max(abs(L2 - L), abs(R2 - R), abs(d_app - d_exact)))
        if (d_form > 0) != (d_exact > 0) and not (d_form == d_exact == 0):
            sign_flips.append((float(f), pred))
    for pred_mc in (0, 1):
        L, R, d_exact = exact(float(f), pred_mc)
        _, _, d_mc = monte_carlo(float(f), pred_mc, n=200_000, seed=int(f * 1e6) + pred_mc)
        worst_mc = max(worst_mc, abs(d_mc - d_exact))

print(f"grid: {len(grid)} f-values x 2 decisions = {len(grid) * 2} points")
print(f"max |closed form (4)/(5) - exact enumeration| : {worst_form:.3e}")
print(f"max |appendix (6)-(9) - exact enumeration|    : {worst_app:.3e}")
print(f"max |Monte-Carlo reviewer - exact|             : {worst_mc:.3e}  (appendix reports 0.2)")
print("sign mismatches between closed form and exact:", sign_flips)

# the three special values the manuscript quotes (Section 3.2 and Appendix A)
print("\nquoted special values")
print("  f=1, pred=0  ->", f"{closed(1.0, 0):.4f}", "(paper: c_FN = +10)")
print("  f=0, pred=1  ->", f"{closed(0.0, 1):.4f}", "(paper: c_FP = +2)")
print("  f=1/2, pred=1->", f"{closed(0.5, 1):.4f}", "(paper: -2.0)")
print("  f* = c_FP/(c_FN+c_FP) =", f"{FSTAR:.6f}", "(paper: 0.167)")
print("  sign change at f*:", np.sign(closed(FSTAR - 1e-9, 0)), np.sign(closed(FSTAR + 1e-9, 0)),
      "| pred=1:", np.sign(closed(FSTAR - 1e-9, 1)), np.sign(closed(FSTAR + 1e-9, 1)))
