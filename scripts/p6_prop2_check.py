#!/usr/bin/env python3
"""p6_prop2_check.py — Monte-Carlo check of Proposition 2 (value under annotation uncertainty).

ΔL(pred=0|f) = c_s f (f - f*)
ΔL(pred=1|f) = -c_s (1-f)(f - f*) = c_s (1-f)(f* - f)
with f ~ distribution of mean mu and variance v:
  E[ΔL | pred=0] = c_s [ v + mu (mu - f*) ]
  E[ΔL | pred=1] = c_s [ v + (1 - mu)(f* - mu) ]
"""
import json
import numpy as np

CS = 12.0          # c_FN + c_FP with 10:2
FSTAR = 1.0 / 6.0  # c_FP / (c_FN + c_FP)


def main() -> int:
    rng = np.random.default_rng(42)
    out = {"cs": CS, "fstar": FSTAR, "rows": []}
    worst = 0.0
    for mu, kappa, n in [(0.1, 2, 20000), (0.3, 5, 20000), (0.5, 10, 20000),
                         (0.8, 20, 20000), (1 / 6, 1, 20000)]:
        a, b = mu * kappa, (1 - mu) * kappa
        f = rng.beta(a, b, n)
        v = float(f.var())
        d0 = CS * f * (f - FSTAR)
        d1 = -CS * (1 - f) * (f - FSTAR)
        pred0 = CS * (v + mu * (mu - FSTAR))
        pred1 = CS * (v + (1 - mu) * (FSTAR - mu))
        out["rows"].append({"mu": mu, "kappa": kappa, "var": v,
                            "emp_pred0": float(d0.mean()), "form_pred0": float(pred0),
                            "emp_pred1": float(d1.mean()), "form_pred1": float(pred1),
                            "diff0": float(abs(d0.mean() - pred0)), "diff1": float(abs(d1.mean() - pred1))})
        worst = max(worst, abs(d0.mean() - pred0), abs(d1.mean() - pred1))
    out["worst_abs_diff"] = worst
    out["pass"] = bool(worst < 0.05)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
