#!/usr/bin/env python3
"""p6b_rational_check.py — exact rational check of Proposition 2 (both branches), no simulation.

For a finite distribution of the annotation fraction f (rational atoms), compute
E[c_s f (f - f*)] and E[c_s (1 - f)(f* - f)] exactly and compare with
c_s (v + mu (mu - f*)) and c_s (v + (1 - mu)(f* - mu)) in Fraction arithmetic.
"""
from fractions import Fraction as F
import json
import random


def run(cs=F(12), fstar=F(1, 6)):
    rng = random.Random(42)
    worst = F(0)
    cases = [F(0) * 0, F(1)]
    for _ in range(200):
        k = rng.randint(2, 5)
        w = [F(rng.randint(1, 9)) for _ in range(k)]
        tot = sum(w)
        pr = [x / tot for x in w]
        at = [F(rng.randint(0, 12), 12) for _ in range(k)]
        mu = sum(p * a for p, a in zip(pr, at))
        v = sum(p * (a - mu) ** 2 for p, a in zip(pr, at))
        e0 = sum(p * cs * a * (a - fstar) for p, a in zip(pr, at))
        e1 = sum(p * cs * (1 - a) * (fstar - a) for p, a in zip(pr, at))
        f0 = cs * (v + mu * (mu - fstar))
        f1 = cs * (v + (1 - mu) * (fstar - mu))
        worst = max(worst, abs(e0 - f0), abs(e1 - f1))
    return worst


if __name__ == "__main__":
    w = run()
    out = {"forms": "exact Fraction arithmetic, 200 random discrete distributions",
           "worst_abs_diff": str(w), "exact": w == 0}
    print(json.dumps(out))
    open("/Users/le/projects/sara/numbers/P6B_PROP2_RATIONAL.json", "w").write(json.dumps(out, indent=1))
