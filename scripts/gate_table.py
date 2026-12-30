#!/usr/bin/env python3
"""Print every cell the manuscript's gate statements depend on, for both datasets, from stats.json.

Used while rewriting the results prose after the seeded/deterministic re-run: the gate is the pre-registered
one (paired difference > 0 with P(> entropy) >= 0.95 at the 10% endpoint and a consistent positive sign at the
5% and 20% budgets), and the minimum detectable effect is reported as the precision of each cell.
"""
from __future__ import annotations

import json
from pathlib import Path

S = json.loads(Path("manuscript/stats.json").read_text())


def cc_rows(budget: str) -> dict:
    return {r["label"]: r for r in S["cc"]["rows"][budget]["rows"]}


def hx_rows() -> dict:
    return {r["label"]: r for r in S["hx"]["rows"]}


print("=== Civil Comments (deployable = V̂ reg U+D)")
for b in ("0.05", "0.1", "0.2"):
    r = cc_rows(b)
    ent, reg = r["Entropy (reference)"], r["V̂ reg U+D"]
    print(f"  @{b:4s} entropy {ent['gain']:+.3f} | deployable {reg['gain']:+.3f} "
          f"delta {reg['delta']:+.3f} [{reg.get('ci_low', float('nan')):+.3f},{reg.get('ci_high', float('nan')):+.3f}] "
          f"MDE {reg['mde']:.3f} P {reg['p']:.3f} headroom {reg['headroom']:.1f} "
          f"-> gate {'PASS' if reg['p'] >= 0.95 and reg['delta'] > 0 else 'FAIL'}"
          f" | MDE {'cleared' if reg['delta'] > reg['mde'] else 'NOT cleared'}")
print("  ceiling:", {b: cc_rows(b)["Ceiling (annotation)"]["headroom"] for b in ("0.05", "0.1", "0.2")})
print("  oracle@10%:", cc_rows("0.1")["Oracle"]["gain"])

print("\n=== HateXplain (deployable = V̂ reg U+D)")
for b in ("0.05", "0.1", "0.2"):
    r = hx_rows()
    ent, reg = r["Entropy (reference)"], r["V̂ reg U+D"]
    if abs(ent.get("budget", 0.1) - float(b)) > 1e-9 and "gain@0.1" in ent:
        pass
    print(f"  @{b:4s} entropy {ent.get('gain'):+.3f} | deployable {reg.get('gain'):+.3f} "
          f"delta {reg.get('delta'):+.3f} [{reg.get('ci_low', float('nan')):+.3f},{reg.get('ci_high', float('nan')):+.3f}] "
          f"MDE {reg.get('mde'):.3f} P {reg.get('p'):.3f} headroom {reg.get('headroom'):.1f} "
          f"-> gate {'PASS' if (reg.get('p') or 0) >= 0.95 and (reg.get('delta') or 0) > 0 else 'FAIL'}"
          f" | MDE {'cleared' if (reg.get('delta') or 0) > (reg.get('mde') or 1e9) else 'NOT cleared'}")
print("  ceiling:", {b: hx_rows()["Ceiling (annotation)"].get("headroom") for b in ("0.05", "0.1", "0.2")})
print("\n  hx rows available:", list(hx_rows()))
print("  hx consensus:", {k: v.get("headroom") for k, v in
                          {r["label"]: r for r in S["hx"]["consensus_rows"]}.items()})
print("\n=== criteria dicts")
print("  cc criteria:", json.dumps(S["cc"]["criteria"])[:400])
print("  cc dev_cv:", json.dumps(S["cc"]["dev_cv"])[:220])
print("  hx dev_cv:", json.dumps(S["hx"]["dev_cv"])[:220])
