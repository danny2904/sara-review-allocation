#!/usr/bin/env python3
"""Write RELEASE_MANIFEST.md: every printed exhibit -> the artefact it came from -> the script that made it.

Reviewer R3 found the release chain broken (a derived artefact whose input was missing). A release that does
not close its own chain cannot be checked by a referee, so this writes the manifest that closes it, including
the two conventions the artefacts were produced under and the one place where a re-run would differ.

    python3 scripts/make_release_manifest.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

CHAIN = [
    ("Table 2, §5.1 accounting", "results/cc/features_cc_{dev,test}.json -> results/cc/stageb.json",
     "scripts/features_cc.py, scripts/cc_estimator.py"),
    ("Table 3, §5.2 deployable tier", "results/cc/stageb.json (Civil Comments), results/hx_two_tier.json (HateXplain)",
     "scripts/cc_estimator.py, scripts/hx_ceiling.py"),
    ("Table 3 second tier, §5.3 two-tier gap", "results/cc/stageb.json, results/hx_two_tier.json",
     "scripts/cc_estimator.py, scripts/hx_ceiling.py"),
    ("Table 4, §5.4 ablations", "results/cc/stageb.json (targets.pluralistic.budgets.0.1), results/hx_two_tier.json",
     "scripts/cc_estimator.py, scripts/hx_ceiling.py"),
    ("Table 5, §5.5 reviewer-model sensitivity", "results/cc/stageb.json (targets.consensus), results/hx_two_tier.json (targets.consensus)",
     "scripts/cc_estimator.py, scripts/hx_ceiling.py"),
    ("Table 6, §5.5 rules a deployment has", "results/cc/stageb.json, results/hx_two_tier.json",
     "scripts/cc_estimator.py, scripts/hx_ceiling.py"),
    ("Table 1 prior art", "hand-coded in manuscript/content_part1_2.py", "-"),
    ("§5.6 cost-ratio sweep", "results/cc/sweep_cc_r{2,10}.json, results/hx_sweep_r{2,10}.json",
     "scripts/cc_estimator.py --config configs/sweep_*.json, scripts/hx_ceiling.py --config configs/sweep_*.json"),
    ("§5.6 primary-member swap", "results/cc/swap_{deberta-v3-base,roberta-base}/stageb.json",
     "scripts/features_cc.py --primary-ckpt ..., scripts/cc_estimator.py --features-prefix ..."),
    ("§5.6 swap-fold and confirmation cells", "results/step0d.json", "scripts/step0d_confirmation.py"),
    ("Figures 1-6", "figures/*.png", "scripts/build_fig_pipeline_drawio.py (Figure 1), scripts/make_figures_vera.py"),
    ("Appendix A proof", "hand-derived; verification grid in results/step0.json", "scripts/verify_proposition.py"),
    ("Appendix B pre-registration log", "notes/STAGEB_PREREG.md, notes/STEP1_PREREG.md, notes/STEP0*_PREREG.md", "-"),
    ("HateXplain detector scores of record", "results/features_{dev,test}.json", "scripts/features.py"),
    ("HateXplain Step 0 diagnostics", "results/killtest_seed42.json", "scripts/killtest.py --detector results/detector_hx_deterministic.json"),
    ("Step 1 accounting (deterministic convention)", "results/cc/step1_deterministic.json + results/cc/detector_seed42_deterministic.json",
     "scripts/step1_deterministic.py --skip-instability"),
]

CONVENTIONS = [
    "Model scores are the deterministic pass of a saved checkpoint on both datasets; dropout-active passes are "
    "kept as a feature only (mc_var_total) and are seeded from mc_seed.",
    "The bootstrap resamples items and re-ranks inside every resample (4,000 resamples, seed 42); every "
    "comparison is paired and no split is subsampled.",
    "The gate is the pre-registered rule (paired difference at the 10% budget with P(> entropy) >= 0.95 and a "
    "consistent positive sign at 5% and 20%); the minimum detectable effect is reported as precision.",
    "A re-run differs from the shipped artefacts in exactly one unprinted place: ties are now credited at half "
    "in P(> entropy), which changes the margin row on Civil Comments (a row the paper does not print) from 0.00 "
    "to 0.50. No printed value is affected.",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "missing"


def main() -> int:
    lines = ["# VERA — release manifest", "",
             "Every printed exhibit, the artefact it was read from, and the script that produced it. Artefact",
             "hashes are the ones shipped with this release.", "", "## Chain", "",
             "| Exhibit | Artefact | Script |", "|---|---|---|"]
    for exhibit, artefact, script in CHAIN:
        lines.append(f"| {exhibit} | `{artefact}` | `{script}` |")
    lines += ["", "## Conventions the artefacts were produced under", ""]
    lines += [f"- {c}" for c in CONVENTIONS]
    lines += ["", "## Artefact hashes", "", "| Artefact | sha256[:16] |", "|---|---|"]
    artefacts = [p for p in (RES.rglob("*.json"))
                 if "archive" not in str(p) and p.name not in ("stats.json",)]
    for p in sorted(artefacts):
        if p.stat().st_size > 20_000_000:
            continue
        lines.append(f"| `{p.relative_to(ROOT)}` | `{sha(p)}` |")
    out = ROOT / "RELEASE_MANIFEST.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(CHAIN)} exhibits, {len([l for l in lines if l.startswith('| `')])} artefact hashes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
