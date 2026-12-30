#!/usr/bin/env python3
"""Rebuild a detector artefact from a features file, so the Step 0 diagnostics use the paper's convention.

`scripts/killtest.py` reads its model scores from a detector artefact, and the artefact on disk
(`results/detector_seed42.json`) stores the K-pass Monte-Carlo mean of the detector's probabilities — an
unseeded, non-reproducible scoring path that contradicts the convention the manuscript states (Model scores
are the deterministic pass of a saved checkpoint, with dropout-active variance kept as a feature only).
`scripts/features.py` now produces exactly the deterministic scores the paper promises, so this converter
rebuilds the artefact from that file and leaves the diagnostics consistent with the reported numbers.

    python3 scripts/build_detector_from_features.py \\
        --features results/features_test.json --template results/detector_seed42.json \\
        --out results/detector_hx_deterministic.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="features_<split>.json produced by scripts/features.py")
    ap.add_argument("--template", required=True, help="detector artefact to take the metadata from")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    feat = json.loads(Path(args.features).read_text())
    items = feat["items"]
    tmpl = json.loads(Path(args.template).read_text())
    t_old = tmpl["test"]

    n = len(items)
    test = {
        "post_ids": [it["post_id"] for it in items],
        "probs": [it["probs"] for it in items],
        "mc_var": [it["mc_var"] for it in items],
        "entropy_norm": [it["entropy"] for it in items],
        "margin": [it["margin"] for it in items],
    }
    for key in ("tokens", "annotators", "majority"):
        if key in t_old and len(t_old[key]) == n:
            test[key] = t_old[key]

    out = {k: v for k, v in tmpl.items() if k != "test"}
    out["test"] = test
    out["score_convention"] = ("deterministic pass of the saved checkpoint as the score; mc_var from "
                              f"{feat.get('config', {}).get('mc_dropout_K')} seeded dropout-active passes")
    out["rebuilt_from"] = str(args.features)
    out["rebuilt_from_template"] = str(args.template)
    Path(args.out).write_text(json.dumps(out))
    print(f"wrote {args.out} ({n} test items, score = deterministic pass)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
