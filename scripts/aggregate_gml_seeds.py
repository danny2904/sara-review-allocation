#!/usr/bin/env python3
"""Fold the per-seed G-ML language runs into one artefact.

`gml_pilot.py` writes one file per checkpoint (seed 42, 43, 44 of the XLM-R member). The manuscript wants one
object: per language the AUC at each seed, its median and range, the per-seed medians and the gate verdict each
seed produced. Nothing is recomputed beyond a median and a range, so the folded file cannot drift from the runs.

    python3 scripts/aggregate_gml_seeds.py            # writes numbers/GML_PILOT_3SEED.json
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
NUM = HERE / "numbers"
SOURCES = [(seed, NUM / ("GML_PILOT.json" if seed == 42 else "GML_PILOT_seed%d.json" % seed))
           for seed in (42, 43, 44)]


def main() -> int:
    runs = {}
    for seed, path in SOURCES:
        if not path.exists():
            raise SystemExit("missing %s — run gml_pilot.py for seed %d first" % (path.name, seed))
        runs[seed] = json.loads(path.read_text(encoding="utf-8"))

    langs = [r["language"] for r in runs[42]["languages"]]
    rows = []
    for lang in langs:
        aucs = {seed: next(r["auc_risk_error"] for r in runs[seed]["languages"]
                           if r["language"] == lang) for seed, _ in SOURCES}
        vals = list(aucs.values())
        rows.append({
            "language": lang,
            "n": next(r["n"] for r in runs[42]["languages"] if r["language"] == lang),
            "auc": aucs,
            "median": statistics.median(vals),
            "range": [min(vals), max(vals)],
        })

    out = {
        "seeds": [seed for seed, _ in SOURCES],
        "checkpoint_family": ranges_of(runs),
        "statistic": runs[42].get("statistic"),
        "n_languages": len(rows),
        "languages": sorted(rows, key=lambda r: r["language"]),
        "per_seed_median": {str(s): runs[s]["median_auc_risk_error"] for s, _ in SOURCES},
        "per_seed_gate": {str(s): runs[s]["gate_G_ML"] for s, _ in SOURCES},
        "gate_rule": runs[42].get("gate_rule"),
        "median_of_medians": statistics.median([runs[s]["median_auc_risk_error"] for s, _ in SOURCES]),
        "sources": [p.name for _s, p in SOURCES],
    }
    (NUM / "GML_PILOT_3SEED.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote numbers/GML_PILOT_3SEED.json — %d languages x %d seeds" % (len(rows), len(SOURCES)))
    for seed, _p in SOURCES:
        print("   seed %d: median %.4f, gate %s" % (seed, runs[seed]["median_auc_risk_error"],
                                                    runs[seed]["gate_G_ML"]))
    return 0


def ranges_of(runs) -> list[str]:
    """The checkpoint each seed scored, relative to the results tree."""
    out = []
    for seed, _p in SOURCES:
        ck = runs[seed].get("checkpoint", "")
        tail = ck.split("results/cc/")[-1] if "results/cc/" in ck else ck
        out.append("seed%d/%s" % (seed, tail))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
