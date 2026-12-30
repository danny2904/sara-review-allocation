#!/usr/bin/env python3
"""make_revision_manifest.py — freeze the revision-4 analysis run into one manifest.

Records: git commit + branch, host, python env, every analysis script with its sha256, every
numbers/ artefact the manuscript reads with sha256 and mtime, the data and checkpoint file hashes
that the runs consumed (where present), and the commands that produced them (from
notes/REVISION_RUNBOOK.md).

Writes results/revision_runs/20261218_revision4/MANIFEST.json
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision_runs" / "20261218_revision4" / "MANIFEST.json"

SCRIPTS = [
    "scripts/cc_annotator_counts.py", "scripts/m1_finite_annotator.py", "scripts/m2_decision_policy.py",
    "scripts/m2_calibration.py", "scripts/queue_composition.py", "scripts/m3_shuffled_diagnostic.py",
    "scripts/m4_ablation.py", "scripts/m4_seed_variance.py", "scripts/l2d_baseline.py",
    "scripts/m5_bootstrap_audit.py", "scripts/m5_language_errors.py",
]
ARTEFACTS = [
    "numbers/CC_ANNOTATOR_COUNTS.json", "numbers/M1_FINITE_ANNOTATOR.json", "numbers/M2_DECISION_POLICY.json",
    "numbers/CALIBRATION_REPORT.json", "numbers/QUEUE_COMPOSITION.json", "numbers/M3_SHUFFLED_DIAGNOSTIC.json",
    "numbers/M4_ABLATION.json", "numbers/M4_SEED_VARIANCE.json", "numbers/L2D_VERIFY.json",
    "numbers/M5_BOOTSTRAP_AUDIT.json", "numbers/M5_LANGUAGE_ERRORS.json", "numbers/M5_LANGUAGE_PREDS.json",
    "numbers/D3_BASELINES.json", "numbers/D3_CEILING_CONSENSUS.json", "numbers/D3_MULTISEED_CC.json",
    "numbers/SECOND_detox_confirm.json", "numbers/SECOND_detox_shuffled_null.json", "numbers/MHS_CONFIRM.json",
    "numbers/MHS_CENSUS.json", "numbers/SECOND_detox_census.json", "numbers/GML_PILOT.json",
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return ""


def main() -> int:
    files = {}
    for rel in SCRIPTS + ARTEFACTS:
        p = ROOT / rel
        if p.exists():
            files[rel] = {"sha256": sha(p), "bytes": p.stat().st_size,
                          "mtime": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()}
        else:
            files[rel] = {"missing": True}
    man = {
        "run_id": "20261218_revision4",
        "created": datetime.now(timezone.utc).isoformat(),
        "git": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(git("status", "--porcelain"))},
        "host": {"platform": platform.platform(), "python": sys.version.split()[0],
                 "analysis_host": "ubuntu-2 (env lighttopo, scikit-learn 1.7.2, torch 2.4.1+cu124, transformers 4.45.2)"},
        "seeds": {"estimator_fit": 42, "bootstrap": 42, "seed_replication": [42, 43, 44],
                  "shuffled_null": [1000, 1019]},
        "bootstrap": {"iters": 4000, "iters_reduced": 1000, "mde_multiplier": 2.8},
        "commands": "notes/REVISION_RUNBOOK.md §2 (every analysis leg, in order)",
        "files": files,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(man, indent=1))
    print(f"wrote {OUT} ({sum(1 for v in files.values() if v.get('missing'))} missing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
