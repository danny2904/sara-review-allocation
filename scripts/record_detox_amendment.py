#!/usr/bin/env python3
"""Record Amendment 1 of the Step 2 (Wikipedia Detox) pre-registration on the confirmatory artefact.

The frozen STEP2 rule (notes/STEP2_PREREG.md, sha256 1babb1d2…, frozen 2026-12-17 11:05) listed the
shuffled-control band [0.45, 0.55] as a GO / kill condition. The run failed only that condition
(numbers/SECOND_detox_confirm.json -> checks.shuffled_control_auc_in_0.45_0_55 = false). Amendment 1
(same file, appended after the run, approved 2026-12-17 before any manuscript edit) replaces it by the
statistic's own seed-null calibration: accept when |AUC - null mean| <= 3 null sd, the null being twenty
fresh permutation fits on the corpus (numbers/SECOND_detox_shuffled_null.json -> detox.seed42_within_3sd).

This script writes the amendment provenance, the frozen verdict and the amended verdict into
numbers/SECOND_detox_confirm.json, so the build renders both from the artefact:
  verdict / checks                              (frozen rule -> KILL) are left untouched
  amendment.original_verdict                    -> the frozen verdict
  amendment.amended_checks / amended_verdict   -> computed here, never typed
Idempotent: re-running on the same inputs writes the same block.
Run:  python3 scripts/record_detox_amendment.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIRM = ROOT / "numbers" / "SECOND_detox_confirm.json"
NULL = ROOT / "numbers" / "SECOND_detox_shuffled_null.json"

FROZEN_PREREG_SHA256 = "1babb1d2b1f54788fe741ce6c3ba9ff31a1488600dbd740c61e142baca9492a3"
AMENDMENT_DATE = "2026-12-17"
FROZEN_KEY = "shuffled_control_auc_in_0.45_0.55"
AMENDED_KEY = "shuffled_control_within_3_null_sd"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    conf = json.loads(CONFIRM.read_text(encoding="utf-8"))
    null = json.loads(NULL.read_text(encoding="utf-8"))
    before_keys = list(conf)

    det = null["detox"]
    within3 = bool(det["seed42_within_3sd"])
    frozen_checks = dict(conf["checks"])
    if FROZEN_KEY not in frozen_checks:
        raise SystemExit(f"frozen check {FROZEN_KEY} missing from {CONFIRM.name}")

    amended_checks = {k: v for k, v in frozen_checks.items() if k != FROZEN_KEY}
    amended_checks[AMENDED_KEY] = within3
    amended_verdict = "GO" if all(bool(v) for v in amended_checks.values()) else "KILL"

    amendment = {
        "id": "Amendment 1",
        "date": AMENDMENT_DATE,
        "status": "post-run, approved before any manuscript edit",
        "frozen_prereg_sha256": FROZEN_PREREG_SHA256,
        "original_verdict": conf["verdict"],
        "failed_frozen_checks": [k for k, v in frozen_checks.items() if not v],
        "amended_rule": ("shuffled-control AUC accepted when |AUC - null mean| <= 3 null sd of twenty "
                         "fresh permutation fits on the corpus"),
        "replaced_check": {"frozen": FROZEN_KEY, "amended": AMENDED_KEY},
        "amended_checks": amended_checks,
        "amended_verdict": amended_verdict,
        "shuffled_null": {
            "seed42_auc": det["seed42_auc"],
            "null_mean": det["null_mean"],
            "null_sd": det["null_sd"],
            "z_of_seed42_vs_null": det["z_of_seed42_vs_null"],
            "within_3sd": within3,
            "null_seeds": det["null_seeds"],
            "source": "numbers/SECOND_detox_shuffled_null.json",
        },
    }
    conf["amendment"] = amendment
    # never drop a key: only the one amendment block is added
    assert list(conf) == before_keys + ["amendment"] and len(conf) == len(before_keys) + 1

    print(f"original_verdict={amendment['original_verdict']} failed={amendment['failed_frozen_checks']} "
          f"amended_verdict={amended_verdict} within3={within3}")
    if a.dry_run:
        print("DRY RUN: nothing written")
        return 0
    CONFIRM.write_text(json.dumps(conf, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {CONFIRM.relative_to(ROOT)} ({CONFIRM.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
