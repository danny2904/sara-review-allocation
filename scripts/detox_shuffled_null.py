#!/usr/bin/env python3
"""detox_shuffled_null.py — the pre-registered shuffled-control statistic, calibrated by a seed null.

The frozen pre-registration (notes/STEP2_PREREG.md) required the shuffled control's AUC(dL > 0) to sit in
[0.45, 0.55], the band that held on Civil Comments (Stage B: 0.495). On Wikipedia Detox the seed-42 draw
is 0.669. This script asks what the statistic's own null is on each corpus: the same estimator fitted to a
permuted dev target (`np.random.default_rng(seed).permutation(y_dev)`), predicted on the same test split,
**twenty times** with different permutations (seeds 1000-1019), beside the seed-42 draw that the pipeline
reports. It is a diagnostic of the check, not a re-run of the endpoint.

Writes numbers/SECOND_detox_shuffled_null.json. Read with the note; no endpoint number changes here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vera import metrics as mt  # noqa: E402
from vera.review_cc import cost_matrix_cc, review_value_cc  # noqa: E402

SEED = 42
NULL_SEEDS = list(range(1000, 1020))


def _load(p):
    return json.loads(Path(p).read_text())


def _dl(items, cost):
    probs = np.column_stack([np.array([r["prob_normal"] for r in items], float),
                             np.array([r["prob_toxic"] for r in items], float)])
    f = np.array([r.get("tox_frac", r.get("f")) for r in items], float)
    return review_value_cc(probs, f, items=[{"tox_frac": x} for x in f], cost=cost, draws=0)["dL"]


def run(path_dev: str, path_test: str, cost) -> dict:
    dev, test = _load(path_dev), _load(path_test)
    names = dev["feature_blocks"]["U"] + dev["feature_blocks"]["D"]

    def mat(rows):
        return np.column_stack([np.array([r[n] for r in rows], float) for n in names])

    Xd, Xt = mat(dev["items"]), mat(test["items"])
    yd, yt = _dl(dev["items"], cost), _dl(test["items"], cost)
    pos = (yt > 0).astype(int)

    def fit_auc(seed: int) -> float:
        rng = np.random.default_rng(seed)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=SEED)
        m.fit(Xd, rng.permutation(yd))
        return float(mt.auc(m.predict(Xt), pos))

    seed42 = fit_auc(SEED)
    null = [fit_auc(s) for s in NULL_SEEDS]
    a = np.array(null)
    out = {"seed42_auc": seed42, "null_seeds": NULL_SEEDS, "null_auc": null,
           "null_mean": float(a.mean()), "null_sd": float(a.std(ddof=1)),
           "null_min": float(a.min()), "null_max": float(a.max()),
           "z_of_seed42_vs_null": float((seed42 - a.mean()) / a.std(ddof=1)),
           "null_mean_plus_minus_3sd": [float(a.mean() - 3 * a.std(ddof=1)),
                                        float(a.mean() + 3 * a.std(ddof=1))],
           "seed42_within_3sd": bool(abs(seed42 - a.mean()) <= 3 * a.std(ddof=1))}
    print(f"{path_dev.split('/')[-1]}: seed42 {seed42:.4f}; null mean {a.mean():.3f} sd {a.std(ddof=1):.3f} "
          f"range [{a.min():.3f}, {a.max():.3f}] z {out['z_of_seed42_vs_null']:+.1f}", flush=True)
    return out


def main() -> int:
    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    cost = cost_matrix_cc(cfg)
    res_dir = ROOT / "results" / "detox"
    out = {
        "why": "null calibration of the pre-registered shuffled-control statistic; diagnostic only",
        "statistic": "AUC(dL > 0) on the test split of the HistGB regressor fitted to a permuted dev dL target",
        "features": "the U+D deployable blocks of the corpus",
        "detox": run(str(res_dir / "features_detox_dev.json"), str(res_dir / "features_detox_test.json"), cost),
        "civil_comments": run(str(ROOT / "results" / "cc" / "features_cc_dev.json"),
                              str(ROOT / "results" / "cc" / "features_cc_test.json"), cost),
    }
    (ROOT / "numbers" / "SECOND_detox_shuffled_null.json").write_text(json.dumps(out, indent=1))
    print("wrote numbers/SECOND_detox_shuffled_null.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
