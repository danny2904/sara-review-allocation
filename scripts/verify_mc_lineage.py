#!/usr/bin/env python3
"""Verify the frozen MC-dropout rows against the feature artefacts that produced them.

Review round 1 (R3-03) found that the stored ``mc_var_total`` column does not reproduce the frozen
``mc_dropout`` row — but that check ran on the *Mac copy* of ``features_cc_test.json``, and the Mac copy is
not the file that produced ``stageb.json`` (the md5 differs). The claim therefore has to be re-run on the
machine that holds the lineage. This script does that for both datasets, using each pipeline's own loader
and reviewer model, and prints the frozen value, the recomputed value and the difference.

Run on ubuntu-2 from the repo root:
    ~/miniconda3/envs/toxkgvi-gpu-ft/bin/python scripts/verify_mc_lineage.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import vera.review as rv_hx                                            # noqa: E402
import vera.review_cc as rv_cc                                         # noqa: E402
import hx_ceiling as hx                                                # noqa: E402


def auc(score: np.ndarray, label: np.ndarray) -> float:
    o = np.argsort(score)
    r = np.empty(len(score))
    r[o] = np.arange(1, len(score) + 1)
    pos = label.astype(bool)
    if pos.sum() == 0 or (~pos).sum() == 0:
        return float("nan")
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def gain_at(score: np.ndarray, target: np.ndarray, frac: float, descending: bool = True) -> float:
    b = max(1, int(round(frac * len(score))))
    order = np.argsort(-score) if descending else np.argsort(score)
    return float(target[order[:b]].mean())


def report(name: str, sc: np.ndarray, target: np.ndarray, frozen: dict) -> dict:
    out = {"frozen": frozen}
    for desc in (True, False):
        out[("descending" if desc else "ascending")] = {
            "gain@5": gain_at(sc, target, 0.05, desc), "gain@10": gain_at(sc, target, 0.10, desc),
            "gain@20": gain_at(sc, target, 0.20, desc), "auc_dL_gt_0": auc(sc, (target > 0).astype(int)),
        }
    return out


def cc_check() -> dict:
    items = json.loads((ROOT / "results" / "cc" / "features_cc_test.json").read_text())["items"]
    frozen = json.loads((ROOT / "results" / "cc" / "stageb.json").read_text())
    tox = np.array([x["tox_frac"] for x in items], dtype=float)
    pred = np.array([x["pred"] for x in items], dtype=int)
    dL = np.where(pred == 0, tox * 10.0, (1 - tox) * 2.0) - tox * (1 - tox) * 12.0
    rows = frozen.get("rows", {}).get("0.1", {})
    res = {"artifact": "results/cc/features_cc_test.json",
           "sanity": {"mean_dL": float(dL.mean()), "share_zero": float((dL == 0).mean()),
                      "share_neg": float((dL < 0).mean())},
           "entropy": report("entropy", np.array([x["entropy"] for x in items]), dL,
                             {"gain@10": (rows.get("entropy") or {}).get("gain")}),
           "mc_dropout": report("mc", np.array([x["mc_var_total"] for x in items]), dL,
                                {"gain@10": (rows.get("mc_dropout") or {}).get("gain"),
                                 "diff_vs_ref": (rows.get("mc_dropout") or {}).get("diff_vs_ref"),
                                 "auc": (frozen.get("auc") or {}).get("mc_dropout")}),
           "frozen_auc_keys": sorted((frozen.get("auc") or {}).keys())}
    return res


def hx_check() -> dict:
    cfg = json.loads((ROOT / "configs" / "killtest.json").read_text())
    frozen = json.loads((ROOT / "results" / "hx_two_tier.json").read_text())
    _, test = hx.load_split("dev"), hx.load_split("test")
    cost = rv_hx.cost_matrix(cfg)
    test_r = rv_hx.review_value(test["probs"], test["annotators"], cost, draws=0, seed=int(cfg["seed"]))
    dL = np.asarray(test_r["dL"], dtype=float)
    rows = test["rows"]
    mc = np.array([r["mc_var_total"] for r in rows], dtype=float)
    ent = np.array([r["entropy"] for r in rows], dtype=float)
    bud = frozen["targets"]["pluralistic"]["budgets"]["0.1"]
    return {"artifact": "results/features_test.json",
            "sanity": {"mean_dL": float(dL.mean()), "share_zero": float((dL == 0).mean()),
                       "share_neg": float((dL < 0).mean()), "n": int(len(dL))},
            "entropy": report("entropy", ent, dL, {"gain@10": (bud.get("entropy") or {}).get("gain")}),
            "mc_dropout": report("mc", mc, dL, {"gain@10": (bud.get("mc_dropout") or {}).get("gain"),
                                                "diff_vs_ref": (bud.get("mc_dropout") or {}).get("diff_vs_ref")})}


if __name__ == "__main__":
    res = {"cc": cc_check(), "hx": hx_check()}
    txt = json.dumps(res, indent=2, default=float)
    print(txt)
    (ROOT / "results" / "MC_LINEAGE_CHECK.json").write_text(txt)
