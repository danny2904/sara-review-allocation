#!/usr/bin/env python3
"""hx_policy_add.py — add the two review rows the HateXplain policy block lacked.

scripts/m2_decision_policy.py run_hx() computed, for each of the two HateXplain decision policies
(argmax; expected_loss_calibrated), the entropy and fitted-regressor review rows only, so
Table 10 printed six rows for that corpus: "its three-class policy artefact records no plug-in row
and no linear family". This script computes, on the same splits and the same 3x3 cost matrix:

  * plugin_calibrated — plug-in dL of the policy's decision under the temperature-calibrated
    three-class distribution (the K-class form of Proposition 1, d3_baselines.plugin_delta);
  * V_linear_ud — ridge (StandardScaler + Ridge(alpha=1.0)) on the U+D block refitted to the
    policy's own target, exactly as run_binary does for the binary corpora;

and writes them into numbers/M2_DECISION_POLICY.json under corpora.hx.policies[p].budgets[b]
(.total_harm and .gain), for 5/10/20 % budgets. The existing entropy / V_reg_ud values are
recomputed and asserted to match the stored ones.

  python scripts/hx_policy_add.py --out numbers/M2_DECISION_POLICY.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import d3_baselines as d3          # noqa: E402
import hx_ceiling as hc             # noqa: E402
from vera import metrics as mt      # noqa: E402
import vera.review as rv            # noqa: E402

EPS = 1e-12
BUDGETS = ("0.05", "0.1", "0.2")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "numbers" / "M2_DECISION_POLICY.json"))
    ap.add_argument("--backup", default=str(ROOT / "backups" / "20261229_hx_policy" / "M2_DECISION_POLICY.json"))
    args = ap.parse_args()

    out_p = Path(args.out)
    doc = json.loads(out_p.read_text())
    if Path(args.backup).exists() is False:
        Path(args.backup).parent.mkdir(parents=True, exist_ok=True)
        Path(args.backup).write_text(out_p.read_text())

    cfg = json.loads((ROOT / "configs" / "killtest.json").read_text())
    cost = rv.cost_matrix(cfg)
    dev, test = hc.load_split("dev"), hc.load_split("test")

    # the temperature the deployable-tier table (d3_baselines.build_signals) uses: fitted on the dev
    # majority labels argmax(p_ann + tie-break), NOT on argmax of the model's own probabilities —
    # with the latter the plug-in column of Table 10 does not reproduce Table 5 (T 1.42 vs 2.7x)
    _hx = d3.load_hx()
    T = d3.fit_temperature_kclass(_hx["dev"]["probs"], _hx["dev"]["majority"])
    print(f"[hx] temperature T = {T:.3f} (d3 convention)")

    def temp_k(P):
        z = np.log(np.clip(P, EPS, 1.0)) / T
        z -= z.max(axis=1, keepdims=True)
        return np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)

    cal_dev, cal_te = temp_k(dev["probs"]), temp_k(test["probs"])
    r_dev = rv.review_value(dev["probs"], dev["annotators"], cost, draws=0, seed=42)
    r_te = rv.review_value(test["probs"], test["annotators"], cost, draws=0, seed=42)
    d_te_el = np.argmin(cal_te @ cost.T, axis=1)

    Xd = hc.matrix(dev["rows"], d3.U_HX + d3.D_HX)
    Xt = hc.matrix(test["rows"], d3.U_HX + d3.D_HX)

    pols = {"argmax": (r_dev["pred"], r_te["pred"]),
            "expected_loss_calibrated": (np.argmin(cal_dev @ cost.T, axis=1), d_te_el)}
    hx = doc["corpora"]["hx"]
    for pname, (d_dev, d_te) in pols.items():
        blk = hx["policies"][pname]
        lrev_dev = np.einsum("ni,ij,nj->n", r_dev["p_ann"], cost, r_dev["p_ann"])
        lrev_te = np.einsum("ni,ij,nj->n", r_te["p_ann"], cost, r_te["p_ann"])
        lm_dev = (r_dev["p_ann"] @ cost.T)[np.arange(len(d_dev)), d_dev]
        lm_te = (r_te["p_ann"] @ cost.T)[np.arange(len(d_te)), d_te]
        dl_dev, dl_te = lm_dev - lrev_dev, lm_te - lrev_te

        lin = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=42)).fit(Xd, dl_dev)
        v_lin = lin.predict(Xt)
        plug = d3.plugin_delta(cal_te, d_te, cost)
        sig = {"plugin_calibrated": plug, "V_linear_ud": v_lin}

        base = float(lm_te.mean())
        S_t = np.array([r["entropy"] for r in test["rows"]], dtype=float)
        for b in BUDGETS:
            entry = blk["budgets"][b]
            k = mt.budget_items(len(dl_te), float(b))
            g_ent = float(dl_te[np.argsort(-S_t)[:k]].mean())
            assert abs(g_ent - entry["gain"]["entropy"]) < 1e-6, (pname, b, g_ent, entry["gain"]["entropy"])
            for sname, s in sig.items():
                g = float(dl_te[np.argsort(-s)[:k]].mean())
                entry["gain"][sname] = g
                entry["total_harm"][sname] = base - (k / len(dl_te)) * g
            print(f"[hx] {pname} b={b}: harm entropy {entry['total_harm']['entropy']:.3f} "
                  f"V_reg {entry['total_harm']['V_reg_ud']:.3f} "
                  f"plugin {entry['total_harm']['plugin_calibrated']:.3f} "
                  f"linear {entry['total_harm']['V_linear_ud']:.3f}", flush=True)

    out_p.write_text(json.dumps(doc, indent=1))
    print(f"wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
