#!/usr/bin/env python3
"""Assemble the inference-cost vs gain-per-slot table from existing artefacts (no model rerun)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
S = json.loads((R / "manuscript/stats.json").read_text())
D3 = json.loads((R / "numbers/D3_BASELINES.json").read_text())
M4 = json.loads((R / "numbers/M4_ABLATION_CI.json").read_text())
LAT = json.loads((R / "numbers/LATENCY_PROBE.json").read_text())

ms = LAT["blocks_ms_per_item"]
passes = LAT["passes"]
out = {"stage": "pareto-compute-gain-2026-12-24", "device": LAT["device_name"],
       "batch": LAT["batch"], "max_len": LAT["max_len"],
       "latency_note": "measured on Civil Comments checkpoints, RTX 4060 Ti, batch 32, max_len 128",
       "blocks_ms_per_item": ms, "passes": passes, "corpora": {}}
for name in ("cc", "detox", "hx", "mhs"):
    ep = S["rev4"]["m1"]["corpora"][name]["endpoint"]["y_plugin"]["0.1"]
    b3 = D3["corpora"][name]["budgets"]["0.1"]
    b4 = M4["corpora"][name]
    ent = ep["entropy"]["gain"]
    rows = [
        {"signal": "Entropy (reference)", "key": "entropy", "ms": ms["pred_only"], "passes": passes["pred_only"],
         "gain": ent, "delta_vs_entropy": 0.0},
        {"signal": "Plug-in dL, calibrated", "key": "plugin_calib", "ms": ms["pred_only"], "passes": passes["pred_only"],
         "gain": b3["plugin_calib"]["gain"], "delta_vs_entropy": b3["plugin_calib"]["diff_vs_ref"]},
        {"signal": "V linear, U+D", "key": "V_lin_ud", "ms": ms["U_D"], "passes": passes["U_D"],
         "gain": ep["V_lin"]["gain"], "delta_vs_entropy": ep["V_lin"]["diff_vs_ref"]},
        {"signal": "V regressor, U+D", "key": "V_reg_ud", "ms": ms["U_D"], "passes": passes["U_D"],
         "gain": ep["V_reg"]["gain"], "delta_vs_entropy": ep["V_reg"]["diff_vs_ref"]},
        {"signal": "D + pred (cheap block)", "key": "D_plus_pred", "ms": ms["D_pred"], "passes": passes["D_pred"],
         "gain": b4["blocks"]["D_plus_pred"]["gain"],
         "delta_vs_entropy": b4["blocks"]["D_plus_pred"]["gain"] - ent},
    ]
    out["corpora"][name] = {"entropy": ent, "oracle": ep["oracle"]["gain"],
                           "speedup_UD_vs_Dpred": ms["U_D"] / ms["D_pred"], "rows": rows}
# GHC: gains from the frozen v2 budget artefact; no calibrated plug-in was fitted there and no
# separate GHC latency probe exists (same encoder architecture as CC).
C5 = json.loads((R / "numbers/C5_GHC_v2.json").read_text())
b5 = C5["budgets"]["0.10"]
ab5 = C5["ablation"]
out["corpora"]["ghc"] = {
    "entropy": b5["entropy"]["gain"], "oracle": b5["oracle"]["gain"],
    "speedup_UD_vs_Dpred": ms["U_D"] / ms["D_pred"],
    "latency_note": "no separate GHC latency probe; same three-encoder architecture",
    "rows": [
        {"signal": "Entropy (reference)", "key": "entropy", "ms": ms["pred_only"], "passes": passes["pred_only"],
         "gain": b5["entropy"]["gain"], "delta_vs_entropy": 0.0},
        {"signal": "Plug-in dL, calibrated", "key": "plugin_calib", "ms": ms["pred_only"], "passes": passes["pred_only"],
         "gain": None, "delta_vs_entropy": None},
        {"signal": "V linear, U+D", "key": "V_lin_ud", "ms": ms["U_D"], "passes": passes["U_D"],
         "gain": b5["V_reg_UD_linear"]["gain"], "delta_vs_entropy": b5["V_reg_UD_linear"]["diff_vs_ref"]},
        {"signal": "V regressor, U+D", "key": "V_reg_ud", "ms": ms["U_D"], "passes": passes["U_D"],
         "gain": b5["V_reg_UD"]["gain"], "delta_vs_entropy": b5["V_reg_UD"]["diff_vs_ref"]},
        {"signal": "D + pred (cheap block)", "key": "D_plus_pred", "ms": ms["D_pred"], "passes": passes["D_pred"],
         "gain": ab5["blocks"]["D_plus_pred"]["gain_10"],
         "delta_vs_entropy": ab5["blocks"]["D_plus_pred"]["gain_10"] - b5["entropy"]["gain"]},
    ],
}
(R / "numbers/PARETO_COMPUTE_GAIN.json").write_text(json.dumps(out, indent=1))
print("wrote numbers/PARETO_COMPUTE_GAIN.json")
