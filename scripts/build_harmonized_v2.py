#!/usr/bin/env python3
"""build_harmonized_v2.py — assemble the frozen harmonized-v2 outputs from numbers artefacts.

Reads (all read only):
  numbers/D3_MULTISEED_CC_5SEED.json, numbers/HX_MULTISEED.json, numbers/MHS_MULTISEED.json,
  numbers/DETOX_MULTISEED.json, numbers/C5_GHC_v2.json, numbers/ghc_harmonized_v2/seed{43..46}.json,
  numbers/M3_SHUFFLED_DIAGNOSTIC.json, numbers/SECOND_detox_shuffled_null.json, numbers/MHS_CONFIRM.json,
  numbers/HX_SHUFFLED_NULL.json
Writes into artifacts/sara_harmonized_v2/:
  harmonized_seed_results.csv, harmonized_summary.json, harmonized_report.md
Rules are the frozen ones in artifacts/sara_harmonized_v2/PROTOCOL_FROZEN_v2.md (sha256 recorded).
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics as st
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = ROOT / "numbers"
OUT = ROOT / "artifacts" / "sara_harmonized_v2"
CORPORA = ["civil_comments", "hatexplain", "measuring_hate_speech", "wikipedia_detox", "gab_hate_corpus"]
SEEDS = [42, 43, 44, 45, 46]


def jload(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _f(x):
    try:
        return float(x)
    except Exception:
        return None


# ---------- per-corpus loaders returning rows {seed: {...}} ----------

def load_cc():
    d = jload(NUM / "D3_MULTISEED_CC_5SEED.json")
    rows = {}
    for s, ps in d["per_seed"].items():
        rows[int(s)] = _row_from_budget_block(ps, macro=False)
    return rows


def load_hx():
    d = jload(NUM / "HX_MULTISEED.json")
    return {int(s): _row_from_budget_block(ps, macro=True) for s, ps in d["per_seed"].items()}


def load_mhs():
    d = jload(NUM / "MHS_MULTISEED.json")
    return {int(s): _row_from_budget_block(ps, macro=False) for s, ps in d["per_seed"].items()}


def load_detox():
    d = jload(NUM / "DETOX_MULTISEED.json")
    return {int(s): _row_from_budget_block(ps, macro=False) for s, ps in d["per_seed"].items()}


def _row_from_budget_block(ps: dict, macro: bool) -> dict:
    b = ps["budgets"]
    def dd(bud):
        v = b[bud]["V_reg"]
        return _f(v.get("diff_vs_ref")), _f(v.get("mde"))
    d10, det = dd("0.1")
    d05, _ = dd("0.05")
    d20, _ = dd("0.2")
    v10 = b["0.1"]["V_reg"]
    mm = ps.get("member_metrics", {})
    f1 = {}
    for k, vv in mm.items():
        short = k.split("/")[-1]
        val = vv.get("f1_macro") if macro else vv.get("f1_toxic")
        if val is None:
            val = vv.get("f1_macro", vv.get("f1_toxic"))
        f1[short] = _f(val)
    return {"delta_10": d10, "det_10": det, "delta_05": d05, "delta_20": d20,
            "ci_low": _f(v10.get("diff_ci_low")), "ci_high": _f(v10.get("diff_ci_high")),
            "p": _f(v10.get("p_gt_ref")), "headroom_closed": _f(v10.get("headroom_closed_vs_entropy")),
            "member_f1": f1, "macro": macro}


def load_ghc():
    rows = {}
    d42 = jload(NUM / "C5_GHC_v2.json")
    rows[42] = _row_from_ghc(d42)
    gd = NUM / "ghc_harmonized_v2"
    for s in (43, 44, 45, 46):
        p = gd / f"seed{s}.json"
        if p.exists():
            rows[s] = _row_from_ghc(jload(p))
    return rows


def _row_from_ghc(d: dict) -> dict:
    b = d["budgets"]
    b10 = b["0.10"]
    v10 = b10["V_reg_UD"]
    ci = b10.get("ci") or [v10.get("diff_ci_low"), v10.get("diff_ci_high")]
    return {"delta_10": _f(b10.get("delta")), "det_10": _f(v10.get("mde")),
            "delta_05": _f(b.get("0.05", {}).get("delta")), "delta_20": _f(b.get("0.20", {}).get("delta")),
            "ci_low": _f(ci[0]), "ci_high": _f(ci[1]), "p": _f(b10.get("pr_boot_pos")),
            "headroom_closed": _f(b10.get("headroom_closed")),
            "member_f1": {k: _f(v) for k, v in d.get("member_test_f1", {}).items()},
            "macro": False,
            "ghc_shuffled": {k: d.get("shuffled_control", {}).get(k) for k in
                             ("mean", "sd", "sd_ddof1", "z_of_delta_vs_null")}}


# ---------- controls ----------

def controls():
    out = {}
    m3 = jload(NUM / "M3_SHUFFLED_DIAGNOSTIC.json")
    for name, key in (("civil_comments", "cc"),):
        v = m3[key]
        obs = v["frozen_seed42"]; nm = v["null20"]["mean"]; ns = v["null20"]["sd"]
        out[name] = {"stat": "auc", "observed": obs, "null_mean": nm, "null_sd": ns,
                     "z": (obs - nm) / ns, "pass": abs(obs - nm) <= 3.0 * ns,
                     "source": "numbers/M3_SHUFFLED_DIAGNOSTIC.json"}
    v = jload(NUM / "SECOND_detox_shuffled_null.json")["detox"]
    obs, nm, ns = v["seed42_auc"], v["null_mean"], v["null_sd"]
    out["wikipedia_detox"] = {"stat": "auc", "observed": obs, "null_mean": nm, "null_sd": ns,
                              "z": (obs - nm) / ns, "pass": abs(obs - nm) <= 3.0 * ns,
                              "source": "numbers/SECOND_detox_shuffled_null.json"}
    mc = jload(NUM / "MHS_CONFIRM.json")["shuffled_null"]
    obs, nm, ns = mc.get("observed_control", mc.get("seed42_auc")), mc["null_mean"], mc["null_sd"]
    out["measuring_hate_speech"] = {"stat": "auc", "observed": obs, "null_mean": nm, "null_sd": ns,
                                    "z": (obs - nm) / ns, "pass": abs(obs - nm) <= 3.0 * ns,
                                    "source": "numbers/MHS_CONFIRM.json shuffled_null"}
    hx = jload(NUM / "HX_SHUFFLED_NULL.json")["blocks"]["ALL"]
    obs, nm, ns = hx["seed42_auc"], hx["null_mean"], hx["null_sd"]
    out["hatexplain"] = {"stat": "auc", "observed": obs, "null_mean": nm, "null_sd": ns,
                         "z": (obs - nm) / ns, "pass": abs(obs - nm) <= 3.0 * ns,
                         "source": "numbers/HX_SHUFFLED_NULL.json blocks.ALL"}
    g = jload(NUM / "C5_GHC_v2.json")["shuffled_control"]
    nm, ns = g["mean"], g["sd_ddof1"]
    obs = 0.4471281283155464  # seed-42 Delta@10% (C5_GHC_v2 budgets 0.10 delta)
    obs = jload(NUM / "C5_GHC_v2.json")["budgets"]["0.10"]["delta"]
    out["gab_hate_corpus"] = {"stat": "delta_advantage", "observed": obs, "null_mean": nm, "null_sd": ns,
                              "z": (obs - nm) / ns, "pass": obs > nm + 3.0 * ns,
                              "source": "numbers/C5_GHC_v2.json shuffled_control"}
    return out


# ---------- degenerate floor ----------

def degenerate(corpus: str, row: dict):
    """R3: returns (bool, note)."""
    f1 = row["member_f1"]
    if not f1:
        return None, ""
    if corpus == "hatexplain":
        lo = min(f1.values())
        return lo < 0.35, f"macro_f1_min={lo:.4f} floor=0.35"
    if corpus == "gab_hate_corpus":
        m = st.mean(f1.values())
        return m < 0.489, f"mean3_member_f1={m:.4f} floor=0.489"
    lo = min(f1.values())
    return lo < 0.50, f"member_f1_min={lo:.4f} floor=0.50"


def note_column(corpus: str, seed: int, row: dict) -> str:
    if corpus == "wikipedia_detox" and seed == 43:
        prim = row["member_f1"].get("xlm-roberta-base")
        if prim is not None and prim < 0.80:
            return f"legacy note: primary F1 {prim:.3f} < 0.80 legacy condition (not degenerate under v2)"
    return ""


def seed_source(corpus: str, seed: int) -> str:
    if corpus == "wikipedia_detox":
        return "reused" if seed in (42, 43, 44) else "new"
    if corpus == "gab_hate_corpus":
        return "reused" if seed == 42 else "new"
    return "reused"


def main() -> int:
    corpora_rows = {"civil_comments": load_cc(), "hatexplain": load_hx(),
                    "measuring_hate_speech": load_mhs(), "wikipedia_detox": load_detox(),
                    "gab_hate_corpus": load_ghc()}
    ctrl = controls()

    csv_rows = []
    summary = {"protocol": "artifacts/sara_harmonized_v2/PROTOCOL_FROZEN_v2.md",
               "protocol_md_sha256": hashlib.sha256((OUT / "PROTOCOL_FROZEN_v2.md").read_bytes()).hexdigest(),
               "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "corpora": {}}

    for corpus in CORPORA:
        rows = corpora_rows[corpus]
        c = ctrl[corpus]
        per_seed = {}
        for s in SEEDS:
            r = rows.get(s)
            if r is None:
                per_seed[s] = {"present": False}
                continue
            deg, deg_note = degenerate(corpus, r)
            per_seed[s] = {
                "present": True, "source": seed_source(corpus, s),
                "delta_10": r["delta_10"], "det_10": r["det_10"],
                "clear_det": bool(r["delta_10"] is not None and r["det_10"] is not None
                                  and r["delta_10"] > r["det_10"]),
                "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"],
                "delta_05": r["delta_05"], "delta_20": r["delta_20"],
                "headroom_closed": r["headroom_closed"],
                "member_f1": r["member_f1"], "degenerate": bool(deg) if deg is not None else None,
                "degenerate_note": deg_note, "note": note_column(corpus, s, r),
            }
            csv_rows.append({"corpus": corpus, "seed": s, "source": seed_source(corpus, s),
                             "delta_10": r["delta_10"], "det_10": r["det_10"],
                             "clear_det": int(bool(r["delta_10"] > r["det_10"])),
                             "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_gt_ref": r["p"],
                             "delta_05": r["delta_05"], "delta_20": r["delta_20"],
                             "headroom_closed": r["headroom_closed"],
                             "f1_xlm_roberta_base": r["member_f1"].get("xlm-roberta-base"),
                             "f1_roberta_base": r["member_f1"].get("roberta-base"),
                             "f1_deberta_v3_base": r["member_f1"].get("deberta-v3-base"),
                             "degenerate": int(bool(deg)) if deg is not None else "",
                             "degenerate_note": deg_note, "note": note_column(corpus, s, r),
                             "control_stat": c["stat"], "control_observed": c["observed"],
                             "control_null_mean": c["null_mean"], "control_null_sd": c["null_sd"],
                             "control_z": c["z"], "control_pass": int(bool(c["pass"]))})
        have = [s for s in SEEDS if per_seed[s].get("present")]
        complete = len(have) == 5
        deltas = [per_seed[s]["delta_10"] for s in have]
        dets = [per_seed[s]["det_10"] for s in have]
        clears = [s for s in have if per_seed[s]["clear_det"]]
        nondeg = [s for s in have if per_seed[s]["degenerate"] is False]
        degs = [s for s in have if per_seed[s]["degenerate"] is True]
        a_ok = complete and len(clears) >= 4
        if nondeg:
            mean_delta_nd = st.mean(per_seed[s]["delta_10"] for s in nondeg)
            mean_det_nd = st.mean(per_seed[s]["det_10"] for s in nondeg)
        else:
            mean_delta_nd = mean_det_nd = None
        b_ok = (len(nondeg) >= 2 and mean_delta_nd is not None and mean_delta_nd > mean_det_nd)
        verdict = bool(a_ok and b_ok and c["pass"]) if complete else None
        summary["corpora"][corpus] = {
            "n_seeds_present": len(have), "complete_5_seeds": complete,
            "per_seed": {str(k): v for k, v in per_seed.items()},
            "mean_delta_10": st.mean(deltas) if deltas else None,
            "sd_delta_10": st.stdev(deltas) if len(deltas) > 1 else None,
            "median_delta_10": st.median(deltas) if deltas else None,
            "min_delta_10": min(deltas) if deltas else None,
            "max_delta_10": max(deltas) if deltas else None,
            "seeds_clearing_det": clears, "k_clearing_det": f"{len(clears)}/{len(have)}",
            "non_degenerate_seeds": nondeg, "degenerate_seeds": degs,
            "mean_delta_non_degenerate": mean_delta_nd, "mean_det_non_degenerate": mean_det_nd,
            "control": c,
            "R1a_count_ge_4_of_5": bool(a_ok), "R1b_clean_seed_mean": bool(b_ok),
            "R1c_control": bool(c["pass"]),
            "verdict_harmonized_positive": verdict,
        }

    # ---- write CSV
    with open(OUT / "harmonized_seed_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)

    # ---- write report
    L = []
    L.append("# SARA harmonized evaluation v2: results report\n")
    L.append("New protocol, new artefacts. Prior v1 records and the manuscript are untouched.\n")
    L.append(f"Rules frozen in `PROTOCOL_FROZEN_v2.md` (sha256 `{summary['protocol_md_sha256'][:16]}...`).")
    L.append("Verdict rule (harmonized positive): (a) at least 4 of 5 seeds clear DET, "
             "(b) at least 2 non-degenerate seeds and their mean Delta@10% exceeds their mean DET, "
             "(c) shuffled control passes.\n")
    L.append("## Summary\n")
    L.append("| Corpus | Seeds (n) | Mean Delta (SD) | Median Delta | DET range | Seeds clearing DET | Non-degenerate | Control z | Floor | Status |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    names = {"civil_comments": "Civil Comments", "hatexplain": "HateXplain",
             "measuring_hate_speech": "Measuring Hate Speech", "wikipedia_detox": "Wikipedia Detox",
             "gab_hate_corpus": "Gab Hate Corpus"}
    floors = {"civil_comments": "member F1 < 0.50", "hatexplain": "macro F1 < 0.35",
              "measuring_hate_speech": "member F1 < 0.50",
              "wikipedia_detox": "member F1 < 0.50", "gab_hate_corpus": "mean 3-member F1 < 0.489"}
    for c in CORPORA:
        s = summary["corpora"][c]
        if s["mean_delta_10"] is None:
            L.append(f"| {names[c]} | 0 | n/a | n/a | n/a | n/a | n/a | n/a | {floors[c]} | no data |")
            continue
        verdict = "harmonized positive" if s["verdict_harmonized_positive"] else (
            "not assessed (incomplete)" if s["verdict_harmonized_positive"] is None else "not harmonized positive")
        L.append("| {} | {} | {:.3f} ({:.3f}) | {:.3f} | {:.3f} to {:.3f} | {} | {} | {:+.2f} | {} | {} |".format(
            names[c], s["n_seeds_present"], s["mean_delta_10"], s["sd_delta_10"] or 0,
            s["median_delta_10"], min(v["det_10"] for k, v in s["per_seed"].items() if v.get("present")),
            max(v["det_10"] for k, v in s["per_seed"].items() if v.get("present")),
            s["k_clearing_det"], len(s["non_degenerate_seeds"]), s["control"]["z"], floors[c], verdict))
    L.append("")
    L.append("## Five-seed breakdown\n")
    for c in CORPORA:
        s = summary["corpora"][c]
        L.append(f"### {names[c]}\n")
        L.append("| Seed | Source | Delta@10% | DET | Clears DET | CI | p | F1 (xlm / rob / deb) | Degenerate |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for sd in SEEDS:
            v = s["per_seed"].get(str(sd), {})
            if not v.get("present"):
                L.append(f"| {sd} | not run | - | - | - | - | - | - | - |")
                continue
            f1 = v.get("member_f1") or {}
            f1s = " / ".join(f"{f1.get(k):.3f}" if f1.get(k) is not None else "n/a"
                             for k in ("xlm-roberta-base", "roberta-base", "deberta-v3-base"))
            L.append("| {} | {} | {:.3f} | {:.3f} | {} | [{:.3f}, {:.3f}] | {:.2f} | {} | {} |".format(
                sd, v["source"], v["delta_10"], v["det_10"], "yes" if v["clear_det"] else "no",
                v["ci_low"], v["ci_high"], v["p"], f1s,
                "yes" if v["degenerate"] else ("no" if v["degenerate"] is False else "n/a")))
        for sd in SEEDS:
            v = s["per_seed"].get(str(sd), {})
            if v.get("present") and v.get("note"):
                L.append(f"- seed {sd} note: {v['note']}")
        L.append("")
    L.append("## Reuse and new training\n")
    L.append("Reused verified artefacts: Civil Comments seeds 42-46, HateXplain seeds 42-46 "
             "(members not retrained), Measuring Hate Speech seeds 42-46, Wikipedia Detox seeds 42-44, "
             "Gab Hate Corpus seed 42.")
    L.append("Newly trained in this run: Wikipedia Detox seeds 45-46 (three members each), "
             "Gab Hate Corpus seeds 43-46 (three members each), plus the HateXplain 20-permutation AUC null.")
    L.append("Prior v1 records were not rewritten, with one pipeline-default exception: `numbers/DETOX_MULTISEED.json` "
             "received the two new seeds by the script's own per-seed merge (rows 42 to 44 unchanged; the aggregate "
             "summary block now covers five seeds). All other v1 files (`numbers/C5_GHC_v2.json`, the CC, HX and "
             "MHS multiseed files, `notes/STEP2_PREREG.md`, the manuscript) are untouched. New files only: "
             "`numbers/HX_SHUFFLED_NULL.json`, `numbers/ghc_harmonized_v2/seed43.json` to `seed46.json`, "
             "`results/ghc_harmonized_v2/`, `checkpoints/ghc_harmonized_v2/`.")
    L.append("")
    L.append("Recipe note for Gab Hate Corpus: the new seeds use the frozen cap of 3 epochs per member "
             "(`notes/C5_PREREG.md`). Seed 42's primary XLM-R member had been re-run for 4 epochs after an initial "
             "3-epoch fit collapsed; that frozen seed-42 artefact is reused as recorded. Two new GHC seeds (43 and "
             "46) show a collapsed DeBERTa member (test F1 0.000), and all four new seeds fall below the "
             "mean 3-member F1 floor of 0.489, so only seed 42 is non-degenerate.")
    L.append("")
    L.append("No em dashes are used in this report.")
    (OUT / "harmonized_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- hashes of new checkpoints / outputs (manifest produced on the node after the run)
    man = OUT / "new_artifacts_sha256.txt"
    manifest = {}
    if man.exists():
        for line in man.read_text(encoding="utf-8").splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2:
                manifest[parts[1].strip()] = parts[0]
    summary["new_artifacts_sha256"] = manifest
    summary["hyperparameters"] = {
        "members": ["xlm-roberta-base", "roberta-base", "microsoft/deberta-v3-base"],
        "member_training": {"epochs": 3, "lr": 2e-5, "batch": 16, "max_len": 128,
                            "loss": "cross-entropy with class weight [1, neg/pos]",
                            "selection": "best dev F1 checkpoint", "mc_dropout_k": 10,
                            "seeds": {"ghc_new": [43, 44, 45, 46], "detox_new": [45, 46]}},
        "estimator": {"hist_gradient_boosting": {"max_iter": 400, "learning_rate": 0.05,
                                                 "max_leaf_nodes": 31, "l2_regularization": 1.0},
                      "ridge": {"alpha": 1.0, "with": "StandardScaler"},
                      "selection": "5-fold CV on dev, endpoint gain per slot @10%"},
        "endpoint": {"budget_primary": 0.10, "budgets_secondary": [0.05, 0.20],
                     "bootstrap_resamples": 4000, "re_rank_inside_resample": True,
                     "det": "2.8 * SD of paired bootstrap difference"},
        "null_permutation_seeds": [1000, 1019],
    }
    summary["output_sha256"] = {}
    for name in ("harmonized_seed_results.csv", "harmonized_report.md"):
        p = OUT / name
        if p.exists():
            summary["output_sha256"][name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "harmonized_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("wrote", OUT / "harmonized_seed_results.csv", OUT / "harmonized_summary.json", OUT / "harmonized_report.md")
    for c in CORPORA:
        s = summary["corpora"][c]
        print(c, s["n_seeds_present"], "verdict", s["verdict_harmonized_positive"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
