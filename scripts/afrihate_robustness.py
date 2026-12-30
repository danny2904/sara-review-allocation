"""AfriHate-Amharic robustness checks requested after the 5-seed run.

1) Tokenizer coverage: [UNK] share on the Amharic test set for xlm-roberta-base, mBERT, mDeBERTa.
2) Sensitivity to the weak member: rebuild the 3-member feature set with only the two healthy
   members (xlm-roberta-base + mDeBERTa), retrain V_reg per seed on dev and re-evaluate at 10%
   budget for seeds 42-46, versus primary entropy and versus mDeBERTa entropy.
3) Table-2-style metadata: split sizes, class prevalence, 4-annotator disagreement and 2-2 ties,
   label mapping, 3x3 cost matrix.
Writes numbers/AFRIHATE_ROBUSTNESS.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from multiseed_corpus import D_HX, EPS, U_HX, js_divergence  # noqa: E402
from vera import metrics as mt  # noqa: E402
from vera import review as rv  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)


def meta_and_texts():
    from datasets import load_dataset

    ds = load_dataset("Tadesse/AfriHate-Annotators", "amh")
    cols = ["anno1", "anno2", "anno3", "anno4"]
    stats = {}
    for name, hf in (("train", "train"), ("dev", "validation"), ("test", "test")):
        rows = ds[hf]
        dist = {"normal": 0, "abuse": 0, "hate": 0}
        contested = ties = 0
        tie_labels = {"normal": 0, "abuse": 0, "hate": 0}
        f_vals = []
        n_ann = []
        for r in rows:
            labs = [r[c] for c in cols]
            n_ann.append(len(labs))
            for l in labs:
                dist[l] += 1
            if len(set(labs)) > 1:
                contested += 1
            counts = {k: labs.count(k) for k in dist}
            mx = max(counts.values())
            if list(counts.values()).count(mx) > 1:
                ties += 1
                tie_labels[r["label"]] += 1
            f_vals.append(labs.count("hate") / len(labs))
        n = len(rows)
        stats[name] = {
            "n": n,
            "annotators_per_item": sorted(set(n_ann)),
            "majority_labels": {k: sum(1 for r in rows if r["label"] == k) for k in dist},
            "majority_label_share": {k: sum(1 for r in rows if r["label"] == k) / n for k in dist},
            "annotation_share": {k: v / sum(dist.values()) for k, v in dist.items()},
            "contested_share": contested / n,
            "tie_share": ties / n,
            "tie_count": ties,
            "tie_majority_labels": tie_labels,
            "f_non_normal_mean": float(np.mean([1 - labs.count("normal") / 4 for labs in
                                                ([r[c] for c in cols] for r in rows)])),
            "f_hate_mean": float(np.mean(f_vals)),
        }
    texts = {r["id"]: r["tweet"] for r in ds["test"]}
    return stats, texts


def unk_rates(texts):
    from transformers import AutoTokenizer

    out = {}
    for name in ("xlm-roberta-base", "bert-base-multilingual-cased", "microsoft/mdeberta-v3-base"):
        tok = AutoTokenizer.from_pretrained(name)
        unk_id = tok.unk_token_id
        unk, total, any_unk = 0, 0, 0
        for text in texts.values():
            enc = tok(text, add_special_tokens=False, truncation=False)
            ids = enc["input_ids"]
            total += len(ids)
            u = sum(1 for i in ids if i == unk_id)
            unk += u
            if u:
                any_unk += 1
        out[name] = {
            "unk_tokens": int(unk), "total_tokens": int(total),
            "unk_rate": float(unk / max(1, total)),
            "items_with_unk_share": float(any_unk / max(1, len(texts))),
            "has_unk_token": bool(unk_id is not None),
            "vocab_size": int(tok.vocab_size),
        }
        print(name, out[name], flush=True)
    return out


def entropy3(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0)
    return -(p * np.log(p)).sum(1) / np.log(3.0)


def two_member_features(seed):
    out = ROOT / "results" / "multiseed" / "afrihate" / f"seed{seed}"
    feats = {s: json.loads((out / f"features_{s}.json").read_text()) for s in ("dev", "test")}
    members = {nm: json.loads((out / f"member_{nm}.json").read_text()) for nm in
               ("xlm-roberta-base", "mdeberta")}
    # short name maps mdeberta -> member_mdeberta.json; primary file is member_xlm-roberta-base.json
    D2 = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary",
          "ens_prob_hs_std", "ens_mean_pmax"]
    report = {}
    for split in ("dev", "test"):
        rows = feats[split]["items"]
        ids = [str(r["post_id"]) for r in rows]
        a = members["xlm-roberta-base"][split]
        b = members["mdeberta"][split]
        if [str(x) for x in a["ids"]] != ids or [str(x) for x in b["ids"]] != ids:
            raise SystemExit(f"seed {seed} {split}: ids not aligned")
        pa = np.array(a["probs"], float)
        pb = np.array(b["probs"], float)
        votes = np.stack([pa.argmax(1), pb.argmax(1)], axis=1)
        vote_counts = np.stack([(votes == c).sum(1) for c in range(3)], axis=1).astype(float)
        vp = vote_counts / vote_counts.sum(1, keepdims=True)
        ve = -(np.clip(vp, EPS, None) * np.log(np.clip(vp, EPS, None))).sum(1) / np.log(3)
        js = js_divergence(pa, pb)
        pred = pa.argmax(1)
        d2 = np.column_stack([
            js, js, ve, (votes == pred[:, None]).mean(1),
            np.stack([pa[:, 2], pb[:, 2]], axis=1).std(1),
            np.stack([pa.max(1), pb.max(1)], axis=1).mean(1),
        ])
        U = np.column_stack([[r[k] for r in rows] for k in U_HX])
        p_ann = np.array([r["p_ann"] for r in rows], float)
        cost = rv.cost_matrix(json.loads((ROOT / "configs" / "killtest.json").read_text()))
        pred_rows = np.array([r["pred"] for r in rows], int)
        loss_model = (np.stack([cost[p] for p in pred_rows]) * p_ann).sum(1)
        loss_review = np.einsum("ni,ij,nj->n", p_ann, cost, p_ann)
        y = loss_model - loss_review
        report[split] = {"rows": rows, "X": np.column_stack([U, d2]), "y": y,
                         "ent_primary": np.array([r["entropy"] for r in rows], float),
                         "ent_mdeberta": entropy3(pb)}
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=seed)
    reg.fit(report["dev"]["X"], report["dev"]["y"])
    v = reg.predict(report["test"]["X"])
    y = report["test"]["y"]
    ep = report["test"]["ent_primary"]
    em = report["test"]["ent_mdeberta"]
    r1 = mt.bootstrap_gain(y, {"entropy_primary": ep, "V_reg_2m": v}, budget_frac=0.1,
                           iters=4000, seed=seed)
    r2 = mt.bootstrap_gain(y, {"entropy_mdeberta": em, "V_reg_2m": v}, budget_frac=0.1,
                           iters=4000, seed=seed)
    oracle = float(np.sort(y)[::-1][: mt.budget_items(len(y), 0.1)].mean())
    vr1, vr2 = r1["V_reg_2m"], r2["V_reg_2m"]
    return {
        "V_reg_2m_vs_entropy_primary": {**vr1,
            "headroom_closed_vs_entropy": float((vr1["gain"] - ep.mean() if False else
                                                 (vr1["gain"] - r1["entropy_primary"]["gain"]) /
                                                 (oracle - r1["entropy_primary"]["gain"])))
            if abs(oracle - r1["entropy_primary"]["gain"]) > 1e-9 else float("nan")},
        "V_reg_2m_vs_entropy_mdeberta": {**vr2,
            "headroom_closed_vs_entropy": float((vr2["gain"] - r2["entropy_mdeberta"]["gain"]) /
                                                (oracle - r2["entropy_mdeberta"]["gain"]))
            if abs(oracle - r2["entropy_mdeberta"]["gain"]) > 1e-9 else float("nan")},
        "entropy_primary_gain": r1["entropy_primary"]["gain"],
        "entropy_mdeberta_gain": r2["entropy_mdeberta"]["gain"],
        "oracle_gain": oracle,
        "mean_dL": float(y.mean()), "share_neg": float((y < 0).mean()),
    }


def summarize(per_seed, key):
    vals = [per_seed[str(s)][key]["diff_vs_ref"] for s in SEEDS]
    heads = [per_seed[str(s)][key]["headroom_closed_vs_entropy"] for s in SEEDS]
    clears = sum(1 for s in SEEDS
                 if per_seed[str(s)][key]["diff_vs_ref"] > per_seed[str(s)][key]["mde"]
                 and per_seed[str(s)][key]["diff_ci_low"] > 0)
    arr = np.array(vals)
    return {"delta_at_10pct": vals, "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)), "median": float(np.median(arr)),
            "min": float(arr.min()), "max": float(arr.max()), "k_clear_det": int(clears),
            "headroom_median": float(np.median(heads)), "headrooms": heads}


def main() -> int:
    stats, texts = meta_and_texts()
    unk = unk_rates(texts)
    per_seed = {str(s): two_member_features(s) for s in SEEDS}
    out = {
        "corpus": "afrihate-amh", "source": "Tadesse/AfriHate-Annotators", "config": "amh",
        "note": "post hoc robustness checks after the 5-seed external-validity run; not pre-registered",
        "metadata": stats,
        "mapping": {"normal": 0, "abuse": 1, "hate": 2,
                    "class_tasks": {"normal": "normal", "abuse": "offensive", "hate": "hatespeech"},
                    "tie_policy": "official release label; tie rows reported in metadata"},
        "cost_matrix": json.loads((ROOT / "configs" / "killtest.json").read_text()),
        "tokenizer_unk": unk,
        "sensitivity_two_member": per_seed,
        "summary_vs_entropy_primary": summarize(per_seed, "V_reg_2m_vs_entropy_primary"),
        "summary_vs_entropy_mdeberta": summarize(per_seed, "V_reg_2m_vs_entropy_mdeberta"),
    }
    path = ROOT / "numbers" / "AFRIHATE_ROBUSTNESS.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({"summary_primary": out["summary_vs_entropy_primary"],
                      "summary_mdeberta": out["summary_vs_entropy_mdeberta"],
                      "unk": unk}, indent=1))
    assert len(per_seed) == 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
