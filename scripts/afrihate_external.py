"""External-validity run on a non-English, multi-annotator corpus: AfriHate-Annotators (Amharic).

Source: Tadesse/AfriHate-Annotators (CC BY 4.0), config amh: 4 annotators per item, 3 labels
(normal, abuse = offensive, hate = hatespeech). The release keeps every annotator's label.
5,311 train / 818 validation / 2,043 test; 46% of test items have annotator disagreement.

Recipe follows scripts/multiseed_corpus.py (HX 3-class path) with multilingual encoders:
xlm-roberta-base (primary, K=10 MC-dropout), bert-base-multilingual-cased, microsoft/mdeberta-v3-base.
Cost matrix from configs/killtest.json; f = 1 - p_ann(normal) (same definition as HX).
Outputs: results/multiseed/afrihate/seed42/ and numbers/AFRIHATE_EXTERNAL.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from multiseed_corpus import (  # noqa: E402
    BUDGETS, CEIL, D_HX, EPS, PRIMARY as _PRIMARY_UNUSED, U_HX, hx_metrics, js_divergence, train_loop,
)

PRIMARY = "xlm-roberta-base"
MEMBERS = ("xlm-roberta-base", "bert-base-multilingual-cased", "microsoft/mdeberta-v3-base")
SHORT = {"xlm-roberta-base": "xlm-roberta-base", "bert-base-multilingual-cased": "mbert",
         "microsoft/mdeberta-v3-base": "mdeberta"}
LAB = {"normal": 0, "abuse": 1, "hate": 2}
DS_NAME = "Tadesse/AfriHate-Annotators"
DS_CFG = "amh"
SEED = 42  # overwritten by --seed in main


def out_dir() -> Path:
    return ROOT / "results" / "multiseed" / "afrihate" / f"seed{SEED}"


def numbers_path() -> Path:
    return ROOT / "numbers" / "AFRIHATE_EXTERNAL.json"


def load_splits() -> dict:
    from datasets import load_dataset

    ds = load_dataset(DS_NAME, DS_CFG)
    ann_cols = ["anno1", "anno2", "anno3", "anno4"]
    splits = {}
    for name, hf_name in (("train", "train"), ("dev", "validation"), ("test", "test")):
        items = []
        for r in ds[hf_name]:
            labs = [r[c] for c in ann_cols if r.get(c) in LAB]
            if len(labs) < 2:
                continue
            counts = np.array([sum(l == k for l in labs) for k in ("normal", "abuse", "hate")], dtype=float)
            p_ann = counts / counts.sum()
            items.append({
                "post_id": str(r["id"]),
                "tokens": str(r["tweet"]).split(),
                "p_ann": p_ann,
                "f": float(1.0 - p_ann[0]),
                "y": LAB[r["label"]] if r["label"] in LAB else int(counts.argmax()),
            })
        splits[name] = items
    return splits


def stage_data() -> dict:
    splits = load_splits()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    meta = {s: {"n": len(items),
                "majority_hate_rate": float(np.mean([int(it["y"] == 2) for it in items])),
                "hate_annotation_share_mean": float(np.mean([it["p_ann"][2] for it in items])),
                "f_non_normal_mean": float(np.mean([it["f"] for it in items])),
                "contested_share": float(np.mean([int(np.count_nonzero(it["p_ann"]) > 1)
                                                   for it in items]))}
            for s, items in splits.items()}
    (out / "data_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    return splits


def stage_members(args) -> None:
    import torch
    from vera.model import load_model, predict_probs

    splits = load_splits()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs" / "killtest.json").read_text())
    print(f"[data] afrihate seed {SEED}: train={len(splits['train'])}, dev={len(splits['dev'])}, "
          f"test={len(splits['test'])}", flush=True)

    for model_name in MEMBERS:
        short = SHORT[model_name]
        if args.only and args.only not in (short, model_name):
            continue
        art_path = out / f"member_{short}.json"
        if art_path.exists():
            print(f"[{short}] artefact present, skipping", flush=True)
            continue
        ckpt = out / f"ckpt_{short}"
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        trained_seconds = train_loss = None
        if (ckpt / "config.json").exists():
            print(f"[{short}] checkpoint present — re-scoring from {ckpt}", flush=True)
            model, tokenizer, device = load_model(model_name, num_labels=3, ckpt=str(ckpt))
        else:
            model, tokenizer, device = load_model(model_name, num_labels=3)
            print(f"[{short}] training on {device} (seed {SEED})", flush=True)
            t0 = time.time()
            stats = train_loop(model, tokenizer, splits["train"], epochs=int(cfg["epochs"]),
                               batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]),
                               max_len=int(cfg["max_len"]), seed=SEED,
                               labels=[it["y"] for it in splits["train"]], class_weights=None,
                               log_every=50)
            trained_seconds = time.time() - t0
            train_loss = float(stats["train_loss"])
            ckpt.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            print(f"[{short}] trained in {trained_seconds / 60:.1f} min (loss {train_loss:.4f}), ckpt saved",
                  flush=True)

        blocks = {}
        for name in ("dev", "test"):
            sub = splits[name]
            t0 = time.time()
            probs, _ = predict_probs(model, tokenizer, sub, max_len=int(cfg["max_len"]), mc_dropout=0)
            y = np.array([it["y"] for it in sub])
            blk = {"ids": [it["post_id"] for it in sub], "probs": probs.tolist(),
                   "metrics": hx_metrics(y, probs.argmax(1))}
            if model_name == PRIMARY:
                _, var = predict_probs(model, tokenizer, sub, max_len=int(cfg["max_len"]),
                                       mc_dropout=int(cfg["mc_dropout_K"]), seed=int(cfg.get("mc_seed", 42)))
                blk["mc_var"] = var.tolist()
            blocks[name] = blk
            print(f"[{short}] {name} scored in {time.time() - t0:.0f}s: {blk['metrics']}", flush=True)

        artefact = {"corpus": "afrihate", "seed": SEED, "model_name": model_name, "short": short,
                    "primary": model_name == PRIMARY,
                    "config": {k: cfg[k] for k in ("epochs", "batch_size", "lr", "max_len",
                                                    "mc_dropout_K", "mc_seed") if k in cfg},
                    "class_weights": None, "ckpt": str(ckpt),
                    "train_seconds": trained_seconds, "train_loss": train_loss,
                    "dev": blocks["dev"], "test": blocks["test"]}
        art_path.write_text(json.dumps(artefact))
        print(f"[{short}] wrote {art_path}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_blocks() -> dict:
    out = out_dir()
    blocks = {}
    for model_name in MEMBERS:
        short = SHORT[model_name]
        art = out / f"member_{short}.json"
        if not art.exists():
            raise SystemExit(f"missing member artefact {art} — run --stage members first")
        blob = json.loads(art.read_text())
        blocks[short] = {s: blob[s] for s in ("dev", "test")}
    return blocks


def stage_features() -> None:
    splits = load_splits()
    out = out_dir()
    blocks = load_blocks()
    names = ["xlm-roberta-base", "mbert", "mdeberta"]
    for split in ("dev", "test"):
        its = splits[split]
        ids = [it["post_id"] for it in its]
        for nm in names[1:]:
            if [str(x) for x in blocks[nm][split]["ids"]] != ids:
                raise SystemExit(f"afrihate {nm} {split}: item order mismatch")
        probs_all = {nm: np.array(blocks[nm][split]["probs"], dtype=float) for nm in names}
        pp = probs_all[PRIMARY]
        n = len(ids)
        mc = np.array(blocks[PRIMARY][split]["mc_var"], dtype=float)
        mc_total = mc.sum(1) if mc.ndim == 2 else mc
        pair_js = []
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                pair_js.append(js_divergence(probs_all[names[a]], probs_all[names[b]]))
        pair_js = np.array(pair_js)
        votes = np.stack([probs_all[k].argmax(1) for k in names], axis=1)
        vote_counts = np.stack([(votes == c).sum(1) for c in range(3)], axis=1).astype(float)
        vote_p = vote_counts / vote_counts.sum(1, keepdims=True)
        vote_ent = -(np.clip(vote_p, EPS, None) * np.log(np.clip(vote_p, EPS, None))).sum(1) / np.log(3)
        pred = pp.argmax(1)
        disc = {"ens_js_mean": pair_js.mean(0), "ens_js_max": pair_js.max(0),
                "ens_vote_entropy": vote_ent, "ens_agree_primary": (votes == pred[:, None]).mean(1),
                "ens_prob_hs_std": np.stack([probs_all[k][:, 2] for k in names], axis=1).std(1),
                "ens_mean_pmax": np.stack([probs_all[k].max(1) for k in names], axis=1).mean(1)}
        ent = -(np.clip(pp, EPS, 1.0) * np.log(np.clip(pp, EPS, 1.0))).sum(1) / np.log(3)
        srt = np.sort(pp, axis=1)
        unc = {"entropy": ent, "margin": srt[:, -1] - srt[:, -2], "p_max": pp.max(1),
               "mc_var_total": mc_total,
               "prob_normal": pp[:, 0], "prob_offensive": pp[:, 1], "prob_hatespeech": pp[:, 2]}
        p_ann = np.stack([it["p_ann"] for it in its], axis=0).astype(float)
        f = 1.0 - p_ann[:, 0]
        ceil = {"ambiguity": 1.0 - p_ann.max(1),
                "flip_prob": 1.0 - p_ann[np.arange(n), pred],
                "p_model_correct": p_ann[np.arange(n), pred]}
        rows = []
        for i in range(n):
            row = {"post_id": ids[i], "f": float(f[i]), "pred": int(pred[i]), "split": split}
            row.update({k: float(v[i]) for k, v in unc.items()})
            row.update({k: float(v[i]) for k, v in disc.items()})
            row.update({k: float(v[i]) for k, v in ceil.items()})
            row["p_ann"] = [float(x) for x in p_ann[i]]
            rows.append(row)
        payload = {"corpus": "afrihate", "seed": SEED, "split": split, "n": n, "members": names,
                   "feature_blocks": {"U": U_HX, "D": D_HX, "CEILING": CEIL},
                   "member_metrics": {nm: blocks[nm][split]["metrics"] for nm in names},
                   "items": rows}
        path = out / f"features_{split}.json"
        path.write_text(json.dumps(payload))
        print(f"[afrihate {split}] wrote {path} (n={n})", flush=True)


def stage_estimate(args) -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    from vera import metrics as mt
    from vera import review as rv

    out = out_dir()
    dev = json.loads((out / "features_dev.json").read_text())
    test = json.loads((out / "features_test.json").read_text())
    dev_rows, test_rows = dev["items"], test["items"]
    cfg = json.loads((ROOT / "configs" / "killtest.json").read_text())
    names = [PRIMARY, "roberta-base", "deberta-v3-base"]
    names_multi = ["xlm-roberta-base", "mbert", "mdeberta"]
    U_NAMES, D_NAMES = U_HX, D_HX
    UD = U_NAMES + D_NAMES

    def matrix(rows):
        return np.column_stack([np.array([r[n] for r in rows], dtype=float) for n in UD])

    Xd, Xt = matrix(dev_rows), matrix(test_rows)
    cost = rv.cost_matrix(cfg)

    def target(rows):
        p_ann = np.array([r["p_ann"] for r in rows], dtype=float)
        pred = np.array([int(r["pred"]) for r in rows], dtype=int)
        loss_model = (np.stack([cost[p] for p in pred]) * p_ann).sum(1)
        loss_review = np.einsum("ni,ij,nj->n", p_ann, cost, p_ann)
        return loss_model - loss_review

    y_dev, y_test = target(dev_rows), target(test_rows)
    f_dev = np.array([r["f"] for r in dev_rows], dtype=float)
    f_test = np.array([r["f"] for r in test_rows], dtype=float)
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=SEED)
    reg.fit(Xd, y_dev)
    v = reg.predict(Xt)
    ceil = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=SEED)
    ceil.fit(np.column_stack([Xd, f_dev]), y_dev)
    vc = ceil.predict(np.column_stack([Xt, f_test]))
    ent = np.array([r["entropy"] for r in test_rows], dtype=float)
    sig = {"entropy": ent, "V_reg": v, "ceiling_udf": vc}
    member_metrics = {}
    for nm in names_multi:
        m = test["member_metrics"][nm]
        member_metrics[nm] = {k: float(m[k]) for k in ("f1_macro", "accuracy", "f1_hatespeech",
                                                       "f1_normal", "f1_offensive")}
    block = {"mean_dL": float(y_test.mean()), "share_neg": float((y_test < 0).mean()),
             "member_metrics": member_metrics, "budgets": {}}
    for b in BUDGETS:
        res = mt.bootstrap_gain(y_test, sig, budget_frac=float(b), iters=args.bootstrap_iters, seed=SEED)
        oracle = float(np.sort(y_test)[::-1][: mt.budget_items(len(y_test), float(b))].mean())
        eg = res["entropy"]["gain"]
        for k in ("V_reg", "ceiling_udf"):
            res[k]["headroom_closed_vs_entropy"] = (
                float((res[k]["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
        res["oracle"] = {"gain": oracle}
        block["budgets"][b] = res
        print(f"[afrihate b={b}] V_reg {res['V_reg']['gain']:+.3f} Δ {res['V_reg']['diff_vs_ref']:+.3f} "
              f"[{res['V_reg']['diff_ci_low']:+.3f}, {res['V_reg']['diff_ci_high']:+.3f}] "
              f"entropy {eg:+.3f} ceil {res['ceiling_udf']['gain']:+.3f} head "
              f"{res['V_reg']['headroom_closed_vs_entropy']:+.3f}", flush=True)
    path = numbers_path()
    report = {}
    if path.exists():
        old = json.loads(path.read_text())
        if "per_seed" in old:
            report = old
        elif old.get("block"):
            report = {"stage": "external-afrihate-multiseed", "corpus": "afrihate",
                      "source": DS_NAME, "config": DS_CFG,
                      "note": "post hoc external-validity run on non-English 4-annotator corpus; not pre-registered",
                      "seeds": [int(old.get("seed", 42))],
                      "per_seed": {str(int(old.get("seed", 42))): old["block"]}}
    if not report:
        report = {"stage": "external-afrihate-multiseed", "corpus": "afrihate", "source": DS_NAME,
                  "config": DS_CFG, "seeds": [],
                  "note": "post hoc external-validity run on non-English 4-annotator corpus; not pre-registered",
                  "per_seed": {}}
    report.setdefault("per_seed", {})
    report["per_seed"][str(SEED)] = block
    report["seeds"] = sorted({int(k) for k in report["per_seed"]})
    deltas = [report["per_seed"][str(s)]["budgets"]["0.1"]["V_reg"]["diff_vs_ref"]
              for s in report["seeds"] if str(s) in report["per_seed"]]
    report["summary"] = {"delta_at_10pct": [float(d) for d in deltas],
                         "mean": float(np.mean(deltas)),
                         "sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else float("nan"),
                         "min": float(np.min(deltas)), "max": float(np.max(deltas))}
    report["block"] = report["per_seed"]["42"] if "42" in report["per_seed"] else block
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(path)
    print(f"[afrihate seed{SEED}] wrote {path} (seeds {report['seeds']}, Δ@10 {deltas})", flush=True)


def main() -> int:
    global SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["data", "members", "features", "estimate"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="")
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    ap.add_argument("--prior-ci", default="")
    args = ap.parse_args()
    SEED = int(args.seed)
    if args.stage == "data":
        stage_data()
    elif args.stage == "members":
        stage_members(args)
    elif args.stage == "features":
        stage_features()
    elif args.stage == "estimate":
        stage_estimate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
