#!/usr/bin/env python3
"""hx_seed_paper.py — seed replication of the HateXplain arm AS THE PAPER DEFINES IT.

The published HateXplain disagreement block (`results/features_c_{dev,test}.json`) is computed over
four models — the primary XLM-R at seed 42 and three ensemble members: BERT-base at seed 42,
RoBERTa-base at seed 42 and a second XLM-R trained at seed 43 (`features_c.py` puts the primary into
`members`). A single-seed replication of that arm therefore holds the recipe

    primary xlm-roberta-base @ s ,  members { bert-base-uncased @ s, roberta-base @ s,
                                              xlm-roberta-base @ s+1 }

so that s = 42 reproduces the eight seed-42 fits the paper already has (no training), and s = 43, 44
are the two replications. `scripts/multiseed_corpus.py` covers the other reading (three same-seed
encoders {xlm-r, roberta, deberta}); this file is the paper-arm reading.

  # GPU (gpujob): train the models a seed needs
  python scripts/hx_seed_paper.py --seed 43 --stage members
  python scripts/hx_seed_paper.py --seed 44 --stage members
  # CPU: assemble U+D, fit, bootstrap, merge into numbers/HX_SEED_PAPER.json
  python scripts/hx_seed_paper.py --seed 42 --stage estimate
  ...

Sources per seed:
  s=42  primary  results/features_{split}.json (probs, mc_var_total)
        bert/roberta  results/ensemble/{bert-base-uncased,roberta-base}_s42_{split}.json
        xlmr extra    results/ensemble/xlm-roberta-base_s43_{split}.json
  s=43  primary  results/multiseed/hx/seed43/member_xlm-roberta-base.json
        bert/roberta  trained here -> results/hx_seed_paper/seed43/member_<short>.json
        xlmr extra    results/multiseed/hx/seed44/member_xlm-roberta-base.json (seed s+1)
  s=44  primary  results/multiseed/hx/seed44/member_xlm-roberta-base.json
        bert/roberta  trained here -> results/hx_seed_paper/seed44/member_<short>.json
        xlmr extra    trained here at seed 45 -> results/hx_seed_paper/seed45/member_xlm-roberta-base.json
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

OUT = ROOT / "results" / "hx_seed_paper"
NUM = ROOT / "numbers" / "HX_SEED_PAPER.json"
BUDGETS = ("0.05", "0.1", "0.2")
EPS = 1e-12

MEMBERS = {42: ("bert-base-uncased", "roberta-base"),
           43: ("bert-base-uncased", "roberta-base"),
           44: ("bert-base-uncased", "roberta-base")}


def _short(m):
    return m.split("/")[-1]


def train_members(seed: int, only: str = "") -> int:
    from multiseed_corpus import corpus_data, hx_metrics, train_loop
    from vera.model import load_model, predict_probs

    data = corpus_data("hx")
    cfg, splits = data["cfg"], data["splits"]
    outdir = OUT / f"seed{seed}"
    outdir.mkdir(parents=True, exist_ok=True)
    for m in MEMBERS[seed]:
        short = _short(m)
        if only and only != short:
            continue
        art = outdir / f"member_{short}.json"
        if art.exists():
            print(f"[seed {seed}] {short}: artefact present, skipping", flush=True)
            continue
        ckpt = outdir / f"ckpt_{short}"
        if (ckpt / "config.json").exists():
            print(f"[seed {seed}] {short}: re-scoring from {ckpt}", flush=True)
            model, tokenizer, device = load_model(m, num_labels=3, ckpt=str(ckpt))
        else:
            print(f"[seed {seed}] {short}: training ...", flush=True)
            model, tokenizer, device = load_model(m, num_labels=3)
            t0 = time.time()
            stats = train_loop(model, tokenizer, splits["train"], epochs=int(cfg["epochs"]),
                               batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]),
                               max_len=int(cfg["max_len"]), seed=seed, labels=data["labels"],
                               class_weights=None)
            ckpt.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt)
            tokenizer.save_pretrained(ckpt)
            print(f"[seed {seed}] {short}: trained in {(time.time() - t0) / 60:.1f} min", flush=True)
        blocks = {}
        for split in ("dev", "test"):
            items = splits[split]
            probs, _ = predict_probs(model, tokenizer, items, max_len=int(cfg["max_len"]), mc_dropout=0)
            y = np.array([__import__("multiseed_corpus").corpus_label_hx(it) for it in items])
            blocks[split] = {"ids": [str(it["post_id"]) for it in items], "probs": probs.tolist(),
                             "metrics": hx_metrics(y, probs.argmax(1))}
            print(f"[seed {seed}] {short} {split}: {blocks[split]['metrics']}", flush=True)
        art.write_text(json.dumps({"model": m, "seed": seed, "ckpt": str(ckpt), "dev": blocks["dev"],
                                   "test": blocks["test"]}))
        print(f"[seed {seed}] wrote {art}", flush=True)
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    return 0


def _load_blocks(seed: int) -> dict:
    """{role: {split: {'ids', 'probs', 'mc_var_total'(primary only)}}} for this seed."""
    from vera import data as hx

    def ens(name, s):
        out = {}
        for split in ("dev", "test"):
            blob = json.loads((ROOT / "results" / "ensemble" / f"{name}_s{s}_{split}.json").read_text())
            out[split] = {"ids": [str(x) for x in blob["post_ids"]],
                          "probs": np.array(blob["probs"], dtype=float)}
        return out

    def ms_hx(seed_dir, short):
        p = ROOT / "results" / "multiseed" / "hx" / f"seed{seed_dir}" / f"member_{short}.json"
        blob = json.loads(p.read_text())
        out = {}
        for split in ("dev", "test"):
            b = blob[split]
            out[split] = {"ids": [str(x) for x in b["ids"]], "probs": np.array(b["probs"], dtype=float)}
            if "mc_var" in b:
                mv = np.array(b["mc_var"], dtype=float)
                out[split]["mc_var_total"] = mv.sum(1) if mv.ndim == 2 else mv
        return out

    def own(seed_dir, short):
        p = OUT / f"seed{seed_dir}" / f"member_{short}.json"
        if not p.exists():
            raise SystemExit(f"missing {p} — run --seed {seed_dir} --stage members first")
        blob = json.loads(p.read_text())
        return {split: {"ids": [str(x) for x in blob[split]["ids"]],
                        "probs": np.array(blob[split]["probs"], dtype=float)}
                for split in ("dev", "test")}

    if seed == 42:
        prim = {}
        for split in ("dev", "test"):
            rows = json.loads((ROOT / "results" / f"features_{split}.json").read_text())["items"]
            prim[split] = {"ids": [str(r["post_id"]) for r in rows],
                           "probs": np.array([r["probs"] for r in rows], dtype=float),
                           "mc_var_total": np.array([r["mc_var_total"] for r in rows], dtype=float)}
        raw = {"primary": prim}
        raw["bert"] = ens("bert-base-uncased", 42)
        raw["roberta"] = ens("roberta-base", 42)
        raw["xlmr_extra"] = ens("xlm-roberta-base", 43)
        return raw
    raw = {"primary": ms_hx(seed, "xlm-roberta-base"),
           "bert": own(seed, "bert-base-uncased"),
           "roberta": own(seed, "roberta-base")}
    if seed == 43:
        raw["xlmr_extra"] = ms_hx(44, "xlm-roberta-base")      # seed s+1
    else:
        raw["xlmr_extra"] = own(seed + 1, "xlm-roberta-base")  # trained at seed 45
    return raw


def _target(rows_p_ann, pred, cfg):
    from vera import review as rv
    cost = rv.cost_matrix(cfg)
    loss_model = (np.stack([cost[p] for p in pred]) * rows_p_ann).sum(1)
    loss_review = np.einsum("ni,ij,nj->n", rows_p_ann, cost, rows_p_ann)
    return loss_model - loss_review


def estimate(seed: int, iters: int = 1000) -> int:
    return estimate_seed(seed, iters=iters)


def estimate_seed(seed: int, iters: int = 4000) -> int:
    from sklearn.ensemble import HistGradientBoostingRegressor

    from multiseed_corpus import corpus_cfg
    from vera import data as hx
    from vera import metrics as mt

    def js(p, q):
        p = np.clip(p, EPS, None); p = p / p.sum(-1, keepdims=True)
        q = np.clip(q, EPS, None); q = q / q.sum(-1, keepdims=True)
        m = 0.5 * (p + q)
        kl = lambda a, b: (a * np.log2(a / b)).sum(-1)  # noqa: E731
        return 0.5 * kl(p, m) + 0.5 * kl(q, m)

    raw = _load_blocks(seed)
    cfg = corpus_cfg("hx")
    feats = {}
    for split in ("dev", "test"):
        items = hx.load_split(split)
        ids = [str(it["post_id"]) for it in items]
        for role, blks in raw.items():
            if blks[split]["ids"] != ids:
                raise SystemExit(f"seed {seed} {role} {split}: ids not aligned with the raw split")
        pp = raw["primary"][split]["probs"]
        mc = raw["primary"][split]["mc_var_total"]
        # D over four models: primary + bert + roberta + xlmr_extra (features_c.py convention)
        mem = [pp, raw["bert"][split]["probs"], raw["roberta"][split]["probs"],
               raw["xlmr_extra"][split]["probs"]]
        pair_js = np.array([js(mem[a], mem[b]) for a in range(4) for b in range(a + 1, 4)])
        votes = np.stack([p.argmax(1) for p in mem], axis=1)
        vc = np.stack([(votes == c).sum(1) for c in range(3)], axis=1).astype(float)
        vp = vc / vc.sum(1, keepdims=True)
        vent = -(np.clip(vp, EPS, None) * np.log(np.clip(vp, EPS, None))).sum(1) / np.log(3)
        pred = pp.argmax(1)
        ent = -(np.clip(pp, EPS, 1.0) * np.log(np.clip(pp, EPS, 1.0))).sum(1) / np.log(3)
        srt = np.sort(pp, axis=1)
        U = np.column_stack([ent, srt[:, -1] - srt[:, -2], pp.max(1), mc, pp[:, 0], pp[:, 1], pp[:, 2]])
        D = np.column_stack([pair_js.mean(0), pair_js.max(0), vent,
                            (votes == pred[:, None]).mean(1),
                            np.stack([p[:, 2] for p in mem], axis=1).std(1),
                            np.stack([p.max(1) for p in mem], axis=1).mean(1)])
        p_ann = np.array([hx.annotator_distribution(it["annotators"]) for it in items], dtype=float)
        feats[split] = {"UD": np.column_stack([U, D]), "p_ann": p_ann, "pred": pred, "entropy": ent}

    y_dev = _target(feats["dev"]["p_ann"], feats["dev"]["pred"], cfg)
    y_test = _target(feats["test"]["p_ann"], feats["test"]["pred"], cfg)
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=seed)
    reg.fit(feats["dev"]["UD"], y_dev)
    v = reg.predict(feats["test"]["UD"])
    ceil = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=seed)
    f_dev = 1.0 - feats["dev"]["p_ann"][:, 0]
    f_test = 1.0 - feats["test"]["p_ann"][:, 0]
    ceil.fit(np.column_stack([feats["dev"]["UD"], f_dev]), y_dev)
    vc_hat = ceil.predict(np.column_stack([feats["test"]["UD"], f_test]))
    res = {"entropy": feats["test"]["entropy"], "V_reg": v}
    ent_sig = feats["test"]["entropy"]
    block = {"budgets": {}}
    for b in BUDGETS:
        r = mt.bootstrap_gain(y_test, {**res, "ceiling_udf": vc_hat}, budget_frac=float(b),
                              iters=iters, seed=seed)
        oracle = float(np.sort(y_test)[::-1][: mt.budget_items(len(y_test), float(b))].mean())
        eg = r["entropy"]["gain"]
        for k in ("V_reg", "ceiling_udf"):
            r[k]["headroom_closed_vs_entropy"] = (
                float((r[k]["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
        r["oracle"] = {"gain": oracle}
        block["budgets"][b] = r
        print(f"[hx-paper seed {seed} b={b}] Δ {r['V_reg']['diff_vs_ref']:+.3f} "
              f"[{r['V_reg']['diff_ci_low']:+.3f}, {r['V_reg']['diff_ci_high']:+.3f}] "
              f"DET {r['V_reg']['mde']:.3f} head {r['V_reg']['headroom_closed_vs_entropy']:+.3f}",
              flush=True)

    # member metrics for the record (from the artefacts used)
    from multiseed_corpus import corpus_label_hx, hx_metrics

    metrics = {}
    for role, blks in raw.items():
        y = np.array([corpus_label_hx(it) for it in hx.load_split("test")])
        metrics[role] = hx_metrics(y, blks["test"]["probs"].argmax(1))
    block["member_metrics"] = metrics
    block["mean_dL"] = float(y_test.mean())
    block["share_neg"] = float((y_test < 0).mean())

    report = json.loads(NUM.read_text()) if NUM.exists() else {}
    report.setdefault("stage", "review2-D3-multiseed-hx-paper")
    report.setdefault("corpus", "hx")
    report["definition"] = ("primary xlm-roberta-base @ s; ensemble members bert-base-uncased @ s, "
                            "roberta-base @ s, xlm-roberta-base @ s+1; D over the four models incl. primary "
                            "(features_c.py). s=42 is the published arm.")
    report.setdefault("budgets", list(BUDGETS))
    report.setdefault("per_seed", {})
    report["per_seed"][str(seed)] = block
    report["seeds"] = sorted({int(k) for k in report["per_seed"]})
    deltas = [report["per_seed"][str(s)]["budgets"]["0.1"]["V_reg"]["diff_vs_ref"] for s in report["seeds"]]
    report["summary"] = {"delta_at_10pct": deltas, "mean": float(np.mean(deltas)),
                         "sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else float("nan"),
                         "min": float(np.min(deltas)), "max": float(np.max(deltas))}
    tmp = NUM.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(NUM)
    print(f"[hx-paper seed {seed}] wrote {NUM} (seeds {report['seeds']}, Δ@10 {deltas})", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--stage", required=True, choices=["members", "estimate"])
    ap.add_argument("--only", default="")
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()
    if args.stage == "members":
        return train_members(args.seed, only=args.only)
    return estimate_seed(args.seed, iters=args.bootstrap_iters)


if __name__ == "__main__":
    raise SystemExit(main())
