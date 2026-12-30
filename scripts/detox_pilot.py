#!/usr/bin/env python3
"""detox_pilot.py — exploratory pilot: can Wikipedia Detox carry a VERA second confirmation?

This is an EXPLORATORY pilot, not a confirmatory run. Everything it writes is exploratory and must
not be called a "second confirmation" until a fresh pre-registration is approved by Josh
(`notes/SECOND_CONFIRMATION_DETOX_20261216.md` is the task note; the manuscript is untouched).

Subcommands
  census  read-only counts over the two Figshare TSVs in the ubuntu-2 data lake: items, annotations
          per item, f = frac(toxicity == 1) per item, base rate under the majority rule, split sizes,
          text length, f off the 1/10 grid, rev_id / exact-text leakage across splits, exact-text
          overlap with the Civil Comments sample and HateXplain, construct checks (score <-> label).
          Writes `numbers/SECOND_detox_census.json`.
  train   XLM-R base fine-tuned on the Detox train split with the VERA recipe of the manuscript
          (§4.2-4.3: 3 epochs, AdamW lr 2e-5 linear schedule, batch 16, weight decay 0.01, grad clip
          1.0, max_len 128, seed 42, inverse-frequency class weights) -> checkpoint + deterministic
          dev/test probabilities + K=10 MC-dropout variance. Writes `results/detox/detox_detector.json`.
  power   dL per item (vera.review_cc, cost matrix 10:2, the convention of record), a V-hat fitted on
          dev from the deployable U block (one member only: the D block needs the two extra members,
          not trained in this pilot), paired bootstrap at the 5/10/20% budgets (vera.metrics
          .bootstrap_gain, 4000 resamples, seed 42 -> MDE = 2.8 x sd of the paired difference), and
          the error-risk statistics (AUC(error, risk), AUC(p, majority), error rate). Merged into the
          census JSON under `detector` and `power`.

Data (kept in the data lake, never in the repo / git):
  /home/ubuntu/datasets/raw/wikipedia_detox/toxicity_annotations.tsv        (36,177,321 B)
  /home/ubuntu/datasets/raw/wikipedia_detox/toxicity_annotated_comments.tsv (78,187,921 B)

Run (ubuntu-2): census needs stdlib only; train/power need the torch env (toxkgvi-gpu-ft).
  python3 scripts/detox_pilot.py census
  gpujob.sh run josh vera-detox-pilot -- ~/miniconda3/envs/toxkgvi-gpu-ft/bin/python \
      scripts/detox_pilot.py train
  ~/miniconda3/envs/toxkgvi-gpu-ft/bin/python scripts/detox_pilot.py power
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = "/home/ubuntu/datasets/raw/wikipedia_detox"
DEFAULT_CC = "/mnt/ssd1tb/project/vera/data/cc"
DEFAULT_HX = "/home/ubuntu/datasets/raw/hatexplain/splits"
DEFAULT_OUT = str(ROOT / "numbers" / "SECOND_detox_census.json")
DEFAULT_ARTEFACT = str(ROOT / "results" / "detox" / "detox_detector.json")
DEFAULT_CKPT = str(ROOT / "results" / "detox" / "ckpt_seed42")

MODEL_NAME = "xlm-roberta-base"
SEED = 42


# --------------------------------------------------------------------------- data access


def load_detox(data_dir: str):
    """Join the two TSVs on rev_id: one dict per comment with its per-annotator toxicity labels."""
    data = Path(data_dir)
    comments: dict[str, dict] = {}
    with (data / "toxicity_annotated_comments.tsv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rev = row["rev_id"].strip()
            comments[rev] = {
                "rev_id": rev,
                "comment": row["comment"],
                "year": row["year"],
                "logged_in": row["logged_in"],
                "ns": row["ns"],
                "sample": row["sample"],
                "split": row["split"],
                "ann": [],
            }
    missing_in_comments = 0
    with (data / "toxicity_annotations.tsv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rev = row["rev_id"].strip()
            if rev not in comments:
                missing_in_comments += 1
                continue
            comments[rev]["ann"].append(int(row["toxicity"]))
    items = list(comments.values())
    for it in items:
        n = len(it["ann"])
        it["n_ann"] = n
        it["k_tox"] = int(sum(it["ann"]))
        it["f"] = (it["k_tox"] / n) if n else None
        it["tokens"] = it["comment"].split()
    return items, {"annotations_without_comment": missing_in_comments}


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cc_index(cc_dir: str) -> dict[str, list[tuple[str, str]]]:
    idx: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split in ("train", "dev", "test"):
        p = Path(cc_dir) / f"{split}.jsonl"
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    idx[norm_text(rec["text"])].append((str(rec["post_id"]), split))
    return idx


def load_hx_index(hx_dir: str) -> dict[str, list[tuple[str, str]]]:
    idx: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split in ("train", "dev", "test"):
        p = Path(hx_dir) / f"{split}.jsonl"
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    idx[norm_text(" ".join(rec["post_tokens"]))].append((str(rec["post_id"]), split))
    return idx


def majority(f: float | None) -> int:
    """Civil Comments' own aggregation, the convention of record: majority = fraction >= 0.5."""
    return int(f is not None and f >= 0.5)


def _percentiles(xs: list[float]) -> dict:
    xs = sorted(xs)
    n = len(xs)

    def q(p: float) -> float:
        return xs[min(n - 1, max(0, int(math.floor(p * (n - 1) + 0.5))))]

    return {"mean": sum(xs) / n, "median": q(0.5), "p90": q(0.9), "p95": q(0.95),
            "p99": q(0.99), "max": xs[-1]}


# --------------------------------------------------------------------------- census


def cmd_census(args) -> int:
    data = Path(args.data_dir)
    items, meta = load_detox(args.data_dir)
    n_items = len(items)

    # files
    files = {}
    for name in ("toxicity_annotations.tsv", "toxicity_annotated_comments.tsv"):
        p = data / name
        files[name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    n_ann = sum(it["n_ann"] for it in items)

    # annotation counts per item
    ann_per_item = Counter(it["n_ann"] for it in items)

    # f histogram (exact fractions)
    f_exact: Counter[Fraction] = Counter()
    for it in items:
        if it["n_ann"]:
            f_exact[Fraction(it["k_tox"], it["n_ann"])] += 1
    hist = [{"f": f"{fr.numerator}/{fr.denominator}", "f_decimal": round(float(fr), 6), "n": c}
            for fr, c in sorted(f_exact.items(), key=lambda kv: float(kv[0]))]

    fs = [it["f"] for it in items if it["f"] is not None]
    zero = sum(1 for x in fs if x == 0.0)
    one = sum(1 for x in fs if x == 1.0)
    contested = sum(1 for x in fs if 0.0 < x < 1.0)
    ties = sum(1 for x in fs if x == 0.5)
    off_tenth = sum(1 for it in items if it["f"] is not None and it["n_ann"] not in (1, 10)
                    and Fraction(it["k_tox"], it["n_ann"]).denominator not in (1, 10))
    at_fstar = sum(1 for it in items if it["f"] is not None and abs(it["f"] - 1.0 / 6.0) < 1e-12)

    base_rate = sum(majority(it["f"]) for it in items) / n_items
    base_rate_strict = sum(1 for it in items if it["f"] is not None and it["f"] > 0.5) / n_items
    ann_base_rate = sum(it["k_tox"] for it in items) / n_ann if n_ann else None

    splits = {}
    for sp in ("train", "dev", "test"):
        sub = [it for it in items if it["split"] == sp]
        n = len(sub)
        splits[sp] = {
            "n": n,
            "share": n / n_items,
            "base_rate_majority": sum(majority(it["f"]) for it in sub) / n if n else None,
            "mean_f": sum(it["f"] for it in sub) / n if n else None,
            "contested_share": sum(1 for it in sub if 0.0 < it["f"] < 1.0) / n if n else None,
            "mean_annotators": sum(it["n_ann"] for it in sub) / n if n else None,
        }

    # text length (whitespace words; the Figshare text carries NEWLINE_TOKEN / TAB_TOKEN placeholders)
    lens_all = [len(it["tokens"]) for it in items]
    length = _percentiles([float(x) for x in lens_all])
    length.update({
        "share_gt_64_words": sum(1 for x in lens_all if x > 64) / n_items,
        "share_gt_128_words": sum(1 for x in lens_all if x > 128) / n_items,
        "share_empty": sum(1 for x in lens_all if x == 0) / n_items,
        "n_with_newline_token": sum(1 for it in items
                                    if "NEWLINE_TOKEN" in it["comment"] or "TAB_TOKEN" in it["comment"]),
    })
    chars = [len(it["comment"]) for it in items]
    length["chars_mean"] = sum(chars) / n_items
    length["chars_median"] = sorted(chars)[n_items // 2]

    # leakage: rev_id
    revs = [it["rev_id"] for it in items]
    rev_dup = len(revs) - len(set(revs))
    rev_splits = defaultdict(set)
    for it in items:
        rev_splits[it["rev_id"]].add(it["split"])
    rev_cross_split = sum(1 for v in rev_splits.values() if len(v) > 1)
    rev_ann_splits = defaultdict(set)
    for it in items:
        rev_ann_splits[it["rev_id"]].add(it["split"])

    # leakage: exact text (raw and normalised) within Detox, across splits
    raw_map: dict[str, list[dict]] = defaultdict(list)
    norm_map: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        raw_map[it["comment"]].append(it)
        norm_map[norm_text(it["comment"])].append(it)

    def dup_summary(m: dict[str, list[dict]]) -> dict:
        groups = [g for g in m.values() if len(g) > 1]
        cross = [g for g in groups if len({x["split"] for x in g}) > 1]
        items_in_dups = sum(len(g) for g in groups)
        ex = [{"text": norm_text(g[0]["comment"])[:200],
               "members": [{"rev_id": x["rev_id"], "split": x["split"]} for x in g[:5]]}
              for g in cross[:10]]
        return {"n_groups": len(groups), "n_items_in_groups": items_in_dups,
                "n_cross_split_groups": len(cross), "n_items_cross_split": sum(len(g) for g in cross),
                "examples_cross_split": ex}

    leak = {
        "rev_id_duplicate_rows": rev_dup,
        "rev_id_in_more_than_one_split": rev_cross_split,
        "items_without_annotations": sum(1 for it in items if it["n_ann"] == 0),
        "annotations_without_comment": meta["annotations_without_comment"],
        "exact_text_raw": dup_summary(raw_map),
        "exact_text_normalised": dup_summary(norm_map),
        "verdict": "PASS" if (rev_dup == 0 and rev_cross_split == 0
                              and dup_summary(norm_map)["n_cross_split_groups"] == 0) else "FAIL",
    }

    # overlap: exact normalised text vs the Civil Comments sample (70k, the split of record) and HateXplain
    cc_idx = load_cc_index(args.cc_dir) if args.cc_dir else {}
    hx_idx = load_hx_index(args.hx_dir) if args.hx_dir else {}
    cc_hits, hx_hits = [], []
    cc_seen = hx_seen = 0
    for it in items:
        t = norm_text(it["comment"])
        if cc_idx and t in cc_idx:
            cc_seen += 1
            if len(cc_hits) < 15:
                cc_hits.append({"rev_id": it["rev_id"], "split": it["split"],
                                "cc": [{"post_id": p, "split": s} for p, s in cc_idx[t][:3]],
                                "text": t[:200]})
        if hx_idx and t in hx_idx:
            hx_seen += 1
            if len(hx_hits) < 15:
                hx_hits.append({"rev_id": it["rev_id"], "split": it["split"],
                                "hx": [{"post_id": p, "split": s} for p, s in hx_idx[t][:3]],
                                "text": t[:200]})
    overlap = {
        "cc_texts_indexed": sum(len(v) for v in cc_idx.values()),
        "cc_scope": f"{args.cc_dir}/{{train,dev,test}}.jsonl (the 60k/5k/5k sample the study uses; "
                    f"the full 1.8M Civil Comments is not on ubuntu-2)",
        "cc_normalised_exact_matches": cc_seen,
        "cc_examples": cc_hits,
        "hx_texts_indexed": sum(len(v) for v in hx_idx.values()),
        "hx_scope": f"{args.hx_dir}/{{train,dev,test}}.jsonl (full HateXplain: 19,229 items)",
        "hx_normalised_exact_matches": hx_seen,
        "hx_examples": hx_hits,
        "match_rule": "lowercase, collapse whitespace, strip; exact string equality on the full text",
    }

    # construct: the label is the worker's binary toxicity judgement derived from a 5-point score
    tox_values = Counter()
    score_by_tox = defaultdict(Counter)
    consistent = True
    workers = set()
    with (data / "toxicity_annotations.tsv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            t, s = int(row["toxicity"]), float(row["toxicity_score"])
            tox_values[t] += 1
            score_by_tox[t][s] += 1
            consistent = consistent and ((t == 1) == (s < 0))
            workers.add(row["worker_id"])

    def rate_by(field: str) -> dict:
        buckets = defaultdict(list)
        for it in items:
            buckets[getattr(it, field) if hasattr(it, field) else it[field]].append(it)
        return {str(k): {"n": len(v), "base_rate_majority": sum(majority(x["f"]) for x in v) / len(v),
                         "mean_f": sum(x["f"] for x in v) / len(v)}
                for k, v in sorted(buckets.items(), key=lambda kv: str(kv[0]))}

    construct = {
        "label_field": "toxicity in toxicity_annotations.tsv, one row per (rev_id, worker_id)",
        "toxicity_values": {str(k): v for k, v in sorted(tox_values.items())},
        "toxicity_score_values_by_label": {str(k): {str(int(s)): c for s, c in sorted(v.items())}
                                           for k, v in sorted(score_by_tox.items())},
        "toxicity_equals_score_below_zero": consistent,
        "documented_question": "Research:Detox/Data_Release: toxicity_label = 1 iff the worker gave a "
                               "toxicity_score < 0 on the -2 (very toxic) .. +2 (very healthy) scale "
                               "('perceived as likely to make people want to leave the discussion' "
                               "vs 'healthy to conversation'); ~10 Crowdflower workers per comment.",
        "n_workers": len(workers),
        "by_sample": rate_by("sample"),
        "by_namespace": rate_by("ns"),
        "by_logged_in": rate_by("logged_in"),
        "by_split": {sp: {"n": splits[sp]["n"], "base_rate_majority": splits[sp]["base_rate_majority"]}
                     for sp in splits},
    }

    out = {
        "pilot": "SECOND_DETOX — exploratory only, NOT a second confirmation",
        "generated": args.date,
        "corpus": "Wikipedia Talk Labels: Toxicity (Wikipedia Detox; Wulczyn, Thain & Dixon 2017; "
                  "figshare 4563973)",
        "licence": "CC0 (Research:Detox/Data_Release)",
        "files": files,
        "census": {
            "n_items": n_items,
            "n_annotations": n_ann,
            "annotators_per_item": {str(k): v for k, v in sorted(ann_per_item.items())},
            "annotators_per_item_mean": n_ann / n_items,
            "f_histogram": hist,
            "f_zero": zero, "f_one": one,
            "f_contested_0_lt_f_lt_1": contested,
            "f_contested_share": contested / n_items,
            "f_ties_exactly_half": ties,
            "f_off_grid_denominator_not_1_or_10": off_tenth,
            "f_exactly_at_fstar_1_6": at_fstar,
            "base_rate_majority": base_rate,
            "base_rate_majority_strict_gt_half": base_rate_strict,
            "annotation_level_toxic_rate": ann_base_rate,
            "mean_f": sum(fs) / len(fs),
            "splits": splits,
            "text_length_words": length,
        },
        "leakage": leak,
        "overlap": overlap,
        "construct": construct,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[census] {n_items:,} items, {n_ann:,} annotations, base rate {base_rate:.4f}, "
          f"contested {contested / n_items:.3f} -> {out_path}", flush=True)
    return 0


# --------------------------------------------------------------------------- train


def cmd_train(args) -> int:
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from vera.model import load_model, predict_probs, train_detector  # noqa: E402

    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    items, _ = load_detox(args.data_dir)
    split_of = {}
    train, dev, test = [], [], []
    for it in items:
        rec = {"rev_id": it["rev_id"], "tokens": it["tokens"], "f": it["f"], "split": it["split"]}
        split_of[it["rev_id"]] = it["split"]
        {"train": train, "dev": dev, "test": test}[it["split"]].append(rec)
    print(f"[data] train={len(train):,} dev={len(dev):,} test={len(test):,}", flush=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model, tokenizer, device = load_model(MODEL_NAME, num_labels=2)
    print(f"[model] {MODEL_NAME} on {device}", flush=True)

    labels = [majority(it["f"]) for it in train]
    pos = float(np.mean(labels))
    class_weights = [0.5 / max(1e-6, 1 - pos), 0.5 / max(1e-6, pos)]
    print(f"[weights] pos_rate={pos:.4f} class_weights={['%.3f' % w for w in class_weights]}", flush=True)

    import time
    t0 = time.time()
    stats = train_detector(model, tokenizer, train, epochs=int(cfg["epochs"]),
                           batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]),
                           max_len=int(cfg["max_len"]), seed=SEED, labels=labels,
                           class_weights=class_weights)
    train_seconds = time.time() - t0
    print(f"[train] {train_seconds / 60:.1f} min, loss {stats['train_loss']:.4f}", flush=True)

    ckpt = Path(args.ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt)
    tokenizer.save_pretrained(ckpt)

    def binary_metrics(y, pred):
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        return {"accuracy": float((pred == y).mean()),
                "f1_toxic": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
                "precision_toxic": float(prec), "recall_toxic": float(rec),
                "pred_pos_rate": float((pred == 1).mean()), "true_pos_rate": float((y == 1).mean()),
                "fpr": float(fpr)}

    K = int(cfg["mc_dropout_K"])
    max_len = int(cfg["max_len"])
    blobs = {}
    for name, sub in (("dev", dev), ("test", test)):
        y = np.array([majority(it["f"]) for it in sub])
        probs, _ = predict_probs(model, tokenizer, sub, max_len=max_len, mc_dropout=0)
        _, var = predict_probs(model, tokenizer, sub, max_len=max_len, mc_dropout=K, seed=int(cfg["mc_seed"]))
        blobs[name] = {
            "rev_ids": [it["rev_id"] for it in sub],
            "f": [float(it["f"]) for it in sub],
            "probs": probs.tolist(),
            "mc_var": var.sum(1).tolist(),
            "metrics": binary_metrics(y, probs.argmax(1)),
        }
        print(f"[{name}] {blobs[name]['metrics']}", flush=True)

    # tokenizer-level truncation at max_len (what the model actually sees)
    tok_len = [len(x) for x in tokenizer([it["tokens"] for it in test],
                                         is_split_into_words=True, truncation=False)["input_ids"]]
    truncated = sum(1 for x in tok_len if x > max_len) / len(tok_len)
    print(f"[test] tokenizer length > {max_len}: {truncated:.3f}", flush=True)

    artefact = {
        "pilot": "SECOND_DETOX — exploratory only",
        "corpus": "wikipedia_detox_toxicity",
        "seed": SEED,
        "model_name": MODEL_NAME,
        "config": {k: cfg[k] for k in ("epochs", "batch_size", "lr", "max_len", "mc_dropout_K", "mc_seed")},
        "class_weights": class_weights,
        "train_pos_rate": pos,
        "train_n": len(train), "dev_n": len(dev), "test_n": len(test),
        "train_seconds": train_seconds,
        "train_loss": stats["train_loss"],
        "ckpt": str(ckpt),
        "test_truncated_share_at_max_len": truncated,
        "dev": blobs["dev"],
        "test": blobs["test"],
    }
    apath = Path(args.artefact)
    apath.parent.mkdir(parents=True, exist_ok=True)
    apath.write_text(json.dumps(artefact))
    print(f"[done] wrote {apath} ({apath.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


# --------------------------------------------------------------------------- power


def _norm_entropy(probs):
    import numpy as np
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1) / math.log(probs.shape[1])


def _margin(probs):
    import numpy as np
    s = np.sort(probs, axis=1)
    return s[:, -1] - s[:, -2]


def cmd_power(args) -> int:
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    sys.path.insert(0, str(ROOT / "src"))
    from vera import metrics as mt  # noqa: E402
    from vera.model import margin, normalised_entropy  # noqa: E402
    from vera.review_cc import annotator_distribution_cc, cost_matrix_cc, review_value_cc  # noqa: E402

    cfg = json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    cost = cost_matrix_cc(cfg)
    art = json.loads(Path(args.artefact).read_text())

    def arrays(blob):
        probs = np.array(blob["probs"], dtype=float)
        f = np.array(blob["f"], dtype=float)
        mc_var = np.array(blob["mc_var"], dtype=float)
        rv = review_value_cc(probs, f, items=[{"tox_frac": x} for x in f], cost=cost, draws=0)
        pred = probs.argmax(1)
        p_ann = annotator_distribution_cc(f)
        out = {
            "probs": probs, "f": f, "pred": pred, "dL": rv["dL"],
            "entropy": normalised_entropy(probs), "margin": margin(probs), "p_max": probs.max(1),
            "prob_normal": probs[:, 0], "prob_toxic": probs[:, 1], "mc_var_total": mc_var,
            "ambiguity": 1.0 - p_ann.max(1),
            "flip_prob": 1.0 - p_ann[np.arange(len(f)), pred],
            "p_model_correct": p_ann[np.arange(len(f)), pred],
            "majority": (f >= 0.5).astype(int),
        }
        return out

    dev, test = arrays(art["dev"]), arrays(art["test"])
    U = ["entropy", "margin", "p_max", "prob_normal", "prob_toxic", "mc_var_total"]
    CEIL = ["ambiguity", "flip_prob", "p_model_correct"]
    Xd = np.column_stack([dev[k] for k in U])
    Xt = np.column_stack([test[k] for k in U])
    Cd = np.column_stack([dev[k] for k in CEIL])
    Ct = np.column_stack([test[k] for k in CEIL])
    y_dev, y_test = dev["dL"], test["dL"]

    def fit_reg(Xa, ya, Xb, linear=False):
        m = (make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=SEED)) if linear
             else HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                l2_regularization=1.0, random_state=SEED))
        m.fit(Xa, ya)
        return m, np.asarray(m.predict(Xb), dtype=float)

    def fit_clf(Xa, ya, Xb):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=SEED)
        m.fit(Xa, ya)
        return m, m.predict_proba(Xb)[:, 1]

    # estimator family chosen on dev by 5-fold CV with the endpoint itself (cc_estimator.py rule)
    oof = {k: np.zeros(len(y_dev)) for k in ("reg", "clf", "linear")}
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=SEED).split(Xd):
        oof["reg"][te] = fit_reg(Xd[tr], y_dev[tr], Xd[te])[1]
        oof["linear"][te] = fit_reg(Xd[tr], y_dev[tr], Xd[te], linear=True)[1]
        oof["clf"][te] = fit_clf(Xd[tr], (y_dev[tr] > 0).astype(int), Xd[te])[1]
    cv_gains = {k: float(mt.gain_per_slot(y_dev, mt.order_by_signal(v), 0.1)) for k, v in oof.items()}
    sel = max(cv_gains, key=cv_gains.get)

    preds = {}
    preds["V_reg_U"] = fit_reg(Xd, y_dev, Xt)[1]
    preds["V_clf_U"] = fit_clf(Xd, (y_dev > 0).astype(int), Xt)[1]
    preds["V_linear_U"] = fit_reg(Xd, y_dev, Xt, linear=True)[1]
    preds["V_CEIL"] = fit_reg(Cd, y_dev, Ct)[1]          # annotation-informed ceiling, not deployable
    sel_key = {"reg": "V_reg_U", "clf": "V_clf_U", "linear": "V_linear_U"}[sel]

    signals = {
        "entropy": test["entropy"],
        "margin_low": -test["margin"],
        "mc_dropout": test["mc_var_total"],
        "V_reg_U": preds["V_reg_U"],
        "V_clf_U": preds["V_clf_U"],
        "V_linear_U": preds["V_linear_U"],
        "V_CEIL": preds["V_CEIL"],
        "oracle": y_test,
    }
    boot = {}
    for b in (0.05, 0.10, 0.20):
        boot[str(b)] = mt.bootstrap_gain(y_test, signals, b, iters=int(args.bootstrap_iters), seed=SEED)
        print(f"[boot {b:.0%}] " + ", ".join(
            f"{k}: d={v.get('diff_vs_ref', 0):+.3f} mde={v.get('mde', float('nan')):.3f} "
            f"p={v.get('p_gt_ref', float('nan')):.2f}" for k, v in boot[str(b)].items() if k != "entropy"),
            flush=True)

    # error-risk statistics (same statistics as the language block / the ConvAbuse pilot)
    pred, maj = test["pred"], test["majority"]
    err = (pred != maj).astype(int)
    risk = 1.0 - test["p_max"]
    stats_block = {
        "n": int(len(y_test)),
        "error_rate": float(err.mean()),
        "auc_error_risk": mt.auc(risk, err),
        "auc_p_toxic_majority": mt.auc(test["prob_toxic"], maj),
        "auc_entropy_dL_positive": mt.auc(test["entropy"], (y_test > 0).astype(int)),
        "auc_V_selected_dL_positive": mt.auc(preds[sel_key], (y_test > 0).astype(int)),
        "auc_V_CEIL_dL_positive": mt.auc(preds["V_CEIL"], (y_test > 0).astype(int)),
        "brier": float(((test["prob_toxic"] - maj) ** 2).mean()),
        "mean_abs_p_minus_f": float(np.abs(test["prob_toxic"] - test["f"]).mean()),
        "test_metrics": art["test"]["metrics"],
        "dev_metrics": art["dev"]["metrics"],
        "dL_positive_share": float((y_test > 0).mean()),
        "dL_negative_share": float((y_test < 0).mean()),
        "dL_zero_share": float((y_test == 0).mean()),
        "dL_mean": float(y_test.mean()),
    }

    out = json.loads(Path(args.out).read_text())
    out["detector"] = {
        "model_name": art["model_name"], "seed": art["seed"], "config": art["config"],
        "class_weights": art["class_weights"], "train_pos_rate": art["train_pos_rate"],
        "train_n": art["train_n"], "dev_n": art["dev_n"], "test_n": art["test_n"],
        "train_minutes": round(art["train_seconds"] / 60, 1),
        "train_loss": art["train_loss"],
        "test_truncated_share_at_max_len": art.get("test_truncated_share_at_max_len"),
        "ckpt": art["ckpt"],
        "members_fitted": 1,
        "note": "one XLM-R base member; the D block (ensemble disagreement) needs the RoBERTa and "
                "DeBERTa-v3 members of §4.2 and was not trained for this pilot",
    }
    out["power"] = {
        "convention": "MDE = 2.8 x sd of the paired-bootstrap difference in gain per slot "
                      "(vera.metrics.bootstrap_gain: resample items with re-ranking inside every "
                      "resample, 4000 resamples, seed 42); cost matrix 10:2, f* = 1/6; reviewer = "
                      "pluralistic annotator draw (review_cc.review_value_cc)",
        "estimator_blocks": {"U": U, "CEILING_diagnostic_only": CEIL,
                             "D": "not available (single member)"},
        "estimator_selection_dev_cv": {"gains_at_10pct": cv_gains, "selected": sel,
                                       "selected_signal": sel_key},
        "bootstrap": boot,
        "statistics": stats_block,
        "note": "single-member V-hat (U block). MDE is the paired-bootstrap dispersion of the "
                "V-hat vs entropy difference at the decisive 10% budget.",
    }
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[power] selected {sel} ({sel_key}); MDE @10% = {boot['0.1'][sel_key]['mde']:.4f}; "
          f"delta = {boot['0.1'][sel_key]['diff_vs_ref']:+.4f}", flush=True)
    return 0


# --------------------------------------------------------------------------- cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("census")
    p.add_argument("--data-dir", default=DEFAULT_DATA)
    p.add_argument("--cc-dir", default=DEFAULT_CC)
    p.add_argument("--hx-dir", default=DEFAULT_HX)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--date", default="2026-12-17")
    p.set_defaults(func=cmd_census)

    p = sub.add_parser("train")
    p.add_argument("--data-dir", default=DEFAULT_DATA)
    p.add_argument("--artefact", default=DEFAULT_ARTEFACT)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("power")
    p.add_argument("--artefact", default=DEFAULT_ARTEFACT)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--bootstrap-iters", type=int, default=4000)
    p.set_defaults(func=cmd_power)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
