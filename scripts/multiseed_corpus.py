#!/usr/bin/env python3
"""multiseed_corpus.py — seed replication (42 legacy / 43 / 44) of the deployable estimator on the
three other corpora of the paper (Wikipedia Detox, Measuring Hate Speech, HateXplain).

It reproduces, per (corpus, seed), the pipeline of `numbers/D3_MULTISEED_CC.json`
(`scripts/d3_multiseed_cc.py`):

  members   train xlm-roberta-base (primary, with K=10 seeded MC dropout) + roberta-base +
            microsoft/deberta-v3-base at seed S with the frozen recipe of the corpus; checkpoint is
            written immediately after training and reused (re-score) when present. Seed 42 reuses the
            existing confirmatory artefacts (no training); for HateXplain the third member
            (deberta-v3-base) did not exist at seed 42 and is trained here so that the member set is
            identical across the three seeds.
  features  U (primary uncertainty, incl. mc_var_total), D (three-member disagreement) and CEIL
            (ambiguity / flip_prob / p_model_correct) rows for dev and test -> features_{dev,test}.json
            in results/multiseed/<corpus>/seed<S>/ (no round-trip, kNN or instability blocks).
  estimate  HistGradientBoostingRegressor(random_state=S) on U+D fitted on dev, paired bootstrap on
            test (vera.metrics.bootstrap_gain, 4000 resamples, seed S, reference key `entropy`) at
            budgets 5/10/20 %, ceiling_udf = same regressor on U+D+f (f = annotation fraction; for
            HateXplain f = 1 - p_ann(normal), the definition of d3_baselines.load_hx),
            headroom_closed_vs_entropy, oracle; the per-seed block is merged into
            numbers/<corpus>_MULTISEED.json (never overwriting other seeds).

Targets: dL of vera.review_cc.review_value_cc (Detox, MHS; cost 10:2) and of vera.review.review_value
(HateXplain, 3-class cost matrix of configs/killtest.json), evaluated with the primary's
probabilities, exactly as in the published per-corpus artefacts.

  gpujob.sh run alex vera-multiseed -- ~/miniconda3/envs/toxkgvi-gpu-ft/bin/python \
      scripts/multiseed_corpus.py --corpus hx --seed 43 --stage members
  python scripts/multiseed_corpus.py --corpus hx --seed 43 --stage features
  python scripts/multiseed_corpus.py --corpus hx --seed 43 --stage estimate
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

DATA_DETOX = "/home/ubuntu/datasets/raw/wikipedia_detox"
MS_DIR = ROOT / "results" / "multiseed"

MEMBERS = ("xlm-roberta-base", "roberta-base", "microsoft/deberta-v3-base")
SHORT = {"xlm-roberta-base": "xlm-roberta-base", "roberta-base": "roberta-base",
         "microsoft/deberta-v3-base": "deberta-v3-base"}
PRIMARY = "xlm-roberta-base"
EPS = 1e-12

U_BIN = ["entropy", "margin", "p_max", "prob_normal", "prob_toxic", "mc_var_total"]
D_BIN = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary",
         "ens_prob_toxic_std", "ens_mean_pmax"]
U_HX = ["entropy", "margin", "p_max", "mc_var_total", "prob_normal", "prob_offensive", "prob_hatespeech"]
D_HX = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary", "ens_prob_hs_std",
        "ens_mean_pmax"]
CEIL = ["ambiguity", "flip_prob", "p_model_correct"]
BUDGETS = ("0.05", "0.1", "0.2")
SEEDS = (42, 43, 44)


def short_of(short: str) -> str:
    return short


# --------------------------------------------------------------------------- helpers

def binary_metrics(y, pred) -> dict:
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


def macro_f1(y_true, y_pred, n_classes: int = 3) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


def hx_metrics(y_true, y_pred) -> dict:
    out = {"accuracy": float((y_pred == y_true).mean()), "f1_macro": macro_f1(y_true, y_pred)}
    for c, lab in enumerate(("normal", "offensive", "hatespeech")):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[f"f1_{lab}"] = float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0
    return out


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, None); q = np.clip(np.asarray(q, dtype=float), EPS, None)
    p = p / p.sum(-1, keepdims=True); q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * np.log2(a / b)).sum(-1)  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def msdir(corpus: str, seed: int) -> Path:
    return MS_DIR / corpus / f"seed{seed}"


def numbers_path(corpus: str) -> Path:
    return ROOT / "numbers" / f"{corpus.upper()}_MULTISEED.json"


# --------------------------------------------------------------------------- corpus data / config

def corpus_cfg(corpus: str) -> dict:
    if corpus == "detox":
        return json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    if corpus == "mhs":
        return json.loads((ROOT / "configs" / "step1_cc.json").read_text())
    if corpus == "hx":
        return json.loads((ROOT / "configs" / "killtest.json").read_text())
    raise ValueError(corpus)


def corpus_data(corpus: str) -> dict:
    """Items of train/dev/test in the frozen order, training labels and class weights."""
    cfg = corpus_cfg(corpus)
    if corpus == "detox":
        from detox_pilot import load_detox, majority
        items, _ = load_detox(DATA_DETOX)
        splits = {s: [{"rev_id": it["rev_id"], "tokens": it["tokens"], "f": it["f"]}
                      for it in items if it["split"] == s] for s in ("train", "dev", "test")}
        labels = [majority(it["f"]) for it in splits["train"]]
        pos = float(np.mean(labels))
        cw = [0.5 / max(1e-6, 1 - pos), 0.5 / max(1e-6, pos)]
        return {"splits": splits, "id_key": "rev_id", "labels": labels, "class_weights": cw,
                "cfg": cfg, "n_classes": 2}
    if corpus == "mhs":
        from mhs_confirm import load_items
        it_df = load_items()
        splits = {}
        for s in ("train", "dev", "test"):
            d = it_df[it_df["split"] == s].sort_values("comment_id")
            splits[s] = [{"rev_id": str(int(r.comment_id)), "tokens": str(r.text).split(), "f": float(r.f)}
                         for r in d.itertuples()]
        labels = [int(it["f"] >= 0.5) for it in splits["train"]]
        pos = float(np.mean(labels))
        cw = [0.5 / max(1e-6, 1 - pos), 0.5 / max(1e-6, pos)]
        return {"splits": splits, "id_key": "rev_id", "labels": labels, "class_weights": cw,
                "cfg": cfg, "n_classes": 2}
    if corpus == "hx":
        from vera import data as hx
        splits = {s: hx.load_split(s) for s in ("train", "dev", "test")}
        labels = [hx.LABEL2ID[hx.majority_label(it["annotators"])] for it in splits["train"]]
        return {"splits": splits, "id_key": "post_id", "labels": labels, "class_weights": None,
                "cfg": cfg, "n_classes": 3}
    raise ValueError(corpus)


# --------------------------------------------------------------------------- members

def train_loop(model, tokenizer, items, epochs: int, batch_size: int, lr: float, max_len: int,
               seed: int, labels, class_weights=None, log_every: int = 400) -> dict:
    """Same optimiser/schedule/seeding as vera.model.train_detector, but the loss is always the
    explicit cross-entropy on out.logits (vera.model.train_detector falls back to out.loss, which is
    None when no class weights are passed — the HateXplain path, where no class weights are used)."""
    import torch
    from torch.utils.data import DataLoader

    from vera.model import TokenListDataset

    torch.manual_seed(seed)
    ds = TokenListDataset([it["tokens"] for it in items], tokenizer, labels, max_len=max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, epochs * len(loader))
    sched = torch.optim.lr_scheduler.LinearLR(optim, start_factor=1.0, end_factor=0.0,
                                              total_iters=total_steps)
    device = next(model.parameters()).device
    weight = (torch.tensor(list(class_weights), dtype=torch.float, device=device)
              if class_weights is not None else None)
    model.train()
    running, seen, last_loss = 0.0, 0, float("nan")
    for epoch in range(epochs):
        for step, (batch, y) in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            y = y.to(device)
            out = model(**batch)
            loss = torch.nn.functional.cross_entropy(out.logits, y, weight=weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            running += float(loss.detach())
            seen += 1
            last_loss = running / seen
            if log_every and seen % log_every == 0:
                print(f"  [train] epoch {epoch + 1} step {seen} mean_loss={last_loss:.4f}", flush=True)
    return {"train_loss": last_loss, "steps": seen}


def cmd_members(args, corpus: str, seed: int) -> int:
    import torch
    from vera.model import load_model, predict_probs

    outdir = msdir(corpus, seed)
    outdir.mkdir(parents=True, exist_ok=True)

    if seed == 42 and corpus != "hx":
        print(f"[seed 42] {corpus}: legacy confirmatory member artefacts reused — no training", flush=True)
        return 0
    if seed == 42 and corpus == "hx":
        targets = [m for m in MEMBERS if SHORT[m] == "deberta-v3-base"]
    else:
        targets = list(MEMBERS)

    data = corpus_data(corpus)
    cfg = data["cfg"]
    splits = data["splits"]
    print(f"[data] {corpus} seed {seed}: train={len(splits['train']):,} dev={len(splits['dev']):,} "
          f"test={len(splits['test']):,}", flush=True)

    for model_name in targets:
        short = SHORT[model_name]
        if args.only and args.only not in (short, model_name):
            continue
        art_path = outdir / f"member_{short}.json"
        if art_path.exists():
            print(f"[{short}] artefact present, skipping", flush=True)
            continue
        ckpt = outdir / f"ckpt_{short}"
        torch.manual_seed(seed)
        np.random.seed(seed)
        trained_seconds = train_loss = None
        if (ckpt / "config.json").exists():
            print(f"[{short}] checkpoint present — re-scoring from {ckpt}", flush=True)
            model, tokenizer, device = load_model(model_name, num_labels=data["n_classes"], ckpt=str(ckpt))
        else:
            model, tokenizer, device = load_model(model_name, num_labels=data["n_classes"])
            print(f"[{short}] training on {device} (seed {seed})", flush=True)
            t0 = time.time()
            stats = train_loop(model, tokenizer, splits["train"], epochs=int(cfg["epochs"]),
                               batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]),
                               max_len=int(cfg["max_len"]), seed=seed, labels=data["labels"],
                               class_weights=data["class_weights"])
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
            blk = {"ids": [str(it[data["id_key"]]) for it in sub], "probs": probs.tolist()}
            if corpus == "hx":
                y = np.array([corpus_label_hx(it) for it in sub])
                blk["metrics"] = hx_metrics(y, probs.argmax(1))
            else:
                blk["f"] = [float(it["f"]) for it in sub]
                y = np.array([int(it["f"] >= 0.5) for it in sub])
                blk["metrics"] = binary_metrics(y, probs.argmax(1))
            if model_name == PRIMARY:
                _, var = predict_probs(model, tokenizer, sub, max_len=int(cfg["max_len"]),
                                       mc_dropout=int(cfg["mc_dropout_K"]),
                                       seed=int(cfg.get("mc_seed", 42)))
                blk["mc_var"] = var.tolist() if corpus == "hx" else var.sum(1).tolist()
            blocks[name] = blk
            print(f"[{short}] {name} scored in {time.time() - t0:.0f}s: {blk['metrics']}", flush=True)

        artefact = {"corpus": corpus, "seed": seed, "model_name": model_name, "short": short,
                    "primary": model_name == PRIMARY, "config": {k: cfg[k] for k in
                    ("epochs", "batch_size", "lr", "max_len", "mc_dropout_K", "mc_seed") if k in cfg},
                    "class_weights": data["class_weights"], "ckpt": str(ckpt),
                    "train_seconds": trained_seconds, "train_loss": train_loss,
                    "score_convention": "deterministic pass (mc_dropout=0); primary carries K=10 seeded "
                                        "MC-dropout variance",
                    "dev": blocks["dev"], "test": blocks["test"]}
        art_path.write_text(json.dumps(artefact))
        print(f"[{short}] wrote {art_path}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


def corpus_label_hx(it: dict) -> int:
    from vera import data as hx

    return hx.LABEL2ID[hx.majority_label(it["annotators"])]


# --------------------------------------------------------------------------- member block loading

def load_member_blocks(corpus: str, seed: int) -> dict:
    """{short: {'dev': block, 'test': block}} with block = ids/probs/f(optional)/mc_var(primary)/metrics."""
    if seed != 42:
        blocks = {}
        for model_name in MEMBERS:
            short = SHORT[model_name]
            art = msdir(corpus, seed) / f"member_{short}.json"
            if not art.exists():
                raise SystemExit(f"missing member artefact {art} — run stage members first")
            blob = json.loads(art.read_text())
            blocks[short] = {s: blob[s] for s in ("dev", "test")}
        return blocks

    # ---- seed 42: legacy confirmatory artefacts
    if corpus == "detox":
        b = json.loads((ROOT / "results" / "detox" / "detox_detector.json").read_text())
        blocks = {"xlm-roberta-base": {s: {"ids": b[s]["rev_ids"], "f": b[s]["f"], "probs": b[s]["probs"],
                                           "mc_var": b[s]["mc_var"], "metrics": b[s]["metrics"]}
                                       for s in ("dev", "test")}}
        for short in ("roberta-base", "deberta-v3-base"):
            m = json.loads((ROOT / "results" / "detox" / f"member_{short}.json").read_text())
            blocks[short] = {s: {"ids": m[s]["rev_ids"], "f": m[s]["f"], "probs": m[s]["probs"],
                                 "metrics": m[s]["metrics"]} for s in ("dev", "test")}
        return blocks
    if corpus == "mhs":
        blocks = {}
        for model_name in MEMBERS:
            short = SHORT[model_name]
            m = json.loads((ROOT / "results" / "mhs" / f"member_{short}.json").read_text())
            blk = {s: {"ids": m[s]["rev_ids"], "f": m[s]["f"], "probs": m[s]["probs"],
                       "metrics": m[s]["metrics"]} for s in ("dev", "test")}
            if "mc_var" in m["dev"]:
                for s in ("dev", "test"):
                    blk[s]["mc_var"] = m[s]["mc_var"]
            blocks[short] = blk
        return blocks
    if corpus == "hx":
        from vera import data as hx
        blocks = {}
        prim = {}
        for s in ("dev", "test"):
            fb = json.loads((ROOT / "results" / f"features_{s}.json").read_text())
            rows, its = fb["items"], hx.load_split(s)
            ids = [str(r["post_id"]) for r in rows]
            if ids != [str(it["post_id"]) for it in its]:
                raise SystemExit(f"hx features_{s}.json not aligned with raw split")
            probs = np.array([r["probs"] for r in rows], dtype=float)
            y = np.array([corpus_label_hx(it) for it in its])
            prim[s] = {"ids": ids, "probs": probs.tolist(),
                       "mc_var": [float(r["mc_var_total"]) for r in rows],
                       "metrics": hx_metrics(y, probs.argmax(1))}
        blocks["xlm-roberta-base"] = prim
        # clean seed-42 ensemble member (hx_seed_paper: train_loop recipe, 3 epochs, batch 16, lr 2e-5,
        # seed 42) — replaces the legacy results/ensemble/roberta-base_s42 used by the first run
        art = ROOT / "results" / "hx_seed_paper" / "seed42" / "member_roberta-base.json"
        if not art.exists():
            raise SystemExit("hx seed 42 needs the clean roberta @42 (hx_seed_paper seed42 members)")
        rb = json.loads(art.read_text())
        blk = {}
        for s in ("dev", "test"):
            its = hx.load_split(s)
            if [str(x) for x in rb[s]["ids"]] != [str(it["post_id"]) for it in its]:
                raise SystemExit(f"hx clean roberta {s}: ids not aligned")
            probs = np.array(rb[s]["probs"], dtype=float)
            y = np.array([corpus_label_hx(it) for it in its])
            blk[s] = {"ids": [str(x) for x in rb[s]["ids"]], "probs": probs.tolist(),
                      "metrics": hx_metrics(y, probs.argmax(1))}
        blocks["roberta-base"] = blk
        art = msdir("hx", 42) / "member_deberta-v3-base.json"
        if not art.exists():
            raise SystemExit("hx seed 42 needs the third member (deberta-v3-base at seed 42) so that the "
                             "member set is identical across seeds: run "
                             "`--corpus hx --seed 42 --stage members` first")
        b = json.loads(art.read_text())
        blocks["deberta-v3-base"] = {s: b[s] for s in ("dev", "test")}
        return blocks
    raise ValueError(corpus)


# --------------------------------------------------------------------------- features

def cmd_features(args, corpus: str, seed: int) -> int:
    from vera import data as hx

    outdir = msdir(corpus, seed)
    outdir.mkdir(parents=True, exist_ok=True)
    blocks = load_member_blocks(corpus, seed)
    names = [PRIMARY, "roberta-base", "deberta-v3-base"]
    U_NAMES = U_HX if corpus == "hx" else U_BIN
    D_NAMES = D_HX if corpus == "hx" else D_BIN
    k_classes = 3 if corpus == "hx" else 2

    for split in ("dev", "test"):
        ids = [str(x) for x in blocks[names[0]][split]["ids"]]
        for nm in names[1:]:
            if [str(x) for x in blocks[nm][split]["ids"]] != ids:
                raise SystemExit(f"{corpus} seed{seed} {nm} {split}: item order mismatch")
        probs_all = {nm: np.array(blocks[nm][split]["probs"], dtype=float) for nm in names}
        pp = probs_all[PRIMARY]
        n = len(ids)
        mc = np.array(blocks[PRIMARY][split]["mc_var"], dtype=float)
        mc_total = mc.sum(1) if mc.ndim == 2 else mc

        # D block — same formulas as features_cc.py / features_c.py (k-class vote entropy)
        pair_js = []
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                pair_js.append(js_divergence(probs_all[names[a]], probs_all[names[b]]))
        pair_js = np.array(pair_js)
        votes = np.stack([probs_all[k].argmax(1) for k in names], axis=1)
        vote_counts = np.stack([(votes == c).sum(1) for c in range(k_classes)], axis=1).astype(float)
        vote_p = vote_counts / vote_counts.sum(1, keepdims=True)
        vote_ent = -(np.clip(vote_p, EPS, None) * np.log(np.clip(vote_p, EPS, None))).sum(1) / np.log(k_classes)
        pred = pp.argmax(1)
        std_col = "ens_prob_hs_std" if corpus == "hx" else "ens_prob_toxic_std"
        disc = {"ens_js_mean": pair_js.mean(0), "ens_js_max": pair_js.max(0),
                "ens_vote_entropy": vote_ent, "ens_agree_primary": (votes == pred[:, None]).mean(1),
                std_col: np.stack([probs_all[k][:, 2 if corpus == "hx" else 1] for k in names],
                                  axis=1).std(1),
                "ens_mean_pmax": np.stack([probs_all[k].max(1) for k in names], axis=1).mean(1)}

        ent = -(np.clip(pp, EPS, 1.0) * np.log(np.clip(pp, EPS, 1.0))).sum(1) / np.log(k_classes)
        srt = np.sort(pp, axis=1)
        unc = {"entropy": ent, "margin": srt[:, -1] - srt[:, -2], "p_max": pp.max(1),
               "mc_var_total": mc_total}
        if corpus == "hx":
            unc.update({"prob_normal": pp[:, 0], "prob_offensive": pp[:, 1], "prob_hatespeech": pp[:, 2]})
        else:
            unc.update({"prob_normal": pp[:, 0], "prob_toxic": pp[:, 1]})

        if corpus == "hx":
            its = hx.load_split(split)
            if [str(it["post_id"]) for it in its] != ids:
                raise SystemExit(f"hx {split}: member ids not aligned with raw split")
            p_ann = np.array([hx.annotator_distribution(it["annotators"]) for it in its], dtype=float)
            f = 1.0 - p_ann[:, 0]
        else:
            f = np.array([float(x) for x in blocks[names[0]][split]["f"]], dtype=float)
            p_ann = np.stack([1.0 - f, f], axis=1)
        ceil = {"ambiguity": 1.0 - p_ann.max(1),
                "flip_prob": 1.0 - p_ann[np.arange(n), pred],
                "p_model_correct": p_ann[np.arange(n), pred]}

        rows = []
        for i in range(n):
            row = {"rev_id" if corpus != "hx" else "post_id": ids[i],
                   "f": float(f[i]), "pred": int(pred[i]), "split": split}
            row.update({k: float(v[i]) for k, v in unc.items()})
            row.update({k: float(v[i]) for k, v in disc.items()})
            row.update({k: float(v[i]) for k, v in ceil.items()})
            if corpus == "hx":
                row["p_ann"] = [float(x) for x in p_ann[i]]
            rows.append(row)
        out = {"corpus": corpus, "seed": seed, "split": split, "n": n, "members": names,
               "feature_blocks": {"U": U_NAMES, "D": D_NAMES, "CEILING": CEIL},
               "score_convention": "deterministic pass per member; mc_var_total primary only, K=10 seeded",
               "member_metrics": {nm: blocks[nm][split]["metrics"] for nm in names},
               "items": rows}
        path = outdir / f"features_{split}.json"
        path.write_text(json.dumps(out))
        print(f"[{corpus} seed{seed} {split}] wrote {path} (n={n})", flush=True)
    return 0


# --------------------------------------------------------------------------- estimate

def cmd_estimate(args, corpus: str, seed: int) -> int:
    from sklearn.ensemble import HistGradientBoostingRegressor

    from vera import metrics as mt
    from vera import review as rv
    from vera.review_cc import cost_matrix_cc, review_value_cc

    outdir = msdir(corpus, seed)
    dev = json.loads((outdir / "features_dev.json").read_text())
    test = json.loads((outdir / "features_test.json").read_text())
    dev_rows, test_rows = dev["items"], test["items"]
    cfg = corpus_cfg(corpus)

    def matrix(rows, names):
        return np.column_stack([np.array([r[n] for r in rows], dtype=float) for n in names])

    U_NAMES = U_HX if corpus == "hx" else U_BIN
    D_NAMES = D_HX if corpus == "hx" else D_BIN
    UD = U_NAMES + D_NAMES
    Xd = {"UD": matrix(dev_rows, UD)}
    Xt = {"UD": matrix(test_rows, UD)}

    # ---- targets: dL of the primary's decision under the pluralistic reviewer
    if corpus == "hx":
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
    else:
        cost = cost_matrix_cc(cfg)

        def target(rows):
            probs = np.column_stack([[r["prob_normal"] for r in rows], [r["prob_toxic"] for r in rows]])
            tf = np.array([r["f"] for r in rows], dtype=float)
            return review_value_cc(probs, tf, items=[{"tox_frac": float(x)} for x in tf], cost=cost,
                                   draws=0)["dL"]

        y_dev, y_test = target(dev_rows), target(test_rows)
        f_dev = np.array([r["f"] for r in dev_rows], dtype=float)
        f_test = np.array([r["f"] for r in test_rows], dtype=float)

    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=seed)
    reg.fit(Xd["UD"], y_dev)
    v = reg.predict(Xt["UD"])
    ceil = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=seed)
    ceil.fit(np.column_stack([Xd["UD"], f_dev]), y_dev)
    vc = ceil.predict(np.column_stack([Xt["UD"], f_test]))
    ent = np.array([r["entropy"] for r in test_rows], dtype=float)
    sig = {"entropy": ent, "V_reg": v, "ceiling_udf": vc}

    member_metrics = {}
    for nm in (PRIMARY, "roberta-base", "deberta-v3-base"):
        m = test["member_metrics"][nm]
        if corpus == "hx":
            member_metrics[nm] = {k: float(m[k]) for k in ("f1_macro", "accuracy", "f1_hatespeech",
                                                           "f1_normal", "f1_offensive")}
        else:
            member_metrics[nm] = {k: float(m[k]) for k in ("f1_toxic", "fpr")}

    block = {"mean_dL": float(y_test.mean()), "share_neg": float((y_test < 0).mean()),
             "member_metrics": member_metrics, "budgets": {}}
    for b in BUDGETS:
        res = mt.bootstrap_gain(y_test, sig, budget_frac=float(b), iters=args.bootstrap_iters, seed=seed)
        oracle = float(np.sort(y_test)[::-1][: mt.budget_items(len(y_test), float(b))].mean())
        eg = res["entropy"]["gain"]
        for k in ("V_reg", "ceiling_udf"):
            res[k]["headroom_closed_vs_entropy"] = (
                float((res[k]["gain"] - eg) / (oracle - eg)) if abs(oracle - eg) > 1e-9 else float("nan"))
        res["oracle"] = {"gain": oracle}
        block["budgets"][b] = res
        print(f"[{corpus} seed{seed} b={b}] V_reg {res['V_reg']['gain']:+.3f} Δ {res['V_reg']['diff_vs_ref']:+.3f} "
              f"[{res['V_reg']['diff_ci_low']:+.3f}, {res['V_reg']['diff_ci_high']:+.3f}] "
              f"mde {res['V_reg']['mde']:.3f} head {res['V_reg']['headroom_closed_vs_entropy']:+.3f} | "
              f"entropy {eg:+.3f} ceil {res['ceiling_udf']['gain']:+.3f} oracle {oracle:+.3f}", flush=True)

    # ---- merge into numbers/<corpus>_MULTISEED.json without clobbering other seeds
    path = numbers_path(corpus)
    if path.exists():
        report = json.loads(path.read_text())
    else:
        report = {}
    report.setdefault("stage", f"review2-D3-multiseed-{corpus}")
    report.setdefault("corpus", corpus)
    report.setdefault("budgets", list(BUDGETS))
    report.setdefault("per_seed", {})
    report.setdefault("notes", NOTES[corpus])
    report["seeds"] = sorted({int(s) for s in report["per_seed"]} | {seed})
    report["per_seed"][str(seed)] = block
    deltas = [report["per_seed"][str(s)]["budgets"]["0.1"]["V_reg"]["diff_vs_ref"]
              for s in report["seeds"] if str(s) in report["per_seed"]]
    report["summary"] = {"delta_at_10pct": [float(d) for d in deltas],
                         "mean": float(np.mean(deltas)),
                         "sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else float("nan"),
                         "min": float(np.min(deltas)), "max": float(np.max(deltas))}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(path)
    print(f"[{corpus} seed{seed}] wrote {path} (seeds {report['seeds']}, Δ@10 {deltas})", flush=True)
    return 0


NOTES = {
    "detox": {
        "generated_by": "scripts/multiseed_corpus.py",
        "recipe": "detox_confirm.py members: 3 epochs, batch 16, lr 2e-5, max_len 128, seed S, majority "
                  "label f>=0.5, inverse-frequency class weights; primary xlm-roberta-base with K=10 "
                  "MC-dropout variance (mc_seed fixed at 42). Seed 42 = legacy confirmatory artefacts.",
        "target": "vera.review_cc.review_value_cc dL, cost 10:2 (configs/step1_cc.json)",
        "V_reg": "HistGradientBoostingRegressor(max_iter=400, lr=0.05, leaves=31, l2=1.0, random_state=S) on U+D",
        "ceiling_udf": "same regressor on U+D+f (f = annotation toxicity fraction)",
    },
    "mhs": {
        "generated_by": "scripts/multiseed_corpus.py",
        "recipe": "mhs_confirm.py members: 3 epochs, batch 16, lr 2e-5, max_len 128, seed S, label f>=0.5, "
                  "inverse-frequency class weights; primary xlm-roberta-base with K=10 MC-dropout variance "
                  "(mc_seed fixed at 42). Seed 42 = legacy confirmatory artefacts.",
        "target": "vera.review_cc.review_value_cc dL, cost 10:2 (configs/step1_cc.json)",
        "V_reg": "HistGradientBoostingRegressor(max_iter=400, lr=0.05, leaves=31, l2=1.0, random_state=S) on U+D",
        "ceiling_udf": "same regressor on U+D+f (f = annotation hate-speech fraction)",
    },
    "hx": {
        "generated_by": "scripts/multiseed_corpus.py",
        "recipe": "HateXplain 3-class; train_detector/train_ensemble recipe: 3 epochs, batch 16, lr 2e-5, "
                  "max_len 128, seed S, majority label, no class weights; primary xlm-roberta-base with "
                  "K=10 MC-dropout variance (mc_seed fixed at 42). Seed 42 = legacy ckpt_seed42 "
                  "(features_dev/test.json) + legacy ensemble/roberta-base_s42 + deberta-v3-base trained "
                  "at seed 42 (results/multiseed/hx/seed42). All three seeds use the same 3-member set "
                  "{xlm-roberta-base, roberta-base, deberta-v3-base} (unlike the legacy Step 0C ensemble, "
                  "which mixed bert-base-uncased s42 and xlm-roberta-base s43).",
        "target": "vera.review.review_value dL, 3-class cost matrix of configs/killtest.json",
        "V_reg": "HistGradientBoostingRegressor(max_iter=400, lr=0.05, leaves=31, l2=1.0, random_state=S) on U+D",
        "ceiling_udf": "same regressor on U+D+f, f = 1 - p_ann(normal) (d3_baselines.load_hx definition)",
        "member_metrics_schema": "3-class corpus has no binary f1_toxic/fpr: member_metrics carries "
                                 "f1_macro, accuracy, f1_hatespeech, f1_normal, f1_offensive",
    },
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, choices=["detox", "mhs", "hx"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--stage", required=True, choices=["members", "features", "estimate"])
    ap.add_argument("--only", default="", help="members stage: train/re-score only this member short name")
    ap.add_argument("--bootstrap-iters", type=int, default=4000)
    args = ap.parse_args()
    if args.stage == "members":
        return cmd_members(args, args.corpus, args.seed)
    if args.stage == "features":
        return cmd_features(args, args.corpus, args.seed)
    return cmd_estimate(args, args.corpus, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
