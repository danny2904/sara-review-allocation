#!/usr/bin/env python3
"""Step 0C — family-C features: ensemble disagreement, round-trip consistency, kNN agreement.

Reads results/features_{split}.json (primary detector), results/ensemble/*.json (extra detectors),
results/bt_{split}.json (round-trip text), and writes results/features_c_{split}.json.

  python scripts/features_c.py --split dev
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

from vera import data as hx  # noqa: E402
from vera.model import load_model, predict_probs  # noqa: E402

EPS = 1e-12


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen–Shannon divergence (base 2, in [0, 1]) between rows of p and q."""
    p = np.clip(np.asarray(p, dtype=float), EPS, None)
    q = np.clip(np.asarray(q, dtype=float), EPS, None)
    p = p / p.sum(-1, keepdims=True)
    q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)

    def kl(a, b):
        return (a * np.log2(a / b)).sum(-1)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def load_ensemble(split: str, dirname: str = "ensemble") -> dict[str, np.ndarray]:
    """Ensemble member probabilities keyed by `<model-short>_<tag>` (split suffix stripped).
    A member file may carry a `ckpt` path; it is remembered for the round-trip pass."""
    out = {}
    CKPT.clear()
    for path in sorted((ROOT / "results" / dirname).glob(f"*_{split}.json")):
        key = path.stem[: -len(split) - 1]
        blob = json.loads(path.read_text())
        out[key] = np.array(blob["probs"], dtype=float)
        if blob.get("ckpt"):
            CKPT[key] = str(blob["ckpt"])
    return out


CKPT: dict[str, str] = {}


def knn_features(primary_pred: np.ndarray, split: str, max_len: int, batch_size: int):
    """Neighbour label agreement in the frozen XLM-R representation space."""
    from transformers import AutoModel, AutoTokenizer

    import torch

    model_name = "xlm-roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder.to(device).eval()

    def embed(token_lists) -> np.ndarray:
        chunks = []
        for i in range(0, len(token_lists), batch_size):
            enc = tokenizer(
                [list(t) for t in token_lists[i : i + batch_size]],
                is_split_into_words=True, truncation=True, max_length=max_len,
                padding=True, return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                hid = encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hid * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            chunks.append(pooled.float().cpu().numpy())
        emb = np.concatenate(chunks, axis=0)
        return emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), EPS, None)

    train = hx.load_split("train")
    tr_emb = embed([it["tokens"] for it in train])
    tr_lab = np.array([hx.LABEL2ID[hx.majority_label(it["annotators"])] for it in train])
    items = hx.load_split(split)
    te_emb = embed([it["tokens"] for it in items])

    sims = te_emb @ tr_emb.T  # (n_test, n_train), cosine
    out = []
    for i in range(sims.shape[0]):
        order = np.argsort(-sims[i])
        rec = {"knn_sim_top1": float(sims[i, order[0]])}
        for k in (10, 25, 50):
            nb = order[:k]
            labels = tr_lab[nb]
            agree = float((labels == primary_pred[i]).mean())
            rec[f"knn_agree_{k}"] = agree
            # class margin: similarity mass for the predicted class minus the best other class
            w = np.clip(sims[i, nb], 0, None)
            scores = np.array([w[labels == c].sum() for c in range(len(hx.LABELS))])
            tot = scores.sum()
            rec[f"knn_margin_{k}"] = float(
                (scores[primary_pred[i]] - np.delete(scores, primary_pred[i]).max()) / (tot + EPS)
            )
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "killtest.json"))
    ap.add_argument("--ckpt", default=str(ROOT / "results" / "ckpt_seed42"))
    ap.add_argument("--out", default="")
    ap.add_argument("--ensemble-dir", default="ensemble",
                    help="results/<dir> holding the ensemble member json files (default: ensemble)")
    ap.add_argument("--knn-from", default="",
                    help="reuse the kNN columns of this features_c json instead of recomputing them")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    split = args.split
    out_path = Path(args.out) if args.out else ROOT / "results" / f"features_c_{split}.json"

    primary = json.loads((ROOT / "results" / f"features_{split}.json").read_text())
    items = hx.load_split(split)
    if [r["post_id"] for r in primary["items"]] != [it["post_id"] for it in items]:
        raise SystemExit("feature artefact is not aligned with the raw split")
    n = len(items)
    p_primary = np.array([r["probs"] for r in primary["items"]], dtype=float)
    pred_primary = p_primary.argmax(1)

    # ---- disagreement across the ensemble (+ primary) -------------------------------
    ens = load_ensemble(split, args.ensemble_dir)
    members = {"primary": p_primary}
    for name, probs in ens.items():
        if len(probs) != n:
            raise SystemExit(f"ensemble member {name} has {len(probs)} rows, expected {n}")
        members[name] = probs
    names = list(members)
    pair_js = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            pair_js.append(js_divergence(members[names[a]], members[names[b]]))
    pair_js = np.array(pair_js)  # (n_pairs, n)
    votes = np.stack([members[k].argmax(1) for k in names], axis=1)
    vote_counts = np.stack([(votes == c).sum(1) for c in range(len(hx.LABELS))], axis=1).astype(float)
    vote_p = vote_counts / vote_counts.sum(1, keepdims=True)
    vote_entropy = -(np.clip(vote_p, EPS, None) * np.log(np.clip(vote_p, EPS, None))).sum(1) / np.log(len(hx.LABELS))
    agree_primary = (votes == pred_primary[:, None]).mean(1)
    disc = {
        "ens_js_mean": pair_js.mean(0),
        "ens_js_max": pair_js.max(0),
        "ens_vote_entropy": vote_entropy,
        "ens_agree_primary": agree_primary,
        "ens_prob_hs_std": np.stack([members[k][:, 2] for k in names], axis=1).std(1),
        "ens_mean_pmax": np.stack([members[k].max(1) for k in names], axis=1).mean(1),
    }
    print(f"[c] disagreement features from {len(names)} members", flush=True)

    # ---- round-trip consistency -----------------------------------------------------
    bt = json.loads((ROOT / "results" / f"bt_{split}.json").read_text())
    if len(bt["items"]) != n or [r["post_id"] for r in bt["items"]] != [it["post_id"] for it in items]:
        raise SystemExit("round-trip artefact is not aligned with the raw split")
    rt_tokens = [r["tokens"] for r in bt["items"]]
    rt_models = {}
    t0 = time.time()
    for label in names:
        if label == "primary":
            ckpt = args.ckpt
            model_name = cfg.get("model_name", "xlm-roberta-base")
        else:
            ckpt = CKPT.get(label) or str(ROOT / "results" / "ensemble" / f"ckpt_{label}")
            model_name = label.rsplit("_", 1)[0]
        model, tokenizer, device = load_model(model_name, ckpt=ckpt)
        probs_rt, _ = predict_probs(
            model, tokenizer, [{"tokens": t} for t in rt_tokens],
            batch_size=cfg["batch_size"], max_len=cfg["max_len"], mc_dropout=0,
        )
        rt_models[label] = probs_rt
        print(f"[c] round-trip pass for {label} done ({time.time() - t0:.0f}s)", flush=True)
        del model
        if device == "cuda":
            import torch

            torch.cuda.empty_cache()
    js_rt = np.array([js_divergence(members[k], rt_models[k]) for k in names])
    match_rt = np.array(
        [np.array([(members[k].argmax(1) == rt_models[k].argmax(1)) for k in names]).mean(0)]
    )[0]
    ent = lambda p: -(np.clip(p, EPS, None) * np.log(np.clip(p, EPS, None))).sum(-1)
    rt = {
        "rt_js_mean": js_rt.mean(0),
        "rt_js_max": js_rt.max(0),
        "rt_pred_match": match_rt,
        "rt_entropy_delta": ent(rt_models["primary"]) - ent(p_primary),
        "rt_pmax_delta": rt_models["primary"].max(1) - p_primary.max(1),
        "rt_len_ratio": np.array([len(t) / max(1, r["n_tokens_orig"]) for t, r in zip(rt_tokens, bt["items"])]),
    }

    # ---- kNN -------------------------------------------------------------------------
    t0 = time.time()
    if args.knn_from:
        old = json.loads(Path(args.knn_from).read_text())["items"]
        if [r["post_id"] for r in old] != [it["post_id"] for it in items]:
            raise SystemExit("--knn-from is not aligned with this split")
        kn = [{k: v for k, v in r.items() if k.startswith("knn_")} for r in old]
        print("[c] knn columns reused from " + args.knn_from, flush=True)
    else:
        kn = knn_features(pred_primary, split, cfg["max_len"], cfg["batch_size"])
        print(f"[c] knn features done ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for i, it in enumerate(items):
        row = {"post_id": it["post_id"]}
        row.update({k: float(v[i]) for k, v in disc.items()})
        row.update({k: float(v[i]) for k, v in rt.items()})
        row.update({k: float(v) for k, v in kn[i].items()})
        rows.append(row)

    out = {
        "split": split,
        "n": n,
        "members": names,
        "roundtrip_models": {"en2vi": bt["models"]["en2vi"], "vi2en": bt["models"]["vi2en"]},
        "feature_blocks": {
            "D": sorted(disc),
            "R": sorted(rt),
            "K": sorted(kn[0]),
        },
        "items": rows,
    }
    out_path.write_text(json.dumps(out))
    print(f"[c] wrote {out_path} ({n} items)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
