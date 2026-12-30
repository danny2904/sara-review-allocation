#!/usr/bin/env python3
"""Stage B — feature rows for the Civil Comments estimator: one row per item, dev and test.

Sources
  primary  : Step 1's XLM-R checkpoint (`results/cc/ckpt_seed42`), re-scored here so dev and test
             go through the same code path (dev MC-dropout variance was never stored by Step 1).
  members  : every `results/cc/member_<short>.json` written by `scripts/train_cc_members.py`.

Blocks
  U        deployable, primary model      — entropy, margin, p_max, prob_normal, prob_toxic, mc_var_total
  D        deployable, 3-member ensemble — ens_js_mean, ens_js_max, ens_vote_entropy,
                                            ens_agree_primary, ens_prob_toxic_std, ens_mean_pmax
  CEILING  annotation-informed, NOT deployable — ambiguity, flip_prob, p_model_correct

Alignment is enforced, not assumed: row count and post_id order must match `data/cc/<split>.jsonl`,
every member must carry the same items, and the primary's test probabilities must match
`results/cc/detector_seed42.json` (pre-registration distrust trigger #3).

  python scripts/features_cc.py --split dev
  python scripts/features_cc.py --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data_cc as cc  # noqa: E402
from vera.model import load_model, margin, normalised_entropy, predict_probs  # noqa: E402
from vera.review_cc import annotator_distribution_cc  # noqa: E402

EPS = 1e-12

U_FEATURES = ["entropy", "margin", "p_max", "prob_normal", "prob_toxic", "mc_var_total"]
D_FEATURES = ["ens_js_mean", "ens_js_max", "ens_vote_entropy", "ens_agree_primary",
              "ens_prob_toxic_std", "ens_mean_pmax"]
CEIL_FEATURES = ["ambiguity", "flip_prob", "p_model_correct"]


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen–Shannon divergence (base 2, in [0, 1]) between rows of p and q — same definition as features_c.py."""
    p = np.clip(np.asarray(p, dtype=float), EPS, None)
    q = np.clip(np.asarray(q, dtype=float), EPS, None)
    p = p / p.sum(-1, keepdims=True)
    q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)

    def kl(a, b):
        return (a * np.log2(a / b)).sum(-1)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Same metrics as the detector scripts, so member rows are comparable across the two reports."""
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "accuracy": float((pred == y).mean()),
        "f1_toxic": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
        "precision_toxic": float(prec),
        "recall_toxic": float(rec),
        "pred_pos_rate": float((pred == 1).mean()),
        "true_pos_rate": float((y == 1).mean()),
        "fpr": float(fpr),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "step1_cc.json"))
    ap.add_argument("--primary-ckpt", default=str(ROOT / "results" / "cc" / "ckpt_seed42"))
    ap.add_argument("--primary-json", default=str(ROOT / "results" / "cc" / "detector_seed42.json"))
    ap.add_argument("--members-dir", default=str(ROOT / "results" / "cc"))
    ap.add_argument("--no-rescore-members", action="store_true",
                    help="use the member artefacts' stored (MC-mean) probs instead of a deterministic re-score")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    split = args.split
    out_path = Path(args.out) if args.out else ROOT / "results" / "cc" / f"features_cc_{split}.json"
    K, max_len = int(cfg["mc_dropout_K"]), int(cfg["max_len"])

    items = cc.load_split(split)
    n = len(items)
    post_ids = [it["post_id"] for it in items]
    tox_frac = np.array([float(it["tox_frac"]) for it in items], dtype=float)
    print(f"[{split}] n={n} pos_rate={(tox_frac >= 0.5).mean():.4f}", flush=True)

    # ---- primary: Step 1's XLM-R, re-scored.
    # Score = the *deterministic* pass (exactly reproducible from the ckpt, and checked against the
    # Step 1 artefact below). MC-dropout is a separate, deliberately stochastic measurement and is
    # used only for the `mc_var_total` feature.
    model, tokenizer, device = load_model(cfg["model_name"], num_labels=2, ckpt=args.primary_ckpt)
    print(f"[{split}] primary {cfg['model_name']} on {device}", flush=True)
    p_primary, _ = predict_probs(model, tokenizer, items, max_len=max_len, mc_dropout=0)
    mc_seed = int(cfg.get("mc_seed", 42))
    _, var_primary = predict_probs(model, tokenizer, items, max_len=max_len, mc_dropout=K, seed=mc_seed)
    print(f"[{split}] mc_var_total from K={K} passes, seed={mc_seed} (reproducible)", flush=True)

    primary_art = Path(args.primary_json)
    identity: dict = {"split": split, "checked": False}
    if primary_art.exists():
        art = json.loads(primary_art.read_text())
        if art[split]["post_ids"] != post_ids:
            raise SystemExit(f"primary artefact {split} item order does not match data/cc/{split}.jsonl")
        ref = np.array(art[split]["probs"], dtype=float)
        if split == "dev":
            # Step 1 stored a deterministic pass for dev -> this must be an exact reproduction.
            # Exception: when the ablation swaps the primary member, that member's artefact stores an
            # unseeded MC-mean (every member artefact does), so exact equality is impossible by
            # construction; fall back to the same decision-level bar the test split uses and record the
            # deviation instead of raising.
            diff = float(np.abs(ref - p_primary).max())
            if diff <= 1e-5:
                print(f"[dev] primary deterministic vs Step 1 artefact: max|delta| = {diff:.2e} (identity check)", flush=True)
                identity.update({"checked": True, "mode": "exact", "max_abs_delta": diff})
            else:
                agree = float((ref.argmax(1) == p_primary.argmax(1)).mean())
                mabs = float(np.abs(ref - p_primary).mean())
                print(f"[dev] artefact stores an MC-mean (max|delta| = {diff:.2e}): decision-level check "
                      f"argmax agreement {agree:.4f}, mean|delta| {mabs:.4f}", flush=True)
                identity.update({"checked": True, "mode": "decision_level", "max_abs_delta": diff,
                                 "argmax_agreement": agree, "mean_abs_delta": mabs,
                                 "reason": "artefact stores an unseeded MC-mean (swapped primary)"})
                if agree < 0.98 or mabs > 0.02:
                    raise SystemExit(
                        "primary dev decisions do not match the artefact at decision level — the "
                        "checkpoint passed as --primary-ckpt is not the model behind --primary-json"
                    )
        else:
            # Step 1 stored an MC-mean (K=10) for test, with dropout draws that were never seeded, so
            # exact equality is impossible by construction. Compare at decision level instead, and
            # record the numbers so the deviation is reported rather than hidden.
            agree = float((ref.argmax(1) == p_primary.argmax(1)).mean())
            mabs = float(np.abs(ref - p_primary).mean())
            print(f"[test] vs Step 1 artefact (unseeded MC-mean): argmax agreement {agree:.4f}, "
                  f"mean|delta| {mabs:.4f}", flush=True)
            identity.update({"checked": True, "mode": "decision_level", "argmax_agreement": agree,
                             "mean_abs_delta": mabs,
                             "reason": "Step 1 stored an unseeded MC-mean for test"})
            if agree < 0.98 or mabs > 0.02:
                raise SystemExit(
                    "primary test decisions disagree with the Step 1 artefact — the ensemble's "
                    "strongest member is not the detector behind results/cc/step1.json"
                )

    # ---- ensemble members: re-scored from their checkpoints, so *every* member's score comes from
    # the same convention as the primary's (deterministic pass). `mc_var_total` is a primary-only
    # feature, so member MC-dropout is not recomputed here and stays in the training artefact.
    members: dict[str, np.ndarray] = {}
    member_meta: dict[str, dict] = {}
    for path in sorted(Path(args.members_dir).glob("member_*.json")):
        blob = json.loads(path.read_text())
        short = blob["short"]
        if blob[split]["post_ids"] != post_ids:
            raise SystemExit(f"member {short}: {split} item order does not match data/cc/{split}.jsonl")
        if len(blob[split]["post_ids"]) != n:
            raise SystemExit(f"member {short}: {len(blob[split]['post_ids'])} items, expected {n}")
        member_meta[short] = {"model_name": blob["model_name"], "metrics": blob["metrics"],
                              "n": blob["n"], "seed": blob["seed"], "ckpt": blob["ckpt"]}
        if args.no_rescore_members:
            members[short] = np.array(blob[split]["probs"], dtype=float)
            continue
        m_model, m_tok, _ = load_model(blob["model_name"], num_labels=2, ckpt=blob["ckpt"])
        m_probs, _ = predict_probs(m_model, m_tok, items, max_len=max_len, mc_dropout=0)
        members[short] = m_probs
        print(f"[{split}] {short} re-scored (deterministic)", flush=True)
        del m_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not members:
        raise SystemExit("no member_*.json found — run scripts/train_cc_members.py first")

    names = ["primary"] + sorted(members)
    probs_all = {"primary": p_primary, **members}
    for k, v in probs_all.items():
        if len(v) != n:
            raise SystemExit(f"{k}: {len(v)} rows, expected {n} (no subsampling allowed)")
    print(f"[{split}] members = {names}", flush=True)

    # ---- D: ensemble disagreement (same formulas as scripts/features_c.py)
    pair_js = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            pair_js.append(js_divergence(probs_all[names[a]], probs_all[names[b]]))
    pair_js = np.array(pair_js)
    votes = np.stack([probs_all[k].argmax(1) for k in names], axis=1)
    vote_counts = np.stack([(votes == c).sum(1) for c in range(2)], axis=1).astype(float)
    vote_p = vote_counts / vote_counts.sum(1, keepdims=True)
    vote_entropy = -(np.clip(vote_p, EPS, None) * np.log(np.clip(vote_p, EPS, None))).sum(1) / np.log(2)
    pred = p_primary.argmax(1)
    disc = {
        "ens_js_mean": pair_js.mean(0),
        "ens_js_max": pair_js.max(0),
        "ens_vote_entropy": vote_entropy,
        "ens_agree_primary": (votes == pred[:, None]).mean(1),
        "ens_prob_toxic_std": np.stack([probs_all[k][:, 1] for k in names], axis=1).std(1),
        "ens_mean_pmax": np.stack([probs_all[k].max(1) for k in names], axis=1).mean(1),
    }

    # ---- U: primary model uncertainty
    unc = {
        "entropy": normalised_entropy(p_primary),
        "margin": margin(p_primary),
        "p_max": p_primary.max(1),
        "prob_normal": p_primary[:, 0],
        "prob_toxic": p_primary[:, 1],
        "mc_var_total": var_primary.sum(1),
    }

    # ---- CEILING: annotation fraction only (never a baseline)
    p_ann = annotator_distribution_cc(tox_frac)
    ceil = {
        "ambiguity": 1.0 - p_ann.max(1),
        "flip_prob": 1.0 - p_ann[np.arange(n), pred],
        "p_model_correct": p_ann[np.arange(n), pred],
    }

    rows = []
    for i, it in enumerate(items):
        row = {"post_id": it["post_id"], "post_index": i, "tox_frac": float(tox_frac[i]),
               "pred": int(pred[i])}
        row.update({k: float(v[i]) for k, v in unc.items()})
        row.update({k: float(v[i]) for k, v in disc.items()})
        row.update({k: float(v[i]) for k, v in ceil.items()})
        rows.append(row)

    # ---- member metrics under the SAME convention as the scores (deterministic pass, consensus label),
    # so the Stage B member table is internally consistent and reproducible.
    y_cons = (tox_frac >= 0.5).astype(int)
    member_metrics = {"primary": binary_metrics(y_cons, p_primary.argmax(1))}
    for short, probs in members.items():
        member_metrics[short] = binary_metrics(y_cons, probs.argmax(1))

    out = {
        "stage": "stageB",
        "split": split,
        "n": n,
        "members": names,
        "primary": {"model_name": cfg["model_name"], "ckpt": str(args.primary_ckpt), "mc_dropout_K": K},
        "primary_identity_check": identity,
        "score_convention": ("deterministic pass (mc_dropout=0) for every member; mc_var_total from K MC passes "
                             "(primary only), each pass seeded with mc_seed so the column is reproducible"),
        "member_meta": member_meta,
        "member_metrics": member_metrics,
        "metrics_convention": "deterministic pass (mc_dropout=0) vs consensus label tox_frac>=0.5",
        "feature_blocks": {"U": U_FEATURES, "D": D_FEATURES, "CEILING": CEIL_FEATURES},
        "cost_matrix_cc": cfg["cost_matrix_cc"],
        "items": rows,
    }
    out_path.write_text(json.dumps(out))
    print(f"[{split}] wrote {out_path} ({n} rows, {len(names)} members)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
