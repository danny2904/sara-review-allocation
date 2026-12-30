"""Deferral signals for VERA Step 0.

Deployable signals:
  * entropy / margin          — softmax shape of the detector
  * MC-dropout variance       — computed in `model.predict_probs`
  * evidence instability      — VERA's candidate signal: drift of the top-k attributed evidence
                                tokens under surface-form perturbations of the input

Non-deployable reference signals (need human labels): annotator disagreement, oracle review value.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

PERTURB_KINDS = ("token_dropout", "span_deletion", "typo")


# --------------------------------------------------------------------------------------
# perturbations
# --------------------------------------------------------------------------------------
def perturb_tokens(tokens: Sequence[str], kind: str, rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
    """Perturb a word list. Returns (perturbed words, keep_mask over ORIGINAL indices)."""
    toks = list(tokens)
    n = len(toks)
    keep = np.ones(n, dtype=bool)
    if n == 0:
        return toks, keep

    if kind == "token_dropout":
        drop = rng.random(n) < 0.10
        if n - drop.sum() < 3:  # never destroy the text completely
            drop[:] = False
            drop[rng.integers(0, n)] = n > 4
        keep &= ~drop
        out = [t for t, k in zip(toks, keep) if k]

    elif kind == "span_deletion":
        length = max(1, int(round(0.15 * n)))
        if n - length < 3:
            length = max(0, n - 3)
        if length == 0:
            return toks, keep
        start = int(rng.integers(0, n - length + 1))
        keep[start : start + length] = False
        out = [t for t, k in zip(toks, keep) if k]

    elif kind == "typo":
        out = []
        for t in toks:
            if len(t) > 2 and rng.random() < 0.25:
                mode = int(rng.integers(0, 3))
                pos = int(rng.integers(0, len(t)))
                if mode == 0:  # duplicate a character
                    t = t[:pos] + t[pos] + t[pos:]
                elif mode == 1:  # swap with the neighbour
                    j = min(len(t) - 1, pos + 1)
                    t = t[:pos] + t[j] + t[pos] + t[j + 1 :]
                else:  # case flip
                    t = t[:pos] + t[pos].swapcase() + t[pos + 1 :]
            out.append(t)
    else:
        raise ValueError(f"unknown perturbation kind: {kind}")

    return out, keep


# --------------------------------------------------------------------------------------
# attribution
# --------------------------------------------------------------------------------------
def attribution_scores(model, tokenizer, tokens: Sequence[str], max_len: int = 128):
    """Gradient x input attribution aggregated to WORD level, for the predicted class."""
    device = next(model.parameters()).device
    enc = tokenizer(
        list(tokens),
        is_split_into_words=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    word_ids = enc.word_ids(0)
    emb_layer = model.get_input_embeddings()
    emb = emb_layer(input_ids).detach().requires_grad_(True)
    model.eval()
    logits = model(inputs_embeds=emb, attention_mask=attn).logits
    pred = int(logits.argmax(dim=-1).item())
    logits[0, pred].backward()
    grads = (emb.grad * emb).sum(dim=-1).abs()[0].detach().cpu().numpy()
    scores = np.zeros(len(tokens), dtype=float)
    for pos, wid in enumerate(word_ids):
        if wid is None or wid >= len(tokens):
            continue
        scores[wid] += float(grads[pos])
    return scores, pred


def topk_set(scores: np.ndarray, k: int) -> set[int]:
    if k <= 0 or len(scores) == 0:
        return set()
    k = min(k, len(scores))
    return set(np.argsort(-np.asarray(scores))[:k].tolist())


def evidence_instability(
    model,
    tokenizer,
    items: Sequence[dict[str, Any]],
    n_draws_per_kind: int = 3,
    kinds: Sequence[str] = PERTURB_KINDS,
    topk_frac: float = 0.15,
    max_len: int = 128,
    seed: int = 42,
    log_every: int = 100,
    limit: int | None = None,
):
    """Mean pairwise Jaccard distance of top-k attributed evidence sets across perturbations.

    Comparisons are restricted to words present in BOTH variants, so a deletion does not by itself
    inflate the score. Returns (instability, rationale_iou) arrays.
    """
    rng = np.random.default_rng(seed)
    n_items = len(items) if limit is None else min(limit, len(items))
    instability = np.zeros(n_items)
    rationale_iou = np.zeros(n_items)

    for i in range(n_items):
        toks = items[i]["tokens"]
        n = len(toks)
        k = max(3, int(round(topk_frac * n)))
        sets, present = [], []
        for kind in kinds:
            for _ in range(n_draws_per_kind):
                pert, keep = perturb_tokens(toks, kind, rng)
                scores, _ = attribution_scores(model, tokenizer, pert, max_len=max_len)
                orig_idx = np.flatnonzero(keep)
                agg: dict[int, float] = {}
                for j, s in enumerate(scores):
                    if j < len(orig_idx):
                        agg[int(orig_idx[j])] = float(s)
                sets.append(topk_set_from_dict(agg, k))
                present.append(set(agg.keys()))
        dists = []
        for a in range(len(sets)):
            for b in range(a + 1, len(sets)):
                common = present[a] & present[b]
                sa, sb = sets[a] & common, sets[b] & common
                union = sa | sb
                dists.append(1.0 - (len(sa & sb) / len(union)) if union else 0.0)
        instability[i] = float(np.mean(dists)) if dists else 0.0

        # diagnostic: does the clean attribution overlap the annotators' consensus evidence?
        base_scores, _ = attribution_scores(model, tokenizer, toks, max_len=max_len)
        rat = items[i].get("rationales") or []
        if rat and n:
            consensus = np.zeros(n)
            for vec in rat:
                consensus[: min(n, len(vec))] += np.asarray(vec[:n])
            consensus_top = topk_set(consensus, k)
            base_top = topk_set(base_scores, k)
            union = consensus_top | base_top
            rationale_iou[i] = len(consensus_top & base_top) / len(union) if union else 0.0

        if log_every and (i + 1) % log_every == 0:
            print(f"  [instability] {i + 1}/{n_items} mean={instability[: i + 1].mean():.4f}", flush=True)

    return instability, rationale_iou


def topk_set_from_dict(score_by_idx: dict[int, float], k: int) -> set[int]:
    if not score_by_idx or k <= 0:
        return set()
    ordered = sorted(score_by_idx.items(), key=lambda kv: -kv[1])
    return {idx for idx, _ in ordered[:k]}
