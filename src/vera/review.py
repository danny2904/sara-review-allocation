"""Review model for VERA Step 0: what a human review is worth, per item.

The reviewer is modelled as a *sample* from the item's annotator distribution (a moderator is one
draw, not the consensus), so on genuinely ambiguous items a review frequently fails to change the
decision in the right direction. All expectations are closed-form, so the numbers are deterministic
given the annotator labels (Monte-Carlo draws are available for robustness checks).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .data import LABEL2ID, LABELS, annotator_distribution, majority_label


def cost_matrix(cfg: dict) -> np.ndarray:
    raw = cfg["cost_matrix"]
    return np.array([[raw[p][g] for g in LABELS] for p in LABELS], dtype=float)


def review_value(
    probs: np.ndarray,
    annotators_by_item: Sequence[Sequence[str]],
    cost: np.ndarray,
    draws: int = 0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Per-item expected review value.

    Returns a dict with
      pred, majority          — model and consensus labels (ids)
      p_ann                   — annotator label distribution (n, 3)
      loss_model              — E[cost] of the model's own decision under p_ann
      loss_review             — E[cost] after a pluralistic review
      loss_review_consensus   — E[cost] after a consensus review
      dL / dL_consensus       — improvement from reviewing (positive = better), in harm units
      flip_prob               — P(a single reviewer's label differs from the model's)
      flip_consensus          — 1 if the consensus label differs from the model's
    """
    n = len(annotators_by_item)
    p_ann = np.array([annotator_distribution(a) for a in annotators_by_item], dtype=float)
    pred = probs.argmax(axis=1)
    maj = np.array([LABEL2ID[majority_label(a)] for a in annotators_by_item])

    loss_model = (np.stack([cost[p] for p in pred]) * p_ann).sum(axis=1)
    # a review replaces the model's label with one draw from p_ann; evaluate under p_ann
    loss_review = np.einsum("ni,ij,nj->n", p_ann, cost, p_ann)
    loss_review_consensus = (np.stack([cost[m] for m in maj]) * p_ann).sum(axis=1)

    out = {
        "pred": pred,
        "majority": maj,
        "p_ann": p_ann,
        "loss_model": loss_model,
        "loss_review": loss_review,
        "loss_review_consensus": loss_review_consensus,
        "dL": loss_model - loss_review,
        "dL_consensus": loss_model - loss_review_consensus,
        "flip_prob": 1.0 - p_ann[np.arange(n), pred],
        "flip_consensus": (maj != pred).astype(float),
        "p_model_correct": p_ann[np.arange(n), pred],
    }

    if draws > 0:  # independent-draws robustness check for the pluralistic reviewer
        rng = np.random.default_rng(seed)
        sums = np.zeros(n)
        for _ in range(draws):
            draw = np.array([rng.choice(3, p=p) for p in p_ann])
            gold = np.array([rng.choice(3, p=p) for p in p_ann])
            sums += cost[draw, gold]
        out["loss_review_mc"] = sums / draws
        out["dL_mc"] = loss_model - out["loss_review_mc"]

    return out


def ambiguity(p_ann: np.ndarray) -> np.ndarray:
    """1 - max annotator agreement, in [0, 1] (0 = unanimous)."""
    return 1.0 - p_ann.max(axis=1)


def annotator_entropy(p_ann: np.ndarray) -> np.ndarray:
    p = np.clip(p_ann, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1) / np.log(p_ann.shape[1])


def model_failure(pred: np.ndarray, majority: np.ndarray) -> np.ndarray:
    """1 where the model disagrees with the annotator consensus."""
    return (pred != majority).astype(int)
