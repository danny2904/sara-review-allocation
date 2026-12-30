"""Two-class review-value model for the Step 1 replication (Civil Comments).

Same formalism as `review.py`, specialised to binary normal/toxic labels where the item's annotation
distribution is `[1 - tox_frac, tox_frac]`:

  loss_model  = E_y~p_ann[ cost(pred, y) ]                  (model's own decision)
  loss_review = E_{a~p_ann} E_{y~p_ann}[ cost(a, y) ]       (a pluralistic review: one annotator draw,
                                                             whose label becomes the decision)
  dL          = loss_model - loss_review                    (>0 = the review was worth the slot)

`dL < 0` happens exactly when the model was already on the safe side and the reviewed annotator
draws a label that is more costly to act on — the slot-burner phenomenon.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .data_cc import LABELS, consensus_label


def cost_matrix_cc(cfg: dict) -> np.ndarray:
    raw = cfg["cost_matrix_cc"]
    return np.array([[raw[p][g] for g in LABELS] for p in LABELS], dtype=float)


def annotator_distribution_cc(tox_frac: Sequence[float] | np.ndarray) -> np.ndarray:
    f = np.clip(np.asarray(tox_frac, dtype=float), 0.0, 1.0)
    return np.stack([1.0 - f, f], axis=1)


def review_value_cc(
    probs: np.ndarray,
    tox_frac: Sequence[float] | np.ndarray,
    items: list[dict] | None = None,
    cost: np.ndarray | None = None,
    draws: int = 0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Per-item expected review value under a pluralistic binary reviewer."""
    if cost is None:
        raise ValueError("cost matrix required")
    p_ann = annotator_distribution_cc(tox_frac)
    n = len(p_ann)
    pred = probs.argmax(axis=1)

    loss_model = (np.stack([cost[p] for p in pred]) * p_ann).sum(axis=1)
    loss_review = np.einsum("ni,ij,nj->n", p_ann, cost, p_ann)

    out: dict[str, np.ndarray] = {
        "pred": pred,
        "p_ann": p_ann,
        "loss_model": loss_model,
        "loss_review": loss_review,
        "dL": loss_model - loss_review,
        "flip_prob": 1.0 - p_ann[np.arange(n), pred],
        "p_model_correct": p_ann[np.arange(n), pred],
        "ambiguity": 1.0 - p_ann.max(axis=1),
    }

    if items is not None:
        maj = np.array([consensus_label(it) for it in items])
        loss_cons = (np.stack([cost[m] for m in maj]) * p_ann).sum(axis=1)
        out["majority"] = maj
        out["loss_review_consensus"] = loss_cons
        out["dL_consensus"] = loss_model - loss_cons
        out["flip_consensus"] = (maj != pred).astype(float)

    if draws > 0:  # independent-draws robustness check
        rng = np.random.default_rng(seed)
        acc = np.zeros(n)
        for _ in range(draws):
            draw = (rng.random(n) < p_ann[:, 1]).astype(int)
            gold = (rng.random(n) < p_ann[:, 1]).astype(int)
            acc += cost[draw, gold]
        out["loss_review_mc"] = acc / draws
        out["dL_mc"] = loss_model - out["loss_review_mc"]

    return out


def annotator_entropy(p_ann: np.ndarray) -> np.ndarray:
    p = np.clip(p_ann, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1) / np.log(p_ann.shape[1])
