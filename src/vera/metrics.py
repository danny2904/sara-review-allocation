"""Metrics for VERA Step 0: gain per review slot, paired bootstrap, MDE, ranking AUC."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def budget_items(n: int, budget_frac: float) -> int:
    """How many items a budget buys: round half UP, never below one.

    Stated once here because the expression used to be copy-pasted in four scripts, and Python's round()
    is half-to-even, so a future split with an exact .5 would have diverged between them.
    """
    import math
    return max(1, int(math.floor(budget_frac * n + 0.5)))


def gain_per_slot(values: np.ndarray, order: np.ndarray, budget_frac: float) -> float:
    """Mean improvement per reviewed item when the first `budget_frac` share of `order` is reviewed."""
    n = len(order)
    b = budget_items(n, budget_frac)
    idx = order[:b]
    return float(np.asarray(values)[idx].mean())


def order_by_signal(signal: np.ndarray) -> np.ndarray:
    """Indices sorted from highest to lowest signal (higher = more worth reviewing)."""
    return np.argsort(-np.asarray(signal), kind="stable")


def bootstrap_gain(
    values: np.ndarray,
    signals: dict[str, np.ndarray],
    budget_frac: float,
    iters: int = 10000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Paired bootstrap over items: gain per slot, its CI, and pairwise differences vs the first key.

    Every resample re-derives the ranking of each signal, so the CI reflects selection noise, not just
    value noise.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    keys = list(signals.keys())
    sig = {k: np.asarray(signals[k], dtype=float) for k in keys}
    point = {k: gain_per_slot(values, order_by_signal(sig[k]), budget_frac) for k in keys}

    diffs = {k: np.zeros(iters) for k in keys[1:]}
    gains = {k: np.zeros(iters) for k in keys}
    for it in range(iters):
        idx = rng.integers(0, n, size=n)
        v = values[idx]
        base = None
        for k in keys:
            g = gain_per_slot(v, order_by_signal(sig[k][idx]), budget_frac)
            gains[k][it] = g
            if k == keys[0]:
                base = g
            else:
                diffs[k][it] = g - base

    out = {}
    for k in keys:
        out[k] = {
            "gain": point[k],
            "ci_low": float(np.percentile(gains[k], 2.5)),
            "ci_high": float(np.percentile(gains[k], 97.5)),
        }
        if k != keys[0]:
            d = diffs[k]
            sd = float(d.std(ddof=1))
            out[k].update(
                {
                    "diff_vs_ref": point[k] - point[keys[0]],
                    "diff_ci_low": float(np.percentile(d, 2.5)),
                    "diff_ci_high": float(np.percentile(d, 97.5)),
                    # MDE = 2.8 SD is the arithmetic of 80% power at a two-sided 5% level; it is reported as
                    # the precision of the cell, not as the gate (the gate is the pre-registered rule).
                    "mde": 2.8 * sd,
                    # ties are credited at half: a signal whose ranking equals the reference by construction
                    # (margin on Civil Comments) has every resample difference at exactly zero, and reporting
                    # P = 0.00 for it read as 'significantly worse' when the two orderings are identical
                    "p_gt_ref": float((d > 0).mean() + 0.5 * (d == 0).mean()),
                }
            )
    return out


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney), NaN when one class is missing."""
    score = np.asarray(score, dtype=float)
    label = np.asarray(label).astype(int)
    pos, neg = label == 1, label == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s = score[order]
    start = 0
    for i in range(1, len(s) + 1):
        if i == len(s) or s[i] != s[start]:
            if i - start > 1:
                avg = (ranks[order[start]] + ranks[order[i - 1]]) / 2.0
                ranks[order[start:i]] = avg
            start = i
    return float((ranks[pos].mean() - (pos.sum() + 1) / 2.0) / neg.sum())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = _rankdata(a)
    rb = _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom else float("nan")


def _rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1)
    s = x[order]
    start = 0
    for i in range(1, len(s) + 1):
        if i == len(s) or s[i] != s[start]:
            if i - start > 1:
                ranks[order[start:i]] = (start + 1 + i) / 2.0
            start = i
    return ranks


def rank_average(signals: Sequence[np.ndarray]) -> np.ndarray:
    """Rank-average of several signals (higher = more worth reviewing)."""
    ranks = []
    for s in signals:
        r = _rankdata(np.asarray(s, dtype=float))
        ranks.append(r / len(r))
    return np.mean(ranks, axis=0)
