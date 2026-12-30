"""Civil Comments accessor for the VERA Step 1 cross-dataset replication.

Civil Comments (Borkan et al., 2019) releases, per comment, the *fraction* of crowd annotators who
marked it toxic — not the raw per-annotator labels. The pluralistic reviewer is therefore modelled
explicitly as `Bernoulli(tox_frac)`, which is exactly one draw from the item's annotation
distribution, so the review-value formalism of Step 0 carries over unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "cc"
LABELS = ["normal", "toxic"]


def load_split(split: str, limit: int | None = None) -> list[dict]:
    """Read a cached Civil Comments split written by `scripts/cc_prepare.py`."""
    path = DATA / f"{split}.jsonl"
    items: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["tokens"] = rec["text"].split()
            items.append(rec)
            if limit is not None and len(items) >= limit:
                break
    return items


def consensus_label(item: dict) -> int:
    """The aggregation Civil Comments itself uses for training: majority vote = fraction >= 0.5."""
    return int(float(item["tox_frac"]) >= 0.5)


def consensus_labels(items: list[dict]) -> list[int]:
    return [consensus_label(it) for it in items]
