"""HateXplain access for VERA Step 0.

Raw data is read-only from the shared data lake on ubuntu-2:

    /home/ubuntu/datasets/raw/hatexplain/splits/{train,dev,test}.jsonl

Each item carries 3 annotator labels + one binary rationale vector per annotator. That
multi-annotator structure is the instrument that separates *ambiguity* (humans disagree)
from *model failure* (humans agree, model wrong), and it defines the review outcome.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RAW_ROOT = Path("/home/ubuntu/datasets/raw/hatexplain")
LABELS = ("normal", "offensive", "hatespeech")
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}


def load_split(split: str, raw_root: Path | None = None) -> list[dict[str, Any]]:
    """Load one HateXplain split as a list of dicts with tokens, annotator labels, rationales."""
    root = Path(raw_root) if raw_root else RAW_ROOT
    path = root / "splits" / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing split file: {path}")
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            tokens = list(record["post_tokens"])
            ann = [a["label"] for a in record["annotators"]]
            rationales = []
            for vec in record.get("rationales") or []:
                vals = [float(v) for v in vec][: len(tokens)]
                vals += [0.0] * (len(tokens) - len(vals))
                rationales.append(vals)
            items.append(
                {
                    "post_id": str(record["post_id"]),
                    "tokens": tokens,
                    "annotators": ann,
                    "rationales": rationales,
                }
            )
    return items


def annotator_distribution(ann: list[str]) -> list[float]:
    """Empirical label distribution over the annotators of one item (length 3, sums to 1)."""
    counts = [0.0, 0.0, 0.0]
    for lab in ann:
        counts[LABEL2ID[lab]] += 1.0
    total = float(len(ann))
    return [c / total for c in counts]


def majority_label(ann: list[str]) -> str:
    """Majority annotator label; ties break towards the harm-ordered label (normal<off<hs)."""
    dist = annotator_distribution(ann)
    return LABELS[max(range(len(LABELS)), key=lambda i: (dist[i], i))]


def consensus_rationale(item: dict[str, Any]) -> list[float]:
    """Annotator-agreement-weighted evidence vector, normalised to [0, 1]."""
    if not item["rationales"]:
        return [0.0] * len(item["tokens"])
    width = len(item["tokens"])
    agg = [0.0] * width
    for vec in item["rationales"]:
        for i in range(min(width, len(vec))):
            agg[i] += float(vec[i])
    top = max(agg) if agg else 0.0
    if top <= 0:
        return agg
    return [v / top for v in agg]
