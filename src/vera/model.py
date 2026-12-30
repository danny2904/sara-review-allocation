"""XLM-R base detector for VERA Step 0: fine-tuning against the majority annotator label plus
batched inference helpers (single pass and MC-dropout)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import LABEL2ID, majority_label


class TokenListDataset(Dataset):
    """Wraps pre-tokenized (word-level) items for HF models."""

    def __init__(self, token_lists: Sequence[Sequence[str]], tokenizer, labels, max_len: int = 128):
        self.enc = tokenizer(
            [list(t) for t in token_lists],
            is_split_into_words=True,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return {k: v[idx] for k, v in self.enc.items()}, self.labels[idx]


def load_model(
    model_name: str = "xlm-roberta-base",
    num_labels: int = 3,
    device: str | None = None,
    ckpt: str | None = None,
):
    """Load the HF backbone, or a previously fine-tuned checkpoint when `ckpt` is given."""
    source = str(ckpt) if ckpt else model_name
    tok_kwargs = {}
    # plain RoBERTa tokenizers need a leading space when fed pre-tokenised words (XLM-R does not)
    if "roberta" in source.lower() and "xlm" not in source.lower():
        tok_kwargs["add_prefix_space"] = True
    tokenizer = AutoTokenizer.from_pretrained(source, **tok_kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=num_labels)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device


def train_detector(
    model,
    tokenizer,
    items: list[dict[str, Any]],
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_len: int = 128,
    seed: int = 42,
    log_every: int = 100,
    labels: Sequence[int] | None = None,
    class_weights: Sequence[float] | None = None,
) -> dict[str, float]:
    """Fine-tune on the majority annotator label (or on `labels` when given).

    `labels` exists for datasets that expose only aggregated annotation (Civil Comments carries the
    toxic *fraction*, not per-annotator labels), so the caller supplies binarised targets.
    `class_weights` re-weights the cross-entropy; needed when the positive class is rare enough that
    an unweighted model collapses to the majority class (Civil Comments is ~8% positive).
    """
    torch.manual_seed(seed)
    if labels is None:
        labels = [LABEL2ID[majority_label(it["annotators"])] for it in items]
    ds = TokenListDataset([it["tokens"] for it in items], tokenizer, labels, max_len=max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, epochs * len(loader))
    sched = torch.optim.lr_scheduler.LinearLR(optim, start_factor=1.0, end_factor=0.0, total_iters=total_steps)
    device = next(model.parameters()).device
    weight = None
    if class_weights is not None:
        weight = torch.tensor(list(class_weights), dtype=torch.float, device=device)
    model.train()
    running, seen, last_loss = 0.0, 0, float("nan")
    for epoch in range(epochs):
        for step, (batch, y) in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            y = y.to(device)
            out = model(**batch)
            loss = torch.nn.functional.cross_entropy(out.logits, y, weight=weight) if weight is not None else out.loss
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


@torch.no_grad()
def predict_probs(model, tokenizer, items, batch_size: int = 32, max_len: int = 128, mc_dropout: int = 0,
                  seed: int | None = None):
    """Softmax probabilities per item.

    mc_dropout = K > 0 averages K dropout-active passes (model in train mode); returns both the
    mean probabilities and their per-class variance.

    `seed` makes the stochastic measurement reproducible: before a batch's K passes the global RNG is
    seeded with seed + the batch's first row index, so the same item receives the same draws on every
    re-run of the same split (the draws are position-dependent, not item-dependent, which is what keeps
    the two splits independent while still reproducible run to run). Without a seed the variance column
    is not reproducible, which is how the first freeze of `mc_var_total` came to disagree with its own
    artefact — see notes/review_log.md R3-03.
    """
    device = next(model.parameters()).device
    token_lists = [it["tokens"] for it in items]
    mean_logits, var_probs = [], []
    passes = max(1, mc_dropout)
    for start in range(0, len(token_lists), batch_size):
        if mc_dropout > 0 and seed is not None:
            torch.manual_seed(int(seed) + start)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed) + start)
        chunk = token_lists[start : start + batch_size]
        enc = tokenizer(
            chunk,
            is_split_into_words=True,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        accum = None
        sq = None
        for _ in range(passes):
            if mc_dropout > 0:
                model.train()  # keep dropout active
                logits = model(**enc).logits
            else:
                model.eval()
                logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            accum = probs if accum is None else accum + probs
            sq = probs ** 2 if sq is None else sq + probs ** 2
        mean = accum / passes
        var = (sq / passes) - mean ** 2
        mean_logits.append(mean.cpu().numpy())
        var_probs.append(torch.clamp(var, min=0.0).cpu().numpy())
    probs = np.concatenate(mean_logits, axis=0)
    var = np.concatenate(var_probs, axis=0) if mc_dropout > 0 else np.zeros_like(probs)
    return probs, var


def normalised_entropy(probs: np.ndarray) -> np.ndarray:
    """Entropy of a probability matrix, divided by log(num_classes) -> [0, 1]."""
    p = np.clip(probs, 1e-12, 1.0)
    ent = -(p * np.log(p)).sum(axis=-1)
    return ent / math.log(probs.shape[-1])


def margin(probs: np.ndarray) -> np.ndarray:
    """Top-1 minus top-2 probability."""
    s = np.sort(probs, axis=-1)
    return s[:, -1] - s[:, -2]
