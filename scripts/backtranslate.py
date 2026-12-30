#!/usr/bin/env python3
"""Step 0C — round-trip translation (EN -> VI -> EN) of the dev/test items.

Greedy decoding, batched, checkpointed to JSONL every 200 items so a timeout costs nothing.

  python scripts/backtranslate.py --split dev
  python scripts/backtranslate.py --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vera import data as hx  # noqa: E402

EN2VI = "Helsinki-NLP/opus-mt-en-vi"
VI2EN = "Helsinki-NLP/opus-mt-vi-en"


def translate(texts: list[str], model, tokenizer, device, batch_size: int = 48, max_len: int = 256):
    out: list[str] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len
        ).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_length=max_len, num_beams=1, do_sample=False)
        out.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()

    from transformers import MarianMTModel, MarianTokenizer

    items = hx.load_split(args.split)
    texts = [" ".join(it["tokens"]) for it in items]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = ROOT / "results" / f"bt_{args.split}.json"
    partial = out_path.with_suffix(".jsonl")

    done = 0
    results: list[dict] = []
    if partial.exists():
        for line in partial.open(encoding="utf-8"):
            results.append(json.loads(line))
        done = len(results)
        print(f"[bt] resuming from {done} items", flush=True)

    if done < len(items):
        print(f"[bt] loading {EN2VI} / {VI2EN} on {device}", flush=True)
        tok_en2vi = MarianTokenizer.from_pretrained(EN2VI)
        mod_en2vi = MarianMTModel.from_pretrained(EN2VI).to(device).eval()
        tok_vi2en = MarianTokenizer.from_pretrained(VI2EN)
        mod_vi2en = MarianMTModel.from_pretrained(VI2EN).to(device).eval()

        for start in range(done, len(items), 200):
            chunk_items = items[start : start + 200]
            chunk_texts = [" ".join(it["tokens"]) for it in chunk_items]
            vi = translate(chunk_texts, mod_en2vi, tok_en2vi, device, args.batch_size)
            back = translate(vi, mod_vi2en, tok_vi2en, device, args.batch_size)
            with partial.open("a", encoding="utf-8") as fh:
                for it, vi_text, bt_text in zip(chunk_items, vi, back):
                    rec = {
                        "post_id": it["post_id"],
                        "vi": vi_text,
                        "tokens": bt_text.split(),
                        "n_tokens_orig": len(it["tokens"]),
                    }
                    fh.write(json.dumps(rec) + "\n")
                    results.append(rec)
            print(f"[bt] {len(results)}/{len(items)} done", flush=True)

    out_path.write_text(json.dumps({
        "split": args.split, "n": len(results),
        "models": {"en2vi": EN2VI, "vi2en": VI2EN},
        "items": results,
    }))
    partial.unlink(missing_ok=True)
    print(f"[bt] wrote {out_path} ({len(results)} items)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
