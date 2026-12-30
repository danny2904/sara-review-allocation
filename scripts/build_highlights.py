#!/usr/bin/env python3
"""Build the Highlights .docx (5 bullets, each <= 85 characters) for the IP&M submission kit.

Elsevier's Highlights file is plain text with a heading; the earlier .md is retired in favour of this .docx
(Josh, 2026-12-28). The bullets are checked against the 85-character ceiling before writing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "manuscript"))

import build_docx as bd                                          # noqa: E402

STATS = REPO / "manuscript" / "stats.json"


def bullets(stats: dict) -> tuple[str, ...]:
    """The five bullets, read from stats.json so they cannot drift from Tables 4, 5 and 7.

    The three numeric bullets used to be literals and went stale when Civil Comments moved to the
    five-seed arm (2026-12-29): they quoted 17.6% / +0.257 / 12.8% (vs 24.5%) from the previous arm.
    """
    crit = stats["cc"]["criteria"]
    ent_neg = stats["rev4"]["queue"]["corpora"]["cc"]["budgets"]["0.1"]["rules"]["entropy"]["share_negative"]
    delta = crit["endpoint_per_budget"]["0.1"]["delta"]
    plur = crit["headroom_closed_at_10pct_deployable"]
    cons = crit["consensus_reviewer_deployable_headroom_at_10pct"]
    return (
        "A review slot is valued by what it changes in a harm-weighted decision",
        "Entropy spends %.1f%% of its slots on negative-value items (Civil Comments)" % (ent_neg * 100),
        "Deployable features beat entropy by %+.3f per slot on Civil Comments" % delta,
        "Adding the annotation fraction to the same features bounds what labels add",
        "Under a consensus reviewer, Civil Comments headroom drops to %.1f%% (vs %.1f%%)"
        % (cons * 100, plur * 100),
    )


def build(out: Path) -> None:
    BULLETS = bullets(json.loads(STATS.read_text()))
    long = [b for b in BULLETS if len(b) > 85]
    if long:
        raise SystemExit("bullet(s) over 85 characters: %r" % long)
    doc = bd.Document()
    bd.set_style(doc)
    bd.heading(doc, "Highlights", 1)
    for b in BULLETS:
        bd.bullet(doc, b)
    bd.scrub_metadata(doc, "Highlights")
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    bd.strip_thumbnail(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the SARA highlights .docx.")
    ap.add_argument("--out", default=str(REPO / "submission" / "highlights.docx"))
    args = ap.parse_args()
    out = Path(args.out).expanduser().resolve()
    build(out)
    bl = bullets(json.loads(STATS.read_text()))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB, {len(bl)} bullets, "
          f"max {max(len(b) for b in bl)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
