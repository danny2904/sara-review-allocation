#!/usr/bin/env python3
"""Turn the raw DBLP search bodies into the evidence file for the arXiv -> published-version moves.

Input: the JSON written by the ego-browser DBLP pass (`/tmp/dblp_hits.json`: one entry per reference id with
the raw API body). Output: `refs/dblp_published_proposals.json` — for every reference that has a DBLP
"Conference and Workshop Papers" record matching its title (>= 0.95), the venue, year, pages, DOI, DBLP key
and publisher link; otherwise null (the reference stays a preprint).

DBLP is the authority here because ICML/ICLR/NeurIPS proceedings are not Crossref-registered, so a DOI search
alone reports them as unpublished. DBLP walls automated clients, so the bodies come from a real browser.

    python3 scripts/collect_dblp_evidence.py --hits /tmp/dblp_hits.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manuscript"))
PUBLISHED_TYPE = "Conference and Workshop Papers"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower())).strip()


def parse_body(b: str) -> dict | None:
    """The API body was sliced for transport, so trim until it parses."""
    for cut in range(0, 800):
        try:
            return json.loads(b[:len(b) - cut] if cut else b)
        except Exception:
            continue
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", default="/tmp/dblp_hits.json")
    ap.add_argument("--out", default=str(ROOT / "refs/dblp_published_proposals.json"))
    ap.add_argument("--min-sim", type=float, default=0.95)
    args = ap.parse_args()

    import ms_core
    hits = json.loads(Path(args.hits).read_text())
    out = {}
    for rid, payload in hits.items():
        doc = parse_body(payload.get("body") or "")
        hit = (((doc or {}).get("result") or {}).get("hits") or {}).get("hit") or []
        best = None
        for h in hit:
            i = h.get("info", {})
            if (i.get("type") or "") != PUBLISHED_TYPE:
                continue
            s = SequenceMatcher(None, norm(ms_core.REFS[rid]["title"]), norm(i.get("title", ""))).ratio()
            if s >= args.min_sim and (best is None or s > best[0]):
                best = (s, {"venue": i.get("venue"), "year": i.get("year"), "pages": i.get("pages"),
                            "doi": (i.get("doi") or "").lower() or None, "key": i.get("key"),
                            "ee": i.get("ee"), "title": i.get("title")})
        found = best[1] if best else None
        out[rid] = {"published": found, "dblp_hits": len(hit)}
        mark = "PUB " if found else "stay"
        venue = str((found or {}).get("venue") or "")
        year = str((found or {}).get("year") or "")
        link = str((found or {}).get("ee") or "")
        print(f"  {mark} {rid:30s} {venue:10s} {year:6s} {link}")
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\n{sum(1 for v in out.values() if v['published'])}/{len(out)} have a published record -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
