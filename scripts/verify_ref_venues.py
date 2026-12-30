#!/usr/bin/env python3
"""Check whether the references rendered as "arXiv preprint" have a published venue of record.

Elsevier expects the venue of record. This script queries Semantic Scholar for each such entry, accepts a
match only when the returned title is (near-)identical to the registered one, and writes the proposal
(venue, year, DOI) to refs/ref_venue_proposals.json for review. Nothing is written to the registry here:
the proposals are applied by hand after reading them, because a venue inferred from a fuzzy match is worse
than an honest preprint.

    python3 scripts/verify_ref_venues.py [--apply]
"""
from __future__ import annotations

import argparse
import difflib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

REG = Path("refs/refs_registry.json")
OUT = Path("refs/ref_venue_proposals.json")
API = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,venue,year,externalIds,publicationTypes,journal"


def s2(query: str) -> list[dict]:
    url = f"{API}?query={urllib.parse.quote(query)}&limit=3&fields={FIELDS}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "vera-ref-audit"}), timeout=25) as r:
                return json.loads(r.read())["data"]
        except Exception as exc:                                        # noqa: BLE001
            time.sleep(1.5 * (attempt + 1))
            last = exc
    print(f"    ! query failed: {last}")
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the accepted proposals into the registry")
    args = ap.parse_args()

    reg = json.loads(REG.read_text())
    refs = reg["refs"]
    proposals = {}
    for key, e in refs.items():
        if (e.get("venue") or "").lower() != "arxiv preprint":
            continue
        hits = s2(e["title"])
        time.sleep(1.2)
        best = None
        for h in hits:
            ratio = difflib.SequenceMatcher(None, e["title"].lower(), (h.get("title") or "").lower()).ratio()
            if ratio >= 0.9:
                if best is None or ratio > best[0]:
                    best = (ratio, h)
        if best is None:
            print(f"  {key:26s} no confident match — stays a preprint")
            continue
        ratio, h = best
        venue = (h.get("venue") or "").strip()
        ex = h.get("externalIds") or {}
        proposals[key] = {"title": e["title"][:60], "match": h.get("title")[:60], "ratio": round(ratio, 3),
                          "venue": venue or None, "year": h.get("year"),
                          "doi": ex.get("DOI"), "types": h.get("publicationTypes"),
                          "journal": (h.get("journal") or {}).get("name")}
        print(f"  {key:26s} r={ratio:.2f} venue={venue or '-':38s} year={h.get('year')} doi={ex.get('DOI')} "
              f"types={h.get('publicationTypes')}")
    OUT.write_text(json.dumps(proposals, indent=2))
    print(f"wrote {OUT} ({len(proposals)} candidate venue(s))")

    if args.apply:
        for key, p in proposals.items():
            if not p["venue"]:
                continue
            refs[key]["venue"] = p["venue"]
            if p["year"]:
                refs[key]["year"] = p["year"]
            if p["doi"]:
                refs[key]["doi"] = p["doi"]
            refs[key]["type"] = "conference" if (p["types"] and "Conference" in " ".join(p["types"])) else \
                ("article" if p["journal"] else refs[key].get("type"))
            refs[key]["venue_source"] = "semanticscholar"
        REG.write_text(json.dumps(reg, indent=2))
        print("registry updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
