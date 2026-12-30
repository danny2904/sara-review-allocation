#!/usr/bin/env python3
"""Resolve the published version (venue of record + DOI) of every reference the manuscript cites as arXiv.

Elsevier wants the version of record, so a reference that is currently rendered "arXiv preprint" should cite
the published paper when one exists. This queries OpenAlex (which keeps preprints and their published
counterparts as separate records) by title, then Crossref as a fallback, and writes

    refs/published_version_proposals.json   machine-readable proposals
    refs/published_versions_for_josh.md     review sheet: ref -> published DOI/venue, or "stays arXiv"

Nothing is written into the library (read-only) and nothing into the manuscript: that is a separate,
reviewed step.

    python3 scripts/resolve_published_versions.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manuscript"))
MAIL = "dannythanhfore@gmail.com"
UA = f"vera-refcheck/1.0 (mailto:{MAIL})"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower())).strip()


def sim(a: str, b: str) -> float:
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def get(url: str, tries: int = 3) -> dict | None:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            return json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
        except Exception:
            time.sleep(2 + 2 * i)
    return None


def openalex(title: str) -> list[dict]:
    d = get("https://api.openalex.org/works?search=" + urllib.parse.quote(title) +
            f"&per-page=5&mailto={MAIL}")
    if not d:
        return []
    out = []
    for w in d.get("results", []):
        src = (w.get("primary_location") or {}).get("source") or {}
        out.append({"doi": (w.get("doi") or "").replace("https://doi.org/", ""),
                    "title": w.get("title") or w.get("display_name") or "",
                    "year": w.get("publication_year"),
                    "venue": src.get("display_name") or "",
                    "host_type": src.get("type") or "",
                    "type": w.get("type") or "",
                    "id": w.get("id")})
    return out


def crossref(title: str) -> list[dict]:
    d = get("https://api.crossref.org/works?rows=5&query.bibliographic=" +
            urllib.parse.quote(title) + f"&mailto={MAIL}")
    if not d:
        return []
    out = []
    for w in d.get("message", {}).get("items", []):
        cont = (w.get("container-title") or [""])[0]
        out.append({"doi": w.get("DOI") or "", "title": (w.get("title") or [""])[0],
                    "year": ((w.get("issued") or {}).get("date-parts") or [[None]])[0][0],
                    "venue": cont, "host_type": "crossref", "type": w.get("type") or ""})
    return out


PUBLISHED_TYPES = {"journal-article", "proceedings-article", "book-chapter", "article",
                   "conference", "book", "monograph", "posted-content"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-sim", type=float, default=0.90)
    args = ap.parse_args()

    import ms_core
    REFS: dict = ms_core.REFS
    targets = {rid: r for rid, r in REFS.items() if "arxiv" in (r.get("venue") or "").lower()}
    print(f"{len(targets)} references are rendered as arXiv preprints")

    proposals = {}
    for rid, ref in targets.items():
        cands = openalex(ref["title"])
        best = None
        for c in cands:
            s = sim(ref["title"], c["title"])
            if s >= args.min_sim and c["doi"] and not c["doi"].startswith("10.48550"):
                host = (c["host_type"] or "").lower()
                # a repository/preprint host is not a version of record
                if host in ("repository",) or not c["venue"]:
                    continue
                if best is None or s > best[0]:
                    best = (s, c, "openalex")
        if best is None:
            for c in crossref(ref["title"]):
                s = sim(ref["title"], c["title"])
                if s >= args.min_sim and c["doi"] and c["type"] in PUBLISHED_TYPES and c["venue"]:
                    if best is None or s > best[0]:
                        best = (s, c, "crossref")
        if best:
            s, c, src = best
            proposals[rid] = {"action": "cite published version", "basis": f"{src}({s:.2f})",
                              "doi": c["doi"], "venue": c["venue"], "year": c["year"],
                              "type": c["type"], "arxiv": ref.get("arxiv")}
            print(f"  PUB  {rid:26s} {c['doi']:34s} {str(c['year']):5s} {c['venue'][:44]}")
        else:
            proposals[rid] = {"action": "stays arXiv (no published version found)", "basis": None,
                              "doi": None, "venue": ref.get("venue"), "year": ref.get("year"),
                              "type": ref.get("type"), "arxiv": ref.get("arxiv")}
            print(f"  arXiv {rid:26s} {'(no published version)':34s} {str(ref.get('year')):5s} {ref['title'][:44]}")
        time.sleep(0.6)

    (ROOT / "refs/published_version_proposals.json").write_text(
        json.dumps(proposals, indent=2, ensure_ascii=False))
    pub = [k for k, v in proposals.items() if v["doi"]]
    print(f"\n{len(pub)} of {len(targets)} have a published version -> refs/published_version_proposals.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
