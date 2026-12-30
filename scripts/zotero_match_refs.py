#!/usr/bin/env python3
"""Match the VERA reference registry against the local Zotero library (READ-ONLY).

VERA's references live in `manuscript/ms_core.py` (REFS), not in a rendered reference list, so this
matches the registry directly: DOI first, then arXiv id, then normalised title similarity. Writes

    refs/zotero_match_report.json      machine-readable matched/missing
    refs/zotero_missing_for_josh.md    the hand-add list (itemType, title, authors, year, venue, DOI/arXiv)

The library is read-only by policy: a missing item is reported for the user to add by identifier, never
created here.

    cp ~/Zotero/zotero.sqlite /tmp/zot.sqlite
    python3 scripts/zotero_match_refs.py --sqlite /tmp/zot.sqlite
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manuscript"))


def norm(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = s.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def sim(a: str, b: str) -> float:
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def library(sqlite: str) -> dict:
    con = sqlite3.connect(sqlite)
    cur = con.cursor()
    deleted = set(r[0] for r in cur.execute("SELECT itemID FROM deletedItems")) if cur.execute(
        "SELECT name FROM sqlite_master WHERE name='deletedItems'").fetchone() else set()
    items: dict = {}
    for itemID, key, type_ in cur.execute(
            "SELECT i.itemID, i.key, t.typeName FROM items i JOIN itemTypes t ON t.itemTypeID=i.itemTypeID"):
        if itemID not in deleted:
            items[itemID] = {"key": key, "type": type_, "fields": {}, "creators": []}
    for itemID, field, value in cur.execute(
            "SELECT d.itemID, f.fieldName, v.value FROM itemData d "
            "JOIN fields f ON f.fieldID=d.fieldID JOIN itemDataValues v ON v.valueID=d.valueID"):
        if itemID in items:
            items[itemID]["fields"][field] = value
    for itemID, last, first in cur.execute(
            "SELECT c.itemID, cr.lastName, cr.firstName FROM itemCreators c "
            "JOIN creators cr ON cr.creatorID=c.creatorID ORDER BY c.itemID, c.orderIndex"):
        if itemID in items:
            items[itemID]["creators"].append({"family": last or "", "given": first or ""})
    con.close()
    return items


def arxiv_of(ref: dict) -> str | None:
    a = (ref.get("arxiv") or "").split("v")[0]
    return a or None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default="/tmp/zot.sqlite")
    ap.add_argument("--json", default=str(ROOT / "refs/zotero_match_report.json"))
    args = ap.parse_args()

    import ms_core
    REFS: dict = ms_core.REFS

    lib = library(args.sqlite)
    by_doi, by_arxiv = {}, {}
    for iid, it in lib.items():
        f = it["fields"]
        if f.get("DOI"):
            by_doi[f["DOI"].strip().lower()] = iid
        ax = re.search(r"(?:arxiv[:\s]*|abs/)(\d{4}\.\d{4,5})", f.get("extra", "") + " " + f.get("url", "") + " " + f.get("archiveLocation", ""), re.I)
        if ax:
            by_arxiv[ax.group(1)] = iid
    print(f"library items: {len(lib)} | with DOI: {len(by_doi)} | with arXiv: {len(by_arxiv)}")

    report = {"library_items": len(lib), "matched": [], "missing": []}
    for rid, ref in REFS.items():
        doi = (ref.get("doi") or "").strip().lower() or None
        ax = arxiv_of(ref)
        hit, basis = None, None
        if doi and doi in by_doi:
            hit, basis = by_doi[doi], "doi"
        elif ax and ax in by_arxiv:
            hit, basis = by_arxiv[ax], "arxiv"
        else:
            best, bs = None, 0.0
            for iid, it in lib.items():
                s = sim(ref["title"], it["fields"].get("title", ""))
                if s > bs:
                    best, bs = iid, s
            if best and bs >= 0.90:
                hit, basis = best, f"title({bs:.2f})"
            elif best and bs >= 0.80:
                basis = f"weak-title({bs:.2f})"
        row = {"id": rid, "doi": doi, "arxiv": ax, "title": ref["title"], "year": ref.get("year"),
               "venue": ref.get("venue"), "authors": ref.get("authors", []), "type": ref.get("type"),
               "zotero_key": lib[hit]["key"] if hit else None, "basis": basis,
               "zotero_title": lib[hit]["fields"].get("title") if hit else None}
        (report["matched"] if hit else report["missing"]).append(row)
        print(f"{'OK  ' if hit else 'MISS'} {row['zotero_key'] or '':10s} {basis or '':16s} {rid:26s} {ref['title'][:60]}")

    print(f"\nmatched {len(report['matched'])}/{len(REFS)}   missing {len(report['missing'])}")
    Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("json ->", args.json)
    if report["missing"]:
        print("\nto add by identifier:")
        for r in report["missing"]:
            ident = r["doi"] and f"doi:{r['doi']}" or (r["arxiv"] and f"arXiv:{r['arxiv']}") or "search by title"
            print(f"  {r['id']:26s} {ident:44s} {r['title'][:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
