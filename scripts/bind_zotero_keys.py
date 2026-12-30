"""Build the number -> Zotero item key map that the field pass needs for a VERA build.

VERA prints numeric citations `[1]..[N]` and a static reference list, so the field pass cannot match an
author-year string: it needs the item behind each printed number. This script reads the numbers and titles
from the built .docx (the authority for what is printed), resolves each entry to a Zotero item key by DOI
first and by title similarity second, and writes:

    refs/zotero_keys_vera.json   {"1": "ABCD1234", ...}

Library access copies `zotero.sqlite` **with its WAL**; a copy of the main file alone reports recently added
items as missing. Nothing is written to the library.

Usage: python3 scripts/bind_zotero_keys.py [--docx PATH] [--out PATH] [--sqlite PATH] [--dry-run]
"""
import argparse
import difflib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile

from docx import Document

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split())


def library(sqlite_path):
    """A read-only connection to a copy of the library, WAL included."""
    tmpdir = tempfile.mkdtemp(prefix="vera_bind_")
    base = os.path.basename(sqlite_path)
    for suffix in ("", "-wal", "-shm"):
        src = sqlite_path + suffix
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(tmpdir, base + suffix))
    con = sqlite3.connect(os.path.join(tmpdir, base))
    rows = con.execute(
        """SELECT i.key, v.value FROM itemData a JOIN itemDataValues v USING(valueID)
           JOIN fields f ON f.fieldID = a.fieldID JOIN items i ON i.itemID = a.itemID
           WHERE f.fieldName = 'title'"""
    ).fetchall()
    dois = dict(con.execute(
        """SELECT i.key, LOWER(v.value) FROM itemData a JOIN itemDataValues v USING(valueID)
           JOIN fields f ON f.fieldID = a.fieldID JOIN items i ON i.itemID = a.itemID
           WHERE f.fieldName = 'DOI' AND v.value IS NOT NULL"""
    ).fetchall())
    attachments = dict(con.execute(
        """SELECT parentItemID, COUNT(*) FROM itemAttachments WHERE parentItemID IS NOT NULL
           GROUP BY parentItemID"""
    ).fetchall())
    return con, rows, dois, attachments


def key_by_doi(con, doi):
    if not doi:
        return None
    q = """SELECT i.key FROM itemData a JOIN itemDataValues v USING(valueID)
           JOIN fields f ON f.fieldID = a.fieldID JOIN items i ON i.itemID = a.itemID
           WHERE f.fieldName = 'DOI' AND LOWER(v.value) LIKE ?
           ORDER BY (SELECT COUNT(*) FROM itemAttachments t WHERE t.parentItemID = i.itemID) DESC, i.dateAdded"""
    row = con.execute(q, ("%" + doi.lower() + "%",)).fetchone()
    return row[0] if row else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=os.path.join(ROOT, "manuscript", "_ipm", "VERA_manuscript.docx"))
    ap.add_argument("--out", default=os.path.join(ROOT, "refs", "zotero_keys_vera.json"))
    ap.add_argument("--sqlite", default=os.path.expanduser("~/Zotero/zotero.sqlite"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    doc = Document(a.docx)
    entries, inside = [], False
    for p in doc.paragraphs:
        t = p.text.strip()
        if t == "References":
            inside = True
            continue
        if inside and t:
            entries.append(t)

    con, ztitles, _, _ = library(a.sqlite)
    keys, unresolved = {}, []
    for e in entries:
        m = re.match(r"\[(\d+)\]", e)
        if not m:
            continue
        num = m.group(1)
        title = ""
        tm = re.search(r"\u201c([^\u201d]{15,})\u201d", e) or re.search(r'"([^"]{15,})"', e)
        if tm:
            title = tm.group(1).rstrip(",")
        dm = re.search(r"(10\.\d{4,9}/[^\s,;\"']+)", e)
        doi = dm.group(1).rstrip(".") if dm else ""
        key = key_by_doi(con, doi)
        how = "doi"
        if not key and title:
            want = norm(title)
            best = max(ztitles, key=lambda kt: difflib.SequenceMatcher(None, want, norm(kt[1])).ratio())
            r = difflib.SequenceMatcher(None, want, norm(best[1])).ratio()
            if r >= 0.85:
                key, how = best[0], f"title {r:.2f}"
        if key:
            keys[num] = key
        else:
            unresolved.append((num, title[:70] or e[:70]))

    print(f"entries {len(entries)} | resolved {len(keys)} | unresolved {len(unresolved)}")
    for num, t in unresolved:
        print(f"  UNRESOLVED [{num}] {t}")
    if a.dry_run:
        return 0 if not unresolved else 1
    json.dump(keys, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {a.out} ({len(keys)} entries)")
    return 0 if not unresolved else 1


if __name__ == "__main__":
    sys.exit(main())
