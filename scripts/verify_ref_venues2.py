#!/usr/bin/env python3
"""Fill refs/ref_venue_proposals.json for the references still rendered as "arXiv preprint".

Two lookups per title: DBLP first (it indexes ML conference proceedings with no rate limit worth worrying
about), then Crossref as a fallback for journal articles. A match is accepted only when the returned title
is within 0.88 of the registered one, so a venue is never attached to the wrong paper. Writes incrementally,
so it is safe to run detached and to stop once the interesting entries are filled.

    nohup python3 scripts/verify_ref_venues2.py > logs/ref_venues.log 2>&1 &
"""
from __future__ import annotations

import difflib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

REG = Path("refs/refs_registry.json")
OUT = Path("refs/ref_venue_proposals.json")
UA = {"User-Agent": "vera-ref-audit/1.0 (mailto:dannythanhfore@gmail.com)"}


def fetch(url: str, timeout: int = 25):
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as exc:                                        # noqa: BLE001
            last = exc
            time.sleep(2.0 * (attempt + 1))
    print(f"   ! {url[:60]}: {last}", flush=True)
    return None


def dblp(title: str):
    d = fetch(f"https://dblp.org/search/publ/api?q={urllib.parse.quote(title)}&format=json&h=5")
    time.sleep(1.5)
    hits = ((d or {}).get("result", {}).get("hits", {}) or {}).get("hit", []) or []
    best = None
    for h in hits:
        i = h.get("info", {})
        t = (i.get("title") or "").rstrip(".")
        r = difflib.SequenceMatcher(None, title.lower(), t.lower()).ratio()
        if r >= 0.88 and (best is None or r > best[0]):
            best = (r, i)
    return best


def crossref(title: str):
    d = fetch("https://api.crossref.org/works?rows=3&select=title,container-title,issued,DOI,type"
              f"&query.bibliographic={urllib.parse.quote(title)}")
    time.sleep(1.0)
    best = None
    for it in ((d or {}).get("message", {}) or {}).get("items", []):
        t = (it.get("title") or [""])[0]
        r = difflib.SequenceMatcher(None, title.lower(), (t or "").lower()).ratio()
        if r >= 0.88 and (best is None or r > best[0]):
            best = (r, it)
    return best


def main() -> int:
    reg = json.loads(REG.read_text())
    refs = reg["refs"]
    props = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [k for k, e in refs.items()
            if (e.get("venue") or "").lower() == "arxiv preprint" and k not in props]
    print(f"{len(todo)} entries to look up", flush=True)
    for k in todo:
        title = refs[k]["title"]
        b = dblp(title)
        if b:
            r, info = b
            venue = info.get("venue") or ""
            print(f"  DBLP  {k:26s} r={r:.2f} {venue[:44]:44s} {info.get('year')} doi={info.get('doi')}", flush=True)
            props[k] = {"source": "dblp", "match": (info.get("title") or "")[:70], "ratio": round(r, 3),
                        "venue": venue or None, "year": info.get("year"), "doi": info.get("doi"),
                        "types": [info.get("type")], "journal": None}
        else:
            c = crossref(title)
            if c:
                r, it = c
                venue = (it.get("container-title") or [""])[0]
                print(f"  XREF  {k:26s} r={r:.2f} {venue[:44]:44s} {it.get('DOI')}", flush=True)
                props[k] = {"source": "crossref", "match": ((it.get("title") or [""])[0])[:70],
                            "ratio": round(r, 3), "venue": venue or None,
                            "year": (it.get("issued", {}).get("date-parts") or [[None]])[0][0],
                            "doi": it.get("DOI"), "types": [it.get("type")], "journal": venue}
            else:
                print(f"  ---   {k:26s} nothing found", flush=True)
                props[k] = {"source": None, "venue": None}
        OUT.write_text(json.dumps(props, indent=2))
    print(f"done — {len(props)} proposal(s) in {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
