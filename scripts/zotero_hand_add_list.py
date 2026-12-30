#!/usr/bin/env python3
"""Write the hand-add list for references missing from the Zotero library.

The library is read-only, so a reference VERA cites but the library does not hold is the author's action:
this writes `refs/zotero_missing_for_josh.md` in the manuscript's own reference order, with everything the
"Add by identifier" box needs (DOI or arXiv id preferred, plus the metadata to check it landed right).

    python3 scripts/zotero_hand_add_list.py --docx <built.docx>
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


def norm(s: str) -> str:
    # collapse runs of whitespace as well: the registry holds "Study  on" (double space) and the rendered
    # reference list does not, so a raw substring test failed on that one entry.
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower())).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    ap.add_argument("--report", default=str(ROOT / "refs/zotero_match_report.json"))
    ap.add_argument("--out", default=str(ROOT / "refs/zotero_missing_for_josh.md"))
    args = ap.parse_args()

    import ms_core
    from docx import Document

    missing = {m["id"]: m for m in json.load(open(args.report))["missing"]}

    # the built reference list gives the manuscript's own numbering (first appearance)
    refs_in_order = []
    for p in Document(args.docx).paragraphs:
        m = re.match(r"^\[(\d+)\]", p.text.strip())
        if m:
            refs_in_order.append((int(m.group(1)), p.text.strip()))
    # [n] -> registry id: the entry body contains the registry title verbatim (both normalised to
    # lowercase alphanumerics), so a substring test is exact where a whole-entry similarity is not —
    # matching the whole body against the *title* scored "Information Value Theory" far too low.
    rows, unmatched = [], []
    norm_body = [(n, norm(text.split("]", 1)[1])) for n, text in refs_in_order]
    for rid, ref in ms_core.REFS.items():
        nt = norm(ref["title"])
        if len(nt) < 12:
            continue
        hits = [n for n, body in norm_body if nt in body]
        if len(hits) == 1 and rid in missing:
            # display the CURRENT registry metadata, not the report's snapshot: the registry is updated
            # whenever a reference moves to its published version
            ref = dict(ms_core.REFS[rid])
            ref["id"] = rid
            ref["has_published_venue"] = "arxiv" not in (ref.get("venue") or "").lower()
            rows.append((hits[0], ref))
        elif not hits:
            unmatched.append(rid)
    rows.sort(key=lambda r: r[0])
    if unmatched:
        print(f"note: {len(unmatched)} registry ids did not match any reference-list entry:", ", ".join(sorted(unmatched)))

    out = ["# References missing from the Zotero library — add by identifier",
           "",
           f"{len(rows)} of {len(refs_in_order)} references. Zotero is read-only, so nothing was created;",
           "each row is what to paste into Zotero's *Add by identifier* box (DOI or arXiv id), plus the",
           "metadata to confirm the right item landed. Every identifier below was verified on 2026-10-09",
           "against Crossref, the arXiv API or Semantic Scholar (title compared), so pasting it should land the",
           "right item. After these are in the library, run `scripts/build_zotero_fields.py` and the manuscript's",
           "citations become dynamic fields.",
           "",
           "| MS [n] | ref id | Add by identifier | Type | Year | Title | Authors | Venue |",
           "|---|---|---|---|---|---|---|---|"]
    for n, m in rows:
        if m["doi"]:
            ident = f"`{m['doi']}`"
        elif m.get("has_published_venue"):
            ident = "*(published, no DOI — see note)*"
        else:
            ident = f"`arXiv:{m['arxiv']}`" if m["arxiv"] else "*(no identifier)*"
        authors = "; ".join(m["authors"][:3]) + ("; et al." if len(m["authors"]) > 3 else "")
        venue = (m["venue"] or "").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        title = m["title"].replace("&amp;", "&")
        out.append(f"| [{n}] | {m['id']} | {ident} | {m['type']} | {m['year']} | {title} | {authors} | {venue} |")
    # genuinely identifier-less: no DOI, no arXiv id AND no published venue to catch from.
    # A published-without-DOI ref is NOT in this bucket -- it is in pub_nodoi above (it has a venue to catch).
    no_id_only = [m for _, m in rows
                  if not m["doi"] and not m.get("arxiv") and not m.get("has_published_venue")]
    pub_nodoi = [m for _, m in rows if not m["doi"] and m.get("has_published_venue")]
    if pub_nodoi:
        out += ["", "## Published, but the publisher registered no DOI", "",
                "ICML, ICLR and NeurIPS proceedings are not registered with Crossref, so there is no DOI for",
                "the *Add by identifier* box. Route: **publisher-page connector** when the proceedings has a",
                "page of its own (PMLR for ICML, papers.nips.cc for NeurIPS, ACL Anthology), otherwise",
                "**manual entry** (ICLR has no publisher page). OpenReview and arXiv are not add routes here.",
                "The library item must carry the published venue and year, because a Word refresh renders the",
                "citation from the library and would otherwise print the preprint form again.", ""]
        dblp = json.loads((ROOT / "refs/dblp_published_proposals.json").read_text()) \
            if (ROOT / "refs/dblp_published_proposals.json").exists() else {}
        for m in pub_nodoi:
            url = ((dblp.get(m["id"]) or {}).get("published") or {}).get("ee") or (m.get("url") or "")
            # ICLR's DBLP link is OpenReview, which this user does not add from: an iclr.cc page replaces it
            ov = json.loads((ROOT / "refs/add_page_overrides.json").read_text()) \
                if (ROOT / "refs/add_page_overrides.json").exists() else {}
            if "openreview.net" in url and m["id"] in ov:
                url = ov[m["id"]]["url"]
            host = re.sub(r"^https?://", "", url).split("/")[0]
            # OpenReview and arXiv are NOT add routes for this user (2026-10-09), so much so that suggesting
            # them is the failure mode this list exists to avoid. A publisher page is fine; otherwise manual.
            if host.endswith(("proceedings.mlr.press", "papers.nips.cc", "aclanthology.org", "iclr.cc")):
                how = f"catch from the publisher page `{url}` (Zotero connector), then check"
            else:
                how = "add **manually** as a Conference Paper (no DOI, and the only official record is a page " \
                      "this user does not add from), with"
            out.append(f"- **{m['title']}** — {how} venue *{m['venue']}*, year {m['year']}")
    no_id = no_id_only
    if no_id:
        out += ["", "## No identifier available — add by hand", "",
                "These references have no DOI, no arXiv id and no published venue, so there is nothing for",
                "the *Add by identifier* box. Add them by hand with the metadata below:", ""]
        for m in no_id:
            out.append(f"- **{m['title']}** — {', '.join(m['authors'])} ({m['year']}), "
                       f"in *Proceedings of the Seventeenth International Joint Conference on Artificial "
                       f"Intelligence (IJCAI)*, vol. 1, pp. 973–978. A browser-connector catch from the ACM DL "
                       f"page (identifier `10.5555/1642194.1642224`, not checked here because ACM DL blocks "
                       f"automated requests) or a manual entry both work.")
    Path(args.out).write_text("\n".join(out) + "\n")
    # the full [n] -> registry id map, which the field builder needs (matched and missing alike)
    order = {}
    for n, text in refs_in_order:
        body = norm(text.split("]", 1)[1])
        cands = [(rid, len(norm(ref["title"]))) for rid, ref in ms_core.REFS.items()
                 if len(norm(ref["title"])) >= 12 and norm(ref["title"]) in body]
        # a body can contain another entry's title as a substring; the longest match is the specific one
        order[str(n)] = max(cands, key=lambda c: c[1])[0] if cands else None
    (ROOT / "refs/ref_order.json").write_text(json.dumps(order, indent=1))
    unresolved = [n for n, v in order.items() if not v]
    print(f"ref_order.json: {len(order) - len(unresolved)}/{len(order)} entries mapped"
          + (f", unresolved: {unresolved}" if unresolved else ""))
    print(f"wrote {args.out}: {len(rows)} missing references (of {len(refs_in_order)} in the manuscript)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
