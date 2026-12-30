#!/usr/bin/env python3
"""Make VERA's citations dynamic: every `[n]` site becomes an ADDIN ZOTERO_ITEM CSL_CITATION field.

Adapted from the CAPRA tool (`~/projects/selective-parity/tools/build_zotero_fields.py`), which resolves
author-date sites; VERA cites numerically, so a site is `[n]` / `[n, m]` and the items come straight from

    refs/ref_order.json     "[n]" -> registry id  (the manuscript's own first-appearance numbering)
    refs/zotero_match_report.json   registry id -> Zotero item key

instead of a fuzzy title match. The library stays READ-ONLY: the tool only reads a copy of zotero.sqlite.

Two things it will not do:
  * convert the reference list's own `[n]` labels (they are inside the bibliography, not citations);
  * wrap the bibliography in a ZOTERO_BIBL field unless EVERY citation site converted, because a refresh
    regenerates the list from the citation fields alone and would drop the references that stayed static.

    cp ~/Zotero/zotero.sqlite /tmp/zot.sqlite
    python3 scripts/build_zotero_fields.py --docx in.docx --sqlite /tmp/zot.sqlite --out out.docx
    # ... review the dry run, then add --apply [--bibl]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import string
import sqlite3
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_RE = re.compile(r"<w:r(?: [^>]*)?>(?:<w:rPr>.*?</w:rPr>)?<w:t(?: [^>]*)?>.*?</w:t></w:r>", re.S)
T_RE = re.compile(r"<w:t(?: [^>]*)?>(.*?)</w:t>", re.S)
OMATH_RE = re.compile(r"<m:oMath[ >]")
SITE_RE = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
TYPE_MAP = {
    "journalArticle": "article-journal", "conferencePaper": "paper-conference", "bookSection": "chapter",
    "book": "book", "report": "report", "thesis": "thesis", "preprint": "article", "manuscript": "manuscript",
    "webpage": "webpage", "dataset": "dataset", "software": "software", "patent": "patent",
    "magazineArticle": "article-magazine", "newspaperArticle": "article-newspaper",
    "encyclopediaArticle": "entry-encyclopedia", "presentation": "speech", "standard": "standard",
    "blogPost": "post-weblog", "forumPost": "post", "letter": "personal_communication",
    "interview": "interview", "videoRecording": "motion_picture",
}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_library(sqlite: str) -> dict:
    con = sqlite3.connect(sqlite)
    cur = con.cursor()
    deleted = {r[0] for r in cur.execute("SELECT itemID FROM deletedItems")}
    items: dict = {}
    for iid, key, type_ in cur.execute(
            "SELECT i.itemID, i.key, t.typeName FROM items i JOIN itemTypes t ON t.itemTypeID=i.itemTypeID"):
        if iid not in deleted:
            items[iid] = {"key": key, "type": type_, "fields": {}, "creators": []}
    for iid, field, value in cur.execute(
            "SELECT d.itemID, f.fieldName, v.value FROM itemData d JOIN fields f ON f.fieldID=d.fieldID "
            "JOIN itemDataValues v ON v.valueID=d.valueID"):
        if iid in items:
            items[iid]["fields"][field] = value
    for iid, last, first in cur.execute(
            "SELECT c.itemID, cr.lastName, cr.firstName FROM itemCreators c "
            "JOIN creators cr ON cr.creatorID=c.creatorID ORDER BY c.itemID, c.orderIndex"):
        if iid in items:
            items[iid]["creators"].append({"family": last or "", "given": first or ""})
    con.close()
    return items


def csl_item(it: dict, user_id: str) -> dict:
    f = it["fields"]

    def container():
        for k in ("publicationTitle", "proceedingsTitle", "bookTitle", "conferenceName", "websiteTitle"):
            if f.get(k):
                return f[k]
        return None

    d = {"type": TYPE_MAP.get(it["type"], "article"), "title": f.get("title", "")}
    if f.get("citationKey"):
        d["citation-key"] = f["citationKey"]
    for src, dst in (("publicationTitle", "container-title"), ("proceedingsTitle", "container-title"),
                     ("bookTitle", "container-title"), ("conferenceName", "event-title"), ("DOI", "DOI"),
                     ("url", "URL"), ("volume", "volume"), ("issue", "issue"), ("pages", "page"),
                     ("publisher", "publisher"), ("place", "publisher-place"), ("language", "language"),
                     ("abstractNote", "abstract")):
        if f.get(src):
            d[dst] = f[src]
    if it["creators"]:
        d["author"] = [{"family": c["family"], "given": c["given"]} if c["family"] else {"literal": c["given"]}
                      for c in it["creators"]]
    m = re.search(r"(\d{4})", f.get("date", "") or "")
    if m:
        d["issued"] = {"date-parts": [[int(m.group(1))]]}
    if container():
        d.setdefault("container-title", container())
    return d


def field_xml(citation_id: str, items: list[dict], visible: str, user_id: str) -> str:
    cs = {"citationID": citation_id,
          "properties": {"formattedCitation": visible, "plainCitation": visible, "noteIndex": 0},
          "citationItems": [{"uris": [f"http://zotero.org/users/{user_id}/items/{it['key']}"],
                             "itemData": csl_item(it, user_id)} for it in items],
          "schema": "https://github.com/citation-style-language/schema/raw/master/csl-citation.json"}
    instr = " ADDIN ZOTERO_ITEM CSL_CITATION " + json.dumps(cs, ensure_ascii=False, separators=(",", ":")) + " "
    return ('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve">{esc(instr)}</w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:t xml:space="preserve">{esc(visible)}</w:t></w:r>'
            '<w:r><w:fldChar w:fldCharType="end"/></w:r>')


def wrap_bibliography(xml: str, author_date: bool = False) -> tuple[str, int]:
    paras = list(re.finditer(r"<w:p[ >].*?</w:p>", xml, re.S))
    texts = []
    for m in paras:
        t = "".join(T_RE.findall(m.group(0)))
        texts.append(t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").strip())
    heads = [i for i, t in enumerate(texts) if t == "References"]
    if not heads:
        return xml, 0
    head = heads[-1]
    # outline gate 16/12/2026: References now sits BEFORE the appendix, so the entry scan stops at the
    # first appendix heading instead of running to the end of the document (it counted 57 for 49 refs).
    entries = []
    for i in range(head + 1, len(paras)):
        if re.match(r"(?i)^appendix\b", texts[i]):
            break
        if texts[i].startswith("[") or (author_date and texts[i].strip()):
            entries.append(i)
    if not entries:
        return xml, 0
    bibl = ' ADDIN ZOTERO_BIBL {"uncited":[],"omitted":[],"custom":[]} CSL_BIBLIOGRAPHY '
    open_runs = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                 f'<w:r><w:instrText xml:space="preserve">{esc(bibl)}</w:instrText></w:r>'
                 '<w:r><w:fldChar w:fldCharType="separate"/></w:r>')
    close_run = '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
    last, first = paras[entries[-1]], paras[entries[0]]
    xml = xml[:last.end() - len("</w:p>")] + close_run + xml[last.end() - len("</w:p>"):]
    m_first = re.match(r"<w:p[^>]*>", first.group(0))
    xml = xml[:first.start() + m_first.end()] + open_runs + xml[first.start() + m_first.end():]
    return xml, len(entries)



def _custom_props_xml(style_url: str, locale: str = "en-US") -> str:
    from xml.sax.saxutils import escape as _esc
    sid = "".join(random.choice(string.ascii_letters) for _ in range(8))
    data = ('<data data-version="3" zotero-version="10.0.9">'
            '<session id="%s"/>'
            '<style id="%s" locale="%s" hasBibliography="1" bibliographyStyleHasBeenSet="1"/>'
            '<prefs><pref name="fieldType" value="Field"/>'
            '<pref name="automaticJournalAbbreviations" value="true"/></prefs></data>'
            % (sid, style_url, locale))
    chunks = [data[i:i + 250] for i in range(0, len(data), 250)]
    props = "".join(
        '<property fmtid="{D5CDD505-2E9C-101B-9397-08002B2CF9AE}" pid="%d" name="ZOTERO_PREF_%d">'
        '<vt:lpwstr>%s</vt:lpwstr></property>' % (i + 2, i + 1, _esc(chunk))
        for i, chunk in enumerate(chunks))
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/custom-properties"'
            ' xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
            '%s</Properties>' % props)


def inject_prefs(path: str, style_url: str) -> None:
    """Set ZOTERO_PREF_* so a Refresh formats with the target CSL style, not whatever Zotero has open."""
    import os as _os
    tmp = path + ".tmpz"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            if item.filename == "docProps/custom.xml":
                continue
            data = src.read(item.filename)
            if item.filename == "[Content_Types].xml":
                text = data.decode("utf-8")
                if "docProps/custom.xml" not in text:
                    text = text.replace("</Types>",
                        '<Override PartName="/docProps/custom.xml" ContentType="application/vnd.openxmlformats-'
                        'officedocument.custom-properties+xml"/></Types>')
                data = text.encode("utf-8")
            elif item.filename == "_rels/.rels":
                text = data.decode("utf-8")
                if "custom-properties" not in text:
                    text = text.replace("</Relationships>",
                        '<Relationship Id="rIdZoteroPrefs" Type="http://schemas.openxmlformats.org/officeDocument/'
                        '2006/relationships/custom-properties" Target="docProps/custom.xml"/></Relationships>')
                data = text.encode("utf-8")
            dst.writestr(item, data)
        dst.writestr("docProps/custom.xml", _custom_props_xml(style_url))
    _os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    ap.add_argument("--sqlite", default="/tmp/zot.sqlite")
    ap.add_argument("--out", required=True)
    ap.add_argument("--user-id", default="14485647")
    ap.add_argument("--bibl", action="store_true")
    ap.add_argument("--author-date", dest="author_date", action="store_true",
                    help="IP&M CSL: in-text clusters are author-date sites listed in refs/author_date_sites.json")
    ap.add_argument("--style", default="http://www.zotero.org/styles/information-processing-and-management")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--report", default=str(ROOT / "refs/zotero_build_report.json"))
    args = ap.parse_args()

    order = json.loads((ROOT / "refs/ref_order.json").read_text())          # "[n]" -> registry id
    site_map = {}
    if args.author_date:
        site_map = json.loads((ROOT / "refs/author_date_sites.json").read_text(encoding="utf-8"))
    match = json.loads((ROOT / "refs/zotero_match_report.json").read_text())
    key_of = {m["id"]: m["zotero_key"] for m in match["matched"] if m.get("zotero_key")}
    lib = load_library(args.sqlite)
    by_key = {it["key"]: it for it in lib.values()}

    z = zipfile.ZipFile(args.docx)
    names = z.namelist()
    xml = z.read("word/document.xml").decode("utf-8")
    data = {n: z.read(n) for n in names}
    z.close()

    paras = list(re.finditer(r"<w:p[ >].*?</w:p>", xml, re.S))
    # paragraph indices that belong to the reference list (their [n] labels are bibliography labels)
    ptexts = []
    for m in paras:
        t = "".join(T_RE.findall(m.group(0))).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        ptexts.append(t)
    ref_head = max((i for i, t in enumerate(ptexts) if t.strip() == "References"), default=-1)
    # the bibliography is the block right under the References heading and STOPS at the next heading: the
    # appendices come after it in this manuscript, and a citation inside an appendix is still a citation
    # (treating every paragraph after "References" as a bibliography entry left Appendix Q's Wulczyn et al.
    # citation as static text while every other site became a field).
    ref_end = len(paras)
    if ref_head >= 0:
        for _i in range(ref_head + 1, len(paras)):
            _st = re.search(r'<w:pStyle w:val="(Heading|Title)', paras[_i].group(0))
            if _st or ptexts[_i].strip().startswith("Appendix"):
                ref_end = _i
                break
    ref_paras = set(range(ref_head + 1, ref_end)) if ref_head >= 0 else set()

    converted, skipped, edits = 0, [], []
    for pi, pm in enumerate(paras):
        if pi in ref_paras:
            continue
        pxml = pm.group(0)
        runs = list(RUN_RE.finditer(pxml))
        if not runs:
            continue
        text, spans = "", []
        for m in runs:
            t = "".join(T_RE.findall(m.group(0))).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
            spans.append((len(text), len(text) + len(t), m))
            text += t
        per_run: dict = {}
        sites = []
        if args.author_date:
            found = []
            for tok, ids_t in site_map.items():
                for mm in re.finditer(re.escape(tok), text):
                    found.append((mm.start(), mm.end(), tok, ids_t))
            found.sort(key=lambda t: (t[0], -t[1]))
            last_end = -1
            for st, en, tok, ids_t in found:
                if st < last_end:
                    skipped.append({"site": tok, "why": "overlapping author-date site",
                                    "context": text[max(0, st - 60):en + 40]})
                    continue
                last_end = en
                sites.append((st, en, tok, ids_t))
        else:
            for sm in SITE_RE.finditer(text):
                nums = [n.strip() for n in sm.group(1).split(",")]
                ids = [order.get(n) for n in nums]
                if any(i is None for i in ids):
                    skipped.append({"site": sm.group(0), "why": f"no registry id for {nums}",
                                    "context": text[max(0, sm.start() - 60):sm.end() + 40]})
                    continue
                sites.append((sm.start(), sm.end(), sm.group(0), ids))
        for start, end, visible, ids in sites:
            keys = [key_of.get(i) for i in ids]
            if any(k is None for k in keys):
                skipped.append({"site": visible, "why": f"not in the library: {[i for i, k in zip(ids, keys) if k is None]}",
                                "context": text[max(0, start - 60):end + 40]})
                continue
            items = [by_key[k] for k in keys]
            first = next((i for i, (a, b, _) in enumerate(spans) if a <= start < b), None)
            last = next((i for i, (a, b, _) in enumerate(spans) if a < end <= b), None)
            if first is None or last is None or first != last:
                skipped.append({"site": visible, "why": "site spans several runs",
                                "context": text[max(0, start - 60):end + 40]})
                continue
            if OMATH_RE.search(spans[first][2].group(0)):
                skipped.append({"site": visible, "why": "run holds an equation"})
                continue
            if len(T_RE.findall(spans[first][2].group(0))) != 1:
                skipped.append({"site": visible, "why": "run holds several text nodes"})
                continue
            fld = field_xml("".join(random.choices(string.ascii_letters + string.digits, k=8)), items,
                            visible, args.user_id)
            per_run.setdefault(first, []).append((start - spans[first][0], end - spans[first][0], fld))
            converted += 1

        for run_i, sited in per_run.items():
            a, b, m = spans[run_i]
            raw = m.group(0)
            inner = (T_RE.search(raw).group(1).replace("&lt;", "<").replace("&gt;", ">")
                     .replace("&amp;", "&"))
            rpr = re.search(r"<w:rPr>.*?</w:rPr>", raw, re.S)
            rpr = rpr.group(0) if rpr else ""
            tattrs = re.search(r"<w:t([^>]*)>", raw).group(1)
            if "xml:space" not in tattrs:
                tattrs += ' xml:space="preserve"'

            def run_of(txt):
                return f'<w:r>{rpr}<w:t{tattrs}>{esc(txt)}</w:t></w:r>' if txt else ""

            pieces, cursor = "", 0
            for s, e, fld in sorted(sited):
                pieces += run_of(inner[cursor:s]) + fld
                cursor = e
            pieces += run_of(inner[cursor:])
            edits.append((pm.start() + m.start(), pm.start() + m.end(), pieces, len(sited)))

    print(f"citation sites converted: {converted} | left static: {len(skipped)}")
    for s in skipped[:25]:
        print("   skip:", s.get("why"), "|", (s.get("context") or s.get("site", ""))[:90])
    if not args.apply:
        print("\nDRY RUN: nothing written. Re-run with --apply (and --bibl once every site converted).")
        json.dump({"converted": converted, "skipped": skipped, "dry_run": True},
                  open(args.report, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        return 0

    for start, end, new_run, _ in sorted(edits, key=lambda e: -e[0]):
        xml = xml[:start] + new_run + xml[end:]

    if args.bibl:
        if skipped:
            sys.exit(f"REFUSING the bibliography wrap: {len(skipped)} site(s) stayed static, so a refresh "
                     f"would drop their references. First: {skipped[0]}")
        xml, n_ent = wrap_bibliography(xml, args.author_date)
        expected = len({k for ks in site_map.values() for k in ks}) if args.author_date else len(order)
        if n_ent != expected:
            sys.exit(f"REFUSING the bibliography wrap: wrapped {n_ent} paragraphs, manuscript has {expected} refs")
        print(f"  bibliography: {n_ent} entries wrapped in one ZOTERO_BIBL field")

    data["word/document.xml"] = xml.encode("utf-8")
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zo:
        for n in names:
            zo.writestr(n, data[n])

    inject_prefs(args.out, args.style)
    import xml.etree.ElementTree as ET
    ET.fromstring(xml)
    out_xml = zipfile.ZipFile(args.out).read("word/document.xml").decode("utf-8")
    print(f"out {args.out}\n  md5 {md5(args.docx)} -> {md5(args.out)}")
    print(f"  CSL_CITATION fields: {out_xml.count('ADDIN ZOTERO_ITEM CSL_CITATION')} | "
          f"BIBL fields: {out_xml.count('ADDIN ZOTERO_BIBL')}")
    print(f"  fldChar runs: {out_xml.count('w:fldChar')} (expect 3 per field)")
    print(f"  oMath: {xml.count('<m:oMath')} (docx had {zipfile.ZipFile(args.docx).read('word/document.xml').decode('utf-8').count('<m:oMath')})")
    from docx import Document
    before = [p.text for p in Document(args.docx).paragraphs]
    after = [p.text for p in Document(args.out).paragraphs]
    diff = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    print(f"  paragraphs whose text changed: {len(diff)} (expected 0)")
    for i in diff[:5]:
        print(f"    para {i}: {before[i][:60]!r} -> {after[i][:60]!r}")
    json.dump({"converted": converted, "skipped": skipped, "bibl": bool(args.bibl)},
              open(args.report, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("report ->", args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
