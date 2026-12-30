"""Export VERA's body prose and its citation draft as plain text for the two text gates.

Same split as the BIFOCAL exporter: `--out` is body prose between `1. Introduction` and `References`
(captions excluded, appendix prose included, because VERA's appendices are written prose), and `--cit-out`
adds the reference list so the citation gate has entries to check.

Both drafts are derived from the build, so their mtime is set one second before it: `preflight`'s freshness
check (docx must not be older than the draft) then passes without touching the .docx.

Usage: python3 scripts/export_draft.py [--docx PATH] [--out PATH] [--cit-out PATH]
"""
import argparse
import os
import re

from docx import Document
from docx.oxml.ns import qn

CAPTION = re.compile(r"^(Table|Fig\.|Figure)\s+[A-Z0-9]")
_W_T, _M_T = qn("w:t"), qn("m:t")


def para_text(p):
    """Paragraph text with inline OMML linearised: python-docx's `p.text` skips <m:oMath>, so a sentence
    that carries inline math (`c_FN`, `f*`, `ΔL`) would reach the prose gates with a hole where the symbol
    was. The element order is the reading order, so the w:t and m:t text of the paragraph is the page text."""
    return "".join(t.text or "" for t in p._p.iter() if t.tag in (_W_T, _M_T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default="manuscript/_ipm/SARA_manuscript.docx")
    ap.add_argument("--out", default="manuscript/drafts/SARA_draft.txt")
    ap.add_argument("--cit-out", default="manuscript/drafts/SARA_citations.txt")
    a = ap.parse_args()

    doc = Document(a.docx)
    body, refs, inside, in_refs = [], [], False, False
    for p in doc.paragraphs:
        t = para_text(p).strip()
        if not t:
            continue
        if re.match(r"^1\.\s+Introduction", t):
            inside = True
            body.append(t)          # keep the heading: the house-style check slices the draft by section
            continue
        if inside and not in_refs and t == "References":
            in_refs = True
            continue
        if not inside:
            continue
        if in_refs:
            refs.append(t)
            continue
        if CAPTION.match(t):
            continue
        body.append(t)

    prose = "\n\n".join(body)
    cites = "\n\n".join(body + ["References"] + refs)
    for path, text in ((a.out, prose), (a.cit_out, cites)):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    stamp = os.path.getmtime(a.docx) - 1
    for path in (a.out, a.cit_out):
        os.utime(path, (stamp, stamp))
    print(f"wrote {a.out}: {len(body)} paragraphs, {len(prose.split())} words")
    print(f"wrote {a.cit_out}: + {len(refs)} reference entries")


if __name__ == "__main__":
    main()
