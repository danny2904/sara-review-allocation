#!/usr/bin/env python3
"""Insert the author/affiliation block of the title page into the manuscript (Josh 2026-12-30).

The block is copied verbatim from submission/title_page.docx (paragraphs 1-6: authors, affiliations a/b/c,
corresponding-author line) and placed directly after the title paragraph. Idempotent: skips if the author
line is already present.

Usage: python3 scripts/insert_affiliation_block.py <manuscript.docx> [title_page.docx]
"""
import sys
from copy import deepcopy
from pathlib import Path

import docx

HERE = Path(__file__).resolve().parent.parent
MARK = "Thanh Le"


def main():
    target = Path(sys.argv[1])
    tp_path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "submission" / "title_page.docx"
    d = docx.Document(str(target))
    if any(p.text.startswith(MARK) for p in d.paragraphs[:12]):
        print("author block already present in", target)
        return
    tp = docx.Document(str(tp_path))
    block = [tp.paragraphs[i]._p for i in range(1, 7)]
    anchor = d.paragraphs[0]._p  # the title paragraph
    for src in block:
        new = deepcopy(src)
        anchor.addnext(new)
        anchor = new
    d.save(str(target))
    print("inserted author block into", target, "(paragraphs now", len(d.paragraphs), ")")


if __name__ == "__main__":
    main()
