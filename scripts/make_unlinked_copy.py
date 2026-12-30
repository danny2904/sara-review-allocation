#!/usr/bin/env python3
"""Make the unlinked submission copy: every Zotero/Word field (CSL_CITATION, ZOTERO_BIBL, page fields,
anything else) becomes static text; equations, tables, formatting and layout are untouched.

The working manuscript keeps its field codes. The output file is a separate file:
`01_SARA_manuscript_submission_unlinked.docx` (IP&M Guide: remove reference-manager field codes at upload).
"""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _strip(src: Path, dst: Path) -> tuple[int, int]:
    zin = zipfile.ZipFile(src)
    items = zin.infolist()
    out = {}
    n_fld = n_instr = 0
    for it in items:
        data = zin.read(it.filename)
        if it.filename == "word/document.xml":
            root = etree.fromstring(data)
            for el in list(root.iter("{%s}fldChar" % W)):
                n_fld += 1
                parent = el.getparent()
                parent.remove(el)
            for el in list(root.iter("{%s}instrText" % W)):
                n_instr += 1
                parent = el.getparent()
                parent.remove(el)
            # drop runs that are now empty (their rPr carries no text)
            for r in list(root.iter("{%s}r" % W)):
                kids = [k for k in r if etree.QName(k).localname not in ("rPr", "lastRenderedPageBreak", "endnoteReference",
                                                                      "footnoteReference")]
                if not kids:
                    r.getparent().remove(r)
            data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
        out[it.filename] = data
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in items:
            zout.writestr(it.filename, out[it.filename])
    return n_fld, n_instr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default="manuscript/_ipm/SARA_manuscript.docx")
    ap.add_argument("--out", dest="dst", default="submission/01_SARA_manuscript_submission_unlinked.docx")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    nf, ni = _strip(src, dst)
    print(f"wrote {dst}: removed {nf} fldChar and {ni} instrText elements")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
