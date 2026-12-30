#!/usr/bin/env python3
"""Show what a hand-edited .docx changed vs the built .docx and locate the source string.

Josh hand-edits the built manuscript .docx in Word; rebuilds come from the content
modules, so his edits are lost unless they are back-ported into the module that emits
that text. This script (read-only) prints, for every changed paragraph:
  - the paragraph index, the old and the new text,
  - the manuscript/*.py file and line that carries an anchor of the OLD text, so the
    edit can be applied at that source line and a rebuild keeps it.

Run:  python3 scripts/backport_docx_edits.py [--edited PATH] [--ref PATH]
Default: edit is manuscript/_ipm/SARA_manuscript.docx, reference is the kit copy
         submission_kit_20261223/01_SARA_manuscript.docx.
"""
from __future__ import annotations

import argparse
import difflib
import pathlib
import re

import docx

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAN = ROOT / "manuscript"


def paras(path: pathlib.Path) -> list[str]:
    return [p.text for p in docx.Document(str(path)).paragraphs]


def cells(path: pathlib.Path) -> list[str]:
    d = docx.Document(str(path))
    return [c.text for t in d.tables for r in t.rows for c in r.cells]


def source_files() -> dict[str, str]:
    out = {}
    for p in sorted(MAN.glob("*.py")):
        out[p.name] = p.read_text(errors="ignore")
    return out


def locate(anchor: str, src: dict[str, str]) -> list[str]:
    """Where does this literal text live in the content modules?"""
    hits = []
    a = anchor.strip()
    for name, text in src.items():
        i = text.find(a)
        if i >= 0:
            line = text.count("\n", 0, i) + 1
            hits.append(f"{name}:{line}")
    return hits


def probe(old: str, new: str, src: dict[str, str]) -> None:
    """Try progressively shorter anchors of `old` until something is found."""
    if not old.strip():
        return
    cands = [old[:120], old[-120:], old[:60], old[-60:]]
    # a middle slice too, in case both ends sit in f-string expressions
    mid = max(0, len(old) // 2 - 40)
    cands.append(old[mid:mid + 60])
    for a in cands:
        a = a.strip()
        if len(a) < 18:
            continue
        h = locate(a, src)
        if h:
            print(f"    source: {', '.join(h)}   (anchor: {a[:70]!r})")
            return
    # last resort: any 25-char window of the old text that is unique in one file
    words = old.split()
    for i in range(0, max(1, len(words) - 3)):
        w = " ".join(words[i:i + 4])
        if len(w) < 20:
            continue
        h = locate(w, src)
        if len(h) == 1:
            print(f"    source (weak): {h[0]}   (anchor: {w!r})")
            return
    print("    source: NOT FOUND as a literal (built by f-string/pass transform; grep by hand)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edited", default=str(MAN / "_ipm" / "SARA_manuscript.docx"))
    ap.add_argument("--ref", default=str(ROOT / "submission" / "submission_kit_20261223"
                                          / "01_SARA_manuscript.docx"))
    args = ap.parse_args()
    e, r = pathlib.Path(args.edited), pathlib.Path(args.ref)
    if e.read_bytes() == r.read_bytes():
        print("edited and reference are byte-identical - nothing to back-port")
        return

    a, b = paras(r), paras(e)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    src = source_files()
    n = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        n += 1
        print(f"\n[{n}] {tag.upper()} ref[{i1}:{i2}] -> edit[{j1}:{j2}]")
        old = [x for x in a[i1:i2] if x.strip()]
        new = [x for x in b[j1:j2] if x.strip()]
        if tag == "replace" and len(old) == len(new):
            for k, (o, w) in enumerate(zip(old, new)):
                print(f"  --- old [{i1 + k}]\n  {o}")
                print(f"  +++ new [{j1 + k}]\n  {w}")
                probe(o, w, src)
        else:
            for o in old:
                print(f"  --- old\n  {o}")
            for w in new:
                print(f"  +++ new\n  {w}")
            for o in old:
                probe(o, "", src)

    # table cells (secondary: no source map, just show)
    ca, cb = cells(r), cells(e)
    if ca != cb:
        print("\n--- table cells differ")
        for i, (x, y) in enumerate(zip(ca, cb)):
            if x != y:
                print(f"  cell {i}: {x!r} -> {y!r}")

    if n == 0 and ca == cb:
        print("paragraph text identical; only packaging/metadata differs")
    print(f"\n{n} paragraph block(s) changed")


if __name__ == "__main__":
    main()
