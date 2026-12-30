#!/usr/bin/env python3
"""VERA humanize pass: sweep the em dashes out of the prose (and the Table 1 label cells).

Two artefacts stay in sync:
  A) the manuscript of record on Drive  (edited in place, run-level, Zotero fields untouched)
  B) the content modules in ~/projects/vera/manuscript (so a rebuild reproduces the same prose)

Decisions (dash index within each module file -> replacement for the 3-char window " - "):
  ", "  comma      "; "  semicolon   ": "  colon / label separator   " (" + ") "  parentheses
Kept: module docstrings, table-cell placeholders " - " (a data marker for "not reported"),
and the en dash in the title (value-evidence).
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import docx

DRIVE = Path('/Users/le/Library/CloudStorage/GoogleDrive-dannythanhfore@gmail.com/Drive của tôi/'
             'Tài liệu/Documents/Hoc tap/Speech and Language Processing/ts/vera/VERA_manuscript.docx')
REPO = Path('/Users/le/projects/vera/manuscript')
EM = '\u2014'

# ---- decisions, one entry per prose dash, in manuscript order -------------------------
SPEC = {
    'content_part1_2.py': {
        1: ' (', 2: ') ', 3: ' (', 4: ') ', 5: ' (', 6: ') ', 7: '; ',
        8: ' (', 9: ') ', 10: ', ', 11: ', ', 12: ' (', 13: ') ', 14: ' (', 15: ') ',
        16: ', ', 17: ', ', 18: ', ', 19: ' (', 20: ') ', 21: ': ', 22: ' (', 23: ') ',
        24: ' (', 25: ') ', 26: ', ', 27: ', ', 28: ' (', 29: ') ',
        30: ': ', 31: ': ', 32: ': ', 33: ': ', 34: ': ', 35: ': ', 36: ': ', 37: ': ',
        38: ': ', 39: ': ', 40: ': ', 41: ': ', 42: ': ',          # Table 1 label cells
        43: ' (', 44: ') ',
    },
    'content_part3.py': {
        2: ' (', 3: ') ', 4: ' (', 5: ') ', 6: ' (', 7: ') ', 8: ': ', 9: ', ',
        10: ': ', 11: ': ', 12: ': ', 13: ': ',
    },
    'content_part4_5.py': {
        11: ', ', 12: ', ', 18: ': ', 19: ', ', 20: ' (', 21: ') ', 22: ', ', 23: ', ',
        24: ' (', 25: ') ', 26: ': ', 27: ' (', 28: ') ', 29: ', ', 30: ', ',
        31: ' (', 32: ') ', 33: ', ', 34: ', ', 35: ', ', 36: ', ', 37: ', ', 38: ', ',
        39: ' (', 40: ') ', 41: ', ', 42: ', ', 43: ': ', 44: ', ', 45: ', ',
    },
    'content_part6_8.py': {
        1: ', ', 2: ', ', 3: ', ', 4: ', ', 5: ' (', 6: ') ', 7: ' (', 8: ') ',
        9: ': ', 10: ' (', 11: ') ', 12: ', ', 13: ', ', 14: ', ', 15: ', ', 16: ': ',
        17: ' (', 18: ') ', 19: '; ', 20: ', ', 21: ', ', 22: ' (', 23: ') ',
    },
}
# dashes that must NOT be touched (docstrings; placeholder cells whose dash means "not reported")
SKIP = {
    'content_part1_2.py': {0},
    'content_part3.py': {0, 1},
    'content_part4_5.py': {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17},
    'content_part6_8.py': {0},
}
ORDER = ['content_part1_2.py', 'content_part3.py', 'content_part4_5.py', 'content_part6_8.py']
# Table 1's label cells are not body paragraphs; they get their own pass ("Yes - x" -> "Yes: x").
TABLE_CELLS = {'content_part1_2.py': set(range(30, 43))}

PROSE_STYLES = ('Normal', 'List Bullet')


def new_list() -> list[str]:
    """The replacements for the dashes that live in body prose, in manuscript order."""
    out = []
    for f in ORDER:
        for i in sorted(SPEC[f]):
            if i in SKIP[f] or i in TABLE_CELLS.get(f, ()):
                continue
            out.append(SPEC[f][i])
    return out


# ---- B) content modules ---------------------------------------------------------------
def edit_modules(dry: bool) -> None:
    for f in ORDER:
        path = REPO / f
        src = path.read_text(encoding='utf-8')
        offs = [m.start() for m in re.finditer(EM, src)]
        total = len(offs)
        planned = [i for i in sorted(SPEC[f]) if i not in SKIP[f]]
        if sorted(set(planned) | SKIP[f]) != list(range(total)):
            bad = sorted(set(range(total)) - set(planned) - SKIP[f])
            raise SystemExit(f'{f}: {total} dashes but {len(planned)} planned and {len(SKIP[f])} skipped; '
                             f'unaccounted {bad}')
        out = src
        for i in sorted(planned, reverse=True):
            at = offs[i]
            win = out[at - 1:at + 2]
            new = SPEC[f][i]
            if win == f' {EM} ':
                out = out[:at - 1] + new + out[at + 2:]
            else:
                # the dash sits at a string-literal boundary: keep the quote/newline artifacts,
                # drop the rendered space before the dash, move the punctuation after the last word
                b = at - 1
                while b >= 0 and out[b] in ' \t\n"':
                    b -= 1
                gap = out[b + 1:at]
                if '"' not in gap:
                    raise SystemExit(f'{f}: dash #{i} has an unexpected neighbour {src[at-3:at+3]!r}')
                if not new.endswith(' '):
                    tail = out[at + 2:]                 # drop the rendered space after the dash
                    seg = new + ''.join(c for c in gap if c in '"\n')
                else:
                    tail = out[at + 1:]                 # the space after the dash supplies NEW's space
                    seg = new.rstrip() + ''.join(c for c in gap if c in '"\n')
                out = out[:b + 1] + seg + tail
        # a stray repeated sentence left by an earlier patch in part 4.3: the built text reads
        # "bit-reproducible. the ones analysed here. The estimator family is selected ..."
        if f == 'content_part4_5.py':
            out, n = re.subn(r'bit-reproducible\. "\n     "the ones analysed here\. "\n',
                             'bit-reproducible. "\n', out)
            if n != 1:
                raise SystemExit(f'{f}: duplicate-fragment fix matched {n} times')
        # title case, as the manuscript of record has it (Josh, Word, 2026-10-09)
        out = out.replace('VERA: value\u2013evidence review allocation for content moderation under a '
                          'fixed human-review budget',
                          'VERA: Value\u2013Evidence Review Allocation For Content Moderation Under A '
                          'Fixed Human-Review Budget')
        if not dry:
            path.write_text(out, encoding='utf-8')
        n_left = out.count(EM)
        print(f'{f}: {total} -> {n_left} em dashes  (kept {sorted(SKIP[f])})')


# ---- A) manuscript of record ----------------------------------------------------------
def dash_paras(doc) -> list[tuple[int, int]]:
    hits = []
    for i, p in enumerate(doc.paragraphs):
        if p.style.name not in PROSE_STYLES or not p.text.strip():
            continue
        for m in re.finditer(EM, p.text):
            hits.append((i, m.start()))
    return hits


def edit_paragraph(p, offset: int, new: str) -> None:
    """Replace the 3-char window around a dash. Equal length keeps the run offsets valid."""
    flat = p.text
    if not (flat[offset] == EM and flat[offset - 1] == ' ' and flat[offset + 1] == ' '):
        raise SystemExit(f'unexpected window {flat[offset-3:offset+4]!r} in {flat[:60]!r}')
    new_flat = flat[:offset - 1] + new + flat[offset + 2:]
    # redistribute over the runs, tracking each run's slice by position (paragraph.text may carry
    # characters — e.g. inside a hyperlink — that p.runs does not expose)
    pos = 0
    for r in p.runs:
        t = r.text
        if not t:
            continue        # an empty run holds no visible text — it may carry a field's fldChar/instrText
        at = flat.find(t, pos)
        if at < 0:
            raise SystemExit(f'run text not found in paragraph: {t[:40]!r}')
        pos = at + len(t)
        r.text = new_flat[at:at + len(t)]


def edit_docx(dry: bool) -> None:
    doc = docx.Document(DRIVE)
    xml_before = doc.element.xml
    fields_before = xml_before.count('ADDIN ZOTERO_ITEM')
    hits = dash_paras(doc)
    news = new_list()
    if len(hits) != len(news):
        raise SystemExit(f'manuscript has {len(hits)} prose dashes, {len(news)} planned')
    # group by paragraph and edit back-to-front: the replacement is one character shorter than the
    # window, so earlier offsets in the same paragraph must be handled last
    by_para: dict[int, list[tuple[int, str]]] = {}
    for (pi, off), new in zip(hits, news):
        by_para.setdefault(pi, []).append((off, new))
    for pi, edits in by_para.items():
        for off, new in sorted(edits, reverse=True):
            edit_paragraph(doc.paragraphs[pi], off, new)
    # Table 1 label cells: "Yes - a hard budget" -> "Yes: a hard budget"
    cells = 0
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    if re.match(r'^(Yes|No|Partial) \u2014 ', p.text):
                        i = p.text.index(' ' + EM + ' ')
                        edit_paragraph(p, i + 1, ': ')
                        cells += 1
    left = [p.text for i, p in enumerate(doc.paragraphs)
            if p.style.name in PROSE_STYLES and EM in p.text]
    fields_after = doc.element.xml.count('ADDIN ZOTERO_ITEM')
    if fields_after != fields_before:
        raise SystemExit(f'REFUSING TO SAVE: Zotero fields {fields_before} -> {fields_after}')
    print(f'manuscript: {len(hits)} prose dashes replaced, {cells} table label cells relabelled, '
          f'{len(left)} prose dashes left, Zotero fields intact ({fields_after})')
    if not dry:
        doc.save(DRIVE)
        print(f'saved {DRIVE}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--only', choices=['docx', 'modules'])
    a = ap.parse_args()
    if a.only != 'modules':
        edit_docx(a.dry)
    if a.only != 'docx':
        edit_modules(a.dry)
