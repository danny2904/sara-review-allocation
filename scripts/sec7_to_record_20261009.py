#!/usr/bin/env python3
"""Rewrite section 7 of the record as prose: retarget its paragraphs and retag their styles.

The record's section 7 carries the lead paragraph plus seven bullet paragraphs; the rebuild has the
lead plus five prose paragraphs. Paragraphs are rewritten in place (run-level, field-safe) and the
surplus bullet paragraphs are removed.
"""
import sys, zipfile
from pathlib import Path
import docx

D = Path('/Users/le/Library/CloudStorage/GoogleDrive-dannythanhfore@gmail.com/Drive của tôi/'
         'Tài liệu/Documents/Hoc tap/Speech and Language Processing/ts/vera/VERA_manuscript.docx')
BUILD = Path('vera_s7b.docx')
HEAD = '7. Limitations'
TAIL = '8. Conclusion'


def section(doc):
    ps = doc.paragraphs
    i = next(k for k, p in enumerate(ps) if p.text.startswith(HEAD))
    j = next(k for k, p in enumerate(ps) if k > i and p.text.startswith(TAIL))
    return ps, [p for p in ps[i + 1:j] if p.text.strip()]


def set_para(p, flat):
    t = p.text
    pos, spans = 0, []
    for r in p.runs:
        if not r.text:
            spans.append((r, pos))
            continue
        at = t.find(r.text, pos)
        if at < 0:
            raise SystemExit(f'run not found: {r.text[:40]!r}')
        spans.append((r, at))
        pos = at + len(r.text)
    live = [s for s in spans if s[0].text]
    for r, at in spans:
        if not r.text:
            continue
        if (r, at) == live[-1]:
            r.text = flat[at:]
        else:
            nxt = min((s[1] for s in live if s[1] > at), default=len(t))
            r.text = flat[at:at + (nxt - at)]


rec = docx.Document(D)
_, olds = section(rec)
_, news = section(docx.Document(BUILD))
print(f'record paragraphs: {len(olds)}  rebuild paragraphs: {len(news)}')
print('record styles:', sorted({p.style.name for p in olds}))
for p, np in zip(olds, news):
    set_para(p, np.text)
    if p.style.name != 'Normal':
        p.style = rec.styles['Normal']
for p in olds[len(news):]:
    p._element.getparent().remove(p._element)
print('paragraphs now:', len(section(rec)[1]))
fields = rec.element.xml.count('ADDIN ZOTERO_ITEM')
if '--apply' in sys.argv:
    rec.save(D)
    x = zipfile.ZipFile(D).read('word/document.xml').decode('utf-8')
    print('saved; ITEM', x.count('ADDIN ZOTERO_ITEM'), 'BIBL', x.count('ADDIN ZOTERO_BIBL'),
          '(was', fields, ') | paragraphs', len(docx.Document(D).paragraphs))
