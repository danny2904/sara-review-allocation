#!/usr/bin/env python3
"""Presentation-only comparison: VERA manuscript (docx) vs IPM sample papers (txt extracts).

Counts and styles only — no content is compared.
"""
import re, sys, json
from pathlib import Path
import docx

SAMPLES = {
    'keywordbias(hate)': '103433_keywordbias_riunet.txt',
    'crowdfactcheck': '103792_crowdfactcheck_cwi.txt',
    'fairness_uam': '103115_fairness_uam.txt',
    'italianstereo': '103118_italianstereotypes.txt',
    'factchecking': '103219_factchecking_arxiv.txt',
    'useraware': '103450_useraware_arxiv.txt',
}
ROOT = Path('/Users/le/projects/selective-parity/notes/ipm_study')
VERA = Path('/Users/le/Library/CloudStorage/GoogleDrive-dannythanhfore@gmail.com/Drive của tôi/'
            'Tài liệu/Documents/Hoc tap/Speech and Language Processing/ts/vera/VERA_manuscript.docx')


def title_case_ratio(t):
    words = re.findall(r"[A-Za-z][A-Za-z'\-]+", t)
    if not words:
        return 0.0
    caps = sum(1 for w in words[1:] if w[0].isupper())
    return caps / max(1, len(words) - 1)


def heading_style(t):
    return 'Title Case' if title_case_ratio(t) > 0.6 else ('sentence case' if title_case_ratio(t) < 0.25 else 'mixed')


def feats_txt(name, path):
    raw = path.read_text(encoding='utf-8', errors='replace')
    t = re.sub(r'\s+', ' ', raw)
    # title: first 200 chars that look like a title line
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    title = lines[0] if lines else ''
    for l in lines[:12]:
        if 25 < len(l) < 200 and not l.lower().startswith(('information processing', 'contents lists', 'journal homepage', 'http')):
            title = l
            break
    heads = re.findall(r'(?m)^\s*(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][^\n]{2,70})$', raw)
    lvl1 = [h for h in heads if h[0].count('.') == 0]
    abst = re.search(r'(?is)\babstract\b(.{200,2500}?)(?:\bkeywords?\b|1\.\s*introduction)', t)
    kw = re.search(r'(?is)\bkeywords?\b[:,]?\s*(.{10,300}?)(?:\b1\.|\bintroduction\b|$)', t)
    return {
        'title': title[:90],
        'title words': len(title.split()),
        'title style': heading_style(title),
        'abstract words': len(abst.group(1).split()) if abst else None,
        'keywords': len([k for k in re.split(r'[;,]', kw.group(1)) if len(k.strip()) > 2]) if kw else None,
        'kw separator': ';' if kw and ';' in kw.group(1) else (',' if kw else None),
        'h1 count': len(lvl1),
        'h1 style': heading_style(' '.join(h[1] for h in lvl1)) if lvl1 else None,
        'h1 titles': ' | '.join(h[1] for h in lvl1)[:200],
        'back matter': ' | '.join(re.findall(r'(?i)\b(Credit authorship contribution statement|Declaration of [Cc]ompeting [Ii]nterest|Declaration of Competing Interest|Data availability|Acknowledg[ee]ments?|Appendix A)\b', t)[:6]),
        'table refs': len(set(re.findall(r'\bTables?\s+(\d{1,2})\b', t))),
        'fig refs': len(set(re.findall(r'\bFigs?\.?\s+(\d{1,2})\b', t))),
        'caption dash': 'Table N.' if re.search(r'\bTable\s+\d+\.\s', t) else ('Table N:' if re.search(r'\bTable\s+\d+:', t) else None),
        'fig form': 'Fig.' if re.search(r'\bFig\.\s*\d+', t) else ('Figure' if re.search(r'\bFigure\s+\d+', t) else None),
        'note: style': 'Note:' if re.search(r'\bNote:', t) else None,
        'Section refs': len(re.findall(r'\bSection\s+\d', t)),
        '§ refs': len(re.findall(r'§', t)),
        'Eq. label': 'Eq. (n)' if re.search(r'Eq\.\s*\(', t) else ('(n)' if re.search(r'\(\d{1,2}\)\s+[A-Z]', t) else None),
        'we per 1k': round(len(re.findall(r'\b(we|our|us)\b', t, re.I)) / max(1, len(t.split())) * 1000, 1),
        'bullets': len(re.findall(r'(?m)^\s*[•\u2022\-\u2013]\s+\S', raw)),
        'words (all text)': len(t.split()),
    }


def feats_docx(path):
    d = docx.Document(path)
    ps = d.paragraphs
    text = '\n'.join(p.text for p in ps)
    t = re.sub(r'\s+', ' ', text)
    heads = [(p.style.name, p.text) for p in ps if p.style.name in ('Heading 1', 'Heading 2', 'Heading 3')]
    h1 = [x[1] for x in heads if x[0] == 'Heading 1']
    title = ps[0].text
    abst = None
    for p in ps[:6]:
        if len(p.text.split()) > 120:
            abst = p.text
            break
    kwp = next((p.text for p in ps[:8] if p.text.lower().startswith('keywords')), '')
    cells = [c.text for tb in d.tables for r in tb.rows for c in r.cells]
    alltext = t + ' ' + ' '.join(cells)
    return {
        'title': title[:90], 'title words': len(title.split()), 'title style': heading_style(title),
        'abstract words': len(abst.split()) if abst else None,
        'keywords': len([k for k in kwp.split(':')[-1].split(';') if k.strip()]) if kwp else None,
        'kw separator': ';' if ';' in kwp else (',' if kwp else None),
        'h1 count': len(h1), 'h1 style': heading_style(' '.join(h.replace('7. ', '').replace('8. ', '') for h in h1)),
        'h1 titles': ' | '.join(h1)[:200],
        'back matter': ' | '.join(re.findall(r'(?i)\b(Credit authorship contribution statement|Declaration of [Cc]ompeting [Ii]nterest|Data availability|Acknowledg[ee]ments?|Appendix A)\b', alltext)[:6]),
        'table refs': len(d.tables),
        'fig refs': len(d.inline_shapes),
        'caption dash': 'Table N.' if re.search(r'\bTable\s+\d+\.\s', alltext) else ('Table N:' if re.search(r'\bTable\s+\d+:', alltext) else None),
        'fig form': 'Fig.' if re.search(r'\bFig\.\s*\d+', alltext) else ('Figure' if re.search(r'\bFigure\s+\d+', alltext) else None),
        'note: style': 'Note:' if re.search(r'\bNote:', alltext) else None,
        'Section refs': len(re.findall(r'\bSection\s+\d', alltext)),
        '§ refs': len(re.findall(r'§', alltext)),
        'Eq. label': 'Eq. (n)' if re.search(r'Eq\.\s*\(', alltext) else ('(n)' if re.search(r'\(\d{1,2}\)\s+[A-Z]', alltext) else None),
        'we per 1k': round(len(re.findall(r'\b(we|our|us)\b', alltext, re.I)) / max(1, len(alltext.split())) * 1000, 1),
        'bullets': sum(1 for p in ps if p.style.name == 'List Bullet'),
        'words (all text)': len(alltext.split()),
        'tables': len(d.tables), 'figures': len(d.inline_shapes),
        'h2/h3': f"{sum(1 for x in heads if x[0]=='Heading 2')}/{sum(1 for x in heads if x[0]=='Heading 3')}",
    }


rows = {'VERA (draft)': feats_docx(VERA)}
for k, f in SAMPLES.items():
    p = ROOT / f
    if p.exists():
        rows[k] = feats_txt(k, p)
keys = ['title words', 'title style', 'abstract words', 'keywords', 'kw separator', 'h1 count', 'h1 style',
        'tables', 'figures', 'table refs', 'fig refs', 'caption dash', 'fig form', 'note: style',
        'Section refs', '§ refs', 'Eq. label', 'we per 1k', 'bullets', 'words (all text)']
w = max(len(k) for k in keys) + 2
cols = list(rows)
print('metric'.ljust(w) + ''.join(c[:16].ljust(18) for c in cols))
for k in keys:
    print(k.ljust(w) + ''.join(str(rows[c].get(k, '—'))[:17].ljust(18) for c in cols))
print()
for c in cols:
    print(f'--- {c}\n    h1s: {rows[c].get("h1 titles")}\n    back matter: {rows[c].get("back matter")}')
    if c == 'VERA (draft)':
        print(f'    h2/h3: {rows[c].get("h2/h3")}')
json.dump(rows, open('/Users/le/.hermes/cache/scratch/presentation_compare.json', 'w'), indent=1, ensure_ascii=False)
