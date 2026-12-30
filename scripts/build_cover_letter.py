#!/usr/bin/env python3
"""Render submission/cover_letter.md to a submission-ready .docx (Times New Roman 12, single spacing).

Run:  python3 scripts/build_cover_letter.py [--out submission/cover_letter.docx]
Markdown accepted: blank-line paragraphs, *italics*, a bare line after 'Sincerely,' as the signature block.
"""
import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

HERE = Path(__file__).resolve().parent.parent


def runs(paragraph, text):
    """Split *italics* into runs."""
    for part in re.split(r'(\*[^*]+\*)', text):
        if not part:
            continue
        if part.startswith('*') and part.endswith('*') and len(part) > 2:
            r = paragraph.add_run(part[1:-1])
            r.italic = True
        else:
            paragraph.add_run(part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'submission' / 'cover_letter.docx'))
    args = ap.parse_args()

    src = (HERE / 'submission' / 'cover_letter.md').read_text(encoding='utf-8')
    doc = Document()
    # metadata: a submission file must not carry the library that wrote it
    cp = doc.core_properties
    cp.author = ''
    cp.last_modified_by = ''
    cp.comments = ''
    cp.category = ''
    cp.keywords = ''
    cp.title = 'Cover letter'
    st = doc.styles['Normal']
    st.font.name = 'Times New Roman'
    st.font.size = Pt(12)
    pf = st.paragraph_format
    pf.space_after = Pt(3)          # 3 pt keeps the letter + signature on one page (2026-12-28)
    pf.line_spacing = 1.0
    for s in doc.sections:
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Pt(64.8)

    for block in [b.strip() for b in src.split('\n\n') if b.strip()]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if block.startswith('Sincerely,'):
            runs(p, block)
            p.paragraph_format.space_after = Pt(14)
            continue
        if '\n' in block and not re.search(r'(thientk@uef|lthanh25nct)', block):
            block = re.sub(r'\s*\n\s*', ' ', block)   # unwrap the markdown source's soft line breaks
        if '\n' in block:                      # signature block: one line break per line
            lines = block.split('\n')
            for i, line in enumerate(lines):
                if i:
                    p.add_run().add_break()
                runs(p, line)
            if 'lthanh25nct' in block:
                p.paragraph_format.space_after = Pt(0)
        else:
            runs(p, block)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    words = len(re.sub(r'[*]', '', src).split())
    print(f'wrote {out} ({out.stat().st_size / 1024:.0f} KB, {words} words)')


if __name__ == '__main__':
    main()
