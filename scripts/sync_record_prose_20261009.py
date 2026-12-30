#!/usr/bin/env python3
"""Sync a record-style .docx with a target build's prose: pair paragraphs by content and rewrite
the differing bracket-free segments at run level. Also used in reverse to synthesise a backup.

  python3 sync_record4.py <record.docx> <from_build.docx> <to_build.docx> <out.docx> [--apply]
"""
import re, sys, zipfile
from pathlib import Path
import docx

CIT = re.compile(r'(\[[^\]]*\](?:\s*[,;]\s*\[[^\]]*\])*)')
STYLES = ('Normal', 'List Bullet')


def norm(t):
    return re.sub(r'\s+', ' ', re.sub(r'\[[^\]]*\](?:\s*[,;]\s*\[[^\]]*\])*', '[C]', t)).strip()


def set_para(p, flat):
    """Distribute the new paragraph text over its runs. The last text-bearing run takes the
    remainder, so a replacement that grows the paragraph is not clipped."""
    t = p.text
    pos, spans = 0, []
    for r in p.runs:
        if not r.text:
            spans.append((r, pos))
            continue
        at = t.find(r.text, pos)
        if at < 0:
            raise SystemExit(f'run text not found: {r.text[:40]!r}')
        spans.append((r, at))
        pos = at + len(r.text)
    live = [s for s in spans if s[0].text]
    for k, (r, at) in enumerate(spans):
        if not r.text:
            continue
        if (r, at) == live[-1]:
            r.text = flat[at:]
        else:
            nxt = min((s[1] for s in live if s[1] > at), default=len(t))
            r.text = flat[at:at + (nxt - at)]


def replace_once(p, old, new):
    t = p.text
    if old and t.count(old) == 1:
        set_para(p, t.replace(old, new))
        return True
    return False


def middle(o, n):
    i = 0
    while i < min(len(o), len(n)) and o[i] == n[i]:
        i += 1
    j = 0
    while j < min(len(o) - i, len(n) - i) and o[-1 - j] == n[-1 - j]:
        j += 1
    return o[i:len(o) - j], n[i:len(n) - j], o[:i], n[:len(n) - j - len(n[i:len(n) - j])] if False else i


def main(record, src, dst, out, apply):
    doc = docx.Document(record)
    fields = doc.element.xml.count('ADDIN ZOTERO_ITEM')
    pros = [p for p in doc.paragraphs if p.style.name in STYLES and p.text.strip()]
    by_norm = {}
    for p in pros:
        by_norm.setdefault(norm(p.text), []).append(p)
    O = [p.text for p in docx.Document(src).paragraphs]
    N = [p.text for p in docx.Document(dst).paragraphs]
    ok = fail = 0
    for o, n in [(a, b) for a, b in zip(O, N) if a != b and a.strip()]:
        hits = by_norm.get(norm(o), [])
        if len(hits) != 1:
            print(f'  no unique paragraph ({len(hits)}): {norm(o)[:60]}')
            fail += 1
            continue
        p = hits[0]
        mo, mn, pre, _ = middle(o, n)
        so, sn = CIT.split(mo), CIT.split(mn)
        if len(so) != len(sn):
            so, sn = [mo], [mn]
        seg_ok = True
        for k, (a, b) in enumerate(zip(so, sn)):
            if a == b:
                continue
            if not a and b:                       # pure insertion at the middle boundary
                anchor = next((x for x in reversed(so[:k]) if x), '')[-25:] or pre[-25:]
                a, b = anchor, anchor + b
            done = replace_once(p, a, b)
            for w in (40, 25, 15, 8):             # retry with context, keeping the context
                if done:
                    break
                cands = list(re.finditer(re.escape(a), p.text))
                if len(cands) == 1:
                    s = cands[0]
                    t = p.text
                    lo, hi = max(0, s.start() - w), min(len(t), s.end() + w)
                    if not any(c in t[lo:s.start()] + t[s.end():hi] for c in '[]'):
                        done = replace_once(p, t[lo:hi], t[lo:s.start()] + b + t[s.end():hi])
            seg_ok = seg_ok and done
        if not seg_ok:                        # citation-free single-run paragraph: take it whole
            from docx.oxml.ns import qn
            live = [r for r in p.runs if r.text]
            if not p._p.findall(qn('w:fldChar')) and len(live) == 1:
                live[0].text = n
                seg_ok = True
        ok += seg_ok
        fail += (not seg_ok)
        if not seg_ok:
            print(f'  FAILED: {mo[:60]!r}')
    print(f'paragraphs synced: {ok}  failed: {fail}')
    if apply and not fail:
        assert doc.element.xml.count('ADDIN ZOTERO_ITEM') == fields
        doc.save(out)
        x = zipfile.ZipFile(out).read('word/document.xml').decode('utf-8')
        print('wrote', out, '| ITEM', x.count('ADDIN ZOTERO_ITEM'), 'BIBL', x.count('ADDIN ZOTERO_BIBL'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], '--apply' in sys.argv)
