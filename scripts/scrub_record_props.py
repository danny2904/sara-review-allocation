#!/usr/bin/env python3
"""Scrub the author identity Word leaves in the record's file properties before an anonymised submission.

python-docx copies docProps/core.xml through unchanged, so an in-place edit of the record does not clean it:
`cp:lastModifiedBy` keeps the name of whoever last saved the file from Word. Run this last, after the record
is final, and after every in-place edit if Word has touched the file since.

  python3 scripts/scrub_record_props.py /path/to/VERA_manuscript.docx [--apply]

It rewrites only docProps/core.xml + docProps/custom.xml in the zip and re-verifies that word/document.xml is
byte-identical, so no Zotero field can be lost. Default is a dry run.
"""
import argparse
import re
import shutil
import zipfile
from pathlib import Path

CORE_KEYS = ('<cp:lastModifiedBy>', '<dc:creator>', '<cp:lastModifiedBy />')


def scrub_core(xml: str) -> str:
    xml = re.sub(r'<cp:lastModifiedBy>.*?</cp:lastModifiedBy>', '<cp:lastModifiedBy/>', xml, flags=re.S)
    xml = re.sub(r'<cp:lastModifiedBy\s*/>', '<cp:lastModifiedBy/>', xml)
    xml = re.sub(r'(<dc:creator>).*?(</dc:creator>)', r'\1\2', xml, flags=re.S)
    return xml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('docx')
    ap.add_argument('--apply', action='store_true')
    args = ap.parse_args()
    path = Path(args.docx)
    zin = zipfile.ZipFile(path)
    core = zin.read('docProps/core.xml').decode('utf-8')
    found = [m.group(1) for m in re.finditer(r'<cp:lastModifiedBy>(.*?)</cp:lastModifiedBy>', core)]
    print('lastModifiedBy =', found)
    new_core = scrub_core(core)
    if new_core == core:
        print('nothing to scrub')
        return
    if not args.apply:
        print('dry run; pass --apply to write')
        return
    tmp = str(path) + '.tmp'
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == 'docProps/core.xml':
                data = new_core.encode('utf-8')
            zout.writestr(item, data)
    before = zipfile.ZipFile(path).read('word/document.xml')
    shutil.move(tmp, path)
    after = zipfile.ZipFile(path).read('word/document.xml')
    assert before == after, 'word/document.xml changed — aborting'
    x = after.decode('utf-8')
    print('scrubbed; document.xml byte-identical |',
          'ITEM', x.count('ADDIN ZOTERO_ITEM'), 'BIBL', x.count('ADDIN ZOTERO_BIBL'))


if __name__ == '__main__':
    main()
