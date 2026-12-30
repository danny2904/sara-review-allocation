#!/usr/bin/env python3
"""Splice a hand-written block into content_part6_8.py, replacing [lead .. bullets array] of section 7."""
import sys
from pathlib import Path

REPO = Path('/Users/le/projects/vera/manuscript')
FILE = REPO / 'content_part6_8.py'
START = '    ("p",\n     "Six limitations bound the claims of this paper. "'
END = '\n    ]),\n'
NEW = Path(sys.argv[1]).read_text(encoding='utf-8')

src = FILE.read_text(encoding='utf-8')
i = src.index(START)
j = src.index(END, i) + len(END)
new_src = src[:i] + NEW + src[j:]
compile(new_src, str(FILE), 'exec')
print(f'replacing {j - i} chars with {len(NEW)} chars')
print('refs kept:', new_src.count("luu2021vihsd"), '| cite calls:', new_src.count('{cite('))
if '--apply' in sys.argv:
    FILE.write_text(new_src, encoding='utf-8')
    print('written', FILE)
