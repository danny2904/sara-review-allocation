#!/usr/bin/env python3
"""Apply a (file, old, new) spec to the VERA content modules, asserting each fragment is unique."""
import json, sys
from pathlib import Path

REPO = Path('/Users/le/projects/vera/manuscript')
spec = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
dry = '--apply' not in sys.argv
files = {}
bad = []
for e in spec:
    f = e['file']
    src = files.get(f) or (REPO / f).read_text(encoding='utf-8')
    n = src.count(e['old'])
    if n != 1:
        bad.append((f, n, e['old'][:70]))
        files[f] = src
        continue
    files[f] = src.replace(e['old'], e['new'])
print(f'edits applied: {len(spec) - len(bad)} / {len(spec)}')
for f, n, o in bad:
    print(f'  NOT APPLIED ({n} hits) in {f}: {o!r}')
if not dry and not bad:
    for f, src in files.items():
        (REPO / f).write_text(src, encoding='utf-8')
    print('modules written:', ', '.join(sorted(files)))
