#!/usr/bin/env python3
"""Second pass of the review-round-1 text fixes: the four multi-line edits, located by content.

The first pass matched exact multi-line strings and four of them failed because the modules use different
indentation depths (5 spaces in Section 6/7, 6 in Section 5) and the line numbers had already shifted. This
pass finds the line by a unique marker, keeps whatever indentation it has, and rewrites it.

    python3 scripts/apply_review1_text_fixes2.py
"""
from __future__ import annotations

from pathlib import Path

M = Path("manuscript")

# (file, marker that identifies the line, replacement body without indentation — lines as a list)
EDITS = [
    ("content_part6_8.py", '"the run, and it is why the reported verdict is GO while the stricter reading',
     ['"the run and is met at the 10% budget, while the stricter reading that would require every budget to "']),
    ("content_part6_8.py", '"budget to clear its own minimum detectable effect is reported beside it as not met.",',
     ['"clear its own minimum detectable effect is reported beside it as not met.",']),

    ("content_part4_5.py", 'f"validation-selected variants reach',
     ['f"validation-selected variants reach {h(CC_R[\'V̂ linear U+D\'])} on Civil Comments (linear) and "',
      'f"{h(HX_R[\'V̂ reg U+D\'])} on HateXplain (regressor, where the selection and the pre-registered "']),
    ("content_part4_5.py", 'f"oracle-minus-entropy headroom against the pre-registered variants\'',
     ['f"variant coincide) of the oracle-minus-entropy headroom against the pre-registered variants\' "']),
    ("content_part4_5.py", 'f"{h(HX_R[\'V̂ reg U+D\'])}. The same ordering holds at 20% "',
     ['f"{h(CC_R[\'V̂ reg U+D\'])} and {h(HX_R[\'V̂ reg U+D\'])}; the non-selected linear variant would reach "',
      'f"{h(HX_R[\'V̂ linear U+D\'])} on HateXplain. The same ordering holds at 20% "']),

    ("content_part6_8.py", '"quantity and {num(AUC[\'ambiguity_ceiling\'])} for ambiguity), with three votes the same information is "',
     ['"quantity and {num(AUC[\'ambiguity_ceiling\'])} for ambiguity), with three votes the two-sided quantity "']),
    ("content_part6_8.py", 'f"coarser ({num(HX_AUC[\'flip_prob_ceiling\'])} and {num(HX_AUC[\'ambiguity_ceiling\'])}), so the deployable "',
     ['f"holds ({num(HX_AUC[\'flip_prob_ceiling\'])}) while ambiguity collapses '
      '({num(HX_AUC[\'ambiguity_ceiling\'])}), so the deployable "']),

    ("content_part4_5.py", 'f"{pct(HX[\'slot_mix_10\'][\'captured_positive_value\'], 1)}% of the value a budget of that size could "',
     ['f"{pct(HX[\'slot_mix_10\'][\'captured_positive_value\'], 1)}% of the total positive value in the queue: "']),
    ("content_part4_5.py", 'f"reach: the oracle is ',
     ['f"the oracle is ']),
]


def main() -> int:
    failures = 0
    for fn, marker, body in EDITS:
        path = M / fn
        lines = path.read_text().split("\n")
        hits = [i for i, l in enumerate(lines) if marker in l and l.lstrip().startswith(('"', 'f"'))]
        if len(hits) != 1:
            print(f"FAIL ({len(hits)} hits) {fn}: {marker[:60]!r}")
            failures += 1
            continue
        i = hits[0]
        indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
        replacement = "\n".join(indent + b for b in body)
        print(f"ok   {fn}:{i + 1} replaced 1 line with {len(body)}")
        lines[i : i + 1] = replacement.split("\n")
        path.write_text("\n".join(lines))
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
