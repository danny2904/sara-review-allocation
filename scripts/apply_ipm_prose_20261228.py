#!/usr/bin/env python3
"""IP&M Guide-for-Authors prose pass (2026-12-28): mechanical replacements, round 1.

Applied to the content modules only (they are the source of truth; the .docx is rebuilt from them).
Every rule prints how many substitutions it made; `--check` prints counts without writing.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "manuscript"
FILES = ["content_part1_2.py", "content_part3.py", "content_part4_5.py", "content_part6_8.py",
         "content_v2_signals.py", "content_v3_v4.py", "content_v6_language.py",
         "content_v7_revision.py", "content_v8_policy.py", "content_appendix_t.py",
         "content_appendix_u.py", "content_appendix_v.py", "content_appendix_w.py",
         "content_appendix_x.py"]

# (pattern, replacement) -- word-boundary regexes; the replacement keeps the surrounding sentence intact
RULES: list[tuple[str, str]] = [
    # --- "sits X" -> "lies / falls X" (the verb is the metaphor the venue's prose does not need)
    (r"\bsits inside\b", "falls inside"),
    (r"\bsit inside\b", "fall inside"),
    (r"\bsits at\b", "lies at"),
    (r"\bsit exactly at\b", "lie exactly at"),
    (r"\bsits on\b", "lies on"),
    (r"\bsit on\b", "lie on"),
    (r"\bsits below\b", "lies below"),
    (r"\bsits above\b", "lies above"),
    (r"\bsits lower\b", "lies lower"),
    (r"\bsits closest\b", "lie closest"),
    (r"\bsits close\b", "lies close"),
    (r"\bsit outside\b", "lie outside"),
    (r"\bsits outside\b", "lies outside"),
    (r"\bsits between\b", "lies between"),
    (r"\bsits in\b", "lies in"),
    (r"\bsits near\b", "lies near"),
    (r"\bsit near\b", "lie near"),
    (r"\bsits far below\b", "lies far below"),
    (r"\bsits where\b", "lies where"),
    (r"\bsit above\b", "lie above"),
    (r"\bsit in\b", "lie in"),
    (r"\bsits\b", "lies"),
    (r"\bsit\b", "lie"),
    # --- blog-like idioms named in the brief
    (r"answered here, in one place", "answered together"),
    (r"is rarely written down", "is rarely recorded"),
    (r"taken on trust", "accepted without verification"),
    (r"in plain terms,", "in short,"),
]


def main() -> int:
    check = "--check" in sys.argv
    total = 0
    for name in FILES:
        p = HERE / name
        s0 = p.read_text(encoding="utf-8")
        s = s0
        for pat, rep in RULES:
            s, n = re.subn(pat, rep, s)
            if n:
                print(f"{name}: {pat!r} x{n}")
                total += n
        if not check and s != s0:
            p.write_text(s, encoding="utf-8")
    print("total substitutions:", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
