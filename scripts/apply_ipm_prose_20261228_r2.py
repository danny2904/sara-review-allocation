#!/usr/bin/env python3
"""IP&M Guide-for-Authors prose pass (2026-12-28): round 2 — the informal verb set.

prices -> defines/values/assigns, buys -> yields, carries -> includes/reports/records.
Word-level regexes applied to the content modules (source of truth for the .docx).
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

RULES: list[tuple[str, str]] = [
    # ---- prices / priced ------------------------------------------------
    (r"\bis priced by signed value\b", "is valued by signed value"),
    (r"\bprices the act of observing\b", "quantifies the worth of observing"),
    (r"\bneither prices the reviewer\b", "neither models the reviewer"),
    (r"\bprice the review slot as a\b", "define the value of the review slot as a"),
    (r"\bprice a review slot as a\b", "define the value of a review slot as a"),
    (r"\bWe price the review slot\b", "We define the value of the review slot"),
    (r"\bWe price a review slot\b", "We define the value of a review slot"),
    (r"\bprices a missed toxic item at 10 against a false flag at 2\b",
     "assigns a cost of 10 to a missed toxic item against 2 for a false flag"),
    (r"\bprice a missed harmful item at 10 against a false flag at 2\b",
     "assigns a cost of 10 to a missed harmful item against 2 for a false flag"),
    (r"\bThe inner sum prices acting on that draw\b", "The inner sum values acting on that draw"),
    (r"\bprices the calibrated and plug-in rules\b", "evaluates the calibrated and plug-in rules"),
    (r"\bis priced in the same table\b", "is valued in the same table"),
    (r"\bare priced on the same protocol\b", "are valued on the same protocol"),
    (r"\bpriced here and not trusted\b", "measured here rather than trusted"),
    (r"\bpriced beside it\b", "valued beside it"),
    (r"\bpriced separately\b", "valued separately"),
    (r"\bthe priced quantity\b", "the valued quantity"),
    (r"\bprices has to share\b", "values has to share"),
    (r"\bthis paper prices the review as conditional\b",
     "this paper treats the review as conditional"),
    (r"\bthis paper prices\b", "this paper evaluates"),
    (r"\bprices the automatic decision at\b", "evaluates the automatic decision at"),
    (r"\brows price the decision\b", "rows evaluate the decision"),
    (r"\bprices the two errors\b", "assigns costs to the two errors"),
    (r"\bprices a review as one draw\b", "assigns a review the cost of one draw"),
    (r"\bNone prices the review slot\b", "None values the review slot"),
    (r"\bbeing priced\b", "being valued"),
    (r"\bwhat is priced is\b", "what is valued is"),
    (r"\bis priced beside\b", "is valued beside"),
    (r"\bare priced separately\b", "are valued separately"),
    # ---- buys ------------------------------------------------------------
    (r"\bwhat a budget buys\b", "what a budget yields"),
    (r"\bbuys nothing\b", "yields nothing"),
    (r"\bbuys less\b", "yields less"),
    (r"\bbuys more\b", "yields more"),
    (r"\bbuys the most\b", "yields the most"),
    (r"\bbuys over\b", "yields over"),
    (r"\bbuys\b", "yields"),
    (r"\bbuying\b", "yielding"),
    (r"\bis bought\b", "is spent"),
    (r"\bwhat labels would buy\b", "what labels would yield"),
    # ---- carries ---------------------------------------------------------
    (r"\bcarries the bulk of the\b", "supplies the bulk of the"),
    (r"\bcarries the registered endpoint verdicts\b", "reports the registered endpoint verdicts"),
    (r"\bcarries a per-annotator label vector\b", "reports a per-annotator label vector"),
    (r"\bcarries a fraction\b", "reports a fraction"),
    (r"\bcarries the ", "includes the "),
    (r"\bcarries a ", "includes a "),
    (r"\bcarries no ", "records no "),
    (r"\bcarry the ", "include the "),
    (r"\bcarry a ", "include a "),
    (r"\bcarry no ", "record no "),
    (r"\bthey carry distribution-free guarantees\b", "they provide distribution-free guarantees"),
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
                if "--verbose" in sys.argv:
                    print(f"{name}: {pat!r} x{n}")
                total += n
        if not check and s != s0:
            p.write_text(s, encoding="utf-8")
    print("total substitutions:", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
