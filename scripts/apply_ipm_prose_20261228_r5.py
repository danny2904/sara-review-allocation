#!/usr/bin/env python3
"""IP&M prose pass, round 5: last long sentences, choppy fragments, Appendix A wording."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "manuscript"

E: list[tuple[str, str, str]] = [
    # The annotation fraction / "It is the label." fragment + the 60-word ceiling sentence
    ("content_part3.py",
     '"The annotation fraction itself is not a deployable signal. It is the label. The annotation-derived "',
     '"The annotation fraction itself is not a deployable signal: it is the label. The annotation-derived "'),
    ("content_part3.py",
     '"therefore used as the ceiling of the achievable set, which is what Section 3.3 calls the second "\n     "tier, and they are reported beside the deployable tier and never as a baseline."),',
     '"therefore used as the ceiling of the achievable set, the second tier of Section 3.3. They are "\n     "reported beside the deployable tier and never as a baseline."),'),
    # "The winner varies by corpus." -> clause
    ("content_part3.py",
     '"as the reference signals. The winner varies by corpus. Five-fold cross-validation on the "',
     '"as the reference signals; the winning family varies by corpus. Five-fold cross-validation on the "'),
    # v8_policy: variance reading sentence (body copy)
    ("content_v8_policy.py",
     '"f*, the review has positive expected value exactly when v exceeds \\u03bc(f* \\u2212 \\u03bc); under a "',
     '"f*, the review has positive expected value exactly when v exceeds \\u03bc(f* \\u2212 \\u03bc). Under a "'),
    # Wikipedia Detox intro (corpus paragraph)
    ("content_part4_5.py",
     '"judgements per item on a five-point scale, the negative side forming the binary toxicity label; "',
     '"judgements per item on a five-point scale, the negative side forming the binary toxicity label. "'),
    # Appendix A fragments
    ("content_part6_8.py",
     '"The setting is binary. A truth value y and a decision l both lie in {0, 1}, with 0 read as “keep” and 1 as "',
     '"The setting is binary: a truth value y and a decision l both lie in {0, 1}, with 0 read as “keep” and 1 as "'),
    ("content_part6_8.py",
     '"The K-class statement. Let p be the annotation distribution on {0, ..., K - 1}, C a K x K cost "',
     '"The argument extends to K classes. Let p be the annotation distribution on {0, ..., K - 1}, C a K x K cost "'),
    # "The ninth does not." fragment
    ("content_part6_8.py",
     '"so do the XLM-R fits at seeds 42 and 43. The ninth does not. One XLM-R fit predicts positives at "',
     '"so do the XLM-R fits at seeds 42 and 43; the ninth does not, and one XLM-R fit predicts positives at "'),
]


def main() -> int:
    n = 0
    for name, old, new in E:
        p = HERE / name
        s = p.read_text(encoding="utf-8")
        c = s.count(old)
        if c < 1:
            if new in s:
                continue
            raise SystemExit(f"{name}: no occurrence of {old[:80]!r}")
        p.write_text(s.replace(old, new), encoding="utf-8")
        n += 1
    print("applied", n, "edits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
