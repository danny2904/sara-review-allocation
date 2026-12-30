#!/usr/bin/env python3
"""IP&M prose pass, round 2c: the last exact-string fixes from the round-2 audit."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "manuscript"

EDITS: list[tuple[str, str, str]] = [
    ("content_part1_2.py",
     'calibrated plug-in matches or beats it on two of the four corpora where both are priced (Section 5.2); "',
     'calibrated plug-in matches or beats it on two of the four corpora where both are valued (Section 5.2); "'),
    ("content_part1_2.py",
     '"annotation distribution stays still, which is why the model\'s own state is priced here and not "',
     '"annotation distribution stays still, which is why the model\'s own state is measured here rather than "'),
    ("content_part1_2.py",
     'f"trusted. Two resources used here are unusual in what they expose. One carries per-annotator labels "',
     'f"trusted. Two resources used here are unusual in what they expose. One reports per-annotator labels "'),
    ("content_part1_2.py",
     'f"their majority vote, carries information the vote discards {cite([\'davani2022disagreements\'])}."),',
     'f"their majority vote, contains information the vote discards {cite([\'davani2022disagreements\'])}."),'),
    ("content_part3.py",
     '"adjudicate at most a fraction C of the traffic. Priced here is the review slot. A "',
     '"adjudicate at most a fraction C of the traffic. This study evaluates the marginal value of a single review slot. A "'),
    ("content_part3.py",
     '"In the binary case with p_ann = Bernoulli(f) and a cost matrix that prices a missed positive at "',
     '"In the binary case with p_ann = Bernoulli(f) and a cost matrix that assigns a cost of "'),
    ("content_part3.py",
     '"c_FN against a false positive at c_FP, those substitutions collapse into a sign test, and the two "',
     '"c_FN to a missed positive against c_FP for a false positive, those substitutions collapse into a "\n     "sign test, and the two "'),
    ("content_v8_policy.py",
     '"The two levers of the policy decomposition are priced side by side in Table 9. Up to ten "',
     '"The two levers of the policy decomposition are valued side by side in Table 9. Up to ten "'),
    ("content_part6_8.py",
     '"verdict stays on the registered seed. " + _SEED_OUTCOMES + " The Gab Hate Corpus still carries one "',
     '"verdict stays on the registered seed. " + _SEED_OUTCOMES + " The Gab Hate Corpus still has one "'),
    ("content_v6_language.py",
     '"The three questions of Section 1 were fixed before the design, so they are answered here, in one "',
     '"The three questions of Section 1 were fixed before the design, so they are answered together. "'),
    ("content_v6_language.py",
     '"place; Table 10 collects the three verdicts and the pointer to the number behind each, and "',
     '"Table 10 collects the three verdicts and the pointer to the number behind each, and "'),
]


def main() -> int:
    n = 0
    for name, old, new in EDITS:
        p = HERE / name
        s = p.read_text(encoding="utf-8")
        c = s.count(old)
        if c < 1:
            if new in s:
                continue
            raise SystemExit(f"{name}: no occurrence of {old[:70]!r}")
        p.write_text(s.replace(old, new), encoding="utf-8")
        n += 1
    print("applied", n, "edits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
