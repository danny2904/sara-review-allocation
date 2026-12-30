#!/usr/bin/env python3
"""Marker-based finisher for the review-round-1 part-C edits.

The exact-string pass (`apply_review1_fixes_b.py`) landed the edits whose source text was untouched, and
failed on the six whose indentation or line splitting had been changed by the earlier passes. This one finds
each span by a unique marker, keeps the indentation it finds, and replaces a counted number of lines, so it
does not care how the lines are split.

    python3 scripts/apply_review1_fixes_c.py
"""
from __future__ import annotations

from pathlib import Path

M = Path("manuscript")

# (file, marker of the first line, number of lines to replace, tail that the last replaced line must contain,
#  replacement lines without indentation)
SPANS: list[tuple[str, str, int, str, list[str]]] = [
    ("content_part4_5.py",
     "a difference is interpreted only when it exceeds its own minimum detectable effect", 4, "Two reviewer ",
     ['"the gate is the one registered before the run: the paired difference against entropy in gain per slot "',
      '"at the 10% budget, with P(> entropy) ≥ 0.95 and a consistent positive sign at the 5% and 20% budgets. "',
      '"The minimum detectable effect at 80% power (2.8 SD of the paired difference) is reported as the "',
      '"precision of each cell rather than as a second bar, and a cell whose difference stays inside it is "',
      '"reported as unresolved rather than as a positive result. Two reviewer "']),
    ("content_part4_5.py",
     "Three disclosure items belong here rather than in a footnote. First, at the 5% budget the", 8,
     "pre-registered variant. Second, the rule that decided the reported run is registered before the",
     ['f"Three disclosure items belong here rather than in a footnote. First, the HateXplain comparison is "',
      'f"positive at every budget but inside its own minimum detectable effect ({HX[\'n_test\']} test items: "',
      'f"Δ = {HX_R[\'V̂ reg U+D\'][\'delta\']:+.3f} against MDE {num(HX_R[\'V̂ reg U+D\'][\'mde\'])} at the 10% "',
      'f"budget, P = {HX_R[\'V̂ reg U+D\'][\'p\']:.2f}), so it is reported as unresolved rather than as a second "',
      '"confirmed dataset, while on Civil Comments the same comparison clears its own minimum detectable "',
      'f"effect at all three budgets ({dl(CC_R05, \'V̂ reg U+D\')}, {dl(CC_R10, \'V̂ reg U+D\')} and "',
      'f"{dl(CC_R20, \'V̂ reg U+D\')} against MDEs of {num(CC_R05[\'V̂ reg U+D\'][\'mde\'])}, "',
      'f"{num(CC_R10[\'V̂ reg U+D\'][\'mde\'])} and {num(CC_R20[\'V̂ reg U+D\'][\'mde\'])}). Second, the "',
      '"rule that decided the reported run is registered before the numbers: the endpoint is the paired "',
      'f"difference in gain per slot at the 10% budget, requiring "']),
    ("content_part4_5.py",
     "P(> entropy) ≥ 0.95 and a consistent sign at the other budgets, with both a stricter all-budget reading",
     1, "all-budget reading",
     ['f"P(> entropy) ≥ 0.95 and a consistent sign at the other budgets, with the minimum detectable effect and "']),
    ("content_part6_8.py",
     "nothing and very little; and only their combination clears its own minimum detectable effect", 2,
     "The resulting estimator buys",
     ['"nothing and very little; and only their combination clears its own minimum detectable effect on Civil "',
      '"Comments, while on HateXplain it improves the endpoint without clearing it (Table 4). The resulting "',
      'f"estimator buys {gain(CC_R10, \'V̂ reg U+D\')} per slot against "']),
    ("content_part6_8.py",
     "every amendment to it is recorded here with what was visible when the amendment was made. Two", 2,
     "silently absorbed",
     ['f"every amendment to it is recorded here with what was visible when the amendment was made. Four "',
      '"amendments were required — two before the reported run, two after review — and all are disclosed "',
      '"rather than silently absorbed."),']),
    ("content_part6_8.py",
     "deterministic one is the convention of record.", 1, "convention of record",
     ['"deterministic one is the convention of record.",',
      '"The variance feature was not reproducible, and the second dataset scored under the wrong "',
      '"convention. The dropout-active passes behind the variance feature drew from an unseeded generator, "',
      '"so that column could not be regenerated; it is now seeded from a fixed mc_seed, and the re-run "',
      '"leaves every Civil Comments row where it was and moves a handful of AUCs in the third decimal. The "',
      '"HateXplain pipeline had been using its ten-pass Monte-Carlo mean as the model score, which "',
      '"contradicts the convention stated above; it now uses the deterministic pass, and the re-run moves "',
      '"the printed HateXplain cells: the deployable difference over entropy at the 10% budget becomes "',
      '"+0.334 against its own minimum detectable effect of 0.493, where the unseeded artefact had shown "',
      '"+0.667 against 0.546. The pre-registered gate (P(> entropy) ≥ 0.95 with a consistent positive sign) "',
      '"is met and the precision bar is not, so Sections 4.4, 5.2 and 6 state that comparison as unresolved. "',
      '"Both amendments are recorded here rather than absorbed because printed numbers changed."']),
]


def main() -> int:
    failures = 0
    for fn, marker, count, tail, body in SPANS:
        path = M / fn
        lines = path.read_text().split("\n")
        hits = [i for i, l in enumerate(lines) if marker in l]
        if len(hits) != 1:
            print(f"FAIL ({len(hits)} hits) {fn}: {marker[:70]!r}")
            failures += 1
            continue
        i = hits[0]
        span = lines[i:i + count]
        if tail not in span[-1]:
            print(f"FAIL (tail) {fn}: expected {tail[:40]!r} in {span[-1][:60]!r}")
            failures += 1
            continue
        indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
        lines[i:i + count] = [indent + b for b in body]
        path.write_text("\n".join(lines))
        print(f"ok   {fn}:{i + 1} replaced {count} line(s) with {len(body)}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
