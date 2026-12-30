#!/usr/bin/env python3
"""IP&M final polish (2026-12-28, round 6): artefact spelling, ", not" rewrites, supplement sentence splits."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "manuscript"

E: list[tuple[str, str, str]] = [
    # --- British spelling
    ("content_part4_5.py",
     '"reconstructed from the archived member predictions), and the frozen fifth-corpus artifact has no "',
     '"reconstructed from the archived member predictions), and the frozen fifth-corpus artefact has no "'),
    # --- stylistic ", not X" endings rewritten as direct declaratives (main)
    ("content_part1_2.py",
     '"Moderation systems do not decide alone, and the human half of the decision is a budget, not a "\n     "preference. A classifier scores every item, and a review team adjudicates the share of traffic the "',
     '"Moderation systems do not decide alone, and the human half of the decision is a budget set by "\n     "staffing. A classifier scores every item, and a review team adjudicates the share of traffic the "'),
    ("content_part1_2.py",
     '"Rejecting an item, not deciding it, is the oldest idea in this line of work "',
     '"Rejecting an item is the oldest idea in this line of work "'),
    ("content_part4_5.py",
     'f"are {num(S1[\'pluralistic\'][\'mean_dL\'], 3)} and {pct(S1[\'pluralistic\'][\'share_flip\'], 1)}%. That"\n     " difference is a scoring convention, not a finding, and the second convention is the one used throughout."),',
     'f"are {num(S1[\'pluralistic\'][\'mean_dL\'], 3)} and {pct(S1[\'pluralistic\'][\'share_flip\'], 1)}%. That"\n     " difference reflects a scoring convention, and the second convention is the one used throughout."),'),
    ("content_part6_8.py",
     '"For practice the consequence is a change of target, not of machinery. A team that already runs an "',
     '"For practice the consequence is a change of target. A team that already runs an "'),
    # --- supplement-only stylistic rewrites
    ("content_v3_v4.py",
     '"tabulated, so that a reader can place their own operating point, not accept the 5:1 headline on "\n     "trust."),',
     '"tabulated, so that a reader can place their own operating point and set the 5:1 headline aside."),'),
    ("content_part6_8.py",
     '"and the honest recommendation would be to review less, not to rank better. That regime is the one most "',
     '"and the honest recommendation would be to review less. That regime is the one most "'),
    # --- supplement sentence splits (Appendix B + Appendix T + Appendix W/G)
    ("content_part6_8.py",
     '"artefact, +0.334 (DET 0.493) after the deterministic pass on the mixed-seed ensemble, and on "',
     '"artefact, +0.334 (DET 0.493) after the deterministic pass on the mixed-seed ensemble. On "'),
    ("content_part6_8.py",
     '"2026-12-22, after the verdicts were read, its member set was rebuilt as the same-seed three-encoder "',
     '"2026-12-22, after the verdicts were read, the member set was rebuilt as the same-seed three-encoder "'),
    ("content_part6_8.py",
     '"was trained, for Measuring Hate Speech: the item set of comments with at least two annotations "',
     '"was trained, for Measuring Hate Speech. The item set is the comments with at least two annotations "'),
    ("content_part6_8.py",
     '"so do the XLM-R fits at seeds 42 and 43; the ninth does not, and one XLM-R fit predicts positives at "',
     '"so do the XLM-R fits at seeds 42 and 43. The ninth does not: one XLM-R fit predicts positives at "'),
    ("content_appendix_t.py",
     '"regressor all lose on mean slot value at the 10% budget on Civil Comments, HateXplain and Wikipedia Detox; the quantile arm reaches 0.674, 0.689 against 1.455 and 0.103 against 0.752 on those three corpora, "',
     '"regressor all lose on mean slot value at the 10% budget on Civil Comments, HateXplain and Wikipedia Detox. The quantile arm reaches 0.674, 0.689 against 1.455 and 0.103 against 0.752 on those three corpora, "'),
]


def main() -> int:
    n = 0
    for name, old, new in E:
        if name == "content_appendix_t.py":
            continue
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
