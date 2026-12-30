#!/usr/bin/env python3
"""IP&M prose pass, round 3: split overlong / semicolon-chained sentences (>= 60 words or >= 2 semicolons)."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "manuscript"

E: list[tuple[str, str, str]] = [
    # [1] Intro sentence 1
    ("content_part1_2.py",
     '"the one release of the five that names target groups, whose content the humans end up reading; "',
     '"the one release of the five that names target groups, whose content the humans end up reading. "'),
    # [2] Intro: human review cost
    ("content_part1_2.py",
     "f\"by the platforms that staff it {cite(['alquino2025moderators', 'flynn2025moderation'])}; the \"",
     "f\"by the platforms that staff it {cite(['alquino2025moderators', 'flynn2025moderation'])}. The \""),
    # [3] Intro: uncertainty signals, three clauses
    ("content_part1_2.py",
     "f\"{cite(['gal2016dropout', 'lakshminarayanan2017ensembles', 'guo2017calibration'])}; they descend from \"",
     "f\"{cite(['gal2016dropout', 'lakshminarayanan2017ensembles', 'guo2017calibration'])}. They descend from \""),
    ("content_part1_2.py",
     "f\"{cite(['chow1970reject', 'geifman2017selective', 'kamath2020selective'])}; and, once calibrated, they \"",
     "f\"{cite(['chow1970reject', 'geifman2017selective', 'kamath2020selective'])}. Once calibrated, they \""),
    # [4] contribution (1)
    ("content_part1_2.py",
     '"Section 3.2; the proposition-level statements are Propositions 2 to 4 in Section 3.5), and we account "',
     '"Section 3.2; the proposition-level statements are Propositions 2 to 4 in Section 3.5). We account "'),
    ("content_part1_2.py",
     '"a fixed budget into positive, zero and negative-value slots: on the two accounting corpora most "',
     '"a fixed budget into positive, zero and negative-value slots. On the two accounting corpora most "'),
    ("content_part1_2.py",
     '"slots are worth zero or less, the entropy-ranked queue spends much of its budget on non-positive "',
     '"slots are worth zero or less, and the entropy-ranked queue spends much of its budget on non-positive "'),
    ("content_part1_2.py",
     '"slots, and on Civil Comments a plug-in reading moves the mean value across zero (Section 5.1). "',
     '"slots. On Civil Comments a plug-in reading moves the mean value across zero (Section 5.1). "'),
    # [5] contribution (2)
    ("content_part1_2.py",
     '"calibrated plug-in matches or beats it on two of the four corpora where both are valued (Section 5.2); "',
     '"calibrated plug-in matches or beats it on two of the four corpora where both are valued (Section 5.2). "'),
    ("content_part1_2.py",
     '"adding the model\'s decision to the ensemble-disagreement block reaches or exceeds the full "',
     '"Adding the model\'s decision to the ensemble-disagreement block reaches or exceeds the full "'),
    # [6] contribution (4): cost-ratio sweep
    ("content_part1_2.py",
     "f\"{100*_d4['1:1']['queue']['share_negative']:.1f}% and {100*_d4['2:1']['queue']['share_negative']:.1f}%), \"\n    \"and that the signed-value advantage grows with cost asymmetry (Civil Comments Δ \"",
     "f\"{100*_d4['1:1']['queue']['share_negative']:.1f}% and {100*_d4['2:1']['queue']['share_negative']:.1f}%). The \"\n    \"signed-value advantage also grows with cost asymmetry (Civil Comments Δ \""),
    ("content_part1_2.py",
     "f\"from 1:1 to 20:1), with the Civil Comments 2:1 row sitting inside its threshold (Δ \"",
     "f\"from 1:1 to 20:1). The Civil Comments 2:1 row lies inside its threshold (Δ \""),
    # [10] Related work: survey literature
    ("content_part1_2.py",
     "f\"The survey literature collects the modelling responses {cite(['uma2021disagreement'])}, human label \"",
     "f\"The survey literature collects the modelling responses {cite(['uma2021disagreement'])}. Human label \""),
    ("content_part1_2.py",
     "f\"{cite(['basile2021disagreement'])}, and a model that learns the annotators themselves, and not \"",
     "f\"{cite(['basile2021disagreement'])}. A model that learns the annotators themselves, and not \""),
    # [13] Related work: moderation practice
    ("content_part1_2.py",
     "f\"staff the queue {cite(['alquino2025moderators'])}; the review step itself has been timed, with \"",
     "f\"staff the queue {cite(['alquino2025moderators'])}. The review step itself has been timed, with \""),
    # [18] Experiments: Wikipedia Detox members
    ("content_part4_5.py",
     "f\"Supplementary Appendix B), and two further members are fine-tuned from scratch for the run; the primary reaches a \"",
     "f\"Supplementary Appendix B), and two further members are fine-tuned from scratch for the run. The primary reaches a \""),
    # [19] Experiments: HateXplain member set history
    ("content_part4_5.py",
     '"earlier member set twice: the reading of the 2026-10-06 pre-registration was +0.667 against a "',
     '"earlier member set twice. The reading of the 2026-10-06 pre-registration was +0.667 against a "'),
    ("content_part4_5.py",
     '"detectable-effect threshold of 0.546, the deterministic scoring convention of 2026-10-09 put the "',
     '"detectable-effect threshold of 0.546. The deterministic scoring convention of 2026-10-09 put the "'),
    # [29] 5.5 policy decomposition: threshold row vs argmax row
    ("content_v8_policy.py",
     '                       + ", ".join(texts) + "; on Wikipedia Detox and Measuring Hate Speech the threshold "',
     '                       + ". On Wikipedia Detox and Measuring Hate Speech the threshold "'),
    # [39] Ethics statement
    ("content_part6_8.py",
     '"4); Wikipedia Talk Labels: Toxicity (Wikipedia Detox), released under CC0; Measuring Hate Speech, "',
     '"4). Wikipedia Talk Labels: Toxicity (Wikipedia Detox), released under CC0. Measuring Hate Speech, "'),
    ("content_part6_8.py",
     '"Vacano, whose release is attributed here as its licence requires; and the Gab Hate Corpus, released "',
     '"Vacano, whose release is attributed here as its licence requires. The Gab Hate Corpus, released "'),
    # [40] Data availability statement
    ("content_part6_8.py",
     '"The public benchmark datasets are available from their original authors under their own release terms: "',
     '"The public benchmark datasets are available from their original authors under their own release terms. "'),
    ("content_part6_8.py",
     '"repository identifier cited in this section at that point; an anonymised frozen package with the split "',
     '"repository identifier cited in this section at that point. An anonymised frozen package with the split "'),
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
