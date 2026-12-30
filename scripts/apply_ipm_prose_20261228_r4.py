#!/usr/bin/env python3
"""IP&M prose pass, round 4: the remaining >= 60-word sentences from the round-3 audit."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "manuscript"

E: list[tuple[str, str, str]] = [
    # [12] Two recent engineering studies
    ("content_part1_2.py",
     'f"queue: a reusable library for detection and training-side reduction of toxic comments "',
     'f"queue. One is a reusable library for detection and training-side reduction of toxic comments "'),
    ("content_part1_2.py",
     "f\"{cite(['le2026vitoxreduce'])}, and targeted augmentation against prompt-induced surface-form shifts \"",
     "f\"{cite(['le2026vitoxreduce'])}. The second is targeted augmentation against prompt-induced surface-form shifts \""),
    ("content_part1_2.py",
     "f\"{cite(['le2026evasionhate'])}, which shows that a detector's confidence can move while the \"",
     "f\"{cite(['le2026evasionhate'])}. That work shows that a detector's confidence can move while the \""),
    # [16] v8_policy: conditional value
    ("content_v8_policy.py",
     '"shortfall; under a binomial draw with m votes the variance term reads mu(1 minus mu) over m, so the "',
     '"shortfall. Under a binomial draw with m votes the variance term reads mu(1 minus mu) over m, so the "'),
    # [17] Wikipedia Detox corpus description
    ("content_part4_5.py",
     "f\"{pct(DTC['base_rate'], 1)}%, and the fraction lies on a 1/10 grid; the release splits into \"",
     "f\"{pct(DTC['base_rate'], 1)}%, and the fraction lies on a 1/10 grid. The release splits into \""),
    # [18] Wikipedia Detox members
    ("content_part4_5.py",
     'f"recipe and are not transferred: the primary is the pilot checkpoint, trained from scratch on that "',
     'f"recipe and are not transferred. The primary is the pilot checkpoint, trained from scratch on that "'),
    # [20] first three-seed replication
    ("content_part4_5.py",
     '"recipe at seeds 42 to 46 on a 15 GB card (Tesla T4); its seed-42 column and the rows "',
     '"recipe at seeds 42 to 46 on a 15 GB card (Tesla T4). Its seed-42 column and the rows "'),
    # [21] two seed-42 runs
    ("content_part4_5.py",
     '"third in relative terms); on that T4 replication the five seeds return differences over "',
     '"third in relative terms). On that T4 replication the five seeds return differences over "'),
    # [22] positive paired difference rule
    ("content_part4_5.py",
     '"pre-registration sets one, and the shuffled-control condition satisfied; Supplementary Table B.1 lists the "',
     '"pre-registration sets one, and the shuffled-control condition satisfied. Supplementary Table B.1 lists the "'),
    # [25] Measuring Hate Speech ceiling
    ("content_part4_5.py",
     '"(Equations 4 and 5), so a ceiling that sees both can reconstruct the ordering up to fitting error, "',
     '"(Equations 4 and 5), so a ceiling that sees both can reconstruct the ordering up to fitting error. "'),
    ("content_part4_5.py",
     '"and the two-tier gap measures what the label itself yields, not what three summary features "',
     '"The two-tier gap measures what the label itself yields, not what three summary features "'),
    # [31] AfriHate-Amharic post hoc run
    ("content_part6_8.py",
     'f"deployable endpoint at five seeds: the mean difference against entropy is "',
     'f"deployable endpoint at five seeds. The mean difference against entropy is "'),
    ("content_part6_8.py",
     "f\"{_AF_CLEAR}/{len(_AF_SEEDS)} seeds clearing DET, and a refit on the two healthy members that \"",
     "f\"{_AF_CLEAR}/{len(_AF_SEEDS)} seeds clearing DET. A refit on the two healthy members that \""),
    # [33] symmetric costs
    ("content_part6_8.py",
     "f\"{_c24['2:1']['V_reg']['diff_ci_high']:+.3f}), below its threshold; from 5:1 to 20:1 the Civil \"",
     "f\"{_c24['2:1']['V_reg']['diff_ci_high']:+.3f}), below its threshold. From 5:1 to 20:1 the Civil \""),
    # [35] vote count caveat
    ("content_part6_8.py",
     '"corpora whose fractions rest on more votes reach a higher ceiling; the five corpora differ in several "',
     '"corpora whose fractions rest on more votes reach a higher ceiling. The five corpora differ in several "'),
    # [36] seed-42 replication row
    ("content_part6_8.py",
     '"accounting arm of Table 4 (+0.431 against +0.257); these are two independently trained ensembles at "',
     '"accounting arm of Table 4 (+0.431 against +0.257). These are two independently trained ensembles at "'),
    # [38] accounting needs labels
    ("content_part6_8.py",
     '"needs no estimator but does need labels; the share of a queue worth exactly zero and the share the "',
     '"needs no estimator but does need labels. The share of a queue worth exactly zero and the share the "'),
    ("content_part6_8.py",
     '"splits here use 5,000 on Civil Comments and 1,922 on HateXplain), because the annotation fraction "',
     '"splits here use 5,000 on Civil Comments and 1,922 on HateXplain). The annotation fraction "'),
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
