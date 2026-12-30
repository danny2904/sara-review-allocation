#!/usr/bin/env python3
"""IP&M prose pass, round 2b: exact-string fixes for occurrences split across source literals."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "manuscript"

EDITS: list[tuple[str, str, str]] = [
    ("content_part1_2.py",
     'f"carry distribution-free guarantees on the kept set "',
     'f"provide distribution-free guarantees on the kept set "'),
    ("content_part1_2.py",
     '"What all of these rank or bound is the model\'s state or the kept set; none prices the act of "',
     '"What all of these rank or bound is the model\'s state or the kept set; none values the act of "'),
    ("content_part1_2.py",
     'f"neither prices the review. FairColor optimises a balanced and fair assignment of reviewers to "',
     'f"neither values the review. FairColor optimises a balanced and fair assignment of reviewers to "'),
    ("content_part3.py",
     'f"what a finite set of annotator labels can carry {cite([\'artstein2008agreement\'])}; on hate speech the "',
     'f"what a finite set of annotator labels can support {cite([\'artstein2008agreement\'])}; on hate speech the "'),
    ("content_part4_5.py",
     'f"items carry votes on both sides, the prevalence under the majority rule is "',
     'f"items report votes on both sides, the prevalence under the majority rule is "'),
    ("content_part4_5.py",
     'f"{MHC[\'item_set_n\']:,} comments that carry at least two annotations. On that set "',
     'f"{MHC[\'item_set_n\']:,} comments that have at least two annotations. On that set "'),
    ("content_part4_5.py",
     'f"{pct(MHC[\'contested_share\'], 1)}% carry votes on both sides and the majority prevalence is "',
     'f"{pct(MHC[\'contested_share\'], 1)}% report votes on both sides and the majority prevalence is "'),
    ("content_part4_5.py",
     '"model collapses to the majority class and stops ranking anything, so the cross-entropy carries "',
     '"model collapses to the majority class and stops ranking anything, so the cross-entropy uses "'),
    ("content_part4_5.py",
     '"All intervals condition on the saved checkpoint of each member and carry item sampling noise, not training "',
     '"All intervals condition on the saved checkpoint of each member and include item sampling noise, not training "'),
    ("content_part4_5.py",
     '"carry, the denominator being the total positive slot value in the queue and not the oracle gain. "',
     '"hold, the denominator being the total positive slot value in the queue and not the oracle gain. "'),
    ("content_part4_5.py",
     'f"{100 * _G_BASE_ANY:.1f}% of items carry at least one target group; the entropy-ranked 10% raises "',
     'f"{100 * _G_BASE_ANY:.1f}% of items have at least one target group; the entropy-ranked 10% raises "'),
    ("content_part4_5.py",
     '"of it buy.")] if MH else []),',
     '"of it yield.")] if MH else []),'),
    ("content_part4_5.py",
     '"quality (the AUC of ΔL > 0) against the value they buy per slot at a 10% budget; the "',
     '"quality (the AUC of ΔL > 0) against the value they yield per slot at a 10% budget; the "'),
    ("content_part4_5.py",
     'f"{pct(DTC[\'contested_share\'], 1)}% of items carry votes on both sides, the majority prevalence is "',
     'f"{pct(DTC[\'contested_share\'], 1)}% of items report votes on both sides, the majority prevalence is "'),
    ("content_part4_5.py",
     'f"{pct(MHC[\'contested_share\'], 1)}% carry votes on both sides and the majority prevalence is "',
     'f"{pct(MHC[\'contested_share\'], 1)}% report votes on both sides and the majority prevalence is "'),
    ("content_part6_8.py",
     '"prices answers how much harm reviewing the item removes. The two coincide only when the reviewer is "',
     '"values answers how much harm reviewing the item removes. The two coincide only when the reviewer is "'),
    ("content_part6_8.py",
     '"One bound is statistical. The intervals reported here are item-level and they do not carry training "',
     '"One bound is statistical. The intervals reported here are item-level and they do not include training "'),
    ("content_part6_8.py",
     '"45 and 46, so Civil Comments, HateXplain and Measuring Hate Speech each carry five seeds at the 10% "',
     '"45 and 46, so Civil Comments, HateXplain and Measuring Hate Speech each have five seeds at the 10% "'),
    ("content_part6_8.py",
     '"is a label and production logs do not carry it. A Vietnamese port "',
     '"is a label and production logs do not record it. A Vietnamese port "'),
    ("content_part6_8.py",
     '"the thing the review is meant to buy. The ceiling rows of Tables C.1 and C.2 are annotation-informed by "',
     '"the thing the review is meant to yield. The ceiling rows of Tables C.1 and C.2 are annotation-informed by "'),
    ("content_part6_8.py",
     '"outside its declared set ship with the code, so an arm cannot carry an undeclared change and "',
     '"outside its declared set ship with the code, so an arm cannot include an undeclared change and "'),
    ("content_part6_8.py",
     'f"carry votes on both sides and the prevalence under the majority rule is {pct(cens[\'base_rate\'], 1)}%. "',
     'f"report votes on both sides and the prevalence under the majority rule is {pct(cens[\'base_rate\'], 1)}%. "'),
    ("content_v2_signals.py",
     "The inventory carries one table per corpus because the two pipelines froze different feature blocks:",
     "The inventory reports one table per corpus because the two pipelines froze different feature blocks:"),
    ("content_v2_signals.py",
     "Civil Comments has no round-trip or neighbourhood block, and HateXplain's two-tier re-run does not carry",
     "Civil Comments has no round-trip or neighbourhood block, and HateXplain's two-tier re-run does not include"),
    ("content_v2_signals.py",
     'f"{ENT_GAIN_HX}). Counting the rows that outrank entropy by AUC and buy less per slot gives {INV_HX} "',
     'f"{ENT_GAIN_HX}). Counting the rows that outrank entropy by AUC and yield less per slot gives {INV_HX} "'),
    ("content_v2_signals.py",
     '"What the inventory does not carry is fitting variance. Its intervals resample items with the members "',
     '"What the inventory does not include is fitting variance. Its intervals resample items with the members "'),
    ("content_v2_signals.py",
     '"summary features of the distribution carry; the ceiling of the main text is the (U+D, f) row of "',
     '"summary features of the distribution supply; the ceiling of the main text is the (U+D, f) row of "'),
    ("content_v3_v4.py",
     "regressor, `V_reg_UD`, the family the gate of Section 4.4 evaluates and the row Tables 4 and 9 carry",
     "regressor, `V_reg_UD`, the family the gate of Section 4.4 evaluates and the row that Tables 4 and 9 report"),
    ("content_v3_v4.py",
     '"annotation consensus as the target, and the last cell prices a missed harmful item "',
     '"annotation consensus as the target, and the last cell sets a missed harmful item "'),
]


def main() -> int:
    n = 0
    for name, old, new in EDITS:
        p = HERE / name
        s = p.read_text(encoding="utf-8")
        c = s.count(old)
        if c < 1:
            if new in s:
                continue            # already applied in a previous run
            raise SystemExit(f"{name}: no occurrence of {old[:70]!r}")
        p.write_text(s.replace(old, new), encoding="utf-8")
        n += 1
    print("applied", n, "edits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
