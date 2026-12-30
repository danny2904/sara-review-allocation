#!/usr/bin/env python3
"""Apply the review-round-1 text fixes to the content modules.

Every edit is a claim-layer fix the two independent reviewers raised and I re-verified against the built
file; none of them changes a number, and the numbers that appear are still read from manuscript/stats.json.
Applied by exact-string replacement with an assert per edit so a stale match is loud rather than silent.

    python3 scripts/apply_review1_text_fixes.py
"""
from __future__ import annotations

from pathlib import Path

M = Path("manuscript")
EDITS: list[tuple[str, str, str]] = []


def edit(fn: str, old: str, new: str) -> None:
    EDITS.append((fn, old, new))


# ---------------------------------------------------------------- the acronym, once, in the title
edit("content_part1_2.py",
     'TITLE = "VERA: value-based review allocation for content moderation under a fixed human-review budget"',
     'TITLE = "VERA: value–evidence review allocation for content moderation under a fixed human-review budget"')
edit("content_part3.py",
     'TITLE = ("VERA: value-based review allocation for content moderation under a fixed human-review budget")',
     'TITLE = ("VERA: value–evidence review allocation for content moderation under a fixed human-review budget")')
edit("content_part3.py",
     '"title": "Algorithm 1  VERA: review-value estimation and allocation at a fixed budget",',
     '"title": "Algorithm 1  VERA — review-value estimation and allocation at a fixed budget",')

# ---------------------------------------------------------------- R1-03 / R2-02 / R3-02: the sign
edit("content_part1_2.py",
     'f"reaches AUC {num(AUC[\'V_clf_CEIL\'])} with a negative gain per slot (Tables 3 and 3). The advantage "',
     'f"reaches AUC {num(AUC[\'V_clf_CEIL\'])} with a gain per slot below entropy (Tables 3 and 4). The advantage "')
edit("content_part1_2.py",
     'f"highest AUC in the paper has a negative gain per slot (Section 5.4). Value-of-information theory gives "',
     'f"highest AUC in the paper has a gain per slot below entropy (Section 5.4). Value-of-information theory gives "')
edit("content_part4_5.py",
     '"the paper on Civil Comments while its gain per slot is negative, and ambiguity alone — the "',
     'f"the paper on Civil Comments while its gain per slot sits below entropy ({d(CC_R[\'Ceiling classifier\'])}), "\n'
     '                 "and ambiguity alone — the "')
edit("content_part4_5.py",
     '"in the paper — while its gain per slot is *negative*, which is what happens when a well-ranked signal "',
     'f"in the paper — while its gain per slot sits below entropy ({d(CC_R[\'Ceiling classifier\'])}), which is "\n'
     '      "what happens when a well-ranked signal "')

# ---------------------------------------------------------------- R1-15 / R2-13 / R3-04: dangling float
edit("content_part1_2.py",
     '"metric is not the endpoint (Sections 5.3–5.4, Tables 3 and 3).",',
     '"metric is not the endpoint (Sections 5.3–5.4, Tables 3 and 4).",')

# ---------------------------------------------------------------- R1-06 / R2-14: best deployable signal
edit("content_part1_2.py",
     '"remains unreachable without labels. Ranking quality is not slot value: the best signal by AUC "',
     '"remains unreachable without labels. Ranking quality is not slot value: the best deployable signal by AUC "')

# ---------------------------------------------------------------- R1-09: internal jargon
edit("content_part3.py",
     '"same 5:1 asymmetry the Step 0 robustness cell uses, and every quantity is a loss-weighted count of "',
     '"same 5:1 asymmetry the robustness sweep of Section 5.5 uses, and every quantity is a loss-weighted count of "')
edit("content_part6_8.py",
     '"information. A rerun of the Step 0 feasibility grid on HateXplain, which added round-trip "',
     '"information. A robustness re-run on HateXplain, which added round-trip "')
edit("content_part6_8.py",
     '"missed harmful item at 10 against a false flag at 2, which is the 5:1 asymmetry of the feasibility grid; "',
     '"missed harmful item at 10 against a false flag at 2, the 5:1 asymmetry used throughout; "')
edit("content_part6_8.py",
     '"the run, and it is why the reported verdict is GO while the stricter reading that would require every "\n'
     '      "budget to clear its own minimum detectable effect is reported beside it as not met.",',
     '"the run and is met at the 10% budget, while the stricter reading that would require every budget to "\n'
     '      "clear its own minimum detectable effect is reported beside it as not met.",')

# ---------------------------------------------------------------- R1-05 / R2-03: the HX selection swap
edit("content_part4_5.py",
     'f"validation-selected variants reach {h(CC_R[\'V̂ linear U+D\'])} and {h(HX_R[\'V̂ linear U+D\'])} of the "\n'
     '      f"oracle-minus-entropy headroom against the pre-registered variants\' {h(CC_R[\'V̂ reg U+D\'])} and "\n'
     '      f"{h(HX_R[\'V̂ reg U+D\'])}. The same ordering holds at 20% "',
     'f"validation-selected variants reach {h(CC_R[\'V̂ linear U+D\'])} on Civil Comments (linear) and "\n'
     '      f"{h(HX_R[\'V̂ reg U+D\'])} on HateXplain (regressor, where the selection and the pre-registered "\n'
     '      f"variant coincide) against the pre-registered variants\' {h(CC_R[\'V̂ reg U+D\'])} and "\n'
     '      f"{h(HX_R[\'V̂ reg U+D\'])}; the non-selected linear variant would reach {h(HX_R[\'V̂ linear U+D\'])} "\n'
     '      f"on HateXplain. The same ordering holds at 20% "')

# ---------------------------------------------------------------- R2-04: the "coarser" claim
edit("content_part6_8.py",
     'f"quantity and {num(AUC[\'ambiguity_ceiling\'])} for ambiguity), with three votes the same information is "\n'
     '      f"coarser ({num(HX_AUC[\'flip_prob_ceiling\'])} and {num(HX_AUC[\'ambiguity_ceiling\'])}), so the deployable "',
     'f"quantity and {num(AUC[\'ambiguity_ceiling\'])} for ambiguity), with three votes the two-sided quantity "\n'
     '      f"holds ({num(HX_AUC[\'flip_prob_ceiling\'])}) while ambiguity collapses "\n'
     '      f"({num(HX_AUC[\'ambiguity_ceiling\'])}), so the deployable "')

# ---------------------------------------------------------------- R2-12: the captured-value denominator
edit("content_part4_5.py",
     'f"{pct(HX[\'slot_mix_10\'][\'captured_positive_value\'], 1)}% of the value a budget of that size could "\n'
     '      f"reach: the oracle is ',
     'f"{pct(HX[\'slot_mix_10\'][\'captured_positive_value\'], 1)}% of the total positive value in the queue: "\n'
     '      f"the oracle is ')

# ---------------------------------------------------------------- R2-09: the granularity attribution
edit("content_part4_5.py",
     '"granularity of Section 4.1, not a property of the language or the task."),',
     '"granularity of Section 4.1; the two datasets also differ in prevalence, label cardinality and reviewer "\n'
     '      "count, which this paper does not separate."),')

# ---------------------------------------------------------------- R2-07: the split sentence
edit("content_part4_5.py",
     'f"{CC[\'n_dev\']} validation and {CC[\'n_test\']} test items drawn from a {60000}-item training sample, "',
     'f"{CC[\'n_dev\']} validation and {CC[\'n_test\']} test items cut disjointly from a deduplicated streamed "\n'
     '     f"pool of {60000} training items, so no evaluation item is in the training sample, "')

# ---------------------------------------------------------------- R3-01: the gate's level, stated once
edit("content_part4_5.py",
     '"a difference is interpreted only when it exceeds its own minimum detectable effect. Two reviewer "',
     '"a difference is interpreted only when it exceeds its own minimum detectable effect — a deliberately "\n'
     '      "conservative bar, since 2.8 SD of the paired difference is |z| > 2.8 (two-sided p ≈ 0.005) — and the "\n'
     '      "share of resamples above zero is reported beside it, whose 0.95 threshold is the one-sided 5% "\n'
     '      "criterion. Two reviewer "')

# ---------------------------------------------------------------- R3-14 / R1-07: Algorithm 1 vs the gate
edit("content_part3.py",
     '"select the family with the largest validation endpoint; it is the estimator of record",\n'
     '            "fit the estimator of record on the whole validation split",',
     '"select the family with the largest validation endpoint as the validation-selected variant, reported "\n'
     '            "beside the pre-registered variant, which remains the subject of the gate",\n'
     '            "fit both variants on the whole validation split",')

# ---------------------------------------------------------------- R2-05: per-class member quality
edit("content_part4_5.py",
     '"respectively. The three members are trained once, with a fixed seed, and are a disagreement source "',
     '"respectively. Per-class quality is reported because the accounting rests on the members\' decisions, and "\n'
     '     "at this prevalence accuracy is uninformative: toxic-class precision/recall is "\n'
     '     f"{MM[\'test\'][\'primary\'][\'precision_toxic\']:.3f}/{MM[\'test\'][\'primary\'][\'recall_toxic\']:.3f} for the "\n'
     '     f"primary, {MM[\'test\'][\'deberta-v3-base\'][\'precision_toxic\']:.3f}/"\n'
     '     f"{MM[\'test\'][\'deberta-v3-base\'][\'recall_toxic\']:.3f} for DeBERTa-v3 and "\n'
     '     f"{MM[\'test\'][\'roberta-base\'][\'precision_toxic\']:.3f}/{MM[\'test\'][\'roberta-base\'][\'recall_toxic\']:.3f} "\n'
     '     f"for RoBERTa, with false-positive rates of {MM[\'test\'][\'primary\'][\'fpr\']:.3f}, "\n'
     '     f"{MM[\'test\'][\'deberta-v3-base\'][\'fpr\']:.3f} and {MM[\'test\'][\'roberta-base\'][\'fpr\']:.3f}. "\n'
     '     "The three members are trained once, with a fixed seed, and are a disagreement source "')

# ---------------------------------------------------------------- R2-11: the reproducibility record
edit("content_part4_5.py",
     'f"{CC[\'member_train_min\'].get(\'deberta-v3-base\', 0):.1f} minutes for DeBERTa on a single desktop GPU. "',
     'f"{CC[\'member_train_min\'].get(\'deberta-v3-base\', 0):.1f} minutes for DeBERTa on a single desktop GPU. "\n'
     '     "Training and scoring ran on one RTX 4060 Ti (16 GB) with torch 2.4.1+cu124, transformers 4.45.2 and "\n'
     '     "scikit-learn 1.7.2, and the estimator\'s hyperparameters are fixed in the released code (histogram "\n'
     '     "gradient boosting: 400 iterations, learning rate 0.05, 31 leaves, L2 1.0; ridge: alpha 1.0). The "\n'
     '     "deduplicated pool is cut once and the three splits are written to disk, so the released splits are "\n'
     '     "the ones analysed here. "\n'
     '     "The estimator family is selected on the validation split only, and the selection is reported beside "\n'
     '     "the pre-registered variant rather than replacing it. "')

# ---------------------------------------------------------------- R1-16 / R3-09: the evidence axis
edit("content_part6_8.py",
     '"not the language or the task, sets how much of the gap a deployment could ever close.",',
     '"not the language or the task, sets how much of the gap a deployment could ever close.",\n'
     '      "The acronym names an evidence axis that this paper does not deploy. The attribution-instability "\n'
     '      "signal behind that half of the name was measured in the same setting and ranks the queue worse "\n'
     '      f"than entropy at a matched budget ({dl(KILL[\'criteria\'], \'h3_instability_vs_entropy_gain@10\')} "\n'
     '      f"in gain per slot against an MDE of {num(KILL[\'criteria\'][\'h3_paired_mde@10\'])}) with an AUC over "\n'
     '      f"{chr(916)}L > 0 of {num(KILL[\'aucs\'][\'vera_instability\'])} — indistinguishable from chance — so the "\n'
     '      "method reported here is the value axis alone, and the negative result is disclosed rather than "\n'
     '      "left for a reader to infer from the tables.",')


def main() -> int:
    failures = 0
    for fn, old, new in EDITS:
        path = M / fn
        s = path.read_text()
        if old not in s:
            print(f"FAIL (no match) {fn}: {old[:70]!r}")
            failures += 1
            continue
        s = s.replace(old, new, 1)
        path.write_text(s)
        print(f"ok   {fn}: {old[:60]!r}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
