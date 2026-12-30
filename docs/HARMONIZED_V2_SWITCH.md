# Harmonized v2 switch: v1 out, v2 as the paper's main results

Decision by Josh, 2026-12-29 (clarify):

1. v1 is removed from the paper. No "pre-registered" wording for v1, no mention of v1 verdicts; the
   paper describes the harmonized protocol (rules frozen 2026-12-28) as its protocol.
2. Civil Comments is moved to the five-seed replication arm for the WHOLE paper (one arm only).
   All analyses that currently read the accounting-arm features are re-run on the replication arm.
3. Verdict labels: "harmonized positive" for Civil Comments, Measuring Hate Speech, Wikipedia Detox;
   "not positive" for HateXplain and Gab Hate Corpus, with the failing condition named
   (HateXplain 3/5 seeds clear DET; GHC 3/5 and only one non-degenerate seed).
4. Supplement: Appendix B becomes the v2 rule table; Appendix U becomes the full five-seed table
   (all five corpora, degenerate flags, 20-permutation controls); Amendment 1 and seed-dependent
   wording removed; Appendix E merged into the new block.

## Frozen source of truth

`artifacts/sara_harmonized_v2/` (protocol sha256 `afa19964...`):
PROTOCOL_FROZEN_v2.md, protocol_frozen_v2.json, harmonized_seed_results.csv,
harmonized_summary.json, harmonized_report.md, new_artifacts_sha256.txt.

Verdicts: CC positive (5/5 clear DET, non-degenerate 2, mean 0.356 vs DET 0.184, control z +0.23);
MHS positive (4/5, 5 non-degenerate, mean 0.483 vs 0.289, control z -1.44);
Detox positive (5/5, all non-degenerate, mean 0.552 vs 0.060, control z +2.08);
HX not positive (3/5 clear, control z +0.45); GHC not positive (3/5 clear, 1 non-degenerate, control pass).

## New Civil Comments arm (step 1, done)

- `scripts/cc_repl_features.py` builds `results/cc_repl/features_cc_{dev,test}.json` and member copies
  from `numbers/seeds/seed42/member_*.json` (the replication arm seed used for the main fit; seeds
  43-46 remain the dispersion in the verdict table).
- `scripts/d3_baselines.py`: `load_binary("cc")` honours `VERA_CC_DIR` (default `results/cc`).
- `results/cc_repl/stageb.json` (cc_estimator.py on the new arm): V_reg_UD delta@10 = +0.431 (DET 0.185,
  CI 0.304-0.561), V_reg_UD_linear +0.393 (DET 0.157), entropy gain 0.401 (was 0.417), oracle 1.609
  (was 1.465), dev CV selects linear (0.870) as before, shuffled control AUC 0.484 (was 0.495).

## Step 2 (running): CC analysis suite on the new arm

`scripts/hv2_cc_rerun.sh` on ubuntu-2 (tmux `sara_ccrepl`), `VERA_CC_DIR=results/cc_repl`, outputs to
`numbers/_cc_repl/*_cc.json` (or `*_all.json` where the script has no --corpora):
d3_baselines, m1_finite_annotator, m2_decision_policy, m2_calibration, m4_ablation, m4_ablation_ci,
queue_composition, ratio_composition, cost_ratio_sweep_ext, reviewer_sensitivity, p4_policy_pilot,
d3_ceiling_consensus, d3_consensus_deployable, m5_bootstrap_audit, m4_seed_variance, m3_shuffled_diagnostic,
p9_transfer_multiseed.

## Step 3: merge + local artifacts

- backup `numbers/*.json` to `archives/20261229_harmonized_v2/numbers_v1/` first, then merge the cc
  entries of the new outputs into the numbers files (other corpora unchanged).
- `manuscript/build_stats.py` reads results/cc/stageb.json and results/cc/step1_deterministic.json;
  these two paths must either be re-pointed to results/cc_repl or the two files rebuilt there.
- figures that carry CC numbers need regenerating; check `scripts/make_figures_vera.py` inputs.

## Step 4: manuscript text

- Abstract, Section 1 contribution (2), Section 4.4 gate text, Section 5.2, 5.4, 5.5, 5.6, 6.1, 6.2,
  Section 7, Conclusion: replace v1 verdicts/labels and all v1 CC numbers; new Table 9 (verdicts v2);
  add the five-seed table.
- Delete v1-only wording: "pre-registered rule", "unresolved", "KILL", "Amendment 1", "seed-dependent",
  "registered seed", "post hoc seed refits", "two arms" note in Section 7, Appendix B gate table,
  Appendix U (replaced), Appendix E merge.
- Table 5/6/7/8/10 + notes get the new CC numbers from the re-run.

## Step 5: supplement + gates + delivery

- rebuild supplement (Appendix B/U replaced, Amendment 1/seed-dependent dropped),
- preflight, paper_ready, render, Drive sync (docx + PDF + kit), kit md5 update, DECISIONS entry.


## Progress 2026-12-29 ~07:45

- Suite rerun done all rc=0; outputs pulled; merged cc into numbers: D3_BASELINES, M1_FINITE_ANNOTATOR,
  M2_DECISION_POLICY, CALIBRATION_REPORT, M4_ABLATION, M4_ABLATION_CI, QUEUE_COMPOSITION,
  RATIO_COMPOSITION, COST_RATIO_SWEEP, REVIEWER_ACCURACY_SENSITIVITY, P4_POLICY_PILOT,
  D3_CEILING_CONSENSUS, M5_BOOTSTRAP_AUDIT, M3_SHUFFLED_DIAGNOSTIC (cc part), P9_TRANSFER_MULTISEED (whole file).
  Non-cc corpora verified byte-identical before the merge. Backups in archives/20261229_harmonized_v2/.
- Step 1 rerun on the repl arm (VERA_CC_DIR results/cc_repl, VERA_CC_OLD numbers/seeds/seed42/member_xlm-roberta-base.json)
  -> results/cc_repl/step1_deterministic.json (mean slot value 0.073, share flip 0.095; entropy 0.401, oracle 1.609).
- Sweeps rerun on repl features: sweep_cc_r2 delta 0.045 [-0.002, 0.093] mde 0.068; r10 1.122 mde 0.402.
- Member swaps rerun on repl arm from stored seed-42 member probabilities (cc_repl_features --primary ...):
  deberta swap delta 0.387 (mde 0.167) headroom 0.337; roberta swap 0.353 (mde 0.158) 0.315.
  -> results/cc_repl_swap_{deberta-v3-base,roberta-base}/stageb.json.
- build_stats.py: cc paths -> cc_repl/stageb.json, cc_repl/sweep_cc_r*.json, cc_repl/step1_deterministic.json
  (both step1 tags), cc_repl_swap_*/stageb.json. stats.json rebuilt (CC numbers all from repl arm).
- build_draft.py FAILS at content_part4_5.py:869 (identity-check paragraph: no max_abs_delta in repl features).
  Next: text rewrite (v1 wording out: pre-registered/unresolved/KILL/Amendment 1/seed-dependent/registered
  seed/two arms; Table 9 rebuilt from harmonized v2; five-seed table; CC numbers in prose from stats),
  then the three pass layers (their old->new prefixes contain old numbers and must be re-based),
  supplement Appendix B/U/E rewrite, gates, render, Drive + kit.

## 29/12 ~12:20 - text phase done, preflight PASS

- Main docx rebuilt (build_draft -> build_zotero_fields --apply --bibl --author-date -> manuscript/_ipm/SARA_manuscript.docx); supplement rebuilt
  (manuscript/supplement/SARA_supplement.docx, 191 paras, 36 tables, 6 refs).
- preflight.py --project . --quiet: PREFLIGHT PASS (all gates; manual proofread + figure-review not run).
- Appendix B = harmonized five-seed rule + gate_table_v2 (from artifacts/sara_harmonized_v2/harmonized_summary.json);
  Appendix W (built as U) rewritten: content_appendix_w.py now reads harmonized_summary and prints 25 per-seed rows,
  5 summary rows, 25 member-F1 rows; prose in supplement_pass6/6b replaced.
- Appendix E, N, O removed (APPENDIX.extend calls commented in content_part6_8); their pass entries deleted from
  supplement_pass6/6b; references retargeted to Appendix U/B or dropped; TOC rows E/N/O removed, B/U rows updated.
- v1 terms: main + supp grep = 0 (unresolved, KILL, Amendment 1, seed-dependent, registered, pre-register).
- OPEN: appendix letters now A-D, F-M, P-V (gaps E,N,O) - TOC rows match this. Re-letter to A-S not done yet.
- NOT done: drive_sync push, submission kit refresh, paper_ready.py, render check.

## 29/12 ~13:40 - appendices compacted A-S, drive pushed

- Appendix letters compacted to A-S: editorial_pass._reletter now runs a second map (_LET2) after the
  first one; TOC rows and the supplement intro note updated; tighten/narrative pass appendix refs remapped
  (they are applied after relettering); build_supplement intro "Appendix A to Appendix S".
- Fixed preflight FAIL that the edits introduced: 'rather than' in the Section 7 seed paragraph
  (-> 'and not through'), and the front-matter Data and code availability line (protocol record, five-seed
  tables, dated change ledger).
- Final chain: build_draft -> build_zotero_fields (72/73 fields intact) -> manuscript/_ipm/SARA_manuscript.docx
  (md5 ea2f61fa887eeb29a1eb9846a5205829, 34 pp) and manuscript/supplement/SARA_supplement.docx
  (md5 647ec1a11d80606b08892bd28ad9cdd4, 24 pp, 36 tables) -> preflight PASS -> paper_ready 8 PASS / 0 FAIL / 4 WARN.
- Kit refreshed: 01, 05 byte copies; 03 cover letter regenerated (v2 numbers, 547 words); 00 md5 block and
  06 checklist facts updated (34/24 pp, 36 tables, 19 letters A-S, abstract 246 words).
- Drive push: docx id 1-0m..., supplement id 1Vpy... both md5 match True + PDFs match True.
- Drive kit folder submission_kit_20261223 pushed 29/12 (same 8 file ids, PATCH media; old bytes backed up in
  archives/20261229_harmonized_v2/drive_kit_v1/). 7 of 8 were stale, not only 01/05: 00_UPLOAD_ORDER.md,
  01 manuscript, 02 title page, 03 cover letter (.docx + .md), 05 supplement, 06_SUBMIT_CHECKLIST.md;
  04 highlights already matched. md5 verified after upload (meta = download = local) for all 7; the 6 figures
  in kit/figures matched the Drive ids before upload and were not touched.
- OPEN: two MANUAL gates (proofread, figure-review) and 4 paper_ready WARNs.

## 29/12 ~13:10 - reviewer sync pass done

- CC numbers still carrying the old arm fixed across MS + supplement (D+pred vs U+D is three of five corpora;
  Table 6 CC 0.802 vs 0.831; L2D sentence reversed; 13.5%/-0.2%/72.3/0.618/0.646/3.5x/0.060/etc.);
  content_v2_signals + content_v3_v4 now read results/cc_repl (C.2, D.1, D.3); PARETO_COMPUTE_GAIN regenerated.
- artifacts/sara_harmonized_v2 rebuilt with scripts/build_harmonized_v2.py: CC control 0.495->0.484 (z -0.43),
  seed rows unchanged; backup in archives/20261229_harmonized_v2/harmonized_dir_pre/.
- Figures 3-6 + Fig 7 regenerated from stats.json.
- Audit scripts/audit_harmonized_sync.py PASS; preflight PASS; paper_ready 8/0/4.
- md5: MS 72bb4205181951a84b8bbdf1cd4194d5 (35 pp), SUPP 37c42f9d5fadbc35c7227dba80c41105 (24 pp);
  cover 03 docx 2fc5a991... ; Drive docx/supp/PDF + kit (11 files incl. Figures 2-6) pushed, md5 match.
