# EXPERIMENT_LEDGER — VERA (Information Processing & Management, Q1)

Một trang: **khai bằng chứng thực nghiệm đã có, và trỏ tới chỗ in ra nó**. Chuẩn 19 dòng:
`viet-bao-khoa-hoc-nghiem-tuc/references/experiment-evidence-standard.md`. Máy kiểm:
`scripts/evidence_gate.py --docx manuscript/_ipm/VERA_manuscript.docx --ledger docs/EXPERIMENT_LEDGER.md`
(preflight tự truyền `docs/EXPERIMENT_LEDGER.md` khi tệp này có, card `evidence` là report-only).

Nguồn của từng con số: bản dựng `manuscript/_ipm/VERA_manuscript.docx`, `stats.json` (từ `results/`), ghi chú
trong `notes/`; không số nào gõ tay ở đây. Điền ngày 2026-12-16.

| # | key | value | evidence |
|---|---|---|---|
| 1 | verdict_table | 3 rows, one per RQ, verdicts Supported / Partly supported / Not supported, the number behind each named | Table 8, Section 5.5 |
| 2 | main_table_dispersion | every compared cell carries its 95% paired-bootstrap interval and the MDE beside the point difference | Table 4, Table 6, Table C.1 |
| 3 | multiplicity | no p-values: the endpoint is a gain per slot with a 95% paired-bootstrap interval and a win proportion Pr_boot (4,000 resamples); no family to correct | Section 4.4 |
| 4 | near_duplicate_control | Civil Comments 5000 validation and 5000 test items are drawn disjointly from a deduplicated streamed pool of 60000 training items | Section 4.1 |
| 5 | baseline_count | 21 signals in the inventory, 20 comparators scored against the entropy reference under one protocol on both corpora | Table C.1, Table C.2 |
| 6 | code_data_statement | an anonymised frozen package (split manifests, checkpoints, per-item predictions, table-to-artefact map) supplied to the editor on request; public release upon acceptance | Data availability statement |
| 7 | comparator_provenance | every comparator is re-computed from the frozen member checkpoints and per-item scores, not borrowed; the two annotation-informed ceilings and the oracle are declared label-derived bounds | Section 4.2, Appendix C |
| 8 | model_selection | family chosen on the validation split only, by five-fold cross-validation scored with the endpoint; thresholds and hyperparameters fixed there, test split read once | Section 4.4 |
| 9 | seeds_protocol | one fit per member at seed 42 for every body number; replication refits three encoders at seeds 42, 43 and 44 | Appendix E, Table E.1 |
| 10 | resample_unit | paired bootstrap resampling test items and re-ranking every signal inside each resample (4,000 resamples), members held fixed | Section 4.4 |
| 11 | effect_size_ci | point difference in gain per slot against entropy with 95% percentile interval; MDE = 2.8 SD of the paired difference at 80% power (two-sided alpha 0.05) | Section 4.4 |
| 12 | ablation | feature-block ablations: primary state alone (U), ensemble disagreement alone (D), both; round-trip and neighbourhood blocks on HateXplain | Section 5.4, Table 5 |
| 13 | confirmation_partition | four configuration cells pre-registered on HateXplain with a fixed direction rule, reported apart from the exploratory tables | Appendix G, Table G.1, Section 5.4 |
| 14 | release_artifacts | table-to-artefact map: numbers/ and results/ JSON per table, RELEASE_MANIFEST.md for the public release on acceptance | Appendix L, Data availability statement |
| 15 | weakest_link | one fit per member: the item-level intervals cannot speak to training variation, and one XLM-R fit is degenerate (AP 0.306 vs 0.675) | Section 7, Appendix E |
| 16 | group_level_inference | n/a — ACER-only key; endpoint is item-level, no group-level hypothesis is claimed (recorded in docs/DECISIONS.md) | n/a |
| 17 | multiplicity_families | n/a — ACER-only key; win-proportion endpoint, no p-value families exist to correct | n/a |
| 18 | near_duplicate_multichannel | n/a — ACER-only key; text-only corpora, near-duplicate controlled on the text channel by the deduplicated pool | Section 4.1 |
| 19 | factorial_design | n/a — ACER-only key; the ablations are single-block removals (U, D, U+D), not a full factorial grid | Section 5.4 |
