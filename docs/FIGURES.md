# FIGURES — VERA manuscript (Information Processing & Management)

Contract for the ten figures the build emits. Fig. 1 is the pipeline: HTML master
`figures/fig_pipeline.html` (built 19/12/2026 in the light solid-panel grammar; PNG export
`figures/fig_pipeline.png`, 3200 x 1712; the previous drawio master + pdf/svg are in
`archives/20261219_fig1_html/`), spec `docs/FIG1_SPEC.json`, caption in `manuscript/content_part3.py`. Figures 2–10
are measured plots: `scripts/make_figures_vera.py` writes Figs 2–8 and `scripts/make_appendix_figs.py`
writes Figs 9–10; both write a `.png` (for the `.docx`) and a `.pdf` master beside it, and the `source`
column names that master.
Fig. 7 (harmonized five-seed panel) reads `artifacts/sara_harmonized_v2/harmonized_seed_results.csv` and
`harmonized_summary.json`; Fig. 8 (policy total harm) reads `manuscript/stats.json` (`rev4.m2_policy`,
`rev4.c5_ghc.policy`, `dev_cv`), the same artefact Table 10 prints.

Row order is the print order of the `.docx`: row 5 is `fig_budget_and_auc` and row 9 is `fig_budget_curve`
(the two names are easy to swap — check the embedded image against `figures/*.png` md5 after any rebuild).
The `archetype` column uses the names of `ve-so-do-drawio/references/archetypes.md`: `measured-quantity`
for one panel, `small multiples` for a two-panel figure.

| # | claim | spec | source | type | placement | archetype | insets | grand | critic |
|---|---|---|---|---|---|---|---|---|---|
| 1 | the VERA pipeline estimates decision-conditioned expected-loss reduction ΔL from deployable U/D features (including pred), allocates fixed budget C·n, and reports an annotation-informed oracle only as diagnostic upper bound | docs/FIG1_SPEC.json | figures/fig_pipeline.html | pipeline | 454 | composite main-flow + reporting band | none | no | r7 (Có) |
| 2 | the value of one review slot as a function of the annotation fraction f, for the two binary decisions | – | figures/fig_value_function.pdf | data | 454 | measured-quantity | – | no | – |
| 3 | the accounting at a 10% budget: what one queue item is worth under the pluralistic reviewer, per dataset | – | figures/fig_accounting.pdf | data | 454 | small multiples | – | no | – |
| 4 | the deployable tier against the annotation-informed ceiling at a 10% budget: headroom closed | – | figures/fig_two_tier.pdf | data | 454 | small multiples | – | no | – |
| 5 | headroom closed as the review budget grows per tier, and the same signals sorted by AUC against the value they buy per slot | – | figures/fig_budget_and_auc.pdf | data | 454 | small multiples | – | no | – |
| 6 | the deployable tier and the ceiling under a pluralistic and a consensus reviewer, and the rules a deployment already has at matched budget | – | figures/fig_reviewer_and_rules.pdf | data | 454 | small multiples | – | no | – |
| 7 | the harmonized five-seed panel: each corpus's five seeds against their own DET, mean, clean mean and verdict | – | figures/fig_seed_panel.pdf | data | 454 | small multiples | – | no | – |
| 8 | the two levers of Table 10 on one scale: argmax no review, cost-aware threshold no review, joint policy with the 10% review budget | – | figures/fig_policy_harm.pdf | data | 454 | measured-quantity | – | no | – |
| 9 | the slot value of the reviewed set in cost-matrix units with the paired interval, and the share of the oracle gap the ranking closes, across budgets | – | figures/fig_budget_curve.pdf | data | 454 | small multiples | – | no | – |
| 10 | the AUC census behind the kill: one bar per candidate signal, with the shuffled control | – | figures/fig_auc_census.pdf | data | 454 | measured-quantity | – | no | – |

**Supplementary figures (2026-12-17, review 2 fix-plan §4.1; renumbered 9–10 on 2026-12-29 when two main
figures were added).** Figures 9–10 (`fig_budget_curve`, `fig_auc_census`) are rendered into the separate
`manuscript/supplement/SARA_supplement.docx` (Appendices E and F); the main text carries Figs 1–8. The rows
above stay the shared contract with `make_appendix_figs.py`.
