# SARA — Signed-Value Allocation of Review Attention

Code, configuration and result artefacts for the manuscript **SARA: Signed-Value Allocation of Review
Attention for Content Moderation Under a Fixed Human-Review Budget** (Thanh Le, Thien Khai Tran).

The release covers the five moderation corpora (Civil Comments, HateXplain, Wikipedia Detox, Measuring
Hate Speech, Gab Hate Corpus), the annotation-informed ceiling diagnostics, the L2D and plug-in baselines,
the reviewer-model sensitivity checks, the review-policy checks (fixed-budget / positive-only / cost-aware)
and the leave-one-annotator-out check.

## Layout

| Path | What it is |
|---|---|
| `src/vera/` | core package: metrics, review value, data loaders, calibration helpers |
| `scripts/` | every analysis script used to produce the result artefacts (m1–m9 and earlier runs) |
| `configs/` | cost matrices and protocol configuration |
| `numbers/` | result artefacts as JSON/CSV, including `M5_POSITIVE_ONLY.json`, `M6_BASELINE_SEEDS.json`, `M7_LEAVE_ONE_OUT.json`, `M8_RETHRESHOLD.json`, `M9_TEXT_BASELINE.json` |
| `docs/` | argument record, experiment ledger, figure table, method card, venue floor |
| `requirements.txt` | Python dependencies |

## Reproducing the reported numbers

The headline artefacts are produced by:

- `scripts/m2_decision_policy.py` — deployable decision policies and plug-in audits
- `scripts/m3_*`, `scripts/m4_*` — shuffled diagnostics, ablations, seed variance
- `scripts/m5_positive_only.py` — fixed-budget vs positive-only vs cost-aware review (`numbers/M5_POSITIVE_ONLY.json`)
- `scripts/m6_baseline_seeds.py` — L2D and plug-in ensemble baselines per seed 42–46 (`numbers/M6_BASELINE_SEEDS.json`)
- `scripts/m7_leave_one_out.py` — leave-one-annotator-out check on HateXplain and AfriHate-Amharic (`numbers/M7_LEAVE_ONE_OUT.json`)
- `scripts/m8_rethreshold_baselines.py` — five-seed V_reg / L2D / plug-in comparison on the cost-aware re-thresholded decision (`numbers/M8_RETHRESHOLD.json`)
- `scripts/m9_text_baseline.py` — text-only review-value estimator (TF-IDF + ridge) on the same five seeds (`numbers/M9_TEXT_BASELINE.json`)

The public benchmark datasets are not redistributed here; obtain them from their original authors.
Exact configurations of each fit, seeds and cost matrices are in `configs/` and in the corresponding
artefact JSON files. Some scripts expect datasets under the paths documented in their docstrings.

## Data and code availability

This repository snapshot is deposited with the protocol records and five-seed tables in Zenodo:
<https://doi.org/10.5281/zenodo.25753046> (concept DOI; latest version).
The Zenodo release also carries the pre-registrations, dated change ledger, harmonized protocol and the
AfriHate-Amharic artefacts.

## Licence

The code and derived artefacts in this repository are released under the Creative Commons Attribution
4.0 International licence (CC BY 4.0), <https://creativecommons.org/licenses/by/4.0/>.
