# L2D (U+D) — method card for the two-expert deferral baseline

Written for SARA (Information Processing & Management), revision 4. This is the implementation of
record for the row the manuscript calls "L2D (U+D)" in Table 4 and re-states in
Supplementary Appendix C. Reproduction check: `scripts/l2d_baseline.py --verify`
(`numbers/L2D_VERIFY.json`).

## What the baseline is, accurately

It is a **two-expert loss-regression deferral baseline**, not the consistent Learning-to-Defer
estimator of Mozannar & Sontag (2020). Those authors fit a joint predictor + deferral policy under
a surrogate loss whose minimiser is an L2D-consistent Bayes rule. The baseline here regresses the
two expert losses separately and ranks by their predicted difference; the manuscript names it
accordingly and cites the L2D literature as the family it comes from, not as the algorithm it
implements.

## Specification

| field | value |
|---|---|
| experts | expert 0 = the deployed detector's decision d_i; expert 1 = the reviewer draw from p_ann |
| action space | {act on d_i, defer to review}; no abstention, no third action |
| expert losses | `L_model(d_i; p_ann) = sum_y p_ann(y) cost(d_i, y)`; `L_review(p_ann) = sum_a p_ann(a) sum_y p_ann(y) cost(a, y)` |
| cost matrix | 10:2 binary (missed toxic 10, false flag 2); HateXplain 3-class matrix (normal→hate 10, normal→offensive 1.5, …) |
| surrogate | two squared-loss regressors `g_model(x) ≈ L_model`, `g_rev(x) ≈ L_review`, fitted separately on dev |
| deferral score | `g_model(x) − g_rev(x)` (expected advantage of a review); the queue is ranked by it |
| architecture | `HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0)` |
| features | block U (6 features: normalised entropy, margin, p_max, p_normal, p_toxic, MC-dropout variance over K=10 passes) plus block D (6 ensemble-disagreement features), 12 columns |
| fitting split | dev split of the corpus, never the test split |
| seeds | 42, 43, 44; the three fits are averaged item by item |
| budget | not used in fitting; the score ranks and the budget cuts the top k (5 / 10 / 20 %) |
| ties | stable descending sort (`np.argsort(-score, kind="stable")`) |
| prediction target | expected loss advantage of deferral, not a probability, not a calibration |

## What it is not

- not calibrated probabilities: no sigmoid, no temperature;
- not the Mozannar–Sontag consistent estimator, and the score is not a Bayes-optimal deferral rule
  under their surplus–cost formulation;
- not trained with the budget in the objective; budget is an evaluation-time constraint.

## Reproduction

```
python3 scripts/l2d_baseline.py --verify
```

prints the gain per slot at the 10 % budget on all four corpora next to the value stored in
`numbers/D3_BASELINES.json` (row `l2d_ud`); the tolerance is 5e-4.
