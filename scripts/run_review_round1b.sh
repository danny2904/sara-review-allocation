#!/usr/bin/env bash
# Review round 1, part B — resume after the first driver was killed mid-Phase 4, with the HateXplain score
# convention fixed as well.
#
#   Phase 2'  HateXplain features under the paper's convention (deterministic pass as the score, seeded
#             dropout-active passes for mc_var_total) + the ceiling/estimator re-run.
#   Phase 6'  the Step 0 kill-test rebuilt from those deterministic scores, so the evidence-axis numbers
#             the limitations section now discloses come from the same convention as everything else.
#   Phase 4'  cost-ratio sweep 2:1 and 10:1 on both datasets.
#   Phase 5'  primary-member swap on Civil Comments (deberta-v3-base, roberta-base).
#   Phase 3'  regenerate the cell diff against the frozen artefacts.
#
# Run inside tmux so an ssh teardown cannot kill it:
#   tmux new-session -d -s vera_b 'bash scripts/run_review_round1b.sh'
set -uo pipefail
cd "$(dirname "$0")/.."

PY=~/miniconda3/envs/toxkgvi-gpu-ft/bin/python
STAMP=$(date +%Y%m%d_%H%M)
BASE="results/archive_pre_review1_20261009_0856"      # the frozen artefacts from part A
ARCH="results/archive_pre_review1b_${STAMP}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs "$ARCH"

step() { echo "== $* $(date -Is) =="; }
run()  { echo "--- $*"; "$@" || { echo "STEP_FAILED: $*"; exit 1; }; }

step "ARCHIVE part-B inputs"
cp -p results/features_dev.json results/features_test.json results/hx_two_tier.json \
      results/killtest_seed42.json results/HX_TWO_TIER_REPORT.md "$ARCH/" 2>/dev/null
ls -la "$ARCH" | tail -6

step "PHASE 2' HateXplain — deterministic score, seeded MC variance"
run $PY scripts/features.py --split dev --ckpt results/ckpt_seed42 --out results/features_dev.json --skip-instability
run $PY scripts/features.py --split test --ckpt results/ckpt_seed42 --out results/features_test.json --skip-instability
run $PY scripts/hx_ceiling.py --bootstrap-iters 4000

step "PHASE 6' Step 0 kill-test from the deterministic scores"
run $PY scripts/build_detector_from_features.py --features results/features_test.json \
    --template results/detector_seed42.json --out results/detector_hx_deterministic.json
run $PY scripts/killtest.py --detector results/detector_hx_deterministic.json --skip-instability \
    --out results/killtest_seed42.json --report results/STEP0_REPORT.md

step "PHASE 4' cost-ratio sweep"
for r in 2 10; do
  run $PY scripts/cc_estimator.py --config "configs/sweep_cc_r${r}.json" \
      --out "results/cc/sweep_cc_r${r}.json" --report "results/cc/SWEEP_CC_r${r}.md" --bootstrap-iters 4000
  run $PY scripts/hx_ceiling.py --config "configs/sweep_hx_r${r}.json" \
      --out "results/hx_sweep_r${r}.json" --report "results/SWEEP_HX_r${r}.md" --bootstrap-iters 4000
done

step "PHASE 5' primary-member swap on Civil Comments"
for m in deberta-v3-base roberta-base; do
  mkdir -p "results/cc/swap_${m}" "results/cc/members_no_${m}"
  rm -f "results/cc/members_no_${m}"/*.json
  for f in results/cc/member_*.json; do
    case "$(basename "$f")" in *"$m"*) continue ;; esac
    cp -p "$f" "results/cc/members_no_${m}/"
  done
  run $PY scripts/features_cc.py --config "configs/swap_${m}.json" --split dev \
      --primary-ckpt "results/cc/ckpt_stageb_${m}" --primary-json "results/cc/member_${m}.json" \
      --members-dir "results/cc/members_no_${m}" --out "results/cc/swap_${m}/features_dev.json"
  run $PY scripts/features_cc.py --config "configs/swap_${m}.json" --split test \
      --primary-ckpt "results/cc/ckpt_stageb_${m}" --primary-json "results/cc/member_${m}.json" \
      --members-dir "results/cc/members_no_${m}" --out "results/cc/swap_${m}/features_test.json"
  run $PY scripts/cc_estimator.py --config "configs/step1_cc.json" \
      --features-prefix "results/cc/swap_${m}/features" \
      --out "results/cc/swap_${m}/stageb.json" --report "results/cc/swap_${m}/SWAP_${m}.md" --bootstrap-iters 4000
done

step "PHASE 3' cell diff against the frozen artefacts"
{
  echo "# Review round 1 — cell diff against the frozen artefacts"
  echo
  echo "Frozen = ${BASE} (the artefacts the submitted numbers were printed from). CC was re-run with seeded"
  echo "dropout variance; HateXplain was re-run with the deterministic score convention the paper states"
  echo "(an intermediate run with a seeded MC-mean score was discarded as inconsistent with that claim)."
  echo
  echo "## Civil Comments — rows and auc"
  $PY scripts/diff_artifacts.py --old "$BASE/stageb.json" --new results/cc/stageb.json --keys rows,auc --tol 5e-4
  echo
  echo "## HateXplain — targets"
  $PY scripts/diff_artifacts.py --old "$BASE/hx_two_tier.json" --new results/hx_two_tier.json --keys targets --tol 5e-4
} > results/REVIEW1_MCSEED_DIFF.md
cat results/REVIEW1_MCSEED_DIFF.md

step "DONE"
echo "REVIEW1B_COMPLETE $(date -Is)" > "results/REVIEW1B_COMPLETE_${STAMP}.txt"
