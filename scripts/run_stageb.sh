#!/usr/bin/env bash
# Stage B — Civil Comments estimator, end to end:
#   extra members -> deployable/ceiling features (dev + test) -> two-tier estimator.
# Protocol: notes/STAGEB_PREREG.md
# Fail-fast: a failed stage stops the chain instead of burning GPU on a doomed downstream step.
# Run from the repo root:  bash scripts/run_stageb.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/toxkgvi-gpu-ft/bin/python
mkdir -p logs results/cc

stage() { echo "== $* $(date -Is) =="; }

stage STAGEB MEMBERS
if ! $PY scripts/train_cc_members.py --models roberta-base microsoft/deberta-v3-base > logs/stageb_members.log 2>&1; then
  echo "MEMBERS_FAILED — see logs/stageb_members.log"; exit 1
fi
echo "MEMBERS_EXIT=0"

stage STAGEB FEATURES DEV
if ! $PY scripts/features_cc.py --split dev > logs/stageb_features_dev.log 2>&1; then
  echo "FEATURES_DEV_FAILED — see logs/stageb_features_dev.log"; exit 1
fi
echo "FEATURES_DEV_EXIT=0"

stage STAGEB FEATURES TEST
if ! $PY scripts/features_cc.py --split test > logs/stageb_features_test.log 2>&1; then
  echo "FEATURES_TEST_FAILED — see logs/stageb_features_test.log"; exit 1
fi
echo "FEATURES_TEST_EXIT=0"

stage STAGEB ESTIMATOR
if ! $PY scripts/cc_estimator.py --bootstrap-iters 4000 > logs/stageb_estimator.log 2>&1; then
  echo "ESTIMATOR_FAILED — see logs/stageb_estimator.log"; exit 1
fi
echo "ESTIMATOR_EXIT=0"

stage STAGEB END
