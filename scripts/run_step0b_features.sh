#!/usr/bin/env bash
# Step 0B feature extraction on ubuntu-2 (GPU pass).
#   dev  : full pass, including evidence instability
#   test : reuses the cached instability scores from the Step 0 kill-test
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/toxkgvi-gpu-ft/bin/python
mkdir -p logs results

echo "== dev features $(date -Is) =="
$PY scripts/features.py --split dev --ckpt results/ckpt_seed42 --out results/features_dev.json
echo "DEV_EXIT=$?"

echo "== test features $(date -Is) =="
$PY scripts/features.py --split test --ckpt results/ckpt_seed42 --out results/features_test.json --skip-instability
echo "TEST_EXIT=$?"

echo "== done $(date -Is) =="
