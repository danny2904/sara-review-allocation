#!/usr/bin/env bash
# Step 1 — Civil Comments replication, end to end (data -> detector -> accounting).
# Run:  nohup bash scripts/run_step1.sh > logs/run_step1.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/toxkgvi-gpu-ft/bin/python
mkdir -p logs results/cc data/cc

echo "== STEP1 PREPARE $(date -Is) =="
$PY scripts/cc_prepare.py > logs/step1_prepare.log 2>&1
echo "PREPARE_EXIT=$?"

echo "== STEP1 DETECTOR $(date -Is) =="
if [ ! -f results/cc/detector_seed42.json ]; then
  $PY scripts/train_cc_detector.py > logs/step1_detector.log 2>&1
fi
echo "DETECTOR_EXIT=$?"

echo "== STEP1 ACCOUNTING $(date -Is) =="
$PY scripts/cc_accounting.py --bootstrap-iters 4000 > logs/step1_accounting.log 2>&1
echo "STEP1_EXIT=$?"
echo "== STEP1 END $(date -Is) =="
