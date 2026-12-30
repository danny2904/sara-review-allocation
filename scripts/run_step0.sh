#!/usr/bin/env bash
# VERA Step 0 end-to-end: train the detector, then run the kill-test.
# Usage on ubuntu-2:  nohup bash scripts/run_step0.sh > logs/run.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/toxkgvi-gpu-ft/bin/python
mkdir -p logs results
echo "== train detector $(date -Is) =="
$PY scripts/train_detector.py; echo "TRAIN_EXIT=$?"
echo "== kill-test $(date -Is) =="
$PY scripts/killtest.py --detector results/detector_seed42.json; echo "KILLTEST_EXIT=$?"
echo "== done $(date -Is) =="
