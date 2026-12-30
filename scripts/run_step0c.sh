#!/usr/bin/env bash
# Step 0C on ubuntu-2: ensemble -> round-trip -> family-C features.
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/toxkgvi-gpu-ft/bin/python
mkdir -p logs results/ensemble

echo "== sacremoses $(date -Is) =="
$PY -m pip install --quiet sacremoses && echo "sacremoses ok"

echo "== ensemble detectors $(date -Is) =="
$PY scripts/train_ensemble.py
echo "ENSEMBLE_EXIT=$?"

echo "== round-trip dev $(date -Is) =="
$PY scripts/backtranslate.py --split dev
echo "BT_DEV_EXIT=$?"

echo "== round-trip test $(date -Is) =="
$PY scripts/backtranslate.py --split test
echo "BT_TEST_EXIT=$?"

for SPLIT in dev test; do
  echo "== family-C features ($SPLIT) $(date -Is) =="
  $PY scripts/features_c.py --split "$SPLIT"
  echo "FEATURES_C_${SPLIT}_EXIT=$?"
done

echo "== done $(date -Is) =="
