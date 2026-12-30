#!/usr/bin/env bash
# Step 0C retry: ensemble detectors (after the RoBERTa tokenizer fix), then family-C features.
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/toxkgvi-gpu-ft/bin/python

echo "== ensemble detectors $(date -Is) =="
$PY scripts/train_ensemble.py
echo "ENSEMBLE_EXIT=$?"

for SPLIT in dev test; do
  echo "== family-C features ($SPLIT) $(date -Is) =="
  $PY scripts/features_c.py --split "$SPLIT"
  echo "FC_${SPLIT}_EXIT=$?"
done

echo "== done $(date -Is) =="
