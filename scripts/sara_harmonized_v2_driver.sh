#!/usr/bin/env bash
# sara_harmonized_v2_driver.sh — ubuntu-2 driver for the harmonized v2 run.
# Order: (1) HX 20-permutation AUC null (CPU), (2) Gab Hate Corpus seeds 43-46 (GPU train + CPU analysis),
#        (3) Wikipedia Detox seeds 45-46 (GPU train per member + CPU features/estimate).
# Frozen rules: artifacts/sara_harmonized_v2/PROTOCOL_FROZEN_v2.md
set -uo pipefail
cd /mnt/ssd1tb/project/vera
export HF_HOME=/mnt/ssd1tb/ubuntu_moved/cache_huggingface
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PY=$HOME/miniconda3/envs/toxkgvi-gpu-ft/bin/python
GPU=/mnt/ssd1tb/.gpu/gpujob.sh
LOG=logs/harmonized_v2_driver.log
mkdir -p logs numbers/ghc_harmonized_v2

stamp() { echo "=== $(date -Is) $* ===" >> "$LOG"; }

run_gpu() {  # label logfile cmd...
  local label=$1
  local logf=$2
  shift 2
  local attempt rc
  for attempt in $(seq 1 16); do
    echo "--- attempt $attempt $label $(date -Is)" >> "$LOG"
    "$GPU" run alex "$label" -- "$@" >> "$logf" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then return 0; fi
    if [ "$rc" -eq 3 ] || [ "$rc" -eq 4 ]; then
      sleep 120
    else
      echo "    fail rc=$rc $(date -Is)" >> "$LOG"
      return "$rc"
    fi
  done
  return 1
}

stamp "START harmonized v2 driver pid=$$"

# ---- 1) HX 20-permutation shuffled-control null (CPU)
stamp "HX shuffled null start"
CUDA_VISIBLE_DEVICES='' "$PY" scripts/hx_shuffled_null.py >> logs/hv2_hx_null.log 2>&1
echo "    rc=$? $(date -Is)" >> "$LOG"

# ---- 2) Gab Hate Corpus: seeds 43, 44, 45, 46
for s in 43 44 45 46; do
  stamp "GHC seed $s members (GPU)"
  run_gpu "hv2-ghc" "logs/hv2_ghc_seed${s}.log" "$PY" scripts/c5_train_members_seed.py --seed "$s"
  echo "    members rc=$? $(date -Is)" >> "$LOG"
  stamp "GHC seed $s analysis (CPU)"
  CUDA_VISIBLE_DEVICES='' "$PY" scripts/c5_ghc_analysis_seed.py --seed "$s" \
    --res "results/ghc_harmonized_v2/seed${s}" \
    --out "numbers/ghc_harmonized_v2/seed${s}.json" >> "logs/hv2_ghc_seed${s}.log" 2>&1
  echo "    analysis rc=$? $(date -Is)" >> "$LOG"
done

# ---- 3) Wikipedia Detox: seeds 45, 46
for s in 45 46; do
  for m in xlm-roberta-base roberta-base deberta-v3-base; do
    stamp "Detox seed $s member $m (GPU)"
    run_gpu "hv2-detox" "logs/hv2_detox_seed${s}.log" \
      "$PY" scripts/multiseed_corpus.py --corpus detox --seed "$s" --stage members --only "$m"
    echo "    member $m rc=$? $(date -Is)" >> "$LOG"
  done
  stamp "Detox seed $s features (CPU)"
  CUDA_VISIBLE_DEVICES='' "$PY" scripts/multiseed_corpus.py --corpus detox --seed "$s" --stage features \
    >> "logs/hv2_detox_seed${s}.log" 2>&1
  echo "    features rc=$? $(date -Is)" >> "$LOG"
  stamp "Detox seed $s estimate (CPU)"
  CUDA_VISIBLE_DEVICES='' "$PY" scripts/multiseed_corpus.py --corpus detox --seed "$s" --stage estimate \
    >> "logs/hv2_detox_seed${s}.log" 2>&1
  echo "    estimate rc=$? $(date -Is)" >> "$LOG"
done

stamp "ALL DONE"
