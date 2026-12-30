#!/usr/bin/env bash
# hv2_cc_rerun.sh — re-run the Civil Comments analysis suite on the five-seed replication arm.
# VERA_CC_DIR=results/cc_repl makes d3_baselines.load_binary("cc") read the replication-arm features.
# Every output goes to numbers/_cc_repl/ (merged into numbers/*.json afterwards, after backup).
set -uo pipefail
cd /mnt/ssd1tb/project/vera
export VERA_CC_DIR=results/cc_repl
export CUDA_VISIBLE_DEVICES=""
PY=$HOME/miniconda3/envs/toxkgvi-gpu-ft/bin/python
OUT=numbers/_cc_repl
LOG=logs/hv2_cc_rerun.log
mkdir -p "$OUT"
: > "$LOG"

run() {  # name script args...
  local name=$1; shift
  echo "=== $(date -Is) $name ===" >> "$LOG"
  "$PY" "$@" >> "$LOG" 2>&1
  echo "rc=$? $(date -Is)" >> "$LOG"
}

run d3_baselines         scripts/d3_baselines.py --corpora cc --out "$OUT/D3_BASELINES_cc.json"
run m1_finite            scripts/m1_finite_annotator.py --corpora cc --out "$OUT/M1_FINITE_ANNOTATOR_cc.json"
run m2_policy            scripts/m2_decision_policy.py --corpora cc --out "$OUT/M2_DECISION_POLICY_cc.json"
run m2_calibration       scripts/m2_calibration.py --corpora cc --out "$OUT/CALIBRATION_REPORT_cc.json"
run m4_ablation          scripts/m4_ablation.py --corpora cc --out "$OUT/M4_ABLATION_cc.json"
run m4_ablation_ci       scripts/m4_ablation_ci.py --corpora cc --out "$OUT/M4_ABLATION_CI_cc.json"
run queue_composition    scripts/queue_composition.py --corpora cc --out "$OUT/QUEUE_COMPOSITION_cc.json"
run ratio_composition    scripts/ratio_composition.py --corpora cc --out "$OUT/RATIO_COMPOSITION_cc.json"
run cost_ratio_sweep     scripts/cost_ratio_sweep_ext.py --corpora cc --out "$OUT/COST_RATIO_SWEEP_cc.json"
run reviewer_sensitivity scripts/reviewer_sensitivity.py --corpora cc --out "$OUT/REVIEWER_ACCURACY_SENSITIVITY_cc.json"
run p4_policy_pilot      scripts/p4_policy_pilot.py --corpora cc --out "$OUT/P4_POLICY_PILOT_cc.json"
run d3_ceiling_consensus scripts/d3_ceiling_consensus.py --out "$OUT/D3_CEILING_CONSENSUS_all.json"
run d3_consensus_deploy  scripts/d3_consensus_deployable.py --out "$OUT/D3_CONSENSUS_DEPLOY_all.json"
run m5_bootstrap_audit   scripts/m5_bootstrap_audit.py --out "$OUT/M5_BOOTSTRAP_AUDIT_all.json"
run m4_seed_variance     scripts/m4_seed_variance.py --out "$OUT/M4_SEED_VARIANCE_all.json"
run m3_shuffled          scripts/m3_shuffled_diagnostic.py --out "$OUT/M3_SHUFFLED_DIAGNOSTIC_all.json"
run p9_transfer          scripts/p9_transfer_multiseed.py --out "$OUT/P9_TRANSFER_MULTISEED_all.json"

echo "=== ALL DONE $(date -Is) ===" >> "$LOG"
