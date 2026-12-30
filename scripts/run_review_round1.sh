#!/usr/bin/env bash
# Review round 1 — the compute the reviewers asked for, as one reproducible chain (run on ubuntu-2).
#
#   Phase 1  seeded MC-dropout (R3-03): the stochastic passes now take mc_seed, so regenerate the Civil
#            Comments features and the estimator and see exactly which printed cell moves.
#   Phase 2  the same for HateXplain (its U block carries mc_var_total too).
#   Phase 3  diff every cell of the two headline artefacts against the archived ones.
#   Phase 4  cost-ratio sweep 2:1 / 5:1 / 10:1 on both datasets (R2-01); 5:1 must reproduce the frozen
#            numbers exactly, which is the sanity check on the construction.
#   Phase 5  primary-member swap on Civil Comments (R2-06): deberta-v3-base and roberta-base as the
#            primary whose state defines block U.
#
# Nothing is retrained: every model score comes from a saved checkpoint (R3's instruction). Frozen
# artefacts are archived before anything is overwritten.
#
#   bash scripts/run_review_round1.sh          # nohup-friendly, logs to logs/review1_<stamp>.log
set -uo pipefail
cd "$(dirname "$0")/.."

PY=~/miniconda3/envs/toxkgvi-gpu-ft/bin/python
STAMP=$(date +%Y%m%d_%H%M)
ARCH="results/archive_pre_review1_${STAMP}"
LOG="logs/review1_${STAMP}.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs "$ARCH/cc"

step() { echo "== $* $(date -Is) =="; }
run()  { echo "--- $*"; "$@" || { echo "STEP_FAILED: $*"; exit 1; }; }

# ---------------------------------------------------------------- archive
step "ARCHIVE"
for f in results/cc/features_cc_dev.json results/cc/features_cc_test.json results/cc/stageb.json \
         results/cc/STAGEB_REPORT.md results/features_dev.json results/features_test.json \
         results/hx_two_tier.json results/HX_TWO_TIER_REPORT.md results/MC_LINEAGE_CHECK.json; do
  [ -f "$f" ] && cp -p "$f" "$ARCH/$(basename "$f")"
done
echo "archived to $ARCH"

# ---------------------------------------------------------------- phase 1: CC seeded MC
step "PHASE 1 seeded MC-dropout — Civil Comments features + estimator"
run $PY scripts/features_cc.py --split dev
run $PY scripts/features_cc.py --split test
run $PY scripts/cc_estimator.py --bootstrap-iters 4000

# ---------------------------------------------------------------- phase 2: HX seeded MC
step "PHASE 2 seeded MC-dropout — HateXplain features + ceiling"
run $PY scripts/features.py --split dev --ckpt results/ckpt_seed42 --out results/features_dev.json --skip-instability
run $PY scripts/features.py --split test --ckpt results/ckpt_seed42 --out results/features_test.json --skip-instability
run $PY scripts/hx_ceiling.py --bootstrap-iters 4000

# ---------------------------------------------------------------- phase 3: diff
step "PHASE 3 diff against the archived cells"
{
  echo "# Review round 1 — seeded-MC re-run, cell diff (${STAMP})"
  echo
  echo "## Civil Comments — rows and auc (stageb.json)"
  run $PY scripts/diff_artifacts.py --old "$ARCH/stageb.json" --new results/cc/stageb.json --keys rows,auc --tol 5e-4
  echo
  echo "## HateXplain — targets (hx_two_tier.json)"
  run $PY scripts/diff_artifacts.py --old "$ARCH/hx_two_tier.json" --new results/hx_two_tier.json --keys targets --tol 5e-4
} > results/REVIEW1_MCSEED_DIFF.md
cat results/REVIEW1_MCSEED_DIFF.md

# ---------------------------------------------------------------- phase 4: cost-ratio sweep
step "PHASE 4 cost-ratio sweep 2:1 and 10:1 (5:1 is the frozen setting)"
$PY - <<'EOF'
import json
from pathlib import Path
cfg_cc = json.loads(Path("configs/step1_cc.json").read_text())
cfg_hx = json.loads(Path("configs/killtest.json").read_text())
missing = {"normal": 0.0}
for r in (2, 10):
    cc = json.loads(json.dumps(cfg_cc))
    cc["cost_matrix_cc"]["normal"]["toxic"] = 2.0 * r          # missed toxicity
    cc["cost_matrix_cc"]["toxic"]["normal"] = 2.0              # false flag held fixed
    cc["cost_matrix_cc"]["_comment"] = (f"cost[pred][gold]; sweep: missed toxicity {2 * r} vs false flag 2 "
                                        f"({r}:1). 5:1 is the frozen setting.")
    Path(f"configs/sweep_cc_r{r}.json").write_text(json.dumps(cc, indent=2))
    hx = json.loads(json.dumps(cfg_hx))
    scale = r / 5.0
    for pred, gold in (("normal", "offensive"), ("offensive", "hatespeech"), ("normal", "hatespeech")):
        hx["cost_matrix"][pred][gold] = round(cfg_hx["cost_matrix"][pred][gold] * scale, 6)
    hx["cost_matrix"]["_comment"] = (f"cost[pred][gold]; sweep r={r}:1 — the miss side scaled by {scale:g} "
                                     f"(the false-flag side is held fixed). r=5 reproduces the frozen matrix.")
    Path(f"configs/sweep_hx_r{r}.json").write_text(json.dumps(hx, indent=2))
    print(f"wrote configs/sweep_cc_r{r}.json and configs/sweep_hx_r{r}.json")
EOF
for r in 2 10; do
  run $PY scripts/cc_estimator.py --config "configs/sweep_cc_r${r}.json" \
      --out "results/cc/sweep_cc_r${r}.json" --report "results/cc/SWEEP_CC_r${r}.md" --bootstrap-iters 4000
  run $PY scripts/hx_ceiling.py --config "configs/sweep_hx_r${r}.json" \
      --out "results/hx_sweep_r${r}.json" --report "results/SWEEP_HX_r${r}.md" --bootstrap-iters 4000
done

# ---------------------------------------------------------------- phase 5: primary swap
step "PHASE 5 primary-member swap on Civil Comments"
for m in deberta-v3-base roberta-base; do
  case "$m" in
    deberta-v3-base) name="microsoft/deberta-v3-base" ;;
    roberta-base)    name="roberta-base" ;;
  esac
  mkdir -p "results/cc/swap_${m}" "results/cc/members_no_${m}"
  rm -f "results/cc/members_no_${m}"/*.json
  for f in results/cc/member_*.json; do
    case "$(basename "$f")" in *"$m"*) continue ;; esac
    cp -p "$f" "results/cc/members_no_${m}/"
  done
  $PY - "$name" "$m" <<'EOF'
import json, sys
from pathlib import Path
name, short = sys.argv[1], sys.argv[2]
cfg = json.loads(Path("configs/step1_cc.json").read_text())
cfg["model_name"] = name
cfg["_comment"] = f"primary-swap ablation (R2-06): {name} as the primary whose state defines block U"
Path(f"configs/swap_{short}.json").write_text(json.dumps(cfg, indent=2))
print(f"wrote configs/swap_{short}.json (model_name={name})")
EOF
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

step "DONE — artefacts: results/REVIEW1_MCSEED_DIFF.md, results/cc/sweep_cc_r{2,10}.json, results/hx_sweep_r{2,10}.json, results/cc/swap_*/stageb.json"
echo "REVIEW1_COMPLETE $(date -Is)" > "results/REVIEW1_COMPLETE_${STAMP}.txt"
