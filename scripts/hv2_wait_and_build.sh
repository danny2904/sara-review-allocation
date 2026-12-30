#!/usr/bin/env bash
# hv2_wait_and_build.sh — wait for the ubuntu-2 harmonized-v2 driver, pull the new numbers, build outputs.
set -uo pipefail
cd "$HOME/projects/sara"
REMOTE=ubuntu@ubuntu-2.tail014a92.ts.net
RDIR=/mnt/ssd1tb/project/vera
LOG="$PWD/artifacts/sara_harmonized_v2/build.log"
MARK="$PWD/artifacts/sara_harmonized_v2/.BUILD_DONE"
rm -f "$MARK"
exec >> "$LOG" 2>&1
echo "=== $(date -Is) wait start ==="
found=0
for i in $(seq 1 900); do
  if ssh -o ConnectTimeout=20 -o BatchMode=yes "$REMOTE" "grep -q 'ALL DONE' '$RDIR/logs/harmonized_v2_driver.log' 2>/dev/null"; then
    echo "$(date -Is) driver ALL DONE"; found=1; break
  fi
  sleep 60
done
echo "found=$found $(date -Is)"
scp "$REMOTE:$RDIR/numbers/DETOX_MULTISEED.json" numbers/
scp "$REMOTE:$RDIR/numbers/HX_SHUFFLED_NULL.json" numbers/
mkdir -p numbers/ghc_harmonized_v2
for s in 43 44 45 46; do
  scp "$REMOTE:$RDIR/numbers/ghc_harmonized_v2/seed${s}.json" numbers/ghc_harmonized_v2/ || echo "missing seed${s}.json"
done
ssh "$REMOTE" "cd $RDIR && find checkpoints/ghc_harmonized_v2 results/ghc_harmonized_v2 results/multiseed/detox/seed45 results/multiseed/detox/seed46 numbers/ghc_harmonized_v2 -type f 2>/dev/null | sort | xargs -r sha256sum; sha256sum numbers/HX_SHUFFLED_NULL.json numbers/DETOX_MULTISEED.json" \
  > artifacts/sara_harmonized_v2/new_artifacts_sha256.txt
python3 scripts/build_harmonized_v2.py
echo "build exit=$? $(date -Is)"
touch "$MARK"
