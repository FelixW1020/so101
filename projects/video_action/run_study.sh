#!/usr/bin/env bash
# Run the whole study on the GPU machine: 3 encoders x 3 data sizes = 9 runs.
# Runs one at a time (each uses the full GPU); total roughly 3-5 hours on an A100.
#
#   ./run_study.sh                 # all 9
#   ./run_study.sh vjepa2          # one encoder, all sizes
#
# Re-running skips runs that already have a summary.json.
set -uo pipefail
cd "$(dirname "$0")"
PY="$HOME/lerobot/.venv/bin/python"
ENCODERS=("${@:-scratch imagenet vjepa2}")
SIZES=(10 25 50)

for enc in ${ENCODERS[@]}; do
  for n in "${SIZES[@]}"; do
    out="../../models/video_action/idm_${enc}_${n}ep"
    if [ -f "$out/summary.json" ]; then echo "skip $enc $n (done)"; continue; fi
    mkdir -p "$out"
    echo "=== $enc on $n episodes  $(date +%H:%M)"
    "$PY" train.py --encoder "$enc" --train-episodes "$n" 2>&1 | grep -v "^Svt" | tee "$out/train.log" | grep -E "val mae|done in|Error|error" || true
  done
done
echo "Study finished $(date +%H:%M). Copy results back and run compare.py."
