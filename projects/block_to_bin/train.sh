#!/usr/bin/env bash
# Train ACT on the first N episodes. Run this on the GPU machine (AWS), one N per machine.
#
#   ./train.sh 10
#   ./train.sh 25
#   ./train.sh 50
#
# Every run gets the same steps and batch size, so the only difference is how much data it saw.
set -euo pipefail
source "$(dirname "$0")/task.sh"
N="${1:?usage: train.sh N_EPISODES}"
DEVICE="${DEVICE:-cuda}"

EPISODES="[$(seq -s, 0 $((N - 1)))]"
OUT="$MODELS_DIR/act_${N}ep"
[ -e "$OUT" ] && { echo "$OUT already exists; move it away first."; exit 1; }
mkdir -p "$MODELS_DIR"

"$LEROBOT_BIN/lerobot-train" \
  --dataset.repo_id="local/$DATASET_NAME" \
  --dataset.root="$DATASET_DIR" \
  --dataset.episodes="$EPISODES" \
  --policy.type=act \
  --policy.device="$DEVICE" \
  --policy.push_to_hub=false \
  --steps="$TRAIN_STEPS" \
  --batch_size="$BATCH_SIZE" \
  --save_freq=10000 \
  --output_dir="$OUT" \
  --job_name="act_${N}ep" \
  --wandb.enable=false \
  2>&1 | tee "$MODELS_DIR/act_${N}ep.log"
