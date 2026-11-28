# Settings for the block-to-bin scaling study. Sourced by the scripts in this folder.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$REPO_DIR/config.sh"

export TASK="Pick up the block and put it in the bin."
export DATASET_NAME="${DATASET_NAME:-block_to_bin}"   # DATASET_NAME=practice ./record.sh 3  -> separate practice set
export DATASET_DIR="$REPO_DIR/data/$DATASET_NAME"
export MODELS_DIR="$REPO_DIR/models"
export EVAL_DIR="$REPO_DIR/data/eval"

export EPISODE_TIME_S=20      # max length of one demo
export RESET_TIME_S=20        # time to put the cube back; press -> to skip ahead when ready
export EVAL_EPISODE_TIME_S=25 # policies are slower than you; give them a bit longer
export EVAL_RESET_TIME_S=15
export EVAL_TRIALS="${EVAL_TRIALS:-15}"         # trials per model

# Training: the same budget for every data size, so only the data changes.
export TRAIN_STEPS=30000
export BATCH_SIZE=8
