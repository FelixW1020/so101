#!/usr/bin/env bash
# Run a trained policy on the follower for EVAL_TRIALS trials, then score each trial.
#
#   ./eval.sh 25        # tests models/act_25ep
#   ./eval.sh 50 aug    # tests models/act_50ep_aug
#
# Between trials the arm holds still; put the block back on its tape mark.
# Keys:  -> end a trial early (e.g. it already succeeded or is clearly stuck)   Esc stop
# Keep a hand near the follower's power plug the first time you run a new model.
set -uo pipefail
source "$(dirname "$0")/task.sh"
N="${1:?usage: eval.sh N_EPISODES [VARIANT]}"
NAME="act_${N}ep${2:+_$2}"
MODEL="$MODELS_DIR/$NAME/checkpoints/last/pretrained_model"
OUT="$EVAL_DIR/$NAME"
[ -d "$MODEL" ] || { echo "No model at $MODEL. Copy it back from AWS first (aws/pull.sh)."; exit 1; }

"$PY" -m so101_core.health --arm follower --reads 100 || exit 1

RESUME=false
[ -d "$OUT" ] && RESUME=true

# Start every trial from the pose the demos started from (not the folded rest pose: its wrist is
# rolled ~140 deg away, which the policy never saw). The rollout returns here between trials.
"$PY" -m so101_core.park --pose start --hold || exit 1

trap 'true' INT   # Ctrl+C stops LeRobot, not this script, so the arm parks instead of dropping
"$LEROBOT_BIN/lerobot-rollout" \
  --strategy.type=episodic \
  --policy.path="$MODEL" \
  --device=mps \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.max_relative_target="$MAX_RELATIVE_TARGET" \
  --robot.disable_torque_on_disconnect=false \
  --robot.num_read_retries=10 \
  --robot.cameras="$CAMERAS" \
  --dataset.repo_id="local/rollout_$NAME" \
  --dataset.root="$OUT" \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$EVAL_TRIALS" \
  --dataset.episode_time_s="$EVAL_EPISODE_TIME_S" \
  --dataset.reset_time_s="$EVAL_RESET_TIME_S" \
  --dataset.rgb_encoder.vcodec=h264 \
  --dataset.push_to_hub=false \
  --display_data=true \
  --resume="$RESUME"
"$PY" -m so101_core.park
trap - INT

# Only score if trials were actually recorded (a startup error means the arm never ran).
if [ ! -f "$OUT/meta/info.json" ]; then
  echo; echo "No trials were recorded (see the error above), so there is nothing to score."; exit 1
fi
"$PY" "$(dirname "$0")/score.py" "$N" "$NAME"
