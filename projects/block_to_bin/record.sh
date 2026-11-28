#!/usr/bin/env bash
# Record teleop demos with the leader arm. Running it again adds more episodes.
#
#   ./record.sh        # 55 episodes (0-49 train, 50-54 held out for validation)
#   ./record.sh 10     # 10 more
#
# Keys while recording:  -> end the episode early (it is kept)
#                        <- throw the episode away and redo it
#                        Esc stop and save
set -uo pipefail
source "$(dirname "$0")/task.sh"
N="${1:-55}"

"$PY" -m so101_core.health --reads 100 || {
  echo "Fix the arms before recording (see the health check above)."; exit 1; }

RESUME=false
[ -d "$DATASET_DIR" ] && RESUME=true && echo "Adding to the existing dataset at $DATASET_DIR"

trap 'true' INT   # Ctrl+C stops LeRobot, not this script, so the arm parks instead of dropping
"$LEROBOT_BIN/lerobot-record" \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.max_relative_target="$MAX_RELATIVE_TARGET" \
  --robot.disable_torque_on_disconnect=false \
  --robot.cameras="$CAMERAS" \
  --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" \
  --dataset.repo_id="local/$DATASET_NAME" \
  --dataset.root="$DATASET_DIR" \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$N" \
  --dataset.episode_time_s="$EPISODE_TIME_S" \
  --dataset.reset_time_s="$RESET_TIME_S" \
  --dataset.rgb_encoder.vcodec=h264 \
  --dataset.push_to_hub=false \
  --display_data=true \
  --resume="$RESUME"
"$PY" -m so101_core.park
trap - INT

echo
echo "Next: check the demos with"
echo "  $PY $(dirname "$0")/check_data.py"
