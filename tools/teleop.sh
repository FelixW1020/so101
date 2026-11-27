#!/usr/bin/env bash
# Teleoperate the follower with the leader. Ctrl+C stops, and the follower then moves
# smoothly to its rest pose before releasing (instead of dropping).
#
#   ~/so101/tools/teleop.sh            # no camera windows
#   ~/so101/tools/teleop.sh --view     # with the Rerun camera viewer
set -uo pipefail
source "$(dirname "$0")/../config.sh"
EXTRA=()
[ "${1:-}" = "--view" ] && EXTRA=(--robot.cameras="$CAMERAS" --display_data=true)

"$PY" -m so101_core.health --reads 100 || { echo "Fix the arms first."; exit 1; }

trap 'true' INT   # Ctrl+C stops teleop below, but not this script, so parking still runs
"$LEROBOT_BIN/lerobot-teleoperate" \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.max_relative_target="$MAX_RELATIVE_TARGET" \
  --robot.disable_torque_on_disconnect=false \
  --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" \
  ${EXTRA[@]+"${EXTRA[@]}"}
"$PY" -m so101_core.park
