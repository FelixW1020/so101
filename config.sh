# Shared settings for every script in this repo. Source it: `source config.sh`.
# Edit here, not in the scripts.

# LeRobot install (editable, with the local joint-margin patch in motors_bus.py)
export LEROBOT_DIR="$HOME/lerobot"
export LEROBOT_BIN="$LEROBOT_DIR/.venv/bin"
export PY="$LEROBOT_BIN/python"

# Arms. Follower = 12 V supply. Leader = 5 V supply. Never swap the supplies.
export FOLLOWER_PORT="/dev/tty.usbmodem5B901516241"
export FOLLOWER_ID="my_follower"
export LEADER_PORT="/dev/tty.usbmodem5B910281941"
export LEADER_ID="my_leader"

# Speed limit on the follower: the most a joint may move in one control step.
export MAX_RELATIVE_TARGET=10

# Cameras. Check indices before each session: macOS renumbers them when one is plugged in or out.
#   python tools/cameras.py --list    (one still per index)
#   front = USB2.0_CAM1 overview of the whole setup (used by the video_action study)
#   wrist = Innomaker U20CAM mounted on the follower
export FRONT_CAM=0
export WRIST_CAM=1
# The overhead camera is mounted sideways; -90 turns it upright (90 = clockwise, -90 = counter-clockwise).
# A 90-degree turn makes the image portrait, so its width/height are 480x640.
export FRONT_ROTATION=-90
export WRIST_ROTATION=0
export CAMERAS="{ front: {type: opencv, index_or_path: $FRONT_CAM, width: 480, height: 640, fps: 30, rotation: $FRONT_ROTATION}, wrist: {type: opencv, index_or_path: $WRIST_CAM, width: 640, height: 480, fps: 30}}"

# Where local datasets live (LeRobot's default cache)
export DATA_ROOT="$HOME/.cache/huggingface/lerobot"

# Lets `python -m so101_core.health` work from any folder
export PYTHONPATH="$HOME/so101${PYTHONPATH:+:$PYTHONPATH}"
