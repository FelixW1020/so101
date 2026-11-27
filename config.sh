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

# Camera (Innomaker U20CAM on USB = index 0; index 1 is the FaceTime camera)
export CAMERAS='{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}'

# Where local datasets live (LeRobot's default cache)
export DATA_ROOT="$HOME/.cache/huggingface/lerobot"

# Lets `python -m so101_core.health` work from any folder
export PYTHONPATH="$HOME/so101${PYTHONPATH:+:$PYTHONPATH}"
