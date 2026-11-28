#!/usr/bin/env bash
# Copy LeRobot (with the local patch), this repo and the dataset to a fresh GPU instance,
# then install everything there. Safe to run again; rsync only sends what changed.
#
#   aws/push.sh ubuntu@<instance-public-ip>
#
# Needs the instance's SSH key: put `IdentityFile ~/.ssh/<key>.pem` in ~/.ssh/config,
# or export SSH_KEY=~/.ssh/<key>.pem.
set -euo pipefail
HOST="${1:?usage: aws/push.sh ubuntu@<ip>}"
SSH=(ssh -o StrictHostKeyChecking=accept-new ${SSH_KEY:+-i "$SSH_KEY"})
RSYNC=(rsync -az --progress -e "${SSH[*]}")

echo "== copying lerobot source (no .venv, no .git)"
"${RSYNC[@]}" --exclude .venv --exclude .git --exclude outputs --exclude '__pycache__' \
  "$HOME/lerobot/" "$HOST:lerobot/"

echo "== copying this repo and the dataset"
"${RSYNC[@]}" --exclude models --exclude 'data/eval' --exclude 'data/*backup*' --exclude 'data/*_av1_*' --exclude 'data/*/review' --exclude 'cache_*.npy' --exclude '__pycache__' \
  "$HOME/so101/" "$HOST:so101/"

echo "== installing on the instance (first time takes ~5 min)"
"${SSH[@]}" "$HOST" bash -s <<'EOF'
set -euo pipefail
if ! command -v ffmpeg >/dev/null; then
  sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
cd ~/lerobot && uv sync --locked --extra dataset --extra training --extra transformers-dep
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"
EOF

echo
echo "Ready. Start training in a session that survives disconnects:"
echo "  ssh $HOST -t 'tmux new -A -s train'"
echo "  then:  ~/so101/projects/block_to_bin/train.sh 50"
