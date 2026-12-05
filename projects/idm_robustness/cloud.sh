#!/usr/bin/env bash
# Move the robustness study to and from a GPU machine (Brev or AWS; any host ssh knows).
#
#   ./cloud.sh push idm-robust     # code, demos, rollouts, the original 9 checkpoints; installs (first time ~5 min)
#   ./cloud.sh pull idm-robust     # results + summaries/logs + best.pt of every run back to the Mac
#
# Then on the machine:  ssh idm-robust -t 'tmux new -A -s study'
#                       ~/so101/projects/idm_robustness/run_study.sh all
set -euo pipefail
WHAT="${1:?usage: cloud.sh push|pull HOST}"
HOST="${2:?usage: cloud.sh push|pull HOST}"
RSYNC=(rsync -az --progress -e "ssh -o StrictHostKeyChecking=accept-new")
cd "$(dirname "$0")/../.."

if [ "$WHAT" = push ]; then
  "$(pwd)/aws/push.sh" "$HOST"   # lerobot + this repo + demos, and installs
  ssh "$HOST" 'mkdir -p so101/data/eval so101/models/video_action'
  for d in data/eval/act_*; do   # rollouts (their table, metadata and front-camera video only)
    "${RSYNC[@]}" --exclude '*wrist*' --exclude 'cache_*.npy' "$d/" "$HOST:so101/$d/"
  done
  "${RSYNC[@]}" --include '*/' --include 'best.pt' --include 'summary.json' --include 'config.json' --exclude '*' \
    models/video_action/ "$HOST:so101/models/video_action/"   # every trained checkpoint
  [ -d models/idm_robustness ] && "${RSYNC[@]}" models/idm_robustness/ "$HOST:so101/models/idm_robustness/"  # predictor
  ssh "$HOST" 'cd ~/lerobot && export PATH=$HOME/.local/bin:$PATH && uv pip install --python .venv/bin/python "transformers>=5.4.0,<5.6.0" "diffusers>=0.34" sentencepiece imageio matplotlib opencv-python-headless scipy -q && sudo apt-get install -y -qq tmux >/dev/null'
  echo "Pushed. Start:  ssh $HOST -t 'tmux new -A -s study'  then  ~/so101/projects/idm_robustness/run_study.sh all"
elif [ "$WHAT" = pull ]; then
  "${RSYNC[@]}" "$HOST:so101/results/idm_robustness/" results/idm_robustness/
  "${RSYNC[@]}" --include '*/' --include 'summary.json' --include 'metrics.jsonl' --include 'train.log' \
    --include 'config.json' --include 'best.pt' --exclude '*' "$HOST:so101/models/video_action/" models/video_action/
  "${RSYNC[@]}" "$HOST:so101/models/idm_robustness/" models/idm_robustness/ || true
  echo "Pulled. Charts:  uv run --no-project --with matplotlib --with numpy python projects/idm_robustness/plot_robust.py"
else
  echo "usage: cloud.sh push|pull HOST"; exit 1
fi
