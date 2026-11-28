#!/usr/bin/env bash
# Copy a trained model back to the Mac (final checkpoint + training log only).
#
#   aws/pull.sh ubuntu@<ip> 50
#   aws/pull.sh ubuntu@<ip> 50 aug   # act_50ep_aug
#
# Then STOP the instance in the EC2 console; a running g5 bills about $1/hour.
set -euo pipefail
HOST="${1:?usage: aws/pull.sh ubuntu@<ip> N_EPISODES}"
N="${2:?usage: aws/pull.sh ubuntu@<ip> N_EPISODES}"
SSH="ssh ${SSH_KEY:+-i $SSH_KEY}"
NAME="act_${N}ep${3:+_$3}"
mkdir -p "$HOME/so101/models/$NAME/checkpoints/last"

rsync -az -e "$SSH" "$HOST:so101/models/$NAME.log" "$HOME/so101/models/" || true
rsync -az --progress -e "$SSH" \
  "$HOST:so101/models/$NAME/checkpoints/last/pretrained_model" \
  "$HOME/so101/models/$NAME/checkpoints/last/"

echo "Pulled $NAME. Test it on the arm with: projects/block_to_bin/eval.sh $N ${3:-}"
echo "Remember to stop the instance."
