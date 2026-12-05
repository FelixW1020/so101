#!/usr/bin/env bash
# The whole robustness study on a GPU machine, one phase at a time. Re-running skips finished runs.
#
#   ./run_study.sh first      # score the original 9 checkpoints on every damage family        (<1 GPU-h)
#   ./run_study.sh phase0     # rebuild Table 1 with the shift fix, 3 seeds, blind baselines   (~6-10 GPU-h)
#   ./run_study.sh phase1     # score every checkpoint on every damage family                (<1 GPU-h)
#   ./run_study.sh phase2     # train the 5-fold predictor, write predicted frames             (~2-4 GPU-h)
#   ./run_study.sh phase3     # training arms B (synthetic) and C (predicted), 3 seeds         (~6-10 GPU-h)
#   ./run_study.sh all
#   ./run_study.sh stronger   # joint-probe DINOv2, feature-shift diagnosis, real video-model frames  (~3-4 GPU-h)
#
# No new demos: train on demos 0-44, pick the checkpoint on 45-49, report on 50-54 and on the 69
# rollouts (eval_robust.py). "45 demos" is the largest training set, the 50 of the original study
# minus the 5 needed to pick checkpoints honestly.
# PAR runs that many ResNet trainings at once (ResNet-18 leaves an A100 mostly idle); default 3.
set -uo pipefail
cd "$(dirname "$0")"
HERE="$PWD"
VA="$HERE/../video_action"
PY="${PY:-$HOME/lerobot/.venv/bin/python}"
RUNS="$HERE/../../models/video_action"
FEAT="$HERE/../../data/block_to_bin/features"
PAR="${PAR:-3}"
SPLIT=(--val-episodes 45 46 47 48 49 --test-episodes 50 51 52 53 54)
SEEDS=(0 1 2)
FROZEN=(vjepa2 vjepa2_clip dinov2 dinov2_joint)
quiet() { grep --line-buffered -v -E "dylib|torchcodec|FFmpeg|^\s+File|^Traceback|exception|^\[end|Svt"; }

# train ENCODER N SEED [extra args...]  (skips if done; frozen encoders read cached features)
train() {
  local enc=$1 n=$2 seed=$3; shift 3
  local args=(--encoder "$enc" --train-episodes "$n" --seed "$seed" "${SPLIT[@]}" "$@")
  local tag; tag=$(cd "$VA" && "$PY" -c "
import sys; from config import Config
c = Config(encoder='$enc', train_episodes=$n, seed=$seed, test_episodes=[50])
a = sys.argv[1:]
for k, f in (('--blind','blind'), ('--train-corrupt','train_corrupt'), ('--clip-mode','clip_mode')):
    if k in a: setattr(c, f, a[a.index(k)+1])
print(c.run_name)" "$@")
  if [ -f "$RUNS/$tag/summary.json" ]; then echo "skip $tag"; return; fi
  mkdir -p "$RUNS/$tag"
  [[ " ${FROZEN[*]} " == *" $enc "* ]] && args+=(--features "$FEAT")
  echo "=== $tag  $(date +%H:%M)"
  (cd "$VA" && "$PY" train.py "${args[@]}" 2>&1 | quiet > "$RUNS/$tag/train.log"; grep -E "test mae|done in" "$RUNS/$tag/train.log")
}

# run jobs in parallel, PAR at a time
pool() { local n=0; while read -r line; do eval "$line" & n=$((n+1)); if [ $n -ge "$PAR" ]; then wait -n; n=$((n-1)); fi; done; wait; }

phase0() {
  for enc in "${FROZEN[@]}"; do "$PY" cache_features.py --encoder "$enc" 2>&1 | quiet; done
  "$PY" cache_features.py --encoder vjepa2_clip --clip-mode 4 2>&1 | quiet
  {
    for s in "${SEEDS[@]}"; do
      echo "train scratch 45 $s --blind now_only"
      echo "train scratch 45 $s --blind state_only"
      for enc in scratch imagenet; do echo "train $enc 45 $s"; done
    done
    for n in 10 25; do for enc in scratch imagenet; do echo "train $enc $n 0"; done; done
  } | pool
  # frozen encoders train only a probe + MLP from the cache: fast, one at a time
  for s in "${SEEDS[@]}"; do for enc in "${FROZEN[@]}"; do train "$enc" 45 "$s"; done; done
  for n in 10 25; do for enc in "${FROZEN[@]}"; do train "$enc" $n 0; done; done
  train vjepa2_clip 45 0 --clip-mode 4   # [now, now, future, future]; keep whichever is better clean
}

first() {  # the original 9 checkpoints, as they are: a first look before any training
  "$PY" eval_robust.py --runs 'idm_*_50ep' --test rollouts --stride 5 --tag original --workers 16 2>&1 | quiet
}

phase1() {
  "$PY" eval_robust.py --runs 'idm_*_45ep*' --test both --workers 24 2>&1 | quiet
}

phase2() {
  "$PY" predictor.py train --workers 12 2>&1 | quiet
  "$PY" predictor.py write 2>&1 | quiet
  for enc in "${FROZEN[@]}"; do "$PY" cache_features.py --encoder "$enc" --variants pred 2>&1 | quiet; done
}

phase3() {
  for enc in "${FROZEN[@]}"; do "$PY" cache_features.py --encoder "$enc" --variants synthetic 2>&1 | quiet; done
  {
    for s in "${SEEDS[@]}"; do for arm in synthetic predicted; do for enc in scratch imagenet; do
      echo "train $enc 45 $s --train-corrupt $arm"
    done; done; done
  } | pool
  for s in "${SEEDS[@]}"; do for arm in synthetic predicted; do for enc in "${FROZEN[@]}"; do
    train "$enc" 45 "$s" --train-corrupt "$arm"
  done; done; done
  phase1   # re-score everything, now with the predicted family and the new arms
}

stronger() {  # after the main study: the DINOv2 joint-probe control, the feature-shift diagnosis,
              # and every 45-demo model scored on frames from a real video model (LTX-Video)
  [ -f "$HERE/../../data/block_to_bin/cache_front_320x240_pred.npy" ] || "$PY" predictor.py write 2>&1 | quiet
  "$PY" cache_features.py --encoder dinov2 2>&1 | quiet
  for s in "${SEEDS[@]}"; do train dinov2_joint 45 "$s"; done
  "$PY" eval_robust.py --runs 'idm_dinov2_joint_45ep*' --test both --workers 24 --tag joint 2>&1 | quiet
  "$PY" feature_shift.py 2>&1 | quiet
  "$PY" video_futures.py --stride "${VSTRIDE:-60}" 2>&1 | quiet
  "$PY" eval_robust.py --runs 'idm_*_45ep*' --test rollouts --workers 24 --tag video \
    --rows-file "$HERE/../../results/idm_robustness/video_rows_rollouts.npy" --families video_model 2>&1 | quiet
}

case "${1:-all}" in
  first) first ;;
  phase0) phase0 ;;
  phase1) phase1 ;;
  phase2) phase2 ;;
  phase3) phase3 ;;
  stronger) stronger ;;
  all) phase0; phase2; phase3 ;;
  *) echo "usage: $0 first|phase0|phase1|phase2|phase3|all"; exit 1 ;;
esac
echo "done $(date +%H:%M)"
