# so101

Projects for an SO-101 arm pair (follower + leader) built on [LeRobot](https://github.com/huggingface/lerobot).

| Folder | What it is |
|---|---|
| `config.sh` | Ports, arm IDs, camera, speed limit. The only place they're set. |
| `so101_core/` | Shared code. `health.py` = read-only motor check (IDs, voltage, errors, dropouts). |
| `projects/block_to_bin/` | **How much data does a task need?** ACT trained on 10 / 25 / 50 demos, tested on the real arm. |
| `projects/write_name/` | Next: the arm writes a name with a pen (coded kinematics, no training). |
| `aws/` | Train on AWS GPUs: push code + data, train, pull the model back. |
| `results/` | Trial scores, the scaling chart, the results table. |

Uses the LeRobot install at `~/lerobot` (its `.venv`), so nothing is installed twice.

## Hardware

- Follower: Feetech STS3215 12 V servos, **12 V** supply.
- Leader: 5 V servos, **5 V** supply. Never swap the supplies; 12 V damages the leader.
- Camera: Innomaker U20CAM (USB, index 0), fixed above and in front of the arm, angled down.

## Health check (run it before anything else)

```
source config.sh
$PY -m so101_core.health            # both arms; or --arm follower
```

## Block-to-bin scaling study

**Setup (once):** tape marks for the block's start spot and the bin. Same block, same lighting.
Same camera position for recording and testing; if the camera moves, the models stop working.

```
cd projects/block_to_bin
./record.sh 55                 # teleop 55 demos (last 5 held out; runs the health check first)
$PY check_data.py              # flags bad demos
../../aws/push.sh ubuntu@<ip>  # one GPU instance per data size, see aws/README.md
#   on each instance:  ~/so101/projects/block_to_bin/train.sh 10   (or 25, 50)
../../aws/pull.sh ubuntu@<ip> 10
./eval.sh 10                   # 15 trials on the arm, then score each one
uv run --no-project --with matplotlib --with pandas python plot.py
```

Rules that keep the comparison fair: every model gets the same training steps and batch size,
the smaller sets are the first N episodes of the same recording, and each model is tested
with the same block positions and the same number of trials.

### Recording tips

- Do 5-10 practice runs before recording. Same grasp, same path, same speed every time.
- Vary the block's start position only within the taped area.
- A fumbled demo: press **<-** to redo it rather than keeping it.
