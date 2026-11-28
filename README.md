# so101

Projects for an SO-101 arm pair (follower + leader) built on [LeRobot](https://github.com/huggingface/lerobot).

| Folder | What it is |
|---|---|
| `config.sh` | Ports, arm IDs, camera, speed limit. The only place they're set. |
| `so101_core/` | Shared code. `health.py` = read-only motor check (IDs, voltage, errors, dropouts); `park.py` = move to the rest or start pose. |
| `projects/block_to_bin/` | **How much data does a task need?** ACT trained on 10 / 25 / 50 demos, tested on the real arm. |
| `projects/video_action/` | **Can a model read actions off video?** An inverse dynamics model with 3 image encoders × 3 data sizes. |
| `tools/` | Camera view and alignment, cable flex test, episode review. |
| `projects/write_name/` | Next: the arm writes a name with a pen (coded kinematics, no training). |
| `aws/` | Train on AWS GPUs: push code + data, train, pull the model back. |
| `results/` | Trial scores, the scaling chart, the results table. |

Uses the LeRobot install at `~/lerobot` (its `.venv`), so nothing is installed twice.

## Hardware

- Follower: Feetech STS3215 12 V servos, **12 V** supply.
- Leader: 5 V servos, **5 V** supply. Never swap the supplies; 12 V damages the leader.
- Camera: Innomaker U20CAM (USB, index 0), fixed above and in front of the arm, angled down.

## Results (28 Nov 2026)

**The 50-demo policy running fully autonomously** (overhead camera left, wrist camera right; click
for the full video):

[![trial 27](results/videos/act_50ep_trial27.gif)](results/videos/act_50ep_trial27.mp4)
[![trial 16](results/videos/act_50ep_trial16.gif)](results/videos/act_50ep_trial16.mp4)

More clips: [Videos of the 50-demo model](#videos-of-the-50-demo-model-on-the-real-arm).

### Block to bin: success on the real arm vs. number of demos

![scaling](results/scaling.png)

| demos | success (block on its mark) | 95% interval | failures |
|---:|---:|---:|---|
| 10 | 6/15 (40%) | 20%-64% | missed grasp (9) |
| 25 | 6/15 (40%) | 20%-64% | missed grasp (8), other (1) |
| 50 | **24/25 (96%)** | 80%-99% | missed grasp (1) |

- Every failure, at every data size, was the grasp. Carrying the block and dropping it in the bin
  never failed. More demos mostly buy a more precise approach to the block.
- 25 demos did no better than 10; the jump came between 25 and 50. With 15 trials per point the
  intervals are wide, so read this as "somewhere past 25 demos the grasp becomes reliable", not
  as an exact threshold.
- **Where the block sits matters most.** The 50-demo model was tested in three sessions (29 scored trials,
  one of them deliberately off-mark). Splitting the trials by how the block was placed:

  | block placement | 50-demo success |
  |---|---:|
  | square on its mark (same spot as the demos) | **24/25 (96%)** |
  | a few cm off the mark, or twisted 15-25 deg | **0/5** |

  On its mark the model is extremely reliable (one miss in 25, and a 5-for-5 confirmation run);
  with the block shifted or twisted it missed every time (Fisher exact test p < 0.0001). The table
  and chart above count on-mark trials only; counting every scored trial, the 50-demo model
  scored 24/30 (80%). One further trial (25) was not counted: the wrist motor was stalled before it
  started (see Lessons). Start frames of the second
  session, labelled pass/fail: [results/block_placement_50ep.jpg](results/block_placement_50ep.jpg).
- Why: all 50 demos started with the block in roughly the same spot and orientation, so the
  model learned "reach here and close", not "find the block and line up with it". The fix is data,
  not more of the same demos: record demos with the block at varied spots and angles, and test
  on spots never seen in training.
- Caveat: placement was audited for the 50-demo trials only. The 10- and 25-demo numbers assume
  the block was on its mark; some of their misses may also be placement.
- Training: LeRobot ACT (ResNet-18 backbone, 100-step action chunks), front + wrist camera +
  joint positions, 30,000 steps at batch 8 for every data size, 70-90 min each on one A100.

**Image augmentation made it worse.** The same 50 demos trained with random image shift, tilt and
colour changes (`VARIANT=aug ./train.sh 50`) scored **4/8 (50%, 22%-78%)** on its mark against 24/25 for
the plain model (Fisher exact test p = 0.008); every failure was a missed grasp. With fixed cameras,
where the block sits in the image is exactly what the policy needs; shifting the image teaches it
not to trust that. Colour-only augmentation, or more varied demos, is the better route to
robustness here.

### Videos of the 50-demo model on the real arm

Overhead camera (left) and wrist camera (right), exactly what the policy sees; fully autonomous,
no teleoperation. Labelled with trial number and score.

| trial | result | video |
|---:|---|---|
| 16 | pass | [act_50ep_trial16.mp4](results/videos/act_50ep_trial16.mp4) |
| 26 | pass | [act_50ep_trial26.mp4](results/videos/act_50ep_trial26.mp4) |
| 27 | pass | [act_50ep_trial27.mp4](results/videos/act_50ep_trial27.mp4) |
| 28 | pass | [act_50ep_trial28.mp4](results/videos/act_50ep_trial28.mp4) |
| 29 | pass | [act_50ep_trial29.mp4](results/videos/act_50ep_trial29.mp4) |
| 30 | pass | [act_50ep_trial30.mp4](results/videos/act_50ep_trial30.mp4) |

Make more with `tools/export_trials.py <model> <trials>` (e.g. `act_50ep 20,21` for misses).

### Video to action: which image encoder learns actions from video best?

![video_action](results/video_action.png)

Validation error (lower is better) of an inverse dynamics model that sees two frames 0.5 s apart
and predicts the joint actions in between. Held-out demos 50-54. "Don't move" scores 7.38.

| encoder | 10 demos | 25 demos | 50 demos |
|---|---:|---:|---:|
| from scratch | 8.32 | **5.03** | **3.97** |
| ImageNet-pretrained | 8.83 | 5.74 | 4.46 |
| V-JEPA 2 (video-pretrained, frozen) | **8.07** | 6.07 | 4.98 |

- With 10 demos nothing beats "don't move"; the video-pretrained encoder comes closest.
- From 25 demos on, the encoder trained from scratch wins, and the gap grows. A frozen video model
  can't adapt to this camera and arm; one trained from scratch learns exactly what matters here.
- Next: fine-tune V-JEPA 2 instead of freezing it, to keep its prior and still adapt.

### Lessons from testing on the real arm

- **Start pose matters.** Trials first started from the folded rest pose, whose wrist is rolled
  ~140 deg from where every demo began. The policy had never seen that and failed every time,
  pushing the wrist into its stop until the motor reached 60 C. `eval.sh` now moves to the demos'
  median start pose (`configs/start_pose.json`) first; the same model then succeeded.
- **The camera must not move.** A bump of ~60 px broke the 10-demo model.
  `tools/align_camera.py` overlays the live view on a training frame to put it back (< 8 px).
- **Intermittent cables.** A loose motor 2 -> 3 cable passed every check at rest and dropped
  motors 3-6 mid-trial. `tools/flex_test.py` reads continuously while you move the arm by hand.
- **The wrist cable can wind up.** The gripper motor's cable crosses the wrist-roll joint. The old
  rest pose twisted the wrist ~190 deg every park; eventually the cable wrapped, pulled the wrist
  back against the motor (overcurrent trip, then the gripper swung to ~110 deg off) and finally
  came out of its socket. Fixes: rest pose now shares the start pose's wrist angle, so parking
  never twists it; `park.py` checks every joint actually arrived and refuses to start a trial if
  not; `tools/motor_test.py` and `tools/watch_wrist.py` diagnose it (a full-strength stall at a
  fixed angle with max load means something is pulling, not a dead motor).
- **Video encoding on macOS.** LeRobot's default AV1 encoder crashed while saving episodes;
  recording and eval use `--dataset.rgb_encoder.vcodec=h264`.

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
../../aws/push.sh <host>        # copy code + data to a GPU machine, see aws/README.md
#   on it:  ~/so101/projects/block_to_bin/train.sh 10   (or 25, 50; VARIANT=aug for augmentation)
../../aws/pull.sh ubuntu@<ip> 10
source ../../config.sh && $PY ../../tools/align_camera.py   # camera back where it was
./eval.sh 10                   # 15 trials from the demo start pose, then score each one
uv run --no-project --with matplotlib --with pandas python plot.py
```

Rules that keep the comparison fair: every model gets the same training steps and batch size,
the smaller sets are the first N episodes of the same recording, and each model is tested
with the same block positions and the same number of trials.

### Recording tips

- Do 5-10 practice runs before recording. Same grasp, same path, same speed every time.
- Vary the block's start position only within the taped area.
- A fumbled demo: press **<-** to redo it rather than keeping it.
