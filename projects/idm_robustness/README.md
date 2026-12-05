# idm_robustness: does a video-pretrained encoder make an IDM robust to imperfect predicted video?

A video-action model (like Rhoda's) works in two steps: a video model predicts the next half second,
and an **inverse dynamics model (IDM)** turns that predicted clip into motor commands. The predicted
clip is never a perfect picture of the future. This project measures how fast an IDM's action error
grows as the future frame it reads gets worse, across encoders including V-JEPA 2, and tests two
training fixes. It builds on `projects/video_action` (the IDM, its encoders and its training code).

```
frame now (real camera) ---------------------------> encoder --.
                                                                 +--> MLP --> 15 actions (0.5 s)
frame 0.5 s later --> damage (family k, severity s) --> encoder --'
joint state now -------------------------------------------------'
```

The current frame is always real (on a robot it comes from the camera); only the future frame is
damaged (on a robot it comes from the video model). The encoder is the variable.

**Limits, up front.** One arm, one task, 55 demos, IDMs with a small MLP head. The results describe
small IDMs trained on small data. They say nothing direct about Rhoda's model.

## Result

**V-JEPA 2 makes the IDM the most robust to a damaged future frame, but only when it is given
[now, future] as one clip and its token grid is kept; fed the way most IDMs use a frozen encoder
(each frame on its own, tokens averaged) it is the least robust of all five. And training any
encoder on cheaply damaged frames closes most of the gap.**

Scored on the 69 policy rollouts, which no IDM was trained on (29,456 samples). Models were trained
on 45 demos, with 3 seeds averaged. Brackets show 95% intervals over episodes.

![error vs severity, rollouts](../../results/idm_robustness/robust_rollouts.png)

| encoder | clean error | x at worst blur | x at worst noise | x at worst predicted frame | levels at or past the break point (of 45) |
|---|---:|---:|---:|---:|---:|
| from scratch (ResNet-18) | 3.66 [3.37, 4.07] | 3.66 | 5.25 | 2.80 | 26 |
| ImageNet (ResNet-18) | 4.00 [3.81, 4.21] | 2.64 | 2.54 | 2.24 | 23 |
| V-JEPA 2, mean-pooled stills | 4.67 [4.44, 4.96] | 4.25 | 3.46 | 1.45 | 30 |
| **V-JEPA 2, clip + probe** | 3.89 [3.67, 4.17] | **1.80** | **1.30** | **1.38** | **2** |
| DINOv2 + probe | 5.36 [5.10, 5.62] | 2.95 | 1.51 | 1.62 | 25 |

The last column covers the 9 damage families (wrong moment excluded), 5 levels each. In each
family, the break point is the first level where the IDM is no better than the now-only IDM (5.73).
The column counts that level and every worse one (`results/idm_robustness/robust_rollouts.md`).

What the data say:

1. **How V-JEPA 2 is read matters more than whether it is used.** Averaging its tokens over a still
   frame throws away where things are. A slight blur then moves the averaged feature 5-10x more
   than real arm motion does, so the IDM reads blur as motion. Feeding both frames as one clip and
   letting a small attentive probe read an 8 x 8 token grid fixes this. Averaged over every damage
   family and level, it beats each other encoder (paired differences 2.0-6.5 lower, all intervals
   exclude 0).
2. **It is not just the probe or the size.** DINOv2 ViT-L (no video pretraining) with the same probe
   is worse clean (5.36) and less robust. One caveat: DINOv2 encodes the two frames separately,
   while the clip model sees them together, so this comparison mixes "video pretraining" with
   "joint encoding".
3. **Training on synthetic damage (arm B) is the cheap fix, and it works for every encoder.** Blur,
   low resolution, JPEG and noise at a random level on half the training samples cost nothing on
   clean frames (4.32 to 4.29, all encoders averaged). They erase the blur, resolution, JPEG and
   noise damage, and help on predictor frames the IDM never trained on (6.22 to 5.14). A
   from-scratch ResNet trained this way (clean 3.44, predicted frames 4.68) roughly matches the
   V-JEPA 2 clip model trained clean (3.89, 4.54).
4. **Training on predicted frames (arm C) helps less.** It costs about 0.4 clean, helps on predicted
   frames about as much as arm B, and barely helps on anything else.
5. **The block barely matters.** Moving or removing the cube in the future frame raises error only
   slightly for every encoder. The IDMs read the arm, not the object. That is fine for recovering
   actions, but it means an IDM will not catch a video model that hallucinates the object.
6. **The controls behave.** Every full IDM beats the now-only (6.27) and state-only (7.12) IDMs on
   clean demos. Showing a future frame from the wrong moment raises every IDM's error steadily, so
   all of them do use the future frame.

![training arms, rollouts](../../results/idm_robustness/arms_rollouts.png)

| arm (all encoders averaged, rollouts) | clean | blur | noise | arm smeared | colour | predicted frame |
|---|---:|---:|---:|---:|---:|---:|
| A: clean frames | 4.32 | 10.19 | 8.80 | 7.20 | 6.80 | 6.22 |
| B: synthetic damage | 4.29 | 4.51 | 4.43 | 4.95 | 5.53 | 5.14 |
| C: predicted frames | 4.69 | 8.34 | 8.60 | 5.43 | 6.93 | 5.24 |

The demo test set (50-54, `robust_demos.png/.md`) agrees, with wider intervals (5 episodes). Clean
error, 3 seeds, all training sizes: `table1.md`. Predictor quality: L1 0.018 vs 0.023 for copying
the current frame, PSNR 26.5 vs 24.7 dB (`predictor.json`). Samples in `predictor_samples.jpg`: the
background stays sharp and the moving arm smears.

**What this does not show.** One arm, one task and one camera, with a small MLP head and 45 demos.
The "predicted" frames come from a small U-Net, not a modern video model, and its errors may be
milder or different. The ViT-g V-JEPA 2 was not tried. The original plan's real-arm phase was
dropped (no new data), so none of this is checked closed-loop.

## Stronger evidence (second GPU session)

Three follow-ups, run with `run_study.sh stronger`:

1. **Why per-frame V-JEPA 2 breaks** (`feature_shift.py`, `feature_shift.png`). For each model's
   head input x(now, future): damage / motion = |x(now, damaged) - x(now, future)| / |x(now, future) - x(now, now)|.
   At level 3, V-JEPA 2 with each frame alone sits at 6-10 for blur, low resolution, JPEG and noise.
   The clip model stays below 1 for every kind of damage.
2. **Is it video pretraining or seeing both frames?** `dinov2_joint` feeds both DINOv2 token grids to
   one probe, as the clip model does. On rollouts it scores 4.07 clean and breaks at 7 of 45 levels,
   against 25 for DINOv2 with the frames apart and 2 for the V-JEPA 2 clip model. Most of the gap
   comes from joint reading; video pretraining adds a little, mostly on blur.
3. **Frames from a real video model** (`video_futures.py`, `video_model.png/.md`, `video_samples.jpg`).
   LTX-Video 0.9.7 (distilled, zero-shot) continues 9 context frames. For 963 rollout samples it
   keeps the frame 0.5 s ahead, with pixel L1 0.038 against 0.022 for copying the current frame.
   Reading these frames, every IDM scores worse than the current-frame-only IDM (5.77). The best is
   the V-JEPA 2 clip model trained on predicted frames, 5.62 [5.36, 5.93], a tie. Training on
   U-Net-predicted frames beats synthetic damage here for 3 of 5 encoders, by small margins. Caveat:
   LTX doesn't know the task, so many futures show motion that never happened. Part of the error
   is the IDM reading a wrong future correctly.

## Data: nothing new recorded

| set | what | used for |
|---|---|---|
| demos 0-44 | teleop demos | training ("45 demos": the largest set) |
| demos 45-49 | teleop demos | picking each run's checkpoint |
| demos 50-54 | teleop demos | test (in-distribution) |
| 69 rollouts | the ACT policies' trials on the real arm, `data/eval/act_*` | test (held out from every IDM; policy-driven motion) |

The rollouts use the same front camera (within ~3 px of the demos; the plan's limit is 8) and log
the actions that were sent, the same way the demos do. They give 69 test episodes instead of 5, so
intervals are much tighter. The original plan's new demos (55-64) and real-arm phase are dropped.

## Encoders

| name | encoder | trained here? |
|---|---|---|
| `scratch` | ResNet-18, random weights | yes |
| `imagenet` | ResNet-18, ImageNet weights | yes, at 0.1x learning rate |
| `vjepa2` | V-JEPA 2 ViT-L, each frame as a still clip, tokens averaged (the original runs) | no, frozen |
| `vjepa2_clip` | V-JEPA 2 ViT-L, [now, future] as one clip, attentive probe over an 8 x 8 token grid | probe only |
| `dinov2` | DINOv2 ViT-L, frozen, same probe (control: big pretrained ViT, no video) | probe only |

## Damage families (each at 5 levels, future frame only)

![every family at every level](../../results/idm_robustness/corruptions.jpg)

Blur, low resolution, JPEG, noise, arm smeared (blur only where the frames differ), colour drift,
block moved, block missing, wrong moment (a control: the right actions *do* change, so error must
rise, or the IDM ignores the future frame), and predicted (a blend from the real frame to a learned
predictor's guess). Masks come free from the fixed camera; see `corruptions.py`.

## Phases

| phase | what | where | script |
|---|---|---|---|
| 0 | fix the shared shift; blind baselines (now-only, state-only); 3 seeds; feature cache; new encoders | GPU | `run_study.sh phase0` |
| 1 | score every checkpoint on every family and level | GPU (or Mac, slowly) | `run_study.sh phase1` |
| 2 | 5-fold cross-fitted U-Net predictor; its frames become the "predicted" family | GPU | `run_study.sh phase2` |
| 3 | training arms B (synthetic damage) and C (predicted frames), 3 seeds | GPU | `run_study.sh phase3` |

**Gate before phase 1.** At 45 demos the full IDM must beat the now-only IDM clearly (~15%). If it
doesn't, the IDM reads the answer from the joint state, and a study of the future frame measures
nothing; the fallback is to add rollouts to training for more varied motion.

## Fixes to `video_action` this needed

- **The random shift was drawn separately for the two frames** (`train.py`), adding up to 16 px of
  fake camera motion between them. Now the frames are stacked and shifted once. The original 9
  checkpoints were trained with the bug; they stay as a data point.
- **The same 5 demos picked the checkpoint and reported the score.** New runs pick on 45-49 and
  report on 50-54 and the rollouts.
- V-JEPA 2 saw no motion and lost position: `vjepa2_clip` feeds both frames as one clip and keeps a
  token grid.

## Run

```
./cloud.sh push <host>                 # code, demos, rollouts, old checkpoints; installs
ssh <host> -t 'tmux new -A -s study'
~/so101/projects/idm_robustness/run_study.sh all
./cloud.sh pull <host>
uv run --no-project --with matplotlib --with numpy python plot_robust.py
```

Outputs in `results/idm_robustness/`: `robust_<test>.png` (chart 1: error vs severity, one panel per
family, one line per encoder), `arms_<test>.png` (chart 2: training arms per family), `robust_<test>.md`
(clean error, degradation at the worst level, break points, paired differences with intervals),
`eval_<test>.csv` (every model x family x level), `predictor.json` (how good the predicted video was).

## Statistics

Three seeds per configuration, averaged sample by sample. 95% intervals resample whole test episodes
(frames within an episode are not independent). Every model sees the same damaged frames, so encoders
are compared by paired per-sample differences; pairs whose interval includes 0 are not ranked.
