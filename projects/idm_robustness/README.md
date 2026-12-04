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
