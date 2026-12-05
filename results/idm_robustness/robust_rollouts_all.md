# Robustness to a damaged future frame: rollouts_all

Test set: rollouts_all, 29456 samples from 69 episodes. Models trained on 45 demos. Error = mean |predicted - true action| over 15 steps and 6 joints (LeRobot joint units). Brackets: 95% interval, resampling whole episodes.

## Clean error, and how many times larger it gets at the worst level (D at level 5)

| encoder | clean | Blur | Low resolution | JPEG compression | Noise | Arm smeared | Colour drift | Block moved | Block missing | Wrong moment (control) | Predicted frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18, scratch | 3.66 [3.37, 4.07] | x3.66 | x3.38 | x1.76 | x5.25 | x3.19 | x4.99 | x1.40 | x1.34 | x2.10 | x2.80 |
| ResNet-18, ImageNet | 4.00 [3.81, 4.21] | x2.64 | x2.09 | x1.96 | x2.54 | x2.19 | x2.03 | x1.27 | x1.17 | x2.06 | x2.24 |
| V-JEPA 2, each frame alone | 4.67 [4.44, 4.96] | x4.25 | x3.99 | x3.95 | x3.46 | x1.46 | x1.43 | x1.08 | x1.19 | x1.58 | x1.45 |
| V-JEPA 2, one clip | 3.89 [3.67, 4.17] | x1.80 | x1.40 | x1.45 | x1.30 | x1.28 | x1.09 | x1.25 | x1.15 | x1.83 | x1.38 |
| DINOv2, each frame alone | 5.36 [5.10, 5.62] | x2.95 | x1.90 | x1.72 | x1.51 | x1.22 | x1.01 | x1.15 | x1.11 | x1.83 | x1.62 |
| DINOv2, both frames together | 4.07 [3.88, 4.30] | x2.95 | x1.79 | x1.48 | x1.33 | x1.17 | x1.01 | x1.13 | x1.16 | x1.79 | x1.48 |

## Break point: first level where the IDM is no better than the now-only IDM

Now-only IDM error: 5.73.

| encoder | Blur | Low resolution | JPEG compression | Noise | Arm smeared | Colour drift | Block moved | Block missing | Wrong moment (control) | Predicted frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18, scratch | 2 | 2 | 5 | 2 | 1 | 2 | never | never | 3 | 2 |
| ResNet-18, ImageNet | 2 | 2 | 4 | 3 | 1 | 4 | never | never | 3 | 3 |
| V-JEPA 2, each frame alone | 1 | 1 | 1 | 1 | 1 | 4 | never | 5 | 3 | 4 |
| V-JEPA 2, one clip | 4 | never | never | never | never | never | never | never | 4 | never |
| DINOv2, each frame alone | 2 | 2 | 3 | 2 | 1 | never | 5 | never | 1 | 2 |
| DINOv2, both frames together | 3 | 4 | 5 | never | never | never | never | never | 3 | 5 |

## Paired differences (row minus column), error averaged over every family and level 1-5

Same test frames for every model, so differences are per sample. An interval that includes 0 means the two can't be told apart on this test set.

| | ResNet-18, scratch | ResNet-18, ImageNet | V-JEPA 2, each frame alone | V-JEPA 2, one clip | DINOv2, each frame alone | DINOv2, both frames together |
|---|---|---|---|---|---|---|
| ResNet-18, scratch |  | +3.20 [+3.07, +3.36] | -1.35 [-1.58, -1.12] | +5.16 [+5.00, +5.34] | +2.73 [+2.50, +2.97] | +4.60 [+4.44, +4.77] |
| ResNet-18, ImageNet | -3.20 [-3.36, -3.07] |  | -4.56 [-4.80, -4.31] | +1.96 [+1.76, +2.14] | -0.47 [-0.64, -0.30] | +1.40 [+1.25, +1.53] |
| V-JEPA 2, each frame alone | +1.35 [+1.12, +1.58] | +4.56 [+4.31, +4.80] |  | +6.51 [+6.17, +6.86] | +4.08 [+3.78, +4.41] | +5.95 [+5.64, +6.26] |
| V-JEPA 2, one clip | -5.16 [-5.34, -5.00] | -1.96 [-2.14, -1.76] | -6.51 [-6.86, -6.17] |  | -2.43 [-2.67, -2.21] | -0.56 [-0.66, -0.46] |
| DINOv2, each frame alone | -2.73 [-2.97, -2.50] | +0.47 [+0.30, +0.64] | -4.08 [-4.41, -3.78] | +2.43 [+2.21, +2.67] |  | +1.87 [+1.72, +2.02] |
| DINOv2, both frames together | -4.60 [-4.77, -4.44] | -1.40 [-1.53, -1.25] | -5.95 [-6.26, -5.64] | +0.56 [+0.46, +0.66] | -1.87 [-2.02, -1.72] |  |

(Families averaged: every one except the block families, which touch only some samples, and wrong moment, where the right answer changes.)

## Training arms: error averaged over levels 1-5 (clean column: level 0), all encoders averaged

| arm | Clean | Blur | Low resolution | JPEG compression | Noise | Arm smeared | Colour drift | Block moved | Block missing | Predicted frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean frames | 4.32 | 10.19 | 8.47 | 7.10 | 8.80 | 7.20 | 6.80 | 4.99 | 4.87 | 6.22 |
| + synthetic damage | 4.29 | 4.51 | 4.42 | 4.43 | 4.43 | 4.95 | 5.53 | 4.88 | 4.70 | 5.14 |
| + predicted frames | 4.69 | 8.34 | 6.98 | 7.12 | 8.60 | 5.43 | 6.93 | 5.19 | 5.13 | 5.24 |
