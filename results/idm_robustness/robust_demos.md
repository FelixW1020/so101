# Robustness to a damaged future frame: demos

Test set: demos, 1719 samples from 5 episodes. Models trained on 45 demos. Error = mean |predicted - true action| over 15 steps and 6 joints (LeRobot joint units). Brackets: 95% interval, resampling whole episodes.

## Clean error, and how many times larger it gets at the worst level (D at level 5)

| encoder | clean | Blur | Low resolution | JPEG compression | Noise | Arm smeared | Colour drift | Block moved | Block missing | Wrong moment (control) | Predicted frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| from scratch (ResNet-18) | 4.22 [2.98, 5.93] | x3.32 | x3.03 | x2.01 | x6.06 | x2.50 | x5.65 | x1.25 | x1.18 | x2.24 | x2.29 |
| ImageNet (ResNet-18) | 4.61 [3.21, 6.56] | x2.70 | x2.21 | x2.21 | x2.72 | x1.87 | x2.15 | x1.19 | x1.05 | x2.27 | x1.84 |
| V-JEPA 2, mean-pooled stills | 5.27 [3.98, 7.20] | x4.40 | x4.12 | x4.17 | x3.68 | x1.28 | x1.65 | x1.14 | x1.12 | x1.81 | x1.42 |
| V-JEPA 2, clip + probe | 4.53 [3.33, 6.15] | x1.80 | x1.44 | x1.45 | x1.34 | x1.25 | x1.10 | x1.23 | x1.09 | x1.98 | x1.34 |
| DINOv2 + probe | 5.88 [4.14, 8.42] | x2.73 | x1.99 | x1.98 | x1.73 | x1.35 | x1.04 | x1.13 | x1.03 | x2.05 | x1.74 |

## Break point: first level where the IDM is no better than the now-only IDM

Now-only IDM error: 6.28.

| encoder | Blur | Low resolution | JPEG compression | Noise | Arm smeared | Colour drift | Block moved | Block missing | Wrong moment (control) | Predicted frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| from scratch (ResNet-18) | 2 | 2 | 4 | 2 | 1 | 1 | never | never | 3 | 2 |
| ImageNet (ResNet-18) | 2 | 3 | 4 | 3 | 2 | 4 | never | never | 3 | 4 |
| V-JEPA 2, mean-pooled stills | 1 | 1 | 1 | 1 | 1 | 3 | never | never | 2 | 3 |
| V-JEPA 2, clip + probe | 3 | 5 | 5 | never | never | never | never | never | 3 | never |
| DINOv2 + probe | 2 | 2 | 1 | 1 | 1 | never | 5 | never | 2 | 2 |

## Paired differences (row minus column), error averaged over every family and level 1-5

Same test frames for every model, so differences are per sample. An interval that includes 0 means the two can't be told apart on this test set.

| | from scratch (ResNet-18) | ImageNet (ResNet-18) | V-JEPA 2, mean-pooled stills | V-JEPA 2, clip + probe | DINOv2 + probe |
|---|---|---|---|---|---|
| from scratch (ResNet-18) |  | +3.78 [+3.48, +4.17] | -1.75 [-2.22, -1.37] | +5.86 [+5.57, +6.16] | +3.06 [+1.78, +4.18] |
| ImageNet (ResNet-18) | -3.78 [-4.17, -3.48] |  | -5.53 [-6.17, -4.92] | +2.08 [+1.89, +2.23] | -0.72 [-1.71, +0.12] |
| V-JEPA 2, mean-pooled stills | +1.75 [+1.37, +2.22] | +5.53 [+4.92, +6.17] |  | +7.61 [+7.13, +8.09] | +4.81 [+3.26, +5.88] |
| V-JEPA 2, clip + probe | -5.86 [-6.16, -5.57] | -2.08 [-2.23, -1.89] | -7.61 [-8.09, -7.13] |  | -2.80 [-3.92, -1.94] |
| DINOv2 + probe | -3.06 [-4.18, -1.78] | +0.72 [-0.12, +1.71] | -4.81 [-5.88, -3.26] | +2.80 [+1.94, +3.92] |  |

(Families averaged: every one except the block families, which touch only some samples, and wrong moment, where the right answer changes.)

## Training arms: error averaged over levels 1-5 (clean column: level 0), all encoders averaged

| arm | Clean | Blur | Low resolution | JPEG compression | Noise | Arm smeared | Colour drift | Block moved | Block missing | Predicted frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: clean frames | 4.90 | 11.42 | 9.61 | 8.65 | 11.08 | 7.33 | 8.43 | 5.69 | 5.35 | 6.72 |
| B: synthetic damage | 4.98 | 5.26 | 5.14 | 5.09 | 5.10 | 5.57 | 6.65 | 5.59 | 5.34 | 5.79 |
| C: predicted frames | 5.41 | 9.62 | 8.28 | 8.65 | 10.43 | 6.07 | 8.41 | 6.06 | 5.84 | 5.91 |
