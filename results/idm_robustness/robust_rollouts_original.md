# Robustness to a damaged future frame: rollouts_original

Test set: rollouts_original, 5892 samples from 69 episodes. Models trained on 50 demos. Error = mean |predicted - true action| over 15 steps and 6 joints (LeRobot joint units). Brackets: 95% interval, resampling whole episodes.

## Clean error, and how many times larger it gets at the worst level (D at level 5)

| encoder | clean | Blur | Low resolution | JPEG compression | Noise | Arm smeared | Colour drift | Block moved | Block missing | Wrong moment (control) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| from scratch (ResNet-18) | 3.52 [3.24, 3.95] | x4.17 | x3.73 | x1.40 | x5.29 | x3.35 | x4.98 | x1.26 | x1.25 | x2.08 |
| ImageNet (ResNet-18) | 3.93 [3.75, 4.11] | x2.59 | x2.00 | x1.82 | x2.61 | x2.18 | x1.92 | x1.27 | x1.17 | x2.06 |
| V-JEPA 2, mean-pooled stills | 4.23 [3.99, 4.52] | x4.53 | x4.39 | x4.17 | x4.34 | x1.52 | x1.56 | x1.07 | x1.22 | x1.62 |

## Paired differences (row minus column), error averaged over every family and level 1-5

Same test frames for every model, so differences are per sample. An interval that includes 0 means the two can't be told apart on this test set.

| | from scratch (ResNet-18) | ImageNet (ResNet-18) | V-JEPA 2, mean-pooled stills |
|---|---|---|---|
| from scratch (ResNet-18) |  | +3.54 [+3.39, +3.74] | -1.41 [-1.61, -1.18] |
| ImageNet (ResNet-18) | -3.54 [-3.74, -3.39] |  | -4.95 [-5.17, -4.72] |
| V-JEPA 2, mean-pooled stills | +1.41 [+1.18, +1.61] | +4.95 [+4.72, +5.17] |  |

(Families averaged: every one except the block families, which touch only some samples, and wrong moment, where the right answer changes.)
