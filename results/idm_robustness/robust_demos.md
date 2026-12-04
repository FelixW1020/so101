# Robustness to a damaged future frame: demos

Test set: demos, 1719 samples from 5 episodes. Models trained on 50 demos. Error = mean |predicted - true action| over 15 steps and 6 joints (LeRobot joint units). Brackets: 95% interval, resampling whole episodes.

**Caution:** these checkpoints were picked on demos 50-54, the same demos scored here, so their clean error is optimistic. The rollouts test set is clean of that.

## Clean error, and how many times larger it gets at the worst level (D at level 5)

| encoder | clean | Blur | Low resolution | JPEG compression | Noise | Arm smeared | Colour drift | Block moved | Block missing | Wrong moment (control) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| from scratch (ResNet-18) | 3.97 [2.67, 5.72] | x3.56 | x3.22 | x1.62 | x6.32 | x2.62 | x5.84 | x1.15 | x1.13 | x2.32 |
| ImageNet (ResNet-18) | 4.46 [3.02, 6.60] | x2.67 | x2.20 | x2.06 | x2.71 | x1.95 | x2.04 | x1.15 | x1.03 | x2.28 |
| V-JEPA 2, mean-pooled stills | 4.99 [3.74, 6.90] | x4.18 | x3.96 | x4.16 | x4.27 | x1.25 | x1.46 | x1.10 | x1.05 | x1.83 |

## Paired differences (row minus column), error averaged over every family and level 1-5

Same test frames for every model, so differences are per sample. An interval that includes 0 means the two can't be told apart on this test set.

| | from scratch (ResNet-18) | ImageNet (ResNet-18) | V-JEPA 2, mean-pooled stills |
|---|---|---|---|
| from scratch (ResNet-18) |  | +4.02 [+3.61, +4.49] | -1.20 [-2.02, -0.34] |
| ImageNet (ResNet-18) | -4.02 [-4.49, -3.61] |  | -5.23 [-6.26, -4.09] |
| V-JEPA 2, mean-pooled stills | +1.20 [+0.34, +2.02] | +5.23 [+4.09, +6.26] |  |

(Families averaged: every one except the block families, which touch only some samples, and wrong moment, where the right answer changes.)
