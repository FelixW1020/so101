# Scored on LTX-Video futures (963 rollout samples, 69 episodes)

| encoder | trained on | clean (same samples) | video-model frame | × |
|---|---|---:|---:|---:|
| ResNet-18, scratch | clean frames | 3.65 | 7.43 [7.13, 7.79] | 2.03 |
| ResNet-18, scratch | + synthetic damage | 3.44 | 6.50 [6.24, 6.79] | 1.89 |
| ResNet-18, scratch | + predicted frames | 4.14 | 6.31 [6.02, 6.66] | 1.52 |
| ResNet-18, ImageNet | clean frames | 4.02 | 7.36 [7.11, 7.64] | 1.83 |
| ResNet-18, ImageNet | + synthetic damage | 3.95 | 6.65 [6.43, 6.89] | 1.68 |
| ResNet-18, ImageNet | + predicted frames | 4.19 | 6.06 [5.84, 6.27] | 1.45 |
| V-JEPA 2, each frame alone | clean frames | 4.67 | 7.40 [7.15, 7.67] | 1.58 |
| V-JEPA 2, each frame alone | + synthetic damage | 4.66 | 5.90 [5.61, 6.26] | 1.27 |
| V-JEPA 2, each frame alone | + predicted frames | 4.91 | 6.81 [6.53, 7.13] | 1.39 |
| V-JEPA 2, one clip | clean frames | 3.88 | 6.09 [5.83, 6.42] | 1.57 |
| V-JEPA 2, one clip | + synthetic damage | 3.86 | 5.82 [5.57, 6.11] | 1.51 |
| V-JEPA 2, one clip | + predicted frames | 4.15 | 5.62 [5.36, 5.93] | 1.36 |
| DINOv2, frames apart | clean frames | 5.38 | 8.31 [7.99, 8.66] | 1.55 |
| DINOv2, frames apart | + synthetic damage | 5.63 | 8.01 [7.73, 8.30] | 1.42 |
| DINOv2, frames apart | + predicted frames | 6.17 | 8.00 [7.68, 8.31] | 1.30 |
| DINOv2, frames together | clean frames | 4.09 | 6.23 [6.02, 6.47] | 1.52 |

Now-only IDM on these samples: 5.77. Above it, the video-model frame hurts more than it helps.
