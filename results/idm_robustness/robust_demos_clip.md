# Robustness to a damaged future frame: demos_clip

Test set: demos_clip, 573 samples from 5 episodes. Models trained on 45 demos. Error = mean |predicted - true action| over 15 steps and 6 joints (LeRobot joint units). Brackets: 95% interval, resampling whole episodes.

## Clean error, and how many times larger it gets at the worst level (D at level 5)

| encoder | clean | Blur | Low resolution | JPEG compression | Noise | Arm smeared | Colour drift | Wrong moment (control) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V-JEPA 2, clip + probe | 4.58 [3.30, 6.13] | x1.77 | x1.49 | x1.49 | x1.24 | x1.26 | x1.09 | x2.02 |
