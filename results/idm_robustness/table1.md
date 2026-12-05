# Table 1: clean error (shift fix, honest split)

| run | demos | seeds | val MAE (45-49) | test MAE (50-54) | seed spread |
|---|---|---|---|---|---|
| `dinov2_10ep` | 10 | 1 | 6.66 | **9.96** | - |
| `imagenet_10ep` | 10 | 1 | 5.95 | **8.96** | - |
| `scratch_10ep` | 10 | 1 | 5.51 | **8.40** | - |
| `vjepa2_10ep` | 10 | 1 | 5.83 | **7.99** | - |
| `vjepa2_clip_10ep` | 10 | 1 | 5.52 | **7.17** | - |
| `dinov2_25ep` | 25 | 1 | 6.27 | **7.87** | - |
| `imagenet_25ep` | 25 | 1 | 4.07 | **5.63** | - |
| `scratch_25ep` | 25 | 1 | 3.52 | **5.02** | - |
| `vjepa2_25ep` | 25 | 1 | 4.88 | **6.02** | - |
| `vjepa2_clip_25ep` | 25 | 1 | 4.03 | **5.32** | - |
| `dinov2_45ep` | 45 | 3 | 4.24 | **5.87** | 0.10 |
| `imagenet_45ep` | 45 | 3 | 3.18 | **4.61** | 0.10 |
| `scratch_45ep` | 45 | 3 | 2.83 | **4.22** | 0.12 |
| `vjepa2_45ep` | 45 | 3 | 4.18 | **5.27** | 0.26 |
| `vjepa2_clip_45ep` | 45 | 3 | 3.33 | **4.53** | 0.07 |
| `vjepa2_clip_45ep_clip4` | 45 | 1 | 3.29 | **4.43** | - |
| `scratch_45ep_now_only` | 45 | 3 | 4.66 | **6.27** | 0.17 |
| `scratch_45ep_state_only` | 45 | 3 | 5.79 | **7.12** | 0.19 |

Don't-move baseline on 50-54: 7.38. Lower is better. MAE in LeRobot joint units.
