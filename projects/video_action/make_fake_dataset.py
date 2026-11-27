"""Build a small synthetic LeRobot dataset to test the pipeline without the arm.

Each frame is a gray image with a colored square whose position follows two joints
(shoulder_pan -> x, shoulder_lift -> y) and whose size follows the gripper. So the images
really do encode the motion, and a working IDM should beat the "don't move" baseline.

    python make_fake_dataset.py /tmp/fake_ds --episodes 8 --seconds 6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
H, W, FPS = 120, 160, 30


def render(state: np.ndarray) -> np.ndarray:
    img = np.full((H, W, 3), 90, dtype=np.uint8)
    cx = int((state[0] + 100) / 200 * (W - 30)) + 15
    cy = int((state[1] + 100) / 200 * (H - 30)) + 15
    r = 4 + int(state[5] / 100 * 10)
    img[max(0, cy - r) : cy + r, max(0, cx - r) : cx + r] = (220, 60, 40)
    return img


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--seconds", type=float, default=6)
    args = p.parse_args()

    joint_ft = {"dtype": "float32", "shape": (6,), "names": [f"{j}.pos" for j in JOINTS]}
    features = {
        "action": joint_ft,
        "observation.state": joint_ft,
        "observation.images.front": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
    }
    ds = LeRobotDataset.create("local/fake", fps=FPS, features=features, root=args.root, robot_type="so_follower")
    rng = np.random.default_rng(0)
    n = int(args.seconds * FPS)
    for _ in range(args.episodes):
        # smooth random motion: sum of a few slow sine waves per joint
        t = np.arange(n) / FPS
        freqs, phases, amps = rng.uniform(0.1, 0.5, (3, 6)), rng.uniform(0, 6.3, (3, 6)), rng.uniform(15, 40, (3, 6))
        traj = sum(amps[k] * np.sin(2 * np.pi * freqs[k] * t[:, None] + phases[k]) for k in range(3))
        traj = np.clip(traj, -95, 95).astype(np.float32)
        traj[:, 5] = (traj[:, 5] + 100) / 2  # gripper on 0..100
        for i in range(n):
            state = traj[i]
            action = traj[min(i + 1, n - 1)]  # the command = where the arm goes next
            ds.add_frame({"observation.state": state, "action": action,
                          "observation.images.front": render(state), "task": "fake task"})
        ds.save_episode()
    ds.finalize()
    print(f"wrote {args.episodes} episodes to {args.root}")


if __name__ == "__main__":
    main()
