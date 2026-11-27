"""Make a contact sheet of one recorded episode: frames from every camera, evenly spaced in
time, plus a plot of the joint commands. For reviewing demo quality by eye.

    ~/lerobot/.venv/bin/python ~/so101/tools/review_episode.py ~/so101/data/practice 0
    ~/lerobot/.venv/bin/python ~/so101/tools/review_episode.py ~/so101/data/block_to_bin 12 --frames 10

Writes <dataset>/review/episode_<N>.jpg and prints its path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINTS = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll", "gripper"]
COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (0, 0, 0)]


def to_bgr(img) -> np.ndarray:
    a = img.numpy() if hasattr(img, "numpy") else np.asarray(img)
    if a.shape[0] == 3:  # CHW -> HWC
        a = a.transpose(1, 2, 0)
    if a.dtype != np.uint8:
        a = (a * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)


def fit(img: np.ndarray, h: int) -> np.ndarray:
    return cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h))


def joint_plot(actions: np.ndarray, fps: int, width: int, height: int = 260) -> np.ndarray:
    plot = np.full((height, width, 3), 255, np.uint8)
    n = len(actions)
    pad = 40
    for j in range(actions.shape[1]):
        y = actions[:, j]
        lo, hi = (0, 100) if j == 5 else (-100, 100)
        pts = [(pad + int(i / max(1, n - 1) * (width - 2 * pad)),
                height - pad - int((v - lo) / (hi - lo) * (height - 2 * pad))) for i, v in enumerate(y)]
        cv2.polylines(plot, [np.array(pts, np.int32)], False, COLORS[j][::-1], 2)
        cv2.putText(plot, JOINTS[j], (pad + j * 110, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[j][::-1], 2)
    cv2.putText(plot, f"0s", (pad, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
    cv2.putText(plot, f"{n / fps:.1f}s", (width - pad - 40, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
    return plot


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("episode", type=int)
    p.add_argument("--frames", type=int, default=8)
    args = p.parse_args()

    ds = LeRobotDataset("local/review", root=args.dataset, episodes=[args.episode])
    cams = [k for k in ds.meta.features if k.startswith("observation.images.")]
    n = ds.num_frames
    idx = np.linspace(0, n - 1, args.frames).round().astype(int)

    rows = []
    for cam in cams:
        tiles = []
        for i in idx:
            t = fit(to_bgr(ds[int(i)][cam]), 200)
            cv2.putText(t, f"{i / ds.fps:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            tiles.append(t)
        row = np.hstack(tiles)
        label = np.full((28, row.shape[1], 3), 30, np.uint8)
        cv2.putText(label, cam.split(".")[-1], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        rows += [label, row]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]

    actions = np.stack([np.asarray(a) for a in ds.hf_dataset["action"]])
    sheet = np.vstack(rows + [joint_plot(actions, ds.fps, width)])
    out = args.dataset / "review" / f"episode_{args.episode}.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"episode {args.episode}: {n} frames, {n / ds.fps:.1f}s -> {out}")


if __name__ == "__main__":
    main()
