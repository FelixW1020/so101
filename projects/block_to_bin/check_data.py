"""Flag bad demos in a recorded dataset before spending GPU time on it.

Checks each episode for:
  - too short (probably ended by accident) or hitting the time limit (probably fumbled)
  - the gripper never closing (no grasp happened)
  - sudden joint jumps between frames (a comms dropout or a jerky operator)
  - long idle stretches (hesitation teaches the policy to hesitate)

Usage:  python check_data.py [dataset_dir]
Prints a table and a suggested exclude list for `lerobot-train --dataset.exclude_episodes=[...]`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FPS = 30


def load(dataset_dir: Path) -> pd.DataFrame:
    files = sorted((dataset_dir / "data").rglob("*.parquet"))
    if not files:
        sys.exit(f"No data files under {dataset_dir / 'data'}. Record first.")
    return pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "action"]) for f in files])


def check_episode(actions: np.ndarray, limit_s: float) -> list[str]:
    problems = []
    seconds = len(actions) / FPS
    if seconds < 4:
        problems.append(f"short ({seconds:.1f}s)")
    if seconds >= limit_s - 0.5:
        problems.append("hit the time limit")

    grip = actions[:, JOINTS.index("gripper")]
    if grip.max() - grip.min() < 15:  # gripper is on a 0-100 scale
        problems.append(f"gripper barely moved ({grip.max() - grip.min():.0f})")

    step = np.abs(np.diff(actions[:, :5], axis=0))  # arm joints, -100..100 scale
    if len(step) and step.max() > 8:
        j = JOINTS[int(step.max(axis=0).argmax())]
        problems.append(f"jump of {step.max():.0f} on {j}")

    speed = np.abs(np.diff(actions, axis=0)).sum(axis=1)
    idle = speed < 0.3
    longest = run = 0
    for still in idle[FPS:-FPS] if len(idle) > 2 * FPS else []:  # ignore start and end
        run = run + 1 if still else 0
        longest = max(longest, run)
    if longest / FPS > 2.0:
        problems.append(f"idle {longest / FPS:.1f}s mid-task")
    return problems


def main() -> None:
    default = Path(__file__).resolve().parents[2] / "data" / "block_to_bin"
    dataset_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    limit_s = float(os.environ.get("EPISODE_TIME_S", 20))
    df = load(dataset_dir)

    bad = []
    print(f"{'ep':>3}  {'sec':>5}  problems")
    for ep, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        actions = np.stack(g["action"].to_numpy())
        problems = check_episode(actions, limit_s)
        if problems:
            bad.append(int(ep))
        print(f"{ep:>3}  {len(actions) / FPS:5.1f}  {'; '.join(problems) or 'ok'}")

    n = df["episode_index"].nunique()
    print(f"\n{n} episodes, {len(df) / FPS / 60:.1f} minutes of data, {len(bad)} flagged.")
    if bad:
        print("Watch the flagged ones in the viewer before dropping them. To drop them in training:")
        print(f"  --dataset.exclude_episodes=[{','.join(map(str, bad))}]")


if __name__ == "__main__":
    main()
