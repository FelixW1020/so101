"""Turns recorded demos into inverse-dynamics training examples.

One example = (image now, image gap_s later, joint state now) -> the actions taken in between.

LeRobotDataset does the hard part (decoding video frames at exact timestamps). We ask it for
two camera frames per sample via `delta_timestamps`, plus the full action sequence between them.
"""

from __future__ import annotations

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import Dataset

from config import Config


def make_lerobot_dataset(cfg: Config, episodes: list[int]) -> LeRobotDataset:
    dt = 1 / cfg.fps
    return LeRobotDataset(
        repo_id="local/block_to_bin",
        root=cfg.dataset_dir,
        episodes=episodes,
        delta_timestamps={
            cfg.camera: [0.0, cfg.gap_s],  # frame now, frame later
            "action": [i * dt for i in range(cfg.horizon)],  # every action in between
        },
    )


class IDMDataset(Dataset):
    """Wraps LeRobotDataset and keeps only samples whose future frame is inside the episode."""

    def __init__(self, cfg: Config, episodes: list[int]):
        self.cfg = cfg
        self.ds = make_lerobot_dataset(cfg, episodes)
        # Near the end of an episode the "future" frame doesn't exist and LeRobot pads it.
        # Drop those samples instead of teaching the model on copies of the last frame.
        ep_idx = np.asarray(self.ds.hf_dataset["episode_index"])
        frame_idx = np.asarray(self.ds.hf_dataset["frame_index"])
        lengths = {e: int((ep_idx == e).sum()) for e in np.unique(ep_idx)}
        self.valid = [i for i in range(len(ep_idx)) if frame_idx[i] + cfg.horizon < lengths[ep_idx[i]]]

    def __len__(self) -> int:
        return len(self.valid)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = self.ds[self.valid[i]]
        frames = item[self.cfg.camera]  # (2, 3, H, W), floats in [0, 1]
        return {
            "img_now": frames[0],
            "img_future": frames[1],
            "state": item["observation.state"],  # (6,) joint positions now
            "actions": item["action"],  # (horizon, 6)
        }


def action_stats(ds: IDMDataset) -> dict[str, torch.Tensor]:
    """Mean/std of actions and states over the TRAINING episodes only (never the validation ones).

    Networks learn better when targets are around 0 with unit spread. The gripper (0..100) and
    the arm joints (-100..100) have different ranges; normalizing per joint evens that out.
    """
    actions = torch.as_tensor(np.stack(ds.ds.hf_dataset["action"]), dtype=torch.float32)
    states = torch.as_tensor(np.stack(ds.ds.hf_dataset["observation.state"]), dtype=torch.float32)
    return {
        "action_mean": actions.mean(0),
        "action_std": actions.std(0).clamp(min=1e-3),
        "state_mean": states.mean(0),
        "state_std": states.std(0).clamp(min=1e-3),
    }
