"""Turns recorded demos into inverse-dynamics training examples.

One example = (image now, image gap_s later, joint state now) -> the actions taken in between.

LeRobotDataset does the hard part (decoding video frames at exact timestamps). We ask it for
two camera frames per sample via `delta_timestamps`, plus the full action sequence between them.
"""

from __future__ import annotations

import sys
from pathlib import Path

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


CACHE_SCALE = 2  # cached frames are 1/2 size per side; the model resizes to 224 (or 256) anyway


def build_frame_cache(ds: LeRobotDataset, camera: str) -> Path:
    """Decode one camera's video for the whole dataset once, at half size, into a .npy file.

    Decoding compressed video for every training sample is far slower than the GPU, so the
    GPU sat idle. Decoding each file once, in order, and reading frames from memory fixes that.
    Row k of the cache is frame k of the dataset (its global "index").
    """
    import av
    import pandas as pd

    root = Path(ds.root)
    meta = ds.meta.info
    h, w = meta["features"][camera]["shape"][:2]
    out = root / f"cache_{camera.split('.')[-1]}_{h // CACHE_SCALE}x{w // CACHE_SCALE}.npy"
    if out.exists():
        return out

    eps = pd.concat(pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").rglob("*.parquet")))
    eps = eps.sort_values("episode_index")
    data = pd.concat(pd.read_parquet(p, columns=["index", "episode_index", "frame_index"])
                     for p in sorted((root / "data").rglob("*.parquet")))
    fps = meta["fps"]
    tmp = out.with_suffix(".tmp.npy")
    cache = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                      shape=(int(data["index"].max()) + 1, h // CACHE_SCALE, w // CACHE_SCALE, 3))
    decoded: dict[tuple[int, int], np.ndarray] = {}  # (chunk, file) -> frame timestamps

    def frames_of(chunk: int, file: int):
        path = root / meta["video_path"].format(video_key=camera, chunk_index=chunk, file_index=file)
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            for f in c.decode(s):
                yield float(f.pts * s.time_base), f.to_ndarray(format="rgb24", width=w // CACHE_SCALE,
                                                               height=h // CACHE_SCALE)

    by_file: dict[tuple[int, int], list] = {}
    for _, e in eps.iterrows():
        key = (int(e[f"videos/{camera}/chunk_index"]), int(e[f"videos/{camera}/file_index"]))
        by_file.setdefault(key, []).append(e)
    for key, rows in by_file.items():
        ts, frames = [], []
        for t, img in frames_of(*key):
            ts.append(t)
            frames.append(img)
        ts = np.asarray(ts)
        for e in rows:
            rows_ep = data[data["episode_index"] == e["episode_index"]]
            for gi, fi in zip(rows_ep["index"], rows_ep["frame_index"]):
                want = float(e[f"videos/{camera}/from_timestamp"]) + fi / fps
                j = int(np.abs(ts - want).argmin())
                assert abs(ts[j] - want) < 0.5 / fps, f"no frame near t={want:.3f} in {key}"
                cache[gi] = frames[j]
        del frames
    cache.flush()
    del cache
    tmp.rename(out)
    return out


ROBUST = Path(__file__).resolve().parents[1] / "idm_robustness"  # the robustness study's code
if str(ROBUST) not in sys.path:
    sys.path.append(str(ROBUST))  # appended, so this folder's own modules always win


class IDMDataset(Dataset):
    """Training examples for the inverse dynamics model, read from a decoded-frame cache.

    Keeps only samples whose future frame is inside the same episode: near the end of an
    episode the "future" frame doesn't exist, and we'd rather drop those than pad them.

    train=True applies cfg.train_corrupt to the future frame half the time (the robustness study's
    training arms): "synthetic" = blur / low-res / JPEG / noise at a random level, "predicted" = the
    frame the cross-fitted predictor made (idm_robustness/predictor.py). The current frame is never
    touched: on a robot it comes from the camera.

    features=Path reads a frozen encoder's output (idm_robustness/cache_features.py) instead of images.
    """

    def __init__(self, cfg: Config, episodes: list[int], train: bool = False, features: Path | None = None):
        self.cfg = cfg
        self.corrupt = cfg.train_corrupt if train else "clean"
        self.features = features
        self.ds = make_lerobot_dataset(cfg, episodes)
        hf = self.ds.hf_dataset
        self.index = np.asarray(hf["index"])
        ep_idx = np.asarray(hf["episode_index"])
        frame_idx = np.asarray(hf["frame_index"])
        self.states = np.stack(hf["observation.state"]).astype(np.float32)
        self.actions = np.stack(hf["action"]).astype(np.float32)
        lengths = {e: int((ep_idx == e).sum()) for e in np.unique(ep_idx)}
        # Rows of one episode are contiguous, so "horizon rows later" is "gap_s later".
        self.valid = [i for i in range(len(ep_idx)) if frame_idx[i] + cfg.horizon < lengths[ep_idx[i]]]
        self.cache_path = build_frame_cache(self.ds, cfg.camera)
        self._cache = None  # opened lazily, once per DataLoader worker
        self._pred = None
        self._rng = None
        if self.corrupt == "predicted":
            self.pred_path = self.cache_path.with_name(self.cache_path.stem + "_pred.npy")
            assert self.pred_path.exists(), f"no predicted frames at {self.pred_path}: run predictor.py first"
        if features is not None:
            from cache_features import FeatureStore  # in idm_robustness

            self.store = FeatureStore(features, cfg.encoder, cfg.clip_mode)
            want = {"clean": ["clean"], "synthetic": ["clean", "synthetic"], "predicted": ["clean", "pred"]}[self.corrupt]
            self.store.require(want)

    def __len__(self) -> int:
        return len(self.valid)

    def _img(self, global_index: int) -> torch.Tensor:
        if self._cache is None:
            self._cache = np.load(self.cache_path, mmap_mode="r")
        return torch.from_numpy(np.ascontiguousarray(self._cache[global_index])).permute(2, 0, 1).float() / 255

    def _future(self, global_index: int) -> torch.Tensor:
        if self.corrupt == "clean":
            return self._img(global_index)
        if self._rng is None:  # one generator per DataLoader worker, seeded differently in each
            info = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng(self.cfg.seed * 1000 + (info.id if info else 0))
        if self._rng.random() >= 0.5:  # half the time the future frame stays clean
            return self._img(global_index)
        if self.corrupt == "predicted":
            if self._pred is None:
                self._pred = np.load(self.pred_path, mmap_mode="r")
            img = np.ascontiguousarray(self._pred[global_index])
        else:
            from corruptions import random_synthetic

            if self._cache is None:
                self._cache = np.load(self.cache_path, mmap_mode="r")
            img = random_synthetic(np.ascontiguousarray(self._cache[global_index]), self._rng)
        return torch.from_numpy(img).permute(2, 0, 1).float() / 255

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        r = self.valid[i]
        h = self.cfg.horizon
        out = {
            "state": torch.from_numpy(self.states[r]),  # (6,) joint positions now
            "actions": torch.from_numpy(self.actions[r:r + h]),  # (horizon, 6)
        }
        if self.features is not None:
            if self._rng is None:
                info = torch.utils.data.get_worker_info()
                self._rng = np.random.default_rng(self.cfg.seed * 1000 + (info.id if info else 0))
            variant = "clean"
            if self.corrupt != "clean" and self._rng.random() < 0.5:
                variant = "pred" if self.corrupt == "predicted" else "synthetic"
            out.update(self.store.get(int(self.index[r]), int(self.index[r + h]), variant, self._rng))
            return out
        out["img_now"] = self._img(self.index[r])  # (3, H/2, W/2), floats in [0, 1]
        out["img_future"] = self._future(self.index[r + h])
        return out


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
