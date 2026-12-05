"""Shared pieces for the robustness study: where the data is, reading frames, loading checkpoints.

Two test sets, both already recorded (no new demos needed):
    demos      block_to_bin episodes 50-54. The original 9 runs picked their checkpoint on these, so
               for those runs this number flatters them. New runs pick on 45-49 instead.
    rollouts   the 69 trials the ACT policies ran on the real arm (data/eval/act_*). Same front camera
               (within ~3 px), same action format, never trained on by any IDM. The arm was driven by
               a policy rather than by hand, so the motion is also a little different from the demos.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
VA = REPO / "projects" / "video_action"
sys.path.insert(0, str(VA))

from config import Config  # noqa: E402
from data import build_frame_cache  # noqa: E402
from model import IDM  # noqa: E402
from encoders import FROZEN, backbone  # noqa: E402

DEMOS = REPO / "data" / "block_to_bin"
ROLLOUTS = sorted((REPO / "data" / "eval").glob("act_*"))
OUT = REPO / "results" / "idm_robustness"
HORIZON = 15
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FrameSource:
    """One recorded dataset: its table (state, action per frame) and its decoded-frame cache."""

    def __init__(self, root: Path, name: str | None = None):
        import pandas as pd

        self.root, self.name = Path(root), name or Path(root).name
        df = pd.concat(pd.read_parquet(p, columns=["index", "episode_index", "frame_index", "observation.state", "action"])
                       for p in sorted((self.root / "data").rglob("*.parquet")))
        df = df.sort_values("index").reset_index(drop=True)
        self.index = df["index"].to_numpy()
        self.episode = df["episode_index"].to_numpy()
        self.frame = df["frame_index"].to_numpy()
        self.states = np.stack(df["observation.state"]).astype(np.float32)
        self.actions = np.stack(df["action"]).astype(np.float32)
        cache = self.root / "cache_front_320x240.npy"
        if not cache.exists():  # build_frame_cache needs only the folder and its info.json (no Hub lookup)
            import json
            from types import SimpleNamespace

            info = json.loads((self.root / "meta" / "info.json").read_text())
            cache = build_frame_cache(SimpleNamespace(root=self.root, meta=SimpleNamespace(info=info)),
                                      "observation.images.front")
        self.cache_path = cache
        self._cache = None
        self.pred_path = self.root / "cache_front_320x240_pred.npy"  # the predictor's frames (phase 2)
        self._pred = None
        self.vid_path = self.root / "cache_front_320x240_vid.npy"  # an off-the-shelf video model's frames
        self._vid = None

    def __getstate__(self):  # DataLoader workers reopen the memory-mapped caches themselves
        d = dict(self.__dict__)
        d["_cache"] = d["_pred"] = d["_vid"] = None
        return d

    @property
    def cache(self) -> np.ndarray:
        if self._cache is None:
            self._cache = np.load(self.cache_path, mmap_mode="r")
        return self._cache

    @property
    def pred(self) -> np.ndarray | None:
        if self._pred is None and self.pred_path.exists():
            self._pred = np.load(self.pred_path, mmap_mode="r")
        return self._pred

    def image(self, row: int) -> np.ndarray:
        """Frame of table row `row` (cache size, uint8 RGB)."""
        return np.asarray(self.cache[self.index[row]])

    def pred_image(self, row: int):
        p = self.pred
        return None if p is None else np.asarray(p[self.index[row]])

    @property
    def vid(self) -> np.ndarray | None:
        if self._vid is None and self.vid_path.exists():
            self._vid = np.load(self.vid_path, mmap_mode="r")
        return self._vid

    def vid_image(self, row: int):
        v = self.vid
        return None if v is None else np.asarray(v[self.index[row]])

    def episodes(self) -> list[int]:
        return sorted(int(e) for e in np.unique(self.episode))

    def rows(self, episodes: list[int] | None = None, stride: int = 1) -> np.ndarray:
        """Table rows that can be a sample: the frame 15 steps later is in the same episode."""
        eps = set(self.episodes() if episodes is None else episodes)
        lengths = {e: int((self.episode == e).sum()) for e in eps}
        ok = [r for r in range(len(self.index))
              if self.episode[r] in eps and self.frame[r] + HORIZON < lengths[self.episode[r]]]
        return np.asarray(ok[::stride])


@lru_cache(maxsize=None)
def demo_cache() -> FrameSource:
    return FrameSource(DEMOS, "demos")


class EpisodeFrames:
    """Frames of one episode by frame number, plus what the corruptions need about it."""

    def __init__(self, src: FrameSource, episode: int):
        from corruptions import block_info

        self.src = src
        self.rows = np.flatnonzero(src.episode == episode)  # table rows, in frame order
        self.n = len(self.rows)
        self.block = block_info(self.frame(0), self.frame(self.n - 1))

    def frame(self, t: int) -> np.ndarray:
        return self.src.image(self.rows[t])

    def context(self, t_future: int, pred: np.ndarray | None) -> dict:
        def frame_at(offset: int) -> np.ndarray:
            """A frame `offset` steps away from the true future: later if the episode allows, else earlier."""
            t = t_future + offset if t_future + offset < self.n else max(0, t_future - offset)
            return self.frame(t)

        return {"block": self.block, "frame_at": frame_at, "pred": pred}


def load_checkpoint(path: Path, device: torch.device, encoder_pool: dict | None = None):
    """A trained IDM from best.pt -> (model, stats, cfg). encoder_pool shares one frozen backbone
    between checkpoints that use the same one (they're identical, and each ViT-L is 1.2 GB)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["config"])
    key = (backbone(cfg.encoder), cfg.clip_mode)
    frozen = cfg.encoder in FROZEN
    shared = encoder_pool.get(key) if (encoder_pool is not None and frozen) else None
    model = IDM(cfg.encoder, cfg.horizon, clip_mode=cfg.clip_mode, build_backbone=shared is None)
    if shared is not None:
        model.encoder = shared
    elif encoder_pool is not None and frozen:
        encoder_pool[key] = model.encoder
    model.head.load_state_dict(ck["head"])
    if ck.get("probe") is not None:
        model.probe.load_state_dict(ck["probe"])
    if ck.get("frame_tag") is not None:
        model.frame_tag.data.copy_(ck["frame_tag"])
    if ck.get("encoder") is not None:
        model.encoder.load_state_dict(ck["encoder"])
    stats = {k: v.to(device) for k, v in ck["stats"].items()}
    return model.to(device).eval(), stats, cfg


def bootstrap_ci(per_sample: np.ndarray, episodes: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean, resampling whole episodes (frames within an episode are not
    independent, so resampling frames would give intervals that are too narrow)."""
    rng = np.random.default_rng(seed)
    eps = np.unique(episodes)
    sums = np.array([per_sample[episodes == e].sum() for e in eps])
    counts = np.array([(episodes == e).sum() for e in eps])
    pick = rng.integers(0, len(eps), (n, len(eps)))
    means = sums[pick].sum(1) / np.maximum(counts[pick].sum(1), 1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def test_sources(which: str) -> list[tuple[FrameSource, list[int]]]:
    """[(dataset, episodes)] for "demos" (50-54), "rollouts" (all 69 policy trials) or "both"."""
    out = []
    if which in ("demos", "both"):
        out.append((demo_cache(), [50, 51, 52, 53, 54]))
    if which in ("rollouts", "both"):
        out.append((RolloutSet(), None))
    return out


class RolloutSet(FrameSource):
    """All four rollout datasets as one source, episodes renumbered 0..68 (act_10ep first)."""

    def __init__(self):
        parts = [FrameSource(r) for r in ROLLOUTS]
        self.name, self.root = "rollouts", ROLLOUTS[0].parent
        self.parts, off, eps, rows = parts, 0, [], []
        for k, p in enumerate(parts):
            eps.append(p.episode + off)
            off += len(p.episodes())
        self.episode = np.concatenate(eps)
        self.frame = np.concatenate([p.frame for p in parts])
        self.states = np.concatenate([p.states for p in parts])
        self.actions = np.concatenate([p.actions for p in parts])
        # global cache row = (part, row in that part's cache); keep both
        self.part = np.concatenate([np.full(len(p.index), k) for k, p in enumerate(parts)])
        self.index = np.concatenate([p.index for p in parts])
        self.origin = [p.name for p in parts]

    def __getstate__(self):
        return dict(self.__dict__)

    def image(self, row: int) -> np.ndarray:
        return np.asarray(self.parts[self.part[row]].cache[self.index[row]])

    def pred_image(self, row: int):
        p = self.parts[self.part[row]].pred
        return None if p is None else np.asarray(p[self.index[row]])

    def vid_image(self, row: int):
        v = self.parts[self.part[row]].vid
        return None if v is None else np.asarray(v[self.index[row]])
