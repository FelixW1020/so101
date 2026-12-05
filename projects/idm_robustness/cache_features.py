"""Run a frozen encoder over every demo frame once and keep its output on disk.

    $PY cache_features.py --encoder vjepa2_clip                       # clean frames
    $PY cache_features.py --encoder vjepa2_clip --variants synthetic  # 4 damaged copies (training arm B)
    $PY cache_features.py --encoder dinov2 --variants clean synthetic pred

A frozen ViT-L gives the same output for the same frame every time, so computing it inside every
training step (what the original vjepa2 runs did) wastes almost all the GPU time. With the cache,
a frozen-encoder run trains only the probe and the MLP:
    python ../video_action/train.py --encoder vjepa2_clip --features ~/so101/data/block_to_bin/features

Stored as float16 in <dataset>/features/:
    vjepa2          one 1024-d vector per frame (the mean of its patch tokens, as the original runs used)
    dinov2          64 tokens per frame (an 8 x 8 grid)
    vjepa2_clip<m>  per sample, keyed by its current frame: the [now, future] clip's tokens (64 per
                    2-frame step), because a clip encoder sees both frames together
Variants: clean; synthetic0..3 (blur / low-res / JPEG / noise at a random level, a different draw in
each copy); pred (the predictor's frames, after predictor.py write). Damage only ever goes on the
future frame. Sizes: dinov2 or vjepa2_clip ~2.9 GB per variant for the 22k demo frames.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
N_SYNTH = 4


def key(encoder: str, clip_mode: str = "2") -> str:
    if encoder == "vjepa2_clip":
        return f"vjepa2_clip{clip_mode}"
    return "dinov2" if encoder == "dinov2_joint" else encoder  # same frozen network, same features


class FeatureStore:
    """Read side, used by video_action/data.py when training with --features."""

    def __init__(self, folder: Path, encoder: str, clip_mode: str = "2"):
        self.folder, self.key, self.pair = Path(folder), key(encoder, clip_mode), encoder == "vjepa2_clip"
        self._open: dict[str, np.ndarray] = {}

    def path(self, variant: str) -> Path:
        return self.folder / f"{self.key}_{variant}.npy"

    def require(self, variants: list[str]) -> None:
        for v in variants:
            names = [f"synthetic{k}" for k in range(N_SYNTH)] if v == "synthetic" else [v]
            for n in names:
                assert self.path(n).exists(), f"missing {self.path(n)}: run cache_features.py --variants {v}"

    def _arr(self, variant: str) -> np.ndarray:
        if variant not in self._open:
            self._open[variant] = np.load(self.path(variant), mmap_mode="r")
        return self._open[variant]

    def get(self, now_idx: int, fut_idx: int, variant: str, rng: np.random.Generator) -> dict:
        if variant == "synthetic":
            variant = f"synthetic{int(rng.integers(N_SYNTH))}"
        t = lambda a: torch.from_numpy(np.array(a))  # noqa: E731
        if self.pair:
            return {"feat_pair": t(self._arr(variant)[now_idx])}
        return {"feat_now": t(self._arr("clean")[now_idx]), "feat_future": t(self._arr(variant)[fut_idx])}


def main() -> None:
    from common import REPO, demo_cache, pick_device

    sys.path.insert(0, str(REPO / "projects" / "video_action"))
    from corruptions import random_synthetic
    from encoders import build_encoder

    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True, choices=["vjepa2", "vjepa2_clip", "dinov2"])
    p.add_argument("--clip-mode", default="2", choices=["2", "4"])
    p.add_argument("--variants", nargs="+", default=["clean"], choices=["clean", "synthetic", "pred"])
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    device = pick_device()
    src = demo_cache()
    enc = build_encoder(args.encoder, args.clip_mode).to(device).eval()
    store = FeatureStore(src.root / "features", args.encoder, args.clip_mode)
    store.folder.mkdir(exist_ok=True)
    n_rows = int(src.index.max()) + 1
    pair = args.encoder == "vjepa2_clip"
    horizon = 15

    def to_t(imgs):
        return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255).to(device)

    @torch.no_grad()
    def encode(now_imgs, fut_imgs):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if pair:
                return enc(to_t(now_imgs), to_t(fut_imgs)).float()
            out = enc(to_t(fut_imgs)).float()
            return out

    names = []
    for v in args.variants:
        names += [f"synthetic{k}" for k in range(N_SYNTH)] if v == "synthetic" else [v]
    if "pred" in names:
        assert src.pred is not None, "no predicted frames yet: run predictor.py write first"
    for name in names:
        out = store.path(name)
        if out.exists():
            print(f"have {out}")
            continue
        # Pair features: one per sample, keyed by its current frame. Frame features: one per frame.
        rows = src.rows() if pair else np.arange(len(src.index))
        probe_out = encode([src.image(int(rows[0]))], [src.image(int(rows[0]) + (horizon if pair else 0))])
        shape = (n_rows,) + tuple(probe_out.shape[1:])
        arr = np.lib.format.open_memmap(out.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16, shape=shape)
        for i in range(0, len(rows), args.batch_size):
            rr = [int(r) for r in rows[i:i + args.batch_size]]
            fut_rows = [r + horizon for r in rr] if pair else rr
            futs = []
            for r in fut_rows:
                if name.startswith("synthetic"):
                    rng = np.random.default_rng(int(name[-1]) * 10_000_000 + int(src.index[r]))
                    futs.append(random_synthetic(src.image(r), rng))
                elif name == "pred":
                    futs.append(src.pred_image(r))
                else:
                    futs.append(src.image(r))
            nows = [src.image(r) for r in rr] if pair else futs
            f = encode(nows, futs)
            arr[[int(src.index[r]) for r in rr]] = f.cpu().numpy().astype(np.float16)
            if i % (args.batch_size * 50) == 0:
                print(f"  {name}: {i}/{len(rows)}", flush=True)
        arr.flush()
        del arr
        out.with_suffix(".tmp.npy").rename(out)
        print(f"wrote {out} {shape}")


if __name__ == "__main__":
    main()
