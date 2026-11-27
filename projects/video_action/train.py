"""Train one inverse dynamics model.

    python train.py --encoder scratch --train-episodes 10
    python train.py --encoder vjepa2  --train-episodes 50
    python train.py --encoder imagenet --train-episodes 10 --overfit   # sanity check, see below

Writes to models/video_action/<run>/: best.pt, metrics.jsonl, summary.json.

Sanity check first: `--overfit` trains on one batch over and over. Loss should drop to near 0
in a few hundred steps. If it doesn't, there's a bug, and more data won't fix it.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config
from data import IDMDataset, action_stats
from model import IDM


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def prepare_images(x: torch.Tensor, cfg: Config, train: bool) -> torch.Tensor:
    """Resize for the ResNets (V-JEPA resizes itself) and, in training, jitter the crop.

    Random shifts stop the model memorizing exact pixel positions, which matters a lot with
    only 10 demos. Applied identically to 'now' and 'future' frames so motion between them is kept.
    """
    if cfg.encoder != "vjepa2":
        x = F.interpolate(x, size=(cfg.image_size, cfg.image_size), mode="bilinear", antialias=True)
    if train:
        pad = 8
        b, _, h, w = x.shape
        x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        dx, dy = random.randint(0, 2 * pad), random.randint(0, 2 * pad)
        x = x[:, :, dy : dy + h, dx : dx + w]
    return x


class Normalizer:
    def __init__(self, stats: dict[str, torch.Tensor], device: torch.device):
        self.s = {k: v.to(device) for k, v in stats.items()}

    def state(self, x):
        return (x - self.s["state_mean"]) / self.s["state_std"]

    def action(self, x):
        return (x - self.s["action_mean"]) / self.s["action_std"]

    def unaction(self, x):
        return x * self.s["action_std"] + self.s["action_mean"]


def run_batch(model, batch, norm, cfg, device, train):
    """Returns (loss on normalized actions, predicted actions in joint units, true actions)."""
    now = prepare_images(batch["img_now"].to(device, non_blocking=True), cfg, train)
    fut = prepare_images(batch["img_future"].to(device, non_blocking=True), cfg, train)
    state = norm.state(batch["state"].to(device))
    target = batch["actions"].to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = model(now, fut, state)
    pred = pred.float()
    loss = F.smooth_l1_loss(pred, norm.action(target))
    return loss, norm.unaction(pred), target


@torch.no_grad()
def evaluate(model, loader, norm, cfg, device) -> dict:
    """Error in joint units (the -100..100 scale LeRobot uses), vs. a 'don't move' baseline.

    The baseline predicts every future action = current joint position. Any model that can't
    beat it has learned nothing about motion.
    """
    model.eval()
    errs, base_errs, losses = [], [], []
    for batch in loader:
        loss, pred, target = run_batch(model, batch, norm, cfg, device, train=False)
        state = batch["state"].to(device).unsqueeze(1).expand_as(target)
        errs.append((pred - target).abs().mean(dim=(0, 1)).cpu())
        base_errs.append((state - target).abs().mean(dim=(0, 1)).cpu())
        losses.append(loss.item())
    model.train()
    if model.encoder.trainable is False:
        model.encoder.eval()
    per_joint = torch.stack(errs).mean(0)
    base = torch.stack(base_errs).mean(0)
    return {
        "val_loss": float(np.mean(losses)),
        "val_mae": per_joint.mean().item(),
        "baseline_mae": base.mean().item(),
        "val_mae_per_joint": [round(v, 3) for v in per_joint.tolist()],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="scratch", choices=["scratch", "imagenet", "vjepa2"])
    p.add_argument("--train-episodes", type=int, default=50)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--dataset-dir", type=Path, default=None)
    p.add_argument("--val-episodes", type=int, nargs="+", default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--overfit", action="store_true", help="train on a single batch (bug check)")
    args = p.parse_args()

    cfg = Config(encoder=args.encoder, train_episodes=args.train_episodes)
    for name in ("steps", "batch_size", "num_workers", "dataset_dir", "val_episodes", "val_every"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    device = pick_device()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {cfg.run_name} on {device}")

    train_eps = list(range(cfg.train_episodes))
    assert not set(train_eps) & set(cfg.val_episodes), "training and validation episodes overlap"
    train_ds = IDMDataset(cfg, train_eps)
    val_ds = IDMDataset(cfg, cfg.val_episodes)
    print(f"train samples {len(train_ds)}  val samples {len(val_ds)}")
    norm = Normalizer(action_stats(train_ds), device)

    loader_kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                     pin_memory=device.type == "cuda", persistent_workers=cfg.num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = IDM(cfg.encoder, cfg.horizon).to(device)
    head_params = list(model.head.parameters())
    groups = [{"params": head_params, "lr": cfg.lr}]
    if model.encoder.trainable:
        # Pretrained weights are already good; big updates would wreck them.
        scale = cfg.encoder_lr_scale if getattr(model.encoder, "pretrained", False) else 1.0
        groups.append({"params": model.encoder.parameters(), "lr": cfg.lr * scale})
    else:
        model.encoder.eval()
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]
    n_train = sum(p.numel() for g in groups for p in g["params"])
    print(f"trainable parameters: {n_train / 1e6:.1f}M (encoder {'trained' if model.encoder.trainable else 'frozen'})")

    def lr_factor(step: int) -> float:  # warmup, then cosine decay to 0
        warm = 300
        if step < warm:
            return step / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, cfg.steps - warm)))

    (cfg.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    log = (cfg.out_dir / "metrics.jsonl").open("w")
    best = float("inf")
    fixed_batch = next(iter(train_loader)) if args.overfit else None
    step, t0 = 0, time.time()
    model.train()
    if not model.encoder.trainable:
        model.encoder.eval()

    while step < cfg.steps:
        for batch in [fixed_batch] if args.overfit else train_loader:
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * lr_factor(step)
            loss, _, _ = run_batch(model, batch, norm, cfg, device, train=not args.overfit)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1

            if step % 50 == 0:
                print(f"step {step:5d}  loss {loss.item():.4f}  {step / (time.time() - t0):.1f} it/s")
            if step % cfg.val_every == 0 or step == cfg.steps:
                m = {"step": step, "train_loss": loss.item(), **evaluate(model, val_loader, norm, cfg, device)}
                log.write(json.dumps(m) + "\n")
                log.flush()
                print(f"  val mae {m['val_mae']:.2f}  (don't-move baseline {m['baseline_mae']:.2f})")
                if m["val_loss"] < best:
                    best = m["val_loss"]
                    torch.save({"head": model.head.state_dict(),
                                "encoder": model.encoder.state_dict() if model.encoder.trainable else None,
                                "stats": {k: v.cpu() for k, v in norm.s.items()},
                                "config": cfg.to_dict(), "metrics": m}, cfg.out_dir / "best.pt")
            if step >= cfg.steps:
                break

    summary = json.loads(open(cfg.out_dir / "metrics.jsonl").readlines()[-1])
    best_m = min((json.loads(line) for line in open(cfg.out_dir / "metrics.jsonl")), key=lambda m: m["val_loss"])
    out = {"run": cfg.run_name, "encoder": cfg.encoder, "train_episodes": cfg.train_episodes,
           "best": best_m, "final": summary, "minutes": round((time.time() - t0) / 60, 1)}
    (cfg.out_dir / "summary.json").write_text(json.dumps(out, indent=2))
    print(f"done in {out['minutes']} min; best val mae {best_m['val_mae']:.2f} "
          f"vs baseline {best_m['baseline_mae']:.2f}")


if __name__ == "__main__":
    main()
