"""Phase 2: a small learned video predictor, whose guesses become the realistic "predicted" damage.

    $PY predictor.py train            # 5 folds over the 55 demos (GPU: ~2-4 h total; runs on MPS, slowly)
    $PY predictor.py write            # predicted future frames for every demo and every rollout
    $PY predictor.py train --steps 300 --folds 0   # quick pipeline check

A U-Net takes the current frame, the frame 5 steps earlier (so it can see velocity) and the joint
state, and outputs the frame 0.5 s ahead, trained with an L1 loss. It is never given the actions
for the next 0.5 s: those are what the IDM must recover, and seeing them would leak the answer
into the frame. Where the motion is uncertain its output goes soft, which is how real video
prediction fails.

Cross-fitted: the demos are split into 5 folds by episode, and each fold's frames are predicted by
the model trained on the other four, so no IDM is ever scored on frames the predictor memorised.
Rollouts were never trained on, so any fold's model may predict them (fold = episode mod 5).

Output, next to each dataset's frame cache: cache_front_320x240_pred.npy, same rows as the cache;
row k = the prediction of frame k made from frames k-15, k-20 and the state at k-15 (rows without
that history keep the real frame). Quality, against the copy-the-current-frame baseline, goes to
results/idm_robustness/predictor.json so a reader knows what quality of video the IDM was reading.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import OUT, REPO, ROLLOUTS, FrameSource, demo_cache, pick_device

H = 15        # predict this many steps ahead (0.5 s)
PAST = 5      # and also look this many steps back
FOLDS = 5
CKPT = REPO / "models" / "idm_robustness" / "predictor"


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class UNet(nn.Module):
    """6 image channels (now, past) in, 3 out (the future), the joint state added at the bottleneck.
    Predicts the change from the current frame, so standing still is the easy default."""

    def __init__(self, base: int = 32, n_state: int = 6):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.down = nn.ModuleList([block(6, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])])
        self.state = nn.Linear(n_state, c[3])
        self.up = nn.ModuleList([block(c[3] + c[2], c[2]), block(c[2] + c[1], c[1]), block(c[1] + c[0], c[0])])
        self.out = nn.Conv2d(c[0], 3, 1)

    def forward(self, now, past, state):
        x = torch.cat([now, past], 1)
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        x = x + self.state(state)[:, :, None, None]
        for u, s in zip(self.up, reversed(skips[:-1])):
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = u(torch.cat([x, s], 1))
        return (now + self.out(x)).clamp(0, 1)


class Pairs(torch.utils.data.Dataset):
    """(now, past, state) -> future, for the rows of `src` in the given episodes."""

    def __init__(self, src: FrameSource, episodes, stats):
        self.src, self.stats = src, stats
        self.rows = [r for r in src.rows(episodes) if src.frame[r] >= PAST]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        t = lambda x: torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255  # noqa: E731
        s = (self.src.states[r] - self.stats["mean"]) / self.stats["std"]
        return t(self.src.image(r)), t(self.src.image(r - PAST)), torch.from_numpy(s.astype(np.float32)), t(self.src.image(r + H))


def fold_of(episode: int) -> int:
    return episode % FOLDS


def state_stats(src):
    return {"mean": src.states.mean(0), "std": src.states.std(0) + 1e-3}


def psnr(a, b):
    mse = F.mse_loss(a, b, reduction="none").mean((1, 2, 3))
    return (10 * torch.log10(1 / mse.clamp(min=1e-10)))


def train(args):
    device = pick_device()
    src = demo_cache()
    eps = src.episodes()
    stats = state_stats(src)
    CKPT.mkdir(parents=True, exist_ok=True)
    report = {}
    for k in args.folds:
        held = [e for e in eps if fold_of(e) == k]
        ds = Pairs(src, [e for e in eps if fold_of(e) != k], stats)
        val = Pairs(src, held, stats)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                         num_workers=args.workers, persistent_workers=args.workers > 0)
        net = UNet().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        step, t0 = 0, time.time()
        print(f"fold {k}: train {len(ds)} samples, held-out episodes {held}")
        while step < args.steps:
            for now, past, s, fut in dl:
                lr = 1e-3 * 0.5 * (1 + math.cos(math.pi * step / args.steps))
                for g in opt.param_groups:
                    g["lr"] = lr
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred = net(now.to(device), past.to(device), s.to(device))
                loss = F.l1_loss(pred.float(), fut.to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
                if step % 100 == 0:
                    print(f"  step {step}  L1 {loss.item():.4f}  {step / (time.time() - t0):.1f} it/s", flush=True)
                if step >= args.steps:
                    break
        torch.save({"net": net.state_dict(), "stats": stats}, CKPT / f"fold{k}.pt")
        report[f"fold{k}"] = quality(net, val, device)
        print(f"  held-out: {report[f'fold{k}']}")
    f = OUT / "predictor.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(old | report, indent=2))


@torch.no_grad()
def quality(net, val, device, max_batches: int = 40) -> dict:
    """L1 and PSNR on held-out frames, against the baseline that predicts no change."""
    net.eval()
    dl = torch.utils.data.DataLoader(val, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0))
    l1, l1c, ps, psc = [], [], [], []
    for i, (now, past, s, fut) in enumerate(dl):
        if i >= max_batches:
            break
        now, fut = now.to(device), fut.to(device)
        pred = net(now, past.to(device), s.to(device)).float()
        l1.append(F.l1_loss(pred, fut).item())
        l1c.append(F.l1_loss(now, fut).item())
        ps.append(psnr(pred, fut).mean().item())
        psc.append(psnr(now, fut).mean().item())
    net.train()
    return {"l1": round(float(np.mean(l1)), 4), "l1_copy_now": round(float(np.mean(l1c)), 4),
            "psnr": round(float(np.mean(ps)), 2), "psnr_copy_now": round(float(np.mean(psc)), 2)}


@torch.no_grad()
def write(args):
    device = pick_device()
    nets = {}
    for k in range(FOLDS):
        ck = torch.load(CKPT / f"fold{k}.pt", map_location=device, weights_only=False)
        nets[k] = UNet().to(device).eval()
        nets[k].load_state_dict(ck["net"])
        stats = ck["stats"]
    for src in [demo_cache()] + [FrameSource(r) for r in ROLLOUTS]:
        out = src.pred_path
        tmp = out.with_suffix(".tmp.npy")
        cache = src.cache
        pred = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=cache.shape)
        pred[:] = cache  # rows without enough history keep the real frame
        rows = [r for r in src.rows() if src.frame[r] >= PAST]
        t = lambda x: torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255  # noqa: E731
        for i in range(0, len(rows), 64):
            rr = rows[i:i + 64]
            for k in range(FOLDS):
                sel = [r for r in rr if fold_of(int(src.episode[r])) == k]
                if not sel:
                    continue
                now = torch.stack([t(src.image(r)) for r in sel]).to(device)
                past = torch.stack([t(src.image(r - PAST)) for r in sel]).to(device)
                s = torch.from_numpy(((src.states[sel] - stats["mean"]) / stats["std"]).astype(np.float32)).to(device)
                img = (nets[k](now, past, s).float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                for r, im in zip(sel, img):
                    pred[src.index[r + H]] = im
        pred.flush()
        del pred
        tmp.rename(out)
        print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["train", "write"])
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--folds", type=int, nargs="+", default=list(range(FOLDS)))
    args = p.parse_args()
    train(args) if args.what == "train" else write(args)


if __name__ == "__main__":
    main()
