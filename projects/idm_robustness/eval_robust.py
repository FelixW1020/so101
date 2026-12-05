"""Phase 1: score every trained IDM on damaged future frames. No training happens here.

    $PY eval_robust.py                                   # every run, both test sets, every family
    $PY eval_robust.py --test rollouts --stride 4        # a quicker first look (every 4th sample)
    $PY eval_robust.py --runs 'idm_scratch_50ep*' --families blur jpeg

For each test set, every model sees exactly the same damaged frames (the damage is seeded per sample),
so models can be compared sample by sample. Writes, per test set:
    results/idm_robustness/eval_<test>.npz   per-sample errors, for plot_robust.py's intervals
    results/idm_robustness/eval_<test>.csv   one row per model x family x level

Columns: mae (mean |predicted - true| action over 15 steps and 6 joints, LeRobot joint units), its 95%
interval from resampling whole episodes, the gripper's own error, smoothness (mean jump between
consecutive predicted actions; artefacts show up as jumps, and jumps are what trip a motor), and the
share of samples the family actually changed (block families only touch frames where the block is
still at its start; for those, every number is over the changed samples only).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import OUT, REPO, EpisodeFrames, bootstrap_ci, load_checkpoint, pick_device, test_sources
from corruptions import BLOCK_FAMILIES, LEVELS, block_present, corrupt

sys.path.insert(0, str(REPO / "projects" / "video_action"))
from train import prepare_images  # noqa: E402
from encoders import FROZEN, backbone  # noqa: E402

RUNS = REPO / "models" / "video_action"


class DamagedFrames(Dataset):
    """The test samples of one source, under every (family, level): item c * n + i is sample i
    under condition c. One dataset for all conditions, so the loader's workers start only once."""

    def __init__(self, src, rows: np.ndarray, conds: list[tuple[str, int]], horizon: int = 15):
        self.src, self.rows, self.conds, self.h = src, rows, conds, horizon
        self._eps: dict[int, EpisodeFrames] = {}

    def __len__(self):
        return len(self.rows) * len(self.conds)

    def episode(self, e: int) -> EpisodeFrames:
        if e not in self._eps:
            self._eps[e] = EpisodeFrames(self.src, e)
        return self._eps[e]

    def __getitem__(self, j):
        family, level = self.conds[j // len(self.rows)]
        r = int(self.rows[j % len(self.rows)])
        src, h = self.src, self.h
        now, fut = src.image(r), src.image(r + h)
        affected = True
        if level > 0:
            seed = int(hashlib.md5(f"{src.name}:{r}:{family}:{level}".encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            ctx = {}
            if family in BLOCK_FAMILIES or family == "wrong_moment":
                ep = self.episode(int(src.episode[r]))
                ctx = ep.context(int(src.frame[r]) + h, pred=None)
                if family in BLOCK_FAMILIES:
                    affected = block_present(fut, ctx["block"])
            if family == "predicted":
                ctx = {"pred": src.pred_image(r + h)}
            if family == "video_model":
                ctx = {"pred": src.vid_image(r + h)}
            fut = corrupt(family, level, fut, now, rng, ctx)

        def t(x):
            return torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255

        return {"img_now": t(now), "img_future": t(fut), "state": torch.from_numpy(src.states[r]),
                "actions": torch.from_numpy(src.actions[r:r + h]), "affected": affected}


@torch.no_grad()
def predict_all(models, batch, device) -> list[torch.Tensor]:
    """Predicted actions (B, 15, 6) in joint units for every model, sharing frozen-encoder passes."""
    now_raw = batch["img_now"].to(device)
    fut_raw = batch["img_future"].to(device)
    state_raw = batch["state"].to(device)
    shared: dict = {}
    out = []
    for name, model, stats, cfg in models:
        now, fut = prepare_images(now_raw, fut_raw, cfg, train=False)
        if cfg.blind == "now_only":
            fut = now
        elif cfg.blind == "state_only":
            now, fut = torch.zeros_like(now), torch.zeros_like(fut)
        state = (state_raw - stats["state_mean"]) / stats["state_std"]
        frozen = cfg.encoder in FROZEN and cfg.blind == "none"
        key = (backbone(cfg.encoder), cfg.clip_mode)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if frozen:
                if key not in shared:
                    shared[key] = model.features(now, fut)
                pred = model.head_from_features(shared[key], state)
            else:
                pred = model(now, fut, state)
        out.append(pred.float() * stats["action_std"] + stats["action_mean"])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="idm_*", help="glob of run folders under models/video_action")
    p.add_argument("--test", default="both", choices=["demos", "rollouts", "both"])
    p.add_argument("--families", nargs="+", default=None)
    p.add_argument("--stride", type=int, default=1, help="use every n-th sample (frames 1/30 s apart are near-copies)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rows-file", default=None, help="score only these table rows (.npy), e.g. those with video-model frames")
    p.add_argument("--tag", default="", help="output name suffix: eval_<test>_<tag>.csv (so runs don't overwrite)")
    args = p.parse_args()

    device = pick_device()
    run_dirs = sorted(d for d in RUNS.glob(args.runs) if (d / "best.pt").exists())
    if not run_dirs:
        raise SystemExit(f"no runs matching {args.runs} under {RUNS}")
    pool: dict = {}
    models = []
    for d in run_dirs:
        model, stats, cfg = load_checkpoint(d / "best.pt", device, pool)
        models.append((d.name, model, stats, cfg))
    print(f"{len(models)} models on {device}: {', '.join(m[0] for m in models)}")

    for src, episodes in test_sources(args.test):
        rows = src.rows(episodes, args.stride)
        if args.rows_file:
            rows = np.intersect1d(src.rows(episodes), np.load(args.rows_file))
        has = {"predicted": all(part.pred_path.exists() for part in getattr(src, "parts", [src])),
               "video_model": all(part.vid_path.exists() for part in getattr(src, "parts", [src])) and bool(args.rows_file)}
        families = args.families or [f for f in LEVELS if has.get(f, True)]
        conds = [("clean", 0)] + [(f, lv) for f in families for lv in range(1, 6)]
        n_m, n_c, n = len(models), len(conds), len(rows)
        err = np.zeros((n_m, n_c, n), np.float32)
        grip = np.zeros_like(err)
        smooth = np.zeros_like(err)
        affected = np.ones((n_c, n), bool)
        dont_move = np.array([np.abs(src.actions[r:r + 15] - src.states[r]).mean() for r in rows], np.float32)
        print(f"\n{src.name}: {n} samples from {len(np.unique(src.episode[rows]))} episodes, {n_c} conditions")
        t0 = time.time()
        # Batches never mix conditions: each is a run of consecutive samples under one condition.
        batches = [list(range(c * n + i, c * n + min(i + args.batch_size, n)))
                   for c in range(n_c) for i in range(0, n, args.batch_size)]
        dl = iter(DataLoader(DamagedFrames(src, rows, conds), batch_sampler=batches,
                             num_workers=args.workers, prefetch_factor=4 if args.workers else None))
        for c, (fam, lv) in enumerate(conds):
            k = 0
            while k < n:
                batch = next(dl)
                b = len(batch["state"])
                target = batch["actions"].to(device)
                for m, pred in enumerate(predict_all(models, batch, device)):
                    d = (pred - target).abs()
                    err[m, c, k:k + b] = d.mean((1, 2)).cpu().numpy()
                    grip[m, c, k:k + b] = d[:, :, 5].mean(1).cpu().numpy()
                    smooth[m, c, k:k + b] = (pred[:, 1:] - pred[:, :-1]).abs().mean((1, 2)).cpu().numpy()
                affected[c, k:k + b] = batch["affected"].numpy()
                k += b
            done = (c + 1) / n_c
            print(f"  {fam}:{lv}  mean mae {err[:, c].mean():.2f}  "
                  f"[{done:.0%}, {(time.time() - t0) / done * (1 - done) / 60:.0f} min left]", flush=True)

        OUT.mkdir(parents=True, exist_ok=True)
        stem = f"eval_{src.name}" + (f"_{args.tag}" if args.tag else "")
        np.savez_compressed(OUT / f"{stem}.npz", err=err, grip=grip, smooth=smooth, affected=affected,
                            episode=src.episode[rows], rows=rows, dont_move=dont_move,
                            models=np.array([m[0] for m in models]),
                            conds=np.array([f"{f}:{lv}" for f, lv in conds]))
        with open(OUT / f"{stem}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "family", "level", "value", "mae", "ci_lo", "ci_hi", "clean_same_samples",
                        "gripper_mae", "smoothness", "affected_frac", "dont_move_mae"])
            eps = src.episode[rows]
            for m, (name, *_rest) in enumerate(models):
                for c, (fam, lv) in enumerate(conds):
                    sel = affected[c] if fam in BLOCK_FAMILIES else np.ones(n, bool)
                    if sel.sum() == 0:
                        continue
                    lo, hi = bootstrap_ci(err[m, c, sel], eps[sel])
                    w.writerow([name, fam, lv, LEVELS[fam][lv - 1] if lv else 0,
                                round(float(err[m, c, sel].mean()), 4), round(lo, 4), round(hi, 4),
                                round(float(err[m, 0, sel].mean()), 4),
                                round(float(grip[m, c, sel].mean()), 4), round(float(smooth[m, c, sel].mean()), 4),
                                round(float(sel.mean()), 3), round(float(dont_move[sel].mean()), 4)])
        print(f"wrote {OUT / f'{stem}.csv'}")


if __name__ == "__main__":
    main()
