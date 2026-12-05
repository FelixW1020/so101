"""Why some encoders break: how far damage moves the features the IDM's head reads, next to how
far real motion moves them.

    $PY feature_shift.py                 # 45-demo seed-0 checkpoint of every encoder, test demos 50-54
    $PY feature_shift.py --stride 5

For each test sample, x(a, b) is what the MLP head sees from the images (model.head_input):
    motion = |x(now, future) - x(now, now)|       how much the real half second of motion moves it
    damage = |x(now, damaged future) - x(now, future)|
The ratio damage / motion, averaged over samples, says how loud the damage is compared with the
signal the head was trained to read. Above 1, the damage moves the features more than the motion
does, so the head cannot tell them apart. Ratios, not raw distances, so encoders with different
feature scales can be compared.

Writes results/idm_robustness/feature_shift.json and feature_shift.png.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np
import torch

from common import OUT, REPO, demo_cache, load_checkpoint, pick_device
from corruptions import corrupt

sys.path.insert(0, str(REPO / "projects" / "video_action"))
from train import prepare_images  # noqa: E402

ENCODERS = ["scratch", "imagenet", "vjepa2", "vjepa2_clip", "dinov2", "dinov2_joint"]
FAMILIES = ["blur", "lowres", "jpeg", "noise", "arm_smear", "color", "predicted"]
LEVELS = [1, 3, 5]
TEST = [50, 51, 52, 53, 54]
H = 15


def t(x):
    return torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255


@torch.no_grad()
def head_in(model, cfg, now, fut, device):
    now, fut = prepare_images(now.to(device), fut.to(device), cfg, train=False)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model.head_input(model.features(now, fut)).float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    device = pick_device()
    src = demo_cache()
    rows = [int(r) for r in src.rows(TEST, args.stride)]
    print(f"{len(rows)} test samples")

    pool: dict = {}
    models = {}
    for enc in ENCODERS:
        ck = REPO / "models" / "video_action" / f"idm_{enc}_45ep_s0" / "best.pt"
        if ck.exists():
            models[enc] = load_checkpoint(ck, device, pool)
    print("encoders:", list(models))

    def damaged(r, family, level):
        now, fut = src.image(r), src.image(r + H)
        seed = int(hashlib.md5(f"{src.name}:{r}:{family}:{level}".encode()).hexdigest()[:8], 16)
        ctx = {"pred": src.pred_image(r + H)} if family == "predicted" else {}
        return corrupt(family, level, fut, now, np.random.default_rng(seed), ctx)

    out = {}
    for enc, (model, _stats, cfg) in models.items():
        motion, damage = [], {(f, lv): [] for f in FAMILIES for lv in LEVELS}
        for i in range(0, len(rows), args.batch_size):
            rr = rows[i:i + args.batch_size]
            now = torch.stack([t(src.image(r)) for r in rr])
            fut = torch.stack([t(src.image(r + H)) for r in rr])
            x_true = head_in(model, cfg, now, fut, device)
            motion.append((x_true - head_in(model, cfg, now, now, device)).norm(dim=1).cpu())
            for f in FAMILIES:
                if f == "predicted" and src.pred is None:
                    continue
                for lv in LEVELS:
                    dmg = torch.stack([t(damaged(r, f, lv)) for r in rr])
                    damage[(f, lv)].append((head_in(model, cfg, now, dmg, device) - x_true).norm(dim=1).cpu())
        m = torch.cat(motion).mean().item()
        out[enc] = {"motion": m, "ratio": {f"{f}:{lv}": torch.cat(v).mean().item() / m for (f, lv), v in damage.items() if v}}
        print(enc, {k: round(v, 2) for k, v in out[enc]["ratio"].items() if k.endswith(":3")}, flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feature_shift.json").write_text(json.dumps({"samples": len(rows), "levels": LEVELS, "encoders": out}, indent=2))
    print("wrote", OUT / "feature_shift.json")


if __name__ == "__main__":
    main()
