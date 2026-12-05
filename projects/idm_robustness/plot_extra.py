"""Charts for the stronger-evidence stage.

    uv run --no-project --with matplotlib --with numpy python plot_extra.py

feature_shift.png   damage / motion ratio of the head's input, per encoder and kind of damage
video_model.png     error on LTX-Video futures vs the same samples clean, per encoder and training arm
video_model.md      the numbers behind it, with 95% intervals over episodes
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results" / "idm_robustness"
ENC = ["scratch", "imagenet", "vjepa2", "vjepa2_clip", "dinov2", "dinov2_joint"]
LABEL = {"scratch": "ResNet-18, scratch", "imagenet": "ResNet-18, ImageNet", "vjepa2": "V-JEPA 2, each frame alone",
         "vjepa2_clip": "V-JEPA 2, one clip", "dinov2": "DINOv2, frames apart", "dinov2_joint": "DINOv2, frames together"}
COLOR = {"scratch": "#6b6b6b", "imagenet": "#2a6fdb", "vjepa2": "#d9480f", "vjepa2_clip": "#a61e4d",
         "dinov2": "#2b8a3e", "dinov2_joint": "#8bc34a"}
FAM = {"blur": "Blur", "lowres": "Low res.", "jpeg": "JPEG", "noise": "Noise", "arm_smear": "Arm smear",
       "color": "Colour", "predicted": "U-Net frame"}
ARM = {"clean": "clean frames", "synthetic": "+ synthetic damage", "predicted": "+ predicted frames"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def feature_shift():
    f = OUT / "feature_shift.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())["encoders"]
    encs = [e for e in ENC if e in d]
    fams = [k for k in FAM if f"{k}:3" in d[encs[0]]["ratio"]]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / len(encs)
    for i, e in enumerate(encs):
        y = [d[e]["ratio"][f"{k}:3"] for k in fams]
        ax.bar(np.arange(len(fams)) + (i - (len(encs) - 1) / 2) * w, y, w, color=COLOR[e], label=LABEL[e])
    ax.axhline(1, color="#17181b", lw=1, ls=":")
    ax.text(-0.45, 1.04, "above this line, damage moves the features more than real motion does", ha="left", va="bottom", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_yscale("log")
    ax.set_xticks(range(len(fams)), [FAM[k] for k in fams])
    ax.set_ylabel("feature change from damage\n÷ change from real motion")
    ax.set_title("How loud the damage is, as the action head sees it (level 3 of 5, test demos)", fontsize=11)
    ax.legend(ncol=3, fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(OUT / "feature_shift.png", dpi=200, bbox_inches="tight")
    print("wrote feature_shift.png")


def boot(x, ep, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    eps = np.unique(ep)
    s = np.array([x[ep == e].sum() for e in eps]); c = np.array([(ep == e).sum() for e in eps])
    pick = rng.integers(0, len(eps), (n, len(eps)))
    m = s[pick].sum(1) / c[pick].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def video_model():
    f = OUT / "eval_rollouts_video.npz"
    if not f.exists():
        return
    z = np.load(f)
    conds = list(z["conds"]); models = list(z["models"]); err, ep = z["err"], z["episode"]
    c0, c5 = conds.index("clean:0"), conds.index("video_model:5")
    groups: dict = {}
    for m, name in enumerate(models):
        g = re.match(r"idm_(scratch|imagenet|vjepa2_clip|vjepa2|dinov2_joint|dinov2)_45ep(.*)", name)
        if not g or "only" in g.group(2) or "clip4" in g.group(2):
            continue
        arm = "synthetic" if "_synthetic" in g.group(2) else "predicted" if "_predicted" in g.group(2) else "clean"
        groups.setdefault((g.group(1), arm), []).append(m)
    rows, md = [], ["| encoder | trained on | clean (same samples) | video-model frame | × |", "|---|---|---:|---:|---:|"]
    for e in ENC:
        for arm in ARM:
            ms = groups.get((e, arm))
            if not ms:
                continue
            clean = err[ms, c0].mean(0); vid = err[ms, c5].mean(0)
            lo, hi = boot(vid, ep)
            rows.append((e, arm, clean.mean(), vid.mean(), lo, hi))
            md.append(f"| {LABEL[e]} | {ARM[arm]} | {clean.mean():.2f} | {vid.mean():.2f} [{lo:.2f}, {hi:.2f}] | {vid.mean() / clean.mean():.2f} |")
    now_only = [m for m, n in enumerate(models) if "now_only" in n]
    note = ""
    if now_only:
        no = err[now_only, c0].mean(0).mean()
        note = f"\nNow-only IDM on these samples: {no:.2f}. Above it, the video-model frame hurts more than it helps."
    (OUT / "video_model.md").write_text(
        f"# Scored on LTX-Video futures ({err.shape[2]} rollout samples, {len(np.unique(ep))} episodes)\n\n"
        + "\n".join(md) + "\n" + note + "\n")

    fig, ax = plt.subplots(figsize=(10, 3.8))
    encs = [e for e in ENC if any(r[0] == e for r in rows)]
    arms = [a for a in ARM if any(r[1] == a for r in rows)]
    w = 0.8 / len(arms)
    shade = {"clean": 1.0, "synthetic": 0.65, "predicted": 0.4}
    for j, a in enumerate(arms):
        for i, e in enumerate(encs):
            r = next((r for r in rows if r[0] == e and r[1] == a), None)
            if r is None:
                continue
            x = i + (j - (len(arms) - 1) / 2) * w
            ax.bar(x, r[3], w * 0.92, color=COLOR[e], alpha=shade[a])
            ax.errorbar(x, r[3], yerr=[[r[3] - r[4]], [r[5] - r[3]]], color="#17181b", lw=0.8)
            ax.plot([x - w * 0.46, x + w * 0.46], [r[2], r[2]], color="#17181b", lw=1.2)
    if now_only:
        ax.axhline(no, color="#17181b", ls=":", lw=1)
        ax.text(-0.5, no + 0.08, "current-frame-only IDM", va="bottom", ha="left", fontsize=8.5)
    ax.set_xticks(range(len(encs)), [LABEL[e].replace(", ", "\n") for e in encs], fontsize=9)
    ax.set_ylim(0, 9.6)
    ax.set_ylabel("action error (lower is better)")
    ax.set_title("Reading LTX-Video's guess of the future (bars) vs the real future (black ticks)", fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#555", alpha=shade[a]) for a in arms]
    ax.legend(handles, [f"trained on {ARM[a]}" for a in arms], frameon=False, fontsize=8.5, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(OUT / "video_model.png", dpi=200, bbox_inches="tight")
    print("wrote video_model.png and video_model.md")


if __name__ == "__main__":
    feature_shift()
    video_model()
