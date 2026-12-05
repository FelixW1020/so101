"""Charts and tables from eval_robust.py's output.

    uv run --no-project --with matplotlib --with numpy python plot_robust.py            # both test sets
    uv run --no-project --with matplotlib --with numpy python plot_robust.py rollouts

Chart 1 (results/idm_robustness/robust_<test>.png): action error against severity, one panel per
damage family, one line per encoder (seeds averaged sample by sample), shaded 95% intervals from
resampling whole episodes. Dashed lines: the "don't move" baseline and, once phase 0 has trained it,
the now-only IDM (shown the current frame twice). Where a line crosses the now-only line, the damaged
future frame has stopped helping: that severity is the break point.

Also writes robust_<test>.md: per encoder, clean error, relative degradation D = MAE(s)/MAE(0) at
the top level of every family, break points, and paired differences between encoders with intervals
(do not rank encoders whose paired interval includes 0).
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results" / "idm_robustness"
LABELS = {"scratch": "ResNet-18, scratch", "imagenet": "ResNet-18, ImageNet",
          "vjepa2": "V-JEPA 2, each frame alone", "vjepa2_clip": "V-JEPA 2, one clip",
          "dinov2": "DINOv2, each frame alone",
          "dinov2_joint": "DINOv2, both frames together"}
COLORS = {"scratch": "#6b6b6b", "imagenet": "#2a6fdb", "vjepa2": "#d9480f", "vjepa2_clip": "#a61e4d",
          "dinov2": "#2b8a3e",
          "dinov2_joint": "#8bc34a"}
TITLES = {"blur": "Blur", "lowres": "Low resolution", "jpeg": "JPEG compression", "noise": "Noise",
          "arm_smear": "Arm smeared", "color": "Colour drift", "block_moved": "Block moved",
          "block_missing": "Block missing", "wrong_moment": "Wrong moment (control)",
          "predicted": "Predicted frame", "video_model": "Video-model frame (LTX-Video)"}
BLOCK = ("block_moved", "block_missing")


def parse(name: str) -> dict:
    """idm_<encoder>_<N>ep[_now_only|_state_only][_synthetic|_predicted][_clip4][_s<seed>]"""
    m = re.match(r"idm_(scratch|imagenet|vjepa2_clip|vjepa2|dinov2_joint|dinov2)_(\d+)ep(.*)", name)
    enc, n, rest = m.group(1), int(m.group(2)), m.group(3)
    blind = "now_only" if "_now_only" in rest else "state_only" if "_state_only" in rest else "none"
    arm = "synthetic" if "_synthetic" in rest else "predicted" if "_predicted" in rest else "clean"
    seed = int(re.search(r"_s(\d+)", rest).group(1)) if re.search(r"_s(\d+)", rest) else 0
    new = "_s" in rest  # runs from the robustness study pick checkpoints on 45-49, not on the test demos
    return {"encoder": enc, "n": n, "blind": blind, "arm": arm, "seed": seed, "new": new,
            "clip4": "_clip4" in rest}


def boot(per_sample: np.ndarray, eps: np.ndarray, n: int = 2000, seed: int = 0) -> np.ndarray:
    """Bootstrap means over whole episodes -> (n,) array; per_sample may be (k, N) for several at once."""
    rng = np.random.default_rng(seed)
    u = np.unique(eps)
    x = np.atleast_2d(per_sample)
    sums = np.stack([x[:, eps == e].sum(1) for e in u], 1)  # (k, E)
    cnt = np.array([(eps == e).sum() for e in u])
    pick = rng.integers(0, len(u), (n, len(u)))
    return sums[:, pick].sum(2) / cnt[pick].sum(1)  # (k, n)


def main() -> None:
    # names after "eval_": demos, rollouts, demos_study, ... (default: every eval_*.npz there is)
    tests = sys.argv[1:] or sorted(p.stem[5:] for p in OUT.glob("eval_*.npz"))
    for test in tests:
        z = np.load(OUT / f"eval_{test}.npz")
        err, conds, eps = z["err"], list(z["conds"]), z["episode"]
        affected, dont_move = z["affected"], z["dont_move"]
        runs = [parse(str(n)) | {"i": i, "name": str(n)} for i, n in enumerate(z["models"])]
        # One line per (encoder, demos, training arm, blind); seeds averaged sample by sample.
        groups = defaultdict(list)
        for r in runs:
            groups[(r["encoder"], r["n"], r["arm"], r["blind"], r["clip4"])].append(r["i"])
        n_max = max(r["n"] for r in runs if r["blind"] == "none")
        lines = {k: err[v].mean(0) for k, v in groups.items()
                 if k[1] == n_max and k[3] == "none" and k[2] == "clean" and not k[4]}
        now_only = [err[v].mean(0) for k, v in groups.items() if k[1] == n_max and k[3] == "now_only"]
        families = list(dict.fromkeys(c.split(":")[0] for c in conds if c != "clean:0"))
        col = {c: i for i, c in enumerate(conds)}

        def series(e, fam):
            """Mean and 95% interval at levels 0..5; block families use only the samples they change."""
            ys, lo, hi = [], [], []
            for lv in range(6):
                c = col["clean:0"] if lv == 0 else col[f"{fam}:{lv}"]
                sel = affected[col[f"{fam}:1"]] if fam in BLOCK else np.ones(err.shape[2], bool)
                b = boot(e[c][sel], eps[sel])[0]
                ys.append(e[c][sel].mean())
                lo.append(np.percentile(b, 2.5))
                hi.append(np.percentile(b, 97.5))
            return np.array(ys), np.array(lo), np.array(hi), sel

        ncol = 4 if len(families) > 6 else 3
        nrow = -(-len(families) // ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.3 * nrow), squeeze=False)
        md = [f"# Robustness to a damaged future frame: {test}", "",
              f"Test set: {test}, {err.shape[2]} samples from {len(np.unique(eps))} episodes. "
              f"Models trained on {n_max} demos. Error = mean |predicted - true action| over 15 steps and "
              "6 joints (LeRobot joint units). Brackets: 95% interval, resampling whole episodes.", ""]
        if test == "demos" and not any(r["new"] for r in runs):
            md += ["**Caution:** these checkpoints were picked on demos 50-54, the same demos scored here, "
                   "so their clean error is optimistic. The rollouts test set is clean of that.", ""]
        rows_d = ["| encoder | clean | " + " | ".join(TITLES[f] for f in families) + " |",
                  "|---|---:|" + "---:|" * len(families)]
        for ax, fam in zip(axes.flat, families):
            for (enc, *_), e in sorted(lines.items(), key=lambda kv: list(LABELS).index(kv[0][0])):
                y, lo, hi, sel = series(e, fam)
                ax.plot(range(6), y, "o-", ms=3, color=COLORS[enc], label=LABELS[enc])
                ax.fill_between(range(6), lo, hi, color=COLORS[enc], alpha=0.15, lw=0)
            sel = affected[col[f"{fam}:1"]] if fam in BLOCK else np.ones(err.shape[2], bool)
            ax.axhline(dont_move[sel].mean(), ls="--", color="#999", lw=1, label="don't move")
            for e in now_only:
                ax.axhline(e[col["clean:0"]][sel].mean(), ls=":", color="#111", lw=1.2, label="current-frame-only IDM")
            title = TITLES[fam] + (f"  ({sel.mean():.0%} of samples)" if fam in BLOCK else "")
            ax.set_title(title, fontsize=10)
            ax.set_xticks(range(6))
            ax.grid(alpha=0.3)
            ax.set_xlabel("severity level", fontsize=8)
        for ax in axes.flat[len(families):]:
            ax.axis("off")
        axes[0, 0].set_ylabel("action error (lower is better)")
        h, l = axes[0, 0].get_legend_handles_labels()
        uniq = dict(zip(l, h))
        fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=len(uniq), fontsize=9, frameon=False)
        fig.suptitle(f"IDM action error as the future frame gets worse ({test.split('_')[0]} test set, {n_max} training demos)", fontsize=12)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fig.savefig(OUT / f"robust_{test}.png", dpi=160)
        plt.close(fig)

        # Table: clean error and relative degradation at the top level
        for (enc, *_), e in sorted(lines.items(), key=lambda kv: list(LABELS).index(kv[0][0])):
            clean = e[col["clean:0"]]
            b = np.percentile(boot(clean, eps)[0], [2.5, 97.5])
            cells = [f"{clean.mean():.2f} [{b[0]:.2f}, {b[1]:.2f}]"]
            for fam in families:
                sel = affected[col[f"{fam}:1"]] if fam in BLOCK else np.ones(len(clean), bool)
                cells.append(f"x{e[col[f'{fam}:5']][sel].mean() / clean[sel].mean():.2f}")
            rows_d.append(f"| {LABELS[enc]} | " + " | ".join(cells) + " |")
        md += ["## Clean error, and how many times larger it gets at the worst level (D at level 5)", ""] + rows_d

        # Break points against the now-only IDM
        if now_only:
            ref = now_only[0][col["clean:0"]]
            md += ["", "## Break point: first level where the IDM is no better than the now-only IDM", "",
                   f"Now-only IDM error: {ref.mean():.2f}.", "",
                   "| encoder | " + " | ".join(TITLES[f] for f in families) + " |",
                   "|---|" + "---:|" * len(families)]
            for (enc, *_), e in sorted(lines.items(), key=lambda kv: list(LABELS).index(kv[0][0])):
                cells = []
                for fam in families:
                    sel = affected[col[f"{fam}:1"]] if fam in BLOCK else np.ones(len(ref), bool)
                    lv = next((lv for lv in range(6) if (e[col["clean:0"] if lv == 0 else col[f"{fam}:{lv}"]][sel].mean()
                                                         >= ref[sel].mean())), None)
                    cells.append("never" if lv is None else str(lv))
                rows_md = f"| {LABELS[enc]} | " + " | ".join(cells) + " |"
                md.append(rows_md)

        # Paired differences between encoders, averaged over all damaged conditions
        encs = sorted(lines, key=lambda k: list(LABELS).index(k[0]))
        if len(encs) > 1:
            md += ["", "## Paired differences (row minus column), error averaged over every family and level 1-5",
                   "", "Same test frames for every model, so differences are per sample. "
                   "An interval that includes 0 means the two can't be told apart on this test set.", "",
                   "| | " + " | ".join(LABELS[k[0]] for k in encs) + " |", "|---|" + "---|" * len(encs)]
            dmg = [i for i, c in enumerate(conds) if c != "clean:0" and c.split(":")[0] not in BLOCK
                   and not c.startswith("wrong_moment")]
            for a in encs:
                cells = []
                for b_ in encs:
                    if a == b_:
                        cells.append("")
                        continue
                    d = (lines[a][dmg] - lines[b_][dmg]).mean(0)
                    bb = np.percentile(boot(d, eps)[0], [2.5, 97.5])
                    cells.append(f"{d.mean():+.2f} [{bb[0]:+.2f}, {bb[1]:+.2f}]")
                md.append(f"| {LABELS[a[0]]} | " + " | ".join(cells) + " |")
            md += ["", "(Families averaged: every one except the block families, which touch only some samples, "
                   "and wrong moment, where the right answer changes.)"]
        # Chart 2: training arms A (clean), B (synthetic), C (predicted) on every test family
        arms = sorted({k[2] for k in groups if k[1] == n_max and k[3] == "none"},
                      key=["clean", "synthetic", "predicted"].index)
        if len(arms) > 1:
            fams = ["clean"] + [f for f in families if f != "wrong_moment"]
            arm_col = {"clean": "#868e96", "synthetic": "#1c7ed6", "predicted": "#e8590c"}
            arm_lab = {"clean": "clean frames", "synthetic": "+ synthetic damage", "predicted": "+ predicted frames"}
            fig, ax = plt.subplots(figsize=(1.0 * len(fams) + 2, 4))
            md += ["", "## Training arms: error averaged over levels 1-5 (clean column: level 0), all encoders averaged",
                   "", "| arm | " + " | ".join(TITLES.get(f, "Clean") for f in fams) + " |", "|---|" + "---:|" * len(fams)]
            w = 0.8 / len(arms)
            for j, arm in enumerate(arms):
                # only encoders trained all three ways, so the arms average over the same models
                idx = [i for k, v in groups.items() if k[1] == n_max and k[3] == "none" and k[2] == arm and not k[4]
                       and k[0] != "dinov2_joint" for i in v]
                encs_here = {runs[i]["encoder"] for i in idx}
                e = err[idx].mean(0)
                ys, lo, hi = [], [], []
                for f in fams:
                    cs = [col["clean:0"]] if f == "clean" else [col[f"{f}:{lv}"] for lv in range(1, 6)]
                    sel = affected[col[f"{f}:1"]] if f in BLOCK else np.ones(e.shape[1], bool)
                    x = e[cs].mean(0)[sel]
                    b = boot(x, eps[sel])[0]
                    ys.append(x.mean()); lo.append(np.percentile(b, 2.5)); hi.append(np.percentile(b, 97.5))
                xs = np.arange(len(fams)) + (j - (len(arms) - 1) / 2) * w
                ax.bar(xs, ys, w, color=arm_col[arm], label=f"trained on {arm_lab[arm]}")
                ax.errorbar(xs, ys, [np.array(ys) - lo, np.array(hi) - ys], fmt="none", ecolor="#222", lw=0.8)
                md.append(f"| {arm_lab[arm]} | " + " | ".join(f"{y:.2f}" for y in ys) + " |")
            ax.set_xticks(range(len(fams)), [TITLES.get(f, "Clean") for f in fams], rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("action error (lower is better)")
            ax.set_title(f"Training on damaged frames ({test.split('_')[0]}, averaged over the five encoders trained all three ways)")
            ax.legend(fontsize=8, frameon=False)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(OUT / f"arms_{test}.png", dpi=160)
            plt.close(fig)

        (OUT / f"robust_{test}.md").write_text("\n".join(md) + "\n")
        print(f"wrote {OUT / f'robust_{test}.png'} and .md")


if __name__ == "__main__":
    main()
