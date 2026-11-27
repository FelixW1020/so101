"""Chart and table for the encoder study, from each run's summary.json.

    uv run --no-project --with matplotlib python compare.py

Reads models/video_action/*/summary.json, writes results/video_action.png and results/video_action.md.
Lower error = better. The dashed line is the "don't move" baseline: a model has to be below it
to have learned anything about motion.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "models" / "video_action"
OUT = REPO / "results"
LABELS = {"scratch": "from scratch", "imagenet": "ImageNet-pretrained (images)", "vjepa2": "V-JEPA 2 (video, frozen)"}
COLORS = {"scratch": "#888888", "imagenet": "#2a6fdb", "vjepa2": "#d9480f"}


def main() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/summary.json"))]
    if not runs:
        raise SystemExit(f"No finished runs under {RUNS}")
    OUT.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    rows = ["| encoder | demos | val error | don't-move baseline | improvement |", "|---|---:|---:|---:|---:|"]
    baselines = []
    for enc in LABELS:
        rs = sorted((r for r in runs if r["encoder"] == enc), key=lambda r: r["train_episodes"])
        if not rs:
            continue
        xs = [r["train_episodes"] for r in rs]
        ys = [r["best"]["val_mae"] for r in rs]
        ax.plot(xs, ys, "o-", label=LABELS[enc], color=COLORS[enc])
        for r in rs:
            b = r["best"]["baseline_mae"]
            baselines.append(b)
            rows.append(f"| {LABELS[enc]} | {r['train_episodes']} | {r['best']['val_mae']:.2f} | {b:.2f} | "
                        f"{(1 - r['best']['val_mae'] / b):.0%} |")
    ax.axhline(sum(baselines) / len(baselines), ls="--", color="#aaa", label="don't-move baseline")
    ax.set_xscale("log")
    xs_all = sorted({r["train_episodes"] for r in runs})
    ax.set_xticks(xs_all, [str(x) for x in xs_all])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("training demos (episodes)")
    ax.set_ylabel("action error on held-out demos (lower is better)")
    ax.set_title("Inverse dynamics: does video pretraining need fewer demos?")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "video_action.png", dpi=200)
    (OUT / "video_action.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    print(f"\nSaved {OUT / 'video_action.png'}")


if __name__ == "__main__":
    main()
