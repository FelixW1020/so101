"""Make the scaling chart and results table from results/trials.csv.

Usage:  uv run --no-project --with matplotlib --with pandas python plot.py
Writes results/scaling.png and results/results.md.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a success rate; honest with small trial counts."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def main() -> None:
    df = pd.read_csv(RESULTS / "trials.csv")
    # The scaling chart: plain models only (act_10ep, act_25ep, act_50ep; variants like
    # act_50ep_aug are compared separately), and only trials with the block on its mark.
    df = df[df["model"] == "act_" + df["train_episodes"].astype(str) + "ep"]
    df = df[~df["failure_reason"].fillna("").str.contains("off the mark|not counted")]
    rows = []
    for n_eps, g in sorted(df.groupby("train_episodes")):
        k, n = int(g["success"].sum()), len(g)
        lo, hi = wilson(k, n)
        fails = g.loc[g["success"] == 0, "failure_reason"].value_counts()
        rows.append({"episodes": n_eps, "k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi,
                     "fails": ", ".join(f"{r} ({c})" for r, c in fails.items()) or "none"})
    t = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(t["episodes"], t["rate"] * 100,
                yerr=[(t["rate"] - t["lo"]) * 100, (t["hi"] - t["rate"]) * 100],
                fmt="o-", capsize=4, color="#2a6fdb")
    for _, r in t.iterrows():
        ax.annotate(f"{r.k}/{r.n}", (r.episodes, r.rate * 100), textcoords="offset points", xytext=(6, -12))
    ax.set_xscale("log")
    ax.set_xticks(t["episodes"], [str(e) for e in t["episodes"]])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("training demos (episodes)")
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("SO-101 block-to-bin: ACT success vs. demos")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "scaling.png", dpi=200)

    lines = ["| demos | success | 95% interval | failures |", "|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['episodes']} | {r['k']}/{r['n']} ({r['rate']:.0%}) | "
                     f"{r['lo']:.0%}-{r['hi']:.0%} | {r['fails']} |")
    (RESULTS / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {RESULTS / 'scaling.png'}")


if __name__ == "__main__":
    main()
