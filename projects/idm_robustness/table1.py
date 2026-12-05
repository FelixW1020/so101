"""Table 1 (rebuilt): clean test error of every training run, seeds averaged.

    python3 table1.py          # reads models/video_action/idm_*/summary.json, writes results/idm_robustness/table1.md

Checkpoints are picked on demos 45-49 and scored on demos 50-54 (train.py's "test" block).
"""
import glob
import json
import re
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
rows: dict[str, list] = {}
for f in sorted(glob.glob(str(REPO / "models/video_action/idm_*_*ep*_s*/summary.json"))):
    d = json.loads(Path(f).read_text())
    if "test" not in d:
        continue
    rows.setdefault(re.sub(r"_s\d$", "", d["run"]), []).append((d["best"]["val_mae"], d["test"]["val_mae"], d["test"]["baseline_mae"]))

def order(k):
    return (int(re.search(r"_(\d+)ep", k).group(1)), "now_only" in k or "state_only" in k, k)

out = ["| run | demos | seeds | val MAE (45-49) | test MAE (50-54) | seed spread |", "|---|---|---|---|---|---|"]
for k in sorted(rows, key=order):
    v = rows[k]
    t = [x[1] for x in v]
    sd = f"{st.stdev(t):.2f}" if len(t) > 1 else "-"
    n = re.search(r"_(\d+)ep", k).group(1)
    out.append(f"| `{k.removeprefix('idm_')}` | {n} | {len(v)} | "
               f"{st.mean(x[0] for x in v):.2f} | **{st.mean(t):.2f}** | {sd} |")
base = next(iter(rows.values()))[0][2]
out.append(f"\nDon't-move baseline on 50-54: {base:.2f}. Lower is better. MAE in LeRobot joint units.")
dest = REPO / "results/idm_robustness/table1.md"
dest.write_text("# Table 1: clean error (shift fix, honest split)\n\n" + "\n".join(out) + "\n")
print(dest.read_text())
