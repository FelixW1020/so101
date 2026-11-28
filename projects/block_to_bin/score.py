"""Score eval trials by hand and append them to results/trials.csv.

Usage:  python score.py N_EPISODES       (eval.sh runs this for you)

For each trial type:  s = success (block ends in the bin)
                      f = failure, then pick the reason
                      x = don't count it (you bumped the table, camera moved, ...)
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

REASONS = {
    "1": "missed grasp",
    "2": "dropped in transit",
    "3": "missed the bin",
    "4": "froze / stalled",
    "5": "unsafe / stopped by me",
    "6": "other",
}

RESULTS = Path(__file__).resolve().parents[2] / "results" / "trials.csv"


def main() -> None:
    n_eps = int(sys.argv[1])
    model = sys.argv[2] if len(sys.argv) > 2 else f"act_{n_eps}ep"
    RESULTS.parent.mkdir(exist_ok=True)
    new_file = not RESULTS.exists()
    done = 0
    if not new_file:
        with RESULTS.open() as f:
            done = sum(1 for r in csv.DictReader(f) if r["model"] == model)

    print(f"Scoring {model}. Already scored: {done}. Enter q to stop.")
    print("Reasons: " + "  ".join(f"{k}={v}" for k, v in REASONS.items()))
    with RESULTS.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["time", "model", "train_episodes", "trial", "success", "failure_reason"])
        trial = done
        while True:
            ans = input(f"trial {trial} [s/f/x/q]: ").strip().lower()
            if ans == "q":
                break
            if ans == "x":
                continue
            if ans not in ("s", "f"):
                continue
            reason = ""
            if ans == "f":
                reason = REASONS.get(input("  reason 1-6: ").strip(), "other")
            w.writerow([datetime.now().isoformat(timespec="seconds"), model, n_eps, trial, int(ans == "s"), reason])
            f.flush()
            trial += 1
    print(f"Saved to {RESULTS}")


if __name__ == "__main__":
    main()
