"""Export test trials as side-by-side videos (front camera | wrist camera) into results/videos/.

    source ~/so101/config.sh && $PY ~/so101/tools/export_trials.py act_50ep 26-30
    source ~/so101/config.sh && $PY ~/so101/tools/export_trials.py act_50ep 16,20,22

Each clip is labelled with the trial number and its score from results/trials.csv (if scored).
Writes results/videos/<model>_trial<N>.mp4 (H.264, small enough for GitHub).
"""

from __future__ import annotations

import csv
import glob
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CAMS = ["observation.images.front", "observation.images.wrist"]
HEIGHT = 480


def parse(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def frames(root: Path, meta: pd.Series, cam: str):
    f = root / f"videos/{cam}/chunk-{int(meta[f'videos/{cam}/chunk_index']):03d}/file-{int(meta[f'videos/{cam}/file_index']):03d}.mp4"
    t0, t1 = meta[f"videos/{cam}/from_timestamp"], meta[f"videos/{cam}/to_timestamp"]
    with av.open(str(f)) as c:
        s = c.streams.video[0]
        c.seek(int(t0 / s.time_base), stream=s, backward=True)
        for fr in c.decode(s):
            if fr.time is None or fr.time < t0 - 1e-3:
                continue
            if fr.time >= t1:
                break
            yield fr.to_ndarray(format="bgr24")


def fit(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (round(img.shape[1] * HEIGHT / img.shape[0]), HEIGHT))


def main() -> None:
    model, eps = sys.argv[1], parse(sys.argv[2])
    root = REPO / "data/eval" / model
    meta = pd.concat(pd.read_parquet(p) for p in glob.glob(str(root / "meta/episodes/*/*.parquet")))
    meta = meta.set_index("episode_index")
    scores = {}
    trials = REPO / "results/trials.csv"
    if trials.exists():
        for r in csv.DictReader(trials.open()):
            if r["model"] == model:
                scores[int(r["trial"])] = ("PASS" if r["success"] == "1" else "FAIL: " + r["failure_reason"])
    out_dir = REPO / "results/videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    for e in eps:
        if e not in meta.index:
            print(f"trial {e}: not recorded, skipped")
            continue
        label = f"{model}  trial {e}  " + scores.get(e, "(not scored)")
        out = out_dir / f"{model}_trial{e}.mp4"
        n = 0
        with av.open(str(out), "w") as o:
            st = None
            for a, b in zip(frames(root, meta.loc[e], CAMS[0]), frames(root, meta.loc[e], CAMS[1])):
                img = np.hstack([fit(a), fit(b)])
                img = img[:, : img.shape[1] // 2 * 2]
                cv2.putText(img, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(img, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                if st is None:
                    st = o.add_stream("libx264", rate=30)
                    st.width, st.height, st.pix_fmt = img.shape[1], img.shape[0], "yuv420p"
                    st.options = {"crf": "28", "preset": "medium"}
                for p in st.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                    o.mux(p)
                n += 1
            if st is not None:
                for p in st.encode():
                    o.mux(p)
        print(f"trial {e}: {n} frames -> {out.relative_to(REPO)} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
