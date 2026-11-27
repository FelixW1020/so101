"""Live view of the arm cameras side by side, with a sharpness score for focusing.

    source ~/so101/config.sh            # so the viewer applies the same rotation as recording
    ~/lerobot/.venv/bin/python ~/so101/tools/cameras.py          # indices 0 and 1
    ~/lerobot/.venv/bin/python ~/so101/tools/cameras.py 0 1 2    # any indices
    ~/lerobot/.venv/bin/python ~/so101/tools/cameras.py --list   # one still per index, saved to disk

Keys in the window:  q = quit   s = save a snapshot of every view

Sharpness = how much fine detail the image has. Turn a lens slowly and watch the number:
it peaks when the image is in focus. Compare only within one camera; scenes differ.
macOS can renumber cameras when one is plugged in or out, so check before each session.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SNAP_DIR = Path(__file__).resolve().parents[1] / "results" / "camera_snapshots"

# Rotation per camera index, matching config.sh (FRONT_CAM / FRONT_ROTATION), so the viewer shows
# exactly what gets recorded. LeRobot convention: 90 = clockwise, -90 = counter-clockwise.
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, -90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}


def rotation_for(i: int) -> int | None:
    for cam in ("FRONT", "WRIST"):
        if os.environ.get(f"{cam}_CAM") == str(i):
            return ROTATIONS.get(int(os.environ.get(f"{cam}_ROTATION", "0")))
    return None


def rotate(frame: np.ndarray, i: int) -> np.ndarray:
    r = rotation_for(i)
    return frame if r is None else cv2.rotate(frame, r)


def fit_height(frame: np.ndarray, h: int = 480) -> np.ndarray:
    return cv2.resize(frame, (round(frame.shape[1] * h / frame.shape[0]), h))


def sharpness(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def open_cam(i: int) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(i)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(20):  # warm-up: the first frames are often black
        cap.read()
    return cap


def list_cameras() -> None:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        cap = open_cam(i)
        if cap is None:
            continue
        ok, frame = cap.read()
        cap.release()
        if ok:
            frame = rotate(frame, i)
            path = SNAP_DIR / f"index{i}.jpg"
            cv2.imwrite(str(path), frame)
            print(f"index {i}: {frame.shape[1]}x{frame.shape[0]}  sharpness {sharpness(frame):6.0f}  -> {path}")


def main() -> None:
    if "--list" in sys.argv:
        list_cameras()
        return
    indices = [int(a) for a in sys.argv[1:]] or [0, 1]
    caps = {i: open_cam(i) for i in indices}
    for i, c in caps.items():
        if c is None:
            print(f"camera {i} did not open")
    caps = {i: c for i, c in caps.items() if c is not None}
    if not caps:
        sys.exit("No cameras opened. Check camera permission for this terminal app.")

    print("q = quit, s = save snapshots")
    t_last, frames = time.time(), 0
    fps = 0.0
    while True:
        views = []
        for i, c in caps.items():
            ok, f = c.read()
            if not ok:
                f = np.zeros((480, 640, 3), np.uint8)
            f = fit_height(rotate(f, i))
            label = f"index {i}  sharp {sharpness(f):4.0f}  {fps:4.1f} fps"
            cv2.rectangle(f, (0, 0), (f.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(f, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            views.append(f)
        cv2.imshow("cameras (q = quit, s = snapshot)", np.hstack(views))

        frames += 1
        if time.time() - t_last >= 1:
            fps, frames, t_last = frames / (time.time() - t_last), 0, time.time()

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            SNAP_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%H%M%S")
            for i, v in zip(caps, views):
                cv2.imwrite(str(SNAP_DIR / f"index{i}_{stamp}.jpg"), v)
            print(f"saved snapshots to {SNAP_DIR}")

    for c in caps.values():
        c.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
