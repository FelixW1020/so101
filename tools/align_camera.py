"""Put the front camera back exactly where it was while recording the demos.

    source ~/so101/config.sh && $PY ~/so101/tools/align_camera.py

Shows the live front camera blended with a frame from the training demos. Nudge the camera
until the arm base, the bin and the box edges line up (no "double" image). The number at the
top is how far off it is; aim for under ~8 px.   Keys: q = quit, t = toggle blend / live only
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

REF = Path(os.environ.get("CAM_REF") or Path(__file__).resolve().parents[1] / "results" / "camera_reference_front.jpg")
ROT = {90: cv2.ROTATE_90_CLOCKWISE, -90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}


def main() -> None:
    ref = cv2.imread(str(REF))
    cam = cv2.VideoCapture(int(os.environ.get("FRONT_CAM", "0")))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    rot = ROT.get(int(os.environ.get("FRONT_ROTATION", "0")))
    gref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blend = True
    while True:
        ok, frame = cam.read()
        if not ok:
            continue
        if rot is not None:
            frame = cv2.rotate(frame, rot)
        frame = cv2.resize(frame, (ref.shape[1], ref.shape[0]))
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(gref, g)  # how far the scene has shifted
        view = cv2.addWeighted(frame, 0.5, ref, 0.5, 0) if blend else frame.copy()
        off = (dx * dx + dy * dy) ** 0.5
        color = (0, 200, 0) if off < 8 else (0, 0, 255)
        cv2.putText(view, f"off by {off:4.0f} px  (move image {'left' if dx > 0 else 'right'} {abs(dx):.0f}, "
                    f"{'up' if dy > 0 else 'down'} {abs(dy):.0f})", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.imshow("align front camera (q quits)", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("t"):
            blend = not blend
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
