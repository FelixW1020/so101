"""Show the follower's wrist_roll position live while you turn it by hand (motors off).

    source ~/so101/config.sh && $PY ~/so101/tools/watch_wrist.py

Target for testing is about 2250 (configs/start_pose.json). Ctrl+C to stop.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TARGET = json.loads((Path(__file__).resolve().parents[1] / "configs/start_pose.json").read_text())["wrist_roll"]

bus = SerialMotorsBus(os.environ["FOLLOWER_PORT"],
                      {j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, j in enumerate(JOINTS)})
bus._connect(handshake=False)
bus.disable_torque(num_retry=3)
print(f"Motors off. Turn the gripper slowly; aim for wrist_roll {TARGET} (+/- 150).")
lo = hi = None
try:
    while True:
        try:
            v = int(bus.sync_read("Present_Position", normalize=False, num_retry=2)["wrist_roll"])
            lo = v if lo is None else min(lo, v)
            hi = v if hi is None else max(hi, v)
            off = v - TARGET
            tag = "  <-- GOOD, hold it here" if abs(off) <= 150 else f"  ({off * 360 / 4096:+.0f} deg from target)"
            print(f"\rwrist_roll {v:5d}   lowest {lo:5d}  highest {hi:5d}{tag:36s}", end="", flush=True)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.1)
except KeyboardInterrupt:
    print()
finally:
    bus.disconnect(disable_torque=False)
