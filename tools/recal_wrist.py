"""Re-zero ONLY the follower's wrist_roll so its current physical angle reads as the start pose.

Use when the gripper has shifted relative to the wrist motor (the demo orientation no longer
reads ~2248). Hold the gripper in the demo orientation (wrist camera looking at the ceiling,
jaws at the bottom of the picture, white box along the bottom), motors off, then:

    source ~/so101/config.sh && $PY ~/so101/tools/recal_wrist.py          # dry run: shows the change
    source ~/so101/config.sh && $PY ~/so101/tools/recal_wrist.py --apply  # writes motor + calibration file

Only wrist_roll's Homing_Offset changes (in the motor and in the calibration file, which must
agree or LeRobot asks to recalibrate everything). Other joints are untouched, so trained models
still see the same numbers. A backup of the calibration file is saved next to it.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
REPO = Path(__file__).resolve().parents[1]
TARGET = json.loads((REPO / "configs/start_pose.json").read_text())["wrist_roll"]
CAL = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / (
    os.environ.get("FOLLOWER_ID", "my_follower") + ".json")


def main() -> None:
    apply = "--apply" in sys.argv
    bus = SerialMotorsBus(os.environ["FOLLOWER_PORT"],
                          {j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, j in enumerate(JOINTS)})
    bus._connect(handshake=False)
    try:
        bus.disable_torque("wrist_roll", num_retry=3)
        now = int(bus.read("Present_Position", "wrist_roll", normalize=False, num_retry=3))
        old = int(bus.read("Homing_Offset", "wrist_roll", normalize=False, num_retry=3))
        cal = json.loads(CAL.read_text())
        if cal["wrist_roll"]["homing_offset"] != old:
            sys.exit(f"Calibration file offset {cal['wrist_roll']['homing_offset']} != motor {old}; stopping.")
        # Present = actual - offset (mod 4096). Want the current actual angle to read TARGET.
        new = (now + old - TARGET) % 4096
        if new > 2047:
            new -= 4096
        print(f"wrist_roll reads {now}; start pose is {TARGET}.")
        print(f"Homing_Offset {old} -> {new}  (shift {(now - TARGET) * 360 / 4096:+.0f} deg)")
        if not apply:
            print("Dry run. Add --apply to write it.")
            return
        backup = CAL.with_suffix(f".json.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(CAL, backup)
        bus.write("Homing_Offset", "wrist_roll", new, normalize=False, num_retry=3)
        time.sleep(0.2)
        after = int(bus.read("Present_Position", "wrist_roll", normalize=False, num_retry=3))
        cal["wrist_roll"]["homing_offset"] = new
        CAL.write_text(json.dumps(cal, indent=4) + "\n")
        print(f"Written. wrist_roll now reads {after} (want ~{TARGET}). Backup: {backup}")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
