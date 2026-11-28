"""Find a loose motor cable: read the follower continuously while you move it by hand.

    source ~/so101/config.sh && $PY ~/so101/tools/flex_test.py          # 30 s
    source ~/so101/config.sh && $PY ~/so101/tools/flex_test.py 60       # 60 s

Motors are OFF (torque released), so the arm moves freely. Slowly move every joint through its
full range, especially the shoulder and elbow, and wiggle the cables gently. Any read that fails
is printed live with which motor dropped, so you can see exactly which movement causes it.
A healthy arm shows 0 failures.
"""

from __future__ import annotations

import os
import sys
import time

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 30
    port = os.environ.get("FOLLOWER_PORT")
    if not port:
        sys.exit("Run `source ~/so101/config.sh` first.")
    bus = SerialMotorsBus(port, {j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100)
                                 for i, j in enumerate(JOINTS)})
    bus._connect(handshake=False)
    try:
        bus.disable_torque(num_retry=3)
    except Exception as e:  # noqa: BLE001
        print(f"Could not release every motor ({e}); some may already be off.")
    print(f"Motors released. Move the arm through its full range for {seconds:.0f} s...")

    reads = fails = 0
    dropped: dict[str, int] = {}
    t0 = last = time.time()
    while time.time() - t0 < seconds:
        reads += 1
        try:
            bus.sync_read("Present_Position", normalize=False, num_retry=0)
        except Exception as e:  # noqa: BLE001
            fails += 1
            msg = str(e)
            who = [j for i, j in enumerate(JOINTS) if f"motor {i + 1}:" in msg] or ["?"]
            for j in who:
                dropped[j] = dropped.get(j, 0) + 1
            print(f"  {time.time() - t0:5.1f}s  FAILED read: {', '.join(who)}")
            time.sleep(0.02)
        if time.time() - last >= 5:
            last = time.time()
            print(f"  {last - t0:5.0f}s  {reads} reads, {fails} failed")
    bus.disconnect(disable_torque=False)

    print(f"\n{reads} reads, {fails} failed ({100 * fails / max(1, reads):.2f}%)")
    if fails == 0:
        print("PASS: no dropouts while moving.")
    else:
        print("FAIL: dropouts on " + ", ".join(f"{j} x{n}" for j, n in dropped.items()))
        print("The first motor listed is usually just past the bad cable or socket.")


if __name__ == "__main__":
    main()
