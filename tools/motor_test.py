"""Check one follower motor follows small commands: +/- 10 degree nudges at 30% torque.

    source ~/so101/config.sh && $PY ~/so101/tools/motor_test.py wrist_roll
    source ~/so101/config.sh && $PY ~/so101/tools/motor_test.py wrist_roll --to 2248 --torque 1000
        (slow move to a target, printing position, load and current every step)

A healthy motor ends each nudge within a few units of where it was told to go. One that moves the
wrong way, doesn't move, or flags an error has a hardware fault. Motors are released at the end.
"""

from __future__ import annotations

import os
import sys
import time

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
STATUS = {1: "voltage", 2: "position sensor", 4: "temperature", 8: "overcurrent", 32: "overload"}


def status(bus: SerialMotorsBus, j: str) -> str:
    s = int(bus.read("Status", j, normalize=False, num_retry=3))
    return ", ".join(n for b, n in STATUS.items() if s & b) or "none"


def slow_move(bus: SerialMotorsBus, j: str, target: int, torque: int) -> None:
    bus.disable_torque(num_retry=3)
    bus.write("Torque_Limit", j, torque, normalize=False, num_retry=3)
    start = int(bus.read("Present_Position", j, normalize=False, num_retry=3))
    print(f"{j}: {start} -> {target} slowly at torque limit {torque / 10:.0f}%; flags before: {status(bus, j)}")
    bus.write("Goal_Position", j, start, normalize=False, num_retry=3)
    bus.enable_torque(j, num_retry=3)
    steps = max(1, abs(target - start) // 20)
    for k in range(1, steps + 1):
        goal = round(start + (target - start) * k / steps)
        bus.write("Goal_Position", j, goal, normalize=False, num_retry=3)
        time.sleep(0.05)
        if k % 10 == 0 or k == steps:
            now = int(bus.read("Present_Position", j, normalize=False, num_retry=3))
            load = int(bus.read("Present_Load", j, normalize=False, num_retry=3))
            cur = int(bus.read("Present_Current", j, normalize=False, num_retry=3))
            ten = int(bus.read("Torque_Enable", j, normalize=False, num_retry=3))
            print(f"  goal {goal:5d}  at {now:5d}  load {load:5d}  current {cur:4d}  torque {'on' if ten else 'OFF'}"
                  f"  flags {status(bus, j)}")
            if not ten or abs(now - goal) > 300:
                print("  stopped: the motor dropped out or fell behind here.")
                return
    time.sleep(1.0)
    now = int(bus.read("Present_Position", j, normalize=False, num_retry=3))
    print(f"  final {now} (target {target}); flags {status(bus, j)}")


def main() -> None:
    j = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "wrist_roll"
    if "--to" in sys.argv:
        target = int(sys.argv[sys.argv.index("--to") + 1])
        torque = int(sys.argv[sys.argv.index("--torque") + 1]) if "--torque" in sys.argv else 1000
        bus = SerialMotorsBus(os.environ["FOLLOWER_PORT"],
                              {m: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, m in enumerate(JOINTS)})
        bus._connect(handshake=False)
        try:
            slow_move(bus, j, target, torque)
        finally:
            try:
                bus.disable_torque(num_retry=3)
                bus.write("Torque_Limit", j, 1000, normalize=False, num_retry=3)
            finally:
                bus.disconnect(disable_torque=False)
        return
    bus = SerialMotorsBus(os.environ["FOLLOWER_PORT"],
                          {m: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, m in enumerate(JOINTS)})
    bus._connect(handshake=False)
    try:
        bus.disable_torque(num_retry=3)
        bus.write("Torque_Limit", j, 300, normalize=False, num_retry=3)  # 30%: gentle if it misbehaves
        home = int(bus.read("Present_Position", j, normalize=False, num_retry=3))
        print(f"{j}: at {home}, error flags before: {status(bus, j)}")
        bus.write("Goal_Position", j, home, normalize=False, num_retry=3)
        bus.enable_torque(j, num_retry=3)
        ok = True
        for step in (+110, -110, 0):  # ~10 deg each way, then back
            goal = min(4095, max(0, home + step))
            bus.write("Goal_Position", j, goal, normalize=False, num_retry=3)
            time.sleep(1.2)
            now = int(bus.read("Present_Position", j, normalize=False, num_retry=3))
            err = now - goal
            good = abs(err) <= 40
            ok &= good
            print(f"  told {goal:5d}  went to {now:5d}  (off by {err:+d})  {'ok' if good else 'WRONG'}")
        print(f"error flags after: {status(bus, j)}")
        print("PASS: the motor follows commands." if ok else
              "FAIL: the motor does not go where it is told.")
    finally:
        try:
            bus.disable_torque(num_retry=3)
            bus.write("Torque_Limit", j, 1000, normalize=False, num_retry=3)
        finally:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
