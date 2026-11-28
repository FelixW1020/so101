"""Move the follower smoothly to its rest pose, then release the motors.

Used after teleop / recording / testing (those keep the motors holding when you press Ctrl+C,
so the arm doesn't drop), and on its own:

    python -m so101_core.park              # move to rest, then torque off
    python -m so101_core.park --hold       # move to rest and keep holding
    python -m so101_core.park --save       # record the CURRENT pose as the rest pose
    python -m so101_core.park --pose start --hold   # go to the demos' typical start pose and hold
                                                    #   (configs/start_pose.json; used by eval.sh)
                                           #   (put the arm there by hand first, motors off)

The rest pose is stored in raw motor units in configs/rest_pose.json.
Pick a rest pose the arm can sit in with the motors off (folded, resting on itself),
so it doesn't sag when released.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
REST_FILE = Path(__file__).resolve().parents[1] / "configs" / "rest_pose.json"
CALIBRATION = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / (
    os.environ.get("FOLLOWER_ID", "my_follower") + ".json")
STOP_MARGIN = 60  # raw units (~5 deg): aim this far inside each end stop, never into it

SPEED = 400  # raw units per second (4096 = one full turn, so ~35 deg/s): slow and gentle
MIN_TIME = 1.5  # seconds, even for small moves
RATE = 50  # goal updates per second
ARRIVE_TOLERANCE = 120  # raw units (~10 deg): further off than this after a move means a joint stalled


def connect(port: str) -> SerialMotorsBus:
    motors = {j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, j in enumerate(JOINTS)}
    bus = SerialMotorsBus(port, motors)
    bus._connect(handshake=False)
    missing = [j for j in JOINTS if bus.ping(j, num_retry=2) is None]
    if missing:
        bus.disconnect(disable_torque=False)
        sys.exit(f"Follower motors not answering: {', '.join(missing)}. Unplug the 12 V supply if the arm is stuck.")
    return bus


def read_pose(bus: SerialMotorsBus) -> dict[str, int]:
    return {j: int(v) for j, v in bus.sync_read("Present_Position", normalize=False, num_retry=3).items()}


def save(bus: SerialMotorsBus) -> None:
    pose = read_pose(bus)
    REST_FILE.parent.mkdir(exist_ok=True)
    REST_FILE.write_text(json.dumps(pose, indent=2) + "\n")
    print(f"Saved rest pose to {REST_FILE}:")
    for j, v in pose.items():
        print(f"  {j:14s} {v}")


def park(bus: SerialMotorsBus, hold: bool, pose_file: Path = REST_FILE) -> None:
    if not pose_file.exists():
        print(f"No pose saved yet ({pose_file}). Releasing in place.")
        bus.disable_torque(num_retry=3)
        return
    target = {j: int(v) for j, v in json.loads(pose_file.read_text()).items()}
    start = read_pose(bus)

    # Never drive a joint into its end stop: a motor pushing against a hard stop strains and
    # can trip its overload protection. Aim a little inside; after release it settles the rest.
    if CALIBRATION.exists():
        cal = json.loads(CALIBRATION.read_text())
        for j in JOINTS:
            lo, hi = cal[j]["range_min"], cal[j]["range_max"]
            if hi - lo < 4000:  # joints with end stops (wrist_roll turns fully, leave it)
                target[j] = min(hi - STOP_MARGIN, max(lo + STOP_MARGIN, target[j]))

    # Goals must stay within one turn (0..4095): the motors can't cross the 0/4095 point, so a
    # "short way round" goal would land outside that range and end up somewhere wrong.
    for j in JOINTS:
        target[j] = min(4095, max(0, target[j]))

    # Hold exactly where we are before switching torque on, so nothing jumps.
    bus.sync_write("Goal_Position", start, normalize=False, num_retry=3)
    bus.enable_torque(num_retry=3)

    biggest = max(abs(target[j] - start[j]) for j in JOINTS)
    duration = max(MIN_TIME, biggest / SPEED)
    print(f"Moving to the {pose_file.stem} over {duration:.1f}s")
    steps = int(duration * RATE)
    t0 = time.perf_counter()
    for k in range(1, steps + 1):
        s = k / steps
        s = s * s * (3 - 2 * s)  # ease in and out: no jerk at start or end
        goal = {j: round(start[j] + (target[j] - start[j]) * s) for j in JOINTS}
        try:
            bus.sync_write("Goal_Position", goal, normalize=False)
        except Exception:  # noqa: BLE001  one dropped packet is fine; the next one catches up
            pass
        time.sleep(max(0.0, t0 + k / RATE - time.perf_counter()))
    time.sleep(0.5)  # let it settle

    # Check it actually got there. A joint that stalled (overload protection, a cable caught on
    # the wrist) would otherwise start a test from the wrong pose without anyone noticing.
    for _ in range(4):
        try:
            now = read_pose(bus)
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
            continue
        off = {j: now[j] - target[j] for j in JOINTS if abs(now[j] - target[j]) > ARRIVE_TOLERANCE}
        if not off:
            break
        time.sleep(0.5)
    else:
        bus.disable_torque(num_retry=3)
        print("ERROR: the arm did not reach the " + pose_file.stem + " pose:")
        for j, d in off.items():
            print(f"  {j:14s} off by {d:+d} raw ({d * 360 / 4096:+.0f} deg)")
        print("Motors released. Check nothing is blocking that joint (cables round the wrist), "
              "unplug the 12 V supply for a minute, run the health check, then try again.")
        sys.exit(1)

    if hold:
        print("At rest, holding.")
    else:
        bus.disable_torque(num_retry=3)
        print("At rest, motors released.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save", action="store_true", help="save the current pose as the rest pose")
    p.add_argument("--hold", action="store_true", help="keep the motors on after reaching rest")
    p.add_argument("--pose", default="rest", help="which configs/<pose>_pose.json to go to (rest, start)")
    p.add_argument("--port", default=os.environ.get("FOLLOWER_PORT"))
    args = p.parse_args()
    if not args.port:
        sys.exit("FOLLOWER_PORT is not set. Run `source config.sh` first.")
    if not os.path.exists(args.port):
        sys.exit(f"Follower port {args.port} not found.")

    bus = connect(args.port)
    try:
        if args.save:
            save(bus)
        else:
            park(bus, hold=args.hold, pose_file=REST_FILE.parent / f"{args.pose}_pose.json")
    except KeyboardInterrupt:
        print("\nParking interrupted: the arm is HOLDING where it is. Run park again, "
              "or unplug the 12 V supply to release it.")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
