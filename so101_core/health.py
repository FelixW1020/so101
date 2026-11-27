"""Read-only health check for the SO-101 arms. Never moves a motor.

For each arm: ping motors 1-6, read voltage, temperature and error status, then run a
read-reliability test (many back-to-back reads; dropouts point to a loose cable or bad power).

Usage:
    python -m so101_core.health                 # both arms, ports from config.sh env vars
    python -m so101_core.health --arm follower
    python -m so101_core.health --reads 300
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# Expected supply voltage per arm, in volts, with an allowed band.
ARMS = {
    "follower": {"env": "FOLLOWER_PORT", "volts": (10.5, 13.5), "supply": "12 V"},
    "leader": {"env": "LEADER_PORT", "volts": (4.3, 5.6), "supply": "5 V"},
}

STATUS_BITS = {1: "voltage", 2: "magnetic encoder", 4: "temperature", 8: "current", 32: "overload"}


def decode_status(status: int) -> str:
    if status == 0:
        return "ok"
    return ", ".join(name for bit, name in STATUS_BITS.items() if status & bit) or f"code {status}"


def check_arm(name: str, port: str, n_reads: int) -> bool:
    spec = ARMS[name]
    print(f"\n=== {name} ({spec['supply']}) on {port}")
    if not os.path.exists(port):
        print("  port not found: USB unplugged, or the port name changed (run lerobot-find-port)")
        return False

    motors = {j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, j in enumerate(JOINTS)}
    bus = SerialMotorsBus(port, motors)
    try:
        bus._connect(handshake=False)
    except Exception as e:  # noqa: BLE001
        print(f"  could not open the port: {e}")
        return False

    healthy = True
    try:
        missing = [j for j in JOINTS if bus.ping(j, num_retry=2) is None]
        if missing:
            print(f"  NOT ANSWERING: {', '.join(missing)}")
            if len(missing) == len(JOINTS):
                print(f"  no motor answers: check the {spec['supply']} supply and the board -> motor 1 cable")
            else:
                first = JOINTS.index(missing[0])
                print(f"  chain likely broken just before {missing[0]} (cable between motor {first} and {first + 1})")
            return False

        lo, hi = spec["volts"]
        for j in JOINTS:
            volts = bus.read("Present_Voltage", j, normalize=False) / 10
            temp = bus.read("Present_Temperature", j, normalize=False)
            status = bus.read("Status", j, normalize=False)
            pos = bus.read("Present_Position", j, normalize=False)
            flags = []
            if not lo <= volts <= hi:
                flags.append(f"VOLTAGE {volts:.1f} V outside {lo}-{hi} V, wrong supply?")
                healthy = False
            if temp >= 55:
                flags.append(f"HOT {temp} C")
                healthy = False
            if status:
                flags.append(f"STATUS {decode_status(status)}")
                healthy = False
            print(f"  {j:14s} pos {pos:5d}  {volts:4.1f} V  {temp:3d} C  {'; '.join(flags) or 'ok'}")

        fails = 0
        t0 = time.perf_counter()
        for _ in range(n_reads):
            try:
                bus.sync_read("Present_Position", normalize=False)
            except Exception:  # noqa: BLE001
                fails += 1
        hz = n_reads / (time.perf_counter() - t0)
        ok = n_reads - fails
        print(f"  reliability: {ok}/{n_reads} reads ok ({hz:.0f} reads/s)")
        if fails:
            print("  dropouts: reseat the 3-pin cables; jumper wires are the usual cause")
            healthy = False
    finally:
        try:
            bus.disconnect(disable_torque=False)  # read-only: leave torque as it was
        except Exception:  # noqa: BLE001
            pass
    return healthy


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=["follower", "leader", "both"], default="both")
    p.add_argument("--reads", type=int, default=200)
    args = p.parse_args()

    arms = ["follower", "leader"] if args.arm == "both" else [args.arm]
    results = {}
    for arm in arms:
        port = os.environ.get(ARMS[arm]["env"])
        if not port:
            sys.exit(f"{ARMS[arm]['env']} is not set. Run `source config.sh` first.")
        results[arm] = check_arm(arm, port, args.reads)

    print("\n" + "  ".join(f"{a}: {'HEALTHY' if ok else 'PROBLEM'}" for a, ok in results.items()))
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
