#!/usr/bin/env python3
"""torque_off.py — Disable torque on all arm servos so the arm is backdrivable.

Handy after a crash that left the servos stiff.

    uv run python torque_off.py --arm left
"""
import argparse
import so107_yubi as sy
from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

ADDR_TORQUE_ENABLE = 40


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--arm", choices=sy.SIDES, help="which arm (its port from arms.json)")
    g.add_argument("--port", help="serial port, e.g. for an arm not in arms.json yet")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--ids", type=str, default="1-10")
    args = ap.parse_args()
    args.port = args.port or sy.arm_config(args.arm).port

    ids = []
    for part in args.ids.split(","):
        if "-" in part:
            a, b = part.split("-")
            ids.extend(range(int(a), int(b) + 1))
        elif part.strip():
            ids.append(int(part))

    ph = PortHandler(args.port)
    pk = PacketHandler(0)
    ph.openPort(); ph.setBaudRate(args.baud)
    for sid in ids:
        _, comm, _ = pk.ping(ph, sid)
        if comm == COMM_SUCCESS:
            pk.write1ByteTxRx(ph, sid, ADDR_TORQUE_ENABLE, 0)
            print(f"ID {sid}: torque OFF")
    ph.closePort()


if __name__ == "__main__":
    main()
