#!/usr/bin/env python3
"""
scan_servos.py — Diagnostic scan of Feetech STS servos on one bus.

For each ID it pings, then reads:
  - model number (from ping)
  - present voltage  (addr 62, 1 byte, units 0.1 V)
  - present temperature (addr 63, 1 byte, °C)
  - present position (addr 56, 2 bytes, ticks 0..4095)
  - the raw status error byte returned on the position read (decoded)

Use this to confirm which IDs are alive, what models they are, and whether the
"Input voltage error" the higher-level scripts report reflects a genuinely low
supply voltage vs. a stale/transient flag.

    uv run python scan_servos.py --arm left
    uv run python scan_servos.py --port /dev/tty.usbmodemXXXX --ids 1-10 --baud 1000000
"""

import argparse
import so107_yubi as sy
from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

ADDR_PRESENT_POSITION = 56
ADDR_PRESENT_VOLTAGE = 62   # 1 byte, 0.1 V
ADDR_PRESENT_TEMP = 63      # 1 byte, deg C

# Feetech STS status-error bits (servo "Status" byte)
ERROR_BITS = [
    (1 << 0, "VOLTAGE"),
    (1 << 1, "ANGLE_SENSOR"),
    (1 << 2, "OVERHEAT"),
    (1 << 3, "OVERCURRENT"),
    (1 << 5, "OVERLOAD"),
]


def decode_err(err: int) -> str:
    if err == 0:
        return "ok"
    flags = [name for bit, name in ERROR_BITS if err & bit]
    return "|".join(flags) if flags else f"raw=0x{err:02X}"


def parse_ids(spec: str):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(description="Scan Feetech STS servos on a bus.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--arm", choices=sy.SIDES, help="which arm (its port from arms.json)")
    g.add_argument("--port", help="serial port, e.g. for an arm not in arms.json yet")
    ap.add_argument("--baud", type=int, default=1_000_000, help="Baudrate (default 1000000).")
    ap.add_argument("--ids", type=str, default="1-10", help="IDs to scan, e.g. '1-10' or '1,2,3'.")
    args = ap.parse_args()
    args.port = args.port or sy.arm_config(args.arm).port

    ph = PortHandler(args.port)
    pk = PacketHandler(0)  # protocol_end=0 for STS

    if not ph.openPort():
        raise SystemExit(f"Failed to open {args.port}")
    if not ph.setBaudRate(args.baud):
        raise SystemExit(f"Failed to set baud {args.baud}")

    print(f"Scanning {args.port} @ {args.baud} bps\n")
    header = f"{'ID':>3} {'model':>6} {'volt':>6} {'temp':>5} {'pos':>5}  status"
    print(header)
    print("-" * len(header))

    found = 0
    for sid in parse_ids(args.ids):
        model, comm, err = pk.ping(ph, sid)
        if comm != COMM_SUCCESS:
            continue  # no response, skip silently
        found += 1

        volt_raw, vc, _ = pk.read1ByteTxRx(ph, sid, ADDR_PRESENT_VOLTAGE)
        temp_raw, tc, _ = pk.read1ByteTxRx(ph, sid, ADDR_PRESENT_TEMP)
        pos_raw, pc, perr = pk.read2ByteTxRx(ph, sid, ADDR_PRESENT_POSITION)

        volt = f"{volt_raw / 10.0:.1f}V" if vc == COMM_SUCCESS else "  ?"
        temp = f"{temp_raw}C" if tc == COMM_SUCCESS else "  ?"
        pos = f"{pos_raw}" if pc == COMM_SUCCESS else "?"
        status = decode_err(perr) if pc == COMM_SUCCESS else "READ_FAIL"

        print(f"{sid:>3} {model:>6} {volt:>6} {temp:>5} {pos:>5}  {status}")

    print(f"\n{found} servo(s) responded.")
    ph.closePort()


if __name__ == "__main__":
    main()
