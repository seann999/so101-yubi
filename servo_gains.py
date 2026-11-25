#!/usr/bin/env python3
"""
servo_gains.py — read or set the STS3215 position-loop gains (P / D / I, EEPROM 21 / 22 / 23).

Factory P is 32; LeRobot's setup writes 16 (less buzz, but softer: more lag, sag and
stick-slip under load). This arm runs P 24 on lift and elbow (see README).

    uv run python servo_gains.py                         # read all (read-only)
    uv run python servo_gains.py --ids 2,3 --p 24        # set P on lift + elbow

Writes only with the motor's torque OFF (refuses otherwise), unlocks EEPROM, writes,
locks again and reads back. No position / offset registers are touched, so no power
cycle is needed. Every change is appended to calib/gains_log.jsonl.
"""
import argparse
import json
import time
from datetime import datetime

from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

import so107_yubi as sy

ADDR = {"p": 21, "d": 22, "i": 23}
ADDR_LOCK = 55
NAMES = {int(c["id"]): sy.SHORT_NAMES.get(n, n) for n, c in sy.load_calib().items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=sy.DEFAULT_PORT)
    ap.add_argument("--ids", default="1,2,3,4,5,6,7")
    for k in ADDR:
        ap.add_argument(f"--{k}", type=int, help=f"set {k.upper()} (0-254)")
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",")]
    new = {k: getattr(args, k) for k in ADDR if getattr(args, k) is not None}
    for k, v in new.items():
        if not 0 <= v <= 254:
            raise SystemExit(f"{k} out of range")

    ph = PortHandler(args.port)
    if not ph.openPort() or not ph.setBaudRate(1_000_000):
        raise SystemExit(f"Could not open {args.port}")
    pk = PacketHandler(0)

    def r1(sid, a):
        for _ in range(10):   # a motor busy committing EEPROM can miss a read
            v, res, _ = pk.read1ByteTxRx(ph, sid, a)
            if res == COMM_SUCCESS:
                return v
            time.sleep(0.02)
        raise RuntimeError(f"read {a} from ID {sid} failed")

    def gains(sid):
        return {k: r1(sid, a) for k, a in ADDR.items()}

    try:
        for sid in ids:
            before = gains(sid)
            line = f"ID {sid} {NAMES.get(sid, ''):7s} P {before['p']:3d}  D {before['d']:3d}  I {before['i']:3d}"
            if not new:
                print(line)
                continue
            if r1(sid, sy.ADDR_TORQUE_ENABLE):
                print(line + "  !! torque is ON: not writing (run torque_off.py first)")
                continue
            pk.write1ByteTxRx(ph, sid, ADDR_LOCK, 0)
            for k, v in new.items():
                pk.write1ByteTxRx(ph, sid, ADDR[k], v)
            pk.write1ByteTxRx(ph, sid, ADDR_LOCK, 1)
            time.sleep(0.1)
            for _ in range(5):   # re-read before calling it a mismatch: single reads can come back corrupt
                after = gains(sid)
                ok = all(after[k] == v for k, v in new.items())
                if ok:
                    break
                time.sleep(0.05)
            print(line + "  ->  " + "  ".join(f"{k.upper()} {after[k]}" for k in ADDR) + ("" if ok else "  !! readback mismatch"))
            with open(sy.HERE / "calib" / "gains_log.jsonl", "a") as f:
                f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "id": sid,
                                    "joint": NAMES.get(sid), "before": before, "after": after}) + "\n")
    finally:
        ph.closePort()


if __name__ == "__main__":
    main()
