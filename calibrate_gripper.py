#!/usr/bin/env python3
"""
calibrate_gripper.py — find the YUBI gripper's closed position by gently closing it
with the motor, then write right_joint7 into the calibration JSON.

Safety: Torque_Limit (RAM, addr 48) is set low (default 15 %) before torque is enabled,
the goal is set to the present position first (no jump), the goal then creeps in small
steps, and it stops as soon as the fingers stall (position lags the goal), the current
passes a cutoff, or travel exceeds what the gripper can physically do. Torque is always
switched off at the end (also on Ctrl-C / errors). Nothing is written to EEPROM.

The URDF says right_joint7 = -0.1134 rad with the pads touching and 0.6632 rad at
38 deg open (2 deg short of the hard stop), i.e. 0.7766 rad = ~506 ticks. So only the
closed tick and the opening direction are measured; the open end follows from that,
and the motor never has to be driven into the open hard stop.

    uv run python calibrate_gripper.py nudge +40        # move 40 ticks and back: did it open or close?
    uv run python calibrate_gripper.py close --dir -1   # close toward decreasing ticks, write calib
"""
import argparse
import json
import math
import sys
import time

from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

import so107_yubi as sy

ADDR_GOAL_POSITION = 42
ADDR_GOAL_SPEED = 46
ADDR_TORQUE_LIMIT = 48
ADDR_MIN_ANGLE = 9
ADDR_MAX_ANGLE = 11
ADDR_PRESENT_CURRENT = 69  # 2 bytes, sign bit 15, units 6.5 mA
JOINT = "right_joint7"


class Motor:
    def __init__(self, port, sid, baud=1_000_000):
        self.ph = PortHandler(port)
        if not self.ph.openPort() or not self.ph.setBaudRate(baud):
            raise SystemExit(f"Could not open {port}")
        self.pk = PacketHandler(0)
        self.sid = sid
        _, res, _ = self.pk.ping(self.ph, sid)
        if res != COMM_SUCCESS:
            raise SystemExit(f"ID {sid} not responding")

    def r2(self, addr):
        for _ in range(5):
            try:
                v, res, _ = self.pk.read2ByteTxRx(self.ph, self.sid, addr)
                if res == COMM_SUCCESS:
                    return v
            except Exception:
                pass
            time.sleep(0.005)
        raise RuntimeError(f"read {addr} failed")

    def w1(self, addr, v):
        self.pk.write1ByteTxRx(self.ph, self.sid, addr, int(v))

    def w2(self, addr, v):
        self.pk.write2ByteTxRx(self.ph, self.sid, addr, int(v))

    def pos(self):
        return self.r2(sy.ADDR_PRESENT_POSITION)

    def current_ma(self):
        v = self.r2(ADDR_PRESENT_CURRENT)
        v = -(v & 0x7FFF) if v & 0x8000 else v
        return v * 6.5

    def arm(self, torque_limit):
        """Low torque limit, goal = here, then torque on (no jump)."""
        self.w1(sy.ADDR_TORQUE_ENABLE, 0)
        self.w2(ADDR_TORQUE_LIMIT, torque_limit)
        self.w2(ADDR_GOAL_SPEED, 0)
        p = self.pos()
        self.w2(ADDR_GOAL_POSITION, p)
        self.w1(sy.ADDR_TORQUE_ENABLE, 1)
        return p

    def off(self):
        try:
            self.w1(sy.ADDR_TORQUE_ENABLE, 0)
        finally:
            self.ph.closePort()


def creep(m, start, direction, max_travel, step, lag_stall, current_cut, lo_lim, hi_lim):
    """Move the goal from `start` in `direction` until stall. Returns (stall_pos, reason)."""
    goal = start
    lag_since = None
    while True:
        nxt = goal + direction * step
        if not (lo_lim <= nxt <= hi_lim):
            return m.pos(), f"reached the motor's position limit ({lo_lim}..{hi_lim})"
        if abs(nxt - start) > max_travel:
            return m.pos(), f"travelled {max_travel} ticks without stalling"
        goal = nxt
        m.w2(ADDR_GOAL_POSITION, goal)
        time.sleep(0.02)
        p = m.pos()
        cur = m.current_ma()
        lag = (goal - p) * direction
        print(f"\r  goal {goal:5d}  pos {p:5d}  lag {lag:4d}  current {cur:6.0f} mA   ", end="", flush=True)
        if abs(cur) > current_cut:
            return p, f"current {cur:.0f} mA > {current_cut} mA"
        if lag > lag_stall:
            lag_since = lag_since or time.time()
            if time.time() - lag_since > 0.15:
                return p, f"stalled (position {lag} ticks behind goal)"
        else:
            lag_since = None


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("nudge")
    n.add_argument("ticks", type=int)
    c = sub.add_parser("close")
    c.add_argument("--dir", type=int, choices=[-1, 1], required=True, help="tick direction that CLOSES")
    for p in (n, c):
        p.add_argument("--port", default=sy.DEFAULT_PORT)
        p.add_argument("--id", type=int, default=7)
        p.add_argument("--torque-limit", type=int, default=150, help="0-1000 (RAM); default 15%%")
        p.add_argument("--current-cut", type=float, default=600.0, help="mA")
    c.add_argument("--calib", default=str(sy.DEFAULT_CALIB))
    c.add_argument("--step", type=int, default=4, help="ticks per 20 ms step")
    args = ap.parse_args()

    m = Motor(args.port, args.id)
    lo_lim, hi_lim = m.r2(ADDR_MIN_ANGLE), m.r2(ADDR_MAX_ANGLE)
    try:
        start = m.arm(args.torque_limit)
        print(f"ID {args.id}: start {start}, limits {lo_lim}..{hi_lim}, torque limit {args.torque_limit}/1000")

        if args.cmd == "nudge":
            d = 1 if args.ticks > 0 else -1
            p, why = creep(m, start, d, abs(args.ticks), 2, 25, args.current_cut, lo_lim, hi_lim)
            print(f"\n  moved to {p} ({why}); holding 1 s, then back")
            time.sleep(1.0)
            m.w2(ADDR_GOAL_POSITION, start)
            time.sleep(0.8)
            print(f"  back at {m.pos()}")
            return

        span = 0.7766 * sy.TICKS_PER_TURN / (2 * math.pi)  # URDF gripper range in ticks
        stall, why = creep(m, start, args.dir, int(span * 1.4), args.step, 30, args.current_cut, lo_lim, hi_lim)
        print(f"\n  stopped: {why} at {stall}")
        m.w2(ADDR_GOAL_POSITION, m.pos())       # stop squeezing
        m.w1(sy.ADDR_TORQUE_ENABLE, 0)
        time.sleep(0.3)
        closed = m.pos()                        # after relaxing
        print(f"  closed (relaxed) tick: {closed}")
        if not why.startswith("stalled") and not why.startswith("current"):
            print("  Did not detect contact: NOT writing calibration.")
            return

        opening = -args.dir
        open_tick = closed + opening * span
        entry = {"id": args.id, "homing_offset": 0}
        if opening > 0:
            entry.update(drive_mode=0, range_min=closed, range_max=int(round(open_tick)))
        else:
            entry.update(drive_mode=1, range_min=int(round(open_tick)), range_max=closed)
        print(f"  open end ({0.6632:.3f} rad, 38 deg): {int(round(open_tick))}")
        if not (lo_lim <= open_tick <= hi_lim):
            print(f"  WARNING: open end is outside the motor's position limits {lo_lim}..{hi_lim}: "
                  f"commanding it fully open would stop short. (EEPROM limits not changed.)")

        full = json.load(open(args.calib))
        full[JOINT] = entry
        json.dump(full, open(args.calib, "w"), indent=4)
        print(f"  wrote {JOINT} -> {args.calib}: {entry}")
    except KeyboardInterrupt:
        print("\n  interrupted")
    finally:
        m.off()
        print("  torque OFF")


if __name__ == "__main__":
    sys.exit(main())
