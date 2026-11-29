#!/usr/bin/env python3
"""
test_roll_powered.py — guarded powered test of one motor (default wrist roll, ID 6),
to check whether it tracks its goal or runs away.

  - Torque_Limit (RAM) 10 %, goal = present before enabling.
  - Hold 3 s, then slow moves of +-5 deg and +-15 deg about the start (~4 deg/s).
  - Watchdog every sample: |goal - present| > --cut ticks -> torque off at once.
  - Every sample is logged (time, goal, present, load, current) to --log.
  - Torque off at the end, on Ctrl-C and on any error. No EEPROM writes.

    uv run python test_roll_powered.py --arm left
"""
import argparse
import time

import so107_yubi as sy
from calibrate_gripper import Motor, ADDR_GOAL_POSITION

ADDR_PRESENT_LOAD = 60


def main():
    ap = argparse.ArgumentParser()
    sy.add_arm_arg(ap)
    ap.add_argument("--port", default=None, help="default: the arm's port in arms.json")
    ap.add_argument("--id", type=int, default=6)
    ap.add_argument("--torque", type=int, default=100, help="Torque_Limit 0-1000 (RAM)")
    ap.add_argument("--cut", type=int, default=50, help="ticks of tracking error that cut torque")
    ap.add_argument("--log", default="roll_test.log")
    args = ap.parse_args()

    m = Motor(sy.arm_config(args.arm), args.id, port=args.port)
    log = open(args.log, "w")
    log.write("t goal pos load current_mA\n")
    k = 4096 / 360.0
    t0 = time.time()
    goal = None

    def sample(g):
        p = m.pos()
        load = m.r2(ADDR_PRESENT_LOAD)
        load = -(load & 0x3FF) if load & 0x400 else load
        cur = m.current_ma()
        log.write(f"{time.time() - t0:.3f} {g} {p} {load} {cur:.0f}\n")
        err = g - p
        if abs(err) > args.cut:
            m.w1(sy.ADDR_TORQUE_ENABLE, 0)
            raise RuntimeError(f"CUT: goal {g}, present {p} (error {err:+d} ticks), load {load}, {cur:.0f} mA")
        return p

    try:
        start = m.arm(args.torque)
        goal = start
        print(f"ID {args.id}: torque on at {args.torque}/1000, holding at {start}", flush=True)
        t_end = time.time() + 3.0
        while time.time() < t_end:
            sample(goal)
            time.sleep(0.02)
        print("  hold OK", flush=True)
        for deg in (5, -5, 15, -15):
            target = start + int(round(deg * k))
            print(f"  -> {deg:+d} deg (tick {target}) and back", flush=True)
            for tgt in (target, start):
                while goal != tgt:
                    goal += 1 if tgt > goal else -1
                    m.w2(ADDR_GOAL_POSITION, goal)
                    sample(goal)
                    time.sleep(0.02)
                for _ in range(15):  # settle 0.3 s
                    sample(goal)
                    time.sleep(0.02)
        print("PASS: tracked every move", flush=True)
    except RuntimeError as e:
        print(f"\n!! {e}", flush=True)
    except KeyboardInterrupt:
        print("\n  interrupted", flush=True)
    finally:
        m.off()
        log.close()
        print(f"  torque OFF; log -> {args.log}", flush=True)


if __name__ == "__main__":
    main()
