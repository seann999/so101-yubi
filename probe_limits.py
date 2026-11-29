#!/usr/bin/env python3
"""
probe_limits.py — find a joint's physical stops by turning it at low torque until it stalls.

Only the probed motor gets torque (others stay as they are, normally limp). Uses the same
safety as calibrate_gripper.py: RAM Torque_Limit lowered, goal = present before enabling,
small steps, stop on stall / current cutoff / max travel / motor position limits /
calibration soft limits, and torque off at the end.

!! A stall only catches hard stops. A cable going taut is NOT reliably a stall at low torque:
!! the first wrist-roll probe pulled the gripper cable. Wrist roll is now bounded by its
!! calibration soft limits (soft_min/soft_max); pass --ignore-soft only with the cable checked.

Goes + first, back to the start, then -, then back to the start.

    uv run python probe_limits.py --arm left --id 6                  # wrist roll, both directions
    uv run python probe_limits.py --arm left --id 6 --max-travel 1000 --torque 120
"""
import argparse
import math
import time

import so107_yubi as sy
from calibrate_gripper import Motor, creep, ADDR_GOAL_POSITION, ADDR_MIN_ANGLE, ADDR_MAX_ANGLE


def main():
    ap = argparse.ArgumentParser()
    sy.add_arm_arg(ap)
    ap.add_argument("--port", default=None, help="default: the arm's port in arms.json")
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--torque", type=int, default=150, help="Torque_Limit 0-1000 (RAM)")
    ap.add_argument("--current-cut", type=float, default=500.0, help="mA")
    ap.add_argument("--max-travel", type=int, default=1850, help="ticks each way")
    ap.add_argument("--step", type=int, default=2, help="ticks per 20 ms (2 = 100 ticks/s, ~9 deg/s)")
    ap.add_argument("--ignore-soft", action="store_true", help="don't bound travel by calibration soft limits")
    ap.add_argument("--lag-stall", type=int, default=40, help="ticks behind goal that count as stalled")
    args = ap.parse_args()

    cfg = sy.arm_config(args.arm)
    m = Motor(cfg, args.id, port=args.port)
    lo, hi = m.r2(ADDR_MIN_ANGLE), m.r2(ADDR_MAX_ANGLE)
    margin = 60  # stay off the 0/4095 seam
    lo, hi = max(lo, margin), min(hi, 4095 - margin)
    calib = ({int(c["id"]): (n, c) for n, c in sy.load_calib(cfg.calib, cfg.prefix).items()}
             if cfg.calib.exists() else {})   # uncalibrated arm: no soft limits to apply
    if args.id in calib and not args.ignore_soft:
        n, c = calib[args.id]
        lim = {j: (a, b) for j, a, b in sy.urdf_joints(cfg.urdf)}[n]
        if "soft_min" in c or "soft_max" in c:
            slo, shi = sy.soft_limits(c, *lim)
            tl, th = sorted((sy.rad_to_ticks(slo, c, *lim), sy.rad_to_ticks(shi, c, *lim)))
            lo, hi = max(lo, tl), min(hi, th)
            print(f"{n}: travel bounded by soft limits {slo:+.2f}..{shi:+.2f} rad -> ticks {lo}..{hi}")
    results = {}
    try:
        start = m.arm(args.torque)
        print(f"ID {args.id}: start {start}, allowed {lo}..{hi}, torque {args.torque}/1000")
        for d in (+1, -1):
            here = m.pos()
            stop, why = creep(m, here, d, args.max_travel, args.step, args.lag_stall, args.current_cut, lo, hi)
            print(f"\n  {'+' if d > 0 else '-'}: stopped at {stop} ({why})")
            results[d] = (stop, why)
            m.w2(ADDR_GOAL_POSITION, m.pos())  # stop pushing
            time.sleep(0.3)
            # return to start slowly
            cur = m.pos()
            n = max(1, abs(start - cur) // args.step)
            for i in range(1, n + 1):
                m.w2(ADDR_GOAL_POSITION, int(round(cur + (start - cur) * i / n)))
                time.sleep(0.02)
            time.sleep(0.5)
            print(f"  back at {m.pos()}")
    except KeyboardInterrupt:
        print("\n  interrupted")
    finally:
        m.off()
        print("  torque OFF")
    k = 360.0 / sy.TICKS_PER_TURN
    for d, (stop, why) in results.items():
        print(f"{'+' if d > 0 else '-'} stop: tick {stop}  ({(stop - 2048) * k:+.0f} deg from tick 2048)  [{why}]")


if __name__ == "__main__":
    main()
