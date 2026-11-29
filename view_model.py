#!/usr/bin/env python3
"""
view_model.py — show the SO107 + YUBI URDF in MeshCat without hardware.

    uv run python view_model.py --arm left                 # zero pose, gripper cycling open/closed
    uv run python view_model.py --arm left --static        # zero pose, gripper still
    uv run python view_model.py --arm left --q 0 1.5 -1.5 0 0 0 0.3   # a pose (rad, joint1..7)
"""
import argparse
import math
import time

import so107_yubi as sy


def main():
    ap = argparse.ArgumentParser()
    sy.add_arm_arg(ap)
    ap.add_argument("--q", type=float, nargs="*", default=None, help="joint values, joint1..7 (rad)")
    ap.add_argument("--static", action="store_true", help="don't animate the gripper")
    args = ap.parse_args()

    cfg = sy.arm_config(args.arm)
    joints = sy.urdf_joints(cfg.urdf)
    v = sy.Viewer(cfg.urdf)
    for i, (name, lo, hi) in enumerate(joints):
        val = args.q[i] if args.q and i < len(args.q) else 0.0
        v.set(name, min(max(val, lo), hi))
    v.display()
    print("Joints:", ", ".join(f"{sy.short(n)}={v.q[v.qidx[n]]:+.2f}" for n, _, _ in joints))
    print("Ctrl-C to quit.")

    glo, ghi = next((lo, hi) for n, lo, hi in joints if n == cfg.grip)
    t0 = time.time()
    try:
        while True:
            if not args.static:
                a = 0.5 - 0.5 * math.cos((time.time() - t0) * 2 * math.pi / 4.0)  # 4 s cycle
                v.set(cfg.grip, glo + a * (ghi - glo))
                v.display()
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
