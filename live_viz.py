#!/usr/bin/env python3
"""
live_viz.py — live MeshCat twin of the SO107 + YUBI arm. READ-ONLY on the bus.

Only reads Present_Position: never writes a register, never touches torque.
Joints are drawn where they really are, even past the URDF limits (commands should
still clamp: so107_yubi.ticks_to_rad(..., clamp=True), rad_to_ticks). Servos that don't answer (or joints without calibration) are shown at 0
(clamped into the joint's limits).

The joint you are moving is shown RED in the viewer and logged as
"MOVING: <joint>", so you can tell which one is which. The calibration file is
re-read when it changes, so direction flips (drive_mode) apply live.

If run in a terminal (TTY), keys:
    d : flip direction of the joint that moved last (writes the calib file)
    q : quit

    uv run python live_viz.py                      # defaults: port, calib/right_arm.json
    uv run python live_viz.py --calib calib/foo.json
"""
import argparse
import json
import os
import select
import sys
import termios
import time
import tty

from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

import so107_yubi as sy

MOVE_TICKS = 25      # ticks of motion (within MOVE_WINDOW s) that count as "moving"
MOVE_WINDOW = 0.4
HOLD_RED = 1.5       # seconds a joint stays red after it stops


class Keys:
    def __init__(self):
        self.tty = sys.stdin.isatty()
        self.old = None

    def __enter__(self):
        if self.tty:
            self.old = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        return self

    def poll(self):
        if self.tty and select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None

    def __exit__(self, *exc):
        if self.old is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=sy.DEFAULT_PORT)
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--calib", default=str(sy.DEFAULT_CALIB))
    ap.add_argument("--urdf", default=str(sy.URDF_PATH))
    ap.add_argument("--rate", type=float, default=30.0)
    ap.add_argument("--ids", default="1-7", help="servo IDs to read even without calibration (for MOVING detection)")
    args = ap.parse_args()

    joints = sy.urdf_joints(args.urdf)
    limits = {n: (lo, hi) for n, lo, hi in joints}
    calib = sy.load_calib(args.calib)
    calib_mtime = os.path.getmtime(args.calib)

    port = PortHandler(args.port)
    if not port.openPort() or not port.setBaudRate(args.baud):
        raise SystemExit(f"Could not open {args.port}")
    pk = PacketHandler(0)

    # joint name -> servo id: from calib, else assume IDs 1..7 in URDF order
    jid = {n: int(calib[n]["id"]) if n in calib else i + 1 for i, (n, _, _) in enumerate(joints)}
    alive = {}
    for n, sid in jid.items():
        _, res, _ = pk.ping(port, sid)
        if res == COMM_SUCCESS:
            alive[n] = sid
    print("Responding:", [f"{sy.SHORT_NAMES.get(n, n)}(ID {s})" for n, s in alive.items()])
    print("Not responding:", [f"{sy.SHORT_NAMES.get(n, n)}(ID {jid[n]})" for n in jid if n not in alive])
    print("Uncalibrated (shown at 0):", [sy.SHORT_NAMES.get(n, n) for n in alive if n not in calib], flush=True)

    viewer = sy.Viewer(args.urdf)
    for name, lo, hi in joints:
        viewer.set(name, min(max(0.0, lo), hi))

    hist = {n: [] for n in alive}   # (t, tick)
    red_until = {}
    last_moved = None
    dt = 1.0 / args.rate
    step = 0
    try:
        with Keys() as keys:
            while True:
                t0 = time.time()
                # hot-reload calibration
                try:
                    m = os.path.getmtime(args.calib)
                    if m != calib_mtime:
                        calib_mtime = m
                        calib = sy.load_calib(args.calib)
                        print("[calib reloaded]", flush=True)
                except (OSError, json.JSONDecodeError):
                    pass

                raw = {}
                for name, sid in alive.items():
                    try:
                        pos, res, _ = pk.read2ByteTxRx(port, sid, sy.ADDR_PRESENT_POSITION)
                    except Exception:
                        continue
                    if res != COMM_SUCCESS:
                        continue
                    raw[name] = pos
                    c = calib.get(name)
                    if c is not None:
                        viewer.set(name, sy.ticks_to_rad(pos, c, *limits[name], clamp=False))  # show true pose, even past limits
                    h = hist[name]
                    h.append((t0, pos))
                    while h and t0 - h[0][0] > MOVE_WINDOW:
                        h.pop(0)
                    ticks = [p for _, p in h]
                    if max(ticks) - min(ticks) > MOVE_TICKS and max(ticks) - min(ticks) < 2000:
                        if name not in red_until or red_until[name] < t0:
                            viewer.highlight(name, True)
                            q = viewer.q[viewer.qidx[name]]
                            print(f"MOVING: {name} ({sy.SHORT_NAMES.get(name, name)}, ID {alive[name]})", flush=True)
                        red_until[name] = t0 + HOLD_RED
                        last_moved = name
                for name, until in list(red_until.items()):
                    if until < t0:
                        viewer.highlight(name, False)
                        del red_until[name]
                viewer.display()

                k = keys.poll()
                if k == "q":
                    break
                if k == "d" and last_moved in calib:
                    full = json.load(open(args.calib))
                    full[last_moved]["drive_mode"] = 1 - int(full[last_moved].get("drive_mode", 0))
                    json.dump(full, open(args.calib, "w"), indent=4)
                    print(f"flipped {last_moved} -> drive_mode {full[last_moved]['drive_mode']}", flush=True)

                if step % int(args.rate) == 0:
                    print(" | ".join(f"{sy.SHORT_NAMES.get(n, n)}={viewer.q[viewer.qidx[n]]:+.2f}({raw.get(n, '--')})"
                                     for n, _, _ in joints), flush=True)
                step += 1
                time.sleep(max(0.0, dt - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        port.closePort()


if __name__ == "__main__":
    main()
