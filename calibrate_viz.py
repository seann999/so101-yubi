#!/usr/bin/env python3
"""
calibrate_viz.py — interactive, visual range/direction calibration for the SO107 + YUBI arm.

Adapted from alohamini_interface/calibrate_arm_viz.py, using this repo's URDF
(description/urdf/so107_yubi_<arm>.urdf) and Viewer. The YUBI inner finger is a
mimic joint, so it is not calibrated: only <arm>_joint1..7 are.

Opens a MeshCat twin driven live from the encoders using the calibration being built.
Torque is switched OFF on all detected servos (arm goes limp: support it!).

    uv run python calibrate_viz.py --arm left                       # refines calib/left/calib.json
    uv run python calibrate_viz.py --arm left --out calib/new.json  # start a fresh file

Refuses to start if the servo models on the port don't match the arm (arms.json).

Gripper (<arm>_joint7): the URDF range is -0.113 rad (pads touching) .. 0.663 rad
(38 deg open). Sweep from fully closed to fully open; if the twin opens when the real
gripper closes, press d.

Keys (single keypress, no Enter):
    n / p : next / previous joint
    r     : un-assign the current joint's motor (re-detect by moving it)
    !! z / c rewrite a motor's EEPROM offset. POWER-CYCLE THE ARM afterwards, before enabling
    !! torque on it: until then the motor's position loop keeps the OLD offset and will drive
    !! toward the wrong target (this ran wrist roll into its cable on 2026-11-25).
    z     : "set middle" on the current motor (rewrites its EEPROM offset so the
            current pose reads ~2048; the motor does not move), then re-sweep
    c     : set middle on ALL motors (pose the arm neutral first)
    d     : flip direction (drive_mode 0<->1)
    w     : write JSON now (also written on quit)
    q     : write and quit
"""

import argparse
import json
import os
import select
import sys
import termios
import time
import tty
import xml.etree.ElementTree as ET

import numpy as np
from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

import so107_yubi as sy

ADDR_TORQUE_ENABLE = 40
ADDR_PRESENT_POSITION = 56
TORQUE_DISABLE = 0


def parse_ids(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def ticks_to_rad(raw, rmin, rmax, lower, upper, drive_mode):
    # shared mapping: linear over the swept range, or exact 4096 ticks/turn for roll joints
    return sy.ticks_to_rad(raw, {"range_min": rmin, "range_max": rmax, "drive_mode": drive_mode}, lower, upper)


class KeyPoller:
    """Non-blocking single-keypress reader (no Enter needed).

    Puts the terminal in cbreak mode so each keystroke is available immediately
    via poll(); Ctrl-C still works. Falls back to no-op if stdin isn't a TTY.
    """
    def __init__(self):
        self.tty = sys.stdin.isatty()
        self.fd = sys.stdin.fileno() if self.tty else None
        self.old = None

    def __enter__(self):
        if self.tty:
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def poll(self):
        if not self.tty:
            return None
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None

    def __exit__(self, *exc):
        if self.tty and self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


def main():
    ap = argparse.ArgumentParser(description="Interactive visual SO10x arm calibration.")
    sy.add_arm_arg(ap)
    ap.add_argument("--port", default=None, help="default: the arm's port in arms.json")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--ids", type=str, default="1-8")
    ap.add_argument("--urdf", type=str, default=None, help="default: the arm's URDF")
    ap.add_argument("--out", type=str, default=None, help="default: calib/<arm>/calib.json")
    ap.add_argument("--load", type=str, default=None,
                    help="Preload an existing calibration JSON to refine (keeps ids/drive_mode/ranges).")
    ap.add_argument("--rate", type=float, default=30.0)
    args = ap.parse_args()
    cfg = sy.arm_config(args.arm)
    args.port = args.port or cfg.port
    args.urdf = args.urdf or str(cfg.urdf)
    args.out = args.out or str(cfg.calib)
    args.side_prefix = cfg.prefix

    urdf_joints = sy.urdf_joints(args.urdf, args.side_prefix)
    joint_names = [j[0] for j in urdf_joints]
    limits = {n: (lo, up) for n, lo, up in urdf_joints}
    print(f"URDF joints ({len(joint_names)}): {joint_names}\n")

    # --- Visualization ---
    viewer = sy.Viewer(args.urdf)
    name_to_qidx = viewer.qidx

    # --- Bus ---
    ph = PortHandler(args.port)
    pk = PacketHandler(0)
    if not ph.openPort() or not ph.setBaudRate(args.baud):
        raise SystemExit(f"Failed to open {args.port} @ {args.baud}")

    def ping_model(sid):
        model, res, _ = pk.ping(ph, sid)
        return model if res == COMM_SUCCESS else None

    try:
        sy.check_models(cfg, ping_model, args.port)   # z / c write EEPROM: be sure this is the right arm
    except SystemExit:
        ph.closePort()
        raise
    print(f"{cfg.side} arm on {args.port}")
    present = []
    for sid in parse_ids(args.ids):
        _, comm, _ = pk.ping(ph, sid)
        if comm == COMM_SUCCESS:
            present.append(sid)
    for sid in present:
        pk.write1ByteTxRx(ph, sid, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
    print(f"Servos present: {present} — torque disabled (backdrivable).")

    # calib[name] = dict(id, drive_mode, range_min, range_max)  (homing_offset added on save)
    # Preload from --load if given, otherwise from --out if it already exists, so
    # re-running on an existing calibration refines it instead of starting over.
    calib = {}
    preload_path = args.load if args.load else (args.out if os.path.isfile(args.out) else None)
    if preload_path and os.path.isfile(preload_path):
        with open(preload_path) as f:
            loaded = json.load(f)
        for n, c in loaded.items():
            if n.startswith("S") and n[1:].isdigit():  # legacy S1..S7 keys
                n = f"{args.side_prefix}joint{int(n[1:])}"
            if n in limits:
                calib[n] = {"id": int(c["id"]), "drive_mode": int(c.get("drive_mode", 0)),
                            "range_min": int(c["range_min"]), "range_max": int(c["range_max"])}
        print(f"Preloaded {len(calib)} joints from {preload_path} (refine mode).")

    assigned_ids = {c["id"] for c in calib.values()}

    if not sys.stdin.isatty():
        print("[WARN] stdin is not a TTY — single-key commands won't work. "
              "Run this directly in a terminal.")

    def read_pos(sid):
        # scservo_sdk.read2ByteTxRx can raise IndexError on a short/empty reply
        # (e.g. right after a set-middle write); treat any failure as "no reading".
        try:
            pos, comm, _ = pk.read2ByteTxRx(ph, sid, ADDR_PRESENT_POSITION)
        except Exception:
            return None
        return pos if comm == COMM_SUCCESS else None

    def set_center(sid):
        """Feetech 'set middle': writes 128 to Torque_Enable so the current pose
        reads ~2048. The motor does NOT move; only the encoder offset is rewritten
        (persists in EEPROM). Then re-disable torque to stay backdrivable."""
        pk.write1ByteTxRx(ph, sid, ADDR_TORQUE_ENABLE, 128)
        time.sleep(0.15)
        pk.write1ByteTxRx(ph, sid, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
        time.sleep(0.05)
        pos = None
        for _ in range(10):  # the servo can be briefly unresponsive after re-zeroing
            pos = read_pos(sid)
            if pos is not None:
                break
            time.sleep(0.03)
        return pos

    def banner(idx):
        n = joint_names[idx]
        lo, up = limits[n]
        st = "calibrated" if n in calib else "NEW"
        print("\n" + "=" * 64)
        print(f"  ACTIVE [{idx+1}/{len(joint_names)}]: {n}   limits {lo:+.2f}..{up:+.2f} rad  ({st})")
        print("  Tip: move joint to ~middle, press z (set center), THEN sweep both ends.")
        print("  n=next p=prev r=reassign z=center-this c=center-all d=flip-dir w=write q=quit")
        print("=" * 64)

    active = 0
    banner(active)
    dt = 1.0 / args.rate
    last_print = 0.0

    try:
      with KeyPoller() as kp:
        while True:
            # --- handle commands ---
            key = kp.poll()
            c = key.lower() if key else None
            if c:
                print()  # break off the live status line so the message shows
            if c == "q":
                break
            elif c == "n":
                active = min(active + 1, len(joint_names) - 1)
                banner(active)
            elif c == "p":
                active = max(active - 1, 0)
                banner(active)
            elif c == "r":
                n = joint_names[active]
                if n in calib:
                    assigned_ids.discard(calib[n]["id"])
                    del calib[n]
                if hasattr(main, "_track_for") and main._track_for == n:
                    main._track_for = None
                print(f"  un-assigned {n} — move the CORRECT joint to re-detect it.")
            elif c == "z":
                n = joint_names[active]
                cc = calib.get(n)
                if not cc:
                    print(f"  {n} has no motor yet — move it first, then press z.")
                else:
                    pos = set_center(cc["id"])
                    cc["range_min"] = pos
                    cc["range_max"] = pos
                    cc.pop("_last", None)
                    cc.pop("_wrap", None)
                    print(f"  centered {n} (ID {cc['id']}) -> now reads {pos} (~2048). "
                          f"Range reset; re-sweep it.")
            elif c == "c":
                print("  centering ALL motors to mid (pose arm neutral first!) ...")
                for sid in present:
                    set_center(sid)
                for cc in calib.values():
                    p = read_pos(cc["id"])
                    if p is not None:
                        cc["range_min"] = p
                        cc["range_max"] = p
                        cc.pop("_last", None)
                        cc.pop("_wrap", None)
                print("  all motors centered. Re-sweep each joint.")
            elif c == "d":
                n = joint_names[active]
                if n in calib:
                    calib[n]["drive_mode"] ^= 1
                    print(f"  {n} drive_mode -> {calib[n]['drive_mode']} (direction flipped)")
            elif c == "w":
                save(calib, limits, args.out)

            # --- read all servos ---
            ticks = {sid: read_pos(sid) for sid in present}
            aname = joint_names[active]

            # assign active joint to a motor id if needed (largest mover among unassigned)
            if aname not in calib:
                # initialize tentative tracking
                if not hasattr(main, "_track") or main._track_for != aname:
                    main._track = {sid: [ticks[sid], ticks[sid]] for sid in present
                                   if sid not in assigned_ids and ticks[sid] is not None}
                    main._track_for = aname
                best, best_span = None, 40  # require deliberate motion, not encoder noise
                for sid, mm in main._track.items():
                    t = ticks[sid]
                    if t is None:
                        continue
                    mm[0] = min(mm[0], t)
                    mm[1] = max(mm[1], t)
                    span = mm[1] - mm[0]
                    if span > best_span:
                        best, best_span = sid, span
                if best is not None:
                    mm = main._track[best]
                    calib[aname] = {"id": best, "drive_mode": 0,
                                    "range_min": mm[0], "range_max": mm[1]}
                    assigned_ids.add(best)
                    print(f"  -> {aname} assigned to motor ID {best}")

            # expand range of the active (assigned) joint, guarding against the
            # 0/4095 seam wrap (a real joint can't jump >1500 ticks in one 30Hz frame)
            if aname in calib:
                c2 = calib[aname]
                t = ticks.get(c2["id"])
                if t is not None:
                    prev = c2.get("_last")
                    if prev is not None and abs(t - prev) > 1500:
                        c2["_wrap"] = c2.get("_wrap", 0) + 1  # seam wrap / glitch: skip
                    else:
                        c2["range_min"] = t if c2["range_min"] is None else min(c2["range_min"], t)
                        c2["range_max"] = t if c2["range_max"] is None else max(c2["range_max"], t)
                    c2["_last"] = t

            # --- build twin pose from current calibration ---
            q = viewer.q.copy()
            for n in joint_names:
                lo, up = limits[n]
                qi = name_to_qidx.get(n)
                if qi is None:
                    continue
                c2 = calib.get(n)
                if c2 and c2["range_min"] is not None and c2["range_max"] is not None \
                        and ticks.get(c2["id"]) is not None and c2["range_max"] != c2["range_min"]:
                    q[qi] = ticks_to_rad(ticks[c2["id"]], c2["range_min"], c2["range_max"],
                                         lo, up, c2["drive_mode"])
                else:
                    q[qi] = min(max(0.0, lo), up)  # uncalibrated -> home
            viewer.display(q)

            # --- status line ---
            now = time.time()
            if now - last_print > 0.1:
                last_print = now
                c2 = calib.get(aname)
                if c2 and c2["range_min"] is not None:
                    t = ticks.get(c2["id"])
                    qi = name_to_qidx.get(aname)
                    qv = q[qi] if qi is not None else 0.0
                    warn = "  !!WRAP-press z" if c2.get("_wrap") else ""
                    print(f"\r  {aname}: ID {c2['id']}  tick {str(t):>5}  "
                          f"range [{c2['range_min']}, {c2['range_max']}] span {c2['range_max']-c2['range_min']:>4}  "
                          f"dir {c2['drive_mode']}  q={qv:+.2f}{warn}   ", end="", flush=True)
                else:
                    print(f"\r  {aname}: move it to assign a motor...        ", end="", flush=True)

            time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        ph.closePort()
        save(calib, limits, args.out)


def save(calib, limits, out_path):
    data = {}
    for n in limits:
        c = calib.get(n)
        if not c or c.get("range_min") is None or c.get("range_max") is None:
            continue
        data[n] = {"id": int(c["id"]), "drive_mode": int(c["drive_mode"]),
                   "homing_offset": 0,
                   "range_min": int(c["range_min"]), "range_max": int(c["range_max"])}

    # Never clobber a good calibration with nothing. If we captured no joints,
    # leave any existing file untouched.
    if not data:
        print(f"\n[save] nothing calibrated this session — left {out_path} untouched.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    # If the existing file has MORE joints than we're about to write, don't silently
    # shrink it: back it up first so a partial session can't destroy a full one.
    if os.path.isfile(out_path):
        try:
            existing = json.load(open(out_path))
        except Exception:
            existing = {}
        if len(existing) > len(data):
            bak = out_path + ".bak"
            with open(bak, "w") as f:
                json.dump(existing, f, indent=4)
            print(f"\n[save] WARNING: existing {out_path} had {len(existing)} joints, "
                  f"this session only {len(data)} — backed up old file to {bak}")

    with open(out_path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"\n[saved] {len(data)} joints -> {out_path}")
    for n, c in data.items():
        print(f"    {n:16s} ID {c['id']}  range [{c['range_min']}, {c['range_max']}]  dir {c['drive_mode']}")


if __name__ == "__main__":
    main()
