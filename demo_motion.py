#!/usr/bin/env python3
"""
demo_motion.py — gentle check motion for the SO107 + YUBI arm.

Goes from where the arm is (e.g. folded at rest) to the home pose in calib/<arm>/home.json,
one joint group at a time (lift, then elbow, then the wrist and the rest, so a folded
arm doesn't sweep through the table), wiggles each joint in turn around home (pan, lift,
elbow, forearm roll, wrist flex, wrist roll), opens and closes the gripper, then retraces
its way back to where it started and lets go gently.

    uv run python demo_motion.py --arm left --dry-run     # plan only: shows it in MeshCat, motors untouched
    uv run python demo_motion.py --arm left               # real motion (asks before enabling torque)
    uv run python demo_motion.py --arm left --amp 0.2 --speed 0.4 --joints lift,elbow,grip
    uv run python demo_motion.py --arm left --no-home     # wiggle around the start pose instead
    uv run python demo_motion.py --arm left --save-home   # pose the arm by hand (torque off), record it as home

Safety
  - Every target is clamped to the URDF limits (via calibration) AND the motor's own
    EEPROM position limits. Roll joints are commanded without wrapping, so they never
    take the long way round the 0/4095 seam.
  - Speed is capped twice: the trajectory (--speed rad/s) and each motor's Goal_Speed /
    Acceleration (RAM). Torque_Limit (RAM) is lowered: arm --torque, gripper --grip-torque.
  - Calibration soft limits (soft_min/soft_max, rad) narrow the URDF limits where a cable or a
    hard stop ends the travel first (wrist roll: -70..+150 deg). A joint with soft limits that
    starts outside them makes the script refuse to run (move it back by hand); for wrist roll
    that usually means it is past the encoder seam on the cable side.
  - A joint resting outside its motor position limits (e.g. shoulder lift folded down
    below its calibrated range) gets pulled slowly to the nearest limit when torque goes on.
    The script lists these and waits for Enter before enabling anything.
  - End / Ctrl-C: the arm holds, then torque is ramped down over ~2 s so it settles
    instead of dropping. Support the arm if it isn't resting on something.
  - RAM settings (Torque_Limit, Goal_Speed, Acceleration) are restored afterwards. No EEPROM writes.
  - The servo models on the port must match the arm's entry in arms.json (wrong cable / --arm).
"""
import argparse
import json
import math
import time

import numpy as np
from scservo_sdk import PortHandler, PacketHandler, GroupSyncRead, GroupSyncWrite, COMM_SUCCESS

import so107_yubi as sy

ADDR_MIN_ANGLE, ADDR_MAX_ANGLE, ADDR_MODE = 9, 11, 33
ADDR_ACC, ADDR_GOAL_POSITION, ADDR_GOAL_SPEED, ADDR_TORQUE_LIMIT = 41, 42, 46, 48
K = sy.TICKS_PER_TURN / (2 * math.pi)  # ticks per rad
EEPROM_MARGIN = 5
WATCH_ERR = 120    # ticks (~10 deg): off by more than this AND
WATCH_GROW = 40    # ... the error grew by this much in the last 0.3 s -> runaway
WATCH_MAX = 400    # ticks (~35 deg): off by this much at all (after the first 1.5 s) -> runaway


class RunawayError(RuntimeError):
    pass


def is_grip(n):
    return sy.joint_num(n) == 7


class Arm:
    def __init__(self, cfg, calib, joints, limp=(), use_sync=True, port=None):
        """cfg: sy.ArmConfig (port, expected servo models); port overrides cfg.port."""
        port = port or cfg.port
        self.cfg = cfg
        self.ph = PortHandler(port)
        if not self.ph.openPort() or not self.ph.setBaudRate(1_000_000):
            raise SystemExit(f"Could not open {port}")
        self.pk = PacketHandler(0)
        try:
            sy.check_models(cfg, self.ping_model, port)
        except SystemExit:
            self.ph.closePort()
            raise
        self.use_sync, self.sync_fail = use_sync, 0
        self.calib = calib
        self.names = [n for n, _, _ in joints if n in calib and n not in set(limp)]
        # URDF limits narrowed by calibration soft limits (cable / physical stops)
        self.lim = {n: sy.soft_limits(calib[n], lo, hi) for n, lo, hi in joints if n in calib}
        self.soft = {n for n in self.names if "soft_min" in calib[n] or "soft_max" in calib[n]}
        self.id = {n: int(calib[n]["id"]) for n in self.names}
        self.eeprom = {}
        self.saved = {}
        self.goal, self.err_hist, self.last_meas = {}, {}, {}
        self.t_enable = 0.0
        self.full_turn = {n for n in self.names if sy.is_full_turn(calib[n])}
        for n in self.names:
            sid = self.id[n]
            _, res, _ = self.pk.ping(self.ph, sid)
            if res != COMM_SUCCESS:
                raise SystemExit(f"{n} (ID {sid}) not responding")
            if self.r1(sid, ADDR_MODE) != 0:
                raise SystemExit(f"{n} (ID {sid}) is not in position mode; refusing to move it")
            self.eeprom[n] = (self.r2(sid, ADDR_MIN_ANGLE), self.r2(sid, ADDR_MAX_ANGLE))
            self.saved[n] = (self.r2(sid, ADDR_TORQUE_LIMIT), self.r2(sid, ADDR_GOAL_SPEED), self.r1(sid, ADDR_ACC))

        if self.use_sync:
            self.sync_r = GroupSyncRead(self.ph, self.pk, sy.ADDR_PRESENT_POSITION, 2)
            self.sync_w = GroupSyncWrite(self.ph, self.pk, ADDR_GOAL_POSITION, 2)
            for n in self.names:
                self.sync_r.addParam(self.id[n])

    # --- bus ---
    def ping_model(self, sid):
        model, res, _ = self.pk.ping(self.ph, sid)
        return model if res == COMM_SUCCESS else None

    def r1(self, sid, a):
        return self._read(self.pk.read1ByteTxRx, sid, a)

    def r2(self, sid, a):
        return self._read(self.pk.read2ByteTxRx, sid, a)

    def _read(self, fn, sid, a):
        for _ in range(5):
            try:
                v, res, _ = fn(self.ph, sid, a)
                if res == COMM_SUCCESS:
                    return v
            except Exception:
                pass
            time.sleep(0.003)
        raise RuntimeError(f"read addr {a} from ID {sid} failed")

    def w1(self, sid, a, v):
        self.pk.write1ByteTxRx(self.ph, sid, a, int(v))

    def w2(self, sid, a, v):
        self.pk.write2ByteTxRx(self.ph, sid, a, int(v))

    def ticks(self):
        """Present positions of all motors: one sync read (~1.5 ms for 7), individual reads as fallback."""
        if self.use_sync:
            for _ in range(3):
                if self.sync_r.txRxPacket() == COMM_SUCCESS and all(
                        self.sync_r.isAvailable(self.id[n], sy.ADDR_PRESENT_POSITION, 2) for n in self.names):
                    return {n: self.sync_r.getData(self.id[n], sy.ADDR_PRESENT_POSITION, 2) for n in self.names}
            self.sync_fail += 1
        return {n: self.r2(self.id[n], sy.ADDR_PRESENT_POSITION) for n in self.names}

    def write_goals(self, goals):
        """{joint: tick} in one sync-write packet (no replies), or one write per motor."""
        if not self.use_sync:
            for n, t in goals.items():
                self.w2(self.id[n], ADDR_GOAL_POSITION, t)
            return
        self.sync_w.clearParam()
        for n, t in goals.items():
            t = int(t)
            self.sync_w.addParam(self.id[n], [t & 0xFF, (t >> 8) & 0xFF])
        self.sync_w.txPacket()

    # --- q <-> ticks (roll joints unwrapped, everything clamped for commands) ---
    def q_of(self, n, t):
        c = self.calib[n]
        if sy.is_full_turn(c):
            return sy._sign(c) * (t - sy._center(c)) / K
        return sy.ticks_to_rad(t, c, *self.lim[n], clamp=False)

    def tick_of(self, n, q):
        c = self.calib[n]
        lo, hi = self.lim[n]
        q = min(max(q, lo), hi)
        t = sy._center(c) + sy._sign(c) * q * K if sy.is_full_turn(c) else sy.rad_to_ticks(q, c, lo, hi)
        elo, ehi = self.eeprom[n]
        return int(round(min(max(t, elo + EEPROM_MARGIN), ehi - EEPROM_MARGIN)))

    def clamp_q(self, n, q):
        return self.q_of(n, self.tick_of(n, q))

    # --- torque ---
    def enable(self, torque, grip_torque, goal_speed, acc):
        here = self.ticks()
        for n in self.names:
            sid = self.id[n]
            self.w1(sid, sy.ADDR_TORQUE_ENABLE, 0)
            self.w2(sid, ADDR_TORQUE_LIMIT, grip_torque if is_grip(n) else torque)
            self.w2(sid, ADDR_GOAL_SPEED, goal_speed)
            self.w1(sid, ADDR_ACC, acc)
            elo, ehi = self.eeprom[n]
            self.goal[n] = min(max(here[n], elo), ehi)
            self.w2(sid, ADDR_GOAL_POSITION, self.goal[n])
            self.w1(sid, sy.ADDR_TORQUE_ENABLE, 1)
        self.t_enable = time.time()

    def command(self, qs, expect=None):
        """Send goals qs {joint: rad}. `expect` {joint: rad}: where each joint should be right now,
        if not at its goal; e.g. with the command sent ahead to cover the motors' lag, the
        watchdog compares against the plan, not the lead goal."""
        goals = {n: self.tick_of(n, q) for n, q in qs.items()}
        self.goal.update(goals)
        self.write_goals(goals)
        self.check({n: self.tick_of(n, q) for n, q in expect.items()} if expect else None)

    def check(self, expect_ticks=None):
        """Runaway watchdog: read every motor and compare with its last goal (or expect_ticks).
        A joint that is far off AND moving away from it, or very far off once the start-up pull
        is over, gets its torque cut at once; the others hold; then RunawayError."""
        now = time.time()
        meas = self.ticks()
        self.last_meas = meas
        for n, t in meas.items():
            g = (expect_ticks or {}).get(n, self.goal.get(n))
            if g is None:
                continue
            err = g - t
            if n in self.full_turn:
                err = (err + 2048) % 4096 - 2048
            h = self.err_hist.setdefault(n, [])
            h.append((now, abs(err)))
            while h and now - h[0][0] > 0.3:
                h.pop(0)
            growing = len(h) > 3 and abs(err) > WATCH_ERR and h[-1][1] - h[0][1] > WATCH_GROW
            too_far = abs(err) > WATCH_MAX and now - self.t_enable > 1.5
            if growing or too_far:
                self.w1(self.id[n], sy.ADDR_TORQUE_ENABLE, 0)
                self.hold()
                raise RunawayError(f"{sy.short(n)} (ID {self.id[n]}) at tick {t}, goal {g} "
                                   f"({'moving away' if growing else 'too far'}): torque on it cut")

    def hold(self):
        for n, t in self.ticks().items():
            self.w2(self.id[n], ADDR_GOAL_POSITION, t)

    def soft_release(self, seconds=2.0):
        start = {n: self.r2(self.id[n], ADDR_TORQUE_LIMIT) for n in self.names}
        steps = max(1, int(seconds / 0.05))
        for i in range(steps, -1, -1):
            for n in self.names:
                self.w2(self.id[n], ADDR_TORQUE_LIMIT, start[n] * i // steps)
            time.sleep(0.05)
        for n in self.names:
            sid = self.id[n]
            self.w1(sid, sy.ADDR_TORQUE_ENABLE, 0)
            tl, gs, acc = self.saved[n]
            self.w2(sid, ADDR_TORQUE_LIMIT, tl)
            self.w2(sid, ADDR_GOAL_SPEED, gs)
            self.w1(sid, ADDR_ACC, acc)

    def close(self):
        self.ph.closePort()


def smooth(a):
    return 0.5 - 0.5 * math.cos(math.pi * min(max(a, 0.0), 1.0))


STAGE_ORDER = [[2], [3], [1, 4, 5, 6, 7]]   # joint numbers: lift, then elbow, then the rest


def stage_groups(names):
    """STAGE_ORDER as joint names, from the names in play (any side)."""
    return [[n for n in names if sy.joint_num(n) in g] for g in STAGE_ORDER]


def staged(frm, to, label):
    """Waypoints moving frm -> to one joint group at a time (STAGE_ORDER)."""
    out, cur = [], dict(frm)
    for group in stage_groups(frm):
        moved = [n for n in group if n in to and abs(to[n] - cur[n]) > 1e-3]
        if moved:
            for n in moved:
                cur[n] = to[n]
            out.append((f"{label}: {'+'.join(sy.short(n) for n in moved)}", dict(cur)))
    return out


def build_plan(q0, clamp_q, which, amp, grip_open, grip_closed, home=None):
    """List of (label, {joint: q}) waypoints. Without `home`, wiggles about the (clamped) start."""
    start = {n: clamp_q(n, q) for n, q in q0.items()}
    plan = [("start (into limits)", dict(start))]
    center = dict(start)
    if home:
        center = {n: clamp_q(n, home.get(n, start[n])) for n in start}
        plan += staged(start, center, "to home")
    grip = next((n for n in center if is_grip(n)), None)
    for n in which:
        if is_grip(n):
            continue
        for label, d in (("+", amp), ("-", -amp), ("0", 0.0)):
            w = dict(center)
            w[n] = clamp_q(n, center[n] + d)
            plan.append((f"{sy.short(n)} {label}", w))
    if grip in which:
        for label, g in (("open", grip_open), ("close", grip_closed), ("open", grip_open), ("back", center[grip])):
            w = dict(center)
            w[grip] = clamp_q(grip, g)
            plan.append((f"grip {label}", w))
    if home:
        # retrace: reverse stage order back to the start pose
        back, cur = [], dict(center)
        for group in reversed(stage_groups(start)):
            moved = [n for n in group if n in start and abs(start[n] - cur[n]) > 1e-3]
            if moved:
                for n in moved:
                    cur[n] = start[n]
                back.append((f"to start: {'+'.join(sy.short(n) for n in moved)}", dict(cur)))
        plan += back
    else:
        plan.append(("back to start", dict(start)))
    return plan


def run(plan, speed, rate, send, show, q_start):
    cur = dict(q_start)
    for label, target in plan:
        dist = max(abs(target[n] - cur[n]) for n in target)
        dur = max(0.6, dist / speed)
        print(f"  {label:22s} {dur:4.1f} s", flush=True)
        t0 = time.time()
        while True:
            a = smooth((time.time() - t0) / dur)
            q = {n: cur[n] + a * (target[n] - cur[n]) for n in target}
            send(q)
            show(q)
            if a >= 1.0:
                break
            time.sleep(1.0 / rate)
        cur = target
        time.sleep(0.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sy.add_arm_arg(ap)
    ap.add_argument("--port", default=None, help="default: the arm's port in arms.json")
    ap.add_argument("--calib", default=None, help="default: calib/<arm>/calib.json")
    ap.add_argument("--dry-run", action="store_true", help="read the start pose, show the plan in MeshCat, never enable torque")
    ap.add_argument("--no-viz", action="store_true")
    ap.add_argument("--joints", default="pan,lift,elbow,f_roll,w_flex,w_roll,grip")
    ap.add_argument("--limp", default="",
                    help="joints never powered or commanded, e.g. --limp w_roll")
    ap.add_argument("--amp", type=float, default=0.3, help="wiggle amplitude, rad")
    ap.add_argument("--speed", type=float, default=0.5, help="max joint speed, rad/s")
    ap.add_argument("--grip-open", type=float, default=0.45, help="rad (URDF max 0.663)")
    ap.add_argument("--grip-closed", type=float, default=-0.05, help="rad (pads touch at -0.113)")
    ap.add_argument("--torque", type=int, default=800, help="arm Torque_Limit, 0-1000")
    ap.add_argument("--grip-torque", type=int, default=250, help="gripper Torque_Limit, 0-1000")
    ap.add_argument("--goal-speed", type=int, default=500, help="motor speed cap, ticks/s")
    ap.add_argument("--acc", type=int, default=20, help="motor acceleration, x100 ticks/s^2")
    ap.add_argument("--rate", type=float, default=40.0)
    ap.add_argument("--yes", action="store_true", help="don't wait for Enter before enabling torque")
    ap.add_argument("--home", default=None, help="home pose JSON (rad); default calib/<arm>/home.json")
    ap.add_argument("--no-home", action="store_true", help="wiggle around the start pose instead of home")
    ap.add_argument("--save-home", action="store_true", help="record the arm's current pose (read-only) as home and exit")
    args = ap.parse_args()

    cfg = sy.arm_config(args.arm)
    args.calib = args.calib or str(cfg.calib)
    args.home = args.home or str(cfg.home)
    joints = sy.urdf_joints(cfg.urdf)
    calib = sy.load_calib(args.calib, cfg.prefix)
    which = [cfg.by_short(j.strip()) for j in args.joints.split(",") if j.strip()]
    limp = [cfg.by_short(j.strip()) for j in args.limp.split(",") if j.strip()]
    if limp:
        print("Left limp (not powered):", [sy.short(n) for n in limp])
    arm = Arm(cfg, calib, joints, limp, port=args.port)
    print(f"{cfg.side} arm on {args.port or cfg.port}")
    which = [n for n in which if n in arm.names]
    viewer = None if args.no_viz else sy.Viewer(cfg.urdf)

    t0 = arm.ticks()
    q0 = {n: arm.q_of(n, t) for n, t in t0.items()}

    if args.save_home:
        rec = {"_note": "Home pose, rad (URDF joint values), recorded with demo_motion.py --save-home"}
        rec.update({n: round(arm.clamp_q(n, q), 4) for n, q in q0.items()})
        json.dump(rec, open(args.home, "w"), indent=4)
        print(f"Saved home -> {args.home}:")
        for n in arm.names:
            print(f"  {sy.short(n):7s} {rec[n]:+.3f}" + ("  (clamped into limits)" if abs(rec[n] - q0[n]) > 1e-3 else ""))
        arm.close()
        return
    print("\nStart pose:")
    pulled, refuse = [], []
    for n in arm.names:
        elo, ehi = arm.eeprom[n]
        note = ""
        lo, hi = arm.lim[n]
        if n in arm.soft and not (lo - 0.02 <= q0[n] <= hi + 0.02):
            note = (f"  <- outside its safe range {math.degrees(lo):+.0f}..{math.degrees(hi):+.0f} deg "
                    f"(cable / hard stop): move it back by hand first")
            refuse.append(n)
        elif not (elo <= t0[n] <= ehi):
            note = f"  <- outside motor limits {elo}..{ehi}: will be pulled slowly to the nearest one"
            pulled.append(n)
        elif abs(arm.clamp_q(n, q0[n]) - q0[n]) > 1e-3:
            note = "  <- outside URDF limits: first move brings it inside"
        print(f"  {sy.short(n):7s} ID {arm.id[n]}  tick {t0[n]:5d}  q {q0[n]:+.2f}{note}")

    home = None
    if not args.no_home:
        home = {k: float(v) for k, v in json.load(open(args.home)).items() if not k.startswith("_")}
        print(f"\nHome ({args.home}): " + ", ".join(f"{sy.short(k)}={v:+.2f}" for k, v in home.items()))
    if refuse:
        print("\nRefusing to move: " + ", ".join(sy.short(n) for n in refuse) + " started outside its safe range.\n"
              "For wrist roll a reading like this usually means it is past the encoder seam on the cable side;\n"
              "commanding it would wind the cable further. Turn it back toward camera-up by hand and rerun.")
        arm.close()
        return
    plan = build_plan(q0, arm.clamp_q, which, args.amp, args.grip_open, args.grip_closed, home)

    def show(q):
        if viewer:
            for n, v in q.items():
                viewer.set(n, v)
            viewer.display()

    if args.dry_run:
        print("\nDRY RUN: motors untouched. Plan (shown in MeshCat):")
        try:
            run(plan, args.speed, args.rate, lambda q: None, show, q0)
        finally:
            arm.close()
        return

    print(f"\nTorque limits: arm {args.torque}/1000, gripper {args.grip_torque}/1000; "
          f"speed <= {args.speed} rad/s, motor cap {args.goal_speed} ticks/s.")
    if pulled:
        print("On enable, these move by themselves to their motor limit:", [sy.short(n) for n in pulled])
    if not args.yes:
        input("Clear the area. Press Enter to enable torque and start (Ctrl-C to abort) ")

    enabled = False
    try:
        arm.enable(args.torque, args.grip_torque, args.goal_speed, args.acc)
        enabled = True
        time.sleep(0.5)
        # start the plan from where the motors actually are now (after any pull into limits)
        q_now = {n: arm.q_of(n, t) for n, t in arm.ticks().items()}
        def show_measured(_q):
            show({n: arm.q_of(n, t) for n, t in arm.last_meas.items()})
        run(plan, args.speed, args.rate, arm.command, show_measured, q_now)
        print("Done.")
    except RunawayError as e:
        print(f"\n!! RUNAWAY: {e}. Others holding.")
        try:
            input("Support the arm, then press Enter to release torque gently ")
        except KeyboardInterrupt:
            pass
    except KeyboardInterrupt:
        print("\nInterrupted: holding position.")
        if enabled:
            arm.hold()
            try:
                input("Support the arm if needed, then press Enter to release torque gently ")
            except KeyboardInterrupt:
                pass
    finally:
        if enabled:
            print("Releasing torque gently...")
            arm.soft_release()
            print("Torque off.")
        arm.close()


if __name__ == "__main__":
    main()
