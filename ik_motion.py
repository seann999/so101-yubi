#!/usr/bin/env python3
"""
ik_motion.py — structured end-effector motion (IK) and a dance, for the SO107 + YUBI arm.

Routines (pick with --routine, comma-separated, in order; default "shapes,dance"):
  shapes   the gripper tip (<arm>_gripper_tip) traces shapes around the home tip position
           with the gripper orientation held fixed, solved with IK:
             square  8 cm, upright, facing forward (stops at each corner)
             circle  5 cm radius, horizontal, twice round
             eight   figure-eight, upright
             heart   upright
             depth   forward/back and up/down lines
             pivot   tip held still while the gripper tilts, yaws, rolls and sweeps a cone
           (or name single shapes: --routine square,pivot)
  dance    joint-space choreography to a beat (--bpm): bob, sway, nod, gripper claps,
           wave, wrist twirl, a bow.

Everything is planned up front and checked before anything moves:
  - IK error per sample (refuses if the tip misses by more than --max-ik-err mm),
  - joint limits (URDF narrowed by the calibration soft limits, wrist roll -70..+150 deg)
    and the motors' EEPROM limits (real runs),
  - joint speed: shapes are slowed down until no joint exceeds --max-vel; the dance
    refuses (lower --bpm) if it would,
  - table clearance (lowest point of the moving links >= --min-z) and the gap between the
    wrist/gripper and the base/shoulder/upper arm (>= --min-gap).

    uv run python ik_motion.py --arm left --sim         # no hardware at all: plan + check + animate in MeshCat
    uv run python ik_motion.py --arm left --sim --routine dance --bpm 70
    uv run python ik_motion.py --arm left --check       # plan + check only, print the report
    uv run python ik_motion.py --arm left               # real run (asks before enabling torque)
    uv run python ik_motion.py --arm left --routine circle,pivot --scale 0.5

Real runs use demo_motion.py's Arm: staged move start -> home, the routine streamed at
--rate Hz (time-indexed, so the tempo holds), back to home, staged back to start, then a
soft torque release. Same runaway watchdog; Ctrl-C holds and then releases gently.
Every real run is recorded to runs/<time>_ik_motion_<arm>/ (see runlog.py: meta.json, events.jsonl,
samples.csv with plan / command / measured per joint), and the report gives the tracking
error vs the plan per segment, in joint ticks and as tip error in mm.

Tracking compensation (calib/<arm>/tracking.json, made by fit_tracking.py from a recorded run):
each joint is commanded `lag` seconds ahead of the plan (the motors run ~100 ms behind),
plus a constant `bias` (gravity sag) and a `fric` step in the direction of motion (stiction
at reversals), in ticks. The watchdog then compares against the plan itself; without
compensation it compares against the plan DEFAULT_LAG ago. --no-comp sends the plan as is.
"""
import argparse
import json
import math
import time

import numpy as np
import pinocchio as pin

import so107_yubi as sy
import ik as ikm
import runlog
from demo_motion import Arm, RunawayError, staged, stage_groups, run as run_waypoints, is_grip, K

SHAPES = ["square", "circle", "eight", "heart", "depth", "pivot"]
X, Y, Z = np.eye(3)
FWD = -Y   # the arm points along -y at home
DEFAULT_LAG = 0.12  # s: measured motor lag without compensation (watchdog expectation)


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * u)


def smoother(u):
    """Quintic: zero speed and acceleration at both ends."""
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


# ---------------------------------------------------------------- Cartesian shapes
# Each shape: (duration s, f(u) -> (dp world m, rotvec world rad)), u in [0, 1].
# Paths start and end at (0, 0) offset so shapes chain through the home tip pose.

def polyline(points, seconds_per_edge):
    pts = [np.zeros(3)] + [np.asarray(p, float) for p in points] + [np.zeros(3)]
    n = len(pts) - 1

    def f(u):
        x = min(u * n, n - 1e-9)
        i = int(x)
        a = smoother(x - i)
        return pts[i] + a * (pts[i + 1] - pts[i]), np.zeros(3)
    return n * seconds_per_edge, f


def closed_curve(curve, loops, seconds_per_loop, lead_in=1.2):
    """curve(theta) -> offset, with curve(0) possibly != 0: a smooth lead-in from the centre to
    curve(0), `loops` times round with eased start/stop, and a lead-out back to the centre."""
    total = lead_in * 2 + loops * seconds_per_loop
    a_in, a_out = lead_in / total, 1 - lead_in / total
    p0 = curve(0.0)

    def f(u):
        if u < a_in:
            return smoother(u / a_in) * p0, np.zeros(3)
        if u > a_out:
            return (1 - smoother((u - a_out) / (1 - a_out))) * p0, np.zeros(3)
        s = (u - a_in) / (a_out - a_in)
        return curve(2 * math.pi * loops * smooth(s)), np.zeros(3)
    return total, f


def shape(name, scale):
    s = scale
    if name == "square":
        a = 0.04 * s
        return polyline([(-a, 0, 0), (-a, 0, a), (a, 0, a), (a, 0, -a), (-a, 0, -a), (-a, 0, 0)], 1.4)
    if name == "circle":
        r = 0.05 * s
        return closed_curve(lambda t: r * (math.cos(t) * X + math.sin(t) * FWD), 2, 4.0)
    if name == "eight":
        a = 0.06 * s
        return closed_curve(lambda t: a * (math.sin(t) * X + math.sin(t) * math.cos(t) * Z), 2, 5.0, lead_in=0.5)
    if name == "heart":
        k = 0.0035 * s   # classic heart curve is ~32 x 29 units -> ~11 x 10 cm at scale 1

        def heart(t):
            hx = 16 * math.sin(t) ** 3
            hz = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
            return k * (hx * X + (hz - 5) * Z)   # t = 0 is the dip at the top, put at the home tip
        return closed_curve(heart, 1, 7.0)
    if name == "depth":
        d = 0.06 * s
        return polyline([d * FWD, -d * FWD, (0, 0, 0), (0, 0, d), (0, 0, -d)], 1.5)
    if name == "pivot":
        a = 0.35 * min(s, 1.5)   # tilt angle, rad
        legs = [(1.6, X, a), (1.6, X, -a), (1.6, Z, a), (1.6, Z, -a)]
        cone_t = 6.0

        def f(u, total=sum(l[0] * 2 for l in legs) + cone_t + 2.0):
            t = u * total
            for dur, axis, ang in legs:          # out to +-ang and back, per axis
                if t < 2 * dur:
                    v = smoother(t / dur) if t < dur else 1 - smoother(t / dur - 1)
                    return np.zeros(3), v * ang * axis
                t -= 2 * dur
            # cone: ease into a tilt of a/1.5 along X, sweep it round about Z, ease out
            b = a / 1.5
            if t < 1.0:
                return np.zeros(3), smoother(t) * b * X
            t -= 1.0
            if t < cone_t:
                th = 2 * math.pi * smooth(t / cone_t)
                return np.zeros(3), b * (math.cos(th) * X + math.sin(th) * FWD)
            t -= cone_t
            return np.zeros(3), (1 - smoother(t)) * b * X
        return sum(l[0] * 2 for l in legs) + cone_t + 2.0, f
    raise ValueError(name)


def plan_shape(solver, name, q_home, scale, dt, max_vel, posture):
    """IK-solve a shape, stretching time until the peak joint speed is under max_vel."""
    M0 = solver.fk(q_home)
    dur, f = shape(name, scale)
    us = np.linspace(0, 1, 400)
    # IK on a fixed fine grid first (time-independent), then resample in time
    q, qs, errs, targets = q_home.copy(), [], [], []
    for u in us:
        dp, rv = f(u)
        T = pin.SE3(pin.exp3(rv) @ M0.rotation, M0.translation + dp)
        q, ep, er = solver.solve(T, q, posture=posture)
        qs.append(q.copy())
        errs.append((ep, er))
        targets.append(T.translation.copy())
    qs = np.array(qs)
    dq_du = np.abs(np.diff(qs[:, solver.qi], axis=0)).max(axis=0) / (us[1] - us[0])
    # with time scaling u = t/dur, joint speed = dq/du / dur
    dur = max(dur, float(dq_du.max()) / max_vel)
    n = max(2, int(round(dur / dt)) + 1)
    ts = np.linspace(0, 1, n)
    out = np.array([np.interp(ts, us, qs[:, i]) for i in range(qs.shape[1])]).T
    return out, dur, errs, np.array(targets)


# ---------------------------------------------------------------- dance (joint space)

def dance(q_home, idx, bpm, dt, amp=1.0):
    """Returns (q array [n, nq], beat period, list of (t_start, name)) for the choreography."""
    T = 60.0 / bpm
    w = 2 * math.pi / T
    j = {sy.short(n): idx[n] for n in idx if sy.joint_num(n)}
    A = amp

    def pulse(t, period, width=0.5):
        """0..1 bump at the start of each period (for claps): eased up and down."""
        ph = (t % period) / period
        return math.sin(math.pi * ph / width) ** 2 if ph < width else 0.0

    # each move: (bars of 4 beats, name, fn(t_local) -> {short joint: offset rad})
    moves = [
        (2, "bob",    lambda t: {"lift": 0.1 * A * math.sin(w * t), "elbow": -0.2 * A * math.sin(w * t),
                                 "w_flex": 0.1 * A * math.sin(w * t)}),
        (2, "sway",   lambda t: {"pan": 0.35 * A * math.sin(w * t / 2), "f_roll": -0.25 * A * math.sin(w * t / 2),
                                 "lift": 0.06 * A * math.sin(w * t)}),
        (2, "nod+clap", lambda t: {"w_flex": 0.2 * A * math.sin(w * t), "grip": 0.4 * pulse(t, T)}),
        (2, "wave",   lambda t: {"lift": 0.12 * A * math.sin(w * t / 2), "elbow": 0.2 * A * math.sin(w * t / 2 - 1.2),
                                 "w_flex": 0.3 * A * math.sin(w * t / 2 - 2.4), "pan": 0.2 * A * math.sin(w * t / 4)}),
        (2, "twirl",  lambda t: {"w_roll": 2.0 * smooth(min(t / (4 * T), 1)) - 2.0 * smooth(max(t / (4 * T) - 1, 0)),
                                 "f_roll": 0.2 * A * math.sin(w * t / 2), "grip": 0.3 * pulse(t, T)}),
        (2, "groove", lambda t: {"pan": 0.3 * A * math.sin(w * t / 2), "lift": 0.1 * A * math.sin(w * t),
                                 "elbow": -0.18 * A * math.sin(w * t), "w_flex": 0.08 * A * math.sin(w * t) + 0.2 * A * math.sin(w * t / 2),
                                 "w_roll": 0.4 * A * math.sin(w * t / 2), "grip": 0.35 * pulse(t, T)}),
        (2, "bow",    lambda t: (lambda s: {"lift": 0.25 * s, "elbow": -0.15 * s, "w_flex": -0.5 * s,
                                            "grip": 0.4 * s})(math.sin(math.pi * min(max(t, 0) / (8 * T), 1)) ** 2)),
    ]
    starts, t0 = [], 0.0
    for bars, name, fn in moves:
        starts.append((t0, bars * 4 * T, name, fn))
        t0 += bars * 4 * T
    ramp = T   # crossfade length
    n = int(round(t0 / dt)) + 1
    out = np.tile(q_home, (n, 1))
    for i in range(n):
        t = i * dt
        for ts, dur, name, fn in starts:
            if ts - ramp <= t <= ts + dur + ramp:
                env = smooth((t - ts + ramp) / (2 * ramp)) * (1 - smooth((t - ts - dur + ramp) / (2 * ramp)))
                if env <= 0:
                    continue
                # moves are evaluated before their start too (inside the crossfade), so a move
                # that starts mid-swing fades in smoothly instead of kinking
                for k, v in fn(t - ts).items():
                    out[i, j[k]] += env * v
    # overall fade in/out from home over the first/last beat
    for i in range(n):
        t = i * dt
        e = smooth(t / T) * smooth((t0 - t) / T)
        out[i] = q_home + e * (out[i] - q_home)
    return out, T, [(ts, name) for ts, _, name, _ in starts]


# ---------------------------------------------------------------- checks

def check_traj(name, qs, dt, solver, clear, lim_q, max_vel, grip_vel, clamp_fn=None, errs=None, every=0.25):
    """Returns (report dict, list of problems)."""
    probs = []
    idx = sy.q_index(solver.model)
    names = [n for n in idx if not n.endswith("_L")]
    vel = np.abs(np.diff(qs, axis=0)) / dt if len(qs) > 1 else np.zeros_like(qs)
    peak = {n: float(vel[:, idx[n]].max()) for n in names}
    acc = np.abs(np.diff(qs, 2, axis=0)) / dt ** 2 if len(qs) > 2 else np.zeros_like(qs)
    peak_acc = {n: float(acc[:, idx[n]].max()) for n in names}
    for n in names:
        lo, hi = lim_q[n]
        a, b = qs[:, idx[n]].min(), qs[:, idx[n]].max()
        if a < lo - 1e-3 or b > hi + 1e-3:
            probs.append(f"{sy.short(n)} leaves its limits ({a:+.2f}..{b:+.2f} vs {lo:+.2f}..{hi:+.2f} rad)")
        cap, flag = (grip_vel, "--grip-max-vel") if is_grip(n) else (max_vel, "the speed cap")
        if peak[n] > cap * 1.02:
            probs.append(f"{sy.short(n)} peak speed {peak[n]:.2f} rad/s > {flag} {cap}")
    if clamp_fn:
        for n in names:
            d = max(abs(clamp_fn(n, v) - v) for v in qs[:: max(1, len(qs) // 200), idx[n]])
            if d > 0.02:
                probs.append(f"{sy.short(n)} hits the motor's EEPROM limit (off by {math.degrees(d):.0f} deg)")
    step = max(1, int(every / dt))
    zs, gaps = zip(*(clear.check(q) for q in qs[::step]))
    rep = {"name": name, "dur": (len(qs) - 1) * dt, "zmin": min(zs), "gap": min(gaps), "peak": peak, "acc": peak_acc}
    if errs:
        rep["ik_p"] = max(e[0] for e in errs) * 1000
        rep["ik_r"] = math.degrees(max(e[1] for e in errs))
    return rep, probs


# ---------------------------------------------------------------- viewer extras

def draw_path(viewer, key, pts, color=0xff6600):
    if viewer is None or pts is None or len(pts) < 2:
        return
    import meshcat.geometry as g
    viewer.viz.viewer["paths"][key].set_object(
        g.Line(g.PointsGeometry(np.asarray(pts, dtype=np.float32).T), g.LineBasicMaterial(color=color, linewidth=2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sy.add_arm_arg(ap)
    ap.add_argument("--port", default=None, help="default: the arm's port in arms.json")
    ap.add_argument("--calib", default=None, help="default: calib/<arm>/calib.json")
    ap.add_argument("--home", default=None, help="default: calib/<arm>/home.json")
    ap.add_argument("--routine", default="shapes,dance", help="shapes, dance, or shape names: " + ",".join(SHAPES))
    ap.add_argument("--sim", action="store_true", help="no hardware: plan, check and animate in MeshCat")
    ap.add_argument("--check", action="store_true", help="no hardware: plan and print the checks only")
    ap.add_argument("--no-viz", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0, help="shape size factor")
    ap.add_argument("--bpm", type=float, default=60.0, help="dance tempo")
    ap.add_argument("--dance-amp", type=float, default=1.0, help="dance amplitude factor")
    ap.add_argument("--max-vel", type=float, default=1.5, help="joint speed cap for the shapes, rad/s")
    ap.add_argument("--dance-max-vel", type=float, default=1.6, help="joint speed cap for the dance, rad/s")
    ap.add_argument("--grip-max-vel", type=float, default=4.0, help="gripper speed cap, rad/s")
    ap.add_argument("--max-ik-err", type=float, default=2.0, help="mm")
    ap.add_argument("--min-z", type=float, default=0.04, help="m above the base plane for the moving links")
    ap.add_argument("--min-gap", type=float, default=0.02, help="m between wrist/gripper and base/shoulder/upper arm")
    ap.add_argument("--speed", type=float, default=0.5, help="joint speed for the staged moves to/from home, rad/s")
    ap.add_argument("--torque", type=int, default=800)
    ap.add_argument("--grip-torque", type=int, default=250)
    ap.add_argument("--goal-speed", type=int, default=0, help="arm motor speed cap ticks/s (0 = 1.3 x the plan's fastest arm joint)")
    ap.add_argument("--acc", type=int, default=0, help="motor acceleration, x100 ticks/s^2 (0 = 1.5 x the plan's peak, max 254)")
    ap.add_argument("--rate", type=float, default=100.0, help="control rate, Hz (sync read/write: ~2 ms per cycle)")
    ap.add_argument("--comp", default=None,
                    help="default calib/<arm>/tracking.json: tracking compensation from fit_tracking.py (lead, bias, friction per joint)")
    ap.add_argument("--no-comp", action="store_true", help="send the plan as is")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    dt = 1.0 / args.rate

    cfg = sy.arm_config(args.arm)
    args.calib = args.calib or str(cfg.calib)
    args.home = args.home or str(cfg.home)
    args.comp = args.comp or str(cfg.tracking)
    ARM, GRIP = cfg.arm_joints, cfg.grip
    joints = sy.urdf_joints(cfg.urdf)
    calib = sy.load_calib(args.calib, cfg.prefix)
    lim = {n: sy.soft_limits(calib[n], lo, hi) for n, lo, hi in joints if n in calib}
    model, _, collision = sy.load_model(cfg.urdf)
    solver = ikm.IK(model, lim, cfg.tip, cfg.arm_joints)
    clear = ikm.Clearance(model, collision)
    idx = sy.q_index(model)
    home = {k: float(v) for k, v in json.load(open(args.home)).items() if not k.startswith("_")}
    q_home = solver.to_q(home)

    arm = None
    if not (args.sim or args.check):
        arm = Arm(cfg, calib, joints, port=args.port)
        print(f"{cfg.side} arm on {args.port or cfg.port}")
        missing = [sy.short(n) for n in ARM + [GRIP] if n not in arm.names]
        if missing:
            raise SystemExit(f"not found on the bus: {missing}")

    # ---- plan
    routines = []
    for r in [s.strip() for s in args.routine.split(",") if s.strip()]:
        routines += SHAPES if r == "shapes" else [r]
    segs, problems = [], []
    print(f"Planning {routines} for the {cfg.side} arm (tip = {cfg.tip}, home tip at "
          f"{np.round(solver.fk(q_home).translation * 100, 1)} cm)")
    for r in routines:
        t = time.time()
        if r == "dance":
            qs, beat, marks = dance(q_home, idx, args.bpm, dt, args.dance_amp)
            rep, pr = check_traj("dance", qs, dt, solver, clear, lim, args.dance_max_vel, args.grip_max_vel, arm and arm.clamp_q)
            if any("peak speed" in p for p in pr):
                pr.append(f"dance too fast: lower --bpm or --dance-amp (or raise --dance-max-vel {args.dance_max_vel})")
            path = [solver.fk(q).translation for q in qs[::4]]
            segs.append(dict(name="dance", qs=qs, path=path, marks=marks))
        elif r in SHAPES:
            qs, dur, errs, path = plan_shape(solver, r, q_home, args.scale, dt, args.max_vel, q_home)
            rep, pr = check_traj(r, qs, dt, solver, clear, lim, args.max_vel, args.grip_max_vel, arm and arm.clamp_q, errs)
            if rep["ik_p"] > args.max_ik_err:
                pr.append(f"IK misses by up to {rep['ik_p']:.1f} mm (out of reach or at a limit): try --scale smaller")
            segs.append(dict(name=r, qs=qs, path=path, marks=[]))
        else:
            raise SystemExit(f"unknown routine {r!r}")
        if rep["zmin"] < args.min_z:
            pr.append(f"lowest point {rep['zmin'] * 100:.1f} cm above the base plane < --min-z {args.min_z * 100:.0f} cm")
        if rep["gap"] < args.min_gap:
            pr.append(f"gripper comes within {rep['gap'] * 100:.1f} cm of the base/upper arm < --min-gap")
        segs[-1]["rep"] = rep
        arm_peak = {n: v for n, v in rep["peak"].items() if n != GRIP}
        fast = max(arm_peak, key=arm_peak.get)
        ikinfo = f"  IK err {rep['ik_p']:.2f} mm / {rep['ik_r']:.2f} deg" if "ik_p" in rep else ""
        print(f"  {r:7s} {rep['dur']:5.1f} s  low {rep['zmin'] * 100:4.1f} cm  gap {rep['gap'] * 100:4.1f} cm  "
              f"fastest {sy.short(fast)} {rep['peak'][fast]:.2f} rad/s{ikinfo}  ({time.time() - t:.1f} s to plan)")
        for p in pr:
            print(f"     !! {p}")
        problems += [f"{r}: {p}" for p in pr]
    total = sum(s["rep"]["dur"] for s in segs)
    print(f"Total {total:.0f} s of motion.")
    if problems:
        print("\nPlan has problems; not running it:\n  " + "\n  ".join(problems))
        if arm:
            arm.close()
        return
    if args.check:
        return

    viewer = None if args.no_viz else sy.Viewer(cfg.urdf)
    if viewer:
        for s in segs:
            draw_path(viewer, s["name"], s["path"], 0xff00aa if s["name"] == "dance" else 0xff6600)

    last_show = [0.0]

    def show(q):
        """MeshCat at <= 25 Hz so drawing never holds up the control loop."""
        if viewer and time.time() - last_show[0] > 0.04:
            last_show[0] = time.time()
            viewer.display(q)

    def stream(seg, send):
        """Time-indexed playback: send(i, t) for the sample due now (skips samples if the bus is slow)."""
        qs = seg["qs"]
        marks = list(seg["marks"])
        t0 = time.time()
        while True:
            t = time.time() - t0
            i = int(t / dt)
            if i >= len(qs):
                break
            while marks and t >= marks[0][0]:
                name = marks.pop(0)[1]
                print(f"    - {name}", flush=True)
                if rl:
                    rl.event("move", name=name)
            send(i, t)
            time.sleep(max(0.0, t0 + (i + 1) * dt - time.time()))
        send(len(qs) - 1, t)

    rl = None
    if arm is None:
        print("\nSIM: animating in MeshCat (Ctrl-C to stop).")
        try:
            for s in segs:
                print(f"  {s['name']}", flush=True)
                stream(s, lambda i, t, qs=s["qs"]: show(qs[i]))
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        return

    # ---- real run
    names = arm.names
    t_start = arm.ticks()
    q_start = {n: arm.q_of(n, t) for n, t in t_start.items()}
    for n in arm.soft:
        lo, hi = arm.lim[n]
        if not (lo - 0.02 <= q_start[n] <= hi + 0.02):
            print(f"{sy.short(n)} starts outside its safe range ({math.degrees(q_start[n]):+.0f} deg): "
                  f"turn it back by hand first.")
            arm.close()
            return
    pulled = [sy.short(n) for n in names if not (arm.eeprom[n][0] <= t_start[n] <= arm.eeprom[n][1])]
    v_arm = max(max(v for n, v in s["rep"]["peak"].items() if n != GRIP) for s in segs)
    v_arm = max(v_arm, args.speed)
    v_grip = max(s["rep"]["peak"][GRIP] for s in segs)
    a_peak = max(max(v for n, v in s["rep"]["acc"].items() if n != GRIP) for s in segs)
    a_grip = max(s["rep"]["acc"][GRIP] for s in segs)
    goal_speed = args.goal_speed or int(1.3 * v_arm * K)
    grip_speed = max(goal_speed, int(1.3 * v_grip * K))
    acc = args.acc or min(254, max(20, int(math.ceil(1.5 * a_peak * K / 100))))
    grip_acc = args.acc or min(254, max(20, int(math.ceil(1.5 * a_grip * K / 100))))

    comp = {} if args.no_comp else load_comp(args.comp, ARM + [GRIP])
    if comp:
        print(f"\nTracking compensation ({args.comp}): " + ", ".join(
            f"{sy.short(n)} lead {c['lag'] * 1000:.0f} ms bias {c['bias']:+.0f} fric {c['fric']:.0f}"
            for n, c in comp.items()))
        # the motor cap must not clip the lead commands
        goal_speed = max(goal_speed, int(1.6 * v_arm * K))
    else:
        print(f"\nNo tracking compensation (run fit_tracking.py --arm {cfg.side} on a recorded run to make {args.comp}).")
    print(f"Torque limits: arm {args.torque}/1000, gripper {args.grip_torque}/1000. Fastest planned arm joint "
          f"{v_arm:.2f} rad/s -> motor cap {goal_speed} ticks/s (gripper {grip_speed}), acceleration {acc} (gripper {grip_acc}).")
    if pulled:
        print("On enable, these move by themselves to their motor limit:", pulled)
    if not args.yes:
        input("Clear the area. Press Enter to enable torque and start (Ctrl-C to abort) ")

    rl = runlog.RunLog("ik_motion", names, arm=cfg.side, meta={
        "args": vars(args), "calib": calib, "home": home, "comp": comp, "rate": args.rate,
        "motor_settings": {"torque": args.torque, "grip_torque": args.grip_torque, "goal_speed": goal_speed,
                           "grip_speed": grip_speed, "acc": acc, "grip_acc": grip_acc},
        "plan": [{"name": s["name"], "dur": s["rep"]["dur"], "peak_vel": s["rep"]["peak"]} for s in segs],
        "motors_start": motor_status(arm), "start_q": q_start})
    print(f"Recording -> {rl.dir}")
    seg_name = ["start"]
    rows = {}

    def meas_q():
        return {n: arm.q_of(n, t) for n, t in arm.last_meas.items()}

    def lead_cmd(qs, i):
        """Command for sample i: each joint's plan `lag` ahead, plus bias and friction (ticks)."""
        out, plan = {}, {}
        for n in names:
            col = qs[:, idx[n]]
            plan[n] = float(col[i])
            c = comp.get(n)
            if not c:
                out[n] = plan[n]
                continue
            x = min(i + c["lag"] / dt, len(col) - 1)
            q = float(np.interp(x, np.arange(len(col)), col))
            v = float(np.interp(x, np.arange(len(col) - 1) + 0.5, np.diff(col) / dt)) if len(col) > 1 else 0.0
            out[n] = q + (c["bias"] + c["fric"] * math.tanh(v / c.get("v0", 0.05))) / K
        return out, plan

    def expect_of(qs, i):
        """Where each joint should be now: the plan if it is compensated, else the plan DEFAULT_LAG ago."""
        j = max(0.0, i - DEFAULT_LAG / dt)
        return {n: float(qs[i, idx[n]]) if n in comp else float(np.interp(j, np.arange(len(qs)), qs[:, idx[n]]))
                for n in names}

    def send_seg(qs):
        def f(i, t):
            cmd, plan = lead_cmd(qs, i)
            arm.command(cmd, expect=expect_of(qs, i))
            m = meas_q()
            rl.sample(seg_name[0], t, plan, cmd, m)
            rows.setdefault(seg_name[0], []).append((plan, m))
            show(solver.to_q(m, q_home))
        return f

    t_wp = [time.time()]

    def send_static(qd):
        """Staged moves: plan as given, bias added (no lead: these are slow)."""
        cmd = {n: v + comp.get(n, {}).get("bias", 0.0) / K for n, v in qd.items()}
        arm.command(cmd, expect=qd)
        rl.sample(seg_name[0], time.time() - t_wp[0], qd, cmd, meas_q())

    def show_meas(_q):
        show(solver.to_q(meas_q(), q_home))

    enabled, status = False, "aborted"
    try:
        arm.enable(args.torque, args.grip_torque, goal_speed, acc)
        enabled = True
        arm.w2(arm.id[GRIP], 46, grip_speed)  # Goal_Speed (RAM), restored by soft_release
        arm.w1(arm.id[GRIP], 41, grip_acc)    # Acceleration (RAM), likewise
        rl.event("enabled")
        time.sleep(0.5)
        q_now = {n: arm.q_of(n, t) for n, t in arm.ticks().items()}
        print("To home:")
        seg_name[0], t_wp[0] = "to_home", time.time()
        rl.event("segment", name="to_home")
        run_waypoints(staged(q_now, home, "to home"), args.speed, args.rate, send_static, show_meas, q_now)
        for s in segs:
            print(f"  {s['name']}", flush=True)
            seg_name[0] = s["name"]
            rl.event("segment", name=s["name"])
            stream(s, send_seg(s["qs"]))
            time.sleep(0.4)
        q_now = {n: arm.q_of(n, t) for n, t in arm.ticks().items()}
        back, cur = [], dict(q_now)
        for group in reversed(stage_groups(q_start)):
            moved = [n for n in group if abs(q_start[n] - cur[n]) > 1e-3]
            if moved:
                for n in moved:
                    cur[n] = arm.clamp_q(n, q_start[n])
                back.append((f"to start: {'+'.join(sy.short(n) for n in moved)}", dict(cur)))
        print("Back to start:")
        seg_name[0], t_wp[0] = "to_start", time.time()
        rl.event("segment", name="to_start")
        run_waypoints(back, args.speed, args.rate, send_static, show_meas, q_now)
        status = "done"
        print("Done.")
    except RunawayError as e:
        status = f"runaway: {e}"
        rl.event("runaway", segment=seg_name[0], message=str(e), last_meas=dict(arm.last_meas),
                 last_goal=dict(arm.goal))
        print(f"\n!! RUNAWAY: {e}. Others holding.")
        try:
            input("Support the arm, then press Enter to release torque gently ")
        except KeyboardInterrupt:
            pass
    except KeyboardInterrupt:
        status = "interrupted"
        rl.event("interrupted", segment=seg_name[0])
        print("\nInterrupted: holding position.")
        if enabled:
            arm.hold()
            try:
                input("Support the arm if needed, then press Enter to release torque gently ")
            except KeyboardInterrupt:
                pass
    except Exception as e:
        status = f"error: {e!r}"
        rl.event("error", segment=seg_name[0], message=repr(e))
        raise
    finally:
        if enabled:
            print("Releasing torque gently...")
            arm.soft_release()
            print("Torque off.")
        try:
            end_status = motor_status(arm)
        except Exception:
            end_status = None
        arm.close()
        stats = {}
        for name, rr in rows.items():
            terr = [max(abs(p[n] - m[n]) for n in ARM) * K for p, m in rr]
            perr = [np.linalg.norm(solver.fk(solver.to_q(p, q_home)).translation
                                   - solver.fk(solver.to_q(m, q_home)).translation) * 1000 for p, m in rr]
            stats[name] = dict(joint_mean=float(np.mean(terr)), joint_max=float(np.max(terr)),
                               tip_mean=float(np.mean(perr)), tip_max=float(np.max(perr)))
        rl.close(status=status, motors_end=end_status, tracking=stats, sync_read_failures=arm.sync_fail)
        if stats:
            print(f"\nTracking vs plan (recorded in {rl.dir}):")
            print(f"  {'segment':8s} {'joint err ticks':>16s}   {'tip err mm':>12s}")
            for name, st in stats.items():
                print(f"  {name:8s} mean {st['joint_mean']:5.1f} max {st['joint_max']:5.1f}   "
                      f"mean {st['tip_mean']:5.1f} max {st['tip_max']:5.1f}")
        print(f"Fit compensation from it:  uv run python fit_tracking.py --arm {cfg.side} {rl.dir}")


def load_comp(path, names):
    try:
        raw = json.load(open(path))
    except FileNotFoundError:
        return {}
    return {n: c for n, c in raw.items() if not n.startswith("_") and n in names}


def motor_status(arm):
    """Voltage (V), temperature (C) and position gains (P/D/I) of every motor."""
    return {sy.short(n): {"V": arm.r1(arm.id[n], 62) / 10.0, "C": arm.r1(arm.id[n], 63),
                                "P": arm.r1(arm.id[n], 21), "D": arm.r1(arm.id[n], 22), "I": arm.r1(arm.id[n], 23)}
            for n in arm.names}


if __name__ == "__main__":
    main()
