#!/usr/bin/env python3
"""
bimanual_dance.py — a coordinated two-arm dance: both fingertips are planned together in one
frame (the left base's, calib/bimanual.json), and come within --gap of each other.

Moves: circles (mirrored), kiss (tips meet on the beat), seesaw, ball (tips stay close while circling
and sliding sideways together), heart (each draws one half), twist, wave (runs from the left arm
into the right), five (high five), bow.

    uv run python bimanual_dance.py --check    # plan + checks only, no hardware
    uv run python bimanual_dance.py --sim      # no hardware: animate in MeshCat, looping
    uv run python bimanual_dance.py            # real run (asks before enabling torque)

Checked before anything moves: IK error, joint limits (and motor limits on a real run), speed,
table clearance, staying over the table (not behind its back edge, not too far forward), each
arm against itself, and arm against arm. On a real run the moves from the start pose to home and
back are checked too, and the measured fingertip distance is watched all the time.
--gap 0.04 is there because hand touches and the camera calibration disagree by up to ~3 cm.
"""
import argparse
import json
import math
import time

import numpy as np
import pinocchio as pin
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

import so107_yubi as sy
import ik as ikm
from calibrate_bases import TOUCH
from bimanual_motion import Side, run_real
from demo_motion import RunawayError, staged, stage_groups
from ik_motion import check_traj, smooth, smoother

T_LR = pin.SE3(sy.base_transform())
WORLD = {"left": pin.SE3.Identity(), "right": T_LR}
MID = T_LR.translation / 2
E, F, U = np.array([-1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, 1.0])   # right, forward, up
D, F0, U0, YAW, PITCH = 0.10, 0.26, 0.25, math.radians(50), 0.0   # ready: tips +-D from the middle, forward, up, turned in
ORDER = ["ready", "circles", "kiss", "seesaw", "ball", "heart", "twist", "wave", "five", "bow", "home"]
MIN_Z, MIN_SELF = 0.12, 0.025
Y_FRONT, Y_BACK = -0.42, 0.14      # m, left base frame: clutter in front, table edge behind
IK_HZ = 25


def bell(x):
    return math.sin(math.pi * min(max(x, 0), 1)) ** 2


def moves(T, gap):
    """{name: (beats, f(beat) -> {side: (inward distance from the middle, sideways, forward, up, grip, roll)})}"""
    h = gap / 2

    def both(d=D, side=0.0, f=0.0, u=0.0, grip=0.0, roll=0.0):
        return {"left": [d, side, f, u, grip, roll], "right": [d, side, f, u, grip, roll]}

    def env(b, n, r=1.5):
        return smooth(b / r) * smooth((n - b) / r)

    def circles(b, n=8):
        e, w = env(b, n), 2 * math.pi * b / 4
        return both(d=D - 0.035 * e * math.sin(w), u=0.04 * e * (1 - math.cos(w)) - 0.02 * e)

    def kiss(b, n=8):
        k = math.sin(math.pi * b / 2) ** 2
        return both(d=D - (D - h) * k, f=0.02 * k, grip=0.0)

    def seesaw(b, n=8):
        e = env(b, n)
        o, v = both(d=D - (D - 0.05) * e), 0.045 * e * math.sin(2 * math.pi * b / 4)
        o["left"][3], o["right"][3] = v, -v
        return o

    def ball(b, n=16):
        k = smooth(b / 2) * smooth((n - b) / 2)
        x = min(max((b - 2) / 8, 0), 1)                          # two circles ...
        y = min(max((b - 10) / 4, 0), 1)                         # ... then slide to each side and back
        a = 2 * math.pi * 2 * smooth(x)
        return both(d=D - (D - h) * k, f=0.035 * math.sin(a), u=0.035 * (1 - math.cos(a)),
                    side=0.05 * math.sin(2 * math.pi * smooth(y)))

    def heart(b, n=14):
        k = 0.0032
        g = smooth(b / 2) * smooth((n - b) / 2)
        t = math.pi * smooth(min(max((b - 2) / 7, 0), 1))        # dip (0) -> bottom point (pi)
        back = smoother(min(max((b - 9) / 3, 0), 1))             # straight back up together
        hz = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t) - 5
        return both(d=D - (D - h) * g + k * 16 * math.sin(t) ** 3, u=k * hz * (1 - back) + 0.02 * g)

    def twist(b, n=8):
        k = smooth(b / 2) * smooth((n - b) / 2)
        o, r = both(d=D - (D - h - 0.01) * k, u=0.02 * k), 0.5 * k * math.sin(2 * math.pi * (b - 2) / 4)
        o["left"][5], o["right"][5] = r, -r
        return o

    def five(b, n=8):
        hit = bell((b % 4 - 2) / 2)
        pre = bell((b % 4) / 2)
        return both(d=D + 0.04 * pre - (D - h) * hit, u=0.03 * hit, grip=0.35 * pre)

    return {"circles": (8, circles), "kiss": (8, kiss), "seesaw": (8, seesaw), "ball": (16, ball),
            "heart": (14, heart), "twist": (8, twist), "five": (8, five)}


def joint_moves():
    """{name: (beats, f(beat, side) -> {short joint: offset rad})}, zero at both ends"""
    def wave(b, side, n=10):
        x = b - (0 if side == "left" else 2)                     # the right arm picks it up 2 beats later
        e = smooth(x / 1.5) * smooth((8 - x) / 1.5)
        w = 2 * math.pi * x / 4
        return {"lift": 0.10 * e * math.sin(w), "elbow": 0.18 * e * math.sin(w - 1.2),
                "w_flex": 0.25 * e * math.sin(w - 2.4)}

    def bow(b, side, n=8):
        s = bell(b / n)
        return {"lift": 0.3 * s, "elbow": -0.15 * s, "w_flex": -0.18 * s, "grip": 0.4 * s}
    return {"wave": (10, wave), "bow": (8, bow)}


class TipIK(ikm.IK):
    """Fingertip position first; orientation and posture only with the freedom that is left.
    Joints that reach a (slightly narrowed) limit are locked and the rest take over."""
    MARGIN = math.radians(6)

    def solve(self, target, q0, posture=None, iters=40, tol_p=1e-4, w_rot=0.25, w_post=0.15):
        m, d, q = self.model, self.data, np.array(q0, dtype=float)
        lo, hi = self.lo + self.MARGIN, self.hi - self.MARGIN
        qa = np.clip(q[self.qi], lo, hi)
        post = (qa if posture is None else np.asarray(posture)[self.qi]).copy()
        I = np.eye(len(qa))
        for k in range(iters):
            q[self.qi] = qa
            pin.computeJointJacobians(m, d, q)
            pin.updateFramePlacements(m, d)
            ep, er = self.error(target, d.oMf[self.fid])
            J = pin.getFrameJacobian(m, d, self.fid, pin.LOCAL_WORLD_ALIGNED)[:, self.vi]
            free = np.ones(len(qa), bool)
            for _ in range(len(qa)):
                Jp, Jr = J[:3] * free, J[3:] * free
                Jpi = Jp.T @ np.linalg.inv(Jp @ Jp.T + 1e-6 * np.eye(3))
                N = I - Jpi @ Jp
                # secondary: small steps toward the orientation and the ready posture
                sec = w_rot * Jr.T @ er + w_post * (post - qa) * free
                dq = Jpi @ ep + N @ sec
                bad = free & (((qa >= hi - 1e-9) & (dq > 0)) | ((qa <= lo + 1e-9) & (dq < 0)))
                if not bad.any():
                    break
                free &= ~bad
            n = np.linalg.norm(dq)
            qa = np.clip(qa + dq * min(1.0, 0.15 / max(n, 1e-9)), lo, hi)
            if n < 2e-4:
                break
        q[self.qi] = qa
        ep, er = self.error(target, self.fk(q))
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))


class Dancer(Side):
    def __init__(self, side, args):
        super().__init__(side, args)
        m = self.solver.model
        tip = m.frames[m.getFrameId(self.cfg.tip)]
        m.addFrame(pin.Frame("touch", tip.parentJoint, m.getFrameId(self.cfg.tip),
                             tip.placement * pin.SE3(np.eye(3), TOUCH), pin.FrameType.OP_FRAME))
        self.ik = TipIK(m, self.lim, "touch", self.cfg.arm_joints)
        self.dense = ikm.Clearance(m, self.clear.geom, max_pts=600)
        self.R0 = WORLD[side].rotation @ self.ik.fk(self.q_home).rotation
        self.sgn = -1 if side == "left" else 1

    def target(self, v):
        d, side, f, u, _, roll = v
        p = MID + (self.sgn * d + side) * E + (F0 + f) * F + (U0 + u) * U
        R = pin.exp3(self.sgn * YAW * U) @ pin.exp3(PITCH * E) @ self.R0 @ pin.exp3(np.array([0, 0, roll]))
        return WORLD[self.side].inverse() * pin.SE3(R, p)

    def tip(self, q):
        return WORLD[self.side].act(self.ik.fk(q).translation)

    def world_pts(self, q):
        c = self.dense
        pin.forwardKinematics(c.model, c.data, q)
        pin.updateGeometryPlacements(c.model, c.data, c.geom, c.gdata)
        P = np.vstack([v @ M.rotation.T + M.translation for (pj, v), M in zip(c.pts, c.gdata.oMg) if pj >= 2])
        return P @ WORLD[self.side].rotation.T + WORLD[self.side].translation

    def resample(self, qs, hz, seconds):
        n = int(round(seconds / self.dt)) + 1
        out = CubicSpline(np.linspace(0, seconds, len(qs)), qs, axis=0, bc_type="clamped")(np.linspace(0, seconds, n))
        return out

    def build(self, order):
        a, self.segs, problems = self.args, [], []
        T = 60.0 / a.bpm
        cart, jm = moves(T, a.gap), joint_moves()
        q, grip = self.q_home.copy(), self.cfg.grip
        gi, names = self.idx[grip], {sy.short(n): i for n, i in self.idx.items() if sy.joint_num(n)}
        rest = [D, 0, 0, 0, 0, 0]
        q_ready = self.q_home.copy()
        for _ in range(40):
            q_ready, ep, er = self.ik.solve(self.target(rest), q_ready)
        q_ready[gi] = a.grip
        print(f"  {self.side}: ready pose off by {ep * 1000:.1f} mm / {math.degrees(er):.0f} deg")
        for name in order:
            errs = None
            if name in ("ready", "home"):
                goal = q_ready if name == "ready" else self.q_home
                dur = max(1.5, float(np.abs(goal - q).max()) / 0.6)
                n = int(round(dur / self.dt)) + 1
                qs = np.array([q + smoother(x) * (goal - q) for x in np.linspace(0, 1, n)])
            elif name in cart:
                beats, f = cart[name]
                sec, k = beats * T, int(round(beats * T * IK_HZ)) + 1
                qs, errs, x = [], [], q.copy()
                for b in np.linspace(0, beats, k):
                    v = f(b)[self.side]
                    x, ep, er = self.ik.solve(self.target(v), x, posture=q_ready, iters=25)
                    y = x.copy()
                    y[gi] = a.grip + v[4]
                    qs.append(y)
                    errs.append((ep, er))
                qs = self.resample(np.array(qs), IK_HZ, sec)
            else:
                beats, f = jm[name]
                n = int(round(beats * T / self.dt)) + 1
                qs = np.tile(q, (n, 1))
                for i in range(n):
                    for j, v in f(i * self.dt / T, self.side).items():
                        qs[i, names[j]] += v
            q = qs[-1].copy()
            self.segs.append(dict(name=name, qs=qs, errs=errs))
        clamp = self.arm.clamp_q if self.arm else None
        for s in self.segs:
            rep, pr = check_traj(s["name"], s["qs"], self.dt, self.ik, self.clear, self.lim, a.max_vel, 4.0, clamp, s["errs"])
            if rep.get("ik_p", 0) > 6:
                pr.append(f"IK misses by {rep['ik_p']:.1f} mm")
            if rep["zmin"] < MIN_Z:
                pr.append(f"lowest point {rep['zmin'] * 100:.1f} cm")
            if rep["gap"] < MIN_SELF:
                pr.append(f"gripper within {rep['gap'] * 100:.1f} cm of its own base/upper arm")
            s["rep"] = rep
            problems += [f"{self.side} {s['name']}: {p}" for p in pr]
        return problems


def check_pair(sides, gap, every=0.15):
    """Arm against arm, over the table, per segment. Returns problems."""
    L, R = sides
    problems = []
    for a, b in zip(L.segs, R.segs):
        n = max(len(a["qs"]), len(b["qs"]))          # 'ready' and 'home' lengths can differ
        arm = tip = 9.0
        yf, yb = 9.0, -9.0
        for i in range(0, n, max(1, int(every * L.args.rate))):
            qa, qb = a["qs"][min(i, len(a["qs"]) - 1)], b["qs"][min(i, len(b["qs"]) - 1)]
            pa, pb = L.world_pts(qa), R.world_pts(qb)
            arm = min(arm, cKDTree(pa).query(pb)[0].min())
            tip = min(tip, np.linalg.norm(L.tip(qa) - R.tip(qb)))
            yf = min(yf, pa[:, 1].min(), pb[:, 1].min())
            yb = max(yb, pa[:, 1].max(), pb[:, 1].max())
        rl, rr = a["rep"], b["rep"]
        print(f"  {a['name']:8s} {(n - 1) * L.dt:5.1f} s  tips {tip * 1000:4.0f} mm  arm-arm {arm * 1000:4.0f} mm  "
              f"low {min(rl['zmin'], rr['zmin']) * 100:4.1f} cm  reach {-yf * 100:3.0f} cm  "
              f"fastest {max(v for r in (rl, rr) for k, v in r['peak'].items() if not k.endswith('7')):.2f} rad/s"
              + (f"  IK {max(rl['ik_p'], rr['ik_p']):.1f} mm" if "ik_p" in rl else ""))
        if arm < gap - 0.008:
            problems.append(f"{a['name']}: arms within {arm * 1000:.0f} mm of each other")
        if yf < Y_FRONT or yb > Y_BACK:
            problems.append(f"{a['name']}: leaves the area over the table (y {yf:.2f}..{yb:.2f} m)")
    return problems


def waypoints(sd, back):
    """The staged move start -> home (or back), as run_real does it: list of joint dicts."""
    if not back:
        return [w for _, w in staged(sd.q_start, sd.home, "")]
    out, cur = [], dict(sd.home)
    for group in reversed(stage_groups(sd.q_start)):
        for n in group:
            cur[n] = sd.arm.clamp_q(n, sd.q_start[n])
        out.append(dict(cur))
    return out


def check_start(sides):
    """Arms limp and resting where they are, and the moves to home and back are clear."""
    problems = []
    for sd in sides:
        on = [sy.short(n) for n in sd.arm.names if sd.arm.r1(sd.arm.id[n], sy.ADDR_TORQUE_ENABLE)]
        if on:
            problems.append(f"{sd.side}: torque already on ({on})")
    a = [sd.arm.ticks() for sd in sides]
    time.sleep(1.5)
    for sd, t0 in zip(sides, a):
        if max(abs(v - t0[n]) for n, v in sd.arm.ticks().items()) > 4:
            problems.append(f"{sd.side}: arm is being moved; let it rest first")
    rest_z = [None, None]
    def path(back):
        """(problems, sides that would press into the table) moving to home, or back"""
        probs, press = [], set()
        W = [waypoints(sd, back) for sd in sides]
        cur = [dict(sd.home if back else sd.q_start) for sd in sides]
        for k in range(max(map(len, W))):
            nxt = [w[k] if k < len(w) else c for w, c in zip(W, cur)]
            for x in np.linspace(0, 1, 9):
                P = []
                for i, (sd, c, t) in enumerate(zip(sides, cur, nxt)):
                    q = sd.solver.to_q({n: c[n] + x * (t[n] - c[n]) for n in c}, sd.q_home)
                    P.append(sd.world_pts(q))
                    over = P[-1][P[-1][:, 1] < 0.06]          # the part above the table
                    z = over[:, 2].min() if len(over) else 1.0
                    if rest_z[i] is None:
                        rest_z[i] = z                         # how low the arm already is where it rests
                    if z < min(0.0, rest_z[i]) - 0.008:
                        press.add(i)
                    if sd.clear.check(q)[1] < 0.012:
                        probs.append(f"{sd.side}: would hit itself on the way {'back' if back else 'to home'}")
                d = cKDTree(P[0]).query(P[1])[0].min()
                if d < 0.03:
                    probs.append(f"arms within {d * 1000:.0f} mm on the way {'back' if back else 'to home'}")
            cur = nxt
        return probs, press

    pr, press = path(False)
    problems += pr + [f"{sides[i].side}: would press into the table on the way to home" for i in press]
    for _ in range(8):                           # stop the return a little higher if it would press down
        pr, press = path(True)
        if not press:
            break
        for i in press:
            sd = sides[i]
            n = sd.cfg.joint(2)
            sd.q_start[n] += math.radians(2) * np.sign(sd.home[n] - sd.q_start[n])
    problems += pr + [f"{sides[i].side}: would press into the table on the way back" for i in press]
    return sorted(set(problems))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="no hardware: plan, check, animate in MeshCat")
    ap.add_argument("--check", action="store_true", help="no hardware: plan and check only")
    ap.add_argument("--gap", type=float, default=0.04, help="closest fingertip distance, m")
    ap.add_argument("--bpm", type=float, default=92.0)
    ap.add_argument("--moves", default=",".join(ORDER[1:-1]), help="subset, in order")
    ap.add_argument("--grip", type=float, default=-0.1, help="gripper angle between moves, rad (-0.113 = closed)")
    ap.add_argument("--max-vel", type=float, default=1.6)
    ap.add_argument("--speed", type=float, default=0.4, help="start <-> home, rad/s")
    ap.add_argument("--torque", type=int, default=700)
    ap.add_argument("--grip-torque", type=int, default=200)
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--no-comp", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    if args.gap < 0.015:
        raise SystemExit("--gap under 15 mm is below what the calibration supports")
    order = ["ready"] + [m.strip() for m in args.moves.split(",") if m.strip()] + ["home"]
    bad = [m for m in order if m not in ORDER]
    if bad:
        raise SystemExit(f"unknown moves {bad}; choose from {ORDER[1:-1]}")
    sides = [Dancer(s, args) for s in sy.SIDES]
    try:
        if not (args.sim or args.check):
            for s in sides:
                s.connect()
        problems = [p for s in sides for p in s.build(order)]
        problems += check_pair(sides, args.gap)
    except BaseException:
        for s in sides:
            s.finish("not run")
        raise
    if problems:
        print("Problems; not running:\n  " + "\n  ".join(problems))
        for s in sides:
            s.finish("not run")
        return
    print("Checks passed.")
    if args.check:
        return
    if args.sim:
        from bimanual_viz import Scene
        scene = Scene()
        if not args.no_open:
            scene.vis.open()
        names = {s.side: [n for n in s.idx if not n.endswith("_L")] for s in sides}
        try:
            while True:
                for k, seg in enumerate(sides[0].segs):
                    print(" ", seg["name"], flush=True)
                    n, t0 = max(len(s.segs[k]["qs"]) for s in sides), time.time()
                    while (i := int((time.time() - t0) * args.rate)) < n:
                        scene.show({s.side: {j: s.segs[k]["qs"][min(i, len(s.segs[k]["qs"]) - 1)][s.idx[j]]
                                             for j in names[s.side]} for s in sides})
                        time.sleep(0.03)
        except KeyboardInterrupt:
            return

    def guard():
        p = [s.tip(s.solver.to_q({n: s.arm.q_of(n, t) for n, t in s.arm.last_meas.items()}, s.q_home)) for s in sides]
        d = float(np.linalg.norm(p[0] - p[1]))
        if d < args.gap - 0.02:
            raise RunawayError(f"fingertips {d * 1000:.0f} mm apart, planned at least {args.gap * 1000:.0f}")
    run_real(sides, args, preflight=lambda: check_start(sides), guard=guard)


if __name__ == "__main__":
    main()
