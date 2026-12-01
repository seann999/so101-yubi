#!/usr/bin/env python3
"""
bimanual_motion.py — both arms run ik_motion.py's routines at the same time (same motion, in step).

Planning, checks, staged moves, watchdog and recording are ik_motion.py's / demo_motion.py's,
once per arm; one control loop sends both arms the same sample each cycle (the two buses in
parallel). A runaway, bus error or Ctrl-C/SIGTERM on either arm holds both, then releases both
gently. It does NOT check the arms against each other: the base spacing isn't in the repo.

    uv run python bimanual_motion.py --check     # plan + checks, no hardware
    uv run python bimanual_motion.py             # real run (asks before enabling torque)
"""
import argparse
import json
import math
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import so107_yubi as sy
import ik as ikm
import runlog
from demo_motion import Arm, RunawayError, staged, stage_groups, K, smooth
from ik_motion import (SHAPES, DEFAULT_LAG, plan_shape, dance, check_traj, load_comp, motor_status)

MIN_Z, MIN_GAP, MAX_IK_MM = 0.04, 0.02, 2.0   # ik_motion.py's defaults


class Side:
    def __init__(self, side, args):
        self.args, self.dt, self.side = args, 1.0 / args.rate, side
        self.cfg = cfg = sy.arm_config(side)
        self.joints = sy.urdf_joints(cfg.urdf)
        self.calib = sy.load_calib(cfg.calib, cfg.prefix)
        self.lim = {n: sy.soft_limits(self.calib[n], lo, hi) for n, lo, hi in self.joints if n in self.calib}
        model, _, collision = sy.load_model(cfg.urdf)
        self.solver = ikm.IK(model, self.lim, cfg.tip, cfg.arm_joints)
        self.clear = ikm.Clearance(model, collision)
        self.idx = sy.q_index(model)
        self.home = {k: float(v) for k, v in json.load(open(cfg.home)).items() if not k.startswith("_")}
        self.q_home = self.solver.to_q(self.home)
        self.comp = {} if args.no_comp else load_comp(cfg.tracking, cfg.joints)
        self.arm = self.rl = None
        self.seg_name, self.rows, self.enabled = "start", {}, False

    def connect(self):
        self.arm = Arm(self.cfg, self.calib, self.joints)
        missing = [sy.short(n) for n in self.cfg.joints if n not in self.arm.names]
        if missing:
            raise SystemExit(f"{self.side}: not found on the bus: {missing}")

    def plan(self, routines):
        a, self.segs, problems = self.args, [], []
        clamp = self.arm.clamp_q if self.arm else None
        for r in routines:
            if r == "dance":
                qs, _, _ = dance(self.q_home, self.idx, a.bpm, self.dt, a.dance_amp)
                rep, pr = check_traj(r, qs, self.dt, self.solver, self.clear, self.lim, 1.6, 4.0, clamp)
            elif r in SHAPES:
                qs, _, errs, _ = plan_shape(self.solver, r, self.q_home, a.scale, self.dt, a.max_vel, self.q_home)
                rep, pr = check_traj(r, qs, self.dt, self.solver, self.clear, self.lim, a.max_vel, 4.0, clamp, errs)
                if rep["ik_p"] > MAX_IK_MM:
                    pr.append(f"IK misses by up to {rep['ik_p']:.1f} mm")
            else:
                raise SystemExit(f"unknown routine {r!r}")
            if rep["zmin"] < MIN_Z:
                pr.append(f"lowest point {rep['zmin'] * 100:.1f} cm above the base plane")
            if rep["gap"] < MIN_GAP:
                pr.append(f"gripper within {rep['gap'] * 100:.1f} cm of the base/upper arm")
            self.segs.append(dict(name=r, qs=qs, rep=rep))
            print(f"  {self.side:5s} {r:7s} {rep['dur']:5.1f} s")
            problems += [f"{self.side} {r}: {p}" for p in pr]
        return problems

    def prepare(self):
        """Start pose and motor settings (same rules as ik_motion.py). Nothing is written."""
        arm, a = self.arm, self.args
        t = arm.ticks()
        self.q_start = {n: arm.q_of(n, x) for n, x in t.items()}
        probs = [f"{self.side} {sy.short(n)} starts outside its safe range "
                 f"({math.degrees(self.q_start[n]):+.0f} deg): turn it back by hand first"
                 for n in arm.soft
                 if not (arm.lim[n][0] - 0.02 <= self.q_start[n] <= arm.lim[n][1] + 0.02)]
        pulled = [sy.short(n) for n in arm.names if not (arm.eeprom[n][0] <= t[n] <= arm.eeprom[n][1])]
        grip = self.cfg.grip

        def peak(key, g):
            return max(max(v for n, v in s["rep"][key].items() if (n == grip) == g) for s in self.segs)
        v_arm = max(peak("peak", False), a.speed)
        self.goal_speed = int((1.6 if self.comp else 1.3) * v_arm * K)
        self.grip_speed = max(self.goal_speed, int(1.3 * peak("peak", True) * K))
        self.acc, self.grip_acc = (min(254, max(20, math.ceil(1.5 * peak("acc", g) * K / 100))) for g in (False, True))
        print(f"{self.side}: start deg " + ", ".join(f"{sy.short(n)} {math.degrees(v):+.0f}" for n, v in self.q_start.items())
              + f"; tracking compensation {'on' if self.comp else 'none'}"
              + (f"; pulled to their motor limit on enable: {pulled}" if pulled else ""))
        return probs

    def start_log(self):
        a = self.args
        self.rl = runlog.RunLog("ik_motion", self.arm.names, arm=self.side, meta={
            "bimanual": True, "args": vars(a), "calib": self.calib, "home": self.home, "comp": self.comp,
            "rate": a.rate, "motor_settings": {
                "torque": a.torque, "grip_torque": a.grip_torque, "goal_speed": self.goal_speed,
                "grip_speed": self.grip_speed, "acc": self.acc, "grip_acc": self.grip_acc},
            "plan": [{"name": s["name"], "dur": s["rep"]["dur"], "peak_vel": s["rep"]["peak"]} for s in self.segs],
            "motors_start": motor_status(self.arm), "start_q": self.q_start})

    def enable(self):
        self.enabled = True   # set first: a failure halfway must still release what came on
        self.arm.enable(self.args.torque, self.args.grip_torque, self.goal_speed, self.acc)
        self.arm.w2(self.arm.id[self.cfg.grip], 46, self.grip_speed)
        self.arm.w1(self.arm.id[self.cfg.grip], 41, self.grip_acc)
        self.rl.event("enabled")

    def segment(self, name):
        self.seg_name = name
        self.rl.event("segment", name=name)

    def now_q(self):
        return {n: self.arm.q_of(n, t) for n, t in self.arm.ticks().items()}

    def _log(self, t, plan, cmd):
        m = {n: self.arm.q_of(n, x) for n, x in self.arm.last_meas.items()}
        self.rl.sample(self.seg_name, t, plan, cmd, m)
        return m

    def send_static(self, qd, t):
        cmd = {n: v + self.comp.get(n, {}).get("bias", 0.0) / K for n, v in qd.items()}
        self.arm.command(cmd, expect=qd)
        self._log(t, qd, cmd)

    def send_sample(self, qs, i, t):
        """As ik_motion.py: lead by the lag + bias + friction where fitted, else the plan as is."""
        i = min(i, len(qs) - 1)
        cmd, plan, expect = {}, {}, {}
        for n in self.arm.names:
            col = qs[:, self.idx[n]]
            plan[n] = float(col[i])
            c = self.comp.get(n)
            if c:
                x = min(i + c["lag"] / self.dt, len(col) - 1)
                k = min(int(x), len(col) - 2)
                v = float(col[k + 1] - col[k]) / self.dt
                q = float(col[k] + (x - k) * (col[k + 1] - col[k]))
                cmd[n] = q + (c["bias"] + c["fric"] * math.tanh(v / c.get("v0", 0.05))) / K
                expect[n] = plan[n]
            else:
                cmd[n] = plan[n]
                expect[n] = float(col[max(0, int(round(i - DEFAULT_LAG / self.dt)))])
        self.arm.command(cmd, expect=expect)
        m = self._log(t, plan, cmd)
        self.rows.setdefault(self.seg_name, []).append((plan, m))

    def finish(self, status):
        if self.arm is None:
            return
        try:
            end = motor_status(self.arm)
        except Exception:
            end = None
        self.arm.close()
        if not self.rl:
            return
        stats = {}
        for name, rr in self.rows.items():
            jerr = [max(abs(p[n] - m[n]) for n in self.cfg.arm_joints) * K for p, m in rr]
            fk = lambda q: self.solver.fk(self.solver.to_q(q, self.q_home)).translation
            terr = [np.linalg.norm(fk(p) - fk(m)) * 1000 for p, m in rr]
            stats[name] = dict(joint_mean=float(np.mean(jerr)), joint_max=float(np.max(jerr)),
                               tip_mean=float(np.mean(terr)), tip_max=float(np.max(terr)))
        self.rl.close(status=status, motors_end=end, tracking=stats, sync_read_failures=self.arm.sync_fail)
        print(f"\n{self.side} ({self.rl.dir}), sync read failures {self.arm.sync_fail}:")
        for name, s in stats.items():
            print(f"  {name:8s} joint err ticks mean {s['joint_mean']:5.1f} max {s['joint_max']:5.1f}   "
                  f"tip err mm mean {s['tip_mean']:5.1f} max {s['tip_max']:5.1f}")


def run_real(sides, args, preflight=None, guard=None):
    """Run the planned segments on both connected arms, in step. preflight() -> problems, checked once
    the start pose is known; guard() is called every streamed cycle and may raise RunawayError."""
    dt = 1.0 / args.rate

    def on_signal(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGHUP, on_signal)

    pool = ThreadPoolExecutor(2)
    status = "aborted"

    def both(fn):
        """fn(side) on both arms in parallel; waits for both, then raises the first error."""
        futs = [pool.submit(fn, s) for s in sides]
        errs = [f.exception() for f in futs]
        for e in errs:
            if e:
                raise e
        return [f.result() for f in futs]

    def stop_both(msg):
        print(msg, flush=True)
        for s in sides:
            if s.enabled:
                try:
                    s.arm.hold()
                except Exception as e:
                    print(f"{s.side}: hold failed: {e}")
        if any(s.enabled for s in sides):
            if sys.stdin.isatty():
                try:
                    input("Support the arms, then press Enter to release torque gently ")
                except (KeyboardInterrupt, EOFError):
                    pass
            else:
                time.sleep(3)

    def move(plans, label):
        """Run each side's waypoint list in step (a side with fewer waypoints waits at its last)."""
        print(label, flush=True)
        both(lambda s: s.segment(label))
        cur = {s.side: s.now_q() for s in sides}
        t_seg = time.time()
        for k in range(max(len(p) for p in plans.values())):
            tgt = {s.side: (plans[s.side][k][1] if k < len(plans[s.side]) else cur[s.side]) for s in sides}
            dist = max(abs(tgt[s][n] - cur[s][n]) for s in tgt for n in tgt[s])
            dur = max(0.6, dist / args.speed)
            print(f"  step {k + 1}: {dur:.1f} s", flush=True)
            t0 = time.time()
            while True:
                a = smooth((time.time() - t0) / dur)
                both(lambda s: s.send_static({n: cur[s.side][n] + a * (v - cur[s.side][n])
                                              for n, v in tgt[s.side].items()}, time.time() - t_seg))
                if a >= 1.0:
                    break
                time.sleep(dt)
            cur = tgt
            time.sleep(0.3)

    def back_plan(s):
        out, cur = [], s.now_q()
        for group in reversed(stage_groups(s.q_start)):
            for n in group:
                cur[n] = s.arm.clamp_q(n, s.q_start[n])
            out.append(("to start", dict(cur)))
        return out

    try:
        problems = [p for s in sides for p in s.prepare()]
        if not problems and preflight:
            problems = preflight()
        if problems:
            print("Not running:\n  " + "\n  ".join(problems))
            return
        if not args.yes:
            if not sys.stdin.isatty():
                print("Not running: no terminal to confirm in (--yes skips the question).")
                return
            if input("Clear the area. Type y to enable torque on BOTH arms: ").strip().lower() != "y":
                print("Not running.")
                return
        both(lambda s: s.start_log())
        both(lambda s: s.enable())
        time.sleep(0.5)
        move({s.side: staged(s.now_q(), s.home, "to home") for s in sides}, "to_home")
        for k, seg in enumerate(sides[0].segs):
            print(f"  {seg['name']}", flush=True)
            both(lambda s: s.segment(seg["name"]))
            n, sent, t0 = max(len(s.segs[k]["qs"]) for s in sides), 0, time.time()
            while True:
                t = time.time() - t0
                i = int(t / dt)
                both(lambda s: s.send_sample(s.segs[k]["qs"], i, t))
                if guard:
                    guard()
                sent += 1
                if i >= n - 1:
                    break
                time.sleep(max(0.0, t0 + (i + 1) * dt - time.time()))
            print(f"    {sent / t:.0f} Hz", flush=True)
            time.sleep(0.4)
        move({s.side: back_plan(s) for s in sides}, "to_start")
        status = "done"
        print("Done.")
    except RunawayError as e:
        status = f"runaway: {e}"
        stop_both(f"\n!! RUNAWAY: {e}. Both arms holding.")
    except KeyboardInterrupt:
        status = "interrupted"
        stop_both("\nInterrupted: both arms holding.")
    except Exception as e:
        status = f"error: {e!r}"
        stop_both(f"\n!! {e!r}. Both arms holding.")
        raise
    finally:
        if any(s.enabled for s in sides):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            print("Releasing torque gently...", flush=True)
            futs = [(s, pool.submit(s.arm.soft_release)) for s in sides if s.enabled]
            for s, f in futs:
                print(f"{s.side}: " + (f"RELEASE FAILED {f.exception()!r}" if f.exception() else "torque off."), flush=True)
        for s in sides:
            s.finish(status)
        pool.shutdown()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--routine", default="shapes,dance")
    ap.add_argument("--check", action="store_true", help="no hardware: plan and checks only")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--bpm", type=float, default=60.0)
    ap.add_argument("--dance-amp", type=float, default=1.0)
    ap.add_argument("--max-vel", type=float, default=1.5)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--torque", type=int, default=800)
    ap.add_argument("--grip-torque", type=int, default=250)
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--no-comp", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    routines = []
    for r in [s.strip() for s in args.routine.split(",") if s.strip()]:
        routines += SHAPES if r == "shapes" else [r]
    sides = [Side(s, args) for s in sy.SIDES]
    if not args.check:
        for s in sides:
            s.connect()
    problems = [p for s in sides for p in s.plan(routines)]
    if args.check or problems:
        print("Problems:\n  " + "\n  ".join(problems) if problems else "Checks passed.")
        for s in sides:
            s.finish("not run")
        return
    run_real(sides, args)


if __name__ == "__main__":
    main()
