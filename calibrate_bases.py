#!/usr/bin/env python3
"""
calibrate_bases.py — where the right arm's base is relative to the left's, by touching tips.

Torque off, both grippers fully closed. Hold the two fingertip end faces together (centre to
centre), press Enter, repeat in ~12 poses spread out left/right, near/far and low/high, turning
the grippers differently each time. The rigid transform that best brings the right arm's points
onto the left arm's is saved to calib/bimanual_touch.json. Read-only on the motors.

    uv run python calibrate_bases.py                                  # Enter = record, u = undo, q = fit and save
    uv run python calibrate_bases.py --refit calib/touch/<file>.json  # fit saved points again

Touch point: the centre of the closed fingers' end face, TOUCH in the <side>_gripper_tip frame
(that frame itself is between the pads, 47 mm further in). Every URDF base frame: +z up, -y forward,
so the right arm should come out at negative x in the left base frame.
"""
import argparse
import itertools
import json
import math
import time
from datetime import datetime

import numpy as np
import pinocchio as pin

import so107_yubi as sy

TOUCH = np.array([0.0003, -0.0017, -0.0471])   # m, from the pad meshes at grip -0.113 rad
OUT = sy.HERE / "calib" / "bimanual_touch.json"   # not bimanual.json: that one is the (better) camera fit
RAW = sy.HERE / "calib" / "touch"
MIN_POINTS = 6
OUTLIER_MM = 12.0
CLOSED = -0.03      # rad: gripper counts as closed below this (-0.113 = pads touching)
STILL_TICKS = 4
MIN_SEP = 0.02      # m: a new touch closer than this to an earlier one adds little


class Kin:
    def __init__(self, side):
        self.cfg = sy.arm_config(side)
        self.model, _, _ = sy.load_model(self.cfg.urdf)
        self.data, self.idx = self.model.createData(), sy.q_index(self.model)

    def touch(self, qd):
        q = pin.neutral(self.model)
        for n, v in qd.items():
            q[self.idx[n]] = v
        pin.framesForwardKinematics(self.model, self.data, q)
        return self.data.oMf[self.model.getFrameId(self.cfg.tip)].act(TOUCH)


def kabsch(a, b):
    """(R, t) minimising |R b + t - a|."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((b - cb).T @ (a - ca))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, ca - R @ cb


def resid(a, b, R, t):
    return np.linalg.norm(b @ R.T + t - a, axis=1) * 1000


def fit(a, b):
    """Robust rigid fit. Returns R, t, inlier mask, residuals (mm, all points)."""
    n, best = len(a), None
    trips = list(itertools.combinations(range(n), 3))
    if len(trips) > 2000:
        trips = [trips[i] for i in np.random.default_rng(0).choice(len(trips), 2000, replace=False)]
    for tr in trips:
        p = a[list(tr)]
        if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 0.002:   # nearly collinear (area m^2)
            continue
        r = np.minimum(resid(a, b, *kabsch(a[list(tr)], b[list(tr)])), OUTLIER_MM * 2)
        if best is None or r.sum() < best[0]:
            best = (r.sum(), tr)
    if best is None:
        raise ValueError("touch points are too close together or in a line: spread them out")
    R, t = kabsch(a[list(best[1])], b[list(best[1])])
    for _ in range(10):
        ok = resid(a, b, R, t) < OUTLIER_MM
        if ok.sum() < 3:
            raise ValueError("points don't agree with each other")
        R, t = kabsch(a[ok], b[ok])
    r = resid(a, b, R, t)
    return R, t, r < OUTLIER_MM, r


def rpy_deg(R):
    return np.degrees(pin.rpy.matrixToRpy(R))


def report(a, b, points):
    R, t, ok, r = fit(a, b)
    n = int(ok.sum())
    print(f"\nRight base in the left base frame ({n} of {len(a)} touches used):")
    print(f"  x {t[0] * 1000:+.1f}  y {t[1] * 1000:+.1f}  z {t[2] * 1000:+.1f} mm    "
          f"roll {rpy_deg(R)[0]:+.2f}  pitch {rpy_deg(R)[1]:+.2f}  yaw {rpy_deg(R)[2]:+.2f} deg")
    print("  touch errors mm: " + " ".join(f"{i + 1}:{x:.1f}{'' if k else '(dropped)'}" for i, (x, k) in enumerate(zip(r, ok))))
    ia, ib = a[ok], b[ok]
    # each touch predicted by a fit without it: the honest error
    loo = [float(resid(ia[i:i + 1], ib[i:i + 1], *kabsch(np.delete(ia, i, 0), np.delete(ib, i, 0)))[0]) for i in range(n)]
    rng, T, W = np.random.default_rng(0), [], []
    for _ in range(500):
        s = rng.integers(0, n, n)
        if len(set(s)) < 4:
            continue
        Rb, tb = kabsch(ia[s], ib[s])
        T.append(tb)
        W.append(np.degrees(pin.log3(R.T @ Rb)))
    sd_t, sd_r = np.std(T, axis=0) * 1000, np.std(W, axis=0)
    spread = np.linalg.svd(ia - ia.mean(0), compute_uv=False) / math.sqrt(n) * 1000
    rms = float(np.sqrt(np.mean(r[ok] ** 2)))
    loo_rms = float(np.sqrt(np.mean(np.square(loo))))
    print(f"  rms {rms:.1f} mm, left-out rms {loo_rms:.1f} mm, worst {r[ok].max():.1f} mm")
    print(f"  uncertainty (1 sd): xyz {np.round(sd_t, 1)} mm, rotation {np.round(sd_r, 2)} deg; "
          f"touch spread {np.round(spread)} mm")
    warn = []
    if n < MIN_POINTS:
        warn.append(f"only {n} usable touches")
    if len(a) - n > len(a) / 4:
        warn.append("many touches were dropped: wrong pairs, or a joint calibration is off")
    if spread[2] < 20:
        warn.append("the touches are nearly in a plane: add some higher and lower ones")
    if loo_rms > 8:
        warn.append("errors are large for a 5 x 8 mm tip: a joint zero or model is probably off")
    if t[0] > 0:
        warn.append("the right base came out on the left arm's LEFT: are the arms swapped?")
    if abs(rpy_deg(R)[0]) > 3 or abs(rpy_deg(R)[1]) > 3 or abs(t[2]) > 0.02:
        warn.append("if both bases sit on one flat table, the tilt and z should be near zero")
    for w in warn:
        print(f"  !! {w}")
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return {"_note": "Right arm base in the left arm base frame (m): p_left = T_left_right * p_right. "
                     "Made by calibrate_bases.py; redo it if either base moves or a joint is recalibrated.",
            "made": datetime.now().isoformat(timespec="seconds"),
            "T_left_right": M.tolist(), "xyz_m": t.tolist(), "rpy_deg": rpy_deg(R).tolist(),
            "touches_used": n, "touches_total": len(a), "rms_mm": rms, "left_out_rms_mm": loo_rms,
            "sd_xyz_mm": sd_t.tolist(), "sd_rot_deg": sd_r.tolist(), "warnings": warn}


def arrays(points, kin):
    return tuple(np.array([kin[s].touch(p[s]) for p in points]) for s in sy.SIDES)


def finish(points, kin, src, out):
    if len(points) < MIN_POINTS:
        print(f"{len(points)} touches; need at least {MIN_POINTS}. Nothing saved to {out.name}.")
        return
    try:
        res = report(*arrays(points, kin), points)
    except ValueError as e:
        print(f"Cannot fit: {e}")
        return
    if res["touches_used"] < MIN_POINTS:
        print(f"Too few usable touches; not saving {out}.")
        return
    res["source"] = str(src)
    json.dump(res, open(out, "w"), indent=2)
    print(f"-> {out}")


def record(arms):
    """Average both arms over 0.5 s. Returns ({side: {joint: rad}}, error or None)."""
    S = {s: [] for s in arms}
    for _ in range(15):
        for s, arm in arms.items():
            S[s].append(arm.ticks())
        time.sleep(0.03)
    out = {}
    for s, arm in arms.items():
        out[s] = {}
        for n in arm.names:
            v = np.array([x[n] for x in S[s]], float)
            if n in arm.full_turn:                       # average across the 0/4095 seam
                v = v[0] + (v - v[0] + 2048) % 4096 - 2048
            if np.ptp(v) > STILL_TICKS:
                return None, f"{s} {sy.short(n)} was moving: hold still a moment and press Enter again"
            out[s][n] = arm.q_of(n, float(v.mean()))
        if out[s][arm.cfg.grip] > CLOSED:
            return None, f"{s} gripper isn't closed: squeeze the fingers together"
    return out, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refit", help="fit a saved touch file instead of recording")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = type(OUT)(args.out)
    kin = {s: Kin(s) for s in sy.SIDES}
    if args.refit:
        return finish(json.load(open(args.refit))["points"], kin, args.refit, out)

    from demo_motion import Arm
    arms = {}
    points, raw = [], RAW / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    try:
        for s in sy.SIDES:
            cfg = sy.arm_config(s)
            arms[s] = Arm(cfg, sy.load_calib(cfg.calib, cfg.prefix), sy.urdf_joints(cfg.urdf))   # only reads
            if set(arms[s].names) != set(cfg.joints):
                raise SystemExit(f"{s}: not all 7 joints are calibrated")
            on = [sy.short(n) for n in arms[s].names if arms[s].r1(arms[s].id[n], sy.ADDR_TORQUE_ENABLE)]
            if on:
                raise SystemExit(f"{s}: torque is on ({on}). Support the arm, then: uv run python torque_off.py --arm {s}")
        print("Both arms limp. Grippers closed, hold the two fingertip end faces together, centre to centre.")
        print("Enter = record   u = undo last   q = fit and save      (aim for 12, spread out in all directions)")
        while True:
            cmd = input(f"[{len(points)}] > ").strip().lower()
            if cmd == "q":
                break
            if cmd == "u":
                if points:
                    points.pop()
            elif cmd == "":
                p, err = record(arms)
                if err:
                    print("  " + err)
                    continue
                tips = {s: kin[s].touch(p[s]) for s in arms}
                near = min((np.linalg.norm(tips["left"] - kin["left"].touch(x["left"])) for x in points), default=1)
                points.append(p)
                print(f"  recorded {len(points)}: left tip " + " ".join(f"{v * 100:+.1f}" for v in tips["left"]) + " cm"
                      + ("   (very close to an earlier one: move further)" if near < MIN_SEP else ""))
            else:
                print("  Enter, u or q")
                continue
            RAW.mkdir(parents=True, exist_ok=True)
            json.dump({"touch_point_in_tip_frame": TOUCH.tolist(), "points": points}, open(raw, "w"), indent=1)
            if len(points) >= 4:
                try:
                    _, t, ok, r = fit(*arrays(points, kin))
                    print("  errors mm: " + " ".join(f"{i + 1}:{x:.0f}" for i, x in enumerate(r)))
                except ValueError as e:
                    print(f"  (no fit yet: {e})")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped." + (f" Touches kept in {raw} (--refit to use them)." if points else ""))
        return
    finally:
        for a in arms.values():
            a.close()
    finish(points, kin, raw, out)


if __name__ == "__main__":
    main()
