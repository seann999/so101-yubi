#!/usr/bin/env python3
"""
fit_tracking.py — learn per-joint tracking compensation from a recorded run.

Model, per arm joint, in encoder ticks:
    meas(t) = cmd(t - lag) - bias - fric * tanh(v(t - lag) / v0)
  cmd   = what the motor was actually sent (including any compensation that run applied)
  v     = plan velocity at the time the command was aimed at (rad/s)
  lag   = how far the motor runs behind its goal (~100 ms on these STS3215s)
  bias  = constant offset (mostly gravity sag on lift / elbow)
  fric  = extra error in the direction of motion (stiction: the joint sticks at reversals)
ik_motion.py then sends plan(t + lag) + bias + fric * tanh(v / v0), so meas ~= plan.

The fit only uses the streamed routines (not the slow staged moves to/from home), and is
only valid near the poses it saw (around home): bias in particular depends on the pose.

    uv run python fit_tracking.py --arm left                      # latest recorded ik_motion run on that arm
    uv run python fit_tracking.py --arm left runs/20261126-...    # a given run
    uv run python fit_tracking.py --arm left ik_motion_log.csv    # the old single-CSV log format (left arm)
    uv run python fit_tracking.py --arm left ik_motion_log.csv runs/*_ik_motion*   # pool several runs
    uv run python fit_tracking.py --arm left RUN --out calib/left/tracking.json --dry-run
Runs recorded on the other arm are refused.
"""
import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

import so107_yubi as sy
import runlog

K = sy.TICKS_PER_TURN / (2 * math.pi)
SKIP = {"start", "to_home", "to_start"}
V0 = 0.05


def load_segments(path, cfg):
    """{segment: {"t", "plan_j", "cmd_j", "meas_j" arrays}}, comp used by that run."""
    p = Path(path)
    if p.is_dir():
        meta, _, cols = runlog.load(p)
        if meta["arm"] != cfg.side:
            raise SystemExit(f"{p} was recorded on the {meta['arm']} arm, not the {cfg.side} arm")
        comp = meta.get("comp") or {}
        seg_of = np.array(cols["segment"])
        out = {}
        for s in dict.fromkeys(cols["segment"]):
            if s in SKIP:
                continue
            m = seg_of == s
            out[s] = {k: v[m] for k, v in cols.items() if k != "segment"}
        return out, comp
    # legacy: segment,t,goal_<short>...,meas_<short>... (only ever recorded on the left arm)
    if cfg.side != "left":
        raise SystemExit(f"{p} is a legacy CSV log from the left arm")
    rows = list(csv.reader(open(p)))
    head, body = rows[0], rows[1:]
    out = {}
    for r in body:
        out.setdefault(r[0], []).append([float(x) for x in r[1:]])
    segs = {}
    for s, data in out.items():
        a = np.array(data)
        d = {"t": a[:, 0]}
        for i, h in enumerate(head[2:], start=1):
            kind, short = h.split("_", 1)
            j = cfg.by_short(short)
            if kind == "goal":
                d[f"plan_{j}"] = a[:, i]
                d[f"cmd_{j}"] = a[:, i]
            else:
                d[f"meas_{j}"] = a[:, i]
        segs[s] = d
    return segs, {}


def vel_of(d, j):
    """Plan velocity as the compensation saw it for each command (the plan `lead` ahead)."""
    t = d["t"]
    lead = d["_comp"].get(j, {}).get("lag", 0.0)
    return np.interp(t + lead, t, np.gradient(d[f"plan_{j}"], t))


def fit_joint(segs, j):
    best = None
    for lag in np.arange(0.0, 0.25, 0.005):
        E, V = [], []
        for d in segs.values():
            t = d["t"]
            bs = np.interp(t - lag, t, d[f"cmd_{j}"])          # what the motor was told, lag ago
            vs = np.interp(t - lag, t, vel_of(d, j))
            ok = t - lag >= t[0]
            E.append(((bs - d[f"meas_{j}"]) * K)[ok])
            V.append(vs[ok])
        E, V = np.concatenate(E), np.concatenate(V)
        A = np.c_[np.ones_like(E), np.tanh(V / V0)]
        coef, *_ = np.linalg.lstsq(A, E, rcond=None)
        rms = float(np.sqrt(np.mean((E - A @ coef) ** 2)))
        if best is None or rms < best["rms_after"]:
            best = {"lag": round(float(lag), 3), "bias": float(coef[0]), "fric": float(coef[1]), "rms_after": rms}
    # tracking vs plan in this run, for the report
    segs = {k: d for k, d in segs.items() if np.ptp(d[f"plan_{j}"]) * K >= 5}
    e = np.concatenate([(d[f"plan_{j}"] - d[f"meas_{j}"]) * K for d in segs.values()])
    best["rms_this_run"] = float(np.sqrt(np.mean(e ** 2)))
    best["bias"] = float(np.clip(best["bias"], -40, 40))
    best["fric"] = float(np.clip(best["fric"], 0, 15))
    best["v0"] = V0
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run directories and/or legacy CSVs, pooled (default: latest ik_motion run)")
    sy.add_arm_arg(ap)
    ap.add_argument("--out", default=None, help="default calib/<arm>/tracking.json")
    ap.add_argument("--dry-run", action="store_true", help="print the fit, don't write it")
    args = ap.parse_args()
    cfg = sy.arm_config(args.arm)
    args.out = args.out or str(cfg.tracking)
    runs = args.runs or [runlog.latest("ik_motion", cfg.side)]
    if runs[0] is None:
        raise SystemExit(f"no recorded ik_motion runs on the {cfg.side} arm in runs/; pass a run directory or CSV")
    segs, comp = {}, {}
    for run in runs:
        sg, cp = load_segments(run, cfg)
        for k, d in sg.items():
            d["_comp"] = cp
            segs[f"{Path(run).name}:{k}"] = d
        comp.update(cp)   # newest given last wins, for joints that did not move
        n = sum(len(d["t"]) for d in sg.values())
        print(f"{run}: {len(sg)} segments {list(sg)}, {n} samples" + (", recorded with compensation" if cp else ""))
    run = ", ".join(str(r) for r in runs)
    out = {"_note": "Tracking compensation for ik_motion.py, ticks / s. Fitted by fit_tracking.py; "
                    "valid near the poses it was fitted on (around home).",
           "_source": str(run), "_fitted": datetime.now().isoformat(timespec="seconds")}
    print(f"  {'joint':7s} {'lag ms':>6s} {'bias':>6s} {'fric':>5s}   rms err vs plan this run -> predicted with this fit")
    for j in cfg.joints:
        moved = max(np.ptp(d[f"plan_{j}"]) for d in segs.values()) * K
        if moved < 20:   # joint (e.g. gripper during shapes) never moved: nothing to fit, keep the old one
            if j in comp:
                out[j] = comp[j]
            print(f"  {sy.short(j):7s} did not move in this run; " + ("kept previous fit" if j in comp else "skipped"))
            continue
        f = fit_joint(segs, j)
        out[j] = {k: round(v, 3) for k, v in f.items()}
        print(f"  {sy.short(j):7s} {f['lag'] * 1000:6.0f} {f['bias']:+6.1f} {f['fric']:5.1f}   "
              f"{f['rms_this_run']:5.1f} -> {f['rms_after']:4.1f} ticks")
    if args.dry_run:
        return
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"-> {args.out}  (ik_motion.py --arm {cfg.side} uses it by default; --no-comp to compare)")


if __name__ == "__main__":
    main()
