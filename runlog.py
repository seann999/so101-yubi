"""
runlog.py — recording of hardware runs (a small rosbag-like format, plain files).

Each run is a directory runs/<YYYYmmdd-HHMMSS>_<script>_<arm>/ with:
  meta.json      script, command line, args, git commit, calibration, home pose,
                 tracking compensation, motor status (voltage / temperature) at start and end,
                 and how the run ended
  events.jsonl   one JSON object per line: {"t": s since start, "type": ..., ...}
                 (segment starts, dance moves, runaway / interrupt messages)
  samples.csv    one row per control cycle: segment, t, then per joint
                 plan_<j> (where the trajectory wants it now, rad),
                 cmd_<j>  (what was sent, after lag / bias compensation, rad),
                 meas_<j> (measured, rad)
Rows and events are flushed as they are written, so a crash or watchdog trip keeps
everything up to that moment.

    import runlog
    rl = runlog.RunLog("ik_motion", joints, arm="left", meta={...})
    rl.event("segment", name="circle")
    rl.sample("circle", t, plan, cmd, meas)     # dicts {joint: rad}
    rl.close(status="done")

    runlog.load("runs/2026...")  -> (meta, events, samples dict of numpy arrays)

Runs from before the bimanual split (no "arm" in meta.json, directory without the side) were
all made on the arm that is now `left`, under its old right_jointN names; load() renames
those to left_jointN, so old and new runs pool together.
"""
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def _git():
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return None


class RunLog:
    def __init__(self, script, joints, arm, meta=None, root=RUNS):
        self.t0 = time.time()
        self.dir = Path(root) / f"{datetime.now():%Y%m%d-%H%M%S}_{script}_{arm}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.joints = list(joints)
        self.meta = {"script": script, "argv": sys.argv, "started": datetime.now().isoformat(timespec="seconds"),
                     "git": _git(), "arm": arm, "joints": self.joints, **(meta or {})}
        self._write_meta()
        self._ev = open(self.dir / "events.jsonl", "w")
        self._f = open(self.dir / "samples.csv", "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(["segment", "t"] + [f"{k}_{j}" for k in ("plan", "cmd", "meas") for j in self.joints])
        self._n = 0

    def _write_meta(self):
        json.dump(self.meta, open(self.dir / "meta.json", "w"), indent=2, default=float)

    def now(self):
        return time.time() - self.t0

    def event(self, type_, **kw):
        self._ev.write(json.dumps({"t": round(self.now(), 3), "type": type_, **kw}, default=float) + "\n")
        self._ev.flush()

    def sample(self, segment, t, plan, cmd, meas):
        row = [segment, f"{t:.4f}"]
        for d in (plan, cmd, meas):
            row += ["" if d is None or j not in d else f"{d[j]:.5f}" for j in self.joints]
        self._w.writerow(row)
        self._n += 1
        if self._n % 20 == 0:
            self._f.flush()

    def update_meta(self, **kw):
        self.meta.update(kw)
        self._write_meta()

    def close(self, **kw):
        self._f.close()
        self._ev.close()
        self.update_meta(ended=datetime.now().isoformat(timespec="seconds"), samples=self._n, **kw)


def load(path):
    """(meta, events list, samples {column: np.array}; 'segment' is a list of str)."""
    p = Path(path)
    meta = json.load(open(p / "meta.json"))
    events = [json.loads(l) for l in open(p / "events.jsonl") if l.strip()]
    rows = list(csv.reader(open(p / "samples.csv")))
    head, body = rows[0], rows[1:]
    if "arm" not in meta:   # pre-split run: the arm now called left, recorded as right_jointN
        meta = _legacy_to_left(meta)
        head = [h.replace("_right_joint", "_left_joint") for h in head]
    cols = {"segment": [r[0] for r in body]}
    for i, h in enumerate(head[1:], start=1):
        cols[h] = np.array([float(r[i]) if r[i] != "" else np.nan for r in body])
    return meta, events, cols


def _legacy_to_left(meta):
    def ren(x):
        if isinstance(x, dict):
            return {ren(k): ren(v) for k, v in x.items()}
        if isinstance(x, list):
            return [ren(v) for v in x]
        if isinstance(x, str) and x.startswith("right_"):
            return "left_" + x[len("right_"):]
        return x
    return {**ren(meta), "arm": "left"}


def arm_of(run_dir):
    """Side a run was recorded on (pre-split runs: left)."""
    return json.load(open(Path(run_dir) / "meta.json")).get("arm", "left")


def latest(script, arm, root=RUNS):
    """Newest run of `script` on `arm` (pre-split runs count as left)."""
    runs = sorted(d for d in Path(root).glob("*_*") if d.is_dir() and (d / "meta.json").exists()
                  and json.load(open(d / "meta.json")).get("script") == script and arm_of(d) == arm)
    return runs[-1] if runs else None
