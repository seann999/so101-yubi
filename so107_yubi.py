"""
so107_yubi.py — shared bits for the SO107 + YUBI Lite SP arms (bimanual: left and right).

  - per-arm config (ArmConfig, from arms.json): port, expected servo models, and the arm's
    URDF / calibration / home / tracking files; every hardware script takes --arm left|right
  - URDF / model loading (Pinocchio, with the inner finger as a mimic joint so nq = 7)
  - calibration JSON loading (accepts both <side>_jointN and legacy S1..S7 keys)
  - tick <-> rad mapping (same linear range mapping as alohamini's so100_system)
  - a small MeshCat viewer

Servo IDs: 1 shoulder pan, 2 shoulder lift, 3 elbow, 4 forearm roll, 5 wrist flex,
6 wrist roll, 7 gripper (YUBI outer finger, on the gripper motor horn).
Joint names carry the side: left_joint1..7, right_joint1..7.
"""
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DESCRIPTION_DIR = HERE / "description"
ARMS_FILE = HERE / "arms.json"
SIDES = ("left", "right")

SHORT = {1: "pan", 2: "lift", 3: "elbow", 4: "f_roll", 5: "w_flex", 6: "w_roll", 7: "grip"}
_JOINT_RE = re.compile(r"^(left|right)_joint(\d+)$")


def joint_num(name):
    """'left_joint3' -> 3 (None for anything else, e.g. the mimic finger)."""
    m = _JOINT_RE.match(name)
    return int(m.group(2)) if m else None


def short(name):
    """'left_joint3' -> 'elbow'; other names come back unchanged."""
    return SHORT.get(joint_num(name), name)


@dataclass(frozen=True)
class ArmConfig:
    side: str
    serial: str           # USB serial number of the arm's adapter board (same on macOS and Linux)
    models: dict          # {servo id: model number}
    build: dict | None    # as-built options for description/build_urdf.py

    @property
    def port(self):
        """Serial port of this arm, found by its adapter's USB serial number (resolved when
        first asked, so offline tools work without the arm plugged in)."""
        return find_port(self.serial, self.side)

    @property
    def prefix(self):
        return f"{self.side}_"

    def joint(self, i):
        return f"{self.side}_joint{i}"

    @property
    def joints(self):
        return [self.joint(i) for i in range(1, 8)]

    @property
    def arm_joints(self):
        """The six arm joints (pan .. wrist roll), without the gripper."""
        return self.joints[:6]

    @property
    def grip(self):
        return self.joint(7)

    @property
    def tip(self):
        return f"{self.side}_gripper_tip"

    def by_short(self, s):
        """'elbow' -> 'left_joint3' (full names pass through)."""
        return next((self.joint(i) for i, v in SHORT.items() if v == s), s)

    @property
    def urdf(self):
        return DESCRIPTION_DIR / "urdf" / f"so107_yubi_{self.side}.urdf"

    @property
    def calib_dir(self):
        return HERE / "calib" / self.side

    @property
    def calib(self):
        return self.calib_dir / "calib.json"

    @property
    def home(self):
        return self.calib_dir / "home.json"

    @property
    def tracking(self):
        return self.calib_dir / "tracking.json"

    @property
    def gains_log(self):
        return self.calib_dir / "gains_log.jsonl"


def find_port(serial, label=""):
    """Device path of the USB serial adapter with this serial number
    (macOS: /dev/tty.usbmodem<serial>N, Linux: /dev/ttyACMn)."""
    from serial.tools import list_ports
    hits = [p.device for p in list_ports.comports() if p.serial_number == serial]
    if not hits:
        seen = [f"{p.device} (serial {p.serial_number})" for p in list_ports.comports() if p.serial_number]
        raise SystemExit(f"{label} arm (adapter serial {serial}) is not plugged in. USB serial ports seen: "
                         + (", ".join(seen) or "none") + ". Or pass --port.")
    # macOS lists both cu.* and tty.*; prefer tty.* (what this repo always used)
    hits.sort(key=lambda d: (not d.startswith("/dev/tty"), d))
    return hits[0].replace("/dev/cu.", "/dev/tty.")


def arm_config(side):
    if side not in SIDES:
        raise SystemExit(f"--arm must be one of {SIDES}, not {side!r}")
    c = json.load(open(ARMS_FILE))[side]
    return ArmConfig(side, c["serial"], {int(k): int(v) for k, v in c.get("models", {}).items()}, c.get("build"))


def add_arm_arg(ap):
    """--arm left|right (required: with two arms on the desk, never guess which one)."""
    ap.add_argument("--arm", required=True, choices=SIDES, help="which arm (arms.json: port, files)")


def check_models(cfg, ping, port=None):
    """Refuse if a servo answers with a model other than cfg expects (wrong arm on this port?).
    ping(sid) -> model number or None if it does not answer. Returns {sid: model} of those that answered."""
    seen, bad = {}, []
    for sid, want in sorted(cfg.models.items()):
        got = ping(sid)
        if got is None:
            continue
        seen[sid] = got
        if got != want:
            bad.append(f"ID {sid} is model {got}, {cfg.side} arm expects {want}")
    if bad:
        raise SystemExit(f"{port or cfg.port} does not look like the {cfg.side} arm: " + "; ".join(bad)
                         + ". Wrong cable or wrong --arm? (arms.json)")
    return seen


ADDR_TORQUE_ENABLE = 40
ADDR_PRESENT_POSITION = 56

def _need(path, what, how):
    if not Path(path).exists():
        raise SystemExit(f"{path} not found: no {what} for this arm yet ({how})")


def urdf_joints(urdf_path, side_prefix=None):
    """Actuated (revolute, non-mimic) joints in URDF order: [(name, lower, upper)]."""
    _need(urdf_path, "URDF", "build it with description/build_urdf.py --side ...")
    out = []
    for j in ET.parse(urdf_path).getroot().findall("joint"):
        if j.get("type") != "revolute" or j.find("mimic") is not None:
            continue
        name = j.get("name")
        if side_prefix and not name.startswith(side_prefix):
            continue
        lim = j.find("limit")
        out.append((name, float(lim.get("lower")), float(lim.get("upper"))))
    return out


def load_calib(path, side_prefix):
    """{urdf_joint_name: {id, drive_mode, range_min, range_max, ...}}; S1..S7 -> <side>_joint1..7."""
    _need(path, "calibration", "make it with calibrate_viz.py --arm ...")
    raw = json.load(open(path))
    out = {}
    for k, v in raw.items():
        if k.startswith("S") and k[1:].isdigit():
            k = f"{side_prefix}joint{int(k[1:])}"
        out[k] = v
    return out


TICKS_PER_TURN = 4096
FULL_TURN_SPAN = 3500  # a calibrated span this wide means a joint that turns all the way round


def is_full_turn(c):
    """Roll joints (forearm/wrist roll) turn freely; mapping their swept span linearly onto
    [-pi, pi] would get the scale wrong and clamp near the 0/4095 encoder seam."""
    return bool(c.get("full_turn", (c["range_max"] - c["range_min"]) >= FULL_TURN_SPAN))


def _sign(c):
    return -1.0 if int(c.get("drive_mode", 0)) else 1.0


def _center(c):
    return c.get("center", (c["range_min"] + c["range_max"]) / 2.0)


def ticks_to_rad(raw, c, lower, upper, clamp=True):
    """clamp=True saturates at the URDF limits (use for anything that commands the arm);
    clamp=False extrapolates the same line past them (use to *show* where the arm really is)."""
    if is_full_turn(c):
        # exact scale, centred on the middle of the swept range, wrapped to [-pi, pi)
        q = _sign(c) * (raw - _center(c)) * 2 * np.pi / TICKS_PER_TURN
        return (q + np.pi) % (2 * np.pi) - np.pi
    if "zero_tick" in c:   # exact servo scale (4096 ticks/turn) about a calibrated zero
        q = _sign(c) * (raw - c["zero_tick"]) * 2 * np.pi / TICKS_PER_TURN
        return min(max(q, lower), upper) if clamp else q
    span = float(c["range_max"] - c["range_min"]) or 1.0
    a = (raw - c["range_min"]) / span if int(c.get("drive_mode", 0)) == 0 else (c["range_max"] - raw) / span
    if clamp:
        a = min(max(a, 0.0), 1.0)
    return lower + a * (upper - lower)


def base_transform():
    """4x4 pose of the right arm's base in the left arm's base frame (calib/bimanual.json)."""
    _need(HERE / "calib" / "bimanual.json", "base-to-base calibration", "calibrate the bases")
    return np.array(json.load(open(HERE / "calib" / "bimanual.json"))["T_left_right"])


def soft_limits(c, lower, upper):
    """URDF limits narrowed by optional calibration soft_min / soft_max (rad), e.g. where a
    cable or a physical stop ends the travel before the URDF does."""
    return max(lower, c.get("soft_min", lower)), min(upper, c.get("soft_max", upper))


def rad_to_ticks(q, c, lower, upper):
    if is_full_turn(c):
        return int(round(_center(c) + _sign(c) * q * TICKS_PER_TURN / (2 * np.pi))) % TICKS_PER_TURN
    if "zero_tick" in c:
        return int(round(c["zero_tick"] + _sign(c) * min(max(q, lower), upper) * TICKS_PER_TURN / (2 * np.pi)))
    a = min(max((q - lower) / ((upper - lower) or 1e-9), 0.0), 1.0)
    span = c["range_max"] - c["range_min"]
    raw = c["range_min"] + a * span if int(c.get("drive_mode", 0)) == 0 else c["range_max"] - a * span
    return int(round(raw))


def load_model(urdf_path):
    import pinocchio as pin
    _need(urdf_path, "URDF", "build it with description/build_urdf.py --side ...")
    model = pin.buildModelFromUrdf(str(urdf_path), mimic=True)
    pkg = [str(Path(urdf_path).resolve().parent.parent)]
    visual = pin.buildGeomFromUrdf(model, str(urdf_path), pin.GeometryType.VISUAL, package_dirs=pkg)
    collision = pin.buildGeomFromUrdf(model, str(urdf_path), pin.GeometryType.COLLISION, package_dirs=pkg)
    return model, visual, collision


def q_index(model):
    """{joint_name: q index} for actuated joints."""
    return {model.names[i]: model.joints[i].idx_q for i in range(1, model.njoints)
            if model.joints[i].nq > 0}


class Viewer:
    """MeshCat twin. viewer.display(q) with q in the model's configuration space."""

    def __init__(self, urdf_path, open_browser=True):
        import pinocchio as pin
        from pinocchio.visualize import MeshcatVisualizer

        self.model, self.visual, self.collision = load_model(urdf_path)
        self.viz = MeshcatVisualizer(self.model, self.collision, self.visual)
        self.viz.initViewer(open=open_browser)
        self.viz.loadViewerModel()
        self.q = pin.neutral(self.model)
        self.qidx = q_index(self.model)
        self.viz.display(self.q)
        print(f"MeshCat: {self.viz.viewer.url()}")

    def joint_geoms(self, name):
        """MeshCat node names of the visual geoms that move with joint `name` directly
        (its own link; for the gripper joint also the mimic finger)."""
        import pinocchio as pin
        jids = {self.model.getJointId(name)}
        for i in range(1, self.model.njoints):  # mimic joints follow their primary
            if self.model.names[i].startswith(name + "_"):
                jids.add(i)
        return [self.viz.getViewerNodeName(g, pin.GeometryType.VISUAL)
                for g in self.visual.geometryObjects if g.parentJoint in jids]

    def highlight(self, name, on=True, rgba=(1.0, 0.1, 0.1, 1.0)):
        if not hasattr(self, "_orig_color"):
            self._orig_color = {}
            import pinocchio as pin
            for g in self.visual.geometryObjects:
                self._orig_color[self.viz.getViewerNodeName(g, pin.GeometryType.VISUAL)] = list(g.meshColor)
        for node in self.joint_geoms(name):
            color = list(rgba) if on else self._orig_color[node]
            self.viz.viewer[node].set_property("color", [float(c) for c in color])

    def set(self, name, value):
        i = self.qidx.get(name)
        if i is not None:
            self.q[i] = value

    def display(self, q=None):
        if q is not None:
            self.q = np.asarray(q, dtype=float)
        self.viz.display(self.q)
