"""
so107_yubi.py — shared bits for the SO107 right arm with the YUBI Lite SP gripper.

  - URDF / model loading (Pinocchio, with the inner finger as a mimic joint so nq = 7)
  - calibration JSON loading (accepts both right_jointN and legacy S1..S7 keys)
  - tick <-> rad mapping (same linear range mapping as alohamini's so100_system)
  - a small MeshCat viewer

Servo IDs: 1 shoulder pan, 2 shoulder lift, 3 elbow, 4 forearm roll, 5 wrist flex,
6 wrist roll, 7 gripper (YUBI outer finger, on the gripper STS3215 horn).
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DESCRIPTION_DIR = HERE / "description"
URDF_PATH = DESCRIPTION_DIR / "urdf" / "so107_yubi_right.urdf"
DEFAULT_PORT = "/dev/tty.usbmodem58FD0163331"
DEFAULT_CALIB = HERE / "calib" / "right_arm.json"

ADDR_TORQUE_ENABLE = 40
ADDR_PRESENT_POSITION = 56

SHORT_NAMES = {
    "right_joint1": "pan", "right_joint2": "lift", "right_joint3": "elbow",
    "right_joint4": "f_roll", "right_joint5": "w_flex", "right_joint6": "w_roll",
    "right_joint7": "grip",
}


def urdf_joints(urdf_path=URDF_PATH, side_prefix="right_"):
    """Actuated (revolute, non-mimic) joints in URDF order: [(name, lower, upper)]."""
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


def load_calib(path=DEFAULT_CALIB, side_prefix="right_"):
    """{urdf_joint_name: {id, drive_mode, range_min, range_max, ...}}; S1..S7 -> right_joint1..7."""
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
    span = float(c["range_max"] - c["range_min"]) or 1.0
    a = (raw - c["range_min"]) / span if int(c.get("drive_mode", 0)) == 0 else (c["range_max"] - raw) / span
    if clamp:
        a = min(max(a, 0.0), 1.0)
    return lower + a * (upper - lower)


def soft_limits(c, lower, upper):
    """URDF limits narrowed by optional calibration soft_min / soft_max (rad), e.g. where a
    cable or a physical stop ends the travel before the URDF does."""
    return max(lower, c.get("soft_min", lower)), min(upper, c.get("soft_max", upper))


def rad_to_ticks(q, c, lower, upper):
    if is_full_turn(c):
        return int(round(_center(c) + _sign(c) * q * TICKS_PER_TURN / (2 * np.pi))) % TICKS_PER_TURN
    a = min(max((q - lower) / ((upper - lower) or 1e-9), 0.0), 1.0)
    span = c["range_max"] - c["range_min"]
    raw = c["range_min"] + a * span if int(c.get("drive_mode", 0)) == 0 else c["range_max"] - a * span
    return int(round(raw))


def load_model(urdf_path=URDF_PATH):
    import pinocchio as pin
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

    def __init__(self, urdf_path=URDF_PATH, open_browser=True):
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
