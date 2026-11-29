#!/usr/bin/env python3
"""
build_urdf.py — SO107 arm (SO-101 + forearm roll) with the YUBI Lite SP gripper, for one
side of the bimanual setup (--side left|right; as-built options from ../arms.json).

Built from SO107_right_single.urdf (both arms are the same build), then every link / joint
name gets the side's prefix (right_link5 below is left_link5 on the left arm, etc.).

Takes the arm from the SO107 URDF (Lerobot-SO100-Arm, Fusion360 export) up to the
wrist-roll link `right_link5`, drops its stock gripper (L6_1 fixed jaw / L7_1 moving
jaw), and mounts the YUBI gripper from yubi-lite-sp's MuJoCo model (sim/so101_yubi).

Mounting transform (right_link5 -> YUBI `gripper` body frame)
------------------------------------------------------------
Both frames sit on the wrist-roll horn face, with the roll axis through the origin:
  - SO-101 `gripper` body: roll axis +z (pointing back into the wrist motor), gripper along -z.
  - SO107 `right_link5`:   roll axis +y (pointing back into the wrist motor), gripper along -y.
Fitting the SO-101 wrist-roll STS3215 mesh onto the SO107 wrist mesh (L5_1) gives a
0.24 mm mean error with no axial offset and a -2.8 deg turn about the roll axis
(the SO-101 gripper frame is itself 2.8 deg off its motor). So, at wrist roll = 0 the
YUBI gripper sits on this arm exactly as it does on the SO-101 sim at wrist_roll = 0.

Joints added
------------
  right_joint7    outer finger (finger_R), on the gripper motor horn. 0 = CAD pose
                  (fingers straight, pads ~20 mm apart), + opens, [-0.1134, 0.6632] rad.
  right_joint7_L  inner finger (finger_L), <mimic joint="right_joint7"> (1:1 gears).
                  Load with pinocchio.buildModelFromUrdf(..., mimic=True) to keep nq = 7.

Frames added (fixed): right_yubi_gripper (gripper body), right_gripper_tip (TCP, the
sim's `gripperframe` site), right_yubi_camera (MuJoCo convention: looks along -z, y up),
right_yubi_camera_optical (ROS optical: z forward, x right, y down).

Usage (inputs default to the copies in description/sources/, see its README):
    python description/build_urdf.py --side left
    python description/build_urdf.py --side left \
        --so107 ../alohamini_interface/Lerobot-SO100-Arm/hardware/SO107_urdf_description \
        --yubi  ~/workspace/yubi-lite-sp/sim/so101_yubi       # or from the upstream checkouts
"""
import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# right_link5 <- gripper-frame rotation (see docstring). Columns: images of the
# gripper-frame x, y, z axes in right_link5, then a ROLL_FIT_DEG turn about link5 +y.
ROLL_FIT_DEG = -2.8
# How the YUBI upper plate is screwed onto the wrist-roll horn, relative to the YUBI sim
# (the horn pattern allows 0/90/180/270). Positive = counter-clockwise looking at the
# gripper from its fingertips back toward the wrist (right-hand rule about link5 +y).
# +90: with wrist roll (ID 6) re-centred so camera-up reads tick 2048, this makes
# right_joint6 = 0 the camera-up pose (camera above the fingers). Default; per arm in ../arms.json.
MOUNT_DEG = 90.0
# As built, two brackets sit on their parent motor with the horn-side and back-side arms
# swapped vs the SO107 CAD: a 180 deg turn about the link's long axis (parallel to the
# link's +y, through x = <value>, z = 0; that line is both the next roll axis and the
# parent motor's mid-plane). Everything on the link (mesh, inertia, child joint origin)
# is turned with it, so everything distal turns 180 deg about that roll axis.
#   right_link3: elbow (ID 3) -> forearm roll (ID 4) bracket
#   right_link4: wrist flex (ID 5) -> wrist roll (ID 6) bracket
# Per arm in ../arms.json "build": {"flipped_links": {"link3": -0.018, "link4": 0.018}, "mount_deg": 90}
# (that is the left arm; offsets are the bracket's x in the link frame).
BASE_MAP = np.column_stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).astype(float)

ARM_MESHES = ["BASE_1", "L1_1", "L2_1", "L3_1", "L4_1", "L5_1"]  # L6_1/L7_1 = stock gripper, dropped


def f(v):
    return " ".join(f"{x:.9g}" for x in v)


def q2R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def R2rpy(R):
    # URDF rpy: R = Rz(yaw) Ry(pitch) Rx(roll)
    pitch = np.arcsin(-np.clip(R[2, 0], -1, 1))
    if abs(np.cos(pitch)) > 1e-9:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return np.array([roll, pitch, yaw])


def Ry(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def vec(s, default="0 0 0"):
    return np.array([float(x) for x in (s or default).split()])


def sub(parent, tag, **attrib):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrib.items()})


def add_mesh(link, mesh, rgba=None, pos=(0, 0, 0), rpy=(0, 0, 0), scale="1 1 1", collision=True, mat_name=None):
    kinds = ["visual", "collision"] if collision else ["visual"]
    for kind in kinds:
        el = sub(link, kind)
        sub(el, "origin", xyz=f(pos), rpy=f(rpy))
        g = sub(el, "geometry")
        sub(g, "mesh", filename=f"package://meshes/{mesh}.stl", scale=scale)
        if kind == "visual" and rgba is not None:
            m = sub(el, "material", name=mat_name or f"mat_{mesh}")
            sub(m, "color", rgba=rgba)


def add_inertial(link, inertial_el):
    pos = vec(inertial_el.get("pos"))
    ixx, iyy, izz, ixy, ixz, iyz = vec(inertial_el.get("fullinertia"))
    el = sub(link, "inertial")
    sub(el, "origin", xyz=f(pos), rpy="0 0 0")
    sub(el, "mass", value=inertial_el.get("mass"))
    sub(el, "inertia", ixx=ixx, iyy=iyy, izz=izz, ixy=ixy, ixz=ixz, iyz=iyz)


def rpy2R(rpy):
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ryy = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ryy @ Rx


def flip_link(robot, link_name, R, t):
    """Rigidly move everything expressed in `link_name`'s frame by p -> R p + t:
    its visual/collision/inertial origins and the origins of joints whose parent it is.
    (The inertia tensor is left as is: R is diag(+-1), which only flips products of inertia,
    and the SO107 export's inertias are rough anyway.)"""
    def move(origin):
        xyz = vec(origin.get("xyz"))
        rpy = vec(origin.get("rpy"))
        origin.set("xyz", f(R @ xyz + t))
        origin.set("rpy", f(R2rpy(R @ rpy2R(rpy))))
    link = next(l for l in robot.findall("link") if l.get("name") == link_name)
    for el in link:
        if el.find("origin") is not None:
            move(el.find("origin"))
    for j in robot.findall("joint"):
        if j.find("parent").get("link") == link_name:
            move(j.find("origin"))


def fixed_joint(robot, name, parent, child, xyz, rpy):
    j = sub(robot, "joint", name=name, type="fixed")
    sub(j, "origin", xyz=f(xyz), rpy=f(rpy))
    sub(j, "parent", link=parent)
    sub(j, "child", link=child)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so107", default=str(HERE / "sources" / "SO107_urdf_description"),
                    help="SO107_urdf_description dir (has urdf/ and meshes/); default: the copy in sources/")
    ap.add_argument("--yubi", default=str(HERE / "sources" / "so101_yubi"),
                    help="yubi-lite-sp sim/so101_yubi dir (so101_yubi.xml + assets/); default: the copy in sources/")
    ap.add_argument("--side", required=True, choices=("left", "right"))
    ap.add_argument("--out", default=None, help="default urdf/so107_yubi_<side>.urdf")
    ap.add_argument("--no-flips", action="store_true", help="use the SO107 CAD's bracket orientations (ignore flipped_links)")
    ap.add_argument("--mount-deg", type=float, default=None,
                    help="gripper rotation on the wrist horn vs the YUBI sim (deg about link5 +y); default from arms.json")
    args = ap.parse_args()
    build = json.load(open(HERE.parent / "arms.json"))[args.side].get("build")
    if build is None and not (args.no_flips and args.mount_deg is not None):
        raise SystemExit(f"arms.json has no as-built options for the {args.side} arm yet: add its \"build\" "
                         f"(flipped_links, mount_deg), or pass --no-flips --mount-deg N")
    build = build or {}
    flipped = {} if args.no_flips else {f"right_{k}": v for k, v in build.get("flipped_links", {}).items()}
    mount_deg = args.mount_deg if args.mount_deg is not None else build.get("mount_deg", MOUNT_DEG)
    if args.out is None:
        args.out = str(HERE / "urdf" / f"so107_yubi_{args.side}.urdf")

    so107 = Path(args.so107).expanduser()
    yubi = Path(args.yubi).expanduser()
    out = Path(args.out)
    mesh_out = out.parent.parent / "meshes"
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh_out.mkdir(parents=True, exist_ok=True)

    # ---- arm: SO107 without its stock gripper ----
    robot = ET.parse(so107 / "urdf" / "SO107_right_single.urdf").getroot()
    robot.set("name", "so107_yubi_right")
    for el in list(robot):
        if (el.tag == "link" and el.get("name") == "right_link6") or (el.tag == "joint" and el.get("name") == "right_joint7"):
            robot.remove(el)
    link5 = next(l for l in robot.findall("link") if l.get("name") == "right_link5")
    for el in list(link5):
        link5.remove(el)
    # Mass now lives on right_yubi_gripper; keep a tiny placeholder so link5 stays a valid body.
    ine = sub(link5, "inertial")
    sub(ine, "origin", xyz="0 0 0", rpy="0 0 0")
    sub(ine, "mass", value="0.001")
    sub(ine, "inertia", ixx="1e-8", iyy="1e-8", izz="1e-8", ixy="0", ixz="0", iyz="0")
    for m in ARM_MESHES:
        shutil.copy2(so107 / "meshes" / f"{m}.stl", mesh_out / f"{m}.stl")

    for link_name, x0 in flipped.items():
        flip_link(robot, link_name, np.diag([-1.0, 1.0, -1.0]), np.array([2 * x0, 0.0, 0.0]))

    # ---- gripper: from the YUBI MJCF ----
    mj = ET.parse(yubi / "so101_yubi.xml").getroot()
    mats = {m.get("name"): m.get("rgba") for m in mj.iter("material")}
    meshfile = {m.get("name") or Path(m.get("file")).stem: m.get("file") for m in mj.iter("mesh")}
    gbody = next(b for b in mj.iter("body") if b.get("name") == "gripper")

    def body_meshes(body, link):
        used = set()
        for g in body.findall("geom"):
            if g.get("type") != "mesh" or g.get("class") == "collision":
                continue
            mesh = g.get("mesh")
            has_col = any(c.get("mesh") == mesh and c.get("class") == "collision" for c in body.findall("geom"))
            R = q2R(vec(g.get("quat"), "1 0 0 0"))
            add_mesh(link, mesh, rgba=mats.get(g.get("material")), pos=vec(g.get("pos")), rpy=R2rpy(R),
                     collision=has_col, mat_name=g.get("material"))
            used.add(mesh)
        for mesh in used:
            shutil.copy2(yubi / "assets" / meshfile[mesh], mesh_out / f"{mesh}.stl")

    R_mount = Ry(ROLL_FIT_DEG + mount_deg) @ BASE_MAP
    grip = sub(robot, "link", name="right_yubi_gripper")
    add_inertial(grip, gbody.find("inertial"))
    body_meshes(gbody, grip)
    fixed_joint(robot, "right_yubi_mount", "right_link5", "right_yubi_gripper", (0, 0, 0), R2rpy(R_mount))

    # fingers
    for bname, jname, link_name, mimic in [("finger_R", "right_joint7", "right_finger_R", None),
                                           ("finger_L", "right_joint7_L", "right_finger_L", "right_joint7")]:
        b = next(x for x in gbody.iter("body") if x.get("name") == bname)
        mjj = b.find("joint")
        lo, hi = vec(mjj.get("range"))
        link = sub(robot, "link", name=link_name)
        add_inertial(link, b.find("inertial"))
        body_meshes(b, link)
        j = sub(robot, "joint", name=jname, type="revolute")
        sub(j, "origin", xyz=f(vec(b.get("pos"))), rpy="0 0 0")
        sub(j, "parent", link="right_yubi_gripper")
        sub(j, "child", link=link_name)
        axis = vec(mjj.get("axis"))
        sub(j, "axis", xyz=f(axis / np.linalg.norm(axis)))
        sub(j, "limit", lower=lo, upper=hi, effort="2.94", velocity="5")
        if mimic:
            sub(j, "mimic", joint=mimic, multiplier="1", offset="0")

    # TCP + camera frames
    site = next(s for s in gbody.iter("site") if s.get("name") == "gripperframe")
    sub(robot, "link", name="right_gripper_tip")
    fixed_joint(robot, "right_gripper_tip_joint", "right_yubi_gripper", "right_gripper_tip", vec(site.get("pos")), (0, 0, 0))

    cam = next(c for c in gbody.iter("camera") if c.get("name") == "yubi_camera")
    Rc = q2R(vec(cam.get("quat")))
    sub(robot, "link", name="right_yubi_camera")
    fixed_joint(robot, "right_yubi_camera_joint", "right_yubi_gripper", "right_yubi_camera", vec(cam.get("pos")), R2rpy(Rc))
    sub(robot, "link", name="right_yubi_camera_optical")
    fixed_joint(robot, "right_yubi_camera_optical_joint", "right_yubi_camera", "right_yubi_camera_optical",
                (0, 0, 0), (np.pi, 0, 0))

    # side prefix on every link / joint name (the source and everything above use right_)
    robot.set("name", f"so107_yubi_{args.side}")
    if args.side != "right":
        for el in robot.iter():
            for attr in ("name", "link", "joint"):
                v = el.get(attr)
                if v and v.startswith("right_"):
                    el.set(attr, args.side + "_" + v[len("right_"):])

    ET.indent(robot, space="  ")
    header = ("<?xml version='1.0' encoding='utf-8'?>\n"
              "<!-- Generated by description/build_urdf.py; do not edit by hand.\n"
              "     Arm: SO107_right_single.urdf (Lerobot-SO100-Arm). Gripper: yubi-lite-sp sim/so101_yubi\n"
              "     (YUBI Lite, CERN-OHL-W v2; SO-101 STS3215 mesh from TheRobotStudio/SO-ARM100, Apache-2.0). -->\n")
    out.write_text(header + ET.tostring(robot, encoding="unicode") + "\n")
    print(f"wrote {out} and {len(list(mesh_out.glob('*.stl')))} meshes in {mesh_out}")


if __name__ == "__main__":
    main()
