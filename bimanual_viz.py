#!/usr/bin/env python3
"""
bimanual_viz.py — both arms in one MeshCat scene, in the left arm's base frame, placed by
calib/bimanual.json. Follows the real arms (read-only: no torque, no writes), and shows the
calibration cubes where they were fitted, plus the base and fingertip frames.

    uv run python bimanual_viz.py          # live
    uv run python bimanual_viz.py --home   # no hardware: both at the home pose
"""
import argparse
import json
import time

import meshcat
import meshcat.geometry as g
import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer

import so107_yubi as sy


class Scene:
    """Both arms, table sketch, cubes and frames. show({side: {joint: rad}})."""

    def __init__(self):
        bi = json.load(open(sy.HERE / "calib" / "bimanual.json"))
        place = {"left": np.eye(4), "right": sy.base_transform()}
        self.vis = vis = meshcat.Visualizer()
        print(f"MeshCat: {vis.url()}", flush=True)
        self.arms = {}
        for s in sy.SIDES:
            cfg = sy.arm_config(s)
            model, visual, collision = sy.load_model(cfg.urdf)
            M = pin.SE3(place[s])
            for j in range(1, model.njoints):     # move everything attached to the world
                if model.parents[j] == 0:
                    model.jointPlacements[j] = M * model.jointPlacements[j]
            for geom in (visual, collision):
                for o in geom.geometryObjects:
                    if o.parentJoint == 0:
                        o.placement = M * o.placement
            mv = MeshcatVisualizer(model, collision, visual)
            mv.initViewer(viewer=vis)
            mv.loadViewerModel(rootNodeName=s)
            self.arms[s] = dict(cfg=cfg, model=model, mv=mv, idx=sy.q_index(model), data=model.createData())
            vis[f"frames/{s}_base"].set_object(g.triad(0.1))
            vis[f"frames/{s}_base"].set_transform(place[s])
            vis[f"frames/{s}_tip"].set_object(g.triad(0.05))
        for c in bi.get("cubes", []):
            n = f"cubes/{c['top_marker']}"
            vis[n].set_object(g.Box([c["size_m"]] * 3), g.MeshLambertMaterial(color=0xffaa00, opacity=0.9))
            vis[n].set_transform(np.array(c["T_left_cube"]))
        # rough table (not measured): the bases are clamped at its back edge; behind it is floor
        tr = meshcat.transformations.translation_matrix
        vis["table"].set_object(g.Box([1.1, 0.6, 0.01]), g.MeshLambertMaterial(color=0xe8e4da, opacity=0.6))
        vis["table"].set_transform(tr([-0.21, -0.24, -0.006]))
        vis["/Background"].set_property("top_color", [1, 1, 1])
        vis["/Background"].set_property("bottom_color", [0.9, 0.9, 0.9])
        vis["/Grid"].set_property("visible", False)
        vis["/Axes"].set_property("visible", False)
        # camera behind the arms, as the user sits (MeshCat's camera node is y-up: x, z, -y)
        vis["/Cameras/default"].set_transform(tr([-0.21, -0.1, 0.1]))
        vis["/Cameras/default/rotated/<object>"].set_property("position", [0.0, 0.6, -0.95])

    def show(self, qds):
        for s, qd in qds.items():
            a = self.arms[s]
            q = pin.neutral(a["model"])
            for n, v in qd.items():
                q[a["idx"][n]] = v
            a["mv"].display(q)
            pin.framesForwardKinematics(a["model"], a["data"], q)
            self.vis[f"frames/{s}_tip"].set_transform(
                a["data"].oMf[a["model"].getFrameId(a["cfg"].tip)].homogeneous)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", action="store_true", help="no hardware, show the home pose")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    scene, arms = Scene(), {}
    try:
        for s in sy.SIDES:
            cfg = sy.arm_config(s)
            if args.home:
                arms[s] = {k: v for k, v in json.load(open(cfg.home)).items() if not k.startswith("_")}
            else:
                from demo_motion import Arm
                arms[s] = Arm(cfg, sy.load_calib(cfg.calib, cfg.prefix), sy.urdf_joints(cfg.urdf))   # only reads
        if not args.no_open:
            scene.vis.open()
        while True:
            scene.show({s: a if args.home else {n: a.q_of(n, t) for n, t in a.ticks().items()}
                        for s, a in arms.items()})
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        for a in arms.values():
            if not args.home:
                a.close()


if __name__ == "__main__":
    main()
