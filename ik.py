"""
ik.py — inverse kinematics and clearance checks for the SO107 + YUBI arm (Pinocchio).

  IK      damped least squares on a frame (default right_gripper_tip): full 6D pose over
          the six arm joints (pan .. wrist roll; the gripper is left as it is), joint limits
          enforced every step, a small null-space pull toward a rest posture, warm-started
          from the previous solution so paths come out continuous.
  Clearance  lowest point of the moving links above the table (z = 0 at the base) and the
          gap between the wrist/gripper and the base/shoulder/upper arm, from the collision
          meshes (vertices subsampled).

World frame = URDF base frame: +z up, -y is "forward" (the way the arm points at home), x to the side.
"""
import numpy as np
import pinocchio as pin

import so107_yubi as sy

TIP = "right_gripper_tip"
ARM_JOINTS = ["right_joint1", "right_joint2", "right_joint3", "right_joint4", "right_joint5", "right_joint6"]


class IK:
    def __init__(self, model, lim, frame=TIP, joints=ARM_JOINTS, rot_weight=0.3, damping=0.02, posture_gain=0.05):
        """lim: {joint: (lo, hi)} rad (URDF limits narrowed by calibration soft limits)."""
        self.model, self.data = model, model.createData()
        self.fid = model.getFrameId(frame)
        jids = [model.getJointId(n) for n in joints]
        self.qi = np.array([model.joints[j].idx_q for j in jids])
        self.vi = np.array([model.joints[j].idx_v for j in jids])
        self.joints = list(joints)
        self.lo = np.array([lim[n][0] for n in joints])
        self.hi = np.array([lim[n][1] for n in joints])
        self.w = np.r_[np.ones(3), rot_weight * np.ones(3)]
        self.lam2 = damping ** 2
        self.k_post = posture_gain

    def to_q(self, qd, base=None):
        q = pin.neutral(self.model) if base is None else np.array(base, dtype=float)
        idx = sy.q_index(self.model)
        for n, v in qd.items():
            if n in idx:
                q[idx[n]] = v
        return q

    def to_dict(self, q):
        idx = sy.q_index(self.model)
        return {n: float(q[idx[n]]) for n in idx if not n.endswith("_L")}

    def fk(self, q, frame=None):
        pin.framesForwardKinematics(self.model, self.data, q)
        return self.data.oMf[self.fid if frame is None else self.model.getFrameId(frame)].copy()

    @staticmethod
    def error(target, M):
        """(position error m, rotation error rad), both in world axes."""
        return target.translation - M.translation, pin.log3(target.rotation @ M.rotation.T)

    def solve(self, target, q0, posture=None, iters=60, tol_p=2e-4, tol_r=2e-3):
        """target: pin.SE3 of the frame in world. Returns (q, pos_err_m, rot_err_rad)."""
        m, d = self.model, self.data
        q = np.array(q0, dtype=float)
        qa = q[self.qi]
        post = qa.copy() if posture is None else np.asarray(posture, dtype=float)[self.qi]
        for _ in range(iters):
            q[self.qi] = qa
            pin.computeJointJacobians(m, d, q)
            pin.updateFramePlacements(m, d)
            ep, er = self.error(target, d.oMf[self.fid])
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                break
            J = pin.getFrameJacobian(m, d, self.fid, pin.LOCAL_WORLD_ALIGNED)[:, self.vi]
            Jw = self.w[:, None] * J
            e = self.w * np.r_[ep, er]
            JJt = Jw @ Jw.T + self.lam2 * np.eye(6)
            Jp = Jw.T @ np.linalg.solve(JJt, np.eye(6))
            dq = Jp @ e + (np.eye(len(qa)) - Jp @ Jw) @ (self.k_post * (post - qa))
            step = np.linalg.norm(dq)
            if step > 0.2:
                dq *= 0.2 / step
            qa = np.clip(qa + dq, self.lo, self.hi)
        q[self.qi] = qa
        ep, er = self.error(target, self.fk(q))
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))


class Clearance:
    """Table height and self-clearance from the collision meshes (subsampled vertices)."""

    MOVING_MIN_JOINT = 3      # geometries on elbow and beyond count for the table check
    SELF_A = {5, 6, 7, 8}     # wrist (link4) + gripper + fingers (model joint ids) ...
    SELF_B = {0, 1, 2}        # ... vs base, shoulder, upper arm

    def __init__(self, model, collision, max_pts=400):
        self.model, self.data = model, model.createData()
        self.geom, self.gdata = collision, pin.GeometryData(collision)
        self.pts = []
        rng = np.random.default_rng(0)
        for g in collision.geometryObjects:
            v = np.asarray(g.geometry.vertices())
            if len(v) > max_pts:
                v = v[rng.choice(len(v), max_pts, replace=False)]
            self.pts.append((g.parentJoint, v))

    def check(self, q):
        """(lowest z of the moving links m, min gap wrist/gripper <-> base/shoulder/upper arm m)."""
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata)
        world = []
        for (pj, v), M in zip(self.pts, self.gdata.oMg):
            world.append((pj, v @ M.rotation.T + M.translation))
        zmin = min(w[:, 2].min() for pj, w in world if pj >= self.MOVING_MIN_JOINT)
        a = np.vstack([w for pj, w in world if pj in self.SELF_A])
        b = np.vstack([w for pj, w in world if pj in self.SELF_B])
        from scipy.spatial import cKDTree
        gap = float(cKDTree(b).query(a, k=1)[0].min())
        return float(zmin), gap
