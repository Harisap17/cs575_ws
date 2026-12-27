"""Dual-arm differential IK and world-frame grasp targets for the articulated G1."""

import mujoco as mj
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from controllers.g1_controller import G1Controller
from envs.scene_builder import SCENE


def minimum_jerk(fraction):
    """Quintic blend with zero endpoint velocity and acceleration."""
    u = np.clip(fraction, 0.0, 1.0)
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


def interpolate_pose(start, end, fraction):
    """Minimum-jerk translation and shortest-arc rotation between SE(3) waypoints."""
    start, end = np.asarray(start), np.asarray(end)
    blend = minimum_jerk(fraction)
    pose = np.eye(4)
    relative = end[:3, :3] @ start[:3, :3].T
    pose[:3, :3] = Rotation.from_rotvec(blend * Rotation.from_matrix(relative).as_rotvec()).as_matrix() @ start[:3, :3]
    pose[:3, 3] = (1 - blend) * start[:3, 3] + blend * end[:3, 3]
    return pose


def finger_targets(fraction):
    """Blend open to closed in G1Controller.finger_names order (radians)."""
    left = np.array([0.0, 0.80, 1.35, -1.05, -1.15, -1.05, -1.15])
    return minimum_jerk(fraction) * np.concatenate((left, -left))


def body_transform(data, body_id):
    """Return world-from-body transform after a MuJoCo position update."""
    transform = np.eye(4)
    transform[:3, :3] = data.xmat[body_id].reshape(3, 3)
    transform[:3, 3] = data.xpos[body_id]
    return transform


class G1ArmIK:
    wrist_names = ("g1_left_wrist_yaw_link", "g1_right_wrist_yaw_link")

    def __init__(self, model=None, *, damping=0.025, rotation_weight=0.20):
        if damping <= 0 or rotation_weight <= 0:
            raise ValueError("IK damping and rotation weight must be positive")
        self.model = model if model is not None else mj.MjModel.from_xml_path(str(SCENE))
        self._scratch = mj.MjData(self.model)
        self.wrist_ids = tuple(self.model.body(name).id for name in self.wrist_names)
        joints = [self.model.joint(name).id for name in G1Controller.arm_names]
        self.qpos_ids = self.model.jnt_qposadr[joints].reshape(2, 7)
        self.dof_ids = self.model.jnt_dofadr[joints].reshape(2, 7)
        self.limits = self.model.jnt_range[joints].reshape(2, 7, 2)
        self.damping = damping
        self.rotation_weight = rotation_weight
        self._jac_position = np.empty((3, self.model.nv))
        self._jac_rotation = np.empty((3, self.model.nv))

    def wrist_transforms(self, data):
        return np.stack([body_transform(data, wrist) for wrist in self.wrist_ids])

    def solve(self, data, world_wrists, *, seed=None, iterations=12, max_step=None, bounded=False):
        """Return 14 radian targets, with only arm joints changed in scratch state."""
        world_wrists = np.asarray(world_wrists, dtype=float)
        if world_wrists.shape != (2, 4, 4) or not np.isfinite(world_wrists).all():
            raise ValueError("Expected two finite 4x4 world wrist transforms")
        if iterations < 1:
            raise ValueError("At least one IK iteration is required")
        d = self._scratch
        d.qpos[:] = data.qpos
        if seed is not None:
            seed = np.asarray(seed, dtype=float)
            if seed.shape != (14,) or not np.isfinite(seed).all():
                raise ValueError("Expected 14 finite arm seed angles")
            d.qpos[self.qpos_ids] = seed.reshape(2, 7)
        lower = self.limits[:, :, 0]
        upper = self.limits[:, :, 1]
        initial = np.clip(d.qpos[self.qpos_ids], lower, upper)
        d.qpos[self.qpos_ids] = initial
        if max_step is not None:
            if not np.isfinite(max_step) or max_step <= 0:
                raise ValueError("The arm step limit must be finite and positive")
            lower = np.maximum(lower, initial - max_step)
            upper = np.minimum(upper, initial + max_step)
        damping = self.damping**2 * np.eye(6)
        for _ in range(iterations):
            mj.mj_kinematics(self.model, d)
            mj.mj_comPos(self.model, d)
            converged = True
            for side, wrist in enumerate(self.wrist_ids):
                goal = world_wrists[side]
                dp = goal[:3, 3] - d.xpos[wrist]
                dr = Rotation.from_matrix(goal[:3, :3] @ d.xmat[wrist].reshape(3, 3).T).as_rotvec()
                if np.linalg.norm(dp) < 0.0005 and np.linalg.norm(dr) < 0.005:
                    continue
                converged = False
                mj.mj_jacBody(self.model, d, self._jac_position, self._jac_rotation, wrist)
                dofs = self.dof_ids[side]
                jacobian = np.vstack((self._jac_position[:, dofs], self.rotation_weight * self._jac_rotation[:, dofs]))
                error = np.concatenate((dp, self.rotation_weight * dr))
                if bounded:
                    angles = d.qpos[self.qpos_ids[side]]
                    low = np.maximum(lower[side] - angles, -0.12)
                    high = np.minimum(upper[side] - angles, 0.12)
                    free = high - low > 1e-10
                    update = np.zeros(7)
                    if free.any():
                        count = np.count_nonzero(free)
                        augmented = np.vstack((jacobian[:, free], self.damping * np.eye(count)))
                        update[free] = lsq_linear(
                            augmented, np.r_[error, np.zeros(count)],
                            bounds=(low[free], high[free]), method="bvls",
                        ).x
                else:
                    update = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, error)
                update /= max(1.0, np.max(np.abs(update)) / 0.16)
                indices = self.qpos_ids[side]
                d.qpos[indices] = np.clip(d.qpos[indices] + update, lower[side], upper[side])
            if converged:
                break
        return d.qpos[self.qpos_ids].ravel()

    def stabilize(self, data, world_payload_des, payload_wrists, **solve_options):
        """Track two payload-relative grasps using the measured floating base and waist."""
        return self.solve(data, np.asarray(world_payload_des) @ np.asarray(payload_wrists), **solve_options)
