"""Single MuJoCo world with independently commanded G1 and Go2 policies."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from controllers.g1_controller import G1Controller
from controllers.go2_controller import Go2Controller
from .scene_builder import SCENE


@dataclass(frozen=True)
class BodyState:
    position: np.ndarray
    quaternion: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray


@dataclass(frozen=True)
class ContactForce:
    geom1: str
    geom2: str
    distance: float
    force: np.ndarray
    torque: np.ndarray


class CoopEnv:
    physics_dt = 0.005
    decimation = 4

    def __init__(self, scene_path=SCENE, *, clear_course=False):
        self.model = mj.MjModel.from_xml_path(str(scene_path))
        if not np.isclose(self.model.opt.timestep, self.physics_dt, rtol=0, atol=1e-12):
            raise ValueError("CoopEnv requires a 5 ms MuJoCo timestep")
        self.data = mj.MjData(self.model)
        self.g1 = G1Controller(self.model)
        self.go2 = Go2Controller(self.model)
        self.body_ids = {name: self.model.body(body).id for name, body in
                         (("g1", "g1_pelvis"), ("go2", "go2_base_link"), ("payload", "payload"))}
        self.grasp_ids = np.array([self.model.equality(f"grasp_{side}_weld").id
                                   for side in ("left", "right")])
        self._grasp_defaults = self.model.eq_data[self.grasp_ids].copy()
        self.home = self.model.key("home").id
        self.clear_course = clear_course
        if clear_course:
            # Relocate the pedestal and its payload as a pair, preserving their support.
            self.model.body("pedestal").pos[1] += 3.0
        self.reset()

    def reset(self):
        self.model.eq_data[self.grasp_ids] = self._grasp_defaults
        mj.mj_resetDataKeyframe(self.model, self.data, self.home)
        if self.clear_course:
            self.data.joint("payload_free").qpos[1] += 3.0
        self.g1.reset()
        self.go2.reset()
        self.steps = 0
        mj.mj_forward(self.model, self.data)

    def engage_grasp(self):
        """Capture both measured wrist-to-payload poses without teleporting the beam."""
        if self.is_grasping():
            return
        m, d = self.model, self.data
        mj.mj_kinematics(m, d)
        payload = self.body_ids["payload"]
        for eq in self.grasp_ids:
            wrist = m.eq_obj1id[eq]
            relative_quat = np.empty(4)
            inverse_quat = np.empty(4)
            mj.mju_negQuat(inverse_quat, d.xquat[wrist])
            mj.mju_mulQuat(relative_quat, inverse_quat, d.xquat[payload])
            wrist_rotation = d.xmat[wrist].reshape(3, 3)
            beam_rotation = d.xmat[payload].reshape(3, 3)
            # Locate the solver anchor near each hand along the beam axis.
            along_beam = beam_rotation[:, 0] @ (d.xpos[wrist] - d.xpos[payload])
            anchor = np.array([np.clip(along_beam, -0.55, 0.55), 0, 0])
            anchor_world = d.xpos[payload] + beam_rotation @ anchor
            m.eq_data[eq, :3] = anchor
            m.eq_data[eq, 3:6] = wrist_rotation.T @ (anchor_world - d.xpos[wrist])
            m.eq_data[eq, 6:10] = relative_quat
        d.eq_active[self.grasp_ids] = True
        mj.mj_forward(m, d)

    def release_grasp(self):
        """Disable both welds and leave the payload under normal dynamics."""
        self.data.eq_active[self.grasp_ids] = False
        mj.mj_forward(self.model, self.data)

    def is_grasping(self):
        return bool(self.data.eq_active[self.grasp_ids].all())

    def step(self, g1_command=(0, 0, 0), go2_command=(0, 0, 0), *,
             base_height=0.74, torso_rpy=(0, 0, 0)):
        """Advance one physics tick. Sample locomotion commands every fourth call."""
        if self.steps % self.decimation == 0:
            self.g1.update_policy(self.data, g1_command, base_height, torso_rpy)
            self.go2.update_policy(self.data, go2_command)
        for controller in (self.g1, self.go2):
            self.data.ctrl[controller.actuator_ids] = controller.compute_torques(self.data)
        mj.mj_step(self.model, self.data)
        self.steps += 1
        # Refresh poses, sensors and contacts at the integrated configuration.
        mj.mj_forward(self.model, self.data)

    def body_states(self):
        """Return detached body snapshots with world-frame velocities and wxyz pose."""
        states = {}
        for name, body_id in self.body_ids.items():
            velocity = np.empty(6)
            mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_XBODY, body_id, velocity, 0)
            states[name] = BodyState(self.data.xpos[body_id].copy(), self.data.xquat[body_id].copy(),
                                     velocity[3:], velocity[:3])
        return states

    def contact_forces(self):
        """Return detached wrenches in the contact frame (normal force first)."""
        forces = []
        for i, contact in enumerate(self.data.contact):
            wrench = np.empty(6)
            mj.mj_contactForce(self.model, self.data, i, wrench)
            a, b = (self.model.geom(int(gid)).name or f"geom#{gid}" for gid in contact.geom)
            forces.append(ContactForce(a, b, contact.dist, wrench[:3], wrench[3:]))
        return forces
