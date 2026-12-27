"""Decoupled G1 locomotion with independent arm and finger targets."""

from pathlib import Path

import numpy as np

from ._motors import OnnxPolicy, bind_motors, vector


POLICIES = (Path(__file__).resolve().parents[2] / "external/GR00T-WholeBodyControl"
            / "decoupled_wbc/sim2mujoco/resources/robots/g1/policy")
LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARMS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw")
FINGERS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")


def paired_names(joints):
    return tuple(f"g1_{side}_{joint}_joint" for side in ("left", "right") for joint in joints)


class G1Controller:
    policy_dt = 0.020
    arm_names = paired_names(ARMS)
    finger_names = paired_names(tuple("hand_" + name for name in FINGERS))
    body_names = paired_names(LEGS) + tuple(f"g1_waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")) + arm_names
    joint_names = body_names + finger_names

    def __init__(self, model, policy_dir=POLICIES):
        joints, self.actuator_ids, self.qpos_ids, self.dof_ids = bind_motors(
            model, self.joint_names, self.joint_names
        )
        self.base_id = model.body("g1_pelvis").id
        self.gyro_adr = int(model.sensor("g1_imu-pelvis-angular-velocity").adr[0])
        self.q_ref = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2 + [0.0] * 3)
        self.body_ref = np.pad(self.q_ref, (0, 14))
        self.kp = np.array([150, 150, 150, 200, 40, 40] * 2 + [250] * 3
                           + [100, 100, 40, 40, 20, 20, 20] * 2 + [2, 1, 1, 1, 1, 1, 1] * 2)
        self.kd = np.array([2, 2, 2, 4, 2, 2] * 2 + [5] * 3
                           + [5, 5, 2, 2, 2, 2, 2] * 2 + [0.5, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2] * 2)
        self.torque_bounds = np.where(model.jnt_actfrclimited[joints, None],
                                      model.jnt_actfrcrange[joints], [-np.inf, np.inf])
        self.policies = {name: OnnxPolicy(Path(policy_dir) / f"GR00T-WholeBodyControl-{name}.onnx",
                                          "input", "output", 516, 15)
                         for name in ("Balance", "Walk")}
        self.reset()

    def reset(self):
        self.history = np.zeros((6, 86), dtype=np.float32)
        self.prev_action = np.zeros(15, dtype=np.float32)
        self.q_des = np.pad(self.q_ref, (0, 28))
        self.mode = "Balance"

    def set_upper_body_targets(self, arms, fingers):
        """Set radians in arm_names and finger_names order."""
        arms = vector(arms, 14, "G1 arm targets")
        fingers = vector(fingers, 14, "G1 finger targets")
        self.q_des[15:29] = arms
        self.q_des[29:] = fingers

    def update_policy(self, data, command, height=0.74, torso_rpy=(0, 0, 0)):
        """Refresh the lower-body targets once per 20 ms of simulated time."""
        velocity = vector(command, 3, "G1 velocity command")
        height = vector([height], 1, "G1 height")
        torso_rpy = vector(torso_rpy, 3, "G1 torso RPY")
        rotation = data.xmat[self.base_id].reshape(3, 3)
        frame = np.concatenate((
            velocity * [2, 2, 0.5], height, torso_rpy,
            0.5 * data.sensordata[self.gyro_adr:self.gyro_adr + 3], -rotation[2, :],
            data.qpos[self.qpos_ids[:29]] - self.body_ref,
            0.05 * data.qvel[self.dof_ids[:29]], self.prev_action,
        )).astype(np.float32)
        history = np.concatenate((self.history[1:], frame[None, :]))
        mode = "Balance" if np.linalg.norm(velocity) < 0.05 else "Walk"
        self.prev_action = self.policies[mode](history.reshape(-1))
        self.history = history
        self.mode = mode
        self.q_des[:15] = self.q_ref + 0.25 * self.prev_action

    def position_targets(self):
        """Return 43 desired angles in joint_names order, aligned with actuator_ids."""
        return self.q_des.copy()

    def compute_torques(self, data):
        torque = self.kp * (self.q_des - data.qpos[self.qpos_ids]) - self.kd * data.qvel[self.dof_ids]
        return np.clip(torque, self.torque_bounds[:, 0], self.torque_bounds[:, 1])
