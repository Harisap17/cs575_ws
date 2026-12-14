"""Go2 flat-ground velocity controller in FL/FR/RL/RR policy order."""

from pathlib import Path

import numpy as np

from ._motors import OnnxPolicy, bind_motors, vector


POLICY = Path(__file__).resolve().parents[1] / "assets/go2/velocity_flat/policy.onnx"


class Go2Controller:
    policy_dt = 0.020
    actuator_names = tuple(f"go2_{leg}_{joint}" for leg in ("FL", "FR", "RL", "RR")
                           for joint in ("hip", "thigh", "calf"))
    joint_names = tuple(name + "_joint" for name in actuator_names)

    def __init__(self, model, policy_path=POLICY):
        _, self.actuator_ids, self.qpos_ids, self.dof_ids = bind_motors(
            model, self.joint_names, self.actuator_names
        )
        self.base_id = model.body("go2_base_link").id
        self.gyro = model.sensor("go2_imu_gyro").id
        self.gyro_adr = int(model.sensor_adr[self.gyro])
        self.q_home = np.array([-0.1, 0.9, -1.8, 0.1, 0.9, -1.8] * 2)
        self.kp = np.tile([20, 20, 40], 4)
        self.kd = np.tile([1, 1, 2], 4)
        self.policy = OnnxPolicy(policy_path, "obs", "actions", 45, 12)
        self.reset()

    def reset(self):
        self.prev_action = np.zeros(12, dtype=np.float32)
        self.q_des = self.q_home.copy()

    def observation(self, data, command):
        rotation = data.xmat[self.base_id].reshape(3, 3)
        return np.concatenate((
            data.sensordata[self.gyro_adr:self.gyro_adr + 3], -rotation[2, :],
            vector(command, 3, "Go2 velocity command"), data.qpos[self.qpos_ids] - self.q_home,
            data.qvel[self.dof_ids], self.prev_action,
        )).astype(np.float32)

    def update_policy(self, data, command):
        """Refresh desired positions once per 20 ms of simulated time."""
        self.prev_action = self.policy(self.observation(data, command))
        self.q_des = self.q_home + 0.5 * self.prev_action

    def compute_torques(self, data):
        """Return torques in policy order for scattering to actuator_ids."""
        torque = self.kp * (self.q_des - data.qpos[self.qpos_ids]) - self.kd * data.qvel[self.dof_ids]
        return np.clip(torque, -23.5, 23.5)
