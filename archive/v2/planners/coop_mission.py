"""Sensor-gated cooperative beam handling at the 50 Hz policy boundary."""

from dataclasses import dataclass, field
from enum import StrEnum

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .g1_arm_ik import G1ArmIK, body_transform, finger_targets, interpolate_pose, minimum_jerk


class Phase(StrEnum):
    PICKUP = "PICKUP"
    ALIGN_AND_LOAD = "ALIGN_AND_LOAD"
    COOP_TRANSPORT = "COOP_TRANSPORT"
    DECEL_AND_SETTLE = "DECEL_AND_SETTLE"
    UNLOAD_AND_PLACE = "UNLOAD_AND_PLACE"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"


@dataclass
class Commands:
    g1: np.ndarray = field(default_factory=lambda: np.zeros(3))
    go2: np.ndarray = field(default_factory=lambda: np.zeros(3))
    height: float = 0.74
    torso_rpy: tuple = (0.0, 0.0, 0.0)


class CoopMissionPlanner:
    """Drive an already staged cooperative scene through a complete mission."""

    rear_station = -0.35
    load_station = 0.50
    front_station = 0.55
    support_threshold = 3.0
    policy_dt = 0.020
    deck_force_target = 10.469
    transport_preload = 0.175
    transport_rear_drop = 0.023
    transport_feedforward = 1.12
    transport_station_lead = 0.020
    transport_reference_weight = 0.40
    lift_posture_gain = 0.075
    placement_posture_gain = 0.070

    def __init__(self, env, *, distance=1.5):
        self.env = env
        self.model = env.model
        self.data = env.data
        self.ik = G1ArmIK(self.model)
        self.placement_ik = G1ArmIK(self.model, rotation_weight=0.17)
        self.distance = distance
        self.phase = Phase.PICKUP
        self.phase_start = self.data.time
        self.transitions = [(float(self.data.time), self.phase.value)]
        self.reason = ""
        self.payload_id = env.body_ids["payload"]
        self.g1_id = env.body_ids["g1"]
        self.go2_id = env.body_ids["go2"]
        self.beam = self.model.geom("payload_box").id
        self.deck = self.model.geom("go2_saddle_deck").id
        self.floor = self.model.geom("floor").id
        self.pedestal = self.model.geom("pedestal_top").id
        self.rails = [self.model.geom(f"go2_saddle_rail_{side}").id for side in ("left", "right")]
        self.finger_geoms = [
            [g for g, body in enumerate(self.model.geom_bodyid)
             if self.model.body(body).name.startswith(f"g1_{side}_hand_") and self.model.geom_contype[g]]
            for side in ("left", "right")
        ]
        self.initial_payload = self.payload_pose()
        self.reference = self.initial_payload.copy()
        self.initial_wrists = self.ik.wrist_transforms(self.data)
        self.reach_wrists = self.initial_wrists.copy()
        rear = self.point(self.initial_payload, -0.35)
        for i, sign in enumerate((1, -1)):
            self.reach_wrists[i, :3, 3] = rear + [-0.19, sign * 0.13, -0.02]
            self.reach_wrists[i, :3, :3] = Rotation.from_euler(
                "xyz", [-sign * 90, 20, 0], degrees=True
            ).as_matrix()
        self.arm_target = None
        self.grasps = None
        self.contact_time = 0.0
        self.progress = 0.0
        self.front_trim = 0.0
        self.deck_z = self.deck_top()[2]
        self.last_deck_error = None
        self.last_yaw_error = None
        self.filtered_deck_rate = np.zeros(2)
        self.goal_x = None
        self.clearance_verified = False
        self.place_target = None
        self.place_preload = 0.0
        self.place_settle = 0.0
        self.release_speed = None
        self.departure_time = None
        self.departure_clearance = None
        self.departure_separation = None
        self.front_lift = None
        self.terminal_command = Commands()
        self.unload_stage = "lift"

        # Reuse the demonstrated weld-assisted G1 upper-body gains.
        env.g1.kp = env.g1.kp.astype(float)
        env.g1.kd = env.g1.kd.astype(float)
        env.g1.kp[15:29] *= 2.5
        env.g1.kd[15:29] *= np.sqrt(2.5)
        env.g1.kp[29:] = 8.0
        env.g1.kd[29:] = 0.2
        self.arm_kp = env.g1.kp[15:29].copy()
        self.arm_kd = env.g1.kd[15:29].copy()

    def payload_pose(self):
        return body_transform(self.data, self.payload_id)

    @staticmethod
    def point(pose, station):
        return pose[:3, 3] + station * pose[:3, 0]

    def deck_top(self):
        return self.data.geom_xpos[self.deck] + self.data.geom_xmat[self.deck].reshape(3, 3)[:, 2] * self.model.geom_size[self.deck, 2]

    def front_rail_clearance(self):
        pose = self.payload_pose()
        front = self.point(pose, self.front_station)
        beam_bottom = front[2] - np.abs(pose[2, 1:3]) @ self.model.geom_size[self.beam, 1:3]
        rail_top = max(
            self.data.geom_xpos[g, 2] + np.abs(self.data.geom_xmat[g, 6:9]) @ self.model.geom_size[g]
            for g in self.rails
        )
        return float(beam_bottom - rail_top)

    def departure_gap(self):
        """World-X gap between the beam and Go2's trailing saddle/chassis envelope."""
        rotation = self.data.geom_xmat.reshape(-1, 3, 3)
        sizes = self.model.geom_size
        beam_max = self.data.geom_xpos[self.beam, 0] + np.abs(rotation[self.beam, 0]) @ sizes[self.beam]
        saddle_min = min(
            self.data.geom_xpos[g, 0] - np.abs(rotation[g, 0]) @ sizes[g]
            for g in (self.deck, *self.rails)
        )
        chassis_min = self.data.xpos[self.go2_id, 0] - 0.24
        return float(min(saddle_min, chassis_min) - beam_max)

    def sample_contacts(self):
        """Return measured deck, floor, pedestal and rail reactions in newtons."""
        forces = dict(deck=0.0, floor=0.0, pedestal=0.0, rails=0.0, deck_vertical=0.0)
        wrench = np.empty(6)
        for i, contact in enumerate(self.data.contact):
            a, b = map(int, contact.geom)
            if self.beam not in (a, b):
                continue
            geom = b if a == self.beam else a
            label = {self.deck: "deck", self.floor: "floor", self.pedestal: "pedestal"}.get(geom)
            if geom in self.rails:
                label = "rails"
            if label is not None:
                mj.mj_contactForce(self.model, self.data, i, wrench)
                forces[label] += wrench[0]
                if label == "deck":
                    direction = 1 if b == self.beam else -1
                    forces["deck_vertical"] += direction * (contact.frame.reshape(3, 3).T @ wrench[:3])[2]
        return forces

    def transition(self, phase):
        self.phase = phase
        self.phase_start = self.data.time
        self.transitions.append((float(self.data.time), phase.value))
        self.contact_time = 0.0

    def fail(self, reason):
        self.reason = reason
        self.transition(Phase.FAILED)

    def grasp_error(self):
        if self.grasps is None:
            return 0.0
        expected = self.payload_pose() @ self.grasps
        return float(np.linalg.norm(self.ik.wrist_transforms(self.data)[:, :3, 3] - expected[:, :3, 3], axis=1).max())

    def _apply(self, desired, closure=1.0, *, max_step=0.10):
        placing = self.phase == Phase.UNLOAD_AND_PLACE
        lifting = self.unload_stage in ("lift", "depart")
        solver = self.placement_ik if placing else self.ik
        posture_gain = 0.0
        if placing:
            solver.rotation_weight = 0.176 if lifting else 0.095
            posture_gain = self.lift_posture_gain if lifting else self.placement_posture_gain
        self.arm_target = solver.stabilize(
            self.data, desired, self.grasps, seed=self.arm_target,
            max_step=0.055 if placing else max_step, bounded=placing,
            posture_gain=posture_gain,
        )
        self.env.g1.set_upper_body_targets(self.arm_target, 0.45 * finger_targets(closure))

    def _pickup(self, t, contacts):
        d = self.data
        if self.grasps is None and 0.84 <= t < 1.1:
            distances = [min(mj.mj_geomDistance(self.model, d, self.beam, geom, 0.25, None)
                             for geom in geoms) for geoms in self.finger_geoms]
            if max(distances) <= 0.025:
                self.env.engage_grasp()
                self.capture_pose = self.payload_pose()
                self.grasps = np.linalg.inv(self.capture_pose) @ self.ik.wrist_transforms(d)
                self.lift_goal = self.capture_pose.copy()
                self.lift_goal[:3, :3] = self.initial_payload[:3, :3]
                self.lift_goal[2, 3] = 0.73
        closure = (t - 0.54) / 0.30
        if self.grasps is None:
            wrists = np.stack([interpolate_pose(a, b, t / 0.62)
                               for a, b in zip(self.initial_wrists, self.reach_wrists, strict=True)])
            self.arm_target = self.ik.solve(d, wrists, seed=self.arm_target)
            self.env.g1.set_upper_body_targets(self.arm_target, 0.45 * finger_targets(closure))
            if t >= 1.1:
                self.fail("Both hands did not reach capture proximity")
        else:
            self.reference = interpolate_pose(self.capture_pose, self.lift_goal, (t - 1.1) / 0.9)
            self._apply(self.reference, closure, max_step=None)
            rear_z = self.point(self.payload_pose(), self.rear_station)[2]
            if t >= 2.0 and rear_z > 0.68 and contacts["pedestal"] < 0.25:
                self.align_start = self.reference.copy()
                self.transition(Phase.ALIGN_AND_LOAD)
            elif t >= 3.0:
                self.fail("Beam did not clear the pedestal at pickup height")
        rise = minimum_jerk((t - 1.1) / 0.9)
        return Commands(height=0.52 + 0.22 * rise, torso_rpy=(0, 0.25 * (1 - rise), 0))

    def _seated_pose(self, rear, yaw, station_height):
        """Tilt around a fixed rear point to put the front station at the support."""
        dx = self.load_station - self.rear_station
        pitch = np.arcsin(np.clip((rear[2] - station_height) / dx, -0.55, 0.55))
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("ZY", [yaw, pitch]).as_matrix()
        transform[:3, 3] = rear - self.rear_station * transform[:3, 0]
        return transform

    def _track_saddle(self, pose, forward_speed, *, align=False, limit=0.50):
        go2 = body_transform(self.data, self.go2_id)
        yaw = np.arctan2(go2[1, 0], go2[0, 0])
        beam_yaw = np.arctan2(pose[1, 0], pose[0, 0])
        channel_error = beam_yaw - np.pi / 2  # Channel +X in its own frame lies along trunk +Y.
        desired_yaw = np.clip(channel_error, -0.22, 0.22) if align else 0.0
        yaw_error = desired_yaw - yaw
        if abs(yaw_error) > np.pi:
            yaw_error -= np.copysign(2 * np.pi, yaw_error)
        error = self.point(pose, self.load_station)[:2] - self.deck_top()[:2]
        if align:
            error[0] -= 0.035
        else:
            # Keep the moving deck under the crosswise reference if the measured beam skews.
            reference_x = self.point(self.reference, self.load_station)[0]
            measured_x = self.point(pose, self.load_station)[0]
            error[0] += self.transport_station_lead + self.transport_reference_weight * (reference_x - measured_x)
        if self.last_deck_error is not None:
            rate = (error - self.last_deck_error) / self.policy_dt
            self.filtered_deck_rate += 0.18 * (rate - self.filtered_deck_rate)
        yaw_rate_error = (0 if self.last_yaw_error is None else
                          (yaw_error - self.last_yaw_error) / self.policy_dt)
        self.last_deck_error = error
        self.last_yaw_error = yaw_error
        world_velocity = (np.array([self.transport_feedforward * forward_speed, 0.0])
                          + [5.106, 4.003] * error + 0.12 * self.filtered_deck_rate)
        local = go2[:2, :2].T @ world_velocity
        lateral_limit = 0.161 if align else 0.12
        local[0] = np.clip(local[0], -limit if align else 0.0, limit)
        local[1] = np.clip(local[1], -lateral_limit, lateral_limit)
        return np.r_[local, np.clip(2.3 * yaw_error + 0.04 * yaw_rate_error, -0.45, 0.45)]

    def _loading_reference(self, rear, contacts):
        self.deck_z += 0.30 * (self.deck_top()[2] - self.deck_z)
        # Slowly bias the pitch target into the measured load, and let the remote end float.
        self.front_trim = np.clip(self.front_trim + 0.0015 * (self.deck_force_target - contacts["deck"]) * self.policy_dt,
                                  -0.025, 0.10)
        if self.phase == Phase.COOP_TRANSPORT:
            blend = minimum_jerk((self.data.time - self.phase_start) / 0.5)
        else:
            blend = float(self.phase == Phase.DECEL_AND_SETTLE)
        rear = rear.copy()
        rear[2] -= self.transport_rear_drop * blend
        return self._seated_pose(
            rear, np.pi / 2, self.deck_z + 0.042 - self.front_trim - self.transport_preload * blend
        )

    def _align(self, t, contacts):
        rear = self.point(self.align_start, self.rear_station)
        rear[1] += 0.06
        self.reference = self._loading_reference(rear, contacts)
        self.reference = interpolate_pose(self.align_start, self.reference, np.clip((t - 0.70) / 1.4, 0, 1))
        self._apply(self.reference)
        go2 = self._track_saddle(self.payload_pose(), 0.0, align=True, limit=0.22)
        if t >= 2.0 and contacts["deck"] > self.support_threshold:
            self.contact_time += self.policy_dt
        else:
            self.contact_time = 0.0
        if self.contact_time >= 0.30:
            self.transport_start_x = self.data.xpos[self.g1_id, 0]
            self.goal_x = self.transport_start_x + self.distance
            self.transport_rear = rear.copy()
            self.transition(Phase.COOP_TRANSPORT)
        elif t >= 8.0:
            self.fail("No sustained saddle load during alignment")
        return Commands(go2=go2)

    def _carry(self, t, contacts):
        x = self.data.xpos[self.g1_id, 0]
        if self.phase == Phase.COOP_TRANSPORT:
            speed = 0.25
            if x >= self.goal_x:
                self.transition(Phase.DECEL_AND_SETTLE)
        else:
            speed = 0.25 * (1.0 - minimum_jerk(t / 0.8))
        measured_progress = x - self.transport_start_x
        self.progress += 0.35 * (measured_progress - self.progress)
        rear = self.transport_rear.copy()
        rear[0] += self.progress
        rear[1] += 0.45 * (self.data.xpos[self.g1_id, 1] + 0.35)
        self.reference = self._loading_reference(rear, contacts)
        self._apply(self.reference)
        go2 = self._track_saddle(self.payload_pose(), speed)
        if self.phase == Phase.DECEL_AND_SETTLE and t >= 1.4 and speed == 0:
            go2 = np.zeros(3)
            if self.env.g1.mode == "Balance" and contacts["deck"] > self.support_threshold:
                self.unload_start = self.payload_pose()
                self.lift_origin = self.point(self.payload_pose(), self.front_station)[2]
                self.transition(Phase.UNLOAD_AND_PLACE)
            elif t > 3.0:
                self.fail("Saddle support was lost while settling")
        elif self.phase == Phase.COOP_TRANSPORT and t >= 12.0:
            self.fail("G1 did not reach the 1.5 m travel goal")
        g1 = body_transform(self.data, self.g1_id)
        yaw = np.arctan2(g1[1, 0], g1[0, 0])
        trim = minimum_jerk(speed / 0.12)
        vy = trim * np.clip(1.25 * (-0.35 - g1[1, 3]) - speed * np.sin(yaw), -.15, .15)
        return Commands(g1=np.array([speed, vy, trim * np.clip(-1.6 * yaw, -.3, .3)]), go2=go2)

    def _unload(self, t, contacts):
        rear = self.point(self.unload_start, self.rear_station)
        rear[2] += 0.125
        rear[0] -= 0.117
        yaw = np.arctan2(self.unload_start[1, 0], self.unload_start[0, 0])
        roll = Rotation.from_matrix(self.unload_start[:3, :3]).as_euler("ZYX")[-1]
        lift_target = self._seated_pose(rear, yaw, self.lift_origin + 0.172)
        # Retain part of the measured roll when lifting out of the saddle.
        lift_target[:3, :3] = lift_target[:3, :3] @ Rotation.from_euler("x", 0.103 * roll).as_matrix()
        go2 = np.zeros(3)
        height = 0.74 + 0.041 * minimum_jerk(t / 0.9)
        if self.unload_stage == "lift":
            self.reference = interpolate_pose(self.unload_start, lift_target, t / 1.55)
            front = self.point(self.payload_pose(), self.front_station)
            clearance = self.front_rail_clearance()
            if (t >= 1.395 and front[2] >= self.lift_origin + 0.08 and clearance > 0.005
                    and contacts["deck"] + contacts["rails"] < 0.25):
                self.clearance_verified = True
                self.departure_clearance = clearance
                self.front_lift = front[2] - self.lift_origin
                self.departure_time = float(self.data.time)
                self.unload_stage = "depart"
                self.unload_start_time = self.data.time
                self.depart_reference = self.reference.copy()
            elif t >= 3.5:
                self.fail("Front of beam did not clear the saddle rails")
        elif self.unload_stage == "depart":
            elapsed = self.data.time - self.unload_start_time
            self.reference = self.depart_reference.copy()
            gap = self.departure_gap()
            if elapsed >= 1.5 and gap > 0.02:
                self.departure_separation = gap
                self.unload_stage = "lower"
                self.unload_start_time = self.data.time
                self.lower_start = self.payload_pose()
                self.place_target = self.lower_start.copy()
                self.place_target[:3, :3] = Rotation.from_euler("ZX", [90, 68], degrees=True).as_matrix()
                self.grasp_midpoint = self.grasps[:, :3, 3].mean(axis=0)
                self.place_target[:2, 3] = self.data.xpos[self.g1_id, :2] + [0.19, 0.31]
                self.place_mid_start = self.lower_start[:3, :3] @ self.grasp_midpoint + self.lower_start[:3, 3]
                self.place_mid_end = self.place_target[:3, :3] @ self.grasp_midpoint
                self.place_target[2, 3] = 0.045
            elif elapsed > 3.5:
                self.fail("Go2 did not clear the beam footprint")
            else:
                go2[0] = 0.30
                rotation = self.data.xmat[self.go2_id].reshape(3, 3)
                yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
                go2[2] = np.clip(-2.3 * yaw, -0.45, 0.45)
        else:
            elapsed = self.data.time - self.unload_start_time
            roll_progress = (elapsed - 0.45) / 2.6
            self.reference = interpolate_pose(self.lower_start, self.place_target, roll_progress)
            down = minimum_jerk((elapsed - 1.5) / 4.2)
            wrist_mid = ((1-down) * self.place_mid_start
                         + down * (self.place_mid_end + self.place_target[:3, 3]))
            self.reference[:3, 3] = wrist_mid - self.reference[:3, :3] @ self.grasp_midpoint
            shift = minimum_jerk(elapsed / 1.7)
            wrist_goal = self.place_mid_end + self.place_target[:3, 3]
            self.reference[:2, 3] = ((1 - shift) * self.place_mid_start[:2] + shift * wrist_goal[:2]
                                     - (self.reference[:3, :3] @ self.grasp_midpoint)[:2])
            height = 0.74 - 0.495 * down
            pose = self.payload_pose()
            near_floor = abs(pose[2, 3] - 0.04) < 0.035
            if down >= 1.0 and self.unload_stage == "lower" and contacts["floor"] < 8.0:
                # Close the remaining reach error and transfer weight onto the floor.
                self.place_preload = min(self.place_preload + 0.0005, 0.080)
            self.reference[2, 3] -= self.place_preload
            if down >= 1.0 and near_floor and contacts["floor"] > 0.25:
                self.place_settle += self.policy_dt
            # Relax arm stiffness while the beam is supported to unload the welds.
            settle = minimum_jerk(self.place_settle / 0.75)
            height -= 0.007 * settle
            compliance = 1.0 - 0.75 * settle
            self.env.g1.kp[15:29] = compliance * self.arm_kp
            self.env.g1.kd[15:29] = np.sqrt(compliance) * self.arm_kd
            floor_rest = contacts["floor"] > 8.0 and near_floor
            self.contact_time = self.contact_time + self.policy_dt if floor_rest else 0.0
            if self.unload_stage == "lower" and self.contact_time >= 0.30:
                self.unload_stage = "open"
                self.open_start = self.data.time
            if self.unload_stage == "open":
                opening = (self.data.time - self.open_start) / 0.4
                self._apply(self.reference, 1 - opening)
                if opening >= 1 and floor_rest:
                    self.release_speed = np.linalg.norm(self.env.body_states()["payload"].linear_velocity)
                    self.env.release_grasp()
                    self.terminal_command = Commands(height=height, torso_rpy=(0, 0.2, 0))
                    self.release_wrists = self.ik.wrist_transforms(self.data)
                    self.arm_target = self.data.qpos[self.ik.qpos_ids].ravel()
                    self.transition(Phase.COMPLETE)
                return Commands(height=height, torso_rpy=(0, 0.27 * minimum_jerk(elapsed / 3), 0))
            if elapsed >= 10.0:
                self.fail("Beam could not be placed in stable floor contact")
        self._apply(self.reference)
        lean = 0.29 * minimum_jerk((0.74 - height) / 0.49)
        return Commands(go2=go2, height=height, torso_rpy=(0, lean, 0))

    def tick(self):
        """Update commands and arm targets once at a policy boundary."""
        t = self.data.time - self.phase_start
        contacts = self.sample_contacts()
        if self.phase == Phase.PICKUP:
            return self._pickup(t, contacts)
        if self.phase == Phase.COMPLETE:
            # Withdraw the open hands above the floor and away from the beam.
            rise = minimum_jerk(t / 0.40)
            retreat = minimum_jerk(t / 0.40)
            wrists = self.release_wrists.copy()
            wrists[:, :3, 3] += retreat * np.array([-0.10, 0, 0.24])
            self.arm_target = self.placement_ik.solve(
                self.data, wrists, seed=self.arm_target, max_step=0.055, bounded=True,
            )
            self.env.g1.set_upper_body_targets(self.arm_target, np.zeros(14))
            return Commands(
                height=(1 - rise) * self.terminal_command.height + rise * 0.50,
                torso_rpy=(0, 0.2 * (1 - rise), 0),
            )
        if self.phase == Phase.FAILED:
            return Commands()
        grasp_limit = 0.20 if self.phase == Phase.UNLOAD_AND_PLACE else 0.15
        if not self.env.is_grasping() or self.grasp_error() > grasp_limit:
            self.fail("Grasp lost or excessive wrist-to-beam displacement")
            return Commands()
        if self.phase == Phase.ALIGN_AND_LOAD:
            return self._align(t, contacts)
        if self.phase in (Phase.COOP_TRANSPORT, Phase.DECEL_AND_SETTLE):
            return self._carry(t, contacts)
        return self._unload(t, contacts)
