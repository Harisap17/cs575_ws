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
    departure_lift = 0.18
    departure_margin = 0.10
    departure_min_margin = 0.02
    departure_hold = 0.25
    departure_duration = 1.5
    floor_support = 5.0
    floor_hold = 0.25
    placement_height = 0.48
    placement_lean = 0.42
    placement_offset = 0.12
    placement_reach_bias = 0.10
    placement_roll_limit = np.deg2rad(15)
    reach_duration = 2.2
    lower_duration = 3.5
    placement_pitch = 0.62
    supported_pitch = 0.56
    supported_stiffness = 0.50
    supported_roll_gain = 1.2
    approach_roll_gain = 1.5
    lift_rotation_weight = 0.08
    place_rotation_weight = 0.13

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
        self.saddle_geoms = (self.deck, *self.rails)
        self.toe_geoms = [
            geom for geom, body in enumerate(self.model.geom_bodyid)
            if self.model.body(body).name in ("g1_left_ankle_roll_link", "g1_right_ankle_roll_link")
            and self.model.geom_type[geom] == mj.mjtGeom.mjGEOM_SPHERE
            and self.model.geom_pos[geom, 0] > 0
        ]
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
        self.clear_since = None
        self.floor_since = None
        self.observed_at = None
        self.supported_start = None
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

    def saddle_clearance(self):
        """Conservative vertical gap between the full beam and saddle contact envelope."""
        z_axes = self.data.geom_xmat[:, 6:9]
        beam_bottom = (
            self.data.geom_xpos[self.beam, 2]
            - np.abs(z_axes[self.beam]) @ self.model.geom_size[self.beam]
        )
        saddle_top = max(
            self.data.geom_xpos[g, 2]
            + np.abs(z_axes[g]) @ self.model.geom_size[g]
            + self.model.geom_margin[g]
            for g in self.saddle_geoms
        )
        return float(beam_bottom - saddle_top - self.model.geom_margin[self.beam])

    def toe_x(self):
        return float(np.max(self.data.geom_xpos[self.toe_geoms, 0] + self.model.geom_size[self.toe_geoms, 0]))

    def departure_gap(self):
        """World-X gap between the beam and Go2's trailing saddle/chassis envelope."""
        rotation = self.data.geom_xmat.reshape(-1, 3, 3)
        sizes = self.model.geom_size
        beam_max = self.data.geom_xpos[self.beam, 0] + np.abs(rotation[self.beam, 0]) @ sizes[self.beam]
        saddle_min = min(
            self.data.geom_xpos[g, 0] - np.abs(rotation[g, 0]) @ sizes[g]
            for g in self.saddle_geoms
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
        solver = self.placement_ik if placing else self.ik
        if placing:
            solver.rotation_weight = (self.lift_rotation_weight if self.unload_stage in ("lift", "depart")
                                      else self.place_rotation_weight)
        self.arm_target = solver.stabilize(
            self.data, desired, self.grasps, seed=self.arm_target,
            max_step=0.055 if placing else max_step, bounded=placing,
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
        # A small aft offset counters the forward gait's steady-state station error.
        error[0] -= 0.035
        if self.last_deck_error is not None:
            rate = (error - self.last_deck_error) / self.policy_dt
            self.filtered_deck_rate += 0.18 * (rate - self.filtered_deck_rate)
        yaw_rate_error = (0 if self.last_yaw_error is None else
                          (yaw_error - self.last_yaw_error) / self.policy_dt)
        self.last_deck_error = error
        self.last_yaw_error = yaw_error
        world_velocity = np.array([forward_speed, 0.0]) + [5.106, 4.003] * error + 0.12 * self.filtered_deck_rate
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
                self.lift_origin = self.point(self.unload_start, self.front_station)[2]
                rear = self.point(self.unload_start, self.rear_station) + [-0.06, 0.08, 0.045]
                self.lift_target = np.eye(4)
                self.lift_target[:3, :3] = Rotation.from_euler(
                    "ZYX", [np.pi / 2, -0.12, 0.25]
                ).as_matrix()
                self.lift_target[:3, 3] = rear - self.rear_station * self.lift_target[:3, 0]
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

    def observe_step(self, contacts):
        """Check unload contacts after each 5 ms integration step."""
        self.observed_at = float(self.data.time)
        if self.phase != Phase.UNLOAD_AND_PLACE:
            return
        saddle_force = contacts["deck"] + contacts["rails"]
        if self.unload_stage == "lift":
            pose = self.payload_pose()
            lift = self.point(pose, self.front_station)[2] - self.lift_origin
            ready = (
                self.data.time - self.phase_start >= 1.55 and lift >= self.departure_lift
                and pose[2, 0] > 0 and self.saddle_clearance() >= self.departure_margin
                and saddle_force == 0.0
            )
            self.clear_since = self._hold_start(ready, self.clear_since)
        elif self.unload_stage == "depart":
            if saddle_force != 0.0:
                self.fail("Beam contacted the saddle during Go2 departure")
            elif self.saddle_clearance() < self.departure_min_margin and self.departure_gap() <= 0.02:
                self.fail("Beam lost its vertical clearance during Go2 departure")
        elif self.unload_stage in ("lower", "open"):
            self.floor_since = self._hold_start(contacts["floor"] > self.floor_support, self.floor_since)

    def _unload(self, t):
        go2 = np.zeros(3)
        if self.unload_stage == "lift":
            self.reference = interpolate_pose(self.unload_start, self.lift_target, t / 1.55)
            if self.clear_since is not None and self.data.time - self.clear_since >= self.departure_hold:
                self.clearance_verified = True
                self.departure_clearance = self.saddle_clearance()
                self.front_lift = self.point(self.payload_pose(), self.front_station)[2] - self.lift_origin
                self.departure_time = float(self.data.time)
                self.unload_stage = "depart"
            elif t >= 4.0:
                self.fail("Front of beam did not clear the saddle rails")
        elif self.unload_stage == "depart":
            elapsed = self.data.time - self.departure_time
            self.reference = self.lift_target
            gap = self.departure_gap()
            if elapsed >= self.departure_duration and gap > 0.02:
                self.departure_separation = gap
                self.unload_stage = "reach"
                self.unload_start_time = self.data.time
                self.lower_start = self.payload_pose()
            elif elapsed > 3.5:
                self.fail("Go2 did not clear the beam footprint")
            else:
                go2[0] = 0.30
                rotation = self.data.xmat[self.go2_id].reshape(3, 3)
                yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
                go2[2] = np.clip(-2.3 * yaw, -0.45, 0.45)
        else:
            return self._place()
        self._apply(self.reference)
        return Commands(go2=go2)

    def _hold_start(self, condition, start):
        if not condition:
            return None
        return float(self.data.time) if start is None else start

    def _place(self):
        elapsed = self.data.time - self.unload_start_time
        crouch = minimum_jerk(elapsed / self.reach_duration)
        command = Commands(
            height=0.74 + crouch * (self.placement_height - 0.74),
            torso_rpy=(0, crouch * self.placement_lean, 0),
        )
        settle = 0.0
        pose = self.payload_pose()
        measured_roll = np.arctan2(pose[2, 1], pose[2, 2])
        roll_correction = np.clip(self.approach_roll_gain * measured_roll, -0.5, 0.5)
        if self.unload_stage == "reach":
            target = np.eye(4)
            target[:3, :3] = Rotation.from_euler("ZX", [np.pi / 2, -roll_correction]).as_matrix()
            target[:3, 3] = [
                self.toe_x() + self.placement_offset + self.placement_reach_bias,
                self.data.xpos[self.g1_id, 1] + 0.35, 0.55,
            ]
            self.reference = interpolate_pose(self.lower_start, target, elapsed / self.reach_duration)
            if elapsed >= self.reach_duration and abs(measured_roll) <= self.placement_roll_limit:
                self.lower_start = self.reference.copy()
                self.lower_start_time = self.data.time
                self.place_target = target.copy()
                self.place_target[0, 3] -= self.placement_reach_bias
                self.place_target[2, 3] = self.model.geom_size[self.beam, 2]
                self.unload_stage = "lower"
            lower_elapsed = 0.0
        else:
            # The leading end takes floor support while the rear grasp remains
            # within G1's downward reach.
            lower_elapsed = self.data.time - self.lower_start_time
            approach = minimum_jerk(lower_elapsed / self.lower_duration)
            pitch = self.placement_pitch * approach
            roll = -roll_correction
            if self.supported_start is not None:
                settle = minimum_jerk((self.data.time - self.supported_start) / 0.85)
                pitch += settle * (self.supported_pitch - self.placement_pitch)
                correction = np.clip(self.supported_roll_gain * measured_roll, -0.25, 0.25)
                roll += settle * (roll_correction - correction)
                stiffness = 1 - settle * (1 - self.supported_stiffness)
                self.env.g1.kp[15:29] = stiffness * self.arm_kp
                self.env.g1.kd[15:29] = np.sqrt(stiffness) * self.arm_kd
            target = self.place_target.copy()
            # The weld and arm PD sag rearward under load. Offset the IK
            # reference to put the measured beam ahead of the toes.
            target[0, 3] += self.placement_reach_bias
            target[:3, :3] = Rotation.from_euler("ZYX", [np.pi / 2, pitch, roll]).as_matrix()
            target[2, 3] = np.abs(target[2, :3]) @ self.model.geom_size[self.beam] - 0.012
            self.reference = target
            self.reference[2, 3] = (1 - approach) * self.lower_start[2, 3] + approach * target[2, 3]
        held = 0.0 if self.floor_since is None else self.data.time - self.floor_since
        aligned = abs(measured_roll) <= self.placement_roll_limit
        if self.unload_stage == "lower" and lower_elapsed >= self.lower_duration and held >= self.floor_hold:
            if self.supported_start is None:
                self.supported_start = self.data.time
            elif settle >= 1.0 and aligned:
                self.unload_stage = "open"
                self.open_start = self.data.time
        closure = 1.0
        if self.unload_stage == "open":
            opening = (self.data.time - self.open_start) / 0.4
            closure -= opening
            if opening >= 1.0 and held >= self.floor_hold and aligned:
                self.release_speed = np.linalg.norm(self.env.body_states()["payload"].linear_velocity)
                self.release_wrists = self.ik.wrist_transforms(self.data)
                self.env.release_grasp()
                self.terminal_command = command
                self.arm_target = self.data.qpos[self.ik.qpos_ids].ravel()
                self.env.g1.set_upper_body_targets(self.arm_target, np.zeros(14))
                self.transition(Phase.COMPLETE)
                return command
        self._apply(self.reference, closure)
        if elapsed >= 10.0:
            self.fail("Beam could not be placed in stable floor contact")
        return command

    def tick(self):
        """Update commands and arm targets once at a policy boundary."""
        t = self.data.time - self.phase_start
        contacts = self.sample_contacts()
        if self.observed_at != self.data.time:
            self.observe_step(contacts)
        if self.phase == Phase.PICKUP:
            return self._pickup(t, contacts)
        if self.phase == Phase.COMPLETE:
            # Withdraw the open hands above the floor and away from the beam.
            rise = minimum_jerk(t / 0.40)
            wrists = self.release_wrists.copy()
            wrists[:, :3, 3] += rise * np.array([-0.10, 0, 0.24])
            self.arm_target = self.placement_ik.solve(
                self.data, wrists, seed=self.arm_target, max_step=0.055, bounded=True,
            )
            self.env.g1.set_upper_body_targets(self.arm_target, np.zeros(14))
            return Commands(
                height=(1 - rise) * self.terminal_command.height + rise * 0.65,
                torso_rpy=(0, self.terminal_command.torso_rpy[1] * (1 - rise), 0),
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
        return self._unload(t)
