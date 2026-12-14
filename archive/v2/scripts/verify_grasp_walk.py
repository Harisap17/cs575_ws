"""Measure compliant-weld pickup and world-frame wrist stabilization during G1 walking."""

import argparse
import csv
from contextlib import nullcontext
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.coop_env import CoopEnv
from planners.g1_arm_ik import (
    G1ArmIK, body_transform, finger_targets, interpolate_pose, minimum_jerk,
)


LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
SIDES = ("left", "right")
WALK_STEP = 400
TOTAL_STEPS = 1000


def verify_ik(ik, data):
    """With a perturbed pelvis, recover reachable dual-wrist targets in world coordinates."""
    reference = mj.MjData(ik.model)
    reference.qpos[:] = data.qpos
    reference.qpos[ik.qpos_ids] = [[-0.4, 0.25, 0, 1.15, 0, 0, 0],
                                  [-0.4, -0.25, 0, 1.15, 0, 0, 0]]
    mj.mj_kinematics(ik.model, reference)
    wrists = ik.wrist_transforms(reference)
    pelvis = reference.joint("g1_floating_base_joint").qpos
    pelvis[:3] += [0.003, -0.002, -0.003]
    pelvis[3:] = Rotation.from_euler("xyz", [0.6, -0.6, 0.6], degrees=True).as_quat(scalar_first=True)
    before = reference.qpos.copy()
    # Synthetic payload origin at the left wrist, with the right grasp offset measured in that frame.
    payload = wrists[0]
    grasps = np.linalg.inv(payload) @ wrists
    arms = ik.stabilize(reference, payload, grasps, iterations=60)
    np.testing.assert_array_equal(reference.qpos, before)
    np.testing.assert_array_equal(ik._scratch.qpos[:22], before[:22])
    reference.qpos[ik.qpos_ids] = arms.reshape(2, 7)
    mj.mj_kinematics(ik.model, reference)
    actual = ik.wrist_transforms(reference)
    position_error = np.linalg.norm(actual[:, :3, 3] - wrists[:, :3, 3], axis=1)
    angle_error = (Rotation.from_matrix(actual[:, :3, :3])
                   * Rotation.from_matrix(wrists[:, :3, :3]).inv()).magnitude()
    if position_error.max() > 0.001 or angle_error.max() > 0.01:
        raise RuntimeError(f"IK regression: {position_error=} {angle_error=}")
    # Compare identical pelvis/waist motion with frozen arms and world-fixed targets.
    # This isolates kinematics from contact, motor dynamics and controller gains.
    wrist_z_frozen, wrist_z_ik = [], []
    for phase in np.linspace(0, 2 * np.pi, 51):
        reference.qpos[:] = before
        pelvis[2] += 0.004 * np.sin(phase)
        reference.joint("g1_waist_pitch_joint").qpos[:] += 0.009 * np.sin(phase)
        mj.mj_kinematics(ik.model, reference)
        wrist_z_frozen.append(ik.wrist_transforms(reference)[:, 2, 3])
        target = ik.stabilize(reference, payload, grasps, iterations=60)
        reference.qpos[ik.qpos_ids] = target.reshape(2, 7)
        mj.mj_kinematics(ik.model, reference)
        wrist_z_ik.append(ik.wrist_transforms(reference)[:, 2, 3])
    frozen_bob = np.ptp(wrist_z_frozen, axis=0)
    ik_bob = np.ptp(wrist_z_ik, axis=0)
    if np.any(ik_bob >= 0.25 * frozen_bob):
        raise RuntimeError(f"IK bob regression: {frozen_bob=} {ik_bob=}")
    return position_error.max(), np.degrees(angle_error.max()), frozen_bob, ik_bob


def verify_posture_ik(ik, data):
    reference = mj.MjData(ik.model)
    reference.qpos[:] = data.qpos
    nominal = np.asarray(ik.q_nominal)
    reference.qpos[ik.qpos_ids] = nominal + [[0, 0, 0.9, 0, 0.5, 0.25, 0.1],
                                           [0, 0, -0.9, 0, -0.5, 0.25, -0.1]]
    mj.mj_kinematics(ik.model, reference)
    target = ik.wrist_transforms(reference)
    seed = reference.qpos[ik.qpos_ids]
    initial_error = np.linalg.norm(seed - nominal)
    for bounded in (False, True):
        solution = ik.solve(reference, target, posture_gain=0.12, iterations=60, max_step=0.20, bounded=bounded)
        np.testing.assert_array_equal(reference.qpos[ik.qpos_ids], seed)
        angles = solution.reshape(2, 7)
        assert np.max(np.abs(angles - seed)) <= 0.20 + 1e-10
        assert np.linalg.norm(angles - nominal) < 0.96 * initial_error
        measured = mj.MjData(ik.model)
        measured.qpos[:] = reference.qpos
        measured.qpos[ik.qpos_ids] = angles
        mj.mj_kinematics(ik.model, measured)
        actual = ik.wrist_transforms(measured)
        residual = np.max(np.linalg.norm(actual[:, :3, 3] - target[:, :3, 3], axis=1))
        attitude = np.max(Rotation.from_matrix(actual[:, :3, :3] @ target[:, :3, :3].transpose(0, 2, 1)).magnitude())
        assert residual < 0.001 and attitude < 0.01
        print(f"Posture IK ({'bounded' if bounded else 'unbounded'}): nominal distance "
              f"{initial_error:.3f} → {np.linalg.norm(angles-nominal):.3f} rad, "
              f"wrist residual {residual*1000:.3f} mm / {np.degrees(attitude):.3f}°")


def contact_measurements(model, data, payload_id, pedestal_id, wrist_ids):
    finger = np.zeros(2, dtype=int)
    hands = np.zeros(2, dtype=int)
    upward = np.zeros(2)
    pedestal_force = 0.0
    other_contacts = 0
    floor_contact = False
    wrench = np.empty(6)
    for i, contact in enumerate(data.contact):
        first, second = model.geom_bodyid[contact.geom]
        if payload_id not in (first, second):
            continue
        mj.mj_contactForce(model, data, i, wrench)
        if not np.isfinite(wrench).all():
            raise RuntimeError("Nonfinite payload contact wrench")
        body = first if second == payload_id else second
        if body == pedestal_id:
            pedestal_force += wrench[0]
            continue
        sign = 1 if second == payload_id else -1
        force_z = sign * (contact.frame.reshape(3, 3).T @ wrench[:3])[2]
        ancestor = body
        while ancestor not in wrist_ids and ancestor != 0:
            ancestor = model.body_parentid[ancestor]
        if ancestor in wrist_ids and wrench[0] > 0.05:
            side = wrist_ids.index(ancestor)
            hands[side] += 1
            finger[side] += body != ancestor
            upward[side] += force_z
        elif ancestor == 0 and wrench[0] > 0.05:
            other_contacts += 1
            floor_contact |= body == 0
    return finger, hands, upward, pedestal_force, other_contacts, floor_contact


def run_trial(stabilized, render=False):
    env = CoopEnv()
    model, data = env.model, env.data
    if env.is_grasping():
        raise RuntimeError("Grasp must start inactive")
    # Stage G1 in the rear lane while preserving the scene's reusable home key.
    data.joint("g1_floating_base_joint").qpos[1] = -0.35
    mj.mj_forward(model, data)
    ik = G1ArmIK(model)
    ik_error = verify_ik(ik, data)
    if stabilized:
        verify_posture_ik(ik, data)
    # Test-local upper-body gains. The torque and effort limits stay active.
    env.g1.kp = env.g1.kp.astype(float)
    env.g1.kd = env.g1.kd.astype(float)
    env.g1.kp[15:29] *= 2.5
    env.g1.kd[15:29] *= np.sqrt(2.5)
    env.g1.kp[29:] = 8.0
    env.g1.kd[29:] = 0.2

    payload_id = env.body_ids["payload"]
    base_id = env.body_ids["g1"]
    pedestal_id = model.body("pedestal").id
    initial_wrists = ik.wrist_transforms(data)
    initial_payload = body_transform(data, payload_id)
    heading = initial_payload[:3, :3].copy()
    lifted_payload = initial_payload.copy()
    lifted_payload[2, 3] += 0.18
    grasp_wrists = initial_wrists.copy()
    for i, sign in enumerate((1, -1)):
        grasp_wrists[i, :3, :3] = Rotation.from_euler(
            "xyz", [-sign * 90, 20, 0], degrees=True
        ).as_matrix()
        grasp_wrists[i, :3, 3] = [0.26, -0.35 + sign * 0.13, 0.53]
    finger_geoms = []
    for side in SIDES:
        ids = [g for g, body in enumerate(model.geom_bodyid)
               if model.body(body).name.startswith(f"g1_{side}_hand_") and model.geom_contype[g]]
        finger_geoms.append(ids)
    beam = model.geom("payload_box").id
    payload_wrists = np.linalg.inv(initial_payload) @ grasp_wrists
    captured_at = None
    capture_distances = None

    arms = None
    desired = initial_payload.copy()
    advance_x = 0.0
    rows = []
    if render:
        from mujoco import viewer as mj_viewer
        context = mj_viewer.launch_passive(model, data)
    else:
        context = nullcontext()
    with context as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.lookat[:] = (data.xpos[base_id] + data.xpos[payload_id]) / 2
                viewer.cam.distance = 2.6
                viewer.cam.azimuth = 125
                viewer.cam.elevation = -17
        start = time.monotonic()
        for step in range(TOTAL_STEPS):
            if viewer is not None and not viewer.is_running():
                print("Viewer closed before the run finished.")
                return None
            t = step * env.physics_dt
            walking = step >= WALK_STEP
            if step == WALK_STEP:
                walk_start = body_transform(data, base_id)
                frozen_arms = arms.copy()
            if step % env.decimation == 0:
                if captured_at is None and 0.84 <= t < 1.10:
                    distances = [min(mj.mj_geomDistance(model, data, beam, g, 0.25, None)
                                     for g in ids) for ids in finger_geoms]
                    if max(distances) <= 0.025:
                        env.engage_grasp()
                        weld_rows = data.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
                        np.testing.assert_allclose(data.efc_pos[weld_rows], 0, atol=1e-10)
                        captured_at = t
                        capture_distances = distances
                        initial_payload = body_transform(data, payload_id)
                        payload_wrists = np.linalg.inv(initial_payload) @ ik.wrist_transforms(data)
                        lifted_payload = initial_payload.copy()
                        lifted_payload[:3, :3] = heading
                        lifted_payload[2, 3] = 0.73
                if walking:
                    pelvis = body_transform(data, base_id)
                    advance_x += 0.40 * (pelvis[0, 3] - walk_start[0, 3] - advance_x)
                    desired = lifted_payload.copy()
                    desired[0, 3] += advance_x
                    arms = (ik.stabilize(data, desired, payload_wrists, seed=arms, max_step=0.10, posture_gain=0.02)
                            if stabilized else frozen_arms)
                elif t < 0.62:
                    targets = np.stack([interpolate_pose(a, b, t / 0.62)
                                        for a, b in zip(initial_wrists, grasp_wrists, strict=True)])
                    arms = ik.solve(data, targets, seed=arms)
                else:
                    desired = interpolate_pose(initial_payload, lifted_payload, (t - 1.10) / 0.90)
                    arms = ik.stabilize(data, desired, payload_wrists, seed=arms)
                fingers = 0.45 * finger_targets((t - 0.54) / 0.30)
                env.g1.set_upper_body_targets(arms, fingers)

            rise = minimum_jerk((t - 1.10) / 0.90)
            height = 0.52 + (0.74 - 0.52) * rise
            env.step((0.25 if walking else 0.0, 0, 0), base_height=height,
                     torso_rpy=(0, 0.25 * (1 - rise), 0))
            if not all(np.isfinite(a).all() for a in (data.qpos, data.qvel, data.qacc, data.efc_force)):
                raise RuntimeError(f"Nonfinite simulation state at {t:.3f}s")

            payload = body_transform(data, payload_id)
            wrists = ik.wrist_transforms(data)
            errors = np.linalg.norm(wrists[:, :3, 3] - (payload @ payload_wrists)[:, :3, 3], axis=1)
            tracking = np.linalg.norm(wrists[:, :3, 3] - (desired @ payload_wrists)[:, :3, 3], axis=1)
            attitude_error = np.degrees(Rotation.from_matrix(
                payload[:3, :3] @ initial_payload[:3, :3].T).magnitude())
            tilt = np.degrees(np.arccos(np.clip(data.xmat[base_id, 8], -1, 1)))
            finger, hands, upward, stand, other, floor_contact = contact_measurements(
                model, data, payload_id, pedestal_id, ik.wrist_ids
            )
            rear_z = payload[2, 3] - 0.35 * payload[2, 0]
            beam_pitch = np.degrees(np.arcsin(np.clip(payload[2, 0], -1, 1)))
            row = dict(rear_z=rear_z, beam_pitch_deg=beam_pitch, time_s=data.time, phase="walk" if walking else "pickup", mode=env.g1.mode, grasp_active=env.is_grasping(),
                       g1_x=data.xpos[base_id, 0], g1_z=data.xpos[base_id, 2], g1_tilt_deg=tilt,
                       payload_x=payload[0, 3], payload_y=payload[1, 3], payload_z=payload[2, 3],
                       desired_x=desired[0, 3], desired_z=desired[2, 3], attitude_error_deg=attitude_error,
                       pedestal_normal_N=stand, other_payload_contacts=other, floor_contact=floor_contact)
            for i, side in enumerate(SIDES):
                row.update({f"{side}_finger_contacts": finger[i], f"{side}_hand_contacts": hands[i],
                            f"{side}_upward_N": upward[i], f"{side}_grasp_error_m": errors[i],
                            f"{side}_wrist_tracking_m": tracking[i], f"{side}_wrist_z": wrists[i, 2, 3]})
            rows.append(row)
            if viewer is not None:
                remaining = start + (step + 1) * env.physics_dt - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                if (step + 1) % env.decimation == 0:
                    with viewer.lock():
                        midpoint = (data.xpos[base_id] + data.xpos[payload_id]) / 2
                        viewer.cam.lookat[:] += 0.12 * (midpoint - viewer.cam.lookat)
                    viewer.sync()

    label = "stabilized" if stabilized else "frozen_arms"
    path = LOG_DIR / f"grasp_walk_weld_{label}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Capture: {captured_at}, finger distances {capture_distances}")
    print(f"{label}: IK regression max {ik_error[0]*1000:.2f} mm, {ik_error[1]:.3f}°")
    print(f"  Kinematic-only wrist bob, frozen → IK (left/right mm): "
          f"{(ik_error[2]*1000).round(2)} → {(ik_error[3]*1000).round(2)}")
    pickup = rows[:WALK_STEP]
    walk = rows[WALK_STEP:]
    lift_error = pickup[-1]["rear_z"] - 0.73
    support = np.array([r["pedestal_normal_N"] < 0.25 and r["other_payload_contacts"] == 0 for r in walk])
    fingers = np.array([[r[f"{side}_finger_contacts"] > 0 for side in SIDES] for r in walk])
    grasp_peak = max(r[f"{side}_grasp_error_m"] for r in walk for side in SIDES)
    heights = np.array([r["payload_z"] for r in walk])
    bob = np.ptp([r["rear_z"] for r in walk])
    pitch_bob = np.ptp([r["beam_pitch_deg"] for r in walk])
    tilt = max(r["g1_tilt_deg"] for r in walk)
    base_min = min(r["g1_z"] for r in walk)
    attitude = max(r["attitude_error_deg"] for r in walk)
    walk_dx = walk[-1]["g1_x"] - pickup[-1]["g1_x"]
    print(f"  Pickup peak {max(r['payload_z'] for r in pickup):.4f} m, "
          f"at 2 s {pickup[-1]['payload_z']:.4f} m, rear z {pickup[-1]['rear_z']:.4f} m, rear error {lift_error:+.4f} m")
    print(f"  Walk beam z {heights.min():.4f}–{heights.max():.4f} m, max attitude error {attitude:.2f}°")
    print(f"  No non-hand support {support.mean():.1%}, left/right finger contact "
          f"{fingers[:, 0].mean():.1%}/{fingers[:, 1].mean():.1%}, bilateral {fingers.all(axis=1).mean():.1%}, "
          f"max grasp offset error {grasp_peak:.4f} m")
    print(f"  Rear vertical bob {bob*1000:.2f} mm, beam pitch range {pitch_bob:.2f}°")
    print(f"  G1 walked {walk_dx:+.4f} m, min base z {base_min:.4f} m, max tilt {tilt:.2f}°")
    pickup_bilateral = sum(r["left_finger_contacts"] > 0 and r["right_finger_contacts"] > 0
                           for r in pickup)
    print(f"  Pickup bilateral finger contact {pickup_bilateral}/{WALK_STEP} steps")
    first_floor = next((r["time_s"] for r in rows if r["floor_contact"]), None)
    if first_floor is not None:
        print(f"  First payload-floor contact at {first_floor:.3f} s")
    retained = bool(first_floor is None and support.all() and heights.min() > 0.65 and grasp_peak < 0.07
                    and all(r["grasp_active"] for r in walk))
    passed = bool(retained and abs(lift_error) <= 0.03 and bob < 0.08 and attitude < 15
                  and tilt < 18 and base_min > 0.63 and walk_dx > 0.25
                  and not data.warning.number.any() and np.isclose(data.time, 5.0))
    return retained, passed, bob, pitch_bob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="show the stabilized run in MuJoCo")
    args = parser.parse_args()
    result = run_trial(True, render=args.render)
    if result is None:
        return 1
    retained, passed, bob, pitch = result
    baseline_retained, _, baseline_bob, baseline_pitch = run_trial(False)
    if retained and baseline_retained:
        print(f"Reduction: {(baseline_bob-bob)*1000:.2f} mm ({1-bob/baseline_bob:.1%}), "
              f"pitch {baseline_pitch-pitch:.2f}°")
        print(f"Frozen → stabilized rear bob: {baseline_bob*1000:.2f} → {bob*1000:.2f} mm, "
              f"pitch: {baseline_pitch:.2f}° → {pitch:.2f}°")
        passed = passed and bob < baseline_bob and pitch < baseline_pitch
    else:
        print("Loaded bob and pitch comparison requires both trials to retain the grasp.")
        passed = False
    print("PASS — compliant-weld pickup and loaded walk." if passed
          else "FAIL — compliant-weld pickup and loaded walk did not meet the acceptance checks.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
