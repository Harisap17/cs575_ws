"""Run and score the cooperative transport mission."""

import argparse
from contextlib import nullcontext
import csv
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.coop_env import CoopEnv
from planners.coop_mission import CoopMissionPlanner, Phase


LOG = Path(__file__).resolve().parents[1] / "logs/coop_mission.csv"
SUPPORT_DUTY = 0.95


def stage_scene():
    env = CoopEnv()
    env.data.joint("g1_floating_base_joint").qpos[1] = -0.35
    go2 = env.data.joint("go2_floating_base_joint").qpos
    go2[:3] = [0.38, 0.515, 0.35]
    go2[3:] = [1, 0, 0, 0]
    mj.mj_forward(env.model, env.data)
    return env


def telemetry(planner, commands, contacts):
    env = planner.env
    model, data = env.model, env.data
    payload = planner.payload_pose()
    deck = planner.deck_top()
    rear = planner.point(payload, planner.rear_station)
    front = planner.point(payload, planner.front_station)
    station = planner.point(payload, planner.load_station)
    body = env.body_states()
    deck_rotation = data.geom_xmat[planner.deck].reshape(3, 3)
    # Lateral beam center offset measured at the deck's longitudinal station.
    axis = payload[:3, 0]
    dot = float(axis @ deck_rotation[:, 0])
    cross_section = payload[:3, 3] + axis * ((deck - payload[:3, 3]) @ deck_rotation[:, 0]) / (dot if abs(dot) > 0.1 else 0.1)
    lateral = float((cross_section - deck) @ deck_rotation[:, 1])
    roots = model.body_rootid[model.geom_bodyid]
    robot_roots = {planner.g1_id, planner.go2_id}
    collisions = sum(set(roots[c.geom]) == robot_roots and c.dist < -0.0001 for c in data.contact)
    body_ground_contacts = 0
    beam_leg_contacts = 0
    for contact in data.contact:
        a, b = map(int, contact.geom)
        if planner.beam in (a, b):
            geom = b if a == planner.beam else a
            name = model.body(model.geom_bodyid[geom]).name
            beam_leg_contacts += name.startswith((
                "g1_left_hip", "g1_right_hip", "g1_left_knee", "g1_right_knee",
                "g1_left_ankle", "g1_right_ankle",
            )) and contact.dist < -0.0001
        if planner.floor not in (a, b):
            continue
        geom = b if a == planner.floor else a
        if roots[geom] not in robot_roots:
            continue
        name = model.body(model.geom_bodyid[geom]).name
        foot = ("ankle_roll_link" in name if roots[geom] == planner.g1_id
                else model.geom(geom).name in ("go2_FL", "go2_FR", "go2_RL", "go2_RR"))
        body_ground_contacts += not foot and contact.dist < -0.0001
    go2_rotation = data.xmat[planner.go2_id].reshape(3, 3)
    go2_yaw = np.degrees(np.arctan2(go2_rotation[1, 0], go2_rotation[0, 0]))
    row = dict(time_s=data.time, phase=planner.phase.value,
               go2_yaw_deg=go2_yaw,
               go2_world_vx=body["go2"].linear_velocity[0],
               go2_body_vx=go2_rotation[:, 0] @ body["go2"].linear_velocity,
               go2_body_vy=go2_rotation[:, 1] @ body["go2"].linear_velocity,
               go2_departure_gap_m=planner.departure_gap(),
               saddle_clearance_m=planner.saddle_clearance(),
               unload_stage=planner.unload_stage if planner.phase == Phase.UNLOAD_AND_PLACE else "",
               grasp_active=env.is_grasping(), grasp_error_m=planner.grasp_error(),
               front_z=front[2], rear_z=rear[2], commanded_payload_z=planner.reference[2, 3],
               commanded_payload_x=planner.reference[0, 3], commanded_payload_y=planner.reference[1, 3],
               payload_pitch_deg=np.degrees(np.arcsin(np.clip(axis[2], -1, 1))),
               payload_roll_deg=np.degrees(np.arctan2(payload[2, 1], payload[2, 2])),
               beam_leg_contacts=beam_leg_contacts, toe_x=planner.toe_x(),
               g1_height_command_m=commands.height, g1_torso_pitch_command_rad=commands.torso_rpy[1],
               gap_x=body["go2"].position[0] - body["g1"].position[0],
               saddle_station_error_m=np.linalg.norm(deck[:2] - station[:2]),
               saddle_cross_track_m=lateral, saddle_heading_cos=dot,
               deck_z=deck[2], front_rail_clearance_m=planner.front_rail_clearance(),
               collisions=collisions, body_ground_contacts=body_ground_contacts, g1_policy=env.g1.mode, clearance_verified=planner.clearance_verified)
    for name in ("g1", "go2", "payload"):
        state = body[name]
        for axis_name, value in zip("xyz", state.position, strict=True):
            row[f"{name}_{axis_name}"] = value
        for axis_name, value in zip("wxyz", state.quaternion, strict=True):
            row[f"{name}_q{axis_name}"] = value
        row[f"{name}_tilt_deg"] = np.degrees(np.arccos(np.clip(data.xmat[env.body_ids[name], 8], -1, 1)))
        row[f"{name}_speed_mps"] = np.linalg.norm(state.linear_velocity)
    for name, vec in (("g1", commands.g1), ("go2", commands.go2)):
        for key, value in zip(("vx", "vy", "yaw_rate"), vec, strict=True):
            row[f"{name}_command_{key}"] = value
    row.update({name + "_force_N": v for name, v in contacts.items()})
    return row


def verify(planner, rows):
    stages = list(Phase)[:5]
    print("Phases")
    for index, (start, state) in enumerate(planner.transitions):
        end = (planner.transitions[index + 1][0] if index + 1 < len(planner.transitions)
               else rows[-1]["time_s"])
        print(f"  {start:6.2f} s  {state:<20} {end-start:.2f} s")
    print(f"  End {rows[-1]['time_s']:.2f} s")
    if planner.reason:
        print(f"  Stop reason: {planner.reason}")
    walk = [r for r in rows if r["phase"] == Phase.COOP_TRANSPORT]
    failures = []
    observed = [state for _, state in planner.transitions]
    if observed != [stage.value for stage in stages] + [Phase.COMPLETE.value]:
        failures.append("complete sequence")
    for name, height, tilt in (("g1", .23, 35), ("go2", .22, 30)):
        min_height = min(r[f"{name}_z"] for r in rows)
        max_tilt = max(r[f"{name}_tilt_deg"] for r in rows)
        print(f"{name}: minimum base height {min_height:.3f} m, max tilt {max_tilt:.2f} deg")
        if min_height < height or max_tilt > tilt:
            failures.append(f"{name} fall")
    collisions = sum(r["collisions"] for r in rows)
    print(f"Inter-robot penetrating contacts: {collisions}")
    if collisions:
        failures.append("inter-robot collisions")
    if any(r["body_ground_contacts"] for r in rows):
        failures.append("robot body hit the floor")
    if walk:
        load = np.array([r["deck_force_N"] for r in walk])
        supported = np.mean(load > planner.support_threshold)
        mean_vertical = np.mean([r["deck_vertical_force_N"] for r in walk])
        share = mean_vertical / (planner.model.body_mass[planner.payload_id] * -planner.model.opt.gravity[2])
        rms = np.sqrt(np.mean([r["saddle_station_error_m"]**2 for r in walk]))
        peak_lateral = max(abs(r["saddle_cross_track_m"]) for r in walk)
        travel = walk[-1]["g1_x"] - planner.transport_start_x
        print(f"Transport: {travel:.3f} m, deck > 3 N in {supported:.1%} of samples, "
              f"mean normal {load.mean():.2f} N, mean vertical load share {share:.1%}")
        windows = np.convolve(load, np.full(40, 1 / 40), mode="valid")
        support_indices = np.flatnonzero(np.r_[True, load > planner.support_threshold, True])
        gap_seconds = (np.diff(support_indices).max() - 1) * planner.env.physics_dt
        print(f"Deck force > 3 N in {np.mean(windows > 3):.1%} of 200 ms windows, "
              f"longest below threshold {gap_seconds:.3f} s")
        gap = np.array([r["gap_x"] for r in walk])
        grasp_error = max(r["grasp_error_m"] for r in walk)
        print(f"Saddle station RMS tracking error {rms:.3f} m, max lateral offset {peak_lateral:.3f} m")
        print(f"World-x gap {gap[0]:.3f} to {gap[-1]:.3f} m, range {gap.min():.3f} to {gap.max():.3f} m, "
              f"max grasp error {grasp_error:.3f} m")
        forward = np.mean([r["go2_body_vx"] for r in walk])
        lateral = np.mean([r["go2_body_vy"] for r in walk])
        heading = max(abs(r["go2_yaw_deg"]) for r in walk)
        go2_dx = walk[-1]["go2_x"] - walk[0]["go2_x"]
        print(f"Go2 forward travel {go2_dx:.3f} m, mean body vx/vy {forward:.3f}/{lateral:+.3f} m/s, "
              f"max heading error {heading:.2f} deg")
        if forward <= abs(lateral) or go2_dx < 0.75 * planner.distance or heading > 15:
            failures.append("Go2 forward tracking")
        if travel < planner.distance - 0.01:
            failures.append("transport displacement")
        if supported < SUPPORT_DUTY:
            failures.append("sustained saddle load")
        if not all(r["grasp_active"] and r["grasp_error_m"] < 0.10 for r in walk):
            failures.append("transport grasp")
        if any(r["floor_force_N"] > 0.25 or r["pedestal_force_N"] > 0.25 for r in walk):
            failures.append("unplanned payload support")
    else:
        failures.append("transport was not reached")
    if not planner.clearance_verified:
        failures.append("saddle clearance")
    else:
        print(f"Before departure: front rose {planner.front_lift:.3f} m, "
              f"saddle envelope clearance {planner.departure_clearance:.3f} m")
    unloaded = [r for r in rows if r["unload_stage"] == "depart"]
    if not unloaded:
        failures.append("Go2 departure")
    else:
        departure_contact = max(r["deck_force_N"] + r["rails_force_N"] for r in unloaded)
        departure_travel = unloaded[-1]["go2_x"] - unloaded[0]["go2_x"]
        departure_elapsed = unloaded[-1]["time_s"] - unloaded[0]["time_s"] + planner.env.physics_dt
        closest = min(r["saddle_clearance_m"] for r in unloaded)
        print(f"Go2 departed +X by {departure_travel:.3f} m "
              f"in {departure_elapsed:.2f} s, peak saddle/beam force {departure_contact:.2f} N, "
              f"minimum vertical clearance {closest:.3f} m")
        if (planner.departure_separation is None or departure_travel <= 0
                or departure_elapsed < planner.departure_duration - planner.env.physics_dt / 2):
            failures.append("Go2 forward departure clearance")
        else:
            print(f"Go2 cleared the beam by {planner.departure_separation:.3f} m before placement")
        if departure_contact != 0.0:
            failures.append("beam contacted saddle during Go2 departure")
        held_rows = [r for r in rows if
                     planner.departure_time - planner.departure_hold <= r["time_s"] <= planner.departure_time]
        hold_samples = round(planner.departure_hold / planner.env.physics_dt)
        if (len(held_rows) < hold_samples or any(
                r["deck_force_N"] + r["rails_force_N"] != 0.0
                or r["front_z"] - planner.lift_origin < planner.departure_lift
                or r["payload_pitch_deg"] <= 0 or r["saddle_clearance_m"] < planner.departure_margin
                for r in held_rows
        )):
            failures.append("sustained lifted saddle clearance")
    final = rows[-1]
    if final["phase"] != Phase.COMPLETE and not planner.reason:
        failures.append("mission time limit")
    if planner.goal_x is not None:
        print(f"Final G1 x minus travel goal: {final['g1_x'] - planner.goal_x:+.3f} m")
    if planner.place_target is not None:
        placement = [r for r in rows if r["unload_stage"] in ("reach", "lower", "open")
                     or r["phase"] == Phase.COMPLETE]
        minimum_height = min(r["g1_z"] for r in placement)
        leg_contacts = sum(r["beam_leg_contacts"] for r in placement)
        if minimum_height < 0.45 or leg_contacts or any(r["g1_policy"] != "Balance" for r in placement):
            failures.append("stable placement crouch and leg clearance")
        print(f"Placement crouch minimum pelvis height {minimum_height:.3f} m, "
              f"beam/leg penetrating contacts {leg_contacts}")
        lower_entry = next((i for i, r in enumerate(rows) if r["unload_stage"] == "lower"), None)
        if lower_entry is not None:
            approach_roll = rows[lower_entry - 1]["payload_roll_deg"]
            print(f"Long-axis roll before lowering {approach_roll:.1f} deg")
            if abs(np.radians(approach_roll)) > planner.placement_roll_limit:
                failures.append("beam roll before lowering")
        place_error = np.linalg.norm(np.array([final["payload_x"], final["payload_y"]])
                                     - planner.place_target[:2, 3])
        final_toes = final["payload_x"] - final["toe_x"]
        final_roll_error = abs((final["payload_roll_deg"] + 90) % 180 - 90)
        print(f"Final placement: planar error {place_error:.3f} m, z={final['payload_z']:.3f} m, "
              f"{final_toes:.3f} m forward of toes, release speed {planner.release_speed} m/s")
        if (place_error > 0.12 or final["grasp_active"] or final["floor_force_N"] < 8
                or final["payload_speed_mps"] > 0.06 or planner.release_speed is None
                or planner.release_speed > 0.15 or abs(final["payload_z"] - .04) > .02
                or abs(final_toes - planner.placement_offset) > 0.06
                or abs(final["payload_pitch_deg"]) > 5 or final_roll_error > 5):
            failures.append("controlled floor placement")
        if final["phase"] == Phase.COMPLETE:
            released = next(i for i, r in enumerate(rows) if r["phase"] == Phase.COMPLETE)
            samples = round(planner.floor_hold / planner.env.physics_dt)
            supported = rows[released - samples:released]
            release_pose = supported[-1]
            minimum_force = min(r["floor_force_N"] for r in supported)
            print(f"Before release: floor normal at least {minimum_force:.2f} N for {planner.floor_hold:.2f} s, "
                  f"beam pitch {release_pose['payload_pitch_deg']:.1f} deg, "
                  f"long-axis roll {release_pose['payload_roll_deg']:.1f} deg")
            if (len(supported) != samples or minimum_force <= planner.floor_support
                    or not all(r["grasp_active"] for r in supported)
                    or abs(np.radians(release_pose["payload_roll_deg"])) > planner.placement_roll_limit):
                failures.append("sustained floor support before release")
    else:
        failures.append("floor placement was not reached")
    if failures:
        print("FAIL - " + ", ".join(failures))
        return 1
    print("PASS - cooperative transport and placement")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="show the mission in real time")
    args = parser.parse_args()
    env = stage_scene()
    planner = CoopMissionPlanner(env)
    if args.render:
        from mujoco import viewer as mj_viewer
        context = mj_viewer.launch_passive(env.model, env.data)
    else:
        context = nullcontext()
    rows = []
    with context as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.distance = 3.2
                viewer.cam.azimuth = 125
                viewer.cam.elevation = -22
        wall_start = time.monotonic()
        while env.data.time < 38:
            if viewer is not None and not viewer.is_running():
                planner.fail("Viewer closed")
                break
            if env.steps % env.decimation == 0:
                commands = planner.tick()
            env.step(commands.g1, commands.go2, base_height=commands.height, torso_rpy=commands.torso_rpy)
            contacts = planner.sample_contacts()
            row = telemetry(planner, commands, contacts)
            rows.append(row)
            planner.observe_step(contacts)
            if (not all(np.isfinite(a).all() for a in (env.data.qpos, env.data.qvel, env.data.efc_force))
                    or env.data.warning.number.any()):
                planner.fail("Nonfinite state or MuJoCo warning")
                break
            if viewer is not None:
                pause = wall_start + env.data.time - time.monotonic()
                if pause > 0:
                    time.sleep(pause)
                if env.steps % env.decimation == 0:
                    with viewer.lock():
                        midpoint = env.data.xpos[[planner.g1_id, planner.go2_id, planner.payload_id]].mean(axis=0)
                        viewer.cam.lookat[:] += 0.12 * (midpoint - viewer.cam.lookat)
                    viewer.sync()
            if planner.phase == Phase.FAILED:
                break
            if planner.phase == Phase.COMPLETE and env.data.time - planner.phase_start >= 1.2:
                break
    if not rows:
        print("No physics ticks were recorded")
        return 1
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(LOG)
    return verify(planner, rows)


if __name__ == "__main__":
    sys.exit(main())
