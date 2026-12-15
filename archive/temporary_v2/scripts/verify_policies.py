"""Run both pretrained policies on an unloaded, unobstructed shared course."""

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.coop_env import CoopEnv


LOG = Path(__file__).resolve().parents[1] / "logs/policy_locomotion.csv"
STANDING_STEPS = 300
WALKING_STEPS = 600
ROBOTS = ("g1", "go2")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_interfaces(env):
    """Check reset, tensor layout and named scattering before the locomotion run."""
    model, data = env.model, env.data
    original = data.qpos.copy()
    g1, go2 = env.g1, env.go2
    finger_targets = 0.01 * np.arange(14)
    g1.set_upper_body_targets(np.zeros(14), finger_targets)
    for name in ("g1_right_hand_index_0_joint", "g1_right_hand_middle_0_joint"):
        index = g1.joint_names.index(name)
        require(g1.actuator_ids[index] == model.actuator(name).id
                and g1.qpos_ids[index] == model.joint(name).qposadr[0],
                f"Bad binding for {name}")
        require(g1.position_targets()[index] == finger_targets[index - 29],
                f"Bad target for {name}")

    np.testing.assert_array_equal(go2.actuator_ids, [46, 47, 48, 43, 44, 45, 52, 53, 54, 49, 50, 51])
    obs = go2.observation(data, (0.25, 0.1, -0.2))
    require(obs.shape == (45,) and obs.dtype == np.float32, "Go2 input contract")
    np.testing.assert_allclose(obs, [0, 0, 0, 0, 0, -1, 0.25, 0.1, -0.2] + [0] * 36)

    env.step((0.05, 0, 0))
    require(g1.mode == "Walk", "G1 must select Walk at the threshold")
    require(g1.history.shape == (6, 86) and g1.history.dtype == np.float32, "G1 history contract")
    np.testing.assert_array_equal(g1.history[:-1], 0)
    np.testing.assert_allclose(g1.history[-1, :13], [0.1, 0, 0, 0.74, 0, 0, 0, 0, 0, 0, 0, 0, -1])
    np.testing.assert_allclose(g1.history[-1, 13:], 0)
    np.testing.assert_array_equal(g1.position_targets()[29:], finger_targets)

    expected_g1 = g1.history.copy()
    expected_go2 = go2.prev_action.copy()
    for _ in range(3):
        env.step()
        np.testing.assert_array_equal(g1.history, expected_g1)
        np.testing.assert_array_equal(go2.prev_action, expected_go2)
    env.step()
    np.testing.assert_array_equal(g1.history[-2], expected_g1[-1])
    require(g1.mode == "Balance", "G1 did not tick on the fourth-step boundary")
    env.reset()
    np.testing.assert_array_equal(g1.history, 0)
    np.testing.assert_array_equal(go2.prev_action, 0)
    np.testing.assert_array_equal(g1.position_targets()[15:], 0)
    np.testing.assert_array_equal(data.qpos, original)


def pose_row(state):
    roll, pitch, _ = Rotation.from_quat(state.quaternion, scalar_first=True).as_euler("xyz", degrees=True)
    w, x, y, z = state.quaternion
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x*x + y*y), -1, 1)))
    return dict(zip(("x", "y", "height", "vx", "roll_deg", "pitch_deg", "tilt_deg"),
                    (*state.position, state.linear_velocity[0], roll, pitch, tilt), strict=True))


def main():
    env = CoopEnv(clear_course=True)
    verify_interfaces(env)
    start = env.body_states()
    model, data = env.model, env.data
    roots = {env.body_ids[name] for name in ROBOTS}
    geom_roots = model.body_rootid[model.geom_bodyid]
    rows = []
    cross_contacts = 0
    peak_torque = 0.0
    for step in range(STANDING_STEPS + WALKING_STEPS):
        walking = step >= STANDING_STEPS
        speed = 0.35 if walking else 0.0
        env.step((speed, 0, 0), (speed, 0, 0))
        require(env.g1.mode == ("Walk" if walking else "Balance"), "Wrong G1 policy for phase")
        require(all(np.isfinite(a).all() for a in (data.qpos, data.qvel, data.qacc,
                    data.ctrl, data.sensordata, data.efc_force)), f"Invalid state at step {step}")
        wrenches = env.contact_forces()
        require(all(np.isfinite(c.force).all() and np.isfinite(c.torque).all() for c in wrenches),
                f"Invalid contact wrench at step {step}")
        cross_contacts += sum(set(geom_roots[c.geom]) == roots for c in data.contact)
        peak_torque = max(peak_torque, np.max(np.abs(data.ctrl[env.go2.actuator_ids])))
        states = env.body_states()
        row = dict(time_s=data.time, phase="walk" if walking else "stand", command_vx=speed,
                   g1_policy=env.g1.mode, gap_x=states["go2"].position[0] - states["g1"].position[0])
        for name in ROBOTS:
            row.update({f"{name}_{key}": val for key, val in pose_row(states[name]).items()})
        rows.append(row)

    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("Phase | Robot | Mean world vx | Δx | Min height | Max |roll| | Max |pitch| | Max tilt")
    boundary = rows[STANDING_STEPS - 1]
    for phase, samples in (("stand", rows[:STANDING_STEPS]), ("walk", rows[STANDING_STEPS:])):
        for name, min_height in (("g1", 0.65), ("go2", 0.23)):
            series = {key: np.array([row[f"{name}_{key}"] for row in samples])
                      for key in ("x", "height", "vx", "roll_deg", "pitch_deg", "tilt_deg")}
            origin = start[name].position[0] if phase == "stand" else boundary[f"{name}_x"]
            travel = series["x"][-1] - origin
            speed = series["vx"].mean()
            height = series["height"].min()
            roll = np.abs(series["roll_deg"]).max()
            pitch = np.abs(series["pitch_deg"]).max()
            tilt = series["tilt_deg"].max()
            print(f"{phase:5} | {name:3} | {speed:+.4f} m/s | {travel:+.4f} m | "
                  f"{height:.4f} m | {roll:.2f}° | {pitch:.2f}° | {tilt:.2f}°")
            require(height > min_height and tilt < 20, f"{name} lost its stance during {phase}")
            if phase == "stand":
                require(abs(travel) < 0.20 and abs(series["vx"][-50:].mean()) < 0.15,
                        f"{name} did not settle on the zero command")
            else:
                require(speed > 0.15 and travel > 0.45, f"{name} did not advance while commanded")

    gap_start, gap_end = boundary["gap_x"], rows[-1]["gap_x"]
    print(f"Walk longitudinal gap (Go2 − G1) {gap_start:.4f} → {gap_end:.4f} m, drift {gap_end-gap_start:+.4f} m")
    require(np.isclose(data.time, 4.5) and not data.warning.number.any(), "Solver warning or time reset")
    require(cross_contacts == 0 and peak_torque <= 23.5, "Robot contact or Go2 torque clamp failure")
    print(f"PASS — 900 steps in {data.time:.1f} s, {cross_contacts} inter-robot contacts, "
          f"peak Go2 commanded torque {peak_torque:.3f} N·m")
    print(LOG)


if __name__ == "__main__":
    main()
