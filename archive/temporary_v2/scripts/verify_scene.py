"""Audit the composed MJCF and run a two-second, torque-only stationary hold."""

from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.scene_builder import G1_SOURCE, GO2_SOURCE, SCENE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_maps(model):
    """Compare every robot joint, address and transmission against its standalone model."""
    offsets = np.zeros(4, dtype=int)
    for prefix, path in (("g1_", G1_SOURCE), ("go2_", GO2_SOURCE)):
        source = mj.MjModel.from_xml_path(str(path))
        by_joint = {}
        for i in range(source.nu):
            name = prefix + source.actuator(i).name
            actuator = model.actuator(name)
            jid = int(source.actuator_trnid[i, 0])
            require(actuator.id == offsets[3] + i, f"Actuator index changed for {name}")
            require(model.actuator_trntype[actuator.id] == mj.mjtTrn.mjTRN_JOINT
                    and model.actuator_trnid[actuator.id, 0] == offsets[0] + jid,
                    f"Wrong transmission for {name}")
            by_joint[jid] = (name, actuator.id)
        print(f"\n{prefix} joint | joint ID | qpos start | dof start | actuator | actuator ID")
        for i in range(source.njnt):
            joint = model.joint(prefix + (source.joint(i).name or "floating_base_joint"))
            expected = offsets[:3] + [i, source.jnt_qposadr[i], source.jnt_dofadr[i]]
            actual = [joint.id, model.jnt_qposadr[joint.id], model.jnt_dofadr[joint.id]]
            require(np.array_equal(actual, expected), f"Incorrect index map for {joint.name}")
            name, aid = by_joint.get(i, ("—", "—"))
            print(f"| {joint.name} | {actual[0]} | {actual[1]} | {actual[2]} | {name} | {aid} |")
        for i in range(source.nbody - 1):
            model.body(prefix + source.body(i + 1).name)
        for i in range(source.nsensor):
            model.sensor(prefix + source.sensor(i).name)
        offsets += [source.njnt, source.nq, source.nv, source.nu]

    require((model.njnt, model.nq, model.nv, model.nu) == tuple(offsets + [1, 7, 6, 0]),
            "Expected just one additional payload free joint")
    require(model.neq == 2 and model.ntendon == 0 and not model.eq_active0.any(),
            "Expected two inactive grasp welds and no tendons")
    require(model.nsensor == 45, "Unexpected sensor inventory")


# Nominal motor gains except the three G1 sagittal leg joints per side, stiffened
# for a fixed-angle hold without a learned policy or external balancing forces.
G1_GAINS = {
    "hip_pitch": (1200, 2), "hip_roll": (150, 2), "hip_yaw": (150, 2),
    "knee": (1600, 4), "ankle_pitch": (800, 2), "ankle_roll": (40, 2),
    "shoulder_pitch": (100, 5), "shoulder_roll": (100, 5), "shoulder_yaw": (40, 2),
    "elbow": (40, 2), "wrist_roll": (20, 2), "wrist_pitch": (20, 2), "wrist_yaw": (20, 2),
}


def hold_parameters(name):
    """Return reference position, Kp and Kd for a named motor."""
    if name.startswith("go2_"):
        _, leg, joint = name.split("_")
        return {"hip": (-0.1 if leg.endswith("L") else 0.1, 20, 1),
                "thigh": (0.9, 20, 1), "calf": (-1.8, 40, 2)}[joint]
    joint = name.removeprefix("g1_").removesuffix("_joint")
    if joint.startswith("waist_"):
        return 0, 250, 5
    _, joint = joint.split("_", maxsplit=1)
    if joint.startswith("hand_"):
        return (0, 2, 0.5) if joint == "hand_thumb_0" else (0, 1, 0.2)
    ref = {"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2}.get(joint, 0.0)
    return ref, *G1_GAINS[joint]


def verify_layout(model, data):
    require(model.opt.timestep == 0.005 and model.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST,
            "Incorrect integration settings")
    np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
    for name, pos in (("g1_pelvis", [0, 0, 0.79]), ("go2_base_link", [1.1, -0.35, 0.35])):
        np.testing.assert_allclose(data.body(name).xpos, pos)
        np.testing.assert_allclose(data.body(name).xquat, [1, 0, 0, 0])
    np.testing.assert_allclose(data.body("payload").xpos, [0.45, 0, 0.55])
    np.testing.assert_allclose(data.body("payload").xmat.reshape(3, 3)[:, 0], [0, 1, 0], atol=1e-6)
    box = model.geom("payload_box")
    np.testing.assert_allclose(box.size, [0.55, 0.04, 0.04])
    np.testing.assert_allclose(box.friction, [1.2, 0.01, 0.005])
    require(box.condim[0] == 4 and np.isclose(model.body("payload").mass[0], 1.5),
            "Incorrect payload properties")
    stand = model.geom("pedestal_top")
    np.testing.assert_allclose(data.geom(box.name).xpos[2] - box.size[2],
                               data.geom(stand.name).xpos[2] + stand.size[2])
    require(model.body("go2_saddle").parentid[0] == model.body("go2_base_link").id
            and model.body("go2_saddle").jntnum[0] == 0, "Saddle must be rigidly mounted")
    trunk = data.body("go2_base_link")
    trunk_rotation = trunk.xmat.reshape(3, 3)
    deck = data.geom("go2_saddle_deck")
    channel = trunk_rotation.T @ deck.xmat.reshape(3, 3)[:, 0]
    np.testing.assert_allclose(channel, [0, 1, 0], atol=1e-6)
    for side, x in (("left", -0.069), ("right", 0.069)):
        rail = data.geom(f"go2_saddle_rail_{side}")
        center = trunk_rotation.T @ (rail.xpos - trunk.xpos)
        np.testing.assert_allclose(center, [x, 0, 0.091], atol=1e-6)


def verify_hold(model):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    mj.mj_forward(model, data)
    verify_layout(model, data)
    joints = model.actuator_trnid[:, 0]
    qadr, vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    target, kp, kd = np.array([hold_parameters(model.actuator(i).name)
                               for i in range(model.nu)]).T
    np.testing.assert_allclose(data.qpos[qadr], target)

    roots = [model.body(name).id for name in ("g1_pelvis", "go2_base_link", "payload")]
    weights = model.body_subtreemass[roots] * abs(model.opt.gravity[2])
    floor, stand, box = [model.geom(name).id for name in ("floor", "pedestal_top", "payload_box")]
    robot = model.body_rootid[model.geom_bodyid]  # torso, foot and saddle inherit their free root
    g1_feet = {model.body(f"g1_{side}_ankle_roll_link").id for side in ("left", "right")}
    go2_feet = {model.geom(f"go2_{leg}").id for leg in ("FL", "FR", "RL", "RR")}
    loads = np.zeros((400, 3))
    wrench = np.empty(6)
    peak_force = worst_overlap = 0.0
    cross_contacts = 0
    min_height = np.full(2, np.inf)
    max_tilt = np.zeros(2)

    for step in range(400):
        data.ctrl[:] = kp * (target - data.qpos[qadr]) - kd * data.qvel[vadr]
        mj.mj_step(model, data)
        require(all(np.isfinite(a).all() for a in (data.qpos, data.qvel, data.qacc,
                    data.actuator_force, data.sensordata, data.efc_force)), f"Invalid state at {step}")
        for i, contact in enumerate(data.contact):
            a, b = contact.geom
            ids = {a, b}
            bodies = {robot[a], robot[b]}
            if bodies == set(roots[:2]):
                cross_contacts += 1
                worst_overlap = max(worst_overlap, -contact.dist)
            mj.mj_contactForce(model, data, i, wrench)
            require(np.isfinite(wrench).all(), f"Nonfinite contact wrench at step {step}")
            peak_force = max(peak_force, np.linalg.norm(wrench[:3]))
            if floor in ids:
                foot = b if a == floor else a
                if model.geom_bodyid[foot] in g1_feet:
                    loads[step, 0] += wrench[0]
                elif foot in go2_feet:
                    loads[step, 1] += wrench[0]
                else:
                    raise ValueError(f"Unexpected floor contact with {model.body(model.geom_bodyid[foot]).name}")
            elif ids == {stand, box}:
                loads[step, 2] += wrench[0]
            elif stand in ids or box in ids:
                raise ValueError(f"Robot touched staged payload or pedestal at step {step}")

        # Read the just-integrated free poses. Contact measurements above belong to the solved step.
        for i, bid in enumerate(roots[:2]):
            adr = model.jnt_qposadr[model.body_jntadr[bid]]
            min_height[i] = min(min_height[i], data.qpos[adr + 2])
            _, qx, qy, _ = data.qpos[adr + 3:adr + 7]
            tilt = np.degrees(np.arccos(np.clip(1 - 2 * (qx*qx + qy*qy), -1, 1)))
            max_tilt[i] = max(max_tilt[i], tilt)

    require(np.isclose(data.time, 2.0) and not data.warning.number.any(), "Solver warning or time reset")
    mj.mj_forward(model, data)
    for contact in data.contact:
        if set(robot[contact.geom]) == set(roots[:2]):
            cross_contacts += 1
            worst_overlap = max(worst_overlap, -contact.dist)
    drift = np.linalg.norm(data.body("payload").xpos - [0.45, 0, 0.55])
    print(f"\n400 steps, {data.time:.3f} s, inter-robot contacts={cross_contacts}, "
          f"max inter-robot penetration={worst_overlap:.6f} m")
    print(f"Peak individual contact force={peak_force:.3f} N, payload displacement={drift:.6f} m")
    for i, label in enumerate(("G1 feet", "Go2 feet", "payload on pedestal")):
        tail = loads[-100:, i]
        print(f"{label}: last 0.5 s normal force min/mean/max = "
              f"{tail.min():.3f}/{tail.mean():.3f}/{tail.max():.3f} N, weight={weights[i]:.3f} N")
    for i, label in enumerate(("G1", "Go2")):
        print(f"{label}: min base height={min_height[i]:.4f} m, max tilt={max_tilt[i]:.3f} deg")

    require(cross_contacts == 0, "Inter-robot contact during hold")
    require(np.all(np.abs(loads[-100:] / weights - 1) <= 0.05), "Unsettled support forces")
    require(peak_force <= 2 * weights[:2].max(), "Excessive transient contact force")
    require(np.all(min_height > [0.70, 0.22]) and np.all(max_tilt < 12), "Robot lost its stance")
    require(drift < 0.001, "Payload moved on the pedestal")
    print("PASS — finite state and contact wrenches, upright robots and settled independent supports.")


if __name__ == "__main__":
    scene = mj.MjModel.from_xml_path(str(SCENE))
    print(f"nq={scene.nq}, nv={scene.nv}, nu={scene.nu}")
    verify_maps(scene)
    verify_hold(scene)
