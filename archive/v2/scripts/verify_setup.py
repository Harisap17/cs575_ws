"""Verify the standalone robot assets and inference contracts on CPU."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
GO2 = ROOT / "assets/go2"
WBC = ROOT.parent / "external/GR00T-WholeBodyControl/decoupled_wbc"
G1 = WBC / "sim2mujoco/resources/robots/g1"
SCENES = WBC / "control/robot_model/model_data/g1"


def check_model(path, dimensions):
    model = mujoco.MjModel.from_xml_path(str(path))
    assert (model.nq, model.nv, model.nu) == dimensions, path
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all(), path
    print(f"{path.name}: nq/nv/nu = {dimensions}, one finite physics step")
    return model


def check_policy(path, input_name, output_name, batch, width, actions):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    inp, = session.get_inputs()
    out, = session.get_outputs()
    assert (inp.name, inp.type, inp.shape) == (input_name, "tensor(float)", [batch, width]), path
    assert (out.name, out.type, out.shape) == (output_name, "tensor(float)", [batch, actions]), path
    y, = session.run([out.name], {inp.name: np.zeros((1, width), dtype=np.float32)})
    assert y.shape == (1, actions) and np.isfinite(y).all(), path
    print(f"{path.name}: {inp.name}{inp.shape} -> {out.name}{out.shape}, finite CPU output")


def main():
    checkpoint = GO2 / "velocity_flat"
    manifest = json.loads((checkpoint / "provenance.json").read_text())
    for name, record in manifest["files"].items():
        assert hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() == record["sha256"], name

    robot = check_model(GO2 / "xmls/go2.xml", (19, 18, 0))
    scene = check_model(GO2 / "xmls/scene_go2.xml", (19, 18, 12))
    joint_names = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                   for joint in ("hip", "thigh", "calf")]
    assert [robot.joint(i).name for i in range(1, robot.njnt)] == joint_names
    scene_names = [scene.joint(j).name for j in scene.actuator_trnid[:, 0]]
    assert [scene_names.index(name) for name in joint_names] == [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
    check_policy(checkpoint / "policy.onnx", "obs", "actions", 1, 45, 12)

    check_model(G1 / "g1_gear_wbc.xml", (36, 35, 29))
    check_model(SCENES / "scene_43dof.xml", (50, 49, 43))
    check_model(SCENES / "scene_29dof_activated3dex.xml", (50, 49, 43))
    check_model(SCENES / "lift_box_43dof.xml", (57, 55, 43))
    for name in ("Balance", "Walk"):
        path = G1 / "policy" / f"GR00T-WholeBodyControl-{name}.onnx"
        check_policy(path, "input", "output", "batch_size", 516, 15)


if __name__ == "__main__":
    main()
