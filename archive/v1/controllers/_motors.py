"""Named MuJoCo torque motor bindings and single-batch ONNX inference."""

import mujoco as mj
import numpy as np
import onnxruntime as ort


def vector(values, size, label):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"{label} must contain {size} finite values")
    return values


def bind_motors(model, joints, actuators):
    jids = np.array([model.joint(name).id for name in joints])
    aids = np.array([model.actuator(name).id for name in actuators])
    if not (
        np.all(model.jnt_type[jids] == mj.mjtJoint.mjJNT_HINGE)
        and np.all(model.actuator_trntype[aids] == mj.mjtTrn.mjTRN_JOINT)
        and np.array_equal(model.actuator_trnid[aids, 0], jids)
        and np.all(model.actuator_gear[aids, 0] == 1)
        and np.all(model.actuator_gaintype[aids] == mj.mjtGain.mjGAIN_FIXED)
        and np.all(model.actuator_gainprm[aids, 0] == 1)
        and np.all(model.actuator_biastype[aids] == mj.mjtBias.mjBIAS_NONE)
        and np.all(model.actuator_dyntype[aids] == mj.mjtDyn.mjDYN_NONE)
    ):
        raise ValueError("Expected name-matched unit-gear hinge torque motors")
    return jids, aids, model.jnt_qposadr[jids], model.jnt_dofadr[jids]


class OnnxPolicy:
    def __init__(self, path, input_name, output_name, width, actions):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        inp, = self.session.get_inputs()
        out, = self.session.get_outputs()
        for tensor, name, size in ((inp, input_name, width), (out, output_name, actions)):
            if (tensor.name != name or tensor.type != "tensor(float)" or len(tensor.shape) != 2
                    or tensor.shape[0] not in (1, "batch_size") or tensor.shape[1] != size):
                raise ValueError(f"Unexpected ONNX tensor contract in {path}: {tensor.name}")
        self.input_name = input_name
        self.output_name = output_name
        self.actions = actions

    def __call__(self, observation):
        if not np.isfinite(observation).all():
            raise ValueError("Nonfinite policy observation")
        result, = self.session.run([self.output_name], {self.input_name: observation[None, :]})
        if result.shape != (1, self.actions) or not np.isfinite(result).all():
            raise ValueError("Unexpected ONNX action")
        return result[0]
