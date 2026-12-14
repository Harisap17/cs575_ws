# Cooperative payload transport — controller interfaces

The G1 leads and manipulates the payload. The Go2 provides a moving support surface. Both locomotion controllers use a 20 ms policy tick and can share one MuJoCo world stepped at 5 ms. Update both policies once per four physics steps and recompute motor PD torques at each physics step. This is the intended integration schedule. The checks in this setup exercise the robots separately.

| Controller | Float32 ONNX input → output | Output meaning |
|---|---|---|
| Go2 flat-ground community checkpoint | `obs [1,45]` → `actions [1,12]` | Joint position residuals for all four legs |
| G1 GR00T Balance and Walk | `input [B,516]` → `output [B,15]` | Joint position residuals for both legs and the waist. `B` is dynamic, tested with `B=1`. |

## Go2 — source and assets

MuJoCo Playground at `380e5bdc05fd9b5cbb8df3067e888b00f0f79c02` has no tracked Go2 task, robot XML or ONNX checkpoint. Its archived quadruped demo is `../external/mujoco_playground/rss2025/mujoco_playground/experimental/sim2sim/play_go1_joystick.py` with `onnx/go1_policy.onnx`. Consequently there is no Playground Go2 observation layout or set of gains to reproduce at this revision. The archived loader in `rss2025/mujoco_playground/_src/mjx_env.py` separately fetches MuJoCo Menagerie. With default external paths the loader would put the model under `rss2025/mujoco_playground/external_deps/mujoco_menagerie/unitree_go2/` inside the Playground checkout. Its pinned revision has Go2 `go2.xml`, `scene.xml`, `go2_mjx.xml`, `scene_mjx.xml` and meshes under `unitree_go2/`. [Pinned Menagerie model directory](https://github.com/google-deepmind/mujoco_menagerie/tree/1b86ece576591213e2b666ebf59508454200ca97/unitree_go2)

The following Go2 files are available inside this project as an independently sourced alternative. All paths below are relative to `coop_transport/`.

| Local path | Provenance and use |
|---|---|
| `assets/go2/xmls/go2.xml`, `assets/go2/xmls/assets/` | Unitree `unitree_rl_mjlab`, `src/assets/robots/unitree_go2/xmls/`, commit `1425b15f73bd4095f0df53709d7c389c3eb9e790`. The robot XML has a free base and 12 hinge joints. The training framework adds actuators during model construction. |
| `assets/go2/xmls/scene_go2.xml` | Standalone Unitree scene with 12 torque motors. The XML joint order and motor order differ. Its native timestep is 2 ms. Apply the checkpoint timing and torque mapping below for a policy adapter. |
| `assets/go2/velocity_flat/policy.onnx` and `policy.onnx.data` | Community flat-ground checkpoint from `diasAiMaster/unitree-go2-velocity-flat` at revision `9a723b7ab0784cd86abb942836aa1f208ddde891`. Keep the external weights next to the graph. |
| `assets/go2/velocity_flat/params/deploy.yaml`, `params/env.yaml`, `params/agent.yaml` | Paired deployment, training environment and PPO configuration. `provenance.json` contains source URLs and file hashes. |

[Unitree XML source](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15f73bd4095f0df53709d7c389c3eb9e790/src/assets/robots/unitree_go2/xmls) · [Checkpoint and paired configuration](https://huggingface.co/diasAiMaster/unitree-go2-velocity-flat/tree/9a723b7ab0784cd86abb942836aa1f208ddde891)

### Go2 inference contract

One observation frame, in the order below. All external observation multipliers are 1. Slices use zero-based, end-exclusive indices.

| Slice | Values |
|---|---|
| `0:3` | Base IMU angular velocity `(wx, wy, wz)` in body coordinates, rad/s |
| `3:6` | Projected unit gravity `R_world_from_base.T @ [0,0,-1]` |
| `6:9` | Body-frame commands `[vx, vy, yaw_rate]` in m/s, m/s, rad/s. Paired deployment ranges are `[-1,2]`, `[-1,1]`, `[-1,1]`. |
| `9:21` | Measured joint positions minus `q_home`, rad |
| `21:33` | Measured joint velocities relative to zero, rad/s |
| `33:45` | Previous raw 12-value policy action, initialized to zeros |

Policy and XML joint order is `FL`, `FR`, `RL`, `RR`, with `hip`, `thigh`, `calf` in each leg. Names follow `FL_hip_joint`. The standalone scene and SDK motor order is `FR`, `FL`, `RR`, `RL`. To scatter from policy order into the torque motor array, use destination indices `[3,4,5,0,1,2,9,10,11,6,7,8]`. In a merged scene resolve each joint and actuator by its prefixed name.

- `q_home = [-0.1,0.9,-1.8, 0.1,0.9,-1.8, -0.1,0.9,-1.8, 0.1,0.9,-1.8]` rad. `q_des = q_home + 0.5 * actions`. The export specifies no action clipping or gait-phase inputs. The stock Unitree deployment YAML describes a different export with gait phase and scale `0.25`.
- Training model in `params/env.yaml` uses physics `dt=0.005 s` (200 Hz), decimation 4 and policy `dt=0.020 s` (50 Hz). All joints have `Kp=20`, `Kd=1`, actuator armature `0.01` and effort limit `23.5 N·m`.
- The checkpoint's `params/deploy.yaml` instead specifies `Kp=(20,20,40)` and `Kd=(1,1,2)` for each `(hip,thigh,calf)` triplet. Use the chosen profile consistently. For a torque motor, `tau = Kp * (q_des - q) - Kd * dq`, limited to that profile's motor effort range. Link meshes and identical joint names alone do not reproduce the training dynamics.

## G1 — decoupled GR00T whole-body control

All paths in this section are relative to `../external/GR00T-WholeBodyControl/decoupled_wbc/` at `1e1ec4f5f27e6c3e03048f693bd7c60cce04afda`. The relevant stack is `decoupled_wbc`, which combines arm IK with lower-body RL. The repository also contains GEAR-SONIC, a separate controller family.

| Path | Role |
|---|---|
| `sim2mujoco/resources/robots/g1/g1_gear_wbc.xml` | Free-base 29-motor body and rigid hand geometry for locomotion. Meshes are in the sibling `meshes/` directory. |
| `control/robot_model/model_data/g1/scene_43dof.xml` | Includes `g1_29dof_with_hand.xml` with 29 body joints and 14 finger joints. The scene itself flags hand stability as a concern. |
| `control/robot_model/model_data/g1/scene_29dof_activated3dex.xml`, `lift_box_43dof.xml` | Articulated-hand scene and box task using `g1_29dof_with_hand_rev_1_0_activatedfinger.xml`. The IK model is `g1_29dof_with_hand.urdf` in the same directory. |
| `sim2mujoco/resources/robots/g1/policy/` | Git LFS weights `GR00T-WholeBodyControl-Balance.onnx` and `GR00T-WholeBodyControl-Walk.onnx`, plus NVIDIA's model license. |
| `control/main/teleop/configs/configs.py`, `control/main/teleop/configs/g1_29dof_gear_wbc.yaml` | Active model filenames, control/simulation rates, scene, motor gains and lower-body config selection. |
| `sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml`, `control/policy/g1_gear_wbc_policy.py` | Observation scales, reference posture, action transform, history construction and model switch. |
| `control/policy/wbc_policy_factory.py`, `g1_decoupled_whole_body_policy.py`, `interpolation_policy.py` (all in `control/policy/`) | Construct the two controllers, route and interpolate timed goals, merge the targets. |

### G1 inference contract

For each robot, append one 86-value frame per **50 Hz** tick. Left-pad the initial history with five zero frames and flatten six consecutive frames oldest first. The last 86 values are the newest. The policy reads 29 measured body joint positions and velocities, including the arms. Finger states, gait clock, wrist targets and payload forces have no dedicated ONNX input channels.

| Frame slice | Values |
|---|---|
| `0:3` | `[2*vx, 2*vy, 0.5*yaw_rate]` |
| `3:4` | Commanded base height in metres, default `0.74` |
| `4:7` | Commanded torso roll, pitch, yaw in radians, relative to pelvis heading |
| `7:10` | Pelvis IMU angular velocity in body coordinates × `0.5` |
| `10:13` | Unit gravity `[0,0,-1]` rotated into the pelvis frame using the base `w,x,y,z` quaternion |
| `13:42` | 29 body joint angles minus the 15 lower-body reference angles padded with 14 zeros, scale `1` |
| `42:71` | 29 body joint velocities × `0.05` |
| `71:86` | Previous raw 15-value ONNX action, initially zeros |

The controller selects Balance when the Euclidean norm of the **unscaled** `[vx,vy,yaw_rate]` is below `0.05`, and Walk otherwise. Both graphs have the same interface. `set_observation()` builds the tensor. `get_action()` latches interpolated commands and selects the graph, so a newly latched command enters the next observation. Enable policy output through `activate_policy()` for the upstream wrapper. Once enabled, `q_des_lower = q_ref + 0.25 * output`. The desired lower-body velocity and feedforward torque are zero.

| Body vector indices | Joint suffixes in order (append `_joint`) | Reference angles (rad) | Motor `Kp` / `Kd` |
|---|---|---|---|
| `0:6` left leg, `6:12` right leg | `hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll` on each side | `[-0.1,0,0,0.3,-0.2,0]` per leg | `[150,150,150,200,40,40]` / `[2,2,2,4,2,2]` |
| `12:15` waist | `waist_yaw, waist_roll, waist_pitch` | `[0,0,0]` | `[250,250,250]` / `[5,5,5]` |
| `15:22` left arm, `22:29` right arm | `shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw` on each side | Zero observation offset. Arm targets come from the upper-body controller. | `[100,100,40,40,20,20,20]` / `[5,5,2,2,2,2,2]` |

The first 15 entries are also the actor output order. For the leg and arm names prepend `left_` or `right_`. Motor gains are the simulation `MOTOR_KP` and `MOTOR_KD` used by `control/envs/g1/utils/command_sender.py`. The default simulation runs at **200 Hz**, `dt=0.005 s`. Raw XML files compile with `dt=0.002 s` before a runner applies its configuration.

### Passing wrist, finger and navigation goals together

1. `control/policy/teleop_policy.py` takes two homogeneous `(4,4)` wrist transforms from `ik_data["body_data"]`, keyed by `left_wrist_yaw_link` and `right_wrist_yaw_link`. `left_hand_data` and `right_hand_data` feed separate finger solvers. `control/teleop/teleop_retargeting_ik.py` and `control/teleop/solver/body/body_ik_solver.py` convert task-space goals to joint angles. The convenience `wrist_pose` is 14 values, left then right, each `[x,y,z,qw,qx,qy,qz]`.
2. The planner can supply the joint targets directly. For the default 43-joint articulated model with waist IK disabled, `target_upper_body_pose` has 28 values (two 7-DoF arms and two 7-DoF hands). Enabling shared waist IK adds three waist references, giving 31. Build the target by named joints in a full configuration and extract `q[robot_model.get_joint_group_indices("upper_body")]`. This API sorts by Pinocchio configuration index. The default composite output is `{"q": q}` with shape `(43,)`.
3. Submit the waypoint and velocity in the same call. `vy` is lateral linear velocity. `yaw_rate` is rotation about body z. The interpolator needs both monotonic timestamps to schedule the waypoint. Regular command updates keep the upstream one-second teleop timeout from resetting the command.

```python
# q_goal is the full IK solution in the RobotModel configuration order.
t = time.monotonic()
wbc.set_goal({
    "target_upper_body_pose": q_goal[robot_model.get_joint_group_indices("upper_body")],
    "navigate_cmd": np.array([vx, vy, yaw_rate], dtype=np.float32),
    "base_height_command": np.array([0.74], dtype=np.float32),
    "target_time": t + 0.020,
    "interpolation_garbage_collection_time": t,
})
```

4. `G1DecoupledWholeBodyPolicy.get_action()` inserts the interpolated upper joints into `q`, derives target torso RPY from forward kinematics and passes the arm vector, height, RPY and velocity into the lower wrapper. The lower wrapper accepts `arms_target_pose` but does not consume it. Measured arm motion enters via the 29-joint observation. The learned leg/waist output overwrites the lower-body group, including shared waist indices. `control/envs/g1/g1_env.py::queue_action` then maps `q` to a 29-value body command and two 7-value hand commands.

**Finger ordering at the interfaces.** In the SDK hand command each side uses `thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1`. The per-hand sender uses `Kp=[2,1,1,1,1,1,1]`, `Kd=[0.5,0.2,0.2,0.2,0.2,0.2,0.2]`. In the compiled `scene_43dof.xml` actuator array the blocks are legs, waist, left arm, left hand, right arm, right hand. Each XML hand block is **thumb, middle, index**. Names follow `left_hand_index_0_joint`. Use `get_hand_actuated_joints(q, side=...)` for SDK output and MuJoCo joint/actuator names for XML output. The ordered groups and mappings are defined in `control/robot_model/robot_model.py` and `control/robot_model/supplemental_info/g1/g1_supplemental_info.py`.

**Hand-motion cancellation while carrying.** The decoupled wrapper interpolates arm joint references open loop. A held arm vector moves with the torso. It has no automatic world-frame wrist lock or payload-feedback input. For transport, define a smooth desired world pose for the payload and a fixed payload-to-wrist grasp transform for each hand. At each control tick use the measured base pose to form `T_base_wrist_goal = inverse(T_world_base_measured) @ T_world_payload_desired @ T_payload_wrist`. Solve arm IK using the current waist posture, feed back the measured wrist pose and send the updated joints beside `navigate_cmd`. The desired payload trajectory advances during transport, so this corrects gait-induced bob and rotation while allowing intended translation. This is an integration design. Closed-loop grasp, load sharing and hand stabilization under load require simulation tests.

## Unified transport scene

Build from the project directory with `uv run --locked python envs/scene_builder.py`. The output is `assets/scene_coop.xml`. The composer attaches the robot subtrees from the activated-three-finger G1 scene and the standalone torque-motor Go2 scene. MuJoCo prefixes their model objects and rewrites references. A single shared floor supplies ground contact. Mesh paths in the saved XML are relative to its directory and use the existing G1 and Go2 mesh files.

### Reset, frames and contacts

Use `mj_resetDataKeyframe(model, data, model.key("home").id)` followed by `mj_forward(model, data)`. The home key contains the G1 reference crouch, neutral arms and fingers, and the checkpoint's Go2 home joint angles. A plain zero-joint reset selects a different posture. World +Z is up. Both free bases have identity orientation and face +X. Gravity is `[0,0,-9.81]` m/s². The shared solver uses a 5 ms timestep, `implicitfast`, an elliptic friction cone and `impratio=100`.

| Object | Frame and dimensions in metres | Contact |
|---|---|---|
| G1 | `g1_pelvis` at `(0,0,0.79)`. Source `scene_29dof_activated3dex.xml` supplies 29 body and 14 finger motors. | Original collision geoms, foot contact points and motor effort limits. |
| Go2 | `go2_base_link` at `(1.1,-0.35,0.35)`. The source calls the trunk `base_link`. | Original Go2 foot geoms and torque motors. |
| Saddle | `go2_saddle` is rigidly attached to `go2_base_link` at local `(0,0,0.057)` with yaw `+π/2`. The 0.32 × 0.15 × 0.016 m deck is centered at trunk-local `(0,0,0.065)`. Its long axis lies along trunk-local `±Y` and its upper face is at local z = 0.073. | Deck mass 0.16 kg. Deck and rails use `condim=4` and friction `[1.4,0.015,0.005]`. Deck `solref ≈ [0.087214,1.20299]`, priority 1, and contact margin 0.03517 m. |
| Saddle rails | `go2_saddle_rail_left` is aft at trunk-local `(-0.069,0,0.091)` and `go2_saddle_rail_right` is forward at `(+0.069,0,0.091)`. Each is 0.32 m long along local Y, 0.012 m wide and 0.036 m high above the deck. The 126 mm inside gap accepts the 80 mm beam. | Each rail weighs 0.02 kg. Total added saddle mass is 0.20 kg. |
| Payload | Free body `payload`, geom `payload_box`. Center `(0.45,0,0.55)`, mass 1.5 kg, local dimensions 1.10 × 0.08 × 0.08. Its local +X long axis points along world +Y at pickup (yaw +90°), leaving G1 clear. The ends in the payload frame are `(±0.55,0,0)`. | `condim=4`, friction `[1.2,0.01,0.005]`. The staged beam is free under gravity. Optional wrist welds start inactive. |
| Pedestal | Fixed world-aligned 0.16 × 0.32 × 0.51 box centered at `(0.45,0,0.255)`. Its top and the payload underside meet at z = 0.51. | `condim=4`, friction `[1.2,0.01,0.005]`. Floor friction is `[1,0.005,0.0001]`. |

The compiled model has `nq=76`, `nv=73`, `nu=55`, three free joints, 45 robot sensors, zero tendons and two initially inactive equality constraints. The world, pedestal and payload have scene-level names. Every robot body, joint, actuator and sensor has its robot prefix. Sensors retain their source names after the prefix, including `go2_imu_gyro` and `g1_imu-pelvis-angular-velocity`.

### Compiled joint and actuator maps

All indices are zero-based. The qpos and DoF columns give the start in `data.qpos` and `data.qvel`. Each free joint spans seven position and six velocity coordinates. The actuator ID indexes `data.ctrl`. These rows were checked against both standalone models by exact name and actuator transmission. In the activated G1, right-hand **middle** joints precede **index** joints in qpos, while the corresponding motors run **index** before **middle**.

#### G1

| Joint | Joint ID | qpos | DoF | Actuator | Actuator ID |
|---|---:|---:|---:|---|---:|
| g1_floating_base_joint | 0 | 0 | 0 | — | — |
| g1_left_hip_pitch_joint | 1 | 7 | 6 | g1_left_hip_pitch_joint | 0 |
| g1_left_hip_roll_joint | 2 | 8 | 7 | g1_left_hip_roll_joint | 1 |
| g1_left_hip_yaw_joint | 3 | 9 | 8 | g1_left_hip_yaw_joint | 2 |
| g1_left_knee_joint | 4 | 10 | 9 | g1_left_knee_joint | 3 |
| g1_left_ankle_pitch_joint | 5 | 11 | 10 | g1_left_ankle_pitch_joint | 4 |
| g1_left_ankle_roll_joint | 6 | 12 | 11 | g1_left_ankle_roll_joint | 5 |
| g1_right_hip_pitch_joint | 7 | 13 | 12 | g1_right_hip_pitch_joint | 6 |
| g1_right_hip_roll_joint | 8 | 14 | 13 | g1_right_hip_roll_joint | 7 |
| g1_right_hip_yaw_joint | 9 | 15 | 14 | g1_right_hip_yaw_joint | 8 |
| g1_right_knee_joint | 10 | 16 | 15 | g1_right_knee_joint | 9 |
| g1_right_ankle_pitch_joint | 11 | 17 | 16 | g1_right_ankle_pitch_joint | 10 |
| g1_right_ankle_roll_joint | 12 | 18 | 17 | g1_right_ankle_roll_joint | 11 |
| g1_waist_yaw_joint | 13 | 19 | 18 | g1_waist_yaw_joint | 12 |
| g1_waist_roll_joint | 14 | 20 | 19 | g1_waist_roll_joint | 13 |
| g1_waist_pitch_joint | 15 | 21 | 20 | g1_waist_pitch_joint | 14 |
| g1_left_shoulder_pitch_joint | 16 | 22 | 21 | g1_left_shoulder_pitch_joint | 15 |
| g1_left_shoulder_roll_joint | 17 | 23 | 22 | g1_left_shoulder_roll_joint | 16 |
| g1_left_shoulder_yaw_joint | 18 | 24 | 23 | g1_left_shoulder_yaw_joint | 17 |
| g1_left_elbow_joint | 19 | 25 | 24 | g1_left_elbow_joint | 18 |
| g1_left_wrist_roll_joint | 20 | 26 | 25 | g1_left_wrist_roll_joint | 19 |
| g1_left_wrist_pitch_joint | 21 | 27 | 26 | g1_left_wrist_pitch_joint | 20 |
| g1_left_wrist_yaw_joint | 22 | 28 | 27 | g1_left_wrist_yaw_joint | 21 |
| g1_left_hand_thumb_0_joint | 23 | 29 | 28 | g1_left_hand_thumb_0_joint | 22 |
| g1_left_hand_thumb_1_joint | 24 | 30 | 29 | g1_left_hand_thumb_1_joint | 23 |
| g1_left_hand_thumb_2_joint | 25 | 31 | 30 | g1_left_hand_thumb_2_joint | 24 |
| g1_left_hand_middle_0_joint | 26 | 32 | 31 | g1_left_hand_middle_0_joint | 25 |
| g1_left_hand_middle_1_joint | 27 | 33 | 32 | g1_left_hand_middle_1_joint | 26 |
| g1_left_hand_index_0_joint | 28 | 34 | 33 | g1_left_hand_index_0_joint | 27 |
| g1_left_hand_index_1_joint | 29 | 35 | 34 | g1_left_hand_index_1_joint | 28 |
| g1_right_shoulder_pitch_joint | 30 | 36 | 35 | g1_right_shoulder_pitch_joint | 29 |
| g1_right_shoulder_roll_joint | 31 | 37 | 36 | g1_right_shoulder_roll_joint | 30 |
| g1_right_shoulder_yaw_joint | 32 | 38 | 37 | g1_right_shoulder_yaw_joint | 31 |
| g1_right_elbow_joint | 33 | 39 | 38 | g1_right_elbow_joint | 32 |
| g1_right_wrist_roll_joint | 34 | 40 | 39 | g1_right_wrist_roll_joint | 33 |
| g1_right_wrist_pitch_joint | 35 | 41 | 40 | g1_right_wrist_pitch_joint | 34 |
| g1_right_wrist_yaw_joint | 36 | 42 | 41 | g1_right_wrist_yaw_joint | 35 |
| g1_right_hand_thumb_0_joint | 37 | 43 | 42 | g1_right_hand_thumb_0_joint | 36 |
| g1_right_hand_thumb_1_joint | 38 | 44 | 43 | g1_right_hand_thumb_1_joint | 37 |
| g1_right_hand_thumb_2_joint | 39 | 45 | 44 | g1_right_hand_thumb_2_joint | 38 |
| g1_right_hand_middle_0_joint | 40 | 46 | 45 | g1_right_hand_middle_0_joint | 41 |
| g1_right_hand_middle_1_joint | 41 | 47 | 46 | g1_right_hand_middle_1_joint | 42 |
| g1_right_hand_index_0_joint | 42 | 48 | 47 | g1_right_hand_index_0_joint | 39 |
| g1_right_hand_index_1_joint | 43 | 49 | 48 | g1_right_hand_index_1_joint | 40 |

#### Go2

| Joint | Joint ID | qpos | DoF | Actuator | Actuator ID |
|---|---:|---:|---:|---|---:|
| go2_floating_base_joint | 44 | 50 | 49 | — | — |
| go2_FL_hip_joint | 45 | 57 | 55 | go2_FL_hip | 46 |
| go2_FL_thigh_joint | 46 | 58 | 56 | go2_FL_thigh | 47 |
| go2_FL_calf_joint | 47 | 59 | 57 | go2_FL_calf | 48 |
| go2_FR_hip_joint | 48 | 60 | 58 | go2_FR_hip | 43 |
| go2_FR_thigh_joint | 49 | 61 | 59 | go2_FR_thigh | 44 |
| go2_FR_calf_joint | 50 | 62 | 60 | go2_FR_calf | 45 |
| go2_RL_hip_joint | 51 | 63 | 61 | go2_RL_hip | 52 |
| go2_RL_thigh_joint | 52 | 64 | 62 | go2_RL_thigh | 53 |
| go2_RL_calf_joint | 53 | 65 | 63 | go2_RL_calf | 54 |
| go2_RR_hip_joint | 54 | 66 | 64 | go2_RR_hip | 49 |
| go2_RR_thigh_joint | 55 | 67 | 65 | go2_RR_thigh | 50 |
| go2_RR_calf_joint | 56 | 68 | 66 | go2_RR_calf | 51 |

The remaining joint is `payload_free` (joint ID 57, qpos start 69, DoF start 67, unactuated).

## Closed-loop policy wrappers

The controller methods take current MuJoCo data after `mj_forward`. The two ONNX wrappers run on the CPU. The controllers hold their latest desired positions between policy ticks. The environment scatters the resulting torques by exact actuator ID at each physics tick.

| Interface | Contract |
|---|---|
| `Go2Controller(model, policy_path=POLICY)` | Loads the flat-ground export. `reset()` restores `q_home` and a zero previous action. `observation(data, command)` returns a float32 `(45,)` vector. `update_policy(data, command)` computes the 12 desired angles. `compute_torques(data)` returns 12 torques aligned with `actuator_ids` in FL, FR, RL, RR policy order. Uses deployment gains and clips every motor to ±23.5 N·m. |
| `G1Controller(model, policy_dir=POLICIES)` | Loads Walk and Balance. `reset()` zeros the six-frame history and previous action and restores the lower reference and neutral upper targets. `update_policy(data, command, height=0.74, torso_rpy=(0,0,0))` builds an observation with this tick’s command, selects Balance or Walk at the 0.05 command norm threshold, and updates the lower targets. `set_upper_body_targets(arms, fingers)` accepts separate 14-element radian vectors and holds them across ticks. `position_targets()` returns an independent copy of the complete 43-angle vector. `compute_torques(data)` returns 43 torques aligned with `actuator_ids`. |
| `CoopEnv(scene_path=SCENE, clear_course=False)` | Owns one `MjModel`, `MjData` and both controllers. `reset()` restores the home keyframe, policy histories and schedule. `step(g1_command, go2_command, base_height=0.74, torso_rpy=(0,0,0))` advances 5 ms, applying torque PD on every call and sampling commands at step indices 0, 4, 8, … . Commands are body-frame `[vx, vy, yaw_rate]`. Set G1 arm and finger targets via `env.g1` before stepping. |
| `env.body_states()`, `env.contact_forces()` | Return detached snapshots. Body states are keyed by `g1`, `go2`, and `payload` and include the world position, wxyz quaternion, and world-frame linear and angular velocity at the body frame origin. Contacts report geom names (or numeric fallback identifiers), signed distance in metres, and force and torque vectors in the contact frame. Force index 0 is normal. |

G1 wrapper vectors contain 15 leg and waist angles, 14 arm angles and 14 finger angles in that order. Each arm uses the body order above, left before right. Each hand uses the SDK finger order above, left before right. The `arm_names`, `finger_names` and `joint_names` tuples expose the exact prefixed order. For example, the right index-0 finger maps to qpos 48 and actuator 39 whereas the right middle-0 finger maps to qpos 46 and actuator 41. The wrapper resolves both ends of each transmission by name.

**Actuator mode.** The active actuators in the articulated G1 scene compile as hinge torque motors with unit transmission gear, fixed unit gain and zero actuator bias. The upstream `control/envs/g1/sim/base_sim.py` computes PD torques from joint position and velocity commands. Thus the wrapper exposes desired angles separately from `data.ctrl`, which receives torque in N·m. G1 uses the documented body and finger gains and applies the compiled joint effort limits. Both wrappers validate the transmission and torque mode when binding actuators.

`clear_course=True` moves the pedestal and its payload 3 m in world +Y in the environment instance. This preserves the payload’s support and clears the locomotion course while retaining the two robot spawn poses. The default reset uses the staged pickup layout.

## G1 dual-arm IK and wrist stabilization

`G1ArmIK(model=None, damping=0.025, rotation_weight=0.20)` uses the caller's compiled model or loads `assets/scene_coop.xml`. It owns a private `MjData` and copies measured `qpos` into that scratch state on each solve. The only modified coordinates are the 14 arm joints, resolved through `G1Controller.arm_names`. The current pelvis, legs and waist (`qpos[0:22]` in this scene) remain fixed throughout the solve.

| Interface | Contract |
|---|---|
| `wrist_transforms(data)` | Returns a `(2,4,4)` array of world-from-wrist transforms, left then right. Frame origins and orientations are those of `g1_left_wrist_yaw_link` and `g1_right_wrist_yaw_link`. No palm-site offset is applied. |
| `solve(data, world_wrists, seed=None, iterations=12, max_step=None, bounded=False, posture_gain=0.0)` | Returns 14 radian targets in controller arm order. Defaults to measured arm angles and accepts the previous target as a seed. Joint bounds are compiled from the MJCF. Optional `max_step` bounds per-joint movement from the seed or measured pose for one solve. `bounded=True` uses a joint-bounded least-squares primary solve. A positive `posture_gain` enables the redundant-arm correction. |
| `stabilize(data, world_payload_des, payload_wrists, **solve_options)` | Forms two world wrist targets from a desired payload pose and a `(2,4,4)` array of fixed payload-to-wrist transforms. Call before each 50 Hz policy tick. |
| `interpolate_pose(start, end, fraction)`, `minimum_jerk(fraction)` | Clamp the segment fraction to `[0,1]` and apply the quintic blend `10u³−15u⁴+6u⁵`. Pose interpolation uses linear translation and shortest-arc rotation with this blend. |
| `finger_targets(fraction)` | Returns 14 radian angles in the SDK finger order used by `G1Controller.set_upper_body_targets(arms, fingers)`. |

The open preset is zero. In SDK order `thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1`, the left close preset is `[0,0.80,1.35,-1.05,-1.15,-1.05,-1.15]`. The right uses mirrored signs. These are geometric closure targets. Retention depends on contact geometry, pose and effort. The verifier uses 45% of this preset for the square beam.

For each wrist, `T_world_wrist_des = T_world_payload_des @ T_payload_wrist`. Equivalently, relative to the measured pelvis, `T_base_wrist_des = inv(T_world_base_meas) @ T_world_wrist_des`. The solver works in world coordinates with the measured pelvis and waist preserved. Each iteration computes `e = [p_goal − p_measured, w * log(R_goal @ R_measured.T)]`. The primary correction uses the weighted Jacobian `J` with damping. The optional secondary correction is `Δq_posture = n nᵀ k_posture (q_nominal − q)`, where `n` is the unit right null vector of the `6×7` wrist Jacobian. For full row rank, `n nᵀ = I − J⁺J` with the undamped Moore–Penrose inverse. The resulting secondary motion leaves the linearized wrist twist unchanged. A uniform scale fits available joint and target-step room and caps the secondary increment at 0.035 rad per iteration. The solver relinearizes after each update to limit finite-step wrist error.

In shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw order, the nominal posture is `[-0.40, ±0.30, 0, 1.15, 0, 0, 0]` rad. The plus sign is for the left shoulder roll and the minus sign is for the right. The wrist targets and mechanical limits still govern reachable posture.

## Compliant rear grasp and visualization

`grasp_left_weld` and `grasp_right_weld` connect the respective G1 wrist-yaw bodies to the free payload. Both start inactive. They use `solref=[0.023,1]`, `solimp=[0.85,0.95,0.015,0.5,2]`, and `torquescale=0.45`. Each weld acts through the solver with finite compliance. The payload retains its mass and collision contacts, including the Go2 saddle interface.

- `CoopEnv.engage_grasp()` captures the current relative pose and enables both welds through `data.eq_active`. Each solver anchor lies on the beam axis at the corresponding wrist's projected longitudinal coordinate. MuJoCo stores the anchor in payload coordinates and its coincident point plus the relative quaternion in wrist coordinates in `model.eq_data`. The caller decides when proximity is adequate. Engaging an already active grasp preserves the captured frames.
- `CoopEnv.release_grasp()` disables both welds and preserves pose and velocity. `is_grasping()` is true while both welds are active. `reset()` restores the home key and inactive weld defaults.
- The verifier stages G1 at world `(0,-0.35,0.79)` in memory. The shared scene retains the original home pose. Nominal left/right wrist targets at pickup are world `(0.26,-0.22,0.53)` and `(0.26,-0.48,0.53)` m. The rear measurement point is payload-local `(-0.35,0,0)` m. The front tip at payload-local `(+0.55,0,0)` stays clear of the grasp. Capture requires each hand to have a finger geom within 25 mm of the beam after closure.
- At capture the planner records measured payload-to-wrist transforms. The lift brings the desired rear point to world z = 0.73 m. During walking the level payload target advances along +X using low-pass-filtered G1 displacement. The comparison holds the same lift-boundary arm joint targets fixed while leaving the welds, fingers and locomotion controller active. Beam pitch is the signed inclination of the long axis above world horizontal.

Run the paired test headlessly with `uv run --locked python scripts/verify_grasp_walk.py`. Add `--render` or run `uv run --locked python scripts/view_grasp_walk.py` to view the stabilized run in MuJoCo and then run the frozen-arm comparison headlessly. The passive viewer paces the 5 ms physics ticks against wall time, syncs at 50 Hz and smoothly follows the G1/payload midpoint.

## Cooperative transport mission

`CoopMissionPlanner(env, distance=1.5)` runs on the 50 Hz policy boundary. Call `tick()` once every four physics steps. It writes the upper-body targets and returns the two body-frame velocity commands, G1 pelvis height and torso reference. Hold the returned commands for four 5 ms calls to `CoopEnv.step()`. The planner exposes its current `phase`, transition timestamps, abort reason, grasp error and saddle/placement measurements. The verifier records telemetry at 200 Hz.

The benchmark stages the robots in memory. G1 starts at `(0,-0.35,0.79)` and Go2 starts at `(0.38,0.515,0.35)`, both facing world +X at yaw zero. The initial crosswise beam and Go2's rotated saddle channel both run along world Y. The beam, pedestal and home key retain their canonical poses. Both robots walk forward along world +X during transport.

| Phase | Control and transition |
|---|---|
| `PICKUP` | G1 follows the rear-lane crouch, reach and finger-closure sequence. It captures the welds when both hands are within 25 mm and lifts with the measured grasp transforms. It transitions when the rear rises above 0.68 m and pedestal reaction has cleared. Go2 receives zero commands. |
| `ALIGN_AND_LOAD` | Go2 tracks the measured load station 0.50 m along the beam from its center, 50 mm behind the tip. It turns its local +Y channel toward the beam axis. G1 shifts the rear reference 60 mm toward Go2 and tilts the beam front down. The deck normal force must exceed 3 N for 0.30 s before walking. |
| `COOP_TRANSPORT` | G1 commands 0.25 m/s forward with bounded lateral and heading correction. World-frame IK advances the rear target with filtered G1 travel. A bounded pitch bias from deck height and normal-force feedback preloads the front. `DECEL_AND_SETTLE` starts once measured G1 travel reaches 1.5 m. |
| `DECEL_AND_SETTLE` | The forward feedforward falls to zero over a 0.8 s quintic ramp. Go2 uses spacing corrections during the ramp and settling interval, then receives a zero command. G1 must return to Balance with deck support before unloading. |
| `UNLOAD_AND_PLACE` | G1 adds up to 41 mm to its height command while lifting out of the saddle. The front must rise at least 80 mm with at least 5 mm of measured clearance above the fore/aft rails and less than 0.25 N of saddle contact. Go2 then walks forward at 0.30 m/s. After at least 1.5 s and 20 mm of world-X clearance, G1 brings the wrist midpoint toward the floor goal and rolls the beam toward a +68° long-axis reference. The horizontal approach starts before the vertical descent. G1 crouches in Balance and opens its fingers after 0.30 s of floor support. The verifier observes the free beam for 1.20 s after release. |

During transport and settling, the Go2 follower uses `e_x = 0.60 x_beam_station + 0.40 x_reference_station − x_deck_top + 0.020` and `e_y = y_beam_station − y_deck_top`. The reference station comes from G1's perpendicular payload target. Blending it into the fore/aft error keeps Go2 advancing when the measured beam points backward. The world planar command is `[1.12*vx_G1, 0] + diag(5.106, 4.003) e + 0.12 filtered(de/dt)`. The command projects onto Go2's body axes. Forward velocity is clamped to `[0,0.50]` m/s and lateral trim to `±0.12` m/s. Alignment uses the measured station with a local staging offset of −35 mm in world X and zero feedforward. It allows fore/aft correction at up to 0.22 m/s and lateral correction at up to 0.161 m/s. The yaw command is `2.3 e_yaw + 0.04 de_yaw/dt`, capped at `±0.45` rad/s. Alignment tracks `beam_yaw − π/2` (limited to `±0.22` rad around world +X). Transport, settling and departure reference world +X. The verifier reports relative travel, signed beam skew about world +Y, and station tracking. It requires at most 50 mm of net gap change and 8° of peak absolute beam skew during transport.

The nominal 126 mm rail gap leaves 23 mm per side for the 80 mm beam at zero yaw and roll. The deck top is measured each tick from the saddle geom transform. Near the initial standing pose it is around 0.43 m. The payload is pitched down toward Go2 while G1 holds the rear, and deck load is measured from the payload-to-deck contact pair. The verifier reports vertical deck reaction divided by payload weight separately from the deck normal used for acceptance. Rail contacts are logged separately.

From `coop_transport/`, use `uv run --locked python scripts/verify_mission.py` for headless verification and `uv run --locked python scripts/view_mission.py` (or `verify_mission.py --render`) for the real-time passive viewer. Both produce `logs/coop_mission.csv` and return a nonzero status if physical acceptance fails, even when the planner reaches `COMPLETE`.

### Saddle contact and transport preload

The saddle deck uses `solref ≈ [0.087214, 1.20299]` (time constant in seconds and damping ratio), deck priority 1, and a 35.17 mm contact margin. The margin models an effective compliant contact envelope above the nominal box surface. MuJoCo can generate load-bearing contact within that envelope before the nominal box surfaces touch. This is a simulation parameter and is not a measured material property. The deck box and rails keep their original dimensions. The builder preserves the tuned contact values through XML export.

During alignment the normal-force integral targets 10.469 N and remains bounded. Over the first 0.5 s of transport, a quintic blend lowers the rear grasp reference by 23 mm and adds 175 mm of downward offset to the front-station reference used to compute pitch. These are command offsets. The actual beam pose and contact reactions follow from the compliant grasp, robot dynamics and contact solve.

The mission uses bounded damped least-squares IK during unloading. The solve includes the compiled joint limits and a 0.055 rad target increment limit. Posture gain is `0.075` during lift and departure and `0.070` during the floor approach. The floor target is 0.19 m forward and 0.31 m toward world +Y from the measured pelvis when Go2 clears. The midpoint approaches that goal horizontally over 1.7 s while the beam rolls. After the nominal descent, the controller adds up to 80 mm of downward reference bias until the floor carries 8 N. Floor contact also triggers a progressive 7 mm stance-height reduction and lower arm stiffness. After release G1 raises and withdraws the open hands before the final floor check. The verifier requires deck normal force above 3 N in at least 95% of raw transport samples. It also checks that each elbow stays outward and below its shoulder in the torso frame during the roll, crouch and finger opening.
