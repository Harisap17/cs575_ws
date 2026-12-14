# Cooperative transport engineering log

## 2026-12-07 — workspace setup and controller reconnaissance

### Environment

Initialized `~/cs575_ws/coop_transport` with `uv init --bare --python 3.12 --vcs none`. Added `mujoco`, `onnxruntime`, `numpy` and `scipy` with `uv add`. Pinned the interpreter series with `uv python pin 3.12` and synchronized `uv.lock`. `controllers/`, `envs/` and `planners/` are importable packages. `assets/` holds the Go2 files, `scripts/` holds the verification entry point, and `logs/` and `.venv/` are ignored.

| Component | Verified version or choice |
|---|---|
| OS | Ubuntu 24.04.5 LTS, x86-64 |
| Python / uv | CPython 3.12.3 / uv 0.11.28 |
| MuJoCo | 4.1.0 |
| ONNX Runtime | 1.32.0, `CPUExecutionProvider` |
| NumPy / SciPy | 2.5.5 / 1.18.1 |
| Git / Git LFS | 2.43.0 / 3.4.1 |

The target hardware is the supplied RTX 2060 (6 GB VRAM) and 16 GB RAM. CPU inference avoids a CUDA runtime dependency for these small networks. The sandbox could not query the NVIDIA driver. All reported runtime checks used CPU and headless MuJoCo. PyTorch, JAX, Isaac Lab and the upstream training stacks were unnecessary for those checks.

### Sources

Both requested clones were created in `~/cs575_ws/external/` with `git clone --depth 1`. Each reported a shallow repository, one reachable commit and a clean working tree.

| Checkout | Revision | Observation |
|---|---|---|
| `mujoco_playground` | `380e5bdc05fd9b5cbb8df3067e888b00f0f79c02` | About 37 MiB. The RSS 2025 joystick example and policy are for Go1. No tracked Go2 filenames or Go2 task/controller source surfaced. The archived loader points to a separate Menagerie checkout whose pinned revision contains Go2 XMLs. |
| `GR00T-WholeBodyControl` | `1e1ec4f5f27e6c3e03048f693bd7c60cce04afda` | About 4.7 GiB including `.git`. Shallow history still materializes LFS assets (meshes and weights). Both decoupled WBC ONNX graphs loaded from this clone. |

To provide a Go2 contract with inspectable weights, imported only the Unitree XML asset directory and its repository license from the local MSc project's `vendor/unitree_rl_mjlab` commit `1425b15f73bd4095f0df53709d7c389c3eb9e790`. Copied the community `go2_velocity_flat` export and accompanying configuration from that project's `policies/` directory. Verified all seven files listed in its provenance manifest against SHA-256. The copies under `assets/go2/` are independent of the MSc workspace. This combination is a candidate for integration. See the [architecture and source paths](ARCHITECTURE.md).

### Integration findings

- **Go2 has two joint orders and two gain profiles.** The standalone XML groups joint positions as FL/FR/RL/RR and lists torque motors as FR/FL/RR/RL. The checkpoint's training gains are uniform while the supplied deployment gains double the calf stiffness and damping. Its paired config uses 45 observations and action scale `0.5`. The stock Unitree YAML adds two gait-phase channels and uses `0.25`.
- **The G1 demo configs are easy to mix up.** The active factory uses `BaseConfig.wbc_model_path` for the LFS weights. The matching resource YAML still names `ft92.onnx` and `ft109.onnx`, which are absent from this checkout. The shipped Walk/Balance models take `86 × 6 = 516` values. A stale YAML comment mentions `76 × 6`, and the gait demo builds a different 95-value frame. The standalone example also explicitly creates CUDA Torch tensors. The project verifies the actual model files directly with ONNX Runtime.
- **Finger articulation depends on the XML.** The 29-motor locomotion XML has rigid fingers. The 43-motor scenes expose seven independent finger joints per hand, and `scene_43dof.xml` carries an upstream hand-stability caveat. The XML finger motor order differs from the SDK hand command order. Check actual joint names when composing the shared scene.
- **Wrist stabilization needs feedback.** The upstream composite controller accepts simultaneous timed upper-body joints and navigation velocity. Its upper-body interpolator receives no measured wrist or payload state. The architecture records the pose transform needed to generate corrective IK targets while the base moves.

### Verification

From `~/cs575_ws/coop_transport`, restore the pinned packages with `uv sync --locked` and repeat the headless checks with `uv run --locked python scripts/verify_setup.py`. The checker also verifies the Go2 manifest and the policy-to-motor permutation.

| Compiled XML | `nq / nv / nu` | Result |
|---|---|---|
| Go2 `go2.xml` | `19 / 18 / 0` | One finite step. Robot-only model requires an actuator configuration. |
| Go2 `scene_go2.xml` | `19 / 18 / 12` | One finite step with torque motors. |
| G1 `g1_gear_wbc.xml` | `36 / 35 / 29` | One finite step. |
| G1 `scene_43dof.xml` and `scene_29dof_activated3dex.xml` | `50 / 49 / 43` each | One finite step per scene. |
| G1 `lift_box_43dof.xml` | `57 / 55 / 43` | One finite step with the free box. |

Batch-one zero-input inference returned finite float32 actions for Go2 `(1,45) → (1,12)` and for each G1 graph `(1,516) → (1,15)`. These checks establish model loading, dimensions, motor mapping for Go2, and executable inference. Closed-loop walking, payload pickup, moving load sharing, braking and unloading remain untested in this workspace.

## 2026-12-07 — unified scene and 2.0 s headless hold

Built `assets/scene_coop.xml` with `envs/scene_builder.py`. Both robots and the payload have free bases. The composer attaches the activated-finger G1 and the Go2 torque-motor subtree with disjoint namespaces, preserves source transmissions and replaces the standalone Go2 keyframe with a combined `home` key. No new dependencies. The compiled dimensions are `nq=76`, `nv=73`, `nu=55`.

The payload spawn coordinates specify its center. At pickup the 1.10 m beam lies crosswise along world Y to leave both robot spawns clear. Its underside touches the fixed pedestal top at 0.51 m. The 0.20 kg Go2 saddle is mounted at the top of the trunk collision box, with longitudinal raised rails. The saddle uses sliding/torsional/rolling friction coefficients `[1.4,0.015,0.005]`. The payload and pedestal use `[1.2,0.01,0.005]`. All three interfaces specify four-dimensional contact. The verified hold stages the beam on the pedestal for pickup.

### PD hold and results

Ran `uv run --locked python scripts/verify_scene.py`. The script compared all robot joint IDs, qpos/DoF addresses, actuator IDs and transmissions with the standalone source models. It stepped at 200 Hz for 400 ticks, applying position PD at each tick. Gravity and collisions were active throughout. The test applied no external base wrench, tether, posture reset, or locomotion policy.

The first run with the nominal G1 WBC gains pitched forward and contacted the pedestal. For the stationary test, both sagittal leg chains used higher proportional gains at hip pitch (1200), knee (1600) and ankle pitch (800) N·m/rad. Their derivative gains were 2, 4 and 2 N·m·s/rad respectively. Other G1 motors retained the documented gains. Go2 used the deployment profile, with `Kp=[20,20,40]` and `Kd=[1,1,2]` per leg. All joint references remained constant. The change is local to the hold verifier. The walking-policy gains remain documented in the controller section.

| Measurement | G1 | Go2 | Payload on pedestal |
|---|---:|---:|---:|
| Expected weight (N), including saddle on Go2 | 337.407 | 151.137 | 14.715 |
| Summed normal force, min / mean / max over final 0.5 s (N) | 336.379 / 337.596 / 338.649 | 151.138 / 151.139 / 151.139 | 14.715 / 14.715 / 14.715 |
| Minimum base height over 2 s (m) | 0.7812 | 0.2550 | — |
| Maximum base tilt over 2 s (degrees) | 2.629 | 2.126 | — |

**Pass.** There were zero nonfinite states or contact wrenches, zero MuJoCo warnings, zero inter-robot contacts and 0 m detected inter-robot penetration. Neither robot touched the staged payload or pedestal. Peak individual contact force magnitude across all 400 steps was 200.914 N. Final payload displacement was 0.108 mm.

The verifier checks each of the last 100 samples against ±5% of the supported weight to distinguish sustained support from a transient impact. It also checks for falls, unplanned floor contacts, transient force above twice the heavier robot's weight, and payload displacement of 1 mm or greater. These are stationary commissioning checks. Loaded saddle retention, grasping and coordinated walking have yet to be tested. The full numeric output is in `logs/scene_hold.txt` and the compiled index tables are in [ARCHITECTURE.md](ARCHITECTURE.md).

## 2026-12-07 — closed-loop standing and simultaneous walking

Ran `uv run --locked python scripts/verify_policies.py` against the combined scene. The verifier cleared the course by translating the pedestal and free payload together 3 m in world +Y in memory. Both robots started in the home keyframe with neutral G1 arm and finger targets. Both commands were zero for 300 physics steps (0–1.5 s), then `[0.35,0,0]` for 600 steps (1.5–4.5 s). G1 selected Balance and Walk respectively. Both ONNX policies ran at 50 Hz with torque PD at 200 Hz.

| Phase | Robot | Mean world vx (m/s) | Δx (m) | Min base z (m) | Max absolute roll (°) | Max absolute pitch (°) | Max tilt (°) |
|---|---|---:|---:|---:|---:|---:|---:|
| Stand | G1 | −0.0456 | −0.0685 | 0.7429 | 0.14 | 3.79 | 3.79 |
| Stand | Go2 | +0.0247 | +0.0370 | 0.3161 | 1.85 | 1.35 | 2.29 |
| Walk | G1 | +0.2733 | +0.8200 | 0.7431 | 5.08 | 6.18 | 7.57 |
| Walk | Go2 | +0.3665 | +1.0994 | 0.3597 | 2.34 | 1.08 | 2.34 |

Both robots stayed upright with zero inter-robot contacts, nonfinite states or contact wrenches, and no MuJoCo warnings. Peak Go2 commanded torque was 20.245 N·m. G1 averaged 0.0767 m/s below the 0.35 m/s walking command and Go2 averaged 0.0165 m/s above it. The longitudinal gap grew from 1.2055 to 1.4848 m in three seconds (+0.2793 m). This passes the unloaded locomotion check. The observed tracking difference matters for future load sharing, which this run did not exercise.

No gain or command bias tuning was applied. G1 used the documented WBC body and finger gains with the XML effort limits. Go2 used the deployment gains and ±23.5 N·m torque clamp. The higher G1 gains from the earlier fixed-position hold were unnecessary with ONNX feedback. The verifier also checked the policy tensor layouts, four-step cadence, reset behavior, and right-hand target routing. Per-step pose, forward velocity, policy mode and gap are available in `logs/policy_locomotion.csv`.

## 2026-12-07 — dual-arm IK and contact-only grasp trial

Implemented `planners/g1_arm_ik.py` and ran `uv run --locked python scripts/verify_grasp_walk.py` plus the `--compare` pelvis-relative trial. The tests use the canonical free 1.5 kg beam, original hand collision geoms, original pedestal and articulated finger joints. G1 starts from the home keyframe, crouches in Balance using a 0.52 m height and 0.25 rad torso pitch command, then returns toward the 0.74 m height command through the lift. The reach blends over 0.62 s, the fingers close at 0.54–0.84 s, and the lift references rise 0.18 m at 1.30–2.00 s. G1 receives the requested 0.25 m/s forward command for 2.00–5.00 s. Go2 receives zero velocity throughout.

The verifier used arm proportional gains at 2.5× nominal and derivative gains at √2.5× nominal. Finger gains were 8 N·m/rad and 0.2 N·m·s/rad, with closure at 45% of the mirrored preset. The compiled effort limits applied throughout. The reach and gain settings are local to the test. The canonical scene hash matched the previous phase.

### Kinematic verification

With a known reachable wrist target, perturbing the pelvis pose produced a maximum residual of 0.35 mm and 0.012° after IK. The test checked the input `qpos` for mutation and verified that the scratch solve preserved its first 22 coordinates. On identical synthetic pelvis and waist motion, peak-to-peak wrist height was 3.97 mm per side with frozen arms and 0.80 / 0.02 mm with IK (left/right). This measures kinematic cancellation under the imposed perturbation.

### Physical verification

| Metric | World-frame IK | Pelvis-relative comparison |
|---|---:|---:|
| Peak beam center z during pickup | 0.7641 m | 0.7641 m |
| Beam center z at 2.0 s, error from 0.73 m | 0.7564 m, +26.4 mm | 0.7564 m, +26.4 mm |
| Bilateral finger contacts during pickup | 57 / 400 steps | 57 / 400 steps |
| Left / right finger contact during walk | 0.0% / 0.5% | 0.0% / 0.0% |
| Maximum payload-relative wrist offset error during walk | 1.2391 m | 1.1185 m |
| Beam height range during walk, including drop | 0.0269–0.7547 m | 0.0297–0.7547 m |
| Maximum beam attitude error during walk, including drop | 115.66° | 117.28° |
| G1 forward travel during walk | +0.2759 m | +0.2202 m |
| G1 min pelvis height / max tilt during walk | 0.6788 m / 14.83° | 0.6788 m / 14.93° |

**Grasp and loaded-walking verification failed.** The beam reached the height range during a transient. It had already lost bilateral finger contact at the phase boundary and first contacted the floor at 2.395 s in the world-frame run. The two trials therefore supply no valid loaded vertical bob attenuation estimate. The height range after loss of contact records the fall. The unloaded policy regression still passes. The verifier exits with status 1 for the failed physical acceptance checks and saves the measured series in `logs/grasp_walk_stabilized.csv` and `logs/grasp_walk_pelvis_relative.csv`.

Approach screens covered wrist position and rotation, crouch height, torso pitch, closure amplitude, arm and finger gains, and bounded target updates. Some settings raised the beam briefly. The full tested sequences did not maintain bilateral grasp through pickup and walking. The older MSc fixed-wrist and prealigned handle runs informed the finger preset. This trial uses the square beam and moving wrists of the current scene.

## 2026-12-07 — compliant rear grasp and loaded walking

Regenerated the scene with two inactive wrist welds. The verifier stages G1 at y = −0.35 m to reach the rear lane. Both finger surfaces were in contact at capture (−0.73 mm and −0.46 mm signed geom distances at 0.840 s). The equality residual at engagement was zero within numerical precision. The pickup lifts from 1.10 to 2.00 s, followed by three seconds at the 0.25 m/s forward command. The beam and pedestal retain their original spawn poses. Existing test-local arm and finger gains were reused.

The final settings use 23 ms weld time constants, damping ratio 1, and 0.45 torque scale. Anchors are near the hands along the beam axis. Center-anchored trials either had larger grasp offset errors or yielded weaker pitch attenuation.

| Measurement | World-frame IK | Frozen arms |
|---|---:|---:|
| Rear-point height at 2.0 s | 0.7122 m | 0.7122 m |
| Rear-point lift error relative to 0.7300 m | −17.8 mm | −17.8 mm |
| Rear-point vertical peak-to-peak during walk | 56.55 mm | 167.72 mm |
| Long-axis pitch peak-to-peak during walk | 5.68° | 9.22° |
| Max payload-relative wrist offset error | 19.7 mm | 23.7 mm |
| Bilateral finger-contact samples during walk | 88.8% | 96.3% |
| G1 forward travel | 0.7417 m | 0.7572 m |
| Minimum pelvis height / maximum tilt during walk | 0.6979 m / 6.85° | 0.6979 m / 6.77° |

Both runs retained the weld-assisted grasp for the walking phase with zero drops and no external payload support. World-frame IK reduced rear-point vertical motion by 111.17 mm (66.3%) and beam pitch range by 3.54°. Go2 stood clear of the beam. These measurements cover G1-only carriage. Go2 saddle load sharing remains a separate milestone.

The headless grasp verifier, weld lifecycle checks, stationary scene check and unloaded locomotion regression passed. The paired per-step traces are `logs/grasp_walk_weld_stabilized.csv` and `logs/grasp_walk_weld_frozen_arms.csv`.

The MuJoCo viewer smoke test through `scripts/view_grasp_walk.py` completed and reproduced the headless metrics. The stabilized trial ran in the passive viewer and the frozen-arm trial ran headlessly.

## 2026-12-07 — cooperative mission benchmark

Implemented the 50 Hz `CoopMissionPlanner` and ran `uv run --locked python scripts/verify_mission.py`. The benchmark pre-stages Go2 on the front side facing world +Y and G1 in the rear lane. The canonical scene stays unchanged. Go2 aligns its deck with the beam and tracks primarily by sidestepping as both robots travel in world +X. The follower's feedforward compensates for observed strafing response and drift. During load transfer, G1 tilts the beam around its rear reference and adds a bounded preload based on deck height and reaction.

| Phase | Start | Duration | Observed outcome |
|---|---:|---:|---|
| Pickup | 0.00 s | 2.02 s | Weld-assisted grasp cleared the pedestal. Rear height at transition was 0.7125 m. |
| Align and load | 2.02 s | 2.78 s | Measured deck force exceeded 3 N for the 0.30 s transition hold. |
| Cooperative transport | 4.80 s | 6.00 s | G1 advanced 1.502 m with the grasp active throughout. |
| Decelerate and settle | 10.80 s | 1.40 s | G1 returned to Balance. Deck force was 6.76 N at the end of settling. |
| Unload and place | 12.20 s | 9.78 s | Raised the front 117 mm, with 63 mm measured rail clearance before departure. Go2 departed for 1.50 s with 0 N of beam contact on its saddle. G1 rolled the square beam to keep wrist targets above it, crouched, waited for floor support and released. |
| Post-release observation | 21.98 s | 0.70 s | Beam stayed at floor height. |

The full state sequence reached `COMPLETE` at 21.98 s. There were zero falls, robot body strikes on the floor, or penetrating inter-robot contacts. G1's minimum pelvis height and maximum tilt were 0.733 m / 5.98° during transport and 0.249 m / 24.88° over the full run including the floor-placement crouch. Go2's full-run values were 0.316 m / 5.47°. Transport grasp error peaked at 87 mm. The world-x robot gap changed from 0.524 to 0.474 m (range 0.327–0.538 m). Saddle station error was 70 mm RMS and peak cross-track offset was 33 mm. Final G1 position was 95 mm behind the travel goal after the stop and crouch. The beam settled at `(1.661,-0.322,0.045)` m, 53 mm from the planned floor point in XY. Release speed was 1.17 mm/s.

**The physical acceptance run failed the sustained-sharing criterion.** The deck carried a mean 8.02 N normal force and 54.0% of the beam weight in the vertical direction, but stayed above 3 N in only 75.0% of transport samples against the 95% criterion. The longest interval below threshold was 0.495 s. A 200 ms rolling mean exceeded 3 N in 90.7% of windows. The planner state and the acceptance outcome are reported independently. The verifier exits with status 1 and preserves the full trace in `logs/coop_mission.csv`.

Tuning screened follower gain, onset ramps, deck-height and force feedback, pitch preload, and deck-contact damping. Some settings increased the instantaneous duty cycle to roughly 84% in transport-only probes. None reached 95%. The committed run uses the stock saddle contact geometry and preserves the physically verified departure and placement.

The real-time viewer launcher reproduced the headless transition times, load measurements and placement outcome. The standalone compliant-grasp-and-walk regression continues to pass.

## 2026-12-09 — sustained saddle sharing

`uv run --locked python scripts/verify_mission.py` exited **0** with the existing acceptance checks. The deck normal force exceeded 3 N in **95.1%** of raw transport samples, up from 75.0%. Mean deck normal was **9.89 N** and mean vertical reaction was **66.5%** of beam weight. The longest interval below 3 N shrank from 495 ms to **35 ms**. Every 200 ms rolling mean exceeded 3 N.

| Check | Measured result |
|---|---:|
| G1 transport displacement | 1.505 m |
| Saddle station tracking error | 69 mm RMS |
| Peak saddle cross-track error | 29 mm |
| World-X inter-robot gap | 0.514 → 0.437 m, range 0.365–0.535 m |
| Maximum grasp offset error during transport | 63 mm |
| Beam rise / rail clearance before departure | 92 mm / 79 mm |
| Go2 departure | 1.50 s with 0 N of beam contact on deck or rails |
| Final beam z / planar placement error | 44 mm / 55 mm |
| Beam speed at release | 0.12 mm/s |
| Falls, non-foot ground strikes, or penetrating inter-robot contacts | 0 |

Pickup, align/load, transport, settle and unload took 2.02, 2.30, 6.28, 1.40 and 11.34 s. G1 released the beam at 23.34 s. The checker observed it through 24.54 s. Full-run maximum tilt was 33.60° for G1 during floor handling and 5.26° for Go2.

Alignment now targets approximately 10 N. Transport adds 18.1 mm of rear-reference lowering and 99.4 mm of front-station downward bias over 0.5 s. The deck uses a 35.17 mm effective compliant contact envelope, an 87.21 ms time constant, and a 1.203 damping ratio. The deck geometry and rail dimensions are unchanged. The calibrated margin and solver parameters describe a simulation contact model. The numerical result applies to this benchmark configuration.

Higher transport preload changed the posture entering unload. Bounded arm IK restored rail clearance and floor reach. A final small crouch and reduced arm stiffness shifted load onto the floor before release. G1 then raised and withdrew the open hands to clear the beam during the 1.20 s settling observation. These changes preserved the 8 N floor-support gate and the existing departure, placement and fall checks.

`verify_scene.py`, `verify_policies.py`, and `verify_grasp_walk.py` each exited 0 with the regenerated scene. The full mission trace is in `logs/coop_mission.csv`.

## 2026-12-09 — forward-walking Go2 with crosswise saddle

Rotated `go2_saddle` by +90° about trunk-local Z. The 126 mm channel now runs along trunk-local Y with fore/aft rails at x = ±69 mm. The existing deck and rail friction, `condim=4`, and deck `solref ≈ [0.087214, 1.20299]`, priority and margin were preserved. `verify_scene.py` checks the channel axis and both rail centers from the compiled model.

Go2 starts at `(0.380, 0.515, 0.350)` m with yaw zero. Its follower uses G1's forward command as world +X feedforward, tracks the front station with PD and limited lateral trim, and holds +X heading through transport and departure. The forward-gait calibration uses a 35 mm aft station bias, 23 mm of rear-reference lowering, 175 mm of front-station downward bias, and a 10.469 N force setpoint. G1 lifts off the rails before Go2 departs. A world-X clearance gate then allows the beam roll and crouch, with bounded floor approach and a faster post-release rise.

| Phase | Start | Duration |
|---|---:|---:|
| Pickup | 0.00 s | 2.02 s |
| Align and load | 2.02 s | 2.30 s |
| Cooperative transport | 4.32 s | 7.94 s |
| Decelerate and settle | 12.26 s | 1.40 s |
| Unload and place | 13.66 s | 9.08 s |
| Post-release observation | 22.74 s | 1.20 s |

| Measurement | Result |
|---|---:|
| Raw deck force above 3 N | 97.2% of transport samples |
| Mean deck normal / vertical share of payload weight | 10.08 N / 68.7% |
| Longest interval at or below 3 N | 40 ms |
| Saddle station RMS error / peak cross-track error | 43 mm / 45 mm |
| World-X base gap | 0.518 → 0.264 m, range 0.147–0.518 m |
| Forward travel | G1 1.504 m, Go2 1.250 m |
| Mean Go2 body-frame `vx` / `vy`, peak heading error | +0.157 / −0.017 m/s, 1.97° |
| Peak wrist-to-beam offset error during transport | 87 mm |
| Beam rise / vertical rail clearance before departure | 82 mm / 65 mm |
| Go2 departure | +0.380 m in 1.69 s, peak saddle–beam force 0 N |
| Horizontal clearance before floor placement | 24 mm |
| Final beam height / planar placement error | 40 mm / 49 mm |
| Payload speed at release | 0.34 mm/s |
| Falls, non-foot ground strikes, or penetrating inter-robot contacts | 0 |

`uv run --locked python scripts/verify_mission.py` exited 0. `verify_scene.py`, `verify_policies.py`, and `verify_grasp_walk.py` also exited 0. The viewer launcher uses the same verifier and follows both robots and the payload. The measured mission trace is `logs/coop_mission.csv`.

## 2026-12-10 — arm posture and matched forward travel

Added an exact wrist-Jacobian null direction to the arm IK. It draws the redundant joint configuration toward a symmetric carrying posture with ±0.30 rad nominal shoulder roll, zero nominal shoulder yaw and wrist roll, and 1.15 rad nominal elbow flexion. The primary wrist correction and joint bounds remain active. During unloading, the floor approach begins with a horizontal wrist-midpoint shift and a 68° beam-roll reference. The locomotion scene and saddle contact settings were unchanged.

Go2 now uses `1.12*vx_G1` feedforward and a 20 mm lead during transport and settling. The fore/aft correction blends 60% of the measured load-station coordinate with 40% of its perpendicular reference. An initial run using only the measured station kept as much as 233 mm of lag, so the reference blend was added to prevent beam skew from pulling the follower backward.

| Transport or unloading metric | Dec. 9 baseline | Dec. 10 verified run |
|---|---:|---:|
| G1 / Go2 forward travel | 1.504 / 1.250 m | 1.501 / 1.504 m |
| Go2 minus G1 travel | −255 mm | +3 mm |
| World-X base gap, start → end | 0.518 → 0.264 m | 0.518 → 0.521 m |
| Minimum world-X base gap | 0.147 m | 0.508 m |
| Beam yaw skew from world +Y, RMS / peak | 16.81° / 24.83° | 1.81° / 3.99° |
| Raw deck force above 3 N / mean deck normal | 97.2% / 10.08 N | 97.5% / 10.60 N |
| Minimum outward elbow offset, left / right | 14.7 / −2.1 mm | 32.6 / 13.3 mm |
| Minimum downward elbow offset, left / right | 128.5 / 82.1 mm | 145.1 / 122.3 mm |
| Mean absolute shoulder yaw, left / right | 1.64 / 2.04 rad | 1.01 / 0.77 rad |
| Final planar error from the planned floor point | 49 mm | 12 mm |

Elbow offsets are measured from the corresponding shoulder in the torso frame during the roll, crouch and finger opening. The left/right wrist roll reached 1.40 / 1.54 rad in magnitude while following the grasp. The physical left elbow briefly reached its soft upper limit. The benchmark checks the elbow geometry and wrist tracking throughout the specified motion.

Pickup, align/load, transport, settle and unload took 2.02, 2.30, 5.80, 1.40 and 13.26 s. The front rose 82 mm with 90 mm of rail clearance. Go2 traveled 0.415 m during its 1.50 s departure with zero saddle–beam force, and passed the world-X separation gate with 0.443 m of clearance. The beam was released at 24.78 s at 1.08 mm/s and settled at `(1.784, −0.246, 0.040)` m. There were zero falls, non-foot ground strikes, or penetrating inter-robot contacts. G1 minimum pelvis height and peak tilt were 0.253 m and 22.72°. The deck carried a mean vertical reaction equal to 72.4% of payload weight, with 1,131 of 1,160 transport samples above 3 N. The longest interval at or below 3 N was 20 ms.

`uv run --locked python scripts/verify_mission.py` exited 0 on two runs with the new travel, skew and elbow checks enabled. `verify_grasp_walk.py` also exited 0. With posture regularization, both bounded and unbounded test solves reduced the joint-space distance to nominal from 1.505 to 1.172 rad with 0.253 mm and 0.077° wrist residuals. The regularized loaded walk reduced rear vertical bob from 167.72 to 59.91 mm and pitch range from 9.22° to 7.10° versus the frozen-arm trial. The scene and unloaded policy checks also passed. The mission trace is `logs/coop_mission.csv`.
