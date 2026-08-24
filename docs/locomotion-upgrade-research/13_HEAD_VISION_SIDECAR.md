# Head, Neck, and Vision Sidecar

- Status: implemented behind explicit training flags
- Plant: `dropbear-control-v1`
- Date: 2026-07-29

## Decision

Dropbear MUST use two cleanly separated control systems:

1. The **head/vision subsystem** owns all six neck lead screws, head attitude,
   gaze stabilization, D455 sensing, and sensor/controller health.
2. The **body locomotion subsystem** owns arms, pelvis, hips, knees, and
   ankles. It MUST NOT emit individual neck commands.

The two systems communicate through a narrow, timestamped observation
contract. This is modeled after the useful functional separation in humans:
vestibulo-collic/gaze reflexes stabilize the head locally, while visual,
vestibular, and orientation state informs whole-body balance and foot
placement.

This analogy is an engineering guide, not a claim that the controller
reproduces human neurobiology.

## Resolved mechanical and optical frame

The source USD contains D455 CAD but no authored `Camera` prim. Inspection of
`dropbear_control_v1.usda` resolves:

- Head rigid body: `head_u_joint_center__8__1`
- Optical-center proxy in the head frame:
  `(-0.059843, 0.146359, 0.072376)` m
- Head local `+Z`: robot forward
- Head local `+Y`: up at the neutral pose
- Head local `+X`: lateral

The D455 is vertically mounted. The camera-frame rotation maps optical forward
to head `+Z`, native image horizontal to head `+Y`, and native image vertical
to head `-X`.

Intel specifies the D455 HD depth field of view as 87° horizontal by 58°
vertical. After the physical 90° mount, the effective robot-frame span is
approximately 58° lateral by 87° vertical. The D455 is a stereo-depth camera,
not a scanning LiDAR; the visualization therefore shows a pinhole depth
frustum and ray returns.

Primary specification:
[Intel RealSense D400 Series Product Family Datasheet](https://www.intelrealsense.com/wp-content/uploads/2020/06/Intel-RealSense-D400-Series-Datasheet-June-2020.pdf).

## Ownership boundary

```text
body command + root yaw ───────┐
                               v
                     HEAD / VISION SIDECAR
                     - six measured strokes
                     - head quaternion/rate
                     - gaze stabilization
                     - D455 depth rays
                               |
                               | timestamped observation packet only
                               v
                     BODY LOCOMOTION POLICY
                     - arms / pelvis / legs
                     - balance / support transfer
                     - foot placement
```

The sidecar never changes a body joint target. The body policy never sees or
commands six raw neck targets. During separated convergence, the body actor
also receives **no visual or head packet at all**; head motion reaches it only
as ordinary whole-body physics through mass, inertia, contacts, IMU-like
proprioception, and root state.

## Published observation packet

The contract is 61 values:

| Block | Size | Contents |
|---|---:|---|
| Head attitude | 9 | head-frame gravity (3), angular rate (3), camera/head forward direction in root-yaw frame (3) |
| D455 depth | 48 | vertically mounted 8×6 inverse-depth/proximity image |
| Controller health | 4 | tracking RMS, measured stroke spread, saturation fraction, stale-frame flag |

Depth is clipped to 0.40–6.0 m and encoded as proximity: zero at maximum/no
return and one at minimum range. A missing or invalid return fails closed to
maximum range. Missing sidecar telemetry sets the stale flag.

The interfaces are deliberately independent:

```bash
export DROPBEAR_HEAD_ORIENTATION_POLICY_OBSERVATION=1
export DROPBEAR_D455_POLICY_OBSERVATION=1
```

The first exposes attitude/health without depth. The second exposes depth and
requires `DROPBEAR_D455_DEPTH_SENSOR=1` implicitly. Each changes actor and
critic input dimensions and therefore requires a deliberate checkpoint
adapter or a new compatible training branch. The combined legacy convenience
flag `DROPBEAR_HEAD_VISION_POLICY_OBSERVATION=1` enables both and MUST NOT be
used during the separated-convergence stages. Merely enabling the viewer depth
sensor does not change the policy shape.

## Neck controller

The controller accepts one bounded head-frame rotation-vector setpoint, never
six independently selected stroke commands. A constrained local
Stewart-platform inverse-kinematics layer converts that pose into all six
lead-screw targets. The six accepted common-mode targets remain centered on
35 mm physical extension (`-0.035 m` in the control-v1 prismatic coordinates).
Equal commands alone do not guarantee equal measured behavior under gravity
and the closed Stewart linkage, so the sidecar adds:

- head-forward/root-yaw error feedback;
- world-up/head-up feedback;
- head angular-rate damping;
- a full-rank 6×3 local Stewart rotational Jacobian resolved from the USD
  joint frames;
- common-mode projection so rotation cannot change the requested neck height;
- direction-preserving global scaling at the differential-stroke boundary,
  rather than per-screw clipping that distorts pitch/yaw;
- a damped pseudoinverse for measured-pose and residual telemetry;
- residual actuator equalization around the requested differential pose;
- a 4 mm default differential limit;
- target rate limiting and joint-limit clamping;
- non-finite failover to the neutral six-screw pose.

Enable the attitude loop with:

```bash
export DROPBEAR_CONTROL_HEAD_ATTITUDE_STABILIZATION=1
```

The common 35 mm hold remains available independently. Gaze setpoints work
whether vestibular attitude stabilization is enabled or disabled;
stabilization is an additive pose correction, not a gate on IK.

For a later, explicitly gated body-robustness branch, a low-amplitude
age/novelty scan may drive the pose setpoint:

```bash
export DROPBEAR_CONTROL_HEAD_GAZE_EXPLORATION=1
export DROPBEAR_CONTROL_HEAD_GAZE_YAW_LIMIT_RAD=0.035
export DROPBEAR_CONTROL_HEAD_GAZE_PITCH_DOWN_RAD=0.040
export DROPBEAR_CONTROL_HEAD_GAZE_PITCH_UP_RAD=0.015
export DROPBEAR_CONTROL_HEAD_GAZE_DWELL_S=1.0
export DROPBEAR_CONTROL_HEAD_GAZE_MAXIMUM_RATE_RAD_S=0.040
```

This scan remains off by default and MUST NOT be enabled in body training
until the same checkpoint passes teacher-free 20-second Gate S with the head
fixed. Its purpose is controlled inertial robustness, not visual policy input.

## Viewer

`scripts/play_dropbear_live.py` enables the compact D455 ray sensor by default
and renders its perimeter rays and hit points as simulator geometry under:

- `/World/DropbearHeadVision/D455Rays`
- `/World/DropbearHeadVision/D455Hits`

The geometry is computed from the sensor's actual head-attached pose and
rotates naturally with camera orbit. It is not painted onto video frames.
Disable it only for a performance diagnostic:

```bash
export DROPBEAR_VIEWER_D455_PROJECTION=0
```

## Training directive

1. Promote a head controller only if the immutable body checkpoint does not
   regress survival, COM/support metrics, or torso posture.
2. Evaluate neck tracking after reset settling; reset/impact frames MUST NOT be
   used as evidence of steady-state six-actuator imbalance.
3. Keep the D455 ray sensor enabled without policy exposure for viewer and
   sensor validation.
4. Add the 61-value packet only on a named compatible branch.
5. Begin with flat standing and gentle weight transfer. Terrain/box training
   may use depth only after the body policy passes Gate S.
6. Randomize depth dropout, range noise, and small calibrated extrinsic error
   later. Do not randomize the vertical mount by 90° or mask a frame error as
   domain randomization.

## Implementation map

- `dropbear_walk/head_vision_contract.py`: frame, FOV, packet, and Stewart
  Jacobian contract
- `dropbear_walk/head_vision_sidecar.py`: independent six-actuator controller
- `dropbear_walk/mdp/observations.py`: published body-policy observations
- `dropbear_walk/velocity_env_cfg.py`: D455 ray sensor and opt-in observations
- `scripts/play_dropbear_live.py`: simulator ray/hit geometry
- `tests/test_head_vision_contract.py`: frame/FOV/Jacobian/layout invariants
