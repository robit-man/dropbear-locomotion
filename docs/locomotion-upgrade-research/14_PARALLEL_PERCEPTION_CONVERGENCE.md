# Parallel Perception Convergence Directive

- Status: active engineering directive
- Research cutoff: 2026-07-29
- Scope: vertically mounted D455, head/neck control, visual world modelling,
  and eventual fail-closed coupling to Dropbear locomotion

## Decision

Dropbear MUST learn balance and flat-ground locomotion without vision. The
head/neck/vision system MUST run concurrently as an asynchronous observer, but
its output MUST remain disconnected from the body action path until both the
blind controller and the visual world model pass independent promotion gates.

Raw depth, a dense voxel grid, and neck actions MUST NOT be appended directly to
the balance-critical actor. The first permitted coupling is a zero-initialized,
bounded, confidence-gated residual at a high-level foothold, step-clearance, or
body-height interface. Invalid, stale, or missing perception MUST make that
residual exactly zero.

## Ownership and data flow

```text
body IMU + joints + contacts                    D455 + neck encoders
             |                                          |
             v                                          v
 blind body state estimator                    head-pose/time alignment
             |                                          |
             v                                          v
 standing/locomotion actor                     elevation + sparse 3-D map
             |                                          |
             v                                          v
       22 body motors                         shadow metrics and viewer
                                                        |
                         only after both gates pass -----+
                                                        v
                              bounded terrain/foothold residual
```

### Body controller

The body controller:

- owns the control-v1 body motors and never owns the six neck screws;
- consumes body IMU, joint position/velocity, foot contact/load, torso state,
  command, and proprioceptive history;
- MUST stand, walk, and survive total vision loss;
- publishes a timestamped body-state packet containing pose, angular velocity,
  command, foot pose/contact/load, predicted foothold regions, and estimator
  covariance.

### Head and perception sidecar

The sidecar:

- exclusively owns the six neck screws, gaze stabilization, D455 capture,
  mapping, and perception health;
- composes the camera pose at the frame's exposure time from body, head, and
  calibrated camera transforms;
- MAY use the D455 IMU to dewarp or validate head motion, but MUST NOT replace
  the body IMU;
- publishes a narrow packet containing timestamp, map-frame transform,
  terrain crop/latent, validity, uncertainty, age, observed/free/occupied/
  unknown state, pose covariance, and failure flags;
- never publishes body motor actions.

The bridge SHOULD use a latest-sample or ring-buffer interface. Body inference
MUST never block on vision. Health states SHOULD distinguish `VALID`,
`DEGRADED`, `STALE`, and `INVALID`. A stale frame MUST NOT be replayed as if it
were current. Invalid depth is unknown, not free space, and MUST NOT carve a
max-range free ray.

## D455 geometry and timing

The D455 is an active-stereo depth camera, not a lidar. Intel specifies an HD
depth field of view of 87±3 degrees horizontally and 58±1 degrees vertically,
with an operating range starting near 0.4 m and extending beyond 6 m. A physical
90-degree rotation therefore gives Dropbear approximately 58 degrees robot-
lateral by 87 degrees robot-vertical coverage. Runtime stream intrinsics and
the calibrated USD/CAD extrinsic remain authoritative; the FOV swap MUST NOT be
hard-coded as a substitute for projection geometry.

Head motion makes timestamp correctness mandatory. Depth sampled at time `t`
MUST be integrated using the interpolated body and neck pose at `t`. Excessive
pose covariance, clock discontinuity, or head angular speed SHOULD lower the
integration weight or pause integration. The mapping ray origin is the
calibrated depth optical frame, even if the viewer uses a face-centred visual
proxy.

One forward vertical camera does not provide reliable rear or full lateral
coverage. Active head scanning and map memory can extend coverage, but the blind
controller remains necessary for sideways and backward motion.

## Map representation

Use a hybrid rolling map rather than a single dense voxel tensor.

### Near-foot elevation layer

The primary foothold representation SHOULD be a robot-centric,
gravity-aligned 2.5-D elevation map. Each cell SHOULD retain:

- height relative to a local support plane;
- height variance or confidence;
- surface normal/slope and traversability;
- valid/unknown state;
- observation age;
- an upper-height bound for occluded cells when available.

A provisional starting extent is a 2–3 m square at roughly 3 cm mapping
resolution. The actor receives a pooled 5–10 cm crop or latent, not the complete
high-resolution map. This representation is efficient for ground, boxes,
stairs, and footholds, but it cannot represent multiple vertical surfaces in
one XY cell.

### Sparse 3-D layer

A parallel, local, block-hashed occupancy or TSDF volume SHOULD retain:

- occupied probability or log-odds;
- observed-free and unknown state;
- timestamp/age and confidence;
- static, dynamic, and self labels.

Use it for box faces, overhangs, edge/negative-obstacle reasoning, and swept
foot/shank/knee clearance. Robot geometry MUST be filtered or explicitly
labelled. Dynamic occupancy decays toward unknown, never directly toward free.
Contradictory old geometry is cleared through visibility-aware ray integration.

TSDF is useful for fusing noisy stereo depth and viewer surfaces. A local ESDF
is useful for metric clearance queries and gradients at candidate feet and
swing arcs. ESDF does not encode confidence, unknownness, or freshness, so
those layers remain separate. The full ESDF volume SHOULD NOT be exposed to PPO
without measured evidence that it is needed.

## Training progression

### P0 — Geometry and time truth

1. Resolve the optical frame from USD/CAD.
2. Verify project/deproject and the 90-degree mount transform.
3. Move the head quickly while observing a fixed box; the box MUST remain fixed
   in the rolling map.
4. Verify self-geometry filtering against moving robot links.

### P1 — Independent convergence

1. Continue blind proprioceptive standing and gait repair with all vision
   observation flags off.
2. In parallel, run D455-to-map as a shadow observer.
3. Train a perception encoder against privileged simulator height,
   occupancy/free-space, and uncertainty targets.
4. Compare the shadow map against ground truth from the exact live physics
   scene. It cannot affect actions in this phase.

### P2 — Privileged teacher and noisy student

After the blind actor passes its deterministic gates, train an oracle terrain
teacher with privileged map inputs. Distil high-level terrain features,
footholds, or swing-clearance suggestions into a recurrent depth student using
on-policy trajectories. Randomize latency, frame drops, frozen frames, invalid
pixels, range noise, extrinsic error, body/head motion, self-occlusion, pose
drift, map offsets, and full-episode blackout.

### P3 — Safe fusion adapter

Freeze the accepted blind actor, its observation normalizer, and its
exploration distribution. Append a separately normalized perception latent and
health state with zero first-layer weights. Train only a bounded residual for
foothold placement, swing clearance, step length, or body-height planning.
Multiply the residual by learned confidence and a hard validity gate. Start at
zero authority and increase authority only after deterministic improvement.

### P4 — Joint robustness

Only after both independent gates pass, perform a brief joint fine-tune with
modality dropout and blind-only episodes. Complete blackout MUST reproduce the
accepted blind behavior. Stale or misleading vision MUST NOT make the robot less
safe than the blind checkpoint.

## Promotion gates

### Blind body gate

The body gate is the existing standing, bilateral gait, support-polygon,
survival, posture, and action-smoothness suite. Vision MUST remain disabled
during this gate.

### Perception-only gate

Report:

- reprojection and fixed-world stability under head motion;
- surface height RMSE and 95th percentile error in future foothold regions;
- occupied, free, and unknown precision/recall separately;
- false-free rate inside future sole and swing swept volumes;
- uncertainty calibration, valid coverage, temporal flicker, and map age;
- latency and stale/dropout/frozen-frame behavior.

Test flat ground, isolated boxes, stairs, uneven terrain, gaps, vertical faces,
self-occlusion, every approach direction, varying neck pose, and sensor
failures.

### Fusion gate

Vision disabled on flat ground MUST match the blind deterministic baseline.
Blackout, stale frames, incorrect extrinsics, and map offsets MUST drive visual
authority to zero. Promotion requires improved obstacle and edge success with
no regression in survival, bilateral gait, torso/COM support, or action
smoothness.

## Isaac Lab and GPU implementation

The installed stack is Isaac Lab 4.5.22, Isaac Sim 6.0.0.0, and Warp 1.12.0.
It includes `MultiMeshRayCasterCamera` and dynamic-mesh ray casting. The training
path SHOULD use this Warp camera against static terrain, dynamic obstacles, and
tracked robot links so that moving self-occlusion is represented. RTX rendering
is reserved for one visualized environment.

Relevant installed sources:

- `IsaacLab/source/isaaclab/isaaclab/sensors/ray_caster/multi_mesh_ray_caster_camera.py`
- `IsaacLab/source/isaaclab/isaaclab/sensors/ray_caster/multi_mesh_ray_caster.py`
- `IsaacLab/source/isaaclab/isaaclab/utils/warp/ops.py`

Run high-count body PPO independently. Run real low-resolution depth and mapping
on a smaller sensor subset, using privileged geometry as training targets for
the remaining environments. Provisional rates are:

- physics and motor impedance: 200 Hz;
- body actor: 50–100 Hz;
- D455 capture: 15–30 Hz;
- mapping: 10–20 Hz;
- perception student: 10–30 Hz with the latest map age/confidence exposed.

The A100 is suitable for CUDA/Warp mapping and learning but has no RT cores,
display outputs, or NVENC. It therefore MUST NOT be assumed to accelerate RTX
viewer rendering. The GT 1030 remains the display device; one A100 may supply
compute to the viewer's non-RTX simulation path.

## Evidence base

High-confidence, peer-reviewed precedents:

- [Miki et al., *Learning robust perceptive locomotion for quadrupedal robots in
  the wild*](https://arxiv.org/abs/2201.08117) demonstrates asynchronous
  exteroception, a recurrent belief/attention mechanism, privileged-to-noisy
  distillation, and fallback toward proprioception under corrupted maps.
- [Miki et al., *Elevation Mapping for Locomotion and Navigation using
  GPU*](https://arxiv.org/abs/2204.12876) supports GPU robot-centric elevation
  mapping with uncertainty, visibility cleanup, and drift compensation.
- [Blind Bipedal Stair Traversal via Sim-to-Real Reinforcement
  Learning](https://roboticsproceedings.org/rss17/p061.html) demonstrates that a
  biped can traverse stairs with proprioception alone, supporting a blind-first
  baseline.
- [Voxblox](https://arxiv.org/abs/1611.03631) establishes the complementary
  roles of sparse TSDF fusion and ESDF clearance.
- [nvblox](https://arxiv.org/abs/2311.00626) provides a GPU implementation of
  TSDF/ESDF mapping and motivates the layered deployment map.
- [RMA](https://roboticsproceedings.org/rss17/p011.pdf) supports a robust base
  policy plus an adaptation module inferred from recent proprioceptive history.
- [Intel RealSense D400-series
  datasheet](https://www.intelrealsense.com/wp-content/uploads/2024/10/Intel-RealSense-D400-Series-Datasheet-October-2024.pdf)
  is authoritative for D455 range, FOV, and IMU capabilities.
- [Librealsense projection
  documentation](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)
  is authoritative for runtime intrinsics, stream coordinates, deprojection,
  and extrinsics.

Promising but lower-confidence implementation leads:

- [Learning Perceptive Humanoid Locomotion over Challenging
  Terrain](https://arxiv.org/abs/2503.00692) uses an oracle/student world-model
  design for humanoid terrain perception.
- [RPL](https://arxiv.org/abs/2602.03002) reports privileged height-map experts,
  low-resolution depth distillation, realistic latency/noise/dropout, and Warp
  rendering of dynamic self-occlusion. It is a 2026 preprint and MUST be treated
  as an implementation lead, not settled evidence.

## Immediate project state

- Stage 71an remains the immutable visually accepted normal-stance baseline.
- Stage 71ar is the vision-disconnected, teacher-free stance-refinement branch.
- The D455 projection and shadow occupancy visualizer are diagnostic geometry;
  they do not enter 71ar's actor observations or body actions.
- Perception-to-action coupling remains prohibited until the blind and
  perception-only gates above both pass.
