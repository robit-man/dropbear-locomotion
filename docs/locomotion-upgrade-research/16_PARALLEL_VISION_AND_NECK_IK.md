# Parallel Vision and Neck Setpoint IK

- Status: implemented; body-robustness activation remains Gate-S gated
- Plant: `dropbear-control-v1`
- Date: 2026-07-29

## Authority split

```text
D455 depth + camera pose ──> occupancy/elevation learner ──> gaze setpoint
                                                               |
                                                               v
                                          constrained six-screw neck IK
                                                               |
                                                   physical head inertia
                                                               |
                                                               v
blind body observations ─────────────────────────> body locomotion actor
```

There is no tensor connection from the visual learner to the body actor and
no action connection from the body actor to the six neck screws. The only
interaction during separated convergence is the real simulated plant: small
head motions change whole-body inertia, while the body controller continues
to stabilize from its existing inertial/proprioceptive observations.

## Neck command contract

The head controller consumes one head-frame rotation vector
`[pitch, yaw, roll]` in radians. A constrained local IK solver:

1. maps that setpoint through the calibrated full-rank control-v1
   Stewart-platform Jacobian;
2. removes common-mode stroke, preserving the independent 35 mm neck-height
   command;
3. scales all six differentials together when any actuator reaches the
   configured differential limit;
4. rate-limits the six position targets and lets the articulation drives
   track them;
5. estimates achieved rotation with a damped pseudoinverse.

This is intentionally a **local** IK model. It is valid for the bounded
small-angle gaze envelope and does not claim global nonlinear
Stewart-platform calibration. A future physical calibration may replace the
local Jacobian without changing the pose-setpoint interface.

Published diagnostic state:

- requested rotation setpoint;
- measured-stroke rotation estimate;
- measured and rate-limited target pose error;
- local IK residual;
- differential-limit scale;
- six actuator tracking health.

## Independent visual process

`scripts/train_shadow_occupancy.py` remains a standalone process. It reads the
vertically mounted D455 depth and privileged terrain labels, trains only the
occupancy/elevation model, and uses occupancy uncertainty to choose smooth
gaze setpoints. Its checkpoint and live-state metadata explicitly record:

- body action coupling: none;
- body observation coupling: none;
- neck controller: six-screw setpoint IK sidecar;
- gaze controller: novelty occupancy scan.

The launcher resumes the newest compatible occupancy checkpoint in its output
directory by default. Set `DROPBEAR_SHADOW_RESUME=none` only for a deliberate
from-scratch ablation.

The body action vector remains 14 values. Enabling the D455 ray sensor or
moving the head does not change that interface.

## Body robustness experiment

Do not mix this experiment into assisted standing. First promote a checkpoint
through teacher-free 20-second Gate S with fixed head. Then fork three
otherwise identical deterministic evaluations:

| Evaluation | Head behavior | Purpose |
|---|---|---|
| Baseline | fixed 35 mm common height | preserve the accepted control |
| IK hold | attitude stabilization, zero gaze | isolate the IK servo |
| Bounded scan | ±0.035 rad yaw, -0.040/+0.015 rad pitch, 0.040 rad/s | measure inertial robustness |

Promotion requires no regression in survival, support-polygon margin, COM
centering, torso verticality, knee-load symmetry, or neck tracking. Increase
amplitude only after the bounded scan matches the fixed-head baseline.

Visual fusion into locomotion is a later, separately compatible branch. It
must not be inferred from success of the shadow occupancy learner or neck IK.
