# 06 — Evaluation and Promotion Gates

## Purpose

Define objective evidence for knee bending, leg cycling, alternating support, trajectory tracking, and non-falling behavior.

## Evaluation protocol

### Fast checkpoint screen

- At least 256 deterministic trials
- At least three seeds or reset batches
- 20 seconds per trial
- Balanced gait-phase initialization
- Original and mirrored command pairs

### Promotion evaluation

- 1,000 randomized trials per task distribution when practical
- 20 seconds per trial
- At least three policy seeds for architecture selection
- Deterministic mean action and bounded stochastic robustness evaluation
- Viewer recordings from representative passed and failed lanes

## Required metrics

### Survival

- Trial success rate
- Timeout fraction
- Bad-orientation fraction
- Mean and lower-quantile episode length
- Time to first fall

### Bilateral knee cycle

For each leg and episode:

- Position range
- Peak flexion
- Stance mean
- Swing mean
- Cycle frequency
- Cross-correlation after half-cycle shift

Derived:

```text
knee_amplitude_ratio =
    min(amplitude_left, amplitude_right)
    / max(amplitude_left, amplitude_right)
```

### Contact and support

- Runtime sole-polygon vertices in the robot heading frame
- Whole-body COM error from polygon center
- Signed COM distance to the nearest polygon edge
- Lower-torso error from polygon center
- Contact pressure-center error from polygon center
- Left/right duty factor
- Left/right air time
- Single-support fraction
- Double-support fraction
- Contact phase difference
- Contact-force impulse per leg
- Consecutive same-leg touchdown count

### Foot motion

- Step length per leg
- Swing clearance per leg
- Foot lateral separation
- Slip distance while loaded
- Impact velocity and force
- Self-overlap/contact count
- Terrain support ratio

### Whole body

- Mean and RMS torso roll/pitch
- Persistent lateral lean
- Center-of-mass tracking error
- Centroidal angular momentum
- Arm/leg momentum cancellation
- Velocity and yaw tracking RMSE

### Policy symmetry

- Actor mirror discrepancy
- Critic mirror discrepancy
- Return difference for mirrored commands
- Success-rate difference for mirrored commands
- Trajectory reflection error

## Provisional promotion thresholds

These are project engineering thresholds and should be tuned only through recorded experiments.

### Gate 0 — Physics correctness

- Mirror involution error: within floating-point/test tolerance
- Canonical knee mapping: bijective over usable range
- Mirrored PD response error: ≤10% in angle and settling time
- Unexpected terrain or self-penetration: zero

Failure blocks all large training.

### Gate A — Non-falling flat gait

- 20-second deterministic success: ≥95%
- Rolling timeout fraction during training: ≥80%
- Bad-orientation termination fraction: ≤5% in promotion evaluation
- No catastrophic performance loss between adjacent saved checkpoints

### Gate S — Normal policy-only standing

This gate precedes Gate A and is evaluated with zero command, no physical
teacher, no gait oscillator, no pushes, and no domain randomization.

- Two adjacent same-lineage checkpoints pass separate deterministic
  20-second evaluations.
- Deterministic survival with bilateral contact: 100% of the strict promotion
  batch.
- Every-frame and settled-mean absolute visual torso pitch and roll:
  ≤`0.1°` (`0.001745 rad`) per axis.
- Maximum absolute whole-body COM polygon-centroid error: ≤`0.005 m` per
  horizontal axis.
- Maximum absolute lower-torso polygon-centroid error: ≤`0.005 m` per
  horizontal axis.
- Minimum signed COM edge margin: positive and no less than the evaluator's
  recorded strict margin.
- Maximum pressure-center error: ≤`0.025 m`.
- Root planar displacement: ≤`0.025 m`.
- Per-leg contact duty: ≥`0.95`.
- Standing economy and equal 35 mm neck-sidecar gates pass.
- Foot-foot overlap and non-finite state: zero

A teacher-supported rollout is controller evidence only. It cannot promote a
checkpoint. A vertical torso with forward-leaned legs, or a centered COM with
a backward torso, is an automatic rejection even if the robot does not fall.

These strict values supersede the earlier broad `3°`/`3.5 cm` standing
envelope. The complete standing-to-next-stage handoff is
[18](18_POST_STANDING_WEIGHT_SHIFT_CROUCH_DEPLOYMENT.md).

### Gate B — Bilateral cycle

- Both knee cycle amplitudes: ≥0.25 rad
- Knee amplitude ratio: ≥0.80
- Left/right step-length ratio: `0.80–1.25`
- Left/right duty-factor difference: ≤0.10
- Mean contact phase difference: `0.50 ± 0.10` cycle
- Consecutive same-leg touchdown pattern: rare and nonpersistent
- Both left-led and right-led resets succeed

### Gate C — Posture and trajectory

- Mean torso roll bias: ≤1°
- Torso roll RMS: ≤3°
- Forward velocity RMSE at `0.20 m/s`: ≤0.08 m/s
- Persistent lateral drift on forward command: ≤0.05 m/s
- No arm-behind-body counterweight strategy persisting over the gait horizon

### Gate D — Foot safety

- Foot-foot penetration/overlap: zero
- Terrain penetration: zero
- Loaded-foot slip: below calibrated sole-length threshold
- Both feet achieve required swing clearance
- Impact forces remain below the model-specific safety limit

### Gate E — Symmetric commands

- Mirrored-command success difference: ≤5 percentage points
- Mirrored-command return difference: ≤10%
- Actor mirror discrepancy: zero by construction or below calibrated tolerance
- No fixed lead-leg dominance across balanced trials

## Checkpoint promotion rule

A checkpoint is promoted only if:

1. It passes all gates required for its curriculum stage.
2. A second checkpoint separated by at least one million new simulation steps also passes.
3. Metrics are stable across reset batches and random seeds.
4. Physical trajectory plots agree with scalar metrics.
5. No NaN, non-finite action standard deviation, loss explosion, or physics anomaly occurred in the interval.
6. Evaluation uses the exact policy, asset, observation, action adapter, and physics configuration intended for deployment.

## Rejection patterns

Automatically reject:

- One knee has reward activity but no physical cycle.
- One leg always initiates or carries load.
- The robot completes steps only by bringing the trailing foot toe-to-toe.
- Mean episode length rises while the robot stands still or avoids the command.
- Viewer state does not come from the evaluated physics scene.
- Feet phase through one another or terrain.
- A late loss spike is caused by a plotting anchor or missing sample; fix the plot before interpreting it.
- A single attractive viewer lane contradicts population metrics.

## Required plots

Each promotion report should contain:

1. Left/right knee angle over at least ten cycles
2. Left/right contact raster
3. Left/right foot height and step position
4. Torso roll and pitch
5. Commanded versus actual velocity
6. Center-of-mass path
7. Per-leg contact impulse
8. Symmetry metrics across all evaluation episodes
9. Episode survival curve
10. Training returns and value/surrogate/symmetry losses without artificial end anchors
