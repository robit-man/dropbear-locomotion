# 05 — Training Curriculum

## Principle

Progress by measured competence, not by epoch count. Every stage has an entry condition, a restricted task distribution, and an exit gate.

## Stage 0 — Physics and mirror certification

- Learning: disabled
- Terrain: flat
- Commands: zero and isolated target steps

Required tests:

- Canonical coordinate bijection
- Mirror involution
- Equal canonical PD step response
- Paired passive rollout symmetry
- Equal contact and limit behavior

Exit: all Workstream B tests pass.

## Stage 0.5 — Normal standing and support-polygon control

This stage is mandatory before fixed-speed gait. A vertical upper torso alone
does not pass: the legs may lean forward while the arms/torso compensate and
leave the whole-body COM near the toe edge.

- Terrain: flat only
- Command: exactly zero
- Perturbations and randomization: none
- Gait oscillator, swing rewards, and walking references: disabled
- Reset: complete physically loaded control-v1 state

Required task-space state:

- Absolute visual upper-torso pitch/roll from physical centerline geometry
- Vertical whole-body COM projection relative to the measured sole polygon
- Signed distance from COM projection to the nearest polygon edge
- Lower-torso center relative to the sole-polygon center
- Contact pressure center and left/right plus heel/toe load bias
- Head/neck recoil and passive lead-screw velocity

The control-v1 polygon is formed from the actual heel-to-toe collision
footprints transformed by each foot body at runtime. Rigid-body origins and a
single distal body per leg are not a valid substitute.

Use two independent sagittal control channels during supervised bring-up:

1. Capture-point/COM error through the mirrored PG and ankle chain.
2. Absolute visual-torso error through the paired hip joints.

A single combined correction is forbidden for this stage because it can center
COM by holding the torso backward, or straighten the torso while leaving COM
near the toes. Distill both channels into the policy, remove the physical
teacher, and run the policy-only standing gate.

Pure teacher-forcing is only the first distillation step. If its supervised
loss converges but teacher-free survival fails, switch to dataset aggregation:
apply the student, add a residual teacher correction proportional to
`full_teacher - learned_student`, and label the visited state with the full
teacher action. Anneal residual-teacher strength only after adjacent
policy-only gates improve. Repeating more teacher-forced epochs on the same
state distribution is not a valid response to closed-loop covariate shift.

The Stewart lead screws remain outside the locomotion action vector unless the
physical hardware command contract is explicitly expanded. During standing
bring-up they SHOULD receive measured viscous resistance with zero stiffness.
Do not silently lock the head to a neutral pose: that would change the plant
and hide a balance load the deployed policy must actually handle.

Exit:

- two adjacent teacher-free checkpoints complete the 20-second deterministic
  bilateral-contact gate;
- every-frame and settled visual pitch/roll no more than `0.1 deg`;
- COM-centroid error no more than `0.005 m` in either heading axis;
- lower-torso centroid error no more than `0.005 m` in either heading axis;
- positive signed COM edge margin;
- pressure-center error no more than `0.025 m`;
- root planar displacement no more than `0.025 m`;
- standing economy and 35 mm neck-sidecar gates pass; and
- zero fall, non-finite state, or foot-safety failure.

## Post-standing bridge — weight transfer and shallow crouch

Before fixed-speed gait, execute the fail-closed sequence in
[18](18_POST_STANDING_WEIGHT_SHIFT_CROUCH_DEPLOYMENT.md):

1. planted reciprocal load transfer at zero locomotion command;
2. unloaded-knee compliance while both feet remain planted;
3. centered shallow crouch-and-return;
4. crouch combined with reciprocal load transfer.

Each child retains standing anchors and must pass all parent gates. This bridge
supersedes any older launcher that activated transfer by supplying a fake
forward command. Radial recovery is introduced only after the flat symmetric
walking gate, as part of Stage 5.

## Stage 1 — Fixed-speed bilateral gait acquisition

- Entry condition: Stage 0.5 plus the post-standing bridge gates passed
- Terrain: flat only
- Command: begin at fixed `vx=0.10 m/s`, then certify `0.20 m/s`;
  `vy=0`, yaw rate `0`
- Perturbations: none
- Resets: balanced left-led/right-led phase initialization
- Policy: symmetry-aware student with fresh optimizer
- Reference: the staged low-speed cycle extracted from
  `robit-man/dropbear_control@3143ff2`
- Residual scale: small

### Stage 1a — Upright reciprocal load transfer

Reference motion:

- Bilateral hip roll only
- Zero sagittal hip swing
- Zero periodic knee lift
- Neutral hip yaw

Active objectives:

- Survival and upright balance
- Dense upper-torso height calibrated from the promoted physically loaded
  reset
- Whole-body COM and lower torso over the physical sole polygon
- Continuous reciprocal left/right support-load tracking
- Loaded-knee extension
- Exact mirrored phase and reset cohorts
- Foot separation and no self-interaction

Inactive:

- Periodic knee lift and sagittal swing
- Supported release and touchdown bonuses
- Obstacles
- Uneven terrain
- Pushes
- Turning
- Strafe/backward commands
- Crouch and pose-transfer objectives

Exit:

- Deterministic survival exceeds the passing standing parent, not merely the
  failed branch's training mean.
- Both legs alternately exceed the configured support-load threshold.
- No non-finite state, severe foot overlap, persistent roll bias, or
  orientation-collapse trend across adjacent checkpoints.

### Stage 1b — Small load-conditioned release

Keep the Stage 1a task distribution and add only:

- Early support gate at the end of weight transfer, before swing begins
- Small mirrored knee target on the unloaded leg
- Loaded-knee target cap derived from measured bilateral foot force
- Supported foot-release and touchdown completion events

The target must remain near extension while a leg carries load and may flex
only after the opposite side proves support. The same mechanism and limits
apply to both anatomical sides.

Exit:

- More than one measured lift/touchdown cycle per foot
- Nonzero same-leg stride intervals
- Nonzero phase-correct single support
- Comparable left/right flight time, knee amplitude, and support time
- No survival regression from Stage 1a

### Stage 1c — Complete staged gait

Only after Stage 1b passes, restore the full source-derived sequence:

- Heel strike and loading
- Midstance and toe-off
- Push-off
- Early swing and approximately 52-degree peak knee flexion
- Swing advance, knee extension, pre-contact, and heel contact

Hip pitch and knee targets follow the source knots; hip roll remains the
support-transfer scaffold and hip yaw stays neutral. Add swing clearance,
step-through progression, and reference motion trend here—not earlier.

Exit: Flat Gate A and Bilateral Gate B in
[06](06_EVALUATION_AND_PROMOTION_GATES.md). The flat gate must pass at both
`0.10 m/s` and `0.20 m/s` before Stage 2.

## Stage 2 — Flat speed interpolation

- Terrain: flat only
- Command: forward `vx ∈ [0.10, 0.50] m/s`
- Reference: interpolate gait period and pose by velocity

Sampling:

- Maintain a substantial fraction at the already mastered speed.
- Expand the boundary only after success at the current boundary.
- Balance low, middle, and high speed bins.

New objectives:

- Velocity-dependent cadence
- Velocity-dependent step length
- Smooth reference interpolation

Exit:

- Pass all flat gates at each speed bin.
- No knee-amplitude collapse at the fastest bin.
- No return to step-to shuffling.

## Stage 3 — Stand and transitions

- Terrain: flat
- Modes: walk, walk-to-stand, stand, stand-to-walk
- Reward routing: mandatory

Use hysteresis:

- Enter transition below a low command threshold.
- Require stable double support before entering stand.
- Resume walking through a transition phase rather than switching abruptly.

Exit:

- Stable stand
- Smooth stop/start from both lead-leg phases
- No fall spike at mode boundaries

## Stage 4 — Omnidirectional flat locomotion

Expand in this order:

1. Forward/backward
2. Yaw turning
3. Low-speed lateral motion
4. Combined planar and yaw commands

Target command envelope:

- `vx ∈ [-1.0, 1.0] m/s`
- `vy ∈ [-0.4, 0.4] m/s`
- yaw rate `∈ [-1.2, 1.2] rad/s`

These ranges are informed by REF-008 and remain subject to Dropbear’s mechanical limits.

Sampling MUST be chirality-balanced:

- Pair every command with its mirrored command.
- Balance positive and negative yaw.
- Balance positive and negative lateral velocity.
- Evaluate left- and right-foot-led starts.

Exit:

- Mirrored commands have comparable success, tracking, and gait quality.
- Turning does not reintroduce a permanent lead leg.
- Lateral motion has no foot overlap.

## Stage 5 — Mild dynamics robustness

- Terrain: flat
- Randomization: narrow only

Introduce:

- Small friction variation
- Small mass and center-of-mass variation
- One-control-step action delay
- Small, infrequent lateral velocity pushes

Do not expand all ranges simultaneously. Use one-variable ablations first.

Exit:

- Flat symmetric gait metrics remain within 10% of the unrandomized baseline.
- Push recovery is symmetric by direction.
- No persistent torso bias after a push.

## Stage 6 — Uneven and discrete terrain

Sequence:

1. Height noise of approximately 1–3 cm
2. Low discrete features around 5 cm
3. Boxes progressively up to the validated kinematic limit
4. Down-steps and gaps only after up-step contact is reliable

Add:

- Terrain-relative swing clearance
- Predictive/imagined foothold support
- Terrain-adaptive reference or footstep target

Exit:

- Required foothold support ratio
- No terrain penetration
- Both legs lead successful obstacle traversals
- Flat gait remains retained in mixed evaluation

## Stage 7 — Stairs end to end

Begin only after discrete obstacle success.

Progress:

1. Low uniform risers
2. Mixed riser height
3. Ascent and descent
4. Turning onto stairs
5. Partial and irregular stairs

Maintain flat and obstacle replay lanes to prevent forgetting.

## Optimization defaults for a fresh student

Starting values to test, not immutable requirements:

- PPO clip: `0.2`
- Discount: `0.99`
- GAE lambda: `0.95`
- Desired KL: `0.01`
- Entropy coefficient: approximately `0.005`
- Initial/minimum exploration standard deviation: evaluate `0.15–0.25`
- Learning rate: evaluate `3e-4–5e-4` from scratch
- Rollout: 24–48 control steps, with recurrent state/history covering at least one useful support transition

The current `0.04` standard deviation and `5e-6` learning rate are continuation settings for a fragile parent, not recommended starting values for a fresh student.

## Three-A100 utilization

Use all three GPUs after the 128-environment smoke test passes:

- Keep environment count equal per rank.
- Use independent rank seed offsets.
- Aggregate normalization consistently.
- Confirm each GPU is active over multiple rollout/update samples.
- Save every fixed number of iterations, but evaluate by physical-step interval.
- Never select a checkpoint solely because it is the latest.

## Branch comparison

Run at least three seeds for:

1. Strict equivariant actor/invariant critic
2. Mirrored augmentation plus small mirror loss
3. Reference/residual policy without structural symmetry as a control

Keep physics, reference, reward groups, environment count, and evaluation protocol identical. Select based on the gates, not reward alone.
