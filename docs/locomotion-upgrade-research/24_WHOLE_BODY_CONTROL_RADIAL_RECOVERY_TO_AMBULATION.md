# 24 — Whole-body radial recovery to ambulation directive

- Evidence cutoff: 2026-08-23
- Evidence: REF-011, REF-037 through REF-052, REF-055 through REF-062
- Plant: dropbear-control-v1
- Current authority: CURRENT_EXECUTION_STATE.md
- Status: normative program design; no independent compute authority

## Objective

Produce a teacher-free actor that uses whole-body dynamics and genuine foot
relocation to survive measured radial disturbances, then tracks sustained
radial velocity/yaw commands without falling, crossing feet, penetration, or
hidden control.

Visible capability milestones:

1. RADIAL RECOVERY — catch physical pushes in every required heading and
   return to a valid loaded state.
2. RADIAL AMBULATION — walk for more than 20 seconds under commands in the
   same headings, including backward, lateral, diagonal, and turning motion.

A low-speed bilateral step primitive remains a prerequisite. Recovery cannot
learn relocation before support, release, swing, and touchdown exist.

## Fixed interfaces

- Exactly 14 documented body actions; passive/closure coordinates are never
  commanded or randomized.
- Six neck lead screws remain a separate IK/hold sidecar.
- Only the four LL_/RL_ physical foot bodies source support/contact rewards.
- Loaded reset, upper-torso measurement, support geometry, action scale/clamps,
  and causal observation contract are checkpoint fields.
- No generator, estimator, selector, teacher, or viewer may inject unreported
  body actions.

## Architecture

Maintain independently evaluable LOCOMOTE and RECOVER behaviors. Both may
share an immutable passing base. New capability starts as a zero-output
bounded residual or appended-column adapter. During warm-up freeze inherited
actor, exploration, and normalizer prefix/count.

A selector is optional and blocked until both children pass. It chooses policy
identity, not joints, and requires hysteresis, switching cost, dwell bounds,
and boundary tests.

A learned estimator has its own physical/reconstruction objective and gradient
boundary. Direct deployable IMU, corrected torso, joint, previous-action, and
exact foot signals stay available. Uncertainty, age, and invalid flags are
observed and trigger a measured fallback.

Every state/history/command/mode/target has a reflection transform.
Architectural equivariance is permitted only after paired control-v1 physics
proves the subproblem symmetric.

## Whole-body recovery modes

### PLANTED

Use ankles, hips, upper torso, compliant knees, and arms while the planted
viability lower bound is positive. Reward support/XCoM margin and decreasing
divergent/torso motion. Penalize unnecessary stepping only here.

### PREPARE

Latch recovery before planted authority is exhausted. Select the leg from
event direction, support, reachability, and chirality. Unload it, permit a
bounded reset-relative CoM drop, flex the knee, and select feasible region and
timing.

### SWING

Reward progress to the reachable region, clearance, direction, and timing.
Crossing, self-contact, penetration, or unreachable placement fails. Mask
strong height, style, action-rate, and energy costs.

### TOUCHDOWN

Credit one debounced exclusive contact only after toe-off. The correct foot
lands in-region, accepts compressive load without slip, and rebuilds positive
projected capture margin.

### RECAPTURE

Reduce COM velocity, XCoM divergence, torso angular velocity, and centroidal
momentum. Permit a second step when margin remains negative.

### RESTORE

After stable loaded dwell, restore torso, reset-calibrated height, stance,
velocity command, style, smoothness, and economy. Early restoration is a bug.

## Reward routing

Hard validity includes finite state/action, exact interface, valid foot load
and geometry, no overlap/crossing/penetration, no stale signals, realized
perturbation, and complete survival.

Reward planted margin; recovery-leg selection; causal unload/toe-off; feasible
region progress; unloaded clearance; exclusive touchdown/load acceptance;
post-contact margin/momentum improvement; and delayed restoration.

Phase-gate absolute pose/height, equal load, no-step, action rate/jerk,
power/torque, arm style, and velocity tracking. Mask them whenever they oppose
PREPARE through RECAPTURE.

## Curriculum

Prerequisite foundation:

    S -> F0[RETAIN/T0a/T0b/T1/T2/T3-minimal] -> H0[C0/C1]
      -> R0..R4 -> A0..A5

The historical T0a, T0b, T1, T2, and T3-minimal labels are separately
measured, causally ordered modes inside one shared F0 actor. They are not
mandatory checkpoint lineages. F0 may optimize them jointly, but measured
support must still precede release and release must precede full swing within
each rollout. C0/C1 are shallow height-variation and restore modes inside H0
after first bilateral stepping; H0 remains mandatory before physical pushes.

The first F0 acquisition is finite: at most 240 optimizer updates, unselected
interval snapshots every eight updates, and a mandatory bilateral-progress
decision by update 48. Continue only when both anatomical legs improve under
the same deterministic protocol without a safety regression. Otherwise
preserve the evidence and pivot through a preregistered mechanism change (and,
when required, an equal-transition/wall-clock PPO versus FastSAC/FastTD3
comparison) rather than relaunching a failed mode under a new stage name.
Interval snapshots do not stop training and do not require manual review
unless one is selected for continuation, promotion, a behavior claim, or a
phase boundary.

T3-minimal begins at 0.05 m/s and proves bilateral release/lift/touchdown. It
meets the stepping part of the no-push prerequisite but is not final radial
ambulation; teacher-free H0 must also pass before R0 begins.

Radial recovery uses 16 balanced headings, mirrored support/phase cohorts, and
exact-zero anchors:

| Stage | Realized horizontal COM delta-v | Required behavior |
|---|---:|---|
| R0 | 0.02–0.05 m/s | planted whole-body recovery |
| R1 | 0.05–0.10 m/s | early routing; step only if needed |
| R2 | 0.10–0.20 m/s | one causal capture step per heading |
| R3 | 0.20–0.35 m/s | one or bounded multistep recovery |
| R4 | 0.35–0.50 m/s | terminal requested envelope |

Each band separates short impulses from 0.5, 1.0, 2.0, and 3.0-second force
pulses. Reports retain commanded/realized force, impulse, mass, and delta-v.

After R4, sustained radial ambulation reuses headings:

| Stage | Planar speed | Horizon |
|---|---:|---:|
| A0 | 0.05 m/s | >20 s |
| A1 | 0.10 m/s | >20 s |
| A2 | 0.20 m/s | >20 s |
| A3 | 0.35 m/s | >20 s |
| A4 | 0.50 m/s | >20 s |
| A5 | up to 1.00 m/s | >20 s; stretch after A4 |

Forward/backward/left/right/diagonals, turn-in-place, and combined
translation/yaw are separate bins. Random switching follows steady-bin passes.

## Sampling

- Balance heading, support leg, phase, and chirality.
- Preserve at least 25% immutable standing/retention lanes.
- Upweight only valid physical failed sectors and cap their weight.
- Keep held-out direction/magnitude/duration combinations untouched.
- Use zero events to detect unnecessary recovery.

## Modern model gates

| Upgrade | Earliest gate | Reject when |
|---|---|---|
| mirror-equivariant suffix | Stage324 route passes | paired physics is asymmetric |
| Parseval/KL residual | first nonzero adapter ablation | source retention worsens |
| LOCOMOTE/RECOVER selector | both children pass | a boundary sector fails |
| world-state estimator | direct fallback passes | uncertainty/staleness fails |
| failure-adaptive sampling | valid failure bins exist | a sector is hidden |
| diffusion planner | radial tracker passes | reference defeats safety |
| real-data plant delta | safe paired hardware data | plant defect is obscured |

## Promotion and assurance

Each candidate needs scope/SHA audit, finite/static gates, same-protocol
source/candidate evaluation, two adjacent passes, exact actor-only manual reset
and probe, genuine GIF, and zero hidden assistance.

Recovery requires ten seconds after the event and independent heading results.
Ambulation requires 20+ seconds, command accuracy, bilateral touchdowns, no
fixed lead leg, and zero crossing/penetration. One failed sector rejects the
aggregate.

Public claims bind the exact plant, policy SHA, reset, physics, heading,
magnitude, duration, and horizon. Say “passed the recorded radial-recovery
assurance envelope,” never “guaranteed not to fall.”

## Visual and Git milestones

- Every actor-changing checkpoint, pass or reject, receives a genuine GIF in
  evaluation/visual_provenance/manifest.json.
- README entries require passed deterministic and manual gates.
- Keep one current GIF for each achieved behavior class: support transfer,
  crouch, radial recovery, sustained radial ambulation.
- Order entries newest verified behavior first; retain older verified history.
- Rejected visuals remain in provenance, never as achievements.
- Each milestone commit binds checkpoint/evaluation/manual/GIF/capture/interface
  SHAs and is independently verified after public push.

## Operational continuation

This directive deliberately does not hard-code the current stage or next
runtime command.  Before implementation, evaluation, training, or CUDA use,
follow the current blocker and `Next authorized action` in
`CURRENT_EXECUTION_STATE.md`; a dated action here would become stale as soon as
that gate completed.  Research proposals inform the next preregistered choice
but do not independently authorize compute or checkpoint promotion.
