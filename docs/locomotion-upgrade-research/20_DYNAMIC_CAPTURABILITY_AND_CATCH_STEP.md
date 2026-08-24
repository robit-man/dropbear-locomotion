# Dynamic capturability and catch-step directive

Status: binding design for the post-transfer recovery curriculum
Coordinate contract: `dropbear-control-v1`
Plant authority: `robit-man/dropbear_control@3143ff28a579daf4f63d8dbda622a5df2dce5d64`

## Decision

Do not use a fixed torso-tilt angle as the recovery-step trigger.  Torso angle
alone cannot distinguish a slow recoverable lean from a nearly upright body
whose whole-body COM has enough outward velocity to leave the planted support
polygon.  The authoritative trigger is the signed margin of the
velocity-extrapolated whole-body COM, evaluated against the physically loaded
support polygon and the measured time required to land a reachable foot.

Torso tilt remains an observation, safety metric, and viewer annotation.  It
is not the definition of the point of no return.

## Physical state

Use the existing control-v1 mass-weighted whole-body COM and the four explicit
physical foot bodies.  Never use the linkage root or the broad bearing regex.
For planar COM position `c`, velocity `v`, loaded COM height `h`, and gravity
`g`, compute the linear-inverted-pendulum extrapolated COM:

```text
omega = sqrt(g / h)
xcom  = c_xy + v_xy / omega
```

`h` MUST be reset-calibrated from the physically loaded state and bounded away
from zero only for numerical safety.  The existing implementation in
`dropbear_walk/mdp/gait_phase.py` already computes this state for the full
support gate; it is the source to factor and reuse.  The fixed-lead-time
diagnostic in `standing_capture_point_support_polygon_l2` remains useful but
must not replace the height-conditioned XCoM trigger.

For a measured candidate touchdown time `tau`, also predict:

```text
xcom_touchdown = c_xy + tau * v_xy
```

and evaluate its signed edge margin against:

1. the currently loaded support polygon; and
2. each feasible new polygon formed by the planted foot plus a candidate
   left or right foothold.

The displayed equivalent COM-edge lean angle MAY be computed for operator
intuition, but it is derived telemetry:

```text
theta_edge = atan2(-signed_xcom_margin, h)
```

It is not a universal mechanical threshold and must never drive the policy by
itself.

## Three-state trigger with hysteresis

All numeric values below are provisional engineering gates.  Calibrate them
against deterministic, nominal-physics, no-step ablations before PPO.

- `ANKLE_HIP_RECOVERABLE`: current XCoM margin is positive and the predicted
  touchdown-time margin is not decreasing through the warning boundary.
- `PREPARE_STEP`: predicted margin is `<= +0.010 m`, is moving outward, and
  remains there for at least `0.04 s`.  The policy receives urgency and
  feasible-foot targets but no locomotion credit yet.
- `CATCH_STEP_REQUIRED`: predicted margin is `<= -0.010 m` for at least
  `0.04 s`, or crosses an empirically calibrated emergency boundary.  The
  latch remains active until a physically loaded touchdown creates a new
  polygon with XCoM margin `>= +0.010 m` continuously for `0.10 s`.

Require valid finite state, a valid physical-foot load estimate, and a
reset-calibrated loaded height before entering either active state.  Use
separate enter/exit margins and a dwell so contact bounce cannot chatter the
trigger.

`tau` MUST come from measured bilateral T2 release-to-touchdown data, not a
guessed human swing time.  Maintain a conservative bounded estimate per leg;
if no valid estimate exists, the catch-step stage is blocked.

## Foothold authority

The trigger authorizes a learned response; it does not command joints or
inject a controller action.  For each leg, generate a candidate target around
`xcom_touchdown`, then project it into all of:

- the foot-specific control-v1 kinematic reach set;
- joint and motor limits;
- minimum whole-foot separation and no-crossing geometry;
- flat-ground contact and sole orientation constraints; and
- later, terrain/occupancy feasibility.

Expose the left/right target errors, feasibility masks, trigger state,
signed margins, and outward margin rate to the policy with an explicit mirror
transform.  If this appends observations to a warm-started policy, Rule 31
applies in full: zero first-layer columns, independent moments, inherited
actor/exploration/normalizer freeze, and deterministic adjacent-checkpoint
proof before unfreezing.

The existing 22-motor body action interface remains unchanged.  Neck control
stays in its six-screw sidecar.  Never directly command closure or passive
coordinates.

## Curriculum placement

Shadow-compute and log capturability immediately, including during standing
and Stage71bd70, without changing actions or rewards.  Do not enable catch-step
credit until all of these prerequisites pass:

1. authentic actor-only standing and mild radial recovery;
2. reciprocal weight transfer with zero sagittal swing;
3. bilateral single-support proof;
4. small load-conditioned bilateral foot release; and
5. measured bilateral release-to-touchdown timing and collision clearance.

This ordering preserves the control-v1 rule that full knee lift cannot precede
repeated single-support proof.  Stronger pushes and a broad radial disturbance
curriculum remain later robustness stages; Stage71bd70's exact `0.02 m/s`
rate-only experiment must not be modified by this directive.

## Rewards and credit assignment

Use causal, event-gated terms:

- reward reduction of predicted XCoM margin deficit while the trigger is
  active;
- reward a release only after opposite-leg support proof;
- reward touchdown only when the accepting foot creates a polygon enclosing
  XCoM with the required positive margin;
- reward ten-second post-event survival, recovered loaded torso height, and
  upper-torso verticality;
- penalize late/no release after `CATCH_STEP_REQUIRED`, unreachable targets,
  foot crossing, self-contact, sole penetration, forbidden contact, and
  touchdown outside the feasible target region;
- retain energy cost as a secondary term, never strong enough to suppress a
  necessary recovery step.

Do not reward knee flexion, foot lift, or a phase transition in isolation.
None proves that a new support polygon captured the moving COM.

## Deterministic evidence and promotion

The first implementation is shadow-only and MUST demonstrate:

- finite XCoM, height, margin, rate, and candidate-foot values in every lane;
- exact left/right mirror involution;
- identical pre-trigger policy actions relative to its source checkpoint;
- repeatable trigger times under fixed seeds and nominal physics; and
- no trigger caused by reset/contact bounce.

Before learned catch-step promotion, run a fixed population with at least four
repeats per heading and retain every lane for at least ten simulated seconds
after the disturbance.  Report, per lane and per leg:

- physical event vector and magnitude;
- XCoM margin at warning, required-step latch, release, and touchdown;
- measured release-to-touchdown time;
- chosen/feasible foothold and landed-foot error;
- new-polygon XCoM margin and dwell;
- bilateral load, foot release, touchdown, clearance, and crossing state;
- torso tilt/rate, loaded torso height, COM height, and survival; and
- whether an ankle/hip-only recovery succeeded without a step.

Promotion requires zero non-finite, overlap, crossing, penetration, and
forbidden-contact events; causal support-before-release; bilateral catch-step
success in mirrored sectors; positive accepting-foot XCoM margin; and complete
post-event survival.  A visually plausible step, a fixed tilt threshold, or
aggregate survival alone is insufficient.

## Viewer contract

Render the current support polygon, XCoM, predicted touchdown XCoM, feasible
left/right foothold regions, selected target, and trigger latch as scene
geometry so camera orbit remains valid.  Overlay only compact numeric margins,
derived equivalent tilt angle, trigger state/dwell, and touchdown proof.  The
viewer is listen-only evidence and must not alter training physics.
