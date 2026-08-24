# 21 — Stage71bd74 compliant planted-recovery reward audit

Date: 2026-08-03
Coordinate contract: `dropbear-control-v1`
Legal parent: immutable Stage71bd46 `model_6.pt`
Parent SHA-256:
`c3c8156e80187c7cdcfbce8ae2ddf0df816c1e1f1d5296ed7b7b28a1ae549822`

## Decision

Stage71bd73 was stopped before checkpoint serialization.  Its reward set made
the mechanically useful response to a forward push internally contradictory:
it asked the actor to return the extrapolated COM to support while strongly
charging the transient knee flexion, COM lowering, torso counter-motion,
weight transfer, and planar motion that can accomplish that return.

Stage71bd74 is a fresh-parent sibling, not a continuation.  It separates the
post-impulse objective into:

1. **CAPTURE:** preserve exact four-foot load and reduce capture-point error,
   support-margin deficit, and upper-torso angular rate.  Permit up to `0.05 m`
   of additional reset-relative COM-height error beyond the quiet `0.01 m`
   allowance (`0.06 m` total) and up to `5 deg` of torso counter-motion.
2. **RESTORE:** after capture error, margin, torso rate, and foot load remain
   safe for `0.10 s`, re-anchor the potential and close both deadbands.  Height
   restoration and return to vertical then earn progress without charging a
   discontinuity at the phase boundary.
3. **QUIET:** no valid physical event means the v9 suffix and its zero-head
   action are exact zero.  The immutable parent alone supplies nominal
   standing; event-specific learning cannot alter it.

This is still planted recovery.  It does not authorize foot release, swing,
touchdown, or catch stepping.  Those require T0a, T0b, T1, and T2 physical
support proofs under the execution directive.

## Complete active-reward audit

The source set is the serialized Stage71bd73 environment at
`logs/rsl_rl/dropbear_velocity/2026-08-03_16-52-40_stage71bd73_event_trajectory_recovery_3xa100_seed7198/params/env.yaml`
(SHA-256
`7b6f7a6c6669b16dd4081c4c59ddee97c6a3fed05416a7903854fc8f753abf1f`).

| Term | Stage71bd73 issue or purpose | Stage71bd74 disposition |
|---|---|---|
| `track_ang_vel_z` `+0.5` | Generic root-yaw tracking is unrelated to the planted capture proof and adds a constant-rich competing objective. | `0`; yaw is checked deterministically. |
| `alive` `+0.5` | Provides dense survival preference. | Retain. |
| `termination_penalty` `-200` | Correctly makes a true fall expensive. | Retain, but feed it the corrected upper-torso/height termination. |
| `base_linear_velocity` `-0.5` | Measures vertical velocity of the foot-level articulation root and suppresses knee/ankle compliance. | `0`. |
| `base_angular_velocity` `-0.25` | Root roll/pitch is not control-v1 upper-torso feedback and suppresses ankle strategy. | `0`. |
| `joint_acc` `-2.5e-7` | Very weak whole-action regularizer; does not define posture. | Retain. |
| `action_rate` `-0.05` | Penalizes the fast corrective action the perturbation is meant to elicit. | Reduce tenfold to `-0.005`; retain deterministic smoothness checks. |
| `dof_pos_limits` `-5` | Protects motor limits without imposing the USD-zero posture. | Retain. |
| `recovery_gated_energy` `-1e-4` | Correct in form: discounted only during measured recovery, but unnecessarily strong before the mechanism exists. | Retain at `-5e-5`. |
| `recovery_gated_effort` `-0.01` | Correct in form but can suppress corrective torque. | Retain at `-0.002`; promotion still checks settled economy. |
| `excessive_arm_extension` `-2` | Soft safety envelope only beyond `0.4 rad`; does not ban arm counterweight. | Retain. |
| `standing_arm_recovery_damping` `+1` | Credits arm motion whenever torso rate happens to decrease; it does not prove the arm caused damping and admits oscillatory reward hacking. | `0`; arms remain free to emerge under the physical objective. |
| `standing_visual_torso_vertical` `-40` | `0.5 deg` scale makes necessary counter-motion overwhelmingly expensive. | `0` during this event-only adapter stage; phase potential permits `5 deg` in CAPTURE and restores vertical afterward. |
| `standing_com_polygon_center` `-12` | Pins instantaneous COM to one point, contrary to required transient recovery motion and Rule 30. | `0`. |
| `standing_com_polygon_margin` `-20` | Boundary safety is useful, but the original scale competes with a dynamic ankle/hip strategy. | Retain weakly at `-2`. |
| `standing_capture_point_polygon` `-20` | Correct dynamic quantity, but duplicated at high weight inside the temporal potential. | Retain weak dense shaping at `-4`; phase potential supplies signed progress. |
| `standing_lower_torso_polygon_margin` `-20` | Strongly restricts hip/torso counter-motion while capture already constrains viability. | `0`; measure it in evaluation. |
| `standing_pressure_center` `-1` | Pins center of pressure during the very load shift needed to recover. | `0`. |
| `standing_com_pressure_alignment` `-0.5` | Suppresses the transient COM/COP separation that generates corrective acceleration. | `0`. |
| `standing_polygon_load_balance` `-0.2` | Penalizes fore/aft and left/right load redistribution. | `0`; exact total load remains mandatory. |
| `standing_support_balance` `-2` | Penalizes unilateral load transfer and blocks the foundation of a later recovery step. | `0`; bilateral contact/load and foot geometry remain gated. |
| `feet_self_interaction` `-5` | Prevents anatomically invalid foot overlap/crossing. | Retain. |
| `stand_velocity` `-2` | All current `0.043478 m/s` probes are below its `0.1` threshold, so it penalizes the recovery translation itself. | `0`; capture-point return replaces it. |
| `standing_body_height` `-30` | Dense absolute height is essential in quiet standing but conflicts with transient compliant capture. | Weight `0`; the term still supplies reset-calibrated telemetry, while phase cost and fall gate enforce bounded drop/restoration. |
| `standing_com_height_drop` `-40` | With `0.01 m` allowance and `0.015 m` scale, a useful few-centimetre dip dominates the return. | Weight `0`; it still computes the reset-relative height signal consumed by the phase potential. |
| `radial_push_recovery_progress` `+2` | Correct event-gated temporal structure, but squared all height drop and lean throughout recovery, so the path to capture was penalized. | Replace with CAPTURE/RESTORE envelope, phase-boundary re-anchor, exact-load deficit, and weight `+4`. |
| `feet_slide` `-0.2` | Correct for a planted stage and prevents disguised translation by skating. | Retain. |
| `feet_contact_forces` `-0.0002` | Soft impact limit on exactly the four physical foot bodies. | Retain. |
| `undesired_contacts` `-1` | The old `not skateboard` regex penalized the legitimate `LL/RL_basis_left_1` foot bodies and exempted unrelated skateboard bearings. | Replace with a negative exact-four-foot regex; every other body is undesired. |

Every gait, knee-lift, foot-clearance, terrain, pose, crouch, trajectory, and
support-oscillator reward remains exactly zero.  No inactive term is smuggled
into this stage.

## Termination audit

The historical `bad_orientation` term consumed root projected gravity even
though the control-v1 root is a linkage signal near foot level.  Stage71bd74
keeps the metric name but uses `VisualTorsoHeightFall`:

- absolute measured visual upper-torso lean greater than `0.70 rad`; or
- reset-calibrated mean upper-torso height loss greater than `0.12 m`.

The height threshold is twice the maximum compliant CAPTURE allowance.  The
independent non-finite-state and distal-foot-overlap terminations remain.

## Observation and action audit

- Actor/critic stay `109/123`; the v9 event-anchored COM trajectory contract,
  mirror signs, recovery-verified release, and independent suffix moments are
  unchanged.
- Only `standing_residual_adapter.linear.weight[:,93:109]` may train.  The
  inherited actor, exploration, normalizer prefix/count, and adapter prefix
  remain frozen under Rule 31.
- The fourteen-output action route and inherited `0.01 rad` physical cap are
  unchanged.  Rescaling that cap would also rescale the parent's nonzero
  inherited adapter response and break first-action identity.  A later
  higher-authority interface must be a separately zero-preserving appended
  action branch, not an implicit cap change.
- The v9 suffix remains active until COM speed/support error, torso lean/rate,
  upper-torso height, exact foot load, and signed margin satisfy the existing
  recovery-verified dwell.  Thus removing absolute height rewards does not
  permit a permanently crouched success state.

## Required evidence before accepting the stage

1. Pure/static tests for phase timing, bounded dip/lean, phase re-anchoring,
   exact-four-foot contact selection, launcher scope, and legacy behavior.
2. Zero-optimizer simulator preflight from immutable model 6 with exact first
   action and zero suffix, finite phase telemetry, and no false termination.
3. Adjacent PPO checkpoint scope audits.
4. Deterministic static and four-cardinal `64 x 10 s` retention.
5. Exact fixed-phase `0.020 m/s`, sixteen-heading radial evaluation with all
   events observed, no invalid contact/overlap, and no fall.
6. Mechanism report per heading: capture/restore dwell, maximum and recovered
   COM-height drop, bilateral knee excursion, torso lean/rate, four-foot load,
   foot displacement/slide, capture-margin return, and release proof.

A lower loss, a stochastic population timeout, or a visually plausible bend
is not promotion evidence.
