# 10 — Dropbear control-v1 execution directive

## Status

This document supersedes the provisional `canonical-v1/v2/v3` plant choices
in documents 00–09.  Their research, reward design, and promotion logic remain
useful; their mechanical asset choice does not.

## Authoritative plant

- Corrected mechanism:
  `robit-man/dropbear_control@3143ff28a579daf4f63d8dbda622a5df2dce5d64`
- Manifest: `web/assets/robot/dropbear-articulation.json`
- Source USD:
  `Hyperspawn/dropbear_rl@3c37aedce6d445205671d5714d05ae28b8c90e2c`
- Source SHA-256:
  `ef4434e0adb5a74cb0fe8e779c49aac4ebdcba48998ed519cf17ab16d822e073`
- Local contract: `dropbear_walk/dropbear_control_contract.py`
- Generated layer:
  `dropbear_walk/isaaclab_asset/dropbear_control_v1.usda`

The upstream work corrects the full mechanism: knee linkage, calf/ankle
closures, right outer-calf axis, motor mapping, and elbow closures.  It is not
an ankle-only patch.

## Physics translation

The authoritative compiler selects 89 spanning-tree joints and 27 retained
loop edges.  Six tree joints are fixed, so PhysX exposes 83 dynamic
coordinates.  The 27 loop edges are point-connect constraints upstream.
Their PhysX equivalent is an excluded spherical joint: three anchor-position
constraints without an extra relative-orientation constraint.

The manifest identifies 28 SDK-actuated joints: 22 RL body-action motors and
six neck lead screws. The neck coordinates remain outside the locomotion
action vector and may be handled only by a parallel neck sidecar. The other
55 tree coordinates are passive and receive zero stiffness, 0.9 damping, and
0.012 armature, matching the upstream dynamics defaults. The control-v1 plant
uses 64/8 PhysX solver iterations because 8/4 became non-finite during a
five-second neutral settle.

Visual review rejected damping-only stabilization: it allowed two screws to
settle near full extension while the other four remained near zero, leaving
the head platform skewed even at low screw velocity. The active parallel neck
sidecar therefore commands all six lead screws equally to 35 mm physical
extension (`-0.035 m` in the pinned USD's `[-0.050, 0] m` coordinate
convention), using 5000 N/m stiffness and 50 N·s/m damping. The target is
written explicitly every control step and remains outside the 22-action
locomotion policy. Stage 71an showed 2.86 mm mean tracking error while upright.
Its nearly full-stroke maximum occurred only in the collapsed impact state.
Doubling authority in Stage 71ao reduced mean error to 2.07 mm but increased
peak screw speed to 0.96 m/s and reduced teacher-free body survival to 3.38 s.
Stage 71ao is rejected; the active sidecar remains 5000 N/m stiffness,
50 N·s/m damping, and a 200 N simulation effort ceiling. Evaluate upright
tracking separately from post-fall collision telemetry.

The manifest's external motor reference values and PhysX's generalized
coordinates are not interchangeable.  The source USD is closure-consistent
at its authored zero joint-state attributes.  Do not teleport the PhysX knees
to `+0.4` or hips to `-0.2`; doing so applies an external motor reference as
a second generalized displacement and preloads the loops.  Policy actions are
relative to the closure-consistent USD rest state.

Control-v1 uses `soft_joint_pos_limit_factor=1.0`.  The generic 0.9 factor
would move the lower soft knee limit from 0 to 0.157 rad, silently clamp the
zero reset, and lift the feet before the first physics step.

## Contact and reset rules

Physical contact bodies:

- `LL_basis_left_1`
- `LL_skateboard_bearing_left_2`
- `RL_basis_left_1`
- `RL_skateboard_bearing_left_2`

The historical regex `(LL|RL)_skateboard_bearing_.*` is forbidden for
control-v1 because it also selects knee-linkage bearings.

Contact tensors are grouped by resolved body names.  Do not split a four-body
tensor at its midpoint and assume traversal order is left-left-right-right.
Every bilateral contact reward and evaluator must resolve `LL_` and `RL_`
columns explicitly.

Policy-only reset means:

- reset the 14 walking motors through the policy reset term;
- restore every other one of the 83 tree DOFs to the USD rest state;
- never perturb a closure or passive linkage coordinate independently.

The authored CAD pose is airborne and is not a valid nominal standing reset.
A physically loaded reset must be captured as a complete 83-DOF plus root
state from closed-chain simulation, then re-tested with all velocities zero.
Frames that require their incoming momentum, previous action, or gait phase
are fall-trajectory states rather than equilibria and must be rejected.

## Gates and launch order

Run:

```bash
bash scripts/run_stage70_control_v1_suite.sh
```

The suite rebuilds the layer, runs pure-Python topology/symmetry tests, runs a
long bilateral PhysX gate, runs a 128-environment gravity/contact/reference
smoke, and validates both JSON artifacts fail-closed.

The open-loop reference smoke is not a policy promotion test.  A periodic
pose prior has no learned balance feedback.  It must remain finite, cycle both
knees, avoid overlap, and provide at least 50 valid 50 Hz transitions (1.0
second) for the bounded PPO smoke.  The trained policy alone is judged against the 20-second
survival, velocity, posture, contact, and symmetry gates in document 06.

After the suite passes:

1. Find and record a symmetric, linkage-valid standing motor target through
   actuator-driven physics. Never teleport a proposed posture.
2. Train standing feedback first, with the gait clock and swing rewards off.
   Initialize the residual actor output head to zero so the deterministic
   student starts at the verified reference. Do not apply generic pelvis/hip
   deviation-to-USD-zero penalties: they oppose the actuator-driven standing
   target. Use dense, physically loaded and reset-calibrated upper-torso
   height error, absolute visual upper-torso orientation/rate, planar
   velocity, whole-body COM placement/margin inside the measured sole
   polygon, lower-torso placement over that polygon, and contact pressure
   center together so knee-fold or forward-leg lean cannot masquerade as
   standing. Use independent PG/ankle capture-point and hip torso-upright
   channels; one combined scalar feedback channel is not sufficient. Disable
   the generic root flat-orientation reward during this stage; the control-v1
   articulation root does not define torso upright.
3. Run a fresh 128-environment, 25-iteration PPO smoke.
4. Reject on non-finite observations/actions/losses, zero episode progress,
   unilateral knee collapse, or physics termination spikes. A preregistered
   finite acquisition run may continue across interval snapshots and optimizer
   updates until its next declared progress/stop decision; interval snapshots
   remain `UNSELECTED` and grant no promotion or warm-start authority. Before
   selecting any checkpoint for promotion, warm-start continuation, a behavior
   claim, or the next curriculum phase, load that exact checkpoint through the
   real manual-viewer path, record its path and SHA-256, enter MANUAL via a
   complete loaded-state reset, verify the stage's zero-command hold, and apply
   its bounded joystick probe. A vectorized deterministic pass does not waive
   this phase-boundary manual gate; any fall, pose-only/stale-state restore, or
   controller assistance blocks selection. Do not turn manual review into a
   per-optimizer-update barrier inside an otherwise authorized long-horizon
   run.
5. Require the exact policy with physical standing feedback disabled to pass
   Gate S for 20 seconds. Then follow the governed shared-foundation program
   in `18_POST_STANDING_WEIGHT_SHIFT_CROUCH_DEPLOYMENT.md`: train one finite
   `F0` actor with separately routed and measured standing-retention, T0a
   reciprocal-transfer diagnostic, T0b compliance, T1 90/10 support, T2
   causal bilateral release/lift/touchdown, and T3-minimal flat stepping modes.
   These causal modes may be optimized jointly, but within every rollout
   measured support must precede release and release must precede full swing.
   T3-minimal begins at 0.05 m/s; do not jump directly from standing to a
   0.20 m/s request. After teacher-off actor-only bilateral stepping passes,
   train `H0` shallow height variation and restore before physical pushes.
   Enable the contact-adaptive CPG only in the stage that authorizes its
   events, so real unambiguous left/right touchdowns phase-lock the nominal
   half-cycle support oscillator; never phase-reset from ambiguous double
   support. Give the policy measured bilateral support bias and total load so
   it can distinguish commanded support phase from actual load transfer. If
   the open-loop oscillator continues cycling without unloading, use the
   mirrored hybrid gate: prolong phase 0.25/0.75 until the intended stance
   side verifies load transfer, latch only that half-cycle, and clear the
   latch at support exchange. Timeout is failure, never support proof.
6. A verified distributed three-A100 run may accelerate the bounded F0
   acquisition after zero-update parity passes. Only after two adjacent
   checkpoints pass flat-gait and H0 gates may independent seeds or command
   and robustness breadth be used to support promotion.
7. Expand commands, then pushes, then boxes, uneven terrain, and stairs.

No legacy checkpoint, optimizer, or observation normalizer crosses into this
lineage.

A verified `dropbear-control-v1` checkpoint may warm-start a later
control-v1 stage only when the source run's saved environment names
`dropbear_control_v1.usda`. Load actor/critic/normalizers, reset optimizer and
exploration, and append any new observation channels with zero input weights.
This is a same-lineage stage transition, not permission for ordinary resume.

Within a single graded T0a amplitude ladder, a checkpoint between certified
bins may be reused only through a SHA-bound
`dropbear-stage71be-intermediate-amplitude-anchor-v1` artifact. That anchor
must recursively bind its last certified promotion, acquisition
authorization, exact interface audit, teacher-free nominal/boundary/standing
populations, and real MANUAL review. Its scope must authorize exactly one
larger amplitude target while keeping release, swing, pushes, and terrain off.
The training preflight and runtime loader must validate the same anchor
contract; a preflight that accepts an artifact rejected by the runtime is a
blocking defect, not permission to bypass validation.

The T0a-to-T0b causal mode transition requires an explicit bilateral transfer
proof at the certified amplitude-`0.15` target. At both the nominal and boundary
periods, each anatomical leg must cross below measured `0.45` load share for
more than `1%` of the evaluated horizon while total physical foot load
remains valid; the opposite leg therefore accepts more than `0.55`. The
left/right release-fraction ratio must be at least `0.90`. F0 may train both
modes in one actor, but the T0b reference, action opportunity, and reward are
masked until the current rollout proves this condition. Support is measured
before the next policy action, so this proof precedes any load-conditioned
knee target. A phase clock, target harmonic, or instantaneous minimum-load
sample is not a substitute.

This `55/45` planted handoff MUST NOT be described as full single-leg
support. Full support is a later T1/T2 property: same-side physical load at
or below `0.10`, opposite-side load at or above `0.90`, COM and capture point
inside the accepting foot's polygon, a bounded hold, then causal foot release
and clearance. T2 must prove that sequence on both chiralities before it may
claim alternating foot raise.

The FSM-v3 causal state remains required historical evidence for its existing
lineages. Its widths (`117/131`, `119/133`, `123/137`, and `136/150`) must not
be reused to impersonate compatibility with the new F0 interface. Stage386
must declare a new shared-contact-foundation observation contract containing
explicit behavior mode, support target/error, current physical load, ordered
release/touchdown state, support-relative COM/capture state, corrected torso
state, and reset-clean bounded history. Every launcher, checkpoint,
normalizer record, mirror transform, evaluator, playback path, and export must
validate that exact new declaration and width. Historical FSM-v3 columns may
be mapped only through an explicit zero-initialized, tested adapter; none may
be silently removed or reinterpreted.

At the F0 append boundary, inherited actor inputs, exploration, normalizer
prefix/count, and every unrelated appended bank remain frozen. Only the newly
declared F0 columns and explicitly named head/recurrent adapter may train
during warm-up. Unfreezing requires adjacent physical improvement without
standing regression. The exact trainable indices remain machine-declared by
`dropbear_walk/stage_observation_contract.py` and checkpoint metadata.

## Evidence snapshot — 2026-07-28

- Pure topology/reference/CPG tests: 20 passed.
- The long bilateral Gate 0 passed:
  1.43% response mismatch, 3.16% distal-foot motion mismatch, 1.49 mm
  mirrored-foot error, 0.92 mrad paired target error, finite free root.
- An 8/4-solver, undamped-passive five-second settle became non-finite.
  Upstream passive damping/armature plus 64/8 solver iterations reduced
  neutral speed from about 0.67 to 0.0057 rad/s.
- Directly writing external manifest sample values into PhysX caused closure
  preload and rapid falls. Those values are not simulator reset coordinates.
- The authored zero pose begins with COM about 0.102 m behind the foot-support
  center and falls in about 1.46 s without feedback.
- A 256-candidate, actuator-driven standing search found the symmetric basin
  `PG pitch=(+0.30,-0.30)`, `hip=(+0.425,+0.425)`,
  `knee=(0,0)`, `Revolute67=(-0.15,-0.15)`, and
  `Revolute81=(-0.075,-0.075)`. It extends the no-feedback mean to 3.75 s,
  has zero overlap, and is the standing reference—not a generalized reset.
- The first random-head standing PPO diagnostic
  `stage70g_controlv1_stand_feedback_smoke25` is rejected. Its deterministic
  `model_24` survives only 1.895 s and falls in every episode.
- The zero-head `stage70h` branch produced a useful but unpromoted
  `model_10`: 3.947 s deterministic mean, matched bilateral knee range, no
  overlap, but 100% fall rate by five seconds.
- The first longer-horizon upright branch exposed a reward loophole in Train
  Live: it could reduce orientation cost by folding both knees. The corrected
  branch removes conflicting USD-zero joint penalties and uses dense,
  reset-calibrated upper-torso-height error.
- Stage 71 failure traces later proved the authored reset begins with both
  feet airborne and reaches about `-1.65 m/s` vertical COM velocity at
  contact. A full-state sample captured at 1.44 s was physically loaded but
  already had large COM-support error; zero-velocity restart survived only
  2.39 s. A derived frame with nearly centered COM at 1.26 s survived only
  1.46 s when restarted from rest. Both snapshots are rejected: neither is a
  physical equilibrium, and no PPO run may use them as a promoted reset.
- No new PPO checkpoint has been promoted from control-v1 at this snapshot.

The gait CPG is closed through three distinct sensory paths:

1. unambiguous touchdown applies a bounded phase reset; and
2. measured left/right support load is compared continuously with a smooth
   reciprocal target, zero at double-support transitions and signed toward
   the intended mid-stance leg; and
3. the optional hybrid reflex prolongs the mid-stance phase until measured
   support bias proves that the opposite foot has begun to unload.

The actor receives both measured load bias/total load and the reciprocal
target/error channels. A future checkpoint must demonstrate repeated
bilateral touchdowns; matching knee excursions without support exchange is
not a gait pass.
