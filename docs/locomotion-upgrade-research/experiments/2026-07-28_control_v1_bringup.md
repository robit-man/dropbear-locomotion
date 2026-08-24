# 2026-07-28 — control-v1 bring-up and standing repair

## Decision

`dropbear-control-v1` is the only active plant.  The gait lineage is not
promoted.  Standing feedback must pass before 0.20 m/s walking resumes.

## Mechanical evidence

- Source: `robit-man/dropbear_control@3143ff28a579daf4f63d8dbda622a5df2dce5d64`
- Gate 0: `evaluation/stage70f_dropbear_control_v1_gate0.json`
- Gate result: pass, finite free root, bilateral knee-to-foot response
- Reference smoke:
  `evaluation/stage70f_reference_smoke_128x2s.json`
- Unit tests: 14 pass

The corrected repository covers the knee linkage, ankle/calf closed loops,
right ankle axis, 22-motor assignment, and elbow closures.  The source USD
zero state is closure-consistent.  Manifest motor reference samples are not
PhysX generalized reset coordinates.

## Contact correction

The control-v1 foot sensor resolves:

1. `LL_basis_left_1`
2. `LL_skateboard_bearing_left_2`
3. `RL_basis_left_1`
4. `RL_skateboard_bearing_left_2`

Custom rewards and deterministic evaluation now group columns from the
resolved `LL_`/`RL_` names.  Tensor-midpoint grouping is forbidden even when
the current traversal happens to return the same order.

## Rejected 0.20 m/s gait smoke

Run:

`logs/rsl_rl/dropbear_velocity/2026-07-28_15-55-04_stage70f_controlv1_ref020_smoke25`

- 128 environments, 25 iterations, 153,600 transitions
- finite losses and physics
- zero severe foot overlap
- deterministic artifact:
  `evaluation/stage70f_model24_ref020_128x2s.json`
- deterministic fall rate: 1.0
- deterministic mean episode: 1.139 s
- mean COM velocity in yaw frame: `[-0.536, +0.022]` m/s against a
  `+0.20` m/s command

This checkpoint is rejected.  More epochs would optimize a bad reference
basin rather than repair it.

## Standing posture search

Artifacts:

- `evaluation/stage70f_standing_posture_grid_256x3s.json`
- `evaluation/stage70f_standing_posture_refine_256x5s.json`
- `evaluation/stage70f_reference_standing_baseline_fast_ramp_64x5s.json`

All candidates were applied through the actual motor targets and retained
closed-loop constraints.  No link pose was teleported.

Selected symmetric reference:

| Motor pair | Left | Right |
| --- | ---: | ---: |
| PG leg pitch | +0.300 | -0.300 |
| hip | +0.425 | +0.425 |
| knee actuator | 0.000 | 0.000 |
| Revolute67 | -0.150 | -0.150 |
| Revolute81 | -0.075 | -0.075 |

It raises no-feedback mean survival from 1.46 s to 3.75 s, with zero overlap,
0.999 bilateral knee-motion ratio, and about 0.0075 m/s mean absolute lateral
velocity.  It still falls and is only a reference seed.

## Rejected random-head standing branch

Run:

`logs/rsl_rl/dropbear_velocity/2026-07-28_16-20-18_stage70g_controlv1_stand_feedback_smoke25`

- residual scale: 0.30
- actor noise standard deviation: 0.35
- terminal penalty: -1000
- gait/swing rewards: disabled
- pelvis/hip deviation-to-USD-zero penalties: disabled
- deterministic artifact:
  `evaluation/stage70g_model24_standing_128x5s.json`
- deterministic mean episode: 1.895 s
- deterministic fall rate: 1.0
- non-finite metrics: 0
- severe foot overlap: 0

The random actor mean displaced the verified mechanical reference at the
first step.  This branch is rejected.

## Zero-head standing branch

Run:

`logs/rsl_rl/dropbear_velocity/2026-07-28_16-27-49_stage70h_controlv1_stand_zerohead_smoke25`

Configuration:

- zero-initialized actor output layer
- exact mirror projection
- residual scale: 0.20
- actor noise standard deviation: 0.15
- terminal penalty: -300
- no gait, swing, obstacle, push, or domain-randomization terms

Deterministic results:

| Checkpoint | Mean survival | Severe overlap | Result |
| --- | ---: | ---: | --- |
| `model_0` | 3.514 s | 0 | reject |
| `model_10` | 3.947 s | 0 | useful branch point only |

`model_10` exceeds the 3.75 s open-loop reference by 0.20 s and preserves
matched left/right knee range, but it still falls in every five-second
episode.  One isolated checkpoint does not satisfy the adjacent-checkpoint
promotion rule.

## Upright-reward diagnosis

`stage70i_controlv1_stand_longhorizon10` was stopped during its first rollout
after the exact Train Live stream showed the robot leaning backward and then
folding its knees.  The mechanics and mirror projection remained finite; the
reward admitted two incorrect solutions:

1. generic upright orientation did not preserve standing height; and
2. pelvis/hip deviation-to-USD-zero penalties opposed the actuator-driven
   standing reference.

`stage70j_controlv1_upright_height_smoke6` removed the conflicting deviation
penalties, increased upright and reference-pose weight, extended PPO credit
with `gamma=0.997`, `lambda=0.99`, and bounded realized actor updates to 5%.
It completed 147,456 transitions without non-finite state or foot overlap.
Its final stochastic population mean was about 160 policy steps (3.20 s)
under a strict 0.45-rad orientation termination, so it remains rejected.

The exponential COM-height term was also observed to saturate near zero after
collapse.  A new dense `standing_body_height_l2` term therefore measures the
two actual upper-torso rigid bodies against the recorded 1.62 m standing
height.  It is gated to zero-speed commands and does not constrain later
walking or crouching commands.

## Contact-adaptive support oscillator

The original gait phase was an open-loop wall clock.  The walking successor
now has an optional contact-adaptive CPG (`DROPBEAR_CONTACT_ADAPTIVE_CPG=1`):

- nominal half-cycle phase still provides exact left/right symmetry;
- an unambiguous left touchdown phase-locks toward left support phase 0.0;
- an unambiguous right touchdown phase-locks toward right support phase 0.5;
- double support is ignored, preventing reset-time leg selection;
- each correction is gain-scaled and bounded to 0.12 cycle by default; and
- reset events clear adaptive state and retain balanced left-first/right-first
  population assignment.

This is a scaffold, not a scripted gait.  PPO retains bounded residual control
and the measured foot contacts entrain the oscillator.  The oscillator stays
disabled during the standing gate and activates only for walking commands.

The actor and critic may also enable a two-channel
`bilateral_support_state`:

1. signed `(left_load-right_load)/(left_load+right_load)`, which negates under
   reflection; and
2. bounded total support load, which is reflection-invariant.

The 8-environment `stage70_cpg_support_plumbing_smoke` completed with a 72-D
actor, 86-D critic, exact mirror augmentation, and finite PPO update.  That is
only an interface/runtime gate, not locomotion evidence.

## Same-lineage warm-start rule

Continuation from a control-v1 checkpoint is allowed only through the
fail-closed warm-start path:

- `DROPBEAR_ALLOW_CONTROL_V1_WARM_START=1`;
- an explicit local `--load_run`;
- source `params/env.yaml` must name `dropbear_control_v1.usda`;
- `--warm-start-std` must be present;
- actor, critic, and normalizers may load;
- optimizer state must not load; and
- newly appended support channels receive zero first-layer weights and unit
  normalizer statistics, preserving the source policy at the boundary.

`stage70_controlv1_warm_support_smoke` verified the 70→72 actor and 84→86
critic adapter against the unpromoted but best standing branch
`stage70h/model_10.pt`.  The bounded real continuation is
`stage70l_controlv1_warm_support_height8`.

Stage 70l completed 196,608 transitions.  Deterministic results include:

| Checkpoint | Mean survival | Result |
| --- | ---: | --- |
| `model_11` | 3.983 s | best, unpromoted |
| `model_12` | 3.951 s | unpromoted |
| `model_17` | 3.957 s | unpromoted |

All three were finite, had zero severe overlap, and retained bilateral knee
motion, but all fell before five seconds.  The branch is a stable ~4 s
plateau, not a standing pass.

## Slow-walk CPG diagnostics

`stage70m_controlv1_cpg_walk010_smoke4` was stopped after its first iteration.
At exactly 0.10 m/s the primary `feet_gait` reward was identically zero
because its command gate used strict `> 0.10`.  Full periodic reference
amplitude also switched on immediately.  Mean stochastic survival was only
57 steps (1.14 s).

The correction:

- uses an inclusive, configurable gait-command threshold;
- ramps the command and therefore the reference amplitude over two seconds;
- starts contact phase-locking at 0.03 m/s during the ramp; and
- keeps dense torso height active through the 0.10 m/s diagnostic.

`stage70n_controlv1_cpg_walk010_ramp2_smoke2` then improved from 112 to 132
mean steps (2.24→2.63 s) over two iterations.  `feet_gait` became nonzero and
rose from 0.146 to 0.214; physics remained finite and overlap termination
remained zero. Its deterministic `model_12` survived 2.689 s. Both feet were
in contact for 93.3% of the episode and each recorded only one touchdown.

The bounded `stage70o` extension plateaued near 128 stochastic policy steps.
Deterministic `model_15` survived 2.665 s, with 100% fall rate, 93.2% contact
duty on both legs, and again only one touchdown per leg. Knee ranges were
similar (0.382/0.402 rad), proving that symmetric knee excursion alone was a
false-positive: the controller had not learned repeated support exchange.

## Reciprocal support-load loop

`stage70q_controlv1_cpg_reciprocal_support8` adds the missing continuous
sensorimotor signal:

- target load bias is `0.75*sin(2*pi*phase)`, left-positive;
- the target crosses zero at both double-support transitions;
- actual bias is `(left_load-right_load)/(left_load+right_load)`;
- low total foot load gates reward, so a fall cannot score as a transition;
- actor/critic append target bias and target-minus-measured error;
- both channels negate under half-cycle left/right reflection; and
- unambiguous touchdowns still entrain the oscillator through bounded phase
  reset.

The source policy is preserved by zero-initializing the two appended
first-layer columns and resetting optimizer/exploration. An 8-environment
plumbing smoke completed with 74-D actor, 88-D critic, finite rewards, and
exact mirror projection. This is a runtime gate only. Stage 70q remains
unpromoted until deterministic evaluation shows repeated bilateral
lift/touchdown cycles, lower support-error, and improved survival.

The first Stage 70q deterministic gate at `model_17` rejected the branch:
2.656 s survival, 93.2% bilateral contact duty, one touchdown per leg, zero
same-leg stride intervals, and reciprocal-support score 0.311. Its inherited
exploration standard deviation of 0.02 produced only about 0.004 rad of
residual target variation through the 0.20 action adapter, which was too
small to discover the required lateral weight shift.

`stage70r_controlv1_slow_cpg_support_explore6` is the controlled successor:
it branches again from Stage 70o, raises exploration std to 0.08 (about
0.016 rad target variation near zero action), slows the initial support cycle
from 0.60 to 0.80 s, and increases the population to 256 environments. The
actor update remains bounded to 5%. The branch must still pass repeated
touchdown/stride metrics before any cadence reduction or knee-lift stage.

If Stage 70r remains at one touchdown per leg, the next branch changes only
the event incentive: increase `supported_swing_release` weight and its binary
mix. The binary completion requires the phase-designated swing foot airborne
while the opposite foot remains planted. It therefore cannot be collected by
double support, a fall, or flexing a loaded knee. Reciprocal load tracking
remains the dense bootstrap into this event.

`stage70s_controlv1_supported_release8` was stopped after one rollout because
review exposed a reset loophole: the legacy support-release bootstrap was not
command-gated and could count spawn/contact bounce. Its checkpoint is
diagnostic only. `stage70t_controlv1_command_gated_release8` restarts from
Stage 70r and activates the event only once the ramped command reaches
0.03 m/s, matching the CPG and reciprocal-support gates. Reset transients
therefore cannot satisfy the reinforced release event.

Stage 70t completed 262,144 transitions but remained a ~2.7–2.9 s stochastic
plateau. Deterministic `model_21` stayed at 2.62 s with one touchdown per leg
and zero stride intervals. The evaluator now records raw reciprocal-support,
raw supported-release, and phase-correct single-support fraction separately;
the last metric was exactly zero.

An optional bilateral pelvis-roll CPG waveform was then swept on the unchanged
`model_23` policy. At the 0.10 m/s command, authored reference amplitudes are
halved by velocity scaling:

| Authored amplitude | Survival | Reciprocal support | Single support | Torso roll |
| ---: | ---: | ---: | ---: | ---: |
| 0.04 | 2.611 s | 0.319 | 0.000 | 0.0096 rad |
| 0.08 | 2.613 s | 0.323 | 0.000 | 0.0130 rad |
| 0.12 | 2.616 s | **0.332** | 0.000 | 0.0171 rad |
| 0.16 | 2.619 s | 0.325 | 0.000 | 0.0205 rad |

The sign is therefore correct and the support score peaks at 0.12 before
torso/yaw cost continues growing. `stage70u_controlv1_cpg_roll012_release8`
enables only this 0.12 feed-forward waveform from Stage 70t `model_27`.
It remains a scaffold under PPO residual control, not a scripted or promoted
gait; repeated bilateral touchdowns and nonzero stride intervals are still
required.

Stage 70u completed eight updates without producing the missing event. Its
final population mean remained about 138 policy steps (2.76 s) and all
completed episodes terminated on orientation. Deterministic `model_34`
survived 2.614 s, retained 93.1% contact duty on both feet, recorded one
reset touchdown per foot, zero stride intervals, and zero phase-correct
single support. The final reciprocal-support score was 0.330 and
supported-release score was 0.061. The branch is rejected: it learned a
small bilateral weight modulation, not alternating locomotion.

## Hybrid support-gated CPG

The open-loop clock and touchdown-only phase reset both continue to cycle
when the robot fails to unload a foot. Stage 70v therefore adds a
load-prolongation reflex inspired by spinal central-pattern generators and
cerebellar phase correction:

1. the continuous oscillator advances normally to phase 0.25 (left support,
   right swing) or 0.75 (right support, left swing);
2. at that peak it pauses until the intended stance side reaches the
   configured signed support-bias threshold and total foot load remains
   physically valid;
3. successful load transfer latches the gate for the rest of that
   half-cycle, preventing contact noise from reversing swing;
4. crossing the half-cycle boundary clears the latch and makes the opposite
   leg independently prove its support transfer; and
5. balanced 0.0/0.5 reset cohorts and the half-cycle mirror transform remain
   exact, so neither anatomical side is privileged.

The initial gate is 0.25 support bias, equivalent to a 62.5/37.5 load split.
This is deliberately an unloading milestone rather than a demand for
immediate flight. The existing reciprocal support error remains the dense
bootstrap, while binary supported swing release remains the completion
event. The actor/critic observation widths do not change.

`stage70v_hybrid_cpg_plumbing_smoke` completed one finite update and directly
reported signed support motion through the new gate. The controlled training
branch is `stage70v_controlv1_hybrid_support_cpg10`, warm-started from rejected
Stage 70u `model_34` with optimizer reset, 0.08 exploration, exact symmetry,
and two A100 ranks (128 environments per rank). It remains unpromoted until
deterministic evaluation records more than one touchdown per foot, nonzero
same-leg stride intervals, nonzero phase-correct single support, and improved
upright survival.

## Source gait remapping and support-before-swing correction

The hard-coded alternating stance in
`robit-man/dropbear_control@3143ff28a579daf4f63d8dbda622a5df2dce5d64`
was inspected as a mechanical timing reference. Its 2.8 s cycle contains heel
strike, loading, midstance, toe-off, push-off, early swing, high knee, swing
advance, knee extension, pre-contact, and heel-contact knots. The knee is near
lock during load, reaches roughly 12 degrees at push-off and 52 degrees during
swing, and returns toward extension before contact.

The simulator mapping was also corrected:

- `LL_hip_joint` and `RL_hip_joint`: hip pitch
- `PG_left_leg_pitch` and `PG_right_leg_pitch`: hip roll
- `PG_left_leg_roll` and `PG_right_leg_roll`: hip yaw

The previous reference routed a pelvis-roll waveform into hip yaw. The new
control reference keeps hip yaw neutral, routes weight shift through hip roll,
and uses the exact source phase knots for staged hip-pitch and knee targets.

Runtime review exposed a second ordering defect. Stage 70v waited at phase
0.25/0.75, after the opposite source knee was already flexing. The controller
could therefore be frozen with a flexed swing request before it had proved
that the other leg carried the load. The configurable early gate now waits at
phase 0.08/0.58, before swing begins. A bilateral load-conditioned knee target
cap keeps the loaded leg near extension and releases flexion only when measured
opposite-foot support is sufficient. This is one mirrored mechanism, not a
left-leg exception.

## Bounded Stage 70w–70z evidence

`stage70w_controlv1_staged_support_com12` was stopped at iteration 42 because
bad-orientation terminations rose to 1.0. It proved that applying the complete
source swing before establishing support remains unstable. Reject.

`stage70x_controlv1_support_before_swing` verified the corrected contact
plumbing: one exact state reported support-load ratios
left/right `0.277/0.723`, knee gates `0/1`, and a released CPG phase. No
non-finite state or severe overlap occurred. It was nevertheless stopped at
iteration 37 after bad-orientation terminations increased from 0.62 to 0.88.
It also inherited rejected Stage 70u `model_34`; it is diagnostic only.

`stage70y_controlv1_weight_shift_foundation` restarted correctly from the
same-lineage Stage 70l standing `model_11` and isolated reciprocal weight
transfer: zero sagittal swing, zero knee amplitude, and no swing/terrain/push
reward. The adapter migration from actor observations 72 to 76 and critic
observations 86 to 90 passed. The run showed no non-finite state or severe foot
overlap, but bad-orientation terminations reached 0.5908 at iteration 13 and
0.8828 at iteration 14. Review found that walking-command routing had disabled
the dense torso-height objective, leaving a knee-fold collapse loophole.
Reject.

`stage70z_controlv1_upright_weight_shift` restored the dense 1.62 m upper-torso
height objective at the fixed 0.10 m/s command while preserving the isolated
load-transfer curriculum. A smoke update passed. The four-update bounded run
completed from Stage 70l `model_11`; no non-finite state or severe foot overlap
was observed. Population telemetry was:

| Iteration | Mean episode steps | Bad orientation | Reciprocal support | Height reward |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 31.75 | 0.0000 | 0.0214 | -0.0102 |
| 12 | 62.21 | 0.0000 | 0.1267 | -0.0489 |
| 13 | 114.08 | 0.5905 | 0.1865 | -0.1194 |
| 14 | 114.08 | 0.8828 | 0.1838 | -0.1351 |

The height term is active, but four bounded one-percent actor updates did not
repair the finite-horizon fall inherited from the approximately 3.98 s
standing parent. Stage 70z is therefore structurally useful but unpromoted.
Do not introduce knee lift, boxes, uneven terrain, stairs, pushes, or the broad
velocity curriculum from it. The next experiment must improve deterministic
upright/load-shift survival first, then proceed through small
load-conditioned release before restoring full swing.

## Stage 71 standing repair and action-contract audit

Stage 71a introduced long 256-step (5.12 s) rollouts, dense measured-standing
joint error, bilateral support-load balance, and force-weighted COM-over-
support feedback. The full run used three A100 ranks and 768 environments.
Its normalized COM cost dominated the other objectives and bad-orientation
terminations reached `0.9952` at iteration 12. Reject.

Stage 71b rebalanced the objective. Value loss fell from roughly `4639` to
`256`, but bad-orientation terminations again reached `0.9952` at iteration
12 and `1.0` thereafter. An interface audit then found that both Stage 71a
and 71b had accidentally changed the source checkpoint:

- Stage 70l `model_11` residual scale: `0.20`
- Stage 71a/71b residual scale: `0.12`
- Stage 70l action-level knee clamp: disabled
- Stage 71a/71b action-level knee clamp: enabled

Those branches are invalid continuation evidence. Stage 71c restored the
exact `0.20` residual authority, disabled the knee clamp, and restarted from
the untouched Stage 70l checkpoint. Deterministic 64-environment,
10-second, nominal-physics evaluation produced:

| Candidate | Mean survival | Planar progress before fall | Root x velocity |
| --- | ---: | ---: | ---: |
| Stage 70l `model_11` | 3.905 s | 0.327 m | -0.129 m/s |
| Stage 71c `model_12` | 3.923 s | 0.337 m | -0.138 m/s |
| Stage 71c `model_14` | 3.888 s | 0.317 m | -0.134 m/s |

All three fell, all had zero severe foot overlap, and left/right contact duty
already differed by less than `0.001`. Stage 71c therefore did not produce a
meaningful standing improvement. The immediate failure is accumulated planar
equilibrium drift, not missing left/right contact symmetry.

Stage 71d restarts from the untouched Stage 70l checkpoint. It adds a
reset-anchored planar COM displacement observation to actor and critic and
the matching trajectory cost. The observation is expressed in reset yaw,
scaled by `0.20 m`, mirrored by preserving forward sign and reversing lateral
sign, and appended through zero first-layer columns so the deterministic
source actor is unchanged before PPO. Gait, command randomization, terrain,
and pushes remain disabled.

Runtime evidence rejected that hypothesis. Stage 71d `model_12` reduced mean
COM x velocity from `-0.100` to `-0.049 m/s`, but deterministic survival fell
from `3.905` to `3.542 s` and bilateral knee range fell from roughly
`0.28 rad` to `0.10 rad`. The absolute COM target taught the actor to suppress
recovery motion rather than stabilize. Population bad-orientation termination
reached `1.0` at iteration 13. Do not resume Stage 71d.

Stage 71e corrects the objective hierarchy:

- upper-torso orientation, angular damping, and 1.62 m height are task-space
  objectives;
- COM is controlled relative to the measured support region, not pinned to an
  absolute world position;
- reference pose, equal bilateral load, and zero planar velocity are weak
  priors only;
- loaded-knee flexion cost is disabled so a recovery may bend either knee;
- stance-foot slip remains penalized without prohibiting an unloaded recovery
  step.

The prior actor observed only root projected gravity and angular velocity.
Because the articulation root is near foot level, those channels do not
describe the upper-torso backward arch visible before collapse. Stage 71e
appends the selected upper-torso projected-gravity error and body-frame
angular velocity to actor and critic. Each rigid body's fixed CAD-frame
orientation is removed by calibrating projected gravity at physical reset.
The mirror transform preserves sagittal tilt/pitch-rate signs and reverses
lateral tilt, roll rate, and yaw rate.

Stage 71e still regressed after its first PPO update. Deterministic
`model_12` survived `3.529 s`, compared with `3.905 s` for the untouched
source, and bilateral knee range collapsed from approximately
`0.276/0.281 rad` to `0.103/0.108 rad`. This result does not invalidate the
task-space torso feedback; Stage 71d and 71e produced nearly identical
closed-loop regressions despite different objectives.

Checkpoint comparison isolated the shared continuation defect:

| Actor state after one PPO update | Change from source |
| --- | ---: |
| inherited first-layer weight prefix | `0.0204%` relative |
| inherited later MLP weights | at most `0.171%` relative |
| exploration standard deviation | `16.7%` relative |
| inherited normalizer mean | `15.9%` relative |
| inherited normalizer standard deviation | `19.4%` relative |
| inherited normalizer variance | `35.8%` relative |

The normalizer update therefore changed the meaning of every inherited actor
input much more than PPO changed the network weights. This explains why knee
recovery disappeared immediately in both branches.

Stage 71f implements a preservation-first custom adapter warm-up:

- all inherited actor parameters and exploration noise are frozen;
- the inherited actor normalizer mean, variance, standard deviation, and
  sample count are frozen bit-for-bit;
- only the eight appended first-layer columns for COM-support and upper-torso
  feedback receive actor gradients;
- appended running moments use an independent sample count; and
- the critic and critic normalizer remain fully trainable.

A 32-environment smoke completed one finite update. Checkpoint verification
confirmed every frozen actor tensor and the normalizer prefix were
bit-identical to Stage 70l `model_11`; all `4096` appended actor weights became
nonzero. Deterministic 64-environment, 10-second evaluation then measured:

| Candidate | Mean survival | Knee range left/right | COM x velocity |
| --- | ---: | ---: | ---: |
| Stage 70l source | `3.905 s` | `0.276/0.281 rad` | `-0.1003 m/s` |
| Stage 71e `model_12` | `3.529 s` | `0.103/0.108 rad` | `-0.0484 m/s` |
| Stage 71f adapter smoke | `3.910 s` | `0.276/0.282 rad` | `-0.1002 m/s` |

Stage 71f has not improved standing yet and still has a `1.0` fall rate, but
it passes the continuation-preservation gate that Stage 71d/e failed. The
three-A100 branch is intentionally bounded and must show adjacent
deterministic improvement before any inherited actor layer is unfrozen.

## Stage 71f full adapter run and loaded-reset diagnosis

The bounded three-A100 Stage 71f run used 768 simulated robots, 256 policy
steps per rollout, and 196,608 transitions per distributed update. Four
updates completed without non-finite state or severe foot overlap. Exact
deterministic results were:

| Checkpoint | Mean survival | Knee range left/right | Result |
| --- | ---: | ---: | --- |
| `model_11` | `3.907 s` | `0.276/0.281 rad` | preserved source |
| `model_12` | `3.905 s` | approximately preserved | no gain |
| `model_13` | `3.926 s` | approximately preserved | isolated gain |
| `model_14` | `3.932 s` | approximately preserved | isolated gain |

Every checkpoint still fell in every 10-second episode and retained roughly
`-0.10 m/s` COM x drift. A one-update adapter step-size sweep at
`0.05/0.10/0.20` likewise produced only `3.910/3.915/3.917 s` mean survival.
Training the adapter faster is therefore not the missing solution.

Full-state traces exposed a more basic initial-condition defect:

- both feet are airborne at reset;
- contact begins near `0.16 s`;
- vertical COM speed reaches about `-1.65 m/s` before contact;
- upper-torso height drops from about `1.639 m` unloaded to `1.427 m`
  under load; and
- the old reward still requested `1.62 m`.

The new fail-closed snapshot reset can replay all 83 joint coordinates and
the root pose from a trace while zeroing all velocities and disabling the
generic reset terms. It is plane-only and control-v1-only.

Two candidate snapshots were tested and rejected:

| Candidate | Why selected | Zero-velocity mean survival |
| --- | --- | ---: |
| original trace `1.44 s` | bilateral contact, relatively low motion | `2.39 s` |
| derived trace `1.26 s` | nearly centered COM and small torso error | `1.46 s` |

The first state already had large normalized COM-support error; the second
depended on its trajectory momentum. Neither is an equilibrium even though
each is mechanically reachable. No PPO run was launched from either. A
future reset must be produced by constrained equilibrium search or a
temporary stabilizing teacher and must improve the deterministic gate after
all velocities are zeroed.

This trace also invalidated two competing standing objectives. The
control-v1 articulation root is near foot level, so its projected gravity can
remain strongly pitched while the measured upper torso is close to its
calibrated upright state. Future standing repair disables generic root
flat-orientation reward and uses only actual upper-torso orientation/rate.
Upper-torso height must be supplied explicitly from the promoted loaded
reset; `1.62 m` is retained only as historical evidence of the old unloaded
target.

## Promotion rule

The next branch is permitted only if a deterministic standing checkpoint:

1. exceeds the 3.75 s open-loop baseline;
2. has no non-finite state or metric;
3. has zero severe foot overlap;
4. has no persistent left/right posture bias; and
5. shows improving adjacent checkpoints rather than a single lucky sample.

Only after a standing student passes should the 0.20 m/s periodic knee/foot
curriculum be restored.  Boxes, uneven terrain, stairs, and distributed
three-seed training remain blocked.
