# Whole-body symmetry and push-recovery stage audit

Date: 2026-08-20
Reviewer: `wbc_literature_review` (`Kepler`), independently delegated
Integration owner: `/root`
Scope: learned standing, reciprocal transfer, release/stepping, radial recovery,
multidirectional ambulation, variable-height locomotion, and post-fall get-up
Classification: research directive; **not** checkpoint or promotion evidence

## Executive decision

The current program remains directionally correct only when capabilities are
earned in this order:

```text
S → T0a → T0b → C0 → C1 → T1 → T2 → T3-minimal
  → R0 → R1 → R2 → R3 → R4
  → A0…A5 → variable-height walking → get-up
```

Stage334 is a repaired T0a experiment. It MUST prove repeated physical
left-to-right-to-left support transfer with both feet planted before foot
release, capture stepping, physical pushes, terrain, or walking commands are
enabled. Survival, phase progress, knee motion, torso oscillation, or arm motion
cannot substitute for measured bilateral load transfer.

The requested learned push recovery remains the end state. The staged order is
not a scope reduction: it prevents a push curriculum from reinforcing the same
one-leg collapse and no-step reward exploits already observed.

## Evidence grading

- **A** — peer-reviewed, directly relevant humanoid evidence, often including
  hardware or ablation evidence.
- **B** — peer-reviewed or strong preprint with reduced-order, simulator, or
  single-platform evidence.
- **C** — recent preprint, indirect embodiment, or engineering inference.

No cited result guarantees performance on the Dropbear control-v1 mechanism.
All numeric gates remain project assurance requirements unless explicitly
identified as source-derived.

## Findings that bind current implementation

### 1. Symmetry must be proven in contacts and loads

One-leg bias can emerge from small reset, linkage, collision, actuator, or
contact differences. PPO then samples more successful timesteps from the
favored side, giving that side still more gradient mass. A biased warm start
and normalizer do not become symmetric merely because mirrored observations
are appended.

Required proof therefore includes, separately for left and right:

- accepting-foot load fraction and time to reach the target;
- release and physical touchdown events;
- stance, flight, and double-support duration;
- foot clearance, tangential slip, and mechanical work;
- valid rollout timesteps and effective policy-gradient contribution;
- survival and restoration after the maneuver.

Knee range, a phase reward, total survival, or visual arm swing is insufficient.
This supports balanced real chirality cohorts in T0a. It does **not** support
hard mirror projection or naive mirrored PPO on the presently biased lineage.

### 2. Strict symmetry is not yet safe

Strict action equivariance assumes a sufficiently symmetric plant and behavior
distribution. A perfectly symmetric neutral state can also lack the information
needed to select the initiating foot. Naive mirrored PPO can assign an invalid
old-policy likelihood to an action that was improbable under the behavior
policy.

Current directive:

- retain explicit stance/half-cycle identity;
- balance realized left/right samples and gradient mass;
- use paired seeds and paired metrics;
- keep hard mirror projection disabled;
- consider a soft paired-state consistency loss only in a separately gated
  branch after physical plant and child-policy symmetry are independently
  demonstrated.

### 3. Recovery must be phase-routed

The recovery child MUST expose or causally infer these modes:

```text
PLANTED → PREPARE → SWING → TOUCHDOWN → RECAPTURE → RESTORE
```

Reward routing by mode is essential:

- **PLANTED:** retain posture and support margin; discourage gratuitous steps.
- **PREPARE:** permit COM motion, knee compliance, torso/hip momentum, and
  unloading.
- **SWING:** prioritize feasible capture placement, clearance, and
  non-crossing.
- **TOUCHDOWN:** require real contact, sufficient normal load, and low slip.
- **RECAPTURE:** reduce divergent motion and recover support margin.
- **RESTORE:** recover height, posture, stance, and the commanded task.

Height, equal-load, no-step, style, energy, pose, and action-rate costs MUST be
masked or subordinated whenever they oppose a necessary catch. This directly
addresses the observed failure where height/upright objectives made stepping
or knee compliance more expensive than falling.

### 4. “Point of no return” is capturability, not tilt

For an approximately constant COM height,

```text
omega = sqrt(g / h)
xi    = c_xy + c_dot_xy / omega
```

where `xi` is the divergent component/capture point. A step is necessary when
the predicted `xi`/CMP trajectory can no longer remain within the current
support region but can still intersect a reachable foothold region within the
available contact time, friction, and actuator limits.

The classifier must therefore consider:

- signed DCM/CMP margin relative to the current support polygon;
- COM velocity and height, not torso angle alone;
- support foot and phase;
- reachable foothold region and time-to-contact;
- friction/contact validity and actuator headroom;
- event direction, magnitude, application height, and duration when these are
  legitimately observable.

A fixed torso-angle trigger will be early for slow recoverable lean and late
for small-angle/high-velocity disturbances. Once height varies, the fixed-height
capture-point approximation must be replaced or augmented with VHIP/ICI-style
state.

### 5. Learned children precede a learned selector

Standing/gait and recovery children must each pass deterministic actor-only and
manual-viewer gates before a selector is trained. MPC, WBC, IK, CPG torque,
scripted footholds, teacher action mixing, or other sidecars may provide
diagnostics, references, demonstrations, or critic-only truth. They cannot
contribute body actions during authoritative learned-actor evaluation.

## Stage-specific directives

### S — learned standing

Keep upper-torso orientation/rate, physically loaded torso height, real foot
contacts/loads, support-relative COM state, short causal history, and the exact
loaded reset. Disable commands, pushes, CPG, release, terrain, and trajectory
objectives. Reject knee fold, torso arch, slide, delayed fall, or hidden
stabilization even if population survival looks good.

### T0a — reciprocal whole-foot transfer

Observe the declared left/right load target, measured target error, stance
identity, contact/load state, support geometry, upper-torso state, and causal
history. Reward measured load-target progress and safe recoverability, not
phase progression alone. Both feet remain planted. The current exact-zero
suffix, inherited-policy freeze, independently accumulated suffix moments, and
balanced realized gradients remain appropriate.

Advance only after repeated physical `left → right → left` transfer with
comparable amplitude, timing, validity, and response on both sides. A right-knee
collapse, slip-mediated unloading, frozen phase, or one-sided gradient dominance
is a rejection.

### T0b, C0, C1 — compliance and controlled height

Introduce small unloading-side knee compliance, then shallow bilateral height
reduction/return, then combine height transitions with reciprocal support.
Reward loaded torso-height tracking and successful return rather than raw knee
bend. Preserve torso and support-relative capturability. Use variable-height
capture features when height changes become material.

### T1, T2, T3-minimal — release and flat stepping

The accepting foot must prove support before the opposite foot receives release
credit. Add a small load-conditioned release, staged hip/knee swing, real
touchdown, and recapture before minimal steady commands. Reset bounce and double
support are never gait events. Promotion requires repeated bilateral lift and
touchdown cycles with comparable duty factors, clearances, timing, and work;
penalize crossing, self-contact, dragging, scuffing, and slip.

T3-minimal must sustain the repository's full flat-ground actor-only gate before
physical radial pushes are enabled.

### R0…R4 — radial impulse capture stepping

Train a separately declared recovery child from the last passing flat stepping
lineage. Begin below the target disturbance and expand only after every heading
and stance cohort passes. Report impulse and sustained force separately:

```text
J = m * delta_v
F = J / T
```

For the requested `delta_v = 0.5 m/s` envelope, record robot mass, impulse,
force profile, duration (`0.5–3 s`), application point/height, heading, support
foot, and phase. An event succeeds only with necessary preparation, physical
capture step, touchdown/load acceptance, recapture, restoration, and at least
10 seconds post-event survival. Zero-push anchors must not learn gratuitous
stepping.

Every exact heading must pass independently; a mean score cannot hide a failed
sector. Two adjacent deterministic checkpoints and the complete manual
actor-only path remain mandatory.

### A0…A5 and later stages

Separate instantaneous impulse, sustained-force, and commanded-velocity grids.
During `PREPARE…RECAPTURE`, survival/capture dominates; during
`PLANTED/RESTORE`, command tracking resumes. Require more than 20 seconds for
each authorized forward, backward, lateral, diagonal, and turning command with
comparable bilateral contacts and work.

Terrain, broad height variation, and get-up follow flat nominal gates. Get-up
uses a separate child with full collision geometry and staged
`RIGHTING→ROLL/KNEEL→RISING→STANDING` objectives; soft rather than hard symmetry
is appropriate because a settled fall may require an asymmetric maneuver.

## Immediate Stage334 audit questions

Before Stage334 can authorize T0b, answer from exact artifacts:

1. Do both chirality cohorts achieve repeated target load transfer rather than
   merely surviving or advancing phase?
2. Does the loaded-knee cost activate on true collapse, and does the terminal
   support gate prevent timeout exploitation?
3. Are model 24 and model 25 independently finite, actor-changing, and free of
   inherited-parameter/normalizer drift?
4. Do 64-environment, 20-second nominal evaluations show zero fall,
   non-finite, overlap, and support timeout for both candidates?
5. Does each leg remain below the declared loaded-knee threshold while
   maintaining contact, torso height/orientation, COM height, and support
   margin?
6. Does the complete manual actor-only viewer path reproduce the same behavior
   for at least 20 seconds with the checkpoint path and SHA visible?
7. Do genuine simulator GIFs honestly show both accepted and rejected
   actor-changing candidates, with provenance recorded?

Any “no” or missing evidence blocks advancement.

## Primary-source map

- **A — Mittal et al., ICRA 2024, symmetry in RL locomotion:**
  <https://arxiv.org/abs/2403.04359>. Warns against naive mirror PPO and strict
  equivariance under biased/neutral behavior.
- **A/B — Su et al., IROS 2024, symmetry-aware legged locomotion:**
  <https://arxiv.org/abs/2403.17320>. Documents staggered/slipping PPO gait and
  symmetry-aware improvements subject to plant assumptions.
- **A/B — Gait-conditioned humanoid locomotion, Humanoids 2025:**
  <https://ihcr.github.io/Gait-conditioned-humanoid-locomotion/>. Supports
  contact/phase-conditioned reward routing and staged curriculum.
- **B — Contact-conditioned locomotion:**
  <https://arxiv.org/abs/2408.00776>. Supports explicit desired contact state,
  location, and timing.
- **A/B — CP-MPC, IEEE T-RO 2025:**
  <https://doi.org/10.1109/TRO.2025.3567546>. Coordinates ankle/ZMP, hip angular
  momentum, foot placement, and step timing for capturability.
- **B — Dai and Ames, hybrid push recovery, 2025:**
  <https://arxiv.org/abs/2504.18698>. Supports coupled foothold, step-time, and
  ankle authority; it is diagnostic/model-based evidence rather than learned
  actor proof.
- **A — HuB, CoRL 2025:**
  <https://proceedings.mlr.press/v305/zhang25b.html>. Supports COM/contact/style
  routing and disturbance-aware humanoid balance, primarily quasi-static.
- **A — HumanUP, RSS 2025:**
  <https://www.roboticsproceedings.org/rss21/p063.html>. Supports diverse settled
  fall poses, full collision, discover/refine training, and soft symmetry.
- **A — HoST, RSS 2025:**
  <https://www.roboticsproceedings.org/rss21/p064.html>. Supports phase-specific
  critics/objectives for righting and rising; training assistance cannot count
  as unassisted evaluation.
- **B — Variable-height inverted-pendulum capturability:**
  <https://doi.org/10.1109/TRO.2019.2923971>. Establishes why fixed-height
  capture assumptions fail during height transitions.
- **B — Instantaneous Capture Input:**
  <https://doi.org/10.1109/LRA.2021.3097074>. Provides a practical
  variable-height balance representation.
- **B — Non-conflicting energy minimization, CoRL 2025:**
  <https://openreview.net/forum?id=kUA2ec94LI>. Supports preventing secondary
  energy gradients from degrading the primary task.
- **B — HWC-Loco, ICLR 2026:**
  <https://openreview.net/forum?id=3UE3Aatcjy>. Supports separately trained goal
  and recovery children before a later selector.
- **C — FAST, 2026:**
  <https://arxiv.org/abs/2602.11929>. Supports bounded residual adaptation and
  anti-forgetting, but is not direct capture-step evidence.

## Limitations and unresolved evidence

- The exact stage order, residual bound, history horizon, cohort mix, adjacent
  checkpoint count, and population size are local assurance choices, not
  universal constants from the literature.
- Most sim-to-real systems introduce randomization earlier. Delaying it here is
  justified by unresolved nominal-plant and bilateral behavior, not by a claim
  that randomization is unnecessary.
- Many push-recovery papers begin with an already functional walking policy;
  none establishes that physical pushes can safely repair a policy that cannot
  yet exchange support or step symmetrically.
- Arm participation is allowed, but it is not evidence of support transfer or
  capture.
- No modern source supports a universal fixed torso-angle point of no return,
  and no paper guarantees non-falling outside a measured assurance envelope.

## Relationship to existing directives

This audit refines rather than replaces:

- `20_DYNAMIC_CAPTURABILITY_AND_CATCH_STEP.md`;
- `22_CATCH_STEP_REWARD_AND_PERTURBATION_DIRECTIVE.md`;
- `23_2025_2026_PUSH_RECOVERY_LITERATURE_AND_REWARD_REVIEW.md`;
- `24_WHOLE_BODY_CONTROL_RADIAL_RECOVERY_TO_AMBULATION.md`;
- `25_STAGE333_T0A_WHOLE_BODY_RESEARCH_REGIMEN.md`.

Where this review conflicts with an older experiment note, the current
execution ledger and repository non-negotiables control. New evidence must be
recorded before changing the staged order.
