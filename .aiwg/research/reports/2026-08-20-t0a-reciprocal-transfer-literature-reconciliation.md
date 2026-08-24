# T0a reciprocal-transfer literature reconciliation

- Completed: 2026-08-20
- Question: Is planted left/right weight-transfer oscillation a sound bridge
  from standing to stepping, or should Dropbear change course?
- Local evidence cutoff: rejected Stage338 attempt 1
- Literature cutoff: 2026-08-20
- Decision: retain T0a with support-relative, contact-causal refinements

## Executive decision

The current intuition is broadly correct.  A slow, bilateral, planted
weight-transfer stage is a defensible way to acquire ankle/hip/torso authority
and prove that either leg can accept load before a foot is released.  It is a
training scaffold, not a walking controller and not evidence of push recovery.

The target must not remain the geometric center of the two-foot support
polygon.  During each half-cycle it must move from double-support center toward
the intended support sole.  Promotion must be based on measured continuous
load acceptance, support-relative COM position and velocity, CoP/ZMP-relative
error, torso/height safety, and mirrored physical outcomes.  Phase or visual
sway alone receives no credit.

## What the evidence supports

### 1. Transfer is a useful prerequisite, but walking stability is hybrid

Reimann and Bruijn model walking as a step-to-step feedback system in which
stance-relative COM position and velocity determine the next foot placement.
The stable feedback region depends on cadence.  Their result supports using
COM position *and velocity*, contact phase, and a two-step return map once a
walking orbit exists.  It does not support copying human gains into Dropbear or
keeping COM inside the current support polygon throughout walking.

Evidence grade: **moderate**, because the analytic model uses a point mass,
fixed height and step time, point contact, and instantaneous foot placement.

Primary sources:

- [The condition for dynamic stability in humans walking with feedback
  control](https://doi.org/10.1371/journal.pcbi.1011861)
- [Original 2023 preprint](https://doi.org/10.1101/2023.04.18.537405)

### 2. Dynamic support feedback should be relative to the active contacts

DBHL uses the relationship between ZMP/ZML and the current support region as a
dynamic-balance objective.  Its ablation reports better narrow-terrain
stability with the ZMP reward, and its qualitative push test applies a lateral
velocity change of 0.6 m/s.  It also uses whole-body angular-momentum
regularization, symmetry regularization, physical randomization, and active
upper limbs.

For T0a, the relevant lesson is to move the desired pressure/dynamic-balance
target toward the selected support foot as that foot accepts load.  Rewarding
the static two-foot centroid throughout the half-cycle would oppose the
transfer we are trying to learn.

Evidence grade: **moderate** for the reward structure and **low** for direct
Dropbear parameter transfer.  The paper uses a different robot and a broad
end-to-end curriculum.

Primary source:

- [Humanoid Whole-Body Locomotion on Narrow Terrain via Dynamic Balance and
  Reinforcement Learning](https://arxiv.org/abs/2502.17219)

### 3. Contact mode and timing are better gait interfaces than velocity alone

Contact-conditioned locomotion explicitly conditions the policy on contact
locations and timings, and reports better robustness/performance than a
velocity-only condition in its simulated biped experiments.  This supports
the Dropbear order: prove accepting-foot support, then permit opposite-foot
release, then learn touchdown and full swing.  It also supports exposing the
measured target/error and contact state to the policy instead of hiding them in
reward logic.

Evidence grade: **moderate** for the contact interface; the work clones an MPC
expert and therefore does not directly validate teacher-free PPO acquisition.

Primary source:

- [Contact-conditioned learning of locomotion
  policies](https://arxiv.org/abs/2408.00776)

### 4. Reward routing is needed to avoid contradictory objectives

Gait-conditioned multi-phase RL masks mode-specific rewards so standing,
walking, running, and transitions do not optimize incompatible terms at the
same time.  Its recurrent actor uses temporal state, phase, and gait identity.
For Dropbear, the direct consequence is separate physical modes and reward
masks for planted transfer, release, swing, touchdown, recapture, and restore.
Height, equal-load, no-step, style, and energy terms must not suppress a
required release/catch action in later modes.

Evidence grade: **moderate** for reward routing and temporal context, but
**low** for Dropbear's exact stage order.  The paper's own curriculum begins
with walking, so it is not direct evidence that its order should be copied.

Primary source:

- [Gait-Conditioned Reinforcement Learning with Multi-Phase Curriculum for
  Humanoid Locomotion](https://arxiv.org/abs/2505.20619)

### 5. Symmetry must be physical, not merely cosmetic

Symmetry-aware RL improves sample efficiency and gait quality when the MDP's
transition, reset distribution, and rewards obey the same group symmetry.
HUGWBC also reports symmetry loss and intervention training for versatile
whole-body locomotion and evaluates disturbance tolerance in eight directions.

Dropbear's corrected closed-chain plant has measured chiral behavior, so hard
equivariance is not yet justified.  Use explicit left/right transforms,
balanced real cohorts, per-side gradient accounting, and outcome symmetry.
Only introduce a strict equivariant suffix after reset, reward, contact, and
transition symmetry are directly demonstrated.

Evidence grade: **high** for the conditional mathematical statement and
**moderate** for soft/outcome symmetry in locomotion; **low** for assuming the
Dropbear plant is exactly symmetric.

Primary sources:

- [Leveraging Symmetry in RL-based Legged Locomotion
  Control](https://arxiv.org/abs/2403.17320)
- [A Unified and General Humanoid Whole-Body Controller for Versatile
  Locomotion](https://arxiv.org/abs/2502.03206)

### 6. Later capture recovery needs footstep region and timing adaptation

Push-recovery work based on DCM and whole-body control shows that large
disturbances require adapting both footstep location and timing.  Its
evaluation stratifies push direction and gait phase, and it explicitly notes
that an ankle strategy can handle small disturbances while larger ones require
stepping.  This supports a future phase-routed
`PLANTED -> PREPARE -> SWING -> TOUCHDOWN -> RECAPTURE -> RESTORE` recovery
policy rather than a fixed torso-tilt trigger.

Evidence grade: **moderate** for the hybrid architecture and evaluation
dimensions; **low** for direct transfer because the method relies on DCM/QP
planning and an inverse-dynamics WBC.

Primary source:

- [Enhancing Model-Based Step Adaptation for Push Recovery through
  Reinforcement Learning of Step Timing and
  Region](https://arxiv.org/abs/2411.01000)

## Required T0a formulation

Retain the following:

1. Both physical feet remain planted; no foot release, swing, push, velocity
   command, terrain, or hidden controller is active.
2. A slow, ramped alternating support target requests left acceptance and
   right acceptance in balanced reset cohorts.
3. The actor observes the target, target error, per-foot physical load, CoP or
   pressure-center state, support-relative COM position and velocity, corrected
   upper-torso orientation/rate, and loaded torso height.
4. Ankles, hips, torso, and arms may redirect pressure and angular momentum.
   T0a keeps knee action rows frozen so success cannot be manufactured by knee
   collapse.
5. A half-cycle advances only after valid total load and a continuous,
   direction-correct accepting-foot dwell.  Double support or a frozen clock
   cannot count as transfer.
6. Left and right acceptance, dwell, target error, torso/height safety, action
   magnitude, gradient mass, and failure sector are reported separately.

## Adjustments to the current approach

- Replace any persistent COM-centroid target with a phase-dependent corridor:
  double-support center at handoff, then a bounded migration toward the target
  sole, while retaining a support-margin safety floor.
- Keep equal-load reward only near neutral handoff.  Mask or reverse it during
  intentional transfer.
- Do not reward the oscillator phase itself.  Phase supplies a target; physical
  load acceptance supplies the evidence.
- Add COM velocity and target-error history to causal credit assignment; do not
  infer success from a single frame.
- Do not loosen the knee freeze or introduce foot clearance until both legs
  repeatedly carry the required load without torso/height collapse.
- Preserve the 0.1-rad architectural action cap for now.  Stage338 showed a
  measured optimizer-step problem, not cap saturation.

## Local Stage339 engineering inference

The literature does not select an optimizer learning rate.  Stage338's first
named actor update actually comprised 20 optimizer minibatch steps and moved
the two new banks by L2 `0.1490/0.1396`, followed by physical/value-loss
divergence.  The next sibling should therefore restart from the immutable
exact-zero source, keep the same T0a objectives and action cap, perform one
actor update at 20x lower actor LR, and abort before checkpoint acceptance if
the bank-delta or physical gates are exceeded.  This is a local trust-region
repair, not a claim derived from any cited paper.

## Gate consequence

The supported curriculum remains:

```text
S -> T0a planted transfer -> T0b planted knee compliance
  -> C0/C1 controlled height -> T1 load-conditioned release
  -> T2 touchdown -> T3 minimal bilateral stepping
  -> R0..R4 radial physical push recovery
  -> A0..A5 sustained radial ambulation
```

The literature strengthens this sequence; it does not authorize skipping it.
No reviewed source guarantees convergence or hardware safety for Dropbear.

## Non-authority

This report authorizes no CUDA run, checkpoint construction, PPO continuation,
phase advance, promotion, publication, or README achievement claim.  Those
actions require their own SHA-bound design, tests, broker protocol, simulator
evidence, adjacent deterministic evaluation, genuine GIF, and actor-only
manual gate recorded in the execution ledger.
