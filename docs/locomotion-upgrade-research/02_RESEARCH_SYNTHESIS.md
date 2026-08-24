# 02 — Research Synthesis

## Central finding

Recent humanoid-locomotion research converges on a layered solution:

1. Encode morphology and reflection correctly.
2. Use mirrored experience or symmetry-aware networks to prevent dominant-leg local optima.
3. Provide phase, contact, or motion-reference structure for natural periodic gait.
4. Separate task performance, survival, and motion style so their gradients do not interfere.
5. Add terrain-aware foot-placement guidance and dynamics robustness only after the base gait exists.

No reviewed method supports relying on terrain exposure alone to repair an already entrenched one-leg shuffle.

Source details and quality notes are in [09 — Sources and provenance](09_SOURCES_AND_PROVENANCE.md).

## Symmetry learning

### REF-001 — Symmetry augmentation versus mirror loss

Mittal et al. studied mirror loss and symmetry-based data augmentation for on-policy robotics. Their most relevant findings are:

- Symmetry augmentation produced faster convergence and better task behavior than mirror-loss optimization in their experiments.
- A large mirror-loss weight can impede task learning because the symmetry and reward gradients compete.
- Naive augmentation can be unstable if mirrored samples are treated with incorrect on-policy probability ratios.
- Initialization matters: a strongly asymmetric initial policy weakens the assumptions behind mirrored augmentation.
- A small mirror loss can help an asymmetric initialization, but did not recover the performance of a suitably initialized policy.

Dropbear implication: the existing asymmetric checkpoint is a poor starting point for “pure” mirrored augmentation. A fresh student or explicit mirrored distillation is better founded.

### REF-002 and REF-003 — Strict equivariance

Su et al. and Nie et al. embed reflection structure into actor/critic networks. The later Unitree G1 work reports:

- A strictly equivariant actor emits mirrored actions for mirrored observations by construction.
- An invariant critic assigns equal value to mirrored states.
- Soft regularization can improve spatial symmetry while still permitting different temporal motion styles across legs.
- Strict equivariance substantially improved velocity tracking and bilateral coordination in simulation and hardware tests.

Dropbear implication: a strict equivariant student is the preferred flat-ground symmetry repair if the physical coordinate transform is correct.

Important caveat: strict symmetry can make neutral-state gait initiation ambiguous. A correctly transformed gait phase or another explicit mode signal must break the tie between “left first” and “right first.”

## Periodic and natural gait structure

### REF-004 — Reference plus residual control

HiLo decomposes target action into:

```text
target action = reference pose + learned residual
```

This gives the policy a natural gait skeleton while retaining feedback recovery. The work also uses action-delay randomization and a distributional value function to improve robustness.

Dropbear implication: use a bounded residual around a certified gait reference instead of asking PPO to generate the full gait and balance strategy simultaneously.

### REF-005 — Generative motion prior

The Generative Motion Prior approach uses retargeted motion data to train a frozen online reference generator. It guides:

- Joint angles
- Keypoint positions
- Base velocities
- Base height

Dropbear implication: a learned prior is an expansion path after a small deterministic reference generator works. It is not necessary for the first repair branch.

### REF-006 — Model-based periodic gait planner

Periodic Bipedal Gait Learning combines an H-LIP-style gait planner with reward composition. It supplies periodic joint trajectories generated from simplified dynamics.

Dropbear implication: if motion capture or retargeting is unavailable, a dynamics-based or hand-authored periodic template can still provide the missing left/right cycle.

### REF-007 — Minimal parametric reference gait

PRIOR constructs a continuous reference space from a small number of stable gait cycles:

- Segment a clean periodic cycle using foot contacts.
- Smooth joint sequences.
- Normalize phase.
- Interpolate gait period and joint trajectory by commanded velocity.
- Reward joint pose, joint-motion trend, velocity, and ankle tracking.

It then applies a performance-based terrain curriculum.

Dropbear implication: this is the most directly implementable reference design for the current Isaac Lab stack.

## Contact and foothold structure

### REF-011 — Contact-conditioned policies

Contact-conditioned locomotion represents goals through future contact locations and timings rather than velocity alone. The study reports better multi-gait robustness and out-of-distribution behavior than velocity/gait-only conditioning.

Dropbear implication: retain the velocity interface for user control, but provide the low-level policy with phase/contact targets or a contact plan.

### REF-008 — Predictive foothold guidance

SSR predicts where each swing foot will next contact, estimates the supported fraction of the sole before touchdown, and converts a sparse contact-time failure into a dense swing-phase learning signal. It combines:

- Predicted foothold support
- Equivariant latent-space symmetry augmentation
- Terrain-specific motion-style discriminators
- Multiple critics for separate reward groups

Its symmetry ablation reports fixed lead-leg dominance and directional drift when symmetry learning is removed.

Dropbear implication: predictive foothold support is a strong later replacement for rewards that discover bad box contacts only after touchdown.

## Reward routing and value decomposition

### REF-010 — Gait-conditioned curriculum and reward routing

The gait-conditioned Unitree G1 framework:

- Uses a recurrent policy with sine/cosine phase.
- Activates different rewards for walking, standing, running, and transitions.
- Progressively expands gait complexity and speed.
- Adds human-inspired contact, clearance, knee-support, push-off, and momentum terms.

Its ablation reports mean episode length of 972.6 with curriculum and routing, 31.26 without curriculum, and 11.59 when conflicting gait rewards are all active.

Dropbear implication: avoid simultaneously optimizing stand-still, walking, obstacle, and recovery objectives. Route or stage them.

## Dynamics and disturbance robustness

### REF-009 — Adversarial dynamics priors

ADP regularizes short temporal windows containing:

- Center-of-mass motion
- Centroidal angular momentum
- Foot contact forces
- Contact state
- Velocity command and tracking error

The paper reports 91.4% direction-averaged push-recovery success, compared with 73.4% for an adversarial kinematic motion-prior baseline, and faster recovery.

Dropbear implication: after a natural flat gait exists, dynamics-prior regularization is a promising route for lateral-force robustness without forcing a particular joint pose during recovery.

## Emerging direction

### REF-012 — Reusable hybrid motion priors

A 2026-07-27 preprint distills a motion-imitation expert into a frozen proprioceptive encoder, residual vector-quantized codebook, and action decoder. Downstream policies select codebook entries for velocity tracking, navigation, and fall-recovery tasks.

Dropbear implication: a reusable locomotion adapter/codebook could eventually separate “how Dropbear moves” from “what task it performs.” Because this source was one day old at the research cutoff, it should inform long-term architecture rather than the immediate repair.

## Consensus translated into project decisions

| Research consensus | Dropbear decision |
|---|---|
| Soft reward symmetry can preserve unequal leg styles | Prefer structural equivariance or mirrored student training |
| Asymmetric initialization complicates augmentation | Do not carry the old optimizer into the new student |
| Periodic/contact priors improve gait acquisition | Add a velocity-conditioned reference generator |
| Reward groups can interfere catastrophically | Separate or route survival, tracking, and style objectives |
| Terrain reward is sparse before touchdown | Add predictive foothold support before advanced obstacles |
| Dynamics features improve push recovery | Add dynamics-prior work after gait convergence |

## Open research questions

1. Can Dropbear’s detailed linkage be represented by a clean 14-action mirrored policy without loss of relevant state?
2. Does a strict equivariant MLP suffice, or does the policy require a recurrent equivariant encoder?
3. Can a single hand-authored half-cycle, mirrored into the other half, seed a natural gait?
4. Is the current torque asymmetry caused mainly by coordinate saturation or by physical linkage authority?
5. Should contact-plan conditioning remain internal, or become part of the user command interface?
6. When terrain begins, is a learned foothold predictor necessary immediately, or can a deterministic support-overlap preview provide the first dense signal?
