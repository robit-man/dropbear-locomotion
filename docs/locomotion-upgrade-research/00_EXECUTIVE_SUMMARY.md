# 00 — Executive Summary

## Decision

The next locomotion branch must begin with **bilateral coordinate and physics certification**, followed by a **symmetry-aware student policy** trained around a **velocity-conditioned periodic gait reference**. Reward-only continuation from the current asymmetric parent is not the primary plan.

The evidence supports this order:

1. The current asset and observation path do not expose a clean, one-to-one mirrored knee coordinate.
2. The current policy is warm-started from a strongly asymmetric behavior.
3. Mirrored augmentation and a mirror loss are already enabled, yet the physical knee population remains asymmetric.
4. Current research consistently favors structural symmetry, mirrored experience, or explicit motion priors over increasingly elaborate isolated gait rewards.
5. Terrain can expand an existing gait, but is an unreliable way to create a missing bilateral cycle.

## Dated baseline

- Run observed: `stage69a_three_a100_flat_bilateral_repair`
- Parent checkpoint: `model_12250.pt` from `stage68z_safe_symmetry_baseline`
- Training configuration: three A100s, 768 environments per rank, 2,304 total environments, approximately 7,500 simulation steps/s

At iteration 12382:

- Mean episode length: approximately 97 steps
- Timeout terminations: 1.44%
- Bad-orientation terminations: 98.56%
- Bilateral step progress reward: 0.0088
- Mean symmetry loss: 1.7673
- Flat-ground command: `vx=0.20 m/s`, `vy=0`, `yaw=0`

A later check at iteration 12462 confirmed that this was not merely an early
rolling-statistic artifact:

- Total steps: 11,778,048
- Mean episode length: approximately 115 steps
- Timeout terminations: 1.39%
- Bad-orientation terminations: 98.61%
- Bilateral step progress reward: 0.0184
- Mean symmetry loss: 1.7528

At the later check, live population telemetry remained strongly asymmetric:

- Left knee position mean: 0.0234/0.0232 rad across the two phase cohorts
- Right knee position mean: 0.3038/0.2657 rad
- Left knee target mean: 1.0544/1.1213
- Right knee target mean: -0.2127/-0.1193
- Left absolute effort mean: 205.3/215.0
- Right absolute effort mean: 127.2/117.6

A selected lane did move its left knee through about 0.321 rad and its right through about 0.456 rad over a short sample, so the left knee is not literally frozen. The population result is nevertheless a persistent one-leg local optimum: the left knee has almost no phase-dependent mean flexion, the right knee carries the visible cycle, and survival is poor.

**Promotion decision:** reject the current run as a converged symmetric policy. Preserve its checkpoints and metrics as experimental evidence.

## Upgrade priorities

### P0 — Correctness prerequisites

1. Replace any non-invertible knee observation such as `abs(q)` with a signed, one-to-one anatomical coordinate.
2. Ensure left and right knees expose equivalent anatomical flexion ranges, defaults, action scales, PD semantics, and observation semantics.
3. Validate the mirror transform as an involution: applying it twice must return the original observation and action.
4. Validate mirrored physics rollouts, not just mirrored tensors.

### P1 — Symmetric gait acquisition

1. Train a fresh or distilled symmetry-aware student rather than loading the old optimizer state.
2. Prefer a strictly mirror-equivariant actor and mirror-invariant critic for the flat symmetric gait stage.
3. If strict equivariance is not immediately practical, use correctly weighted mirrored trajectory augmentation with a small auxiliary mirror loss.
4. Include a sine/cosine phase signal whose mirror transform advances the gait by half a cycle.
5. Use recurrent state or a short proprioceptive history so contact and support transitions are observable.

### P1 — Natural gait guidance

1. Construct a minimal reference library containing stand and stable walking cycles.
2. Derive one side from the other through the certified mirror operator when possible.
3. Condition gait period and trajectory on commanded velocity.
4. Output joint pose, joint-motion trend, expected contacts, foot trajectories, and base targets.
5. Use the reference as an open-loop nominal action and let PPO learn bounded residual corrections.

### P2 — Reward and value structure

1. Separate survival/balance, command tracking, and gait/style objectives into independently normalized advantage groups or multiple critics.
2. Reward correct contact phase, supported swing release, foot clearance, step progression, and safe foot spacing.
3. Penalize slip, impact, self-interaction, orientation error, and excessive residual angular momentum.
4. Reward knee flexion only during swing and knee support only during stance. Do not reward unconditional bending.

### P3 — Environment expansion

1. Pass flat-ground gates first.
2. Expand speed and direction with balanced command sampling.
3. Add small unevenness, then discrete boxes, then stairs.
4. Add predictive foothold support guidance before serious box/stair training.
5. Add push and dynamics robustness only after the gait remains symmetric without perturbations.

## What not to do

- Do not treat a nonzero “alternating knees” reward as proof of physical bilateral cycling.
- Do not add more terrain to force the left knee to bend before coordinate symmetry is certified.
- Do not make the left knee follow a hard-coded pose while it remains load bearing.
- Do not use viewer playback as the only source of policy-selection evidence.
- Do not promote a checkpoint while orientation falls dominate terminations.
- Do not copy optimizer moments from the asymmetric parent into the new student.
- Do not assume a naive left/right tensor swap is valid for mirrored USD joint axes.

## Definition of success

A flat-ground policy is ready for environment expansion only when:

- Both knees repeatedly cycle with comparable amplitude.
- Left and right support/contact durations are comparable over long horizons.
- The feet alternate in a true step-through cycle rather than a step-to shuffle.
- The torso has no persistent lateral lean.
- The robot completes 20-second evaluation trials without falling at the required success rate.
- Symmetric commands produce symmetric outcomes.
- Foot geometry does not overlap or phase through itself or the terrain.

The exact evaluation protocol is defined in [06 — Evaluation and promotion gates](06_EVALUATION_AND_PROMOTION_GATES.md).
