# 01 — Local Findings

## Scope

This document records repository and run observations made on 2026-07-28. It distinguishes facts observed in the current stack from hypotheses that still require experiments.

## Relevant implementation paths

| Area | Path |
|---|---|
| Robot articulation and default state | `dropbear_walk/isaaclab_asset/dropbear.py` |
| Current knee range layer | `dropbear_walk/isaaclab_asset/dropbear_knee_range_fix.usda` |
| Experimental left-knee layers | `dropbear_walk/isaaclab_asset/dropbear_left_knee_*` |
| Canonicalized joint observations | `dropbear_walk/mdp/observations.py` |
| Left/right tensor transforms | `dropbear_walk/mdp/symmetry.py` |
| Phase generation and balanced resets | `dropbear_walk/mdp/gait_phase.py` |
| Phase-aware action experiments | `dropbear_walk/mdp/gait_actions.py` |
| Rewards and term registration | `dropbear_walk/mdp/rewards.py`, `dropbear_walk/velocity_env_cfg.py` |
| PPO symmetry configuration | `dropbear_walk/agents/rsl_rl_ppo_cfg.py` |
| Current flat repair launcher | `scripts/train_stage68_flat_gait_repair.sh` |
| Distributed base launcher | `scripts/train_stage67m_obstacle_catch_recovery.sh` |
| Live state bridge | `dropbear_walk/live_training_bridge.py` |

## Finding L1 — Physical knee limits are not anatomically equivalent

The default asset path selects `dropbear_knee_range_fix.usda`. That layer currently gives:

- Left knee: `[-30°, +30°]`
- Right knee: `[0°, +30°]`

Comments in the asset explain that the mirrored left linkage flexes through the negative generalized coordinate, whereas the right flexes through the positive coordinate. This is acceptable only if every downstream interface consistently maps both physical coordinates into one anatomical coordinate. The present stack does not yet satisfy that requirement.

Impact:

- The physical MDP is not invariant under the current naive knee swap.
- A policy may learn different limits, target signs, and saturation behavior for the two legs.
- A mirror loss can penalize outputs that cannot produce mirrored physical motion.

Confidence: **high**, directly observed in the selected USD layer.

## Finding L2 — The left-knee observation is non-invertible

`chirality_corrected_joint_pos_rel` in `dropbear_walk/mdp/observations.py` uses the absolute value of the left physical knee position. Therefore positive and negative physical configurations can map to the same policy observation.

This creates state aliasing:

```text
q_left = +x  ─┐
              ├─> q_canonical = |x|
q_left = -x  ─┘
```

The policy cannot infer from this observation alone which side of physical zero the linkage occupies. Joint velocity handling changes direction based on physical position, but the position channel itself remains ambiguous.

Required correction:

```text
q_canonical = s_joint * (q_physical - q_default_physical)
```

where `s_joint` is fixed by the audited joint axis. This is signed and one-to-one over the usable range.

Confidence: **high**, directly observed in the observation function.

## Finding L3 — The mirror transform assumes stronger symmetry than the asset provides

`dropbear_walk/mdp/symmetry.py` swaps the left and right knees while retaining the numeric sign for both. That is valid only if the two policy-facing knee coordinates already share identical anatomical sign conventions, defaults, limits, and action semantics.

The current physical limits and observation alias violate that assumption. The mirror transformation is internally organized and supports joint-name-based ordering, but its underlying knee-coordinate contract is not yet physically certified.

Confidence: **high** for the mismatch; the correct sign must be confirmed by a physics audit rather than comments alone.

## Finding L4 — Symmetry learning is already active

The current distributed launcher enables:

- Symmetry data augmentation
- Mirror loss with coefficient `0.01`
- Policy mirror projection with strength `0.15`
- Balanced gait-phase resets
- Multiple bilateral gait rewards

The policy is therefore not failing because symmetry was entirely omitted. The failure is occurring despite soft symmetry mechanisms.

This supports two interpretations:

1. The symmetry transform does not correspond to mirrored physical dynamics.
2. The asymmetric warm start is too entrenched for the current soft constraints and optimization scale.

Confidence: **high**.

## Finding L5 — Physical behavior and reward values disagree

The current run produces nonzero rewards for:

- `alternating_knees`
- `alternating_step_through`
- `supported_swing_release`
- `gait`

Yet population telemetry shows nearly phase-independent left-knee mean position and strongly phase-dependent right-knee position. A selected robot occasionally bends the left knee, but this is not representative of stable population behavior.

Conclusion: scalar reward terms are insufficient as confirmation metrics. The evaluator must measure physical trajectories directly.

Confidence: **high**.

## Finding L6 — The current branch has not achieved survival

At iteration 12382, approximately 98.56% of recorded terminations were due to bad orientation, only 1.44% were timeouts, and mean episode length was approximately 97 steps. A later check at iteration 12462 still showed 98.61% bad-orientation terminations, 1.39% timeouts, and mean episode length of approximately 115 steps. Earlier transient peaks around 120–126 steps therefore did not constitute a stable change in the failure distribution.

Conclusion: the run has not reached a stable basin and must not be promoted as a valid bilateral checkpoint.

Confidence: **high**, based on live training output.

## Ranked failure hypotheses

| Rank | Hypothesis | Confidence | Disproof experiment |
|---|---|---:|---|
| 1 | Knee coordinate/axis/limit semantics violate bilateral symmetry | High | Certified mirrored PD and passive rollout tests |
| 2 | Asymmetric checkpoint initialization dominates soft symmetry optimization | High | Fresh symmetric student or mirrored distillation ablation |
| 3 | Reward and value scales interfere, allowing proxy reward without survival | Moderate-high | Separate critics/advantages and compare physical metrics |
| 4 | Short feed-forward state is insufficient for reliable support transitions | Moderate | GRU/history ablation under identical physics |
| 5 | The left actuator lacks physical authority | Moderate-low | Equal target-step response and torque/velocity audit |
| 6 | More terrain alone will induce the missing gait cycle | Low | Not recommended until hypotheses 1–4 are resolved |

## Required local tests

The next implementation must add automated or scripted checks for:

1. **Mirror involution:** `M(M(x)) ≈ x` for observations, actions, references, contacts, and commands.
2. **Canonical bijection:** distinct valid physical knee positions remain distinct after encoding.
3. **PD target equivalence:** equal canonical flexion targets produce anatomically equivalent left/right movement.
4. **Passive symmetry:** mirrored reset states under zero residual action evolve as mirrored trajectories.
5. **Contact symmetry:** equivalent mirrored foot contacts yield equivalent force and termination behavior.
6. **Limit symmetry:** canonical lower/upper limits and default offsets match.
7. **Reset symmetry:** each leg leads approximately half of reset episodes.

Until these pass, PPO results cannot be interpreted as a clean test of symmetry learning.
