# Stage 70A — canonical-v1 reference/residual smoke

## Identity

```yaml
experiment_id: stage70a-canv1-mirrorproj-ref020-smoke
date_started: 2026-07-28
owner: roko / Codex
git_commit: 446ad92f117e4fca73c4bf2c9a564252f42a699d
worktree_notes: dirty pre-existing research/training worktree; exact diff preserved
run_name: stage70a_canv1_mirrorproj_ref020_smoke
parent_run: none
parent_checkpoint: none
coordinate_contract: canonical-v1
policy_architecture: fresh MLP, exact actor mirror projection plus mirrored PPO augmentation
reference_version: reference_gait.py canonical-v1 initial 0.20 m/s cycle
asset_path: dropbear_walk/isaaclab_asset/dropbear_canonical_v1.usda
```

## Hypothesis

> A fresh symmetry-projected residual policy on the certified bilateral
> open-tree asset will improve first-episode survival while retaining physical
> knee-amplitude ratio above 0.80.

## Change set

- Replaced aliased/absolute knee coordinates with signed bijective
  canonical-v1 coordinates.
- Removed identical excluded four-bar closure edges bilaterally.
- Added a half-cycle periodic reference and bounded residual action.
- Added exact mirror projection, mirrored PPO samples, and a small mirror loss.

Unchanged controls:

- Flat plane and fixed 0.20 m/s forward command.
- 200 Hz physics / 50 Hz policy and existing primary actuator gains.

## Training configuration

```yaml
gpus: [A100:0]
environments_per_rank: 128
total_environments: 128
seed_by_rank: [70]
command_distribution: fixed [0.20, 0.0, 0.0]
terrain_distribution: flat plane only
domain_randomization: disabled
rollout_steps: 48
learning_rate: 3.0e-4
initial_action_std: 0.20
minimum_action_std: not forced
entropy_coefficient: 0.005
mirror_method: exact projection + augmentation
mirror_loss_coefficient: 0.01
reference_residual_scale: 0.12
reward_groups: survival, tracking, reference gait, contact, foot safety
max_iterations: 300
save_interval: 25
```

## Preflight checks

- [x] Canonical mapping test passed
- [x] Mirror/reference involution passed
- [x] Mirrored PD response passed
- [x] Paired zero-gravity physics rollout passed
- [x] No terrain penetration observed at reset
- [x] Observation/action dimensions verified (67 actor / 84 critic / 14 action)
- [x] Fresh optimizer confirmed
- [ ] All GPUs active (not applicable until post-smoke distributed promotion)
- [x] Live telemetry schema enabled

Physics evidence:

- `evaluation/stage70a_canonical_v1_physics_audit.json`
- response error `0.00134`
- equal settling steps `27 / 27`
- paired release error `0.00388 rad`
- distal-foot response error `0.0472`

Reference-only negative control:

- `evaluation/stage70a_reference_open_loop_smoke.json`
- bilateral knee amplitudes `0.271 / 0.249 rad`, ratio `0.919`
- zero foot overlap
- 0% 20-second survival; residual balance learning is required

## Monitoring snapshots

| Iteration | Steps | Mean episode length | Timeout % | Bad orientation % | L knee amplitude | R knee amplitude | Bilateral progress | Decision |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0 | pending | pending | pending | pending | pending | pending | start bounded smoke |
| 25 | 159,744 | 34.1 steps / 0.68 s | 0% | 100% | pending | pending | 0 | continue only to confirm trend |
| 220 | 1,357,824 | 33.8 steps / 0.68 s | 0% | 100% | invalid eval | invalid eval | 0 | stop and reject |

## Evaluation artifact

```yaml
evaluation_command: deterministic model_25, 32 episodes x 5 seconds, nominal flat physics
evaluation_json: evaluation/stage70a_model25_ref020_32x5s.json
plots_directory: pending
viewer_recording: pending
trial_count: 32
duration_s: 5
command_bins: [0.20 m/s forward]
seed_count: 1 reset batch
```

## Gate results

| Gate | Pass/fail | Evidence |
|---|---|---|
| Physics correctness | pass | canonical-v1 physics audit |
| Load-bearing physics | **fail** | free-root states become non-finite |
| Non-falling | **fail** | 100% bad-orientation resets through iteration 220 |
| Bilateral knee cycle | invalid | deterministic metrics are non-finite |
| Contact/support symmetry | invalid | deterministic metrics are non-finite |
| Posture/trajectory | **fail** | mean episode length remains 0.68 s |
| Foot safety | pending | checkpoint evaluation |
| Mirrored commands | pending | checkpoint evaluation |

## Results

- The branch was manually stopped after iteration 220; it did not use the
  remaining 80-iteration budget.
- Mean episode length was flat: 34.1 steps near iteration 25 and 33.8 steps at
  iteration 220.
- `bad_orientation` remained 1.0 and timeout remained 0.0 throughout the
  observed learning window.
- The model-25 deterministic screen initially appeared to report 100% timeout,
  but 79 physical/policy metrics were NaN, including action, return, root
  velocity, torso roll, knee range, and foot geometry. This is an invalid
  numerical rollout, not survival.
- Actor, critic, and optimizer checkpoint tensors are finite. The non-finite
  values arise during the load-bearing simulation/observation rollout.

## Interpretation

The coordinate/actuator defect is resolved in the isolated bilateral audit,
but that audit was insufficient: the open-tree asset is not a numerically
valid load-bearing mechanism under gravity. Reward shaping cannot repair a
physics graph that falls in 0.68 seconds and later enters a non-finite state.
The previous timeout result was a false positive because NaN comparisons do
not trigger geometric termination conditions.

## Decision

- **Reject and preserve** this branch at iteration 220.
- Do not resume it, promote it to three A100s, or treat any checkpoint as a
  gait candidate.

Justification:

> Gate 0 requires valid load-bearing physics and the directive explicitly
> rejects non-finite results. The learning curve showed no survival trend, so
> spending the remaining budget would not provide useful evidence.

## Follow-up

- Add a non-finite articulation-state termination and standards-compliant
  evaluator validity fields.
- Add gravity/load-bearing survival to the mechanical preflight; the
  zero-gravity paired-response audit is necessary but not sufficient.
- Repair the bilateral closed-chain load paths before another PPO smoke.
- Re-run 128 environments first. Promote only after finite metrics and a
  positive survival trend.
