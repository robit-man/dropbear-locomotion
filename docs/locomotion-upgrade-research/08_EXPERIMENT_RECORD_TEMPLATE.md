# 08 — Experiment Record Template

Copy this file for every meaningful branch, ablation, or promotion candidate.

## Identity

```yaml
experiment_id:
date_started:
owner:
git_commit:
worktree_notes:
run_name:
parent_run:
parent_checkpoint:
coordinate_contract: legacy | canonical-v1
policy_architecture:
reference_version:
asset_path:
```

## Hypothesis

State one falsifiable claim:

> Example: replacing the absolute-value left-knee observation with a signed canonical coordinate will reduce left/right PD response error below 10%.

## Change set

List only deliberate changes:

- TBD
- TBD

Unchanged controls:

- TBD
- TBD

## Training configuration

```yaml
gpus:
environments_per_rank:
total_environments:
seed_by_rank:
command_distribution:
terrain_distribution:
domain_randomization:
rollout_steps:
learning_rate:
initial_action_std:
minimum_action_std:
entropy_coefficient:
mirror_method:
mirror_loss_coefficient:
reference_residual_scale:
reward_groups:
max_iterations:
save_interval:
```

## Preflight checks

- [ ] Canonical mapping test passed
- [ ] Mirror involution passed
- [ ] Mirrored PD response passed
- [ ] Paired physics rollout passed
- [ ] No terrain penetration at reset
- [ ] Observation/action dimensions verified
- [ ] Fresh optimizer confirmed when required
- [ ] All GPUs active
- [ ] Live telemetry schema verified

## Monitoring snapshots

| Iteration | Steps | Mean episode length | Timeout % | Bad orientation % | L knee amplitude | R knee amplitude | Bilateral progress | Decision |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| | | | | | | | | |

## Evaluation artifact

```yaml
evaluation_command:
evaluation_json:
plots_directory:
viewer_recording:
trial_count:
duration_s:
command_bins:
seed_count:
```

## Gate results

| Gate | Pass/fail | Evidence |
|---|---|---|
| Physics correctness | | |
| Non-falling | | |
| Bilateral knee cycle | | |
| Contact/support symmetry | | |
| Posture/trajectory | | |
| Foot safety | | |
| Mirrored commands | | |

## Results

Report observations, including negative evidence:

- TBD
- TBD

## Interpretation

Explain whether the hypothesis was supported, contradicted, or left unresolved.

## Decision

Choose one:

- Promote
- Continue unchanged to a defined step budget
- Branch with a named change
- Reject and preserve for evidence
- Invalid experiment

Justification:

> TBD

## Follow-up

- TBD
- TBD
