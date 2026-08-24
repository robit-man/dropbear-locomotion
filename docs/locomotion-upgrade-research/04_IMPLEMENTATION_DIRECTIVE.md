# 04 — Implementation Directive

## Outcome

Produce a new, independently evaluable flat-ground locomotion branch with correct bilateral physics semantics, a symmetry-aware student, a periodic reference gait, and automatic promotion gates.

## Workstream A — Freeze evidence and protect compatibility

1. Preserve the current Stage 69 run, checkpoints, launcher, and event logs.
2. Record the exact parent checkpoint and code commit used by every new experiment.
3. Treat existing checkpoints as legacy-coordinate policies.
4. Do not silently load a legacy checkpoint into the corrected coordinate interface.
5. If a legacy policy is used as a teacher, place all coordinate adaptation at an explicit boundary and log teacher versus student coordinates.

Acceptance:

- Current artifacts remain reproducible.
- New runs cannot accidentally resume with the old optimizer.
- Run metadata identifies `legacy` or `canonical-v1` coordinate semantics.

## Workstream B — Certify joint physics and coordinates

Primary files:

- `dropbear_walk/isaaclab_asset/dropbear.py`
- `dropbear_walk/isaaclab_asset/*.usda`
- `dropbear_walk/mdp/observations.py`
- `dropbear_walk/mdp/symmetry.py`
- `dropbear_walk/mdp/actions_cfg.py`

Tasks:

1. Audit the physical flexion direction of both knees with isolated PD target steps.
2. Select one definitive knee USD layer; quarantine experimental layers from default selection.
3. Define fixed physical-to-canonical sign and offset tables.
4. Replace position-dependent or absolute-value canonicalization.
5. Apply the inverse canonical mapping to action targets.
6. Derive canonical limits from physical limits and verify equality.
7. Add mirror-involution unit tests.
8. Add paired mirrored rollout tests.

Acceptance:

- Equivalent canonical knee targets produce equivalent anatomical motion.
- Canonical observations distinguish both sides of physical zero.
- Mirrored passive/PD rollouts remain mirrored within defined numerical tolerance.
- Contact and termination behavior are symmetric in paired tests.

Stop condition:

- Do not start large PPO training if any acceptance test fails.

## Workstream C — Build the gait reference

Primary additions:

- A reference-gait data file or module
- A velocity/phase interpolation module
- Reference observation and reward terms
- Reference visualization and offline plot

Tasks:

1. Create one stable low-speed cycle at `0.20 m/s`.
2. Validate joint limits, foot clearance, contact order, and base height in open-loop simulation.
3. Smooth the cycle and make its endpoints continuous.
4. Derive the mirrored half-cycle only through the certified mirror operator.
5. Add stand and transition references.
6. Add velocity interpolation after the fixed-speed cycle succeeds.

Acceptance:

- Reference endpoints match in pose and velocity.
- Left/right contact timing differs by half a cycle.
- Both swing feet clear the flat plane with margin.
- Open-loop reference is physically plausible, even if it still needs residual balance corrections.

## Workstream D — Train the symmetry-aware student

Preferred implementation:

- Strictly equivariant actor
- Invariant critic
- Recurrent or history-based encoder
- Fresh optimizer and normalization statistics

Fallback:

- Standard actor/critic with mirrored PPO augmentation
- Correct old-policy probability handling for mirrored samples
- Small mirror loss
- Fresh small-weight student initialization

Distillation option:

1. Evaluate the legacy teacher on original observations.
2. Evaluate it through an explicit adapter on mirrored observations.
3. Train the student to match paired actions only where the teacher remains upright.
4. Fine-tune the student with PPO and gait-reference rewards.
5. Never treat teacher actions as ground truth when they conflict with the certified reference or survival.

Acceptance:

- Actor mirror discrepancy is zero by construction or below the provisional evaluation tolerance.
- Both gait-phase initializations survive smoke evaluation.
- Neither leg becomes the fixed lead leg across balanced resets.

## Workstream E — Separate learning objectives

Tasks:

1. Partition rewards into survival, tracking, and style groups.
2. Add independent critics or separately normalized advantages.
3. Log each group’s return, value loss, advantage scale, and gradient contribution.
4. Route stand, walk, transition, terrain, and recovery rewards by active mode.
5. Remove obstacle and push terms from the first flat-gait run.

Acceptance:

- No reward group contributes more than the configured gradient/advantage budget.
- Survival can improve without zeroing gait learning.
- Gait rewards cannot appear successful when both feet remain planted or one knee remains phase-independent.

## Workstream F — Automate checkpoint evaluation

Primary outputs:

- JSON metrics per checkpoint
- Time-series plots for knees, contacts, feet, torso roll, and velocity
- Symmetry report
- Pass/fail promotion report

Tasks:

1. Evaluate both gait phase initializations.
2. Evaluate at least three random seeds.
3. Evaluate mirrored command pairs.
4. Aggregate per-environment cycles, not only scalar episode rewards.
5. Reject checkpoints automatically on fall, overlap, state alias, or one-leg dominance gates.

Acceptance:

- A promotion decision can be reproduced without watching the viewer.
- Viewer recordings correspond to an evaluated lane and include the evaluation artifact ID.

## Implementation sequence

```text
Preserve Stage 69 evidence
        ↓
Canonical coordinate + physics audit
        ↓
Mirror and paired-rollout tests
        ↓
Reference gait generator
        ↓
128-environment smoke training
        ↓
Three-seed student comparison
        ↓
Three-A100 full flat curriculum
        ↓
Automated promotion gate
        ↓
Command expansion
        ↓
Terrain and robustness curriculum
```

## Run naming

Recommended prefix:

```text
stage70_<coordinate-version>_<policy-method>_<curriculum-stage>
```

Examples:

```text
stage70a_canv1_equivariant_ref020_smoke
stage70b_canv1_mirroraug_ref020_seed2
stage70c_canv1_equivariant_flat_curriculum
```

Every run record MUST use [08 — Experiment record template](08_EXPERIMENT_RECORD_TEMPLATE.md).
