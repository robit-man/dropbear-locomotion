# Dropbear Locomotion Upgrade Research and Directive

- Status: active engineering directive
- Research cutoff: 2026-08-20
- Primary scope: symmetric natural walking, bilateral knee cycling, stable support transfer, non-falling locomotion, and later terrain robustness

## Directive

Do not attempt to repair the current one-leg gait by increasing isolated knee, symmetry, or obstacle rewards. First establish a one-to-one bilateral joint-coordinate contract, then train a symmetry-aware student around a velocity-conditioned reference gait, and only introduce terrain or pushes after the flat-ground policy passes explicit bilateral and survival gates.

## Package index

| Document | Purpose |
|---|---|
| [CURRENT — execution state and append-only action ledger](CURRENT_EXECUTION_STATE.md) | Mandatory first read; exact active stage, legal lineage, verified/rejected artifacts, blockers, next authorized action, and durable action history |
| [Collaboration and handoff protocol](../RESEARCH_COLLABORATION.md) | How researchers claim a question, add evidence, expose decision points, coordinate work, and leave a complete handoff |
| [00 — Executive summary](00_EXECUTIVE_SUMMARY.md) | Decision, current evidence, and highest-priority work |
| [01 — Local findings](01_LOCAL_FINDINGS.md) | Code, asset, telemetry, and training-run audit |
| [02 — Research synthesis](02_RESEARCH_SYNTHESIS.md) | Cross-paper findings and their relevance to Dropbear |
| [03 — Target design](03_TARGET_DESIGN.md) | Canonical coordinates, symmetry, gait prior, policy, and rewards |
| [04 — Implementation directive](04_IMPLEMENTATION_DIRECTIVE.md) | Ordered engineering workstreams and acceptance tests |
| [05 — Training curriculum](05_TRAINING_CURRICULUM.md) | Performance-gated progression from flat gait to terrain |
| [06 — Evaluation and promotion gates](06_EVALUATION_AND_PROMOTION_GATES.md) | Required metrics and checkpoint-selection rules |
| [07 — Terrain and robustness roadmap](07_TERRAIN_AND_ROBUSTNESS_ROADMAP.md) | Boxes, uneven terrain, stairs, pushes, and dynamics randomization |
| [08 — Experiment record template](08_EXPERIMENT_RECORD_TEMPLATE.md) | Repeatable run documentation and decision record |
| [09 — Sources and provenance](09_SOURCES_AND_PROVENANCE.md) | Source quality, links, limitations, and access record |
| [10 — Control-v1 execution directive](10_DROPBEAR_CONTROL_V1_EXECUTION_DIRECTIVE.md) | Authoritative corrected plant, fail-closed suite, and current evidence |
| [11 — Full training strategy](11_FULL_TRAINING_STRATEGY.md) | Objective hierarchy, competing concepts, staged unfreeze, gait, command, disturbance, and terrain progression |
| [12 — Standing to oscillatory transfer gate](12_STANDING_TO_OSCILLATORY_TRANSFER_GATE.md) | Standing freeze criteria and the planted-transfer bridge to careful walking |
| [13 — Head, neck, and vision sidecar](13_HEAD_VISION_SIDECAR.md) | Separate six-screw/gaze controller, vertically mounted D455 contract, body observation packet, and viewer geometry |
| [14 — Parallel perception convergence](14_PARALLEL_PERCEPTION_CONVERGENCE.md) | Blind-first body control, shadow visual mapping, confidence-gated fusion, GPU design, and independent promotion gates |
| [15 — CoM feedback and orbital stability](15_COM_FEEDBACK_ORBITAL_STABILITY.md) | Cadence-conditioned CoM-to-foothold feedback, ankle/foot-placement coordination, and step-to-step stability metrics |
| [16 — Parallel vision and neck setpoint IK](16_PARALLEL_VISION_AND_NECK_IK.md) | Standalone occupancy/gaze learning, constrained six-screw IK, strict body authority separation, and Gate-S-gated inertial robustness |
| [17 — Weight-shift and walking literature directive](17_WEIGHT_SHIFT_WALKING_LITERATURE_DIRECTIVE.md) | Peer-reviewed dynamic-stability synthesis, explicit transfer modes, support-first curriculum, feasible foothold prior, ablations, and hybrid promotion metrics |
| [18 — Post-standing weight-shift and crouch deployment](18_POST_STANDING_WEIGHT_SHIFT_CROUCH_DEPLOYMENT.md) | Immutable-stage handoff, planted load transfer, knee compliance, shallow crouch, coupled transfer, radial recovery, replay ratios, and fail-closed deployment gates |
| [19 — Human-rehabilitation-inspired mobility curriculum](19_HUMAN_REHAB_INSPIRED_MOBILITY_CURRICULUM.md) | Evidence-graded task practice, feedback fading, complete crouch cycles, active-arm balance, symmetry shaping, retention, and perturbation transfer |
| [20 — Dynamic capturability and catch-step directive](20_DYNAMIC_CAPTURABILITY_AND_CATCH_STEP.md) | Height-conditioned XCoM point-of-no-return classification, policy-authorized foot reposition, feasible footholds, causal rewards, and promotion gates |
| [21 — Stage71bd74 compliant-recovery reward audit](21_STAGE71BD74_COMPLIANT_RECOVERY_REWARD_AUDIT.md) | Complete active-term audit, CAPTURE/RESTORE objective, true upper-torso fall gate, exact-foot contact correction, and next-run evidence requirements |
| [22 — Catch-step reward and 0.50 m/s perturbation directive](22_CATCH_STEP_REWARD_AND_PERTURBATION_DIRECTIVE.md) | Rejected-objective diagnosis, corrected causal reward hierarchy, T0a–T3 prerequisites, catch-step FSM, and measured `0.02–0.50 m/s` perturbation ladder |
| [23 — 2025–2026 push-recovery literature and reward review](23_2025_2026_PUSH_RECOVERY_LITERATURE_AND_REWARD_REVIEW.md) | Evidence-graded review of viability, DCM/capture dynamics, hybrid recovery, disturbance observers, reward routing, and implementation implications |
| [24 — Whole-body radial recovery to ambulation](24_WHOLE_BODY_CONTROL_RADIAL_RECOVERY_TO_AMBULATION.md) | 2026 whole-body architecture, bounded adapters, recovery modes, radial force curriculum, sustained command expansion, assurance language, and GIF/Git milestones |
| [25 — Stage333 T0a whole-body research regimen](25_STAGE333_T0A_WHOLE_BODY_RESEARCH_REGIMEN.md) | Evidence-bound response to Stage330: temporal chiral-free residual learning, measured dynamic balance, bilateral gradient fairness, and deferred modern-model upgrades |
| [2026-08-01 — Support-gated symmetry audit](reviews/2026-08-01_SUPPORT_GATED_SYMMETRY_RESEARCH_AUDIT.md) | Independent biomechanics/CPG review, T0a go/no-go criteria, causal support FSM, and primary sources |
| [2026-08-01 — RL curriculum and validation audit](reviews/2026-08-01_RL_CURRICULUM_VALIDATION_RESEARCH_AUDIT.md) | Independent RL review of stage order, observability, symmetry, rollback, deterministic evaluation, and randomization timing |
| [2026-08-01 — Audit reconciliation](reviews/2026-08-01_ROBUST_SYMMETRIC_LOCOMOTION_RECONCILIATION.md) | Binding consensus, P0 blockers, model-74 parent, architecture gate, and immediate execution order |
| [2026-08-20 — Whole-body symmetry and push-recovery stage audit](reviews/2026-08-20_WHOLE_BODY_SYMMETRY_AND_PUSH_RECOVERY_STAGE_AUDIT.md) | Independent evidence-graded audit of bilateral proof, phase-routed capture, DCM/reachable-footstep triggering, actor-only boundaries, and the full standing-to-get-up regimen |

## Recommended reading paths

For an implementation owner:

1. Read the [current execution state](CURRENT_EXECUTION_STATE.md).  Do not
   infer the active state from older experiment prose.
2. Read the [executive summary](00_EXECUTIVE_SUMMARY.md).
3. Review the [local findings](01_LOCAL_FINDINGS.md).
4. Implement the [target design](03_TARGET_DESIGN.md) in the order specified by the [directive](04_IMPLEMENTATION_DIRECTIVE.md).
5. Use the [curriculum](05_TRAINING_CURRICULUM.md) and [promotion gates](06_EVALUATION_AND_PROMOTION_GATES.md) without skipping stages.
6. After strict standing, execute the [post-standing deployment ladder](18_POST_STANDING_WEIGHT_SHIFT_CROUCH_DEPLOYMENT.md) and its [handoff runbook](../../.aiwg/deployment/post-standing-skill-ladder-runbook.md).
7. Apply the human-rehabilitation evidence constraints in
   [19](19_HUMAN_REHAB_INSPIRED_MOBILITY_CURRICULUM.md), especially task-dose,
   feedback-off retention, complete crouch cycles, and held-out perturbation
   tests.

For a researcher or reviewer:

1. Read the [current execution state](CURRENT_EXECUTION_STATE.md), then the
   [collaboration protocol](../RESEARCH_COLLABORATION.md).  Pick a recorded
   open question instead of reconstructing one from conversation history.
2. Read the [research synthesis](02_RESEARCH_SYNTHESIS.md).
3. Check the [source and provenance register](09_SOURCES_AND_PROVENANCE.md)
   and the [research corpus drop-zone rules](../../.aiwg/research/README.md).
4. Read the two independent 2026-08-01 audits and their
   [reconciliation](reviews/2026-08-01_ROBUST_SYMMETRIC_LOCOMOTION_RECONCILIATION.md).
5. Compare proposed experiments against the [experiment template](08_EXPERIMENT_RECORD_TEMPLATE.md).
6. Before changing catch-step objectives, read the [2025–2026 push-recovery
   review](23_2025_2026_PUSH_RECOVERY_LITERATURE_AND_REWARD_REVIEW.md).
7. For the full recovery-to-command program, read the [whole-body radial
   directive](24_WHOLE_BODY_CONTROL_RADIAL_RECOVERY_TO_AMBULATION.md) and its
   [evidence synthesis](../../.aiwg/research/reports/2026-08-19-whole-body-control-to-radial-recovery-synthesis.md).
8. Before changing the bilateral-transfer or push-recovery stage order, read
   the [2026-08-20 independent whole-body audit](reviews/2026-08-20_WHOLE_BODY_SYMMETRY_AND_PUSH_RECOVERY_STAGE_AUDIT.md).

## Normative language

- **MUST** identifies a prerequisite or safety/correctness gate.
- **SHOULD** identifies the recommended default, subject to measured evidence.
- **MAY** identifies an optional experiment.
- Numeric thresholds marked **provisional** are engineering gates chosen for this project. They are not claims made by the cited papers and should be revised only with recorded evidence.

## Maintenance rules

- Update [CURRENT_EXECUTION_STATE.md](CURRENT_EXECUTION_STATE.md) after every
  material action and before the next action; it supersedes stale status prose
  but never rewrites historical observations.
- Update the research cutoff when adding new sources.
- Add new experiments through the experiment record template.
- Add new external evidence as a complete `REF-NNN` bundle under
  `.aiwg/research/` and link the decision it informs.
- Record competing options and rejected alternatives before implementing a
  material pivot; proposed research never silently authorizes compute.
- Do not rewrite historical run observations after the fact; append a newer dated snapshot.
- Keep literature claims linked to a source ID from the provenance register.
- Keep local observations linked to a repository path, run name, checkpoint, or evaluation artifact.
- A checkpoint is not “good” because one viewer lane looks good. Promotion requires the population-level evaluation in [06](06_EVALUATION_AND_PROMOTION_GATES.md).

Latest implementation record:

- [2026-07-30 Stage 71be T0a reciprocal transfer](experiments/2026-07-30_STAGE71BE_T0A_RECIPROCAL_TRANSFER.md)
- [2026-07-29 Stage 71ax radial capture-step recovery](experiments/2026-07-29_stage71ax_radial_capture_recovery.md)
- [2026-07-29 Stage 71aw teacher-free standing exposure](experiments/2026-07-29_stage71aw_teacherfree_exposure.md)
- [2026-07-29 Stage 71as–71au parallel training](experiments/2026-07-29_stage71as_au_parallel_training.md)
- [2026-07-29 Stage 71af normal standing and support polygon](experiments/2026-07-29_stage71af_normal_standing.md)
- [2026-07-28 control-v1 bring-up and standing repair](experiments/2026-07-28_control_v1_bringup.md)
