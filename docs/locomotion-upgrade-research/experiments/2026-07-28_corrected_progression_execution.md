# Corrected locomotion progression — execution ledger

- Started: 2026-07-28
- Status: active
- Plant: `dropbear-control-v1`
- Advancement rule: deterministic physical gates only
- Current stage: 1, deterministic standing
- Active training: Stage 71q controlled standing unfreeze

## Immutable execution rules

1. Every experiment records its exact command/configuration, source
   checkpoint, output artifacts, deterministic metrics, and decision.
2. Failed candidates remain artifacts and are marked rejected; they never
   become silent defaults or warm-start parents.
3. PPO population reward, epoch count, and viewer appearance cannot promote a
   checkpoint.
4. No later stage starts while an earlier stage is unpassed.
5. A long-running three-A100 session starts only after the reset and standing
   gates are physically valid. It saves every checkpoint required for
   adjacent deterministic comparisons.

## Stage state

| Stage | Required result | State | Promotion artifact |
| --- | --- | --- | --- |
| 0 | mechanics/interface | passed | Stage 70 control-v1 suite |
| 0.5 | loaded zero-velocity equilibrium | passed | `evaluation/stage71k_equilibrium_promoted_candidate.json` |
| 1 | 10 s deterministic standing | in progress | none |
| 2 | controlled actor unfreeze | blocked | none |
| 3 | reciprocal support transfer | blocked | none |
| 4 | bilateral foot release | blocked | none |
| 5 | symmetric flat gait | blocked | none |
| 6 | balanced planar velocity bins | blocked | none |
| 7 | pushes and dynamics randomization | blocked | none |
| 8 | uneven terrain, boxes, stairs | blocked | none |

## Evidence log

### E001 — inherited standing baseline

- Checkpoint: Stage 70l `model_11`
- Protocol: 64 environments, deterministic, nominal plane, zero command,
  10-second horizon
- Mean survival: approximately `3.905 s`
- Fall rate: `1.0`
- Knee range left/right: approximately `0.276/0.281 rad`
- Decision: useful same-lineage branch point; not standing promotion

### E002 — observation-adapter preservation

- Branch: Stage 71f
- Result: inherited actor/normalizer prefix remained bit-exact
- Best adjacent deterministic mean: approximately `3.932 s`
- Fall rate: `1.0`
- Decision: adapter implementation passes preservation; behavior unpromoted

### E003 — airborne reset diagnosis

- Feet at reset: both airborne
- First contact: approximately `0.16 s`
- COM vertical impact velocity: approximately `-1.65 m/s`
- Unloaded upper-torso height: approximately `1.639 m`
- Loaded upper-torso height during the fall: approximately `1.427 m`
- Decision: the CAD reset and implicit `1.62 m` target are invalid for
  nominal standing training

### E004 — loaded frame at 1.44 s

- Source:
  `evaluation/stage71i_fixedbase_model11_full_state_trace.json`
- Snapshot: complete 83-DOF/root state, velocities zeroed at replay
- Deterministic mean survival:
  `evaluation/stage71j_loaded_reset_model11_smoke_8x10s.json` = `2.3875 s`
- Decision: rejected; physically loaded but already outside the balanced
  support basin

### E005 — derived COM-centered frame at 1.26 s

- Source:
  `evaluation/stage71j_loaded_reset_model11_smoke_trace.json`
- Snapshot: complete 83-DOF/root state, velocities zeroed at replay
- Deterministic mean survival:
  `evaluation/stage71j_balanced_reset_model11_smoke_8x10s.json` = `1.46 s`
- Decision: rejected; the frame depended on trajectory momentum and was not
  an equilibrium

## Active experiment

### E006 — annealed stabilizing-teacher equilibrium search

- Objective: produce a mechanically reachable, bilateral-contact state that
  remains valid after the teacher is fully removed and all velocities are
  reset to zero
- Candidate generator: mirrored actuator target grid around the verified
  control-v1 standing basin
- Teacher signals: actual upper-torso orientation/rate, whole-body COM
  relative to measured foot support, and bounded landing assistance
- Teacher schedule: hold, continuous anneal to exactly zero, teacher-free
  capture window
- Verification: per-candidate full-state replay from rest with no teacher
- Required promotion:
  - finite state;
  - bilateral contact;
  - no foot overlap;
  - bounded torso tilt and COM-support error;
  - five-second teacher-free verification;
  - deterministic improvement over the CAD reset; and
  - repeated confirmation before PPO
- Status: implementation in progress

### E007 — first full equilibrium search

- Artifact:
  `evaluation/stage71k_equilibrium_search_refined256_noramp_5s.json`
- Candidates: 256
- Teacher-free capture candidates: 64
- Full five-second passes: 0
- Best zero-velocity replay:
  - PG leg pitch: `(+0.35, -0.35) rad`
  - hip: `(0.30, 0.30) rad`
  - knee/ankle offsets: zero
  - gross-failure time: `4.96 s`
  - bilateral-contact fraction: `0.992`
  - root planar displacement: `0.105 m`
  - minimum torso height: `1.368 m`
  - maximum torso error: `0.531 rad`
  - maximum COM-support error: `0.192 m`
- Decision: search method retained; candidate is unpromoted but defines the
  next exact PG/hip refinement basin

### E008 — dense PG/hip search and loaded-reset promotion

- Search artifact:
  `evaluation/stage71k_equilibrium_search_pg_hip256_5s.json`
- Search grid: exact `16 x 16` PG-pitch/hip grid, zero knee and ankle
  offsets
- Teacher-free captures: `236/256`
- Initial five-second passes: `1/256`
- Selected static actuator target:
  - PG leg pitch: `(+0.36, -0.36) rad`
  - hip: `(0.303333, 0.303333) rad`
  - knee/ankle offsets: zero
- Initial zero-velocity replay:
  - bilateral contact: `1.0`
  - maximum torso error: `0.3022 rad`
  - maximum COM-support error: `0.1229 m`
  - minimum torso height: `1.4233 m`
  - minimum foot distance: `0.1736 m`
  - root planar displacement: `0.0291 m`
- Independent replicated confirmation:
  `evaluation/stage71k_equilibrium_replay64_5s.json`
- Replicated passes: `64/64`
- Replicated worst-lane bounds:
  - bilateral contact: `1.0`
  - maximum torso error: `0.2792 rad`
  - maximum COM-support error: `0.1233 m`
  - minimum torso height: `1.4233 m`
  - minimum foot distance: `0.1736 m`
  - root planar displacement: `0.0220 m`
- Promoted reset:
  `evaluation/stage71k_equilibrium_promoted_candidate.json`
- Measured standing-body height target: `1.4240092 m`
- Decision: Stage 0.5 passed. This exact full-state snapshot is the only
  loaded reset admitted to Stage 1.

### E009 — inherited actor from promoted reset

- Source: Stage 70l `model_11`
- Protocol: 64 environments, nominal plane, zero command, promoted reset,
  deterministic 10-second horizon
- The first replay retained the historical action startup ramp and fell at
  `3.724 s`; this exposed a reset shock, not an actor-weight failure.
- The equilibrium-centered standing reference with residual scale `0.01`
  but the same historical ramp reached `3.869 s`.
- Corrected artifact:
  `evaluation/stage71k_equilibrium_reference_scale001_ramp0_source_model11_standing_64x10s.json`
- Corrected reset semantics: an already loaded articulation receives the
  equilibrium motor target immediately; no post-reset ramp toward zero
- Mean deterministic survival: `5.864375 s`
- Fall rate: `1.0`
- Left/right knee range: `0.2470/0.2585 rad`
- Left/right contact fraction: `0.9858/0.9807`
- Non-finite metrics: `0`
- Decision: materially exceeds the inherited CAD-reset baseline and is
  admitted as the Stage 1 PPO branch point; it does not pass standing.

### E010 — Stage 1 appended-feedback adapter smoke

- Source: untouched Stage 70l `model_11`
- Reset: E008 promoted full state
- Standing reference: E008 final static motor target
- Residual authority: `0.01`
- Actor update scope: appended COM/torso observation columns only
- Optimizer: fresh
- Population: 256 environments per rank, three A100 ranks
- Rollout: 256 steps per rank
- Viewer: exact rank-0 PhysX scene with live left/right HUD and unanchored
  TensorBoard value-loss graph
- Promotion: deterministic 64-environment, 10-second evaluation of every
  adjacent saved checkpoint
- Plumbing smoke:
  - 32 environments, one A100, 8-step rollouts
  - 12 finite updates
  - no bad-orientation, overlap, or non-finite terminations in the final
    logged population slice
- Full-population run:
  `2026-07-28_23-28-55_stage71k_loaded_equilibrium_standing_adapter_long`
- First full fresh-reset population slice:
  - bad-orientation termination fraction: `0.7538`
  - this was initially treated as a regression, but adjacent deterministic
    evaluation disproved that interpretation
- Deterministic `model_11`: `5.8675 s`
- Deterministic `model_12`: `5.8650 s`
- Decision: safe but ineffective plateau. The `0.01` residual cap multiplied
  by the `0.02` actor-update scale left the appended feedback path with
  negligible practical authority. Branch stopped; checkpoints unpromoted.

### E011 — meaningful-authority appended-feedback branch

- Source: untouched Stage 70l `model_11`, not E010
- Reset/reference: identical to E008/E009
- Residual authority sweep:
  - `0.01`, ramp-free: `5.8644 s`
  - `0.05`, ramp-free: `5.3650 s`
- Selected residual authority: `0.025`
- Actor update scope: appended eight first-layer columns only
- Actor update scale: `1.0`
- Learning rate: `1e-5`
- Rationale: 50x greater adapter learning rate than E010 while every
  inherited controller parameter and old normalizer statistic remains frozen
- 768-lane branch:
  `2026-07-28_23-51-14_stage71n_loaded_equilibrium_standing_adapter_visible`
- Matched source at residual authority `0.025`: `5.6416 s`
- Deterministic adjacent results:
  - `model_11`: `5.6438 s`
  - `model_12`: `5.6484 s`
  - `model_13`: `5.6609 s`
  - `model_14`: `5.6541 s`
- Best: `model_13`, finite with no overlap
- 256-lane continuation:
  `2026-07-29_00-14-14_stage71o_standing_adapter_fast_continuation`
- Continuation results:
  - post-update `model_13`: `5.6616 s`
  - `model_14`: `5.6572 s`
  - `model_15`: `5.6478 s`
- Decision: update scale `1.0` learns the correct direction but oscillates;
  stop at the Stage 71n `model_13` best.

### E012 — authority/update-scale rebalance

- Source checkpoint: Stage 71n `model_13`
- Learned checkpoint tested at residual authority `0.05`: `5.3916 s`
- Untouched matched source at residual authority `0.05`: `5.3650 s`
- Inference: learned appended feedback is beneficial at increased authority;
  the failure is update oscillation, not reversed feedback.
- Selected residual authority: `0.05`
- Selected actor update scale: `0.2`
- Relative effective motor update: approximately `0.4` of E011
- Population/update cadence: 256 environments, 256-step rollout, one A100
  trainer; separate A100 viewer and separate A100 evaluator
- Result: Stage 71p plateaued at `5.39 s` deterministic survival through
  `model_15`; the authority change did not improve the Stage 71n best
- Decision: rejected; return to Stage 71n `model_13`

### E013 — failure-trace-directed controlled unfreeze

- Source checkpoint: Stage 71n `model_13`
- Exact failure trace:
  `evaluation/stage71n_model13_failure_trace.json`
- Failure chronology:
  - approximately `0–4.0 s`: bilateral contact and loaded height near
    `1.424 m`;
  - `4.0–4.8 s`: rearward body velocity grows from `-0.073` to
    `-0.236 m/s`;
  - `5.0–5.4 s`: torso pitch error and pitch rate accelerate while the
    inherited motor response changes only weakly;
  - `5.64 s`: rearward COM velocity is `-0.892 m/s`, upper-torso height is
    `1.203 m`, pitch rate is `-1.391 rad/s`, and one foot loses contact.
- Diagnosis: the appended columns learned a beneficial direction but cannot
  reshape coordinated hip/ankle output through a frozen inherited network
  strongly enough to arrest the late-horizon fall.
- Training scope:
  - appended eight first-layer columns;
  - final hidden actor layer;
  - 14-action output head;
  - critic remains fully trainable.
- Still frozen:
  - inherited first-layer columns and early hidden layer;
  - actor observation-normalizer prefix and count;
  - exploration distribution.
- Runtime scope smoke:
  `2026-07-29_00-43-56_stage71q_controlled_unfreeze_scope_smoke`
- Scope verification after one PPO update:
  - inherited first-layer columns: bit-exact;
  - early hidden layer and biases: bit-exact;
  - normalizer prefix/count: bit-exact;
  - exploration standard deviation: bit-exact;
  - appended columns, final hidden layer, and output head: finite nonzero
    updates.
- Launch policy: one A100 trainer, one A100 live viewer, and one A100
  deterministic evaluator. Save and evaluate every checkpoint; stop on
  adjacent deterministic regression.
- Visible run:
  `2026-07-29_00-45-33_stage71q_controlled_standing_unfreeze_visible_long`
- Deterministic results:
  - `model_13`: `5.6606 s`, knee ranges `0.2438/0.2583 rad`;
  - `model_14`: `5.6541 s`, knee ranges `0.2451/0.2594 rad`;
  - `model_15`: `5.6550 s`, knee ranges `0.2444/0.2602 rad`.
- Every evaluated checkpoint had zero severe overlap and zero non-finite
  metrics; all retained a `1.0` fall rate.
- The raw value loss increased from `0.8585` to `58.1574` as the stochastic
  population episode length changed from `124` to `212` steps. This was a
  real critic-target transient, not a graph endpoint artifact.
- Decision: stopped at the first adjacent deterministic survival regression.
  Stage 71q is safe but rejected; Stage 71n `model_13` remains authoritative.

### E014 — ten-second equilibrium audit and refinement

- Audit artifact:
  `evaluation/stage71q_promoted_equilibrium_static_replay64_10s.json`
- Protocol: promoted E008 full state, zero velocity, exact static actuator
  candidate, 64 deterministic lanes, no teacher and no policy
- Result:
  - gross failure time: `5.78 s`;
  - ten-second passes: `0/64`;
  - bilateral-contact fraction: approximately `0.568`;
  - no candidate remained alive at `7.5 s`.
- Diagnosis: the E008 reset is a valid repeatable five-second loaded basin,
  but not a ten-second static equilibrium. Stage 71n's `5.66 s` plateau
  closely follows the plant's own `5.78 s` slow-tip horizon.
- Corrective action:
  - A100 1: dense 256-lane PG/hip search with a ten-second verification;
  - A100 2: broader 256-lane knee/ankle/PG/hip search with a ten-second
    verification;
  - A100 0: live viewer remains available.
- Advancement: no new reset or policy is promoted unless an independent
  zero-velocity ten-second replay passes.
- Fresh-state searches:
  - dense PG/hip: one candidate alive at `5.0 s`, zero at `7.5 s`;
  - broad knee/ankle/PG/hip: zero candidates alive at `5.0 s`.
- Fixed loaded-pose static-target sweeps:
  - nearby PG/hip grid: all 256 alive at `5.0 s`, zero at `7.5 s`;
  - wide PG/hip grid: all 256 alive at `5.0 s`, zero at `7.5 s`.
- Decision: no constant actuator target produces a ten-second static
  equilibrium from E008. Genuine state feedback is required.

### E015 — symmetric capture-point ankle teacher

- Search artifact:
  `evaluation/stage71s_balance_feedback_pg_ankle256_10s.json`
- Controller state:
  - sagittal capture point:
    `COM_x - support_x + 0.35 * COM_velocity_x`;
  - upper-torso pitch error plus `0.20 s` pitch-rate lead;
  - correction clipped to `±0.12 rad`.
- Controller action:
  - opposed left/right PG-pitch correction;
  - equal correction through both left/right ankle coordinates;
  - no external wrench, anatomical-side rule, gait clock, or terrain signal.
- Search results:
  - PG/hip feedback: zero alive at `7.5 s`;
  - PG/ankle feedback: `10/256` passed ten seconds.
- Selected gains:
  - capture-point gain: `-3.0 rad/m`;
  - torso gain: `+1.5 rad/rad`;
  - ankle-to-PG ratio: `-1.0`.
- Independent replay:
  `evaluation/stage71s_balance_feedback_best_replay64_10s.json`
- Independent result:
  - passes: `64/64`;
  - bilateral contact fraction: `1.0`;
  - maximum torso error: `0.2395 rad`;
  - maximum COM-support error: `0.1283 m`;
  - minimum torso height: `1.42415 m`;
  - minimum foot distance: `0.17362 m`;
  - root planar displacement: `0.00652 m`.
- Algebraically equivalent sign-form replay:
  `evaluation/stage71s_balance_feedback_equivalent_replay64_10s.json`
- Equivalent replay result: bit-identical physical metrics, `64/64` passes.
- Decision: admit as a temporary standing-only teacher, not as a learned
  policy and not as a static reset. Integrate through the canonical action
  path, disable it for non-standing commands, and train/evaluate a learned
  residual before any teacher anneal.
- Production action-path smoke:
  `evaluation/stage71t_model13_ankle_teacher_smoke8_10s.json`
- Production result: `8/8` ten-second timeouts, zero falls, zero overlap,
  zero non-finite metrics, equal bilateral contact duty.
- Residual-authority audit at the required `0.20` interface:
  - Stage 71n `model_13` plus teacher: `8/8` pass;
  - untouched Stage 70l `model_11` plus teacher: `8/8` pass.
- Teacher-strength bracket with untouched Stage 70l:
  - `0.75`: `8/8` pass;
  - `0.50`: `8/8` pass;
  - `0.25`: `8/8` pass;
  - `0.125`: `3.7375 s`, `8/8` fall.
- Selected first distillation strength: `0.25`, the weakest tested passing
  setting.

### E016 — teacher residual distillation

- Added dense standing-only imitation cost on the six symmetric PG/ankle
  action coordinates.
- Target: the `1 - teacher_strength` fraction of the full verified
  correction; unrelated action coordinates remain unconstrained.
- Initial visible run:
  `2026-07-29_01-36-07_stage71t_teacher025_residual_distillation_visible_long`
- Parent: untouched Stage 70l `model_11`, restored residual authority `0.20`
- Initial optimization:
  - teacher strength `0.25`;
  - action std `0.025`;
  - realized actor update scale `0.02`;
  - imitation weight `-0.5`.
- Teacher-free baseline: `4.465 s`
- Teacher-free checkpoints:
  - `model_11`: `4.460 s`;
  - `model_12`: `4.4625 s`;
  - `model_13`: `4.4625 s`.
- Assisted population episode length increased `124 -> 306 -> 569` steps,
  but authorized actor parameters moved only about `1e-4` L2 and did not
  improve unassisted survival.
- Decision: safe underpowered plateau; stopped at `model_13`.
- Strong continuation:
  `2026-07-29_01-46-34_stage71u_teacher025_strong_distillation_visible_long`
- Strong continuation changes:
  - action std `0.10`;
  - realized actor update scale `0.20`;
  - imitation weight `-2.0`;
  - all mechanics, reset, teacher gains, teacher strength, reward hierarchy,
    and frozen normalizer/early-feature scope unchanged.
- Teacher-free deterministic checkpoint sequence:
  - source: `4.4650 s`;
  - `model_13`: `4.5325 s`, return `5.2066`, knee ranges
    `0.2479/0.2641 rad`;
  - `model_14`: `4.5700 s`, return `5.3140`, knee ranges
    `0.2482/0.2628 rad`;
  - `model_15`: `4.7150 s`, return `5.6356`, knee ranges
    `0.2521/0.2669 rad`;
  - `model_16`: `4.8000 s`, return `5.8566`, knee ranges
    `0.2411/0.2620 rad`.
  - `model_17`: `4.9175 s`, return `6.1091`, knee ranges
    `0.2546/0.2654 rad`;
  - `model_18`: `5.2550 s`, return `6.9474`, knee ranges
    `0.2488/0.2612 rad`;
  - `model_19`: `5.5400 s`, return `7.6318`, knee ranges
    `0.2547/0.2651 rad`.
  - `model_20`: `5.7875 s`, return `8.2227`, knee ranges
    `0.2279/0.2426 rad`;
  - `model_21`: `5.6175 s`, return `7.7848`, knee ranges
    `0.1404/0.1571 rad`.
- Checkpoint 20 is the first learned policy to exceed both the former
  `5.66 s` policy plateau and the plant's `5.78 s` passive slow-tip horizon.
- Checkpoint 21 is rejected as the first adjacent regression. Its COM drift
  crossed from `-0.0595 m/s` to `+0.0843 m/s` in one update while knee
  excursion contracted materially: a controlled-update overshoot.
- All evaluated strong-continuation checkpoints have zero severe foot overlap,
  zero non-finite metrics, and physically valid `~0.1735 m` minimum foot
  distance.
- Mean teacher-free sagittal COM drift improved from `-0.1189 m/s` at
  `model_13` to `-0.0985 m/s` at `model_19`.
- The teacher-assisted population reached `99.2%` 20-second timeouts by
  `model_19`; teacher-free survival remains the governing metric.
- Stage 71u decision: stopped and retained `model_20`.
- Launcher-precedence audit found the shared Stage 71a base script silently
  re-enabled its load-gated knee reference after Stage 71e disabled it.
  Training therefore had a knee reflex that the viewer and teacher-free
  evaluator did not. The base launcher now uses a default-preserving export,
  so a later stage's explicit action-contract choice cannot be overwritten.
- Overshoot-repair continuation:
  `2026-07-29_02-13-51_stage71v_teacher025_overshoot_repair_visible_long`
- Stage 71v changes relative to retained Stage 71u `model_20`:
  - realized actor step `0.20 -> 0.05`;
  - load-gated knee reference explicitly disabled in training, matching the
    viewer and teacher-free evaluator;
  - teacher strength, teacher target, residual authority, mechanics, reset,
    observations, frozen inherited feature scope, and rewards unchanged.
- Stage 71v teacher-free sequence:
  - `model_20`: `5.8500 s`, return `8.3602`, knee ranges
    `0.2322/0.2445 rad`;
  - `model_21`: `5.8700 s`, return `8.4047`, knee ranges
    `0.2309/0.2428 rad`;
  - `model_22`: `5.9725 s`, return `8.6725`, knee ranges
    `0.2039/0.2233 rad`;
  - `model_23`: `6.0575 s`, return `8.8624`, knee ranges
    `0.2028/0.2232 rad`;
  - `model_24`: `5.9575 s`, return `8.5990`, knee ranges
    `0.1666/0.1814 rad`.
- Stage 71v retained `model_23`. Checkpoint 24 is rejected: sagittal COM
  drift crossed from `-0.0240 m/s` to `+0.0304 m/s` and survival regressed.
- Fine-balance continuation:
  Stage 71w from retained Stage 71v `model_23`, with realized actor step
  `0.05 -> 0.0125` and every other training variable unchanged.
- Stage 71w teacher-free sequence:
  - `model_23`: `6.1025 s`, return `8.9645`, knee ranges
    `0.1854/0.2024 rad`, sagittal COM velocity `+0.0019 m/s`;
  - `model_24`: `6.0900 s`, return `8.9248`, knee ranges
    `0.1865/0.2019 rad`, sagittal COM velocity `+0.0042 m/s`.
- Stage 71w retained `model_23`; checkpoint 24 is the first adjacent
  regression.
- Teacher-anneal boundary audit on retained `model_23`:
  - teacher strength `0.0`: `6.1025 s`;
  - teacher strength `0.125`: `3.8950 s`.
- Decision: do not apply a partially annealed teacher. The learned actor and
  external controller now fight when combined.
- Shadow-teacher continuation:
  Stage 71x from retained Stage 71w `model_23`. Feedback computation remains
  enabled, but applied strength is exactly `0.0`; the physical target is
  therefore teacher-free while the distillation reward receives the full
  verified correction and targets its entire `1.0` fraction.
- Stage 71x first update regressed to `5.7325 s`, return `8.10`, and
  `+0.0399 m/s` sagittal COM drift; value loss spiked to about `325`.
- Decision: stopped immediately. A delayed scalar PPO reward is not a reliable
  imitation channel for this state-dependent correction.
- Direct on-policy behavior-cloning scope smoke:
  `2026-07-29_02-55-13_stage71y_direct_bc_scope_smoke`
  - physical teacher strength and teacher reward are both exactly zero;
  - PPO updates the critic while actor PPO gradients are frozen;
  - matching rollout observations and full shadow-controller corrections feed
    a direct six-action MSE target;
  - inherited normalizer prefix/count, first-layer inherited columns, early
    hidden layer, and exploration standard deviation remained bit-exact;
  - only appended first-layer columns, final hidden layer, and output head
    changed.
- Full-authority direct target result: `5.8225 s`, return `8.3145`, knee
  ranges `0.2278/0.2429 rad`. This failed the `6.1025 s` parent gate and was
  rejected.
- The proven physical controller bracket had established `0.25` as the
  weakest passing assisted authority. The BC interface now has an explicit
  target scale, and the second scope smoke used that same `0.25` authority
  without applying the controller to physics.
- Quarter-authority direct target:
  `2026-07-29_03-02-47_stage71y_direct_bc_target025_scope_smoke/model_23.pt`
  - deterministic survival: `6.3050 s`;
  - return: `9.4825`;
  - bilateral knee ranges: `0.2255/0.2410 rad`;
  - both legs recorded matched touchdown/flight evidence;
  - zero overlap and zero non-finite metrics.
- Decision: promoted over the `6.1025 s` parent.
- Active continuation:
  `2026-07-29_03-08-41_stage71z_promoted_direct_bc_standing_visible_long`
  - parent is the promoted quarter-authority direct-BC checkpoint;
  - one checkpoint is saved per update;
  - training publishes the exact selected environment state to the interactive
    TRAIN LIVE viewer;
  - the viewer follows this run's loss history and retains the complete
    left/top-right/bottom-right HUD.
- Stage 71z first adjacent update regressed to `5.6150 s`, return `7.7943`,
  with safe foot separation but increased backward COM drift. It was stopped
  before the next update completed; the parent remains the promoted artifact.
- Overshoot-repair continuation:
  `2026-07-29_03-15-01_stage71aa_quarter_step_direct_bc_standing_visible_long`
  - retained parent: Stage 71y `model_23`, `6.3050 s`;
  - direct-BC target remains the validated `0.25` correction;
  - realized supervised interpolation is reduced fourfold,
    `0.05 -> 0.0125`;
  - every other mechanic, reset, reward, observation, physical-teacher, and
    preservation-scope variable is held fixed;
  - TRAIN LIVE is active against the exact selected environment state.
- Stage 71aa first update also regressed, to `5.8950 s`, despite the
  four-times-smaller parameter interpolation. It was stopped and rejected.
- Root-cause audit: the verified controller correction is added to the
  policy-generated residual in the production action adapter. The original BC
  label incorrectly treated that delta as an absolute six-action target. One
  initial move toward that target happened to help, but subsequent moves
  erased useful inherited residual behavior.
- Corrected incremental-label continuation:
  `2026-07-29_03-21-35_stage71ab_incremental_direct_bc_standing_visible_long`
  - label at each matching rollout observation:
    `current deterministic actor residual + 0.25 * controller delta`;
  - the target is converted back through the bounded `atanh` residual
    interface before supervised optimization;
  - physical teacher remains exactly zero;
  - realized interpolation remains the conservative `0.0125`;
  - parent and all other contracts remain the promoted Stage 71y artifact.
- Stage 71ab first update regressed to `5.8025 s`; the branch was stopped.
  Direct correction imitation is therefore closed at the retained Stage 71y
  local optimum rather than receiving further blind step-size changes.
- Retained-policy hybrid boundary at applied strength `0.25`:
  `evaluation/stage71y_model23_teacher025_hybrid_smoke8_10s.json`
  - `8/8` deterministic ten-second timeouts, zero falls;
  - zero overlap and zero non-finite state;
  - COM velocity error `0.0091 m/s`;
  - exactly matched bilateral contact duty.
- Active hybrid PPO continuation:
  `2026-07-29_03-30-56_stage71ac_hybrid_fine_balance_standing_visible_long`
  - parent remains Stage 71y `model_23`, teacher-free `6.3050 s`;
  - rollout controller authority is the verified `0.25`;
  - realized PPO actor step is `0.003125`, four times smaller than Stage 71w;
  - the controller is absent from the deterministic promotion gate;
  - exact assisted training state and current loss history are visible in
    TRAIN LIVE.
- Stage 71ac's first `0.003125` realized actor step regressed teacher-free
  survival to `5.7275 s`; the branch was stopped. Stable assisted rollouts do
  not by themselves make an immediate actor update safe.
- Active critic-acclimation continuation:
  `2026-07-29_03-37-29_stage71ad_hybrid_critic_acclimation_visible_long`
  - retained Stage 71y actor bit-frozen for four PPO updates;
  - critic adapts to the verified stable hybrid state/reward distribution;
  - actor freeze restores the exact pre-existing parameter `requires_grad`
    mask, preserving inherited normalizer/features and exploration state;
  - after burn-in, the authorized late actor scope receives only the
    `0.003125` realized step;
  - TRAIN LIVE remains exact and plots loss from the first epoch.
- Stage 71ad epoch 23 burn-in audit:
  - actor network parameters and exploration state bit-exact to the parent;
  - inherited `0:72` observation-normalizer prefix bit-exact;
  - observation-normalizer count bit-exact;
  - only the authorized eight appended normalizer channels adapted;
  - value loss `5.2677`, orientation termination fraction `0.0002`, zero
    overlap/non-finite termination;
  - epoch 24 continues with the actor still frozen.

## Long-running training monitor contract

After Stage 0.5 passes, the standing session may allocate separate A100s to
training, deterministic evaluation, and high-quality viewer rendering. The
monitor will record for every saved checkpoint:

- source lineage and observation/action interface;
- optimizer, normalizer, and exploration state;
- transitions, throughput, and GPU allocation;
- stochastic population episode length and termination causes;
- non-finite and overlap counts;
- deterministic survival and fall rate;
- upper-torso height/orientation/rate;
- COM-support error and planar drift;
- left/right knee range and support load;
- promotion, continuation, rollback, or reward-update decision.

Later stages add bilateral support, flight, touchdown, stride, clearance,
velocity-bin, disturbance, and terrain metrics without removing earlier
gates.
