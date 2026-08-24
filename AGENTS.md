# Dropbear locomotion non-negotiables

These rules apply to every future agent working in this repository.

1. New locomotion work MUST use coordinate contract
   `dropbear-control-v1`.
2. The authoritative mechanism is
   `robit-man/dropbear_control@3143ff28a579daf4f63d8dbda622a5df2dce5d64`.
   It includes the corrected knee linkage, calf/ankle loop, motor assignment,
   and elbow loop.
3. The pinned source USD is
   `Hyperspawn/dropbear_rl@3c37aedce6d445205671d5714d05ae28b8c90e2c`
   with SHA-256
   `ef4434e0adb5a74cb0fe8e779c49aac4ebdcba48998ed519cf17ab16d822e073`.
4. `dropbear_walk/dropbear_control_contract.py` is the mechanical source of
   truth: 89 spanning-tree joints, 27 point closures, 83 tree DOFs, 22 RL
   body-action motors, six SDK-actuated neck lead screws, and 55 passive
   damped coordinates. Neck control remains a parallel sidecar and must not
   silently widen the locomotion action vector.
5. In PhysX, every retained loop edge is an excluded
   `PhysicsSphericalJoint`.  Do not restore its source revolute/fixed
   orientation constraint; that overconstrains CAD-tolerance loops.
6. `RL_Revolute81` uses the corrected `Z` axis.
7. `LH_Revolute41` and `RH_Revolute41` are elbow motors.
   `LH_elbow_joint` and `RH_elbow_joint` are passive members.
8. Historical `canonical-v1`, `canonical-v2`, `canonical-v3`, and legacy
   checkpoints are diagnostic evidence only.  Never resume them into
   control-v1.
9. Never randomize or directly command closure/passive coordinates.  Reset
   them to their USD rest state; only the documented motor coordinates may
   receive targets.
10. Contact rewards MUST use the four physical foot bodies, never the broad
    skateboard-bearing regex that also selects knee bearings. Reduce them to
    legs by explicit `LL_`/`RL_` names; never assume tensor midpoint ordering.
11. Run `scripts/run_stage70_control_v1_suite.sh`.  Any failed or non-finite
    gate blocks PPO.  A passing open-loop smoke authorizes only a bounded,
    fresh-policy PPO smoke—not promotion.
12. Flat symmetric walking must pass the policy gates before boxes, uneven
    terrain, stairs, pushes, or broad velocity curricula are enabled.
13. Do not claim training, convergence, publication, or promotion unless the
    corresponding process/artifact is directly verified.
14. Fresh residual policies around a verified mechanical reference MUST start
    with a zero actor output head. A randomly initialized residual mean silently
    destroys the reference before PPO receives its first sample.
15. Do not penalize control-v1 pelvis/hip deviation toward the USD zero pose
    during standing repair; that target conflicts with the actuator-verified
    standing reference. Upright orientation must be paired with dense
    reset-calibrated, physically loaded upper-torso-height feedback so
    knee-fold collapse cannot score as stable. Never hard-code the unloaded
    CAD height as the target.
16. The walking support oscillator may phase-lock only on unambiguous
    left/right touchdown. Ignore double support, bound each correction, and
    reset adaptive CPG state together with balanced gait-phase offsets.
17. A same-lineage control-v1 checkpoint may cross a stage boundary only
    through the verified warm-start path: validate source `params/env.yaml`,
    load actor/critic/normalizers, reset optimizer and exploration, and
    zero-initialize any appended observation columns. Ordinary canonical
    `--resume` remains forbidden.
18. Do not infer alternating gait from knee range or a phase reward alone.
    Promotion requires measured bilateral lift/touchdown cycles. The
    contact-adaptive oscillator must be paired with a continuous reciprocal
    support-load target and measured target-error observation so double
    support cannot masquerade as support exchange.
19. Support-release and touchdown rewards must be gated by the ramped walking
    command at the same threshold as the CPG. Reset/contact bounce is not a
    gait event and must never receive locomotion credit.
20. Any feed-forward pelvis-roll CPG channel remains default-off. Sweep its
    amplitude against measured reciprocal-support score, phase-correct single
    support, touchdown count, and survival before enabling it in PPO.
21. A hybrid support-gated CPG may prolong a half-cycle only at mirrored
    left/right load-transfer milestones. Require valid total foot load, latch
    a successful transfer only for the current half-cycle, clear the latch at
    the opposite half-cycle, and retain balanced 0.0/0.5 reset cohorts. Never
    let a permanently frozen phase count as gait convergence.
22. The support proof MUST occur before the opposite leg's swing reference
    begins. A gate at mid-swing merely freezes one knee in flexion while load
    remains on the other leg; it does not teach a support-to-swing transition.
23. Never warm-start a promotion candidate from a gait branch already rejected
    by deterministic evaluation. Restart from the last passing same-lineage
    standing checkpoint and reset optimizer and exploration state.
24. Acquire bilateral gait through three causally ordered, independently
    measured modes: reciprocal weight transfer with zero sagittal swing, then
    a small load-conditioned foot release, then the complete staged hip/knee
    swing.  These modes MAY be optimized inside one finite shared actor; they
    do not require separate promoted policy lineages.  Within every rollout,
    support proof must still precede release and release must precede full
    swing. Do not introduce full knee lift before both legs repeatedly prove
    single support.
25. Dense reset-calibrated, physically loaded upper-torso-height feedback
    remains active throughout the walking foundation. Upright orientation
    alone permits a folded-knee, backward-arched collapse that is not a valid
    locomotion solution.
26. Treat the reference-residual scale and any action-level clamps as part of
    the checkpoint interface. Stage 70l `model_11` requires residual scale
    `0.20` and no load-gated knee action clamp. Changing either at warm start
    invalidates continuation evidence even when the network weights match.
27. A feed-forward policy may receive an anchored trajectory cost only when
    the corresponding accumulated displacement is observable. Append the
    channel with zero first-layer weights at warm start and define its
    left/right mirror transform explicitly.
28. Do not infer standing improvement from stochastic PPO population length.
    Promotion requires deterministic adjacent-checkpoint evaluation against
    the same 64-environment, 10-second, nominal-physics protocol.
29. Root projected gravity is not sufficient torso feedback on control-v1:
    the articulation root is near foot level. Standing repair must expose and
    reward the corrected upper-torso bodies' reset-calibrated tilt and angular
    rate. Never assume a CAD rigid-body local Z axis is visually upright.
30. Do not pin absolute COM position during standing repair. A valid recovery
    requires transient COM motion, weight transfer, and knee bend. Control COM
    relative to support; keep pose, equal-load, and zero-speed terms weak
    enough that they cannot prohibit recovery.
31. Appending observations does not preserve a warm-started policy if PPO
    immediately updates the inherited actor normalizer. During adapter
    warm-up, freeze the inherited actor, exploration distribution, normalizer
    prefix, and normalizer count; train only appended first-layer columns with
    independently accumulated moments. Unfreeze only after adjacent
    deterministic checkpoints improve without suppressing knee recovery.
32. The control-v1 CAD reset is airborne: both feet remain out of contact
    until about 0.16 s and COM vertical speed reaches roughly -1.65 m/s.
    Standing PPO must not silently learn this landing as its nominal reset.
    A loaded reset must contain the complete 83-DOF/root pose from simulated
    closed-chain physics, start with zero velocity and bilateral contact, and
    improve a deterministic reset gate before training. A low-velocity frame
    from a falling trajectory is not an equilibrium and is not promotable.
33. Root projected gravity is a linkage-root signal, not a valid substitute
    for control-v1 upper-torso orientation. During standing repair, set the
    generic root flat-orientation reward to zero and use the measured,
    reset-calibrated upper-torso orientation/rate term. Do not reward two
    incompatible definitions of upright.
34. Every checkpoint selected for promotion, warm-start continuation, a
    curriculum boundary, or a claimed behavior milestone MUST pass the actual
    manual-viewer path. Resolve and display its path/SHA, switch from TRAIN
    LIVE through a complete loaded-state reset (never a pose-only restore),
    verify a zero-command hold, and apply the stage-appropriate bounded
    joystick input. Deterministic vectorized evaluation is necessary but does
    not replace this manual-path gate; any fall, stale-state mismatch, or
    hidden controller assistance blocks selection. A preregistered finite
    acquisition run may continue across interval snapshots and optimizer
    updates without stopping for manual review. Those snapshots are explicitly
    `UNSELECTED`, grant no promotion/warm-start authority, and become subject
    to this gate only if later selected. Manual review is mandatory before
    crossing a phase boundary, not a per-update synchronization barrier.
35. Before any locomotion action, read
    `docs/locomotion-upgrade-research/CURRENT_EXECUTION_STATE.md`.  Its
    current-state, artifact-classification, blocker, and next-action sections
    are the operational source of truth across context compaction and agent
    hand-off.  After every material action--including a code or documentation
    change, test, simulation, training/evaluation launch or stop, checkpoint
    classification, viewer/GIF review, or publication--update that ledger in
    the same turn before taking the next material action.  Record the time,
    exact action/command, artifact path and SHA when applicable, directly
    verified result, and resulting decision.  Read-only investigation may be
    recorded as one batched action.  An authorized, continuously supervised
    training or evaluation process is one material action from verified launch
    through its next preregistered decision or stop boundary.  Internally
    emitted `UNSELECTED` interval snapshots, streaming metrics, and passive
    monitoring do not require pausing that process or rewriting the ledger;
    selecting/classifying a checkpoint or intervening in the process does.
    Never reconstruct current state from conversational memory when the ledger
    exists.  If the ledger and an artifact disagree, stop, inspect the artifact
    directly, and record the correction before continuing.
36. All persistent locomotion research artifacts are anchored by
    `docs/locomotion-upgrade-research/RESEARCH_ARTIFACTS.sha256`, whose own
    SHA-256 and artifact count are recorded in `CURRENT_EXECUTION_STATE.md`.
    Any edit or addition under `docs/locomotion-upgrade-research/` (except the
    self-changing state ledger) or `.aiwg/research/` MUST rebuild the complete
    manifest, pass `sha256sum -c`, update the manifest SHA/count in the state
    ledger, and append the reason/result before any further action.  General
    locomotion research MUST NOT be repeated after context compaction unless
    the ledger records a new unresolved question or materially newer evidence.
37. Every stage that produces a checkpoint whose actor weights changed from
    its source MUST receive a genuine simulator GIF, whether the checkpoint
    passes or is rejected.  Record the exact checkpoint and SHA, decoded frame
    count, dimensions, cadence, duration, capture wrapper/log, evaluation
    evidence, and honest pass/reject classification in
    `evaluation/visual_provenance/manifest.json`; a GIF never grants promotion
    authority by itself.  Do not synthesize motion or withhold rejected-stage
    visuals.  A stage that aborts before any actor update may have no GIF only
    when its no-update evidence and no-GIF reason are recorded explicitly.

## Collaborative research and handoff contract

38. A contributor's first navigation path is the root `README.md`, then
    `docs/locomotion-upgrade-research/CURRENT_EXECUTION_STATE.md`, then the
    directive(s) linked by the ledger's next-action section.  Read
    `docs/RESEARCH_COLLABORATION.md` before adding research or choosing between
    competing implementation paths.  Conversation history is never a handoff.
39. Make decision points legible to collaborators before implementation.  The
    ledger entry must name the unresolved question, viable options, directly
    supporting or falsifying evidence, the selected option, rejected options,
    rollback condition, and the smallest next gate.  Mark proposals as
    `PROPOSED`; they do not acquire runtime or promotion authority merely by
    being documented.
40. New literature or external evidence belongs in `.aiwg/research/` using the
    next unused `REF-NNN`: source metadata, a claim-bounded finding, and a
    quality assessment are the minimum reviewable bundle.  Cross-source
    conclusions go in `.aiwg/research/reports/`; engineering consequences go
    in the locomotion directive package.  Separate facts, local measurements,
    and inference, and preserve stable links or acquisition hashes.
41. Research-only contributions are welcome and do not need to modify policy
    code.  They must identify the precise open decision they inform and update
    the relevant index.  Do not repeat an existing literature search; extend it
    only for a ledger-recorded evidence gap, changed question, or materially
    newer source.
42. Coordinate concurrent work through explicit scope.  Record the owned
    question, files, run names, GPU lane/lease when applicable, and expected
    output before mutation.  Never overwrite another contributor's staged
    changes or write-once artifacts.  If scopes overlap, stop and reconcile in
    the ledger instead of silently choosing a winner.
43. A valid handoff leaves the repository executable by someone without chat
    context.  Update the ledger header and append a journal entry containing
    process state, exact artifacts and SHAs, pass/reject classification,
    blockers, next authorized command or edit, and explicit non-authority.
    Link any new decision, experiment, research, GIF, or public artifact from
    its durable index.
44. Public-repository hygiene is part of collaboration.  Never commit tokens,
    credentials, private URLs, transient virtual environments, or anonymous
    CUDA state.  High-volume raw traces may be omitted from the public Git
    snapshot only when a path/size/SHA inventory and reproducibility rule are
    published; omission never upgrades the classification of the retained
    compact report.
45. The durable program sequence is `S -> F0 -> H0 -> R0..R4 -> A0..A5`.
    `F0` is one finite shared contact-foundation actor containing separately
    routed and measured standing retention, T0a transfer diagnostic, T0b
    compliance, T1 support acceptance, T2 release/swing/touchdown, and
    T3-minimal bilateral stepping modes. Historical micro-stage names remain
    causal gates, metrics, and ablations, but are not mandatory separate
    checkpoint lineages. `H0` adds shallow height variation and restore after
    first bilateral stepping. T3-minimal and H0 must both pass teacher-off
    actor-only deterministic and manual gates before physical pushes. They do
    not authorize the final ambulation milestone. Then train measured radial
    recovery `R0..R4`, followed by sustained radial command tracking `A0..A5`.
46. Whole-body recovery must use phase-routed `PLANTED`, `PREPARE`, `SWING`,
    `TOUCHDOWN`, `RECAPTURE`, and `RESTORE` objectives.  Arms, hips, ankles,
    knees, and torso may contribute, while the six neck screws remain outside
    the locomotion action.  Mask nominal height, style, energy, action-rate,
    equal-load, and no-step costs whenever they oppose a necessary catch.
47. A learned recovery/locomotion selector is authorized only after both
    child policies independently pass their exact deterministic and manual
    actor-only gates.  Estimators, generators, diffusion planners, and
    delta-physics models may propose observations or references only through
    explicitly declared, confidence-checked interfaces; none may silently
    inject body actions or widen the 14-action contract.
48. Use `docs/MILESTONE_PUBLICATION.md` for public checkpoint/GIF updates.
    Every actor-changing stage remains in the complete visual provenance
    archive.  Only an already gate-passing checkpoint may enter the root
    README behavior chain.  Insert the newest verified behavior first, retain
    older verified entries below it, and bind checkpoint, evaluation,
    manual-viewer, GIF, capture, and interface SHAs in the same milestone
    commit.
49. Describe robustness as a measured assurance envelope over exact headings,
    magnitudes, durations, horizons, plant, reset, and checkpoint.  Never
    claim that a learned Dropbear policy is guaranteed not to fall.  A failed
    radial sector blocks the aggregate, even when the mean success rate rises.
50. F0 acquisition is a finite decision loop, not an open-ended PPO ritual.
    A shared-foundation attempt has a declared finite budget, interval
    snapshots, and a mandatory evidence decision at a preregistered boundary.
    Before CUDA, preregister two distinct evidence sets: (a) the
    mechanism-acquisition evidence that may authorize the same live process to
    continue through its remaining budget, and (b) the complete bilateral
    support/release/lift/touchdown/step-through plus standing-retention evidence
    required to select a checkpoint or advance the curriculum.  Acquisition
    evidence may use mirrored, amplitude-conditioned causal precursors--for
    example signed load-target error reduction and safe support-relative
    COM/capture response--when the current mechanism is explicitly designed to
    teach those precursors before a complete T3-minimal cycle.  At the decision
    boundary, continue only if both anatomical legs improve against the
    preregistered immutable baseline under the same deterministic protocol with
    no safety regression; otherwise stop, classify the evidence, and pivot.
    Precursor progress never grants checkpoint selection, promotion, manual-gate
    bypass, or a later curriculum phase.  A successor mechanism MUST use its
    own versioned continuation classifier and MUST NOT inherit a rejected
    predecessor's terminal-event-only hard stop unless their declared evidence
    contracts are identical.  Preserve historical runtimes and results as
    evidence; do not rewrite them to make a successor run pass.  Loss,
    population episode length, knee range, aggregate-only improvement, or
    one-sided events alone cannot justify consuming the remaining budget.
51. Optimize the causally ordered F0 modes jointly when doing so shortens
    acquisition, but never relax their within-rollout order or their separate
    measurements.  T0a remains a diagnostic/auxiliary route rather than a
    checkpoint-promotion bottleneck.  A shared actor may receive phase, target,
    measured contact/load, target-error, support-relative COM/capture, torso,
    and reset-clean history observations; it may not receive future state,
    evaluator labels, or hidden action assistance.  A failed isolated
    micro-stage must not be repeated under a new stage number without a
    preregistered mechanism change and a smallest discriminating gate.
52. Any teacher, motion reference, planner, or trajectory generator used to
    accelerate acquisition must be declared, SHA-bound, training-only, and
    scheduled explicitly to zero.  Record its observation/reference interface
    and prove that it neither writes body actions nor changes the 14-action
    plant.  Every checkpoint gate, manual-viewer review, GIF, export, and
    robustness claim is teacher-free and actor-only.  Success that disappears
    when the teacher/reference is removed is a rejected acquisition result,
    not a locomotion checkpoint.
53. Algorithm choice is an empirical decision.  If the first scaled PPO F0
    attempt misses its update-48 bilateral-progress gate, preserve its exact
    artifacts and compare PPO against FastSAC/FastTD3 from the same immutable
    zero checkpoint, environment, actor interface, reset distribution, and
    equal simulator-transition/wall-clock budgets.  Select the continuation by
    measured bilateral causal events, safety retention, sample throughput, and
    deterministic actor-only performance—not by familiarity with PPO.  An
    off-policy benchmark receives no weaker mechanical, manual, GIF, or
    promotion gates.
54. Each preregistered training decision window--one launched run or continuous
    segment bounded by its declared evidence/stop condition, not an optimizer
    update, minibatch, streaming metric sample, or `UNSELECTED` checkpoint--must
    end in one of four durable decisions: `CONTINUE` with measured improvement
    and remaining finite budget, `CHECKPOINT` with all required evidence,
    `PIVOT` with a falsified hypothesis and mechanism-level change, or `REJECT`
    with rollback to the last passing immutable parent.  `CONTINUE` may remain
    in the same live process through the next preregistered boundary without a
    relaunch, renamed stage, manual-viewer pause, or per-update ledger write. A
    `PIVOT` may apply a provenance-linked, research-informed change to reward
    routing, observation/adapter design, curriculum ramp, data collection, or
    learning algorithm when the prior mechanism is directly falsified; it must
    preserve the plant/action contract and declare a finite discriminating
    gate. “Still learning,” a decreasing aggregate loss, GPU occupancy, or
    elapsed time is not a decision. Record the exact samples, updates, wall
    time, per-leg events, safety failures, checkpoint SHA, and next authorized
    command in the execution ledger before another launch.

Read
`docs/locomotion-upgrade-research/10_DROPBEAR_CONTROL_V1_EXECUTION_DIRECTIVE.md`
before changing the plant, action interface, reset logic, or curriculum.
