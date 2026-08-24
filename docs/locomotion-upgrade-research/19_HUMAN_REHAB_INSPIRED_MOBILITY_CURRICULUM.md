# Human-rehabilitation-inspired mobility curriculum

- Status: normative engineering directive
- Coordinate contract: `dropbear-control-v1`
- Evidence report:
  [2026-07-31 human rehabilitation synthesis](../../.aiwg/research/reports/2026-07-31-human-rehabilitation-to-dropbear-curriculum.md)
- Evidence IDs: REF-022 through REF-036

## Purpose

Apply defensible physical-therapy and motor-relearning principles to the
Dropbear curriculum without pretending that PPO is human neurorehabilitation.
The useful transfer is organizational: task-specific repetition, graded
difficulty, explicit feedback, fading assistance, phase-specific evaluation,
retention, and held-out generalization.

This document does not override the plant, reset, contact, action, warm-start,
or promotion rules in
[10_DROPBEAR_CONTROL_V1_EXECUTION_DIRECTIVE.md](10_DROPBEAR_CONTROL_V1_EXECUTION_DIRECTIVE.md).

## Non-negotiable ordering

```text
strict loaded stand
  → reciprocal planted weight transfer
  → small load-conditioned foot release
  → shallow complete crouch cycles
  → staged flat bilateral swing/touchdown
  → flat symmetric walking pass
  → reactive pushes and broad command variation
  → boxes / uneven terrain / stairs
```

The human literature supports perturbation training, but it also shows
task-specific adaptation and incomplete generalization. Repository rule 12
therefore remains decisive: pushes and terrain do not precede a passing flat
walking policy.

## Rehabilitation principles made executable

### Task-specific repetitions

Training dose MUST be reported as successful primitives:

- phase-correct left/right load transfers;
- supported foot releases and clean returns;
- completed crouch cycles with recovered stand;
- left/right lift-touchdown pairs;
- uninterrupted bilateral walking cycles.

Environment steps and epochs are throughput counters, not skill evidence.

### Graded challenge

Change one primary challenge at a time. Amplitude, depth, yaw pose, cycle
speed, walking velocity, perturbation, and terrain are independent axes.
Promotion on one axis does not authorize widening all of them.

### Feedback with fading

When the policy is asked to track a phase, pose, load, depth, or trajectory,
both the target and the relevant measured error MUST be observable. New
columns follow the frozen-prefix warm-start rule. Reference or teacher
assistance MUST be absent from the promotion evaluation.

Assistance strength is a declared acquisition axis. Select the minimum level
that preserves a useful yield of valid repetitions, reduce it without changing
the task target, and then run the identical deterministic gate with assistance
off. An assisted candidate that fails this transfer is rejected rather than
used as the parent of another stage.

### Part task to whole task

A prerequisite stage is bounded. Once the primitive passes, the next stage
must practice the whole functional sequence. Standing cannot substitute for
walking, and a static low-height pose cannot substitute for crouching.

Successive shaping may isolate one measured failure—load acceptance, release,
clearance, or touchdown—but it must be followed by complete-cycle practice.
Do not literally constrain one robot leg. Use mirrored cohorts so a temporary
challenge cannot become a permanent chirality bias.

### Retention and transfer

Every promotion requires:

1. same-condition deterministic evaluation;
2. adjacent-checkpoint comparison;
3. boundary-condition evaluation;
4. original-parent retention;
5. real MANUAL rollout;
6. teacher/reference-off proof where applicable.

Reactive recovery later adds held-out direction, phase, and magnitude.

## Crouch protocol

### C0S — centered shallow cycle

Command:

```text
stand → 20 mm descend → hold → ascend → terminal stand
```

Initial timings remain provisional and may use the existing minimum-jerk
`3 s / 1 s / 3 s / 2 s` sequence. Depth expands only after the complete
sequence passes.

Requirements:

- both feet retain valid contact;
- both knees participate without one loaded knee folding;
- CoM and corrected lower torso remain safely over support;
- upper-torso height follows the commanded depth and returns;
- torso pitch/roll follow the phase target and return to strict standing;
- terminal standing passes the original deterministic gate;
- the head/neck sidecar retains its separate six-screw interface.

### C0Y — shallow crouch with small body-yaw pose

C0Y is blocked until C0S passes. Use equally represented `0`, `+yaw`, and
`-yaw` pose cohorts. Begin with a provisional two-degree magnitude and expand
only through a recorded sweep.

This is a body-pose target, not a locomotion yaw-rate command. The intended
sequence is:

```text
stand neutral
  → descend while acquiring small yaw pose
  → crouch hold at yaw pose
  → ascend while returning yaw
  → stand neutral
```

The actor observes crouch phase, target depth, target yaw pose, depth error,
yaw error, and phase-relative torso target error. The mirror transform flips
yaw sign and left/right quantities.

### Forward torso pitch

Standing remains strict. During active crouch, a small phase-dependent forward
pitch MAY be used to coordinate hips, knees, and support. Sweep provisional
targets rather than hard-coding a human angle. The target blends continuously
back to reset-calibrated standing orientation before the terminal hold.

A checkpoint fails if it reaches depth by backward arching, knee collapse, or
lateral trunk substitution.

### Arms

The existing locomotion arm actions remain available in C0S and C0Y.

- Neutral-arm deviation penalty is zero during active descent, hold, and
  ascent.
- Arm movement receives no direct amplitude reward.
- A diagnostic score relates arm motion to reductions in torso angular rate,
  CoM excursion, and support-target error.
- A soft extension envelope prevents a static arms-behind counterweight.
- Returned stand includes an arm-settling metric, but does not require an
  instantaneous snap to neutral.

### Power and effort

Log, per phase:

- total mechanical power;
- positive and negative joint work;
- normalized effort L2;
- per-joint effort;
- peak power;
- recovery power above the parent standing baseline.

Safety and task completion dominate. Economy is a secondary selector between
otherwise passing policies. During an actual correction window, the economy
penalty is discounted so it cannot suppress a necessary arm, ankle, hip, or
knee response.

## Crouch promotion gate

All thresholds not inherited from the standing directive are provisional and
must be declared in the run manifest.

| Category | Required evidence |
|---|---|
| Survival | zero falls/non-finite states in nominal population gate |
| Completion | every cohort completes descend, hold, ascend, terminal stand |
| Depth | phase-stratified target error within declared bound |
| Bilateral legs | left/right knee excursion and loaded-flexion ratio within declared bound |
| Support | valid four-body foot contact and positive support margins |
| Torso | phase-relative pitch/roll pass and strict terminal-standing pass |
| Yaw | balanced ± cohorts, bounded hold error, neutral terminal recovery |
| Arms | no static extension exploit; counterbalance diagnostic reported |
| Economy | no material regression versus parent after recovery windows |
| Retention | all-stand parent protocol still passes |
| Audit | real MANUAL complete-cycle rollout reviewed |

## Walking implication

After crouch preservation, return to the support-before-swing ladder. Do not
assume crouching creates alternating gait. Walking must accumulate actual
bilateral lift/touchdown cycles at high valid-step yield, first on flat ground.
Only after that pass should speed/direction variation, pushes, and terrain
expand.

### Post-acquisition symmetry shaping

If measured bilateral walking exists but one leg remains persistently
dominant, use a bounded split-belt/error-augmentation analogue:

1. diagnose whether the error is spatial, temporal, load, release, or
   touchdown related;
2. change only one differential challenge;
3. apply the challenge to mirrored left/right cohorts in equal proportion;
4. keep magnitudes small enough to preserve valid bilateral cycles;
5. remove the challenge for washout and retention; and
6. promote only on ordinary flat ground with no asymmetry teacher.

This refinement is blocked before bilateral gait acquisition. It must never
encode “left is weak” or “right is strong” into the global curriculum.
REF-031 and REF-032 support targeted adaptation but also show why separate
symmetry gates are necessary: spatial improvement does not prove temporal or
load symmetry.

REF-033 through REF-036 strengthen the transfer rule. Assistance may help a
targeted swing-knee deficit without improving the whole gait, shaped practice
may improve functional capacity without normalizing spatiotemporal parameters,
and supported treadmill practice may not transfer symmetry to overground
walking. A recent passive-versus-assistive trial also found no clinical
superiority by mode. Dropbear therefore selects aid by measured valid-practice
yield and promotes only in native flat physics with all acquisition aids
removed.

## Prohibited interpretations

- “More epochs” is not rehabilitation dose.
- A phase reward is not measured alternation.
- A teacher-following rollout is not retained skill.
- Static weight symmetry is not dynamic gait.
- Low mechanical power is not success when the robot fails to recover.
- Human clinical dosage is not a PPO hyperparameter.
- Crouch yaw is not authorization for turning locomotion.

## Evidence provenance

The complete source findings, metadata, GRADE assessments, limitations, and
links are in `.aiwg/research/{findings,sources,quality-assessments}/REF-022..036`.
