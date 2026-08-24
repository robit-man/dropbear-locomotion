# Shared Contact Foundation, Height Variation, and Recovery Deployment

- Status: governed shared-foundation curriculum contract; Stage386 launch
  blocked until its new interface/static/zero-update gates pass
- Plant: `dropbear-control-v1`
- Action contract: unchanged 14-value body policy plus independent neck sidecar
- Required parent: immutable, teacher-free strict standing promotion
- Sequence: stand → shared contact foundation → shallow height variation →
  radial recovery → sustained radial ambulation

## 2026-08-23 governed amendment

This amendment supersedes conflicting separate-policy ordering below while
retaining the detailed physical thresholds as mode specifications. Research
REF-055..062 and the local Stage343/385 failures support one finite actor with
internal contact stages; they do not support relaxing physical evidence.

```text
S   verified teacher-free standing parent
F0  one shared actor:
      RETAIN -> TRANSFER_T0 -> COMPLY_T0B -> UNLOAD_T1
      -> STEP_T2 -> TOUCHDOWN -> WALK_T3_MINIMAL
H0  centered and support-shifted shallow height variation with restore
R   measured radial physical recovery
A   sustained radial command tracking
```

T0a, T0b, T1, and T2 remain causally ordered within each rollout and are
reported independently. They may be optimized jointly and no longer require
independent checkpoint lineages. C0/C1 become H0 submodes after first
teacher-off bilateral stepping and remain mandatory before physical pushes.
Every acquisition reference or teacher is training-only, declared, and zero
during deterministic/manual promotion gates.

## Decision

The first new learned stage after strict standing is F0: one actor jointly
acquires the causal preparation-to-step chain while retaining standing. Load
transfer remains measured and must precede same-rollout release; it is not an
open-ended separate promotion blocker. H0 shallow height variation follows
first bilateral stepping. In accordance with repository rule 12, physical
radial perturbations remain blocked until teacher-off T3-minimal and H0 pass.

The ordered ladder is:

```text
S   strict stationary standing
F0  shared actor with RETAIN/T0a/T0b/T1/T2/T3-minimal modes
H0  centered 20 mm height variation, transfer, and full restore
R0  small radial physical recovery after the T3-minimal and H0 gates
A0  sustained radial command tracking after recovery
```

This document supersedes the separate-policy transition in
[12](12_STANDING_TO_OSCILLATORY_TRANSFER_GATE.md). It authorizes only the
definition and gated acquisition of F0/H0; it does not itself authorize CUDA,
walking promotion, terrain, vision-conditioned body control, or pushes.

## What “frozen stage” means

Every promoted stage MUST remain available as an immutable recovery anchor.
Freezing an artifact is not the same as permanently freezing every parameter
in its child.

For each immutable F0/H0/R/A promotion boundary:

1. preserve the exact `.pt`, `params/env.yaml`, `params/agent.yaml`, loaded
   reset, evaluation JSON, code commit, and SHA-256 hashes;
2. start the child from that exact same-lineage checkpoint;
3. reset optimizer and exploration state;
4. retain the parent observation normalizer and action/reference contract;
5. zero-initialize any appended observation columns;
6. warm up a small mode-conditioned residual while the inherited actor and
   normalizer prefix are frozen;
7. unfreeze the output head and final hidden layer only after adjacent
   deterministic checkpoints retain the parent gate;
8. keep standing-anchor samples in every later stage; and
9. roll back to the immutable parent on the first verified regression.

Do not average checkpoints, merge unrelated branches, or resume optimizer
state across a stage boundary. “Latest checkpoint” is never a promotion rule.

## Gate S — mandatory entry condition

The post-standing ladder remains fail-closed until two adjacent checkpoints
from the same lineage pass a deterministic 20-second evaluation with:

- physical standing teacher disabled;
- standing teacher blend disabled;
- zero planar and yaw command;
- gait phase, reciprocal transfer, crouch, push, terrain, and domain
  randomization disabled;
- nominal physics and the promoted physically loaded reset;
- visual upper-torso pitch and roll each within `0.001745 rad` (`0.1 deg`) at
  every frame and in the settled mean;
- whole-body COM projection within `0.005 m` of the area-weighted physical
  support-polygon centroid in each horizontal axis;
- lower-torso projection within `0.005 m` of that centroid in each axis;
- pressure-center error no greater than `0.025 m`;
- root planar displacement no greater than `0.025 m`;
- positive support-polygon margin;
- at least `0.95` contact duty on each leg;
- no fall, non-finite state, foot overlap, lateral-order violation, or
  forbidden contact;
- equal 35 mm neck-sidecar targets with bounded screw spread and velocity; and
- the standing economy envelope preserved.

Both adjacent checkpoints MUST pass the complete gate. A 10-second survival
test, teacher-assisted live lane, viewer impression, training timeout rate, or
fall-free but leaned posture is not sufficient.

## Shared architecture and replay contract

### Actor-visible mode

Before F0 launches, the body actor MUST receive an explicit, mirror-defined
behavior mode:

```text
STAND
TRANSFER_T0
COMPLY_T0B
UNLOAD_T1
STEP_T2
TOUCHDOWN_T2
WALK_T3_MINIMAL
HEIGHT_H0
HEIGHT_TRANSFER_H0
RADIAL_RECOVERY_R0
```

Mode changes the reference and reward route, so it cannot remain hidden from
the actor. It adds observations, never actions. Its left/right mirror is the
identity; chirality remains represented by phase, target load bias, and
per-leg state.

Zero command MUST still mean zero commanded locomotion in T0/H0. Do not
activate transfer by pretending to request `0.10 m/s` walking. The explicit
mode activates the transfer clock and transfer objectives.

### Mode gate versus policy promotion

F0 may sample its internal modes in one training batch. This does not waive
causal eligibility: `COMPLY_T0B` is masked until measured unloading,
`STEP_T2` is masked until valid accepting-foot support, and full swing is
masked until ordered release. Each mode reports separate returns, contacts,
left/right outcomes, gradients, and failures. Only the complete actor may be
promoted; an individual mode score never grants authority by itself.

### Preservation mixture

Every child stage SHOULD begin with:

- `40%` immutable-parent standing anchors;
- `30%` current-stage nominal trajectories;
- `30%` current-stage boundary trajectories.

The standing share MAY decrease to `30%` after two adjacent child checkpoints
retain Gate S, but MUST NOT fall below `25%` before T2. Anchor lanes use the
exact zero-command standing distribution; they do not receive inactive-stage
rewards.

The parent policy remains the rollback artifact. Anchor replay constrains the
child; it does not modify the parent.

### Objective routing

Keep returns and advantages separable for:

1. standing preservation;
2. reciprocal transfer;
3. height trajectory;
4. perturbation recovery;
5. foot release/placement; and
6. efficiency/style.

Hard physical validity is never traded against a scalar reward. Foot
penetration, non-finite state, forbidden contact, and invalid coordinate
commands fail the sample.

## T0a mode — planted reciprocal load-transfer diagnostic

### Purpose

Teach controlled left/right support exchange without changing height,
releasing a foot, or asking for forward progression.

### Distribution

- flat nominal ground;
- zero `vx`, `vy`, and yaw command;
- both feet planted;
- no pushes or dynamics randomization;
- transfer period starts at `1.5 s` and may shorten only to `1.2 s`;
- measured left-minus-right load target begins at amplitude `0.05`, then
  advances through `0.10` to `0.15`;
- lateral COM target begins at ±`0.005 m` and advances to ±`0.010 m`;
- forward COM target remains centered;
- standing height remains the promoted loaded height;
- no periodic knee, hip-swing, foot-clearance, or progression target.

Phase may wait for measured load proof. It MUST NOT count a permanently held
phase as successful transfer.

### Active signals

- complete Gate-S posture, height, support-margin, neck, and drift terms;
- target-minus-measured support bias;
- pressure-center target and error;
- lateral COM target and error;
- valid total foot load;
- mirrored half-cycle completion;
- weak action-rate, slip, effort, and energy costs.

The quiet-standing equal-load objective is inactive in transfer lanes and
remains active only in anchor lanes.

### T0a mode gate

- at least ten complete left/right cycles per evaluation lane;
- each half-cycle reaches its signed load milestone;
- measured load-bias amplitude reaches at least `80%` of the target on both
  sides;
- left/right half-cycle score ratio within `0.90–1.10`;
- both-leg contact duty at least `0.98`;
- zero flight and zero touchdown events after reset settling;
- COM signed support margin at least `0.020 m`;
- dynamic torso pitch/roll no greater than `0.008727 rad` (`0.5 deg`);
- settled centered frames still satisfy strict Gate S;
- height deviation no greater than `0.005 m`;
- no loaded-knee collapse, foot overlap, or persistent side bias; and
- two adjacent checkpoints pass the deterministic transfer evaluator and the
  unchanged strict standing evaluator.

The amplitude-`0.15` mode has an additional bilateral-transfer handoff gate.
At both the nominal and boundary periods, each anatomical leg must spend
more than `1%` of the evaluated horizon below a measured `0.45` load share
while total physical foot load remains valid. The opposite leg therefore
accepts more than `0.55` of measured load. The left/right release-fraction
ratio must be at least `0.90`. This proof is evaluated inside every F0
candidate and causally unlocks `COMPLY_T0B`; it need not exist in a separate
T0a checkpoint. This is deliberately not called full single-leg support.

## T0b mode — planted transfer with knee compliance

### Purpose

Associate knee flexion with measured unloading, not phase alone.

### Distribution

Retain T0a and add:

- unloaded-knee target begins at `0.04 rad` and may advance to `0.08 rad`;
- loaded-knee flexion remains below `0.05 rad`;
- knee target is released only after the same-side load ratio falls below the
  measured release threshold;
- both feet remain planted; toe/heel force may redistribute, but flight is
  not rewarded.

The support measurement is read before the next policy action is applied.
Consequently the valid-load `same-side < 0.45` / `opposite-side > 0.55` proof
causally precedes any action that can begin the knee response. Phase alone
cannot expose or reward the flexion target.

### T0b mode gate

- each anatomical knee flexes only after same-side unloading;
- premature loaded-knee flexion rate below `1%`;
- left/right unloaded-knee range ratio within `0.90–1.10`;
- no fall, foot flight, toe-to-toe narrowing, or contact-order violation;
- T0a load-transfer metrics do not regress; and
- adjacent checkpoints retain strict Gate S.

Historical T0b checkpoints used `119/133` and FSM-v3 metadata. Those widths
remain evidence for their old lineages and are not the F0 contract. Stage386
must declare and test one new F0 width, mirror map, normalizer partition,
mode eligibility mask, and trainable-index set in
`dropbear_walk/stage_observation_contract.py`.

## H0/C0 submode — centered shallow height variation and return

### Purpose

Teach symmetric knee/hip compliance and controlled vertical COM motion without
adding lateral transfer or foot release.

### Reference

Use a minimum-jerk trajectory:

```text
3.0 s descend → 1.0 s hold → 3.0 s ascend → 2.0 s stand hold
```

Initial depth is exactly `0.020 m` below the promoted loaded standing height.
Do not widen the depth until the full cycle passes.

### Distribution

- flat nominal ground;
- zero planar and yaw command;
- centered pressure-center and COM targets;
- both feet planted;
- no transfer oscillator, pushes, terrain, or domain randomization;
- symmetric knee opportunity and the same mechanical limits on both sides;
- `40%` standing anchors retained.

### C0 promotion gate

- `100%` completion of descend, hold, ascend, and stand phases;
- COM-height RMSE no greater than `0.005 m`;
- depth overshoot no greater than `0.005 m`;
- left/right knee-range ratio within `0.90–1.10`;
- bilateral load-bias absolute mean no greater than `0.10`;
- dynamic torso pitch/roll no greater than `0.008727 rad` (`0.5 deg`);
- dynamic COM and lower-torso centroid errors no greater than `0.010 m`;
- every returned stand hold satisfies strict `0.1 deg`/`0.005 m` Gate S;
- both feet retain at least `0.98` contact duty;
- zero foot slide, overlap, or flight; and
- two adjacent checkpoints pass C0 and strict standing.

Depth MAY then advance in separate certified bins:

```text
0.020 m → 0.035 m → 0.050 m
```

Never widen multiple depth boundaries in one promotion.

## H0/C1 submode — shallow height variation with reciprocal transfer

### Purpose

Combine teacher-off bilateral stepping with controlled height variation before
adding external disturbances.

### Distribution

- standing and crouched load-transfer cycles are balanced;
- crouch depth starts at the passing `0.020 m` bin;
- load target starts one certified amplitude below the T0a boundary;
- transfer occurs at top, descent, bottom hold, and ascent in separate
  balanced cohorts;
- no foot release, push, terrain, or command motion.

### C1 promotion gate

- both chiralities pass at every trajectory phase;
- no phase-specific static side bias;
- no loaded-knee collapse during the crouched transfer;
- height, transfer, torso, and support errors pass their parent-stage limits;
- geometric-mean left/right score passes in every cohort;
- strict standing is recovered after every cycle; and
- adjacent checkpoints retain S, all F0 mode gates, and the centered H0 gate.

## T1 through T3 modes — flat support exchange and walking inside F0

Within F0, continue through the support-first causal sequence:

1. alternating 90/10 full support without flight;
2. causal bilateral whole-foot raise;
3. careful foothold-controlled steps at no more than `0.05 m/s`;
4. flat `0.10` then `0.20 m/s`;
5. measured bilateral lift/touchdown cycles and steady flat progression.

The modes may train in one actor, but an individual lane may not enter a later
action opportunity before its earlier physical proof. Do not use physical
perturbations, broad command bins, or terrain to discover basic support
alternation.

### Required full-support and foot-raise sequence

“Full support” has an exact measured meaning here. Each half-cycle must:

1. return through valid double support;
2. move COM and capture point into the intended stance foot's physical
   polygon with at least `0.010 m` signed margin;
3. hold swing-side load at or below `0.10` and stance-side load at or above
   `0.90` for at least `0.12 s`, with valid total foot load;
4. only after that proof, allow the unloaded knee/hip release;
5. raise the entire swing foot to at least `0.020 m` terrain-relative
   clearance for at least `0.08 s`;
6. touch down exclusively and recover double support; and
7. repeat the mirrored sequence on the other leg.

T1 acquires steps 1–3 while retaining toe or heel contact and gives no flight
credit. T2 acquires steps 4–7. Promotion requires at least four complete
left-to-right-to-left cycles per 20-second episode, at least two causally
valid lift/touchdown events per foot, left/right completion ratio within
`0.90–1.10`, zero
crossing/penetration, zero falls, and retention of S plus all earlier F0 modes.
Knee range, phase reward, a momentary force dip, or an airborne foot without
the preceding stance proof cannot satisfy this gate.

The machine-readable thresholds live in
`config/dropbear_full_support_cycle_v1.yaml`. Deterministic T1/T2 promotion
must be produced by `scripts/evaluate_stage71_full_support_cycle.sh` and pass
`scripts/check_stage71_full_support_cycle_gate.py`. Two adjacent passing
checkpoints are bound and promoted by
`scripts/promote_stage71_full_support_pair.py`; every evaluation JSON records
the absolute checkpoint path and SHA-256 it actually loaded. The evaluator
snapshots the exact causal state before Isaac Lab resets a completed lane;
the checker recomputes every decision from those metrics and does not trust a
producer-supplied `passed` bit. Whole-sole terrain penetration is audited
beyond a declared `0.002 m` numerical contact tolerance.

The active T1/T2 objective continuously tracks measured left-minus-right foot
load: zero at double support, signed `0.80` at the 90/10 peak, and back through
zero before the mirrored half-cycle. At the peak, both COM and capture point
must be at least `0.010 m` inside the accepting sole. Inherited objectives
that center COM, capture point, or pressure between both feet are disabled in
T1/T2 because they directly oppose full transfer. Torso verticality, loaded
upper-torso height, combined support margins, COM-to-pressure alignment,
loaded-knee extension, effort, energy, and the standing-anchor versions of
those center objectives remain active.
`DROPBEAR_STANDING_CENTER_REWARDS_STAND_ONLY=1` masks combined-foot
centering only from `UNLOAD_T1`/`STEP_T2`; it does not weaken immutable
`STAND` replay.

T2 cannot profit by parking indefinitely at a proven 90/10 peak: its dense
acquisition return is suspended until causal release, whole-sole clearance,
exclusive touchdown, and double-support return occur. Flight credit comes
only from those measured events. Continuous reciprocal tracking resumes
during the return to double support so the policy learns the transfer back
instead of replaying a time-only pose.

## R0 — radial velocity recovery

Radial recovery starts only after T3-minimal and H0 pass their teacher-off
actor-only deterministic and manual gates. Preserve standing, transfer,
height-variation, release, and walking anchors while
introducing one disturbance boundary at a time:

```text
Δv = 0.02 m/s → 0.04 m/s → 0.06 m/s → 0.08 m/s
```

- sixteen balanced planar direction sectors;
- one zero-impulse anchor stratum for every seven perturbed strata;
- fixed standing height initially;
- ankle/hip/arm recovery is permitted;
- foot repositioning is permitted only as recovery, not rewarded as gait;
- height loss, capture-point margin, COM recovery time, support-polygon
  recovery, foot safety, and direction-stratified success are measured.

The existing Stage 71ax recovery design supplies the radial evaluator and
recovery metrics, but its historical checkpoints and old reset are not legal
parents. R0 MUST be regenerated from the promoted current-lineage T3
checkpoint and reset.

## After R0

After the bounded radial recovery gate passes:

1. add backward/lateral/yaw command bins one boundary at a time;
2. add stronger pushes and narrow dynamics randomization;
3. add boxes;
4. add uneven ground; and
5. add stairs.

The full human-rehabilitation evidence translation, including complete
crouch cycles, active-arm evaluation, feedback fading, and held-out
perturbation tests, is normative in
[19](19_HUMAN_REHAB_INSPIRED_MOBILITY_CURRICULUM.md).

## Monitoring and viewer contract

The exact-state viewer MUST display:

- source run, rollout/update clocks, and source environment;
- teacher/learned control mix;
- manual checkpoint name;
- active behavior mode and cohort;
- target/measured load bias;
- target/measured COM lateral shift;
- target/measured height and trajectory phase;
- left/right load ratio and knee flexion;
- support margin, torso pitch/roll, and lower-torso error;
- falls, overlap, premature knee flexion, and gate failures; and
- per-objective losses without artificial endpoint anchors.

Manual mode MUST remain a teacher-free local rollout of the checkpoint named
on the button. Exact mode MAY show assisted training only when the assistance
fraction is stated explicitly.

## Rollback and no-go rules

Immediately stop the child and return to the immutable parent if:

- strict standing regresses on either adjacent checkpoint;
- reward improves while the requested transfer/height trajectory is inactive;
- one chirality completes while the other remains static;
- a loaded knee flexes before support transfer;
- the child learns a folded-knee or backward-arched equilibrium;
- mode or target channels are not actor-visible;
- observation adaptation changes inherited outputs before training;
- anchor lanes receive new-stage rewards;
- the neck enters the body action vector;
- a foot penetrates, overlaps, crosses, or changes lateral order;
- any stage begins from an unpromoted or rejected branch; or
- a new boundary is widened before the current one passes.

## Implementation prerequisites

The curriculum definition is complete, but Stage386 F0 launch remains
intentionally blocked until these repository capabilities are verified:

1. actor-visible behavior mode with a mirror involution test;
2. zero-command transfer activation that does not activate gait during
   `STAND`;
3. standing-anchor versus active-stage reward routing;
4. target lateral COM/pressure-center observation and reward;
5. deterministic per-mode F0 and H0 evaluators with bilateral cohort metrics;
6. same-lineage observation adaptation with zero appended columns;
7. a promotion manifest binding checkpoint, reset, environment, plant, code,
   evaluator, and hashes.

8. finite transition and wall-clock budgets plus one predeclared pivot limit;
9. explicit zero-assistance evaluation when a reference/teacher is used.

No future agent may bypass a missing prerequisite by setting every command
threshold to zero globally or by calling a teacher/reference rollout a learned
actor pass.
