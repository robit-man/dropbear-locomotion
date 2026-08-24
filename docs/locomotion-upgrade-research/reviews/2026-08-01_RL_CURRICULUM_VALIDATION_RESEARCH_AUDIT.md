# RL curriculum and validation research audit

Date: 2026-08-01
Scope: `dropbear-control-v1`, standing preservation through robust symmetric
flat walking and the later robustness bridge
Review type: independent repository re-audit plus fresh primary-literature
validation
Code changes or training launched by this review: none

## Executive verdict

**The strategy is substantially aligned with modern locomotion research, but
the current policy is not ready to leave T0a.**

The earlier architectural blockers have been corrected in the working tree:

- the planted-transfer clock is now fail-closed on both support acquisition
  and return to double support;
- support proof uses one current simulator sample from exactly the four
  physical control-v1 foot bodies;
- proof has dwell, hysteresis, bilateral contact, total-load, support-geometry,
  torso, height, speed, clearance, and forbidden-contact validity checks;
- the actor sees a nine-channel mirrored finite-state description of the gate;
- a timeout terminates the active-stage sample and cannot advance phase;
- the deterministic evaluator consumes the same current-step load estimator
  and records proofs, completions, timeouts, unsafe crossings, and maximum wait;
- new actor observation columns are zero at warm start while inherited actor
  weights, sidecars, normalizer prefix, and normalizer count remain frozen.

Those are real improvements, not yet a learned result. The only currently
eligible behavioral parent remains:

```text
logs/rsl_rl/dropbear_velocity/
  2026-08-01_08-28-29_stage71be_t0a_graded_amplitude_bounded_acquisition_3gpu/
  model_74.pt
SHA-256 a4bf226a46eda3c19eaee56f1b1a960dfc84b72d42b5af7a18e0ff907d0fc411
T0a support amplitude 0.07125 of the required 0.15 handoff
```

That is `47.5%` of the T0a amplitude ladder. It proves bounded planted load
transfer under the older ungated interface. It does not prove the new causal
gate, full single support, foot release, crouching, walking, robustness, or
sim-to-real readiness.

As of this audit, the current gate contract is
`causal-planted-transfer-fsm-v3`, but there is no v3 child with a passing
nominal/boundary/standing evaluation pair. The v3 architecture diagnostic on
the old model-74 parent correctly fails closed at the first uncompleted
support request: one left-side timeout, zero proofs, zero completions, zero
unsafe crossings, and mean episode length about `0.64 s`. That is evidence
that the safety mechanism works; it is not policy convergence. Earlier
model-75/model-76 causal children declare v1 metadata, terminate at the same
first timeout, and are neither interface-compatible nor behaviorally eligible
for v3 promotion.

There is also a newly exposed **downstream interface blocker**. The v3 causal
child is `117/131`, but the current T0a promotion script, execution directive,
T0b launcher, and T0b promotion script still hard-code the older T0a
`108/122` and T0b `110/124` widths. A successful v3 child could therefore not
be promoted or passed to T0b by the current pipeline. The preferred repair is
to make the nine causal columns a persistent same-lineage interface and append
the two T0b columns as `117/131 -> 119/133`. Removing learned causal columns
would require an explicit function-preserving distillation and complete
re-evaluation; silently dropping them is invalid.

The correct stage order remains:

```text
S loaded standing
  -> T0a planted reciprocal load transfer
  -> T0b load-conditioned planted knee compliance
  -> C0 centered shallow crouch
  -> C1 crouch plus reciprocal transfer
  -> T1 causal 90/10 single-support acquisition without flight
  -> T2 causal bilateral release / lift / clearance / touchdown
  -> T3 flat walking at 0.05, then 0.10, then 0.20 m/s
  -> broader planar/yaw commands
  -> radial pushes and dynamics robustness
  -> boxes, uneven terrain, and stairs
```

This exact sequence is a conservative Dropbear engineering contract, not a
result proved by the literature. Research strongly supports its ingredients:
function-preserving transfer, explicit symmetry, measured contact feedback,
progressive task difficulty, teacher-free deployment evaluation, temporal
context for hidden dynamics, and statistical replication. It does not show
that every robot must place crouch before single support, nor does it supply
Dropbear's numerical thresholds.

**Immediate decision:** first declare and implement the persistent v3
checkpoint-width contract, then run the full Stage-70 suite. Architecture work
may proceed to one bounded v3 adapter experiment after those preconditions.
T0b, crouch, single support, release, walking, pushes, and terrain remain
blocked until a v3 T0a child passes identical deterministic nominal, boundary,
standing, and manual-viewer gates. A three-A100 distributed update is one
training run, not three independent seeds.

## Revalidation delta

The first version of this audit found four P0 defects. Their present status is:

| Earlier finding | Current evidence | Status |
|---|---|---|
| Timeout advanced phase without proof | v3 latches failure, holds pre-transition phase, emits one timeout, and terminates the active cohort | Resolved in architecture |
| Runtime used current force while evaluator used history maximum | `physical_foot_load_sample` rejects history tensors and is shared by runtime rewards, FSM, and evaluator | Resolved for flat ground |
| Hybrid gate state was hidden from a feed-forward actor | Nine actor channels expose approach/hold/return/failure, chirality, latch, dwell, wait, and prior-half success | Resolved in architecture |
| Proof was one threshold sample | v3 adds continuous dwell, hysteresis, bilateral contact and physical-validity checks, then requires a double-support-return dwell | Resolved in architecture |

“Resolved in architecture” deliberately does not mean “trained” or
“promoted.” The next missing evidence is a new v3 child and its full
teacher-free behavior gate.

## Audit method and limits

The local review covered:

- `AGENTS.md` and the control-v1 execution directive;
- the current T0a causal launch, progress-reward launch, base T0a launch, and
  deterministic evaluator;
- the physical-foot load estimator, staged phase FSM, observations, rewards,
  terminations, symmetry transform, checkpoint adapter, appended normalizer,
  and child audit;
- the current model-74 v3 diagnostic and older causal child artifacts;
- the stage-order and promotion documents.

Focused non-simulation contract tests were run because they do not mutate
training state:

```text
65 passed:
  physical-foot load, reference/FSM, behavior cohorts, checkpoint contract

61 passed:
  appended normalizer, causal child audit, T0 adapter, checkpoint adapter

Total: 126 passed, 0 failed
```

The full Stage-70 simulator suite was not run by this research audit. No PPO,
Isaac simulation, evaluation rollout, viewer, publication, or hardware action
was started. Artifact statements are limited to files directly inspected.

Fresh online checks used primary papers, official proceedings, journal pages,
and arXiv author manuscripts. Strong recommendations use at least two sources
where possible. The exact observation-freezing method and exact curriculum
thresholds have only indirect research support; they are identified as local
interface invariants rather than presented as consensus results.

## Actionable alignment matrix

`ALIGNED` means the current design matches both the local contract and the
best available research direction. `PARTIAL` means the mechanism is present
but evidence or an important system-level check is missing. `DIVERGES` means a
current claim or rule conflicts with the evidence.

| Area | Local implementation/evidence | Verdict | Required action |
|---|---|---:|---|
| Mechanical lineage | Pinned control-v1 mechanism, explicit 22 locomotion motors, six neck sidecar actuators, passive/closure coordinates excluded from policy authority | **ALIGNED** | Keep every later policy on this exact plant and action contract |
| Fresh residual initialization | New residual policies must use a zero actor output head | **ALIGNED** | Retain for genuinely fresh residual actors; audit exact zero before the first rollout |
| Same-lineage observation append | Model 74 is preserved by zeroing only the nine new input columns; the whole output head is not zeroed | **ALIGNED** | Do not zero the whole actor at this boundary because that would destroy the verified parent function |
| Warm-start adapter | Source path/SHA, widths `108/122 -> 117/131`, frozen actor/sidecars, reset optimizer/exploration, authorized suffix `15..23` | **ALIGNED in code; unverified for v3 child** | Require a fresh v3 child audit before behavioral grading |
| Downstream interface propagation | T0a promotion/T0b scripts and directives still require old `108/122 -> 110/124` widths and reject a v3 `117/131` child | **DIVERGES / blocking integration defect** | Prefer persistent causal columns and update the boundary to `117/131 -> 119/133`; otherwise perform explicit distillation and full re-evaluation |
| Actor normalizer preservation | Prefix and global count frozen; appended moments accumulated per channel; zero-preserving mean | **ALIGNED as a mathematical interface invariant** | Keep byte-exact audit; document that literature support is indirect, not locomotion-specific |
| Critic during adapter warm-up | Critic is expanded and remains trainable while deterministic actor behavior is frozen | **PARTIAL** | Record critic deltas, value loss, explained variance, and advantage scale; bound warm-up before actor unfreeze |
| Physical support load | Exact four named foot bodies, current `[N,B,3]` sample, compressive world-Z normal load, explicit left/right reduction | **ALIGNED for flat ground** | Before terrain, replace world Z with verified per-environment surface normals and test their mirror transform |
| Causal support FSM | Fail-closed proof dwell, hysteresis, physical validity, double-support-return dwell, bounded wait, reset-cleared state | **ALIGNED in architecture** | Obtain a passing v3 child; never promote a timeout or phase-only transition |
| Causal reward | Positive bounded error reduction is active in the progress-only launcher; proof/dwell/return/timeout event weights remain zero for the ablation | **PARTIAL** | Keep the first run single-axis, then add small event/terminal shaping only if traces show sparse-credit failure; freeze each reward contract per comparison |
| Actor symmetry | Strict mirror projection at rollout/update plus mirrored augmentation/loss; v3 gate chirality signs are explicit | **ALIGNED** | Continue per-side reporting and mirror-involution tests for every appended channel |
| Critic/reward/reset symmetry | Augmentation exists, but numerical critic invariance and per-rank reward/reset/event parity are not promotion artifacts | **PARTIAL** | Add critic invariance residual, mirrored return/termination parity, and per-rank chirality counts to audits |
| Stage ordering | S → T0a → T0b → C0/C1 → T1 → T2 → T3, flat before pushes/terrain | **ALIGNED as conservative engineering; evidence moderate on exact order** | Advance one gate at a time and retain all earlier gates; do not claim the literature mandates C0/C1's exact position |
| Feed-forward versus recurrent | Actor-visible finite-state gate removes the immediate T0a aliasing reason for recurrence | **ALIGNED for T0a** | Stay feed-forward now; test short history/adaptation or recurrence only when held-out latency/dynamics evidence justifies it |
| Privileged learning | Asymmetric actor/critic and acquisition sidecars are allowed; promotion is teacher/controller free | **ALIGNED in principle** | Emit machine-readable teacher/privilege ablation and ensure actor/export never consumes critic-only state |
| Deterministic adjacent evaluation | Evaluator has exact causal metrics and 64-by-20-second launch modes | **PARTIAL** | Produce two adjacent passing v3 checkpoints under an identical seed/horizon manifest; no such pair exists |
| Evaluation horizon contract | `AGENTS.md` says 64-by-10 seconds; current T0a scripts use 64-by-20 seconds | **DIVERGES in documentation** | Choose one canonical manifest—prefer the stricter 20 seconds here—and update every authority/reference |
| Independent replication | Directive permits “three independent seeds or a distributed three-A100 run” | **DIVERGES from statistical evidence** | Treat DDP as throughput only; require at least three genuinely independent initialization/training seeds for a robustness claim |
| Domain randomization timing | Disabled through the flat symmetric foundation; planned after command expansion/push diagnostics | **ALIGNED with one defensible side of mixed evidence** | Add one measured randomization family at a time after T3; retain nominal anchors and held-out parameters |
| Sim-to-real readiness | Accurate closed-chain plant and manual-path gate are strong foundations; no hardware validation or current robustness distribution | **PARTIAL / no sim-to-real claim** | System-identify actuator, delay, friction, sensing, payload, and battery effects; validate on hardware only after safety gates |
| Manual viewer | Exact checkpoint path/SHA and complete loaded reset are mandatory | **ALIGNED as systems validation** | Run after automated gates on the exact candidate; viewer plausibility never substitutes for population evidence |

## 1. Residual initialization, warm starts, and adapters

The project correctly distinguishes two different transitions.

### Fresh residual policy

For a new residual actor around a verified mechanical reference, zeroing the
output head preserves the reference action exactly at initialization. This is
not merely a stylistic preference: a random residual mean changes the closed
loop before PPO has observed one sample. Residual RL supports learning a
correction around an existing controller, while function-preserving network
transfer work supports starting a larger network with the old network's exact
function. [Johannink et al., 2018](https://arxiv.org/abs/1812.03201)
[Chen, Goodfellow, and Shlens, 2016](https://arxiv.org/abs/1511.05641)

### Same-lineage appended observations

The current T0a causal transition is different. It starts from an already
trained model-74 policy and appends nine observations. Zeroing the entire
actor output head here would erase the verified parent. The correct
function-preserving operation is what the launcher implements:

- load the exact SHA-bound actor, critic, actor normalizer, and sidecars;
- append zero first-layer columns to actor and critic;
- keep the existing output mapping untouched;
- freeze the inherited actor and sidecars;
- train only the nine new actor input columns during adapter warm-up;
- reset optimizer and exploration state.

Net2Net gives direct support for function-preserving network expansion, and
Progressive Neural Networks supports freezing prior features while learning a
new transfer path. Neither paper studies this exact PPO normalizer interface
or a closed-chain biped, so the transfer is conceptual rather than empirical
proof for Dropbear. [Net2Net](https://arxiv.org/abs/1511.05641)
[Progressive Neural Networks](https://arxiv.org/abs/1606.04671)

### Observation normalizer

Freezing the inherited actor normalizer is locally necessary. If the old
means or variances move, every inherited normalized feature changes even when
the network weights are byte-identical; the warm start is no longer
function-preserving. Independently accumulated moments for appended channels
avoid that hidden policy change.

This exact rule is **not strongly established by locomotion literature**. It
follows from the affine normalization equation and the project's checkpoint
contract. Net2Net and progressive networks support preservation and frozen
transfer only indirectly. The report therefore treats prefix/count freezing
as a high-confidence mathematical interface requirement with weak direct
external evidence, not as a published locomotion best practice.

The current child audit is strong on the actor side: inherited tensors and
normalizer prefix/count must be byte exact; sidecar prefixes must be exact;
new sidecar columns must remain zero; only authorized new actor columns may
change. It should be extended to report, not necessarily freeze, critic
changes. A trainable critic does not alter deterministic actions, but a badly
shifted value function can corrupt advantages when the actor is later
unfrozen.

### Downstream interface continuity

The function-preservation argument applies across every later stage, not just
the first v3 append. Current downstream tooling predates the causal FSM:

```text
current causal T0a candidate:       actor 117 / critic 131
current T0a promotion expectation:  actor 108 / critic 122
current T0b parent expectation:      actor 108 / critic 122
current T0b child expectation:       actor 110 / critic 124
```

This is a blocking contract mismatch. If the nine causal channels help the
actor complete T0a, deleting them changes its input function and invalidates
the evidence. The low-risk path is:

```text
T0a v3: 117 / 131
  -> T0b: append two mirrored knee-error channels
  -> T0b: 119 / 133
```

The gate channels may become inactive identity/zero channels in a later
behavior mode, but they should remain in the checkpoint interface unless a
separate distillation proves an old-width student. Promotion manifests,
checkpoint loaders, mirror signs, normalizer metadata, C0 entry checks, and
all downstream width assertions must agree before the v3 lineage is described
as deployable.

## 2. Causal contact logic and reward credit

Periodic priors are useful, but elapsed phase cannot certify physical gait.
Cassie policies have learned multiple gaits from periodic reward composition,
and contact-conditioned objectives make hybrid contact goals more explicit.
Together they support the project's “rhythmic proposal plus measured contact
completion” design. [Siekmann et al., 2020](https://arxiv.org/abs/2011.01387)
[Ciebielski, Burgio, and Khadiv, 2024](https://arxiv.org/abs/2408.00776)

The v3 implementation now has the right causal sequence:

```text
approach intended support peak
  -> hold before opposite-leg authority
  -> verify current physical load and geometry continuously for 0.06 s
  -> latch this half-cycle only
  -> advance toward the half-cycle boundary
  -> verify balanced double support continuously for 0.04 s
  -> complete the half-cycle and clear the latch

any 0.25 s support/return timeout
  -> latch failure
  -> do not cross the held transition
  -> terminate active T0a sample
```

The shared estimator also resolves a serious source of false proof. It
accepts only a current `[N,B,3]` tensor, reorders the exact four named bodies
left-left-right-right, uses compressive normal force for load share, and keeps
magnitude/shear as diagnostics. A prior impact in sensor history can no longer
masquerade as present support.

For the first v3 learning attempt, the progress-only reward is a reasonable
ablation. It gives credit only for a bounded decrease in normalized support
error, only on a new simulator step, only while physical validity and
bilateral contact hold. Remaining near a peak produces zero progress credit;
reset discontinuity cannot earn credit. The inherited reciprocal target term
still supplies dense direction, and gate failure terminates the sample.

It is not yet a complete reward contract. Before a longer run, inspect
component traces for four failure modes:

1. terminal timeout return must be worse than any strategy that begins valid
   progress;
2. oscillating toward and away from the target must not farm one-sided
   positive progress;
3. support proof and return to double support must be learned, not merely the
   approach to the threshold;
4. the reward and termination trace must be exactly mirrored across left and
   right lanes.

If the bounded progress-only update cannot acquire proofs, the next ablation
should add a small proof-dwell contribution, then a one-shot proof event, then
a smaller double-support-return event. A timeout penalty may be redundant with
the existing termination penalty, so its marginal effect should be measured
rather than assumed. Do not tune all five weights in one run.

Human walking studies independently support using COM state, center-of-
pressure action, and foot placement as complementary feedback rather than
pinning one absolute pose. [Reimann et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5325219/)
[Reimann and Bruijn, 2024](https://doi.org/10.1371/journal.pcbi.1011861)

## 3. Symmetry: hard actor structure plus measured bilateral outcomes

The current actor path is stronger than a symmetry reward alone. It evaluates
the state and its mirrored counterpart, maps the mirrored action back, and
averages them with projection strength one. PPO rollouts and update-time
distributions use the same projected mean. Mirrored data augmentation and a
small mirror loss are also enabled.

Direct comparative legged-locomotion research found strictly equivariant
policies more sample efficient and robust than unconstrained and augmentation-
only baselines. A recent humanoid preprint reports the same direction, but it
should be treated as corroborating preprint evidence rather than settled
consensus. [Su et al., IROS 2024](https://arxiv.org/abs/2403.17320)
[Nie et al., 2025 preprint](https://arxiv.org/abs/2508.01247)

The new gate transform is explicit: only anatomical stance chirality changes
sign; relative approach/hold/return/failure/latch/progress fields are
side-invariant. This is the right representation. Promotion still needs
outcome symmetry, because an equivariant policy can interact with asymmetric
physics or reset distributions and produce unequal gait.

Add these machine-readable symmetry checks to every candidate:

- observation and action mirror are involutions;
- `pi(Ms) = M pi(s)` residual is near numerical precision;
- value residual `V(Ms)-V(s)` is reported even if the critic is trained with
  mirrored augmentation rather than a strict invariant architecture;
- reward, termination, proof, timeout, and reset-cohort counts mirror exactly
  under synthetic paired traces;
- every distributed rank has balanced `0.0/0.5` phase cohorts;
- worst-side or geometric-mean success, not global mean, governs promotion.

Strict symmetry has a caveat. If hardware or randomization contains an
unobserved asymmetric defect, exact equivariance can prevent compensation.
The first remedy should be an observed, mirror-defined dynamics context or
adaptation latent—not silently disabling symmetry. Su et al. explicitly
discuss this tradeoff. Nominal acquisition randomization should remain paired
left/right; truly asymmetric hardware distributions belong in later
robustness evaluation and adaptation.

## 4. Curriculum ordering

The literature supports curricula and progressive task difficulty, but it
does not identify one universal biped stage graph. Massively parallel
locomotion work uses terrain/command curricula; recent humanoid work also
pretrains on flat trajectories before uneven-terrain RL. [Rudin et al.,
2021](https://arxiv.org/abs/2109.11978) [Radosavovic et al.,
2024](https://arxiv.org/abs/2410.03654)

For Dropbear, the local order is defensible because each boundary isolates a
specific hybrid-contact capability:

- T0a proves reciprocal load movement with both feet planted;
- T0b permits small knee compliance only after measured unloading;
- C0/C1 prove height change and recovery without losing posture or bilateral
  transfer;
- T1 proves full support before any flight;
- T2 proves ordered release, clearance, touchdown, and return;
- T3 introduces sagittal displacement only after both chiral cycles exist.

This avoids using terrain to hide a flat-ground limp and avoids asking a
random policy to discover support, release, clearance, and translation at
once. The exact insertion of C0/C1 before T1 is project-specific. It should be
kept because it is now part of the safety contract, but evaluated as an
ablation-backed engineering choice—not described as biologically required.

Every boundary must preserve earlier gates. If crouch damages T0a, or T1
damages loaded height/upright posture, reject the child and return to the last
passing same-lineage parent. Never use a failed gait branch as the next warm
start.

## 5. Feed-forward, finite history, and recurrence

There is strong evidence that temporal context helps legged policies infer
unobserved dynamics and contact changes. Dual-history biped control, RMA/A-RMA,
recurrent perceptive locomotion, and history-based humanoid control all use
recent proprioceptive/action sequences or recurrent state for adaptation.
[Li et al., IJRR](https://journals.sagepub.com/doi/10.1177/02783649241285161)
[RMA](https://arxiv.org/abs/2107.04034) [A-RMA](https://arxiv.org/abs/2205.15299)
[Miki et al., 2022](https://arxiv.org/abs/2201.08117)

That evidence does not mean T0a should immediately become recurrent. The
original partial-observability problem was mostly self-inflicted by a hidden
gate. The new nine channels expose its finite state directly, preserve the
feed-forward warm start, and are easier to reset, mirror, export, and audit.

Recommended decision rule:

1. train and evaluate the explicit feed-forward FSM first;
2. if held-out traces still show identical observations requiring different
   actions, append a short, mirror-defined history or dynamics estimate;
3. use recurrence/transformers only when a controlled comparison improves
   adjacent deterministic gates and latency/dynamics strata;
4. if recurrence is introduced, reset hidden state with every complete loaded
   reset and add hidden-state replay, mirror, export, and viewer parity gates.

Longer history is more compelling later for actuator delay, payload, friction,
rough terrain, and degraded perception than for the current nominal planted-
transfer acquisition.

## 6. Privileged learning and distillation

Privileged teacher/student or asymmetric actor/critic training has strong
locomotion precedent. Challenging-terrain controllers have trained a teacher
with contact, force, terrain, friction, or disturbance information and then
deployed a proprioceptive student; newer humanoid work likewise reports
sample-efficient privileged learning and hardware transfer. [Lee et al.,
2020](https://arxiv.org/abs/2010.11251) [Wu et al.,
2024/2025](https://arxiv.org/abs/2402.06783) [RMA](https://arxiv.org/abs/2107.04034)

The project is aligned when it uses:

- a critic with privileged simulator state during training;
- acquisition-only reference or teacher actions;
- a student actor limited to deployable observations;
- teacher/controller scale exactly zero in deterministic promotion, viewer,
  export, and hardware paths.

Each checkpoint should record:

```text
actor observation names/width
critic-only observation names/width
teacher/reference source SHA
teacher and rollout-blend scales
external controller flags
residual scale and action clamps
loaded-reset artifact SHA
normalizer provenance
deterministic policy flag
```

For future D455/terrain perception, a privileged terrain/contact teacher and
proprioceptive/visual student are research-aligned. Perception must remain a
parallel aid rather than the only balance signal. Miki et al. show why:
exteroception enables anticipation but can degrade under occlusion, lighting,
reflectance, vegetation, snow, or water, so robust fusion must fall back to
proprioception. [Miki et al., 2022](https://arxiv.org/abs/2201.08117)
[Lee et al., 2020](https://arxiv.org/abs/2010.11251)

Privileged terrain learning is premature for T0a. It would add an unrelated
axis before nominal bilateral support is proved.

## 7. Deterministic adjacent evaluation and independent seeds

Deterministic population evaluation answers whether a particular checkpoint
executes the intended closed-loop behavior. Adjacent checkpoints answer
whether a passing point is locally stable across updates. Neither answers
whether training is reproducible across random initialization and sampling.

Deep-RL results can change materially across seeds and implementations, and
point estimates from few runs can produce unreliable conclusions. Henderson
et al. call for standardized reporting and significance measures; Agarwal et
al. recommend interval estimates, performance profiles, and robust aggregates
such as the interquartile mean. [Henderson et al.,
2018](https://arxiv.org/abs/1709.06560) [Agarwal et al.,
NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)

The promotion stack should therefore have four distinct layers:

1. **Interface gate:** exact plant/action/reset/observation metadata, finite
   tensors, child-delta audit, and causal trace parity.
2. **Adjacent deterministic gate:** two consecutive same-lineage checkpoints,
   identical 64-environment seeds, nominal physics, teacher-free, and the same
   horizon.
3. **Long-horizon sentinel:** a smaller population for at least `60 s` or
   `>=100` complete cycles to detect slow drift/camping.
4. **Independent training replication:** at least three independent seeds,
   with bootstrap intervals, worst-leg results, and robust aggregate metrics.

A single distributed three-A100 PPO job has one initialization, one optimizer
trajectory, and synchronized gradients. It increases throughput and batch
size; it does not provide independent evidence. The directive's “three seeds
or one verified distributed run” wording should be changed. A distributed run
may satisfy the throughput requirement, never the replication requirement.

The 10-second versus 20-second conflict must also be removed. Twenty seconds
is the stronger current T0a protocol and satisfies the user's minimum, but an
adjacent comparison is invalid if horizons or seed sets change silently.
Store a canonical evaluation manifest and SHA-bind both checkpoints to it.

The manual viewer remains mandatory because it tests the actual checkpoint
resolver, complete loaded-state reset, action interface, and absence of hidden
assistance. It is a systems gate, not a statistical estimator. Generate a GIF
only from that exact rollout and name it with checkpoint SHA plus evaluation
manifest.

## 8. Domain randomization and sim-to-real

The evidence on randomization timing is genuinely mixed:

- Hwangbo, Rudin, RMA, and terrain-learning systems show that dynamics,
  actuator, terrain, and sensor variation can support robust transfer and
  adaptation. [Hwangbo et al., 2019](https://arxiv.org/abs/1901.08652)
  [Rudin et al., 2021](https://arxiv.org/abs/2109.11978)
- Cassie work reports successful transfer without dynamics randomization when
  iterative model/controller details were strong. [Xie et al.,
  2020](https://proceedings.mlr.press/v100/xie20a.html)
- Robust perceptive locomotion shows that training on simpler domains can
  generalize surprisingly far, while exteroceptive systems still need explicit
  degradation handling. [Lee et al., 2020](https://arxiv.org/abs/2010.11251)
  [Miki et al., 2022](https://arxiv.org/abs/2201.08117)

The current choice—repair nominal symmetry before broad randomization—is
therefore defensible. Terrain is not a reliable cure for a chiral flat gait;
it can make the same defect look task-dependent.

After T3, use this robustness ladder:

1. hold out measured friction, actuator-strength, latency, mass, sensor-noise,
   and payload strata as evaluation only;
2. add one training family at a time with nominal anchors and left/right-
   paired parameters where physics should be symmetric;
3. require non-regression on S through T3 and improvement on held-out strata;
4. add bounded radial impulses, then broader commands;
5. add boxes, uneven terrain, and stairs in separate difficulty bins;
6. on terrain, provide verified local surface normals to the authoritative
   foot-load estimator instead of continuing to use world Z;
7. later train an adaptation/history module for latent dynamics and perception
   degradation.

Before claiming sim-to-real, identify distributions from the real robot:
motor strength and saturation, command/observation delay, encoder and IMU
noise/bias, foot friction/contact compliance, closed-chain backlash and
damping, payload/COM, battery voltage, thermal behavior, and dropped/stale
sensor frames. Preserve nominal simulation as an anchor and keep a held-out
hardware-inspired parameter set. Simulation gates and viewer playback do not
constitute hardware transfer evidence.

## Current T0a go/no-go protocol

### Architecture authorization

The architecture is eligible for one bounded v3 experiment only if all of the
following remain true at launch:

- T0a promotion, T0b warm-start, T0b promotion, and directive documents share
  one declared v3 carry-forward interface (`117/131 -> 119/133` is the
  preferred contract);
- source path and SHA resolve to the exact model-74 parent;
- gate metadata is v3 and uses the exact current-foot-load contract;
- actor/critic widths are `117/131` after the nine-column append;
- inherited actor, sidecars, actor normalizer prefix, and actor normalizer
  count are byte exact;
- only actor suffix indices `15..23` are trainable;
- new actor columns start at exact zero;
- optimizer and exploration are reset;
- residual scale stays `0.05` for this model-74 lineage;
- swing, foot release, crouch, velocity, pushes, terrain, and domain
  randomization remain disabled;
- the full Stage-70 suite and focused causal tests pass.

### Bounded learning hypothesis

Use the progress-only launcher as a single-axis test. Three GPUs may accelerate
the synchronized update, but the run remains one experiment. After each
checkpoint:

1. run a short diagnostic to reject interface/non-finite/instant-timeout
   defects;
2. if viable, run nominal, boundary, and standing deterministic populations
   under one manifest;
3. reject immediately on any timeout, unsafe crossing, fall, non-finite,
   touchdown, posture/height/margin regression, or unilateral completion;
4. never continue from a rejected child;
5. if two adjacent children pass, run the exact manual path;
6. only then continue the amplitude ladder toward `0.15`.

The current parent failing at the first v3 timeout is expected. The learning
question is whether authorized new columns create bilateral proofs and returns
without degrading the inherited standing/load-transfer behavior. Episode
length or PPO loss alone cannot answer that.

## Evidence conflicts and weakly supported choices

- **Normalizer freezing:** strong mathematical and local checkpoint rationale;
  weak direct locomotion literature. Keep it, but describe its provenance
  honestly.
- **Exact C0/C1 placement:** sensible mechanism-specific decomposition; not a
  universal published ordering.
- **Strict symmetry versus asymmetric hardware:** strict equivariance improves
  nominal learning, but unobserved asymmetry can limit compensation. Prefer an
  observed mirrored context before relaxing the structure.
- **Reference-guided versus reference-free learning:** examples can improve
  acquisition and recovery, while periodic/contact objectives reduce
  overconstraint. The justified compromise is reference-assisted acquisition
  with teacher-free promotion.
- **Feed-forward versus recurrent:** temporal models are valuable under hidden
  dynamics and terrain, but explicit finite state is simpler and sufficient to
  test first at T0a.
- **Randomize early versus late:** successful real systems exist on both sides.
  The evidence supports eventual randomization, not its use as a substitute for
  a nominal bilateral gait.
- **Exact numerical thresholds:** no paper proves Dropbear's force shares,
  dwell times, `0.1°/0.5°` torso limits, clearance, or margin values. Freeze
  them within comparisons and recalibrate only through a separate record.
- **Three GPUs versus three seeds:** no genuine conflict exists here. They
  answer different questions; distributed compute cannot establish training
  reproducibility.

## Prioritized directives

1. Preserve the v3 exact-current-load, fail-closed FSM as the only valid T0a
   continuation interface.
2. Reconcile the downstream width contract: update T0a promotion and T0b/C0
   paths to carry `117/131` and append T0b as `119/133`, or formally specify a
   separately gated distillation. Never silently drop the causal columns.
3. Run the full Stage-70 control-v1 suite before authorizing a new optimizer
   update.
4. Launch only the bounded progress-only v3 adapter experiment from exact
   model 74; do not reuse any v1 child.
5. Extend the child artifact with critic-delta/value diagnostics and a complete
   reward-component/termination trace.
6. Grade every child teacher-free on one canonical 64-by-20-second manifest,
   nominal plus boundary plus standing; stop on the first hard failure.
7. Require two adjacent passes, a long-horizon sentinel, and the exact manual
   viewer path before amplitude promotion.
8. Continue T0a to the certified `0.15` bilateral handoff before T0b; retain
   zero swing and zero terrain.
9. Advance exactly one stage through T0b, C0, C1, T1, T2, and T3, retaining all
   prior gates.
10. Replace “three seeds or distributed run” with “distributed for throughput;
   at least three independent seeds for robustness evidence.”
11. Introduce commands, pushes, randomization, and terrain only after flat T3;
    add verified terrain normals before using the foot-load estimator off flat
    ground.

## Sources and provenance

### Function-preserving transfer and residual learning

- T. Johannink et al., “Residual Reinforcement Learning for Robot Control,”
  2018. [arXiv](https://arxiv.org/abs/1812.03201)
- T. Chen, I. Goodfellow, and J. Shlens, “Net2Net: Accelerating Learning via
  Knowledge Transfer,” 2016. [arXiv](https://arxiv.org/abs/1511.05641)
- A. Rusu et al., “Progressive Neural Networks,” 2016/2022.
  [arXiv](https://arxiv.org/abs/1606.04671)
- X. B. Peng et al., “DeepMimic,” 2018.
  [arXiv](https://arxiv.org/abs/1804.02717)

### Symmetry, biped contact, and temporal policy structure

- Z. Su et al., “Leveraging Symmetry in RL-based Legged Locomotion Control,”
  IROS 2024. [arXiv](https://arxiv.org/abs/2403.17320)
- B. Nie et al., “Coordinated Humanoid Robot Locomotion with Symmetry
  Equivariant Reinforcement Learning Policy,” 2025 preprint.
  [arXiv](https://arxiv.org/abs/2508.01247)
- J. Siekmann et al., “Sim-to-Real Learning of All Common Bipedal Gaits via
  Periodic Reward Composition,” 2020.
  [arXiv](https://arxiv.org/abs/2011.01387)
- M. Ciebielski, F. Burgio, and M. Khadiv, “Contact-conditioned learning of
  multi-gait locomotion policies,” 2024 preprint.
  [arXiv](https://arxiv.org/abs/2408.00776)
- Z. Li et al., “Reinforcement Learning for Versatile, Dynamic, and Robust
  Bipedal Locomotion Control,” IJRR 2024/2025.
  [journal](https://journals.sagepub.com/doi/10.1177/02783649241285161)

### Privileged learning, robustness, terrain, and sim-to-real

- J. Lee et al., “Learning Quadrupedal Locomotion over Challenging Terrain,”
  Science Robotics 2020. [arXiv](https://arxiv.org/abs/2010.11251)
- T. Miki et al., “Learning robust perceptive locomotion for quadrupedal
  robots in the wild,” Science Robotics 2022.
  [arXiv](https://arxiv.org/abs/2201.08117)
- F. Wu et al., “Learn to Teach: Sample-Efficient Privileged Learning for
  Humanoid Locomotion over Diverse Terrains,” RA-L 2025.
  [arXiv](https://arxiv.org/abs/2402.06783)
- A. Kumar et al., “RMA: Rapid Motor Adaptation for Legged Robots,” RSS 2021.
  [arXiv](https://arxiv.org/abs/2107.04034)
- A. Kumar et al., “Adapting Rapid Motor Adaptation for Bipedal Robots,” 2022.
  [arXiv](https://arxiv.org/abs/2205.15299)
- I. Radosavovic et al., “Learning Humanoid Locomotion over Challenging
  Terrain,” 2024. [arXiv](https://arxiv.org/abs/2410.03654)
- N. Rudin et al., “Learning to Walk in Minutes Using Massively Parallel Deep
  Reinforcement Learning,” 2021. [arXiv](https://arxiv.org/abs/2109.11978)
- J. Hwangbo et al., “Learning agile and dynamic motor skills for legged
  robots,” Science Robotics 2019. [arXiv](https://arxiv.org/abs/1901.08652)
- Z. Xie et al., “Learning Locomotion Skills for Cassie: Iterative Design and
  Sim-to-Real,” CoRL/PMLR 2020.
  [PMLR](https://proceedings.mlr.press/v100/xie20a.html)

### Feedback and balance

- H. Reimann et al., “Complementary mechanisms for upright balance during
  walking,” PLOS ONE 2017.
  [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5325219/)
- H. Reimann and S. M. Bruijn, “The condition for dynamic stability in humans
  walking with feedback control,” PLOS Computational Biology 2024.
  [DOI](https://doi.org/10.1371/journal.pcbi.1011861)
- A. D. Kuo, “Dynamic Principles of Gait and Their Clinical Implications,”
  Physical Therapy 2007. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC2816028/)

### Evaluation reliability

- P. Henderson et al., “Deep Reinforcement Learning that Matters,” AAAI 2018.
  [arXiv](https://arxiv.org/abs/1709.06560)
- R. Agarwal et al., “Deep Reinforcement Learning at the Edge of the
  Statistical Precipice,” NeurIPS 2021.
  [proceedings](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)
