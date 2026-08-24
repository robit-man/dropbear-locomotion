# Robust symmetric locomotion research reconciliation

Date: 2026-08-01
Plant and coordinate contract: `dropbear-control-v1`
Historical decision at time of review: curriculum direction accepted; new
T0a optimizer work blocked

> **Current-state notice:** this report is an immutable historical snapshot of
> the defects found by the two reviews.  Those defects were subsequently
> addressed by the `causal-planted-transfer-fsm-v3` implementation.  Do not
> reimplement them or infer current authorization from this document.  Read
> [CURRENT_EXECUTION_STATE.md](../CURRENT_EXECUTION_STATE.md) for the verified
> implementation state, legal checkpoint lineage, remaining blockers, and
> next authorized action.

## Inputs

This decision reconciles two independent repository-and-literature audits:

- [Support-gated symmetry audit](2026-08-01_SUPPORT_GATED_SYMMETRY_RESEARCH_AUDIT.md),
  SHA-256
  `1151c95646fa310b21d3f8c229b1b5ebab2ddd6a5cb180050cca1f2aa77c3194`;
- [RL curriculum and validation audit](2026-08-01_RL_CURRICULUM_VALIDATION_RESEARCH_AUDIT.md),
  SHA-256
  `688c4f33b91cdb2260a1e9f3d7af3def974dd905efe1c994e8708c0778b54eaa`.

Both reviews used primary papers and inspected the local control-v1
mechanism, T0 residual interface, phase logic, symmetry transform, evaluator,
launchers, and rejection artifacts. Neither review launched training or
changed model weights.

## Consensus verdict

The staged approach is on track, but the current support-completion clock is
not authorized to shape another policy update.

The authoritative progression is:

```text
S loaded standing
  -> T0a planted reciprocal load transfer
  -> T0b planted, load-conditioned knee compliance
  -> C0 centered shallow crouch
  -> C1 crouch with reciprocal transfer
  -> T1 causal 90/10 support without flight
  -> T2 causal bilateral release, clearance, touchdown, and DS return
  -> T3 careful flat symmetric walking from 0.05 m/s
  -> broader commands
  -> radial recovery and pushes
  -> boxes, uneven ground, and stairs
```

Terrain, disturbance randomization, knee-lift rewards, or higher commanded
speed must not be used to repair an unproven bilateral support transition.

The sole eligible parent remains:

```text
logs/rsl_rl/dropbear_velocity/
  2026-08-01_08-28-29_stage71be_t0a_graded_amplitude_bounded_acquisition_3gpu/
  model_74.pt
SHA-256 a4bf226a46eda3c19eaee56f1b1a960dfc84b72d42b5af7a18e0ff907d0fc411
T0a support amplitude 0.07125
```

Rejected retry-21 model 75 is evidence only and must not seed a child.

## Four blocking defects

1. **Fail-open timeout.** Timeout currently grants the same latch as a valid
   support completion and advances requested phase. Recording the timeout in
   evaluation is not enough; training trajectories must not receive a
   post-gate request after failed transfer.
2. **One-sample proof.** A single force threshold can be contact noise,
   collision shear, or a transient. Proof needs a continuous dwell,
   hysteresis, valid bilateral contact, and safe COM/capture/torso geometry.
3. **Hidden hybrid state.** A frozen phase can mean approach, wait, success,
   or failure. The feed-forward actor needs mirror-defined gate state and
   progress, or an equivalent bounded short history, appended through the
   zero-column/frozen-normalizer protocol.
4. **Estimator mismatch.** Runtime support paths use current contact force,
   while deterministic milestone grading uses a history maximum. One
   authoritative current-step, exact-four-foot estimator must drive policy
   observations, rewards, state transitions, evaluator events, live HUD, and
   trace replay. A history maximum may remain diagnostic only.

## Symmetry decision

Model 74 already records PPO mirror data augmentation and mirror loss:

```text
use_data_augmentation: true
use_mirror_loss: true
mirror_loss_coeff: 0.01
```

It also carries the declared T0 residual mirror projection contract. Preserve
that checkpoint interface during the causal-gate repair. Do not add a second
symmetry reward, silently tighten raw left/right motor equality, or relax the
existing projection without an explicit plant-asymmetry ablation.

The two audits differ slightly in emphasis: one prefers soft consistency when
real plant asymmetry matters; the other favors retaining strict actor
equivariance. The operational resolution is to keep the verified model-74
mechanism unchanged for the next controlled experiment, audit the complete
mirror system, and report physical performance separately by anatomical side.
If measured plant asymmetry later requires compensation, expose a mirrored
dynamics-context observation before weakening symmetry.

## Architecture gate before PPO

All of these must pass before a new child is authorized:

- timeout emits failure, never support proof, and cannot cross the held phase;
- timeout routes to explicit active-lane termination or a measured
  double-support recovery state;
- continuous proof dwell resets on hysteresis exit, invalid normal load,
  bilateral contact loss, unsafe COM/capture margin, torso/height violation,
  foot-order failure, or non-finite state;
- the current half-cycle latch clears at the mirrored boundary and on reset;
- reset clears phase, dwell, wait, latch, timeout, contact edge, and event
  history together;
- exact named physical foot bodies are asserted everywhere;
- left/right synthetic traces are identical after the checked mirror
  transform;
- runtime and evaluator event traces agree sample-for-sample;
- every appended observation has an explicit mirror transform and exact-zero
  inherited first-layer weights;
- inherited actor, exploration distribution, normalizer prefix, and
  normalizer count remain frozen during appended-column warm-up;
- the full Stage 70 control-v1 suite and checkpoint-interface audit pass.

Recurrence is not the first remedy. Expose the finite-state transition and a
small bounded history first; consider recurrence only if deterministic
boundary lag remains after that interface is observable.

## Candidate and promotion rules

Restart from exact model 74 and change one declared causal-gate axis at a
time. Retain standing, nominal `1.5 s`, and boundary `1.2 s` cohorts. A
candidate must pass teacher-free `64 x 20 s` populations with the same seed
set and causal estimator before manual review.

T0a retains the existing physical gates and additionally requires:

- at least 10 successful completions per leg per episode;
- left/right completion and milestone ratios at least 0.90;
- zero support-gate timeouts and zero phase crossings without prior proof;
- zero flight and touchdown events;
- bilateral contact and planted-load fractions at least 0.98;
- upper-torso pitch/roll at most 0.00872665 rad;
- COM and lower-torso support margins at least 0.020 m;
- reset-relative COM-height drop at most 0.005 m;
- root planar displacement at most 0.025 m;
- loaded-knee flexion at most 0.080 rad;
- zero overlap, foot-order, penetration, forbidden-contact, and non-finite
  events.

At the final T0a amplitude `0.15`, each anatomical leg must be below `0.45`
load share for more than 1% of the horizon while the opposite leg is above
`0.55`, valid total normal load is present, and the bilateral release-fraction
ratio is at least 0.90.

Two adjacent checkpoints must pass before stage promotion. A distributed
three-A100 job is one optimization run, not three independent seeds. After an
adjacent pair passes, run at least three independent training seeds before a
robustness claim.

The exact-checkpoint manual path remains mandatory. It must use a complete
loaded reset, display checkpoint path and SHA, run at least 20 simulated
seconds for this stage, contain no teacher/controller assistance, and produce
a SHA-named GIF linked to its evaluation JSON. The GIF is review evidence,
not a substitute for population measurements.

## Immediate execution order

1. Consolidate and test the exact-four-foot current-step load estimator.
2. Replace the fail-open gate with a dwell/hysteresis/geometry FSM and an
   explicit failure route.
3. Append observable gate state through a zero-preserving warm-start
   interface and extend the mirror contract.
4. Add causal runtime/evaluator trace-parity and reset tests.
5. Run the Stage 70 suite and implementation-only vectorized smoke.
6. Evaluate exact model 74 under the new request clock before training; this
   is an architecture diagnostic, not a promotion claim.
7. Only if the architecture gate passes, authorize one bounded child from
   model 74 and grade nominal, boundary, and standing in that order.
8. Present the first fully passing child in the exact viewer and GIF for user
   approval before advancing the amplitude ladder.

## Claim boundary

No new training, convergence, promotion, GIF, publication, or walking claim
is authorized by these research reviews. Their outcome is a documented
no-go on the current gate and a concrete repair-and-validation directive.
