# Stage 139 cadence-partitioned residual audit

Date: 2026-08-04
Scope: proposed/implemented Stage71bd139 T0a repair and its relationship to the requested robust symmetric locomotion and `0.50 m/s` step-to-recover endpoint.

## Decision

**Conditional GO for exactly one bounded, non-promotable architecture probe from immutable Stage136. NO-GO for longer PPO, T0b, foot release, walking, or perturbation training on the resulting child until the gates below pass.**

The central architectural idea is sound for diagnosing the measured Stage137/138 cadence conflict: two parameter-disjoint state heads, exact-zero initialization, and cadence routing that makes each head exactly zero at the other anchor. The current implementation also freezes the complete Stage136 actor and actor normalizer and initially trains only the two new output matrices.

That solves direct actor-parameter interference at the two sampled anchors. It does **not** establish T0a promotion, cadence interpolation, bilateral foot release, walking, or catch-step recovery. Stage136 remains a partial acquisition bootstrap, p1.35 is not the certified p1.2 boundary, and current Stage139 evaluation/viewer coverage is insufficient for another iteration or stage transition.

At review time no Stage139 trainer process was active and `CURRENT_EXECUTION_STATE.md` ended at the rejected Stage138 result. Therefore this review makes no claim that Stage139 has trained, improved, converged, or produced a checkpoint.

## Evidence reviewed

- Immutable source checkpoint:
  `logs/rsl_rl/dropbear_velocity/2026-08-04_06-10-00_stage71bd136_stage135_nonlinear_partial_distill_gpu2/model_6.pt`
- Source SHA-256:
  `e8354df3335cad54c7a6c68c675149fa9d5a26d0b4bec49523a9489361a122a8`
- Source manifest:
  `evaluation/stage71bd136_nonlinear_partial_distillation_manifest_v2.json`
- Stage136 nominal p1.5 screen: timeout survival `0.7647`, mean duration `7.187 s`, support proofs `3.7647/3.7647`, timeout fractions `0.1176/0.1176`.
- Stage136 p1.35 screen: timeout survival `0.5000`, mean duration `5.313 s`, support proofs `2.65/3.00`, timeout fractions `0.30/0.20`.
- Stage137 and Stage138 each improved p1.35 while materially degrading p1.5. Both children are rejected and must remain quarantined.
- Relevant implementation:
  `dropbear_walk/t0_residual_adapter.py`, `scripts/train_dropbear.py`,
  `scripts/train_stage71bd139_cadence_partition_t0a_probe.sh`, and
  `scripts/evaluate_stage71bd139_cadence_partition_actoronly.sh`.
- Relevant curriculum contracts:
  `AGENTS.md`,
  `10_DROPBEAR_CONTROL_V1_EXECUTION_DIRECTIVE.md`, and
  `22_CATCH_STEP_REWARD_AND_PERTURBATION_DIRECTIVE.md`.
- Focused pure tests passed during this audit: `83/83` across the T0 residual,
  Stage135-139 bootstrap, and optimizer-group suites. This is implementation
  evidence only, not physical evidence.

## What is correct in the current Stage139 design

1. **Correct lineage and zero-start semantics.** The loader SHA-binds Stage136, reconstructs its actor and critic exactly, freezes inherited actor parameters, freezes the complete actor normalizer, resets optimizer/exploration, and installs both new output matrices at exact zero. This is consistent with Rules 14, 17, 23, and 31 for a bounded repair probe.

2. **Direct cross-anchor actor interference is structurally removed.** The routing radius is mirror-even. The nominal head has support only near radius `1.0`; the p1.35 head has support only near `61/60`; the windows are disjoint. At the opposite anchor the inactive head contributes an exact tensor zero, not merely a small regularized output.

3. **The correction remains exactly mirror projected.** The adapter evaluates original and mirrored observations and projects the action correction through the named control-v1 joint mirror. This is stronger than an aggregate left/right reward and preserves exact equivariance at inference if every consumer reconstructs the wrapper.

4. **The initial trainable scope is appropriately narrow.** The deterministic feature map and all inherited Stage136 tensors are frozen. Only
   `nominal_output.weight` and `boundary_output.weight` enter the fresh fixed-rate optimizer group.

5. **T0a remains physically quarantined.** Swing, knee lift, foot-clearance reward, commands, pushes, terrain, and domain randomization remain disabled. The causal exact-four-foot support proof, double-support return, loaded torso-height, upper-torso orientation, and support-margin terms remain present. This is the correct scope before bilateral support transfer is real.

6. **The probe is bounded.** The launcher requests one critic-only iteration followed by one scaled actor iteration, balanced standing/nominal/boundary cohorts on all ranks, and no ordinary checkpoint resume.

## Blocking findings

### B1 — Stage136 is a repair source, not a promotable parent

Stage136 metadata explicitly says `promotion: false` and
`actor_only_deterministic_gate_pending: true`. Its existing screens are only
`16 x 8 s` and terminate early in substantial fractions of the population.
The Stage139 child may be compared to this source as a bounded acquisition
experiment, but neither source nor child may be described as passing T0a until
the formal adjacent-checkpoint protocol passes.

Required consequence: a successful one-update Stage139 result authorizes only
another carefully bounded T0a decision. It does not authorize T0b.

### B2 — p1.35 is not the certified T0a boundary

The formal promotion tooling requires p1.5 and p1.2. At cadence gain `0.15`,
their phase-clock radii are:

| period | normalized clock radius |
|---:|---:|
| `1.50 s` | `1.000000` |
| `1.35 s` | `1.016667` |
| `1.20 s` | `1.037500` |

The p1.35 head is an acquisition-neighborhood repair only. Its `0.004` hard
window is exactly zero at p1.2, so even a perfect Stage139 p1.35 screen supplies
no p1.2 behavior. A later, explicitly gated continuation must prove p1.2 and
the certified amplitude-`0.15` T0a handoff. Do not reinterpret p1.35 as the
promotion boundary.

### B3 — T0b is not foot release

The proposed phrase “T0b foot release” conflicts with the repository's
mandatory curriculum. T0b is **bilaterally planted unloaded-knee compliance**.
The required order is:

```text
T0a reciprocal planted transfer
  -> T0b planted unloaded-knee compliance
  -> C0 centered crouch
  -> C1 crouch plus transfer
  -> T1 90/10 full-support proof with no flight
  -> T2 causal unload / toe-off / clearance / touchdown on both legs
  -> T3 flat walking beginning at 0.05 m/s
  -> R0 ... R4 perturbations, ending at measured 0.35-0.50 m/s delta-v
```

Foot release before T1 support proof would violate Rules 22 and 24. Pushes
before T3 bilateral walking would violate Rule 12 and the catch-step directive.

### B4 — the required MANUAL viewer path cannot currently reconstruct Stage139

The trainer and deterministic evaluator reconstruct
`t0_cadence_partition_adapter`. The real manual-viewer path currently has no
corresponding loader/contract reference. Consequently a Stage139 checkpoint
cannot yet pass Rule 34 through the same path the operator will use.

This does not have to block creation of the single bounded candidate. It **does
block every subsequent actor update and every curriculum transition**. Before
continuation, the viewer must resolve and display exact candidate path/SHA,
reconstruct both heads and gates, perform a complete loaded-state reset, hold
zero command for at least 10 simulated seconds, and accept the stage-bounded
manual input without a teacher or hidden controller.

### B5 — current physical screen defaults are too short

`evaluate_stage71bd139_cadence_partition_actoronly.sh` defaults to `16 x 8 s`.
The operator requires at least 10 simulated seconds before classifying a fall,
and Rule 28 requires the same `64`-environment, `10`-second nominal protocol
for adjacent comparisons. Formal T0a promotion is stricter (`64 x 20 s` in the
current promotion tooling). Eight-second results may be used only as an early
rejection screen.

### B6 — fixed-feature integrity is not independently verified by consumers

The in-process save hook proves `features.weight` did not change, but the
Stage139 evaluator accepts any finite tensor of shape `(32, 24)`. It neither
recomputes the deterministic basis nor checks a persisted feature SHA. An
altered feature map could therefore pass the external actor-only preflight
despite violating the output-only training claim.

Require an external model-6-to-model-7 scope audit and one of:

- recompute the canonical deterministic basis and require bit equality; or
- persist and verify its SHA-256 in every trainer/evaluator/viewer/export path.

Only the two output matrices may differ after the first actor update. Actor
normalizer state/count and every inherited Stage136 actor tensor must be bit
exact.

### B7 — the cadence gate is not yet a portable checkpoint interface

Routing operates on the **normalized actor latent**, while metadata records
anchor radii but does not fully bind the raw period-to-radius mapping
(`cadence-scaled-v1`, gain `0.15`, reference period `1.5 s`) or require the
consumer scene to match it. The current evaluator implicitly sources the
matching environment, but another viewer/export could silently route the
wrong head or route neither.

Persist and validate the clock contract, gain, reference period, anchor
periods, normalizer clock-column state, radius windows, and composition order.
Gate tests must traverse raw observations through the saved normalizer; tests
on hand-constructed normalized tensors alone are insufficient.

### B8 — hard windows are acceptable for this probe, not for a final cadence policy

At intermediate radii outside both `0.004` windows the new correction drops
exactly to zero. The action can therefore change discontinuously as a cadence
command crosses a window boundary. This is useful for an anchor-isolation
experiment but unsuitable for continuously variable walking or recovery.

Before command expansion, evaluate a dense period sweep, including window
edges and the midpoint. If the two anchor specialists are retained, introduce
a separately certified smooth partition/blend with explicit bounds and exact
mirror behavior. Never silently widen the Stage139 gates in an existing
checkpoint.

### B9 — two actor heads do not make the entire optimization independent

The hard masks make direct output-head gradients disjoint, but both cohorts
still share the critic, return scaling, minibatch schedule, and global PPO
optimization. The Stage139 launcher trains both heads in the same actor update.
This is not automatically wrong, but it weakens causal attribution of the
first result.

At minimum, record per-cohort advantages, value error, actor gradients, KL,
and action deltas. Prefer two one-head ablations from the identical zero-head
model-6 anchor: nominal-only with p1.35/standing preservation, then
boundary-only with p1.5/standing preservation. The dot product between the two
head gradients should be exactly zero by parameter identity; any inherited
actor gradient is a fatal scope escape.

### B10 — additive action authority needs an explicit interface bound

The new branch is added after the inherited Stage136 residual. Stage136 can
contribute up to its existing bound and Stage139 can add up to `0.02 rad` per
action. Metadata records the new branch cap but not an explicit combined
composition/final-envelope contract. A small PPO step scale is not a measured
action-space trust region.

Persist `post-Stage136 additive` composition order, inherited residual scale,
all action clamps, per-joint combined bounds, and the maximum observed action
delta versus Stage136. A candidate that saturates the new `0.02 rad` cap or
changes an inherited clamp is a rejection, even if aggregate reward improves.

## Observability and mechanics relative to 0.50 m/s recovery

Stage139's 24-column causal suffix is appropriate for planted reciprocal-load
repair: it includes measured support/target/FSM/mode/phase information and
cannot perturb the inherited 93-column actor prefix. It is deliberately not a
catch-step observation interface.

Before R0, the recovery policy must causally observe and checkpoint the
quantities in the dynamic-capturability directive: COM velocity, XCoM and
signed support margins, margin rate, valid accepting-foot load, event direction
and duration, support/swing authorization, time-to-touchdown estimate, feasible
non-crossing foothold region, and post-touchdown support recapture. Any anchored
trajectory cost also requires observable accumulated displacement and an
explicit mirror transform under Rule 27.

Stage139 retains the intentionally reduced 14-action T0 interface. That is not
a blocker for planted transfer. It is not evidence for whole-body `0.50 m/s`
recovery, especially if richer arm authority is expected. Any later expansion
toward the 22 control-v1 body motors must be an explicit same-lineage checkpoint
boundary with zero-output initialization, named motor order, mirror mapping,
new action limits, and complete viewer/evaluator/export support. The six neck
lead screws remain the separate neck sidecar and must never enter the
locomotion action vector.

## Required tests before accepting a Stage139 child

### Construction and checkpoint scope

- Verify Stage136 path and SHA exactly; reject every Stage137/138 child.
- Save the zero-head model after critic acclimation and prove deterministic
  actions are bit-exact to Stage136 at standing, p1.5, p1.35, p1.2, and random
  finite suffix states.
- Prove optimizer/exploration reset and exact inherited actor, distribution,
  actor-normalizer state/count, critic source load, residual scale, action
  clamps, observation widths `117/131`, and action order.
- Compare the first actor child to the zero-head model. Only the authorized
  output matrix or matrices may change; recompute/hash the fixed feature map.
- Save/load round-trip through deterministic evaluator, manual viewer, live
  listener, and export must reproduce the same action tensor.

### Routing, gradients, and symmetry

- Exhaust all actual 50 Hz phase samples over at least 20 seconds at p1.5,
  p1.35, p1.2, standing, both balanced phase-reset cohorts, window edges, and
  the midpoint.
- Prove the nominal branch is exact zero at p1.35 and the boundary branch is
  exact zero at p1.5 **after** raw observation normalization, behavior-mode
  mask, mirror projection, tanh, and final action composition.
- Prove both branches are zero in every non-T0 mode and for invalid/unknown
  cadence radii; fail closed on non-finite clocks.
- Backpropagate cadence-specific losses and require exact-zero cross-head and
  inherited-actor gradients.
- Require mirror involution and action equivariance for each head separately,
  including left/right phase-offset reset cohorts.
- After a nominal-only optimizer step, p1.35 and standing actions must remain
  bit-exact to Stage136; repeat with chirality reversed for the boundary head.

### Physical acceptance

- First run fast independent rejection screens, but never classify survival
  from less than 10 simulated seconds.
- Then run two adjacent `64 x >=10 s` nominal-physics checkpoints under the
  same protocol; use `64 x 20 s` for formal T0a promotion.
- Screen standing, p1.5, p1.35, the interpolation neighborhood, and eventually
  the official p1.2 boundary separately. Do not average periods together.
- Require zero physical falls, non-finite states, forbidden contacts, foot
  overlap/crossing, hidden action reference, pushes, terrain, or controller
  assistance.
- Require loaded upper-torso height/orientation/rate and COM/lower-torso/XCoM
  support margins to remain valid. Do not substitute root projected gravity or
  absolute COM pinning.
- Report per-leg support proof, proof dwell, 55/45 release fraction, timeout,
  double-support return, target error, DC bias, sine response, survival, and
  left/right ratios. Reduced dense error cannot compensate for slower cycles,
  missing proofs, or timeouts.
- Complete the Rule-34 manual path on the exact candidate/SHA with a complete
  loaded-state reset, at least 10 seconds of zero-command observation, and the
  bounded T0a joystick probe before another actor update.

## Recommended decision sequence

1. Permit one zero-head/critic-only construction checkpoint and one bounded
   Stage139 actor candidate from immutable Stage136.
2. Run the external tensor/normalizer/feature-map scope audit.
3. Run independent p1.5, p1.35, and standing rejection screens of at least
   10 seconds plus one-head attribution tests.
4. Add the real manual-viewer loader and pass the exact checkpoint/SHA gate.
5. Only if neither anchor regresses, collect two adjacent formal evaluations
   and continue T0a toward p1.2 and amplitude `0.15`.
6. Advance through T0b, C0, C1, T1, T2, and T3 in order. Begin perturbations
   only after measured bilateral flat gait passes; expand R0 through R4 rather
   than sampling `0.50 m/s` initially.

This path is slower in stage count but is the shortest evidence-preserving
route to the user's endpoint: it prevents a cadence-local improvement from
being mistaken for symmetric walking or robust catch-step recovery.
