# Stage333 T0a whole-body regimen update

- Completed: 2026-08-20
- Open decision: What materially distinct learner should follow rejected
  Stage330 without repeating actor-neutral axis scans or hiding plant chirality?
- New evidence: REF-053 and REF-054
- Reused evidence: REF-045, REF-048, REF-050, REF-051
- Local evidence: Stage328 selection, Stage331 rejection, Stage332 source pass

## Decision

Train a fresh exact-zero child of immutable Stage312 with bounded broad
whole-body authority, deployable temporal history, and no hard reflection
projection. Balance genuine left/right physical cohorts in sampling and policy
gradient accounting. Disable all stationary velocity/yaw rewards. Compare
standing retention to the fixed Stage332 source baseline and transfer to both
legs at adjacent checkpoints.

This is an engineering hypothesis, not a guarantee. No reviewed method proves
closed-loop safety for Dropbear.

## Why this differs from Stage330

Stage330 had a one-step history but projected every correction through exact
reflection, used actor update scale 0.2, and accidentally retained positive
zero-command velocity/yaw rewards. It produced only about 0.00265 rad mean
correction, failed nearly every left-support half-cycle, and worsened the fixed
standing pressure-target metric beyond the 0.025 m ceiling.

Stage333 must instead:

- start again from Stage312 SHA `5b666e5c...`, never Stage330;
- keep a zero output head and frozen inherited actor/exploration/normalizer;
- encode a short fixed-length causal history of effective residual and measured
  support target/error, with reset-clean and PPO-replay-stable semantics;
- permit a chiral learned correction while recording the explicit mirror
  transform and paired response error;
- balance actual left/right approach gradient mass across all ranks;
- use action update scale 1.0 with the same 0.1 rad hard correction bound;
- hold both knee rows at zero and both feet planted in T0a;
- set linear/yaw/stable-forward tracking rewards exactly to zero;
- retain loaded-height, visual-torso, support-polygon, contact, crossing,
  penetration, finite-state, and fall safety;
- require a genuine GIF whether the actor-changing branch passes or rejects.

## Evidence-to-regimen map

| Evidence | Adopt now | Defer |
|---|---|---|
| REF-045 HWC-Loco | Keep task/recovery objectives separable; robust evaluation by failure sector | Policy selector until locomote/recover children pass |
| REF-048 SE-Policy | Explicit transforms, temporal encoding, paired symmetry metrics | Strict equivariance until symmetric MDP is physically proven |
| REF-051 HUGWBC | Soft/outcome symmetry, active arms, factored later commands | Intervention and full gait command space |
| REF-053 DBHL | Measured support/CoP/ZMP-relative balance and whole-body authority | Multi-value critic unless reward telemetry proves scalar burial |
| REF-050 ASAP | Preserve the corrected plant and bounded residual pattern | Hardware delta model until safe paired hardware data exists |
| REF-054 XHugWBC | Physically consistent randomization principle | Morphology randomization/Transformer generalist until flat gait passes |

## Fail-closed progression

1. Preregister the exact observation, mirror, optimizer, reward, and artifact
   contracts.
2. Freeze intentional-red tests, implement, and prove exact-zero parity.
3. Run a zero-update three-A100 loader/simulator smoke through the broker.
4. Run one bounded fresh PPO branch with per-update checkpoints.
5. Generate the genuine trained-output GIF.
6. Evaluate source/candidate standing plus nominal/boundary transfer on the
   fixed 64-environment, 20-second protocol.
7. Require two adjacent candidates, then the exact actor-only manual gate.
8. Only a passing T0a checkpoint may enter planted knee compliance; radial
   pushes and walking remain blocked by the intervening curriculum.

## Non-authority

This report does not authorize CUDA, PPO, checkpoint construction, phase
advance, Git publication, or a README achievement claim. The execution ledger
and a SHA-bound Stage333 design must grant each next action.
