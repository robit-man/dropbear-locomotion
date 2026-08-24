# Modern humanoid whole-body-control curriculum audit

- Completed: 2026-08-23
- Open decision: continue isolated T0a acquisition, jump directly to walking,
  or train contact stages jointly inside one learned actor
- Local evidence cutoff: Stage385 attempt 2 rejection
- Literature cutoff: 2026-08-23
- Primary additions: REF-055 through REF-062
- Decision: select a finite shared contact-foundation actor, preserve
  teacher-off actor-only stepping gates before physical pushes

## Executive conclusion

Dropbear has not demonstrated new locomotion behavior: the legal parent still
passes standing only. Stage385 performed one genuine head-only actor update,
then failed its immediate physical audit because all ranks exceeded the
allowed done count. No checkpoint was written and the branch is quarantined.

The audit changes the acquisition hypothesis, not the standard of evidence.
Modern systems repeatedly train one locomotion or whole-body actor across
internal modes, sequential contacts, or reference-conditioned tasks. The
literature supports explicit contact phases, physical contact/progress
measurements, short temporal context, training-only reference or teacher
signals, large headless batches, and whole-body recovery action. It does not
establish that a separately promoted planted reciprocal-transfer policy is a
universal prerequisite.

The strongest next experiment is therefore one finite shared contact-stage
foundation actor rooted in immutable Stage338 model 6. It should sample
standing retention, planted-transfer diagnostics, compliant unloading,
support acceptance, release, swing, touchdown, and low-speed bilateral steps
inside one learned policy. A declared reference may assist acquisition and
must decay to zero. Final promotion remains teacher-free and actor-only. No
physical push training begins until bilateral release/touchdown and
T3-minimal stepping pass deterministic and manual gates.

## Evidence review method

A delegated research agent first read the existing corpus, current execution
ledger, control-v1 directives, local Stage343/385 failures, and the 2024--2026
primary literature. It produced a 1,035-line claim-bounded audit. The main
agent then read that audit completely, independently retrieved every proposed
primary record, verified bibliographic and abstract-level claim boundaries,
and deduplicated exact titles, arXiv IDs, and DOIs against REF-014..054.

Facts below are source claims. Statements about the next Dropbear experiment
are local engineering inferences. No paper guarantees convergence, hardware
safety, or a no-fall policy for Dropbear.

## Evidence matrix

| Question | Finding | Evidence | Confidence |
|---|---|---|---|
| Must every contact micro-stage be a separate policy? | No general necessity is established; sequential stage semantics can live inside one actor. | WoCoCo, FastSAC/FastTD3, Humanoid-Gym, HOVER | Moderate |
| Is planted transfer useless? | No. It remains a useful diagnostic and auxiliary target, but evidence is weak that it must independently promote before any release. | WoCoCo plus existing REF-019/037/053 | Low-moderate for necessity |
| Should contact causality be removed? | No. Correct/wrong contact, support acceptance, ordered release, touchdown, and progress remain critical. | WoCoCo plus existing contact/recovery corpus | Moderate-high |
| Can references or teachers accelerate acquisition? | Yes, when declared and removed from final actor-only evaluation. | ExBody2, HOVER, Humanoid-Gym, next-token locomotion | Moderate-high |
| Is history useful? | Often, but length and architecture must be ablated. | ExBody2, HOVER, HoRD, next-token locomotion | Moderate |
| Should exact left/right equivariance be assumed? | No. Use balanced mirrored cohorts and outcomes until plant symmetry is directly measured. | Existing REF-048 plus local chirality evidence | Moderate |
| Can a model-based planner help capture steps? | As a declared proposal/reference lane, not hidden action assistance. | REF-062 plus existing REF-019/037 | Low-moderate |
| Is current throughput necessarily adequate? | No. Equal-budget PPO versus FastSAC/FastTD3 and larger headless batches are justified. | REF-055/057 | Moderate |

## Source-by-source consequence

### REF-055 — FastSAC/FastTD3

The source directly reports massively parallel, end-to-end G1/T1 locomotion
training in fifteen minutes on one RTX 4090 with strong randomization, rough
terrain, and pushes. The transferable lesson is to benchmark learning per
transition and wall-hour, not to promise the same time on Dropbear. The
closed-chain plant and current action adapters may make off-policy replay less
stable, so PPO remains the control baseline until an equal-budget bakeoff.

### REF-056 — WoCoCo

WoCoCo is the most direct challenge to serial policy promotion. It decomposes
long-horizon tasks into contact stages while retaining a unified end-to-end
policy, simple contact/progress objectives, and real-robot execution. For
Dropbear, preserve the stages as observable causal modes but train their
boundary transitions together.

### REF-057 — Humanoid-Gym

Humanoid-Gym supports the practical combination of thousands of headless
environments, phase/contact references, temporal state, privileged training
information, and end-to-end PPO. Its XBot evidence does not validate
Dropbear's plant, but it shows that a standalone planted-transfer promotion is
not a commonly reported prerequisite to real walking.

### REF-058 and REF-059 — ExBody2 and HOVER

Both systems use teacher/oracle information and distillation to acquire a
deployable whole-body student. These sources justify an explicit training-only
reference or teacher and shared control modes. They also reinforce the strict
boundary: teacher-assisted rollout quality cannot be called learned actor
performance.

### REF-060 and REF-061 — temporal learning

Next-token locomotion and HoRD show two forms of temporal modeling: causal
sensorimotor pretraining from heterogeneous trajectories and history-based
dynamics adaptation with online distillation. Dropbear should retain only the
smallest reset-clean history that passes replay/mirror tests. The rejected
Stage385 descendant is not rescued by this evidence; a successor restarts
from the immutable legal source.

### REF-062 — hybrid footstep planning

ALIP/MPC proposals refined by learned full-order residuals are relevant to
capture-step targeting. In Dropbear, such a module may propose a landing
region, urgency, or feasibility observation. It must never silently command
the body or contaminate actor-only evaluation.

## Local failure reconciliation

The current T0a program improved measurement quality but repeatedly failed to
produce bilateral load transfer. Stage343 moved in the wrong physical
direction. Stage385 added a recurrent chiral adapter, passed zero-update
source parity, completed four critic warmups, and crossed one real actor
update, but the immediate physical audit terminated too many environments on
all ranks. This is evidence against continuing the same isolated acquisition
objective with another small adapter or gain change.

It is not evidence that contact order, standing retention, or bilateral
symmetry should be discarded. Those measurements are exactly what reveal the
failure. The change is to let release/touchdown outcomes provide a learnable
reason for the preparatory load transfer within one finite policy.

## Selected curriculum

The proposed durable program is:

```text
S  verified standing parent
  -> F0 shared contact foundation actor
       RETAIN: zero-command standing retention
       TRANSFER: reciprocal-load diagnostic/auxiliary
       COMPLY: bounded knee/ankle compliance and COM lowering
       PREPARE: accepting-foot support before opposite-foot release
       SWING: small load-conditioned clearance and mirrored step target
       TOUCHDOWN: correct contact, no crossing/overlap, return to support
       T3-MINIMAL: repeated bilateral low-speed steps
  -> teacher-off actor-only T3-minimal deterministic + manual gates
  -> H0 shallow height variation and restore under the same actor
  -> R0..R4 measured radial physical push recovery
  -> A0..A5 sustained radial command tracking
```

`TRANSFER`, `COMPLY`, and the historical T0/T1/T2 semantics remain available
as modes, metrics, ablations, and fail-closed gates. They no longer require an
unbounded chain of separately promoted policies before the actor can receive
release/touchdown learning signal. Shallow height variation moves after first
bilateral stepping acquisition but remains mandatory before the full radial
recovery envelope.

## F0 implementation contract

1. Restart from immutable Stage338 model 6; never use Stage343 or Stage385
   descendants.
2. Preserve `dropbear-control-v1`, the loaded reset, contact-body whitelist,
   neck sidecar separation, and exact fourteen body actions.
3. Append an explicit behavior-mode encoding, measured target-error channels,
   current left/right foot load, support-relative COM/capture state, corrected
   upper-torso state, clearance/contact events, and only bounded reset-clean
   history.
4. Zero-initialize appended actor columns. Freeze inherited actor,
   exploration, normalizer prefix/count, and unrelated suffixes during adapter
   warm-up.
5. Sample balanced left/right stance and swing cohorts. Mirror observations,
   references, and outcomes explicitly; do not hard-share weights unless the
   measured plant supports it.
6. Use a stage router to mask equal-load, nominal height, style, energy,
   action-rate, and no-step penalties whenever they oppose necessary unload,
   swing, catch, or recapture.
7. Support proof must precede opposite-foot swing. Credit requires current
   physical load, ordered release, real clearance, correct touchdown, and
   double-support or next-support return.
8. Penalize crossing, overlap, self-contact, wrong contact, premature swing,
   scuffing, and unsupported torso/height collapse.
9. Allow hips, ankles, knees, torso, and arms to contribute. Neck screws stay
   outside locomotion actions.
10. If a teacher/reference is used, declare its outputs, confidence, schedule,
    and zero-assistance evaluation cohort. It may shape references or labels,
    not silently inject body actions.

## Finite training and pivot rule

The next experiment must preregister both a transition budget and wall-clock
budget. It may use one materially different pivot at most. Adjacent actor
checkpoints are audited against a fixed population. The branch stops early on
non-finite values, source/interface drift, standing-retention regression,
one-sided collapse, physical contact invalidity, or sustained absence of
bilateral release/touchdown progress.

Promotion requires two adjacent teacher-off checkpoints that satisfy:

- complete nominal loaded-reset standing retention;
- both legs repeatedly accept support before the opposite leg releases;
- measured bilateral lift, clearance, touchdown, and continued progression;
- no foot crossing, overlap, penetration, non-finite state, or hidden action;
- bounded upper-torso tilt/rate and loaded height;
- genuine actor-only manual-viewer reset, zero-command hold, and bounded
  command probe;
- genuine simulator GIF and complete visual provenance for every
  actor-changing checkpoint, including rejections.

## Radial recovery consequence

Physical push training remains downstream of teacher-off T3-minimal. Once
unlocked, recovery uses the phase router required by the repository:
`PLANTED -> PREPARE -> SWING -> TOUCHDOWN -> RECAPTURE -> RESTORE`.
Magnitude, heading, onset phase, pulse duration, and horizon are sampled and
reported separately. The planned endpoint includes exact `0.50 m/s` events
and `0.5--3.0 s` pulses, but acquisition should expand a measured assurance
envelope rather than claim a guaranteed no-fall controller.

## Rejected alternatives

### Continue isolated T0a indefinitely

Rejected. Existing literature supports load-transfer measurement but does not
establish separate T0a promotion as universally necessary. Local evidence has
repeatedly rejected the acquisition mechanism, and another optimizer/gain
variant would not be materially different.

### Jump directly into unstructured walking or pushes

Rejected. It would discard causal support and touchdown evidence, recreate
known false positives, and make a controller-assisted fall look like learned
recovery. The shared foundation accelerates acquisition without erasing the
gate.

### Make a planner or teacher part of hidden runtime behavior

Rejected. It would violate the actor-only objective and make manual/deterministic
evidence uninterpretable. Any hybrid component must remain declared and be
evaluated separately.

## Rollback and smallest gate

Rollback to immutable Stage338 model 6 if F0 zero-update parity fails, the
appended interface cannot be mirrored/reset cleanly, actor updates damage
standing retention, or bilateral release/touchdown fails to improve within the
finite budget. Never warm-start a sibling from a rejected F0 checkpoint.

The smallest authorized engineering test after governance is a host-static
Stage386 F0 interface/router implementation followed by zero-optimizer-step
three-rank simulator parity. That smoke may authorize only a bounded learned
acquisition run; it is not a locomotion or recovery promotion.

## Non-authority

This research report changes no plant, model, checkpoint, process, GPU lease,
viewer, publication, or promotion state. Its engineering consequences require
explicit governed directive changes, SHA-bound designs, tests, brokered CUDA,
deterministic evaluation, manual actor-only review, and visual provenance.
