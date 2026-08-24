# Whole-body control to radial recovery and ambulation

- Completed: 2026-08-19
- Open decision: Which modern structures improve Dropbear's path from causal
  bilateral stepping to radial catch recovery and sustained radial commands?
- New evidence: REF-045 through REF-052
- Reused evidence: REF-011 and REF-037 through REF-044
- Plant boundary: dropbear-control-v1; 14 body actions; six neck screws remain
  a separate sidecar

## Decision

Use a staged hierarchy:

1. preserve the mechanically verified standing/stepping actor;
2. prove mirror-defined causal response observations in Stage324;
3. adapt through a zero-output bounded suffix while the inherited actor and
   normalizer prefix remain frozen;
4. acquire contact-conditioned bilateral support, release, touchdown, and a
   minimal flat stepping primitive;
5. train RECOVER with viability-routed reward masking and physical events;
6. evaluate a selector only after RECOVER and LOCOMOTE pass independently;
7. expand the same headings into sustained velocity/yaw commands;
8. defer motion generation, perception, and hardware dynamics alignment until
   flat-floor recovery and ambulation pass.

No source guarantees closed-loop Dropbear stability. Publish a measured
assurance envelope, not a guarantee.

## Evidence-to-decision map

| Evidence | Adopt now | Later | Do not infer |
|---|---|---|---|
| REF-045 HWC-Loco | Separate LOCOMOTE/RECOVER objectives | Selector after child gates | ZMP implies safety |
| REF-046 FAST | Frozen base and bounded zero residual | Parseval/KL adapter ablation | Small residual implies stability |
| REF-047 generator/tracker | Generator cannot own actions | Terrain references after flat gait | Diffusion bypasses gait |
| REF-048 SE-Policy | Explicit mirror transforms | Equivariant suffix after physics proof | CAD appearance proves symmetry |
| REF-049 WMR | Estimator objective, uncertainty, fallback | Learned disturbance estimator | Reconstruction is ground truth |
| REF-050 ASAP | Plant-first fidelity | Paired-data plant alignment | Hidden runtime delta |
| REF-051 HUGWBC | Factor task/behavior; active arms | Larger gait command space | Phase proves support |
| REF-052 BeyondMimic | Failure-adaptive sampling after valid bins | Motion composition | Generated action is feasible |
| REF-011 contact-conditioned | Command contact mode/location/timing | Planner contacts | Velocity specifies gait |
| REF-037..044 | Viability routing, foothold/timing/ZMP, history | Auxiliary contacts/style | Fixed tilt is PONR |

## Immediate Stage324 consequence

Stage324 is an evaluator problem, not training. It must determine whether
same-lane response is predictable from mirror-defined state/history without
calling independently simulated contact states clones. Assignment, event
realization, finite state, and held-out prediction fail closed.

Only a passing response route may construct a zero-output suffix. During its
first actor update, inherited actor/exploration/normalizer prefix remain
frozen, appended moments are independent, action correction is bounded, and
mirror/source-retention metrics are mandatory. Parseval and KL are ablations,
not assumed improvements. Every changed checkpoint receives a genuine GIF.

## Recovery structure

Use:

    PLANTED -> PREPARE -> SWING -> TOUCHDOWN -> RECAPTURE -> RESTORE

PLANTED uses ankle, hip, torso, knee compliance, and arms while conservative
viability is positive. PREPARE chooses a leg, unloads it, permits bounded CoM
drop, and selects a reachable region. SWING controls direction, clearance,
timing, non-crossing, and reachability. TOUCHDOWN requires one exclusive
physical contact and load acceptance. RECAPTURE permits another step and
reduces divergent motion. RESTORE gradually reenables height, posture, style,
smoothness, and economy.

The selector observes support-relative COM/XCoM, torso, per-foot load/CoP,
actuator headroom, event direction/age/impulse, history, and estimator
uncertainty. Direct signals remain available beside estimates.

## Whole-body authority

- Ankles/hips provide planted CoP and torso correction.
- Knees may lower COM and extend for load acceptance.
- Arms/torso may exchange centroidal angular momentum; style costs are masked
  during capture.
- The recovery leg selects a feasible foothold and timing.
- The accepting leg proves load before swing.
- Neck IK stays independent and never widens locomotion actions.

## Program order

Prerequisite:

    S -> T0a -> T0b -> C0 -> C1 -> T1 -> T2 -> T3-minimal

T3-minimal is the low-speed stepping primitive required before pushes, not the
final walking milestone. User-visible capability order is:

    R0..R4 radial catch recovery -> A0..A5 sustained radial ambulation

R0..R4 span realized delta-v 0.02–0.50 m/s and short impacts plus 0.5, 1, 2,
and 3 second force pulses. A0..A5 reuse headings for more than 20 seconds at
0.05, 0.10, 0.20, 0.35, 0.50, then optionally 1.00 m/s.

## Assurance envelope

Stratify heading, magnitude, duration, support leg, phase, and application
height. Record realized force/impulse/delta-v, response, toe-off, touchdown,
capture margin, steps, torso/height, contact validity, energy after safety,
and at least ten seconds post-event. Ambulation reports 20+ seconds, command
error, bilateral contacts, crossing, and falls. Two adjacent deterministic
passes and exact actor-only manual playback are mandatory; aggregate success
never hides a failed sector.

## Publication consequence

Every actor-changing stage is pushed with genuine visual provenance after
artifact/security gates. README milestones contain only gate-passing
checkpoint-bound GIFs, newest first. Rejected GIFs remain in the archive.

## Non-authority

This report authorizes documentation and the already-ledgered Stage324
evaluator integration only—no CUDA, PPO, phase jump, promotion, or push event.
