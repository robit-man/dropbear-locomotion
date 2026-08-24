# 22 — Catch-step reward and 0.50 m/s perturbation directive

## Status and scope

- Plant: `dropbear-control-v1`
- Legal standing source at authoring time: immutable Stage71bd46 `model_6.pt`
  SHA-256
  `c3c8156e80187c7cdcfbce8ae2ddf0df816c1e1f1d5296ed7b7b28a1ae549822`
- Requested endpoint: teacher-free radial recovery through measured physical
  `0.50 m/s` delta-v, including a causal foot-repositioning response
- Current authorization: support-transfer acquisition only
- Catch-step activation: blocked until bilateral T0a/T0b/T1/T2 and flat T3
  policy gates pass

This document converts the requested endpoint into a staged reward contract.
It does not authorize bypassing the standing, support, release, or flat-gait
gates in `AGENTS.md` and
`10_DROPBEAR_CONTROL_V1_EXECUTION_DIRECTIVE.md`.

## Why the planted-recovery objective was rejected

Stage71bd74 deliberately enabled no foot release, swing, placement,
touchdown, or gait term.  Its only behavioral objective was a phase-aware
potential that first allowed a bounded COM/torso catch and then restored the
original planted standing envelope.  Both learned adjacent children failed
`3/16` deterministic directions at only `0.02 m/s`.  Increasing its event to
`0.50 m/s` cannot teach a behavior that the reward and state machine never
represent.

The earlier T0a causal acquisition had the opposite imbalance.  It enabled a
large dense error-reduction reward but assigned zero weight to signed
directional progress, support-proof completion, double-support return, and
timeout.  Strong action-rate/height/capture regularization made a static or
one-sided compromise cheaper than a complete bilateral cycle.  That branch is
rejected and may not seed the replacement.

## Non-tradable physical validity

These are gates, not scalar rewards:

- finite complete 83-DOF/root state;
- exact four physical contact bodies grouped by `LL_`/`RL_` name;
- valid total compressive world-Z foot load;
- no foot-sole overlap, crossing, penetration, or forbidden body contact;
- no controller, teacher, or physical standing sidecar in evaluation;
- checkpoint-declared 14-action interface and unchanged passive/closure DOFs;
- reset-calibrated loaded upper-torso height and visual torso orientation;
- event telemetry proving requested and measured force/impulse/delta-v;
- complete survival horizon after the event.

A fall, shuffle, collision, stale contact edge, or permanently frozen FSM
phase cannot be traded for more task reward.

## Acquisition ladder

### T0a — planted reciprocal support

Both feet remain in contact.  No push or swing credit exists.  The policy must
move the measured left-minus-right load bias to alternating targets and return
through double support.

Active reward hierarchy for the fresh acquisition:

| Signal | Weight | Purpose |
|---|---:|---|
| reciprocal load tracking | `+4.0` | local target-error gradient |
| signed directional progress | `+2.0` | cancel static chirality across balanced cohorts |
| bounded error reduction | `+4.0` | credit motion toward the current target only |
| valid proof dwell | `+0.5` | keep the current physical predicate continuously true |
| one-shot support proof | `+2.0` | reward causal half-cycle completion |
| one-shot double-support return | `+1.0` | prevent parking on one foot |
| support/return timeout | `-4.0` | make a frozen or unilateral phase explicitly worse |
| action-rate | `-0.005` | weak smoothness after task acquisition |
| foot slide | `-0.1` | preserve planted contact without suppressing load shift |

Standing anchors remain `40%` of each rank.  Equal-load terms are active only
for those `STAND` lanes.  Nominal and boundary T0a lanes are each `30%`, with
balanced phase/chirality cohorts, periods `1.5/1.2 s`, load-bias amplitude
`0.05`, and lateral COM amplitude `0.005 m`.

### T0b — unloaded-knee compliance

After same-side load falls below `0.45` and opposite-side load exceeds `0.55`,
expose and reward a small same-side knee-flexion target.  Premature loaded-knee
flexion is penalized.  Both feet remain planted and no flight receives credit.

### C0/C1 — height compliance

Acquire centered shallow crouch and crouch plus reciprocal transfer.  These
stages give the future recovery policy permission to lower COM without
teaching knee-fold collapse.  Height becomes a commanded reset-relative
trajectory with bounded velocity/acceleration, not an absolute pin.

### T1/T2 — full support, release, lift, touchdown

T1 proves 90/10 accepting-foot support with COM and XCoM inside the accepting
foot polygon before the opposite leg may swing.  T2 then requires, in order:

1. accepting-foot support proof;
2. opposite-foot unloading;
3. unambiguous toe-off;
4. positive whole-foot clearance without crossing;
5. bounded directional placement;
6. unambiguous exclusive touchdown;
7. a rebuilt polygon containing XCoM with positive margin;
8. double-support return;
9. the mirrored sequence on the other chirality.

### T3 — flat gait

Flat symmetric walking begins at `0.05 m/s` and expands only after measured
bilateral release/touchdown cycles and 20-second survival pass.  This stage
supplies the ordinary stepping primitive used by the emergency catch-step
policy.

## Catch-step state machine

The runtime state is:

```text
ANKLE_HIP_RECOVERABLE
  -> PREPARE_STEP
  -> CATCH_STEP_REQUIRED
  -> FOOT_UNLOADED
  -> TOE_OFF
  -> SWING_PLACEMENT
  -> ACCEPTING_TOUCHDOWN
  -> SUPPORT_RECAPTURED
  -> POST_RECOVERY_HOLD
```

The trigger uses current and touchdown-projected XCoM signed support margin,
margin rate, valid loaded support, and measured touchdown timing.  Torso tilt
is safety telemetry, not the sole point-of-no-return criterion.  A hysteretic
latch prevents switching back to ankle-only recovery after toe-off.

The selected swing leg must be event-direction consistent and mirror-defined.
The target is a bounded capture region, not a single point:

```text
capture center = COM_xy + lead_time * COM_velocity_xy
placement region = capture center + bounded event-direction offset
```

Reward is phase routed:

- before authorization: capture-margin improvement without foot release;
- after authorization: unload/toe-off progress and correct-leg selection;
- in swing: clearance, non-crossing, and target-region distance progress;
- at touchdown: one-shot exclusive-contact and new-polygon XCoM margin;
- after touchdown: COM speed decay, loaded height/orientation restoration,
  bilateral support, and survival dwell;
- after recovery: weak effort, power, action-rate, and unnecessary-extra-step
  costs.

Absolute COM pinning, equal-load penalties, feet-slide costs, action-rate
costs, and height restoration must be phase-gated so they cannot prohibit the
transient motion needed to catch a fall.

## Physical perturbation curriculum

The terminal envelope is not the initial sampling distribution.  Each band
retains exact zero-strength anchors and balanced 16-direction populations.

| Band | Measured delta-v | Required response |
|---|---:|---|
| R0 | `0.02–0.05 m/s` | ankle/hip recovery; no unnecessary step |
| R1 | `0.05–0.10 m/s` | prepare-step trigger; step only if XCoM gate requires it |
| R2 | `0.10–0.20 m/s` | reliable single catch step in all headings |
| R3 | `0.20–0.35 m/s` | catch step plus bounded second step when physically needed |
| R4 | `0.35–0.50 m/s` | terminal requested envelope |

Promotion between bands requires two adjacent deterministic checkpoints with
zero falls, invalid contacts, overlap, crossing, and non-finite samples.  The
event must be reproduced as both instantaneous delta-v and force pulses whose
durations span `0.5, 1.0, 2.0, 3.0 s`; artifacts report requested force,
measured impulse, robot mass, and measured delta-v.  Success requires at least
ten seconds after the perturbation.  The final locomotion objective still
requires 20-second multidirectional command survival.

## Optimization and anti-forgetting contract

- start only from the last passing same-lineage checkpoint;
- reset optimizer and exploration at every stage boundary;
- append observations with exact-zero actor/critic first-layer columns;
- freeze inherited actor, exploration, normalizer prefix, and normalizer count
  during adapter warm-up;
- acclimate the critic for one full authentic rollout before changing the
  actor suffix;
- keep mirror data augmentation and mirror loss active;
- keep a minimum `25%` immutable standing/gait anchor population;
- scope-audit every adjacent child before behavioral evaluation;
- never warm-start a rejected child.

## Current implementation entry point

`scripts/train_stage71be2_t0a_stage71bd46_causal_acquisition.sh` declares the
fresh-parent T0a reward and freeze contract.  It defaults to zero optimizer
updates.  Authentic PPO fails closed until two adjacent `64 x 20 s` strict
Gate-S artifacts are explicitly supplied and validated.
