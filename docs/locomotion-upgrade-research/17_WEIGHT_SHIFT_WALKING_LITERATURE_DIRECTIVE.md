# Weight-Shift and Walking-Policy Literature Directive

- Status: research-backed directive for upcoming runs
- Plant: `dropbear-control-v1`
- Review cutoff: 2026-07-29
- Linked manuscript: published final article, DOI
  [`10.1371/journal.pcbi.1011861`](https://doi.org/10.1371/journal.pcbi.1011861)
- Evidence corpus: `.aiwg/research/findings/REF-014.md` through `REF-021.md`

## Binding boundary

This document does not authorize walking yet.

The deterministic, teacher-free, 20-second Gate S must pass on adjacent
control-v1 checkpoints before any load oscillator, gait clock, foot release,
or walking objective is enabled. A teacher-assisted timeout, training return,
viewer impression, or stochastic population mean is not Gate S.

All recommendations below preserve:

- the `dropbear-control-v1` coordinate contract;
- the existing 14-value locomotion-policy action interface;
- passive/closure-coordinate ownership;
- the six neck lead screws under their separate sidecar;
- a blind/inertial body actor while perception converges independently;
- flat ground until bilateral gait gates pass.

If an observation is appended at a stage boundary, use the verified
same-lineage warm-start path: validate the source environment, reset optimizer
and exploration, zero the appended first-layer columns, freeze the inherited
actor/normalizer prefix during adapter warm-up, and accumulate appended-channel
moments independently.

## Literature correction

The supplied 2023 bioRxiv manuscript is not merely a preprint anymore. Reimann
and Bruijn published the peer-reviewed final paper in PLOS Computational
Biology on March 18, 2024 [REF-014]. The final article is the authoritative
version for this directive.

Its main result is narrow but important: for a point-mass inverted-pendulum
walker whose next foothold is a proportional-derivative function of
stance-relative CoM position and velocity, local stability is determined by
the spectral radius of the step-to-step error map. The stable feedback-gain
region changes with cadence.

The paper does **not** show that:

- a periodic orbit will be learned from scratch;
- static COM margin defines walking stability;
- one gain pair transfers to a multi-link robot;
- local contraction guarantees large-push recovery;
- swing reachability, collision, ankle roll, changing height, or step timing
  can be ignored.

Those limitations determine the staged design below.

## Consolidated research result

The primary literature supports a layered controller:

1. **Within-stance balance:** use physical support geometry, pressure center,
   ankle/PG action, hip action, upper-torso orientation, and CoM velocity.
2. **Support exchange:** prove measured load transfer before releasing the
   opposite foot.
3. **Next-foot placement:** compute a cadence-conditioned feasible foothold
   from stance-relative CoM position and velocity.
4. **Learned realization:** let the 14-action residual policy realize and
   correct that reference without changing the action contract.
5. **Hybrid evaluation:** measure bilateral touchdown cycles and step-to-step
   return maps, not pose symmetry or reward alone.

Human experiments show that early within-foot CoP adjustment and later foot
placement are complementary [REF-017], stance-side state informs swing-leg
placement [REF-016], and recovery differs by direction and speed [REF-018].
A steady-state linear foot-placement map does not generalize reliably to
larger perturbations [REF-021].

Robot studies show two compatible implementation paths:

- H-LIP supplies a low-dimensional step-to-step foothold prior demonstrated
  on physical Cassie [REF-019].
- Probabilistic periodic foot-force/foot-velocity costs describe gait without
  prescribing every joint angle and also transfer to physical Cassie
  [REF-020].

Dropbear should combine these paths, subject to stronger measured-support
gates than either paper requires.

## Current implementation audit

The repository already contains useful pieces:

- `reciprocal_support_bias_target` generates a smooth left-positive sinusoidal
  load target.
- `support_gated_phase_step` can hold each half-cycle until the intended
  stance load is measured and latches only that half-cycle.
- `touchdown_phase_correction` ignores ambiguous double support and bounds
  phase correction.
- `load_conditioned_knee_target` limits flexion while a leg remains loaded.
- `reset_balanced_gait_phase` balances left-first/right-first reset cohorts.
- `support_polygon_observation` exposes COM center error, pressure-center
  error, signed edge margin, and left/right plus heel/toe load bias.
- `reciprocal_support_error` exposes the load target and target-minus-measured
  error.
- `bilateral_contact_timing_l2` and the deterministic evaluator measure duty,
  touchdown, flight, and stride asymmetry.

### Blocking mode-gating defect for planted transfer

The current `reciprocal_support_load_tracking_exp` multiplies its score by a
planar command-speed gate. The current hybrid CPG also advances only when
command speed exceeds `DROPBEAR_CPG_COMMAND_THRESHOLD`. A planted T0 transfer
run correctly uses zero locomotion command, so those paths are inactive or
frozen under the current defaults.

Do not “fix” this by globally setting the command threshold to zero. That
would silently activate gait behavior during standing evaluation.

Before the first post-Gate-S transfer run, add an explicit staged behavior
mode:

```text
STAND        -> no gait phase, no support-transfer reward
TRANSFER_T0  -> phase and load objective active, velocity target exactly zero
UNLOAD_T1    -> transfer active, partial release permitted
STEP_T2      -> transfer active, bounded swing permitted
WALK_T3      -> velocity-conditioned gait active
```

The mode must be observable by the actor whenever it changes the reward or
reference. It may append a policy observation through the preservation-first
adapter, but it must not add an action.

### Missing walking-state pieces

Before T2/T3, add or derive:

- whole-body CoM position relative to the current stance-foot support center;
- CoM planar velocity in the robot-yaw/stance frame;
- valid stance chirality and total-load validity;
- time or phase to the last reachable foothold-update deadline;
- requested, feasible-clipped, and realized next foothold;
- next-foothold target error;
- two-step return-map sample state.

The current COM-to-force-weighted-support-center observation remains useful
for standing and double support, but it is not the same as stance-relative
CoM state for next-foot placement.

## Policy-visible state

The body actor remains proprioceptive/inertial. D455 depth, occupancy, and
visual latent state remain excluded until the separate blind-body and
perception promotion gates authorize a later fusion adapter.

### Always-on body state

- control-v1 canonical motor positions and velocities;
- previous 14-value body action;
- commanded planar velocity and yaw rate;
- physical upper-torso orientation and angular rate;
- upper-torso loaded-height error;
- whole-body COM planar velocity;
- support-polygon state;
- lower-torso placement relative to the support polygon;
- bilateral support load and total-load validity;
- action/reference mode.

### Transfer-stage state

- sine/cosine phase or equivalent continuous phase;
- target reciprocal load bias;
- target-minus-measured support error;
- gate-waiting/gate-granted state;
- stance chirality;
- per-leg load share;
- pressure-center target/error;
- short proprioceptive/contact history or recurrent state.

### Foot-placement-stage state

For the currently verified stance side:

```text
q_s = yaw_frame(CoM_xy - stance_support_center_xy)
v_s = yaw_frame(CoM_velocity_xy)
```

Append:

- normalized `q_s` and `v_s`;
- cadence/step-time command;
- remaining reachable update time;
- nominal foothold relative to stance;
- feasible foothold relative to stance;
- target-minus-realized touchdown error from the prior step;
- reachability-clip indicator.

An anchored trajectory cost is permitted only when the corresponding
accumulated displacement is observable and its mirror transform is explicit.

### Left/right mirror transform

Under sagittal reflection:

- swap left and right per-leg channels;
- negate lateral position, velocity, load bias, pressure-center bias,
  foothold offset, and yaw terms;
- retain forward position/velocity signs;
- shift gait phase by half a cycle;
- swap stance chirality;
- mirror all history frames consistently.

Run the mirror involution test after every observation change.

## Reference and oscillator design

### T0/T1 support reference

Use a slow reciprocal load reference:

```text
b_meas = (F_left - F_right) / max(F_left + F_right, epsilon)
b_ref  = A * sin(2*pi*phase)
```

At T0:

- both feet remain planted;
- `A` starts small;
- pressure center and COM remain inside a conservative double-support corridor;
- torso orientation and loaded height remain active;
- the support gate occurs before any opposite-knee release;
- each half-cycle must independently prove its mirrored load milestone.

The phase may wait for support proof. It must not count a permanently frozen
phase as success.

### T2/T3 foothold reference

At the last observation time from which the swing foot can still reach a
target, compute:

```text
u_nom =
    u_offset(command, cadence, stance_chirality)
  + Kp(command, cadence, stance_chirality) * q_s
  + Kd(command, cadence, stance_chirality) * v_s

u_feasible = project_to_reachable_set(
    u_nom,
    joint_limits,
    minimum_foot_separation,
    self_collision,
    terrain_support,
    swing_clearance,
    remaining_time
)
```

The reference generator converts `u_feasible` into the existing 14-motor
reference. The policy continues to produce the same bounded 14-value residual:

```text
q_target = q_reference(u_feasible, phase) + residual_scale * tanh(a_body)
```

Do not copy human or Cassie `Kp`, `Kd`, step width, or cadence. Identify them
from control-v1 physics with a bounded sweep.

### Cadence

Begin with one slow fixed cadence. After the nominal orbit exists:

- sweep a small gain grid at that cadence;
- identify two-step return maps;
- select a contracting feasible region;
- repeat at the next cadence;
- interpolate only between passing bins.

The literature predicts stronger placement feedback at slower cadence
[REF-014], but Dropbear must verify the direction and magnitude empirically.

### Contact adaptation

- Apply touchdown correction only on exclusive left/right touchdown.
- Ignore reset bounce and double support.
- Bound every correction.
- Clear the half-cycle support latch when chirality changes.
- Prove support before the opposite swing reference begins.
- Permit phase-duration modulation only after the fixed-period baseline
  contracts.

## Reward and objective routing

Keep hard validity, task-space success, and soft style separate.

### Hard physical validity

Terminate or fail the lane on:

- non-finite state/action;
- forbidden body contact;
- foot-foot overlap or severe self-interaction;
- terrain penetration;
- invalid control-v1 action/coordinate contract;
- unrecoverable orientation;
- passive/closure coordinate command.

### Standing-preservation group

Retain throughout T0–T3:

- survival;
- reset-calibrated physical upper-torso orientation/rate;
- loaded upper-torso height;
- lower-torso support placement;
- signed COM support margin appropriate to the stage;
- bounded drift;
- weak action-rate, slip, and effort costs.

The generic root flat-orientation reward remains zero.

### Reciprocal-transfer group

In T0/T1:

- target-minus-measured support-bias score;
- pressure-center target/error;
- both-foot valid-load gate;
- mirrored half-cycle geometric mean;
- loaded-knee extension ceiling;
- unloaded-knee flexion only after unload;
- COM/capture state inside the stage corridor;
- no progression or clearance reward.

Remove or route out any quiet-standing equal-load term that fights the active
load target.

### Swing and touchdown group

Only after T1:

- low swing-foot load after support proof;
- bounded swing-foot velocity/clearance during a probabilistic phase window;
- stance-foot contact and low velocity;
- exclusive touchdown completion;
- target foothold error;
- impact and slip cost;
- foot separation and self-collision margin.

Do not reward knee flexion independently of load and swing state.

### Command and orbital group

Only after T2:

- commanded CoM velocity/yaw tracking;
- feasible foothold tracking;
- two-step return toward the nominal state;
- comparable left/right touchdown and flight timing;
- progress without step-to shuffling.

Do not directly reward a low estimated spectral radius. Estimate it over
evaluation data and use it for selection.

### Advantage separation

At minimum, log returns and advantages separately for:

1. standing/survival;
2. support transfer;
3. swing/placement;
4. command tracking;
5. soft efficiency/style.

If one group dominates gradients, normalize or use separate critics before
changing scalar weights blindly.

## Curriculum

### S — Teacher-free standing

Entry: current physically loaded control-v1 standing lineage.

Exit: adjacent checkpoints pass the complete 20-second Gate S with:

- physical teacher disabled;
- gait clock/oscillator disabled;
- zero command;
- no pushes or domain randomization;
- no foot overlap;
- valid neck-sidecar tracking;
- all posture, support, drift, and survival thresholds.

No-go: any failure. Continue standing repair only.

### T0 — Planted reciprocal weight transfer

- flat ground;
- zero velocity and yaw command;
- explicit `TRANSFER_T0` mode;
- both feet planted;
- small reciprocal load target;
- slow fixed period;
- no sagittal swing;
- no periodic knee lift;
- no terrain, push, or command randomization.

Exit requires:

- repeated target-sign crossings in both directions;
- each half-cycle reaches its load milestone;
- both feet retain at least `0.95` duty factor;
- positive conservative COM margin;
- no posture/height regression;
- no static side bias;
- adjacent deterministic checkpoints pass.

### T1 — Alternating 90/10 full support without flight

- explicit `UNLOAD_T1` mode;
- begin every half-cycle in measured double support;
- move COM and capture point at least `0.010 m` inside the accepting sole;
- hold at least `0.90` load on the accepting leg and no more than `0.10` on
  the released leg for at least `0.12 s`;
- retain toe or heel contact on the released side and give no flight credit;
- return through double support each half-cycle.

Exit requires:

- at least four certified holds per anatomical leg in 20 seconds;
- balanced left/right completion and a continuous measured reciprocal target;
- no full flight credit;
- no loaded-knee collapse;
- bilateral half-cycle score within tolerance.

### T2 — Causal bilateral whole-foot raise

- explicit `STEP_T2` mode;
- no forward progression initially;
- release only after the measured T1 support proof;
- clear every sole corner at least `0.020 m` for at least `0.08 s`;
- accept only an exclusive touchdown followed by double support;
- exact physical foot collision.

Exit requires:

- at least two valid lift/touchdown events per foot;
- at least four complete mirrored cycles per 20 seconds;
- nonzero single-support fraction on both legs;
- exclusive touchdowns;
- zero premature release;
- no overlap or penetration;
- standing survival/posture retained.

### T3 — First foothold-controlled steps

- fixed forward command no greater than `0.05 m/s`;
- fixed cadence;
- bounded CoM-state foothold prior;
- feasible-set projection;
- 14-action residual policy;
- no pushes or terrain.

Exit requires:

- both two-step maps contract with bootstrap confidence;
- realized touchdowns track feasible targets;
- left/right clip rates and errors are comparable;
- no toe-to-toe step-to shuffle;
- adjacent deterministic checkpoints pass.

### T4 — Flat `0.10` then `0.20 m/s`

Increase only one speed boundary at a time. Condition nominal step length,
cadence, and feedback gains on the certified bin. Keep balanced lead phases
and mirrored evaluation.

Only after T4 passes may the existing roadmap continue to:

1. backward and lateral flat commands;
2. yaw/turning;
3. broader speeds;
4. pushes and narrow dynamics randomization;
5. boxes, uneven terrain, and stairs.

## Ablation matrix

Run each ablation from the same last passing stage checkpoint with a fresh
optimizer and identical deterministic evaluator.

| ID | Comparison | Question | Primary decision metric |
|---|---|---|---|
| A1 | time-only phase vs support-gated phase | Does physical load proof prevent unilateral cycling? | bilateral milestone completion |
| A2 | load target only vs load + pressure-center target | Does within-stance CoP control improve transfer? | transfer error and torso survival |
| A3 | CoM position only vs position + velocity | Is velocity needed for touchdown contraction? | two-step spectral radius and touchdown error |
| A4 | fixed gains vs cadence-conditioned gains | Does gain scheduling improve all cadence bins? | worst-bin contraction |
| A5 | foothold prior only vs prior + learned residual | Is model mismatch bounded by the residual? | target error, fall rate, clip rate |
| A6 | hard phase boundary vs probabilistic phase window | Does timing uncertainty improve physical gait? | exclusive touchdowns and impact |
| A7 | feed-forward vs short history/recurrent adapter | Is support-transition state aliased? | bilateral cycle and mirror gap |
| A8 | stance channel routed vs combined scalar reward | Does objective separation retain early CoP control? | pressure-center contribution |
| A9 | fixed phase vs bounded touchdown correction | Does phase locking reduce drift without bounce bias? | phase error and false resets |
| A10 | symmetric data only vs structural mirror actor | Is policy chirality eliminated by construction? | actor mirror discrepancy and returns |

Do not run terrain or push ablations before T4.

## Required metrics

### Standing retention

- 20-second survival/timeout;
- upper-torso pitch/roll and angular rate;
- loaded upper-torso height;
- COM and lower-torso support-polygon error;
- signed edge margin;
- root drift;
- neck target error/spread;
- foot overlap and non-finite count.

### Support transfer

- measured and target load bias over time;
- signed half-cycle target crossings;
- peak transfer amplitude per side;
- pressure-center target/error;
- per-leg force and impulse;
- gate waiting/granted duration;
- loaded/unloaded knee state;
- geometric-mean left/right half-cycle score;
- false gate grants under low total load.

### Swing and contact

- per-leg duty factor, flight time, touchdown count, and stride interval;
- exclusive versus simultaneous touchdowns;
- same-leg consecutive touchdown count;
- foot velocity/clearance;
- stance slip;
- impact velocity/force;
- foot separation and overlap.

### Foothold control

- stance-relative `q_s` and `v_s` at decision time;
- nominal, feasible-clipped, and realized foothold;
- touchdown error;
- action deadline and remaining reach time;
- clip reason and clip rate;
- sagittal/lateral ankle and hip work;
- pressure-center versus foot-placement contribution.

### Orbital stability

For each chirality and cadence:

- left-to-left and right-to-right two-step state pairs;
- locally fitted return-map Jacobian;
- spectral radius with bootstrap confidence interval;
- contraction rate;
- state residual/invariant-set size;
- perturbation rejection time in later stages.

Spectral radius is necessary evidence for local contraction, not sufficient
evidence for large-disturbance robustness.

### Symmetry

- mirrored-command success and return;
- actor/critic mirror discrepancy;
- per-leg support, flight, touchdown, knee range, work, and target error;
- two-step map difference between chiralities;
- balanced left-first/right-first reset success.

## Go/no-go rules

### Go from Gate S to T0 only if

- adjacent exact checkpoints pass teacher-free Gate S;
- the action/reference interface is unchanged;
- explicit transfer mode is observable;
- zero-command transfer is not silently command-gated off;
- left/right reset cohorts are balanced;
- the deterministic evaluator records support milestones.

### No-go or rollback if

- any gait objective is active during Gate S;
- phase advances without valid total load;
- one half-cycle succeeds while the other remains static;
- a loaded knee flexes before support is transferred;
- reward rises while target load bias remains zero;
- COM/static-pose penalties prevent necessary transfer;
- foot penetration or overlap occurs;
- foothold targets are mostly reachability-clipped;
- local return maps diverge or chirality maps disagree materially;
- standing posture, height, or survival regress;
- vision or neck actions enter the body actor;
- the 14-action contract changes.

## Compact claim-to-source map

| Claim | Primary source(s) | Evidence or inference | Dropbear decision |
|---|---|---|---|
| CoM velocity is required in dynamic balance state | REF-015, REF-018 | Evidence | observe `q_s` and `v_s` |
| Static COM-in-support is not walking stability | REF-014, REF-015 | Evidence | evaluate hybrid orbit and touchdowns |
| Local orbital stability can be tested through an S2S map | REF-014, REF-019 | Evidence | identify two-step maps |
| Stable feedback region changes with cadence | REF-014 | Moderate evidence | identify gains per cadence bin |
| Early CoP and later step placement are complementary | REF-017 | Evidence | retain separate stance and step channels |
| Swing placement depends on contralateral stance state | REF-016 | Evidence | gate swing on measured support |
| Recovery differs by plane, speed, and direction | REF-018, REF-021 | Evidence | stratify bins and gains |
| Nominal linear maps fail under larger perturbations | REF-021 | Evidence | use bounded residual/routing later |
| H-LIP S2S foothold feedback works on a physical biped | REF-019 | Evidence | use a feasible foothold prior |
| Periodic foot force/velocity costs can learn physical biped gaits | REF-020 | Evidence | use uncertain phase windows after T1 |
| T0 needs an explicit zero-command activity mode | local code audit | Engineering inference | remove command-speed ambiguity |
| Support proof must precede Dropbear swing | AGENTS rules + REF-016 | Project constraint informed by evidence | early hybrid gate |
| Spectral radius should not be a PPO reward | REF-014 limitation | Engineering inference | evaluator/selector only |
| Reachability projection is mandatory | REF-019 limitation + control-v1 mechanics | Engineering inference | project every foothold |
| Body vision remains disconnected during this curriculum | project architecture | Project constraint | blind/inertial body actor |

## Five highest-impact recommendations

1. Do not start any oscillator until adjacent teacher-free checkpoints pass the
   full 20-second Gate S.
2. Replace command-speed gating for T0 with an explicit actor-visible transfer
   mode; zero locomotion command must coexist with an active planted-transfer
   objective.
3. Train and measure two complementary mechanisms: within-stance
   pressure-center/ankle/hip redirection first, then next-foot placement.
4. Build a cadence-conditioned, reachability-projected foothold prior from
   stance-relative CoM position and velocity, with the learned policy only as
   a bounded 14-action residual.
5. Promote from measured bilateral lift/touchdown cycles and contracting
   left/right two-step maps—not reward, knee range, viewer appearance, or
   epoch count.

## Source register

- [REF-014](../../.aiwg/research/findings/REF-014.md) — Reimann and Bruijn,
  feedback-controlled walking stability.
- [REF-015](../../.aiwg/research/findings/REF-015.md) — Hof et al., XCoM and
  margin of stability.
- [REF-016](../../.aiwg/research/findings/REF-016.md) — Rankin et al.,
  stance-conditioned mediolateral foot placement.
- [REF-017](../../.aiwg/research/findings/REF-017.md) — Reimann et al.,
  complementary CoP and stepping mechanisms.
- [REF-018](../../.aiwg/research/findings/REF-018.md) — Vlutters et al.,
  CoM-velocity perturbation recovery.
- [REF-019](../../.aiwg/research/findings/REF-019.md) — Xiong and Ames,
  H-LIP S2S control on Cassie.
- [REF-020](../../.aiwg/research/findings/REF-020.md) — Siekmann et al.,
  periodic reward composition on Cassie.
- [REF-021](../../.aiwg/research/findings/REF-021.md) — Liu et al., limits of
  nominal foot-placement generalization.
