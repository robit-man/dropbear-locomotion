# Dropbear Full Training Strategy

- Status: normative staged strategy
- Plant: `dropbear-control-v1`
- Current stage: preservation-first standing recovery
- Advancement rule: measured behavior gates, never elapsed epochs

## Why the objectives must be staged

Several individually reasonable objectives compete when enabled together:

| Objective | Useful behavior | Failure when overconstrained |
|---|---|---|
| upright torso and height | prevents backward arch and knee-fold collapse | rigid posture can prohibit recovery steps |
| COM control | keeps balance dynamically recoverable | absolute position anchoring suppresses necessary COM motion |
| equal foot load | removes persistent side bias | forbids the load transfer required to lift a foot |
| pose/reference tracking | supplies a mechanically valid prior | can preserve a shuffle or fight task-space recovery |
| symmetry | prevents anatomical-side specialization | instantaneous equality can eliminate alternating gait |
| foot clearance | enables swing and obstacle traversal | premature lift destabilizes support and encourages hopping |
| foot slip/energy costs | improves physical efficiency | excessive cost suppresses fast catch steps |
| random commands and terrain | builds robustness | broadens credit assignment before the base skill exists |
| exploration | discovers recovery and gait transitions | destroys a useful warm-start basin if introduced abruptly |

The solution is not one larger weighted sum. It is a sequence in which each
new degree of freedom is enabled only after the policy has proved the support
condition that makes it safe.

## Objective hierarchy

Every stage must keep three classes of signal distinct.

### Hard physical validity

These never become negotiable:

- finite state and action values;
- exact control-v1 action and coordinate contract;
- collision-valid feet with no severe self-overlap;
- joint and effort limits;
- correct foot contact bodies; and
- termination on unrecoverable orientation.

### Task-space objectives

These describe what the robot must accomplish:

- reset-calibrated upper-torso orientation and angular damping;
- upper-torso height sufficient to prevent knee-fold collapse;
- commanded COM velocity and yaw rate;
- COM location relative to the measured support region;
- survival through the full evaluation horizon; and
- later, terrain-relative foot clearance and obstacle progress.

### Soft priors

These shape a valid solution but must not veto one:

- reference joint pose and motion;
- centered bilateral load during quiet standing;
- action rate, energy, foot slip, and arm posture;
- approximate left/right statistical symmetry; and
- cadence and nominal step-length preferences.

Task-space success always outranks a soft prior. For example, a fast catch
step may temporarily move the COM, bend a loaded knee, create unequal foot
load, and use more energy.

## Stage 0 — immutable mechanics and interface gate

Before every new lineage:

1. run the control-v1 mechanical suite;
2. verify the source USD/hash and 14-action joint order;
3. preserve residual scale `0.20` and all action transforms;
4. verify actor/critic observation order and mirror signs;
5. reset only motor coordinates while closures remain passive; and
6. reject any checkpoint from a different coordinate contract.

No reward tuning can compensate for a changed action interface or incorrect
closed-loop mechanism.

## Stage 0.5 — physically loaded reset gate

The authored control-v1 CAD pose is not a standing reset. Both feet begin
airborne, first contact occurs near 0.16 s, and vertical COM velocity reaches
about `-1.65 m/s`. Training from that state entangles impact recovery with
standing and makes every later gait objective harder to interpret.

A reset candidate must be produced by the simulated closed-chain mechanism,
not by independently assigning motor coordinates. It must include all 83
joint positions and the free-root pose. At the evaluation reset:

- both feet must begin in contact;
- root and joint velocities are explicitly zero;
- COM must lie inside the measured support region;
- upper-torso orientation must be near its calibrated upright state;
- feet must not overlap or penetrate;
- the candidate must improve deterministic survival over the CAD reset; and
- the result must repeat for adjacent or equivalent trials.

A visually balanced or low-velocity frame from a fall does not pass. The
captured pose may depend on incoming momentum, previous action, or oscillator
phase. If zeroing velocity makes it fail, it is not an equilibrium reset.

The loaded upper-torso height measured from the promoted reset becomes the
standing-height target. The unloaded CAD height (`1.62 m` in older branches)
must not remain as an unrelated fixed target.

## Stage 1 — preservation-first standing recovery

Command is fixed at zero. Terrain, pushes, gait rewards, swing rewards, and
domain randomization remain disabled.

The inherited Stage 70l actor supplies the known recovery basin. New measured
COM-support error and reset-calibrated upper-torso state enter through an
adapter:

- freeze every inherited actor parameter;
- freeze exploration noise;
- freeze the inherited observation-normalizer prefix and count;
- normalize only appended channels with independent moments;
- train only appended first-layer columns; and
- train the critic normally.

Standing rewards use upper-torso orientation, angular velocity, loaded
height, and COM-over-support as task-space signals. Generic root
flat-orientation reward is disabled because the control-v1 articulation root
is near foot level and does not define torso upright. Reference pose, load
equality, zero-speed, and slip remain weak costs.

Gate:

- two adjacent deterministic checkpoints improve on `3.905 s`;
- zero non-finite and severe-overlap failures;
- knee range is not suppressed below the source recovery range;
- no persistent lateral/posture side bias; and
- eventually at least `95%` of 64 environments survive 10 seconds.

The adapter may be expanded or trained longer if it preserves but does not
improve behavior. The inherited actor must not be unfrozen merely because a
fixed epoch count elapsed.

## Stage 2 — controlled actor unfreeze

After Stage 1 shows adjacent deterministic improvement:

1. retain the frozen normalizer prefix;
2. unfreeze the actor output head and final hidden layer first;
3. use a fresh optimizer and bounded realized actor step;
4. retain the exact exploration standard deviation initially;
5. evaluate every adjacent checkpoint; and
6. stop at the first deterministic survival or knee-recovery regression.

Earlier layers unfreeze only if the adapter plus output layers plateau while
the deterministic gate remains passed.

## Stage 3 — reciprocal support foundation

Keep flat ground and a fixed zero or very small forward command. Do not request
full swing.

For the current lineage this stage uses exactly zero locomotion command and
the explicit actor-visible `TRANSFER_T0` mode. The complete deployment order
and numeric gates are defined in
[18](18_POST_STANDING_WEIGHT_SHIFT_CROUCH_DEPLOYMENT.md). Planted transfer,
unloaded-knee compliance, centered shallow crouch, and coupled
crouch/transfer all pass before foot release.

Train a mirrored support transition:

1. measured load shifts toward the intended stance foot;
2. the opposite foot unloads;
3. phase may advance only after measured support transfer;
4. left- and right-support reset cohorts are balanced; and
5. torso height and orientation remain active.

Statistical symmetry means equal long-horizon left/right opportunity, contact
time, touchdown count, flight time, and work. It does not mean both legs must
have identical instantaneous state.

Gate:

- repeated signed support transfer in both directions;
- nonzero phase-correct single support on both legs;
- no permanently frozen oscillator phase;
- no decline in upright survival; and
- left/right support metrics within a recorded tolerance.

## Stage 4 — small load-conditioned foot release

Add only a small hip/knee swing target after the opposite leg proves support.
Clearance and advance are rewarded only for the unloaded foot. The stance leg
retains height/orientation responsibility.

Gate:

- more than one touchdown per foot per episode;
- nonzero same-leg stride intervals on both sides;
- bilateral flight and touchdown timing remain comparable;
- both knees show meaningful phase-conditioned range; and
- feet remain collision-valid.

## Stage 5 — complete flat reference gait

Restore the mechanically derived staged gait only after Stage 4 passes:

- heel strike and loading;
- midstance;
- toe-off and push-off;
- early swing and high knee;
- swing advance;
- knee extension; and
- pre-contact.

Begin with a fixed `0.10 m/s` forward command, then `0.20 m/s`. Keep command
startup ramps and evaluate deterministic means, not viewer impressions.

Gate includes survival, commanded velocity error, bilateral stride interval,
touchdown count, phase-conditioned knee motion, foot clearance, torso roll,
slip, and work.

## Stage 6 — balanced planar command curriculum

Velocity diversity enters through balanced explicit bins rather than an
uncontrolled uniform distribution:

1. stand;
2. forward and backward at `0.10/0.20 m/s`;
3. left and right strafe at `0.10/0.20 m/s`;
4. left and right yaw turns;
5. combined forward-turn commands;
6. speeds to `0.50 m/s`; and
7. only after those gates, speeds to `1.0 m/s`.

Each batch and evaluation sweep must contain equal chirality/direction
opportunity. Difficulty increases only when every current bin passes.

## Stage 7 — disturbances and dynamics randomization

Introduce lateral impulses first, then bounded mass, friction, motor-strength,
latency, and sensor perturbations. Randomization ranges expand based on the
worst passing bin, not mean reward.

A disturbance recovery may use asymmetric transient motion. Penalize
persistent statistical bias, not the catch step itself.

## Stage 8 — terrain curriculum

Terrain is a robustness stage, not the mechanism used to discover basic
alternation.

Order:

1. mild uneven ground;
2. low anchored boxes approached from trained directions;
3. randomized box height and placement;
4. curbs and gaps;
5. ascending/descending stairs; and
6. mixed terrain.

Terrain-relative scan input enters through the same preservation-first adapter
protocol. Foot clearance is measured relative to local terrain. A foot
intersecting a box is a physics/data-validity failure, never successful
clearance.

## When more research is warranted

A broad literature pass is not the current bottleneck. Resume targeted
research only if one of these evidence triggers occurs:

- no actuator/physics-derived full state passes the loaded reset gate, in
  which case investigate constrained equilibrium optimization or a temporary
  stabilizing teacher controller;
- Stage 1 preserves the source actor but adapter capacity cannot improve
  deterministic survival;
- controlled unfreezing repeatedly destroys the standing basin;
- measured state aliasing shows the feed-forward actor needs recurrence or
  explicit short history;
- support-gated release passes but periodic bilateral stepping does not
  emerge; or
- sim-to-real preparation requires a specific actuator, latency, or system
  identification method.

At that point use a narrow best-practices audit around the failed gate—such as
residual-policy adaptation, recurrent recovery policies, constrained RL, or
teacher-student locomotion—not another undirected survey.
