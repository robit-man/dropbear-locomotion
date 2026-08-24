# Human rehabilitation principles for the Dropbear mobility curriculum

- Date: 2026-07-31
- Scope: evidence-informed curriculum architecture for `dropbear-control-v1`
- Sources: REF-022 through REF-036
- Boundary: this is an engineering translation of rehabilitation research, not
  medical advice and not a claim that a robot learns through human
  neuroplasticity.

## Research question

Which physical-therapy and motor-relearning strategies used to restore human
mobility have a defensible analogue in a staged humanoid locomotion curriculum?

## Method

The review prioritized clinical practice guidelines, systematic reviews,
randomized trials, and quantitative biomechanics. Evidence was graded in
`.aiwg/research/quality-assessments/`. Human treatment dose, joint angles,
heart-rate intensity, and clinical outcome thresholds were deliberately not
copied into PPO.

## Main conclusion

The best-supported translation is a **task ladder with measurable repetitions,
graded difficulty, explicit error feedback, fading assistance, and retention
tests**. Prerequisite balance work should enable the next skill, but it cannot
stand in for practicing that skill. Perturbation and environmental variability
should be added after the nominal primitive is real, then evaluated on held-out
conditions because trained recovery does not automatically generalize.

## Evidence-to-engineering matrix

| Rehabilitation principle | Evidence | Dropbear translation | Failure prevented |
|---|---|---|---|
| Baseline assessment and goal-oriented practice | REF-022 | Deterministic fixed-protocol gate before training; define one missing primitive per stage | Optimizing an unmeasured or already-broken interface |
| Task-specific high-dose practice | REF-023, REF-024 | Count valid transfers, releases, touchdowns, bilateral cycles, and distance | Calling standing or static weight shift “walking” |
| Graded task difficulty | REF-022, REF-025 | Increase one variable at a time: transfer amplitude, release depth, crouch depth, yaw, speed, then terrain | Broad randomization before acquisition |
| Part-task to whole-task progression | REF-025, REF-026 | Train complete transition phases after isolated prerequisites; always restore the terminal stand | A static folded-knee pose scoring as crouch |
| Augmented target/error feedback | REF-022, REF-027, REF-030 | Observe reference phase/setpoint and measured error; zero new columns at warm start | A hidden target or reward-only learning problem |
| Fade cues and assistance | REF-023, REF-027, REF-030 | Teacher-free deterministic retention and boundary tests | Controller passthrough mistaken for policy skill |
| Bilateral symmetry without rigid pinning | REF-026, REF-027 | Balanced mirror cohorts and load/timing metrics; allow transient recovery motion | Frozen straight leg or reward-enforced immobility |
| Progressive reactive-balance practice | REF-028 | Blocked low-magnitude events, then interleaved directions and held-out impulses | Memorized recovery to one push |
| Arms participate in recovery | REF-029 | Keep locomotion arm actions active; score reduction of CoM/torso error, not arm amplitude | Static arms-behind counterweight exploit |
| Intensity and later variability | REF-023, REF-024 | Maximize valid skill repetitions per simulated second; add variability only while valid-step yield remains high | High throughput of invalid motions |
| Effort and fatigue monitoring | REF-023, REF-025 | Phase-stratified work/power diagnostics; economy is a tie-breaker after safety | Energy penalty suppressing necessary recovery |
| Targeted asymmetry shaping | REF-031, REF-032 | After bilateral gait exists, use small mirrored differential challenges, washout, and challenge-off retention | Permanent dominant-leg compensation or a symmetry gain that exists only under assistance |
| Assist-as-needed scaffolding | REF-033, REF-036 | Use the minimum aid that preserves valid repetitions; record aid strength and require aid-off transfer | Teacher/controller dependence or mode labels mistaken for policy skill |
| Successive shaping plus transfer | REF-034 | Shape one measured missing primitive, then insert it into complete mirrored cycles | A better isolated knee or load metric with no functional gait |
| Native-context retention | REF-035 | Evaluate in ordinary flat physics after removing support, cue, or differential challenge | Context-specific gains promoted as general locomotion |

## Curriculum directive

### 0. Assessment is part of training

Every stage starts with a deterministic parent evaluation and ends with an
adjacent-checkpoint comparison. Report the number of **valid task repetitions**
along with environment steps. Population survival alone is not evidence of
learning.

### 1. Reciprocal planted weight transfer

Use a visible continuous left/right load target with measured target error.
Keep both feet planted. Score phase-correct support exchange, bias, torso
orientation, support margin, upper-torso height, root travel, and knee range.
Progress transfer amplitude only after bilateral milestone counts and the
teacher-free boundary condition pass.

This corresponds to targeted weight-shift practice with augmented feedback
(REF-027), but the robot gate remains the stricter control-v1 contract.

Assistance follows an explicit acquisition ladder:

```text
minimum assistance that preserves valid transfers
  → reduced assistance at the same target
  → assistance-off deterministic retention
```

REF-033 does not show that assist-as-needed is broadly superior. REF-036
likewise found no short-term clinical superiority between passive, assistive,
and conventional modes. The evidence supports
using assistance to expose a specific missing subtask while measuring that
subtask directly. Assistance strength is therefore one graded axis, not an
unrecorded controller detail. If reduced-assistance or assistance-off evidence
fails, restart from the last passing same-lineage parent; do not continue from
the dependent child.

### 2. Small load-conditioned foot release

After reciprocal transfer, introduce only a small knee/foot release on the
unloaded side. The support proof must precede swing reference. Count a release
only when total foot load is valid, the opposite leg supports the body, and the
released foot returns cleanly.

This is graded part-task practice. It is not yet walking.

### 3. Shallow crouch as a complete exercise cycle

Use stand → descend → hold → ascend → re-stabilize, initially at 20 mm depth.
The first cohort is centered and straight. After it passes, add balanced small
positive/negative **body-yaw pose** targets; do not misuse a locomotion yaw-rate
command. Add limited phase-dependent forward torso pitch during the crouched
portion and blend the target back to the strict standing orientation before
the terminal hold.

Arms remain policy-controlled. During active crouch phases, remove any neutral
arm-deviation objective that prevents useful counterbalance. Credit arm motion
only through reduced torso angular rate, CoM excursion, or support error. Keep
a soft extension envelope so static rearward arm extension cannot replace leg
coordination.

Required phase-stratified metrics:

- commanded and achieved depth;
- descent/hold/ascent vertical-position and vertical-velocity error;
- bilateral knee excursion, timing, and loaded-flexion balance;
- foot load and CoP path;
- CoM and lower-torso support-polygon margins;
- torso pitch/roll relative to the phase target;
- yaw pose error and returned-yaw error;
- arm angular motion and its correlation with reduced body error;
- mechanical power and normalized effort by phase;
- terminal standing gate under the original strict protocol.

Economy is evaluated only after safe completion. A recovery action may exceed
nominal effort; it must not be suppressed merely to reduce power.

### 4. Flat bilateral walking

The foundation proceeds from the proven support exchange to a small staged
hip/knee swing and then complete bilateral lift/touchdown cycles. Walking
promotion requires measured left/right release, swing, touchdown, stance time,
step length, and multi-cycle continuity. Static balance rewards remain safety
constraints, not the main task.

Once the primitive exists, increase the dose of valid walking and only then
vary command speed and direction. REF-023 and REF-024 specifically warn against
expecting impairment or balance exercises to produce locomotor outcomes
without substantial stepping practice.

If one leg remains dominant after a genuine bilateral stepping primitive
exists, REF-031 and REF-032 support a bounded **error-augmentation** refinement:
apply a small differential challenge to the overperforming/underperforming
pair, alternate the challenged chirality across matched cohorts, then remove
the challenge. This is not a permanent split environment. Promotion occurs
only on the ordinary flat task after washout.

Spatial and temporal symmetry remain separate. A better step-length ratio
cannot substitute for balanced stance time, support load, flight time,
foot-release yield, or bilateral touchdown evidence.

REF-034 adds a related shaping rule: target one diagnosed failure at a time,
then require that primitive to transfer into complete uninterrupted cycles.
Do not literally restrain the dominant robot leg. Use equally populated
mirrored cohorts and preserve safe bilateral support.

REF-035 adds a context rule: performance in a supported/reference acquisition
lane is not evidence of ordinary flat locomotion. Promotion is conducted in
the native flat task after assistance and differential challenges are removed.

### 5. Reactive balance and environmental variability

Under the repository's non-negotiable policy, pushes, boxes, uneven terrain,
stairs, and broad velocity curricula remain blocked until flat symmetric
walking passes.

Then use:

1. blocked, low-magnitude perturbations at known stance phases;
2. mirrored sagittal and lateral directions;
3. interleaved direction, onset, and magnitude;
4. held-out directions and phases;
5. nominal-physics retention after randomized training.

Measure peak CoM displacement and velocity, margin of stability, support
margin, capture-step location, time to re-stabilize, height recovery, arm
contribution, and work used. REF-028 shows why passing trained events is not
enough: laboratory recovery improved without a significant daily-life fall
benefit.

## Feedback and assistance contract

1. Every reference signal used by a feed-forward actor must be observable.
2. Every corresponding measured error must be observable when it changes the
   desired action.
3. Appended observation columns use the control-v1 frozen-prefix adapter path.
4. Teacher/reference strength is recorded as part of the checkpoint interface.
5. Promotion is teacher-free.
6. Boundary and cue-off tests are mandatory.
7. Viewer motion is audit evidence only; it cannot replace population metrics.

## What not to copy from human rehabilitation

- clinical repetitions per week;
- heart-rate zones as PPO intensity;
- human joint-angle templates;
- human asymmetry caused by neural injury;
- therapist assistance as a permanent controller;
- a clinical balance score as a reward coefficient.

## Evidence gaps

- There is no direct evidence for the best order of robot crouch versus first
  swing acquisition.
- Human feedback studies do not determine the correct actor observation or
  normalizer interface.
- Perturbation research does not determine Dropbear impulse magnitudes.
- The two active arm coordinates are much smaller than a human arm strategy.
- Human task variability evidence assumes an existing capacity to step.

These parameters require bounded ablations and deterministic control-v1
evaluation.

## Quality register

| REF | Evidence type | GRADE | Primary use |
|---|---|---:|---|
| REF-022 | Motor-learning synthesis | MODERATE | Curriculum vocabulary |
| REF-023 | Locomotor clinical guideline | HIGH | Task-specific stepping |
| REF-024 | Three-arm randomized stepping trial | HIGH | Dose, intensity, later variability |
| REF-025 | Sit-to-stand meta-analysis | MODERATE | Repetitive complete transition |
| REF-026 | Sit-to-stand biomechanics review | MODERATE | Phase-specific diagnostics |
| REF-027 | Weight-shift biofeedback RCT | MODERATE | Target/error observability |
| REF-028 | Perturbation RCT | HIGH | Held-out recovery evaluation |
| REF-029 | Randomized arm-slip experiment | MODERATE | Active arms in recovery |
| REF-030 | APTA Parkinson guideline | HIGH | External cueing with cue-off retention |
| REF-031 | Split-belt systematic review/meta-analysis | MODERATE | Targeted error augmentation and transfer |
| REF-032 | Repeated split-belt randomized trial | MODERATE | Differential challenge, retention, and symmetry specificity |
| REF-033 | Assist-as-needed randomized gait trial | MODERATE | Minimum assistance, targeted subtask, assistance-off proof |
| REF-034 | Lower-extremity constraint/shaping randomized trial | MODERATE | Successive approximation and whole-task transfer |
| REF-035 | Supported treadmill versus overground randomized trial | MODERATE | Native-context transfer and separate symmetry gates |
| REF-036 | Passive versus assistive robotic gait RCT | LOW | Reject assistance-mode assumptions; require measured transfer |

## Source links

- REF-022: https://doi.org/10.3389/fnsys.2019.00074
- REF-023: https://doi.org/10.1097/NPT.0000000000000303
- REF-024: https://doi.org/10.1161/STROKEAHA.119.026254
- REF-025: https://doi.org/10.1097/MD.0000000000045625
- REF-026: https://doi.org/10.1016/j.rehab.2022.101676
- REF-027: https://doi.org/10.3390/jpm13121726
- REF-028: https://doi.org/10.1001/jamanetworkopen.2023.8422
- REF-029: https://doi.org/10.1016/j.jbiomech.2023.111737
- REF-030: https://doi.org/10.1093/ptj/pzab302
- REF-031: https://doi.org/10.1177/15459683211011226
- REF-032: https://doi.org/10.1038/s41598-025-98322-3
- REF-033: https://doi.org/10.1186/s12984-020-00800-4
- REF-034: https://doi.org/10.1080/02699052.2024.2328808
- REF-035: https://doi.org/10.1016/j.apmr.2016.11.022
- REF-036: https://doi.org/10.1016/j.gaitpost.2026.110249
