# Stage 71af — Normal standing over the physical support polygon

## Failure that triggered the stage

The Stage 71ae viewer showed an almost vertical upper torso, but the complete
leg chain leaned forward and the whole-body COM projection sat close to the
toe edge. The previous `com_over_support` signal was disabled in that branch,
and its legacy implementation used one rigid-body origin per foot rather than
a physical support polygon.

The first replacement audit also failed safely: it selected collision vertices
by local `Z`, but the imported control-v1 foot frames are rotated. The resulting
four-point shape was only about 6 mm long. No training used that measurement.

## Corrected geometry

The final support geometry is derived from the control-v1 foot collision
assemblies. The sole slice is the first collision-vertex band that spans both
heel and toe (lowest five percent in the measured flat-foot orientation).
Those body-local corners are transformed by each live foot pose and combined
into the bilateral support polygon in the robot heading frame.

At the imported loaded reset:

- COM is 11.1 cm forward of polygon center.
- Lower torso is 10.1 cm forward of polygon center.
- Signed nearest-edge margin is only 1.3 cm.
- The visual observation therefore matched the operator's diagnosis.

## Controller finding

A single scalar sagittal correction could not meet both objectives:

- High capture-point authority centered COM and hips but held the visual torso
  roughly 10 degrees backward.
- High torso authority straightened the torso but left COM roughly 12 cm
  forward.

The corrected teacher has two outputs:

1. Capture-point correction through mirrored PG and ankle coordinates.
2. Absolute visual-torso correction through paired hip coordinates.

The refined controller/reference search uses:

- Static PG baseline: `±0.0833333333 rad`
- Static hip baseline: `+0.275 rad`
- Capture-point gain: `+3.0 rad/m`
- Visual-torso gain: `-4.0 rad/rad`
- Ankle-to-PG ratio: `+1.0`
- Maximum correction per channel: `0.25 rad`

The 3-second refinement found multiple bilateral-contact lanes satisfying both
support geometry and visual posture. Representative environment 160:

- COM center error: 1.04 cm forward, 0.94 cm lateral maximum
- Lower-torso center error: 3.67 cm forward, 1.01 cm lateral maximum
- Minimum signed COM margin: 10.74 cm
- Maximum pressure-center error: 4.71 cm
- Mean absolute visual pitch: 1.30 degrees
- Maximum absolute visual pitch: 3.72 degrees
- Bilateral contact: 100%

The one-time translation required to repair the invalid imported pose is
reported separately from settled drift. Promotion uses settled drift only.

The final fixed-controller replay then passed all 16 lanes for 20 seconds:

- Maximum COM-center error: 0.14 cm forward, 0.25 cm lateral
- Maximum lower-torso error: 3.58 cm forward, 0.05 cm lateral
- Minimum signed COM margin: 11.41 cm
- Maximum pressure-center error: 1.82 cm
- Mean absolute visual pitch: 1.34 degrees
- Maximum absolute visual pitch: 3.72 degrees
- Settled root drift: 0.12 cm
- Bilateral contact: 100%

Artifact:
`evaluation/stage71af_normal_stand_split_fixed16_20s.json`.

This certifies the reference and physical teacher only. It is not evidence
that the distilled policy has passed teacher-free Gate S.

## Head/neck resistance correction

The first live distillation branch exposed visible Stewart-platform recoil.
The pinned upstream manifest identifies all six `head_LeadScrew*` coordinates
as SDK-actuated neck joints while keeping the RL body-action count at 22.
Locally they had been grouped with the 55 genuinely passive coordinates at
damping `0.9`.

Stage 71ag therefore splits the six lead screws into a parallel, damping-only
neck resistance group:

- stiffness: exactly `0`
- damping: `50.0`
- armature: `0.001`
- effort limit: `200`
- learned/commanded head position in this stage: none

This damps linear head recoil without inventing a neutral pose command or
changing the 14-action locomotion policy. A future neck position controller
must remain a separately gated sidecar. A 32-lane one-update smoke completed
without non-finite, orientation, or foot-overlap terminations:
`evaluation/stage71ag_head_resistance_scope_smoke.log`.

The continued run is
`2026-07-29_11-04-22_stage71ag_normal_standing_head_resistance_adapter`.

## Teacher-free failure and Stage 71ah DAgger correction

The first policy-only Gate S run on Stage 71ag model 27 failed all 16 lanes.
After correcting inference order to match training—mirror-project the inherited
actor first, then add the learned balance correction—mean survival improved
from 1.93 to 2.63 seconds but still failed:

- fall rate: 100%
- worst COM forward error: 53.5 cm
- minimum signed COM margin: -41.1 cm
- mean absolute visual pitch: 10.0 degrees
- head lead-screw RMS velocity: 0.0304 m/s

Artifacts:

- `evaluation/stage71ag_model27_teacherfree_gate16_20s.json`
- `evaluation/stage71ag_model27_teacherfree_gate16_20s_orderfixed.json`

The pure-teacher adapter loss had already plateaued near `0.004`; more epochs
on the same distribution would therefore not address the failure. The learned
adapter had never seen the states induced by its own small errors.

Stage 71ah changes the rollout distribution using dataset aggregation:

1. Apply the current learned adapter after inherited actor mirror projection.
2. Compute the full physical teacher correction at the visited student state.
3. Add only
   `teacher_strength * (full_teacher - learned_student)` physically.
4. Continue labeling every visited state with the full teacher correction.

At teacher strength one this exactly reproduces the teacher without double
correction. At zero it is a pure student rollout. The first 0.50-strength
smoke remained finite and in bilateral contact, while BC loss rose from the
misleading `0.004` plateau to `0.308`, confirming covariate shift.

Rejected run:
`2026-07-29_11-19-20_stage71ah_normal_standing_dagger050`.

## Training rule

`scripts/train_stage71af_normal_standing_support_polygon.sh` restarts from the
original Stage 71y checkpoint, not from rejected Stage 71ae weights. It appends
thirteen observation channels and distills the two teacher outputs into an
isolated two-output adapter. The inherited actor and normalizer are frozen.

Walking remains locked until the physical teacher is disabled and a
20-second policy-only Gate S evaluation passes.

## Stage 71ai: corrected conservative DAgger handoff

The first Stage 71ah DAgger attempt was invalidated after iterations 31--32.
It inherited the legacy `model_23.pt`, which contains no learned standing
adapter, so the loader created a zero adapter while the physical teacher was
already reduced to 0.50. The regression was immediate: adapter BC loss remained
above 0.21 while visual-torso and support-polygon errors worsened.

Stage 71ai corrects the lineage and handoff:

- warm-start from Stage 71ag `model_32.pt`, which already contains the
  full-teacher-distilled two-output adapter;
- begin DAgger at residual-teacher strength 0.75;
- train against the full controller correction on every visited state;
- reject DAgger checkpoints that do not already contain the adapter;
- retain the zero-command, nominal flat-ground standing isolation and the
  six-head-leadscrew viscous damper.

Teacher strength may decrease only after a policy-only 20-second standing gate
improves at the current handoff. Epoch count or BC loss alone cannot authorize
the reduction.

Before DAgger, the later Stage 71ag `model_32.pt` policy-only gate improved
mean survival from 2.63 seconds at model 27 to 3.34 seconds. It still had a
100% fall rate and therefore did not pass Gate S. This establishes model 32 as
the better student initialization without mislabeling it as a valid standing
policy.

Artifacts:

- `evaluation/stage71ag_model32_teacherfree_gate16_20s.json`
- `evaluation/stage71ai_dagger075_lineage_smoke.log`

The first two 32-lane Stage 71ai batches had no non-finite, bad-orientation, or
foot-overlap terminations. Mean episode length increased from 62 to 137 steps
and the timeout fraction increased from 8% to 30%. Raw episode reward is not a
promotion metric here because longer episodes accumulate more penalty.

The 32-lane model 33 policy-only gate regressed to 2.34 seconds and is
rejected. The first 512-lane update did not reproduce that small-batch
overfit: its saved model 32 improved policy-only mean survival to 4.34 seconds
and reduced head lead-screw RMS velocity to 0.026 m/s. Fall rate remains 100%,
so this is evidence to continue the 0.75 teacher stage, not a Gate S pass.

Artifacts:

- `evaluation/stage71ai_model33_teacherfree_gate16_20s.json`
- `evaluation/stage71ai_sustained_model32_teacherfree_gate16_20s.json`

Later Stage 71ai checkpoints are rejected for promotion. Model 33 held mean
survival at 4.34 seconds while improving neck RMS motion to 0.015 m/s, but did
not improve standing. Model 35 drove teacher-assisted BC loss to 0.0069 while
teacher-free survival regressed to 2.54 seconds. This proves that newest-batch
teacher-assisted loss is not a valid checkpoint selector.

Stage 71aj therefore restarts from the best model 32 and:

- reduces residual-teacher strength from 0.75 to 0.50;
- lowers adapter learning rate from `3e-4` to `1e-4`;
- lowers adapter epochs from six to two;
- retains a 262,144-sample reservoir of prior DAgger latent/teacher pairs;
- adds a weight-3 per-update functional trust anchor against pre-update
  adapter outputs.

Replay sample count is emitted as plain diagnostic text, not as a trainer
loss, so it cannot create a false spike in the viewer loss graph.

Both Stage 71aj policy-only checkpoints regressed and the branch is rejected:

- model 32: 3.48 seconds mean survival;
- model 33 after one replayed update: 3.18 seconds mean survival.

This shows that replay and a trust anchor alone cannot correct a simultaneous
global reduction in teacher authority. Stage 71ak therefore stratifies
residual-teacher strength from 1.00 to 0.50 across all 512 lanes within every
rollout. The same batch contains teacher-manifold, intermediate, and recovery
states, while retaining Stage 71aj's replay and trust safeguards. The exact
viewer follows midpoint lane 256, whose teacher strength is approximately
0.75, and reports that lane's actual strength rather than the configured
maximum.

Stage 71ak model 32 reached 3.51 seconds teacher-free. Its adjacent model 33
recovered to 4.281 seconds after replay, only three 50 Hz steps below the
4.34-second Stage 71ai parent, but did not beat it. Neither checkpoint is
promoted.

Replay is now persisted inside checkpoint `infos` in FP16 and restored to the
adapter dtype on continuation. A save/restore smoke stored 1,024 samples,
restored all 1,024, and reached 2,048 after the next rollout. This prevents a
bounded process restart from silently discarding the aggregated dataset.

Stage 71am returns to the successful 0.75 neighborhood:

- immutable parent: Stage 71ai sustained model 32;
- teacher authority stratified from 1.00 to 0.75;
- adapter learning rate `5e-5`;
- one BC epoch per rollout;
- functional trust weight 5;
- persistent replay capacity 262,144.

The branch is bounded and adjacent checkpoints are teacher-free gated while it
runs. Any checkpoint below 4.34 seconds is rejected regardless of training
loss.

Stage 71am model 32 reached 4.3925 seconds teacher-free under the damping-only
neck plant, a small improvement over the 4.34-second parent. Visual review
nevertheless rejected that plant: exact state showed lead screws 1 and 2 near
their `-0.050 m` full-extension limit while screws 3 through 6 remained near
zero. Low instantaneous velocity was therefore not evidence of a stable,
level head.

Stage 71an corrects the neck plant before continuing body-policy work. The
pinned prismatic coordinates span `[-0.050, 0] m`, so the requested equal
35 mm physical extension is `-0.035 m` in simulation coordinates. A parallel
sidecar writes this target to all six screws every control step and uses
5000 N/m stiffness, 50 N·s/m damping, and a 200 N effort limit. It remains
outside the 14/22-dimensional locomotion policy. The Stage 71am model 32
teacher-free smoke under the new plant reached 4.275 seconds with no
non-finite metrics; the small regression means the body policy must re-adapt
to the corrected head reaction loads rather than treating the old checkpoint
as promoted.

The first Stage 71an body update is rejected. Teacher-free survival regressed
to 3.75375 seconds. Neck target error averaged 2.86 mm in that deterministic
gate, but fall transients produced 49.97 mm maximum screw-position spread and
0.687 m/s peak screw speed. Stage 71ao therefore restarts from the preserved
Stage 71am model 32 and increases only the independent neck sidecar to
10000 N/m stiffness, 100 N·s/m damping, and a 500 N simulation effort limit.
The body action space and standing teacher schedule are unchanged.

Stage 71ao is rejected after its first deterministic checkpoint. Although its
mean neck target error improved from 2.86 mm to 2.07 mm, peak screw velocity
increased from 0.687 m/s to 0.957 m/s and teacher-free body survival fell to
3.3775 seconds. The full-stroke maximum occurs in the collapsed impact frame,
not the visually accepted upright manual stance. The active neck sidecar is
therefore restored to Stage 71an's 5000 N/m, 50 N·s/m, 200 N configuration,
and future evaluation reports upright tracking separately from post-fall
impact behavior.

Imitation-only standing adaptation is now closed. Stage 71ai, 71aj, 71ak,
71am, and the corrected-neck continuations show that lower BC loss does not
predict teacher-free survival. Stage 71ap keeps the inherited actor,
normalizer, and exploration parameters frozen, applies the pretrained
two-output adapter in the rollout policy, and adds only that adapter to PPO's
optimizer. The critic remains trainable. Physical standing-feedback strength
is zero; dense visual-torso, COM polygon, lower-torso, support-margin,
pressure-center, height, drift, and termination rewards directly select the
adapter. Stage 71ap remains a standing-only branch and cannot enable the
oscillatory transfer stage until Gate S passes.
