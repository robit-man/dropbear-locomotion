# Stage 71aw — Teacher-Free Standing Exposure

- Date: 2026-07-29
- Plant: `dropbear-control-v1`
- Status: active; not promoted
- Run:
  `2026-07-29_15-32-30_stage71aw_nonlinear_standing_h64_teacher050to000`
- Parent:
  `2026-07-29_14-44-05_stage71av3_nonlinear_standing_h64_teacher075to050_seed7110/model_50.pt`

## Trigger

Stage 71av3 model 50 reached the 20-second ceiling on its assisted
0.75-to-0.50 teacher population. Its subsequent deterministic, physical-
teacher-free Gate S evaluation failed:

- fall rate: `1.0`;
- mean survival: `2.955 s`;
- mean root forward velocity: `-0.409 m/s`;
- minimum COM polygon signed margin: `-0.752 m`;
- maximum absolute visual-torso pitch: `0.780 rad`.

Therefore model 50 is a continuation checkpoint, not a standing promotion.

## Stage design

- Frozen inherited body actor and normalizer.
- Existing 64-wide nonlinear, two-output standing adapter remains trainable.
- Persistent 262,144-sample DAgger replay restored from the parent.
- Teacher strength is stratified from `0.50` to `0.00`.
- Exact Train Audit publishes environment 511, the literal zero-teacher lane.
- Zero command, plane, nominal physics, no pushes/randomization.
- All gait, reciprocal support, swing, phase-motion, progression, and
  reference-motion objectives remain disabled.
- The new six-screw pose-setpoint IK runs at a zero rotation/gaze setpoint;
  head motion exploration remains disabled before Gate S.

## Live-audit contract

Live state:

`/tmp/dropbear_stage71aw_h64_live.json`

The viewer displays exact trainer states without joint-space interpolation.
Its HUD reports whether the producer is active or stale, so a completed run
cannot silently look live. The published head state records:

- zero requested rotation setpoint;
- measured actuator-derived rotation estimate;
- IK pose error;
- differential-limit scale;
- no body-action or body-observation coupling.

## Initial observation

The first continuation iteration had mean episode length `66.41` policy
steps (`1.33 s`) and timeout fraction `0.0716`. This is expected to expose a
large teacher-free distribution gap and is not evidence of convergence.
Checkpoints must be judged only by the deterministic 16-lane, 20-second,
teacher-free Gate S evaluator.

## Decision rule

Do not enable `TRANSFER_T0`, an oscillator, foot release, or walking.
Continue bounded standing adaptation and evaluate adjacent checkpoints.
Promotion requires the full Gate S; viewer appearance and assisted training
timeouts are insufficient.

## Model 61 teacher-free evaluation

Model 61 achieved `16/16` 20-second teacher-free timeouts and zero falls. This
passes the survival portion but not the strict geometry portion of Gate S:

- maximum COM-polygon forward error: `0.111 m`;
- minimum signed COM margin: `0.0131 m`;
- maximum visual-torso pitch: `0.0708 rad`;
- maximum pressure-center error: `0.0982 m`;
- maximum settled root drift: `0.186 m`.

Standing training therefore continues. The implemented Stage 71ax radial
capture-recovery launcher must not start from model 61.
