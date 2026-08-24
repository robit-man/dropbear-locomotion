# Standing Support-Gate Calibration — 2026-07-30

## Decision

Gate S continues to require all of the following:

- maximum upper-torso pitch and roll: `0.1 deg`;
- maximum whole-body COM error from the calibrated mechanical-neutral support
  target: `5 mm` per axis;
- minimum COM signed support-polygon margin: `15 mm`;
- minimum lower-torso signed support-polygon margin: `15 mm`;
- maximum pressure-proxy error from the support target: `25 mm`;
- COM-to-pressure-proxy disagreement: diagnostic only.

Lower-torso center error remains reported but is not a promotion criterion or
a dense centering reward. Standing training must use
`standing_lower_torso_polygon_margin`; the legacy
`standing_lower_torso_polygon_center` reward must be zero.

## Evidence

The exact replay artifact
`evaluation/stage71bd8b_coronal_plumb_exact_replay16_5s.json` used the complete
83-DOF/root loaded state with zero velocity and bilateral contact. Across 16
lanes it produced:

- no falls;
- maximum pitch `0.00030535 rad` (`0.0175 deg`);
- maximum roll `0.00044248 rad` (`0.0254 deg`);
- maximum forward COM target error `0.001363 m`;
- maximum lateral COM target error `0.000200 m`;
- maximum pressure target error `0.005362 m`;
- maximum COM/pressure-proxy disagreement `0.005531 m`;
- minimum COM polygon margin `0.115836 m`;
- settled drift `0.000200 m`.

The old gate rejected that state solely because its lower-torso projection was
about `44 mm` from the neutral point and because its pressure proxy exceeded
an exact `5 mm` agreement limit by roughly `0.53 mm`.

Independent PG, hip, knee, ankle, and arm/counterweight sweeps retained roughly
`38–47 mm` of lower-torso center offset even when COM and upper-torso
orientation improved. This shows that requiring the articulated lower pelvis
and whole-body COM to occupy one planar point overconstrains the mechanism; it
does not measure whether the pelvis is safely supported.

## Physical interpretation

Balance requires the relevant projections to remain inside the support region,
not to coincide. The whole-body COM is intentionally held near the calibrated
mechanical neutral because that is the user-visible standing objective. The
lower torso may occupy a different supported point as the hip and ankle chains
make the upper torso plumb.

The pressure-center signal is a force-weighted average of four contact-body
origins. It does not resolve individual contact-patch locations. It remains a
useful load-distribution guard and reward signal, but exact agreement is
redundant with the separate `5 mm` COM and `25 mm` pressure-to-target gates.
In a 16-lane replay of the same loaded state, all physical posture metrics were
nearly identical while COM-to-proxy disagreement ranged from `5.5–13.9 mm`.
That lane-dependent contact-solver variation must not decide promotion.

## Retraining consequence

The calibrated loaded state must be independently replayed under the corrected
gate before it is marked promotable. Only then may a fresh zero-output residual
policy start from it. The first optimizer run is bounded; adjacent deterministic
checkpoints decide continuation. Weight shifting, crouching, pushes, terrain,
and walking remain disabled until the standing policy—not merely the mechanical
reference—passes Gate S.

## Runtime-matched retraining result

The first economical reference, Stage 71bd13c, passed its mechanical replay,
but the first fresh Stage 71bd14 PPO checkpoint exceeded the lateral
support-target limit:

- lateral target error: `0.005021833 m`;
- limit: `0.005 m`;
- decision: reject the checkpoint and never resume it.

The failure exposed a coordinate mismatch in the equilibrium search tool. Its
capture-point controller used world X while the runtime action controller used
the robot yaw frame. The search was corrected to compute COM, support center,
and velocity in the same yaw frame as `gait_actions.py`. The correction does
not change the plant or action dimension.

The runtime-matched four-motor search produced the loaded reset
`evaluation/stage71bd18a_best_basin_gate64_candidate_reset.json`. Its
independent 64-environment, 10-second replay passed `64/64` with:

- maximum pitch `0.000339317 rad`;
- maximum roll `0.001611960 rad`;
- forward COM target error `0.002210702 m`;
- lateral COM target error `0.004895166 m`;
- minimum COM polygon margin `0.111210622 m`;
- pressure target error `0.011651617 m`;
- settled mechanical power `4.719279 W`;
- settled normalized effort `1.725184`;
- settled drift `0.000215347 m`.

Stage 71bd19 then performed exactly one fresh zero-head PPO update across
three A100 ranks and 73,728 transitions. `model_0.pt` passed the adjacent
64-by-10-second deterministic gate. This authorized a separately fresh,
25-iteration Stage 71bd20 run; it did not authorize an ordinary resume.

Stage 71bd20 used 128 environments per A100 rank, 614,400 transitions, actor
update scale `0.001`, reference-residual scale `0.05`, and no gait, pushes,
terrain, or domain randomization. Value loss fell from `21.8693` to `9.9637`.
All terminal safety counters remained zero and completed episodes ended only
by nominal timeout.

## Selected standing checkpoint

The identical deterministic protocol was run against the final adjacent
checkpoints:

| Checkpoint | Gate | Pitch rad | Roll rad | Lateral COM m | Power W |
|---|---:|---:|---:|---:|---:|
| `model_22` | pass | 0.000484087 | 0.001655177 | 0.004930131 | 4.690010 |
| `model_23` | pass | 0.000453523 | 0.001646639 | 0.004921593 | 4.688895 |
| `model_24` | pass | 0.000482613 | 0.001651681 | 0.004928589 | 4.689891 |

`model_23.pt` is selected. The 22-to-23 step improves the primary pitch,
roll, lateral COM, polygon-margin, and power objectives. The next update still
passes but regresses those primary metrics, so newest-is-best is rejected.
The machine-readable decision and hashes are in
`evaluation/stage71bd20_selected_standing_checkpoint.json`.

This is a controller-assisted standing checkpoint: the verified split
sagittal capture/absolute-visual-torso reference remains part of its checkpoint
interface. It is not teacher-free recovery evidence and does not prove
weight transfer, crouching, gait, pushes, terrain, obstacles, or later-stage
convergence. Any transition to reciprocal weight transfer must use the
same-lineage verified warm-start path, reset optimizer and exploration state,
preserve residual scale `0.05` and the reference controller, and remain
separately gated.
