# Stage 71ax — Radial Capture-Step Recovery

- Date: 2026-07-29
- Plant: `dropbear-control-v1`
- Status: Stage 71ax0 anchored polish active; radial impulses remain blocked
  on teacher-free geometry Gate S
- Launcher:
  `scripts/train_stage71ax_radial_capture_recovery.sh`
- Intended parent:
  `2026-07-29_15-32-30_stage71aw_nonlinear_standing_h64_teacher050to000`

## Trigger

The standing student now survives most or all 20-second teacher-free trials,
but survival alone does not test the foot-repositioning response required for
walking and disturbance rejection. The next legal transition is a
zero-command recovery stage, not commanded gait: planar impulses disturb the
whole-body COM and the policy may move either foot and both shoulder-yaw arm
channels to restore a normal stance.

Stage 71aw model 61 achieved 16/16 teacher-free 20-second timeouts, but did not
pass the geometry gate:

- maximum COM-polygon forward error: `0.111 m`;
- minimum signed COM margin: `0.0131 m`;
- maximum visual-torso pitch: `0.0708 rad`;
- maximum pressure-center error: `0.0982 m`;
- maximum settled root drift: `0.186 m`.

Therefore model 61 is not a legal Stage 71ax parent. Later Stage 71aw
checkpoints continue training and must be evaluated before this launcher is
started.

Model 70 subsequently achieved 16/16 timeouts and zero falls, but its raw
audit measured `0.194 m` of post-settle planar drift. A short teacher-free
adapter-only bridge is therefore implemented at
`scripts/train_stage71ax0_anchored_standing_polish.sh`:

- no pushes and no base-actor unfreeze;
- full-horizon COM displacement is measured from the actual episode reset;
- the nonlinear standing adapter is optimized with task-reward PPO at
  `1e-6`;
- the stable-basin power and static-effort objectives are active;
- Stage 71ax remains fail-closed until a resulting checkpoint passes Gate S.

The settled-window audit of model 74 also achieved 16/16 timeouts and zero
falls, but failed Gate S with:

- `0.196 m` maximum settled root drift;
- `0.111 m` settled COM-polygon forward error;
- `0.101 m` settled lower-torso polygon forward error;
- `0.0708 rad` settled maximum visual-torso pitch;
- `0.0993 m` settled maximum pressure-center error.

The first Stage 71ax0 bounded run was launched from the final Stage 71aw
checkpoint `model_81.pt`:

- run:
  `2026-07-29_16-44-42_stage71ax0_anchored_teacherfree_standing_polish`;
- one A100 with `1024` parallel environments and a 64-step rollout;
- observed throughput after startup: `866 steps/s`;
- base actor bit-frozen, 64-wide standing adapter trainable at `1e-6` with
  actor update retention `0.005`;
- first update reported active anchored-COM, power, and static-effort terms
  with no bad-orientation or foot-overlap terminations;
- exact Train Live publishes environment `1023` and reports mechanical power,
  normalized static effort, and the active economy scale.

This first gain was intentionally stopped after `model_88.pt`: after eight
updates the largest adapter-parameter change was still only on the order of
single-digit micro-units, far below the parameter movement in the successful
distillation stages. The effective Stage 71ax0 continuation therefore restarts
from the preserved `model_81.pt` parent with:

- adapter learning rate `1e-5`;
- actor update retention `0.1`;
- the deterministic base actor still bit-frozen;
- the same `0.25 rad` maximum two-channel correction;
- checkpoint-per-update monitoring and identical promotion gates.

The effective-gain run is
`2026-07-29_16-57-08_stage71ax0b_anchored_teacherfree_standing_polish_gain`.
Its first realized update moved the adapter by at most `7.92e-5`, while the
frozen base actor remained bit-identical. Iterations 81--83 reported zero
bad-orientation and zero foot-overlap terminations. The exact-state viewer now
follows this run and adopts each new checkpoint while reading the selected
training environment directly from
`/tmp/dropbear_stage71ax0_polish_live.json`.

The deterministic 16-environment, 20-second audit of the unchanged
`model_81.pt` parent establishes the energy and posture baseline:

- timeout rate `1.0`, fall rate `0.0`;
- settled mean mechanical power `5.078 W`;
- settled mean normalized static effort `1.833` at a `25 N·m` normalization
  scale;
- settled maximum COM-polygon forward error `0.111 m`;
- settled maximum lower-torso forward error `0.101 m`;
- settled maximum root planar drift `0.197 m`;
- Gate S failed.

This baseline must be beaten geometrically without materially worsening
settled power or static effort. Gate S now enforces a maximum of `5.60 W`
settled mechanical power and `2.02` settled normalized static effort, a 10%
preservation envelope around the parent. Among candidates passing every
survival, posture, contact, and economy condition, choose the lower-energy
Pareto candidate; no isolated checkpoint can be promoted without
adjacent-checkpoint confirmation.

That model-83 audit completed with 16/16 timeouts and zero falls. Its
`5.129 W` settled power and `1.901` normalized static effort remained inside
the economy envelope, but the policy was geometrically indistinguishable from
its parent: `0.195 m` drift, `0.111 m` forward COM error, `0.101 m` lower
torso error, and `0.0708 rad` peak pitch. By model 93 the largest adapter
change was only `4.21e-4`. The branch was stopped after model 94 rather than
spending the remaining hour on an underpowered update scale.

The next bounded branch,
`2026-07-29_17-16-55_stage71ax0c_anchored_teacherfree_standing_polish_gain25`,
again starts from the clean model-81 parent with:

- adapter learning rate `1e-4`;
- actor update retention `0.25`, a 25x effective increase over Stage 71ax0b;
- base actor and observation normalizer still bit-frozen;
- identical reward, environment, exact-state, and promotion contracts;
- first-update parameter-delta and termination checks before continued
  training.

The first two Stage 71ax0c updates exposed a scheduler bug before significant
policy movement: stock RSL-RL adaptive KL rewrote every optimizer group to its
single scalar base learning rate on every minibatch, silently erasing the
adapter's requested `1e-4` rate. The first realized change was only
`4.62e-5`, approximately the retention-only increase. Stage 71ax0c was
stopped after model 82.

Task-reward adapter RL now switches the PPO schedule to fixed immediately
after registering the isolated adapter group. This preserves the critic/base
rate at `5e-6` and the adapter rate at `1e-4`; the actor is still
post-update-bounded by `0.25` retention. The corrected run is
`2026-07-29_17-22-04_stage71ax0d_anchored_teacherfree_standing_polish_true_gain25`.
Its first update moved the adapter by `4.24e-4`, approximately 20x the
Stage 71ax0b first update, while the base actor remained bit-identical and all
bad-orientation/foot-overlap termination counts remained zero.

The first deterministic Stage 71ax0d audit at model 85 retained 16/16
timeouts and zero falls, but did not improve settled geometry and increased
settled power to `5.828 W`. Normalized static effort remained inside its
limit at `1.930`, but the power condition failed the new economy gate. Model
85 is therefore evidence that early aggregate reward improvement is not a
promotion signal. Model 92 is the next predeclared audit point.

Model 92 also retained 16/16 timeouts and recovered the economy gate at
`5.390 W` and `1.978` normalized static effort. Settled drift improved only
from the parent's `0.197 m` to `0.193 m`; forward COM, lower-torso, and peak
pitch errors remained at `0.111 m`, `0.101 m`, and `0.0708 rad`. It is safe
but still fails geometry Gate S. Model 97, after the first complete
20-second training cycle and roughly twice model 92's adapter displacement,
is the next audit.

Model 97 completed 16/16 20-second episodes with zero falls and passed the
economy envelope at `5.539 W` and `1.916` normalized effort. It still exposed
the same `0.111 m` initial COM error, `0.101 m` lower-torso error, and roughly
`0.194 m` root translation. It is rejected.

Model 103 was the best aggregate-reward checkpoint before the branch began to
regress. Its full 16-lane audit also completed every 20-second episode and
passed economy at `5.434 W` and `1.943` normalized effort. The settled means
revealed why an average-only reading is unsafe:

- mean absolute settled COM-centroid error was only `0.0024 m` forward;
- mean absolute settled lower-torso error was `0.04036 m` forward;
- mean absolute settled visual pitch was `0.0247 rad`;
- nevertheless the reset began `0.111 m` COM-forward and `0.101 m`
  lower-torso-forward, and the root translated `0.196 m`.

The policy was passing through a centered posture while escaping a bad reset;
it was not holding the requested equilibrium in place. Iterations 104--111
then worsened aggregate reward and posture/support terms while safety remained
flat. The Stage 71ax0d trainer was stopped after model 111 and the entire
Stage 71ax0 PPO-polish family is rejected for promotion.

Gate S now fails closed on all-frame COM, lower-torso, pressure-center, visual
posture, and total root displacement in addition to settled-window metrics.
This prevents a forward-heavy reset or a lean-and-translate maneuver from
being hidden by a favorable time average.

Stage 71ay returns to the verified split physical controller
(`capture gain +3 rad/m`, `torso gain -4 rad/rad`, `0.25 rad` channel limits)
and persists its terminal centered-and-vertical state after a full
teacher-controlled verification. The next policy audit starts from that
settled state at zero velocity. It must maintain the dual constraint from
frame zero; no locomotion or perturbation stage is legal until that audit
passes.

The repeated 16-lane fixed-controller verification produced 13/16 Gate-S
passes. The promoted terminal lane held for 20 seconds with:

- `0.00289 m` maximum forward and `0.00423 m` lateral COM-centroid error;
- `0.03940 m` maximum lower-torso forward error;
- `0.02363 rad` mean and `0.06883 rad` maximum visual pitch;
- `0.1123 m` minimum signed COM margin;
- `0.02170 m` maximum pressure-center error;
- `0.01175 m` settled drift.

Artifact:
`evaluation/stage71ay_centered_vertical_feedback16_20s.json`.
Its terminal articulation state is persisted with every velocity zeroed at
`evaluation/stage71ay_centered_vertical_settled_reset.json`. The new state is
`0.19367 m` from the rejected replay seed; that displacement is now paid once
when creating the reset rather than learned as an acceptable standing action.

Model 103 replayed from the corrected reset for five teacher-free seconds with
zero falls. It immediately improved the all-frame geometry to:

- COM-centroid forward maximum `0.01453 m`;
- visual-pitch maximum `0.02377 rad`;
- total root displacement `0.03137 m`;
- lower-torso forward maximum `0.05836 m`.

It remains rejected because lower torso exceeds the `0.040 m` limit and
settled normalized effort `2.095` exceeds the `2.02` envelope. Stage 71ay
therefore starts a bounded adapter-only continuation from model 103 with the
corrected reset, the manifest-default `stand_still` penalty removed, stronger
lower-torso/anchored-COM shaping, and doubled recovery-gated economy weights.
The exact viewer follows
`2026-07-29_18-21-07_stage71ay_centered_vertical_hold`.

A two-A100 `512`-environment-per-rank launch was rejected operationally after
it failed to advance beyond the initial NCCL parameter broadcast. Its orphan
workers were terminated before the single-device run started; no checkpoint
from the stalled launch is eligible for evaluation.

Stage 71ay models 104 and 109 showed that task-reward continuation was the
wrong controller boundary. Model 109 still had `0.05791 m` all-frame and
`0.04939 m` settled lower-torso forward error, with `2.0963` settled
normalized effort. Its COM and torso metrics changed by less than a
millimeter from model 104. The branch was stopped after model 111.

The root cause was structural, not a missing scalar reward: the corrected
standing reference already encodes the verified equilibrium, but the
inherited 14-joint actor continued to add the residual learned around the old
front-heavy reference. Stage 71ay froze that old actor and asked the
two-output balance adapter to cancel it. The lower-torso channel therefore
fought a persistent feed-forward posture error on every step.

Stage 71az fixes the boundary explicitly:

- zero the inherited actor output head *after* loading model 103;
- keep the corrected reference and settled articulation snapshot;
- use the verified split physical controller for rollout safety;
- distill its independent capture/COM and torso corrections into the
  two-output 64-wide adapter;
- freeze the base actor and observation normalizer;
- keep gait, pushes, and terrain disabled;
- evaluate checkpoints teacher-free from frame zero.

The run is
`2026-07-29_18-37-26_stage71az_zero_residual_centered_vertical_distill`.
Its first 65,536-state rollout had zero bad-orientation and foot-overlap
terminations. Relative to the last rejected Stage 71ay rollout, the
lower-torso reward cost fell from `9.1072` to `0.4410`, the COM-centroid cost
from `0.0875` to `0.0046`, and the visual-torso cost from `0.5561` to
`0.0936`. Adapter target MSE was `0.0016` on the first update and `0.0003`
on the second. These are training-distribution diagnostics only; promotion
still requires the independent teacher-free deterministic gate.

Teacher-free adjacent audits established a narrow useful window:

- model 103: `0.02584 m` peak / `0.02130 m` settled-mean COM error,
  `0.03761 m` lower-torso peak, and `0.02483 rad` visual-pitch peak;
- model 104: `0.02184 m` peak / `0.01430 m` settled-mean COM error,
  `0.03758 m` lower-torso peak, and `0.02524 rad` visual-pitch peak;
- model 108 regressed to `0.04818 m` COM, `0.09194 m` lower torso, and
  `0.04933 rad` visual pitch despite continued low teacher-state MSE.

Model 104 is therefore the audited DAgger handoff, not a promotion. The
regression is the expected teacher-state covariate-shift failure: a small
correction error changes the student closed-loop state distribution, but pure
distillation continues training only on states kept near equilibrium by the
full teacher.

Stage 71ba starts from model 104 with the student correction applied first and
`0.75` of only the remaining physical-controller error added during rollout.
It restores the model-104 replay reservoir, keeps the base actor zero and
frozen, and labels every resulting student-influenced state with the full
teacher target. Run:
`2026-07-29_18-50-29_stage71ba_centered_vertical_dagger075`.

The first Stage 71ba update was the first teacher-free checkpoint to satisfy
the then-current simultaneous posture/support probe limits:

- `0.00386 m` peak whole-body COM-centroid error;
- `0.03758 m` peak lower-torso-centroid error;
- `0.02428 rad` (`1.39 deg`) peak visual pitch;
- `0.00326 m` total root planar displacement;
- `0.01801 m` maximum pressure-center error;
- zero falls, foot overlap, or foot-clearance violations.

Settled mechanical power also passes at `5.588 W`, but settled normalized
effort is `2.210` against the `2.02` limit. Stage 71ba model 104 is therefore
the geometry-valid checkpoint and an effort-polish parent, not yet the
promoted standing policy. The branch was paused after model 106 so adjacent
checkpoints could be audited before any further update.

The adjacent teacher-free audits reproduce the same simultaneous geometry:

- model 105: `0.00291 m` peak whole-body COM-centroid error,
  `0.03880 m` lower-torso error, `0.02436 rad` peak visual pitch,
  `0.00326 m` root displacement, and zero falls;
- model 106: `0.00247 m` peak whole-body COM-centroid error,
  `0.03908 m` lower-torso error, `0.02499 rad` peak visual pitch,
  `0.00322 m` root displacement, and zero falls.

Model 106 had the lowest five-second probe power (`5.455 W`) while retaining
the best short-horizon whole-body centroid error. Its settled normalized
effort remained `2.199`. A later 16-lane, 20-second audit also recorded zero
falls, but the interactive viewer exposed repeatable backward falls under its
manual rollout contract. It is therefore not promoted or labeled valid.

Stage 71bb starts from that model with the zero-output base actor bit-frozen
and permits only a very small task-reward PPO update to the two-channel
balance adapter. Geometry weights are deliberately dominant
(`COM=-30`, `lower torso=-30`, `visual vertical=-24`,
`pressure center=-4`, `height=-18`, anchored position `=-100`) while static
effort and mechanical power use `-0.05` and `-5e-4`. The realized actor update
scale is `0.02` at adapter learning rate `1e-5`. Training must pause after
each candidate until the deterministic geometry audit passes; no economy
improvement may buy centroid error, torso lean, height loss, or a fall.

The first Stage 71bb candidate was rejected. Although its maximum adapter
parameter delta was only `3.36e-6`, the closed-loop deterministic audit left
the narrow standing basin and fell (`fall_rate=1.0`, peak COM-centroid error
`0.506 m`, peak visual pitch `0.774 rad`). The branch was terminated without
resuming PPO. This is direct evidence that parameter-space step size is not a
valid trust-region proxy for this adapter; future economy work requires a
state-space geometry constraint or projection, and Stage 71ba model 106
remains the preserved geometry-valid parent.

Gate S is now explicitly simultaneous:

- whole-body COM projection no farther than `0.005 m` from the true
  area-weighted physical support-polygon centroid;
- upright visual-torso centerline projection no farther than `0.005 m` from
  that same centroid;
- visual-torso pitch and roll each no farther than `0.1 deg`
  (`0.001745 rad`) at any frame, with the same limit on the settled mean;
- pressure-center error no farther than `0.025 m`;
- root planar displacement no farther than `0.025 m`;
- zero falls and at least 90% bilateral contact;
- settled power and normalized effort remain inside their preservation
  limits.

A checkpoint cannot compensate a failed COM condition with an upright torso,
or compensate a leaned torso with centered COM.

The `0.1 deg` visual-torso limit supersedes the earlier 2/3-degree envelope.
Consequently Stage 71ba models 104--106, whose peak pitch is approximately
`1.4 deg`, all fail regardless of their short-horizon COM-centroid result.
The coupled centroid target is exactly zero; the `5 mm` values are numerical
promotion tolerances for both the whole-body COM and upright torso projection,
computed against the area-weighted polygon of the actual foot collider
outlines. Neither quantity may use a nominal rectangle or contact-force
midpoint as a substitute.

## Stage 71bc equilibrium-search correction

The first Stage 71bc foot, coronal, leg-shape, and differential-hip
refinements are diagnostic-only and cannot be used for promotion. The search
installed the requested static candidate once, but its per-step feedback
function then rebuilt the action vector from symmetric PG/hip defaults. This
silently replaced the swept hip, knee, roll, and ankle targets during the
verification horizon. The apparent insensitivity of those joints was
therefore an evaluator defect, not a plant conclusion.

The verifier now carries every candidate's left/right hip, knee, pelvic-roll,
ankle-67, ankle-81, and shoulder-yaw targets into every feedback step. The
first valid repeated sweep is
`evaluation/stage71bc_plumb_differentialhip_heldtargets256_5s.json`.
It produced no strict pass, but proved that sustained asymmetric hip geometry
can reduce lower-torso forward error from approximately `38 mm` to
`6--7 mm`. The same candidates displaced whole-body COM by approximately
`30--32 mm`, so they do not satisfy the coupled centroid gate.

The next bounded PG/shoulder-counterweight sweep is
`evaluation/stage71bc_plumb_armcounterweight_pg256_5s.json`.
It also produced no strict pass. Extreme physical counterweight configurations
reduced peak COM error to `23.6 mm`, and some lanes reduced lower-torso error
below `1 mm`, but no lane simultaneously held `0.1 deg` pitch/roll and
`5 mm` COM/torso tolerances. These artifacts are refinement evidence only;
their emitted reset files are marked candidate-only.

## Passive exact-state viewer contract

The live viewer is now listen-only:

- it does not resolve, load, execute, export, or follow any checkpoint;
- it cannot switch to manual policy control;
- a source router selects the newest live state exporter from training,
  deterministic evaluation, or bounded search;
- loss of a producer freezes the last exact articulation/scene state and marks
  it `PAUSED`;
- a new producer takes ownership automatically without restarting the viewer;
- camera orbit remains local and interactive because it changes only the
  mirror camera, never the source articulation;
- the window must never substitute model 104, another checkpoint, or a
  locally evolved robot state.

The passive launch path is
`scripts/view_stage71ax0_training_live.sh`; the router is
`scripts/dropbear_live_source_router.py`. Producers must use
`LiveTrainingStateExporter` so the viewer receives the exact articulation,
terrain, command, contact metadata, and source identity.

## Locked next phase: shallow crouch and return

Do not begin this phase until stationary standing passes the strict coupled
Gate S. Preserve the promoted standing checkpoint as an immutable anchor and
introduce one commanded trajectory dimension at a time:

1. smoothly lower the commanded standing height by `0.02 m`;
2. hold with both feet planted and symmetric knee flexion;
3. smoothly return to standing and reacquire the `0.1 deg` / `5 mm` gate;
4. after that passes, repeat with a `0.04 m` height reduction.

The crouched segment may command a small forward visual-torso pitch to place
the mass naturally over the feet, but that pitch is a phase-specific setpoint,
not a relaxed standing tolerance. Use a jerk-limited or quintic down/hold/up
trajectory, preserve positive support-polygon margin, bound COM-height rate,
penalize left/right knee and contact-load asymmetry, and prohibit foot sliding
or crossing. The rise phase must blend the pitch target back to zero and end
inside the original stationary standing gate. A rollout that crouches
successfully but cannot recover exact standing is a failure.

## Perturbation contract

The stock independent X/Y square sampler is replaced by a torque-free,
planar, COM-equivalent velocity impulse:

- magnitude and angle are sampled independently;
- eight strength strata include one zero-push stance-preservation lane;
- sixteen direction sectors provide balanced
  forward/backward/left/right/diagonal data;
- a random population phase rotates the full direction set at every event;
- strength and direction are expressed relative to robot yaw;
- rank-zero exact audit uses the maximum-strength lane;
- live state records the last impulse vector, magnitude, and elapsed recovery
  time.

The initial tier is `Δv = 0.00..0.08 m/s` every `6 s`. Advancement is
performance-gated:

1. `0.00..0.08 m/s`;
2. `0.00..0.15 m/s`;
3. `0.00..0.25 m/s`;
4. `0.00..0.40 m/s`.

Do not jump directly to a later tier. A high initial impulse distribution
would replace the newly learned standing basin with fall/reset data.

## Recovery objective

The objective separates current posture from future capture feasibility:

- instantaneous whole-body COM stays near the physical support-polygon
  centroid;
- signed COM edge margin remains positive;
- velocity-extrapolated COM at `0.35 s` defines a capture point;
- the feet move the physical support polygon under that capture point;
- lower torso remains centered over the feet;
- reset-relative COM-height loss beyond `0.03 m` is penalized;
- torso verticality and the measured standing body height remain active;
- foot sliding, crossing, collider overlap, and undesired contact penalties
  remain active.

The capture-point term is essential. Instantaneous COM centering alone admits
an ankle-only lean whose future COM is already outside any viable no-step
support region.

## Actor and arm scope

The nonlinear 64-wide sagittal standing adapter remains in the actor. The
deterministic base MLP is explicitly unfrozen with a `0.01` realized update
scale because multi-joint foot placement cannot be learned through the
two-output sagittal adapter alone. Observation normalization and exploration
parameters remain frozen.

Both shoulder-yaw channels in the validated 14-action locomotion contract are
active:

- neutral arm-deviation weight is zero during recovery;
- arm motion earns positive credit only when torso roll/pitch angular speed
  is decreasing inside the two-second post-impulse window;
- a `0.40 rad` soft extension envelope prevents a permanent arms-behind
  counterweight posture;
- no walking-phase arm oscillator is active at zero command.

Elbows and the other arm joints remain plant-held in this stage. Expanding the
validated action contract from 14 to 22 joints requires its own checkpoint
adapter, symmetry mapping, and gate.

## Preservation strategy

- Zero command and flat nominal physics.
- No terrain, commanded gait, swing-phase reward, or vision coupling.
- Zero-push anchor lanes in every update.
- Three-A100 DDP default with 384 environments per rank.
- Base actor learning rate `5e-6`.
- Adapter learning rate `2e-6`.
- Initial exploration standard deviation `0.05`.
- Exact Train Live publishes rank-zero environment 383, the strongest
  perturbation lane.

## Effort and energy objective

Efficiency is subordinate to recovery authority, but active in normal stance:

- steady-state mechanical power uses
  `Σ |joint torque| × |joint velocity|`;
- normalized squared actuator effort remains active even at zero velocity, so
  a high-static-force standing solution is not treated as free;
- while capture margin, COM-height drop, or torso angular rate indicates an
  active post-impulse recovery, both regularizers fall to `5%` strength;
- full efficiency pressure returns automatically when the recovery state is
  inside its stable envelope, or after the three-second safety window;
- the HUD reports instantaneous mechanical power, normalized effort, and the
  currently applied economy scale.
- deterministic evaluation records all-frame and post-settle mean mechanical
  power, normalized static effort, and their worst observed values; promotion
  artifacts therefore retain an efficiency audit instead of relying on reward
  totals alone.
- Gate S treats the parent checkpoint's measured energy as a hard
  preservation constraint, while geometry and recovery remain hard safety
  constraints. Energy is then the tie-breaker among checkpoints that satisfy
  both, rather than being allowed to trade directly against a fall.

This implements “least force required to remain upright” without teaching the
policy to withhold a necessary corrective step or arm/leg torque.

## Provisional promotion gates

Every impulse tier must pass all of the following before increasing severity:

- no-push Gate S does not regress;
- at least `99%` 20-second timeout rate over a balanced direction set;
- zero foot-overlap and foot-order violations;
- 95th-percentile reset-relative COM-height drop `<= 0.05 m`;
- capture-point signed margin returns to `>= 0.01 m` within `1.5 s` for the
  95th percentile;
- torso pitch/roll return inside the standing envelope within `1.5 s`;
- when the predicted capture point exits the current polygon, at least one
  foot establishes a new non-sliding support placement in the impulse
  direction;
- left/right mirrored impulse groups have statistically equivalent survival,
  height loss, recovery time, and step distance;
- shoulder extension stays inside the soft envelope and arm damping credit is
  not obtained by continuous flapping.

Thresholds are provisional engineering gates. Record the full directional
breakdown and adjacent checkpoint results before promotion.

## Validation completed

- Shell syntax validation passed.
- Python compilation passed for the event, rewards, configuration, trainer,
  live bridge, and viewer.
- Configuration smoke resolved radial push parameters
  `(0.0, 0.08)`, eight strength strata, and sixteen direction bins.
- Existing standing residual, inter-foot, termination, and neck/vision tests:
  `14 passed`.
- Recovery-economy unit tests verify that the `5%` discount requires both a
  recent push and an unrecovered state, and that no-push standing always uses
  full-strength economy pressure.

## Stage 71bc adjacent teacher-free audit

The three-rank Stage 71bc continuation completed at model 223. Training
population telemetry showed 100% timeout completion with zero tilt, overlap,
or non-finite terminations, but this did not authorize curriculum promotion.
Models 222 and 223 were evaluated independently with 64 environments for
10 seconds under the same nominal physics, Stage 71ay loaded reset, 93-channel
observation interface, deterministic mean action, and no physical teacher.

Both checkpoints survived every episode and preserved bilateral contact, but
both failed strict Gate S:

| Metric | model 222 | model 223 | Gate |
|---|---:|---:|---:|
| Peak visual-torso pitch | 0.02474 rad | 0.02465 rad | 0.001745 rad |
| Peak visual-torso roll | 0.01182 rad | 0.01182 rad | 0.001745 rad |
| Peak COM forward error | 0.00628 m | 0.00656 m | 0.005 m |
| Peak lower-torso forward error | 0.03936 m | 0.03936 m | 0.005 m |
| Settled power | 5.677 W | 5.678 W | 5.60 W |
| Settled normalized effort | 2.210 | 2.210 | 2.02 |

Artifacts:

- `evaluation/stage71bc_model222_teacherfree_gate64_10s.json`
- `evaluation/stage71bc_model223_teacherfree_gate64_10s.json`

The adjacent results are effectively flat, so extending the same 75%-teacher
branch cannot be treated as convergence. Stage 71bd removes the physical
scaffold and performs a bounded teacher-free plumb handoff from model 223.
Stage 71be is the prepared zero-sagittal reciprocal-load curriculum, but its
launcher fails closed unless two adjacent teacher-free Gate S artifacts pass.

## Stage 71bd teacher-free handoff audit and correction

Stage 71bd removed the physical teacher and survived without tilt, overlap, or
fall terminations. That survival was not a posture improvement. Adjacent
deterministic audits of models 233 and 234 remained effectively identical to
the model-223 parent:

| Metric | model 233 | model 234 | Gate |
|---|---:|---:|---:|
| Settled mean visual-torso pitch | 0.022832 rad | 0.022838 rad | 0.001745 rad |
| Settled mean visual-torso roll | 0.011023 rad | 0.011022 rad | 0.001745 rad |
| Peak visual-torso pitch | 0.024627 rad | 0.024612 rad | 0.001745 rad |
| Peak COM forward error | 0.006603 m | 0.006027 m | 0.005 m |
| Settled mean lower-torso forward error | 0.036379 m | 0.036387 m | 0.005 m |

Artifacts:

- `evaluation/stage71bd_model233_teacherfree_gate64_10s.json`
- `evaluation/stage71bd_model234_teacherfree_gate64_10s.json`

The checkpoint diff exposed the optimization error. Across eleven Stage 71bd
updates, the standing adapter moved only `3.729e-5` in L2 norm, with a maximum
single-parameter change of `1.587e-6`. The global `0.005` realized actor-step
limiter was being applied to the standing adapter as well as the inherited
MLP. It therefore reduced the adapter's nominal `2e-6` update to an
effectively inert step.

Stage 71bd2 restarts from the verified model-223 parent with:

- the inherited MLP, observation normalizer, and exploration state frozen;
- the already-distilled two-output standing adapter as the only trainable
  actor component;
- full realized adapter updates at the intended `2e-6` optimizer rate;
- a symmetric hip-pitch output that brings the visual upper torso toward
  plumb;
- a separate PG/ankle capture output that keeps pressure and COM over the
  support polygon;
- all gait, reciprocal load transfer, swing release, pushes, terrain, and
  randomization disabled.

After the first Stage 71bd2 update, the adapter moved `0.001088` in L2 norm
with a maximum parameter change of `3.541e-5`, while the inherited MLP remained
bit-identical. This verifies that the intended hip/ankle correction path is
now learning without altering the body policy. It does not prove standing
promotion; adjacent deterministic Gate S results remain mandatory.

Adjacent deterministic models 228 and 229 survived all 64 ten-second
teacher-free episodes, but improved too slowly:

| Metric | model 228 | model 229 |
|---|---:|---:|
| Settled mean visual-torso pitch | 0.022659 rad | 0.022674 rad |
| Settled mean visual-torso roll | 0.011110 rad | 0.011109 rad |
| Settled mean COM forward error | 0.003674 m | 0.003665 m |
| Settled mean lower-torso forward error | 0.035777 m | 0.035785 m |

Neither checkpoint passed Gate S. Controlled diagnostic bias sweeps around
model 229 established the local mechanism:

- adding `+0.10` to the symmetric hip-output logit worsened settled pitch to
  `0.03412 rad`;
- adding `-0.10` moved in the corrective direction but was unstable and made
  every rollout fall;
- `-0.01` and `-0.02` were stable and reduced settled pitch to `0.02144` and
  `0.02021 rad`, respectively;
- at hip `-0.02`, capture `+0.02` centered COM to `0.00080 m` settled and
  `0.00325 m` peak, but increased lower-torso offset to `0.04064 m`;
- capture `-0.02` reduced settled pitch and lower-torso error to `0.01900 rad`
  and `0.02259 m`, but moved COM `0.01548 m` from center.

This proves the requested decomposition—symmetric hip pitch corrects the
torso and the capture/ankle channel re-centers COM—but also proves that two
static sagittal channels cannot simultaneously satisfy torso, COM, and loaded
lower-torso geometry. Stage 71bd3 therefore introduces a controlled body-MLP
unfreeze while keeping the normalizer and exploration frozen. The standing
adapter receives an effective `2e-6` realized update and the body MLP an
effective `2e-7`, preserving a 10:1 maximum-step hierarchy. After the first
update, measured maximum parameter changes were `3.721e-5` for the adapter and
`3.525e-6` for the MLP. Gait and reciprocal load transfer remain locked.
## 2026-07-30 — Stage 71bd4 neutral-support retraining directive

The signed 64-environment, 10-second audit of Stage 71bd2 model 229 proved
that the old raw-centroid objective admitted a compensated static equilibrium:

- signed COM polygon error: `-0.003665 m` (COM forward of centroid);
- signed pressure-center error: `+0.006652 m` (load rear of centroid);
- signed lower-torso polygon error: `+0.035785 m` (torso rear of centroid);
- signed visual torso pitch: `-0.022674 rad`.

The measured control-v1 sole spans `-0.12322..+0.13796 m` around the distal
foot body, placing its area centroid `+0.00737 m` forward of the mechanical
foot origin. The measured pressure center was already within `0.72 mm` of that
mechanical neutral point. Rewarding zero pressure/polygon error was therefore
pulling contact toward the toes rather than defining neutral standing.

Stage 71bd4 changes only the task objective, not the plant, action vector,
observation width, residual scale, or loaded reset:

1. COM, capture point, lower torso, and pressure center use the moving
   support-relative target `polygon center - projection = +0.00737 m`.
2. A dense COM-to-pressure-center alignment cost prevents front-heavy mass
   from being balanced by rearward pressure.
3. Upper-torso plumb and loaded-height feedback remain active.
4. The inherited actor stays frozen during adapter warm-up. Only after
   adjacent deterministic checkpoints improve may a controlled body-policy
   unfreeze be considered.
5. Gait, reciprocal transfer, swing/release, crouch, pushes, terrain, and
   domain randomization remain disabled.

The first promotion audit remains deterministic, teacher-free, nominal
physics, 64 environments by 10 seconds. It evaluates both raw centroid
diagnostics and error from the mechanical neutral support target. A new loaded
reset may be extracted only from a dynamically settled candidate; the existing
invalid reset cannot pass merely because a rollout later recovers.

### Stage 71bd4 audit correction and 71bd4b restriction

Initial audits of Stage 71bd4 models 230/231 and the 71bd4b scope checkpoint
reported 100% falls, but the same audit also made untouched Stage 71bd2 model
229 fall. Artifact inspection found that the new wrapper had inherited the
obsolete Stage71k reset rather than the Stage71ay loaded equilibrium used by
training and every valid Stage71bd evaluation. Those fall results are invalid
configuration evidence and must not be used to accept or reject a checkpoint.
The corrected evaluator explicitly pins:

- `evaluation/stage71ay_centered_vertical_settled_reset.json`;
- loaded body-height target `1.4616254568 m`;
- zero reset velocity and policy-joints-only reset.

Stage 71bd4b remains a useful safety restriction while the corrected audits
run. It trains only `standing_residual_adapter.linear.bias`; the actor MLP,
observation normalizer, exploration distribution, adapter weights, nonlinear
hidden branch, and nonlinear output head remain bit-frozen. This produces a
state-independent two-channel logit shift whose maximum per-update output
change is bounded by the configured bias learning rate. Adjacent deterministic
checkpoints must improve before any state-dependent parameter is unfrozen.

Correct-reset 8-environment, 5-second screens then established:

- baseline model 229: stable, settled pitch `0.022601 rad`, signed COM
  centroid error `-0.003854 m`, signed lower-torso error `+0.035583 m`;
- full-adapter model 230: stable but mixed, with worse pitch/COM and slightly
  better lower-torso/alignment/economy;
- full-adapter model 231: stable but mixed, with worse pitch/COM/alignment and
  slightly better lower-torso/economy;
- bias-only scope: stable and slightly better pitch/lower-torso, but worse
  COM-neutral error, COM/pressure alignment, and power.

None authorizes unfreezing. The learned bias delta was capture-negative and
torso-negative. Controlled bias sweeps had already established that moving COM
rearward while bringing the torso forward requires capture-positive and
torso-negative. Stage 71bd4c therefore retains the exact bias-only freeze
contract but raises COM-neutral, capture-point, and COM/pressure-alignment
weights to `-90`, `-30`, and `-90`. Its first bounded update is a sign proof;
training may extend only if the capture bias becomes positive and the torso
bias remains negative under the correct loaded reset.
