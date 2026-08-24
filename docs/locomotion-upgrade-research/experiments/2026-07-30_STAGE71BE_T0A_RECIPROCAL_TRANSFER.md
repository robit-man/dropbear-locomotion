# Stage 71be T0a Reciprocal Transfer

- Date: 2026-07-30
- Coordinate contract: `dropbear-control-v1`
- Status: amplitude-0.05 acquisition active; not promoted
- Immutable parent:
  `2026-07-30_09-52-43_stage71bd25_physical_adapter_stratified_dagger_0to075_long_3gpu/model_57.pt`
- Parent SHA-256:
  `bcf1cbe816b1ee725c407d35f46a54520d00a23fe1642693cf0e00ddbc63a4ea`
- Loaded reset:
  `evaluation/stage71bd18a_best_basin_gate64_candidate_reset.json`
- Selection manifest:
  `evaluation/stage71bd25_selected_teacherfree_standing_checkpoint.json`

## Parent evidence

`model_56.pt` and `model_57.pt` passed adjacent 128-environment,
20-second, controller-zero nominal standing evaluations. Stage 71be preserves:

- the 93-channel inherited actor prefix and 107-channel critic prefix;
- the 14-value body action contract;
- reference-residual scale `0.05`;
- the frozen two-output physical standing adapter;
- analytical standing-teacher strengths exactly zero; and
- the complete loaded control-v1 reset.

## Rejected diagnostic branch

Run
`2026-07-30_10-54-43_stage71be_reciprocal_weight_transfer_suffix_adapter`
was intentionally stopped and is not a legal promotion parent. It established
that a two-channel support-error suffix preserved standing after an earlier
observation-order defect was corrected, but it omitted:

- the explicit actor-visible behavior mode;
- standing-anchor reward routing;
- the 40/30/30 preservation mixture;
- actor-visible lateral COM/pressure targets; and
- the required amplitude progression.

Its checkpoints are diagnostic evidence only.

## T0a interface

The legal T0a branch appends 13 zero-initialized actor/critic inputs:

```text
2  reciprocal support target/error
3  lateral target, target-minus-COM, target-minus-pressure
8  one-hot behavior mode
```

Actor width is therefore `93 -> 106`; critic width is `107 -> 120`.
Left/right reflection negates the five target/error channels and leaves the
eight behavior-mode channels unchanged. The mirror transform has a tested
involution.

During the adapter warm-up:

- inherited actor weights, action head, exploration distribution, and
  normalizer prefix/count are frozen;
- only the 13 appended first-layer columns and their independent moments may
  update;
- the critic remains trainable; and
- the physical standing adapter remains frozen and outside the PPO optimizer.

## Cohorts and objectives

Every local GPU lane is deterministically stratified:

```text
40% STAND anchors
30% TRANSFER_T0 nominal
30% TRANSFER_T0 boundary
```

Reset counts rotate assignments so short episodes cannot remain in one
cohort. Initial amplitude is `0.05`. Nominal period is `1.5 s`; boundary
period is `1.2 s`. The lateral COM/pressure target amplitude is `0.005 m`.

Standing anchors receive the equal-load terms and a zero transfer target.
Transfer lanes receive the reciprocal load objective and dynamic lateral
COM/pressure targets; the static equal-load terms are masked out. Torso,
height, support-margin, contact, foot-safety, neck, drift, and economy
protections remain shared.

No sagittal swing, knee lift, foot release, push, terrain, command velocity,
or domain randomization is active.

## Verified pre-training checks

The following checks passed before the full launch:

1. Python compilation and shell syntax.
2. Cohort allocation and mirror-involution unit tests.
3. A real 16-environment PPO interface smoke:
   `2026-07-30_11-14-10_stage71be_contract_interface_smoke`.
4. A deterministic zero-column source audit:
   `evaluation/stage71be_contract_source_baseline8_3s.json`.

The source audit retained:

- zero falls and full timeout;
- contact duty `0.9933/0.9933`;
- no flight, touchdown, overlap, or lateral-order violation;
- minimum COM support margin `0.1112 m`;
- torso maxima `0.00047/0.00162 rad`; and
- root displacement `0.00111 m`.

As expected, it failed only the new transfer behavior: support sine
coefficient `0.00140` versus the amplitude-0.05 requirement `0.040`.

## Active acquisition

Run
`2026-07-30_11-16-07_stage71be_t0a_amp005_contract_3gpu` was
intentionally stopped and is not a legal promotion parent. Although it used
the correct observation order and cohort contract, audit of its checkpoints
showed that identically-zero future behavior-mode channels acquired zero
normalizer variance. Activating those modes at a later stage would therefore
have violated the checkpoint interface. Its checkpoints are diagnostic
evidence only.

The appended-observation normalizer now maintains an independent count for
each appended channel. An unseen channel remains exactly `mean=0, std=1`;
continuation fails closed when the saved width/count metadata is absent or
inconsistent. Two real PPO smokes verified both creation and same-width
continuation:

```text
2026-07-30_11-31-00_stage71be_normalizer_contract_smoke
2026-07-30_11-32-59_stage71be_normalizer_resume_smoke
```

In the continuation smoke the seven observed channels advanced from 128 to
256 samples, while all six future channels retained zero count, zero mean,
and unit standard deviation.

Run
`2026-07-30_11-34-01_stage71be_t0a_amp005_normsafe_3gpu` was also
intentionally stopped and is not a legal promotion parent. A direct audit
found that its support observation still summed every `LL_`/`RL_` body in the
articulation-wide contact sensor. Even though non-foot bodies normally carry
zero ground contact while standing, this violated the control-v1 four-foot
contact contract and could corrupt measurements after a fall. No checkpoint
from that branch may be continued.

The real-physics replacement smoke
`2026-07-30_11-45-49_stage71be_fourfoot_contract_smoke` records the exact
resolved selection in `params/env.yaml`:

```text
LL_basis_left_1
LL_skateboard_bearing_left_2
RL_basis_left_1
RL_skateboard_bearing_left_2
```

Both the actor observation and reciprocal-support reward now consume only
that explicit ordered selection.

The legal acquisition run is:

```text
2026-07-30_11-46-45_stage71be_t0a_amp005_fourfoot_normsafe_3gpu
```

It uses three A100 ranks, 384 environments per rank, 64 rollout steps, save
interval one, and a fresh optimizer/exploration state. Training reward,
population timeout, or viewer motion is not promotion evidence.

## Promotion procedure

For two adjacent checkpoints:

1. run deterministic all-transfer evaluation for 20 seconds at period
   `1.5 s`;
2. repeat at boundary period `1.2 s`;
3. run deterministic all-STAND retention evaluation through the same
   106-channel interface;
4. require zero falls, zero flight/touchdown/overlap, bilateral contact
   `>=0.98`, at least ten milestones per side, milestone ratio
   `0.90-1.10`, measured sine coefficient at least `80%` of target, COM
   support margin at least `0.020 m`, height loss at most `0.005 m`, dynamic
   torso error at most `0.5 deg`, and unchanged strict standing; and
5. preserve the checkpoint, params, reset, evaluator outputs, code diff, and
   SHA-256 hashes in a promotion manifest.

Only then may amplitude advance separately through `0.10` and `0.15`.
T0b knee compliance remains blocked until the amplitude-0.15 adjacent gates
pass.

## Adapter warm-up result and controlled unfreeze

The legal adapter-only run was stopped after iteration 82 because adjacent
deterministic probes at models 75 and 76 established both preservation and
small but consistent learning:

| Metric | model 75 | model 76 |
|---|---:|---:|
| Support sine coefficient | 0.002288 | 0.004837 |
| Mean absolute target error | 0.062866 | 0.059191 |
| Static support-bias magnitude | 0.056798 | 0.053112 |
| Fall rate | 0 | 0 |
| Minimum COM polygon margin | 0.111067 m | 0.111076 m |
| Maximum left/right knee flexion | 0.000294/0.000854 rad | 0.000275/0.000836 rad |

These three-second probes are not promotion evidence. They satisfy only the
AGENTS rule 31 prerequisite for a preservation-first controlled unfreeze:
adjacent checkpoints improve measured transfer without suppressing knee
recovery or standing safety.

The immutable authorization record is
`evaluation/stage71be_t0a_adapter_warmup_adjacent_improvement.json`.
The continuation starts from the SHA-verified model 76, resets optimizer and
exploration, keeps inherited actor inputs, early feature layers, exploration
distribution, and normalizer prefix frozen, and trains only:

1. all 13 appended first-layer columns;
2. the final actor hidden layer;
3. the actor output head; and
4. the critic.

This is necessary because the standing residual output head remains
near-zero (`L2 = 3.17e-5`), so suffix-only changes cannot provide useful motor
authority. The continuation is launched exclusively through
`scripts/train_stage71be_t0a_controlled_unfreeze.sh`; it remains at amplitude
0.05 and must pass the full adjacent promotion procedure above.

## Evidence-vector acquisition and frozen-source distillation

Later deterministic sensitivity probes showed that task-reward PPO and the
earlier reference channel did not remove the standing checkpoint's static
right-load bias without first losing strict torso posture. The replacement
acquisition path therefore derives one mirror-odd 14-action direction and
static bias from the measured action Jacobian:

```text
evaluation/stage71be_t0_model66_bounded_minimum_norm_direction030_a0p10.json
SHA-256 b3637a6a5e6625cd9ca7c229857779c0a9fc14e2e90347b28dc15f21f6177956
```

The evidence parser fails closed on coordinate contract, source-checkpoint
SHA, sensitivity-artifact SHAs, joint order, mirror oddness, solver type,
and action bounds. The selected acquisition action at bias scale `0.80` and
oscillation scale `1.25` passed a 64-environment, 20-second nominal-physics
rollout with:

| Metric | Acquisition result |
|---|---:|
| Falls | 0/64 |
| Strict standing | pass |
| Maximum torso pitch/roll | 0.0921° / 0.0970° |
| Mean absolute support-target error | 0.014818 |
| Mean static support bias | -0.002695 |
| Support sine/cosine coefficient | 0.045501 / -0.009102 |
| Left/right milestones per episode | 13.9219 / 13.0000 |
| Bilateral-load fraction | 1.0000 |
| Minimum COM/lower-torso margin | 0.111128 / 0.076134 m |
| Maximum height drop | 0 m |

Artifact:
`evaluation/stage71be_t0_model66_minimum_norm_b080_d125_gate64x20s.json`,
SHA-256
`35bd4acaf0257bb93505f01b73d2209f50568965efbcce3c8bf24da1d9dc7a4d`.
Its gate is deliberately marked failed because the external action reference
is an acquisition teacher, not a promotable policy.

`scripts/train_stage71be_t0a_action_reference_distill.sh` starts only from
the SHA-bound teacher-free standing source. During collection it executes the
frozen source actor plus the acquisition vector in `TRANSFER_T0`, and the
frozen source actor alone in `STAND`. PPO updates only the critic. Supervised
updates are restricted to the already-authorized appended input columns,
final hidden layer, and action head. The reference is not serialized as an
inference controller. Each resulting checkpoint records the reference,
optimizer exposure, final target/preservation MSE, and the requirement for a
separate teacher-free promotion gate.

The three-rank DDP smoke was rejected after the known closed-chain
`GpuArticulationView` device assertion. Independent one-A100 lanes are used
instead; this exercises all three A100s without changing the articulation
index contract.

### Bounded teacher-free sweeps

Every row below is an eight-environment, eight-second teacher-free nominal
screen with zero falls and full timeouts. None is promoted.

| Fit | Torso max | Target error | Static bias | Sine | Cosine | Decision |
|---|---:|---:|---:|---:|---:|---|
| 2 Adam steps, scale 0.20 | 0.0904° | 0.040240 | -0.033769 | 0.010807 | -0.002531 | underfit |
| 20 steps, LR 2e-4, scale 0.50 | 0.0941° | 0.032376 | -0.025523 | 0.019310 | -0.004240 | underfit |
| 20 steps, LR 2e-4, scale 1.00 | 0.1039° | 0.018129 | -0.009084 | 0.043811 | -0.013249 | reject: torso/cosine |
| 160 steps, LR 2e-5, batch 512 | 0.0989° | 0.021866 | -0.015186 | 0.037224 | -0.008468 | safe near miss |
| 160 steps, LR 3e-5, batch 512 | 0.1112° | 0.021577 | -0.013454 | 0.052435 | -0.018815 | reject: torso/cosine |
| 160 steps, LR 5e-5, batch 512 | 0.1078° | 0.021887 | -0.011563 | 0.053850 | -0.023251 | reject: torso/cosine |

The closest dynamic-response checkpoint is
`2026-07-30_20-08-46_stage71be_t0a_action_bc_lr2e4_e20_s100_1it_lane0/model_66.pt`
(SHA-256
`f506df0e84c0da71e6426dd4ed376198d166df65d8d02a9add815ec4ad3b2ced`).
It is rejected despite reaching the response thresholds because its maximum
torso angle exceeded the user-required 0.1° limit.

The closest posture-safe checkpoint is
`2026-07-30_20-13-57_stage71be_t0a_action_bc_lr2e5_e20_b512_s100_1it_lane0/model_66.pt`
(SHA-256
`68455495207cf1a14622a1fb543f167f9232009b433341ad95100bc0b6db91d1`).
It is also rejected because oscillation, target error, static bias, and
bilateral milestones remain below the T0 gate.

The next experiment must restart from the last passing same-lineage standing
checkpoint. It must reshape the acquisition target or improve on-policy
distillation coverage; it must not warm-start either rejected near miss.

### Static-centering and oscillation reshaping

Three neighboring teacher settings were then audited through complete
64-environment, 20-second deterministic acquisition rollouts. Each retained
strict standing, bilateral load, zero falls, and the transfer response, but
remains an external teacher and is therefore not itself promotable:

| Bias / oscillation | Torso pitch/roll | Target error | Bias | Sine / cosine | L/R milestones |
|---|---:|---:|---:|---:|---:|
| 0.825 / 1.225 | strict pass | 0.014670 | -0.001441 | 0.044569 / -0.008263 | 13.953 / 12.984 |
| 0.850 / 1.200 | strict pass | 0.014517 | -0.000673 | 0.043327 / -0.008231 | 13.969 / 13.000 |
| 0.875 / 1.175 | strict pass | 0.014506 | +0.000375 | 0.042629 / -0.007796 | 13.984 / 12.984 |

The selected 0.850/1.200 acquisition artifact is:

```text
evaluation/stage71be_t0_model66_minimum_norm_b085_d120_gate64x20s.json
SHA-256 93fe5eb5289a323b1e756155ab062871324cf471672c5817084a880519aa34ee
```

This selection avoids tuning against one extreme while preserving margin on
both the minimum sine response and maximum static-bias gates.

### High-preservation teacher-free screens

All students below were independently initialized from the same immutable
teacher-free standing source; no rejected child was used as a warm start.
Every eight-environment, eight-second screen completed with zero falls.

| Preservation | Torso pitch/roll | Target error | Bias | Sine / cosine | L/R milestones | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 8 | 0.1162° / 0.1084° | 0.024488 | -0.014959 | 0.052766 / -0.026250 | ratio 0.889 | reject |
| 20 | 0.1105° / 0.1058° | 0.019755 | -0.006102 | 0.041083 / -0.021270 | 5.5 / 5.0 | reject |
| 50 | 0.1025° / 0.1004° | 0.017808 | -0.005492 | 0.041451 / -0.015504 | 5.0 / 5.0 | reject |
| 75 | 0.1022° / 0.0999° | 0.017534 | -0.005265 | 0.038870 / -0.012018 | 4.625 / 5.0 | reject |
| 100, batch 512 | 0.0997° / 0.0996° | 0.017458 | -0.008241 | 0.042536 / -0.012202 | 4.0 / 5.0 | full gate pending |
| 100, batch 256 | 0.1013° / 0.0988° | 0.017491 | -0.006830 | 0.039622 / -0.012364 | 3.875 / 5.0 | reject |

The preservation-100/batch-512 candidate is the first teacher-free screen to
simultaneously retain the user-required 0.1-degree torso bound and meet the
target-error, static-bias, sine, cosine, and no-fall thresholds. Its short
horizon contains one fewer left milestone than right milestone. A complete
64x20 evaluation—not the short-screen ratio—decides whether this is only a
startup-count artifact. It remains unpromoted until that result and an
adjacent-checkpoint proof both pass.

That complete gate subsequently rejected the candidate:

```text
evaluation/stage71be_t0a_b085d120_lr2e4_p100_b512_teacherfree64x20s.json
```

All 64 episodes survived for 20 seconds, and the longer horizon corrected the
milestone count to `12.328/13.000` (ratio `0.948`). The measured torso maxima
nevertheless reached `0.1101°/0.1012°`, and the support cosine coefficient
reached `-0.012926`. Both exceed their strict limits. The checkpoint is not a
legal continuation parent.

The response magnitude
`sqrt(0.042421^2 + (-0.012926)^2) = 0.04435` is sufficient, but a material
part is phase-lagged into the cosine coefficient. The next bounded acquisition
study may add an explicitly recorded phase lead of at most `0.125` cycle,
reduce oscillatory magnitude, and re-run the complete external-teacher gate.
The phase lead is part of the acquisition interface: the evaluator records it,
the distillation preflight requires an exact match, and the checkpoint embeds
it in acquisition-only metadata. It is never silently enabled during
teacher-free inference.

Three eight-environment/eight-second source-policy screens verified the
bounded implementation:

| Lead / oscillation | Torso pitch/roll | Error | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---|
| 0.030 / 1.100 | 0.0893° / 0.0934° | 0.011530 | +0.002456 | 0.043765 / -0.001742 | safe |
| 0.045 / 1.125 | 0.0834° / 0.0936° | 0.011141 | +0.002172 | 0.043376 / +0.001450 | selected |
| 0.060 / 1.150 | 0.0766° / 0.0940° | 0.012247 | +0.002135 | 0.042471 / +0.004522 | safe |

All three had zero falls, bilateral load fraction `1.0`, no height loss, and
minimum COM support margin above `0.111 m`. The middle setting gives the
lowest support error while retaining substantial margin on both strict torso
and harmonic limits. Its short-horizon milestone count (`6.0/4.875`) is not a
promotion result; the selected setting proceeds alone to the complete 64x20
acquisition gate.

The selected acquisition completed that gate:

```text
evaluation/stage71be_t0_model66_b0875_d1125_lead0p045_gate64x20s.json
SHA-256 8b5d036844aa550fc260223434ad962b5682fa1b59db27b24b28b827e6bb3cb4
```

It had zero falls, strict torso maxima `0.0912°/0.0940°`, target error
`0.013873`, bias `+0.000830`, sine/cosine `0.042849/+0.000350`, milestones
`13.969/12.969` (ratio `0.9284`), bilateral-load fraction `1.0`, zero height
loss, and COM/lower-torso margins `0.11116/0.07617 m`. The physical
acquisition metrics pass. The overall transfer gate remains deliberately
false because `teacher_free=false`.

Three independent students were then trained from the immutable standing
source, never from a rejected child:

| LR / post-step | Torso pitch/roll | Error | Bias | Sine / cosine | L/R ratio | Decision |
|---|---:|---:|---:|---:|---:|---|
| 2e-4 / 1.0 | 0.0935° / 0.0973° | 0.018401 | -0.007220 | 0.037937 / -0.012208 | 0.744 | reject |
| 2e-4 / 0.9 | 0.0804° / 0.0955° | 0.021059 | -0.013585 | 0.033501 / -0.008636 | 0.350 | reject |
| 1.5e-4 / 1.0 | 0.0913° / 0.0984° | 0.019867 | -0.009960 | 0.038781 / -0.013376 | 0.625 | reject |

All three teacher-free screens survived and passed strict standing. They
nonetheless show a consistent student-only lag and right-load bias: compared
with the external teacher, the best response loses roughly `0.005` sine and
adds roughly `-0.0126` cosine. No checkpoint in this table is a legal warm
start. A subsequent acquisition target may compensate these measured handoff
errors, but must independently re-pass the full external-teacher gate before
any new fresh-source distillation.

The first compensation attempt increased both phase lead and centering. Three
source-policy screens rejected that region:

| Lead / oscillation / bias | Torso pitch/roll | Sine / cosine | Decision |
|---|---:|---:|---|
| 0.070 / 1.200 / 1.000 | 0.0845° / 0.1014° | 0.039511 / +0.009897 | reject |
| 0.075 / 1.225 / 1.000 | 0.0890° / 0.1023° | 0.038811 / +0.010672 | reject |
| 0.080 / 1.250 / 1.000 | 0.0927° / 0.1041° | 0.038378 / +0.011657 | reject |

Although all episodes survived, every setting violates both strict roll and
minimum sine. This bounds useful phase lead below `0.070` cycle. The branch is
closed rather than distilled. The next screen holds lead at the previously
safe `0.060`, increases oscillation to recover student amplitude, and varies
only the centering scale needed to correct residual right-load bias.

At lead `0.060` and oscillation `1.225`, centering `0.900/0.925/0.950`
produced strict torso and sine coefficients `0.04188/0.04292/0.04310`.
However, the exact standing COM/support lateral errors were
`0.005038/0.005060/0.005085 m`. All three exceed the unchanged `0.005 m`
limit and are rejected. The next narrow screen reduces oscillation to
`1.19-1.20`; it does not relax the gate.

The narrow screen established the lateral-error boundary without changing any
promotion threshold:

| Bias / oscillation / lead | Torso pitch/roll | Lateral error | Error | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---:|---|
| 0.900 / 1.200 / 0.060 | 0.0769° / 0.0951° | 0.0050164 m | 0.012303 | +0.002418 | 0.042898 / +0.006050 | reject: lateral |
| 0.925 / 1.200 / 0.060 | 0.0789° / 0.0966° | 0.0050419 m | 0.012447 | +0.003773 | 0.041695 / +0.005969 | reject: lateral |
| 0.900 / 1.190 / 0.060 | 0.0803° / 0.0959° | 0.0050057 m | 0.012022 | +0.001720 | 0.043209 / +0.005611 | reject: lateral |
| 0.900 / 1.180 / 0.060 | 0.0808° / 0.0958° | 0.0050029 m | 0.012611 | +0.002546 | 0.042286 / +0.006640 | reject: lateral |

Every screen had zero falls, bilateral-load fraction `1.0`, zero reset-relative
height loss, and positive COM/lower-torso support margins. They are still
rejected: proximity to a boundary is not a reason to weaken it.

A deliberately more conservative `0.900 / 1.150 / 0.060` screen moved back
inside that boundary:

```text
evaluation/stage71be_t0_model66_b0900_d115_lead0p060_screen8x8s.json
```

It had zero falls, torso maxima `0.0854°/0.0933°`, lateral error
`0.0049743 m`, support-target error `0.011976`, bias `+0.002704`,
sine/cosine `0.042681/+0.005942`, bilateral-load fraction `1.0`, zero height
loss, and COM/lower-torso margins `0.111118/0.076190 m`. Its short-horizon
milestones were `5.75/5.0`; as elsewhere, that startup-sensitive count is not
a promotion result. This conservative setting alone proceeds to the complete
64-environment, 20-second acquisition gate before any new student is trained.

The complete gate rejected it:

```text
evaluation/stage71be_t0_model66_b0900_d115_lead0p060_gate64x20s.json
SHA-256 fbb9bff302b85a1567f787199e877528aca5ad1ee1f9c047b9cd47588969ff05
```

All 64 episodes survived, torso maxima remained `0.0826°/0.0953°`, the
acquisition response passed (`0.014558` error, `+0.001761` bias,
`0.041192/+0.004633` sine/cosine, and `13.9375/12.9688` milestones), bilateral
load remained `1.0`, and there was no height loss. The long-horizon
COM/support lateral error was nevertheless `0.005001970 m`, about two
micrometres beyond the unchanged `0.005 m` standing limit. Therefore the
standing gate failed and this teacher setting is not authorized for
distillation. The limit is not relaxed and another scalar boundary chase is
not justified.

The acquisition study now returns to the already-passing
`0.875 / 1.125 / 0.045` teacher and addresses its observed teacher-free
handoff error through bounded student-state coverage. Any such run must start
from the immutable standing checkpoint, not a rejected child, and remains
acquisition-only until teacher-free deterministic and adjacent-checkpoint
gates pass.

### Two-update fresh-source fit screen

Before adding a new rollout mechanism, three independent lanes tested whether
one additional in-run supervised update was sufficient. Each lane started
again from the exact SHA-bound standing source, used the already-passing
`0.875 / 1.125 / 0.045` acquisition gate, preservation weight `100`, batch
size `512`, full post-step scale, and two acquisition-only iterations. No
rejected child was resumed.

Teacher-free eight-environment/eight-second results for each final
`model_67` were:

| BC learning rate | Torso pitch/roll | Lateral error | Target error | Bias | Sine / cosine | L/R milestones | Decision |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2.0e-4 | 0.0996° / 0.0918° | 0.0049075 m | 0.015232 | -0.001090 | 0.038940 / -0.009302 | 5.625 / 4.875 | reject: sine |
| 2.5e-4 | 0.0974° / 0.0938° | 0.0049078 m | 0.014498 | -0.000431 | 0.039648 / -0.009129 | 5.5 / 5.0 | reject: sine |
| 3.0e-4 | 0.0995° / 0.0918° | 0.0049103 m | 0.014128 | +0.000376 | 0.040005 / -0.008864 | 5.625 / 5.0 | full gate candidate |

Every screen had zero falls, bilateral-load fraction `1.0`, zero height loss,
and positive support margins. The `3.0e-4` checkpoint is only a candidate:
its short-horizon milestone ratio is `0.889`, and its torso/sine margins are
narrow. It proceeds to a complete 64x20 teacher-free gate while adjacent
`model_66` is screened independently. The other two checkpoints are not
continuation parents.

The complete `model_67` result was:

```text
evaluation/stage71be_t0a_phase045_fit2_lr3e4_model67_teacherfree64x20s.json
SHA-256 e9dece892bf8c7274d454dc0da7306c777943d02540e8101ca167a9f48e12b54
```

All 64 episodes survived, and the transfer response passed: target error
`0.016529`, bias `-0.001119`, sine/cosine
`0.040128/-0.009753`, and milestones `13.719/12.984` (ratio `0.9465`).
The torso pitch maximum nevertheless reached `0.10973°`, above the unchanged
`0.1°` limit. The candidate is rejected. Its adjacent `model_66` also failed
the transfer response (`sine=0.037230`, milestone ratio `0.8`), so there is no
adjacent-checkpoint proof.

A separate standing-only eight-environment/eight-second audit of `model_67`
had zero falls and passed standing, with torso maxima
`0.04128°/0.09100°`:

```text
evaluation/stage71be_t0a_phase045_fit2_lr3e4_model67_standingonly8x8s.json
SHA-256 fa2f13ebf73aa2365b7076213084530e9ef66b0dac049f40b642cc9055987aea
```

That standing pass does not override the user's observed MANUAL fall. Review
of the actual viewer path found that leaving TRAIN LIVE restored only a saved
articulation pose even though the local gait phase, contact/action history,
and behavior-cohort state had continued advancing. The viewer now enters
MANUAL through a complete loaded-state reset. Manual-path evaluation,
including the exact checkpoint SHA, zero-command hold, and bounded joystick
probe, is a required gate before every further optimizer iteration or stage.

### Isolated T0 residual-adapter integration smoke

To prevent reciprocal-transfer fitting from modifying the standing actor, a
zero-initialized bounded T0 residual head was added. The inherited actor and
normalizer remain bit-frozen, and the residual is active only in the
`TRANSFER_T0` behavior cohort. The first smoke exposed and then corrected a
detached training prediction; the repaired run completed and preserved every
common source actor tensor bit-for-bit.

```text
logs/rsl_rl/dropbear_velocity/2026-07-30_22-46-45_stage71be_t0a_isolated_adapter_smoke8c/model_66.pt
SHA-256 c52ddb9850365348db955faee4e555579029d4aa6c680177cf35f500b47d7688

evaluation/stage71be_t0a_isolated_adapter_smoke8c_model66_teacherfree8x8s.json
SHA-256 541c526e41799bc76f9f3b7cf0ebb9423fc4e7e97f42ac5525b3883107e91d59
```

The short teacher-free physics smoke had zero falls and passed standing, but
it deliberately underfit transfer after only one small update:
target error `0.038086`, bias `-0.032034`, sine/cosine
`0.013006/-0.003554`, and no left milestone. It is integration evidence only,
not a continuation or promotion pass. The exact checkpoint is loaded in the
repaired MANUAL viewer and no further fit is authorized until that manual
gate is explicitly reviewed.

That MANUAL review was completed and recorded in:

```text
evaluation/stage71be_t0a_isolated_adapter_smoke8c_model66_manual_review.json
```

The gate justified the new requirement. Three defects were found before the
exact transition worked: the reset branch queried `num_envs` on the wrong
wrapper, returned the outer four-value RSL step tuple where the inner
Gymnasium wrapper required five values, and then allowed stale TensorBoard
command telemetry to replace the explicit zero manual command with
`-0.10 m/s`. The first two failed closed. The third reproduced the observed
backward fall and was rejected rather than explained away as policy behavior.

After correction, LISTEN EXACT → MANUAL performed a complete loaded-state
reset, retained an exact zero command, and held upright for 12 seconds with
about `0.111 m` COM margin. Four `0.035 m/s` forward/back/left/right impulses
caused no fall. Twenty seconds after the last impulse, however, visual torso
pitch/roll remained about `-0.003/+0.002 rad`, outside the strict
`0.1°` standing bound. Together with the failed deterministic T0 response,
this makes the smoke a reviewed rejection. It cannot be resumed. A subsequent
isolated-adapter fit must start again from the immutable passing standing
source.

The stage-specific MANUAL check was then repeated with the viewer forced to
the actual T0 cohort (`standing/nominal/boundary = 0/1/0`). The exact
checkpoint stayed upright for 20 seconds, but the robot remained nearly
static and did not show sufficient reciprocal load transfer. This agrees
with the deterministic support sine coefficient of only `0.013006`; standing
survival is not being misreported as weight-transfer acquisition. The
evidence frame is:

```text
/tmp/dropbear_manual_gate_t0_cohort_20s.png
SHA-256 5b3249171a59a8232a0323efb31e658e52c6ab331c3ed23b9c91388d62654a45
```

Accordingly, neither another optimizer update from this checkpoint nor a
curriculum transition is authorized. Any replacement fit must begin from the
immutable passing standing source and must itself pass deterministic and
MANUAL checks before it can be used as a parent.

### Fresh isolated-adapter candidate screen and MANUAL gate

Three independent one-update fits were then started directly from the
immutable standing source. No lane resumed the rejected smoke or another
candidate. All common inherited actor tensors remained bit-identical; only
the isolated T0 adapter was added. The acquisition reference was unchanged:
bias `0.875`, scale `1.125`, and phase lead `0.045` cycles.

| Candidate | Fit target MSE | Standing preservation MSE | Torso max pitch/roll | T0 sine/cosine | Milestones L/R | Result |
|---|---:|---:|---:|---:|---:|---|
| linear, lr `1e-3`, 20 epochs | `5.6940e-5` | `3.1738e-7` | `0.10184°/0.09177°` | `0.038498/-0.009790` | `4.25/5.00` | reject: standing, sine, ratio |
| hidden 64, lr `5e-4`, 20 epochs | `4.1928e-5` | `3.3688e-7` | `0.10401°/0.09192°` | `0.037400/-0.013048` | `5.125/5.00` | reject: standing, sine, cosine |
| hidden 64, lr `1e-3`, 10 epochs | `5.7443e-5` | `6.4206e-7` | `0.09891°/0.09341°` | `0.039491/-0.011053` | `4.125/5.00` | reject: sine and ratio |

All three eight-environment/eight-second teacher-free screens had zero
falls, full bilateral load, zero COM-height loss, and about `0.111 m`
minimum COM-to-edge margin. The third lane was the only one to preserve the
strict `0.1°` standing bound and was therefore subjected to the mandatory
real MANUAL-viewer review:

```text
logs/rsl_rl/dropbear_velocity/2026-07-30_23-19-35_stage71be_t0a_isolated_fresh_h64_lr1e3_e10_b512_lane2/model_66.pt
SHA-256 fcd8ca2aed23487f0b4ed333d9fc074166668d2cb5754ebbfad84bc0300eb6c6

evaluation/stage71be_t0a_isolated_fresh_h64_lr1e3_e10_model66_screen8x8s.json
SHA-256 3019a6b2c65e05d42548562f99141d7b94b537a1f215e6612541f85afc6e52de

evaluation/stage71be_t0a_isolated_fresh_h64_lr1e3_e10_model66_manual_review.json
```

The candidate held a zero-command standing cohort for at least 60 seconds
and the actual T0 cohort for at least 60 seconds without knee collapse or a
fall. Left/right phase labels alternated, but load transfer remained visibly
modest, agreeing with the failed deterministic sine and milestone-ratio
limits. It is a safety-preserving reviewed rejection, not a continuation
parent.

That review also found a fourth viewer-path defect: entering Exact Train
retargeted global checkpoint and HUD state to the producer, so returning to
Manual executed the pinned actor but displayed stale producer run/epoch
metadata. Manual actor/HUD context and Exact Train producer context are now
separate. The real transition was repeated; after a complete loaded-state
reset and another 60-second hold, the HUD still identified
`model_66 @ fcd8ca2aed23`, epoch `66`, and the lane-2 run. Pinned-manual mode
also no longer permits an Exact Train source to retarget its checkpoint
directory.

The larger teacher-free audit confirmed that the short failure was not
phase/counting noise:

```text
evaluation/stage71be_t0a_isolated_fresh_h64_lr1e3_e10_model66_teacherfree64x20s.json
SHA-256 12858fd2314974f1bb3566874352ad8f869c35f0584277abf6df66d2380665ef
```

All 64 episodes survived for 20 seconds. The milestone ratio improved to
`0.9195` with `11.953/13.0` events, but the support sine stayed below the
gate at `0.039252`, the cosine remained lagged at `-0.011585`, and maximum
torso pitch reached `0.001867 rad` (`0.107°`). Standing and reciprocal
transfer therefore both fail.

The repeated cosine error reveals a representational defect rather than a
learning-rate defect. The acquisition teacher's explicitly advanced action
produces support cosine `+0.000350`, while every feed-forward student produces
roughly `-0.01`. The existing transfer observation exposes a sine target and
measured errors, but a sine value does not distinguish the rising and falling
branches. It cannot uniquely represent the authorized `0.045`-cycle action
lead.

The replacement branch therefore appends an explicit `[sin(phi), cos(phi)]`
reciprocal phase clock after the complete inherited 106-channel input. Both
channels are zero outside `TRANSFER_T0`, both negate under the documented
left/right mirror, and the source actor/critic receive zero first-layer
columns. The inherited standing actor, exploration distribution, normalizer
prefix, and normalizer count remain frozen; only the fresh isolated T0
adapter can use the clock. Checkpoints declare this two-channel interface so
evaluation and MANUAL playback enable it before task registration rather than
guessing from a tensor width.

The next optimizer attempt is authorized only as another fresh bounded fit
from the immutable standing source. It must not resume any of these three
rejected children, and it must again pass the deterministic screen followed
by the real MANUAL gate before any further optimizer update or T0b
curriculum transition.

### Phase-clock candidate screen and MANUAL gate

Three fresh candidates were fit from the immutable SHA-bound source after
appending the mirror-odd `[sin(phi), cos(phi)]` clock. All checkpoints declare
actor/critic widths `108/122`, preserve every common inherited actor tensor
bit-for-bit, keep the inherited normalizer prefix frozen, and give the two new
normalizer channels zero counts.

| Candidate | Fit target MSE | Torso max pitch/roll | T0 sine/cosine | Bias | Milestones L/R | Result |
|---|---:|---:|---:|---:|---:|---|
| linear, lr `1e-3`, 20 epochs | `3.6032e-5` | `0.10792°/0.09303°` | `0.042626/+0.002700` | `-0.003577` | `5.125/5.000` | reject: torso |
| linear, lr `2e-3`, 20 epochs | `2.3355e-5` | `0.10386°/0.09382°` | `0.043777/+0.001874` | `+0.000511` | `5.875/4.875` | reject: torso and short ratio |
| hidden 64, lr `1e-3`, 10 epochs | `4.2241e-5` | `0.10075°/0.09530°` | `0.041947/+0.001932` | `-0.004807` | `4.625/5.000` | reject: torso |

The clock resolves the representation defect: all three candidates cross the
`0.040` sine threshold and reduce the old approximately `-0.01` cosine lag to
about `+0.002`. All had zero falls, zero reset-relative COM-height loss,
bilateral contact, and about `0.111 m` minimum COM-to-edge margin. None passes
the strict `0.1°` torso maximum, so no full promotion audit is authorized.

The closest candidate was loaded into the real MANUAL path:

```text
logs/rsl_rl/dropbear_velocity/2026-07-30_23-58-52_stage71be_t0a_phaseclock_h64_lr1e3_e10_b512_lane2_retry1/model_66.pt
SHA-256 addb460d3ea7a0c72790874bd743eb5f34fafcaf7c02440e6d915aff6416fa94

evaluation/stage71be_t0a_phaseclock_h64_lr1e3_e10_model66_manual_review.json
```

It held the actual `TRANSFER_T0` cohort for more than 60 seconds with no fall,
knee collapse, or COM-height loss and retained about `0.111 m` HUD COM
margin. The torso hovered at the gate boundary, consistent with the
deterministic `0.100752°` maximum. This is a manually reviewed rejection, not
a continuation parent.

The immutable source has T0 sine `0.010364` and maximum pitch
`0.000878 rad`; the strongest linear full-step phase-clock candidate has sine
`0.043777` and maximum pitch `0.001813 rad`. Linear interpolation bounds the
only plausible residual-step interval to approximately `0.887..0.927`: below
that range cannot meet the sine gate, while above it is unlikely to meet the
torso gate. The next authorized experiment is therefore a fresh, same-fit
linear residual step sweep inside that measured interval. Every lane must
restart from the immutable source; no rejected child may be resumed.

### Bounded residual-step sweep and physical-load review

Three more isolated linear heads were fit independently from the immutable
standing source with identical data, `2e-3` learning rate, 20 epochs, and
only the final residual step varied. No rejected child was resumed.

| Residual step | Fit target MSE | Torso max pitch/roll | T0 sine/cosine | Bias | Milestones L/R | Result |
|---:|---:|---:|---:|---:|---:|---|
| `0.890` | `3.9847e-5` | `0.09585°/0.09297°` | `0.039002/+0.003021` | `-0.004420` | `4.375/5.000` | reject: transfer amplitude and ratio |
| `0.910` | `3.5408e-5` | `0.10275°/0.09202°` | `0.040418/+0.000835` | `-0.003588` | `4.625/5.000` | reject: strict torso pitch |
| `0.925` | `3.2521e-5` | `0.10255°/0.09263°` | `0.040914/+0.001599` | `-0.003540` | `5.000/5.000` | reject: strict torso pitch |

All three had zero falls, zero reset-relative COM-height loss, no foot-order
or overlap violation, and approximately `0.111 m` minimum COM-to-support-edge
margin. The sweep has no combined pass: reducing the same approximate fit
enough to preserve the torso also suppresses the physical load oscillation.
That makes further residual-step interpolation unjustified.

The `0.910` candidate was nevertheless reviewed in the real MANUAL path
because it is the first child to combine the measured support-sine threshold
with a balanced milestone ratio:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_00-17-34_stage71be_t0a_phaseclock_linear_step0910_lr2e3_e20_b512_lane1_retry1/model_66.pt
SHA-256 aa21c3e8a8c1ffffc0da8b6d78ca240e90d1929f590f8a91d4c0a640dae1b3b4

evaluation/stage71be_t0a_phaseclock_linear_step0910_model66_manual_review.json
```

The viewer now plots force from only the four physical foot bodies directly
above the value-loss graph: left is orange, right is blue, and the vertical
scale is newtons. The user directly confirmed clean alternating load transfer
from those traces and observed natural-looking arm countermotion. The latter
is qualitative only: the deterministic arm-counterweight fundamental is
`0.000703 rad`, so it is not a promotion gate and no new arm reward is
authorized from that observation.

The checkpoint remains rejected because deterministic peak torso pitch is
`0.001793249 rad` (`0.102746°`) against the strict `0.001745329 rad`
(`0.100000°`) limit. The next authorized optimizer attempt must improve the
isolated adapter's target fit while restarting from the same immutable
standing parent. It must preserve the measured load cycle rather than
weakening its amplitude.

### Higher-capacity fit and deterministic reproducibility

Fresh hidden-64 and hidden-128 adapters were then fit independently from the
same immutable standing parent. Both used a `2e-3` learning rate, 20 epochs,
batch size 512, and a full residual step. Neither resumed a rejected child.

| Adapter | Fit target MSE | Torso pitch/roll | T0 sine/cosine | Bias | Milestones L/R | Result |
|---|---:|---:|---:|---:|---:|---|
| hidden 64 | `2.2163e-5` | `0.11044°/0.09228°` | `0.042385/+0.001631` | `+0.001849` | `5.75/4.875` | reject: torso and ratio |
| hidden 128 | `2.2444e-5` | `0.100070°/0.09212°` | `0.043239/+0.001499` | `+0.001809` | `5.75/5.00` | reject: torso and ratio |

Both screens had zero falls, bilateral contact, no COM-height drop, and about
`0.111 m` minimum COM-to-support-edge margin. The hidden-128 result is only
`0.000070°` beyond the strict torso limit, but the limit is inclusive and no
tolerance is inferred.

The hidden-128 evaluation was repeated on the same GPU and produced a
byte-identical JSON artifact:

```text
evaluation/stage71be_t0a_phaseclock_h128_lr2e3_e20_model66_teacherfree8x8s.json
evaluation/stage71be_t0a_phaseclock_h128_lr2e3_e20_model66_teacherfree8x8s_repeat_gpu2.json
SHA-256 79c4b408ccbf860985f280f1e049bae33d7de2463db09801202384b8a65a9f75
```

A separate hidden-128 `0.990` residual-step evaluation was repeated on a
different A100 and was also byte-identical:

```text
evaluation/stage71be_t0a_phaseclock_h128_step0990_model66_teacherfree8x8s.json
evaluation/stage71be_t0a_phaseclock_h128_step0990_model66_teacherfree8x8s_repeat_gpu1.json
SHA-256 527e81dfbb260a61bbbad216e26a61e0242b1e123007f01de83f3457681fdd38
```

This rules out evaluator or GPU nondeterminism as the explanation for the
strict-gate boundary. The `0.995` and `0.990` fresh children were also
rejected: they reached `0.10546°` and `0.10816°` maximum torso pitch,
respectively. Tiny fitted-parameter changes produce real closed-loop
differences, so further checkpoint interpolation is not promotion evidence.

The hidden-128 checkpoint was exercised through the pinned real MANUAL path
after a complete loaded-state reset. It held the clean zero command during
the observed interval with no fall or knee collapse and about `0.111 m` HUD
COM margin. The later large lean was not spontaneous drift: the user
explicitly clarified that they were manipulating the velocity joystick to
approximately unit planar speed. That segment is a deliberate qualitative
stress test and is neither a zero-command fault nor promotion evidence.

The corrected manual record is:

```text
evaluation/stage71be_t0a_phaseclock_h128_lr2e3_e20_model66_manual_review.json
```

The candidate remains a reviewed deterministic rejection. The remaining
fit error is now dominated by the saturating `tanh` output parameterization
and state-dependent approximation of an affine harmonic target, rather than
missing phase observability. The next authorized implementation is a
checkpoint-declared, zero-initialized bounded-affine adapter mode. It must
retain exact mirror projection, symmetric action bounds, legacy-`tanh`
loading, and fail-closed inference metadata. Its optimizer run must again
start from the immutable passing standing parent.

### Bounded-affine adjacent refinement and amplitude-0.05 promotion

The bounded-affine branch produced a passing model 66 parent and then exposed
one trust-gate calibration defect during its first adjacent update. The batch
standing-preservation ceiling was initially fixed at `2e-5`, although the
immutable parent's measured batch error was already
`2.64920163318e-5`. That absolute gate could not be passed even by a
non-worsening update.

The failed/rejected attempts were preserved rather than relaxed silently:

```text
evaluation/stage71be_t0a_model66_adjacent_phaseclock_trust_retry3_failed_gate.json
SHA-256 69f7178a6cfc56914ef3adef452127844872c7e30e0e064d8fea639cdac5a5c0

evaluation/stage71be_t0a_model66_adjacent_phaseclock_trust_retry4_measured_rejection.json
SHA-256 28a010bc9207b26edbb0cec0116310ca330e91d300426925d239911075b8f682
```

Retry 4 added exact pre/post telemetry. It measured:

- acquisition target MSE `0.00310727860779 → 0.00310300826095`;
- standing-preservation batch MSE
  `2.64920163318e-5 → 2.64983373199e-5`;
- proposed maximum action delta `0.000722244381905`;
- proposed maximum parameter delta `0.00159880914725`; and
- trust-region step scale `0.312732761668`.

The realized action bound was approximately `0.000225902`, below the
authorized `0.00025`; the realized parameter bound was `0.0005`. The
standing-preservation increase was only `6.3209881e-9`, far below the
unchanged relative allowance of `5e-7`. A new authorization therefore
changed only the impossible absolute batch ceiling to `3e-5`, above the
measured parent baseline:

```text
evaluation/stage71be_t0a_model66_adjacent_phaseclock_trust_retry5_measured_baseline_authorization.json
SHA-256 6b6802462a1d1b7917eafe1ce481c049ba96e9df1936a2d633b98162d6d475b1
```

Exactly one optimizer update was then executed. The promoted child is:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_02-15-49_stage71be_t0a_phaseclock_affine_adjacent_trust_retry5_model67_3gpu/model_67.pt
SHA-256 699dcdb72cf9473f40ccc5eaaae2cf7e336ea63613158b708ed43acce0dfcffc
```

The checkpoint audit proves that the inherited actor core, inherited
106 adapter input columns, actor normalizer, exploration distribution, and
appended-normalizer metadata are bit-preserved. Only the 28 phase-clock
weights (`14 actions × 2 channels`) and 14 adapter biases changed. The
maximum phase weight delta was `0.000500000082`; the maximum bias delta was
`0.000494787819`.

```text
evaluation/stage71be_t0a_adjacent_trust_retry5_model67_interface_audit.json
SHA-256 9bbd8dce901ba5fa70f017e41c9741fc130ba3cb1ceacfdefc336055695e1cd6
```

The mandatory 64-environment, 20-second teacher-free gates passed:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | Result |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.014058` | `+0.000413` | `0.042949 / +0.002309` | `14.0 / 13.0` | pass |
| boundary `1.2 s` | `0.014115` | `+0.001075` | `0.041362 / -0.003437` | `16.9375 / 16.375` | pass |
| original standing | n/a | n/a | n/a | n/a | pass, byte-identical to parent |

All gates had zero falls, full bilateral load, zero touchdowns, zero
reset-relative COM-height drop, and safe support margins. The child improved
both nominal and boundary target error and static bias relative to its
adjacent model 66 parent.

```text
evaluation/stage71be_t0a_adjacent_trust_retry5_model67_nominal64x20s.json
SHA-256 1f9f0698ebd5b3bc9b22f984b48e6074e3572c733214ad6500294efe6195f78f

evaluation/stage71be_t0a_adjacent_trust_retry5_model67_boundary1p2_64x20s.json
SHA-256 9d22d898cc11cf676615401038be4da18064626d9df4f3791e329c516ed002a0

evaluation/stage71be_t0a_adjacent_trust_retry5_model67_stand64x20s.json
SHA-256 7669ab0fd152b81b20bd304de189175e6ad89d55feec68c17334175064764cc8
```

The real MANUAL gate held zero command without knee collapse, foot overlap,
or a fall, then recovered from four bounded cardinal velocity probes
(`±0.035 m/s`, one second each) back to the same upright zero-command state.
The HUD retained approximately `0.111–0.112 m` COM support margin.

```text
evaluation/stage71be_t0a_adjacent_trust_retry5_model67_manual_review.json
SHA-256 3b26dd8a18203da23ec18273bb0a900276d9efad8a3cf2cdd6ef4f0879582e3e
```

Amplitude `0.05` is therefore promoted and amplitude `0.10` is authorized
for a separate bounded acquisition. No later T0a amplitude, knee-release,
crouch, walking, push, or terrain stage is implied by this promotion:

```text
evaluation/stage71be_t0a_amp005_adjacent_promotion.json
SHA-256 41621cf40f1814cf76a7f23138a0310ef43af8412389cf7498693994d709a733
```

### Amplitude-0.10 baseline

The promoted model 67 was first evaluated without assistance at target
amplitude `0.10`. In short eight-environment, eight-second screens it retained
zero falls, full bilateral load, no touchdowns, no height drop, and roughly
`0.110 m` minimum COM-to-edge margin. It did not acquire the larger task:

| Period | Support error | Bias | Sine / cosine | L/R milestones | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.032542` | `-0.007209` | `0.055768 / -0.007212` | `0 / 5` | acquisition required |
| boundary `1.2 s` | `0.032520` | `-0.004934` | `0.052721 / -0.012345` | `0 / 5` | acquisition required |

These are baseline diagnostics, not failures of the promoted `0.05` skill and
not promotion evidence at `0.10`. The next action is a source-checkpoint-bound
physics sensitivity measurement and acquisition reference, followed by
teacher-free adjacent gates. Broad PPO updates remain unauthorized.

### Rejected amplitude-0.075 acquisition

The direct `0.05 → 0.10` progression was replaced by a bounded intermediate
target at amplitude `0.075`. The source-checkpoint-bound SLSQP reference was:

```text
evaluation/stage71be_t0a_amp010_model67_bounded_slsqp_direction030_a0p10.json
SHA-256 4d3258dabc3a4cca58aebaef349b637aace8e6ce2fef948e8071acc2b6ed3f8d
```

At `1.0` reference scale and `0.5` bias scale, the temporary teacher passed
the full 64-environment, 20-second nominal and boundary acquisition audits:

| Gate | Support error | Bias | Sine / cosine | L/R milestones |
|---|---:|---:|---:|---:|
| nominal `1.5 s` | `0.019956` | `+0.001916` | `0.070288 / within gate` | `14.0 / 13.0` |
| boundary `1.2 s` | `0.020416` | `+0.004800` | `0.061463 / within gate` | `17.0 / 16.156` |

Both audits had zero falls and retained safe bilateral support:

```text
evaluation/stage71be_t0a_amp0075_model67_d030_b050_s100_acquisition_nominal64x20s.json
SHA-256 f22299dcb4214512b1d30fdf7e75c9a95d1f6b355196a8d0db6aeb0328415a9d

evaluation/stage71be_t0a_amp0075_model67_d030_b050_s100_acquisition_boundary1p2_64x20s.json
SHA-256 70e7eff4df179d06aa18a3db5e690e57e14c911dca983e286624481d66481e94
```

The first optimizer attempt correctly failed closed before producing a
checkpoint. Its absolute standing-preservation ceiling (`1e-5`) was below the
measured parent batch baseline (`2.61838795e-5`):

```text
evaluation/stage71be_t0a_amp0075_model67_bounded_acquisition_authorization.json
SHA-256 a860622c78b12f84723ad6d3d84136683ddba451d5913585e501355a242019c6

evaluation/stage71be_t0a_amp0075_model67_acquisition_retry1_failed_gate.json
SHA-256 dc09f9ac7bc2e753ea07d8792f32912851fb7f6adb1b0aa5c024c15b7551f876
```

Retry 2 changed only that ceiling to `3e-5`. One distributed attempt lost rank
2 and was explicitly recorded as an infrastructure abort with no checkpoint.

```text
evaluation/stage71be_t0a_amp0075_model67_bounded_acquisition_retry2_measured_baseline_authorization.json
SHA-256 a79de1dabf8b86295517f96cecf2b9f0b000f8c2611b85eae5520a3bd3dbf1b0

evaluation/stage71be_t0a_amp0075_model67_acquisition_retry2_infrastructure_abort.json
SHA-256 25d8649458dc5a4b153765e5b7245bf0a8d78f1843c5dfcd3bf2a17fbb1e253c
```

The clean retry executed exactly one distributed update:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_04-11-09_stage71be_t0a_amp0075_acquisition_retry2b_model68_3gpu/model_68.pt
SHA-256 ff538333aa39e73be8a5d8e278d701a893a48cee3501ec6cb37f2f15b61d4fff
```

Its interface audit found:

- acquisition MSE `0.00463840 → 0.00453531`;
- standing-preservation MSE unchanged at approximately `2.61839e-5`;
- realized trust scale `0.792927`;
- `3.5078%` action clipping; and
- exactly 112 changed actor values: `14 actions × 8` authorized appended
  adapter weights.

The inherited core, normalizer, exploration distribution, adapter bias, and
checkpoint interface were bit-preserved:

```text
evaluation/stage71be_t0a_amp0075_retry2b_model68_interface_audit.json
SHA-256 4ba74394bef2786f8186491f53fd52478cc2ce29e3427ff54c5de5a4f697a378
```

The required teacher-free audits then rejected the candidate:

| Gate | Support error | Sine | L/R milestones | L/R ratio |
|---|---:|---:|---:|---:|
| nominal `1.5 s` | within safety gate | `0.049703` | `5.016 / 12.984` | `0.3863` |
| boundary `1.2 s` | within safety gate | `0.048506` | `6.297 / 15.891` | `0.3963` |

The robot remained upright with bilateral load and zero falls, but it did not
acquire the requested amplitude and its transfer symmetry regressed severely.
Model 68 is therefore a preserved negative result and MUST NOT be resumed:

```text
evaluation/stage71be_t0a_amp0075_retry2b_model68_nominal64x20s.json
SHA-256 de0d8f68d79cca99f473565b51b5ffef2031c733702687ab0db881ac41ce4d4a

evaluation/stage71be_t0a_amp0075_retry2b_model68_boundary1p2_64x20s.json
SHA-256 ecd7003d27e351f16b7f5194dd4109ed4a95b017f978ee5ddb24e58394a7a585

evaluation/stage71be_t0a_amp0075_retry2b_model68_teacherfree_rejection.json
SHA-256 bfd02825e15b07f3be063f966a4adfcd7d759cdb2ab30e9d9fa941a75aba4702
```

### Rehabilitation-informed graded retry

The human-rehabilitation evidence review in
`../19_HUMAN_REHAB_INSPIRED_MOBILITY_CURRICULUM.md` changed the next decision:
progression is now based on small adjacent task bins, minimum effective
assistance, assistance fading, complete valid cycles, and teacher-free
retention—not on optimizer duration or population episode length.

The immutable model 67 parent was screened at amplitude `0.055`. Teacher-free
performance was close at nominal cadence but below the required oscillation at
the boundary cadence:

| Gate | Support error | Bias | Sine / cosine |
|---|---:|---:|---:|
| nominal `1.5 s` | `0.013354` | `+0.001835` | `0.044584 / within gate` |
| boundary `1.2 s` | `0.013304` | `+0.002047` | `0.042251 / within gate` |

```text
evaluation/stage71be_t0a_model67_amp0055_nominal_screen8x8s.json
SHA-256 3474859de04570cdcc25b50f2a7df0b5a09176f59b3bba7720e5f4b57bbf8270

evaluation/stage71be_t0a_model67_amp0055_boundary1p2_screen8x8s.json
SHA-256 90adcfd76f8279c06b55e3e05ece243208cf01eda0f41cb57f3ce8bb5836d376
```

A `0.2` assistance scale worsened both cadences and was rejected. At the
boundary cadence, scales `0.6` and `0.8` both cleared the short harmonic,
support-error, bias, and safety screens. Scale `0.6` was selected because it is
the minimum tested assistance that works:

| Scale | Support error | Bias | Sine / cosine | Falls |
|---:|---:|---:|---:|---:|
| `0.2` | `0.017281` | `+0.008997` | `0.037549 / within gate` | `0` |
| `0.6` | `0.017708` | `+0.009389` | `0.046383 / -0.000323` | `0` |
| `0.8` | `0.017953` | `+0.008258` | `0.054892 / -0.000756` | `0` |

Short eight-second screens cannot satisfy the ten-milestone full-duration
gate by construction. They authorize only selection of an acquisition
teacher. Full 64-environment, 20-second nominal and boundary acquisition
audits remained mandatory before any fresh optimizer update from model 67.

Scale `0.6` then passed both full acquisition audits:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | L/R ratio |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.018203` | `+0.006570` | `0.051647 / +0.004099` | `14.0 / 13.0` | `0.9286` |
| boundary `1.2 s` | `0.019194` | `+0.008040` | `0.047217 / -0.001054` | `17.047 / 16.016` | `0.9395` |

Both runs had zero falls, full bilateral load, zero touchdowns, zero
reset-relative CoM-height drop, and more than `0.110 m` minimum CoM support
margin:

```text
evaluation/stage71be_t0a_model67_amp0055_d030_b050_s060_acquisition_nominal64x20s.json
SHA-256 28ccabae1228ddad92faefc8d9d0efc2fe45221af2f47b89003534b3461adc2b

evaluation/stage71be_t0a_model67_amp0055_d030_b050_s060_acquisition_boundary1p2_64x20s.json
SHA-256 52950cda9da8d3f4c0cebd742efcf85f52913103743a088b384c083e04c6ff05
```

One fresh optimizer update from model 67 was authorized. It uses a `5e-5`
learning rate, freezes the inherited actor/normalizer/distribution, permits
only the same eight appended adapter columns with no bias update, and reduces
the maximum observed-action delta from `0.005` to `0.001`. The rejected
amplitude-`0.075` child is explicitly bound as negative evidence and is not a
warm-start source:

```text
evaluation/stage71be_t0a_amp0055_model67_min_assist_acquisition_authorization.json
SHA-256 c17f1d68085ef415e4ac17deae82b09db3bd49501fcc0199e04a0bd4a59bfa91
```

This authorization is acquisition-only. The resulting candidate still needs
an interface audit plus nominal, boundary, original-standing, and real MANUAL
teacher-free gates before promotion.

The trust-`0.001` update emitted a mechanically valid model 68:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_04-52-18_stage71be_t0a_amp0055_minassist_trust001_model68_3gpu/model_68.pt
SHA-256 5262eb1137635e0ff149ffe8afde6d95a3303c15f4ead1b47a9faccefa7498d8
```

Its fit telemetry was:

- acquisition MSE `0.00202998 → 0.00201584`;
- standing-preservation MSE exactly unchanged at `2.61838795e-5`;
- proposed observed action delta `0.00286067`;
- realized trust scale `0.349568`;
- maximum adapter parameter delta `0.000279489`; and
- clipped target fraction `2.6786%`.

Only the 112 authorized weights changed. Actor core, normalizer, exploration
distribution, and adapter bias remained bit-identical:

```text
evaluation/stage71be_t0a_amp0055_minassist_model68_interface_audit.json
SHA-256 f3592a6e71b5b13a2900e08e961d653f9176687af42fc289d9ba7db8f35f13a6
```

Teacher-free nominal passed, but boundary missed exactly one fixed gate:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | L/R ratio | Result |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.015066` | `-0.000753` | `0.044954 / +0.001653` | `13.828 / 13.0` | `0.9401` | pass |
| boundary `1.2 s` | `0.015294` | `+0.000055` | `0.042875 / -0.004359` | `16.453 / 16.344` | `0.9934` | fail: sine `< 0.044` |

Both had zero falls, full bilateral load, zero touchdowns, and safe support.
The boundary near miss is nevertheless decisive. The child is rejected and
MUST NOT be resumed:

```text
evaluation/stage71be_t0a_amp0055_minassist_model68_teacherfree_nominal64x20s.json
SHA-256 461a2f3dfd38c1dbd4f3a174daad0b2375a81f6b6be8da0d5d4c3cfe1c1b2581

evaluation/stage71be_t0a_amp0055_minassist_model68_teacherfree_boundary1p2_64x20s.json
SHA-256 de97515006414fc87daf99eace67eec2743d9f11ecbdf2b73da7e26cf2f3e78d

evaluation/stage71be_t0a_amp0055_minassist_model68_boundary_rejection.json
SHA-256 0720a809bb3a3f7f05cacc78735f947d20e59ed590a1db9e98637510fdb98436
```

A fresh retry from immutable model 67 changes only the maximum observed-action
trust cap from `0.001` to `0.002`. The same minimum-effective teacher,
learning rate, adapter scope, standing preservation, bias freeze, and
interface bounds remain unchanged:

```text
evaluation/stage71be_t0a_amp0055_model67_min_assist_acquisition_retry2_authorization.json
SHA-256 12453e06cc79f232172485ef53273e614e68b0176d6f00471424ebee65024f7c
```

The first execution under this authorization lost distributed ranks 1 and 2
before any optimizer update or checkpoint was emitted. Rank 0 was stopped
after it remained at synchronization. The run is an infrastructure abort, not
model evidence, and the authorization remains unconsumed:

```text
evaluation/stage71be_t0a_amp0055_minassist_retry2_infrastructure_abort.json
SHA-256 8251c0d7213486c68e1b8c44cf3f614bceedb816ef2dbe523039e6cdf87c1fb8
```

The clean retry produced:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_05-12-09_stage71be_t0a_amp0055_minassist_trust002_retry2b_model68_3gpu/model_68.pt
SHA-256 0ab319a5bdc23a0bc1bd2fa1da428bc2751d67d2a8ee671d614bc40158479ca3
```

It retained `0.699136` of the proposed update, reduced acquisition MSE
`0.00202998 → 0.00200183`, preserved the standing batch exactly, and changed
only the authorized 112 adapter weights. The maximum adapter parameter delta
was `0.000558978`:

```text
evaluation/stage71be_t0a_amp0055_retry2b_model68_interface_audit.json
SHA-256 7fa48103d6f94f3c025af477a6da392895c1f6ac998b8f6672730433f1ede642
```

The teacher-free nominal gate again passed, but the boundary sinusoid reached
only `0.0431432`, still below `0.044`:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | L/R ratio | Result |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.015057` | `-0.001004` | `0.045345 / +0.002089` | `13.797 / 13.0` | `0.9422` | pass |
| boundary `1.2 s` | `0.015151` | `-0.000034` | `0.043143 / -0.004222` | `16.484 / 16.297` | `0.9886` | fail: sine `< 0.044` |

The second candidate is safe and more symmetric, but the immutable gate still
rejects it. It MUST NOT be resumed:

```text
evaluation/stage71be_t0a_amp0055_retry2b_model68_teacherfree_nominal64x20s.json
SHA-256 9e6a57da9ef8c29f1b76d1d4befe2ebecaca3e228bba4d701e8b61c455d36703

evaluation/stage71be_t0a_amp0055_retry2b_model68_teacherfree_boundary1p2_64x20s.json
SHA-256 b5472f251ade7caa51770193571d3e01a1617e86512079a126f405b2363ada19

evaluation/stage71be_t0a_amp0055_retry2b_model68_boundary_rejection.json
SHA-256 254e023daabb8364f760e8a9d2d36f63a004133d7cd9bea18bf630da8bb2950c
```

Rather than widening the action update again, the next bounded task bin is
amplitude `0.05375`, halfway between the passing `0.05` capability and the
failed `0.055` target. It again starts from immutable model 67.

### Rehabilitation-graded amplitude 0.05375

Following the rehabilitation-derived directive in
`19_HUMAN_REHAB_INSPIRED_MOBILITY_CURRICULUM.md`, only transfer amplitude was
changed. The plant, loaded reset, observation/action contract, target periods,
teacher direction, and deterministic gates remained fixed.

Teacher-free short screening showed that immutable model 67 already clears
the nominal harmonic at amplitude `0.05375`, while the boundary cadence misses
the declared `0.043` sine threshold by `0.000342`:

| Gate | Support error | Bias | Sine / cosine | Falls |
|---|---:|---:|---:|---:|
| nominal `1.5 s` | `0.012598` | `+0.001243` | `0.044192 / +0.001685` | `0` |
| boundary `1.2 s` | `0.012810` | `+0.001946` | `0.042658 / -0.003779` | `0` |

Both screens retained full bilateral load and more than `0.111 m` minimum CoM
support margin:

```text
evaluation/stage71be_t0a_model67_amp005375_teacherfree_nominal_screen8x8s.json
SHA-256 1cadf5f6e987566df861ce346abb2314ef286d0788768648d2f486a69237e748

evaluation/stage71be_t0a_model67_amp005375_teacherfree_boundary1p2_screen8x8s.json
SHA-256 f574f37f9b784f50dbce6fa79f8b267621884b33d1959a2499722375e08989b8
```

The previously selected minimum-effective acquisition teacher—direction
`0.30`, bias scale `0.50`, action scale `0.60`—cleared the short harmonic and
safety screens at both cadences:

| Gate | Support error | Bias | Sine / cosine | Falls |
|---|---:|---:|---:|---:|
| nominal `1.5 s` | `0.016889` | `+0.008089` | `0.050891 / +0.006063` | `0` |
| boundary `1.2 s` | `0.017427` | `+0.009911` | `0.046000 / +0.000068` | `0` |

```text
evaluation/stage71be_t0a_model67_amp005375_d030_b050_s060_nominal_screen8x8s.json
SHA-256 0404ce29a87528d023e1ce402292c108ee905236e8f8d6fab325009476e4076d

evaluation/stage71be_t0a_model67_amp005375_d030_b050_s060_boundary1p2_screen8x8s.json
SHA-256 6ce8b5ef1bfb92136f1fd138b47cbe3102b6387ca5892dc267ed0b9e85d242a1
```

These short runs authorize only full acquisition auditing. They do not
authorize an optimizer update or promotion. The 64-environment, 20-second
nominal and boundary acquisition gates are now required.

Both full acquisition audits passed:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | L/R ratio |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.018351` | `+0.006821` | `0.050928 / +0.004614` | `14.0 / 13.0` | `0.9286` |
| boundary `1.2 s` | `0.019191` | `+0.008043` | `0.046795 / -0.000347` | `17.016 / 16.063` | `0.9440` |

Both populations had zero falls, full bilateral load, zero touchdowns, zero
reset-relative CoM-height drop, and more than `0.110 m` minimum CoM support
margin:

```text
evaluation/stage71be_t0a_model67_amp005375_d030_b050_s060_acquisition_nominal64x20s.json
SHA-256 6417f14d0a87390cbd572c6f8628fd89a32b12536ef62f95bb4e3660e2ad4f51

evaluation/stage71be_t0a_model67_amp005375_d030_b050_s060_acquisition_boundary1p2_64x20s.json
SHA-256 50bed1d14969aadf08ac5b733eae794202dae3ecc2b81268c5b1498dcf07a367
```

Exactly one fresh adapter update from immutable model 67 is authorized. It
uses the already-tested trust-`0.002` cap, freezes actor core, normalizer,
distribution, and adapter bias, and permits only the same eight appended
columns. Both rejected amplitude-`0.055` children are bound as negative
evidence and MUST NOT be resumed:

```text
evaluation/stage71be_t0a_amp005375_model67_min_assist_acquisition_authorization.json
SHA-256 a409787b097f9aa8087d0b25d9006f77327b6acc69024edc85686bf8ddaa2cd5
```

The authorization passed the training-script interface preflight. Emission of
a child remains acquisition evidence only; promotion still requires an
interface audit and teacher-free nominal, boundary, standing-retention, and
real MANUAL gates.

The authorized three-A100 update emitted:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_05-40-29_stage71be_t0a_amp005375_minassist_trust002_model68_3gpu/model_68.pt
SHA-256 cace6bb9fc636b57e67d16267d0fd745e4bf38dd7de0d8ffede6d8e50f1d5116
```

Its bounded fit telemetry was:

- acquisition MSE `0.002030493 → 0.002003291`;
- standing-preservation MSE exactly unchanged at `2.61838795e-5`;
- proposed observed-action delta `0.002956437`;
- realized trust scale `0.676490`;
- maximum adapter parameter delta `0.000540870`; and
- clipped target fraction `2.6688%`.

The interface audit confirms that only the 112 authorized weights changed.
Actor core, normalizer, exploration distribution, and adapter bias remained
bit-identical to model 67:

```text
evaluation/stage71be_t0a_amp005375_model68_interface_audit.json
SHA-256 7d312bc3274f93911807effd7388a6ec38d1466d9121ba5e1fcb7e0c1d7e6586
```

Teacher-free nominal passed, but the boundary audit missed one fixed gate:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | L/R ratio | Result |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.014832` | `-0.000770` | `0.045027 / +0.002272` | `13.969 / 13.0` | `0.9306` | pass |
| boundary `1.2 s` | `0.014764` | `+0.000031` | `0.042821 / -0.003595` | `16.656 / 16.656` | `1.0000` | fail: sine `< 0.043` |

Both populations had zero falls, full bilateral load, zero touchdowns, and
safe support. The boundary miss of `0.000179144` is nevertheless decisive.
The child is rejected and MUST NOT be resumed:

```text
evaluation/stage71be_t0a_amp005375_model68_teacherfree_nominal64x20s.json
SHA-256 9638ee5caf77cd510ce15142023b983f9a1714953dc4f8e151d62e658bacb8fc

evaluation/stage71be_t0a_amp005375_model68_teacherfree_boundary1p2_64x20s.json
SHA-256 7c1258fcf833d9331661702d3d5eb793fd9ee027cf9c80a1e0948273bf0fcbd3

evaluation/stage71be_t0a_amp005375_model68_boundary_rejection.json
SHA-256 fc595b257cb1ebef9474c748fff601d7f78b24dac1ff6c6ba55279748273eff4
```

The rehabilitation-style next response is not to resume the rejected child.
Restart from immutable model 67, hold amplitude `0.05375` and every mechanical
and evaluation interface fixed, and separately audit the next stronger
acquisition cue. Only assistance changes.

### Same-bin cue escalation after failed transfer

The scale-`0.60` cue produced safe acquisition but did not transfer strongly
enough at the boundary cadence. Cue scale was therefore treated as the one
graded challenge axis. Scale `0.80` was safe and ample, but scale `0.70` was
inserted before selection to retain the minimum-assistance principle:

| Cue scale | Gate | Support error | Bias | Sine / cosine | Falls |
|---:|---|---:|---:|---:|---:|
| `0.70` | nominal `1.5 s` | `0.017223` | `+0.006820` | `0.055568 / +0.005381` | `0` |
| `0.70` | boundary `1.2 s` | `0.017794` | `+0.009374` | `0.049529 / -0.000682` | `0` |
| `0.80` | nominal `1.5 s` | `0.018104` | `+0.006363` | `0.056524 / +0.005714` | `0` |
| `0.80` | boundary `1.2 s` | `0.017985` | `+0.008609` | `0.053468 / -0.000572` | `0` |

All four screens retained full bilateral load and more than `0.110 m` minimum
CoM support margin. Scale `0.70` is selected; `0.80` is unnecessary:

```text
evaluation/stage71be_t0a_model67_amp005375_d030_b050_s070_nominal_screen8x8s.json
SHA-256 a43b53bf36a947313598638b24da473516212baa86a2114292229447b67b1bf3

evaluation/stage71be_t0a_model67_amp005375_d030_b050_s070_boundary1p2_screen8x8s.json
SHA-256 98f3bdfe901fb7fd426a567e161c9497929a88ab05ef74dd037f402e36a5a8b4

evaluation/stage71be_t0a_model67_amp005375_d030_b050_s080_nominal_screen8x8s.json
SHA-256 8424543ff676249e774c58c67de21945da9a39a0334d741c8fa35e0dec04606d

evaluation/stage71be_t0a_model67_amp005375_d030_b050_s080_boundary1p2_screen8x8s.json
SHA-256 4d510c189db81cbed2b797935dda933b096df37c102ce148b23121b0c0d04462
```

Short screens authorize only the full scale-`0.70` acquisition audits.

Both full scale-`0.70` acquisition audits passed:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | L/R ratio |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.018925` | `+0.005567` | `0.054279 / +0.004412` | `14.0 / 13.0` | `0.9286` |
| boundary `1.2 s` | `0.019575` | `+0.007784` | `0.050564 / -0.000369` | `17.063 / 16.203` | `0.9496` |

Both populations had zero falls, full bilateral load, zero touchdowns, safe
root travel, and more than `0.110 m` minimum CoM support margin:

```text
evaluation/stage71be_t0a_model67_amp005375_d030_b050_s070_acquisition_nominal64x20s.json
SHA-256 2e8c887f6caaa9464549a760b3709d422b685c71ad3cbd8483af5e53820de483

evaluation/stage71be_t0a_model67_amp005375_d030_b050_s070_acquisition_boundary1p2_64x20s.json
SHA-256 8d3e9d81e7ebd8717190846a36874f7e1a1cb18d67c4fb795831afb56034c600
```

The aid-strength comparison implements the rehabilitation-derived
assist-as-needed rule in
`19_HUMAN_REHAB_INSPIRED_MOBILITY_CURRICULUM.md`: target amplitude, target
periods, plant, loaded reset, trainable columns, optimizer fit, and trust cap
remain fixed; only the acquisition reference scale changed from `0.60` to
`0.70`. Scale `0.80` remains unused.

Exactly one fresh scale-`0.70`, trust-`0.002` adapter update from immutable
model 67 is authorized. The previous scale-`0.60` child and both rejected
amplitude-`0.055` children are bound as negative evidence and MUST NOT be
resumed:

```text
evaluation/stage71be_t0a_amp005375_model67_s070_acquisition_retry2_authorization.json
SHA-256 1bfe512398c4cc09866a9cdcc32253e0068a594c9669cfa3e51c0f2bcda064d8
```

The authorization passed the training-script interface preflight. The update
uses three A100 ranks and the unique run
`stage71be_t0a_amp005375_s070_trust002_retry2_model68_3gpu`. Any emitted child
is acquisition evidence only. Promotion still requires an exact interface
audit plus teacher-free nominal, boundary, standing-retention, and real MANUAL
gates.

The authorized update emitted:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_06-10-54_stage71be_t0a_amp005375_s070_trust002_retry2_model68_3gpu/model_68.pt
SHA-256 17dfe7130dc999ef1dcf47fa43f2a7c3d72481d4fb856768c50bf44cbff2d5dc
```

Its bounded fit telemetry was:

- acquisition MSE `0.002565617 → 0.002534335`;
- standing-preservation MSE exactly unchanged at `2.61838795e-5`;
- proposed observed-action delta `0.002885166`;
- realized trust scale `0.693201`;
- maximum adapter parameter delta `0.000554207`; and
- clipped target fraction `2.8450%`.

The interface audit found exactly the authorized 112 changed weights in
columns `[93, 94, 95, 96, 97, 99, 106, 107]`. Actor core, normalizer,
exploration distribution, and adapter bias remained bit-identical to model 67:

```text
evaluation/stage71be_t0a_amp005375_s070_model68_interface_audit.json
SHA-256 7020eab48875149e0279ae61fae0ed3c984a78fea9d54371207672718551ec53
```

Teacher-free nominal passed; boundary again failed only the fixed support
harmonic:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | L/R ratio | Result |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.014787` | `-0.000672` | `0.044699 / +0.002133` | `13.938 / 13.0` | `0.9327` | pass |
| boundary `1.2 s` | `0.014891` | `+0.000166` | `0.042788 / -0.003717` | `16.703 / 16.547` | `0.9906` | fail: sine `< 0.043` |

Both populations had zero falls, full bilateral load, zero touchdowns, and
more than `0.111 m` minimum CoM support margin. The boundary miss of
`0.000212117` is decisive. The standing-retention audit was terminated after
this result because it could not reverse rejection and was contending with the
active viewer for GPU 0:

```text
evaluation/stage71be_t0a_amp005375_s070_model68_teacherfree_nominal64x20s.json
SHA-256 14fe291fb22fce31d78eb9584c2707e3a1d422e7990cabcd6734ff207ea5afe3

evaluation/stage71be_t0a_amp005375_s070_model68_teacherfree_boundary1p2_64x20s.json
SHA-256 308d67514ae9872929243d839d69f95502acc09c4617e0c31ad4ac4866df7163

evaluation/stage71be_t0a_amp005375_s070_model68_boundary_rejection.json
SHA-256 a3761f8321c83a8c6256c8dd9453d31f83dd1b66d7aca4d83210c4b0df35c088
```

The child MUST NOT be resumed. Raising only acquisition cue scale did not
improve assistance-off transfer because the scale-`0.60` and scale-`0.70`
fits were both bound by the same observed-action trust cap. The next fresh
model-67 experiment therefore retains scale `0.70` and changes only the
observed-action update budget.

### Trust-0.003 retry: verified amplitude-0.05375 intermediate anchor

The next experiment restarted from immutable, passing model 67. It did not
resume either rejected model-68 child. Target amplitude, acquisition cue,
plant, reset, observation interface, trainable columns, and fit dataset
remained fixed; only the observed-action trust limit changed from `0.002` to
`0.003`:

```text
evaluation/stage71be_t0a_amp005375_model67_s070_trust003_retry3_authorization.json
SHA-256 4b7c8ad0dd787593862a51eb99feae7b87fc20f977eda719f243698bd409719c
```

The authorization emitted exactly one three-A100 child:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_06-28-41_stage71be_t0a_amp005375_s070_trust003_retry3_model68_3gpu/model_68.pt
SHA-256 e3d8c5fc2196c84f2dd31677834d1b0ed5d51cdd4426d76e56b5dd360dfeb832
```

Its bounded fit telemetry was:

- acquisition MSE `0.002565617 → 0.002520654`;
- standing-preservation MSE exactly unchanged at `2.61838795e-5`;
- proposed and realized observed-action delta `0.002885166`;
- realized trust scale `1.0`;
- maximum adapter parameter delta `0.000799490`; and
- clipped target fraction `2.8450%`.

The interface audit found exactly 112 changed weights in the authorized
columns `[93, 94, 95, 96, 97, 99, 106, 107]`. Actor core, normalizer,
exploration distribution, and adapter bias remained bit-identical:

```text
evaluation/stage71be_t0a_amp005375_s070_trust003_model68_interface_audit.json
SHA-256 775c14c16167e42553b5ea66344cd827dd912523e47a6b9509ced025a12c6ccd
```

All three full teacher-free deterministic gates passed:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | L/R ratio | Falls |
|---|---:|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.014819` | `-0.000793` | `0.045228 / +0.002809` | `13.938 / 13.0` | `0.9327` | `0` |
| boundary `1.2 s` | `0.014811` | `+0.000014` | `0.043079 / -0.003792` | `16.719 / 16.375` | `0.9794` | `0` |
| standing retention | — | — | — | — | — | `0` |

The two transfer populations retained full bilateral load and more than
`0.111 m` minimum CoM support margin. The standing population retained strict
upper-torso orientation, only `0.001181 m` maximum root travel, and
`0.111189 m` minimum CoM support margin. The boundary harmonic exceeds its
fixed `0.043` threshold by only `0.00007943`; this is a legitimate pass but
not broad robustness.

```text
evaluation/stage71be_t0a_amp005375_s070_trust003_model68_teacherfree_nominal64x20s.json
SHA-256 273d8abb0eaf11b0204cc5ab9568baee6865dee095c9090c9d8b00a380d16a29

evaluation/stage71be_t0a_amp005375_s070_trust003_model68_teacherfree_boundary1p2_64x20s.json
SHA-256 9a7662777c0bddf9edb2937c9239cda8ef966cef031b6d903f2f7b921a87cf45

evaluation/stage71be_t0a_amp005375_s070_trust003_model68_teacherfree_standing64x20s.json
SHA-256 243b61919b0cdb27fd236036d38e450c6f94bd2d773eb19cde034b7a32e71488
```

The exact SHA-bound checkpoint was then loaded through the pinned real MANUAL
path. It held zero command with both feet clear and loaded, no knee fold,
overlap, drift, or fall. Four one-second forward/backward/left/right velocity
probes of approximately `0.0435 m/s`, separated by zero-command recovery,
also returned to the upright band:

```text
evaluation/stage71be_t0a_amp005375_s070_trust003_model68_manual_review.json
SHA-256 658772b4d841fd27846d1a4094f672bdc95f92b97265d22c5e6dcd7f561e6e38
```

This satisfies the rehabilitation-derived assistance-off transfer rule in
`19_HUMAN_REHAB_INSPIRED_MOBILITY_CURRICULUM.md`. The artifact is recorded as
a verified intermediate amplitude anchor:

```text
evaluation/stage71be_t0a_amp005375_s070_trust003_model68_intermediate_anchor.json
SHA-256 426bfede589bd0c282dd770f1451bffce3660cd2cdfb553cbc6f0a2a18d270f1
```

It is not a certified `0.10` or `0.15` T0a bin and does not authorize T0b,
crouch, swing, pushes, or terrain. The next experiment may use this exact
passing child only for one graded amplitude increase, with the boundary
harmonic treated as the narrowest retained margin.

### Next graded target: amplitude 0.055

The verified model-68 anchor was screened teacher-free at amplitude `0.055`.
This changes only the reciprocal support target:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | Safety |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.012687` | `+0.000228` | `0.047306 / +0.002526` | `6.0 / 5.0` | zero falls, full bilateral load |
| boundary `1.2 s` | `0.012741` | `+0.000868` | `0.043701 / -0.004479` | `6.625 / 6.5` | zero falls, full bilateral load |

The eight-second horizon is too short for the full ten-milestone gate. The
nominal harmonic clears its amplitude-scaled `0.044` threshold; the boundary
harmonic misses by `0.000298612`. Both screens retain more than `0.111 m`
minimum CoM support margin:

```text
evaluation/stage71be_t0a_trust003_model68_amp0055_teacherfree_nominal_screen8x8s.json
SHA-256 ce8b1fb0f607e87740c57ec7c3e52ca1eae63514c684863b50108fc6ef1172a8

evaluation/stage71be_t0a_trust003_model68_amp0055_teacherfree_boundary1p2_screen8x8s.json
SHA-256 9f46fb5fed3fc83b19f828004e8ebd7e6ef19bbb636493b549ddeb25070eebed
```

This is an acquisition deficit, not a safety failure of the `0.05375` anchor.
Because the parent adapter changed, model 67's physics sensitivity direction
is not reused. Fresh nominal and boundary action-sensitivity grids are
required and must bind the exact model-68 SHA before assistance selection.

### Amplitude 0.055: verified intermediate model-69 anchor

Fresh action-sensitivity evidence bound to the exact passing model-68
checkpoint selected bounded direction `010`:

```text
evaluation/stage71be_t0a_trust003_model68_amp0055_bounded_direction010_a0p10.json
SHA-256 b1a2f9ec3b28d266c58cb84eaedd88c368948453fffbfd84e5b832f7f8e4de05
```

The smallest tested acquisition reference that yielded valid reciprocal
practice used scale `0.10`, zero action bias, and zero phase lead. Both fixed
64-environment, 20-second acquisition populations had zero falls, full
bilateral load, safe support margins, and clean reciprocal milestones:

| Gate | Support error | Bias | Sine / cosine | L/R milestones |
|---|---:|---:|---:|---:|
| nominal `1.5 s` | `0.014865` | `-0.002536` | `0.046953 / +0.001379` | `13.938 / 13.000` |
| boundary `1.2 s` | `0.014623` | `-0.001036` | `0.045428 / -0.005900` | `16.922 / 16.531` |

```text
evaluation/stage71be_t0a_trust003_model68_amp0055_ref010_final_s010_b000_lead000_acquisition_nominal64x20s.json
SHA-256 18f19507df025a95b22a24f3e28926d37d047267f11213ceee35c6984b6159d7

evaluation/stage71be_t0a_trust003_model68_amp0055_ref010_final_s010_b000_lead000_acquisition_boundary1p2_64x20s.json
SHA-256 2b852d82a1b180725a3e93609ec4c4f3019d930aac332c7cab6ebc7cc87e8cce
```

One isolated-adapter update was authorized at observed-action trust `0.001`:

```text
evaluation/stage71be_t0a_amp0055_model68_ref010_trust001_authorization.json
SHA-256 2b0528feb8842b6257a19f02090d4b771e0a6ffc5c845ff3bd08a6f8e69cb01f
```

The first launch stopped before creating a child because the runtime validator
accepted only the original certified `0.05` promotion schema. The preflight
had already accepted a bounded intermediate anchor, so the two validators
disagreed. The runtime and launcher now both accept the intermediate-anchor
schema only after recursively checking its exact checkpoint, certified
lineage, prior authorization, interface audit, full teacher-free evaluations,
and real MANUAL review. The certified-parent path remains unchanged.

The corrected launch emitted exactly one three-A100 child:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_07-31-32_stage71be_t0a_amp0055_ref010_trust001_model69_3gpu/model_69.pt
SHA-256 b6540c1718310b1bd7caa6d6c86f47d6450858f54b0c2deea919110ac3123ea0
```

Its fit reduced acquisition MSE from `4.92848e-5` to `4.82967e-5`, while
standing-preservation MSE remained exactly `2.61839e-5`. The proposed
observed-action delta was `0.00264495`; the update was scaled to
`0.378079` to realize the authorized `0.001` trust bound. Exactly 112 adapter
weights changed in columns `[93, 94, 95, 96, 97, 99, 106, 107]`; actor core,
actor normalizer, exploration distribution, and adapter bias remained
bit-identical to model 68:

```text
evaluation/stage71be_t0a_amp0055_model68_ref010_trust001_model69_interface_audit.json
SHA-256 e8c29e58526ab8e718d74b2ec31080f2b0df07f827b4fc1ec356bdb90a36171b
```

All fixed teacher-free gates passed:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | Falls |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.014938` | `-0.002447` | `0.047392 / +0.002430` | `13.969 / 13.000` | `0` |
| boundary `1.2 s` | `0.014900` | `-0.001295` | `0.044961 / -0.004439` | `16.703 / 16.688` | `0` |
| standing retention | — | — | — | — | `0` |

The transfer gates retained full bilateral load, no touchdowns, more than
`0.1109 m` minimum CoM support margin, and less than `0.0041 m` maximum root
travel. Standing retained strict corrected-upper-torso orientation,
`0.001181 m` maximum root travel, and `0.111189 m` minimum CoM margin:

```text
evaluation/stage71be_t0a_amp0055_model68_ref010_trust001_model69_teacherfree_nominal64x20s.json
SHA-256 9b7eae178c265d06b2cb7a70ebcfe0fdbeb260de48b82c05dcc2f22f9e9bf16a

evaluation/stage71be_t0a_amp0055_model68_ref010_trust001_model69_teacherfree_boundary1p2_64x20s.json
SHA-256 d67d58586f3fdea4312f1e7516c56f812c0355324d3aa32d9a87ab52b13d3885

evaluation/stage71be_t0a_amp0055_model68_ref010_trust001_model69_teacherfree_standing64x20s.json
SHA-256 41337bce6017a3085bf4b343b993961ec9cb41dc0efe354d2a3def34c74af7ac
```

The exact child then passed the pinned real MANUAL path: more than 20 seconds
at zero command and one-second `±0.043478 m/s` forward, backward, left, and
right velocity probes, each followed by zero-command recovery. No fall, knee
fold, foot overlap, loss of bilateral load, or persistent drift was observed:

```text
evaluation/stage71be_t0a_amp0055_model68_ref010_trust001_model69_manual_review.json
SHA-256 649d8eaad608280017b6a023c64ae5e715878f96238106b12775ed2f5a568dbe
```

The checkpoint is therefore preserved as the next bounded same-lineage
acquisition anchor:

```text
evaluation/stage71be_t0a_amp0055_model68_ref010_trust001_model69_intermediate_anchor.json
SHA-256 b041cb8d8ae961f2ec620ec5217fd17fd957ac39de2d756402a15aeb14140bc8
```

It remains an intermediate reciprocal-transfer artifact. It does not
authorize foot release, crouch, swing, pushes, terrain, or a claim that the
`0.10`/`0.15` T0a bin has converged.

### Amplitude 0.0575: verified intermediate model-70 anchor

The model-69 anchor generalized safely to a short amplitude-`0.05625` screen.
Both teacher-free cadence screens retained zero falls, full bilateral load,
more than `0.111 m` minimum CoM margin, and harmonics above the
amplitude-scaled requirement. Their complete gate remained false solely
because an eight-second screen cannot collect the required ten milestones per
side; this was not misclassified as a failure or promotion.

The next acquisition target changed only the support-amplitude axis to
`0.0575`. Fresh model-69-bound nominal, boundary, and static
action-sensitivity populations completed 60 ten-second episodes each, with
zero falls, no non-finite metrics, and all 15 baseline/mirrored action modes:

```text
evaluation/stage71be_t0a_model69_amp00575_dynamic_sensitivity_a0p10_nominal60x10s.json
SHA-256 4d18c44cc9cb6eec91609fe000e5aeef079f2de3cd62f1c3d03a97632686bae5

evaluation/stage71be_t0a_model69_amp00575_dynamic_sensitivity_a0p10_boundary60x10s.json
SHA-256 bff86e65ba4a49d3078d12a3de9e611b91c49f10504621f8e774b7f29b9d2543

evaluation/stage71be_t0a_model69_amp00575_static_sensitivity_a0p10_60x10s.json
SHA-256 531ea8ab018873b9b9eedc49e35239c61658e92a1310f7391366a8152fbe4977
```

The bounded minimum-norm solve predicted a `+0.010` support-sine response at
both target periods while remaining inside all declared torso, support-cosine,
sagittal-COM, and raw-action budgets:

```text
evaluation/stage71be_t0a_model69_amp00575_bounded_direction010_a0p10.json
SHA-256 51e115105885dec833a01022dc7cdad8eaa7b21561a16133dd559d69871ad0b8
```

The minimum tested acquisition scale `0.10`, with zero bias and phase lead,
passed both full acquisition populations:

| Gate | Support error | Bias | Sine / cosine | L/R milestones |
|---|---:|---:|---:|---:|
| nominal `1.5 s` | `0.016040` | `-0.004581` | `0.048733 / +0.000993` | `13.813 / 13.000` |
| boundary `1.2 s` | `0.014947` | `-0.002420` | `0.047668 / -0.007197` | `16.797 / 16.469` |

Both had zero falls, full bilateral load, no touchdown leakage, safe root
travel, and more than `0.1108 m` minimum CoM margin:

```text
evaluation/stage71be_t0a_model69_amp00575_ref010_s010_b000_lead000_acquisition_nominal64x20s.json
SHA-256 87a736ccdfff1875a751d1eb4d8edb6084bddb5db7d6f9d5cb48247681d08c6e

evaluation/stage71be_t0a_model69_amp00575_ref010_s010_b000_lead000_acquisition_boundary1p2_64x20s.json
SHA-256 15983b635be2566d0d35cdcbb610973d15b78bc9e576843925db3abb12dcbfb6
```

Exactly one trust-`0.001` update passed recursive lineage preflight:

```text
evaluation/stage71be_t0a_amp00575_model69_ref010_trust001_authorization.json
SHA-256 a0d6593e7b915c073bbc0162f5dcd5ec4a98de782df178fa987404e837d7b5b1
```

All three A100 ranks emitted one child:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_08-26-48_stage71be_t0a_amp00575_ref010_trust001_model70_3gpu/model_70.pt
SHA-256 8f79ad5b998ab102d52208bc409cd36ff62dd4dfdb0b29ab8195ed325ee8eb10
```

Its acquisition fit improved from `5.15080e-5` to `5.05872e-5`; the standing
preservation loss remained exactly `2.61839e-5`. The proposed observed-action
delta `0.00263156` was scaled by `0.380003` to the `0.001` trust bound. The
interface audit found exactly 112 changes in columns
`[93, 94, 95, 96, 97, 99, 106, 107]`; actor core, actor normalizer,
exploration distribution, and adapter bias remained bit-identical:

```text
evaluation/stage71be_t0a_amp00575_model69_ref010_trust001_model70_interface_audit.json
SHA-256 f544c8ff12b48178d063355ece4ba68227c915c21b8550bb5e0454adfe6e2729
```

All full teacher-free gates passed:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | Falls |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.015612` | `-0.004153` | `0.049293 / +0.001732` | `13.844 / 13.000` | `0` |
| boundary `1.2 s` | `0.015395` | `-0.002811` | `0.047275 / -0.005658` | `16.609 / 16.531` | `0` |
| strict standing | — | — | — | — | `0` |

The transfer threshold was `0.046`. Standing retained only `0.001181 m`
maximum root travel, `0.111189 m` minimum CoM margin, strict corrected
upper-torso orientation, full contact, and parent economy:

```text
evaluation/stage71be_t0a_amp00575_model69_ref010_trust001_model70_teacherfree_nominal64x20s.json
SHA-256 76063193987a1426ef39f364a16f0a4cf79517e5be9b32aaa4e5d81c05d48095

evaluation/stage71be_t0a_amp00575_model69_ref010_trust001_model70_teacherfree_boundary1p2_64x20s.json
SHA-256 b473702e90c46c260530a02c72057be869d4fbaea1eba3c4344cd644d2ba8185

evaluation/stage71be_t0a_amp00575_model69_ref010_trust001_model70_teacherfree_standing64x20s.json
SHA-256 0fd503e3ebba1dd51057eb74bb2557685d3ceb7b894f085cad4f47969314cea3
```

The first MANUAL launches exposed a viewer-control defect: the window's bare
`q` binding closed it immediately when a normal `q` key event arrived after
focus transfer. `dropbear_live_window.py` now uses `Ctrl+Q`, Escape, or the
window close button, logs its close reason, and reads frame bytes with
unbuffered `os.read` so shutdown cannot deadlock Python's buffered stdin.

After that fix, the exact model-70 SHA held cleanly and passed the same four
bounded joystick probes as its parent:

```text
evaluation/stage71be_t0a_amp00575_model69_ref010_trust001_model70_manual_review.json
SHA-256 c660ee2d36051ce83a2dbed969d18b3e6e76b1474c31e2f359e2ad4428b71b36
```

The checkpoint is preserved as the next bounded same-lineage anchor:

```text
evaluation/stage71be_t0a_amp00575_model69_ref010_trust001_model70_intermediate_anchor.json
SHA-256 ce15453adf4ae29d6a298d44ce726144ac00d6e3773cc420f6f6987217f6b23c
```

It still does not authorize T0b, crouch, swing, pushes, or terrain.

### Model 70: natural amplitude-0.060 retention and amplitude-0.0625 acquisition

Before changing model 70, its unassisted capability was evaluated at support
amplitude `0.060`. Both full teacher-free populations passed, so no
amplitude-`0.060` weight update was made:

| Gate | Support error | Bias | Sine / cosine | L/R milestones |
|---|---:|---:|---:|---:|
| nominal `1.5 s` | `0.016600` | `-0.005031` | `0.049786 / +0.001394` | `13.328 / 13.000` |
| boundary `1.2 s` | `0.015854` | `-0.003352` | `0.048433 / -0.006248` | `16.297 / 16.484` |

Both populations had zero falls and full bilateral load:

```text
evaluation/stage71be_t0a_model70_amp006_teacherfree_nominal64x20s.json
SHA-256 8bc755a4816a72ecaa31afb9d6e12260faeaa7f45961a92818cbfc5c843448e5

evaluation/stage71be_t0a_model70_amp006_teacherfree_boundary1p2_64x20s.json
SHA-256 6a5bf266280f05a4bcac98184643b7954cd167247801d0d45cdceef663a4e318
```

The next single-axis target is amplitude `0.0625`. Fresh nominal, boundary,
and static sensitivity evaluations were bound to the exact model-70 SHA. The
bounded direction predicts `+0.010` support sine at both periods without
exceeding the declared torso, support-cosine, sagittal-COM, or action budgets:

```text
evaluation/stage71be_t0a_model70_amp00625_dynamic_sensitivity_a0p10_nominal60x10s.json
SHA-256 e4075a8bb53cf92132c1d57988e3c11f28561e06b9bb39d190544b51b88a3f20

evaluation/stage71be_t0a_model70_amp00625_dynamic_sensitivity_a0p10_boundary60x10s.json
SHA-256 62762d3dddecc959e6d0102652b4c9d250e6608ef090ba575d03fb2e8b0c3edd

evaluation/stage71be_t0a_model70_amp00625_static_sensitivity_a0p10_60x10s.json
SHA-256 f8c42efb3df5125cc18f7ea8d79803a2a20342e886425ca7aed2c6bc9f83b72f

evaluation/stage71be_t0a_model70_amp00625_bounded_direction010_a0p10.json
SHA-256 e0f6993fd7916711ea60ad2a6d9b34631d307ffe6a03592c9fc861a878d68d1b
```

Assistance scale `0.18` was the first long-form candidate. Its nominal
population passed all acquisition metrics, but its boundary support sine was
`0.049908888` against the required `0.050000000`. This deficit of
`0.000091112` is a real gate failure; successful process exit only meant that
evaluation completed:

| Scale | Gate | Support error | Sine / cosine | L/R ratio | Acquisition |
|---:|---|---:|---:|---:|---|
| `0.18` | nominal `1.5 s` | `0.019226` | `0.052256 / -0.002393` | `0.9952` | pass |
| `0.18` | boundary `1.2 s` | `0.017893` | `0.049909 / -0.010399` | `0.9894` | **fail** |

```text
evaluation/stage71be_t0a_model70_amp00625_ref010_s018_b000_lead000_acquisition_nominal64x20s.json
SHA-256 f4b5be3736063f521a9c8be9a32fb57dfe6872eb177f58359149e1d0ece73762

evaluation/stage71be_t0a_model70_amp00625_ref010_s018_b000_lead000_acquisition_boundary1p2_64x20s.json
SHA-256 573643439d7f50c5aa8b4dab77f86ea29fd39edd09c14833473f150ff3758f08
```

Scale `0.19` was then screened without altering the model. Its boundary sine
was still only `0.049963467`, so it was rejected before a full population.
Scale `0.20` produced `0.050171956` in the same boundary screen. Eight-second
screens cannot satisfy the ten-milestone full gate and are used only to reject
bad assistance levels:

```text
evaluation/stage71be_t0a_model70_amp00625_ref010_s019_b000_lead000_boundary_screen8x8s.json
SHA-256 bbef99b736906c6c5a989a67e7002240d88e7ab2874d5857b317a8f02dc39325

evaluation/stage71be_t0a_model70_amp00625_ref010_s020_b000_lead000_boundary_screen8x8s.json
SHA-256 87d18df4f81e6600770e8ca07831b37053a0af6ef1ca8d137dd469bf88cdf87c
```

The decisive scale-`0.20` nominal population passed, but the boundary
population again produced only `0.049909808` support sine. This was
`0.000090192` below its gate even though it had zero falls, full bilateral
load, balanced milestones, safe support margins, no touchdown leakage, and no
foot crossing. Scale `0.20` is therefore also rejected:

```text
evaluation/stage71be_t0a_model70_amp00625_ref010_s020_b000_lead000_acquisition_nominal64x20s.json
SHA-256 764876684031f5d154f381342b4bfefae79b7930acf406ae9c7415ef64d24c9a

evaluation/stage71be_t0a_model70_amp00625_ref010_s020_b000_lead000_acquisition_boundary1p2_64x20s.json
SHA-256 ed1204d66c617a41baf003d653b9358e1de0ae718dd397437878dd8750e73078
```

Because the eight-second response was not predictive of the long-horizon
boundary fit, assistance was not incremented blindly. Two 16-environment,
20-second boundary probes measured the response at scales `0.25` and `0.30`:

| Scale | Support error | Sine / cosine | L/R milestones | Safety |
|---:|---:|---:|---:|---|
| `0.25` | `0.016632` | `0.051480 / -0.011249` | `16.000 / 16.438` | zero falls, full load |
| `0.30` | `0.017602` | `0.051573 / -0.012683` | `16.625 / 16.063` | zero falls, full load |

```text
evaluation/stage71be_t0a_model70_amp00625_ref010_s025_b000_lead000_boundary_probe16x20s.json
SHA-256 2bab8e3b39c585339d99ebf84430a134bccd88de97f02e487b940b13320770c1

evaluation/stage71be_t0a_model70_amp00625_ref010_s030_b000_lead000_boundary_probe16x20s.json
SHA-256 5a346cc0b323b5683a5ff40b34dc32c6e10898b8e2bb35215ec82d0b51a60aed
```

The extra scale from `0.25` to `0.30` yielded only `0.000093` more support
sine and worse target error, so `0.30` is unnecessary assistance. Scale
`0.25` is the minimum long-horizon probe with a useful boundary margin. Its
decisive nominal and boundary `64 × 20 s` acquisition evaluations both
passed:

| Gate | Support error | Sine | L/R milestones | Falls |
|---|---:|---:|---:|---:|
| nominal `1.5 s` | `0.019839` | `0.053378` | `13.141 / 13.000` | `0` |
| boundary `1.2 s` | `0.018378` | `0.050620` | `16.516 / 16.141` | `0` |

```text
evaluation/stage71be_t0a_model70_amp00625_ref010_s025_b000_lead000_acquisition_nominal64x20s.json
SHA-256 2e66b8083e9dbeb3c6c35463ad3adaa56a4614806b418b7a4a951662a7d48caf

evaluation/stage71be_t0a_model70_amp00625_ref010_s025_b000_lead000_acquisition_boundary1p2_64x20s.json
SHA-256 f0430646100d6eaffcd393638bd982e7086b4467fcfa5caa3a50fecee1e77c33
```

Exactly one trust-`0.001` update was authorized:

```text
evaluation/stage71be_t0a_amp00625_model70_ref025_trust001_authorization.json
SHA-256 1e218c1e958ebcd64bcbd51785855e4ddff7de5db7ed58ab5bd5e4249aebf585
```

All three A100 ranks emitted one child:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_10-07-13_stage71be_t0a_amp00625_ref025_trust001_model71_3gpu/model_71.pt
SHA-256 f8bbd79f23e9859fd9dfabfa5f7bb128921607dd50269c458778ba6c25170226
```

The acquisition fit improved from `8.30008e-5` to `8.16674e-5`; standing
preservation remained exactly `2.61839e-5`. The proposed observed-action
delta `0.00290993` was scaled by `0.343651` to the `0.001` trust bound.
Exactly 112 adapter weights changed in columns
`[93, 94, 95, 96, 97, 99, 106, 107]`; actor core, actor normalizer,
exploration distribution, and adapter bias remained bit-identical:

```text
evaluation/stage71be_t0a_amp00625_model70_ref025_trust001_model71_interface_audit.json
SHA-256 99efba7452d68aad77ebbdf41fa1f96a894dd99fa3c399221f98ea33f930186d
```

All teacher-free child gates passed:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | Falls |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.017783` | `-0.006715` | `0.051187 / +0.000785` | `12.641 / 13.000` | `0` |
| boundary `1.2 s` | `0.016316` | `-0.004169` | `0.050148 / -0.007841` | `16.297 / 16.438` | `0` |
| strict standing | — | — | — | — | `0` |

```text
evaluation/stage71be_t0a_amp00625_model70_ref025_trust001_model71_teacherfree_nominal64x20s.json
SHA-256 c92c5d2d1bd1eeff00500e9278e972b7ac8915b5bebb6c54b586c12fdbd820b7

evaluation/stage71be_t0a_amp00625_model70_ref025_trust001_model71_teacherfree_boundary1p2_64x20s.json
SHA-256 3348a2eb6ae238258d4b46fde1deca18777649d5b6471a39f259403855951942

evaluation/stage71be_t0a_amp00625_model70_ref025_trust001_model71_teacherfree_standing64x20s.json
SHA-256 685e82ad329f05728c3f606f1dd2308bc3db6499d1378c434512e7e7726c5ea3
```

The pinned real MANUAL path then held for more than 20 seconds and recovered
from one-second `±0.043478 m/s` forward, backward, left, and right velocity
probes. No fall, knee fold, foot overlap, loss of bilateral load, or
persistent drift was observed:

```text
evaluation/stage71be_t0a_amp00625_model70_ref025_trust001_model71_manual_review.json
SHA-256 37a17851f1669d9fe319fb5c07025a1351e2aafcf5f1be5c9d9891df822157ab
```

The exact checkpoint is preserved as a bounded same-lineage anchor:

```text
evaluation/stage71be_t0a_amp00625_model70_ref025_trust001_model71_intermediate_anchor.json
SHA-256 6291d6b23026f2e62e6d018b42695a18e7be7065dc3b98f8c9ebc8d0e019afdc
```

This is planted bilateral transfer, not full alternate-leg support. The
minimum observed leg load share remained `0.4315` nominal and `0.4273` at the
boundary. It therefore proves neither single-leg balance nor foot flight and
does not authorize T0b, crouch, T1 unload, T2 foot raise, swing, pushes, or
terrain.

### Model 71: amplitude-0.065 boundary acquisition

The next unassisted amplitude bin was `0.065`. Both full populations remained
stable, but neither satisfied every acquisition metric:

| Gate | Support error | Sine / cosine | L/R milestones | Decision |
|---|---:|---:|---:|---|
| nominal `1.5 s` | `0.018989` | `0.051327 / +0.000143` | `10.891 / 13.000` | fail L/R ratio and sine |
| boundary `1.2 s` | `0.017202` | `0.050883 / -0.008449` | `15.234 / 16.234` | fail sine |

Both had zero falls and finite physics:

```text
evaluation/stage71be_t0a_model71_amp0065_teacherfree_nominal64x20s.json
SHA-256 2af9c4126a458c45f516fe2e82330797ef7a6746824299f30e4b0a38838358fe

evaluation/stage71be_t0a_model71_amp0065_teacherfree_boundary1p2_64x20s.json
SHA-256 3e94d6c79a9e6c1773c12e00a03ef741a90561ef39183f0619e510696dbcfadd
```

Fresh nominal, boundary, and static sensitivity grids were bound to the exact
model-71 SHA. The selected bounded direction predicts `+0.010` reciprocal
support sine at both periods, stays inside every action/torso/COM/cosine
budget, and has maximum raw action magnitude `0.00889214`:

```text
evaluation/stage71be_t0a_model71_amp0065_dynamic_sensitivity_a0p10_nominal60x10s.json
SHA-256 eb74df84ba954194d4e9df11f0616b68fec9ec4c7f525780adca3623315ca7d5

evaluation/stage71be_t0a_model71_amp0065_dynamic_sensitivity_a0p10_boundary60x10s.json
SHA-256 f02f3c0608788fb938eaa9677b2639b664f38aebfaef898ec76b12d1b4168ed9

evaluation/stage71be_t0a_model71_amp0065_static_sensitivity_a0p10_60x10s.json
SHA-256 97a006683577b288801af8277ac6173758c2efe8623322b0ec1e657253161422

evaluation/stage71be_t0a_model71_amp0065_bounded_direction010_a0p10.json
SHA-256 0c0cdfefb9b33e22cf6fbd8e23606bdd65f8bc30e02d3e82b821b54f77450cd7
```

Long-horizon boundary probes rejected scales `0.15` and `0.20`. Scale `0.25`
was the first 16-environment probe to pass and scale `0.30` also passed:

| Scale | Support error | Sine / cosine | L/R ratio | Acquisition |
|---:|---:|---:|---:|---|
| `0.15` | `0.016610` | `0.051823 / -0.010596` | `0.9102` | fail |
| `0.20` | `0.017153` | `0.051779 / -0.010959` | `0.9063` | fail |
| `0.25` | `0.017274` | `0.052583 / -0.010673` | `0.9533` | pass |
| `0.30` | `0.018242` | `0.052375 / -0.012034` | `0.9808` | pass |

The decisive scale-`0.25` `64 × 20 s` rerun passed nominal but failed the
boundary support harmonic:

| Gate | Support error | Sine / cosine | L/R ratio | Acquisition |
|---|---:|---:|---:|---|
| nominal `1.5 s` | `0.020662` | `0.054617 / -0.003600` | `0.9688` | pass |
| boundary `1.2 s` | `0.019269` | `0.051627 / -0.010792` | `0.9951` | **fail** |

```text
evaluation/stage71be_t0a_model71_amp0065_ref010_s025_b000_lead000_acquisition_nominal64x20s.json
SHA-256 e6849419fc29c4cefac5af482c2582a0a187a07682fbb7bccd6dbeab165e810a

evaluation/stage71be_t0a_model71_amp0065_ref010_s025_b000_lead000_acquisition_boundary1p2_64x20s.json
SHA-256 d0d25a7deca462db6163b822d54a25c1e7ae6fbbaf43833433a057e83097175c
```

The successful process exits only mean that evaluation completed. Scale
`0.25` is not authorization evidence, no model-72 update has been made, and
no later curriculum stage is open.

Scale `0.35` subsequently passed a 16-environment boundary screen and both
checkpoint-bound decisive populations. The direct acquisition reference was
balanced at both periods and remained planted:

| Gate | Support error | Bias | Sine / cosine | L/R ratio | Falls |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.021231` | `-0.010873` | `0.056359 / -0.005882` | `0.9796` | `0` |
| boundary `1.2 s` | `0.020110` | `-0.008633` | `0.052618 / -0.012224` | `0.9952` | `0` |

```text
evaluation/stage71be_t0a_model71_amp0065_ref010_s035_b000_lead000_acquisition_nominal64x20s.json
SHA-256 ad2a363fde73a89579abacbf0f4285be6fadd431afedc22fff2a5a1041c6ce31

evaluation/stage71be_t0a_model71_amp0065_ref010_s035_b000_lead000_acquisition_boundary1p2_64x20s.json
SHA-256 08af020f3e9c095fecf8af4853c74ff38a5943cd252cac6fe228dac010682ff1
```

That evidence authorized exactly one fresh model-71-to-model-72 adapter
update with a maximum observed-action delta of `0.001`:

```text
evaluation/stage71be_t0a_amp0065_model71_ref035_trust001_authorization.json
SHA-256 02c1e5bb9fef154f85c61d6badd530ada7376646d96f9e6038812c5a4576a70b

logs/rsl_rl/dropbear_velocity/2026-07-31_12-29-02_stage71be_t0a_amp0065_ref035_trust001_model72_3gpu/model_72.pt
SHA-256 bd46471969aca798b3035a4149dbdf6c98931d52439cf3f51dcec1474f05ed8d
```

The checkpoint interface audit passed. Exactly the authorized 112 adapter
weights changed; actor core, actor normalizer, exploration distribution, and
adapter bias remained unchanged:

```text
evaluation/stage71be_t0a_amp0065_model71_ref035_trust001_model72_interface_audit.json
SHA-256 e5eed8bda63a5e67df4ff1e62af35645325821600ba2fc78c03e6b6d1ecfaf53
```

The first teacher-free child population then rejected model 72:

| Gate | Support error | Bias | Sine / cosine | L/R milestones | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.019312` | `-0.009060` | `0.053668 / -0.000640` | `11.125 / 13.000` | **fail** |

The child had zero falls, finite physics, full bilateral contact load, no
touchdown, crossing, or overlap leakage, and a sufficient support harmonic.
It nevertheless failed the independently measured left/right milestone ratio:
`0.85577` versus the required `0.90`. Boundary, standing-retention, and
MANUAL evaluation were therefore not used to rescue it. Model 72 is not an
eligible parent; replacement acquisition restarts from the exact passing
model 71 with optimizer and exploration reset.

```text
evaluation/stage71be_t0a_amp0065_model71_ref035_trust001_model72_teacherfree_nominal64x20s.json
SHA-256 6612c19547eb99e3686c362bab4236e9c89196988db35d55af548553347623fc

evaluation/stage71be_t0a_amp0065_model71_ref035_trust001_model72_teacherfree_rejection.json
SHA-256 0b55c2cb78d170b74f6d131be87e5dd6aa0b567c8de17a95dcb158e155b098f4
```

### Model 71: amplitude-0.065 balanced-teacher retry

The rejected scale-`0.35` child was never reused. Fresh acquisition screens
remained bound to the exact passing model-71 SHA. A `0.25` static-bias blend
improved centering at the nominal period but reduced the boundary support
harmonic to `0.051392`, below the required `0.052`. It was rejected.

The zero-bias scale-`0.45` reference passed both decisive `64 × 20 s`
acquisition populations:

| Gate | Support error | Bias | Sine / cosine | L/R ratio | Falls |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.021789` | `-0.011680` | `0.058320 / -0.007937` | `0.9811` | `0` |
| boundary `1.2 s` | `0.019789` | `-0.008775` | `0.054067 / -0.013659` | `0.9738` | `0` |

Both retained full bilateral contact, zero touchdown, zero overlap/crossing,
safe torso and height, and more than `0.110 m` COM polygon margin:

```text
evaluation/stage71be_t0a_model71_amp0065_ref010_s045_b000_lead000_acquisition_nominal64x20s.json
SHA-256 b58403cf6e77325c715e2129edf08103bebdd3866b95560bf48891e78775be67

evaluation/stage71be_t0a_model71_amp0065_ref010_s045_b000_lead000_acquisition_boundary1p2_64x20s.json
SHA-256 87cc7001cef3d87dac4134b547602f5c9f033fe7c01ccdc7b02c0ac88011d593
```

Retry 1 authorized one fresh model-71-to-model-72 update with a `0.002`
observed-action and parameter cap. The initial three-rank PhysX launch hit a
device-side articulation-index assertion before its first optimizer step and
wrote no checkpoint. It was stopped and was not counted as an update. The
identical authorized fit was then executed through the process-stable
single-A100 PhysX path; the three A100s were used concurrently for the
checkpoint-bound behavioral populations.

Retry 1 preserved the checkpoint interface and realized action delta
`0.00107985`, but its nominal L/R milestone ratio was `0.899038` against the
hard `0.90` floor. Boundary transfer and standing retention passed, but the
nominal failure rejected the child:

```text
evaluation/stage71be_t0a_amp0065_model71_ref045_trust002_retry1_model72_rejection.json
SHA-256 8ca0d36ba958475256384ca384a9a583959547e28ac4d218c168443144f20826
```

Retry 2 again restarted from the exact passing model 71. It changed one fit
axis only: four isolated-adapter epochs instead of two. The teacher, zero
static bias, trust cap, plant, loaded reset, periods, authorized observation
columns, frozen actor core, normalizer, exploration distribution, and adapter
bias were unchanged:

```text
evaluation/stage71be_t0a_amp0065_model71_ref045_trust002_retry2_authorization.json
SHA-256 f573fc578a3556da91609504bf5ce8326a88fa5f3020f076a79acc89489779ff

logs/rsl_rl/dropbear_velocity/2026-07-31_13-47-20_stage71be_t0a_amp0065_ref045_trust002_retry2_model72_1gpu/model_72.pt
SHA-256 8ecbdb24f736e98993c796049d76aca46c60c18df029201e974367142ae96ab0
```

The fit reduced target MSE from `1.97436e-6` to `5.34785e-7`, preserved its
standing replay exactly, and used the full `0.002` observed-action trust cap.
Exactly the authorized 112 adapter elements changed:

```text
evaluation/stage71be_t0a_amp0065_model71_ref045_trust002_retry2_model72_interface_audit.json
SHA-256 9b69204dbd3f7b1f051e90f7da009090ff63bc034a7aff362dcf2e6ee9d682b4
```

All three exact-checkpoint populations then passed:

| Gate | Support error | Bias | Sine / cosine | L/R ratio | Falls |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.021559` | `-0.012587` | `0.058009 / -0.006348` | `0.9471` | `0` |
| boundary `1.2 s` | `0.020430` | `-0.010123` | `0.054289 / -0.014453` | `0.9739` | `0` |
| strict standing | — | — | — | — | `0` |

```text
evaluation/stage71be_t0a_amp0065_model71_ref045_trust002_retry2_model72_teacherfree_nominal64x20s.json
SHA-256 7849b2a90072c0949c6a56c1ee84a19912e6fd1aa3a3531f18565489a61cfb7a

evaluation/stage71be_t0a_amp0065_model71_ref045_trust002_retry2_model72_teacherfree_boundary1p2_64x20s.json
SHA-256 654d0ba15af625bf6360d720ac8d814937840a2ec0b33f2f58eb9bd63a9b246d

evaluation/stage71be_t0a_amp0065_model71_ref045_trust002_retry2_model72_teacherfree_standing64x20s.json
SHA-256 b76051cbafa69971a4d6e6a2e62765c2db4d4c9c816c8cbf09781a7eb7f052a7
```

The pinned real MANUAL path then held zero command for more than 20 wall
seconds and survived one-second `±0.043478 m/s` forward, backward, left, and
right velocity probes. After a viewer-rate-adjusted recovery interval it
returned to approximately `0.001 m/s` planar speed, `0.001 rad` visual torso
roll, `0.112 m` COM margin, and `272/281 N` left/right foot load, with no
fall, knee fold, overlap, or loss of contact:

```text
evaluation/stage71be_t0a_amp0065_model71_ref045_trust002_retry2_model72_manual_review.json
SHA-256 6b02a1f951f3020c2f3e610bf357b3b205b394cf59c9916cd542a7e51659a40b
```

The exact checkpoint is preserved as the next bounded same-lineage anchor:

```text
evaluation/stage71be_t0a_amp0065_model71_ref045_trust002_retry2_model72_intermediate_anchor.json
SHA-256 14b6a87d0f53c1515aead34c70983e56180e4bd3e4a108af706a520a1fafd272
```

This remains planted transfer. Minimum leg share was `0.4223` nominal and
`0.4192` at the boundary. It does not authorize T0b, crouch, 90/10 support,
foot release, foot raise, walking, pushes, or terrain.

### Model 72: amplitude-0.070 acquisition and rejected first child

The exact amplitude-`0.065` model-72 anchor was evaluated without assistance
at amplitude `0.070`. Both populations retained zero falls, finite nominal
physics, bilateral planted contact, safe torso/height/support margins, and no
touchdown, crossing, or overlap leakage. They did not pass reciprocal-transfer
acquisition:

| Gate | Support error | Bias | Sine / cosine | L/R ratio | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.023471` | `-0.013727` | `0.059641 / -0.008128` | `0.8245` | fail L/R ratio |
| boundary `1.2 s` | `0.022349` | `-0.010927` | `0.054937 / -0.015140` | `0.8725` | fail sine and L/R ratio |

```text
evaluation/stage71be_t0a_model72_amp0070_teacherfree_nominal64x20s.json
SHA-256 7cb7d645426698661d032b50fd4fae8aa20429351a4732f5d41a2ee0f9c581df

evaluation/stage71be_t0a_model72_amp0070_teacherfree_boundary1p2_64x20s.json
SHA-256 309966a5134fe1e9d6f177697e29a1fc1b319c25de8dcfb3ab5d66b1ed4a71
```

The first `±0.10` boundary action-sensitivity population was explicitly
rejected. Its positive pelvis/hip-roll mode fell in all four assigned
episodes, producing four falls in 60 episodes. A completed process is not a
valid sensitivity grid when any perturbation mode destabilizes the plant:

```text
evaluation/stage71be_t0a_model72_amp0070_dynamic_sensitivity_a0p10_boundary60x10s.json
SHA-256 0c933da1d10abd094fcfeeba8c38f01ef348ca0fb23edf3b368835b11f7b3fc9
```

Fresh `±0.05` nominal and boundary dynamic grids and separate static grids
were then collected. All four populations had 60 ten-second episodes, zero
falls, zero non-finite metrics, and the complete 15-mode baseline/mirrored
grid:

```text
evaluation/stage71be_t0a_model72_amp0070_dynamic_sensitivity_a0p05_nominal60x10s.json
SHA-256 d91ae5713a81aee54ee3119de4271275a983b3a89f46cf58c97c1509908fa2eb

evaluation/stage71be_t0a_model72_amp0070_dynamic_sensitivity_a0p05_boundary60x10s.json
SHA-256 f0235e0c753a40012112637575357b0846cdb1ecb74b7a8d3965502b78a299e4

evaluation/stage71be_t0a_model72_amp0070_static_sensitivity_a0p10_60x10s.json
SHA-256 14d7142684e7820be0d026cc3eed0482a7e8561d643bcf85a29cc892b9ab832c

evaluation/stage71be_t0a_model72_amp0070_static_sensitivity_a0p05_60x10s.json
SHA-256 dc34e7ae5cd23b854eee1d6cd1d57818033bf63686938fb646b381a7d22f55c8
```

The first bounded direction predicted `+0.010` support sine at both target
periods, stayed inside the action/torso/COM limits, and used maximum raw
action `0.0124439`. It reached the boundary-period support-cosine budget
exactly, leaving no model-error margin:

```text
evaluation/stage71be_t0a_model72_amp0070_bounded_direction010_a0p05.json
SHA-256 4599fb7b825170c58bff4a86b070d06e0927d76baf1b4936e8fdf88774b8ec01
```

The scale-`0.18`, static-bias-scale-`0.02`, zero-lead teacher passed both
decisive acquisition populations and strict standing retention:

| Gate | Support error | Bias | Sine / cosine | L/R ratio | Acquisition |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.023770` | `-0.013723` | `0.061804 / -0.010769` | `0.9014` | pass |
| boundary `1.2 s` | `0.021399` | `-0.010504` | `0.057118 / -0.016606` | `0.9885` | pass |

```text
evaluation/stage71be_t0a_model72_amp0070_ref010_s018_b002_lead0000_acquisition_nominal64x20s.json
SHA-256 50a570aa198942982f88d1ab7bbfd1bcbf077281dc4ca20d6d9d0f3fe835649f

evaluation/stage71be_t0a_model72_amp0070_ref010_s018_b002_lead0000_acquisition_boundary1p2_64x20s.json
SHA-256 76ee22589725cd3413e0928ca7d7ca0f131943eb637902d7c92f24d3ceed7c75

evaluation/stage71be_t0a_model72_amp0070_ref010_s018_b002_lead0000_acquisition_standing64x20s.json
SHA-256 129de9d3b056ee4580fac62217d796f21812082cfec01d669b7f67c35444ce7c
```

That evidence authorized exactly one single-process PhysX update from the
passing model-72 parent. The update reduced target MSE from
`9.5569e-7` to `1.08486e-7`, preserved the standing replay exactly, changed
only the 112 authorized adapter elements, and remained within its `0.002`
observed-action and parameter trust caps:

```text
evaluation/stage71be_t0a_amp0070_model72_ref018_b002_trust002_authorization.json
SHA-256 a571406e08e6336a647a2e15fb94ff77489d962711a06c2b4142b6b309de51ba

logs/rsl_rl/dropbear_velocity/2026-07-31_15-43-34_stage71be_t0a_amp0070_ref018_b002_trust002_model73_1gpu/model_73.pt
SHA-256 50ca033d5b608c52a105e8bf44cd5b5c4b6c06960dcc5c51923539de1cf15034

evaluation/stage71be_t0a_amp0070_model72_ref018_b002_trust002_model73_interface_audit.json
SHA-256 b04f963418fde7c4a6b2087d9030d1d93c9a69c9fe8aba128cc122ff4d5c2500
```

The exact child retained zero falls and passed boundary transfer and strict
standing. It failed the decisive nominal population, however: L/R milestone
ratio was `0.8714`, and mean static support bias was `-0.014303` against the
`0.014` limit. The child is rejected and must never be used as a warm-start
parent:

| Gate | Support error | Bias | Sine / cosine | L/R ratio | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.024003` | `-0.014303` | `0.061778 / -0.010435` | `0.8714` | **reject** |
| boundary `1.2 s` | `0.022101` | `-0.011332` | `0.056719 / -0.017012` | `0.9479` | pass |

```text
evaluation/stage71be_t0a_amp0070_model72_ref018_b002_trust002_model73_teacherfree_nominal64x20s.json
SHA-256 01abcd4c993d47c38db32f8ea1862247e4a3dc489e9d42ec9c123691677ebbc5

evaluation/stage71be_t0a_amp0070_model72_ref018_b002_trust002_model73_teacherfree_boundary1p2_64x20s.json
SHA-256 f9792849c854d8d2358f4768149227dcd8f1012835e248384ac36306e5ca010a

evaluation/stage71be_t0a_amp0070_model72_ref018_b002_trust002_model73_teacherfree_standing64x20s.json
SHA-256 3adf93b2f787d1b220f8c5725f33666454ca6f2fabee55917d8556c9a85721ef

evaluation/stage71be_t0a_amp0070_model72_ref018_b002_trust002_model73_rejection.json
SHA-256 9efe14bdca7ec9f2fb8d16e62c1bc1ee8eeb39e8341d04be9fe31447abb58e97
```

The restart therefore remains bound to the exact passing model-72 anchor.
The bounded solver was extended with a tighten-only support-cosine limit and
re-solved against the same checkpoint-bound sensitivity evidence. Limits
`0.0025` and below were infeasible under the unchanged `0.020` raw-action
cap. Limit `0.0060` is feasible at the cap and predicts `+0.010` support sine
and `-0.0060` support cosine at both nominal and boundary periods:

```text
evaluation/stage71be_t0a_model72_amp0070_bounded_direction010_a0p05_cos00600.json
SHA-256 0d6619a0394eab279baffb237dbb609d2d44f4e33ded8133827a11cadce955f8
```

This new direction is acquisition evidence only. It authorizes no update
until complete checkpoint-bound nominal, boundary, and standing populations
select a teacher with adequate margin.

### Model 72: cosine-tightened acquisition, evaluator repair, and rejected
### fit-depth-4 child

The deterministic evaluator initially applied an acquisition action reference
to `STAND` as well as `TRANSFER_T0`, even though the training path already
gated the reference by behavior mode. A strong-teacher standing diagnostic
therefore collapsed and was not admissible evidence:

```text
evaluation/stage71be_t0a_model72_amp0070_cos006_ref010_s040_b0070_lead0000_acquisition_standing64x20s.json
SHA-256 eae67aa9029c91b9c31195ec160f6da029ca67773f464675da4004cbf4a7e9bf
```

`apply_t0_acquisition_action_reference()` now shares the task's
`behavior_mode_mask(..., "TRANSFER_T0")` contract. The regression suite proves
that a `STAND` row is unchanged while a `TRANSFER_T0` row receives the
declared action-reference delta:

```text
pytest -q tests/test_t0_action_reference.py tests/test_stage_behavior_cohorts.py
14 passed
```

The corrected strict-standing population passed all 64 twenty-second episodes
with zero falls and non-finite values. Maximum measured upper-torso pitch and
roll were `0.000797` and `0.001586 rad`, and the minimum CoM polygon margin
was `0.111189 m`:

```text
evaluation/stage71be_t0a_model72_amp0070_cos006_ref010_s040_b0070_lead0000_acquisition_standing_behaviorgated_maskedphysical64x20s.json
SHA-256 f3c25dcbd82f494fc3525198f333eb422fe0ddd2ed2a5fea458b61e98068cff1
```

The cosine-tightened direction passed complete acquisition populations with
scale `0.40`, static-bias scale `0.07`, and zero phase lead:

| Gate | Support error | Bias | Sine / cosine | L/R ratio | Falls |
|---|---:|---:|---:|---:|---:|
| nominal `1.5 s` | `0.023517` | `-0.013191` | `0.063136 / -0.011719` | `0.9447` | `0` |
| boundary `1.2 s` | `0.020569` | `-0.009305` | `0.057856 / -0.016814` | `0.9943` | `0` |

```text
evaluation/stage71be_t0a_model72_amp0070_cos006_ref010_s040_b0070_lead0000_acquisition_nominal_behaviorgated64x20s.json
SHA-256 b2fca95b028661532a766e47070d8f6d4782e032802221547639ff6323092371

evaluation/stage71be_t0a_model72_amp0070_cos006_ref010_s040_b0070_lead0000_acquisition_boundary1p2_64x20s.json
SHA-256 34a6f58335b73388a6f6053f98d5124761c5e9b268d77db036e5d62cce0d0e79
```

A stronger `0.45/0.08` acquisition probe also passed nominal and boundary
populations, but was not selected for the first update. The safer `0.40/0.07`
teacher authorized one fresh model-72-to-model-73 fit with four adapter
epochs and an `0.008` action/parameter trust region:

```text
evaluation/stage71be_t0a_amp0070_model72_cos006_ref040_b007_trust008_authorization.json
SHA-256 10bb5748805364fc5e05a4498c15cb1b305a11fb100f4ceb60bc0bed0d5dba77

logs/rsl_rl/dropbear_velocity/2026-07-31_17-25-12_stage71be_t0a_amp0070_cos006_ref040_b007_trust008_model73_1gpu/model_73.pt
SHA-256 e953f96089bddb42fa9ecc065b8813962940cdd7fdbc793d33b6bbf56929ec8c
```

The interface audit passed. Exactly the declared 112 adapter weights changed;
the actor core, actor normalizer, exploration distribution, and adapter bias
remained byte-equal to model 72. The realized action delta was `0.002182`,
and target MSE fell from `1.26504e-5` to `6.49395e-6` with zero standing
replay error:

```text
evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_model73_interface_audit.json
SHA-256 305587408ce65959fdc001f862b54ad78be30aee56b79755b0572ad1ab6c2107
```

The exact child passed boundary transfer and strict standing but failed
nominal transfer:

| Gate | Support error | Bias | Sine / cosine | L/R ratio | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0.023976` | `-0.014615` | `0.061939 / -0.010234` | `0.8582` | **reject** |
| boundary `1.2 s` | `0.022135` | `-0.011620` | `0.056839 / -0.016899` | `0.9395` | pass |

All populations retained zero falls, non-finite values, foot crossing, and
foot overlap. Safety does not override the failed bilateral-transfer gate.
This model 73 is rejected and must never warm-start another branch:

```text
evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_model73_rejection.json
SHA-256 ff0e445da5a716ee15da88ca677f6a73bb3246e61fda846202b77a3124f035fd
```

### Independent-A100 fit-depth retry screen

The three-rank DDP path remains unauthorized because it previously failed
inside PhysX before an optimizer update. Three independent single-process
lanes are valid: every candidate restarts from the exact passing model-72
SHA, resets optimizer and exploration, and can be audited or rejected without
contaminating another branch.

Headless Kit startup had also blocked in GPU Foundation because its
platform-info telemetry worker called `XOpenDisplay()` on a stale `DISPLAY=:0`.
Headless train/evaluation wrappers now clear `DISPLAY` and `XAUTHORITY`.
With one physical A100 masked into CUDA logical device zero, the wrappers map
Vulkan `renderer/activeGpu` back to that physical index. This prevents the
CUDA/Vulkan mismatch that previously produced misleading context and pinned
memory failures on A100s 1 and 2.

The retry screen changes one fit axis only: adapter-fit epochs `8`, `12`, or
`20`. Plant, checkpoint, teacher, target, seed, observation columns, frozen
state, and trust limits are identical. All three completed one update and
passed the checkpoint-interface audit:

| Fit epochs | Action delta | Parameter delta | Post-fit target MSE | Trust scaling |
|---:|---:|---:|---:|---:|
| `8` | `0.004106` | `0.002959` | `3.38127e-6` | `1.0000` |
| `12` | `0.005836` | `0.004214` | `1.85941e-6` | `1.0000` |
| `20` | `0.008000` | `0.005986` | `8.45063e-7` | `0.95412` |

```text
evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_e8_retry_model73_interface_audit.json
SHA-256 8dd9c2f7d5e180c61bcf1d95bfd06fdc706358d1562a72a6289773f85854b12d

evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_e12_retry_model73_interface_audit.json
SHA-256 5ea5e0a19fc520ff856887130a46cb22456905d500f0e00f469ebd4626960c84

evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_e20_retry_model73_interface_audit.json
SHA-256 add93f6fa8e285c93a0efe4a238725cf87fd58c842046cb86a860ca48aae34f0
```

The three teacher-free nominal populations rejected the `8`- and `12`-epoch
children and selected the `20`-epoch child:

| Fit epochs | Nominal L/R ratio | Mean support bias | Decision |
|---:|---:|---:|---|
| `8` | `0.85337` | `-0.014003` | reject |
| `12` | `0.87861` | `-0.013364` | reject |
| `20` | `0.91827` | `-0.013475` | pass |

The selected candidate also passed the exact-checkpoint boundary population
with L/R ratio `0.99139`, then passed strict standing retention. All three
populations used `64 × 20 s`, had zero falls and zero non-finite metrics:

```text
logs/rsl_rl/dropbear_velocity/2026-07-31_17-43-50_stage71be_t0a_amp0070_cos006_ref040_b007_trust008_e20_retry_model73_gpu2/model_73.pt
SHA-256 71ff2f346ce632c5ed1232b7421e783153527df1f29b9cf46485ae37654f0c9a

evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_e20_retry_model73_teacherfree_nominal64x20s.json
SHA-256 44d92cd876d85761b06f837ab536e792d9995a4747ef9306231ff4e5471c23a1

evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_e20_retry_model73_teacherfree_boundary1p2_64x20s.json
SHA-256 fdbfd8f71ef6a0e7f0614738901d6a60402d486bb244834ad61202a64feb8ebc

evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_e20_retry_model73_teacherfree_standing64x20s.json
SHA-256 9e49ecdcb5a707f50cd75af7c56c091a469d55c2b0642175919e393a009c39fd
```

The real pinned-checkpoint manual path then held zero command for at least
20 wall seconds, accepted one-second `±0.043478 m/s` probes in all four planar
directions, and recovered at zero for 23 seconds. It retained an upright
torso, positive CoM support margin, bilateral physical foot load, clear feet,
and no knee collapse or fall:

```text
evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_e20_retry_model73_manual_review.json
SHA-256 b28fc0b57bb1af420458da3268f369384d0937fe57d106d116b6558d47c81a8b

evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_fit_depth_selection.json
SHA-256 161c5dfcd75f290ed782e22d8923574aba2198e54799dbbe65a3210649390270

evaluation/stage71be_t0a_amp0070_cos006_ref040_b007_trust008_e20_retry_model73_intermediate_anchor.json
SHA-256 98d15e663a049d6aebd7837286fda55faaec096e54d96f727506692e229c1ae1
```

This is a verified intermediate planted-transfer anchor, not a completed T0a
bin. Its minimum observed anatomical leg-load share remained `0.41564`
nominal and `0.41831` at the boundary. It proves neither single support nor
foot flight and authorizes only the next adjacent amplitude acquisition.

### Model 73: amplitude-0.075 acquisition

Fresh model-73-bound nominal, boundary, and static `±0.05` sensitivity grids
each completed 60 ten-second episodes, the full 15-mode central-difference
population, zero falls, and finite physics:

```text
evaluation/stage71be_t0a_e20_model73_amp0075_dynamic_sensitivity_a0p05_nominal60x10s.json
SHA-256 af9eba1f6fe1fbeef9181da3f7843fc981f97515ef77568bac913cc2a840f969

evaluation/stage71be_t0a_e20_model73_amp0075_dynamic_sensitivity_a0p05_boundary60x10s.json
SHA-256 7615fb7c2054bd9f7c586089d2441e0ac73d75ce0c812833c7208d26a16d53ca

evaluation/stage71be_t0a_e20_model73_amp0075_static_sensitivity_a0p05_60x10s.json
SHA-256 736e7b888126facba340b17b9d65540438a045f4b4ddc80614a6adace9e10117
```

The full unassisted `64 × 20 s` nominal population remained physically safe
but failed transfer acquisition: L/R milestone ratio `0.71394` against
`0.90`, despite support sine `0.06430` and zero falls:

```text
evaluation/stage71be_t0a_e20_model73_amp0075_teacherfree_nominal64x20s.json
SHA-256 c247f8c05b4be9f129f6cbe3c81b2e79d9da8bc8d39f9912fcb90534af4ddfc7
```

The multi-cadence bounded solver derived a new checkpoint-specific direction
that predicts `+0.010` support sine at both `1.5 s` and `1.2 s`, bounds
support cosine to `0.006`, and uses maximum raw action `0.0162971`:

```text
evaluation/stage71be_t0a_e20_model73_amp0075_bounded_direction010_a0p05_cos00600.json
SHA-256 0779a93e033decb6691eff3627f1676d61bd314e49eb469d3ca8bb697b2a913e
```

Three complete nominal acquisition-teacher populations ran independently, one
per A100:

| Direction / bias scale | L/R ratio | Bias | Sine / cosine | Acquisition |
|---:|---:|---:|---:|---|
| `0.40 / 0.07` | `0.92788` | `-0.015296` | `0.06955 / -0.01721` | fail bias |
| `0.45 / 0.08` | `0.95553` | `-0.015083` | `0.07054 / -0.01752` | fail bias |
| `0.50 / 0.10` | `0.99038` | `-0.014973` | `0.07064 / -0.01803` | pass |

Raising only the static-centering scale on the lower `0.45` direction to
`0.10` also passed nominal with L/R ratio `0.96514`, bias `-0.014704`, and
zero falls:

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s045_b0100_lead0000_acquisition_nominal64x20s.json
SHA-256 bec846c865b57a2d2007f17c41f0a672e22bc2f5231cbecf8f3ccfc3ce84af3f
```

Behavior-gated strict standing for `0.50/0.10` was byte-bound to the same
parent and passed all 64 twenty-second episodes with zero falls, maximum
visual pitch/roll `0.000797/0.001586 rad`, and minimum CoM margin
`0.111189 m`:

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s050_b0100_lead0000_acquisition_standing_behaviorgated64x20s.json
SHA-256 588e07bf43d74913feac333dad1c1292dfdb02c8a915c75f2b9caccbcadba327
```

The zero-lead `0.50/0.10` boundary population remained safe but failed the
acquisition harmonic: L/R ratio `0.89080`, sine `0.05814`, and cosine
`-0.02067`. This is measured phase lag, not permission to update:

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s050_b0100_lead0000_acquisition_boundary1p2_64x20s.json
SHA-256 da86d544c6bbca0f99ccceef75444e80ac3cfa057bf24df66abd74dc21d8ad5d
```

Three complete boundary populations then tested the same checkpoint-specific
direction at scale `0.60`, static-bias scale `0.10`, and positive phase leads
`0.06`, `0.07`, or `0.08` cycles. Positive lead was the single active tuning
axis: it rotated the measured negative cosine response toward phase-correct
sine without modifying the plant or checkpoint. All three passed:

| Phase lead | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `0.06` | `0.91300` | `-0.012641` | `0.06115 / -0.01825` | `0.02467` |
| `0.07` | `0.90718` | `-0.012844` | `0.06129 / -0.01753` | `0.02452` |
| `0.08` | `0.91467` | `-0.012603` | `0.06128 / -0.01666` | `0.02415` |

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0100_lead0060_acquisition_boundary1p2_64x20s.json
SHA-256 3340e382e4d0ce69eeec00baa116e6e1ab2a62f8aba7ebcb652e56f89f16fdde

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0100_lead0070_acquisition_boundary1p2_64x20s.json
SHA-256 c8eb0e7bc1c3cf0ee68711e491952403a7dfd55ed35b18550cecd8879594feb8

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0100_lead0080_acquisition_boundary1p2_64x20s.json
SHA-256 a4fa71a43dc1a8406ad88459a4e5b3d8cfd69fbc7b1296a7ada8be54b9e82c3f
```

All had zero falls and finite physics. Complete nominal populations for the
same three teachers then proved that the phase correction generalized, but
that its larger oscillatory action also shifted the mean load:

| Phase lead | L/R ratio | Bias | Sine / cosine | Acquisition |
|---:|---:|---:|---:|---|
| `0.06` | `0.98345` | `-0.016017` | `0.07424 / -0.01493` | fail bias |
| `0.07` | `0.99522` | `-0.016129` | `0.07442 / -0.01429` | fail bias |
| `0.08` | `0.99639` | `-0.015969` | `0.07420 / -0.01304` | fail bias |

Every timing and harmonic metric passed, with zero falls, but the absolute
mean-bias limit is `0.015`; none authorizes an update. The next three-lane
nominal screen keeps direction scale `0.60` and each phase lead fixed while
increasing only the independently derived static-centering scale from `0.10`
to `0.17`. The expected first-order centering change is about `0.00103`,
matching the measured miss without widening dynamic authority.

The centering-adjusted nominal populations all passed:

| Phase lead | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `0.06` | `0.99522` | `-0.014290` | `0.07268 / -0.01431` | `0.02498` |
| `0.07` | `0.98578` | `-0.014173` | `0.07268 / -0.01341` | `0.02480` |
| `0.08` | `0.97653` | `-0.014209` | `0.07303 / -0.01230` | `0.02447` |

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0170_lead0060_acquisition_nominal64x20s.json
SHA-256 d8ea07af6fc801407854cda46be5005444b268f42340d3b0eeb395359095d32d

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0170_lead0070_acquisition_nominal64x20s.json
SHA-256 3c237f18ec33318e6e36db06af03d1e6d95723236bb2e3b3dd3c65079020a4ec

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0170_lead0080_acquisition_nominal64x20s.json
SHA-256 5d08bf419e11e725d70b472e3706f7ea6d84d46b94a629558156cf16cefd6a73
```

All retained zero falls and finite physics. Lead `0.08` is provisionally
selected because it combines the strongest boundary ratio/cosine margins
with the lowest nominal and boundary support error. Its exact `0.60/0.17`
teacher is now under boundary and behavior-gated strict-standing populations;
lead `0.07` receives an exact-bias boundary fallback in parallel.

The exact selected teacher passed boundary with L/R ratio `0.94123`, mean
support bias `-0.011151`, sine/cosine `0.06086/-0.01636`, and support error
`0.02410`. The `0.07` fallback also passed, but had lower ratio and larger
error. Behavior-gated standing passed independently with maximum visual
pitch/roll `0.000797/0.001586 rad`, minimum CoM margin `0.111189 m`, and zero
falls:

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0170_lead0080_acquisition_boundary1p2_64x20s.json
SHA-256 1b82ee8d72936dc6c5c883992172c952adb50d308ec58867a46223bec308f474

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0170_lead0080_acquisition_standing_behaviorgated64x20s.json
SHA-256 974f17a9fc4d5f9a935b0e1a5b6895098d12eb4d19df39fd5af73be012904b57
```

Those exact hashes authorized one frozen-core, one-update, fit-depth-20 child:

```text
evaluation/stage71be_t0a_amp0075_model73_cos006_ref060_b017_lead008_trust008_e20_authorization.json
SHA-256 a2a8deaed0a342321b10e7ec4e06616e544545463ab2eb12daeaf39013136259

logs/rsl_rl/dropbear_velocity/2026-07-31_19-18-42_stage71be_t0a_amp0075_cos006_ref060_b017_lead008_trust008_e20_model74_gpu0/model_74.pt
SHA-256 e8c7bac20fab2fed110270ba37dfb05d176c6d0e248ce91191eb9cf4316c40d1
```

Training completed in `32.2 s`. The interface audit proves that only the 112
declared adapter weights changed. Actor core, actor normalizer, exploration
distribution, adapter bias, 14-action locomotion width, and six-screw neck
sidecar remained unchanged. Target MSE fell from `9.95850e-6` to
`1.70653e-6`, standing replay error remained zero, the realized observed
action delta was capped at `0.008`, and only `2.4407%` of teacher targets
clipped:

```text
evaluation/stage71be_t0a_amp0075_cos006_ref060_b017_lead008_trust008_e20_model74_interface_audit.json
SHA-256 b6e9271884a99d5f6bdc48914d888508c8da64a6d30e84fbb1a7172a7d4f450b
```

The interface audit is not behavioral promotion. Exact-child teacher-free
nominal, boundary, and standing populations now run independently on the
three A100s. Real MANUAL review remains required if all three pass.

The trust-`0.008` child preserved strict standing and had zero falls, but
failed both transfer populations:

| Gate | L/R ratio | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---|
| nominal `1.5 s` | `0.88462` | `-0.015215` | `0.06968 / -0.01447` | reject |
| boundary `1.2 s` | `0.81697` | `-0.011584` | `0.05809 / -0.01704` | reject |

```text
evaluation/stage71be_t0a_amp0075_cos006_ref060_b017_lead008_trust008_e20_model74_rejection.json
SHA-256 b673b2fd4b4925edcd8cd5c5054f7ea37e0f5dd2ac311894b7439dfb021d1d32
```

This checkpoint is ineligible as a parent. The retry restarts from exact
passing model 73. Because the rejected fit hit its `0.008` action trust cap,
three independent candidates screen only learning rate under the maximum
allowed `0.010` action/parameter caps. Teacher, parent, fit depth, batch,
seed, frozen actor state, and evidence are identical:

| Learning rate | Action delta | Parameter delta | Post-fit MSE | Trust scale |
|---:|---:|---:|---:|---:|
| `7.5e-5` | `0.010000` | `0.009801` | `1.08098e-6` | `0.91374` |
| `1.0e-4` | `0.008261` | `0.010000` | `1.48964e-6` | `0.73414` |
| `1.5e-4` | `0.005761` | `0.010000` | `2.49475e-6` | `0.54476` |

All three interface audits pass, preserve zero standing replay error, and
show only the 112 declared adapter weights changed:

```text
evaluation/stage71be_t0a_amp0075_cos006_ref060_b017_lead008_trust010_lr075_e20_retry_model74_interface_audit.json
SHA-256 cfde459bf6dc3a20421cc05c429d107ed66cd3b03c0cc34c54c5acd105993e79

evaluation/stage71be_t0a_amp0075_cos006_ref060_b017_lead008_trust010_lr100_e20_retry_model74_interface_audit.json
SHA-256 44f8fdbe7a6640808cc3b37fef93ad3744b490d0aef88f28dc277420acf60e77

evaluation/stage71be_t0a_amp0075_cos006_ref060_b017_lead008_trust010_lr150_e20_retry_model74_interface_audit.json
SHA-256 a8492bcd1d7282694d444375c6417c7c570ece0442cfb3a30e9ea205f35b95ab
```

The higher learning rates hit the parameter cap before the action cap; they
are not presumed better. Complete teacher-free nominal populations now run
one per A100 to select or reject each exact child on behavior.

A single-setting Kit-argument launcher bug was fixed by binding
`--kit_args=<value>` atomically; the failed starts executed no physics and
produced no evaluation artifacts.

All three exact-child nominal populations completed with zero falls, finite
physics, bilateral contact, safe CoM margin, and no foot overlap. None passed
the complete acquisition gate:

| Learning rate | L/R ratio | Bias | Sine / cosine | Decision |
|---:|---:|---:|---:|---|
| `7.5e-5` | `0.900240` | `-0.015283` | `0.070639 / -0.014357` | reject bias |
| `1.0e-4` | `0.888221` | `-0.015149` | `0.069585 / -0.013594` | reject ratio and bias |
| `1.5e-4` | `0.894231` | `-0.014735` | `0.068565 / -0.013122` | reject ratio |

The nominal early-exit rule blocks boundary, standing-retention, manual
review, and parent eligibility. The sibling rejection records are:

```text
evaluation/stage71be_t0a_amp0075_cos006_ref060_b017_lead008_trust010_lr075_e20_retry_model74_rejection.json
SHA-256 1e7d343a6d650eafa96abb78c3858907ff692798d6c6a652fc629c5a3753066f

evaluation/stage71be_t0a_amp0075_cos006_ref060_b017_lead008_trust010_lr100_e20_retry_model74_rejection.json
SHA-256 820c8ac10de260be648c8b28bfda50b6e264fa8f61b39eecbc9eb684f9edc927

evaluation/stage71be_t0a_amp0075_cos006_ref060_b017_lead008_trust010_lr150_e20_retry_model74_rejection.json
SHA-256 58990abb9a498f4cc2985e7789d82693c12df551a36cb419c1ad084041f2f519
```

The three results bracket the gate: the lowest learning rate retains the
required milestone ratio while missing only mean centering by `0.000283`;
the highest learning rate centers within limit while missing only ratio by
`0.005769`. The next retry therefore returns to exact model 73 and adjusts
the acquisition evidence rather than continuing a failed child. Three
checkpoint-bound nominal teacher populations run one per A100:

1. reference scale `0.60`, bias scale `0.18`, lead `0.08`;
2. reference scale `0.62`, bias scale `0.18`, lead `0.08`; and
3. reference scale `0.60`, bias scale `0.18`, lead `0.07`.

This is a narrow centering/amplitude/phase screen. It does not change the
plant, reset, action interface, target amplitude, terrain, pushes, sagittal
swing, foot release, optimizer lineage, or promotion thresholds.

All three checkpoint-bound nominal teacher populations passed acquisition
metrics with zero falls and finite physics:

| Scale / bias / lead | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `0.60 / 0.18 / 0.07` | `0.99048` | `-0.014313` | `0.072863 / -0.013402` | `0.024764` |
| `0.60 / 0.18 / 0.08` | `0.97998` | `-0.014104` | `0.072622 / -0.012511` | `0.024458` |
| `0.62 / 0.18 / 0.08` | `0.98462` | `-0.014373` | `0.073401 / -0.012624` | `0.024563` |

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0180_lead0070_acquisition_nominal64x20s.json
SHA-256 2df45edcc9d86d1e85d4bd7698d6364b00118330c5927514221335fd522db1ea

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0180_lead0080_acquisition_nominal64x20s.json
SHA-256 f2a86f3216179fa8fc7325c53e4f745fa859f7a1fe2fa8f6b6063a4f3249a4f5

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0180_lead0080_acquisition_nominal64x20s.json
SHA-256 1d9c0d851eb609aa8969044a6b20a7d7cf78720341e0fb646f05e5f56e918ccb
```

The same three settings now run at the required `1.2 s` boundary cadence,
one population per A100. A teacher does not authorize a child unless its
exact nominal and boundary artifacts both pass.

All three boundary populations passed:

| Scale / bias / lead | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `0.60 / 0.18 / 0.07` | `0.91579` | `-0.011125` | `0.060974 / -0.017341` | `0.024425` |
| `0.60 / 0.18 / 0.08` | `0.92514` | `-0.010949` | `0.061038 / -0.016593` | `0.024091` |
| `0.62 / 0.18 / 0.08` | `0.94203` | `-0.010939` | `0.061056 / -0.016582` | `0.024191` |

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0180_lead0070_acquisition_boundary1p2_64x20s.json
SHA-256 ac4cc6fe28f39154c2987603a7c9a1185ca030891c5d50fc49046f6fc2061391

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s060_b0180_lead0080_acquisition_boundary1p2_64x20s.json
SHA-256 9098a89e004b92b44153e1ecb20ef64860ccd8f236faea32a62a18c529f1287c

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0180_lead0080_acquisition_boundary1p2_64x20s.json
SHA-256 aa2b8e48ce65a04d924216fed27b8e5eaac1b72442583226daea752e980084fc
```

The `0.62 / 0.08` dynamic setting is selected because it has the strongest
boundary milestone ratio without worsening harmonic leakage or posture.
Using the prior teacher-to-child centering offset, bias `0.18` does not leave
enough margin for the learned adapter. Exact nominal populations at static
bias scales `0.20`, `0.22`, and `0.24` now run on the three A100s. This is
still a single static-centering axis; dynamic authority remains fixed.

All three wider-centering nominal populations passed, and the measured bias
moved monotonically in the intended direction:

| Scale / bias / lead | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `0.62 / 0.20 / 0.08` | `0.98462` | `-0.013818` | `0.072944 / -0.012249` | `0.024279` |
| `0.62 / 0.22 / 0.08` | `0.97083` | `-0.013427` | `0.072876 / -0.012340` | `0.024221` |
| `0.62 / 0.24 / 0.08` | `0.97310` | `-0.012932` | `0.071981 / -0.012437` | `0.024138` |

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0200_lead0080_acquisition_nominal64x20s.json
SHA-256 bde7a58568c3e18cf9883b0689681e4a1e474aa427e02f2181dca6b30f801558

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0220_lead0080_acquisition_nominal64x20s.json
SHA-256 479f261ab54e1a9cd62ae09011424dec3f92fc62ee54c3ab220f74c65701823c

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0240_lead0080_acquisition_nominal64x20s.json
SHA-256 6349148e215f9640ae91850dded99a0e909009c99ab9fe6d7504ff6e55f8aa5d
```

Their worst-case raw teacher action remains only `0.010452`, `0.010486`,
and `0.010521`, respectively. Exact boundary populations now run on the
three A100s. The child trust region remains capped at `0.010` regardless of
teacher target.

All three exact boundary populations passed:

| Scale / bias / lead | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `0.62 / 0.20 / 0.08` | `0.93186` | `-0.010584` | `0.061165 / -0.016403` | `0.024110` |
| `0.62 / 0.22 / 0.08` | `0.95270` | `-0.010112` | `0.060801 / -0.016225` | `0.023946` |
| `0.62 / 0.24 / 0.08` | `0.95068` | `-0.009684` | `0.060842 / -0.016270` | `0.023894` |

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0200_lead0080_acquisition_boundary1p2_64x20s.json
SHA-256 d9b5815bfb3db14c1adc52864e197006a691d4b99ad1aa2bfc3bafa727f44969

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0220_lead0080_acquisition_boundary1p2_64x20s.json
SHA-256 44134c76193cfebb30916f40f052884cf1cc57117ee50983307070d37ace3589

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0240_lead0080_acquisition_boundary1p2_64x20s.json
SHA-256 756cf3b12a51b5c9efc0b20ec2f3ba8775ea16fcafc24c434a0a2a4b38cd247f
```

Behavior-gated strict-standing retention now runs for all three exact
teacher settings. The reference remains metadata-visible but physically
masked in STAND cohorts, proving that acquisition assistance cannot leak
into the retained standing behavior.

All three strict-standing populations passed identically with zero falls,
maximum visual pitch/roll `0.000797/0.001586 rad`, minimum CoM polygon margin
`0.111189 m`, and maximum root planar displacement `0.001181 m`:

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0200_lead0080_acquisition_standing_behaviorgated64x20s.json
SHA-256 f7edf14211c9daf5254d154e4489b69d09b8c0748af94fd30eb20f1fbd4c6118

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0220_lead0080_acquisition_standing_behaviorgated64x20s.json
SHA-256 60bede782807f22dc745fbbbaad8fad2f4fde1a213aa586a73b97d269f0f2295

evaluation/stage71be_t0a_e20_model73_amp0075_cos006_ref010_s062_b0240_lead0080_acquisition_standing_behaviorgated64x20s.json
SHA-256 13423d4db04a790da414ea53404727752f2a9d5b686c2263bd23e132c19e2562
```

Three exact, SHA-bound authorizations then passed their fail-closed
preflights. Each restarts from model 73, resets optimizer and exploration,
freezes the actor core and normalizer, and permits one update to only 112
declared adapter weights:

```text
evaluation/stage71be_t0a_amp0075_model73_cos006_ref062_b020_lead008_trust010_lr075_e20_retry2_authorization.json
SHA-256 b2181c225fed487d0da65684088c46acc8feb00103bfda578ab19ff74ba815bd

evaluation/stage71be_t0a_amp0075_model73_cos006_ref062_b022_lead008_trust010_lr075_e20_retry2_authorization.json
SHA-256 9a4e552f7a8baeb9eeb464fe7c69e2e224ecaaa9763414fd52e74a3e839de07f

evaluation/stage71be_t0a_amp0075_model73_cos006_ref062_b024_lead008_trust010_lr075_e20_retry2_authorization.json
SHA-256 77575d6608cf495ac5bd8ffcc8c8047ee2263cc799d8eaa5355763d3fd2f9d90
```

The three A100 lanes completed their independent one-update fits in about
33 seconds:

| Bias | Child SHA-256 | Action / parameter delta | Post-fit MSE | Clipped targets |
|---:|---|---:|---:|---:|
| `0.20` | `9440a0eae669...8d310` | `0.010000 / 0.009812` | `1.20047e-6` | `2.5464%` |
| `0.22` | `f0c3d22ed40a...95443` | `0.010000 / 0.009719` | `1.22326e-6` | `2.6081%` |
| `0.24` | `43089fe354d8...c39c2` | `0.009838 / 0.010000` | `1.15198e-6` | `2.6492%` |

All three interface audits passed: actor core, actor normalizer, exploration
distribution, adapter bias, 14-action interface, no knee clamp, and the
independent neck sidecar remain unchanged; standing replay MSE is zero:

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b020_lead008_trust010_lr075_e20_retry2_model74_interface_audit.json
SHA-256 f6901cdb9d4397eb44ed65c4a09b00803cdeab2a9843070a9012e68d49784f51

evaluation/stage71be_t0a_amp0075_cos006_ref062_b022_lead008_trust010_lr075_e20_retry2_model74_interface_audit.json
SHA-256 c4567c28df16268b107264e8360b5a1356dde2bbe7156d97b92b0ce2f155b890

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_retry2_model74_interface_audit.json
SHA-256 0f446838e6c5b2eccf016f63785bf122a3f99eec5ed425161ddba90fd360d7ae
```

Teacher-free nominal populations now evaluate the exact three children on
the three A100s. Interface conformance is not behavioral promotion.

All three children passed the complete teacher-free nominal gate with zero
falls and finite physics:

| Bias | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `0.20` | `0.91466` | `-0.014603` | `0.070011 / -0.013922` | `0.025294` |
| `0.22` | `0.91827` | `-0.014320` | `0.069668 / -0.013810` | `0.025134` |
| `0.24` | `0.92548` | `-0.013847` | `0.069367 / -0.013995` | `0.024912` |

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b020_lead008_trust010_lr075_e20_retry2_model74_teacherfree_nominal64x20s.json
SHA-256 7e9022687d4ed7b07d5da4fada6eb7e52b7466817068e727334d9068b3fdb087

evaluation/stage71be_t0a_amp0075_cos006_ref062_b022_lead008_trust010_lr075_e20_retry2_model74_teacherfree_nominal64x20s.json
SHA-256 6b5bd059fd0a7d6149ab7533dc736c9e80f27ae0ea861c5f7a45fd6ed91858d1

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_retry2_model74_teacherfree_nominal64x20s.json
SHA-256 60408761ac46314b9388e1d7a5ecf62cbebb4eefaa39f9f3397c6107317a0f8c
```

The measured progression confirms that the independently derived static
centering channel transferred into the teacher-free policy rather than
merely improving the assisted rollout. Exact `1.2 s` boundary populations
now run one child per A100. Boundary pass, strict standing retention, and
real MANUAL review remain required.

All three equal nominal/boundary-cohort children failed the teacher-free
`1.2 s` boundary gate despite zero falls, finite physics, safe posture, and
bilateral contact:

| Bias | L/R ratio | Bias | Sine / cosine | Support error | Decision |
|---:|---:|---:|---:|---:|---|
| `0.20` | `0.81714` | `-0.010956` | `0.058495 / -0.016816` | `0.023705` | reject ratio and sine |
| `0.22` | `0.81931` | `-0.010783` | `0.058138 / -0.016779` | `0.023970` | reject ratio and sine |
| `0.24` | `0.79847` | `-0.010635` | `0.058106 / -0.016566` | `0.023920` | reject ratio and sine |

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b020_lead008_trust010_lr075_e20_retry2_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 9c89d96c46aba5d4b71ff67aa7b09fbaa1b853d3b3e6dd4ec049a3f59cf96f91

evaluation/stage71be_t0a_amp0075_cos006_ref062_b022_lead008_trust010_lr075_e20_retry2_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 452909203277a29c3f3c3c4d5896a74c0be9c1ee9af3bab5697bec562c4eb264

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_retry2_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 029f7ef159f9961fa4f8f73a7ffa09535a19976e3228b43871e5c17463337e27
```

Nominal behavior therefore transferred, but the faster cadence did not.
These are deterministic behavioral failures rather than loss-only
diagnostics. All three children are ineligible as future parents:

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b020_lead008_trust010_lr075_e20_retry2_model74_rejection.json
SHA-256 8283640cfeb640083c4af072b819795f27b47342c951b74f9edf67105f29be51

evaluation/stage71be_t0a_amp0075_cos006_ref062_b022_lead008_trust010_lr075_e20_retry2_model74_rejection.json
SHA-256 87719923f3d23a6e4fd9b3023b04600c29e136dc1950a9f9742c7bd813897f61

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_retry2_model74_rejection.json
SHA-256 9a36fbbcde6b0d3197016c95c55ec9f18cb3c14127a2feafdc08c7c55161e2cd
```

The acquisition fit had sampled `40%` strict standing, `30%` nominal
transfer, and `30%` boundary transfer. Because nominal passed with margin
while every sibling underfit the same boundary behavior, the next bounded
screen changes only the authorized behavior sampling. The plant, reset,
teacher, actor interface, trust region, optimizer depth, and stage gates are
unchanged. The launcher and runtime loader now SHA-bind the explicit cohort
fractions, and the checkpoint audit verifies that binding:

1. `40%` standing / `25%` nominal / `35%` boundary;
2. `40%` standing / `20%` nominal / `40%` boundary;
3. `40%` standing / `15%` nominal / `45%` boundary.

Each authorization restarts from the last passing same-lineage model 73,
uses teacher `scale=0.62`, `bias=0.24`, `lead=0.08`, resets optimizer and
exploration, freezes the actor core and normalizer, and permits exactly one
update to the same 112 adapter weights:

```text
evaluation/stage71be_t0a_amp0075_model73_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry3_authorization.json
SHA-256 eb3028488952e6c55791ffdfc2aeba0191e936a6943bb11cfc5b3b13add5f653

evaluation/stage71be_t0a_amp0075_model73_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s20n40b_retry3_authorization.json
SHA-256 1636ce086b0bbd106236351d74621df5f68690c9f6577215d24234e272250763

evaluation/stage71be_t0a_amp0075_model73_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s15n45b_retry3_authorization.json
SHA-256 7c98bc5e1bd90da61bb11482c531f13f7688eac722643230d29864dae4b9e562
```

All three independent A100 fits completed successfully. Their exact children
and interface audits are:

| Standing / nominal / boundary | Child SHA-256 | Action / parameter delta | Post-fit MSE | Clipped targets |
|---:|---|---:|---:|---:|
| `40 / 25 / 35` | `2812bb0a5c6c...58e0d3` | `0.009948 / 0.010000` | `1.14171e-6` | `2.6375%` |
| `40 / 20 / 40` | `11106397157b...17619e` | `0.009967 / 0.010000` | `1.13858e-6` | `2.6609%` |
| `40 / 15 / 45` | `a0cb0219cb0c...a12e4` | `0.010000 / 0.009729` | `1.19248e-6` | `2.6022%` |

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry3_model74_interface_audit.json
SHA-256 6280d2a6525b6ba53b105f96fadb502cd4303883f63a70395c8089f900ba9c55

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s20n40b_retry3_model74_interface_audit.json
SHA-256 7329f8c8ac55dd68f207c96f9444317276c501809b75fce366406e6efd1f145e

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s15n45b_retry3_model74_interface_audit.json
SHA-256 515f711065b8135d9ab230f448c083d482f9cafde83006d7a7c9ffd3217d4cef
```

Every audit confirms that only the declared adapter columns changed, standing
replay MSE remained zero, and the actor core, normalizer, exploration
distribution, neck sidecar, 14-action interface, and no-knee-clamp contract
remain unchanged. Full teacher-free nominal populations now run one exact
child per A100. Passing interface conformance still does not authorize a
stage transition.

The teacher-free nominal populations completed with zero falls and finite
physics:

| Standing / nominal / boundary | L/R ratio | Bias | Sine / cosine | Support error | Decision |
|---:|---:|---:|---:|---:|---|
| `40 / 25 / 35` | `0.93149` | `-0.013954` | `0.069355 / -0.013920` | `0.024992` | pass |
| `40 / 20 / 40` | `0.94111` | `-0.013656` | `0.069292 / -0.013829` | `0.024908` | pass |
| `40 / 15 / 45` | `0.89063` | `-0.013843` | `0.069192 / -0.013932` | `0.024958` | reject ratio |

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry3_model74_teacherfree_nominal64x20s.json
SHA-256 22d3d0c01ce09718ba4715e7ef60178f71ff8faaf7b13a4e340411fde92ac894

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s20n40b_retry3_model74_teacherfree_nominal64x20s.json
SHA-256 4db627af914f7cd1c4ec9ef39a01585c18eb168a27331bf18ca307bffd17fe90

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s15n45b_retry3_model74_teacherfree_nominal64x20s.json
SHA-256 6c33d0936be319d29a0c953d15fceeb883139b1c0e959fa1d94bfab328627ea1
```

The `45%` boundary allocation did not improve the hard case without cost: it
dropped nominal chirality balance below the same `0.90` requirement. That
exact child is rejected and may not be warm-started:

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s15n45b_retry3_model74_rejection.json
SHA-256 60e2cb6794b998e409e26e6134a71842f03c53bd9e5dfbe8c64324cfda556784
```

The two nominal survivors now run at the required `1.2 s` boundary on A100
0 and 1. In parallel, A100 2 runs strict standing retention on the stronger
`40 / 20 / 40` child. Boundary behavior, not interface fit or nominal loss,
will choose whether either exact child remains eligible.

Both survivors failed the teacher-free boundary despite zero falls:

| Standing / nominal / boundary | L/R ratio | Bias | Sine / cosine | Support error | Decision |
|---:|---:|---:|---:|---:|---|
| `40 / 25 / 35` | `0.78011` | `-0.010535` | `0.058071 / -0.016721` | `0.023921` | reject ratio and sine |
| `40 / 20 / 40` | `0.80518` | `-0.010627` | `0.058170 / -0.016793` | `0.024052` | reject ratio and sine |

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry3_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 658186feb5409e6ca43c859513d7585fdbabbcb652215ef55396e1bc7887e85e

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s20n40b_retry3_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 4a1698088f9bcccbe62a825baa777bb8174874a5b64285872198a07282c77c4a
```

The strict-standing population on `40 / 20 / 40` passed unchanged with zero
falls, maximum visual pitch/roll `0.000797/0.001586 rad`, minimum CoM margin
`0.111189 m`, and maximum planar displacement `0.001181 m`:

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s20n40b_retry3_model74_teacherfree_standing64x20s.json
SHA-256 3504cab3401722827526a3262b3e8b6e740321bd7dd57387fdd5d7e2c86b4a28
```

Standing preservation therefore works; faster-cadence identification does
not. Both exact children are rejected:

```text
evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry3_model74_rejection.json
SHA-256 1f0c4c288a651c49f4be8192cee7bab8adde41e3b74fe8870ef5fa91aa507fbc

evaluation/stage71be_t0a_amp0075_cos006_ref062_b024_lead008_trust010_lr075_e20_coh40s20n40b_retry3_model74_rejection.json
SHA-256 771063ba30df465839db7eb87507102445d965f7a40bc165d9d6a673449eee36
```

The repeated pattern is representation-level: the actor receives target phase
`[sin, cos]`, but at equal phase it has no explicit indication whether the
commanded period is `1.5 s` or `1.2 s`. Merely sampling the faster cohort more
often cannot resolve two commands that are observationally aliased.

The next evidence screen therefore adds an opt-in, width-preserving
`cadence-scaled-v1` interpretation of the existing two phase-clock channels:

```text
scale = 1 + gain * (reference_period / commanded_period - 1)
phase_clock = scale * [sin(phase), cos(phase)]
```

The scale is bounded to `[0.75, 1.25]`. At the `1.5 s` reference period the
observation is exactly the legacy phase clock, so nominal and standing inputs
are unchanged. At the `1.2 s` boundary, gains `0.25`, `0.50`, and `1.00`
produce magnitudes `1.0625`, `1.125`, and `1.25`. Both channels remain
mirror-odd and the actor/critic widths remain `108/122`; this does not consume
the two future T0b knee-error columns. Exact model 73 now screens the three
gains on independent A100s before any new update is authorized.

The first teacher-free diagnostic screen used the unchanged model 73 actor
with only the observation interpretation varied. All three populations
remained finite and had zero falls, but increasing clock gain beyond the
gentle range degraded the hard-boundary behavior:

| Cadence gain | L/R ratio | Bias | Sine / cosine | Decision |
|---:|---:|---:|---:|---|
| `0.25` | `0.88958` | `-0.010746` | `0.059279 / -0.016949` | nearest; continue gentle screen |
| `0.50` | `0.79375` | `-0.011373` | `0.058298 / -0.015849` | reject gain |
| `1.00` | `0.70417` | `-0.012659` | `0.058527 / -0.014121` | reject gain |

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g025_boundary60x10s.json
SHA-256 1571c06d554c5765ea88028a4e96c3b71aa64584871ca3a8160d17a141b102c5

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g050_boundary60x10s.json
SHA-256 af1ea8599f1fb73f1cf5c3e2976605a02b92e8b24d916f9c3147b479ef4788ad

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g100_boundary60x10s.json
SHA-256 d23bf94ffcbb033bff20300ea532890a4f65d90a54aa3dac3bf0219574a02862
```

The complete `64 x 20 s` acquisition-only hard-boundary screen then compared
gentle gains `0.15`, `0.20`, and `0.25` with the already selected bounded
reference (`scale=0.62`, `bias=0.24`, `lead=0.08`). All three passed the
acquisition metrics with zero falls:

| Cadence gain | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `0.15` | `0.91827` | `-0.010150` | `0.061498 / -0.015903` | `0.023838` |
| `0.20` | `0.95825` | `-0.010288` | `0.061605 / -0.015973` | `0.023885` |
| `0.25` | `0.94904` | `-0.010243` | `0.061646 / -0.015948` | `0.023813` |

Gain `0.20` is selected: it has the strongest bilateral milestone ratio
without the higher-gain degradation seen in the teacher-free diagnostic.
This is acquisition evidence only; it does not promote model 73 or authorize
walking. Its nominal-parity, strict-standing, and teacher-free baseline
populations must complete before a cadence-aware child can be authorized.

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_ref062_b024_lead008_acquisition_boundary1p2_64x20s.json
SHA-256 3f82407f798be4555bdaf718ecf2d8925fafccd33dd176a44bffcef58cbba53e

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g020_ref062_b024_lead008_acquisition_boundary1p2_64x20s.json
SHA-256 e7cd8ff26a724add7073cdfbe2de64a92b1e6c4e4cb2a93f602c79ee5092269e

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g025_ref062_b024_lead008_acquisition_boundary1p2_64x20s.json
SHA-256 d9b5e9e19cc9a16d1df957e63a7c61477123d0d6bae0d336273d7891bec693c4
```

The selected gain `0.20` then passed its complete nominal-parity and
strict-standing acquisition populations. The unchanged teacher-free parent
failed the hard boundary, confirming that the new observable makes the
behavior identifiable but does not inject it into the old weights:

| Population | L/R ratio | Sine / cosine | Standing | Falls | Decision |
|---|---:|---:|---|---:|---|
| assisted nominal `1.5 s` | `0.97310` | `0.071981 / -0.012437` | acquisition-only | `0` | pass |
| assisted boundary `1.2 s` | `0.95825` | `0.061605 / -0.015973` | acquisition-only | `0` | pass |
| assisted strict standing | n/a | n/a | pass | `0` | pass |
| parent teacher-free boundary | `0.86220` | `0.059101 / -0.017328` | n/a | `0` | fail, update required |

Strict standing retained maximum visual pitch/roll
`0.000797 / 0.001586 rad`, minimum CoM polygon margin `0.111189 m`, and
maximum planar displacement `0.001181 m`.

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g020_ref062_b024_lead008_acquisition_nominal64x20s.json
SHA-256 037254d3dd868189bfcfff6641dfb6026f608732c132946835ed7f435814813a

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g020_ref062_b024_lead008_acquisition_standing_behaviorgated64x20s.json
SHA-256 5b975e094a406d9b47442f95e1f5e64d3d4b964417ee99ad5705a2a85fad1791

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g020_teacherfree_boundary1p2_64x20s.json
SHA-256 4d1849e870e05cbdc34537c8aa1f2a04d65d54a09c4c6899fccc7c08a4fc3efb
```

Three independent, single-update children were authorized from exact model
73. All use the width-preserving `cadence-scaled-v1` clock at gain `0.20`,
the same teacher and trust region, and `40%` strict standing. They vary only
the nominal/boundary fit fractions:

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s30n30b_retry4_authorization.json
SHA-256 f925ceee9f755621c29152036de1bdac0159192e205e87752d2d8dc118ad9db1

evaluation/stage71be_t0a_amp0075_model73_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry4_authorization.json
SHA-256 12021b1f57ebcba35990101fd6fa91cc04e808fa3b1663c704979731e1485d09

evaluation/stage71be_t0a_amp0075_model73_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s20n40b_retry4_authorization.json
SHA-256 e05cc7d708563d47eda9bcc0113f3e6cc6b77365db43e98b678e1e2722c1a3e6
```

All three A100 fits completed. The `30/30` and `25/35` children passed their
complete interface audits. Each changed exactly the authorized 112 adapter
weights, preserved the actor core, normalizer, exploration distribution,
standing replay, neck sidecar, 14-action interface, and no-knee-clamp
contract:

| Nominal / boundary | Child SHA-256 | Action / parameter delta | Post-fit MSE |
|---:|---|---:|---:|
| `30 / 30` | `cdf448047aed...d2d62ec` | `0.009549 / 0.010000` | `1.12025e-6` |
| `25 / 35` | `fbbed5186e53...72b67a25` | `0.009667 / 0.010000` | `1.10433e-6` |

```text
evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s30n30b_retry4_model74_interface_audit.json
SHA-256 0f4f7614d1b3efd0378c1ab2282f89f63a89498e2be4c378f4c2434d91f93dc0

evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry4_model74_interface_audit.json
SHA-256 707a64dca0a1d7afd5e594453f4880ad90c3880f3f7d5c6e1ffa8bf0577a88b7
```

The `20/40` child was rejected before behavior evaluation: one float32
adapter element measured `0.0100000016391`, exceeding the authorization's
exact `0.0100000000` parameter-delta ceiling by `1.639e-9`. This is tiny but
the checkpoint contract is intentionally fail-closed. It may not be used as
a parent:

```text
evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s20n40b_retry4_model74_rejection.json
SHA-256 0c42c47b285d513e4a16987367ca38424e64cdc82bd3f54a0c58f2bf1c239709
```

Full teacher-free nominal populations now evaluate the two eligible siblings
while a third A100 runs strict-standing retention on the stronger boundary
fit. Passing fit telemetry remains insufficient for behavioral promotion.

Both eligible cadence-aware children passed the complete teacher-free nominal
population with zero falls and finite physics:

| Nominal / boundary | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `30 / 30` | `0.94832` | `-0.013941` | `0.069559 / -0.013847` | `0.024906` |
| `25 / 35` | `0.92788` | `-0.013719` | `0.069171 / -0.013680` | `0.024866` |

The `25/35` child also passed strict standing with zero falls, maximum visual
pitch/roll `0.000797 / 0.001586 rad`, minimum CoM margin `0.111189 m`, and
maximum planar displacement `0.001181 m`.

```text
evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s30n30b_retry4_model74_teacherfree_nominal64x20s.json
SHA-256 6c6c2b47e7846d25db19f594a1e075a75f52f97a4e0d7db017d5c295a4fc4bdb

evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry4_model74_teacherfree_nominal64x20s.json
SHA-256 79825e1321f12793d1b99823a907072222ba7a2e60d2802a6ad7e6d2cb9c5fa9

evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry4_model74_teacherfree_standing64x20s.json
SHA-256 e02d8f25274033de2b8bf090c4dec022bb7a214770910842c69a15b0a6f65fa7
```

Both exact survivors now run the decisive teacher-free `1.2 s` boundary
population. In parallel, the third A100 completes strict-standing evidence
for `30/30` so either boundary winner has a complete deterministic record.

Both cadence-aware children failed the teacher-free `1.2 s` boundary despite
zero falls, finite physics, safe posture, and passing strict standing:

| Nominal / boundary | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `30 / 30` | `0.82709` | `-0.010955` | `0.058981 / -0.016548` | `0.023782` |
| `25 / 35` | `0.81358` | `-0.011018` | `0.058692 / -0.016620` | `0.023953` |

```text
evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s30n30b_retry4_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 0d49cc4ce50c397262cf7ad2c1b72c97c78f6a749c31e4b15a4f86de94a6d8f7

evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry4_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 1e6aefdd5101ca051b747340196a797736fb428d8168456d01b3e5ff42cb58dd

evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s30n30b_retry4_model74_teacherfree_standing64x20s.json
SHA-256 214f3e43474e518db9feb6bee0d6ad3d81e83ca5b4adc8b02df11052e146926e
```

Both exact children are rejected and may never be used as parents:

```text
evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s30n30b_retry4_model74_rejection.json
SHA-256 c62cd1788514d7ef477c4ca25cd4cd78568d178b2a344f74b82d6bef2c2d80a0

evaluation/stage71be_t0a_amp0075_cadenceg020_ref062_b024_lead008_trust010_lr075_e20_coh40s25n35b_retry4_model74_rejection.json
SHA-256 3c4d1fb0d9cac808f1b20ffb02f36d2a4e3d9a9ac7c1d0dc04737a2f62d382a3
```

The adapter-delta audit explains why merely repeating the fit is not
authorized. Both siblings spent substantial update norm on correlated
measured support/error columns, while the analytical acquisition delta itself
is exactly spanned by only the active `TRANSFER_T0` mode column and the two
phase-clock columns. The cosine-clock column hit the `0.01` trust boundary in
both fits. This lets nominal behavior pass but does not preserve the intended
cadence response outside the rollout correlations.

The next screen therefore returns to exact model 73 and first maps complete
teacher-free boundary behavior at clock gains `0.10`, `0.15`, and `0.25`.
The continuation loader and audit now recognize a narrower, explicit
`t0_reference_basis_no_bias` scope (`[99, 106, 107]`) only when paired with
the cadence-scaled clock contract. This scope does not authorize a fit by
itself; the gain screen and new acquisition evidence must select and bind any
future update.

The complete `64 x 20 s` teacher-free parent map selected gain `0.15`:

| Cadence gain | L/R ratio | Bias | Sine / cosine | Support error |
|---:|---:|---:|---:|---:|
| `0.10` | `0.86819` | `-0.010754` | `0.059149 / -0.017617` | `0.022480` |
| `0.15` | `0.88314` | `-0.011003` | `0.059311 / -0.017617` | `0.022483` |
| `0.25` | `0.82901` | `-0.011129` | `0.058932 / -0.016852` | `0.022622` |

Every population had zero falls and finite physics. Gain `0.15` is closest
to both hard-boundary thresholds without the overdrive seen at `0.25`.

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g010_teacherfree_boundary1p2_64x20s.json
SHA-256 2cac39c325f7becd1ec50dc4b62ac5ae138f816ec97a1e0381d0c12622b244b1

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_teacherfree_boundary1p2_64x20s.json
SHA-256 a588559badd5ed921b358e1496700edcabb644cff572961d27222b16c84dc640

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g025_teacherfree_boundary1p2_64x20s.json
SHA-256 dc97ab5a4eb36c9b06c540020d9d7f02406c42937d7e5167200301a4a1c82c8f
```

The gain-`0.15`, scale-`0.62` assisted boundary had already passed at a
`0.91827` L/R ratio and `0.061498` support sine. Before fitting the restricted
basis, three short acquisition screens now test reference scales `0.30`,
`0.45`, and `0.55` at fixed bias `0.24` and lead `0.08`. The purpose is to
select the weakest correction that crosses the gate, reducing both adapter
delta and correlation risk.

The short correction screen selected scale `0.55`:

| Reference scale | L/R ratio | Bias | Sine / cosine | Interpretation |
|---:|---:|---:|---:|---|
| `0.30` | `0.94375` | `-0.007235` | `0.057140 / -0.014555` | harmonic too weak |
| `0.45` | `0.96458` | `-0.008248` | `0.059359 / -0.014763` | harmonic still below `0.060` |
| `0.55` | `0.99792` | `-0.008927` | `0.060822 / -0.015083` | first harmonic crossing |

The ten-second screens cannot satisfy the full gate's ten-milestones-per-side
requirement by construction, so their aggregate `passed` fields remain false.
They are selection diagnostics only; the reported harmonic and chirality
metrics select the full evidence candidate.

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_ref030_b024_lead008_acquisition_boundary1p2_60x10s.json
SHA-256 98abbe9dbcf60dd57500ca2e89fb0e9bca907aefdd0ae0c83623167d6ab691c6

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_ref045_b024_lead008_acquisition_boundary1p2_60x10s.json
SHA-256 b338d805f6ff867bb5891be797d198525e28f43b554678c7ce09332e276b93f4

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_ref055_b024_lead008_acquisition_boundary1p2_60x10s.json
SHA-256 4af3f9eaf80468cea6b3547501ea480ef274184bfef799ded8bd93b8c7f67e6b
```

Gain `0.15`, reference scale `0.55`, bias `0.24`, and phase lead `0.08`
now run their required full nominal, boundary, and behavior-gated standing
populations on the three A100s. Only those complete artifacts may authorize
the restricted-basis fit.

All three complete gain-`0.15` / scale-`0.55` acquisition populations passed
with zero falls:

| Population | L/R ratio | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---|
| nominal `1.5 s` | `0.98345` | `-0.012298` | `0.070683 / -0.012117` | pass |
| boundary `1.2 s` | `0.94742` | `-0.009642` | `0.060557 / -0.015739` | pass |
| strict standing | n/a | n/a | n/a | pass |

Strict standing again retained zero falls, maximum visual pitch/roll
`0.000797 / 0.001586 rad`, minimum CoM margin `0.111189 m`, and maximum
planar displacement `0.001181 m`.

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_ref055_b024_lead008_acquisition_nominal64x20s.json
SHA-256 ea39ac180d5adcb2a5b57e52c972c8619105da5827ce0547d82615969aba6dd8

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_ref055_b024_lead008_acquisition_boundary1p2_64x20s.json
SHA-256 6b9916e2f254c1db4d839e61626bcabf8980c790837241f56efcb1ba9dc0d27f

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_ref055_b024_lead008_acquisition_standing_behaviorgated64x20s.json
SHA-256 1b4afd4eacd97a79021f78b6afbb63955e662fdd6c20b936ac8d6f32fc21bf32
```

Three independent restricted-basis children are authorized from exact model
73. They hold gain, teacher, fit depth, behavior cohorts, and the
`[99, 106, 107]` mode/sine/cosine feature basis fixed. Only the independent
action/parameter trust ceiling varies (`0.003`, `0.006`, `0.009`):

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_basis_trust003_lr075_e20_retry5_authorization.json
SHA-256 45ef8c9dda3df28ac5e4136038c064f6cd3c263ca1f67bb794c3cdfb8789e738

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_basis_trust006_lr075_e20_retry5_authorization.json
SHA-256 e84f57357d9cc2f55e3c294387e5940bf47d27c54634b15a292cc1b0fc986bdf

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_basis_trust009_lr075_e20_retry5_authorization.json
SHA-256 b1b859a759bbdd0099729a80fca00e2d5eaf0cdddae8700e09c37f6127ab8080
```

The trust-region scaler now keeps an active bound one part per million inside
its mathematical ceiling before applying a float32 update. The independent
audit remains exact; it was not relaxed. Forty focused contract, symmetry,
cohort, checkpoint-loader, and adapter tests pass.

All three restricted-basis fits completed and passed interface audit:

| Trust ceiling | Child SHA-256 | Action / parameter delta | Post-fit MSE |
|---:|---|---:|---:|
| `0.003` | `833cdaa67651...8fd9eb5` | `0.000813 / 0.002999997` | `6.39574e-6` |
| `0.006` | `7cda0bbb65e2...fba9600c` | `0.001626 / 0.005999994` | `4.75135e-6` |
| `0.009` | `dff70fe4d296...3e873baa` | `0.002439 / 0.008999992` | `3.44026e-6` |

Every audit confirms exactly 42 changed weights across all 14 action rows and
only columns `[99, 106, 107]`. The actor core, actor normalizer, exploration
distribution, adapter bias, neck sidecar, 14-action width, no-knee-clamp
contract, and standing replay remain unchanged.

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_basis_trust003_lr075_e20_retry5_model74_interface_audit.json
SHA-256 59e85dfa644645e0557e4b3e89a57b02d27f3a8e9521f8ee4bf9899320681fc6

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_basis_trust006_lr075_e20_retry5_model74_interface_audit.json
SHA-256 9768b8233482935918a813a6324ea17d5f4999edfc393e112f038fd6f19e83cd

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_basis_trust009_lr075_e20_retry5_model74_interface_audit.json
SHA-256 c3275e213544f35a43dac2d109a8a282c29ce95d47cccd1b259d77660046eef8
```

The three exact children now run complete teacher-free nominal populations,
one per A100. Their different fit losses are not promotion evidence.

All three restricted-basis children failed the teacher-free nominal early-exit
gate with zero falls:

| Trust ceiling | L/R ratio | Bias | Sine / cosine | Decision |
|---:|---:|---:|---:|---|
| `0.003` | `0.70913` | `-0.015118` | `0.065547 / -0.012455` | reject |
| `0.006` | `0.78245` | `-0.015096` | `0.066476 / -0.012146` | reject |
| `0.009` | `0.78005` | `-0.015795` | `0.067791 / -0.011792` | reject |

The oscillatory harmonic improved monotonically, but the constant
TRANSFER_T0-mode correction pushed static bias to or beyond the `0.015`
limit and starved left milestones. No boundary or standing evaluation is
spent on a nominal failure.

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_basis_trust003_lr075_e20_retry5_model74_teacherfree_nominal64x20s.json
SHA-256 9be48b0ea5d6665dfc3320fa1fb1949fece46a3a33d0fb141cad1dadf0fa3494

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_basis_trust006_lr075_e20_retry5_model74_teacherfree_nominal64x20s.json
SHA-256 20dc7417d7e3f8bf850f43c487c47b158f054f6a568e1944715cf7bfb133cfc1

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_basis_trust009_lr075_e20_retry5_model74_teacherfree_nominal64x20s.json
SHA-256 95780457a26fbf6dc616745a2b0238ee61e566917a7ed0f490455a367fc7cb0c
```

All exact children are rejected and ineligible as parents:

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_basis_trust003_lr075_e20_retry5_model74_rejection.json
SHA-256 c506ed477ee93089e3b916500cde653fe1a44cbf17d79e2412d0c7c0a44ddd48

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_basis_trust006_lr075_e20_retry5_model74_rejection.json
SHA-256 9e5432db3a864329de610243d5065077797d212343cadbbab02b8ca8eb829905

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_basis_trust009_lr075_e20_retry5_model74_rejection.json
SHA-256 6fdee92140db32e7651529a5bfb83802d044ec28ef9193221fd14bcf09d9c0de
```

The next diagnostic separates the analytical reference into its oscillatory
and static components on exact model 73: nominal phase-only, nominal
bias-only, and boundary phase-only populations run in parallel. This will
determine whether to exclude the mode column entirely or replace it with a
measured support-error centering basis.

The component ablation produced a clear separation:

| Population | L/R ratio | Bias | Sine / cosine | Interpretation |
|---|---:|---:|---:|---|
| nominal phase-only | `0.95373` | `-0.016399` | `0.072509 / -0.012883` | harmonic and chirality pass, static bias fails |
| nominal bias-only | `0.79474` | `-0.006808` | `0.057101 / diagnostic` | static centering improves, harmonic fails |
| boundary phase-only | `0.96458` | `-0.013631` | `0.063267 / -0.016818` | boundary phase response passes |

Every diagnostic retained zero falls. The constant behavior-mode column is
therefore not an acceptable static-correction carrier: it aliases cohort
identity and harms left/right milestone balance. Static correction must be
routed through measured support state, support error, transfer target, and
behavior feedback, while phase remains on the mirrored sine/cosine clock.

```text
evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_component_nominal_phaseonly_60x10s.json
SHA-256 7ab347fb4761b30eef10d131d7b1bbfd7d982577e614769021da46eea0103079

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_component_nominal_biasonly_60x10s.json
SHA-256 9817558d5589237250284b75435e90cd1521922d66bc462810b9cebdfca84b43

evaluation/stage71be_t0a_e20_model73_amp0075_cadenceclock_g015_component_boundary1p2_phaseonly_60x10s.json
SHA-256 449941106687b063dcaa880ebc34d08fe1b141a8b9621093d0b2bccaf8ae489a
```

The authorization contract now exposes the explicit
`t0_feedback_phase_basis_no_bias` scope. It permits exactly columns
`[93, 94, 95, 96, 97, 106, 107]` and requires the cadence-scaled phase
contract. It deliberately excludes the constant mode column `99`.
Forty focused adapter, symmetry, cohort, checkpoint-contract, and loader tests
pass after the scope addition.

Three children were authorized from exact model 73 with identical
gain-`0.15`, scale-`0.55`, bias-`0.24`, lead-`0.08`, `40/30/30` cohorts,
twenty fit epochs, and `7.5e-5` learning rate. Only the independent
action/parameter trust ceiling varies:

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_feedbackphase_trust003_lr075_e20_retry6_authorization.json
SHA-256 ab7daab44d04557206a2071d7a333e8ffa4261023ff7ffccb0e20150a11930f6

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_feedbackphase_trust006_lr075_e20_retry6_authorization.json
SHA-256 fd69561d4f92007a17ca50c70249ab98d209d14998d46825e4008b436e2ca186

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_feedbackphase_trust009_lr075_e20_retry6_authorization.json
SHA-256 cb1bcd9f3cd1fbaedc2db27d644a61b932b8a2f1dcac0c8d3820298b0b371df6
```

All three fits completed and passed the exact checkpoint-interface audit:

| Trust ceiling | Child SHA-256 | Action / parameter delta | Post-fit MSE |
|---:|---|---:|---:|
| `0.003` | `0d379ec89493...1830b48` | `0.002811 / 0.002999999` | `4.90089e-6` |
| `0.006` | `b0c1260508a5...82e4b8f` | `0.005622 / 0.005999994` | `2.47879e-6` |
| `0.009` | `c2fcd002eb41...09f77b0` | `0.008433 / 0.008999988` | `1.10425e-6` |

Each audit found exactly 98 changed weights: all 14 action rows across only
the seven authorized feedback/phase columns. Actor core, normalizers,
exploration distribution, adapter bias, 14-action interface, residual scale
`0.20`, absence of a load-gated knee clamp, and the independent neck sidecar
remain unchanged.

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_feedbackphase_trust003_lr075_e20_retry6_model74_checkpoint_audit.json
SHA-256 caa0f5b21a4bd4f061c36ba5accc0affcafced5c7253d24ca6a2171bb5fab71e

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_feedbackphase_trust006_lr075_e20_retry6_model74_checkpoint_audit.json
SHA-256 f3a41daa31ddb033e4cda467945b68ae506c37f592b333f00425ca9140f1055a

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_feedbackphase_trust009_lr075_e20_retry6_model74_checkpoint_audit.json
SHA-256 6e4f34a840493e69fa802415804c2ebc2030f1a895d99ab537ef35016c30d6c5
```

The complete teacher-free nominal populations then separated the three trust
levels:

| Trust ceiling | L/R ratio | Left / right milestones | Bias | Sine / cosine | Decision |
|---:|---:|---:|---:|---:|---|
| `0.003` | `0.77885` | `10.125 / 13.0` | `-0.013968` | `0.065340 / -0.012881` | reject |
| `0.006` | `0.85817` | `11.156 / 13.0` | `-0.013678` | `0.066889 / -0.012970` | reject |
| `0.009` | `0.90144` | `11.719 / 13.0` | `-0.013512` | `0.068174 / -0.013589` | nominal pass |

All three populations had zero falls, finite physics, full bilateral contact,
and more than `0.110 m` minimum CoM support margin. Only trust `0.009`
crossed the hard `0.90` left/right milestone ratio; its margin is just
`0.00144`, so it remains provisional pending the faster-cadence boundary,
strict-standing retention, and MANUAL review.

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_feedbackphase_trust003_lr075_e20_retry6_model74_teacherfree_nominal64x20s.json
SHA-256 15cd2f2e525b944d80b40aae73c299c77dd0bf7b91401459389f893b89a253f3

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_feedbackphase_trust006_lr075_e20_retry6_model74_teacherfree_nominal64x20s.json
SHA-256 d40d1d50a7cfaa5377723e0080fb64cb5a808557379984a993ad914c90ae1a66

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_feedbackphase_trust009_lr075_e20_retry6_model74_teacherfree_nominal64x20s.json
SHA-256 dc8ae85d1f81a519a019d64f2bab54ba4f5652fc888f7a15df68c91eb7e65240
```

Trust-`0.003` and trust-`0.006` are SHA-bound rejected children and may never
be warm-start parents:

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_feedbackphase_trust003_lr075_e20_retry6_model74_rejection.json
SHA-256 895804f0cc181f1bda17746e405cbc5cacd355948cd45b4030e7ae302c47e999

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_feedbackphase_trust006_lr075_e20_retry6_model74_rejection.json
SHA-256 518a14d3b9f053d31b8371c49cad84d2058b16188b721ce3dcab146e7cb1808d
```

The sole nominal survivor completed strict standing, an intermediate `1.35 s`
cadence diagnostic, and the decisive `1.2 s` boundary population concurrently
on the three A100s:

| Population | L/R ratio | Left / right milestones | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.50 s` | `0.90144` | `11.719 / 13.0` | `-0.013512` | `0.068174 / -0.013589` | pass |
| intermediate `1.35 s` | `0.83958` | `12.594 / 15.0` | `-0.013209` | `0.065153 / -0.016150` | fail |
| boundary `1.20 s` | `0.77896` | `12.609 / 16.188` | `-0.010448` | `0.057608 / -0.015713` | fail |
| strict standing | n/a | n/a | n/a | n/a | pass |

The faster periods retained zero falls, finite physics, safe torso posture,
and over `0.109 m` CoM support margin. The failure is behavioral: right
milestones accelerate while left milestones saturate, and by `1.2 s` the
support harmonic also falls below `0.060`. Strict standing retained maximum
visual pitch/roll `0.000797 / 0.001586 rad`, minimum CoM margin `0.111189 m`,
and maximum planar displacement `0.001181 m`.

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_feedbackphase_trust009_lr075_e20_retry6_model74_teacherfree_period1p35_64x20s.json
SHA-256 7b13b7284ed17f44c3a3ad28244e759f66fc3c60e5883efacff1ee160a5d20d4

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_feedbackphase_trust009_lr075_e20_retry6_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 32f86d96d6aa4d66522a8bd57424928ee8f0dcc6f28b81fe0bbaaddb6271fec6

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_feedbackphase_trust009_lr075_e20_retry6_model74_teacherfree_standing64x20s.json
SHA-256 e87513be8b2b1c49966780918fc73c5fceced684e88ad56d4ce4648201e2c14c
```

The exact child is rejected and ineligible as a parent:

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_feedbackphase_trust009_lr075_e20_retry6_model74_rejection.json
SHA-256 ebaae6bffa716cf7e9b48539ff04aaad6986698325a91a7dbad5ea42fbf5d14f
```

The joint fit fixed nominal centering but still let correlated feedback
features absorb part of the cadence correction. The next authorized
experiment must separate the two components during fitting: phase-only target
projection onto the mirrored sine/cosine columns, then static centering
projection onto measured support/target feedback with phase columns frozen.
It must restart from the last passing model-73 anchor, not any rejected
model-74 child.

The separated fit is implemented as
`orthogonal-phase-then-feedback-v1`.  It first fits only mirrored phase-clock
columns `[106, 107]` to the phase-only target, resets Adam, freezes that
block, and then fits measured support/target feedback columns
`[93, 94, 95, 96, 97]` to the complete target.  The explicit authorization
scope is `t0_orthogonal_phase_feedback_no_bias`; the mode column and adapter
bias remain excluded.  The first launch exposed a static-reference batch
shape bug before any update or checkpoint was produced.  Expanding the
14-action static reference to the rollout batch fixed it.  Forty-three
focused adapter, behavior-cohort, symmetry, and checkpoint-contract tests
pass.

Three clean retry-7b children restarted independently from exact model 73:

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_orthogonal_trust006_lr075_e20_retry7_authorization.json
SHA-256 c87ce9080b09cd0a0229e3c7e689db4e9ff0b6366d782e279d48d64b3f3019f0

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_orthogonal_trust009_lr075_e20_retry7_authorization.json
SHA-256 afab6650e19ee2457b560e13a16c290a5b4462f1c641059772644121ba06371b

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_orthogonal_trust010_lr075_e20_retry7_authorization.json
SHA-256 79c0ddb1e4f97a83291a6370cf159e42d5e3102e5e62385a21b49a97c4380c9e
```

Every interface audit passed with exactly 98 changed weights on the seven
authorized columns.  Both fit blocks improved independently:

```text
phase target MSE     8.31333e-6 -> 2.83089e-6
feedback target MSE  2.94752e-6 -> 7.20286e-7
proposed action delta             0.00965405
proposed parameter delta          0.01127337
```

The bounded children nevertheless missed the complete teacher-free nominal
symmetry gate:

| Parameter cap | Realized action / parameter delta | Applied fit | L/R ratio | Left / right milestones | Bias | Sine / cosine | Decision |
|---:|---:|---:|---:|---:|---:|---:|---|
| `0.006` | `0.005138 / 0.005999995` | `53.2%` | `0.81851` | `10.641 / 13.0` | `-0.013918` | `0.066841 / -0.013128` | reject |
| `0.009` | `0.007707 / 0.008999990` | `79.8%` | `0.89663` | `11.656 / 13.0` | `-0.013399` | `0.068001 / -0.012946` | reject |
| `0.010` | `0.008564 / 0.009999989` | `88.7%` | `0.89423` | `11.625 / 13.0` | `-0.013160` | `0.068409 / -0.012690` | reject |

All three retained zero falls, full bilateral contact, finite physics, safe
torso posture, and over `0.110 m` CoM support margin.  The evidence isolated
the remaining limitation to the parameter cap: the proposed action change
was already below the independent `0.010` action ceiling, while the proposed
parameter change was `0.01127337`.

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_orthogonal_trust006_lr075_e20_retry7b_model74_checkpoint_audit.json
SHA-256 cd838ee133a2c8692256b970ddc8c5ce0ed28d9ed1d2ca66d13f4f8183018515

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_orthogonal_trust009_lr075_e20_retry7b_model74_checkpoint_audit.json
SHA-256 dfef55d6569b8034d8dc3f3278b0dca6a3c99a5fee21376386070f3684471c0c

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_orthogonal_trust010_lr075_e20_retry7b_model74_checkpoint_audit.json
SHA-256 5cbcadd2bd2b1af5292484ad95f5443f28a654f16b2ddd5dca6d2c907dd8c8c0

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_trust006_lr075_e20_retry7b_model74_teacherfree_nominal64x20s.json
SHA-256 4ea9b7f60311d808130dd79f40c7f74b12e4b756ecd920551f8f02b444b24191

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_trust009_lr075_e20_retry7b_model74_teacherfree_nominal64x20s.json
SHA-256 0d597433c6a927022a11486734c879bc54b514fe745fbe001a317eac8a9bbfc2

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_trust010_lr075_e20_retry7b_model74_teacherfree_nominal64x20s.json
SHA-256 49dde96e20431dbc479965ff0d2f8729c4d55cf8ef6a8b3757075d05fc26f50f
```

All three exact retry-7b children are SHA-bound rejected children and may
never be warm-start parents:

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_trust006_lr075_e20_retry7b_model74_rejection.json
SHA-256 c29169a8345fad1d524b772ac81bb6ca03601fbc130cdfee111b3d04596363d5

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_trust009_lr075_e20_retry7b_model74_rejection.json
SHA-256 0a3511fd8136b149211c6224d244bc822b80a7c84f783bf179d8d07c065ea130

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_trust010_lr075_e20_retry7b_model74_rejection.json
SHA-256 a422db263a4e04ccd7e95927c077a7d5360a6f89c9c54df5fe49e77a069787fc
```

Retry 8 therefore held the action ceiling at `0.010` and swept only the
independent parameter ceiling through `0.0105`, `0.0110`, and `0.0120`.
All three authorizations passed fail-closed preflight and all children again
restarted from exact model 73:

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0105_lr075_e20_retry8_authorization.json
SHA-256 76e0740d7153950a68d1ca843972914f4865a4af02e25348f3a8baed4941a344

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0110_lr075_e20_retry8_authorization.json
SHA-256 e925185aebe444cc57d19978550af4941e1d79da66c507f852dc232840878993

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0120_lr075_e20_retry8_authorization.json
SHA-256 378b9f7a5e3c22008b27b25063a8ea465ab0405b9dcbb276296b4308bee47fb4
```

The exact interface audits passed:

| Parameter cap | Child SHA-256 | Action / parameter delta | Applied fit | Post-fit MSE |
|---:|---|---:|---:|---:|
| `0.0105` | `5a1edf25a43f...c71312c5e` | `0.008992 / 0.010499990` | `93.1%` | `8.24873e-7` |
| `0.0110` | `dcb96cb2e77b...0ec2918b7d` | `0.009420 / 0.010999987` | `97.6%` | `7.50201e-7` |
| `0.0120` | `90fc130ec2d1...35786c3cc` | `0.009654 / 0.011273367` | `100%` | `7.20286e-7` |

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_orthogonal_act010_param0105_lr075_e20_retry8_model74_checkpoint_audit.json
SHA-256 c8d037dfdb83efa472eefd95e8d810f5f3f69b207dba29dbc76f3e8fc25fb8e3

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_orthogonal_act010_param0110_lr075_e20_retry8_model74_checkpoint_audit.json
SHA-256 5a4e4178de6f3405472d947beeae156c923280f853aa0a0b01e47a2ee1d87efc

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_orthogonal_act010_param0120_lr075_e20_retry8_model74_checkpoint_audit.json
SHA-256 93751e51872698860b0773f8a7422bdde4265746c8e0f4d4ae67001825267126
```

All three retry-8 children passed the complete teacher-free nominal
population with zero falls:

| Parameter cap | L/R ratio | Left / right milestones | Bias | Sine / cosine |
|---:|---:|---:|---:|---:|
| `0.0105` | `0.91466` | `11.891 / 13.0` | `-0.013328` | `0.068440 / -0.013483` |
| `0.0110` | `0.92067` | `11.969 / 13.0` | `-0.013133` | `0.068729 / -0.013124` |
| `0.0120` | `0.91466` | `11.891 / 13.0` | `-0.013208` | `0.068951 / -0.013300` |

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0105_lr075_e20_retry8_model74_teacherfree_nominal64x20s.json
SHA-256 f91ce1d14eb8b5405023bb6d85253bc74bfe3ad3230b13cbc9581d9d8744788c

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0110_lr075_e20_retry8_model74_teacherfree_nominal64x20s.json
SHA-256 0011571af4324453616ea863423f28c67303dfce7ba3f60d15d0931ced5f14d0

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0120_lr075_e20_retry8_model74_teacherfree_nominal64x20s.json
SHA-256 919df24be909e39e011abbabfbddfcfc2e9e146ab487afc344dafd98b06ba193
```

The `0.0110` cap was the strongest nominal sibling and passed strict standing
unchanged: zero falls, maximum visual pitch/roll
`0.000797 / 0.001586 rad`, minimum CoM margin `0.111189 m`, and maximum
planar displacement `0.001181 m`.  It did not preserve bilateral transfer
at faster cadence:

| Population | L/R ratio | Left / right milestones | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.50 s` | `0.92067` | `11.969 / 13.0` | `-0.013133` | `0.068729 / -0.013124` | pass |
| intermediate `1.35 s` | `0.85417` | `12.813 / 15.0` | `-0.012848` | `0.065838 / -0.015965` | fail |
| boundary `1.20 s` | `0.80766` | `13.188 / 16.328` | `-0.010466` | `0.058225 / -0.015617` | fail |
| strict standing | n/a | n/a | n/a | n/a | pass |

The cadence populations retained zero falls, finite physics, full bilateral
contact, safe torso posture, and more than `0.109 m` CoM support margin.
The failure is cadence-dependent support exchange: right milestones speed up
more than left milestones, and the `1.20 s` harmonic falls below `0.060`.

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0110_lr075_e20_retry8_model74_teacherfree_standing64x20s.json
SHA-256 ac3c44daafdd588fa7950609f33a5fef49654653a67f6aeb683880b39fb7c9d5

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0110_lr075_e20_retry8_model74_teacherfree_boundary1p35_64x20s.json
SHA-256 4ddcd691b73d0776bb7c56f884802545b7a43e37fb5605e5e5781bbf6a232f25

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0110_lr075_e20_retry8_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 aba62d45772b4dacd1dbc8fe87fe9628dd07fb3b9d508fead8a439caeaf15e6b
```

This candidate is not promoted.  The other two nominal-passing siblings then
completed their hard-boundary screens:

| Parameter cap | Population | L/R ratio | Left / right milestones | Bias | Sine / cosine | Decision |
|---:|---|---:|---:|---:|---:|---|
| `0.0105` | boundary `1.20 s` | `0.77426` | `12.594 / 16.266` | `-0.010583` | `0.057771 / -0.015719` | fail |
| `0.0120` | intermediate `1.35 s` | `0.85208` | `12.781 / 15.0` | `-0.013002` | `0.065759 / -0.016100` | fail |
| `0.0120` | boundary `1.20 s` | `0.79924` | `13.063 / 16.344` | `-0.010410` | `0.058420 / -0.016223` | fail |

Every boundary population retained zero falls, finite physics, safe posture,
and at least `0.109 m` CoM support margin.  All three independently trained
retry-8 children therefore fail the same cadence-dependent bilateral
behavior: the right milestone count accelerates more than the left, while the
`1.20 s` support sine falls below the `0.060` floor.

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0105_lr075_e20_retry8_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 ec3e29ad85d8d13ba3805b83385b71fa0226e33cb882adaa09b7c89d12408856

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0120_lr075_e20_retry8_model74_teacherfree_boundary1p35_64x20s.json
SHA-256 5c8cc98a534015b2acaaec7e7f88984b89043b17d071f06edf1e78397ed7693b

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0120_lr075_e20_retry8_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 c01b8303bc9ef98cf4cb66848ed05db4e588f2e1a39aad8db6bd29fd6037a313
```

The entire retry-8 family is SHA-bound rejected and ineligible as a parent:

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0105_lr075_e20_retry8_model74_rejection.json
SHA-256 b4ec67db86bdeb63a57dd51f9abcf0a3604ee8bd255a21f34c90f2c6c8477111

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0110_lr075_e20_retry8_model74_rejection.json
SHA-256 ef844b71d3619cd1e7cb115b50150dbf8aeb141a71929ae06d5d62c6d4ce131a

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_orthogonal_act010_param0120_lr075_e20_retry8_model74_rejection.json
SHA-256 97c2c6d6b3067d3a634a04a6bd5d9f8df2ed55c85b184dcaff4e5544a91d9399
```

Exact model 73 remains the sole valid parent.

### Retry-8 diagnosis and next bounded experiment

The orthogonal fit removed numerical phase/feedback entanglement and proved
that parameter clipping caused the retry-7 nominal misses.  Removing that
clip produced three nominal passes, but did not change the shape of the
cadence-boundary failure.  More epochs or a larger trust cap would therefore
repeat a representation error rather than address it.

The current adapter is affine.  Under `cadence-scaled-v1`, its two phase
observations are a radially scaled sine/cosine pair:

```text
clock = cadence_scale(period) * [sin(phase), cos(phase)]
```

An affine map can scale and rotate that vector, but it cannot independently
recover cadence magnitude and normalized phase.  It therefore cannot express
a cadence-conditioned, chirality-corrected reciprocal transfer while
preserving the cadence-invariant phase-reference amplitude.  The nominal
period can fit, but shorter periods expose the missing function class.

The next bounded experiment must restart from exact model 73 and append a
small **phase-only nonlinear branch** driven solely by clock columns
`[106, 107]`.  Its output head must initialize to exactly zero, the inherited
affine adapter, actor, critic, exploration distribution, and normalizers must
remain frozen, and the final 14-action correction must retain explicit mirror
projection.  The checkpoint must record the appended branch architecture,
input columns, zero-output initialization, scale/clamps, and trainable
parameters as interface metadata.  It receives no authority for foot release,
knee lift, swing, crouch, pushes, terrain, or walking.

Promotion remains fail-closed: checkpoint-interface audit, teacher-free
nominal `64 x 20 s`, `1.35 s` diagnostic, `1.20 s` cadence boundary, strict
standing retention, and MANUAL review.  If the nonlinear branch does not
improve adjacent deterministic checkpoints, reject it and retain model 73.

### Retry-9 phase-only nonlinear branch: interface pass, nominal rejection

Three independent continuations restarted from exact model 73 and appended
only a new nonlinear branch with clock inputs `[106, 107]`.  The inherited
actor, critic, affine T0 adapter, exploration distribution, and both
normalizers remained bit-exact.  The branch output head started at exact zero,
and only the four new nonlinear tensors changed.

| Hidden width | Learning rate | Action delta | Parameter delta | Target MSE after fit |
|---:|---:|---:|---:|---:|
| `8` | `5e-5` | `0.005727` | `0.008695` | `1.0404e-6` |
| `16` | `7.5e-5` | `0.009279` | `0.009832` | `4.1728e-7` |
| `32` | `1e-4` | `0.009199` | `0.011151` | `3.8862e-7` |

All three checkpoint-interface audits passed:

```text
evaluation/stage71be_t0a_amp0075_nonlinear_h008_lr050_e20_retry9_model74_checkpoint_audit.json
SHA-256 7f57508bd67e9bfff39668405659360b026db02bddd1aa7c871c00a744aac7f9

evaluation/stage71be_t0a_amp0075_nonlinear_h016_lr075_e20_retry9_model74_checkpoint_audit.json
SHA-256 5a97e8a541db16cd381629c4b6865ae753561621092b6b0716af71967761d2e0

evaluation/stage71be_t0a_amp0075_nonlinear_h032_lr100_e20_retry9_model74_checkpoint_audit.json
SHA-256 90f9f268d949d7a328298ecccee8681c35de6301331a75381faa576f922e163f
```

The first physical launch exposed an evaluator-only metadata ordering bug
before physics began.  Moving nonlinear-input resolution from the standing
adapter block to the T0 block restored the intended fail-closed load path.
Both deterministic evaluation and manual playback use the corrected path;
`py_compile`, 53 focused tests, and `git diff --check` pass.

The complete teacher-free nominal populations then produced:

| Hidden width | Falls | L/R ratio | Left / right milestones | Bias | Sine / cosine | Decision |
|---:|---:|---:|---:|---:|---:|---|
| `8` | `0` | `0.89543` | `11.641 / 13.0` | `-0.017392` | `0.071307 / -0.013241` | fail ratio and bias |
| `16` | `0` | `0.90024` | `11.703 / 13.0` | `-0.018591` | `0.074241 / -0.013050` | fail bias |
| `32` | `0` | `0.91106` | `11.844 / 13.0` | `-0.018651` | `0.074313 / -0.013493` | fail bias |

Every population was finite, completed all 20 seconds, retained full
bilateral contact, had no foot crossing, and kept more than `0.110 m` of CoM
support margin.  The nonlinear phase representation materially improved the
unadapted parent at target `0.075`: the parent had only a `0.71394` bilateral
milestone ratio and `0.064301` support sine, while the width-32 branch reached
`0.91106` and `0.074313`.  It nevertheless is not promotable because its
static support bias exceeds the strict `0.015` limit.

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_nonlinear_h008_lr050_e20_retry9_model74_teacherfree_nominal64x20s.json
SHA-256 52a3cadf92804c37a5a79f555ab1ea3d51f99423dad05dc23f23eec9ac501584

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_nonlinear_h016_lr075_e20_retry9_model74_teacherfree_nominal64x20s.json
SHA-256 7468c21361eb40c53044770abfbba2ecd4ddc40b0bcb8cc2562634ee1e3d20df

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_nonlinear_h032_lr100_e20_retry9_model74_teacherfree_nominal64x20s.json
SHA-256 27d9a08bc824f01d69b66212261018beddaacec4f0df8ee24732167353ea4de4
```

The entire retry-9 family is SHA-bound rejected and ineligible as a parent:

```text
evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_nonlinear_h008_lr050_e20_retry9_model74_rejection.json
SHA-256 ff4286aa1ab4577e1e2eac50fbaf4f8222a81128de5a4f7798c3c9d4bf1f9238

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_nonlinear_h016_lr075_e20_retry9_model74_rejection.json
SHA-256 8ac41cab89cc225c5a3f101c3bbd0c6378028e328c3c0793f881a110d7dde16b

evaluation/stage71be_t0a_amp0075_cadenceg015_ref055_b024_lead008_nonlinear_h032_lr100_e20_retry9_model74_rejection.json
SHA-256 0edbadfb5f0ca7255ab09dfe76d39e8481a12519da1e57022ccf5c7813c24c5a
```

Exact model 73 remains the sole valid parent.

### Retry-9 diagnosis and next bounded experiment

The phase-only input branch was trained against the **full** continuation
target, which includes a static feedback correction that the branch cannot
observe.  Its biased ELU layers therefore approximated part of that missing
feedback as a phase-independent offset.  Direct checkpoint inspection shows
the phase-circle mean on the paired sagittal channels growing with branch
capacity: approximately `-0.00135`, `-0.00182`, and `-0.00262 rad` for widths
8, 16, and 32.  The nominal physical support bias worsened in the same order.

The next bounded branch must preserve the useful cadence-dependent phase
response while structurally forbidding a new DC term:

1. restart from exact model 73, never a rejected retry-9 child;
2. use only clock columns `[106, 107]`;
3. fit the phase-only continuation target, not the unobservable feedback
   component;
4. use an odd activation with zero, frozen hidden/output biases so
   `f(-phase) = -f(phase)` and the branch has exactly zero half-cycle mean;
5. retain exact-zero output-head warm start, frozen inherited interfaces,
   bounded action/parameter deltas, explicit mirror projection, and the same
   nominal/cadence/standing/manual promotion sequence.

This does not authorize foot release, knee lift, swing, crouch, pushes,
terrain, or walking.

### Retry-10 odd, zero-DC phase branch: interface verified

Three new bounded candidates restarted from exact model 73.  They fit only
the phase-observable continuation component with a `tanh` branch driven by
clock columns `[106, 107]`.  Hidden and output biases are fixed at exact zero,
so the branch is structurally half-cycle antisymmetric and cannot reproduce
the retry-9 DC support offset.  The output head again started at exact zero.

The three independent authorizations are SHA-bound:

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_odd_h008_lr050_e20_retry10_authorization.json
SHA-256 9dc8c64a9b5a4193e757c5cef73ac7be66c45ae767a40f547bbcef25fe8f5692

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_odd_h016_lr075_e20_retry10_authorization.json
SHA-256 6a55fbf6e3ec3ffdaa612c38ac576762b3e957d832ab391cf685e55bbe7e78ce

evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_b024_lead008_odd_h032_lr100_e20_retry10_authorization.json
SHA-256 64b511763f495d8bb4b342b2ec7626b13c3afa36362a3f3e59ae9062205d11f0
```

Each authorization produced exactly one adjacent checkpoint:

| Hidden width | Learning rate | Checkpoint SHA-256 | Action delta | Parameter delta | Target MSE after fit |
|---:|---:|---|---:|---:|---:|
| `8` | `5e-5` | `ce838fc7d52d...98b10bb7` | `0.005706` | `0.008841` | `1.01872e-6` |
| `16` | `7.5e-5` | `7e2dd4077c5a...06acafe` | `0.009705` | `0.007436` | `2.49512e-7` |
| `32` | `1e-4` | `55e40f025102...14b63f2` | `0.009727` | `0.003219` | `2.47865e-7` |

All three checkpoint-interface audits pass.  The inherited actor core,
critic, affine adapter, actor normalizer, exploration distribution, action
width, residual scale, and no-knee-clamp contract remain unchanged.  Only
`t0_residual_adapter.nonlinear.0.weight` and
`t0_residual_adapter.nonlinear.2.weight` changed; both nonlinear biases remain
exactly zero.

```text
evaluation/stage71be_t0a_amp0075_odd_h008_lr050_e20_retry10_model74_checkpoint_audit.json
SHA-256 0c7cd708b5ed1d6752545d54433e7bb2bc41819a441bc3806b2a8b30bc1df1ab

evaluation/stage71be_t0a_amp0075_odd_h016_lr075_e20_retry10_model74_checkpoint_audit.json
SHA-256 f7d3d63bbb3aac1dec45a809b132407219fb5d65fb329fc65ecd3c40189bf98c

evaluation/stage71be_t0a_amp0075_odd_h032_lr100_e20_retry10_model74_checkpoint_audit.json
SHA-256 d16ef529add660af14fa6a40af0f921a80c43ddb823ab57fd021e992e7bcf964
```

The complete teacher-free nominal `64 x 20 s` populations then produced:

| Hidden width | Falls | L/R ratio | Left / right milestones | Bias | Sine / cosine | Decision |
|---:|---:|---:|---:|---:|---:|---|
| `8` | `0` | `0.85938` | `11.172 / 13.0` | `-0.017528` | `0.071035 / -0.013830` | fail ratio and bias |
| `16` | `0` | `0.92788` | `12.063 / 13.0` | `-0.018870` | `0.074438 / -0.013746` | fail bias |
| `32` | `0` | `0.91226` | `11.859 / 13.0` | `-0.018822` | `0.074392 / -0.013175` | fail bias |

All three populations were finite, completed the full 20 seconds, retained
bilateral planted contact, recorded no touchdown or foot-order violation,
kept more than `0.110 m` of CoM support margin, and stayed within the torso
limit.  Widths 16 and 32 passed the milestone-ratio and harmonic criteria but
failed the strict `+/-0.015` physical static-support-bias limit.

```text
evaluation/stage71be_t0a_amp0075_odd_h008_lr050_e20_retry10_model74_nominal64x20s.json
SHA-256 23a7dd2ec9bbd6a42f2e447b2d42f0dc1bd5828e42572e21eff2faacde55f555

evaluation/stage71be_t0a_amp0075_odd_h016_lr075_e20_retry10_model74_nominal64x20s.json
SHA-256 35b4e66a3e1396ea102586bab60bc482821a06b63cd2300fd0dd1fcd5933d4d5

evaluation/stage71be_t0a_amp0075_odd_h032_lr100_e20_retry10_model74_nominal64x20s.json
SHA-256 cc2b275850d07f92bf2cfae28e24ef04b0df7f30b44590873c9ebab7492866f7
```

The entire retry-10 family is SHA-bound rejected and cannot be used as a
warm-start parent:

```text
evaluation/stage71be_t0a_amp0075_odd_h008_lr050_e20_retry10_model74_rejection.json
SHA-256 75ac846e46812a3bd402a43a9cbd43eba1a01bea017220dbd39f35e445586406

evaluation/stage71be_t0a_amp0075_odd_h016_lr075_e20_retry10_model74_rejection.json
SHA-256 eed1e460d68e064754211a719c7577261bb7029c561f991b8e81846aa75bdf45

evaluation/stage71be_t0a_amp0075_odd_h032_lr100_e20_retry10_model74_rejection.json
SHA-256 87dc633544181845013172ff7973b8c5c0a70bb1c77c65de2ac5a0a0773ff2c4
```

Exact model 73 remains the sole valid parent.

### Retry-10 diagnosis and next bounded experiment

The zero-bias odd branch proves that eliminating neural DC does not eliminate
physical DC.  The asymmetric closed-chain plant rectifies a half-cycle
antisymmetric action waveform into a mean load offset.  Increasing branch
capacity improved bilateral milestones and the support harmonic, but widths
16 and 32 converged to nearly the same approximately `-0.01885` mean physical
bias.  This is a feedback-control error, not an insufficient phase function.

The next experiment must restart from exact model 73 and keep the useful
phase generator separate from a bounded correction driven by the measured
support target error already present in the observation contract.  The
feedback branch must:

1. start at exact zero and leave the inherited actor, affine adapter,
   normalizers, critic, exploration, residual scale, and no-knee-clamp
   interface exact;
2. observe only explicitly mirrored support-error/load channels, not infer
   missing feedback from phase;
3. be zero when measured target error is zero and use bounded negative
   feedback so it cannot create an unobservable static teacher offset;
4. train under standing, nominal, and cadence-boundary cohorts with separate
   phase and feedback losses;
5. pass the same interface audit and teacher-free nominal population before
   any cadence, standing-retention, or MANUAL gate is attempted.

This still grants no authority for foot release, lift, swing, crouch, pushes,
terrain, or walking.

### Retry 19 shared-phase nominal preservation: both cadence gates reject

Retry 19 restarted from the verified amplitude-`0.07125` model-74 anchor and
attempted to refine the inherited nonlinear phase/feedback branch using a
boundary-only target plus nominal source preservation. The checkpoint
interface audit passed and all `64 x 20 s` populations had zero falls, but
the shared branch did not learn cadence-specific behavior:

| Teacher-free gate | L/R milestones | Ratio | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `10.500 / 13.000` | `0.80769` | `-0.009525` | `0.060550 / +0.000244` | fail |
| boundary `1.2 s` | `14.422 / 16.219` | `0.88921` | `-0.007645` | `0.058023 / -0.004594` | fail |
| standing retention | n/a | n/a | n/a | n/a | pass |

The child is rejected and may never seed another run. This established that
an unconstrained shared phase branch cannot preserve nominal cadence while
correcting the faster boundary. The next branch must be structurally zero at
nominal cadence and at the all-zero standing clock.

```text
logs/rsl_rl/dropbear_velocity/2026-08-01_11-14-37_stage71be_t0a_amp00725_boundaryphase_nompreserve_ref020_feedbackg0168_limit100_lead008_lr075_step040_e20_retry19_model75_3gpu/model_75.pt
SHA-256 875d70fe1601ce7e39d41c88adecd7f06a55037b3c7ba7f32577bbe732270a60

evaluation/stage71be_t0a_amp00725_boundaryphase_nompreserve_ref020_feedbackg0168_limit100_lead008_lr075_step040_e20_retry19_model75_rejection.json
SHA-256 d3ec7f0797d3097b18cd74a72be6143ec76caebade5913b8d71c35fb16b72768
```

### Retry 20 nominal-zero cadence branch: correct direction, capped short

Retry 20 appended a bias-free linear branch driven by
`(phase_clock_radius - 1) * unit_phase`. The active-radius gate makes the
branch exactly zero for the standing clock, and the radius subtraction makes
it exactly zero at the nominal `1.5 s` clock. It is mirror odd, changes no
observation width, and leaves the inherited actor, normalizer, exploration,
affine adapter, nonlinear phase branch, and measured-feedback branch exact.
The implementation and checkpoint-interface contract passed 72 focused
tests.

One three-A100 update changed only the 28 elements of
`t0_residual_adapter.cadence.weight`. The proposed fit was physically inside
the `0.003` observed-action trust region (`0.002224`) but exceeded the initial
`0.05` cadence weight-space limit (`0.37352`). The realized update was
therefore scaled to `0.13386`, producing only `0.000298` observed action
delta. Deterministic results were:

| Teacher-free gate | L/R milestones | Ratio | Bias | Sine / cosine | Falls | Decision |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `11.953 / 13.000` | `0.91947` | `-0.012892` | `0.066864 / -0.009757` | `0` | pass |
| boundary `1.2 s` | `14.188 / 16.422` | `0.86394` | `-0.010592` | `0.059488 / -0.014701` | `0` | fail |
| standing retention | n/a | n/a | n/a | n/a | `0` | pass |

The boundary ratio moved in the required direction relative to the exact
parent's `0.85482`, but remained below `0.90`. Model 75 is rejected and may
not be warm-started or interpolated. Exact model 74 remains the sole eligible
parent.

```text
logs/rsl_rl/dropbear_velocity/2026-08-01_11-57-27_stage71be_t0a_amp00725_cadence_deviation_nominalzero_retry20_model75_3gpu/model_75.pt
SHA-256 ff147b94eebc9f60583ba2480fe3d0e0b0ae84830c84cfec0e73e054ddaf99ef

evaluation/stage71be_t0a_amp00725_cadence_deviation_retry20_model75_rejection.json
SHA-256 f8b9bdb948391baed99bbd140bb87152621e0ac4959d38c0d154b2f811d64aa6
```

### Retry 21 full action-safe cadence fit: deterministic gates active

Retry 21 again restarted from exact model 74. It changed only the cadence
branch parameter-space limit from `0.05` to `0.40`; the physically relevant
observed-action trust bound remains `0.003`. The same three-A100 update used
the complete proposed step (`1.0`), changed only the 28 cadence-weight
elements, and realized `0.00222371` observed-action delta and `0.373524`
parameter delta. The checkpoint-interface audit passed. Nominal, `1.2 s`
boundary, and standing-retention populations are now running independently
as `64 x 20 s` deterministic evaluations.

If every automated gate passes, promotion still requires an exact-checkpoint
orbitable MANUAL review containing at least 10 seconds of simulated motion
(the standard target is 20 seconds). Crouch and radial-push curricula remain
blocked until planted transfer, bilateral release/lift/touchdown, staged
swing, and flat symmetric walking pass in order.

```text
evaluation/stage71be_t0a_amp00725_model74_cadence_deviation_ref020_lead008_lr1e2_step100_e20_retry21_authorization.json
SHA-256 7865854263b86c1e96c9c191469334a73912d97c5f8af144a71f09cb4223af2f

logs/rsl_rl/dropbear_velocity/2026-08-01_12-35-52_stage71be_t0a_graded_amplitude_bounded_acquisition_3gpu/model_75.pt
SHA-256 3910eb808a9632859b9c588e7297a24d5f3c209979a0968dc080dd16a525fa8c

evaluation/stage71be_t0a_amp00725_cadence_deviation_ref020_lead008_lr1e2_step100_e20_retry21_model75_checkpoint_audit.json
SHA-256 65fc2712294f828f5e4e64d29d95c262ba58ab8f59981e41ecc120008098cbf7
```

### Retry-18 amplitude 0.0725: fast cadence passes, nominal chirality rejects

Retry 18 restarted from the verified intermediate model-74 anchor at planted
support amplitude `0.07125`. It targeted the next bounded amplitude
`0.0725`, retained cadence gain `0.15`, measured-support feedback gain
`16.8`, feedback cap `1.0`, phase lead `0.08`, residual scale `0.20`, and the
immutable `0.01` observed-action trust bound. The selected action direction
was derived from exact-checkpoint nominal, boundary, and static sensitivity
grids. Its full assisted populations passed with zero falls:

| Assisted gate | L/R milestones | Ratio | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `13.234 / 13.000` | `0.98229` | `-0.011771` | `0.069010 / -0.007886` | pass |
| boundary `1.2 s` | `15.156 / 16.453` | `0.92118` | `-0.010403` | `0.062190 / -0.015409` | pass |
| standing retention | n/a | n/a | n/a | n/a | pass |

The verified model-74 parent already contained the width-16 nonlinear phase
branch and measured-feedback branch. The prior continuation loader supported
only appending a new zero-output branch and incorrectly rejected this valid
same-lineage parent. Retry 18 added an explicit `refine-existing` path:
actor core, affine adapter, normalizer, distribution, and structural biases
remain frozen; only the inherited nonlinear phase and feedback weights may
change.

The first distributed launch then exposed a separate fail-closed defect.
Rank 1 retained its freshly initialized dynamic adapter even though the base
warm-start loader reported success, while ranks 0 and 2 loaded model 74
exactly. The failed rank exited before the initial parameter broadcast and
left the other ranks waiting at synchronization with zero A100 utilization.
No checkpoint was emitted, so neither stalled attempt counts as training.
Per-rank torchrun logs made the mismatch explicit. The continuation loader
now restores the exact SHA-bound adapter state on every rank before taking
the frozen source snapshot, then re-runs full tensor parity checks. This
restore is idempotent on correct ranks and does not touch the actor core,
normalizer, critic, or reset exploration state.

The corrected three-A100 launch completed one authorized adjacent update.
The interface audit passed. Only
`t0_residual_adapter.nonlinear.0.weight`,
`t0_residual_adapter.nonlinear.2.weight`, and
`t0_residual_adapter.feedback.weight` changed. Actor core, normalizer,
exploration distribution, affine adapter, zero biases, 14-action interface,
standing sidecar, and no-knee-clamp contract remained exact. Maximum realized
parameter delta was `0.0057345`; maximum realized observed-action delta was
`0.00999999`.

All three independent teacher-free populations then ran concurrently on the
three A100s under the unchanged `64 x 20 s` nominal-physics protocol:

| Teacher-free gate | L/R milestones | Ratio | Bias | Sine / cosine | Falls | Decision |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `10.094 / 13.000` | `0.77644` | `-0.008995` | `0.059312 / +0.001297` | `0` | fail |
| boundary `1.2 s` | `15.062 / 16.172` | `0.93140` | `-0.007013` | `0.058146 / -0.004122` | `0` | pass |
| standing retention | n/a | n/a | n/a | n/a | `0` | pass |

The nominal failure is specifically bilateral event symmetry. Nominal
harmonic amplitude, phase, mean support error (`0.02047`), static bias,
support margins, torso posture, contact, and survival all passed. The
left/right milestone ratio was nevertheless only `0.77644`, below the
immutable `0.90` gate. Standing remained clean: settled torso pitch/roll
maxima were `0.000797 / 0.001574 rad`, settled minimum CoM support-polygon
margin was `0.11120 m`, and maximum settled root drift was `0.00115 m`.

Model 75 is therefore rejected and may not be warm-started. Exact model 74
at amplitude `0.07125` remains the sole eligible parent. The next bounded
attempt must target slow-cadence left/right event symmetry while explicitly
preserving the now-passing `1.2 s` response. It must not widen the trust
region, introduce foot release, or reuse this child.

```text
evaluation/stage71be_t0a_model74_amp00725_bounded_direction010_a0p05_cos00600.json
SHA-256 26e8a94f167c5542f8204d9dc309f49395d57599975f2b3160b042c090ba404e

evaluation/stage71be_t0a_amp00725_model74_cadenceg015_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry18_authorization.json
SHA-256 0902f55ac87c3e1cbb6d032c9232945553849d0885d7a173ba9d6adfc1dcac69

logs/rsl_rl/dropbear_velocity/2026-08-01_09-42-27_stage71be_t0a_amp00725_nonlinear_h016_feedbackg0168_limit100_ref020_lead008_lr075_e20_retry18_model75_refine_3gpu_run3/model_75.pt
SHA-256 ab8e3f07115005f1c9a753be1c7ccf2c93c792d870b30f9779149fcbab2a0eab

evaluation/stage71be_t0a_amp00725_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry18_model75_checkpoint_audit.json
SHA-256 af1ec579db7d810742e43f2b9805f24a189db6508b3898451353181027767c54

evaluation/stage71be_t0a_amp00725_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry18_model75_teacherfree_nominal64x20s.json
SHA-256 a1d6fd55de442aa60317a4728fcddc17948d58a66348e6483a7c4b80a37ac8bf

evaluation/stage71be_t0a_amp00725_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry18_model75_teacherfree_boundary1p2_64x20s.json
SHA-256 1ff3bff32d5485a8c950222bfdfa30eef01001e29fee59fd160f1b0dc1563642

evaluation/stage71be_t0a_amp00725_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry18_model75_teacherfree_standing64x20s.json
SHA-256 3e699c0e6a0f0aa79df09414cfd913d2b660d93965609f9c56b2857d8b403428

evaluation/stage71be_t0a_amp00725_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry18_model75_rejection.json
SHA-256 405c49130d89923a12b0eb85372264c579257ac0c6e15ba44d38354221b906a8
```

This remains T0a planted reciprocal transfer. There is still no promoted
foot flight, lift, swing, crouch, push recovery, terrain, or walking policy.

### Intermediate amplitude 0.07125: branch separation and retry 17

The complete `0.070 -> 0.075` attempts above established that posture,
survival, and the standing sidecar were not the active blocker.  The next
bounded bin was therefore reduced to `0.07125`, always restarting from exact
certified model 73 at amplitude `0.070`.

Retry 15 used the previously qualified gain-24 acquisition teacher.  Its
three-A100 update passed the checkpoint-interface audit, changed only input
columns `94`, `106`, and `107`, and retained a maximum observed action delta
of `0.0073934`.  The child passed teacher-free nominal and standing but failed
the fast-cadence boundary population:

| Retry 15 teacher-free gate | L/R milestones | Ratio | Bias | Sine / cosine | Falls | Decision |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `12.594 / 13.000` | `0.96875` | `-0.012552` | `0.066453 / -0.009174` | `0` | pass |
| boundary `1.2 s` | `14.516 / 16.578` | `0.87559` | `-0.009993` | `0.059070 / -0.013877` | `0` | fail |
| standing retention | n/a | n/a | n/a | n/a | `0` | pass |

Retry 16 retained only `0.40` of the same proposed parameter step.  Its
interface audit passed with maximum observed action delta `0.0029574`, but
both dynamic populations regressed while standing remained intact:

| Retry 16 teacher-free gate | L/R milestones | Ratio | Bias | Sine / cosine | Falls | Decision |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `11.422 / 13.000` | `0.87861` | `-0.013186` | `0.064381 / -0.010390` | `0` | fail |
| boundary `1.2 s` | `13.297 / 16.375` | `0.81202` | `-0.011018` | `0.056769 / -0.014279` | `0` | fail |
| standing retention | n/a | n/a | n/a | n/a | `0` | pass |

Neither child is promotable or eligible as a warm-start parent:

```text
evaluation/stage71be_t0a_amp007125_ref020_feedbackg024_limit100_lead008_nonlinear_h016_lr075_e20_retry15_model74_rejection.json
SHA-256 707e023f40324b194d2298150ea0c60c7681ab3a3ec2a0cadb931ae8233adbf6

evaluation/stage71be_t0a_amp007125_ref020_feedbackg024_limit100_lead008_nonlinear_h016_lr075_e20_step040_retry16_model74_rejection.json
SHA-256 8984e9e2338720dbcfc5bdee2f020797c365a4e1ec044c8ca69f0ef3ea6f923d
```

To distinguish the phase and measured-feedback contributions, a diagnostic
tool reconstructed the zero-step retry-15/16 branch state and independently
scaled the two appended branches.  Every output is explicitly
non-promotable and non-warm-startable.  Full phase with `0.65` of the learned
feedback branch was the first branch-separated point to pass all three full
teacher-free populations:

| Diagnostic gate | L/R milestones | Ratio | Bias | Sine / cosine | Falls | Decision |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `12.266 / 13.000` | `0.94351` | `-0.013381` | `0.066621 / -0.009741` | `0` | pass |
| boundary `1.2 s` | `15.125 / 16.484` | `0.91754` | `-0.010471` | `0.059081 / -0.014039` | `0` | pass |
| standing retention | n/a | n/a | n/a | n/a | `0` | pass |

```text
scripts/create_stage71be_t0a_adapter_line_diagnostic.py
SHA-256 fc7e1b9cb58bb18e9d4fc31327646a1b65bc64a01fc42a300e06587d04906f25

evaluation/diagnostic_stage71be_t0a_amp007125_p100_f065_model74.pt
SHA-256 79687f02a8455a6ca9260d95ec3c2a095bd2b1e6d3e39783ce47738153fba9ba
```

This proves that the useful update needs the complete odd phase branch but a
smaller measured-load feedback branch.  It does **not** promote the
diagnostic checkpoint.

The exact-parent acquisition calibration then swept the measured feedback
gain under the original full-population gate.  Gain `15.6` passed nominal
(`0.98317`) but missed the boundary ratio at `0.89800`.  Full boundary
populations at gains `16.0`, `16.8`, and `17.6` produced ratios `0.89763`,
`0.90926`, and `0.89981`, respectively.  Gain `16.8` is therefore the
lowest sampled feedback strength that cleared the immutable `0.90` boundary
gate.  Its boundary result was rerun independently on GPU 2 and was
byte-identical.

The SHA-bound retry-17 authorization uses exact model 73, target amplitude
`0.07125`, phase-reference scale `0.20`, phase lead `0.08`, measured-load
feedback gain `16.8`, cap `1.0`, and the unchanged one-update trust region.
The three-A100 child passed its checkpoint-interface audit:

```text
evaluation/stage71be_t0a_amp007125_model73_cadenceg015_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry17_authorization.json
SHA-256 4b92af9863315c88b6ad0e684c122c1d00f7876b1cf807b580a249c3b7f5a95b

logs/rsl_rl/dropbear_velocity/2026-08-01_08-28-29_stage71be_t0a_graded_amplitude_bounded_acquisition_3gpu/model_74.pt
SHA-256 a4bf226a46eda3c19eaee56f1b1a960dfc84b72d42b5af7a18e0ff907d0fc411

evaluation/stage71be_t0a_amp007125_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry17_model74_checkpoint_audit.json
SHA-256 b59995b871c13f2a0f971a8a6f884b129bec49433dcb542f57e65192d5a04e8d
```

Only the appended phase and measured-feedback weight tensors changed.
Columns `94`, `106`, and `107` were the only changed inputs; maximum observed
action delta was `0.0075103`, maximum parameter delta was `0.0090820`, the
inherited actor/normalizer/exploration state remained exact, and no
load-gated knee clamp was introduced.

The three teacher-free populations then passed concurrently on the three
A100s:

| Retry 17 teacher-free gate | L/R milestones | Ratio | Bias | Sine / cosine | Falls | Decision |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `12.578 / 13.000` | `0.96755` | `-0.012578` | `0.066433 / -0.009568` | `0` | pass |
| boundary `1.2 s` | `14.828 / 16.453` | `0.90123` | `-0.009970` | `0.059376 / -0.013986` | `0` | pass |
| standing retention | n/a | n/a | n/a | n/a | `0` | pass |

Both dynamic populations remained finite, planted, clear of overlap, and
inside the support polygon for all `64 x 20 s` episodes.  The boundary margin
is deliberately reported without rounding it into a comfortable result:
`0.9012346` passes the immutable `>= 0.90` ratio by only `0.0012346`.

The real pinned-checkpoint MANUAL review also passed.  The actor remained
upright for a `20.6 s` zero-command hold and recovered from `+/-0.04348 m/s`
forward, backward, left, and right velocity probes plus one bounded
approximately `0.0348 m/s` forward impulse.  There was no knee collapse,
fall, foot overlap, or persistent drift.  After at least `28 s` at zero
command, the HUD reported approximately `0.001 m/s` planar speed, visual
torso pitch/roll `-0.002/-0.001 rad`, CoM support margin `0.112 m`, and
left/right physical foot load `271/278 N`.

```text
evaluation/stage71be_t0a_amp007125_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry17_model74_teacherfree_nominal64x20s.json
SHA-256 2af1ef4ef9da5552debedf8de0462871bd3e8e987171999155554de8e95c3544

evaluation/stage71be_t0a_amp007125_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry17_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 2db49ef4773816222d6eacea3676325e5b99d2fb50cb9a0d07a6fbe7b5171135

evaluation/stage71be_t0a_amp007125_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry17_model74_teacherfree_standing64x20s.json
SHA-256 02c90f635cdee48be62fbc1b9d477930cbf61fe9abeb6a13d41d6f41f5aa9ebd

evaluation/stage71be_t0a_amp007125_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry17_model74_manual_review.json
SHA-256 9ccc41467aff33555be488872c7d28dbb3cd8ae391836fbf2ef060c2abc51a27

evaluation/stage71be_t0a_amp007125_ref020_feedbackg0168_limit100_lead008_nonlinear_h016_lr075_e20_retry17_model74_intermediate_anchor.json
SHA-256 1c1edfd4f87f5a4850f36096fe13c789c5009900251356cf24ac2bf83c89f4e1
```

Retry-17 model 74 is now the sole eligible bounded same-lineage parent at
amplitude `0.07125`.  This is a planted reciprocal-transfer anchor, not a
certified T0a amplitude bin.  It proves neither single-leg support nor foot
flight.  The next change must remain one graded T0a amplitude axis.  No foot
release, lift, swing, crouch, push, terrain, or walking authority is granted.

### Retry-14 anticipatory lead: standing retained, child rejected

The exact-parent acquisition screen increased the phase lead from `0.08` to
`0.11` cycles while retaining reference scale `0.49`, measured-support
feedback gain `24`, feedback cap `1.0`, and cadence gain `0.15`.  Both full
assisted populations passed before authorization:

| Assisted gate | L/R milestones | Ratio | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `13.063 / 13.000` | `0.99522` | `-0.013175` | `0.072101 / -0.007996` | pass |
| boundary `1.2 s` | `14.953 / 16.375` | `0.91317` | `-0.011261` | `0.063555 / -0.015120` | pass |

Retry 14 again restarted from exact model 73.  The three-A100 bounded update
completed in `34.7 s`.  Its checkpoint-interface audit passed: the inherited
actor, actor normalizer, exploration distribution, affine adapter, critic
interface, standing sidecar, residual scale `0.20`, and no-knee-clamp
contract remained exact.  Only authorized columns `94`, `106`, and `107`
changed.  The maximum observed action delta was `0.00999999`; realized step
scale was `0.80027`.

All three independent deterministic populations then ran concurrently on the
three A100s under the unchanged `64 x 20 s` nominal-physics protocol:

| Teacher-free gate | L/R milestones | Ratio | Bias | Sine / cosine | Falls | Decision |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `11.672 / 13.000` | `0.89784` | `-0.014595` | `0.070999 / -0.009191` | `0` | fail |
| boundary `1.2 s` | `12.875 / 16.391` | `0.78551` | `-0.012138` | `0.061211 / -0.015071` | `0` | fail |
| standing retention | n/a | n/a | n/a | n/a | `0` | pass |

Nominal missed only the immutable `>= 0.90` bilateral-milestone ratio, by
`0.00216`; every other nominal acquisition criterion passed.  Boundary
symmetry remained decisively short.  Standing retention was clean:
settled torso pitch/roll maxima were `0.000797 / 0.001574 rad`, minimum CoM
support-polygon margin was `0.11120 m`, and maximum settled root drift was
`0.00115 m`.

This result separates the remaining blocker from posture and survival.  The
assisted reference can generate the required cadence-aware transfer, but a
single action-bounded update cannot transfer the full `0.070 -> 0.075`
increment reliably.  The next safe screen therefore uses a smaller
same-lineage intermediate amplitude from exact model 73.  It must not widen
the action trust region or warm-start retry 14.

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref049_feedbackg024_limit100_lead011_nonlinear_h016_lr075_e20_retry14_authorization.json
SHA-256 e05185b56f74fde5e060e483fe9c6f3b42de46f581855b5afd23398b7611fdf0

logs/rsl_rl/dropbear_velocity/2026-08-01_05-55-38_stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lead011_lr075_e20_retry14_model74_3gpu/model_74.pt
SHA-256 272e6d87e7e81e8fa09677582a9a363f04296e0d5962faee1c8d6682872b2533

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lead011_lr075_e20_retry14_model74_checkpoint_audit.json
SHA-256 7160d7824b6445b31db2c9c9aa8b027082d4b4e55d3476bed7717b9663754336

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lead011_lr075_e20_retry14_model74_teacherfree_nominal64x20s.json
SHA-256 cdd66d6906555497a322c13d7df1c003535413cb21a8d7b91ea6e2c95fade0f5

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lead011_lr075_e20_retry14_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 b3b131bd0ead3e419df3a8dc5fcc9667c059f999577e24ba38ee21965105480e

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lead011_lr075_e20_retry14_model74_teacherfree_standing64x20s.json
SHA-256 d75ea22709c34e59250e200a811eba11666dd89138fad5359f6b87ad8c141f2b

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lead011_lr075_e20_retry14_model74_rejection.json
SHA-256 8bec877e7e11791d3a7b74daae61dd8e6f6d48f16e1e469d69a6cb80462296e2
```

Exact model 73 at certified amplitude `0.070` remains the sole eligible
parent.  No foot release, lift, swing, crouch, push, terrain, or walking
authority is granted.

### Retry-12 reduced phase allocation: closer, but still rejected

Retry 12 restarted from exact model 73 and retained the retry-11 measured
current-load feedback branch, gain `24`, cap `1.0`, phase lead `0.08`, and
hard `0.01` observed-action trust bound.  The assisted phase-reference scale
was reduced from `0.55` to `0.52` so more of the fixed action budget could be
allocated to feedback rather than open-loop phase response.  Full assisted
nominal, cadence-boundary, and standing populations all passed with zero
falls:

| Assisted gate | L/R milestones | Ratio | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `13.203 / 13.000` | `0.98462` | `-0.013514` | `0.072919 / -0.009369` | pass |
| boundary `1.2 s` | `15.109 / 16.375` | `0.92271` | `-0.011569` | `0.063622 / -0.016543` | pass |
| standing retention | n/a | n/a | n/a | n/a | pass |

The SHA-bound three-A100 update produced one adjacent child.  Its interface
audit passed: only the zero-head nonlinear phase weights and measured-feedback
weights changed, while the inherited actor core, normalizer, exploration
distribution, affine adapter, critic interface, residual scale, and
no-knee-clamp contract remained exact.  The realized observed-action delta
was `0.00999999`.

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref052_feedbackg024_limit100_lead008_nonlinear_h016_lr075_e20_retry12_authorization.json
SHA-256 79de9274b6666fa46fda52d40f5a5c4c7e04875bf6db14bd4e5dc9e62cfcbe06

logs/rsl_rl/dropbear_velocity/2026-08-01_04-56-24_stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref052_lr075_e20_retry12_model74_3gpu/model_74.pt
SHA-256 a7098c531bb1073b2bf7d88e65af602b13541dc2d458a1c66e32641865fe7138

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref052_lr075_e20_retry12_model74_checkpoint_audit.json
SHA-256 bf6cdd481228bbb4198ddcb7496f13f34de0c0bac0a9819d978844a1e5121c3f
```

The complete teacher-free nominal `64 x 20 s` population remained upright
and finite with zero falls, but failed one immutable acquisition criterion:

| L/R milestones | Ratio | Bias | Sine / cosine | Mean error | Min CoM margin | Decision |
|---:|---:|---:|---:|---:|---:|---|
| `11.578 / 13.000` | `0.890625` | `-0.014842` | `0.070702 / -0.010828` | `0.024123` | `0.110544 m` | fail ratio `< 0.90` |

This improves retry 11's ratio from `0.87740` to `0.890625` and moves its
bias from just outside the limit (`-0.015144`) to just inside
(`-0.014842`).  The monotonic improvement supports one final budget
reallocation toward measured feedback using the lowest assisted reference
scale that still passes the cadence-boundary acquisition gate.  Model 74 is
nevertheless rejected and must never be warm-started.

```text
evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref052_lr075_e20_retry12_model74_teacherfree_nominal64x20s.json
SHA-256 5f11b39bc7b8c938e974d44d070684e2aaba001ef4fc9c455710fa2a7e11ce1a

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref052_lr075_e20_retry12_model74_rejection.json
SHA-256 8f2d38204f483a04e71909a429ba4fe9cc14d39d4e01e1a2cb72afcf2f5e8785
```

Exact model 73 at amplitude `0.070` remains the sole eligible parent.  The
next bounded attempt must again restart from that checkpoint and retain every
control-v1 interface and behavioral limit.  This still grants no authority
for foot release, lift, swing, crouch, pushes, terrain, or walking.

### Retry-13 lowest qualified phase allocation: nominal pass, boundary reject

The lowest assisted phase-reference scale that retained the complete
cadence-boundary acquisition gate was `0.49`.  Its exact-parent assisted
populations passed with zero falls:

| Assisted gate | L/R milestones | Ratio | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---|
| nominal `1.5 s` | `13.266 / 13.000` | `0.97998` | `-0.013353` | `0.072443 / -0.009477` | pass |
| boundary `1.2 s` | `14.859 / 16.281` | `0.91267` | `-0.011392` | `0.063329 / -0.016828` | pass |

Retry 13 again restarted from exact model 73.  The three-A100 update and
interface audit passed.  Relative to retry 12, the reduced phase target
increased the realized trust-region step from `0.7343` to `0.8341`; only the
zero-head phase and measured-feedback branches changed.  The inherited actor,
normalizer, exploration, affine adapter, 14-action interface, residual scale,
standing sidecar, and no-knee-clamp contract remained exact.

The child produced the first complete **teacher-free nominal** pass at
amplitude `0.075` in this family:

| Gate | L/R milestones | Ratio | Bias | Sine / cosine | Falls | Decision |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `11.781 / 13.000` | `0.90625` | `-0.014727` | `0.071078 / -0.010728` | `0` | pass |
| standing retention | n/a | n/a | n/a | n/a | `0` | pass |

The decisive `1.2 s` boundary population nevertheless failed bilateral
milestone symmetry:

| L/R milestones | Ratio | Bias | Sine / cosine | Mean error | Min CoM margin | Falls |
|---:|---:|---:|---:|---:|---:|---:|
| `13.047 / 16.484` | `0.79147` | `-0.012564` | `0.061271 / -0.016511` | `0.023219` | `0.109593 m` | `0` |

This is no longer an authority-only failure.  Retry 13 has the strongest
measured-feedback branch of retries 11–13 and passes nominal transfer, but
the instantaneous support-error correction lags the faster cadence.  The
next screen must test bounded anticipatory phase lead from exact model 73;
it must not relax the action trust region or reuse this rejected child.

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref049_feedbackg024_limit100_lead008_nonlinear_h016_lr075_e20_retry13_authorization.json
SHA-256 e4d8a9b6185151808f0ae5a18c0bf2e36f0fa9088c4c7c81870e57c5d62f97d0

logs/rsl_rl/dropbear_velocity/2026-08-01_05-17-48_stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lr075_e20_retry13_model74_3gpu/model_74.pt
SHA-256 9f28a64b583a2d6a99e516d2ede10f48dfbb6264918da45c8cfcd48882565fa5

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lr075_e20_retry13_model74_checkpoint_audit.json
SHA-256 dcc03c657c58b3b5b7a4270f918057dbab735ee505bdb623637d0fba5b2724c0

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lr075_e20_retry13_model74_teacherfree_nominal64x20s.json
SHA-256 70b96a907641265c43d5b5d398fbf66f9743b06fdc5a3b815a4f9b8cbd34344b

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lr075_e20_retry13_model74_teacherfree_boundary1p2_64x20s.json
SHA-256 c89f08c443b115759a7d239bd46b352849a6da56a7e52e2cd5f8b128b50d0caa

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lr075_e20_retry13_model74_teacherfree_standing64x20s.json
SHA-256 a176981ae1ffc7384d16cbcf98ce4b589551d119fdd14f7ca58a2d39873375f8

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_ref049_lr075_e20_retry13_model74_rejection.json
SHA-256 030a8e35275d295e4229b1701dac2b5c7899e5394c4f222d13924f5c8955e9a8
```

Exact model 73 at amplitude `0.070` remains the sole eligible parent.  No
foot release, lift, swing, crouch, push, terrain, or walking authority is
granted.

### Retry-11 measured-support feedback: teacher qualified, child rejected

Retry 10 established that an odd, zero-DC neural phase branch can still be
rectified by the asymmetric closed-chain plant into a physical DC load
offset. Retry 11 therefore separated the useful phase generator from a
biasless linear correction driven by the currently measured support-target
error. The feedback input is computed from the four authoritative physical
foot bodies and is zeroed below `250 N` total load. It does not use the
history-window contact tensor.

Teacher screening exposed a hard saturation in the original `0.5` feedback
scale cap: increasing raw gain above `24` no longer changed the physical
response. Raising the audited cap to `1.0` restored useful negative feedback.
The selected teacher used gain `24`, cap `1.0`, phase reference scale `0.55`,
and phase lead `0.08` cycles. It passed every full assisted qualification:

| Assisted gate | Falls | L/R milestones | Ratio | Bias | Sine / cosine | Decision |
|---|---:|---:|---:|---:|---:|---|
| nominal `1.5 s` | `0` | `13.25 / 13.00` | `0.98113` | `-0.013524` | `0.073024 / -0.009010` | pass |
| boundary `1.2 s` | `0` | `15.203 / 16.328` | `0.93110` | `-0.011487` | `0.064052 / -0.016566` | pass |
| standing retention | `0` | n/a | n/a | n/a | n/a | pass |

```text
evaluation/stage71be_t0a_amp0075_feedbackgain24_limit100_ref055_lead008_currentload_acquisition_nominal64x20s.json
SHA-256 3fa5c5da3cb975e1b74a1e620ea011e9807d725afc67305b7c286a97cd63dd1a

evaluation/stage71be_t0a_amp0075_feedbackgain24_limit100_ref055_lead008_currentload_acquisition_boundary1p2_64x20s.json
SHA-256 1953f4593e1e43f862175f1e59e689d3dea86bf0c4ccf26cb25e9b27d03e2407

evaluation/stage71be_t0a_amp0075_feedbackgain24_limit100_ref055_lead008_currentload_acquisition_standing64x20s.json
SHA-256 88c681bfaf49795aebd9ed5be61b80e5b7a46b83a861b5d38ddf161b07b6f6e8
```

The resulting authorization was SHA-bound to exact model 73. One three-A100
adjacent update appended a width-16 odd `tanh` phase branch and the biasless
measured-feedback branch. The inherited actor core, affine adapter, critic,
normalizers, exploration distribution, residual scale `0.20`, and
no-knee-clamp contract remained exact. The checkpoint-interface audit passed:

```text
evaluation/stage71be_t0a_amp0075_model73_cadenceg015_ref055_feedbackg024_limit100_lead008_nonlinear_h016_lr075_e20_retry11_authorization.json
SHA-256 9cb21e3877c7b8513b397d9b4c3237c87d62074245f88d7dc2d9692c9945ebad

logs/rsl_rl/dropbear_velocity/2026-08-01_03-54-31_stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_lr075_e20_retry11_model74_3gpu/model_74.pt
SHA-256 6b66542c08f04956d90e3560b6bd0b636b1c92ec245bb3077cbc5156e0c1998d

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_lr075_e20_retry11_model74_checkpoint_audit.json
SHA-256 2c527442155a274a35496c8bf589401f26304b5ac4fdb9a0d6571de359fd8577
```

The first complete teacher-free nominal population rejected the child:

| Falls | L/R milestones | Ratio | Bias | Sine / cosine | Mean error | Min CoM margin |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `11.406 / 13.000` | `0.87740` | `-0.015144` | `0.071345 / -0.010565` | `0.024067` | `0.110561 m` |

The child remained finite, upright, planted, and well inside the support
polygon, but failed both the `>= 0.90` milestone-ratio gate and the strict
`+/-0.015` physical support-bias gate. Boundary, standing-retention, and
MANUAL promotion gates were therefore not run.

```text
evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_lr075_e20_retry11_model74_teacherfree_nominal64x20s.json
SHA-256 31490cac7d90b944c6382661769fcf3e2075bc91c66433fa8d9f0c4a73a2c1e0

evaluation/stage71be_t0a_amp0075_nonlinear_h016_feedbackg024_limit100_lr075_e20_retry11_model74_rejection.json
SHA-256 79792335a97a83fe6a3d33fdc73cf40233c96e1ad9c4b0e7c7d60354b83bd39f
```

Exact model 73 at amplitude `0.070` remains the sole eligible parent. Retry
11 proves that current-load feedback is the correct control variable and
that teacher-assisted bias can be corrected, but the one-step distillation
did not transfer enough of the correction to clear the teacher-free
population. The next attempt must again restart from model 73, preserve the
same interface, and target the left-half-cycle deficit without widening the
action vector or relaxing either behavioral limit.

This still grants no authority for foot release, lift, swing, crouch, pushes,
terrain, or walking.
