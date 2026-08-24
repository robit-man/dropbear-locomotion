# Stage 71as–71au Parallel Training Record

- Date: 2026-07-29
- Plant: `dropbear-control-v1`
- Accepted immutable body source:
  `2026-07-29_12-00-46_stage71am_normal_standing_stratified_dagger075/model_32.pt`
- Accepted neck sidecar: six screws at 35 mm physical extension, 5000 N/m,
  50 N·s/m, 200 N effort ceiling

## Stage 71as — rejected premature load-transfer branch

Two matched 512-environment teacher-free PPO processes used seeds 7106 and
7107 on physical A100 devices 1 and 2. The inherited actor and normalizer were
bit-frozen. Only the existing two-output standing adapter and critic were
trainable; adapter learning rate was `1e-6`, and only 0.5% of each realized
adapter update was retained.

Both processes reproduced the same delayed failure:

| iteration | seed 7106 bad orientation | seed 7107 bad orientation |
|---:|---:|---:|
| 32 | 0.0000 | 0.0000 |
| 35 | 0.0007 | 0.0015 |
| 36 | 0.0245 | 0.0146 |
| 37 | 0.1047 | 0.0747 |
| 38 | 0.2500 | 0.2033 |

At model 38, the adapter weight delta from model 32 was only `2.40e-5` in
L2 norm and every non-adapter actor tensor remained bit-identical. The failure
therefore begins at the parent checkpoint's already-measured approximately
4.3-second teacher-free standing horizon; it is not evidence that the tiny PPO
update destroyed a stable actor.

The intended reciprocal-support reward was also exactly zero in every log. A
zero locomotion command was used, while the reward retained its positive
command threshold. The viewer still displayed the default nonzero target,
creating misleading telemetry even though the target had no learning effect.

Decision:

- reject every Stage 71as checkpoint;
- preserve Stage 71am model 32;
- prohibit support oscillation until teacher-free Gate S passes;
- explicitly set support target amplitude and reward weight to zero during
  standing, so the viewer cannot imply an inactive target is active.

## Stage 71at — shadow perception, active

Physical A100 0 runs a 128-environment obstacle-scene depth-to-local-height
student. It consumes a 48-value D455 depth representation and predicts 187
privileged local height cells. The body actor remains proprioceptive and the
learner has no policy action connection.

Early observed telemetry:

| update | loss | occupied IoU | height RMSE |
|---:|---:|---:|---:|
| 1 | 0.84925 | 0.000 | 0.059 m |
| 250 | 0.09775 | 0.759 | 0.018 m |

This is promising perception-only progress, not fusion promotion. Fixed-world
head-motion, false-free swept-volume, staleness, and uncertainty gates remain.

## Stage 71au — nonlinear standing handoff, active

The linear balance adapter's normalized DAgger loss remained approximately
0.09–0.16 and never passed teacher-free Gate S. Stage 71au adds a nonlinear
residual branch:

```text
correction = 0.25 * tanh(linear(latent) + MLP(latent))
```

The MLP's final layer is zero-initialized. Loading the legacy checkpoint
therefore preserves its first rollout exactly. The inherited actor,
normalizer, and exploration parameters remain frozen. Persistent replay is
restored from Stage 71am.

Two bounded variants run independently:

| variant | GPU | seed | hidden | LR | BC epochs/update | trust |
|---|---:|---:|---:|---:|---:|---:|
| Stage 71au2 h64 | 1 | 7106 | 64 | `1e-4` | 3 | 1 |
| Stage 71au2 h128 | 2 | 7107 | 128 | `5e-5` | 4 | 1 |

Both use 512 environments, 128 rollout steps, 262,144 replay capacity, and
stratified physical-teacher strengths from 1.00 to 0.75. Both are standing
only. Candidate checkpoints MUST be replayed for 20 deterministic seconds with
physical body feedback disabled. Training BC loss cannot promote a candidate.

## Literature update

The CoM/foot-placement implications of Reimann and Bruijn (2023) are recorded
in [Document 15](../15_COM_FEEDBACK_ORBITAL_STABILITY.md). They apply only
after Gate S: cadence-conditioned position/velocity feedback to a reachable
next foothold, combined with ankle/hip load control and step-to-step return-map
metrics.
