# 03 — Target Design

## Design objective

Build one policy interface in which left and right locomotion are equivalent by construction, natural gait structure is explicit, and learned residual control retains the freedom to balance, recover, turn, and adapt.

## 1. Canonical bilateral coordinates

### Requirement

Every policy-facing joint coordinate MUST be:

- Anatomically meaningful
- Signed
- One-to-one over the usable physical range
- Consistent across observation, action, reference, reward, reset, and evaluation paths

For joint `j`:

```text
q_can[j]  = s[j] * (q_phys[j] - q0_phys[j])
dq_can[j] = s[j] * dq_phys[j]
```

`s[j]` is a fixed audited axis sign. It MUST NOT depend on the current joint position, and `abs(q)` MUST NOT be used.

The inverse target mapping is:

```text
q_target_phys[j] = q0_phys[j] + s[j] * q_target_can[j]
```

### Canonical limit requirement

Physical numeric limits may have opposite signs for mirrored USD joints, but their canonical anatomical limits MUST match:

```text
limit_can(left knee) == limit_can(right knee)
```

The same rule applies to defaults, action scale, velocity limit, effort limit, stiffness, damping, and soft-limit margin.

## 2. Certified mirror operator

Define one reflection operator `M` for:

- Commands
- Projected gravity
- Base linear and angular velocities
- Joint positions and velocities
- Previous actions
- Current actions
- Phase
- Foot contacts and forces
- Terrain scans
- Reference trajectories
- Recurrent/latent state, if used

Core properties:

```text
M(M(x)) = x
R(M(s), M(a)) = R(s, a)
P(M(s') | M(s), M(a)) = P(s' | s, a)
```

The last property is tested approximately through paired physics rollouts.

The gait phase reflection MUST swap left/right support. For a normalized phase:

```text
phi_mirror = (phi + 0.5) mod 1
```

For a sine/cosine encoding, this is equivalent to negating both channels.

## 3. Policy architecture

### Preferred architecture

- Mirror-equivariant actor
- Mirror-invariant critic
- Short proprioceptive history or equivariant GRU/LSTM
- Privileged critic inputs for training
- Velocity command plus gait phase
- Bounded joint-position residual action

Actor-visible state SHOULD contain:

- Projected gravity
- Base angular velocity
- Commanded `vx`, `vy`, and yaw rate
- Canonical joint positions and velocities
- Previous residual action
- Sine/cosine gait phase
- Short history or recurrent state

Critic-only state MAY add:

- True base linear velocity
- Per-foot contact state and force
- Per-foot velocity
- Base and foot terrain heights
- External push and randomized dynamics parameters
- Center of mass and centroidal momentum

### Fallback architecture

If strict equivariant layers are not available immediately:

1. Use the same certified mirror operator.
2. Train on original and mirrored transitions.
3. Preserve the original rollout action probability in the mirrored PPO update.
4. Add only a small mirror loss.
5. Initialize a new student with small weights or distill from paired teacher outputs.

Do not assume that the current asymmetric parent satisfies the near-symmetry assumption required by straightforward on-policy augmentation.

## 4. Velocity-conditioned reference gait

### Minimal reference library

Start with:

- Stand
- Low-speed forward walk
- Medium-speed forward walk

One clean full cycle is sufficient for the first implementation. A clean half-cycle MAY be mirrored if the kinematic transform has passed all tests.

For command `u` and phase `phi`, the generator emits:

```text
q_ref(u, phi)
dq_ref(u, phi)
delta_q_ref(u, phi)
contact_ref_left(u, phi)
contact_ref_right(u, phi)
foot_ref_left(u, phi)
foot_ref_right(u, phi)
base_height_ref(u, phi)
```

Between two template speeds:

```text
alpha = clip((|u| - u_low) / (u_high - u_low), 0, 1)
T(u) = (1 - alpha) * T_low + alpha * T_high
q_ref = (1 - alpha) * q_low(phi) + alpha * q_high(phi)
phi_next = (phi + dt / T(u)) mod 1
```

Near zero command, switch through an explicit transition mode rather than abruptly freezing a walking phase.

## 5. Reference plus residual action

The policy controls a bounded residual:

```text
q_target_can = q_ref(u, phi) + residual_scale * tanh(a_policy)
```

Design rules:

- Begin with a small residual limit.
- Increase the limit only after reference tracking is stable.
- Permit enough ankle, hip, and torso correction to recover balance.
- Keep reference and residual telemetry separate.
- Never hide a physically invalid reference by granting an unlimited residual.

## 6. Reward and critic groups

### Group A — Survival and balance

- Alive/timeout success
- Base orientation
- Base height
- Bounded roll/pitch angular velocity
- No prohibited body contacts

### Group B — Command tracking

- Planar velocity tracking
- Yaw-rate tracking
- Center-of-mass velocity tracking
- Long-horizon path/heading error

### Group C — Gait and style

- Reference joint pose
- Reference joint-motion trend
- Phase-conditioned contact
- Supported swing release
- Swing-foot clearance
- Step-through progression
- Stance-knee support
- Swing-knee flexion
- Foot separation and self-interaction
- Slip and impact
- Centroidal momentum/arm-leg compensation

Each group SHOULD have its own critic or normalized advantage before weighted combination:

```text
A_total = wA * normalize(A_survival)
        + wB * normalize(A_tracking)
        + wC * normalize(A_style)
```

This prevents one large penalty scale from dominating all learning.

## 7. Phase-specific knee behavior

The desired behavior is not “both knees bent equally at every frame.”

For each leg:

- During stance: sufficient extension and load-bearing stability
- During pre-swing: unload before aggressive flexion
- During swing: flex enough for clearance
- Before touchdown: extend into a viable landing configuration

Left and right trajectories should match after a half-cycle phase shift, not at the same instant.

## 8. Required telemetry

The trainer and evaluator MUST export:

- Per-leg knee position, velocity, target, and effort
- Per-leg contact force and binary contact state
- Per-leg foot position, velocity, clearance, and step length
- Phase and expected contact state
- Root pose, velocity, and orientation
- Center-of-mass position/velocity
- Episode termination reason
- Per-reward-group advantage and return
- Original versus mirrored policy discrepancy

Population quantiles are required. A single selected environment is diagnostic only.
