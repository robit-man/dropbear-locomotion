# 07 — Terrain and Robustness Roadmap

## Entry condition

Do not begin this roadmap until the flat policy passes Gates 0–E for the applicable command range.

Terrain is an expansion curriculum, not the mechanism for repairing a broken bilateral coordinate system.

## 1. Terrain representation

Training and visualization MUST use the same collision scene and exact simulated state.

Requirements:

- Contact sensors attached to the actual distal feet
- Terrain height data aligned with the physics geometry
- No decorative proxy geometry standing in for collision geometry
- Train-live mode sourced from the actual training environment state
- Automated penetration checks
- Terrain-relative foot clearance

## 2. Predictive foothold guidance

Contact-only rewards arrive too late: the swing action responsible for a bad landing occurred many steps earlier.

Implement either:

### Deterministic preview

Project a candidate landing from current foot state and policy command, sample a sole-sized terrain patch, and compute supported fraction.

### Learned imagined foothold

Predict a distribution over the next contact point:

```text
q_i(p) = Normal(mu_i, sigma_i² I)
```

Evaluate expected unsupported sole fraction during swing and use it as a dense pre-contact signal.

Track:

- Safe foothold rate
- Mean support ratio
- Edge-contact rate
- Prediction error
- Correction time before touchdown

## 3. Terrain curriculum

Recommended progression:

| Stage | Terrain | Initial range |
|---|---|---|
| T1 | Height noise | 1–3 cm |
| T2 | Low discrete features | around 5 cm |
| T3 | Boxes | 5–20 cm, performance gated |
| T4 | Uniform stairs | 5 cm risers upward |
| T5 | Varied stairs | progressively toward validated mechanical maximum |
| T6 | Down stairs/gaps | only after supported landing is reliable |
| T7 | Mixed terrain | replay all earlier surfaces |

PRIOR reports box ranges of 5–20 cm and stair ranges of 5–23 cm. These are research references, not automatic Dropbear-safe values.

## 4. Bilateral terrain coverage

Every terrain skill MUST be attempted with:

- Left-foot-led approach
- Right-foot-led approach
- Forward and backward approach where meaningful
- Positive and negative heading offsets
- Turning onto the feature
- Mixed command speeds

Promotion requires comparable success across mirrored cases.

## 5. Domain randomization

Introduce one category at a time. Candidate mature-stage ranges informed by REF-007 and REF-008 include:

- Link mass factor: approximately `0.9–1.1`
- Motor strength: approximately `0.8–1.2`
- PD gains: approximately `0.9–1.1`
- Friction: broad mature range around `0.2–1.25`
- Action delay: `0–2` control steps
- Base center-of-mass offset: expand gradually, not immediately to the literature maximum

Start much narrower for Dropbear. Retain a nominal-physics evaluation lane.

## 6. Push recovery

Begin with:

- Low impulse
- One direction at a time
- Long interval between pushes
- Flat terrain

Then balance:

- Left/right lateral
- Forward/backward
- Different gait phases
- Different support legs

Required recovery metrics:

- Survival
- Time to velocity recovery
- Time to attitude recovery
- Peak orientation error
- Number and safety of recovery steps
- Left/right directional symmetry

## 7. Dynamics-prior upgrade

After baseline push recovery works, consider an ADP-style discriminator over short windows of:

- Center-of-mass velocity and height
- Centroidal momentum
- Left/right foot contact force
- Left/right contact state
- Command and tracking error

This should regularize physically grounded recovery without forcing the joints to mimic an exact pose during a disturbance.

## 8. Retention and anti-forgetting

Every terrain batch should retain:

- Flat walking
- Stand/transitions
- Previous terrain levels
- Mirrored command pairs
- Nominal physics

If flat bilateral metrics regress beyond 10%, stop terrain expansion and restore the last passing mixture.

## 9. Viewer requirements

The viewer is an audit tool, not part of the training objective.

It should show:

- Exact training state in train-live mode
- Per-leg contact and knee telemetry
- Phase and expected support
- Footprint ghosts as scene geometry
- Center-of-mass path as scene geometry
- Loss and survival history with honest sampling
- Current hardware detected at runtime

Rendering load should not alter physics cadence or trainer synchronization. Use decoupled state streaming and hardware rendering only after state correctness is proven.
