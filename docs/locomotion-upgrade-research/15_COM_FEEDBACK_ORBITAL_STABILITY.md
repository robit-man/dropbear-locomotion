# CoM Feedback and Orbital-Stability Directive

- Status: active gait-design addendum
- Research cutoff: 2026-07-29
- Primary source: Reimann and Bruijn, *The condition for dynamic stability in
  humans walking with feedback control* (2023 preprint),
  [DOI 10.1101/2023.04.18.537405](https://doi.org/10.1101/2023.04.18.537405)

## Decision

Gate S remains a standing gate: whole-body CoM, lower torso, pressure center,
and physical torso orientation must stay in the accepted stationary support
basin for 20 seconds with the physical body teacher disabled.

After Gate S, walking stability MUST NOT be defined as keeping the instantaneous
CoM inside the current support polygon. Walking is a hybrid periodic orbit in
which stepping is the normal recovery action. The gait controller must connect
the measured CoM state at stance/midstance to the next reachable foothold and
must be evaluated by its step-to-step return toward the intended orbit.

## Paper result used by Dropbear

The paper models the next foot location as a proportional-derivative response
to CoM state. In project notation:

```text
q_n       = CoM position relative to the current stance foot at midstance
v_n       = CoM planar velocity at midstance
p_(n+1)   = next foothold

forward:  p_(n+1) = p_n + b0 + bp*q_n + bd*v_n
lateral:  p_(n+1) = p_n + (-1)^n*b0 + bp*q_n + bd*v_n
```

The alternating lateral offset creates the left/right periodic orbit; the
position and velocity gains determine whether perturbation errors decay. For
the paper's linear inverted-pendulum model, stability is equivalent to the
spectral radius of the step-to-step transition matrix being below one. The
stable gain region changes with cadence: slower steps require different,
generally higher foot-placement feedback gains than faster steps.

This is a design prior, not a literal Dropbear controller. The paper uses a
point mass, fixed step time, idealized foot placement, and no full collision or
closed-linkage dynamics. Its gain inequalities MUST NOT be copied directly into
the robot without system identification.

## Dropbear implementation

### G0 — Standing handoff

The current Stage 71au/av work remains standing-only. It adds nonlinear
capacity to reproduce the accepted two-channel stabilizer and must pass
teacher-free Gate S. There is no gait clock, load oscillator, or foot-placement
objective in this phase.

### G1 — Planted load transfer

After Gate S:

- introduce a slow alternating desired pressure/load bias while both feet
  remain planted;
- expose measured left/right load, CoM position and velocity relative to the
  physical support hull, and phase error;
- use the control-v1 hip-roll/ankle chain to realize lateral CoM redirection;
- keep sagittal swing, foot release, terrain, and commands disabled;
- remove any command-speed gate that would silently zero the support-transfer
  objective at a zero locomotion command.

This phase validates ankle/hip load control. It does not claim walking.

### G2 — Small reachable footholds

Once bilateral planted transfer is reliable, compute an explicit, bounded
next-foot target from the current stance state:

```text
candidate_xy = nominal_step_xy
             + Kp(cadence) * com_relative_xy
             + Kd(cadence) * com_velocity_xy
```

The target must then pass mechanical reachability, collision, minimum
left/right separation, terrain validity, and swing-clearance checks. PPO may
learn a residual around this target, but the logged target and realized
touchdown remain observable. The lateral nominal offset changes sign with
stance chirality; the forward nominal offset does not.

### G3 — Cadence and recovery

- condition `Kp`, `Kd`, step time, and reachable step length on commanded
  velocity/cadence;
- estimate feedback at the last observation time from which the foot can still
  reach its target, rather than assuming a universal geometric midstance;
- randomize sensing/action delay around that deadline;
- add lateral impulses only after the unperturbed return map is stable;
- treat ankle-roll redirection and foot placement as complementary mechanisms.
  At slow cadence, the stance controller has more time to redirect CoM; at high
  cadence, rapid foothold adjustment should carry more of the recovery.

Effective leg length/CoM height and step timing are later high-level control
variables. They may be exposed after baseline cadence-conditioned foothold
control works; they are not additional low-level rewards in G1.

## Metrics and promotion

For each stance chirality and cadence bin, log:

- CoM position and velocity relative to the stance foot at decision time;
- requested, reachable-clipped, and realized next foothold;
- touchdown error and action deadline;
- ankle/hip lateral work and load-transfer contribution;
- two-step left-to-left and right-to-right return-map error;
- locally identified return-map Jacobian and spectral radius, with bootstrap
  uncertainty;
- perturbation rejection time, falls, foot overlap, and reachability clips.

Promotion requires both left and right two-step maps to contract and remain
similar. Spectral radius is a diagnostic and selection metric, not a standalone
reward: the source paper explicitly notes that its simple model omits important
human mechanisms, especially ankle roll.

## Immediate correction recorded

The rejected Stage 71as branch attempted reciprocal support before Gate S and
used a zero locomotion command while the reciprocal-support reward retained a
positive command threshold. Its logged reciprocal reward was therefore exactly
zero. The branch also reached the known approximately 4.3-second teacher-free
failure horizon of its parent. Both facts prohibit interpreting its loss spike
as evidence about the proposed support oscillator.
