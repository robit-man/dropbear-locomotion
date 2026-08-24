# 23 — 2025–2026 Push-Recovery Literature and Reward Review

- Review date: 2026-08-13
- Evidence window: 2025-01-01 through 2026-08-13
- Scope: biped/humanoid push recovery, capturability, recovery-mode routing,
  disturbance estimation, reinforcement-learning objectives, and evaluation
- Status: research synthesis and engineering recommendation
- Authority: this document sharpens documents 20 and 22 but does not authorize
  PPO, bypass a control-v1 gate, or promote a checkpoint

## Bottom line

The strongest 2025–2026 evidence does not support one monolithic “stay upright”
reward. Push recovery is a constrained hybrid-control problem:

1. use ankle/ZMP and whole-body momentum while current support remains viable;
2. predict loss of planted recoverability before a fixed angle is reached;
3. choose a reachable foot or auxiliary contact, its timing, and its load
   acceptance when a step is required;
4. recapture COM/momentum inside the new support;
5. restore nominal posture and style only after safety has returned.

A fixed torso angle is not the point of no return. The boundary depends on COM
position and velocity, support geometry, CoP/friction, contact state, and
remaining torque and torque-rate authority. Rewards must therefore be
mode-routed and progress-based. Strong height, pose, style, action-rate, or
energy terms during the catch can prevent the knee bend, rapid swing, and
touchdown needed to survive.

## Evidence map

| Source | Method and evidence | Useful result | Transfer limit |
|---|---|---|---|
| REF-037, Dai/Ames 2025 | Hybrid reduced-order MPC; full manuscript | Foot placement, step timing, and ZMP/ankle authority are complementary | Cassie simulation and reduced-order model |
| REF-038, Bracing 2025 | SRB-MPC plus HLIP, predicted recovery mode, wall contact | Predictive switching and reachable auxiliary contacts expand recovery | Open-floor Dropbear cannot assume a wall |
| REF-039, Booster Gym 2025 | End-to-end PPO, domain randomization, hardware impact demo | Practical observation/reward taxonomy and robustness exposure | No controlled push-success surface or causal reward ablation |
| REF-040, Raz et al. 2025 | HJB backward reachability with actuator/contact limits | Point of no return is a viability boundary V = 0, not a tilt angle | Planar human ankle-only model |
| REF-041, ADAPT 2026 | Momentum observer plus disturbance-aware policy/history | Residual wrench estimates can condition recovery and transfer | Observer delay makes it auxiliary during impulses |
| REF-042, PSM 2026 | Predictive, state-conditioned, mirrored style model | Style can return after recovery without time-indexed imitation fighting it | Incomplete disturbance/reward specification |
| REF-043, RecoverFormer 2026 | Transformer and contact-affordance preprint | History/mode/affordance are hypotheses worth isolated tests | Internal contradictions; numerical and reward claims quarantined |
| REF-044, Zhang et al. 2025 | Hierarchical no-step/fall-prediction/step architecture | Independent architectural corroboration | Extended-abstract-only content review |
| REF-012, HMP 2026 | Reusable discrete motion prior | Optional later prior for restoration/style | Synthetic base-velocity injection is not a physical push protocol |

## Disturbance math: specify the event physically

A force label alone is not comparable across robot mass, duration, or
application point. For a force F(t) applied over [t0,t1],

    J = integral(t0,t1) F(t) dt
    Delta v_COM approximately equals J / m
    Delta H = integral(t0,t1) r(t) cross F(t) dt

The test record must retain requested and measured force, duration, impulse,
COM velocity change, application point, and angular impulse. A “0.5 m/s push”
means a target measured COM velocity change, not 0.5 N, and not one fixed force
for every duration. The 0.5–3.0 s cases requested for Dropbear are sustained
disturbances; short impacts and sustained forces must remain separate bins.

## Fast capture proxy: LIP and DCM

For approximately constant COM height z0,

    omega = sqrt(g / z0)
    xi = c + c_dot / omega
    xi_dot = omega (xi - p)

where c is horizontal COM, p is CoP/ZMP, and xi is the divergent component of
motion or extrapolated COM. With fixed p over preview interval tau,

    xi(t + tau) = p + exp(omega tau) (xi(t) - p)

This is useful for a fast support-relative feature, a nominal foothold prior,
and diagnostics. It is not a global no-step boundary: variable height, angular
momentum, torque/rate saturation, friction, and multi-contact geometry violate
its assumptions. Use DCM/XCoM as one observation and conservative trigger
feature, never as the sole classifier.

## Formal planted-recovery boundary

Let S be a controlled-invariant quiet-standing target and phi the constrained
dynamics. The finite-horizon backward-reachable set is

    G_T(S) = {x | there exists admissible u(.) with phi(T; x, u) in S}

For implicit target S = {x | g(x) <= 0}, the Hamilton–Jacobi value obeys

    partial_t V + min_u grad(V) dot f(x,u) = 0
    V(0,x) = g(x)

and recoverability is V(t,x) <= 0. Define a project-facing margin

    m_v(x) = -V(x)

so positive margin means planted recovery remains feasible. Enter catch-step
mode below a conservative off threshold and return to planted mode only above
a larger on threshold. This hysteresis avoids chattering.

Computing full 83-DOF HJB reachability is impractical. For Dropbear, estimate a
conservative low-dimensional margin from deterministic planted-recovery
rollouts over:

- support-relative COM/DCM position and velocity;
- corrected upper-torso orientation and angular velocity;
- per-foot contact, load, and CoP margin;
- current support polygon and friction estimate;
- ankle, hip, and knee state;
- remaining torque and torque-rate headroom;
- disturbance direction, event age, and estimated impulse.

Calibrate uncertainty and route to a step before the lower confidence bound
crosses zero. A fixed angle may remain a terminal safety bound, not the switch.

## Hybrid controller and policy modes

The literature supports this finite-state sequence:

    PLANTED -> PREPARE -> CATCH_STEP -> TOUCHDOWN -> RECAPTURE -> RESTORE

- PLANTED uses ankle/ZMP, hip, arms, and allowable knee compliance.
- PREPARE selects the recovery leg, unloads it, lowers COM when useful, and
  chooses a reachable capture region.
- CATCH_STEP jointly controls foothold and timing; it does not chase one
  unconstrained point.
- TOUCHDOWN requires an exclusive physical contact event and load acceptance.
- RECAPTURE dissipates divergent COM and centroidal angular momentum, allowing
  another step when one is insufficient.
- RESTORE returns torso, loaded height, stance width, and locomotion/style
  targets only after a stable dwell.

Dai/Ames show why foot location alone is insufficient: timing and ZMP/ankle
authority materially change the recoverable set. Bracing adds predicted-state
routing and reachable auxiliary contacts. Arms should remain active as
centroidal-momentum authority, but hand bracing must require a real, reachable
surface.

## Reward design

### Hierarchy

Contact validity, non-penetration, finite state, joint/torque limits, and
survival are hard constraints or fail-closed gates. Scalar rewards cannot
trade them away. Within valid transitions, use

    R_t = R_mode,t + R_transition,t - C_mode,t

with terms masked by recovery mode. Reward bounded progress:

    r_progress(y) = clip(y_t+1 - y_t, -delta, delta)

### PLANTED

- reward increasing viability margin m_v;
- reward increasing support/DCM margin and reducing torso angular rate;
- permit ankle, hip, knee, and arm correction;
- penalize an unnecessary step only while planted recovery is confidently
  feasible;
- keep equal-load, zero-speed, pose, and height terms weak enough to permit
  transient recovery motion.

### PREPARE and CATCH_STEP

- reward correct recovery-leg selection for disturbance direction and support;
- reward reduction in distance from predicted DCM/capture state to the
  reachable foothold region, not distance to an infeasible point;
- reward timely unloading and toe-off after the event;
- reward clearance only while the selected swing foot is truly unloaded;
- penalize crossing, self-collision, foot overlap, unreachable targets, and
  wrong-direction swing;
- do not penalize required knee bend, COM drop, rapid action change, or a
  protective power burst.

A bounded reachability-progress term is

    r_region = clip(d(xi_t, R_feasible) - d(xi_t+1, R_feasible), -delta, delta)

where d is distance to the feasible capture region.

### TOUCHDOWN

Give one-shot credit only for a debounced, exclusive physical touchdown after
toe-off. It must be the commanded recovery foot, occur inside the feasible
region, accept load without slip, and produce positive new-support margin.
Reset/contact bounce and persistent double support receive no touchdown credit.

### RECAPTURE and RESTORE

- reward decay of COM velocity, divergent motion, torso angular velocity, and
  centroidal angular momentum;
- reward increasing viability/support margin under the new contact;
- allow another step when margin remains negative;
- require stable loaded height, upright upper torso, valid support dwell, and
  low slip before restoration;
- re-enable energy, action-rate, nominal-pose, and style penalties gradually
  after the safety dwell.

### Style and efficiency

PSM supports state-conditioned, left/right-equivariant style targets after
recapture. Time-indexed imitation should be zero during emergency recovery,
because it asks the robot to resume a clocked pose instead of responding to
its state. Energy and positive-power costs are useful tie-breakers after
survival; they must never dominate the first protective action.

## Observations

The actor should observe, without privileged-force leakage:

- support-relative COM/DCM state and conservative viability margin plus
  uncertainty;
- exact per-foot contact/load/CoP and support chirality;
- corrected upper-torso orientation/rate and loaded height;
- joint state, motor effort estimate, and torque/rate headroom;
- disturbance estimate, direction, age, measured COM velocity jump, and
  short state/residual history;
- reachable foothold masks or compact capture-region descriptors;
- previous action and controller/recovery mode.

ADAPT's generalized-momentum observer provides an auxiliary estimate. With
generalized momentum p = M(q)v,

    z = estimated_tau_external - K_o p
    z_dot = -K_o (beta + tau_motor + estimated_tau_external)
    estimated_tau_external = z + K_o p

Base force can be normalized by mg, base moment by mg times a reference
length, and joint residual by effort limits. Because filtering delays impulse
detection, immediate IMU, COM/DCM, torso, contact, and event-time channels
must remain.

## Training and evaluation implications

This review does not override bilateral prerequisites. Control-v1 must first
pass reciprocal weight transfer, load-conditioned foot release, staged
bilateral swing, deterministic standing/gait evaluation, and the actual
manual-viewer gate. A push reward cannot repair a missing bilateral skill.

Once those gates pass, retain the existing 0.02–0.50 m/s ladder in document 22
and expand it as a measured disturbance matrix:

- radial direction, application height, stance phase, and support leg;
- impulsive versus 0.5, 1, 2, and 3 s sustained disturbances;
- planted-only, one-step, and multi-step recovery regimes;
- held-out direction/magnitude/duration combinations;
- deterministic adjacent-checkpoint comparison.

Every bin must report event realization, 10 s post-event survival, step count,
first-action and toe-off latency, touchdown time/location, viability margin
before/after touchdown, support-polygon margin, slip/crossing/contact validity,
per-leg use, torso/height recovery, and energy after safety. For walking,
require at least 20 s non-falling command tracking and retain
direction-specific results. Aggregate success can hide a failed sector.

## Prohibited shortcuts

- Do not use a fixed torso angle as the point-of-no-return classifier.
- Do not pin absolute COM position or constant height through a capture step.
- Do not reward knee bend or foot lift without unload, direction, touchdown,
  and recapture causality.
- Do not keep unconditional no-step, action-rate, energy, or style penalties
  active after planted viability is lost.
- Do not infer a physical push from a synthetic base-velocity write.
- Do not give the actor critic-only force/contact information at deployment.
- Do not claim robustness from one aggregate success percentage.
- Do not copy RecoverFormer's numerical claims or reward formulation without
  independent reproduction.

## Decision for Dropbear

Documents 20 and 22 already contain the correct catch-step stage ordering,
support-relative capture features, and causal contact gates. The principal
upgrade is to replace any conceptual fixed-angle PONR with a conservative
planted-recovery viability margin, expose actuator/contact headroom, and mask
posture/style/efficiency costs during capture. No current Stage290 rejection
is changed, and no push PPO is authorized by this artifact.
