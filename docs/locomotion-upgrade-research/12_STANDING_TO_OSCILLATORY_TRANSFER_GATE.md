# Standing to Oscillatory Transfer Gate

This directive defines the only permitted transition from normal standing to
alternating gait training. It applies after the control-v1 plant, equal 35 mm
six-screw neck sidecar, and teacher-free standing policy are frozen.

The deployment order is refined by
[18](18_POST_STANDING_WEIGHT_SHIFT_CROUCH_DEPLOYMENT.md): after planted
transfer passes, train unloaded-knee compliance, a centered shallow
crouch-and-return, and coupled crouch/transfer before foot unloading. Radial
recovery remains blocked until flat symmetric walking passes. The stricter
current Gate S keeps a `0.1 deg` torso limit and a
`5 mm` whole-body COM target tolerance. The lower-torso projection must retain
at least `15 mm` of signed support-polygon margin; it is not forced onto the
COM target or geometric centroid.

## Why the intermediate stage exists

A visually quiet teacher-assisted manual rollout is not a standing-policy
pass. Starting foot-lift or forward-velocity rewards before the student can
hold its own COM inside the support polygon recreates the prior failure mode:
one leg remains loaded and straight while the other leg performs nearly all
recovery motion.

The first oscillator therefore transfers load without asking either foot to
leave the ground. The desired sequence is:

1. centered double support;
2. slow COM and pressure-center shift toward the left foot;
3. left support knee stays extended while the unloaded right knee flexes
   slightly;
4. return through centered double support;
5. repeat with right support and left-knee flexion.

The unloaded knee follows measured load transfer. Phase alone may not command
a knee bend against a loaded, planted foot.

## Gate S: freeze normal standing

Do not launch oscillatory transfer until the deterministic teacher-free
20-second standing evaluator passes its posture gate on adjacent checkpoints.
At minimum:

- no non-finite state;
- no foot overlap;
- visual torso remains vertical;
- whole-body COM remains within `5 mm` of the reset-calibrated mechanical
  support target;
- whole-body COM and lower torso each retain at least `15 mm` signed clearance
  from every measured support-polygon edge;
- the force-weighted contact-body pressure proxy stays within `25 mm` of the
  mechanical target; COM-to-proxy agreement remains diagnostic;
- bounded planar drift;
- both feet retain load;
- the six neck screws track the equal `-0.035 m` target without endpoint
  separation.

Training reward, teacher-assisted timeout fraction, and manual-view appearance
cannot substitute for this gate.

The lower-torso center error remains a diagnostic, not a target. Exact
lower-torso-to-centroid optimization was rejected after actuator sweeps found
that it conflicts with an otherwise plumb, centered control-v1 equilibrium.
Likewise, the pressure proxy uses contact-body origins rather than resolved
contact-patch points, so sub-centimeter equality with COM is not physically
meaningful and is not an independent promotion gate. See
[the 2026-07-30 calibration record](experiments/2026-07-30_STANDING_SUPPORT_GATE_CALIBRATION.md).

## Stage T0: planted bilateral weight transfer

Keep velocity and yaw commands exactly zero. Both feet remain planted.

- period: start at `1.2 s`, never faster than `0.9 s` in T0;
- left-minus-right support-bias amplitude: start at `0.15`, ramp only to
  `0.35`;
- lateral whole-body COM target: remain within the inner half of the measured
  double-support polygon;
- required signed polygon margin: at least `0.02 m`;
- loaded-knee flexion ceiling: `0.08 rad`;
- unloaded-knee bend target: begin in T0b at `0.04 rad`, then certify
  `0.08 rad` before crouch; larger flexion belongs to later release/swing
  stages;
- torso roll is a measured consequence, not the primary target, and remains
  below `0.04 rad`;
- both-foot contact duty: at least `0.95` per leg;
- no forward displacement reward and no swing clearance reward.

The oscillator amplitude advances only after both half-cycles satisfy the COM,
contact, knee, and neck gates. Left and right half-cycle scores use a geometric
mean so the active leg cannot hide failure of the other leg.

## Stage T0b/C0/C1: knee compliance and shallow crouch

The exact T0b, C0, and C1 contracts are defined in
[18](18_POST_STANDING_WEIGHT_SHIFT_CROUCH_DEPLOYMENT.md). Both feet remain
planted throughout these stages. Do not proceed directly from T0 to foot
unloading.

## Stage T1: alternating full support without progression

After S, T0a, T0b, C0, and C1 all pass teacher-free, acquire complete
alternate-leg support while retaining some toe or heel contact. T1 gives no
foot-flight credit:

- begin every half-cycle in measured double support;
- place both COM and capture point at least `0.010 m` inside the accepting
  foot's physical polygon;
- hold at least `0.90` load share on the accepting leg and at most `0.10` on
  the releasing leg for at least `0.12 s`;
- prove at least four holds per anatomical leg in each 20-second rollout;
- return through double support before the mirrored half-cycle; and
- keep the loaded knee below `0.10 rad` flexion.

The support proof must be measured before a release action can receive credit.
Knee motion, a phase target, or an instantaneous force dip is not proof.
The load target remains continuous: zero at double support, signed `0.80` at
the 90/10 peak, then a measured return through zero before the opposite side.
Combined-foot COM/capture/pressure centering is disabled in this active stage
because it would oppose movement over the accepting sole. Support margins,
torso verticality, loaded height, and COM-pressure alignment remain active.
Those center objectives stay active in `STAND` anchor lanes and are masked
only from `UNLOAD_T1`/`STEP_T2`; a global zero would silently weaken standing
retention.

## Stage T2: first careful steps

Only after T1 passes, allow a zero-progression bilateral foot-raise cycle:

- release only after the prior 90/10 support hold;
- clear the entire swing sole at least `0.020 m` above terrain for at least
  `0.08 s`;
- accept only an exclusive swing-foot touchdown while the stance foot remains
  loaded;
- recover double support before switching sides; and
- prove at least two valid raise/touchdown events per foot and at least four
  complete mirrored cycles per 20-second rollout.

After support is proven, T2 suspends the dense acquisition return until the
causal release/clearance/touchdown/double-support sequence completes. This
prevents a stationary one-legged policy from outscoring a completed transfer.
The whole-foot criterion is the minimum height of every measured sole corner,
not ankle height or toe-only clearance.

Retain:

- capture-point and COM margin gates;
- loaded-knee extensor reflex;
- alternating support-load tracking;
- bilateral half-cycle geometric-mean scoring;
- foot self-interaction and overlap termination;
- the frozen 35 mm neck sidecar.

Only the following flat-walking stage may add a forward command, initially no
greater than `0.05 m/s`. Increase speed only after adjacent deterministic
checkpoints improve. Terrain, pushes, turning, and lateral commands remain
disabled until a symmetric flat walking checkpoint passes.

## Rollback rules

Return to the last immutable stage if any adjacent checkpoint shows:

- lower teacher-free survival;
- a static one-sided load bias;
- loaded-knee collapse;
- loss of positive COM support margin;
- one half-cycle completing without the other;
- neck target spread approaching either endpoint;
- improved imitation loss without improved deterministic behavior.
