# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Configuration for the Dropbear humanoid robot (Isaac Lab ArticulationCfg).

This file has been rewritten to bring Dropbear up to the standard of
Unitree's locomotion stack:

  1. REMOVED the hardcoded `MassPropertiesCfg(mass=5.0)` override that was
     flattening the real ~58 kg articulation to 5 kg — it was the single
     biggest bug blocking walking. The USD already carries per-link masses.
  2. SPLIT `actuators` from 2 lumped groups into 4 physical-motor groups
     (arms, hips, knees-and-ankles, head Stewart lead-screws) with gains
     chosen to mirror Unitree H1's known-good walking config.
  3. ENABLED contact sensors and explicit geometric self-interaction rewards.
     Global articulation self-collision stays disabled because the CAD-derived
     USD contains many legitimate bearing/mount overlaps.
  4. LOWERED the solver position-iteration count from 255 (extreme, costs a
     lot of GPU time) to 8, matching Unitree's config. Can bump to 16 if
     we see jitter.
  5. EXPORTED `TORSO_BODY`, `FOOT_BODIES`, and joint-group regex constants
     at module scope so the env config and contact sensors can reference
     them without hardcoding.

If body names below turn out not to match the USD exactly, run
`scripts/inspect_bodies.py` — it prints every prim + joint name after loading
the articulation into Isaac Sim, and the output is used to fix the regexes
here.
"""

import os
from typing import Optional

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

# -----------------------------------------------------------------------------
# Body + joint name constants (referenced by velocity_env_cfg.py).
#
# Naming conventions:
#   - kscale URDF / Isaac Sim USD uses `_` in compound nouns (e.g.
#     `LL_skateboard_bearing_left_1`), where the MJCF uses `-`.
#   - The "torso" is the root rigid body that the freejoint attaches to.
#     In our URDF-derived USD this is `humanoid`.
#   - Feet are the skateboard-bearing bodies at the bottom of each leg
#     (4 contact points total — front/back of each foot).
# -----------------------------------------------------------------------------

TORSO_BODY = "world"
"""Name of the torso / root body. Used by height_scanner, termination, and the
base-mass randomization. Confirmed by `inspect_bodies.py`: body index 0 is
'world' (the articulation root). The 'torso_RMD_X10*' bodies are motor rotors,
not the structural torso."""

FOOT_BODIES_REGEX = "(LL|RL)_skateboard_bearing_.*"
"""Regex matching the 4 foot contact bodies (2 per foot). Used by contact
sensor, feet_gait, foot_clearance, feet_slide, feet_contact_forces rewards.
Adjust if `inspect_bodies.py` reveals different names."""

DISTAL_FOOT_BODIES = [
    "LL_skateboard_bearing_left_2",
    "RL_skateboard_bearing_left_2",
]
"""The two actual distal foot rigid bodies, ordered left then right.

``FOOT_BODIES_REGEX`` also matches skateboard bearings inside the knees and
four-bar linkages, so it is intentionally not suitable for inter-foot
clearance.  These exact bodies carry each foot's collision geometry.
"""

# Joint regex groups used by the 22-dim body policy action and the
# joint_deviation reward terms.
LEFT_ARM_JOINTS = ["LH_yaw", "LH_pitch", "LH_roll", "LH_elbow_joint", "LH_wrist_roll"]
RIGHT_ARM_JOINTS = ["RH_yaw", "RH_pitch", "RH_roll", "RH_elbow_joint", "RH_wrist_roll"]
ARM_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS  # 10

# Pelvic-girdle joints (4): the intermediate joints between torso and the
# hip-yaw/knee chain. These are the "chassis-square" joints that we penalize
# deviation on so the policy doesn't twist its pelvis to cheat forward motion.
PG_JOINTS = [
    "PG_left_leg_pitch", "PG_left_leg_roll",
    "PG_right_leg_pitch", "PG_right_leg_roll",
]  # 4

HIP_JOINTS = ["LL_hip_joint", "RL_hip_joint"]  # 2 (hip-yaw-ish)
KNEE_JOINTS = ["LL_knee_actuator_joint", "RL_knee_actuator_joint"]  # 2
ANKLE_JOINTS = [
    "LL_Revolute67", "LL_Revolute81",
    "RL_Revolute67", "RL_Revolute81",
]  # 4  (ankle-ish revolute joints in the lower-leg chain)

LEG_JOINTS = HIP_JOINTS + KNEE_JOINTS + ANKLE_JOINTS  # 8

SHOULDER_JOINTS = ["LH_yaw", "RH_yaw"]  # 2 — shoulder yaw only for arm swing

BODY_POLICY_JOINTS = ARM_JOINTS + PG_JOINTS + LEG_JOINTS  # 22 — full-body policy
# 14-joint walking policy: legs + pelvis + shoulder yaw only. Reduces action
# space complexity during the balance/walking learning phase. Full arms add
# noise without contributing to balance. Add full arms back once the policy
# walks stably. Matches the original Direct-env action_space=14.
WALK_POLICY_JOINTS = PG_JOINTS + HIP_JOINTS + KNEE_JOINTS + ANKLE_JOINTS + SHOULDER_JOINTS  # 14

HEAD_JOINTS = [f"head_LeadScrew{i}" for i in range(1, 7)]  # 6 — NOT policy inputs
ALL_JOINTS = BODY_POLICY_JOINTS + HEAD_JOINTS  # 28

# Parallel-mechanism auxiliary joints. inspect_bodies.py shows the Dropbear USD
# exposes 91 articulated joints, of which ALL_JOINTS drives only 28. The other
# 63 are the "broken tree" edges left over when each closed-loop in the real
# robot (2 knee four-bars + 2 elbow four-bars + 6 Stewart U-joints) got cut at
# one joint during URDF/USD authoring — URDF cannot represent loops.
#
# If we leave these passive (no actuator entry below), they free-swing. Over
# ~6000 physics steps small integration errors accumulate, the cut-loop ends
# drift apart, and the articulation explodes to FP32 infinity (we observed
# bodies flying to |x| > 10^13 m after ~90s of training).
#
# Fix: stiff-PD them to their rest pose (0). This collapses each four-bar to
# its primary driven joint (which is what walking policies actually use) and
# leaves the tie-rod / U-joint bodies rigidly attached to their upstream
# parent. Cost: four-bar kinematic accuracy (the tie rods won't visibly swing
# with the knee). Benefit: stable physics. Re-visit via PhysX equality
# constraints in the USD if the gait is sensitive to tie-rod dynamics (rare).
PARASITIC_JOINTS = [
    # Elbow four-bar auxiliary joints (10)
    "LH_Revolute32", "LH_Revolute41", "LH_Revolute42", "LH_Revolute44", "LH_Revolute123",
    "RH_Revolute32", "RH_Revolute41", "RH_Revolute42", "RH_Revolute44", "RH_Revolute123",
    # Knee four-bar + ankle parasitic joints (30 — includes :0/:1/:2 U-joint splits)
    "LL_Revolute28", "LL_Revolute29", "LL_Revolute33", "LL_Revolute37",
    "LL_Revolute47", "LL_Revolute49", "LL_Revolute87", "LL_Revolute88", "LL_Revolute119",
    "LL_Revolute115:0", "LL_Revolute115:1", "LL_Revolute115:2",
    "LL_Revolute117:0", "LL_Revolute117:1", "LL_Revolute117:2",
    "RL_Revolute28", "RL_Revolute29", "RL_Revolute33", "RL_Revolute37",
    "RL_Revolute47", "RL_Revolute49", "RL_Revolute87", "RL_Revolute88", "RL_Revolute119",
    "RL_Revolute115:0", "RL_Revolute115:1", "RL_Revolute115:2",
    "RL_Revolute117:0", "RL_Revolute117:1", "RL_Revolute117:2",
    # Stewart-platform U-joint parasitic joints (23)
    "head_Revolute_26", "head_Revolute_27",
    "head_Revolute_34", "head_Revolute_37", "head_Revolute_38",
    "head_Revolute_44", "head_Revolute_45",
    "head_Revolute_47", "head_Revolute_48",
    "head_Revolute_54", "head_Revolute_55",
    "head_Revolute_57", "head_Revolute_58",
    "head_Revolute_64", "head_Revolute_65",
    "head_Revolute_67", "head_Revolute_68",
    "head_Revolute_74", "head_Revolute_75",
    "head_Revolute_77", "head_Revolute_78",
    "head_Revolute_84", "head_Revolute_85",
]  # 63 total — 10 + 30 + 23

# Split by load path. Leg parasitics (30) carry the robot's weight through
# knee/ankle four-bars and need stiffness; arm + head parasitics (33) don't.
# Keeping them in separate actuator groups lets us apply stiff PD ONLY where
# it's structurally required, which shrinks the coupled stiff DOF count from
# 63 → 30 and makes the PhysX mass-matrix better conditioned. See actuator
# config below for the 2026-04-24 c evolution note.
PARASITIC_LEG_JOINTS = [j for j in PARASITIC_JOINTS if j.startswith(("LL_", "RL_"))]
PARASITIC_ARM_HEAD_JOINTS = [j for j in PARASITIC_JOINTS if not j.startswith(("LL_", "RL_"))]


# -----------------------------------------------------------------------------
# Articulation config
# -----------------------------------------------------------------------------


@configclass
class DropbearArticulationCfg(ArticulationCfg):
    """`ArticulationCfg` + Dropbear-specific metadata.

    The `joint_sdk_names` ordering is the on-robot servo bus ordering used when
    deploying a trained policy to the physical robot. It is NOT necessarily
    the order the simulator assigns (which depends on USD traversal), but
    Isaac Lab's `Articulation.find_joints(names)` returns indices in the order
    of the query list, so we always remap between simulator and SDK orderings
    through this list.
    """

    joint_sdk_names: Optional[list[str]] = None
    soft_joint_pos_limit_factor: float = 0.9


# -----------------------------------------------------------------------------
# DROPBEAR_CFG
# -----------------------------------------------------------------------------

DROPBEAR_CFG = DropbearArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{os.path.dirname(__file__)}/dropbear.usd",
        # Contact sensors provide foot-contact, air-time, and force data that
        # five reward terms read. They must be activated on spawn.
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            # Moderate damping keeps the articulation numerically stable on
            # push events without killing the gait (Unitree uses 0.0 damping
            # + careful PD, we're a bit more conservative until we know the
            # actuator model fits).
            linear_damping=0.0,
            angular_damping=0.0,
            # Velocity caps dropped from 1000.0 → sane humanoid limits on
            # 2026-04-24. At iter 121 of a previously-stable run, a single
            # transition produced NaN in an observation (1-in-744k rare event)
            # and crashed PPO's update. Root cause: some depenetration impulse
            # or limit-crossing event pushed a body velocity to a value that
            # triggered solver NaN. Humans max out at ~12 m/s CoM and ~30 rad/s
            # joint angular velocity; capping at 20 m/s and 50 rad/s gives
            # plenty of headroom for realistic motion but bounds the solver
            # before it can emit a pathological number.
            max_linear_velocity=20.0,
            max_angular_velocity=50.0,
            max_depenetration_velocity=1.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # DISABLED 2026-04-24: Dropbear's USD has 90 rigid bodies (every motor
            # rotor, bearing, mount, tie-rod, and u-joint of the CAD assembly is
            # a separate rigid body). With self-collisions on, the solver checks
            # ~4000 pairs at t=0, many of which are CAD-legitimate overlaps
            # (bearing inside its mount, motor rotor inside its stator's bracket,
            # etc.). These register as massive interpenetration impulses on
            # frame 1 — we observed ω ≈ 500 rad/s on spawn + angular-velocity
            # reward of -129,891 per 1-step episode. Physics explosion.
            #
            # Unitree's H1/G1 also run with self-collisions disabled — their
            # configs confirm this is the standard locomotion-RL practice. Re-add
            # them only after (a) auditing the USD for CAD-artifact overlaps, or
            # (b) authoring an explicit collision-pair filter limited to
            # foot-foot and foot-ground interactions.
            enabled_self_collisions=False,
            # Matches Unitree's H1/G1: 8 position iterations is enough for a
            # humanoid at dt=5ms. The old setting of 255 was masking a
            # numerical instability elsewhere (the 5-kg mass override) and
            # cost ~30× more solver time than needed.
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
            fix_root_link=False,
        ),
        # NOTE: no `mass_props` override. The old `MassPropertiesCfg(mass=5.0)`
        # was crushing a 58-kg humanoid into a 5-kg ragdoll with the original
        # inertia tensors, which is physically incoherent and guaranteed to
        # blow up any sim. The USD's per-link masses are correct.
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # --- Coordinate-system fix (2026-04-29) ---
        # The Dropbear URDF was authored in Fusion 360 (Y-up). The URDF root
        # joint (`base_link_sim_world_joint`) applies a 90° RPY roll to
        # convert from Fusion Y-up to world Z-up. However, when the URDF was
        # baked into the USDC file, the roll was applied with the wrong sign
        # (−90° instead of +90°), leaving the robot inverted: all 90 bodies
        # spawn ABOVE the root body ("world"), with the skateboard-bearing
        # feet at world+~1 m instead of world−1 m. Confirmed by running
        # inspect_bodies.py at spawn: lowest body = world at z=0.9993 m,
        # contact bearings at z ≥ 1.47 m (visible) / ~2.0 m (estimated).
        #
        # Fix: rot=(0, 1, 0, 0) is a 180° rotation around the X-axis
        # (quaternion w=0, x=1, y=0, z=0). This un-inverts the robot so that
        # legs extend downward. With feet at world+~1 m before the flip, they
        # end up at world−1 m after the flip, placing them at z≈0 (ground)
        # when world spawns at pos.z=1.0 m.
        # pos.z: after the 180° flip, bodies that were world+Δ above (in the
        # inverted pose) are now world−Δ below. Pre-flip data confirmed
        # bodies up to world+0.47 m visible; estimated contact bearings at
        # world+~1 m. The comment in 2026-04-29 had set 1.5 m as a "safe"
        # margin, but that created a 0.5 m free-fall on every episode reset:
        # 16 steps of fall + 2 steps of underdamped bounce → 100 %
        # base_height termination, robot never learned to stand.
        # Lowered to 1.02 m (2 cm buffer): feet land just above terrain at
        # spawn, with a 0.02 m depenetration margin for any body that dips
        # slightly below. With pos.z = 1.0 m the comment confirms feet land
        # at z ≈ 0; 1.02 m avoids any terrain-penetration impulse on frame 1.
        pos=(0.0, 0.0, 0.02),
        #rot=(0.0, 1.0, 0.0, 0.0),
        joint_pos={
            # A slight knee flex + hip pitch puts the robot in a natural
            # "standing-ready" pose, which is the canonical RL init for
            # humanoid walking and matches H1's default.
            "LH_yaw": 0.0, "LH_pitch": 0.0, "LH_roll": 0.0,
            "LH_elbow_joint": 0.3, "LH_wrist_roll": 0.0,
            "RH_yaw": 0.0, "RH_pitch": 0.0, "RH_roll": 0.0,
            "RH_elbow_joint": 0.3, "RH_wrist_roll": 0.0,
            "PG_left_leg_pitch": -0.1, "PG_left_leg_roll": 0.0,
            "PG_right_leg_pitch": -0.1, "PG_right_leg_roll": 0.0,
            "LL_hip_joint": 0.0, "LL_knee_actuator_joint": 0.3,
            "RL_hip_joint": 0.0, "RL_knee_actuator_joint": 0.3,
            "LL_Revolute67": -0.2, "LL_Revolute81": 0.0,
            "RL_Revolute67": -0.2, "RL_Revolute81": 0.0,
            "head_LeadScrew1": 0.0, "head_LeadScrew2": 0.0,
            "head_LeadScrew3": 0.0, "head_LeadScrew4": 0.0,
            "head_LeadScrew5": 0.0, "head_LeadScrew6": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        # --- Arms: 10 joints, low torque, moderate stiffness ---
        # Mirrors H1 "GO2HV-1/-2" arm gains. The policy will mostly keep these
        # near default (via joint_deviation_arms penalty) so stiffness matters
        # more than peak torque.
        "arms": ImplicitActuatorCfg(
            joint_names_expr=ARM_JOINTS,
            effort_limit=40.0,
            velocity_limit=20.0,
            stiffness=50.0,
            damping=2.0,
            armature=0.01,
        ),
        # --- Pelvic girdle (4) + hip-yaw-ish (2): high torque, firm ---
        # damping raised 2→5: at d=2 with k=150, effective damping ratio
        # ζ = d/(2√(k·I)) ≈ 0.10 for I≈0.5 kg·m² (hip inertia) — underdamped.
        # d=5 gives ζ≈0.25, reducing pelvis oscillation during weight transfer.
        "hips": ImplicitActuatorCfg(
            joint_names_expr=PG_JOINTS + HIP_JOINTS,
            effort_limit=200.0,
            velocity_limit=23.0,
            stiffness=150.0,
            damping=5.0,
            armature=0.01,
        ),
        # --- Knees (2): highest peak torque, most-loaded joints ---
        # damping raised 4→12: critical damping at k=200, I≈0.5 kg·m² requires
        # d_crit = 2√(200·0.5) ≈ 20. d=12 gives ζ≈0.60 — lightly underdamped,
        # matching Unitree H1 knee gains (k=200, d=10). d=4 (ζ=0.20) was
        # causing visible knee oscillation that destabilised the second step.
        "knees": ImplicitActuatorCfg(
            joint_names_expr=KNEE_JOINTS,
            effort_limit=300.0,
            velocity_limit=14.0,
            stiffness=200.0,
            damping=12.0,
            armature=0.01,
        ),
        # --- Ankle-ish (4): IMPORTANT — increase stiffness + torque for push-off ---
        # Ankles are the primary push-off joint. The second step fails because
        # k=40 / 40 N·m is too compliant to generate forward momentum during
        # stance-to-swing transition. A 58 kg human at walking speed needs
        # ~80–120 N·m ankle torque at push-off. Raising k=40→80 and limit=40→80.
        # NOTE: confirm that LL_Revolute67 / LL_Revolute81 ARE the ankle joints
        # and not some other link — if they're the wrong joints, adjust accordingly.
        "ankles": ImplicitActuatorCfg(
            joint_names_expr=ANKLE_JOINTS,
            effort_limit=80.0,
            velocity_limit=9.0,
            stiffness=80.0,
            damping=4.0,
            armature=0.01,
        ),
        # --- Head Stewart lead-screws (6): prismatic, high stiffness (N/m),
        # policy does NOT drive these during walking. PD holds them at zero
        # offset from init_state.
        "head": ImplicitActuatorCfg(
            joint_names_expr=HEAD_JOINTS,
            effort_limit=100.0,
            velocity_limit=0.5,  # prismatic, small range
            stiffness=5000.0,   # N/m for prismatic
            damping=50.0,
            armature=0.001,
        ),
        # --- Parallel-mechanism parasitic joints (63): split by load path ---
        # These are the "cut edges" of the 10 real closed loops in Dropbear
        # (2 knee + 2 elbow four-bars + 6 Stewart U-joints). URDF/USD cannot
        # represent them as closures, so they show up as tree leaves that can
        # drift to FP32 infinity over ~6000 steps if fully passive.
        #
        # 2026-04-24 a — stiff spring lock k=2000, d=100 on all 63 joints:
        #   Kept physics stable for ~24 rollout steps but produced NaN in
        #   applied torques on some small fraction of envs. The effective
        #   stiffness along modes coupled through the 91-joint articulation
        #   was high enough to make PhysX's implicit mass-matrix inversion
        #   near-singular. Visual symptom: robots floated and flipped slowly.
        # 2026-04-24 b — damping-only k=0, d=50 on all 63 joints:
        #   NaN crash gone, training ran 614 iters stably. BUT: robot fell in
        #   18 steps (0.36s) on every episode (100 % base_height termination).
        #   Leg four-bars had no restoring force, so the knee/ankle cut edges
        #   sagged under gravity and the legs went floppy immediately. Policy
        #   converged to "do nothing, fall" local minimum.
        # 2026-04-24 c — split legs (k=500) vs arms+head (k=0):
        #   Attempted to add moderate stiffness to leg parasitics to resist
        #   sag. ZERO observable effect on the failure mode — ep length stuck
        #   at 18 steps, 100 % base_height termination, just like with k=0 on
        #   all 63. That rules out "parasitic sag" as the cause of the fall.
        #   The real cause is elsewhere (likely impact-bounce from underdamped
        #   primary PD + insufficient reset diversity → policy can't escape
        #   the do-nothing local minimum).
        # 2026-04-24 d — revert leg parasitics to k=0 (current):
        #   Keep the split into two actuator groups for future flexibility,
        #   but run both at damping-only. PD-pulling the parasitic cut joints
        #   to 0 while the primary driven joint is at 0.3 rad creates a four-
        #   bar kinematic inconsistency and internal stress; letting them
        #   float is kinematically cleaner.
        # Longer-term: author PhysX equality constraints in the USD. That's
        # the real fix; this is a local-workstation pragmatic compromise.
        "parasitic_legs": ImplicitActuatorCfg(
            joint_names_expr=PARASITIC_LEG_JOINTS,
            effort_limit=50.0,
            velocity_limit=5.0,
            stiffness=0.0,
            damping=50.0,
            armature=0.01,
        ),
        "parasitic_arm_head": ImplicitActuatorCfg(
            joint_names_expr=PARASITIC_ARM_HEAD_JOINTS,
            effort_limit=50.0,
            velocity_limit=5.0,
            stiffness=0.0,
            damping=50.0,
            armature=0.01,
        ),
    },
    joint_sdk_names=ALL_JOINTS,
)

__all__ = [
    "DROPBEAR_CFG",
    "DropbearArticulationCfg",
    "TORSO_BODY",
    "FOOT_BODIES_REGEX",
    "LEFT_ARM_JOINTS", "RIGHT_ARM_JOINTS", "ARM_JOINTS",
    "PG_JOINTS", "HIP_JOINTS", "KNEE_JOINTS", "ANKLE_JOINTS", "LEG_JOINTS",
    "SHOULDER_JOINTS",
    "BODY_POLICY_JOINTS", "WALK_POLICY_JOINTS", "HEAD_JOINTS", "ALL_JOINTS",
]
