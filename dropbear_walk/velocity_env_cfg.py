# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Dropbear velocity-tracking walking environment (ManagerBasedRL).

Mirrors `unitree_rl_lab/tasks/locomotion/robots/h1/velocity_env_cfg.py`, with
Dropbear-specific asset, joint-name regexes, and body references. Produces the
standard Isaac Lab managers:

  - Scene: terrain generator (flat + cobblestones), robot, contact forces on
    every link (air-time tracked), height scanner on torso.
  - Actions: 22-dim JointPositionAction on body joints (head stays at default
    PD target — Stewart-platform head is not driven by the walking policy).
  - Observations: asymmetric actor/critic — PolicyCfg is noised, CriticCfg
    gets privileged base_lin_vel + joint_effort.
  - Commands: UniformLevelVelocityCommand with a curriculum that widens the
    commanded range once tracking reward > 0.5 * weight.
  - Rewards: task tracking (heading-frame exp) + 13 regularization and gait
    shaping terms (feet_gait, foot_clearance, energy, joint_deviation by body
    region, undesired_contacts, etc.).
  - Terminations: time_out + root_height + base_contact.
  - Events: startup DR (friction buckets, torso mass add), reset state
    randomization, interval push.
  - Curriculum: terrain_levels_vel + lin_vel_cmd_levels.

Two concrete env classes:
  - `DropbearVelocityEnvCfg` — the training env (4096 envs by default).
  - `DropbearVelocityPlayEnvCfg` — inference/eval (32 envs, command range
    pinned to limit_ranges so the visualizer shows aggressive maneuvers).

A third `DropbearVelocityLocalEnvCfg` subclass with num_envs=256 + flat terrain
only is registered for fast local smoke tests on a workstation GPU.
"""
from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from .isaaclab_asset.dropbear import (
    ALL_JOINTS,
    ARM_JOINTS,
    BODY_POLICY_JOINTS,
    DISTAL_FOOT_BODIES,
    DROPBEAR_CFG,
    FOOT_BODIES_REGEX,
    HIP_JOINTS,
    PARASITIC_JOINTS,
    PG_JOINTS,
    SHOULDER_JOINTS,
    TORSO_BODY,
    WALK_POLICY_JOINTS,
)
from .mdp import (  # noqa: F401 — all referenced by string in configclass fields
    UniformLevelVelocityCommandCfg,
)
from . import mdp
from .obstacle_terrain import ForwardBoxTerrainCfg


NON_WALK_JOINTS = [
    joint_name
    for joint_name in ALL_JOINTS + PARASITIC_JOINTS
    if joint_name not in WALK_POLICY_JOINTS
]

POSE_HEIGHT_BODIES = [
    "torso_RMD_X10__1_Rotor_1",
    "torso_RMD_X10Rotot_1",
]

COM_CONTROL = os.environ.get("DROPBEAR_COM_CONTROL") == "1"
COM_STAND_HEIGHT = float(os.environ.get("DROPBEAR_COM_STAND_HEIGHT", "1.20"))
COM_HEIGHT_DELTA = float(os.environ.get("DROPBEAR_COM_HEIGHT_DELTA", "0.0"))
COM_HEIGHT_ERROR_SCALE = float(
    os.environ.get("DROPBEAR_COM_HEIGHT_ERROR_SCALE", "0.05")
)
COM_VERTICAL_VELOCITY_ERROR_SCALE = float(
    os.environ.get("DROPBEAR_COM_VERTICAL_VELOCITY_ERROR_SCALE", "0.10")
)
GAIT_PERIOD = float(os.environ.get("DROPBEAR_GAIT_PERIOD", "0.60"))
DIRECTIONAL_OBSTACLE_TERRAIN = (
    os.environ.get("DROPBEAR_DIRECTIONAL_OBSTACLE_TERRAIN") == "1"
)
OBSTACLE_TERRAIN = (
    os.environ.get("DROPBEAR_OBSTACLE_TERRAIN") == "1"
    or DIRECTIONAL_OBSTACLE_TERRAIN
)
TERRAIN_HEIGHT_SCAN = (
    os.environ.get("DROPBEAR_TERRAIN_HEIGHT_SCAN") == "1"
    or OBSTACLE_TERRAIN
)


# -----------------------------------------------------------------------------
# Terrain
# -----------------------------------------------------------------------------

_SUB_TERRAINS = {
    "flat": terrain_gen.MeshPlaneTerrainCfg(
        proportion=0.35 if OBSTACLE_TERRAIN else 1.0
    ),
}
if DIRECTIONAL_OBSTACLE_TERRAIN:
    for _direction in (
        "forward",
        "backward",
        "left",
        "right",
        "turn_left",
        "turn_right",
    ):
        _SUB_TERRAINS[f"{_direction}_box"] = ForwardBoxTerrainCfg(
            proportion=0.65 / 6.0,
            height_range=(0.03, 0.14),
            approach_direction=_direction,
            forward_distance=1.0,
            forward_length=0.30,
            lateral_width=1.40,
        )
elif OBSTACLE_TERRAIN:
    _SUB_TERRAINS["forward_box"] = ForwardBoxTerrainCfg(
        proportion=0.65,
        height_range=(0.03, 0.14),
        approach_direction="forward",
        forward_distance=1.0,
        forward_length=0.30,
        lateral_width=1.40,
    )

COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=9,
    # 9 x 64 = 576 unique tile origins, enough for the 512-environment
    # obstacle lane without stacking multiple robots on one tile.
    num_cols=64,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains=_SUB_TERRAINS,
)


# -----------------------------------------------------------------------------
# Scene
# -----------------------------------------------------------------------------


@configclass
class DropbearSceneCfg(InteractiveSceneCfg):
    """Scene: terrain + robot + contact sensors + height scanner + sky light."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=COBBLESTONE_ROAD_CFG,
        max_init_terrain_level=COBBLESTONE_ROAD_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = DROPBEAR_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # Height scanner on the torso — wired up for eventual rough-terrain obs.
    # Currently commented out of the observations (see ObservationsCfg below).
    height_scanner = RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{TORSO_BODY}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(
            resolution=0.2 if TERRAIN_HEIGHT_SCAN else 0.1,
            size=(2.4, 1.4) if TERRAIN_HEIGHT_SCAN else (1.6, 1.0),
        ),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    # Contact sensor on every link — air-time tracking is required by
    # `feet_gait` and `feet_slide`. `history_length=3` lets termination terms
    # inspect recent contact history.
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0),
    )


# -----------------------------------------------------------------------------
# Events (domain randomization)
# -----------------------------------------------------------------------------


@configclass
class EventCfg:
    """Startup + reset + interval events. Modest DR — matches Unitree's baseline.

    Not included here (on purpose, until we know the gait works): motor-strength
    randomization, joint-friction randomization, PD-gain randomization. Layer
    these in from GR00T-WholeBodyControl once the policy walks reliably.
    """

    # ---- startup ----
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    # ---- reset ----
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TORSO_BODY),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            # Position + velocity randomization restored 2026-04-24 d after the
            # smoke test got stuck at 100 % base_height termination / 18-step
            # episodes across 600+ iters. Diagnosis: with position_range=(1,1)
            # and velocity_range=(-0.1,0.1), every env reset to the same near-
            # deterministic pose and fell the same way, so action noise was the
            # only exploration source — insufficient to escape the "do nothing,
            # fall" local minimum. Restoring modest reset diversity so different
            # envs experience different fall modes, giving the policy a gradient
            # to learn against.
            "position_range": (0.5, 1.5),
            # Velocity range tightened 2026-04-24: Dropbear has 91 articulated
            # joints (63 of them parasitic-parallel-mechanism joints held by
            # stiff PD k=2000). Starting all of them with ±1 rad/s excited
            # high-frequency ringing through the coupled articulation and
            # produced occasional NaN observations that crashed PPO's first
            # learning update. The actual NaN root cause turned out to be the
            # k=2000 stiff PD on all 63 parasitics, not the reset velocity.
            # With the velocity caps (20 m/s, 50 rad/s) and obs clips now in
            # place, ±0.5 rad/s is safe and provides exploration diversity.
            "velocity_range": (-0.5, 0.5),
        },
    )

    # Enabled only by DROPBEAR_RESET_POLICY_JOINTS_ONLY.  Dropbear exposes 63
    # parasitic parallel-mechanism joints that the walking actor cannot command;
    # perturbing those joints preloads the linkage rather than testing a
    # mechanically reachable policy pose.  In the policy-only mode the main
    # reset term perturbs the 14 controlled joints and this term restores every
    # other articulation joint exactly to its default state.
    reset_non_policy_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=NON_WALK_JOINTS,
                preserve_order=True,
            ),
        },
    )

    # ---- interval ----
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(
            float(os.environ.get("DROPBEAR_PUSH_INTERVAL_S", "5.0")),
            float(os.environ.get("DROPBEAR_PUSH_INTERVAL_S", "5.0")),
        ),
        params={
            "velocity_range": {
                "x": (
                    -float(
                        os.environ.get(
                            "DROPBEAR_PUSH_FORWARD_VELOCITY", "0.5"
                        )
                    ),
                    float(
                        os.environ.get(
                            "DROPBEAR_PUSH_FORWARD_VELOCITY", "0.5"
                        )
                    ),
                ),
                "y": (
                    -float(
                        os.environ.get(
                            "DROPBEAR_PUSH_LATERAL_VELOCITY", "0.5"
                        )
                    ),
                    float(
                        os.environ.get(
                            "DROPBEAR_PUSH_LATERAL_VELOCITY", "0.5"
                        )
                    ),
                ),
            }
        },
    )


# -----------------------------------------------------------------------------
# Commands
# -----------------------------------------------------------------------------


@configclass
class CommandsCfg:
    """Velocity commands with level-based auto-widening range."""

    base_velocity = UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=False,
        # Keep command arrows off during both headless training and clean
        # policy capture. They add Fabric point-instancers to every run and
        # obscure the robot's legs in the live-view adapter.
        debug_vis=False,
        ranges=UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1),
            lin_vel_y=(-0.1, 0.1),
            ang_vel_z=(-0.1, 0.1),
        ),
        limit_ranges=UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 1.0),
            lin_vel_y=(-0.3, 0.3),
            ang_vel_z=(-0.5, 0.5),
        ),
    )


# -----------------------------------------------------------------------------
# Actions
# -----------------------------------------------------------------------------


@configclass
class ActionsCfg:
    """22-dim joint-position action. Head's 6 lead-screws are NOT in the policy
    output (they stay at default PD target via the implicit actuator).
    """

    joint_pos = (
        mdp.PoseResidualJointPositionActionCfg
        if os.environ.get("DROPBEAR_POSE_ACTION_RESIDUAL") == "1"
        else (
            mdp.GaitMirrorTransferJointPositionActionCfg
            if os.environ.get("DROPBEAR_GAIT_MIRROR_ACTION_ADAPTER") == "1"
            else (
                mdp.GaitKneeBlendJointPositionActionCfg
                if os.environ.get("DROPBEAR_GAIT_KNEE_ACTION_ADAPTER") == "1"
                else (
                    mdp.ReciprocalShoulderJointPositionActionCfg
                    if os.environ.get("DROPBEAR_RECIPROCAL_SHOULDER_ACTIONS") == "1"
                    else mdp.JointPositionActionCfg
                )
            )
        )
    )(
        asset_name="robot",
        # 14-joint walking policy: legs + pelvis + shoulder yaw.
        # Reduced from 22 (BODY_POLICY_JOINTS) — full arms add noise during
        # the balance-learning phase. Switch back to BODY_POLICY_JOINTS once
        # the policy walks stably.
        joint_names=WALK_POLICY_JOINTS,
        scale=0.5,  # raised from 0.25 — hips need ~30° (0.52 rad) ROM for walking
        use_default_offset=True,
        **(
            {
                "residual_scale": float(
                    os.environ.get("DROPBEAR_POSE_RESIDUAL_SCALE", "1.0")
                )
            }
            if os.environ.get("DROPBEAR_POSE_ACTION_RESIDUAL") == "1"
            else {}
        ),
    )


# -----------------------------------------------------------------------------
# Observations (asymmetric actor/critic)
# -----------------------------------------------------------------------------


@configclass
class ObservationsCfg:
    """Asymmetric obs: policy gets noisy low-level obs + history, critic gets
    privileged `base_lin_vel` + `joint_effort` (and no noise).
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Actor observation group.

        Clips added 2026-04-24 after iter-121 NaN crash: some rare physics
        edge case was producing a NaN in one env/step out of ~744k; the clip
        ensures finite numbers reach the network. Clip bounds are set
        generously (3–5× typical observed range) so they don't mask signal
        in healthy rollouts.
        """

        # Optional closed-loop velocity feedback. The original 53-D policy
        # observed its velocity command but not its measured planar speed, so
        # it could learn only an open-loop gait. The checkpoint adapter in
        # train_dropbear.py zero-initializes these three new input columns,
        # preserving an existing gait exactly while allowing later updates to
        # learn direct too-fast/too-slow correction.
        base_lin_vel = (
            ObsTerm(
                func=mdp.base_lin_vel,
                noise=Unoise(n_min=-0.1, n_max=0.1),
                clip=(-10.0, 10.0),
            )
            if os.environ.get("DROPBEAR_ACTOR_BASE_LIN_VEL") == "1"
            else None
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.2,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            clip=(-10.0, 10.0),  # pre-scale so effective policy clip is ±2
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-1.0, 1.0),  # it's a unit vector; anything outside is bad
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-10.0, 10.0),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
            scale=0.05,
            noise=Unoise(n_min=-1.5, n_max=1.5),
            clip=(-100.0, 100.0),
        )
        last_action = ObsTerm(func=mdp.last_action, clip=(-10.0, 10.0))
        gait_phase = ObsTerm(
            func=mdp.gait_phase,
            params={"period": GAIT_PERIOD},
        )
        pose_reference = (
            ObsTerm(
                func=mdp.com_reference_error_observation,
                params={
                    "stand_height": COM_STAND_HEIGHT,
                    "height_delta": COM_HEIGHT_DELTA,
                    "height_error_scale": COM_HEIGHT_ERROR_SCALE,
                    "vertical_velocity_error_scale": (
                        COM_VERTICAL_VELOCITY_ERROR_SCALE
                    ),
                    "pose_cycle_s": 16.0,
                },
            )
            if COM_CONTROL
            else (
                ObsTerm(
                    func=mdp.pose_reference_observation,
                    params={"pose_cycle_s": 16.0},
                )
                if os.environ.get("DROPBEAR_POSE_SEQUENCE") == "1"
                else None
            )
        )
        terrain_height_scan = (
            ObsTerm(
                func=mdp.height_scan,
                params={
                    "sensor_cfg": SceneEntityCfg("height_scanner"),
                    # Scanner is mounted 20 m above the articulation origin.
                    # Subtracting that offset yields root-relative terrain
                    # height: flat ground is near zero and raised boxes are
                    # negative, which is compact and easy to normalize.
                    "offset": 20.0,
                },
                noise=Unoise(n_min=-0.005, n_max=0.005),
                clip=(-0.5, 0.5),
            )
            if TERRAIN_HEIGHT_SCAN
            else None
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Critic observation group — includes privileged state."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
            scale=0.05,
        )
        joint_effort = ObsTerm(
            func=mdp.joint_effort,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
            scale=0.01,
        )
        last_action = ObsTerm(func=mdp.last_action)
        gait_phase = ObsTerm(
            func=mdp.gait_phase,
            params={"period": GAIT_PERIOD},
        )
        pose_reference = (
            ObsTerm(
                func=mdp.com_reference_error_observation,
                params={
                    "stand_height": COM_STAND_HEIGHT,
                    "height_delta": COM_HEIGHT_DELTA,
                    "height_error_scale": COM_HEIGHT_ERROR_SCALE,
                    "vertical_velocity_error_scale": (
                        COM_VERTICAL_VELOCITY_ERROR_SCALE
                    ),
                    "pose_cycle_s": 16.0,
                },
            )
            if COM_CONTROL
            else (
                ObsTerm(
                    func=mdp.pose_reference_observation,
                    params={"pose_cycle_s": 16.0},
                )
                if os.environ.get("DROPBEAR_POSE_SEQUENCE") == "1"
                else None
            )
        )
        terrain_height_scan = (
            ObsTerm(
                func=mdp.height_scan,
                params={
                    "sensor_cfg": SceneEntityCfg("height_scanner"),
                    "offset": 20.0,
                },
                clip=(-0.5, 0.5),
            )
            if TERRAIN_HEIGHT_SCAN
            else None
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


# -----------------------------------------------------------------------------
# Rewards
# -----------------------------------------------------------------------------


@configclass
class RewardsCfg:
    """Locomotion rewards with an explicit cost for falling early."""

    # -- task tracking (positive) --
    track_lin_vel_xy = RewTerm(
        # Gravity-aligned yaw tracking is the safe locomotion default: unlike
        # the full body frame, pitch/roll during a fall cannot rotate vertical
        # motion into apparent forward progress. The body-frame adapter stays
        # selectable for controlled A/B runs and USD-frame diagnostics.
        func=(
            mdp.track_lin_vel_xy_body_frame_exp
            if os.environ.get("DROPBEAR_TRACKING_FRAME", "yaw") == "body"
            else mdp.track_lin_vel_xy_yaw_frame_exp
        ),
        weight=1.0,
        # The Digit-derived 0.5 m/s tolerance is appropriate for broad
        # commands, but at a staged 0.3 m/s command it awards a stationary
        # robot exp(-0.3^2 / 0.5^2) ~= 0.70. Expose the tolerance so staged
        # runs can close that standing-still loophole without permanently
        # changing the broad-command baseline.
        params={
            "command_name": "base_velocity",
            "std": float(
                os.environ.get("DROPBEAR_TRACKING_STD", str(math.sqrt(0.25)))
            ),
        },
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=float(
            os.environ.get("DROPBEAR_YAW_TRACKING_WEIGHT", "0.5")
        ),
        params={
            "command_name": "base_velocity",
            "std": float(
                os.environ.get(
                    "DROPBEAR_YAW_TRACKING_STD",
                    str(math.sqrt(0.25)),
                )
            ),
        },
    )
    stable_forward_motion = RewTerm(
        func=mdp.stable_forward_motion_exp,
        weight=float(os.environ.get("DROPBEAR_STABLE_FORWARD_WEIGHT", "0.0")),
        params={
            "command_name": "base_velocity",
            "std": float(
                os.environ.get("DROPBEAR_STABLE_FORWARD_STD", "0.20")
            ),
            "lateral_scale": 2.0,
            "yaw_scale": 0.5,
            "vertical_scale": 1.0,
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=POSE_HEIGHT_BODIES,
                preserve_order=True,
            ),
        },
    )
    com_velocity_tracking = RewTerm(
        func=mdp.com_velocity_tracking_exp,
        weight=float(os.environ.get("DROPBEAR_COM_VELOCITY_WEIGHT", "0.0")),
        params={
            "xy_std": float(
                os.environ.get("DROPBEAR_COM_VELOCITY_XY_STD", "0.15")
            ),
            "z_std": float(
                os.environ.get("DROPBEAR_COM_VELOCITY_Z_STD", "0.05")
            ),
            "command_name": "base_velocity",
            "stand_height": COM_STAND_HEIGHT,
            "height_delta": COM_HEIGHT_DELTA,
            "pose_cycle_s": 16.0,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    com_planar_velocity_error = RewTerm(
        func=mdp.com_planar_velocity_error_l2,
        weight=float(
            os.environ.get("DROPBEAR_COM_PLANAR_VELOCITY_PENALTY_WEIGHT", "0.0")
        ),
        params={
            "command_name": "base_velocity",
            "forward_scale": float(
                os.environ.get(
                    "DROPBEAR_COM_PLANAR_VELOCITY_FORWARD_SCALE",
                    "1.0",
                )
            ),
            "lateral_scale": float(
                os.environ.get(
                    "DROPBEAR_COM_PLANAR_VELOCITY_LATERAL_SCALE",
                    "1.0",
                )
            ),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    com_height_tracking = RewTerm(
        func=mdp.com_height_tracking_exp,
        weight=float(os.environ.get("DROPBEAR_COM_HEIGHT_WEIGHT", "0.0")),
        params={
            "std": float(
                os.environ.get("DROPBEAR_COM_HEIGHT_STD", "0.02")
            ),
            "stand_height": COM_STAND_HEIGHT,
            "height_delta": COM_HEIGHT_DELTA,
            "pose_cycle_s": 16.0,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    com_planar_position_tracking = RewTerm(
        func=mdp.com_planar_position_tracking_exp,
        weight=float(os.environ.get("DROPBEAR_COM_POSITION_WEIGHT", "0.0")),
        params={
            "std": float(
                os.environ.get("DROPBEAR_COM_POSITION_STD", "0.20")
            ),
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # Increased from 0.15: with foot-level root (z≈0.02) all negative rewards
    # dominate. Policy needs a strong signal to prefer staying upright over
    # doing nothing and falling.
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    # Match Isaac Lab's Digit locomotion baseline. Without a terminal cost,
    # the policy can collect tracking/gait reward while pitching almost to the
    # floor and merely accept the reset. Reward weights are integrated by the
    # environment step time, so -200 corresponds to a -4 return at a fall.
    # The -100 full-speed branch preserved performance but plateaued near a
    # 0.4 fall fraction, motivating this stronger convergence fine-tune.
    termination_penalty = RewTerm(
        func=mdp.is_terminated,
        weight=float(os.environ.get("DROPBEAR_TERMINATION_PENALTY", "-200.0")),
    )

    # -- base regularization (negative) --
    # Reduced from -2.0: Dropbear's articulation root is at foot level, so
    # lin_vel_z_l2 penalises foot lift — directly fighting the gait reward.
    # Normal walking has 2-5 cm of vertical CoM oscillation; -0.5 still
    # discourages bouncing without suppressing the stepping motion.
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.5)
    # Relaxed for continuation from model_4725: the original -0.5 penalty
    # suppressed the roll/pitch motion needed to initiate a step.
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.25)
    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
    )
    energy = RewTerm(
        func=mdp.energy,
        weight=-2.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS)},
    )

    # -- posture deviation (keep chassis square, arms relaxed) --
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        # Shoulder yaw is part of the 14-action walking policy. Keeping this
        # penalty light allows counter-swing without changing action geometry.
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS)},
    )
    natural_arm_swing = RewTerm(
        func=mdp.shoulder_swing_tracking_exp,
        weight=float(os.environ.get("DROPBEAR_ARM_SWING_WEIGHT", "0.0")),
        params={
            "period": GAIT_PERIOD,
            "amplitude": float(
                os.environ.get("DROPBEAR_ARM_SWING_AMPLITUDE", "0.20")
            ),
            "std": float(os.environ.get("DROPBEAR_ARM_SWING_STD", "0.18")),
            "command_name": "base_velocity",
            "reference_speed": 0.20,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=SHOULDER_JOINTS,
                preserve_order=True,
            ),
        },
    )
    excessive_arm_extension = RewTerm(
        func=mdp.shoulder_extension_l2,
        weight=float(
            os.environ.get("DROPBEAR_ARM_EXTENSION_PENALTY_WEIGHT", "0.0")
        ),
        params={
            "soft_limit": float(
                os.environ.get("DROPBEAR_ARM_EXTENSION_SOFT_LIMIT", "0.35")
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=SHOULDER_JOINTS,
                preserve_order=True,
            ),
        },
    )
    arm_counterweight_mode = RewTerm(
        func=mdp.shoulder_counterweight_mode_l2,
        weight=float(
            os.environ.get("DROPBEAR_ARM_COUNTERWEIGHT_PENALTY_WEIGHT", "0.0")
        ),
        params={
            "soft_limit": float(
                os.environ.get("DROPBEAR_ARM_COUNTERWEIGHT_SOFT_LIMIT", "0.10")
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=SHOULDER_JOINTS,
                preserve_order=True,
            ),
        },
    )
    joint_deviation_pelvis = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=PG_JOINTS)},
    )
    joint_deviation_hips = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIP_JOINTS)},
    )

    # -- robot pose --
    # Dense fall prevention: terminal penalties are heavily discounted when a
    # failure occurs hundreds of policy steps later. Doubling this continuous
    # signal makes unsafe lean costly at every step while retaining the 0.9-rad
    # termination guard for genuinely unrecoverable poses.
    flat_orientation_l2 = RewTerm(
        func=mdp.flat_orientation_l2,
        weight=float(os.environ.get("DROPBEAR_FLAT_ORIENTATION_WEIGHT", "-2.0")),
    )
    torso_roll_pendulum = RewTerm(
        func=mdp.torso_roll_pendulum_l2,
        weight=float(
            os.environ.get("DROPBEAR_TORSO_PENDULUM_WEIGHT", "0.0")
        ),
        params={
            "period": GAIT_PERIOD,
            "target_amplitude": float(
                os.environ.get("DROPBEAR_TORSO_PENDULUM_AMPLITUDE", "0.035")
            ),
            "tracking_std": float(
                os.environ.get("DROPBEAR_TORSO_PENDULUM_STD", "0.08")
            ),
            "bias_horizon_s": float(
                os.environ.get("DROPBEAR_TORSO_ROLL_BIAS_HORIZON", "4.0")
            ),
            "bias_std": float(
                os.environ.get("DROPBEAR_TORSO_ROLL_BIAS_STD", "0.04")
            ),
            "warmup_s": float(
                os.environ.get("DROPBEAR_TORSO_PENDULUM_WARMUP", "1.2")
            ),
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # base_height_l2 disabled: Dropbear's articulation root "world" is at foot
    # level (z ≈ 0.02). With target_height=1.0 this term gives a constant
    # -9.6 penalty per step regardless of robot behaviour, burying the task
    # reward signal. flat_orientation_l2 already penalises tilting/falling.
    # base_height = RewTerm(
    #     func=mdp.base_height_l2,
    #     weight=-10.0,
    #     params={"target_height": 1.0},
    # )

    # -- feet / gait --
    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.5,
        params={
            "period": GAIT_PERIOD,
            "offset": [0.0, 0.5],  # left leg 0, right leg 0.5 — opposite phase
            "threshold": 0.55,
            # Exact standing-command environments should hold both feet
            # rather than being rewarded for marching to the gait clock.
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES_REGEX),
        },
    )
    bilateral_contact_timing = RewTerm(
        func=mdp.bilateral_contact_timing_l2,
        weight=float(
            os.environ.get(
                "DROPBEAR_CONTACT_TIMING_PENALTY_WEIGHT",
                "0.0",
            )
        ),
        params={
            "horizon_s": float(
                os.environ.get("DROPBEAR_CONTACT_TIMING_HORIZON", "4.0")
            ),
            "warmup_s": float(
                os.environ.get("DROPBEAR_CONTACT_TIMING_WARMUP", "1.2")
            ),
            "minimum_air_time_s": float(
                os.environ.get("DROPBEAR_CONTACT_MIN_AIR_TIME", "0.06")
            ),
            "duty_std": float(
                os.environ.get("DROPBEAR_CONTACT_DUTY_STD", "0.12")
            ),
            "touchdown_rate_std_hz": float(
                os.environ.get("DROPBEAR_CONTACT_RATE_STD", "0.45")
            ),
            "stride_interval_std_s": float(
                os.environ.get("DROPBEAR_CONTACT_INTERVAL_STD", "0.08")
            ),
            "flight_time_std_s": float(
                os.environ.get("DROPBEAR_CONTACT_FLIGHT_TIME_STD", "0.06")
            ),
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=FOOT_BODIES_REGEX,
            ),
        },
    )
    foot_phase_velocity = RewTerm(
        func=mdp.foot_phase_velocity_tracking_exp,
        weight=float(
            os.environ.get("DROPBEAR_FOOT_PHASE_VELOCITY_WEIGHT", "0.0")
        ),
        params={
            "period": GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "leg_name_prefixes": ["LL_", "RL_"],
            "stance_threshold": 0.55,
            "swing_speed_factor": float(
                os.environ.get("DROPBEAR_SWING_FOOT_SPEED_FACTOR", "2.0")
            ),
            "forward_std": float(
                os.environ.get("DROPBEAR_SWING_FOOT_FORWARD_STD", "0.25")
            ),
            "lateral_std": float(
                os.environ.get("DROPBEAR_SWING_FOOT_LATERAL_STD", "0.20")
            ),
            "balance_mix": float(
                os.environ.get(
                    "DROPBEAR_FOOT_PHASE_VELOCITY_BALANCE_MIX",
                    "0.0",
                )
            ),
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=FOOT_BODIES_REGEX,
                preserve_order=True,
            ),
        },
    )
    alternating_knees = RewTerm(
        func=mdp.alternating_knee_tracking_exp,
        weight=float(
            os.environ.get("DROPBEAR_ALTERNATING_KNEE_WEIGHT", "0.0")
        ),
        params={
            "period": GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "stance_threshold": 0.55,
            "reference_speed": float(
                os.environ.get(
                    "DROPBEAR_KNEE_REFERENCE_SPEED",
                    "0.50",
                )
            ),
            "stance_offset": float(
                os.environ.get("DROPBEAR_KNEE_STANCE_OFFSET", "-0.25")
            ),
            "swing_bend_offset_at_reference": float(
                os.environ.get(
                    "DROPBEAR_KNEE_SWING_BEND_OFFSET",
                    "0.35",
                )
            ),
            "stance_std": float(
                os.environ.get("DROPBEAR_KNEE_STANCE_STD", "0.12")
            ),
            "swing_std": float(
                os.environ.get("DROPBEAR_KNEE_SWING_STD", "0.14")
            ),
            "balance_mix": float(
                os.environ.get("DROPBEAR_KNEE_BALANCE_MIX", "0.75")
            ),
            "swing_focus_mix": float(
                os.environ.get("DROPBEAR_KNEE_SWING_FOCUS_MIX", "0.0")
            ),
            "leg_weights": [
                float(os.environ.get("DROPBEAR_KNEE_LEFT_WEIGHT", "1.0")),
                float(os.environ.get("DROPBEAR_KNEE_RIGHT_WEIGHT", "1.0")),
            ],
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "LL_knee_actuator_joint",
                    "RL_knee_actuator_joint",
                ],
                preserve_order=True,
            ),
        },
    )
    alternating_step_through = RewTerm(
        func=mdp.alternating_step_through_exp,
        weight=float(
            os.environ.get("DROPBEAR_ALTERNATING_STEP_THROUGH_WEIGHT", "0.0")
        ),
        params={
            "period": GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "stance_threshold": 0.55,
            "reference_speed": float(
                os.environ.get("DROPBEAR_STEP_REFERENCE_SPEED", "0.50")
            ),
            "step_length_at_reference": float(
                os.environ.get(
                    "DROPBEAR_STEP_LENGTH_AT_REFERENCE",
                    "0.25",
                )
            ),
            "step_length_std": float(
                os.environ.get("DROPBEAR_STEP_LENGTH_STD", "0.08")
            ),
            "leg_weights": [
                float(os.environ.get("DROPBEAR_STEP_LEFT_WEIGHT", "1.0")),
                float(os.environ.get("DROPBEAR_STEP_RIGHT_WEIGHT", "1.0")),
            ],
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=DISTAL_FOOT_BODIES,
                preserve_order=True,
            ),
        },
    )
    bilateral_step_progress = RewTerm(
        func=mdp.bilateral_step_progress_exp,
        weight=float(
            os.environ.get("DROPBEAR_BILATERAL_STEP_PROGRESS_WEIGHT", "0.0")
        ),
        params={
            "period": GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "stance_threshold": 0.55,
            "late_swing_phase_start": float(
                os.environ.get(
                    "DROPBEAR_BILATERAL_LATE_SWING_PHASE_START",
                    "0.72",
                )
            ),
            "minimum_pass_distance": float(
                os.environ.get(
                    "DROPBEAR_BILATERAL_MIN_PASS_DISTANCE",
                    "0.04",
                )
            ),
            "pass_distance_std": float(
                os.environ.get(
                    "DROPBEAR_BILATERAL_PASS_DISTANCE_STD",
                    "0.02",
                )
            ),
            "knee_stance_offset": float(
                os.environ.get("DROPBEAR_KNEE_STANCE_OFFSET", "-0.25")
            ),
            "minimum_swing_bend": float(
                os.environ.get(
                    "DROPBEAR_BILATERAL_MIN_SWING_BEND",
                    "0.08",
                )
            ),
            "knee_bend_std": float(
                os.environ.get(
                    "DROPBEAR_BILATERAL_KNEE_BEND_STD",
                    "0.025",
                )
            ),
            "velocity_std": float(
                os.environ.get(
                    "DROPBEAR_BILATERAL_VELOCITY_STD",
                    "0.12",
                )
            ),
            "bilateral_mix": float(
                os.environ.get(
                    "DROPBEAR_BILATERAL_QUALITY_MIX",
                    "0.85",
                )
            ),
            "command_name": "base_velocity",
            "foot_asset_cfg": SceneEntityCfg(
                "robot",
                body_names=DISTAL_FOOT_BODIES,
                preserve_order=True,
            ),
            "knee_asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "LL_knee_actuator_joint",
                    "RL_knee_actuator_joint",
                ],
                preserve_order=True,
            ),
        },
    )
    anticipatory_foot_placement = RewTerm(
        func=mdp.anticipatory_foot_placement_exp,
        weight=float(
            os.environ.get(
                "DROPBEAR_ANTICIPATORY_FOOT_PLACEMENT_WEIGHT",
                "0.0",
            )
        ),
        params={
            "period": GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "stance_threshold": 0.55,
            "nominal_forward_center": float(
                os.environ.get(
                    "DROPBEAR_FOOT_NOMINAL_FORWARD_CENTER",
                    "0.087",
                )
            ),
            "nominal_lateral_center": float(
                os.environ.get(
                    "DROPBEAR_FOOT_NOMINAL_LATERAL_CENTER",
                    "-0.196",
                )
            ),
            "nominal_half_width": float(
                os.environ.get("DROPBEAR_FOOT_NOMINAL_HALF_WIDTH", "0.086")
            ),
            "command_lead_time": float(
                os.environ.get("DROPBEAR_FOOT_COMMAND_LEAD_TIME", "0.25")
            ),
            "forward_std": float(
                os.environ.get("DROPBEAR_FOOT_PLACEMENT_FORWARD_STD", "0.12")
            ),
            "lateral_std": float(
                os.environ.get("DROPBEAR_FOOT_PLACEMENT_LATERAL_STD", "0.08")
            ),
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=DISTAL_FOOT_BODIES,
                preserve_order=True,
            ),
        },
    )
    feet_self_interaction = RewTerm(
        func=mdp.feet_self_interaction_l2,
        weight=float(
            os.environ.get(
                "DROPBEAR_FEET_SELF_INTERACTION_PENALTY_WEIGHT",
                "0.0",
            )
        ),
        params={
            "min_distance": float(
                os.environ.get("DROPBEAR_FEET_MIN_DISTANCE", "0.14")
            ),
            "min_lateral_separation": float(
                os.environ.get(
                    "DROPBEAR_FEET_MIN_LATERAL_SEPARATION",
                    "0.08",
                )
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=DISTAL_FOOT_BODIES,
                preserve_order=True,
            ),
        },
    )
    feet_self_interaction_approach = RewTerm(
        func=mdp.feet_self_interaction_approach_l2,
        weight=float(
            os.environ.get(
                "DROPBEAR_FEET_APPROACH_PENALTY_WEIGHT",
                "0.0",
            )
        ),
        params={
            "approach_distance": float(
                os.environ.get("DROPBEAR_FEET_APPROACH_DISTANCE", "0.20")
            ),
            "approach_lateral_separation": float(
                os.environ.get(
                    "DROPBEAR_FEET_APPROACH_LATERAL_SEPARATION",
                    "0.14",
                )
            ),
            "closing_speed_scale": float(
                os.environ.get("DROPBEAR_FEET_CLOSING_SPEED_SCALE", "0.20")
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=DISTAL_FOOT_BODIES,
                preserve_order=True,
            ),
        },
    )
    feet_late_swing_clearance = RewTerm(
        func=mdp.feet_late_swing_clearance_exp,
        weight=float(
            os.environ.get(
                "DROPBEAR_FEET_TOUCHDOWN_CLEARANCE_WEIGHT",
                "0.0",
            )
        ),
        params={
            "period": GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "stance_threshold": 0.55,
            "late_swing_start": float(
                os.environ.get(
                    "DROPBEAR_FEET_LATE_SWING_PHASE_START",
                    "0.80",
                )
            ),
            "target_distance": float(
                os.environ.get(
                    "DROPBEAR_FEET_TOUCHDOWN_DISTANCE",
                    "0.16",
                )
            ),
            "target_lateral_separation": float(
                os.environ.get(
                    "DROPBEAR_FEET_TOUCHDOWN_LATERAL_SEPARATION",
                    "0.10",
                )
            ),
            "distance_std": float(
                os.environ.get(
                    "DROPBEAR_FEET_TOUCHDOWN_DISTANCE_STD",
                    "0.05",
                )
            ),
            "lateral_std": float(
                os.environ.get(
                    "DROPBEAR_FEET_TOUCHDOWN_LATERAL_STD",
                    "0.04",
                )
            ),
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=DISTAL_FOOT_BODIES,
                preserve_order=True,
            ),
        },
    )
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=float(os.environ.get("DROPBEAR_STAND_STILL_WEIGHT", "0.0")),
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=WALK_POLICY_JOINTS),
        },
    )
    stand_velocity = RewTerm(
        func=mdp.stand_velocity_l2,
        weight=float(os.environ.get("DROPBEAR_STAND_VELOCITY_WEIGHT", "0.0")),
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    pose_tracking = RewTerm(
        func=mdp.crouch_pose_tracking_l2,
        weight=float(os.environ.get("DROPBEAR_POSE_TRACKING_WEIGHT", "0.0")),
        params={
            "command_name": "base_velocity",
            "pose_cycle_s": 16.0,
            "baseline_depth": float(
                os.environ.get("DROPBEAR_POSE_BASELINE_DEPTH", "-0.33")
            ),
            "depth_amplitude": float(
                os.environ.get("DROPBEAR_POSE_DEPTH_AMPLITUDE", "1.0")
            ),
            "target_offsets": [
                float(os.environ.get("DROPBEAR_POSE_PG_PITCH_OFFSET", "-0.10")),
                float(os.environ.get("DROPBEAR_POSE_PG_PITCH_OFFSET", "-0.10")),
                float(os.environ.get("DROPBEAR_POSE_KNEE_OFFSET", "0.25")),
                float(os.environ.get("DROPBEAR_POSE_KNEE_OFFSET", "0.25")),
                float(os.environ.get("DROPBEAR_POSE_ANKLE67_OFFSET", "-0.15")),
                float(os.environ.get("DROPBEAR_POSE_ANKLE67_OFFSET", "-0.15")),
            ],
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "PG_left_leg_pitch",
                    "PG_right_leg_pitch",
                    "LL_knee_actuator_joint",
                    "RL_knee_actuator_joint",
                    "LL_Revolute67",
                    "RL_Revolute67",
                ],
                preserve_order=True,
            ),
        },
    )
    pose_height_tracking = RewTerm(
        func=mdp.crouch_height_tracking_l2,
        weight=float(
            os.environ.get("DROPBEAR_POSE_HEIGHT_TRACKING_WEIGHT", "0.0")
        ),
        params={
            "command_name": "base_velocity",
            "pose_cycle_s": 16.0,
            "stand_height": float(
                os.environ.get("DROPBEAR_POSE_STAND_HEIGHT", "1.62")
            ),
            "crouch_height_delta": float(
                os.environ.get("DROPBEAR_POSE_CROUCH_HEIGHT_DELTA", "0.18")
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=POSE_HEIGHT_BODIES,
                preserve_order=True,
            ),
        },
    )
    pose_height_trajectory = RewTerm(
        func=mdp.crouch_height_trajectory_l2,
        weight=float(
            os.environ.get("DROPBEAR_POSE_TRAJECTORY_WEIGHT", "0.0")
        ),
        params={
            "command_name": "base_velocity",
            "pose_cycle_s": 16.0,
            "stand_height": float(
                os.environ.get("DROPBEAR_POSE_STAND_HEIGHT", "1.62")
            ),
            "crouch_height_delta": float(
                os.environ.get("DROPBEAR_POSE_CROUCH_HEIGHT_DELTA", "0.18")
            ),
            "velocity_weight": float(
                os.environ.get("DROPBEAR_POSE_TRAJECTORY_VELOCITY_WEIGHT", "2.0")
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=POSE_HEIGHT_BODIES,
                preserve_order=True,
            ),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES_REGEX),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES_REGEX),
        },
    )
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=2.0,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.15,
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES_REGEX),
        },
    )
    feet_contact_forces = RewTerm(
        func=mdp.contact_forces,
        weight=-0.0002,
        params={
            "threshold": 500.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES_REGEX),
        },
    )

    # -- undesired contacts anywhere that isn't a foot --
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                # Negative lookahead: anything that is NOT a skateboard bearing.
                body_names=["(?!.*skateboard.*).*"],
            ),
        },
    )


# -----------------------------------------------------------------------------
# Terminations
# -----------------------------------------------------------------------------


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # bad_orientation replaces the old root_height_below_minimum termination.
    # root_height_below_minimum was checking root_pos_w[:, 2] < 0.4, but
    # Dropbear's articulation root "world" is at foot level (z ≈ 0.02 at
    # spawn) — not pelvis level. Every episode terminated on step 1 because
    # 0.02 < 0.4. bad_orientation detects actual falls regardless of which
    # body is the articulation root. Dropbear's strict 0.7-rad ablation
    # stalled at 0.4 m/s, so use 0.9 rad for the high-speed safety fine-tune:
    # still far below the old 70° bound while allowing dynamic walking lean.
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.9},
    )
    feet_overlap = DoneTerm(
        func=mdp.feet_overlap,
        params={
            "min_distance": float(
                os.environ.get(
                    "DROPBEAR_FEET_OVERLAP_TERMINATION_DISTANCE",
                    "0.0",
                )
            ),
            "min_lateral_separation": float(
                os.environ.get(
                    "DROPBEAR_FEET_OVERLAP_TERMINATION_LATERAL_SEPARATION",
                    "0.0",
                )
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=DISTAL_FOOT_BODIES,
                preserve_order=True,
            ),
        },
    )
    # base_contact = DoneTerm(
    #     func=mdp.illegal_contact,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[TORSO_BODY]),
    #         "threshold": 1.0,
    #     },
    # )


# -----------------------------------------------------------------------------
# Curriculum
# -----------------------------------------------------------------------------


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)


# -----------------------------------------------------------------------------
# Env (training)
# -----------------------------------------------------------------------------


@configclass
class DropbearVelocityEnvCfg(ManagerBasedRLEnvCfg):
    """Full training config. 4096 envs, cobblestone terrain, 20s episodes.

    Used for the `Dropbear-Velocity-v0` task. For local smoke tests use
    `DropbearVelocityLocalEnvCfg` (256 envs, flat terrain).
    """

    scene: DropbearSceneCfg = DropbearSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        # dt=0.005 → 200 Hz physics; decimation=4 → 50 Hz policy.
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material

        if os.environ.get("DROPBEAR_RESET_POLICY_JOINTS_ONLY") == "1":
            self.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg(
                "robot",
                joint_names=WALK_POLICY_JOINTS,
                preserve_order=True,
            )
        else:
            self.events.reset_non_policy_joints = None

        # Fine-tuning can stage reset difficulty independently of the command
        # curriculum.  The broad default (50--150 % of the nominal joint pose
        # and +/-0.5 rad/s) is useful for early exploration, but it also mixes
        # recovery from a severely perturbed spawn into nominal walking
        # measurements.  Explicit overrides let us first converge locomotion
        # from a controlled pose, then widen the reset envelope.
        reset_position_min = os.environ.get("DROPBEAR_RESET_JOINT_POSITION_MIN")
        reset_position_max = os.environ.get("DROPBEAR_RESET_JOINT_POSITION_MAX")
        if reset_position_min is not None or reset_position_max is not None:
            if reset_position_min is None or reset_position_max is None:
                raise ValueError(
                    "DROPBEAR_RESET_JOINT_POSITION_MIN and "
                    "DROPBEAR_RESET_JOINT_POSITION_MAX must be set together"
                )
            low, high = float(reset_position_min), float(reset_position_max)
            if not 0.1 <= low <= high <= 2.0:
                raise ValueError(
                    "Dropbear reset joint position range must satisfy "
                    "0.1 <= minimum <= maximum <= 2.0"
                )
            self.events.reset_robot_joints.params["position_range"] = (low, high)

        reset_velocity_min = os.environ.get("DROPBEAR_RESET_JOINT_VELOCITY_MIN")
        reset_velocity_max = os.environ.get("DROPBEAR_RESET_JOINT_VELOCITY_MAX")
        if reset_velocity_min is not None or reset_velocity_max is not None:
            if reset_velocity_min is None or reset_velocity_max is None:
                raise ValueError(
                    "DROPBEAR_RESET_JOINT_VELOCITY_MIN and "
                    "DROPBEAR_RESET_JOINT_VELOCITY_MAX must be set together"
                )
            low, high = float(reset_velocity_min), float(reset_velocity_max)
            if not -5.0 <= low <= high <= 5.0:
                raise ValueError(
                    "Dropbear reset joint velocity range must satisfy "
                    "-5.0 <= minimum <= maximum <= 5.0"
                )
            self.events.reset_robot_joints.params["velocity_range"] = (low, high)

        # Checkpoints contain policy/optimizer state but not command-manager
        # curriculum ranges. Continuation experiments can explicitly restore
        # the learned command band through train_dropbear.py instead of
        # silently dropping back to +/-0.1 m/s.
        initial_command_level = os.environ.get("DROPBEAR_INITIAL_COMMAND_LEVEL")
        cardinal_velocity_curriculum = (
            initial_command_level is not None
            and os.environ.get("DROPBEAR_PLANAR_CARDINAL_COMMANDS") == "1"
        )
        level = None
        if initial_command_level is not None:
            level = float(initial_command_level)
            limit_ranges = self.commands.base_velocity.limit_ranges
            if not 0.1 <= level <= limit_ranges.lin_vel_x[1]:
                raise ValueError(
                    "DROPBEAR_INITIAL_COMMAND_LEVEL must be within "
                    f"[0.1, {limit_ranges.lin_vel_x[1]}]"
                )
            ranges = self.commands.base_velocity.ranges
            ranges.lin_vel_x = (max(limit_ranges.lin_vel_x[0], -level), level)
            ranges.lin_vel_y = (
                max(limit_ranges.lin_vel_y[0], -level),
                min(limit_ranges.lin_vel_y[1], level),
            )

        fixed_forward_speed = os.environ.get("DROPBEAR_FIXED_FORWARD_SPEED")
        if fixed_forward_speed is not None:
            speed = float(fixed_forward_speed)
            fixed_ranges = self.commands.base_velocity.ranges
            fixed_ranges.lin_vel_x = (speed, speed)
            fixed_ranges.lin_vel_y = (0.0, 0.0)
            fixed_ranges.ang_vel_z = (0.0, 0.0)
            self.commands.base_velocity.limit_ranges = fixed_ranges
            self.commands.base_velocity.rel_standing_envs = 0.0
            self.curriculum.lin_vel_cmd_levels = None

        speed_min = os.environ.get("DROPBEAR_FORWARD_SPEED_MIN")
        speed_max = os.environ.get("DROPBEAR_FORWARD_SPEED_MAX")
        if speed_min is not None or speed_max is not None:
            if speed_min is None or speed_max is None:
                raise ValueError(
                    "DROPBEAR_FORWARD_SPEED_MIN and DROPBEAR_FORWARD_SPEED_MAX "
                    "must be set together"
                )
            low, high = float(speed_min), float(speed_max)
            if not -2.0 <= low <= high <= 2.0:
                raise ValueError(
                    "Dropbear forward speed range must satisfy "
                    "-2 <= minimum <= maximum <= 2"
                )
            band_ranges = self.commands.base_velocity.ranges
            if cardinal_velocity_curriculum:
                band_ranges.lin_vel_x = (
                    max(low, -level),
                    min(high, level),
                )
            else:
                band_ranges.lin_vel_x = (low, high)
            band_ranges.lin_vel_y = (0.0, 0.0)
            band_ranges.ang_vel_z = (0.0, 0.0)
            if cardinal_velocity_curriculum:
                limit_ranges = self.commands.base_velocity.limit_ranges
                limit_ranges.lin_vel_x = (low, high)
                limit_ranges.ang_vel_z = (0.0, 0.0)
            else:
                self.commands.base_velocity.limit_ranges = band_ranges
            self.commands.base_velocity.rel_standing_envs = 0.0
            if not cardinal_velocity_curriculum:
                self.curriculum.lin_vel_cmd_levels = None

        fixed_lateral_speed = os.environ.get(
            "DROPBEAR_FIXED_LATERAL_SPEED"
        )
        lateral_speed_min = os.environ.get("DROPBEAR_LATERAL_SPEED_MIN")
        lateral_speed_max = os.environ.get("DROPBEAR_LATERAL_SPEED_MAX")
        if fixed_lateral_speed is not None and (
            lateral_speed_min is not None or lateral_speed_max is not None
        ):
            raise ValueError(
                "DROPBEAR_FIXED_LATERAL_SPEED conflicts with the "
                "lateral-speed range"
            )
        if fixed_lateral_speed is not None:
            lateral_speed = float(fixed_lateral_speed)
            if not -2.0 <= lateral_speed <= 2.0:
                raise ValueError(
                    "Dropbear fixed lateral speed must be within +/-2 m/s"
                )
            ranges = self.commands.base_velocity.ranges
            ranges.lin_vel_y = (lateral_speed, lateral_speed)
            self.commands.base_velocity.limit_ranges = ranges
            self.commands.base_velocity.rel_standing_envs = 0.0
            self.curriculum.lin_vel_cmd_levels = None
        if lateral_speed_min is not None or lateral_speed_max is not None:
            if lateral_speed_min is None or lateral_speed_max is None:
                raise ValueError(
                    "DROPBEAR_LATERAL_SPEED_MIN and "
                    "DROPBEAR_LATERAL_SPEED_MAX must be set together"
                )
            low, high = float(lateral_speed_min), float(lateral_speed_max)
            if not -2.0 <= low <= high <= 2.0:
                raise ValueError(
                    "Dropbear lateral speed range must satisfy "
                    "-2 <= minimum <= maximum <= 2"
                )
            ranges = self.commands.base_velocity.ranges
            if cardinal_velocity_curriculum:
                ranges.lin_vel_y = (
                    max(low, -level),
                    min(high, level),
                )
                self.commands.base_velocity.limit_ranges.lin_vel_y = (
                    low,
                    high,
                )
            else:
                ranges.lin_vel_y = (low, high)
                self.commands.base_velocity.limit_ranges = ranges
            self.commands.base_velocity.rel_standing_envs = 0.0
            if not cardinal_velocity_curriculum:
                self.curriculum.lin_vel_cmd_levels = None

        if os.environ.get("DROPBEAR_PLANAR_CARDINAL_COMMANDS") == "1":
            ranges = self.commands.base_velocity.ranges
            if not ranges.lin_vel_x[0] < 0.0 < ranges.lin_vel_x[1]:
                raise ValueError(
                    "Cardinal commands require lin_vel_x to span zero"
                )
            if not ranges.lin_vel_y[0] < 0.0 < ranges.lin_vel_y[1]:
                raise ValueError(
                    "Cardinal commands require lin_vel_y to span zero"
                )
            self.commands.base_velocity.cardinal_commands = True
            cardinal_probabilities = tuple(
                float(
                    os.environ.get(
                        environment_name,
                        "1.0",
                    )
                )
                for environment_name in (
                    "DROPBEAR_CARDINAL_FORWARD_WEIGHT",
                    "DROPBEAR_CARDINAL_BACKWARD_WEIGHT",
                    "DROPBEAR_CARDINAL_LEFT_WEIGHT",
                    "DROPBEAR_CARDINAL_RIGHT_WEIGHT",
                )
            )
            if (
                any(weight < 0.0 for weight in cardinal_probabilities)
                or sum(cardinal_probabilities) <= 0.0
            ):
                raise ValueError(
                    "Cardinal direction weights must be non-negative and "
                    "have a positive sum"
                )
            self.commands.base_velocity.cardinal_probabilities = (
                cardinal_probabilities
            )
            self.commands.base_velocity.rel_standing_envs = 0.0
            if not cardinal_velocity_curriculum:
                self.curriculum.lin_vel_cmd_levels = None

        fixed_yaw_rate = os.environ.get("DROPBEAR_FIXED_YAW_RATE")
        yaw_rate_min = os.environ.get("DROPBEAR_YAW_RATE_MIN")
        yaw_rate_max = os.environ.get("DROPBEAR_YAW_RATE_MAX")
        if fixed_yaw_rate is not None and (
            yaw_rate_min is not None or yaw_rate_max is not None
        ):
            raise ValueError(
                "DROPBEAR_FIXED_YAW_RATE conflicts with the yaw-rate range"
            )
        if fixed_yaw_rate is not None:
            yaw_rate = float(fixed_yaw_rate)
            if not -3.0 <= yaw_rate <= 3.0:
                raise ValueError("Dropbear fixed yaw rate must be within +/-3 rad/s")
            ranges = self.commands.base_velocity.ranges
            ranges.ang_vel_z = (yaw_rate, yaw_rate)
            self.commands.base_velocity.limit_ranges = ranges
            self.commands.base_velocity.rel_heading_envs = 0.0
        if yaw_rate_min is not None or yaw_rate_max is not None:
            if yaw_rate_min is None or yaw_rate_max is None:
                raise ValueError(
                    "DROPBEAR_YAW_RATE_MIN and DROPBEAR_YAW_RATE_MAX "
                    "must be set together"
                )
            low, high = float(yaw_rate_min), float(yaw_rate_max)
            if not -3.0 <= low <= high <= 3.0:
                raise ValueError(
                    "Dropbear yaw-rate range must satisfy "
                    "-3 <= minimum <= maximum <= 3"
                )
            ranges = self.commands.base_velocity.ranges
            ranges.ang_vel_z = (low, high)
            self.commands.base_velocity.limit_ranges = ranges
            self.commands.base_velocity.rel_heading_envs = 0.0

        if (
            os.environ.get("DROPBEAR_DIRECTIONAL_OBSTACLE_COMMANDS")
            == "1"
        ):
            if not DIRECTIONAL_OBSTACLE_TERRAIN:
                raise ValueError(
                    "Directional obstacle commands require directional "
                    "obstacle terrain"
                )
            speed = float(
                os.environ.get(
                    "DROPBEAR_DIRECTIONAL_OBSTACLE_SPEED",
                    "0.20",
                )
            )
            turn_rate = float(
                os.environ.get(
                    "DROPBEAR_DIRECTIONAL_TURN_YAW_RATE",
                    "0.20",
                )
            )
            if not 0.05 <= speed <= 1.0:
                raise ValueError(
                    "Directional obstacle speed must be within [0.05, 1.0]"
                )
            if not 0.05 <= turn_rate <= 1.5:
                raise ValueError(
                    "Directional turn yaw rate must be within [0.05, 1.5]"
                )
            command_cfg = self.commands.base_velocity
            command_cfg.directional_obstacle_commands = True
            command_cfg.directional_obstacle_speed = speed
            command_cfg.directional_turn_yaw_rate = turn_rate
            command_cfg.ranges.lin_vel_x = (-speed, speed)
            command_cfg.ranges.lin_vel_y = (-speed, speed)
            command_cfg.ranges.ang_vel_z = (-turn_rate, turn_rate)
            command_cfg.limit_ranges = command_cfg.ranges
            command_cfg.rel_standing_envs = 0.0
            command_cfg.rel_heading_envs = 0.0
            command_cfg.heading_command = False
            self.curriculum.lin_vel_cmd_levels = None

        standing_env_fraction = os.environ.get(
            "DROPBEAR_STANDING_ENV_FRACTION"
        )
        if standing_env_fraction is not None:
            fraction = float(standing_env_fraction)
            if not 0.0 <= fraction <= 1.0:
                raise ValueError(
                    "DROPBEAR_STANDING_ENV_FRACTION must be within [0, 1]"
                )
            self.commands.base_velocity.rel_standing_envs = fraction

        if OBSTACLE_TERRAIN:
            # The task-specific box is placed in +X from the tile origin.
            # Keep starts aligned so a forward command actually approaches
            # the obstacle; small gait-state diversity still comes from joint
            # resets and exploration noise.
            self.events.reset_base.params["pose_range"] = {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            }
            # Begin on the first two 3--14 cm difficulty rows and let the
            # existing terrain curriculum promote successful environments.
            self.scene.terrain.max_init_terrain_level = 1

        if os.environ.get("DROPBEAR_PLANE_ONLY") == "1":
            if OBSTACLE_TERRAIN:
                raise ValueError(
                    "Obstacle terrain cannot be combined with plane-only mode"
                )
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
            self.scene.terrain.max_init_terrain_level = 0
            self.curriculum.terrain_levels = None

        if os.environ.get("DROPBEAR_DISABLE_PUSHES") == "1":
            self.events.push_robot = None

        # Contact sensor at physics rate; height scanner at policy rate.
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # Terrain curriculum on if we have one.
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


# -----------------------------------------------------------------------------
# Env (play / evaluation)
# -----------------------------------------------------------------------------


@configclass
class DropbearVelocityPlayEnvCfg(DropbearVelocityEnvCfg):
    """For interactive play/eval: 32 envs, small terrain, command range pinned
    to `limit_ranges` so the policy is challenged at max commanded velocity.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 2
            self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


# -----------------------------------------------------------------------------
# Env (local smoke test on workstation GPU)
# -----------------------------------------------------------------------------


@configclass
class DropbearVelocityLocalEnvCfg(DropbearVelocityEnvCfg):
    """Small-scale variant for fast local iteration on a single workstation GPU.

    256 envs on flat terrain only. A few-hundred-iter smoke test should show
    `track_lin_vel_xy` reward moving off the noise floor within 10 min of wall
    time on an RTX 40-series. Once that's confirmed, switch to `v0` for the
    Brev/cloud run.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 256
        # Switch to an infinite flat plane.
        #
        # "generator" terrain derives env-origins from tile centres — with only
        # N_tiles terrain tiles and num_envs > N_tiles, multiple environments
        # share the same origin and stack on top of each other visually.
        # terrain_type="plane" places envs purely on the env_spacing grid so
        # all 256 robots are spread correctly without any tile-count constraint.
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = 0
        # Humanoid needs more clearance than 2.5 m (its own width + neighbour).
        # 4 m gives ~2 m clearance each side which is enough to not visually
        # collide with neighbours and avoids edge-case physics interactions.
        self.scene.env_spacing = 4.0
        # Turn off terrain_levels curriculum (flat plane, no difficulty levels).
        self.curriculum.terrain_levels = None
