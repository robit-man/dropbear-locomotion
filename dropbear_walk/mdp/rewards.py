# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Custom reward terms for Dropbear walking, ported from `unitree_rl_lab`.

These layer on top of Isaac Lab's stock velocity-env rewards. In particular:
  - `track_lin_vel_xy_body_frame_exp` — command/velocity tracking in the same
    body frame used by the command manager, observations, and diagnostics.
  - `feet_gait` — phase contract: rewards matching a commanded gait clock.
  - `foot_clearance_reward` — rewards swinging feet for lifting off the ground,
    gated by tanh(foot_xy_velocity) so standing feet don't get penalized.
  - `energy` — dimensionally meaningful Σ|τ|·|q̇| in lieu of separate torque +
    velocity penalties.
  - `joint_mirror` — bilateral-symmetry shaping for humanoid gaits.
  - `stand_still` — default-pose penalty when commanded velocity ≈ 0.
  - `feet_self_interaction_l2` — prevent inter-foot overlap and leg crossing
    while global CAD self-collision is disabled.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat


def _t(x: torch.Tensor) -> torch.Tensor:
    """Return x as a torch tensor — converts Warp GPU arrays (zero-copy) if needed."""
    if isinstance(x, torch.Tensor):
        return x
    import warp as wp
    return wp.to_torch(x)


if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


# -----------------------------------------------------------------------------
# Command tracking
# -----------------------------------------------------------------------------


def track_lin_vel_xy_body_frame_exp(
    env: "ManagerBasedRLEnv",
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward planar velocity tracking in the robot root/body frame.

    Dropbear's velocity command, policy observation, and command-manager
    diagnostics all use ``root_lin_vel_b``. The generic locomotion reward's
    yaw-only world frame disagrees with those signals because Dropbear's USD
    root frame is not aligned like Digit's. One frame gives PPO a coherent
    objective.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command_xy = env.command_manager.get_command(command_name)[:, :2]
    velocity_xy = _t(asset.data.root_lin_vel_b)[:, :2]
    squared_error = torch.sum(torch.square(command_xy - velocity_xy), dim=1)
    return torch.exp(-squared_error / std**2)


def stable_forward_motion_exp(
    env: "ManagerBasedRLEnv",
    std: float,
    command_name: str,
    lateral_scale: float,
    yaw_scale: float,
    vertical_scale: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward commanded forward motion without drift, yaw slip, or bouncing.

    This complements planar velocity tracking with a torso-level stability
    signal. It is zero for standing environments so pose training cannot earn
    walking reward by drifting away from its crouch trajectory.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    root_lin_vel_b = _t(asset.data.root_lin_vel_b)
    root_ang_vel_b = _t(asset.data.root_ang_vel_b)
    torso_lin_vel_w = _t(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :]
    torso_vertical_vel = torch.mean(torso_lin_vel_w[:, :, 2], dim=1)

    squared_error = torch.square(root_lin_vel_b[:, 0] - command[:, 0])
    squared_error += lateral_scale * torch.square(
        root_lin_vel_b[:, 1] - command[:, 1]
    )
    squared_error += yaw_scale * torch.square(
        root_ang_vel_b[:, 2] - command[:, 2]
    )
    squared_error += vertical_scale * torch.square(torso_vertical_vel)
    walking = torch.norm(command, dim=1) >= 0.1
    return torch.exp(-squared_error / std**2) * walking.float()


def com_velocity_tracking_exp(
    env: "ManagerBasedRLEnv",
    xy_std: float,
    z_std: float,
    command_name: str,
    stand_height: float,
    height_delta: float,
    pose_cycle_s: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track a commanded whole-body COM velocity trajectory in task space."""
    from .observations import com_height_reference, mass_weighted_com_state

    if xy_std <= 0.0 or z_std <= 0.0:
        raise ValueError("COM velocity tracking standard deviations must be positive")
    asset: Articulation = env.scene[asset_cfg.name]
    _, com_lin_vel_w = mass_weighted_com_state(env, asset_cfg.name)
    root_quat_w = _t(asset.data.root_quat_w)
    com_lin_vel_yaw = quat_apply_inverse(
        yaw_quat(root_quat_w),
        com_lin_vel_w,
    )
    command = env.command_manager.get_command(command_name)
    _, target_vertical_velocity = com_height_reference(
        env,
        stand_height,
        height_delta,
        pose_cycle_s,
    )
    planar_error_sq = torch.sum(
        torch.square(com_lin_vel_yaw[:, :2] - command[:, :2]),
        dim=1,
    )
    vertical_error_sq = torch.square(
        com_lin_vel_w[:, 2] - target_vertical_velocity
    )
    return torch.exp(
        -planar_error_sq / xy_std**2 - vertical_error_sq / z_std**2
    )


def com_planar_velocity_error_l2(
    env: "ManagerBasedRLEnv",
    command_name: str,
    forward_scale: float,
    lateral_scale: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared signed COM-velocity error with a useful gradient far from target.

    Exponential tracking is precise near its target but becomes nearly flat
    when an inherited forward-only policy ignores a backward or lateral
    command.  This companion cost remains informative throughout adaptation
    and penalizes both wrong-axis drift and motion in the wrong direction.
    """
    from .observations import mass_weighted_com_state

    if forward_scale < 0.0 or lateral_scale < 0.0:
        raise ValueError("COM planar velocity error scales must be non-negative")
    asset: Articulation = env.scene[asset_cfg.name]
    _, com_lin_vel_w = mass_weighted_com_state(env, asset_cfg.name)
    com_lin_vel_yaw = quat_apply_inverse(
        yaw_quat(_t(asset.data.root_quat_w)),
        com_lin_vel_w,
    )
    command_xy = env.command_manager.get_command(command_name)[:, :2]
    velocity_error = com_lin_vel_yaw[:, :2] - command_xy
    return (
        forward_scale * torch.square(velocity_error[:, 0])
        + lateral_scale * torch.square(velocity_error[:, 1])
    )


def com_height_tracking_exp(
    env: "ManagerBasedRLEnv",
    std: float,
    stand_height: float,
    height_delta: float,
    pose_cycle_s: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track a manually specified whole-body COM height trajectory."""
    from .observations import com_height_reference, mass_weighted_com_state

    if std <= 0.0:
        raise ValueError("COM height tracking standard deviation must be positive")
    com_pos_w, _ = mass_weighted_com_state(env, asset_cfg.name)
    target_height, _ = com_height_reference(
        env,
        stand_height,
        height_delta,
        pose_cycle_s,
    )
    env_origins = env.scene.env_origins.to(com_pos_w.device)
    com_height = com_pos_w[:, 2] - env_origins[:, 2]
    return torch.exp(-torch.square(com_height - target_height) / std**2)


def com_planar_position_tracking_exp(
    env: "ManagerBasedRLEnv",
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track the straight-line COM path implied by the planar command.

    This optional term is intended for zero-yaw trajectory segments. Velocity
    tracking should remain the primary objective for turning commands.
    """
    from .observations import mass_weighted_com_state

    if std <= 0.0:
        raise ValueError("COM position tracking standard deviation must be positive")
    com_pos_w, _ = mass_weighted_com_state(env, asset_cfg.name)
    command_xy = env.command_manager.get_command(command_name)[:, :2]
    elapsed_s = env.episode_length_buf.to(com_pos_w.dtype) * env.step_dt
    target_relative_xy = command_xy * elapsed_s.unsqueeze(1)
    env_origins = env.scene.env_origins.to(com_pos_w.device)
    actual_relative_xy = com_pos_w[:, :2] - env_origins[:, :2]
    position_error_sq = torch.sum(
        torch.square(actual_relative_xy - target_relative_xy),
        dim=1,
    )
    return torch.exp(-position_error_sq / std**2)


# -----------------------------------------------------------------------------
# Whole-body gait shaping
# -----------------------------------------------------------------------------


def shoulder_swing_tracking_exp(
    env: "ManagerBasedRLEnv",
    period: float,
    amplitude: float,
    std: float,
    command_name: str,
    reference_speed: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward reciprocal arm swing while retaining balance authority."""
    if period <= 0.0 or amplitude < 0.0 or std <= 0.0 or reference_speed <= 0.0:
        raise ValueError("Arm-swing period/std/reference speed must be positive")

    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = _t(asset.data.joint_pos)[:, asset_cfg.joint_ids]
    default_joint_pos = _t(asset.data.default_joint_pos)[:, asset_cfg.joint_ids]
    if joint_pos.shape[1] != 2:
        raise ValueError("Shoulder swing tracking requires exactly two joints")

    command = env.command_manager.get_command(command_name)
    command_speed = torch.norm(command[:, :2], dim=1)
    amplitude_scale = torch.clamp(command_speed / reference_speed, 0.0, 1.5)
    phase = (
        2.0
        * torch.pi
        * env.episode_length_buf.to(joint_pos.dtype)
        * env.step_dt
        / period
    )
    swing = amplitude * amplitude_scale * torch.sin(phase)
    # Dropbear's shoulder-yaw joint axes are mirrored in the USD:
    # LH rotates about -Y while RH rotates about +Y.  Equal signed joint
    # offsets therefore produce opposite physical fore/aft arm motion.
    # Using opposite numeric signs would move both arms in the same physical
    # direction and recreate the counterweight loophole this term closes.
    target = torch.stack((swing, swing), dim=1)
    error_sq = torch.mean(
        torch.square((joint_pos - default_joint_pos) - target),
        dim=1,
    )
    return torch.exp(-error_sq / std**2) * (command_speed >= 0.1).float()


def shoulder_extension_l2(
    env: "ManagerBasedRLEnv",
    soft_limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize shoulder extension only beyond a comfortable motion envelope."""
    if soft_limit < 0.0:
        raise ValueError("Shoulder extension soft limit must be non-negative")
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = _t(asset.data.joint_pos)[:, asset_cfg.joint_ids]
    default_joint_pos = _t(asset.data.default_joint_pos)[:, asset_cfg.joint_ids]
    excess = torch.clamp(
        torch.abs(joint_pos - default_joint_pos) - soft_limit,
        min=0.0,
    )
    return torch.sum(torch.square(excess), dim=1)


def shoulder_counterweight_mode_l2(
    env: "ManagerBasedRLEnv",
    soft_limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize both arms moving fore/aft together as a balance shortcut.

    Dropbear's shoulder-yaw axes are mirrored in the USD.  The difference
    between the numeric LH/RH offsets is therefore the physical same-direction
    arm mode; their mean is the useful reciprocal walking-swing mode.
    """
    if soft_limit < 0.0:
        raise ValueError("Shoulder counterweight soft limit must be non-negative")
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = _t(asset.data.joint_pos)[:, asset_cfg.joint_ids]
    default_joint_pos = _t(asset.data.default_joint_pos)[:, asset_cfg.joint_ids]
    if joint_pos.shape[1] != 2:
        raise ValueError("Shoulder counterweight penalty requires exactly two joints")

    joint_offset = joint_pos - default_joint_pos
    counterweight_mode = 0.5 * (joint_offset[:, 0] - joint_offset[:, 1])
    excess = torch.clamp(torch.abs(counterweight_mode) - soft_limit, min=0.0)
    return torch.square(excess)


def foot_phase_velocity_tracking_exp(
    env: "ManagerBasedRLEnv",
    period: float,
    offset: list[float],
    leg_name_prefixes: list[str],
    stance_threshold: float,
    swing_speed_factor: float,
    forward_std: float,
    lateral_std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward moving the support polygon instead of leaning on arm ballast.

    A swing foot advances faster than the commanded COM while a stance foot is
    approximately stationary in the world.  Both velocities are measured in
    the robot yaw frame.
    """
    if (
        period <= 0.0
        or not 0.0 < stance_threshold < 1.0
        or swing_speed_factor <= 0.0
        or forward_std <= 0.0
        or lateral_std <= 0.0
    ):
        raise ValueError("Invalid phase-foot velocity tracking parameters")

    asset: Articulation = env.scene[asset_cfg.name]
    foot_velocity_w = _t(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :]
    num_legs = len(offset)
    if (
        num_legs < 1
        or len(leg_name_prefixes) != num_legs
        or foot_velocity_w.shape[1] < num_legs
    ):
        raise ValueError("Foot velocity tracking has fewer bodies than legs")

    selected_body_names = [
        asset.body_names[body_id] for body_id in asset_cfg.body_ids
    ]
    leg_velocity_w = []
    for leg_prefix in leg_name_prefixes:
        group_indices = [
            body_index
            for body_index, body_name in enumerate(selected_body_names)
            if body_name.startswith(leg_prefix)
        ]
        if not group_indices:
            raise ValueError(
                f"No selected foot bodies match leg prefix {leg_prefix!r}"
            )
        leg_velocity_w.append(
            torch.mean(foot_velocity_w[:, group_indices, :], dim=1)
        )
    leg_velocity_w = torch.stack(leg_velocity_w, dim=1)

    yaw_rotation = yaw_quat(_t(asset.data.root_quat_w))
    leg_velocity_yaw = torch.stack(
        [
            quat_apply_inverse(yaw_rotation, leg_velocity_w[:, leg_index, :])
            for leg_index in range(num_legs)
        ],
        dim=1,
    )
    global_phase = (
        (
            env.episode_length_buf.to(leg_velocity_yaw.dtype)
            * env.step_dt
        )
        % period
        / period
    ).unsqueeze(1)
    phase_offsets = torch.tensor(
        offset,
        dtype=leg_velocity_yaw.dtype,
        device=leg_velocity_yaw.device,
    ).unsqueeze(0)
    leg_phase = (global_phase + phase_offsets) % 1.0
    is_swing = leg_phase >= stance_threshold

    command = env.command_manager.get_command(command_name)
    command_x = command[:, 0].unsqueeze(1)
    command_y = command[:, 1].unsqueeze(1)
    target_forward = torch.where(
        is_swing,
        swing_speed_factor * command_x,
        torch.zeros_like(command_x).expand(-1, num_legs),
    )
    target_lateral = torch.where(
        is_swing,
        swing_speed_factor * command_y,
        torch.zeros_like(command_y).expand(-1, num_legs),
    )
    error = torch.square(
        (leg_velocity_yaw[:, :, 0] - target_forward) / forward_std
    )
    error += torch.square(
        (leg_velocity_yaw[:, :, 1] - target_lateral) / lateral_std
    )
    per_leg = torch.exp(-error)
    walking = torch.norm(command[:, :2], dim=1) >= 0.1
    return torch.mean(per_leg, dim=1) * walking.float()


# -----------------------------------------------------------------------------
# Joint penalties
# -----------------------------------------------------------------------------


def energy(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize Σ|τ|·|q̇| over the selected joints — dimensionally `power`."""
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = _t(asset.data.joint_vel)[:, asset_cfg.joint_ids]
    qfrc = _t(asset.data.applied_torque)[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def stand_still(
    env: "ManagerBasedRLEnv",
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L1 pose deviation from default, gated to only fire when commanded vel ≈ 0."""
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.sum(
        torch.abs(_t(asset.data.joint_pos) - _t(asset.data.default_joint_pos)), dim=1
    )
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1).float()


def stand_velocity_l2(
    env: "ManagerBasedRLEnv",
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Planar base-speed cost gated to exact standing commands.

    The exponential tracking reward becomes nearly flat once an untrained
    zero-command policy drifts far outside its tolerance.  This quadratic term
    keeps a useful correction signal there while remaining identically zero
    for every commanded walking environment.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    planar_speed_sq = torch.sum(
        torch.square(_t(asset.data.root_lin_vel_b)[:, :2]), dim=1
    )
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return planar_speed_sq * (cmd_norm < 0.1).float()


def crouch_pose_tracking_l2(
    env: "ManagerBasedRLEnv",
    command_name: str,
    target_offsets: list[float],
    pose_cycle_s: float,
    baseline_depth: float,
    depth_amplitude: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Squared semantic-depth error relative to the learned stable stand.

    The converged locomotion policy's equilibrium is not the USD articulation
    default. Penalizing distance to that default destabilizes the policy even
    when the pose cue is zero. Projecting the six guided joints onto the
    intended crouch direction retains the mechanically meaningful target while
    anchoring cue zero at the measured stable-policy depth.
    """
    from .observations import pose_sequence_reference

    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = _t(asset.data.joint_pos)[:, asset_cfg.joint_ids]
    default_pos = _t(asset.data.default_joint_pos)[:, asset_cfg.joint_ids]
    offsets = torch.as_tensor(
        target_offsets,
        device=joint_pos.device,
        dtype=joint_pos.dtype,
    )
    if offsets.numel() != joint_pos.shape[1]:
        raise ValueError(
            "crouch target offset count must match the configured pose joints"
        )
    depth, _ = pose_sequence_reference(env, pose_cycle_s)
    joint_delta = joint_pos - default_pos
    offset_norm_sq = torch.sum(torch.square(offsets))
    achieved_depth = torch.sum(
        joint_delta * offsets.unsqueeze(0), dim=1
    ) / offset_norm_sq
    target_depth = baseline_depth + depth_amplitude * depth
    error = torch.square(achieved_depth - target_depth)
    command_norm = torch.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    return error * (command_norm < 0.1).float()


def crouch_height_tracking_l2(
    env: "ManagerBasedRLEnv",
    command_name: str,
    pose_cycle_s: float,
    stand_height: float,
    crouch_height_delta: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Squared torso rigid-body height error for the standing pose sequence."""
    from .observations import pose_sequence_reference

    asset: Articulation = env.scene[asset_cfg.name]
    body_pos_w = _t(asset.data.body_pos_w)
    env_origins = env.scene.env_origins.to(body_pos_w.device)
    torso_height = torch.mean(
        body_pos_w[:, asset_cfg.body_ids, 2], dim=1
    ) - env_origins[:, 2]
    depth, _ = pose_sequence_reference(env, pose_cycle_s)
    target_height = stand_height - crouch_height_delta * depth
    command_norm = torch.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    return (
        torch.square(torso_height - target_height)
        * (command_norm < 0.1).float()
    )


def crouch_height_trajectory_l2(
    env: "ManagerBasedRLEnv",
    command_name: str,
    pose_cycle_s: float,
    stand_height: float,
    crouch_height_delta: float,
    velocity_weight: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Track both torso height and its smooth stand/crouch trajectory velocity."""
    from .observations import pose_sequence_kinematics

    asset: Articulation = env.scene[asset_cfg.name]
    body_pos_w = _t(asset.data.body_pos_w)
    body_lin_vel_w = _t(asset.data.body_lin_vel_w)
    env_origins = env.scene.env_origins.to(body_pos_w.device)
    torso_height = torch.mean(
        body_pos_w[:, asset_cfg.body_ids, 2], dim=1
    ) - env_origins[:, 2]
    torso_vertical_vel = torch.mean(
        body_lin_vel_w[:, asset_cfg.body_ids, 2], dim=1
    )

    depth, _, depth_rate = pose_sequence_kinematics(env, pose_cycle_s)
    target_height = stand_height - crouch_height_delta * depth
    target_vertical_vel = -crouch_height_delta * depth_rate
    trajectory_error = torch.square(torso_height - target_height)
    trajectory_error += velocity_weight * torch.square(
        torso_vertical_vel - target_vertical_vel
    )
    # Reset transients and actual falls can produce very large vertical
    # velocities. Bound this shaping term so it teaches trajectory quality
    # without overwhelming the explicit termination and orientation costs.
    trajectory_error = torch.clamp(trajectory_error, max=0.1)
    command_norm = torch.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    return trajectory_error * (command_norm < 0.1).float()


# -----------------------------------------------------------------------------
# Feet rewards
# -----------------------------------------------------------------------------


def feet_slide(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize feet sliding while in contact. Dropbear-aware multi-body variant.

    Isaac Lab's upstream ``feet_slide`` multiplies ``contacts`` (shape
    ``[N_envs, N_sensor_bodies]``) element-wise with ``body_vel`` (shape
    ``[N_envs, N_asset_bodies]``), which requires both counts to match.
    Dropbear's skateboard-bearing regex resolves to different counts in the
    articulation body list vs. the contact-sensor prim list (extra collision
    sub-prims counted by the sensor).

    Here we aggregate independently:
      - ``contact``: ``True`` if ANY sensor body has net force > 1 N.
      - ``slide_vel``: sum of |lateral velocity| over ALL asset foot bodies.

    The product penalises sliding whenever any bearing is on the ground.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        _t(contact_sensor.data.net_forces_w_history)[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1).max(dim=1)[0] > 1.0
    )  # (num_envs, num_sensor_bodies)
    any_contact = contacts.any(dim=-1).float()  # (num_envs,)

    asset = env.scene[asset_cfg.name]
    body_vel = _t(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :2]
    total_slide = body_vel.norm(dim=-1).sum(dim=-1)  # (num_envs,)

    return total_slide * any_contact


def foot_clearance_reward(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Exp-kernel reward on how close each foot's height is to `target_height`.

    Gated by tanh(|foot_xy_vel| · tanh_mult) so feet that are standing still
    (stance) aren't penalized for being on the ground.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(
        _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, 2] - target_height
    )
    foot_velocity_tanh = torch.tanh(
        tanh_mult
        * torch.norm(
            _t(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :2], dim=2
        )
    )
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def feet_too_near(
    env: "ManagerBasedRLEnv",
    threshold: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Clip(threshold − ‖foot0 − foot1‖, min=0) — nonzero only when feet too close."""
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_self_interaction_l2(
    env: "ManagerBasedRLEnv",
    min_distance: float,
    min_lateral_separation: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize foot overlap and left/right crossing in the robot yaw frame.

    Dropbear's CAD articulation cannot safely enable global self-collision:
    internal bearings, rotors, and mounts contain intentional overlapping
    collision shapes.  This term supplies the task-level mechanical constraint
    that matters for locomotion using the two distal foot rigid bodies.

    The first component penalizes 3-D center distance below ``min_distance``.
    The second preserves anatomical ordering: the left foot must remain at
    least ``min_lateral_separation`` to the left of the right foot in the
    robot's yaw frame. Both violations are normalized before squaring.
    """
    if min_distance <= 0.0 or min_lateral_separation <= 0.0:
        raise ValueError("Inter-foot clearance thresholds must be positive")

    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos_w = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    if foot_pos_w.shape[1] != 2:
        raise ValueError(
            "Inter-foot self-interaction requires exactly two distal bodies"
        )
    left_minus_right_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
    root_quat_w = _t(asset.data.root_quat_w)
    left_minus_right_yaw = quat_apply_inverse(
        yaw_quat(root_quat_w), left_minus_right_w
    )

    center_distance = torch.linalg.vector_norm(left_minus_right_w, dim=1)
    distance_violation = torch.clamp(
        (min_distance - center_distance) / min_distance,
        min=0.0,
    )
    lateral_separation = left_minus_right_yaw[:, 1]
    crossing_violation = torch.clamp(
        (min_lateral_separation - lateral_separation)
        / min_lateral_separation,
        min=0.0,
    )
    return torch.square(distance_violation) + torch.square(crossing_violation)


def feet_self_interaction_approach_l2(
    env: "ManagerBasedRLEnv",
    approach_distance: float,
    approach_lateral_separation: float,
    closing_speed_scale: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Anticipate unsafe foot interactions while the feet are still closing.

    The hard clearance hinge above only produces a signal after a foot pair has
    entered the unsafe region.  This term starts earlier and penalizes relative
    velocity *toward* the other foot, weighted by proximity.  Separating motion
    is never penalized.
    """
    if (
        approach_distance <= 0.0
        or approach_lateral_separation <= 0.0
        or closing_speed_scale <= 0.0
    ):
        raise ValueError("Foot-approach distances and speed scale must be positive")

    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos_w = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    foot_vel_w = _t(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :]
    if foot_pos_w.shape[1] != 2:
        raise ValueError(
            "Inter-foot approach anticipation requires exactly two distal bodies"
        )

    left_minus_right_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
    left_minus_right_vel_w = foot_vel_w[:, 0] - foot_vel_w[:, 1]
    center_distance = torch.linalg.vector_norm(left_minus_right_w, dim=1)
    distance_rate = torch.sum(
        left_minus_right_w * left_minus_right_vel_w, dim=1
    ) / torch.clamp(center_distance, min=1.0e-6)
    distance_closing = torch.clamp(-distance_rate / closing_speed_scale, min=0.0)
    distance_proximity = torch.clamp(
        (approach_distance - center_distance) / approach_distance,
        min=0.0,
    )

    yaw_rotation = yaw_quat(_t(asset.data.root_quat_w))
    left_minus_right_yaw = quat_apply_inverse(
        yaw_rotation, left_minus_right_w
    )
    left_minus_right_vel_yaw = quat_apply_inverse(
        yaw_rotation, left_minus_right_vel_w
    )
    lateral_separation = left_minus_right_yaw[:, 1]
    lateral_rate = left_minus_right_vel_yaw[:, 1]
    lateral_closing = torch.clamp(-lateral_rate / closing_speed_scale, min=0.0)
    lateral_proximity = torch.clamp(
        (
            approach_lateral_separation
            - lateral_separation
        )
        / approach_lateral_separation,
        min=0.0,
    )

    return (
        distance_proximity * torch.square(distance_closing)
        + lateral_proximity * torch.square(lateral_closing)
    )


def feet_late_swing_clearance_exp(
    env: "ManagerBasedRLEnv",
    period: float,
    offset: list[float],
    stance_threshold: float,
    late_swing_start: float,
    target_distance: float,
    target_lateral_separation: float,
    distance_std: float,
    lateral_std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward planning a mechanically clear landing near swing-foot touchdown.

    Each leg receives the reward only during the final part of its swing phase.
    Clearance above the requested targets receives full credit; shortfall
    decays smoothly.  The always-on hard hinge remains responsible for actual
    violations, while this term makes safe placement valuable *before*
    touchdown.
    """
    if (
        period <= 0.0
        or len(offset) != 2
        or not 0.0 < stance_threshold < late_swing_start < 1.0
        or target_distance <= 0.0
        or target_lateral_separation <= 0.0
        or distance_std <= 0.0
        or lateral_std <= 0.0
    ):
        raise ValueError("Invalid late-swing foot-clearance parameters")

    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos_w = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    if foot_pos_w.shape[1] != 2:
        raise ValueError(
            "Late-swing foot clearance requires exactly two distal bodies"
        )

    left_minus_right_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
    center_distance = torch.linalg.vector_norm(left_minus_right_w, dim=1)
    yaw_rotation = yaw_quat(_t(asset.data.root_quat_w))
    left_minus_right_yaw = quat_apply_inverse(
        yaw_rotation, left_minus_right_w
    )
    lateral_separation = left_minus_right_yaw[:, 1]

    global_phase = (
        (
            env.episode_length_buf.to(center_distance.dtype)
            * env.step_dt
        )
        % period
        / period
    ).unsqueeze(1)
    phase_offsets = torch.as_tensor(
        offset,
        dtype=center_distance.dtype,
        device=center_distance.device,
    ).unsqueeze(0)
    leg_phase = (global_phase + phase_offsets) % 1.0
    late_swing = leg_phase >= late_swing_start

    distance_shortfall = torch.clamp(
        target_distance - center_distance,
        min=0.0,
    )
    lateral_shortfall = torch.clamp(
        target_lateral_separation - lateral_separation,
        min=0.0,
    )
    clearance_score = torch.exp(
        -torch.square(distance_shortfall / distance_std)
        -torch.square(lateral_shortfall / lateral_std)
    )
    walking = (
        torch.norm(
            env.command_manager.get_command(command_name)[:, :2],
            dim=1,
        )
        >= 0.1
    )
    # Exactly one leg is normally in late swing for the configured half-cycle
    # offset. Mean keeps the reward scale stable if phase settings are changed.
    phase_gate = torch.mean(late_swing.float(), dim=1)
    return clearance_score * phase_gate * walking.float()


# -----------------------------------------------------------------------------
# Feet gait rewards
# -----------------------------------------------------------------------------


def feet_gait(
    env: "ManagerBasedRLEnv",
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name: str | None = None,
) -> torch.Tensor:
    """Phase-contract gait reward.

    A global clock cycles with `period` seconds. Leg `i` is expected in STANCE
    when ``(phase + offset[i]) mod 1 < threshold``. We reward environments whose
    actual foot-contact state matches the expected stance/swing binary for every
    leg. Typical bipedal use: ``offset = [0.0, 0.5]``, ``threshold = 0.55``.

    Masked to zero when the commanded velocity is below 0.1 m/s (so the policy
    isn't forced to march in place).

    **Multi-body feet**: Unlike H1 which has one contact body per foot, Dropbear
    has several skateboard-bearing prims per foot. ``sensor_cfg.body_ids`` will
    therefore contain more entries than ``len(offset)``. The bodies are assumed
    to be ordered by leg (e.g., all LL_* bodies before all RL_* bodies, which is
    the ordering the USD and Isaac Lab's resolver produce). We split body_ids
    into ``len(offset)`` equal-sized groups and use ``any()`` to determine
    whether the leg is in contact.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = (
        _t(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids] > 0
    )  # (num_envs, num_foot_bodies)

    global_phase = (
        (env.episode_length_buf * env.step_dt) % period / period
    ).unsqueeze(1)

    num_legs = len(offset)
    phases = [(global_phase + off) % 1.0 for off in offset]
    leg_phase = torch.cat(phases, dim=-1)  # (num_envs, num_legs)

    # Group contact bodies by leg. Bodies are ordered by leg in the contact
    # sensor (LL first, RL second), so we split evenly and any() per group.
    num_bodies = is_contact.shape[1]
    grp = num_bodies // num_legs  # bodies per leg (floor; last group gets remainder)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(num_legs):
        start = i * grp
        end = start + grp if i < num_legs - 1 else num_bodies
        is_contact_leg = is_contact[:, start:end].any(dim=-1)  # (num_envs,)
        is_stance = leg_phase[:, i] < threshold
        reward = reward + (~(is_stance ^ is_contact_leg)).float()

    if command_name is not None:
        cmd_norm = torch.norm(
            env.command_manager.get_command(command_name), dim=1
        )
        reward = reward * (cmd_norm > 0.1).float()
    return reward


# -----------------------------------------------------------------------------
# Bilateral symmetry shaping
# -----------------------------------------------------------------------------


def joint_mirror(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    mirror_joints: list[list[str]],
) -> torch.Tensor:
    """Penalize L2(q_left − q_right) for each specified (left_name, right_name) pair.

    Useful for encouraging symmetric gaits. `mirror_joints` is e.g.:
        [["LH_yaw", "RH_yaw"], ["LH_pitch", "RH_pitch"], ...]
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair]
            for joint_pair in mirror_joints
        ]
    joint_pos = _t(asset.data.joint_pos)
    reward = torch.zeros(env.num_envs, device=env.device)
    for joint_pair in env.joint_mirror_joints_cache:
        reward = reward + torch.sum(
            torch.square(
                joint_pos[:, joint_pair[0][0]]
                - joint_pos[:, joint_pair[1][0]]
            ),
            dim=-1,
        )
    reward = reward * (1.0 / len(mirror_joints) if len(mirror_joints) > 0 else 0.0)
    return reward
