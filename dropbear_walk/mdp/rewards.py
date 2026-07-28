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

import math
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
    balance_mix: float,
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
        or not 0.0 <= balance_mix <= 1.0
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
    # A reciprocal quadratic retains a correction signal for the weak leg
    # even when its inherited motion is far from the phase target.  The old
    # exp(-error) kernel saturated near zero precisely for the idle left leg.
    per_leg = torch.reciprocal(1.0 + error)
    # A hard minimum routes almost all gradient through whichever leg is
    # currently worse. In the inherited step-to gait that was usually the
    # active right leg, so the idle left leg received essentially no direct
    # correction. The joint reciprocal is the harmonic mean of the per-leg
    # scores: it remains bottleneck-sensitive while differentiating through
    # both legs every step.
    joint_reciprocal = torch.reciprocal(
        1.0 + torch.mean(error, dim=1)
    )
    score = (
        (1.0 - balance_mix) * torch.mean(per_leg, dim=1)
        + balance_mix * joint_reciprocal
    )
    walking = torch.norm(command[:, :2], dim=1) >= 0.1
    return score * walking.float()


def alternating_knee_tracking_exp(
    env: "ManagerBasedRLEnv",
    period: float,
    offset: list[float],
    stance_threshold: float,
    reference_speed: float,
    stance_offset: float,
    swing_bend_offset_at_reference: float,
    stance_std: float,
    swing_std: float,
    balance_mix: float,
    swing_focus_mix: float,
    leg_weights: list[float],
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward symmetric, phase-locked knee bend and stance-leg extension.

    Both knees share the same target waveform, shifted by half a gait cycle.
    The swing target rises smoothly from the default knee angle, reaches peak
    flexion at mid-swing, then returns to the extended stance target before
    touchdown.  The stance offset is relative to the USD default because the
    mechanically locked walking leg is straighter than the spawn pose.  This
    explicitly rewards bend *and* pre-contact lock instead of allowing one
    nearly straight leg to collect an averaged gait reward.
    """
    if (
        period <= 0.0
        or len(offset) != 2
        or not 0.0 < stance_threshold < 1.0
        or reference_speed <= 0.0
        or swing_bend_offset_at_reference < 0.0
        or stance_std <= 0.0
        or swing_std <= 0.0
        or not 0.0 <= balance_mix <= 1.0
        or not 0.0 <= swing_focus_mix <= 1.0
        or len(leg_weights) != 2
        or min(leg_weights) < 0.0
        or sum(leg_weights) <= 0.0
    ):
        raise ValueError("Invalid alternating-knee tracking parameters")

    asset: Articulation = env.scene[asset_cfg.name]
    knee_pos = _t(asset.data.joint_pos)[:, asset_cfg.joint_ids]
    default_knee_pos = _t(asset.data.default_joint_pos)[
        :, asset_cfg.joint_ids
    ]
    if knee_pos.shape[1] != 2:
        raise ValueError(
            "Alternating-knee tracking requires exactly two ordered knees"
        )

    global_phase = (
        (
            env.episode_length_buf.to(knee_pos.dtype)
            * env.step_dt
        )
        % period
        / period
    ).unsqueeze(1)
    phase_offsets = torch.as_tensor(
        offset,
        dtype=knee_pos.dtype,
        device=knee_pos.device,
    ).unsqueeze(0)
    leg_phase = (global_phase + phase_offsets) % 1.0
    is_swing = leg_phase >= stance_threshold
    swing_progress = torch.clamp(
        (leg_phase - stance_threshold) / (1.0 - stance_threshold),
        min=0.0,
        max=1.0,
    )
    # Zero bend at liftoff/touchdown, maximum bend at mid-swing.
    swing_profile = torch.sin(torch.pi * swing_progress)

    command = env.command_manager.get_command(command_name)
    command_speed = torch.norm(command[:, :2], dim=1, keepdim=True)
    bend_scale = torch.clamp(
        command_speed / reference_speed,
        min=0.0,
        max=1.25,
    )
    bend_offset = (
        swing_bend_offset_at_reference
        * bend_scale
        * swing_profile
        * is_swing.float()
    )
    target = default_knee_pos + stance_offset + bend_offset
    std = torch.where(
        is_swing,
        torch.full_like(knee_pos, swing_std),
        torch.full_like(knee_pos, stance_std),
    )
    # Keep a usable gradient for the inherited asymmetric gait.  The old
    # exponential kernel was effectively flat for whichever knee was far
    # from its phase target, allowing the already-active leg to dominate.
    normalized_error_sq = torch.square((knee_pos - target) / std)
    per_leg = torch.reciprocal(1.0 + normalized_error_sq)
    weights = torch.as_tensor(
        leg_weights,
        dtype=knee_pos.dtype,
        device=knee_pos.device,
    ).unsqueeze(0)
    weight_sum = torch.sum(weights)
    joint_reciprocal = torch.reciprocal(
        1.0
        + torch.sum(normalized_error_sq * weights, dim=1) / weight_sum
    )
    score = (
        (1.0 - balance_mix)
        * torch.sum(per_leg * weights, dim=1)
        / weight_sum
        + balance_mix * joint_reciprocal
    )
    # A phase-averaged knee target can be exploited by holding a weak leg
    # nearly straight: the easy stance portion then dominates its return and
    # dilutes the gradient from the shorter swing interval.  Optionally route
    # the term through swing samples only, while retaining the legacy
    # phase-averaged behavior at the default zero mix.
    active_swing_weights = weights * is_swing.float()
    active_swing_weight_sum = torch.sum(active_swing_weights, dim=1)
    swing_score = torch.sum(
        per_leg * active_swing_weights,
        dim=1,
    ) / torch.clamp(active_swing_weight_sum, min=1.0)
    swing_score *= (active_swing_weight_sum > 0.0).float()
    score = (
        (1.0 - swing_focus_mix) * score
        + swing_focus_mix * swing_score
    )
    return score * (command_speed.squeeze(1) >= 0.1).float()


def alternating_step_through_exp(
    env: "ManagerBasedRLEnv",
    period: float,
    offset: list[float],
    stance_threshold: float,
    reference_speed: float,
    step_length_at_reference: float,
    step_length_std: float,
    leg_weights: list[float],
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward each swing foot following a full step-through trajectory.

    This distinguishes an efficient alternating gait from a ``step-to`` gait
    where one foot advances and the other repeatedly meets it toe-to-toe.  The
    term is enabled only for forward/backward-dominant commands; forcing feet
    to overtake each other during lateral strafing would encourage anatomical
    crossing.
    """
    if (
        period <= 0.0
        or len(offset) != 2
        or not 0.0 < stance_threshold < 1.0
        or reference_speed <= 0.0
        or step_length_at_reference <= 0.0
        or step_length_std <= 0.0
        or len(leg_weights) != 2
        or min(leg_weights) < 0.0
        or sum(leg_weights) <= 0.0
    ):
        raise ValueError("Invalid alternating step-through parameters")

    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos_w = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    if foot_pos_w.shape[1] != 2:
        raise ValueError(
            "Alternating step-through requires two ordered distal feet"
        )
    root_pos_w = _t(asset.data.root_pos_w)
    yaw_rotation = yaw_quat(_t(asset.data.root_quat_w))
    relative_w = foot_pos_w - root_pos_w.unsqueeze(1)
    foot_yaw = torch.stack(
        [
            quat_apply_inverse(yaw_rotation, relative_w[:, index, :])
            for index in range(2)
        ],
        dim=1,
    )

    global_phase = (
        (
            env.episode_length_buf.to(foot_yaw.dtype)
            * env.step_dt
        )
        % period
        / period
    ).unsqueeze(1)
    phase_offsets = torch.as_tensor(
        offset,
        dtype=foot_yaw.dtype,
        device=foot_yaw.device,
    ).unsqueeze(0)
    leg_phase = (global_phase + phase_offsets) % 1.0
    is_swing = leg_phase >= stance_threshold
    swing_progress = torch.clamp(
        (leg_phase - stance_threshold) / (1.0 - stance_threshold),
        min=0.0,
        max=1.0,
    )
    command_xy = env.command_manager.get_command(command_name)[:, :2]
    forward_speed = command_xy[:, 0]
    forward_dominant = (
        (torch.abs(forward_speed) >= 0.1)
        & (torch.abs(forward_speed) >= torch.abs(command_xy[:, 1]))
    )
    travel_sign = torch.where(
        forward_speed >= 0.0,
        torch.ones_like(forward_speed),
        -torch.ones_like(forward_speed),
    )
    target_step = step_length_at_reference * torch.clamp(
        torch.abs(forward_speed) / reference_speed,
        min=0.25,
        max=1.5,
    )

    # A complete step-through swing starts behind the stance foot, passes it
    # near mid-swing, and lands ahead. This cosine reference is dense over the
    # entire swing and cannot be satisfied by merely bringing the trailing
    # foot toe-to-toe at touchdown.
    target_advance = (
        -torch.cos(torch.pi * swing_progress)
        * target_step.unsqueeze(1)
    )
    weights = torch.as_tensor(
        leg_weights,
        dtype=foot_yaw.dtype,
        device=foot_yaw.device,
    ).unsqueeze(0)
    per_leg = []
    for swing_leg, stance_leg in ((0, 1), (1, 0)):
        advance = travel_sign * (
            foot_yaw[:, swing_leg, 0] - foot_yaw[:, stance_leg, 0]
        )
        error_sq = torch.square(
            (advance - target_advance[:, swing_leg]) / step_length_std
        )
        per_leg.append(
            torch.reciprocal(1.0 + error_sq)
            * is_swing[:, swing_leg].float()
        )
    active = torch.sum(is_swing.float() * weights, dim=1)
    score = torch.sum(
        torch.stack(per_leg, dim=1) * weights,
        dim=1,
    ) / torch.clamp(
        active,
        min=1.0,
    )
    return score * forward_dominant.float()


def bilateral_step_progress_exp(
    env: "ManagerBasedRLEnv",
    period: float,
    offset: list[float],
    stance_threshold: float,
    late_swing_phase_start: float,
    minimum_pass_distance: float,
    pass_distance_std: float,
    knee_stance_offset: float,
    minimum_swing_bend: float,
    knee_bend_std: float,
    velocity_std: float,
    bilateral_mix: float,
    command_name: str,
    foot_asset_cfg: SceneEntityCfg,
    knee_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward commanded progress only after both legs complete a real step.

    The inherited policy exploits independently averaged gait terms by taking
    a full left step and then bringing the right foot merely toe-to-toe.  This
    term remembers the most recent swing quality for each leg.  A swing counts
    only when its foot passes the stance foot *and* its knee flexes above the
    mechanically useful minimum.  The dominant geometric-mean component then
    makes the commanded-velocity reward collapse when either half-cycle is
    missing, while a small arithmetic component preserves a learning signal
    for improving the weaker leg.
    """
    if (
        period <= 0.0
        or len(offset) != 2
        or not 0.0 < stance_threshold < 1.0
        or not stance_threshold < late_swing_phase_start < 1.0
        or minimum_pass_distance < 0.0
        or pass_distance_std <= 0.0
        or minimum_swing_bend < 0.0
        or knee_bend_std <= 0.0
        or velocity_std <= 0.0
        or not 0.0 <= bilateral_mix <= 1.0
    ):
        raise ValueError("Invalid bilateral step-progress parameters")

    asset: Articulation = env.scene[foot_asset_cfg.name]
    foot_pos_w = _t(asset.data.body_pos_w)[:, foot_asset_cfg.body_ids, :]
    knee_pos = _t(asset.data.joint_pos)[:, knee_asset_cfg.joint_ids]
    default_knee_pos = _t(asset.data.default_joint_pos)[
        :, knee_asset_cfg.joint_ids
    ]
    if foot_pos_w.shape[1] != 2 or knee_pos.shape[1] != 2:
        raise ValueError(
            "Bilateral step progress requires two ordered feet and knees"
        )

    root_pos_w = _t(asset.data.root_pos_w)
    yaw_rotation = yaw_quat(_t(asset.data.root_quat_w))
    relative_w = foot_pos_w - root_pos_w.unsqueeze(1)
    foot_yaw = torch.stack(
        [
            quat_apply_inverse(yaw_rotation, relative_w[:, index, :])
            for index in range(2)
        ],
        dim=1,
    )
    root_velocity_yaw = quat_apply_inverse(
        yaw_rotation,
        _t(asset.data.root_lin_vel_w),
    )

    global_phase = (
        (
            env.episode_length_buf.to(foot_yaw.dtype)
            * env.step_dt
        )
        % period
        / period
    ).unsqueeze(1)
    phase_offsets = torch.as_tensor(
        offset,
        dtype=foot_yaw.dtype,
        device=foot_yaw.device,
    ).unsqueeze(0)
    leg_phase = (global_phase + phase_offsets) % 1.0
    is_swing = leg_phase >= stance_threshold
    swing_progress = torch.clamp(
        (leg_phase - stance_threshold) / (1.0 - stance_threshold),
        min=0.0,
        max=1.0,
    )

    state_name = "_dropbear_bilateral_step_progress_state"
    state = getattr(env, state_name, None)
    if (
        state is None
        or state["last_quality"].shape != knee_pos.shape
        or state["last_quality"].device != knee_pos.device
    ):
        state = {
            "last_quality": torch.zeros_like(knee_pos),
            "peak_knee": torch.zeros_like(knee_pos),
            "was_swing": torch.zeros_like(is_swing),
        }
        setattr(env, state_name, state)

    reset = env.episode_length_buf <= 1
    state["last_quality"][reset] = 0.0
    state["peak_knee"][reset] = 0.0
    state["was_swing"][reset] = False

    swing_start = is_swing & ~state["was_swing"]
    state["peak_knee"][swing_start] = 0.0
    minimum_knee = (
        default_knee_pos + knee_stance_offset + minimum_swing_bend
    )
    knee_score = torch.sigmoid(
        (knee_pos - minimum_knee) / knee_bend_std
    )
    state["peak_knee"] = torch.where(
        is_swing,
        torch.maximum(state["peak_knee"], knee_score),
        state["peak_knee"],
    )

    command_xy = env.command_manager.get_command(command_name)[:, :2]
    forward_speed = command_xy[:, 0]
    forward_dominant = (
        (torch.abs(forward_speed) >= 0.1)
        & (torch.abs(forward_speed) >= torch.abs(command_xy[:, 1]))
    )
    travel_sign = torch.where(
        forward_speed >= 0.0,
        torch.ones_like(forward_speed),
        -torch.ones_like(forward_speed),
    )
    late_swing = is_swing & (
        swing_progress >= late_swing_phase_start
    )
    for swing_leg, stance_leg in ((0, 1), (1, 0)):
        advance = travel_sign * (
            foot_yaw[:, swing_leg, 0] - foot_yaw[:, stance_leg, 0]
        )
        pass_score = torch.sigmoid(
            (advance - minimum_pass_distance) / pass_distance_std
        )
        quality = pass_score * state["peak_knee"][:, swing_leg]
        update = late_swing[:, swing_leg] & forward_dominant
        state["last_quality"][:, swing_leg] = torch.where(
            update,
            quality,
            state["last_quality"][:, swing_leg],
        )
    state["was_swing"] = is_swing.clone()

    per_leg_quality = state["last_quality"]
    bilateral_quality = torch.sqrt(
        torch.clamp(
            per_leg_quality[:, 0] * per_leg_quality[:, 1],
            min=0.0,
        )
    )
    shaped_quality = (
        bilateral_mix * bilateral_quality
        + (1.0 - bilateral_mix) * torch.mean(per_leg_quality, dim=1)
    )
    velocity_error = torch.sum(
        torch.square(
            (root_velocity_yaw[:, :2] - command_xy) / velocity_std
        ),
        dim=1,
    )
    velocity_score = torch.exp(-velocity_error)
    return velocity_score * shaped_quality * forward_dominant.float()


def anticipatory_foot_placement_exp(
    env: "ManagerBasedRLEnv",
    period: float,
    offset: list[float],
    stance_threshold: float,
    nominal_forward_center: float,
    nominal_lateral_center: float,
    nominal_half_width: float,
    command_lead_time: float,
    forward_std: float,
    lateral_std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward swing feet reaching ahead of the commanded COM trajectory.

    The target begins at each foot's anatomical side and moves toward the
    commanded planar trajectory through swing.  At touchdown, both target
    placements retain the requested stance width, preventing a fast lateral
    command from being satisfied by crossing one foot through the other.
    """
    if (
        period <= 0.0
        or len(offset) != 2
        or not 0.0 < stance_threshold < 1.0
        or nominal_half_width <= 0.0
        or command_lead_time < 0.0
        or forward_std <= 0.0
        or lateral_std <= 0.0
    ):
        raise ValueError("Invalid anticipatory foot-placement parameters")

    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos_w = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    if foot_pos_w.shape[1] != 2:
        raise ValueError(
            "Anticipatory foot placement requires two ordered distal feet"
        )
    root_pos_w = _t(asset.data.root_pos_w)
    root_quat_w = _t(asset.data.root_quat_w)
    yaw_rotation = yaw_quat(root_quat_w)
    foot_relative_w = foot_pos_w - root_pos_w.unsqueeze(1)
    foot_relative_yaw = torch.stack(
        [
            quat_apply_inverse(
                yaw_rotation,
                foot_relative_w[:, leg_index, :],
            )
            for leg_index in range(2)
        ],
        dim=1,
    )

    global_phase = (
        (
            env.episode_length_buf.to(foot_relative_yaw.dtype)
            * env.step_dt
        )
        % period
        / period
    ).unsqueeze(1)
    phase_offsets = torch.as_tensor(
        offset,
        dtype=foot_relative_yaw.dtype,
        device=foot_relative_yaw.device,
    ).unsqueeze(0)
    leg_phase = (global_phase + phase_offsets) % 1.0
    is_swing = leg_phase >= stance_threshold
    swing_progress = torch.clamp(
        (leg_phase - stance_threshold) / (1.0 - stance_threshold),
        min=0.0,
        max=1.0,
    )
    reach = torch.sin(0.5 * torch.pi * swing_progress)

    command_xy = env.command_manager.get_command(command_name)[:, :2]
    target_forward = nominal_forward_center + (
        command_lead_time * command_xy[:, 0].unsqueeze(1) * reach
    )
    anatomical_lateral = torch.tensor(
        [nominal_half_width, -nominal_half_width],
        dtype=foot_relative_yaw.dtype,
        device=foot_relative_yaw.device,
    ).unsqueeze(0)
    target_lateral = nominal_lateral_center + anatomical_lateral + (
        command_lead_time * command_xy[:, 1].unsqueeze(1) * reach
    )
    error = torch.square(
        (foot_relative_yaw[:, :, 0] - target_forward) / forward_std
    )
    error += torch.square(
        (foot_relative_yaw[:, :, 1] - target_lateral) / lateral_std
    )
    # Keep placement shaping dense for large inherited errors.  An exponential
    # of this normalized 2-D error was effectively zero before the first
    # useful lateral step and therefore could not teach that step.
    per_leg = torch.reciprocal(1.0 + error) * is_swing.float()
    score = torch.sum(per_leg, dim=1) / torch.clamp(
        torch.sum(is_swing.float(), dim=1),
        min=1.0,
    )
    walking = torch.norm(command_xy, dim=1) >= 0.1
    return score * walking.float()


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


def bilateral_contact_timing_l2(
    env: "ManagerBasedRLEnv",
    horizon_s: float,
    warmup_s: float,
    minimum_air_time_s: float,
    duty_std: float,
    touchdown_rate_std_hz: float,
    stride_interval_std_s: float,
    flight_time_std_s: float,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize persistent left/right contact-cadence asymmetry.

    Position-only gait rewards can still admit a step-to shuffle: one foot
    advances while the other remains loaded or is dragged forward.  This
    stateful term observes several cycles and compares the two legs' filtered
    contact duty factors, touchdown rates, and same-leg stride intervals.
    Brief reset/contact transients are excluded by the warm-up and minimum
    airborne-time gates.

    Multi-body feet are reduced to two ordered leg contacts in the same way as
    :func:`feet_gait`.
    """
    if (
        horizon_s <= 0.0
        or warmup_s < 0.0
        or minimum_air_time_s < 0.0
        or duty_std <= 0.0
        or touchdown_rate_std_hz <= 0.0
        or stride_interval_std_s <= 0.0
        or flight_time_std_s <= 0.0
    ):
        raise ValueError("Invalid bilateral contact-timing parameters")

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    body_contact = (
        _t(contact_sensor.data.current_contact_time)[:, sensor_cfg.body_ids] > 0
    )
    if body_contact.shape[1] < 2:
        raise ValueError(
            "Bilateral contact timing requires at least two ordered foot bodies"
        )
    split = body_contact.shape[1] // 2
    leg_contact = torch.stack(
        (
            body_contact[:, :split].any(dim=1),
            body_contact[:, split:].any(dim=1),
        ),
        dim=1,
    )

    state_name = "_dropbear_bilateral_contact_timing_state"
    state = getattr(env, state_name, None)
    if (
        state is None
        or state["contact_duty"].shape != leg_contact.shape
        or state["contact_duty"].device != leg_contact.device
    ):
        state = {
            "contact_duty": torch.zeros_like(leg_contact, dtype=torch.float),
            "touchdown_rate": torch.zeros_like(
                leg_contact, dtype=torch.float
            ),
            "was_contact": torch.zeros_like(leg_contact),
            "air_time": torch.zeros_like(leg_contact, dtype=torch.float),
            "last_touchdown_time": torch.full_like(
                leg_contact,
                -1.0,
                dtype=torch.float,
            ),
            "stride_interval": torch.zeros_like(
                leg_contact, dtype=torch.float
            ),
            "stride_interval_valid": torch.zeros_like(leg_contact),
            "flight_time": torch.zeros_like(
                leg_contact, dtype=torch.float
            ),
            "flight_time_valid": torch.zeros_like(leg_contact),
        }
        setattr(env, state_name, state)

    reset = env.episode_length_buf <= 1
    for name in (
        "contact_duty",
        "touchdown_rate",
        "air_time",
        "stride_interval",
        "flight_time",
    ):
        state[name][reset] = 0.0
    state["was_contact"][reset] = leg_contact[reset]
    state["last_touchdown_time"][reset] = -1.0
    state["stride_interval_valid"][reset] = False
    state["flight_time_valid"][reset] = False

    touchdown = (
        leg_contact
        & ~state["was_contact"]
        & (state["air_time"] >= minimum_air_time_s)
    )
    episode_time = (
        env.episode_length_buf.to(state["contact_duty"].dtype) * env.step_dt
    ).unsqueeze(1)

    previous_touchdown_valid = state["last_touchdown_time"] >= 0.0
    new_interval = episode_time - state["last_touchdown_time"]
    interval_update = touchdown & previous_touchdown_valid
    # A slower interval EMA prevents one irregular recovery step from
    # dominating the long-horizon cadence comparison.
    event_mix = min(1.0, env.step_dt / horizon_s * 8.0)
    initialized_interval = torch.where(
        state["stride_interval_valid"],
        state["stride_interval"]
        + event_mix * (new_interval - state["stride_interval"]),
        new_interval,
    )
    state["stride_interval"] = torch.where(
        interval_update,
        initialized_interval,
        state["stride_interval"],
    )
    state["stride_interval_valid"] |= interval_update
    initialized_flight = torch.where(
        state["flight_time_valid"],
        state["flight_time"]
        + event_mix * (state["air_time"] - state["flight_time"]),
        state["air_time"],
    )
    state["flight_time"] = torch.where(
        touchdown,
        initialized_flight,
        state["flight_time"],
    )
    state["flight_time_valid"] |= touchdown
    state["last_touchdown_time"] = torch.where(
        touchdown,
        episode_time.expand_as(state["last_touchdown_time"]),
        state["last_touchdown_time"],
    )

    decay = math.exp(-env.step_dt / horizon_s)
    update_mix = 1.0 - decay
    state["contact_duty"].lerp_(leg_contact.float(), update_mix)
    touchdown_rate_sample = touchdown.float() / env.step_dt
    state["touchdown_rate"].lerp_(touchdown_rate_sample, update_mix)
    state["air_time"] = torch.where(
        leg_contact,
        torch.zeros_like(state["air_time"]),
        state["air_time"] + env.step_dt,
    )
    state["was_contact"] = leg_contact.clone()

    duty_error = torch.square(
        (state["contact_duty"][:, 0] - state["contact_duty"][:, 1])
        / duty_std
    )
    rate_error = torch.square(
        (state["touchdown_rate"][:, 0] - state["touchdown_rate"][:, 1])
        / touchdown_rate_std_hz
    )
    both_intervals_valid = torch.all(
        state["stride_interval_valid"], dim=1
    )
    one_interval_missing = torch.logical_xor(
        state["stride_interval_valid"][:, 0],
        state["stride_interval_valid"][:, 1],
    )
    interval_error = torch.square(
        (
            state["stride_interval"][:, 0]
            - state["stride_interval"][:, 1]
        )
        / stride_interval_std_s
    )
    interval_error *= both_intervals_valid.float()
    # Once one leg has completed two valid touchdowns, the other leg not
    # doing so is itself evidence of the dragged-foot failure mode.
    interval_error += one_interval_missing.float()
    both_flights_valid = torch.all(state["flight_time_valid"], dim=1)
    one_flight_missing = torch.logical_xor(
        state["flight_time_valid"][:, 0],
        state["flight_time_valid"][:, 1],
    )
    flight_error = torch.square(
        (state["flight_time"][:, 0] - state["flight_time"][:, 1])
        / flight_time_std_s
    )
    flight_error *= both_flights_valid.float()
    flight_error += one_flight_missing.float()

    command_speed = torch.norm(
        env.command_manager.get_command(command_name)[:, :2], dim=1
    )
    ready = episode_time.squeeze(1) >= warmup_s
    walking = command_speed >= 0.1
    # Compress large outliers without a hard ceiling.  A hard clamp made the
    # gradient exactly zero for the most asymmetric step-to gaits, which are
    # the policies this term must correct.  log1p remains quadratic close to
    # the target and keeps a useful, bounded-slope gradient for large errors.
    robust_error = (
        torch.log1p(duty_error)
        + torch.log1p(rate_error)
        + torch.log1p(interval_error)
        + torch.log1p(flight_error)
    )
    return robust_error * ready.float() * walking.float()


def torso_roll_pendulum_l2(
    env: "ManagerBasedRLEnv",
    period: float,
    target_amplitude: float,
    tracking_std: float,
    bias_horizon_s: float,
    bias_std: float,
    warmup_s: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize static lateral lean and shape balanced gait-phase sway.

    Flat-orientation penalties constrain roll magnitude but can leave a
    persistent one-sided bias.  This term combines a small sinusoidal
    left/right roll reference with a long-horizon zero-mean constraint.  The
    reference peaks near the middle of each alternating single-support phase,
    producing pendulum-like COM transfer without rewarding large rocking.
    """
    if (
        period <= 0.0
        or abs(target_amplitude) > 0.5
        or tracking_std <= 0.0
        or bias_horizon_s <= 0.0
        or bias_std <= 0.0
        or warmup_s < 0.0
    ):
        raise ValueError("Invalid torso-roll pendulum parameters")

    asset: Articulation = env.scene[asset_cfg.name]
    root_quat_w = _t(asset.data.root_quat_w)
    gravity_w = torch.zeros(
        root_quat_w.shape[0],
        3,
        dtype=root_quat_w.dtype,
        device=root_quat_w.device,
    )
    gravity_w[:, 2] = -1.0
    gravity_b = quat_apply_inverse(root_quat_w, gravity_w)
    torso_roll = torch.atan2(-gravity_b[:, 1], -gravity_b[:, 2])

    phase = (
        env.episode_length_buf.to(torso_roll.dtype) * env.step_dt / period
    ) % 1.0
    target_roll = target_amplitude * torch.sin(2.0 * torch.pi * phase)

    state_name = "_dropbear_torso_roll_pendulum_state"
    state = getattr(env, state_name, None)
    if (
        state is None
        or state["roll_bias"].shape != torso_roll.shape
        or state["roll_bias"].device != torso_roll.device
    ):
        state = {"roll_bias": torch.zeros_like(torso_roll)}
        setattr(env, state_name, state)
    reset = env.episode_length_buf <= 1
    state["roll_bias"][reset] = 0.0
    bias_mix = 1.0 - math.exp(-env.step_dt / bias_horizon_s)
    state["roll_bias"].lerp_(torso_roll, bias_mix)

    phase_error = torch.square((torso_roll - target_roll) / tracking_std)
    bias_error = torch.square(state["roll_bias"] / bias_std)
    episode_time = env.episode_length_buf.to(torso_roll.dtype) * env.step_dt
    ready = episode_time >= warmup_s
    walking = torch.norm(
        env.command_manager.get_command(command_name)[:, :2], dim=1
    ) >= 0.1
    # Preserve a correction gradient even when the starting policy has a
    # pronounced one-sided lean.  The previous hard cap saturated at the
    # current gait's roll bias and therefore could not train the bias away.
    robust_error = torch.log1p(phase_error) + torch.log1p(bias_error)
    return robust_error * ready.float() * walking.float()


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
