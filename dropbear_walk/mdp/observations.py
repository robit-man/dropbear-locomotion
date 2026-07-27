# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Custom observation terms for Dropbear walking."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _as_torch(value: torch.Tensor) -> torch.Tensor:
    """Return a Torch view for either Torch or Warp-backed simulation data."""
    if isinstance(value, torch.Tensor):
        return value
    import warp as wp

    return wp.to_torch(value)


def mass_weighted_com_state(
    env: "ManagerBasedRLEnv",
    asset_name: str = "robot",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the articulation's true whole-body COM position and velocity.

    Isaac Lab exposes each rigid body's center-of-mass state and mass. This
    function combines every body, rather than using the USD root or a torso
    proxy, both of which are misleading for Dropbear's unusual articulation.
    """
    asset = env.scene[asset_name]
    body_mass = _as_torch(asset.data.body_mass)
    body_com_pos_w = _as_torch(asset.data.body_com_pos_w)
    body_com_lin_vel_w = _as_torch(asset.data.body_com_lin_vel_w)
    total_mass = torch.clamp(body_mass.sum(dim=1, keepdim=True), min=1.0e-6)
    weights = body_mass / total_mass
    com_pos_w = torch.sum(weights.unsqueeze(-1) * body_com_pos_w, dim=1)
    com_lin_vel_w = torch.sum(
        weights.unsqueeze(-1) * body_com_lin_vel_w,
        dim=1,
    )
    return com_pos_w, com_lin_vel_w


def gait_phase(env: "ManagerBasedRLEnv", period: float) -> torch.Tensor:
    """Sin/cos of the global gait clock — lets the policy sync with `feet_gait`.

    Returns shape `(num_envs, 2)` with [sin, cos] of `(2π · t / period)`.
    """
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.long
        )

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def _pose_sequence_time(
    env: "ManagerBasedRLEnv",
    cycle_s: float,
) -> torch.Tensor:
    """Return pose-cycle time, optionally phase-staggered across environments."""
    time_s = (env.episode_length_buf * env.step_dt) % cycle_s
    if os.environ.get("DROPBEAR_POSE_PHASE_STAGGER") == "1":
        # A full deterministic phase lattice gives every PPO rollout standing,
        # lowering, crouched, and rising samples instead of one synchronized
        # slice. Viewer/evaluation omit this flag and retain a shared clock.
        offsets = (
            torch.arange(env.num_envs, device=env.device, dtype=time_s.dtype)
            * (cycle_s / env.num_envs)
        )
        time_s = (time_s + offsets) % cycle_s
    return time_s


def pose_sequence_kinematics(
    env: "ManagerBasedRLEnv",
    cycle_s: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return smooth crouch depth and motion direction for a pose cycle.

    The 16-second default is: stand 3 s, lower 3 s, hold 3 s, rise
    3 s, stand 4 s. Depth is in ``[0, 1]`` and direction is ``+1`` while
    lowering, ``-1`` while rising, and zero during holds. Depth rate is the
    exact smoothstep derivative in inverse seconds.
    """
    if cycle_s <= 12.0:
        raise ValueError("pose sequence cycle must be longer than 12 seconds")
    time_s = _pose_sequence_time(env, cycle_s)
    depth = torch.zeros(env.num_envs, device=env.device)
    direction = torch.zeros_like(depth)
    depth_rate = torch.zeros_like(depth)

    lowering = (time_s >= 3.0) & (time_s < 6.0)
    lower_progress = torch.clamp((time_s - 3.0) / 3.0, 0.0, 1.0)
    lower_smooth = lower_progress * lower_progress * (3.0 - 2.0 * lower_progress)
    depth = torch.where(lowering, lower_smooth, depth)
    direction = torch.where(lowering, torch.ones_like(direction), direction)
    lower_rate = 2.0 * lower_progress * (1.0 - lower_progress)
    depth_rate = torch.where(lowering, lower_rate, depth_rate)

    crouched = (time_s >= 6.0) & (time_s < 9.0)
    depth = torch.where(crouched, torch.ones_like(depth), depth)

    rising = (time_s >= 9.0) & (time_s < 12.0)
    rise_progress = torch.clamp((time_s - 9.0) / 3.0, 0.0, 1.0)
    rise_smooth = rise_progress * rise_progress * (3.0 - 2.0 * rise_progress)
    depth = torch.where(rising, 1.0 - rise_smooth, depth)
    direction = torch.where(rising, -torch.ones_like(direction), direction)
    rise_rate = -2.0 * rise_progress * (1.0 - rise_progress)
    depth_rate = torch.where(rising, rise_rate, depth_rate)

    reset_ramp_s = float(os.environ.get("DROPBEAR_POSE_RESET_RAMP_S", "0"))
    if reset_ramp_s > 0.0:
        episode_time_s = env.episode_length_buf * env.step_dt
        ramp_progress = torch.clamp(episode_time_s / reset_ramp_s, 0.0, 1.0)
        ramp = ramp_progress * ramp_progress * (3.0 - 2.0 * ramp_progress)
        ramp_rate = (
            (6.0 * ramp_progress * (1.0 - ramp_progress)) / reset_ramp_s
        )
        ramp_rate = torch.where(
            episode_time_s < reset_ramp_s,
            ramp_rate,
            torch.zeros_like(ramp_rate),
        )
        depth_rate = ramp * depth_rate + ramp_rate * depth
        depth = ramp * depth
        direction = torch.where(
            torch.abs(depth_rate) > 1.0e-5,
            torch.sign(depth_rate),
            torch.zeros_like(direction),
        )
    return depth, direction, depth_rate


def pose_sequence_reference(
    env: "ManagerBasedRLEnv",
    cycle_s: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return smooth crouch depth and direction for the configured cycle."""
    depth, direction, _ = pose_sequence_kinematics(env, cycle_s)
    return depth, direction


def pose_reference_observation(
    env: "ManagerBasedRLEnv",
    pose_cycle_s: float = 16.0,
) -> torch.Tensor:
    """Return the independent ``[depth, direction]`` pose command channels."""
    depth, direction = pose_sequence_reference(env, pose_cycle_s)
    return torch.stack((depth, direction), dim=1)


def com_height_reference(
    env: "ManagerBasedRLEnv",
    stand_height: float,
    height_delta: float,
    pose_cycle_s: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return desired COM height and vertical velocity for the pose schedule."""
    depth, _, depth_rate = pose_sequence_kinematics(env, pose_cycle_s)
    target_height = stand_height - height_delta * depth
    target_vertical_velocity = -height_delta * depth_rate
    return target_height, target_vertical_velocity


def com_reference_error_observation(
    env: "ManagerBasedRLEnv",
    stand_height: float,
    height_delta: float,
    height_error_scale: float,
    vertical_velocity_error_scale: float,
    pose_cycle_s: float = 16.0,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Closed-loop COM reference error: ``[z_target-z, vz_target-vz]``.

    The two normalized channels replace the old open-loop pose cue without
    changing checkpoint width. Horizontal COM velocity remains commanded by
    the existing three velocity-command channels.
    """
    if height_error_scale <= 0.0 or vertical_velocity_error_scale <= 0.0:
        raise ValueError("COM observation error scales must be positive")
    com_pos_w, com_lin_vel_w = mass_weighted_com_state(env, asset_name)
    target_height, target_vertical_velocity = com_height_reference(
        env,
        stand_height,
        height_delta,
        pose_cycle_s,
    )
    env_origins = env.scene.env_origins.to(com_pos_w.device)
    com_height = com_pos_w[:, 2] - env_origins[:, 2]
    height_error = (target_height - com_height) / height_error_scale
    vertical_velocity_error = (
        target_vertical_velocity - com_lin_vel_w[:, 2]
    ) / vertical_velocity_error_scale
    return torch.stack(
        (
            torch.clamp(height_error, -5.0, 5.0),
            torch.clamp(vertical_velocity_error, -5.0, 5.0),
        ),
        dim=1,
    )


def pose_conditioned_gait_phase(
    env: "ManagerBasedRLEnv",
    period: float,
    command_name: str,
    pose_cycle_s: float = 16.0,
) -> torch.Tensor:
    """Use the gait clock while walking and a pose reference while standing.

    Reusing the existing two channels keeps actor and critic checkpoint shapes
    unchanged. Standing channels are ``[2*depth-1, direction]``.
    """
    phase = gait_phase(env, period)
    depth, direction = pose_sequence_reference(env, pose_cycle_s)
    pose_channels = torch.stack((2.0 * depth - 1.0, direction), dim=1)
    command_norm = torch.norm(
        env.command_manager.get_command(command_name), dim=1
    )
    standing = command_norm < 0.1
    return torch.where(standing.unsqueeze(1), pose_channels, phase)
