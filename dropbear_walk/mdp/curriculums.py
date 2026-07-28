# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Velocity command curriculum — auto-widens the commanded range once tracking
reward clears 40% of its weight per completed-episode window.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _completed_episode_window_score(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    reward_term_name: str,
    command_term,
    state_prefix: str,
) -> tuple[float, float] | None:
    """Aggregate normalized score and timeout fraction for one window."""
    scores = (
        env.reward_manager._episode_sums[reward_term_name][env_ids]
        / env.max_episode_length_s
    )
    completed = env.termination_manager.time_outs[env_ids].float()
    score_sum_name = f"_dropbear_{state_prefix}_score_sum"
    count_name = f"_dropbear_{state_prefix}_score_count"
    completion_sum_name = f"_dropbear_{state_prefix}_completion_sum"
    step_name = f"_dropbear_{state_prefix}_window_start_step"

    score_sum = getattr(command_term, score_sum_name, 0.0) + float(scores.sum().item())
    score_count = getattr(command_term, count_name, 0) + int(scores.numel())
    completion_sum = getattr(
        command_term,
        completion_sum_name,
        0.0,
    ) + float(completed.sum().item())
    window_start = getattr(command_term, step_name, 0)

    setattr(command_term, score_sum_name, score_sum)
    setattr(command_term, count_name, score_count)
    setattr(command_term, completion_sum_name, completion_sum)

    if env.common_step_counter - window_start < env.max_episode_length:
        return None

    setattr(command_term, score_sum_name, 0.0)
    setattr(command_term, count_name, 0)
    setattr(command_term, completion_sum_name, 0.0)
    setattr(command_term, step_name, env.common_step_counter)
    if score_count == 0:
        return None
    return score_sum / score_count, completion_sum / score_count


def lin_vel_cmd_levels(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
    minimum_completion_fraction: float = 0.95,
) -> torch.Tensor:
    if not 0.0 <= minimum_completion_fraction <= 1.0:
        raise ValueError(
            "minimum_completion_fraction must be between zero and one"
        )
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    # Curriculum terms run only for resetting environments. Accumulating every
    # completed episode avoids both an exact-step race and a failure-heavy
    # single reset batch vetoing an entire curriculum window.
    window_stats = _completed_episode_window_score(
        env,
        env_ids,
        reward_term_name,
        command_term,
        "lin",
    )
    if window_stats is not None:
        window_score, completion_fraction = window_stats
        setattr(
            command_term,
            "_dropbear_lin_completion_fraction",
            completion_fraction,
        )
        if (
            window_score > reward_term.weight * 0.4
            and completion_fraction >= minimum_completion_fraction
        ):
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def ang_vel_cmd_levels(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
    minimum_completion_fraction: float = 0.95,
) -> torch.Tensor:
    if not 0.0 <= minimum_completion_fraction <= 1.0:
        raise ValueError(
            "minimum_completion_fraction must be between zero and one"
        )
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    window_stats = _completed_episode_window_score(
        env,
        env_ids,
        reward_term_name,
        command_term,
        "ang",
    )
    if window_stats is not None:
        window_score, completion_fraction = window_stats
        setattr(
            command_term,
            "_dropbear_ang_completion_fraction",
            completion_fraction,
        )
        if (
            window_score > reward_term.weight * 0.4
            and completion_fraction >= minimum_completion_fraction
        ):
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()

    return torch.tensor(ranges.ang_vel_z[1], device=env.device)
