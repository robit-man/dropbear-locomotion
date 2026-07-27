# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Mechanically bounded pose-conditioned action implementations."""
from __future__ import annotations

import torch
import warp as wp

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

from .observations import pose_sequence_reference


class PoseResidualJointPositionAction(JointPositionAction):
    """Add a smooth named-joint pose residual to the learned policy target.

    PPO still controls all 14 joints. The adapter adds only the conservative
    semantic crouch offset, masks it out for commanded walking environments,
    and clamps the combined target to the articulation's soft position limits.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        action_index = {name: index for index, name in enumerate(self._joint_names)}
        missing = sorted(set(cfg.pose_offsets) - set(action_index))
        if missing:
            raise ValueError(
                "Pose action residual names are absent from the policy action: "
                + ", ".join(missing)
            )
        self._pose_action_ids = [action_index[name] for name in cfg.pose_offsets]
        self._pose_offsets = torch.tensor(
            list(cfg.pose_offsets.values()),
            device=self.device,
            dtype=self._raw_actions.dtype,
        )
        soft_limits = self._asset.data.soft_joint_pos_limits
        if isinstance(soft_limits, wp.array):
            soft_limits = wp.to_torch(soft_limits)
        self._soft_lower = soft_limits[:, self._joint_ids, 0]
        self._soft_upper = soft_limits[:, self._joint_ids, 1]

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        depth, _ = pose_sequence_reference(self._env, self.cfg.pose_cycle_s)
        command_norm = torch.norm(
            self._env.command_manager.get_command(self.cfg.command_name),
            dim=1,
        )
        active_depth = depth * self.cfg.residual_scale * (command_norm < 0.1)
        original_targets = self._processed_actions[:, self._pose_action_ids].clone()
        combined_targets = original_targets + (
            active_depth.unsqueeze(1) * self._pose_offsets.unsqueeze(0)
        )
        bounded_targets = torch.clamp(
            combined_targets,
            min=self._soft_lower[:, self._pose_action_ids],
            max=self._soft_upper[:, self._pose_action_ids],
        )
        self._processed_actions[:, self._pose_action_ids] = torch.where(
            (active_depth > 0.0).unsqueeze(1),
            bounded_targets,
            original_targets,
        )
