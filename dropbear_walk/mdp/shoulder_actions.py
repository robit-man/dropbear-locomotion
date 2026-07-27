# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Mechanically constrained shoulder action adapters."""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction


class ReciprocalShoulderJointPositionAction(JointPositionAction):
    """Remove the physical same-direction shoulder mode before actuation.

    Dropbear's LH/RH shoulder-yaw axes are mirrored. Equal numeric relative
    commands therefore create reciprocal physical arm swing, while their
    difference moves both arms fore/aft together as a counterweight. Averaging
    the two raw commands is the orthogonal projection onto the reciprocal mode.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0.0 <= cfg.counterweight_scale <= 1.0:
            raise ValueError("Shoulder counterweight scale must be within [0, 1]")
        self._counterweight_scale = float(cfg.counterweight_scale)
        action_index = {
            name: index for index, name in enumerate(self._joint_names)
        }
        missing = {"LH_yaw", "RH_yaw"} - set(action_index)
        if missing:
            raise ValueError(
                "Reciprocal shoulder adapter requires: "
                + ", ".join(sorted(missing))
            )
        self._shoulder_action_ids = [
            action_index["LH_yaw"],
            action_index["RH_yaw"],
        ]

    def process_actions(self, actions: torch.Tensor):
        projected_actions = actions.clone()
        reciprocal_action = torch.mean(
            projected_actions[:, self._shoulder_action_ids],
            dim=1,
            keepdim=True,
        )
        shoulder_actions = projected_actions[:, self._shoulder_action_ids]
        projected_actions[:, self._shoulder_action_ids] = (
            reciprocal_action
            + self._counterweight_scale * (shoulder_actions - reciprocal_action)
        )
        super().process_actions(projected_actions)
