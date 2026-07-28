# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Configuration for Dropbear's custom action terms."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .gait_actions import (
        GaitKneeBlendJointPositionAction,
        GaitMirrorTransferJointPositionAction,
    )
    from .pose_actions import PoseResidualJointPositionAction
    from .shoulder_actions import ReciprocalShoulderJointPositionAction


@configclass
class ReciprocalShoulderJointPositionActionCfg(JointPositionActionCfg):
    """Configure projection onto Dropbear's reciprocal shoulder mode."""

    class_type: type[ReciprocalShoulderJointPositionAction] | str = (
        "{DIR}.shoulder_actions:ReciprocalShoulderJointPositionAction"
    )
    counterweight_scale: float = float(
        os.environ.get("DROPBEAR_SHOULDER_COUNTERWEIGHT_SCALE", "0.0")
    )


@configclass
class PoseResidualJointPositionActionCfg(JointPositionActionCfg):
    """Configure a mechanically bounded semantic pose residual."""

    class_type: type[PoseResidualJointPositionAction] | str = (
        "{DIR}.pose_actions:PoseResidualJointPositionAction"
    )
    pose_offsets: dict[str, float] = {
        "PG_left_leg_pitch": float(
            os.environ.get("DROPBEAR_POSE_PG_PITCH_OFFSET", "-0.10")
        ),
        "PG_right_leg_pitch": float(
            os.environ.get("DROPBEAR_POSE_PG_PITCH_OFFSET", "-0.10")
        ),
        "LL_knee_actuator_joint": float(
            os.environ.get("DROPBEAR_POSE_KNEE_OFFSET", "0.25")
        ),
        "RL_knee_actuator_joint": float(
            os.environ.get("DROPBEAR_POSE_KNEE_OFFSET", "0.25")
        ),
        "LL_Revolute67": float(
            os.environ.get("DROPBEAR_POSE_ANKLE67_OFFSET", "-0.15")
        ),
        "RL_Revolute67": float(
            os.environ.get("DROPBEAR_POSE_ANKLE67_OFFSET", "-0.15")
        ),
    }
    pose_cycle_s: float = 16.0
    residual_scale: float = 1.0
    command_name: str = "base_velocity"


@configclass
class GaitKneeBlendJointPositionActionCfg(JointPositionActionCfg):
    """Configure the soft, phase-aware bilateral knee flexion guide."""

    class_type: type[GaitKneeBlendJointPositionAction] | str = (
        "{DIR}.gait_actions:GaitKneeBlendJointPositionAction"
    )
    guide_strength: float = float(
        os.environ.get("DROPBEAR_GAIT_KNEE_GUIDE_STRENGTH", "0.25")
    )
    period: float = float(os.environ.get("DROPBEAR_GAIT_PERIOD", "0.60"))
    stance_threshold: float = 0.55
    reference_speed: float = float(
        os.environ.get("DROPBEAR_KNEE_REFERENCE_SPEED", "0.50")
    )
    stance_offset: float = float(
        os.environ.get("DROPBEAR_KNEE_STANCE_OFFSET", "-0.28")
    )
    swing_bend_offset_at_reference: float = float(
        os.environ.get("DROPBEAR_KNEE_SWING_BEND_OFFSET", "0.40")
    )
    command_name: str = "base_velocity"


@configclass
class GaitMirrorTransferJointPositionActionCfg(JointPositionActionCfg):
    """Configure bounded cross-leg, half-cycle gait pose transfer."""

    class_type: type[GaitMirrorTransferJointPositionAction] | str = (
        "{DIR}.gait_actions:GaitMirrorTransferJointPositionAction"
    )
    transfer_strength: float = float(
        os.environ.get("DROPBEAR_GAIT_MIRROR_TRANSFER_STRENGTH", "0.20")
    )
    period: float = float(os.environ.get("DROPBEAR_GAIT_PERIOD", "0.60"))
    stance_threshold: float = 0.55
    command_name: str = "base_velocity"
