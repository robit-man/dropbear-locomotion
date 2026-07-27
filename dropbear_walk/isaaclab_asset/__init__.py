# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Articulation config for the Dropbear humanoid.

Exports:
  - `DROPBEAR_CFG` — `ArticulationCfg` pointing at `dropbear.usd` with
    5-group actuator config, matched to Dropbear's physical motors.
  - `TORSO_BODY`, `FOOT_BODIES_REGEX` — body-name patterns used by
    `velocity_env_cfg.py` for termination / contact sensors.
  - Joint-name lists (`BODY_POLICY_JOINTS`, `HEAD_JOINTS`, `ALL_JOINTS`,
    `ARM_JOINTS`, `PG_JOINTS`, `HIP_JOINTS`, `KNEE_JOINTS`, `ANKLE_JOINTS`)
    used by actions / reward-deviation terms.
"""

from .dropbear import (
    ALL_JOINTS,
    ANKLE_JOINTS,
    ARM_JOINTS,
    BODY_POLICY_JOINTS,
    DROPBEAR_CFG,
    FOOT_BODIES_REGEX,
    HEAD_JOINTS,
    HIP_JOINTS,
    KNEE_JOINTS,
    PG_JOINTS,
    TORSO_BODY,
)

__all__ = [
    "ALL_JOINTS",
    "ANKLE_JOINTS",
    "ARM_JOINTS",
    "BODY_POLICY_JOINTS",
    "DROPBEAR_CFG",
    "FOOT_BODIES_REGEX",
    "HEAD_JOINTS",
    "HIP_JOINTS",
    "KNEE_JOINTS",
    "PG_JOINTS",
    "TORSO_BODY",
]
