# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Agent (training algorithm) configs for the Dropbear walk environment.

Exports:
  - `skrl_ppo_cfg.yaml` — legacy config used by `Isaac-Dropbear-Walk-Direct-v0`
    (still registered for backwards compatibility).
  - `rsl_rl_ppo_cfg.py` — RSL-RL runner configs used by the new
    `Isaac-Dropbear-Velocity-*` tasks. Three variants: full training, play,
    and local smoke test.
"""

from .rsl_rl_ppo_cfg import (  # noqa: F401
    DropbearVelocityLocalPPORunnerCfg,
    DropbearVelocityPPORunnerCfg,
    DropbearVelocityPlayPPORunnerCfg,
)
