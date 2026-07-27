# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Gym task registration for the Dropbear walking environments.

Registers three tasks:

  * `Isaac-Dropbear-Walk-Direct-v0` — LEGACY DirectRL env (SKRL). Left in place
    for backwards compatibility but `Isaac-Dropbear-Velocity-v0` is the actively
    maintained walking env.

  * `Isaac-Dropbear-Velocity-v0` — new ManagerBased env modeled on
    `unitree_rl_lab.tasks.locomotion.robots.h1.velocity_env_cfg.RobotEnvCfg`.
    This is the one to train for real walking.

  * `Isaac-Dropbear-Velocity-Play-v0` — 32-env eval variant of the above.

  * `Isaac-Dropbear-Velocity-Local-v0` — 256-env flat-terrain smoke test variant
    for quick local iteration on a workstation GPU before committing to Brev.
"""
import gymnasium as gym

from . import agents

# -----------------------------------------------------------------------------
# Legacy: DirectRL walking (SKRL)
# -----------------------------------------------------------------------------

gym.register(
    id="Isaac-Dropbear-Walk-Direct-v0",
    entry_point=f"{__name__}.dropbear_walk_env:DropbearWalkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dropbear_walk_env_cfg:DropbearWalkEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

# -----------------------------------------------------------------------------
# New: ManagerBased velocity walking (RSL-RL)
# -----------------------------------------------------------------------------

gym.register(
    id="Isaac-Dropbear-Velocity-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:DropbearVelocityEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:DropbearVelocityPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Dropbear-Velocity-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:DropbearVelocityPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:DropbearVelocityPlayPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Dropbear-Velocity-Local-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:DropbearVelocityLocalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:DropbearVelocityLocalPPORunnerCfg",
    },
)
