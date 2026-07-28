# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""MDP manager terms for the Dropbear velocity walking environment.

Mirrors the `unitree_rl_lab.tasks.locomotion.mdp` layout: pull in Isaac Lab's
stock MDP terms + the stock locomotion.velocity MDP terms (which contain
`track_lin_vel_xy_yaw_frame_exp`, `feet_slide`, `joint_deviation_l1`,
`terrain_levels_vel`, etc.), then layer our custom Dropbear terms on top.
"""
# Isaac Lab base MDP — cherry-pick only the sub-modules that are pxr-clean
# (safe to import before SimulationApp is created).
#
# Both actions/ and commands/ packages use lazy_export() in their __init__.py.
# Their implementation modules (joint_actions, velocity_command, etc.) also
# import pxr types at class-definition time. We include only the _cfg.py files
# and the flat single-file modules, which are all pxr-clean.
#
# velocity_env_cfg.py only needs:
#   actions   → JointPositionActionCfg  (in actions_cfg.py, CLEAN)
#   events    → reset/push/DR functions (events.py, CLEAN)
#   obs       → base_lin_vel etc.       (observations.py, CLEAN)
#   rewards   → lin_vel_z_l2 etc.       (rewards.py, CLEAN)
#   terms     → time_out, bad_orientation (terminations.py, CLEAN)
#   curricula → base class              (curriculums.py, CLEAN)
# No symbols from isaaclab.envs.mdp.commands are used directly
# (UniformLevelVelocityCommandCfg lives in our own .commands subpackage).
from isaaclab.envs.mdp.actions.actions_cfg import *  # noqa: F401, F403
from isaaclab.envs.mdp.curriculums import *  # noqa: F401, F403
from isaaclab.envs.mdp.events import *  # noqa: F401, F403
from isaaclab.envs.mdp.observations import *  # noqa: F401, F403
from isaaclab.envs.mdp.rewards import *  # noqa: F401, F403
from isaaclab.envs.mdp.terminations import *  # noqa: F401, F403

# Isaac Lab's stock velocity-walking MDP adds `track_lin_vel_xy_yaw_frame_exp`,
# `track_ang_vel_z_exp`, `feet_slide`, `feet_air_time`, `undesired_contacts`,
# `contact_forces`, `joint_deviation_l1`, `terrain_levels_vel`, etc.
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

# Our custom terms (layered last so they win over any upstream duplicates).
from .actions_cfg import *  # noqa: F401, F403
from .commands import *  # noqa: F401, F403
from .curriculums import *  # noqa: F401, F403
from .observations import *  # noqa: F401, F403
from .rewards import *  # noqa: F401, F403
from .terminations import *  # noqa: F401, F403
