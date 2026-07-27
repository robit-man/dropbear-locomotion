# Dropbear Isaac Lab extension

This package registers the Dropbear articulation and reinforcement-learning
environments used by the repository.

## Install

From the repository root:

```bash
./IsaacLab/isaaclab.sh -p -m pip install -e ./dropbear_walk
```

## Registered tasks

| Task | Purpose |
|---|---|
| `Isaac-Dropbear-Velocity-v0` | Full ManagerBased RSL-RL training environment |
| `Isaac-Dropbear-Velocity-Play-v0` | Single/small-batch policy playback and evaluation |
| `Isaac-Dropbear-Velocity-Local-v0` | Reduced local smoke-test configuration |
| `Isaac-Dropbear-Walk-Direct-v0` | Legacy SKRL environment retained for compatibility |

The v0.1.0 policy uses a 14-action joint-position interface, measured
base-velocity feedback, gait phase, and COM-reference error feedback.

Important modules:

- `velocity_env_cfg.py`: scene, actions, observations, rewards, events,
  terminations, and task variants.
- `agents/rsl_rl_ppo_cfg.py`: PPO runner/network configuration.
- `isaaclab_asset/dropbear.py`: articulation, actuator groups, and named
  policy joints.
- `isaaclab_asset/dropbear.usd`: robot asset.
- `mdp/rewards.py`: COM, gait, arm, foot-interaction, and pose reward terms.
- `mdp/observations.py`: velocity, COM, gait, and pose feedback.
- `pose_guidance.py`: mechanically constrained semantic pose projection.

See the repository-level [README](../README.md) and [training
documentation](../docs/TRAINING.md) for validated metrics, exact commands, and
release artifacts.
