# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""RSL-RL PPO hyperparameters for the Dropbear velocity walking task.

Mirrors `unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg.BasePPORunnerCfg`
so the training curve should be directly comparable to Unitree's H1/G1.

Three runner variants:
  - `DropbearVelocityPPORunnerCfg` — full 50k-iter training config for cloud/Brev.
  - `DropbearVelocityPlayPPORunnerCfg` — identical; used when playing back.
  - `DropbearVelocityLocalPPORunnerCfg` — 2000 iters + `save_interval=25`, for
    fast workstation smoke tests.
"""
import os

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

from dropbear_walk.mdp.symmetry import compute_symmetric_states


_SYMMETRY_DATA_AUGMENTATION = (
    os.environ.get("DROPBEAR_SYMMETRY_DATA_AUGMENTATION") == "1"
)
_SYMMETRY_MIRROR_LOSS = (
    os.environ.get("DROPBEAR_SYMMETRY_MIRROR_LOSS") == "1"
)


@configclass
class DropbearVelocityPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Full training run — default target for cloud."""

    # Short 24-step rollouts are ideal for steady locomotion but cover only
    # 0.48 s at 50 Hz. Pose-transfer experiments can request a full trajectory
    # horizon (for example 800 steps = 16 s) without changing the base config.
    num_steps_per_env = int(os.environ.get("DROPBEAR_ROLLOUT_STEPS", "24"))
    max_iterations = 50000
    save_interval = int(os.environ.get("DROPBEAR_SAVE_INTERVAL", "25"))
    experiment_name = "dropbear_velocity"
    # Enabled 2026-04-24 after a PPO-update NaN crash on iter 0: an
    # un-normalized rollout observation ended up with an extreme magnitude
    # that produced NaN logits on the first minibatch forward pass. Running
    # mean/std normalization wraps every obs dim to ~N(0,1) statistics and
    # prevents a single out-of-distribution obs (from the 91-joint
    # articulation's reset transient) from poisoning the whole batch.
    # Unitree H1's config also uses empirical normalization — this is the
    # safer default for locomotion RL.
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # model_4725's action std collapsed to ~0.06. A moderate entropy term
        # restores exploration during continuation while remaining below the
        # original 0.01 value that overwhelmed the task gradient.
        entropy_coef=float(os.environ.get("DROPBEAR_ENTROPY_COEF", "0.005")),
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=float(os.environ.get("DROPBEAR_LEARNING_RATE", "1.0e-3")),
        schedule=os.environ.get("DROPBEAR_PPO_SCHEDULE", "adaptive"),
        gamma=0.99,
        lam=0.95,
        desired_kl=float(os.environ.get("DROPBEAR_DESIRED_KL", "0.01")),
        max_grad_norm=1.0,
        symmetry_cfg=(
            RslRlSymmetryCfg(
                use_data_augmentation=_SYMMETRY_DATA_AUGMENTATION,
                use_mirror_loss=_SYMMETRY_MIRROR_LOSS,
                data_augmentation_func=compute_symmetric_states,
                mirror_loss_coeff=float(
                    os.environ.get(
                        "DROPBEAR_SYMMETRY_MIRROR_LOSS_COEFF",
                        "0.1",
                    )
                ),
            )
            if _SYMMETRY_DATA_AUGMENTATION or _SYMMETRY_MIRROR_LOSS
            else None
        ),
    )


@configclass
class DropbearVelocityPlayPPORunnerCfg(DropbearVelocityPPORunnerCfg):
    """Inherits everything from the training config; the `play.py` script uses
    the same network + algorithm settings and just loads the checkpoint."""

    experiment_name = "dropbear_velocity"


@configclass
class DropbearVelocityLocalPPORunnerCfg(DropbearVelocityPPORunnerCfg):
    """Workstation smoke test: 2000 iterations, save every 25."""

    max_iterations = 2000
    save_interval = 25
    experiment_name = "dropbear_velocity_local"
