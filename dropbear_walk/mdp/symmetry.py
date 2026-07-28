"""Left-right symmetry transforms for Dropbear locomotion PPO.

The transform combines a sagittal-plane reflection with a half-cycle gait
phase shift.  Applying it twice is the identity.  This lets RSL-RL train or
regularize the policy against the same transition viewed with the two legs
exchanged, directly addressing persistent one-leg ``step-to`` local optima.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


__all__ = ["compute_symmetric_states", "mirror_dropbear_joints"]


# WALK_POLICY_JOINTS order:
#   PG L pitch/roll, PG R pitch/roll, L/R hip, L/R knee,
#   L ankle67/81, R ankle67/81, L/R shoulder yaw.
_JOINT_MIRROR_INDEX = (
    2,
    3,
    0,
    1,
    5,
    4,
    7,
    6,
    10,
    11,
    8,
    9,
    13,
    12,
)

# These signs come from the USD joint axes under a sagittal reflection.
# The pelvic pitch/roll and shoulder-yaw axes reverse; hip, knee, and ankle
# generalized coordinates retain their signs.
_JOINT_MIRROR_SIGN = (
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    -1.0,
    -1.0,
)


def mirror_dropbear_joints(joint_data: torch.Tensor) -> torch.Tensor:
    """Exchange left/right Dropbear joints and apply the USD-axis signs."""
    if joint_data.shape[-1] != len(_JOINT_MIRROR_INDEX):
        raise ValueError(
            "Dropbear symmetry requires 14 ordered walking joints/actions; "
            f"received width {joint_data.shape[-1]}"
        )
    index = torch.as_tensor(
        _JOINT_MIRROR_INDEX,
        dtype=torch.long,
        device=joint_data.device,
    )
    sign = torch.as_tensor(
        _JOINT_MIRROR_SIGN,
        dtype=joint_data.dtype,
        device=joint_data.device,
    )
    return joint_data.index_select(-1, index) * sign


def _term_slices(env: "ManagerBasedRLEnv", group: str) -> dict[str, slice]:
    manager = env.observation_manager
    names = manager.active_terms[group]
    dimensions = manager.group_obs_term_dim[group]
    slices: dict[str, slice] = {}
    start = 0
    for name, shape in zip(names, dimensions, strict=True):
        width = math.prod(shape)
        slices[name] = slice(start, start + width)
        start += width
    return slices


def _multiply_term(
    observation: torch.Tensor,
    term_slice: slice,
    signs: tuple[float, ...],
) -> None:
    term = observation[..., term_slice]
    if term.shape[-1] != len(signs):
        raise ValueError(
            f"Symmetry expected observation width {len(signs)}, "
            f"received {term.shape[-1]}"
        )
    term.mul_(
        torch.as_tensor(
            signs,
            dtype=observation.dtype,
            device=observation.device,
        )
    )


def _mirror_height_scan(
    env: "ManagerBasedRLEnv",
    height_scan: torch.Tensor,
) -> torch.Tensor:
    """Reflect the yaw-aligned GridPattern height scan across local Y."""
    scanner = env.scene["height_scanner"]
    pattern = scanner.cfg.pattern_cfg
    resolution = float(pattern.resolution)
    num_x = int(round(float(pattern.size[0]) / resolution)) + 1
    num_y = int(round(float(pattern.size[1]) / resolution)) + 1
    if num_x * num_y != height_scan.shape[-1]:
        raise ValueError(
            "Height-scan shape does not match the configured grid: "
            f"{height_scan.shape[-1]} != {num_y}*{num_x}"
        )
    if pattern.ordering == "xy":
        return (
            height_scan.reshape(*height_scan.shape[:-1], num_y, num_x)
            .flip(dims=[-2])
            .flatten(start_dim=-2)
        )
    if pattern.ordering == "yx":
        return (
            height_scan.reshape(*height_scan.shape[:-1], num_x, num_y)
            .flip(dims=[-1])
            .flatten(start_dim=-2)
        )
    raise ValueError(f"Unsupported height-scan ordering: {pattern.ordering}")


def _mirror_observation_group(
    env: "ManagerBasedRLEnv",
    group: str,
    observation: torch.Tensor,
) -> torch.Tensor:
    mirrored = observation.clone()
    slices = _term_slices(env, group)

    if "base_lin_vel" in slices:
        _multiply_term(mirrored, slices["base_lin_vel"], (1.0, -1.0, 1.0))
    if "base_ang_vel" in slices:
        _multiply_term(mirrored, slices["base_ang_vel"], (-1.0, 1.0, -1.0))
    if "projected_gravity" in slices:
        _multiply_term(mirrored, slices["projected_gravity"], (1.0, -1.0, 1.0))
    if "velocity_commands" in slices:
        _multiply_term(mirrored, slices["velocity_commands"], (1.0, -1.0, -1.0))

    for name in (
        "joint_pos_rel",
        "joint_vel_rel",
        "joint_effort",
        "last_action",
    ):
        if name in slices:
            mirrored[..., slices[name]] = mirror_dropbear_joints(
                mirrored[..., slices[name]]
            )

    # Exchanging the two legs also exchanges their 0.5-cycle phase offsets.
    if "gait_phase" in slices:
        mirrored[..., slices["gait_phase"]].neg_()

    # COM height/vertical-velocity errors and crouch reference channels are
    # invariant under a left-right reflection.
    if "terrain_height_scan" in slices:
        height_slice = slices["terrain_height_scan"]
        mirrored[..., height_slice] = _mirror_height_scan(
            env,
            mirrored[..., height_slice],
        )
    return mirrored


@torch.no_grad()
def compute_symmetric_states(
    env: "ManagerBasedRLEnv",
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Return original and left-right/half-cycle mirrored PPO samples."""
    base_env = env.unwrapped

    if obs is None:
        obs_aug = None
    else:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group in obs.keys():
            if group not in base_env.observation_manager.active_terms:
                continue
            obs_aug[group][:batch_size] = obs[group]
            obs_aug[group][batch_size:] = _mirror_observation_group(
                base_env,
                group,
                obs[group],
            )

    if actions is None:
        actions_aug = None
    else:
        actions_aug = torch.cat(
            (actions, mirror_dropbear_joints(actions)),
            dim=0,
        )
    return obs_aug, actions_aug
