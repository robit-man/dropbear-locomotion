"""Dropbear-specific termination terms."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .rewards import _t

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def feet_overlap(
    env: "ManagerBasedRLEnv",
    min_distance: float,
    min_lateral_separation: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Terminate anatomically impossible distal-foot overlap or crossing.

    Global articulation self-collision is unsafe for this CAD because several
    internal parts intentionally intersect.  This focused gate applies only to
    the two ordered distal-foot bodies.  Zero thresholds disable the gate.
    """
    if min_distance < 0.0 or min_lateral_separation < 0.0:
        raise ValueError("Foot-overlap termination thresholds cannot be negative")
    if min_distance == 0.0 and min_lateral_separation == 0.0:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos_w = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids, :]
    if foot_pos_w.shape[1] != 2:
        raise ValueError(
            "Foot-overlap termination requires two ordered distal feet"
        )
    left_minus_right_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
    distance = torch.linalg.vector_norm(left_minus_right_w, dim=1)
    left_minus_right_yaw = quat_apply_inverse(
        yaw_quat(_t(asset.data.root_quat_w)),
        left_minus_right_w,
    )
    lateral_separation = left_minus_right_yaw[:, 1]

    overlap = torch.zeros_like(distance, dtype=torch.bool)
    if min_distance > 0.0:
        overlap |= distance < min_distance
    if min_lateral_separation > 0.0:
        overlap |= lateral_separation < min_lateral_separation
    return overlap
