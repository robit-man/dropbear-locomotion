"""Task-specific anchored obstacles for Dropbear locomotion curricula."""
from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    import numpy as np
    import trimesh


def forward_box_terrain(
    difficulty: float,
    cfg: "ForwardBoxTerrainCfg",
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Create flat ground with one static box across an approach path.

    The robot spawns at the tile center facing +X. ``approach_direction``
    chooses the side and orientation of the anchored obstacle so command and
    terrain samplers can pair forward, backward, lateral, and turning tasks.
    Difficulty controls only obstacle height.
    """
    # Terrain generation runs after SimulationApp has started.  Keeping these
    # imports local avoids starting SciPy/OpenBLAS worker threads during Kit's
    # fork-based platform probe.
    import numpy as np
    import trimesh

    obstacle_height = cfg.height_range[0] + difficulty * (
        cfg.height_range[1] - cfg.height_range[0]
    )
    origin = np.asarray(
        [0.5 * cfg.size[0], 0.5 * cfg.size[1], 0.0],
        dtype=np.float64,
    )

    ground_depth = 1.0
    ground = trimesh.creation.box(
        (cfg.size[0], cfg.size[1], ground_depth),
        trimesh.transformations.translation_matrix(
            (origin[0], origin[1], -0.5 * ground_depth)
        ),
    )
    direction_angles = {
        "forward": 0.0,
        "backward": np.pi,
        "left": 0.5 * np.pi,
        "right": -0.5 * np.pi,
        "turn_left": cfg.turn_angle_rad,
        "turn_right": -cfg.turn_angle_rad,
    }
    try:
        approach_angle = float(direction_angles[cfg.approach_direction])
    except KeyError as exc:
        raise ValueError(
            "approach_direction must be forward, backward, left, right, "
            "turn_left, or turn_right"
        ) from exc
    obstacle_center = (
        origin[0] + cfg.forward_distance * np.cos(approach_angle),
        origin[1] + cfg.forward_distance * np.sin(approach_angle),
        0.5 * obstacle_height,
    )
    obstacle_transform = trimesh.transformations.rotation_matrix(
        approach_angle,
        (0.0, 0.0, 1.0),
    )
    obstacle_transform[:3, 3] = obstacle_center
    obstacle = trimesh.creation.box(
        (cfg.forward_length, cfg.lateral_width, obstacle_height),
        obstacle_transform,
    )
    return [ground, obstacle], origin


@configclass
class ForwardBoxTerrainCfg(SubTerrainBaseCfg):
    """Configuration for one anchored box perpendicular to an approach path."""

    function = forward_box_terrain
    height_range: tuple[float, float] = MISSING
    approach_direction: str = "forward"
    forward_distance: float = 1.0
    forward_length: float = 0.30
    lateral_width: float = 1.40
    turn_angle_rad: float = 0.50
