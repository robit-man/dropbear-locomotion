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
    """Create flat ground with one static box across the forward path.

    The robot spawns at the tile center facing +X.  The box is part of the
    terrain mesh (therefore anchored), rather than a dynamic rigid body that
    can be pushed out of the way.  Difficulty controls only obstacle height;
    location and footprint stay fixed so early learning has a clear task.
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
    obstacle = trimesh.creation.box(
        (cfg.forward_length, cfg.lateral_width, obstacle_height),
        trimesh.transformations.translation_matrix(
            (
                origin[0] + cfg.forward_distance,
                origin[1],
                0.5 * obstacle_height,
            )
        ),
    )
    return [ground, obstacle], origin


@configclass
class ForwardBoxTerrainCfg(SubTerrainBaseCfg):
    """Configuration for a single anchored cross-path box."""

    function = forward_box_terrain
    height_range: tuple[float, float] = MISSING
    forward_distance: float = 1.0
    forward_length: float = 0.30
    lateral_width: float = 1.40
