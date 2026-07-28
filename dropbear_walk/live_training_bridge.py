"""Low-overhead state bridge from headless training to the live viewer.

The trainer publishes one real vectorized environment after every policy step.
The separate rendering process reads the atomic JSON snapshot and mirrors that
environment without adding a camera or renderer to the training process.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1


def read_training_snapshot(path: Path) -> dict[str, Any] | None:
    """Read a complete snapshot, returning ``None`` during startup/removal."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    if payload.get("schema") != SCHEMA_VERSION:
        return None
    return payload


class LiveTrainingStateExporter:
    """Gym-compatible wrapper that publishes one actual training environment."""

    def __init__(
        self,
        env: Any,
        state_path: Path,
        source_env: int | None = None,
    ):
        # Imports stay here because this wrapper is constructed only after
        # Isaac Sim has launched.
        import gymnasium as gym
        import torch
        import warp as wp

        if not isinstance(env, gym.Env):
            raise TypeError(f"Expected a Gym environment, got {type(env)!r}")
        self.env = env
        self._torch_module = torch
        self._warp_module = wp
        self._state_path = state_path.expanduser().resolve()
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._temporary_path = self._state_path.with_name(
            f".{self._state_path.name}.{os.getpid()}.tmp"
        )
        self._sequence = 0
        self._policy_step = 0
        self._started_at = time.time()

        unwrapped = self.env.unwrapped
        num_envs = int(unwrapped.num_envs)
        if source_env is None:
            # With the current 35/65 flat/obstacle column allocation, the
            # midpoint is an obstacle environment. It is also far enough from
            # boundary columns to remain robust to modest mix changes.
            source_env = num_envs // 2
        if not 0 <= source_env < num_envs:
            raise ValueError(
                f"Live preview env {source_env} is outside [0, {num_envs})"
            )
        self._source_env = int(source_env)
        self._static_domain = self._read_static_domain()
        self._write_snapshot()
        print(
            "[TRAIN LIVE] Publishing actual environment "
            f"{self._source_env}/{num_envs - 1} to {self._state_path}"
        )

    @property
    def unwrapped(self) -> Any:
        return self.env.unwrapped

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def _torch(self, value: Any) -> Any:
        if isinstance(value, self._warp_module.array):
            return self._warp_module.to_torch(value)
        return value

    @staticmethod
    def _row(value: Any, index: int) -> list[float]:
        return (
            value[index]
            .detach()
            .to(device="cpu", dtype=value.dtype)
            .numpy()
            .astype(float)
            .tolist()
        )

    def _read_static_domain(self) -> dict[str, float | None]:
        robot = self.env.unwrapped.scene["robot"]
        source = self._source_env
        domain: dict[str, float | None] = {
            "total_mass_kg": None,
            "static_friction_mean": None,
            "dynamic_friction_mean": None,
            "restitution_mean": None,
        }
        try:
            masses = self._torch(robot.data.body_mass)
            domain["total_mass_kg"] = float(masses[source].sum())
        except (AttributeError, IndexError, RuntimeError, TypeError):
            pass
        try:
            materials = self._torch(robot.root_view.get_material_properties())
            material = materials[source]
            domain["static_friction_mean"] = float(material[..., 0].mean())
            domain["dynamic_friction_mean"] = float(material[..., 1].mean())
            domain["restitution_mean"] = float(material[..., 2].mean())
        except (AttributeError, IndexError, RuntimeError, TypeError):
            pass
        return domain

    def _terrain_state(self) -> tuple[int | None, int | None, str]:
        terrain = self.env.unwrapped.scene.terrain
        if (
            terrain is None
            or terrain.terrain_origins is None
            or not hasattr(terrain, "terrain_levels")
            or not hasattr(terrain, "terrain_types")
        ):
            return None, None, "plane"
        source = self._source_env
        level = int(terrain.terrain_levels[source])
        terrain_type = int(terrain.terrain_types[source])
        label = f"type_{terrain_type}"
        generator = terrain.cfg.terrain_generator
        if generator is not None and generator.sub_terrains:
            names = list(generator.sub_terrains)
            proportions = [
                float(generator.sub_terrains[name].proportion) for name in names
            ]
            total = max(sum(proportions), 1.0e-12)
            fraction = (terrain_type + 0.001) / int(generator.num_cols)
            cumulative = 0.0
            for name, proportion in zip(names, proportions, strict=True):
                cumulative += proportion / total
                if fraction < cumulative:
                    label = name
                    break
        return level, terrain_type, label

    def _write_snapshot(self) -> None:
        unwrapped = self.env.unwrapped
        robot = unwrapped.scene["robot"]
        source = self._source_env
        origin = unwrapped.scene.env_origins[source]
        root_pos = self._torch(robot.data.root_pos_w)
        root_quat = self._torch(robot.data.root_quat_w)
        root_lin_vel = self._torch(robot.data.root_lin_vel_w)
        root_ang_vel = self._torch(robot.data.root_ang_vel_w)
        joint_pos = self._torch(robot.data.joint_pos)
        joint_vel = self._torch(robot.data.joint_vel)
        command_term = unwrapped.command_manager.get_term("base_velocity")
        command = command_term.command
        if hasattr(command_term, "vel_command_b"):
            command = command_term.vel_command_b
        command = self._torch(command)
        terrain_level, terrain_type, terrain_label = self._terrain_state()

        self._sequence += 1
        payload: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "sequence": self._sequence,
            "source_pid": os.getpid(),
            "source_wall_time": time.time(),
            "source_uptime_s": time.time() - self._started_at,
            "source_env": source,
            "policy_step": self._policy_step,
            "sim_time_s": self._policy_step * float(unwrapped.step_dt),
            "episode_step": int(unwrapped.episode_length_buf[source]),
            "episode_length_s": (
                int(unwrapped.episode_length_buf[source])
                * float(unwrapped.step_dt)
            ),
            "root_position_local": self._row(
                root_pos - unwrapped.scene.env_origins, source
            ),
            "root_quaternion_xyzw": self._row(root_quat, source),
            "root_linear_velocity_world": self._row(root_lin_vel, source),
            "root_angular_velocity_world": self._row(root_ang_vel, source),
            "joint_names": list(robot.joint_names),
            "joint_position": self._row(joint_pos, source),
            "joint_velocity": self._row(joint_vel, source),
            "command": self._row(command, source)[:3],
            "terrain": {
                "level": terrain_level,
                "type": terrain_type,
                "label": terrain_label,
                "origin_world": [
                    float(value) for value in origin.detach().cpu().tolist()
                ],
            },
            "domain_randomization": self._static_domain,
        }
        serialized = json.dumps(
            payload,
            separators=(",", ":"),
            allow_nan=False,
        )
        self._temporary_path.write_text(serialized, encoding="utf-8")
        os.replace(self._temporary_path, self._state_path)

    def reset(self, **kwargs: Any) -> Any:
        result = self.env.reset(**kwargs)
        self._write_snapshot()
        return result

    def step(self, action: Any) -> Any:
        result = self.env.step(action)
        self._policy_step += 1
        self._write_snapshot()
        return result

    def close(self) -> None:
        try:
            self._state_path.unlink(missing_ok=True)
            self._temporary_path.unlink(missing_ok=True)
        finally:
            self.env.close()
