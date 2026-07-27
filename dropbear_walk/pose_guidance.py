"""Mechanically constrained pose guidance for Dropbear policy evaluation.

The guidance layer operates in named joint-position space and projects targets
back into the 14-dimensional walking policy action space.  It is intentionally
playback-only: training still receives the unmodified policy actions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch
import warp as wp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


STAND_POSE = {
    "PG_left_leg_pitch": -0.10,
    "PG_left_leg_roll": 0.0,
    "PG_right_leg_pitch": -0.10,
    "PG_right_leg_roll": 0.0,
    "LL_hip_joint": 0.0,
    "RL_hip_joint": 0.0,
    "LL_knee_actuator_joint": 0.30,
    "RL_knee_actuator_joint": 0.30,
    "LL_Revolute67": -0.20,
    "LL_Revolute81": 0.0,
    "RL_Revolute67": -0.20,
    "RL_Revolute81": 0.0,
    "LH_yaw": 0.0,
    "RH_yaw": 0.0,
}

CROUCH_POSE = {
    **STAND_POSE,
    "PG_left_leg_pitch": -0.25,
    "PG_right_leg_pitch": -0.25,
    "LL_knee_actuator_joint": 0.65,
    "RL_knee_actuator_joint": 0.65,
    "LL_Revolute67": -0.42,
    "RL_Revolute67": -0.42,
}


@dataclass(frozen=True)
class SequenceSegment:
    name: str
    duration_s: float


TEST_SEQUENCE = (
    SequenceSegment("stand", 4.0),
    SequenceSegment("walk_arm_swing", 7.0),
    SequenceSegment("crouch", 3.5),
    SequenceSegment("stand_up", 3.5),
    SequenceSegment("walk_arm_swing", 7.0),
)


def _as_torch(value):
    return wp.to_torch(value) if isinstance(value, wp.array) else value


def smoothstep(value: float) -> float:
    """Cubic easing with zero velocity at both ends."""
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


class ConstrainedPoseGuide:
    """Blend semantic poses with policy actions without violating limits."""

    def __init__(self, env: "ManagerBasedRLEnv"):
        self.env = env
        self.robot = env.scene["robot"]
        self.action_term = env.action_manager.get_term("joint_pos")
        self.joint_names = list(self.action_term._joint_names)
        self.name_to_action = {name: index for index, name in enumerate(self.joint_names)}
        self.joint_ids = list(self.action_term._joint_ids)
        self.scale = float(self.action_term._scale)
        self.offset = self.action_term._offset.clone()

        soft_limits = _as_torch(self.robot.data.soft_joint_pos_limits)
        velocity_limits = _as_torch(self.robot.data.soft_joint_vel_limits)
        self.lower = soft_limits[:, self.joint_ids, 0]
        self.upper = soft_limits[:, self.joint_ids, 1]
        self.velocity_limits = velocity_limits[:, self.joint_ids]

        # Human-comfort slew caps are deliberately below the mechanical maxima.
        self.comfort_velocity = torch.full_like(self.velocity_limits, 0.8)
        for shoulder in ("LH_yaw", "RH_yaw"):
            self.comfort_velocity[:, self.name_to_action[shoulder]] = 1.2
        self.max_target_step = (
            torch.minimum(self.velocity_limits, self.comfort_velocity) * float(env.step_dt)
        )

        self.elapsed_s = 0.0
        self.last_target: torch.Tensor | None = None
        self.last_mode: str | None = None

        self.sequence_duration_s = sum(segment.duration_s for segment in TEST_SEQUENCE)
        self.command_term = env.command_manager.get_term("base_velocity")

        print("[POSE GUIDE] Mechanical constraint projection enabled.")
        print(f"[POSE GUIDE] Joint order: {self.joint_names}")
        print(
            "[POSE GUIDE] Sequence: "
            + " -> ".join(f"{segment.name} ({segment.duration_s:g}s)" for segment in TEST_SEQUENCE)
        )

    def _sequence_state(self) -> tuple[str, float]:
        cursor = self.elapsed_s % self.sequence_duration_s
        for segment in TEST_SEQUENCE:
            if cursor < segment.duration_s:
                return segment.name, cursor / segment.duration_s
            cursor -= segment.duration_s
        return TEST_SEQUENCE[-1].name, 1.0

    def _pose_tensor(self, pose: dict[str, float]) -> torch.Tensor:
        target = self.offset.clone()
        for name, value in pose.items():
            index = self.name_to_action.get(name)
            if index is not None:
                target[:, index] = value
        return target

    def _set_velocity_command(self, x: float, y: float = 0.0, yaw: float = 0.0) -> None:
        self.command_term.vel_command_b[:, 0] = x
        self.command_term.vel_command_b[:, 1] = y
        self.command_term.vel_command_b[:, 2] = yaw

    def apply(self, policy_action: torch.Tensor) -> torch.Tensor:
        """Return a constrained policy/pose blend for the current sequence step."""
        mode, progress = self._sequence_state()
        if mode != self.last_mode:
            print(f"[POSE GUIDE] Mode: {mode}")
            self.last_mode = mode

        guided = policy_action.clone()
        mask = torch.zeros_like(guided, dtype=torch.bool)

        if mode == "stand":
            desired_target = self._pose_tensor(STAND_POSE)
            mask[:] = True
            self._set_velocity_command(0.0)
        elif mode == "crouch":
            alpha = smoothstep(progress)
            stand = self._pose_tensor(STAND_POSE)
            crouch = self._pose_tensor(CROUCH_POSE)
            desired_target = torch.lerp(stand, crouch, alpha)
            mask[:] = True
            self._set_velocity_command(0.0)
        elif mode == "stand_up":
            alpha = smoothstep(progress)
            stand = self._pose_tensor(STAND_POSE)
            crouch = self._pose_tensor(CROUCH_POSE)
            desired_target = torch.lerp(crouch, stand, alpha)
            mask[:] = True
            self._set_velocity_command(0.0)
        else:
            # Let the learned policy own the legs. Guide only the shoulder-yaw
            # pair with a natural anti-phase swing tied to the 0.6 s gait clock.
            desired_target = self.offset + self.scale * guided
            gait_phase = math.sin(2.0 * math.pi * self.elapsed_s / 0.6)
            left_index = self.name_to_action["LH_yaw"]
            right_index = self.name_to_action["RH_yaw"]
            # The USD shoulder axes are mirrored (LH -Y, RH +Y), so equal
            # signed joint offsets yield reciprocal physical arm motion.
            desired_target[:, left_index] = 0.22 * gait_phase
            desired_target[:, right_index] = 0.22 * gait_phase
            mask[:, left_index] = True
            mask[:, right_index] = True
            self._set_velocity_command(0.12)

        # Convert all actions to joint targets and keep even the unmodified
        # policy output inside the model's 90%-softened position bounds.
        policy_target = self.offset + self.scale * guided
        desired_target = torch.where(mask, desired_target, policy_target)
        desired_target = torch.clamp(desired_target, min=self.lower, max=self.upper)

        # Rate-limit only guided joints. The learned balance controller remains
        # responsive on every other joint.
        if self.last_target is None:
            self.last_target = policy_target.clone()
        delta = torch.clamp(
            desired_target - self.last_target,
            min=-self.max_target_step,
            max=self.max_target_step,
        )
        limited_target = torch.where(mask, self.last_target + delta, desired_target)
        limited_target = torch.clamp(limited_target, min=self.lower, max=self.upper)
        self.last_target = limited_target.detach().clone()

        constrained_action = (limited_target - self.offset) / self.scale
        self.elapsed_s += float(self.env.step_dt)
        return constrained_action
