"""Mechanically bounded gait-phase action adapters."""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction


class GaitKneeBlendJointPositionAction(JointPositionAction):
    """Add a bounded symmetric swing-flexion residual to both knee targets.

    The learned policy retains authority over all fourteen actions.  Only the
    two processed knee-position targets receive identical half-cycle-shifted
    flexion residuals after normal action scaling.  Stance targets are left
    untouched, making this a soft guide rather than a trajectory controller.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0.0 <= cfg.guide_strength <= 1.0:
            raise ValueError("Knee guide strength must be within [0, 1]")
        if (
            cfg.period <= 0.0
            or not 0.0 < cfg.stance_threshold < 1.0
            or cfg.reference_speed <= 0.0
            or cfg.swing_bend_offset_at_reference < 0.0
        ):
            raise ValueError("Invalid gait-knee action adapter parameters")

        action_index = {
            name: index for index, name in enumerate(self._joint_names)
        }
        knee_names = [
            "LL_knee_actuator_joint",
            "RL_knee_actuator_joint",
        ]
        missing = set(knee_names) - set(action_index)
        if missing:
            raise ValueError(
                "Gait-knee adapter requires: " + ", ".join(sorted(missing))
            )
        self._knee_action_ids = [action_index[name] for name in knee_names]

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        global_phase = (
            (
                self._env.episode_length_buf.to(self._processed_actions.dtype)
                * self._env.step_dt
            )
            % self.cfg.period
            / self.cfg.period
        ).unsqueeze(1)
        phase_offsets = torch.tensor(
            [0.0, 0.5],
            dtype=self._processed_actions.dtype,
            device=self.device,
        ).unsqueeze(0)
        leg_phase = (global_phase + phase_offsets) % 1.0
        is_swing = leg_phase >= self.cfg.stance_threshold
        swing_progress = torch.clamp(
            (leg_phase - self.cfg.stance_threshold)
            / (1.0 - self.cfg.stance_threshold),
            min=0.0,
            max=1.0,
        )
        swing_profile = torch.sin(torch.pi * swing_progress)

        command = self._env.command_manager.get_command(self.cfg.command_name)
        command_speed = torch.norm(command[:, :2], dim=1, keepdim=True)
        bend_scale = torch.clamp(
            command_speed / self.cfg.reference_speed,
            min=0.0,
            max=1.25,
        )
        original = self._processed_actions[:, self._knee_action_ids]
        # Preserve the inherited policy's load-bearing stance targets.  A
        # blend toward the USD default proved too disruptive because the
        # converged policy's left/right equilibrium targets differ under
        # load.  Add only a small, symmetric swing-flexion residual here; the
        # phase reward remains responsible for learning the corresponding
        # stance extension and touchdown lock.
        swing_residual = (
            self.cfg.guide_strength
            * self.cfg.swing_bend_offset_at_reference
            * bend_scale
            * swing_profile
            * is_swing.float()
        )
        blended = original + swing_residual
        walking = command_speed >= 0.1
        self._processed_actions[:, self._knee_action_ids] = torch.where(
            walking,
            blended,
            original,
        )


class GaitMirrorTransferJointPositionAction(JointPositionAction):
    """Transfer each leg's successful gait component across half a cycle.

    The inherited step-to policy already contains complementary skills: the
    left sagittal chain advances the foot, while the right knee supplies most
    of the useful swing flexion.  A half-period action buffer lets us copy the
    left pitch/ankle targets into the corresponding right swing and the right
    knee target into the corresponding left swing.  Only mid-swing targets
    are blended; liftoff, touchdown, stance, lateral joints, and all upper-body
    balance actions remain under policy control.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if (
            not 0.0 <= cfg.transfer_strength <= 1.0
            or cfg.period <= 0.0
            or not 0.0 < cfg.stance_threshold < 1.0
        ):
            raise ValueError("Invalid gait mirror-transfer parameters")

        action_index = {
            name: index for index, name in enumerate(self._joint_names)
        }
        required = {
            "PG_left_leg_pitch",
            "PG_right_leg_pitch",
            "LL_knee_actuator_joint",
            "RL_knee_actuator_joint",
            "LL_Revolute67",
            "RL_Revolute67",
        }
        missing = required - set(action_index)
        if missing:
            raise ValueError(
                "Gait mirror transfer requires: "
                + ", ".join(sorted(missing))
            )
        self._left_progress_ids = [
            action_index["PG_left_leg_pitch"],
            action_index["LL_Revolute67"],
        ]
        self._right_progress_ids = [
            action_index["PG_right_leg_pitch"],
            action_index["RL_Revolute67"],
        ]
        self._left_knee_id = action_index["LL_knee_actuator_joint"]
        self._right_knee_id = action_index["RL_knee_actuator_joint"]
        self._delay_steps = max(
            1,
            int(round(0.5 * cfg.period / env.step_dt)),
        )
        self._history: torch.Tensor | None = None
        self._history_index = 0
        self._history_age: torch.Tensor | None = None

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        original = self._processed_actions.clone()
        if (
            self._history is None
            or self._history.shape[1:] != original.shape
            or self._history.device != original.device
        ):
            self._history = torch.zeros(
                (self._delay_steps, *original.shape),
                dtype=original.dtype,
                device=original.device,
            )
            self._history_age = torch.zeros(
                original.shape[0],
                dtype=torch.long,
                device=original.device,
            )
            self._history_index = 0

        assert self._history_age is not None
        delayed = self._history[self._history_index]
        valid = self._history_age >= self._delay_steps
        global_phase = (
            (
                self._env.episode_length_buf.to(original.dtype)
                * self._env.step_dt
            )
            % self.cfg.period
            / self.cfg.period
        ).unsqueeze(1)
        phase_offsets = torch.tensor(
            [0.0, 0.5],
            dtype=original.dtype,
            device=original.device,
        ).unsqueeze(0)
        leg_phase = (global_phase + phase_offsets) % 1.0
        is_swing = leg_phase >= self.cfg.stance_threshold
        swing_progress = torch.clamp(
            (leg_phase - self.cfg.stance_threshold)
            / (1.0 - self.cfg.stance_threshold),
            min=0.0,
            max=1.0,
        )
        # Taper to zero at both contact transitions so the inherited policy
        # retains its known-safe stance and touchdown targets.
        transfer_profile = torch.sin(torch.pi * swing_progress)

        command = self._env.command_manager.get_command(self.cfg.command_name)
        walking = torch.norm(command[:, :2], dim=1) >= 0.1
        right_blend = (
            self.cfg.transfer_strength
            * transfer_profile[:, 1]
            * is_swing[:, 1].float()
        )
        left_blend = (
            self.cfg.transfer_strength
            * transfer_profile[:, 0]
            * is_swing[:, 0].float()
        )
        active = valid & walking
        right_blend = right_blend * active.float()
        left_blend = left_blend * active.float()

        for left_id, right_id in zip(
            self._left_progress_ids,
            self._right_progress_ids,
            strict=True,
        ):
            target = delayed[:, left_id]
            current = self._processed_actions[:, right_id]
            self._processed_actions[:, right_id] = (
                current + right_blend * (target - current)
            )
        target_left_knee = delayed[:, self._right_knee_id]
        current_left_knee = self._processed_actions[:, self._left_knee_id]
        self._processed_actions[:, self._left_knee_id] = (
            current_left_knee
            + left_blend * (target_left_knee - current_left_knee)
        )

        self._history[self._history_index].copy_(original)
        self._history_index = (
            self._history_index + 1
        ) % self._delay_steps
        reset = self._env.episode_length_buf <= 1
        self._history_age[reset] = 0
        self._history_age[~reset] = torch.clamp(
            self._history_age[~reset] + 1,
            max=self._delay_steps,
        )
