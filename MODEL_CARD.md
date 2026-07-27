---
license: cc-by-nc-sa-4.0
library_name: rsl-rl
tags:
  - reinforcement-learning
  - robotics
  - humanoid
  - isaac-lab
  - rsl-rl
  - locomotion
  - pytorch
  - onnx
pipeline_tag: reinforcement-learning
---

# Dropbear Locomotion v0.1.0

RSL-RL PPO checkpoint and deployment exports for COM-guided Dropbear humanoid
locomotion in NVIDIA Isaac Lab.

![Interactive +0.20 m/s robot-left playback](media/dropbear_live_left_020.gif)

## Results

The frozen `model_8745.pt` completed 128 deterministic 20-second cardinal
trials at 0.20 m/s with zero falls:

| Direction | Trials | Mean achieved COM velocity | Mean error |
|---|---:|---:|---:|
| Forward | 32 | `(+0.209, +0.014)` m/s | 0.094 m/s |
| Backward | 32 | `(-0.148, +0.005)` m/s | 0.119 m/s |
| Left | 32 | `(+0.038, +0.163)` m/s | 0.097 m/s |
| Right | 32 | `(+0.004, -0.119)` m/s | 0.149 m/s |

Conditions: plane, no pushes, nominal policy-joint reset, 1,000 policy steps,
strict foot diagnostics at 0.16 m center distance and 0.10 m anatomical
lateral separation. Machine-readable reports are in `evaluation/`.

## Files

- `checkpoints/dropbear_locomotion_v0.1.0/model_8745.pt`: full checkpoint.
- `checkpoints/dropbear_locomotion_v0.1.0/policy.pt`: TorchScript actor.
- `checkpoints/dropbear_locomotion_v0.1.0/policy.onnx` plus `.onnx.data`: ONNX actor.
- `checkpoints/dropbear_locomotion_v0.1.0/warm_start_model_8666.pt`: parent checkpoint.
- `dropbear_walk/isaaclab_asset/dropbear.usd`: robot USD.
- `configs/release_v0.1.0/`: resolved training configuration.

The actor consumes 58 values and emits 14 normalized joint-position actions at
50 Hz. See `docs/CHECKPOINTS.md` before integrating an export.

## Intended use and limitations

This release is intended for simulation research, reproducibility, continued
policy training, and deployment-tooling development. It is not a physical
robot safety controller. Rough terrain, pushes, speeds above 0.20 m/s,
crouched locomotion, and floor recovery are outside the validated boundary.

Source and full documentation:
https://github.com/robit-man/dropbear-locomotion
