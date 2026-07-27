# Changelog

## v0.1.0 — 2026-07-27

First public checkpoint release.

- Released the Stage 46 RSL-RL checkpoint at iteration 8745.
- Added COM velocity/height references and direct planar velocity commands.
- Added natural arm-swing shaping and counterweight suppression.
- Added inter-foot distance, lateral-order, approach, and touchdown shaping.
- Added mechanically constrained stand/crouch/stand-up pose guidance.
- Added deterministic evaluation with foot-clearance and cardinal-motion metrics.
- Added a hardware-aware, resizable live viewer with:
  - analog robot-velocity joystick;
  - click-drag orbit camera;
  - world-space fading footprints and COM trail;
  - stacked motion telemetry and checkpoint/loss history;
  - separate simulation-GPU and display-GPU reporting.
- Exported the actor as RSL-RL, TorchScript, and ONNX artifacts.
