# Interactive live viewer

`scripts/play_dropbear_live.py` is a rendering/playback adapter around Isaac
Lab's RSL-RL player. Isaac Sim renders RGB on the selected simulation GPU. A
small Tk/Pillow helper in `scripts/dropbear_live_window.py` presents frames on
the desktop and sends user input back to the simulator over line-oriented
standard I/O.

This separation permits an A100 to run simulation and rendering while a small
display-attached GPU presents the window. The title and upper-right HUD query
the actual devices; hardware names are not hard-coded.

## Controls

- Drag the circular lower-left pad for body-frame planar velocity.
- Up is robot-forward (`+vx`).
- Left is robot-left (`+vy`).
- Right is robot-right (`-vy`).
- Down is robot-backward (`-vx`).
- Diagonals combine both axes and are radially clamped.
- Release springs the command to zero.
- Click-drag elsewhere to orbit azimuth/elevation around the robot.
- Resize the desktop window freely; the frame remains aspect-correct and all
  UI anchors follow the new size.

The first pad interaction switches from the command passed on the CLI to
manual joystick mode. Release intentionally keeps manual ownership at zero,
rather than silently restoring the scripted command.

## Simulator geometry

The footprint ghosts and COM trail are USD scene geometry created at playback
time, not pixels painted over the captured frame.

- Blue cuboids mark historical left-foot placements.
- Orange cuboids mark historical right-foot placements.
- Opacity/brightness bins fade old contacts.
- Thin cyan cylinder segments trace the world-space COM path.

Because these are scene objects, they respond correctly to camera orbit and
perspective.

## HUD

The left stack reports command, COM target/actual velocity and height, body
velocity, foot clearance/order, reward, episode horizon, tracking score, and
fall rate. The upper-right stack identifies checkpoint, iteration, simulation
GPU, display GPU, and value loss. The lower-right plot shows raw and
exponentially averaged value-loss history.

## Checkpoint following

Pass `--follow-checkpoints <run-directory>` to adopt new `model_*.pt` files as
training saves them. Adoption occurs only after a file is complete and the
actor state loads successfully.
