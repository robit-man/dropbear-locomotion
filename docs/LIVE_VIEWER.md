# Interactive live viewer

![TRAIN LIVE domain-randomization mode](../media/dropbear_train_live_domain_randomization.png)

`scripts/play_dropbear_live.py` is a rendering/playback adapter around Isaac
Lab's RSL-RL player. Isaac Sim renders RGB on the selected simulation GPU. A
small Tk/Pillow helper in `scripts/dropbear_live_window.py` presents frames on
the desktop and sends user input back to the simulator over line-oriented
standard I/O.

This separation permits an A100 to run simulation and rendering while a small
display-attached GPU presents the window. The title and upper-right HUD query
the actual devices; hardware names are not hard-coded.

## Controls

- Drag the circular lower-left pad for body-frame planar velocity, up to
  1.0 m/s by default.
- Up is robot-forward (`+vx`).
- Left is robot-left (`+vy`).
- Right is robot-right (`-vy`).
- Down is robot-backward (`-vx`).
- Diagonals combine both axes and are radially clamped.
- Near the rim, the left/right 90-degree sectors progressively add yaw toward
  that side while preserving lateral translation. The forward/back
  90-degree sectors remain straight, forming a cross-shaped drive/turn map.
- Release springs the command to zero.
- Use the rectangular button to the right of the pad to switch between
  `MANUAL CONTROL` and `TRAIN LIVE`.
- Click-drag elsewhere to orbit azimuth/elevation around the robot.
- Resize the desktop window freely; the frame remains aspect-correct and all
  UI anchors follow the new size.

The first pad interaction switches from the command passed on the CLI to
manual joystick mode. Release intentionally keeps manual ownership at zero,
rather than silently restoring the scripted command.

## Live training passthrough

The `TRAIN LIVE` button displays a real environment sampled from the active
vectorized trainer. It is not a rollout made independently from the newest
checkpoint. The trainer publishes the sampled environment's root pose, all
joint positions and velocities, command, terrain type/level, episode clock,
randomized mass, and randomized contact material:

```bash
python -u scripts/train_dropbear.py \
  ... \
  --live-preview-state /tmp/dropbear_training_live.json
```

Connect the rendering process to the same atomic state file:

```bash
python -u scripts/play_dropbear_live.py \
  ... \
  --training-live-state /tmp/dropbear_training_live.json
```

The trainer remains headless. State publication copies only one environment
and adds no camera or rendering work to the training GPU. The separate viewer
mirrors the selected terrain tile and articulation on its render GPU.
Successive trainer samples are interpolated for a smooth display because one
environment in a large vectorized training batch advances more slowly than
wall-clock real time.

Manual state is saved when entering `TRAIN LIVE` and restored when returning
to `MANUAL CONTROL`. Camera orbit remains available in both modes; the
joystick is dimmed and ignored during passthrough. The left HUD identifies the
source environment, sample age, terrain and difficulty level, randomized
total mass, and static/dynamic friction.

The optional `--live-preview-env <index>` trainer flag selects a particular
source environment. Without it, the bridge selects the midpoint environment,
which lies in the obstacle portion of the current 35/65 flat/box terrain mix.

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
GPU, display GPU, measured simulation/wall-time ratio, presentation rate, and
value loss. The lower-right plot shows raw and exponentially averaged
value-loss history.

## Rendering path

The viewer uses native 960×540 A100 renders at the 50 Hz policy cadence. It
does not synthesize or tile intermediate frames. Physics remains at 200 Hz,
policy and input remain at 50 Hz, and the GT 1030 only presents the completed
RGB texture and desktop controls.

## Checkpoint following

Pass `--follow-checkpoints <run-directory>` to adopt new `model_*.pt` files as
training saves them. Adoption occurs only after a file is complete and the
actor state loads successfully.
