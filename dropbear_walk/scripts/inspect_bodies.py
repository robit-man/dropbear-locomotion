# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""One-shot utility: load the Dropbear articulation and dump every body name +
joint name + joint type. Use this to verify/adjust the body-name regexes in
`isaaclab_asset/dropbear.py` (TORSO_BODY, FOOT_BODIES_REGEX, etc.).

Run via Isaac Lab's Python launcher:

    P:\\IsaacLab\\IsaacLab\\isaaclab.bat -p source\\extensions\\dropbear_walk\\scripts\\inspect_bodies.py

(or `./isaaclab.sh -p` on Linux/Brev).
"""
from __future__ import annotations

import argparse
import os
import sys

# Allow running this script before `pip install -e .` by putting the extension
# root (the parent of `scripts/`) on sys.path so `import dropbear_walk` resolves.
_EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXT_PARENT = os.path.dirname(_EXT_ROOT)
if _EXT_PARENT not in sys.path:
    sys.path.insert(0, _EXT_PARENT)

from isaaclab.app import AppLauncher

# parse CLI before launching the sim app (required pattern for Isaac Lab scripts)
parser = argparse.ArgumentParser(description="Dump Dropbear body and joint names.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- the rest can only be imported after the sim app is running ---

import isaaclab.sim as sim_utils  # noqa: E402
import warp as wp  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane  # noqa: E402

from dropbear_walk.isaaclab_asset.dropbear import DROPBEAR_CFG  # noqa: E402


def main() -> None:
    sim_cfg = sim_utils.SimulationCfg(dt=0.005)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 1.0])

    spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

    robot_cfg = DROPBEAR_CFG.replace(prim_path="/World/Robot")
    robot = Articulation(robot_cfg)

    sim.reset()

    print("\n" + "=" * 70)
    print(f"Dropbear articulation introspection")
    print("=" * 70)
    print(f"nbody  = {robot.num_bodies}")
    print(f"njoint = {robot.num_joints}")

    print(f"\n--- bodies (index : name) ---")
    for i, name in enumerate(robot.body_names):
        print(f"  [{i:3d}]  {name}")

    print(f"\n--- joints (index : name : type) ---")
    # joint types from articulation data; 0=revolute, 1=prismatic, 2=spherical, 3=fixed
    jt = robot.data.joint_names
    for i, name in enumerate(jt):
        print(f"  [{i:3d}]  {name}")

    # --- Body Z-positions at spawn ----------------------------------
    # Critical for debugging "robot is flying" / pelvis-vs-feet geometry.
    # body_pos_w is shape (num_envs, num_bodies, 3) in world frame.
    print(f"\n--- body Z-positions at spawn (sorted ascending) ---")
    # Isaac Lab 3's PhysX backend exposes asset state as Warp arrays. A
    # single, non-regex articulation may omit the leading environment axis,
    # so normalize both (num_bodies, 3) and (num_envs, num_bodies, 3).
    pos = wp.to_torch(robot.data.body_pos_w)
    if pos.ndim == 3:
        pos = pos[0]
    elif pos.ndim != 2:
        raise RuntimeError(f"Unexpected body_pos_w shape: {tuple(pos.shape)}")
    name_z = sorted(zip(robot.body_names, pos[:, 2].tolist()), key=lambda t: t[1])
    print(f"  {'body name':<50} {'z (m)':>8}")
    for n, z in name_z:
        print(f"  {n:<50} {z:>8.4f}")
    print(f"\n--- summary ---")
    z_min = min(z for _, z in name_z)
    z_max = max(z for _, z in name_z)
    print(f"  lowest body : {z_min:.4f} m")
    print(f"  highest body: {z_max:.4f} m")
    print(f"  ground (z=0) clearance of lowest body: {z_min:+.4f} m  "
          f"({'BELOW ground' if z_min < 0 else 'ABOVE ground' if z_min > 1e-3 else 'on ground'})")

    # Highlight bodies whose names match our current regexes — this tells the
    # user if `TORSO_BODY` and `FOOT_BODIES_REGEX` are correct before training.
    from dropbear_walk.isaaclab_asset.dropbear import TORSO_BODY, FOOT_BODIES_REGEX

    print(f"\n--- matches for TORSO_BODY = {TORSO_BODY!r} ---")
    torso_matches = [n for n in robot.body_names if n == TORSO_BODY]
    for n in torso_matches:
        print(f"  [OK]  {n}")
    if not torso_matches:
        print(f"  [!!]  NO MATCH. Update TORSO_BODY in "
              f"isaaclab_asset/dropbear.py. Candidates (contain 'torso' or 'humanoid'):")
        for n in robot.body_names:
            if "torso" in n.lower() or "humanoid" in n.lower() or "body" in n.lower():
                print(f"         -> {n}")

    print(f"\n--- matches for FOOT_BODIES_REGEX = r'{FOOT_BODIES_REGEX}' ---")
    import re
    pat = re.compile(FOOT_BODIES_REGEX)
    foot_matches = [n for n in robot.body_names if pat.fullmatch(n)]
    for n in foot_matches:
        print(f"  [OK]  {n}")
    if not foot_matches:
        print(f"  [!!]  NO MATCH. Update FOOT_BODIES_REGEX. "
              f"Candidates (contain 'foot', 'ankle', 'skateboard', 'bearing'):")
        for n in robot.body_names:
            lo = n.lower()
            if any(k in lo for k in ("foot", "ankle", "skateboard", "bearing", "toe")):
                print(f"         -> {n}")

    simulation_app.close()


if __name__ == "__main__":
    main()
