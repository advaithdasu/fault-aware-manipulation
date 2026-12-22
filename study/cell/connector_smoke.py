"""Scripted insertions of the connector, to check the parts before training on them.

    python -m study.cell.connector_smoke --out runs/connector_smoke

Half the envs line the plug up and push it home. The other half are 10 degrees off in yaw and should
stop on the shroud. Prints the plug's state every few ticks and saves some stills.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/connector_smoke")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=140)
    a = ap.parse_args()

    from study import envs

    envs.launch(headless=True, cameras=True, device=a.device)
    import torch
    from PIL import Image

    from study.cell.env import CONNECTOR, _yaw_of, make

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = make("connector", a.num_envs, seed=0, device=a.device)
    u = env.unwrapped
    env.reset()
    n = u.num_envs
    h = CONNECTOR["header_height"]
    grip_drop = CONNECTOR["plug_height"] - u.cfg_task.robot_cfg.franka_fingerpad_length   # fingertip to plug face

    from isaaclab.utils.math import quat_apply

    z = torch.zeros(n, 3, device=u.device)
    z[:, 2] = 1.0
    up = quat_apply(u.held_quat, z)[:, 2]
    dz, xy, yaw = u.plug_offset()
    print(f"plug z axis . world up: {up.cpu().numpy().round(3)}")
    print(f"start: dz mm {(dz * 1e3).cpu().numpy().round(1)}  xy mm {(xy * 1e3).cpu().numpy().round(1)}  "
          f"yaw err deg {np.degrees(yaw.cpu().numpy()).round(1)}")

    cams = {}
    for k in (0, 1):
        tip = (u.fixed_pos[k] + u.scene.env_origins[k]).cpu().numpy() + np.array([0, 0, 0.02])
        origin = u.scene.env_origins[k].cpu().numpy()
        cams[(k, "close")] = envs.FieldCamera(tip + np.array([0.14, -0.14, 0.08]), tip, 640, 480)
        wt = origin + np.array([0.36, 0.0, 0.32])
        cams[(k, "wide")] = envs.FieldCamera(wt + np.array([1.25, -1.55, 0.6]), wt, 960, 540)
    for _ in range(3):
        for c in cams.values():
            c.grab(env)

    off = torch.zeros(n, device=u.device)
    off[1::2] = np.radians(10.0)     # odd envs: misaligned on purpose
    act = torch.zeros(n, 7, device=u.device)
    act[:, 6] = -1.0
    with torch.inference_mode():
        for t in range(a.steps):
            dz, xy, yaw = u.plug_offset()
            grip_yaw = _yaw_of(u.fingertip_midpoint_quat)
            target_yaw = grip_yaw - yaw + off
            target_yaw = torch.remainder(target_yaw + torch.pi, 2 * torch.pi) - torch.pi
            target_yaw = torch.where(target_yaw > torch.pi / 2, target_yaw - torch.pi, target_yaw)
            act[:, 5] = 2 * (target_yaw + torch.pi) / (1.5 * torch.pi) - 1
            # hover, then push down; the command overshoots to get past FORGE's dead zone
            face = h + 0.005 if t < 22 else max(h + 0.005 - 0.0006 * (t - 22), -0.015)
            frame = u.fixed_pos_obs_frame + u.init_fixed_pos_obs_noise
            target = u.fixed_pos.clone()
            target[:, :2] -= (u.held_pos - u.fingertip_midpoint_pos)[:, :2]
            target[:, 2] += face + grip_drop
            act[:, 0:3] = ((target - frame) / 0.05).clamp(-1, 1)
            env.step(act.clone())
            if t % 10 == 0 or t == a.steps - 1:
                f = torch.linalg.norm(u.force_sensor_smooth[:, 0:3], dim=1)
                print(f"t {t:3d}  dz mm {(dz * 1e3).cpu().numpy().round(1)}  yaw {np.degrees(yaw.cpu().numpy()).round(1)}  "
                      f"latched {u.latched.int().cpu().numpy()}  latch N {u.latch_force.cpu().numpy().round(1)}  "
                      f"wrist N {f.cpu().numpy().round(1)}", flush=True)
            if t in (0, 30, 50, a.steps - 1):
                for (k, view), c in cams.items():
                    img = c.grab(env)
                    if img is not None:
                        Image.fromarray(img).save(out / f"env{k}_{view}_t{t:03d}.png")
    ok = u._get_curr_successes(u.cfg_task.success_threshold, False)
    print("seated:", ok.int().cpu().numpy(), " latched:", u.latched.int().cpu().numpy())


if __name__ == "__main__":
    main()
