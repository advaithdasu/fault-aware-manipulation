"""Record a video of the whole env grid while a policy runs (one camera above the field of robots).

    python -m study.record --policy runs/t1/control_s0/policy.pt --num-envs 64 --out videos/control_grid.mp4
    python -m study.record --policy runs/t1/control_s0/policy.pt --residual runs/rl/control_s0_r0/ckpt_225.pt ...

--view field looks down over the grid; --view close is lower, on a few arms.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def encode(frames, path, fps):
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        try:
            stream = out.add_stream("libx264", rate=fps)
            stream.options = {"crf": "20", "preset": "medium"}
        except Exception:
            stream = out.add_stream("mpeg4", rate=fps)
            stream.bit_rate = 8_000_000
        stream.width, stream.height, stream.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        for f in frames:
            for pkt in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="Tier 1 checkpoint (policy.pt)")
    ap.add_argument("--residual", help="optional Tier 2 residual checkpoint on top of --policy")
    ap.add_argument("--num-envs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--ticks", type=int, default=None, help="defaults to one full episode")
    ap.add_argument("--view", choices=["field", "close"], default="field")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed relative to real time")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from study import envs

    envs.launch(headless=True, cameras=True, device=a.device)
    import torch

    task = envs.pick_task()
    env = envs.make_env(task, a.num_envs, a.seed, a.device, edit_cfg=envs.dark_floor)
    rate = envs.rates(env)
    N = a.num_envs

    if a.residual:
        from tensordict import TensorDict

        from study.residual import BasePolicy, load_residual

        actor, rl, _ = load_residual(a.residual, device=a.device)
        runner = BasePolicy(a.policy, N, rate["max_steps"], rl["config"]["residual_scale"], device=a.device)

        @torch.no_grad()
        def act(state, cubes):
            obs, base = runner.observe(state, cubes)
            return runner.combine(base, actor(TensorDict({"policy": obs}, batch_size=[N]))).cpu().numpy()
    else:
        from study.policy import ChunkRunner
        from study.train_state import load_policy

        model, sn, an, ck = load_policy(a.policy, device=a.device)
        runner = ChunkRunner(model, sn, an, N, device=a.device, execution=ck["config"].get("execution", "ensemble"),
                             m=ck["config"].get("ensemble_m", 0.01), gripper_index=ck["gripper_index"])

        def act(state, cubes):
            x = np.concatenate([state, cubes], 1) if ck["arch"]["state_dim"] == state.shape[1] + cubes.shape[1] else state
            return runner.act(x)

    env.reset(seed=a.seed)
    centre, side = envs.grid_extent(env)
    # the robots face +x, so look toward -x; the top of the frame must hit the floor inside the grid
    if a.view == "field":
        eye, target = centre + np.array([6.0, 0.0, 6.5]), centre + np.array([-4.0, 0.0, 0.0])
    else:
        eye, target = centre + np.array([3.0, 1.0, 2.4]), centre + np.array([-1.5, -0.5, 0.4])
    pitch = np.arctan2(eye[2] - target[2], np.linalg.norm((eye - target)[:2]))
    top = pitch - np.arctan(20.955 / 24.0 * a.height / a.width / 2)   # top edge of the frame, below horizontal
    reach = eye[2] / np.tan(top) if top > 0 else np.inf
    if reach > side / 2 + np.linalg.norm((eye - centre)[:2]):
        print(f"warning: the view reaches {reach:.0f} m but the grid is {side:.0f} m wide; use more envs")
    camera = envs.FieldCamera(eye, target, a.width, a.height)

    reader = envs.StateReader()
    hold = envs.hold_action(N, a.device)
    for _ in range(envs.SETTLE_TICKS + 1):   # let the renderer catch up with the reset and the camera move
        env.step(hold)
    envs.refresh(env)
    state, cubes = reader.read(env)

    frames = []
    ticks = a.ticks or rate["max_steps"]
    for t in range(ticks):
        action = act(state, cubes)
        _, _, terminated, truncated, _ = env.step(torch.as_tensor(action, device=a.device, dtype=torch.float32))
        f = camera.grab(env)
        if f is not None:
            frames.append(f)
        done = (terminated | truncated).cpu().numpy()
        if done.any():
            ids = np.flatnonzero(done)
            runner.reset(ids)
            reader.reset(ids)
            envs.refresh(env)
        state, cubes = reader.read(env)
        if t % 100 == 0:
            print(f"tick {t}/{ticks}", flush=True)

    out = Path(a.out)
    encode(frames, out, fps=max(1, round(rate["fps"] * a.speed)))
    from PIL import Image

    Image.fromarray(frames[len(frames) // 2]).save(out.with_suffix(".png"))
    print(f"wrote {out} ({len(frames)} frames) and a still at {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
