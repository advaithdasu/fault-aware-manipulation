"""Simulator smoke tests: stepping speed, headless cameras, and one process per GPU.

    python -m study.smoke steps   --envs 1,16,64,256      # S2
    python -m study.smoke cameras --envs 16,64            # S3
    python -m study.smoke two-gpus                        # S4, launches one child per GPU
Each run appends a JSON line to results/phase0/phase0.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("results/phase0/phase0.jsonl")


def record(row):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def steps(n_envs, n_steps, cameras, device):
    from study import envs

    envs.launch(headless=True, cameras=cameras, device=device)
    import numpy as np
    import torch

    task = envs.pick_task(visuomotor=cameras)
    env = envs.make_env(task, n_envs, seed=0, device=device)
    env.reset(seed=0)
    shape = env.unwrapped.action_manager.total_action_dim
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    cams = envs.camera_names(env) if cameras else []
    for _ in range(20):
        env.step(torch.rand(n_envs, shape, device=device) * 0.2 - 0.1)
    t0 = time.time()
    for _ in range(n_steps):
        env.step(torch.rand(n_envs, shape, device=device) * 0.2 - 0.1)
        if cams:
            envs.frames(env, cams)
    dt = time.time() - t0
    row = {
        "rung": "S3" if cameras else "S2", "task": task, "num_envs": n_envs, "steps": n_steps,
        "env_steps_per_s": round(n_envs * n_steps / dt, 1), "policy_steps_per_s": round(n_steps / dt, 2),
        "rates": envs.rates(env), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if device.startswith("cuda"):
        row["peak_torch_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        row["nvidia_smi_memory_used_mb"] = q.strip().splitlines()
    if cams:
        from PIL import Image

        img = envs.frames(env, cams)
        saved = {}
        for k, v in img.items():
            p = OUT.parent / f"{k}_{n_envs}.png"
            Image.fromarray(v[0]).save(p)
            back = np.asarray(Image.open(p))
            saved[k] = {"path": str(p), "mean": float(back.mean()), "std": float(back.std()), "not_black": bool(back.mean() > 5 and back.std() > 2)}
        row["frames"] = saved
    record(row)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["steps", "cameras", "two-gpus"])
    ap.add_argument("--envs", default="1,16,64,256")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    if a.what == "two-gpus":
        procs = []
        t0 = time.time()
        for gpu in ("0", "1"):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMNI_KIT_ACCEPT_EULA": "yes"}
            procs.append(subprocess.Popen([sys.executable, "-m", "study.smoke", "steps", "--envs", "64", "--steps", str(a.steps)], env=env))
        codes = [p.wait() for p in procs]
        record({"rung": "S4", "returncodes": codes, "wall_s": round(time.time() - t0, 1)})
        return

    # Isaac Sim can't start twice in one process, so run each size in a child
    sizes = [int(x) for x in a.envs.split(",")]
    if len(sizes) > 1:
        for n in sizes:
            subprocess.run([sys.executable, "-m", "study.smoke", a.what, "--envs", str(n), "--steps", str(a.steps), "--device", a.device], check=False)
        return
    steps(sizes[0], a.steps, a.what == "cameras", a.device)


if __name__ == "__main__":
    main()
