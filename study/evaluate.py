"""Evaluate a trained policy in the clean simulator.

Same seed and env count every time, so env i starts from the same cube layout for every model. Only
each env's first episode counts.

    python -m study.evaluate --policy runs/t1/D1_1_f1_s0/policy.pt --out results/eval/t1/D1_1_f1_s0.json
    python -m study.evaluate --policy runs/t1/D1_1_f1_s0/policy.pt --residual runs/rl/D1_1_f1_s0_r0/ckpt_100.pt \
        --out results/eval/rl/D1_1_f1_s0_r0_u100.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml


def run(args):
    from study import envs

    envs.launch(headless=True, cameras=False, device=args.device)
    import torch

    from study.provenance import provenance

    task = args.task or envs.pick_task()
    env = envs.make_env(task, args.num_envs, args.seed, args.device)
    rate = envs.rates(env)
    N = args.num_envs

    if args.residual:
        from tensordict import TensorDict

        from study.residual import BasePolicy, load_residual

        actor, rl, ck = load_residual(args.residual, device=args.device)
        runner = BasePolicy(args.policy, N, rate["max_steps"], rl["config"]["residual_scale"], device=args.device)
        meta = {"policy": str(args.policy), "residual": str(args.residual), "rl_seed": rl["seed"],
                "updates": ck["updates"], "env_steps": ck["env_steps"],
                "config_hash": hashlib.sha1(json.dumps(rl["config"], sort_keys=True).encode()).hexdigest()[:12]}

        @torch.no_grad()
        def policy_step(state, cubes):
            obs, base_action = runner.observe(state, cubes)
            residual = actor(TensorDict({"policy": obs}, batch_size=[N]))
            return runner.combine(base_action, residual).cpu().numpy()
    else:
        from study.policy import ChunkRunner
        from study.train_state import load_policy

        model, sn, an, ck = load_policy(args.policy, device=args.device)
        tcfg = ck["config"]
        runner = ChunkRunner(model, sn, an, N, device=args.device, execution=tcfg.get("execution", "ensemble"),
                             m=tcfg.get("ensemble_m", 0.01), gripper_index=ck["gripper_index"])
        meta = {"policy": str(args.policy), "train_data": ck.get("data"), "train_seed": ck.get("seed"),
                "config_hash": hashlib.sha1(json.dumps(tcfg, sort_keys=True).encode()).hexdigest()[:12]}

        def policy_step(state, cubes):
            x = np.concatenate([state, cubes], 1) if ck["arch"]["state_dim"] == state.shape[1] + cubes.shape[1] else state
            return runner.act(x)

    reader = envs.StateReader()

    env.reset(seed=args.seed)
    envs.refresh(env)
    reader.reset()
    state, cubes = reader.read(env)
    init_hash = [hashlib.sha1(np.round(cubes[i], 4).tobytes()).hexdigest()[:12] for i in range(N)]
    start_z = cubes.reshape(N, 3, 7)[:, :, 2].copy()

    done_first = np.zeros(N, bool)
    success = np.zeros(N, bool)
    length = np.zeros(N, int)
    max_lift = np.zeros(N)
    steps = 0
    t0 = time.time()
    while not done_first.all() and steps < rate["max_steps"] + 5:
        action = policy_step(state, cubes)
        _, _, terminated, truncated, _ = env.step(torch.as_tensor(action, device=args.device, dtype=torch.float32))
        ok = envs.success(env).cpu().numpy()
        done = (terminated | truncated).cpu().numpy()
        steps += 1
        live = ~done_first
        z = cubes.reshape(N, 3, 7)[:, :, 2]
        max_lift[live] = np.maximum(max_lift[live], (z - start_z)[live, 1:].max(1))
        newly = done & live
        success[newly] = ok[newly]
        length[newly] = steps
        done_first |= done
        if done.any():
            ids = np.flatnonzero(done)
            runner.reset(ids)
            reader.reset(ids)
            envs.refresh(env)
        state, cubes = reader.read(env)

    failure = np.where(success, "success", np.where(max_lift < 0.02, "no_lift", "dropped_or_misplaced"))
    out = {
        **meta,
        "task": task,
        "rates": rate,
        "eval_seed": args.seed,
        "num_envs": N,
        "success": success.astype(int).tolist(),
        "length": length.tolist(),
        "failure": failure.tolist(),
        "init_hash": init_hash,
        "success_rate": float(success.mean()),
        "elapsed_s": round(time.time() - t0, 1),
        "provenance": provenance(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"{meta['policy']}: success {out['success_rate']:.3f} over {N} rollouts")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="Tier 1 checkpoint (policy.pt)")
    ap.add_argument("--residual", help="Tier 2 residual checkpoint (runs/rl/<run>/ckpt_<updates>.pt) on top of --policy")
    ap.add_argument("--task")
    ap.add_argument("--num-envs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=None, help="defaults to eval_seed in configs/grid.yaml")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.seed is None:
        a.seed = yaml.safe_load(Path("configs/grid.yaml").read_text())["eval_seed"]
    run(a)


if __name__ == "__main__":
    main()
