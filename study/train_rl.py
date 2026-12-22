"""Tier 2: train a PPO residual on a frozen Tier 1 policy in the clean simulator.

    python -m study.train_rl --base runs/t1/D1_1_f1_s0/policy.pt --seed 0 --out runs/rl/D1_1_f1_s0_r0

Writes ckpt_<updates>.pt after every block of updates, train_log.jsonl, rl_config.json and done.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import yaml

SEED_OFFSET = 3000   # RL layouts never overlap the eval seed (777)


def checkpoints(cfg):
    """Update counts at which a checkpoint is saved. Critic warm-up updates count too."""
    w, n = cfg.get("critic_warmup_updates", 0), cfg["updates_per_checkpoint"]
    return ([w] if w else []) + [w + n * (k + 1) for k in range(cfg["checkpoints"])]


def train(venv, cfg, out, device, base_path=None, seed=None, task=None):
    import torch
    from rsl_rl.runners import OnPolicyRunner

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rl_config.json").write_text(json.dumps({
        "config": cfg, "base": str(base_path), "seed": seed, "task": task,
        "obs_dim": int(venv.obs.shape[1]), "num_actions": venv.num_actions, "num_envs": venv.num_envs,
    }, indent=1))
    runner = OnPolicyRunner(venv, copy.deepcopy(cfg["rsl_rl"]), log_dir=str(out), device=device)
    per_update = venv.num_envs * cfg["rsl_rl"]["num_steps_per_env"]
    updates, saved, t0 = 0, [], time.time()

    def save():
        path = out / f"ckpt_{updates}.pt"
        torch.save({"actor": runner.alg.actor.state_dict(), "updates": updates, "env_steps": updates * per_update}, path)
        saved.append(path.name)
        for f in out.glob("model_*.pt"):   # rsl_rl's own saves
            f.unlink()

    warmup = cfg.get("critic_warmup_updates", 0)
    if warmup:
        # fit the critic first with the actor frozen, so this checkpoint is still the base policy
        actor_params = list(runner.alg.actor.parameters())
        for p in actor_params:
            p.requires_grad_(False)
        runner.learn(warmup, init_at_random_ep_len=True)
        for p in actor_params:
            p.requires_grad_(True)
        updates += warmup
        save()
    for k in range(cfg["checkpoints"]):
        runner.learn(cfg["updates_per_checkpoint"], init_at_random_ep_len=(k == 0 and not warmup))
        updates += cfg["updates_per_checkpoint"]
        save()
    seconds = time.time() - t0
    return {"updates": updates, "env_steps": updates * per_update, "seconds": round(seconds, 1),
            "env_steps_per_s": round(updates * per_update / seconds), "checkpoints": saved}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Tier 1 checkpoint (policy.pt)")
    ap.add_argument("--config", default="configs/train_rl.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, help="override for the pilot")
    ap.add_argument("--checkpoints", type=int, help="override for the pilot")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.num_envs:
        cfg["num_envs"] = a.num_envs
    if a.checkpoints:
        cfg["checkpoints"] = a.checkpoints

    from study import envs

    envs.launch(headless=True, cameras=False, device=a.device)
    import torch

    from study.provenance import provenance
    from study.residual import BasePolicy, ResidualEnv

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    task = envs.pick_task()
    env_seed = SEED_OFFSET + a.seed
    sim = envs.Sim(envs.make_env(task, cfg["num_envs"], env_seed, a.device))
    base = BasePolicy(a.base, sim.num_envs, sim.max_steps, cfg["residual_scale"], device=a.device)
    cube_size = yaml.safe_load(Path("configs/expert.yaml").read_text())["cube_size"]
    venv = ResidualEnv(sim, base, cfg["reward"], cfg["rsl_rl"]["algorithm"]["gamma"], env_seed, cube_size)

    summary = train(venv, cfg, a.out, a.device, base_path=a.base, seed=a.seed, task=task)
    summary.update({"base": a.base, "seed": a.seed, "env_seed": env_seed, "task": task, "rates": envs.rates(sim.env),
                    "provenance": provenance()})
    Path(a.out, "done.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['updates']} updates, {summary['env_steps']:,} env steps in {summary['seconds']} s "
          f"({summary['env_steps_per_s']:,}/s)")


if __name__ == "__main__":
    main()
