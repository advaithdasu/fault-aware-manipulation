"""Train a FORGE policy with PPO (rsl_rl), with or without cell faults during training.

    python -m study.cell.train --config configs/cell/train.yaml --seed 0 --out runs/cell/stock_s0

Writes ckpt_<it>.pt every `save_every` iterations, train_log.jsonl, config.json and done.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import yaml

from epcheck.config import merge

SEED_OFFSET = 4000   # training layouts never use the eval seeds


def load_config(path):
    """Read a training config. `base:` names a file next to it to start from."""
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("base", None)
    return merge(load_config(Path(path).with_name(base)), cfg) if base else cfg


def widen(ckpt, actor, critic, optimizer):
    """Fit a checkpoint to models with extra inputs at the end.

    The new weights start at zero, so the policy acts the same until training changes them.
    """
    import torch

    def pad(t, like, fill=0.0):
        if t.shape == like.shape:
            return t
        if t.shape[:-1] != like.shape[:-1] or t.shape[-1] > like.shape[-1]:
            raise ValueError(f"checkpoint tensor {tuple(t.shape)} does not fit {tuple(like.shape)}")
        extra = t.new_full((*t.shape[:-1], like.shape[-1] - t.shape[-1]), fill)
        return torch.cat([t, extra], dim=-1)

    for key, model in (("actor_state_dict", actor), ("critic_state_dict", critic)):
        new = model.state_dict()
        ckpt[key] = {k: pad(v, new[k], 1.0 if k.endswith(("_var", "_std")) else 0.0) for k, v in ckpt[key].items()}
    params = [p for g in optimizer.param_groups for p in g["params"]]
    ids = [i for g in ckpt["optimizer_state_dict"]["param_groups"] for i in g["params"]]
    state = ckpt["optimizer_state_dict"]["state"]
    for i, p in zip(ids, params, strict=True):
        for k, v in state.get(i, {}).items():
            if torch.is_tensor(v) and v.dim():
                state[i][k] = pad(v, p)
    return ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cell/train.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--num-envs", type=int)
    ap.add_argument("--resume", help="checkpoint in --out to continue from; --iterations is the new total")
    ap.add_argument("--init", help="start from this checkpoint's weights (fine-tuning); iterations count from 0")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.iterations:
        cfg["iterations"] = a.iterations
    if a.num_envs:
        cfg["num_envs"] = a.num_envs

    if cfg.get("pull"):
        cfg["pull"] = yaml.safe_load(Path(cfg["pull"]).read_text())

    from study import envs

    envs.launch(headless=True, cameras=False, device=a.device)
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from study.cell.env import make
    from study.provenance import provenance

    start = int(Path(a.resume).stem.split("_")[1]) if a.resume else 0
    torch.manual_seed(a.seed + start)
    env_seed = SEED_OFFSET + a.seed + 100 * start   # a resumed run sees new layouts, not a replay
    env = make(cfg["task"], cfg["num_envs"], env_seed, a.device, episode_s=cfg.get("episode_s"))
    if cfg.get("faults"):
        f = cfg["faults"]
        env.unwrapped.faults.set_random(f["clean_frac"], {k: tuple(v) for k, v in f["ranges"].items()})
    if cfg.get("pull"):
        from study.cell.pull import PullCfg, PullReward, PullTest

        env.unwrapped.pull = PullTest(cfg["num_envs"], PullCfg(**cfg["pull"]), device=a.device)
        env.unwrapped.pull_reward = PullReward(cfg["num_envs"], **cfg["pull_reward"], device=a.device)
    venv = RslRlVecEnvWrapper(env, clip_actions=1.0)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"config": cfg, "seed": a.seed, "env_seed": env_seed, "init": a.init, "resume": a.resume}
    (out / (f"config_resume_{start}.json" if a.resume else "config.json")).write_text(json.dumps(meta, indent=1))
    runner = OnPolicyRunner(venv, copy.deepcopy(cfg["rsl_rl"]), log_dir=str(out), device=a.device)
    per_it = cfg["num_envs"] * cfg["rsl_rl"]["num_steps_per_env"]
    it, t0 = 0, time.time()
    if a.init:
        ck = torch.load(a.init, weights_only=False, map_location=a.device)
        widen(ck, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
        runner.alg.load(ck, {"actor": True, "critic": True, "optimizer": True}, strict=True)
        del ck
    if a.resume:
        if (out / "done.json").exists():
            (out / "done.json").rename(out / f"done_{start}.json")
        runner.load(a.resume)
        it = runner.current_learning_iteration = start
    while it < cfg["iterations"]:
        n = min(cfg["save_every"], cfg["iterations"] - it)
        runner.learn(n)
        it += n
        path = out / f"ckpt_{it}.pt"
        runner.save(str(path))
        for f in out.glob("model_*.pt"):   # rsl_rl's own saves
            f.unlink()
        # checkpoints are 320 MB each: keep every 100th and the latest
        for f in out.glob("ckpt_*.pt"):
            k = int(f.stem.split("_")[1])
            if k != it and k % 100:
                f.unlink()
        saved = sorted((f.name for f in out.glob("ckpt_*.pt")), key=lambda n: int(n[5:-3]))
    secs = time.time() - t0
    eps = env.unwrapped.episodes[-20:]
    recent = float(torch.cat([e["success"] for e in eps]).float().mean()) if eps else None
    summary = {"iterations": it, "env_steps": it * per_it, "seconds_this_run": round(secs, 1), "resumed_from": a.resume,
               "init": a.init, "checkpoints": saved, "train_success_last_20_episodes": recent,
               "seed": a.seed, "env_seed": env_seed, "provenance": provenance()}
    if cfg.get("pull"):   # one row per round of episodes
        from study.cell.pull import pull_stats

        summary["pull_by_round"] = [pull_stats(e["pulls"], e["pass_tick"], e["passed_latched"])
                                    for e in env.unwrapped.episodes]
    (out / "done.json").write_text(json.dumps(summary, indent=1))
    print(f"{it} iterations, {it * per_it:,} env steps in {secs:.0f} s, recent train success {recent}")


if __name__ == "__main__":
    main()
