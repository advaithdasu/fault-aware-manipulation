"""Collect expert demonstrations in Isaac Lab and write them as a LeRobot v3 dataset.

    python -m study.collect --episodes 500 --num-envs 64 --out data/clean_state
    python -m study.collect --episodes 300 --num-envs 32 --cameras --out data/clean_vision
    python -m study.collect --expert-eval 200 --out results/expert_eval.json

Only successful episodes are kept.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml


def run(args):
    from study import envs

    envs.launch(headless=True, cameras=args.cameras, device=args.device)
    import torch

    from study.expert import StackExpert
    from study.lerobot_io import write_dataset
    from study.provenance import provenance

    task = args.task or envs.pick_task(visuomotor=args.cameras)
    env = envs.make_env(task, args.num_envs, args.seed, args.device)
    rate = envs.rates(env)
    cfg = yaml.safe_load(Path(args.expert_config).read_text())
    cfg.update(envs.action_scales(env))
    expert = StackExpert(cfg, args.num_envs, device=args.device)
    reader = envs.StateReader()
    cams = envs.camera_names(env) if args.cameras else []
    N = args.num_envs

    env.reset(seed=args.seed)
    envs.refresh(env)
    expert.reset()
    reader.reset()
    bufs = [_empty() for _ in range(N)]
    steps = np.zeros(N, int)
    S = envs.SETTLE_TICKS if cams else 0
    settle = np.full(N, S)
    first_done = np.zeros(N, bool)
    stats = {"attempts": 0, "successes": 0, "timeouts": 0, "lengths": [], "first_episode_success": [None] * N}
    kept = []
    t0 = time.time()

    def finished_episodes():
        nonlocal steps
        while True:
            state, cubes = reader.read(env)
            obs = envs.privileged(env)
            action = expert.act(obs)
            settling = settle > 0
            if settling.any():
                ids = np.flatnonzero(settling)
                action[ids] = envs.hold_action(len(ids), args.device)
                expert.reset(torch.as_tensor(ids, device=args.device))
            frames = envs.frames(env, cams) if cams else {}
            for i in range(N):
                if settling[i]:
                    continue
                b = bufs[i]
                b["state"].append(state[i])
                b["env_state"].append(cubes[i])
                b["action"].append(action[i].cpu().numpy())
                b["sim_time"].append(steps[i] * rate["policy_dt"])
                for k, v in frames.items():
                    b["frames"].setdefault(k, []).append(v[i])
            _, _, terminated, truncated, _ = env.step(action)
            ok = envs.success(env).cpu().numpy()
            done = (terminated | truncated).cpu().numpy()
            steps[~settling] += 1
            settle[settling] -= 1
            for i in np.flatnonzero(done):
                stats["attempts"] += 1
                stats["successes"] += int(ok[i])
                stats["timeouts"] += int(not ok[i])
                if not first_done[i]:
                    first_done[i] = True
                    stats["first_episode_success"][i] = bool(ok[i])
                if ok[i] and bufs[i]["state"] and len(kept) < args.episodes:
                    stats["lengths"].append(int(steps[i]))
                    ep = _finish(bufs[i], rate["fps"], len(kept))
                    kept.append(ep["episode_index"])
                    yield ep
                bufs[i] = _empty()
                steps[i] = 0
                settle[i] = S
            if done.any():
                ids = np.flatnonzero(done)
                expert.reset(torch.as_tensor(ids, device=args.device))
                reader.reset(ids)
                envs.refresh(env)
            if len(kept) >= args.episodes or (args.expert_eval and first_done.all()):
                return
            if time.time() - t0 > args.max_minutes * 60:
                print("time limit reached")
                return

    meta = {"task": task, "rates": rate, "num_envs": N, "seed": args.seed, "expert": cfg, "cameras": cams}
    if args.expert_eval:
        for _ in finished_episodes():
            pass
        first = [s for s in stats["first_episode_success"] if s is not None]
        out = {**meta, "episodes": len(first), "success_rate": float(np.mean(first)) if first else None,
               "per_env_success": first, "elapsed_s": round(time.time() - t0, 1), "provenance": provenance()}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
        print(f"expert success {out['success_rate']:.3f} over {len(first)} fresh episodes")
        return

    n = write_dataset(args.out, finished_episodes(), fps=rate["fps"], repo_id=f"local/{Path(args.out).name}")
    elapsed = time.time() - t0
    log = {**meta, "episodes_written": n, "attempts": stats["attempts"], "successes": stats["successes"],
           "success_rate_all_attempts": stats["successes"] / max(stats["attempts"], 1),
           "mean_length": float(np.mean(stats["lengths"])) if stats["lengths"] else None,
           "elapsed_s": round(elapsed, 1), "episodes_per_min": round(60 * n / max(elapsed, 1e-9), 2),
           "provenance": provenance()}
    Path(args.out, "collect_log.json").write_text(json.dumps(log, indent=1))
    make_split(args.out, n, args.seed, args.val_fraction)
    print(json.dumps({k: v for k, v in log.items() if k not in ("provenance", "expert")}, indent=1))


def _empty():
    return {"state": [], "env_state": [], "action": [], "sim_time": [], "frames": {}}


def _finish(b, fps, index):
    from study import envs

    ep = {
        "episode_index": index,
        "fps": fps,
        "state": np.asarray(b["state"]),
        "env_state": np.asarray(b["env_state"]),
        "action": np.asarray(b["action"], np.float64),
        "sim_time": np.asarray(b["sim_time"], np.float64),
        "state_names": envs.STATE_NAMES,
        "env_state_names": envs.ENV_STATE_NAMES,
        "action_names": envs.ACTION_NAMES,
        "frames": {k: np.stack(v) for k, v in b["frames"].items()},
    }
    # clean data: every stream is sampled on the control tick
    ep["capture_time"] = {"state": ep["sim_time"].copy(), **{k: ep["sim_time"].copy() for k in ep["frames"]}}
    return ep


def make_split(root, n, seed, val_fraction):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(round(val_fraction * n))
    split = {"seed": seed, "train": sorted(idx[n_val:].tolist()), "val": sorted(idx[:n_val].tolist())}
    Path(root, "split.json").write_text(json.dumps(split))
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--cameras", action="store_true")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--expert-config", default="configs/expert.yaml")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--max-minutes", type=float, default=240)
    ap.add_argument("--expert-eval", type=int, default=0, help="run N envs once each and report expert success")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.expert_eval:
        a.num_envs = a.expert_eval
    run(a)


if __name__ == "__main__":
    main()
