"""Run a trained FORGE policy through the fault grid on fixed eval layouts.

    python -m study.cell.evaluate --ckpt runs/cell/stock_s0/ckpt_200.pt --out results/cell/eval/stock_s0

Every setting is one episode on all envs, reseeded so the layouts are the same for every setting and
policy. Writes <out>.json (summary per setting) and <out>.npz (per-episode outcomes).
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path

import numpy as np
import yaml


def settings(grid, only=None):
    """(name, {fault: level}) for every setting in the grid, clean first."""
    out = [("clean", {})]
    if "levels" in grid:
        for kind, levels in grid["levels"].items():
            if only and kind not in only:
                continue
            out += [(f"{kind}_{lvl:g}", {kind: float(lvl)}) for lvl in levels]
        return out
    singles = {k: float(v) for k, v in grid["singles"].items() if not only or k in only}
    out += [(f"{k}_{v:g}", {k: v}) for k, v in singles.items()]
    if grid.get("pairs") == "all":
        for a, b in itertools.combinations(singles, 2):
            out.append((f"{a}_{singles[a]:g}+{b}_{singles[b]:g}", {a: singles[a], b: singles[b]}))
    return out


def summarize(ep, thresholds):
    ok = ep["success"].astype(bool)
    n = len(ok)
    fs = ep["first_success"]
    row = {"n": n, "success": float(ok.mean()),
           "ticks_to_insert": float(fs[fs >= 0].mean()) if (fs >= 0).any() else None,
           "peak_force_mean": float(ep["peak_force"].mean()),
           "peak_force_p95": float(np.percentile(ep["peak_force"], 95))}
    for i, thr in enumerate(thresholds):
        declared = ep["pred_tick"][i] >= 0
        right = ep["pred_ok"][i].astype(bool)
        row[f"declared@{thr}"] = float(declared.mean())
        row[f"precision@{thr}"] = float(right[declared].mean()) if declared.any() else None
        row[f"false_done@{thr}"] = float((declared & ~right).mean())
        if "pred_latched" in ep:
            row[f"unlatched_done@{thr}"] = float((declared & ~ep["pred_latched"][i].astype(bool)).mean())
    if "latched" in ep:
        row["latched"] = float(ep["latched"].astype(bool).mean())
    if "pass_tick" in ep:
        passed = ep["pass_tick"] >= 0
        row["pull_passed"] = float(passed.mean())
        row["pull_escape"] = float((passed & ~ep["passed_latched"].astype(bool)).mean())
        row["pulls_mean"] = float(ep["pulls"].mean())
        row["seconds_to_pass"] = float(ep["pass_tick"][passed].mean() / 15) if passed.any() else None
    return row


def write_log(path, rows, u):
    """One CSV per setting for epcheck: what the policy saw and what it sent.

    Timestamps are tick / rate, like most public robot logs. Orientation is logged as yaw, because
    the quaternion of a gripper pointing down keeps flipping sign.
    """
    import pandas as pd
    from isaaclab_tasks.contrib.forge.forge_env_cfg import OBS_DIM_CFG

    from study.cell.env import _slices

    sl = _slices(u.cfg.obs_order, OBS_DIM_CFG)
    hz = 1.0 / u.step_dt
    seen = np.stack([r[1] for r in rows])          # (T, envs, obs)
    cmd = np.stack([r[2] for r in rows])           # (T, envs, 7)
    q = seen[:, :, sl["fingertip_quat"]]           # xyzw, x and y carry yaw
    yaw = np.unwrap(2 * np.arctan2(q[..., 1] * np.sign(q[..., 0] + 1e-12), np.abs(q[..., 0])), axis=0)
    pos = seen[:, :, sl["fingertip_pos_rel_fixed"]]
    ft = seen[:, :, sl["ft_force"]]
    T, E = yaw.shape
    d = {"episode_index": np.repeat(np.arange(E), T), "timestamp": np.tile(np.arange(T) / hz, E)}

    def col(a):   # (T, E) -> episode-major column
        return a.T.reshape(-1)

    for i, nm in enumerate("xyz"):
        d[f"observation.state.{nm}"] = col(pos[..., i])
    d["observation.state.yaw"] = col(yaw)
    for i, nm in enumerate("xyz"):
        d[f"ft_force.{nm}"] = col(ft[..., i])
    for i, nm in enumerate("xyz"):
        d[f"action.{nm}"] = col(cmd[..., i])
    d["action.yaw"] = col(cmd[..., 5])
    d["policy.done"] = col(cmd[..., 6])
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(d).to_csv(path, index=False, float_format="%.6g")


def run_setting(a, grid, u, venv, actor, name, spec, rows, arrays):
    import torch

    from study.cell.env import PRED_THRESHOLDS

    u.faults.set_fixed(spec)
    u.faults.gen.manual_seed(grid["eval_seed"] + 1)
    torch.manual_seed(grid["eval_seed"])
    obs, _ = venv.reset()
    actor.reset()
    u.episodes.clear()
    rows_log, seated, pred, cell_h, true_dz, true_xy, latched, pulling = [], [], [], [], [], [], [], []
    connector = a.task == "connector"
    # Factory times out after max_episode_length - 1 steps
    for t in range(int(u.max_episode_length) - 1):
        act = actor(obs, stochastic_output=a.stochastic)
        seen = obs["policy"][: a.log_envs].cpu().numpy() if a.log_envs else None
        obs, _, dones, _ = venv.step(act)
        actor.reset(dones)
        if a.trace:
            seated.append(u.seated_now.cpu().numpy())
            pred.append(u.pred_now.cpu().numpy())
            if connector:
                latched.append(u.latched.cpu().numpy())
            if u.pull is not None:
                pulling.append(u.pull.mode.cpu().numpy().astype(np.uint8))
            if a.trace_depth:
                cell_h.append(u.cell_h_now.cpu().numpy())
                true_dz.append(u.true_dz_now.cpu().numpy())
                true_xy.append(u.true_xy_now.cpu().numpy())
        if a.log_envs:
            rows_log.append((t, seen, u.cmd[: a.log_envs].cpu().numpy()))
    if a.log_envs:
        write_log(Path(a.log_dir or Path(a.ckpt).parent / "logs") / f"{name}.csv", rows_log, u)
    ep = {k: v.numpy() for k, v in u.episodes[0].items()}
    kind, level = next(iter(spec.items())) if len(spec) == 1 else ("+".join(spec) or None, 0.0)
    rows[name] = {"fault": kind, "level": level, "faults": spec, **summarize(ep, PRED_THRESHOLDS)}
    if "search_mode" in ep:
        rows[name]["searched"] = float((ep["search_mode"] > 0).mean())
    for k in ("success", "first_success", "peak_force", "pred_tick", "pred_ok", "search_mode", "latched", "pred_latched",
              "pass_tick", "pulls", "passed_latched"):
        if k in ep:
            arrays[f"{name}/{k}"] = ep[k]
    if a.trace:
        arrays[f"{name}/seated"] = np.stack(seated, 1)
        arrays[f"{name}/pred"] = np.round(255 * np.clip(np.stack(pred, 1), 0, 1)).astype(np.uint8)
        if latched:
            arrays[f"{name}/latched_t"] = np.stack(latched, 1)
        if pulling:
            arrays[f"{name}/pull_mode"] = np.stack(pulling, 1)
    if a.trace_depth:   # heights in units of 0.01 mm
        arrays[f"{name}/cell_h"] = np.round(1e5 * np.stack(cell_h, 1)).clip(-32768, 32767).astype(np.int16)
        arrays[f"{name}/true_dz"] = np.round(1e5 * np.stack(true_dz, 1)).clip(-32768, 32767).astype(np.int16)
        arrays[f"{name}/true_xy"] = np.round(1e5 * np.stack(true_xy, 1)).clip(0, 32767).astype(np.int16)
    r = rows[name]
    latched = f"  latched {r['latched']:.3f}" if "latched" in r else ""
    print(f"{name:22s} success {r['success']:.3f}{latched}  false_done@0.5 {r['false_done@0.5']:.3f}  "
          f"peak {r['peak_force_mean']:.1f} N", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--grid", default="configs/cell/faults.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", help="comma-separated fault kinds; 'none' runs the clean setting only")
    ap.add_argument("--force", action="store_true", help="redo an eval whose output already exists")
    ap.add_argument("--seed", type=int, help="layout seed instead of the grid's eval_seed (calibration runs)")
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of the mean")
    ap.add_argument("--log-envs", type=int, default=0, help="write a CSV log of this many envs per setting")
    ap.add_argument("--log-dir", help="where the CSV logs go (default: next to the checkpoint)")
    ap.add_argument("--home", action="store_true",
                    help="home the arm before each reset, so start states don't depend on the setting before")
    ap.add_argument("--episode-s", type=float, help="episode length in seconds instead of the task's 10 s")
    ap.add_argument("--trace", action="store_true", help="save per-tick seated state and success prediction")
    ap.add_argument("--trace-depth", action="store_true",
                    help="with --trace, also save the fingertip height the cell measures and where the peg really is")
    ap.add_argument("--search", help="run the peck search (study/cell/search.py) with this config")
    ap.add_argument("--search-set", default="", help="override search settings, e.g. radius=0.004,points=8")
    ap.add_argument("--pull", help="run the connector pull test (study/cell/pull.py) with this config")
    a = ap.parse_args()
    done = Path(a.out).with_suffix(".json")
    if done.exists() and not a.force and json.loads(done.read_text()).get("ckpt") == a.ckpt:
        print(f"{done} exists; skipping (--force to redo)")
        return
    grid = yaml.safe_load(Path(a.grid).read_text())
    if a.seed is not None:
        grid["eval_seed"] = a.seed
    run = json.loads((Path(a.ckpt).parent / "config.json").read_text())
    cfg = run["config"]
    a.task = cfg["task"]

    from study import envs

    envs.launch(headless=True, cameras=False, device=a.device)
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from study.cell.env import make
    from study.provenance import provenance

    env = make(cfg["task"], a.num_envs, grid["eval_seed"], a.device, fault_seed=grid["eval_seed"] + 1,
               episode_s=a.episode_s)
    u = env.unwrapped
    u.home_on_reset = a.home
    search_cfg = None
    if a.search:
        from dataclasses import asdict

        from study.cell.search import SearchCfg, SocketSearch

        sc = SearchCfg(**yaml.safe_load(Path(a.search).read_text()))
        for kv in filter(None, a.search_set.split(",")):
            k, v = kv.split("=")
            setattr(sc, k, type(getattr(sc, k))(float(v)))
        u.search = SocketSearch(a.num_envs, sc, device=a.device)
        search_cfg = asdict(sc)
    pull_cfg = None
    if a.pull:
        from dataclasses import asdict

        from study.cell.pull import PullCfg, PullTest

        pc = PullCfg(**yaml.safe_load(Path(a.pull).read_text()))
        u.pull = PullTest(a.num_envs, pc, device=a.device)
        pull_cfg = asdict(pc)
    venv = RslRlVecEnvWrapper(env, clip_actions=1.0)
    runner = OnPolicyRunner(venv, copy.deepcopy(cfg["rsl_rl"]), log_dir=None, device=a.device)
    runner.load(a.ckpt, map_location=a.device)
    actor = runner.alg.actor
    actor.eval()

    rows, arrays = {}, {}
    only = set(a.only.split(",")) if a.only else None
    with torch.inference_mode():
        for name, spec in settings(grid, only):
            run_setting(a, grid, u, venv, actor, name, spec, rows, arrays)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    out.with_suffix(".json").write_text(json.dumps({
        "ckpt": a.ckpt, "task": cfg["task"], "num_envs": a.num_envs, "eval_seed": grid["eval_seed"],
        "stochastic": a.stochastic, "home": a.home, "episode_s": a.episode_s, "search": search_cfg, "pull": pull_cfg,
        "train_faults": cfg.get("faults"), "settings": rows,
        "provenance": provenance()}, indent=1))


if __name__ == "__main__":
    main()
