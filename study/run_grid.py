"""Run the experiment grid, one job group per GPU.

    --tier 1     inject -> scan -> train the state policy -> evaluate
    --tier cam   inject camera defects -> scan (detection only)
    --tier rl    train a PPO residual on a Tier 1 policy -> evaluate each checkpoint

Resumable: a step is skipped when its output exists. One process per GPU at a time.

    python -m study.run_grid --tier 1 --gpus 0,1 --pilot
    python -m study.run_grid --tier rl --gpus 0,1
    python -m study.run_grid --tier cam --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from study.train_rl import checkpoints

PY = sys.executable
LOG = Path("results/grid_log.jsonl")
_lock = threading.Lock()


def _fmt(level):
    return f"{level:g}"


def tier_dir(tier):
    return "t1" if str(tier) == "1" else str(tier)


def dataset_dir(tier, defect, level, fraction):
    if defect == "control":
        return Path(f"data/injected/{tier_dir(tier)}/control")
    return Path(f"data/injected/{tier_dir(tier)}/{defect}_{_fmt(level)}_f{_fmt(fraction)}")


def groups(grid, tier, pilot=False, only=None, partial=True):
    """Each group is one dataset plus the training seeds that use it (none for camera datasets)."""
    if tier == "rl":
        return rl_groups(grid, pilot, only)
    t = grid["tier1"] if tier == "1" else grid["camera"]
    seeds = t.get("seeds", [])
    seeds = seeds[:1] if pilot else seeds
    out = [{"tier": tier, "defect": "control", "level": 0, "fraction": 1.0, "seeds": seeds}]
    for d, levels in t["defects"].items():
        if only and d not in only:
            continue
        if pilot:
            levels = [levels[0], levels[len(levels) // 2], levels[-1]]
        for lv in levels:
            out.append({"tier": tier, "defect": d, "level": lv, "fraction": 1.0, "seeds": seeds})
    if partial and not pilot and t.get("partial"):
        p = t["partial"]
        for d in p["defects"]:
            if only and d not in only:
                continue
            for lv in t["defects"][d]:
                out.append({"tier": tier, "defect": d, "level": lv, "fraction": p["fraction"], "seeds": seeds})
    for g in out:
        g["dataset"] = str(dataset_dir(tier, g["defect"], g["level"], g["fraction"]))
        g["name"] = Path(g["dataset"]).name
    return out


def rl_groups(grid, pilot=False, only=None):
    t = grid["rl"]
    bases = [b for b in t["bases"] if not only or b.split("_")[0] in only]
    bases = bases[:1] if pilot else bases
    seeds = t["seeds"][:1] if pilot else t["seeds"]
    return [{"tier": "rl", "name": b, "seeds": seeds} for b in bases]


def log(row):
    with _lock:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps(row) + "\n")


STEPS = {"inject", "scan", "train", "eval"}


def step(name, cmd, out, gpu, logfile, dry):
    if Path(out).exists() or name not in STEPS:
        return "skip"
    if dry:
        print(f"[gpu {gpu}] {' '.join(map(str, cmd))}")
        return "dry"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMNI_KIT_ACCEPT_EULA": "yes", "EPCHECK_NO_PROGRESS": "1"}
    Path(logfile).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(logfile, "a") as fh:
        rc = subprocess.run([str(c) for c in cmd], env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    log({"step": name, "out": str(out), "gpu": gpu, "seconds": round(time.time() - t0, 1), "rc": rc, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if rc != 0:
        raise RuntimeError(f"{name} failed (rc={rc}), see {logfile}")
    return "ran"


def run_rl_group(g, grid, gpu, dry):
    cfg_path = grid["rl"]["config"]
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    base = Path(f"runs/t1/{g['name']}/policy.pt")
    logs = Path("runs/logs")
    if not base.exists() and not dry:
        raise RuntimeError(f"{base} missing; run the Tier 1 grid first")
    for seed in g["seeds"]:
        run = Path(f"runs/rl/{g['name']}_r{seed}")
        step("train", [PY, "-m", "study.train_rl", "--base", base, "--config", cfg_path, "--seed", seed,
                       "--out", run, "--device", "cuda:0"], run / "done.json", gpu, logs / f"{run.name}.train.log", dry)
        for u in checkpoints(cfg):
            ev = Path(f"results/eval/rl/{run.name}_u{u}.json")
            step("eval", [PY, "-m", "study.evaluate", "--policy", base, "--residual", run / f"ckpt_{u}.pt",
                          "--num-envs", grid["eval_envs"], "--seed", grid["eval_seed"], "--device", "cuda:0", "--out", ev],
                 ev, gpu, logs / f"{run.name}.eval.log", dry)


def run_group(g, grid, gpu, dry):
    tier = g["tier"]
    if tier == "rl":
        return run_rl_group(g, grid, gpu, dry)
    clean = grid["clean_state"] if tier == "1" else grid["clean_vision"]
    ds = Path(g["dataset"])
    logs = Path("runs/logs")

    if g["defect"] == "control":
        inj = ["--defect", "D1", "--level", "0"]
    else:
        inj = ["--defect", g["defect"], "--level", g["level"], "--fraction", g["fraction"]]
    step("inject", [PY, "-m", "study.inject", "--src", clean, *inj, "--seed", grid["inject_seed"], "--out", ds]
         + (["--frames", "--drop-env-state"] if tier == "cam" else []), ds / "ground_truth_defects.json", gpu, logs / f"{g['name']}.inject.log", dry)

    scan_out = Path(f"results/scan/{tier_dir(tier)}/{g['name']}.json")
    step("scan", [PY, "-m", "epcheck.cli", "scan", ds, "--out", scan_out, "--quiet", "--jobs", "4"]
         + (["--no-video"] if tier == "1" else []), scan_out, gpu, logs / f"{g['name']}.scan.log", dry)

    for seed in g["seeds"]:
        run = Path(f"runs/t1/{g['name']}_s{seed}")
        step("train", [PY, "-m", "study.train_state", "--data", ds, "--val", clean, "--split", Path(clean, "split.json"),
                       "--config", grid["tier1"]["config"], "--seed", seed, "--out", run, "--device", "auto"],
             run / "policy.pt", gpu, logs / f"{run.name}.train.log", dry)
        ev = Path(f"results/eval/t1/{g['name']}_s{seed}.json")
        step("eval", [PY, "-m", "study.evaluate", "--policy", run / "policy.pt", "--num-envs", grid["eval_envs"],
                      "--seed", grid["eval_seed"], "--device", "cuda:0", "--out", ev],
             ev, gpu, logs / f"{run.name}.eval.log", dry)


def eta(total_runs, tier="1"):
    if not LOG.exists():
        return None
    rows = [json.loads(l) for l in LOG.read_text().splitlines() if l]
    mine = f"/{tier_dir(tier)}/"
    runs = [r for r in rows if r["step"] in ("train", "eval") and r["rc"] == 0 and mine in r["out"]]
    done = sum(1 for r in runs if r["step"] == "train")
    if done < 5:
        return None
    per = sum(r["seconds"] for r in runs) / done
    return {"done": done, "minutes_per_run": round(per / 60, 1), "remaining_hours": round(per * (total_runs - done) / 3600, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="1", choices=["1", "cam", "rl"])
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--only", help="comma-separated defect ids (for rl: the base policy's defect, or control)")
    ap.add_argument("--no-partial", action="store_true")
    ap.add_argument("--grid", default="configs/grid.yaml")
    ap.add_argument("--steps", default="inject,scan,train,eval", help="subset of steps to run")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    STEPS.intersection_update(a.steps.split(","))

    grid = yaml.safe_load(Path(a.grid).read_text())
    todo = groups(grid, a.tier, a.pilot, a.only.split(",") if a.only else None, not a.no_partial)
    total = sum(len(g["seeds"]) for g in todo)
    print(f"{len(todo)} job groups, {total} training runs")

    gpus = queue.Queue()
    for gid in a.gpus.split(","):
        gpus.put(gid)
    jobs = queue.Queue()
    for g in todo:
        jobs.put(g)
    errors = []

    def worker():
        gpu = gpus.get()
        while True:
            try:
                g = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                run_group(g, grid, gpu, a.dry_run)
                e = eta(total, a.tier)
                if e and not a.dry_run:
                    print(f"[eta] {e}")
            except Exception as exc:
                errors.append(f"{g['name']}: {exc}")
                print(f"[error] {g['name']}: {exc}")

    threads = [threading.Thread(target=worker) for _ in range(gpus.qsize())]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        print(f"{len(errors)} group(s) failed:\n  " + "\n  ".join(errors))
        sys.exit(1)


if __name__ == "__main__":
    main()
