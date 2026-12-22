"""Gear meshing, the second FORGE task.

    python -m study.cell.gear

Reads results/cell/gear_eval/ and the training logs (cached in results/cell/gear_train.json); writes
results/cell/gear.md and docs/figures/cell_gear_training.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from study.analyze import wilson

GATE = 0.80
SEEDS = (0, 1, 2)


def curves(runs, cached):
    out = json.loads(cached.read_text()) if cached.exists() else {}
    for s in SEEDS:
        log = runs / f"gear_stock_s{s}" / "train_log.jsonl"
        if not log.exists():
            continue
        rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        pts = sorted((r["it"], r["value"]) for r in rows if r["tag"] == "Metrics/success_rate")
        done = json.loads((log.parent / "done.json").read_text())
        out[str(s)] = {"it": [p[0] for p in pts], "success": [p[1] for p in pts],
                       "env_steps": done["env_steps"], "hours": done["seconds_this_run"] / 3600,
                       "final_success": done["train_success_last_20_episodes"]}
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(out, indent=1))
    return out


def figure(train, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for s, c in zip(SEEDS, ("#257de0", "#e07b25", "#3a9e5c")):
        d = train.get(str(s))
        if not d:
            continue
        steps = np.array(d["it"]) * d["env_steps"] / 200 / 1e6
        y = np.array(d["success"])
        y = np.array([y[max(0, i - 4):i + 1].mean() for i in range(len(y))])   # trailing 5-iteration mean
        ax.plot(steps, 100 * y, color=c, lw=2, label=f"seed {s}")
    ax.axhline(100 * GATE, color="#8a8a86", lw=1, ls="--")
    ax.text(0.2, 100 * GATE + 2, "gate", fontsize=8, color="#8a8a86")
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("training success (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#ececea")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def clean_rows(eval_dir):
    rows = []
    for s in SEEDS:
        p = eval_dir / f"clean_s{s}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())["settings"]["clean"]
        lo, hi = wilson(round(r["success"] * r["n"]), r["n"])
        rows.append({"seed": s, "n": r["n"], "success": r["success"], "lo": lo, "hi": hi,
                     "seconds_to_mesh": r["ticks_to_insert"] / 15, "peak_force_p95": r["peak_force_p95"],
                     "false_done@0.9": r["false_done@0.9"], "false_done@0.5": r["false_done@0.5"]})
    return rows


def write_md(train, rows, path):
    L = ["# Gear meshing", "",
         "Stock FORGE gear meshing, same PPO + LSTM recipe as the peg task, 200 iterations per seed.", "",
         "## Training", "",
         "| seed | env steps | hours | training success (last 20 eps) | gate (80%) |", "|---|---|---|---|---|"]
    for s in SEEDS:
        d = train.get(str(s))
        if d:
            L.append(f"| {s} | {d['env_steps'] / 1e6:.1f}M | {d['hours']:.1f} | {100 * d['final_success']:.1f}% | "
                     f"{'pass' if d['final_success'] >= GATE else 'fail'} |")
    L += ["", "## Clean evaluation", "",
          "1,024 layouts (seed 777), 20 s episodes, deterministic actions, `--home`.", "",
          "| seed | meshed | 95% CI | mean time to mesh (s) | peak force p95 (N) | false done @0.9 | false done @0.5 |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['seed']} | {100 * r['success']:.1f}% | {100 * r['lo']:.1f}-{100 * r['hi']:.1f} | "
                 f"{r['seconds_to_mesh']:.1f} | {r['peak_force_p95']:.1f} | {100 * r['false_done@0.9']:.1f}% | "
                 f"{100 * r['false_done@0.5']:.1f}% |")
    if rows:
        L.append(f"| mean | {100 * np.mean([r['success'] for r in rows]):.1f}% | | "
                 f"{np.mean([r['seconds_to_mesh'] for r in rows]):.1f} | | "
                 f"{100 * np.mean([r['false_done@0.9'] for r in rows]):.1f}% | "
                 f"{100 * np.mean([r['false_done@0.5'] for r in rows]):.1f}% |")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/cell")
    ap.add_argument("--results", default="results/cell")
    ap.add_argument("--fig", default="docs/figures/cell_gear_training.png")
    a = ap.parse_args()
    res = Path(a.results)
    train = curves(Path(a.runs), res / "gear_train.json")
    rows = clean_rows(res / "gear_eval")
    figure(train, Path(a.fig))
    write_md(train, rows, res / "gear.md")
    print((res / "gear.md").read_text())


if __name__ == "__main__":
    main()
