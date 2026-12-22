"""Tables and figures for the fault grid.

    python -m study.cell.analyze
    python -m study.cell.analyze --task connector --eval-dir results/cell/connector_eval \
        --out results/cell/connector --prefix cell_connector

Reads the evals and writes summary.md, dose_response.json and docs/figures/<prefix>_*.png. For the
connector, success means the plug latched.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from study.analyze import paired_bootstrap, wilson
from study.cell.train import load_config

ARMS = {"stock": "stock FORGE", "aware": "fault-aware"}
FAULTS = {
    "act_lag": ("command latency", "ticks (67 ms)"),
    "act_drop": ("lost commands", "share of ticks"),
    "ft_offset": ("F/T not re-tared", "offset (N)"),
    "ft_stale": ("F/T stalls", "share of ticks"),
    "pose_lag": ("pose-estimate lag", "ticks (67 ms)"),
    "fixture_offset": ("fixture offset", "mm"),
}
MIN_DROP = 10.0
# thresholds for "the policy says it's done": 0.5 was fixed before any results, 0.9 was picked from
# clean pilot runs
THRS = (0.5, 0.9)
PRIMARY = 0.9
# field names and wording; main() changes these for the connector
OUTCOME = {"ok": "success", "said_ok": "pred_ok", "word": "seated", "part": "peg", "col": "success",
           "bad": "an unseated part"}


def load(eval_dir):
    runs = defaultdict(dict)
    for p in sorted(Path(eval_dir).glob("*.json")):
        m = re.fullmatch(r"(.+)_s(\d+)", p.stem)
        if not m:
            continue
        meta = json.loads(p.read_text())
        arr = np.load(p.with_suffix(".npz"))
        runs[m.group(1)][int(m.group(2))] = (meta, arr)
    return runs


def stack(seeds, setting, key, i=None):
    out = []
    for meta, arr in seeds.values():
        a = arr[f"{setting}/{key}"]
        out.append(a[i] if i is not None else a)
    return np.stack(out)


def false_done(seeds, setting, thr=PRIMARY):
    i = (0.5, 0.7, 0.9).index(thr)
    return (stack(seeds, setting, "pred_tick", i) >= 0) & ~stack(seeds, setting, OUTCOME["said_ok"], i).astype(bool)


def table(runs):
    rows = []
    for arm, seeds in runs.items():
        meta0 = next(iter(seeds.values()))[0]
        clean = stack(seeds, "clean", OUTCOME["ok"]).astype(float)
        clean_fd = {t: false_done(seeds, "clean", t).astype(float) for t in THRS}
        for name, s in meta0["settings"].items():
            ok = stack(seeds, name, OUTCOME["ok"]).astype(float)
            fd = {t: false_done(seeds, name, t).astype(float) for t in THRS}
            k, n = int(ok.sum()), ok.size
            lo, hi = wilson(k, n)
            r = {"arm": arm, "setting": name, "fault": s["fault"] or "clean", "level": s["level"],
                 "seeds": len(seeds), "n": n, "rate": k / n, "wilson_lo": lo, "wilson_hi": hi,
                 "peak_force": float(stack(seeds, name, "peak_force").mean())}
            for t in THRS:
                r[f"false_done@{t}"] = float(fd[t].mean())
            # share of failures where the policy had said done
            i = (0.5, 0.7, 0.9).index(PRIMARY)
            said = stack(seeds, name, "pred_tick", i) >= 0
            failed = ~ok.astype(bool)
            r["silent_share"] = float(said[failed].mean()) if failed.any() else None
            if name != "clean":
                d = 100 * (ok.mean() - clean.mean())
                dlo, dhi = paired_bootstrap(ok, clean)
                r.update({"diff_points": d, "diff_lo": dlo, "diff_hi": dhi, "harmful": bool(dhi < 0 and -d >= MIN_DROP)})
                for t in THRS:
                    flo, fhi = paired_bootstrap(fd[t], clean_fd[t])
                    r[f"false_done_diff@{t}"] = 100 * (fd[t].mean() - clean_fd[t].mean())
                    r[f"false_done_ci@{t}"] = [flo, fhi]
            rows.append(r)
    return rows


def robustness_gain(runs):
    """Fault-aware minus stock, per setting. Both arms ran on the same layouts."""
    if "stock" not in runs or "aware" not in runs:
        return []
    out = []
    names = next(iter(runs["stock"].values()))[0]["settings"]
    for name in names:
        a = stack(runs["aware"], name, OUTCOME["ok"]).astype(float)
        b = stack(runs["stock"], name, OUTCOME["ok"]).astype(float)
        lo, hi = paired_bootstrap(a, b)
        fa = false_done(runs["aware"], name).astype(float)
        fb = false_done(runs["stock"], name).astype(float)
        flo, fhi = paired_bootstrap(fa, fb)
        out.append({"setting": name, "gain_points": 100 * (a.mean() - b.mean()), "gain_lo": lo, "gain_hi": hi,
                    "false_done_change": 100 * (fa.mean() - fb.mean()), "false_done_lo": flo, "false_done_hi": fhi})
    return out


def trained_up_to(config):
    """Highest level of each fault that the fault-aware arm trained on."""
    return {k: hi for k, (_, hi) in load_config(config)["faults"]["ranges"].items()}


def figure(rows, path, key="rate", ylabel="success rate (%)", ylim=(0, 100), train_aware="configs/cell/train_aware.yaml"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"stock": "#257de0", "aware": "#e07b25"}
    train_hi = trained_up_to(train_aware)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), sharey=True)
    axes = axes.ravel()
    for ax, (fault, (title, unit)) in zip(axes, FAULTS.items()):
        for arm, label in ARMS.items():
            rs = sorted([r for r in rows if r["arm"] == arm and r["fault"] == fault], key=lambda r: r["level"])
            c = [r for r in rows if r["arm"] == arm and r["fault"] == "clean"]
            if not rs or not c:
                continue
            x = [0.0] + [r["level"] for r in rs]
            y = [100 * c[0][key]] + [100 * r[key] for r in rs]
            ax.plot(x, y, color=colors[arm], lw=2, marker="o", ms=4, label=label)
            if key == "rate":
                lo = [100 * c[0]["wilson_lo"]] + [100 * r["wilson_lo"] for r in rs]
                hi = [100 * c[0]["wilson_hi"]] + [100 * r["wilson_hi"] for r in rs]
                ax.fill_between(x, lo, hi, color=colors[arm], alpha=0.15, lw=0)
        top = max((r["level"] for r in rows if r["fault"] == fault), default=None)
        if fault in train_hi and top is not None and top > train_hi[fault]:
            hi = ax.get_xlim()[1]
            lo = (train_hi[fault] + top) / 2
            ax.axvspan(lo, hi, color="#ececea", zorder=0)
            ax.set_xlim(right=hi)
            ax.text((lo + hi) / 2, ylim[0] + 0.98 * (ylim[1] - ylim[0]), "not\ntrained\non",
                    ha="center", va="top", fontsize=7, color="#8a8a86")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(unit, fontsize=9)
        ax.grid(axis="y", color="#ececea")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    axes[3].set_ylabel(ylabel)
    axes[0].set_ylim(*ylim)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def summary_md(rows, gain, title="Assembly cell: faults at deployment", cmd="python -m study.cell.analyze"):
    part, word = OUTCOME["part"], OUTCOME["word"]
    lines = [f"# {title}", "",
             f"Generated by `{cmd}`; do not edit by hand.", "",
             (f"Each row pools the policy seeds; every setting runs on the same eval layouts, so changes are paired. "
             f"Harmful = the 95% CI of the drop excludes zero and the drop is at least {MIN_DROP:g} points. "
             f"False done = the policy's success prediction first crossed the threshold while the {part} was not {word}, "
             f"so a cell that stops on the prediction would release {OUTCOME['bad']}."), ""]
    for arm, label in ARMS.items():
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        lines += [f"## {label} ({rs[0]['seeds']} seeds, {rs[0]['n']} episodes per setting)", "",
                  (f"| fault | level | {OUTCOME['col']} % (95% CI) | change, points (95% CI) | harmful "
                   "| false done @0.9, % | change, points (95% CI) | false done @0.5, % "
                   "| failures the policy called done, % | peak force N |"),
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            base = f"| {r['fault']} | {r['level']:g} | {100 * r['rate']:.1f} ({100 * r['wilson_lo']:.0f}-{100 * r['wilson_hi']:.0f}) "
            fd9, fd5 = 100 * r["false_done@0.9"], 100 * r["false_done@0.5"]
            silent = "" if r["silent_share"] is None else f"{100 * r['silent_share']:.0f}"
            if r["setting"] == "clean":
                lines.append(base + f"| | | {fd9:.1f} | | {fd5:.1f} | {silent} | {r['peak_force']:.1f} |")
            else:
                lo, hi = r["false_done_ci@0.9"]
                lines.append(base + f"| {r['diff_points']:+.1f} ({r['diff_lo']:+.1f} to {r['diff_hi']:+.1f}) "
                             f"| {'yes' if r['harmful'] else 'no'} | {fd9:.1f} "
                             f"| {r['false_done_diff@0.9']:+.1f} ({lo:+.1f} to {hi:+.1f}) | {fd5:.1f} "
                             f"| {silent} | {r['peak_force']:.1f} |")
        lines.append("")
    if gain:
        lines += ["## Fault-aware minus stock", "", "Paired on the same eval layouts; seeds resampled within each arm.", "",
                  f"| setting | {OUTCOME['col']} gain, points (95% CI) | false done @{PRIMARY} change, points (95% CI) |",
                  "|---|---|---|"]
        lines += [f"| {g['setting']} | {g['gain_points']:+.1f} ({g['gain_lo']:+.1f} to {g['gain_hi']:+.1f}) "
                  f"| {g['false_done_change']:+.1f} ({g['false_done_lo']:+.1f} to {g['false_done_hi']:+.1f}) |" for g in gain]
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="results/cell/eval")
    ap.add_argument("--out", default="results/cell")
    ap.add_argument("--figures", default="docs/figures")
    ap.add_argument("--prefix", default="cell", help="figure file names: <prefix>_dose_response.png")
    ap.add_argument("--task", default="peg", choices=["peg", "connector"])
    a = ap.parse_args()
    train_aware = "configs/cell/train_aware.yaml"
    if a.task == "connector":
        OUTCOME.update(ok="latched", said_ok="pred_latched", word="latched", part="plug", col="latched",
                       bad="a plug that isn't latched")
        train_aware = "configs/cell/train_connector_aware.yaml"
    runs = load(a.eval_dir)
    if not runs:
        raise SystemExit(f"no evals in {a.eval_dir}")
    rows = table(runs)
    gain = robustness_gain(runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dose_response.json").write_text(json.dumps({"rows": rows, "aware_minus_stock": gain}, indent=1))
    title, cmd = "Assembly cell: faults at deployment", "python -m study.cell.analyze"
    if a.task == "connector":
        title = "Connector cell: faults at deployment"
        cmd += f" --task connector --eval-dir {a.eval_dir} --out {a.out} --prefix {a.prefix}"
    (out / "summary.md").write_text(summary_md(rows, gain, title, cmd))
    figure(rows, Path(a.figures) / f"{a.prefix}_dose_response.png", ylabel=f"{OUTCOME['col']} rate (%)",
           train_aware=train_aware)
    figure(rows, Path(a.figures) / f"{a.prefix}_false_done.png", key=f"false_done@{PRIMARY}",
           ylabel=f"false done at {PRIMARY} (%)", ylim=(0, 70), train_aware=train_aware)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
