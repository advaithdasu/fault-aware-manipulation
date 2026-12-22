"""The misplaced fixture: a search outside the policy vs. training the policy for it.

    python -m study.cell.fixture

Reads results/cell/fixture*/: the main runs, the full fault grid, longer fine-tuning and
20 s episodes. Writes results/cell/fixture.{md,json} and docs/figures/cell_fixture.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from study.analyze import paired_bootstrap, wilson
from study.cell.analyze import FAULTS, MIN_DROP, PRIMARY, false_done, load, stack

LABELS = {"stock": "stock FORGE", "aware": "fault-aware", "fixture": "fixture-tuned",
          "fixture200": "fixture-tuned, 200 its", "fixture300": "fixture-tuned, 300 its",
          "fixture20": "fixture-tuned on 20 s episodes",
          "stock+peck": "stock + peck search", "aware+peck": "fault-aware + peck search",
          "fixture+peck": "fixture-tuned + peck search"}
COLORS = {"stock": "#257de0", "aware": "#e07b25", "fixture": "#2a9d5c"}


def rows_for(runs):
    out = []
    for arm in [a for a in LABELS if a in runs]:
        seeds = runs[arm]
        for name, s in next(iter(seeds.values()))[0]["settings"].items():
            ok = stack(seeds, name, "success").astype(float)
            k, n = int(ok.sum()), ok.size
            lo, hi = wilson(k, n)
            r = {"arm": arm, "setting": name, "fault": s["fault"] or "clean", "level": s["level"], "seeds": len(seeds),
                 "n": n, "rate": k / n, "wilson_lo": lo, "wilson_hi": hi,
                 f"false_done@{PRIMARY}": float(false_done(seeds, name).mean())}
            if "searched" in s:
                r["searched"] = s["searched"]
            out.append(r)
    return out


def versus(runs, a, b):
    """Arm a minus arm b, per setting, paired on the same layouts."""
    out = []
    if a not in runs or b not in runs:
        return out
    for name in next(iter(runs[b].values()))[0]["settings"]:
        x = stack(runs[a], name, "success").astype(float)
        y = stack(runs[b], name, "success").astype(float)
        lo, hi = paired_bootstrap(x, y)
        out.append({"a": a, "b": b, "setting": name, "gain_points": 100 * (x.mean() - y.mean()),
                    "gain_lo": lo, "gain_hi": hi})
    return out


def longer_episodes(runs, slow):
    """Same policies and layouts, 20 s episodes against 10 s, paired per episode."""
    out = []
    for arm in [a for a in ("stock", "aware", "fixture", "fixture20") if a in slow and a in runs]:
        for name in next(iter(slow[arm].values()))[0]["settings"]:
            x = stack(slow[arm], name, "success").astype(float)
            y = stack(runs[arm], name, "success").astype(float)
            fs = stack(slow[arm], name, "first_success")
            lo, hi = paired_bootstrap(x, y)
            out.append({"arm": arm, "setting": name, "rate_10s": y.mean(), "rate_20s": x.mean(),
                        "gain_points": 100 * (x.mean() - y.mean()), "gain_lo": lo, "gain_hi": hi,
                        "median_ticks_20s": float(np.median(fs[x > 0])) if (x > 0).any() else None,
                        "seated_by_10s_in_20s_run": float(((fs >= 0) & (fs < 150)).mean())})
    return out


def figure(rows, grid_gain, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    two = bool(grid_gain)
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(11 if two else 5.6, 4.2), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.15]} if two else None)
    ax = axes[0][0]
    for arm, color in COLORS.items():
        for search, style in ((False, "-"), (True, ":")):
            key = arm + ("+peck" if search else "")
            rs = sorted([r for r in rows if r["arm"] == key], key=lambda r: r["level"])
            if not rs:
                continue
            x = [r["level"] for r in rs]
            y = [100 * r["rate"] for r in rs]
            ax.plot(x, y, style, color=color, lw=2.2 if not search else 1.6, marker="o" if not search else None,
                    ms=4, label=LABELS[key])
            if not search:
                ax.fill_between(x, [100 * r["wilson_lo"] for r in rs], [100 * r["wilson_hi"] for r in rs],
                                color=color, alpha=0.15, lw=0)
    ax.axvspan(7, 8.4, color="#ececea", zorder=0)
    ax.text(7.7, 97, "not trained\non", ha="center", va="top", fontsize=7, color="#8a8a86")
    ax.set_xlim(-0.3, 8.4)
    ax.set_ylim(0, 100)
    ax.set_xlabel("fixture offset (mm)", fontsize=9)
    ax.set_ylabel("success rate (%)")
    ax.set_title("socket not where the cell thinks it is", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    for a in axes[0]:
        a.grid(axis="y", color="#ececea")
        a.spines[["top", "right"]].set_visible(False)
    if two:
        ax = axes[0][1]
        gs = [g for g in grid_gain if g["setting"] != "clean"]
        ys = np.arange(len(gs))[::-1]
        for y, g in zip(ys, gs):
            c = "#2a9d5c" if g["gain_lo"] > 0 else ("#d9480f" if g["gain_hi"] < 0 else "#8a8a86")
            ax.plot([g["gain_lo"], g["gain_hi"]], [y, y], color=c, lw=2)
            ax.plot(g["gain_points"], y, "o", color=c, ms=4)
        ax.axvline(0, color="#555", lw=0.8)
        ax.set_yticks(ys, [label(g["setting"]) for g in gs], fontsize=7)
        ax.set_xlabel("fixture-tuned minus stock, points (95% CI)", fontsize=9)
        ax.set_title("the same policies under every other fault", fontsize=10)
        ax.grid(axis="x", color="#ececea")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def label(setting):
    if setting == "clean":
        return "clean"
    kind, lvl = setting.rsplit("_", 1)
    v = float(lvl)
    unit = {"act_lag": f"{v:g} tick" + "s" * (v != 1), "pose_lag": f"{v:g} tick" + "s" * (v != 1),
            "ft_offset": f"{v:g} N", "fixture_offset": f"{v:g} mm"}.get(kind, f"{100 * v:.0f}%")
    return f"{FAULTS[kind][0]}, {unit}"


def grid_cost(gain):
    worse = [g for g in gain if g["gain_hi"] < 0 and -g["gain_points"] >= MIN_DROP]
    return ["", f"Settings where fine-tuning cost at least {MIN_DROP:g} points (CI excludes zero): "
            + (", ".join(label(g["setting"]) for g in worse) or "none") + "."]


def summary_md(rows, gains, grid_gain, long_gain=None, slow=(), slow_gain=()):
    lines = ["# Assembly cell: the misplaced fixture", "",
             "Generated by `python -m study.cell.fixture`; do not edit by hand.", "",
             ("Every setting runs on the same 1,024 eval layouts with the arm homed before each reset, so all "
              "comparisons are paired. Fixture-tuned = each stock policy fine-tuned for 100 more iterations on "
              "episodes that are clean (30%) or have a fixture offset of 0-6 mm. Peck search = the cell lifts the peg "
              "and moves its socket estimate around a 5 mm ring whenever the peg stalls on the socket face "
              "(`configs/cell/search.yaml`). The 200 its and 300 its rows continue the same fine-tuning."), ""]
    levels = sorted({r["level"] for r in rows if r["fault"] != "clean"})
    head = "| policy | clean | " + " | ".join(f"{lvl:g} mm" for lvl in levels) + " |"
    lines += ["## Success, % (95% CI)", "", head, "|---|" + "---|" * (len(levels) + 1)]
    for arm in [a for a in LABELS if any(r["arm"] == a for r in rows)]:
        rs = {r["setting"]: r for r in rows if r["arm"] == arm}
        cells = [rs["clean"]] + [next(r for r in rs.values() if r["level"] == lvl and r["fault"] != "clean") for lvl in levels]
        lines.append(f"| {LABELS[arm]} | " + " | ".join(
            f"{100 * r['rate']:.1f} ({100 * r['wilson_lo']:.0f}-{100 * r['wilson_hi']:.0f})" for r in cells) + " |")
    lines += ["", f"## False done @{PRIMARY}, %", "", head, "|---|" + "---|" * (len(levels) + 1)]
    for arm in [a for a in LABELS if any(r["arm"] == a for r in rows)]:
        rs = {r["setting"]: r for r in rows if r["arm"] == arm}
        cells = [rs["clean"]] + [next(r for r in rs.values() if r["level"] == lvl and r["fault"] != "clean") for lvl in levels]
        lines.append(f"| {LABELS[arm]} | " + " | ".join(f"{100 * r[f'false_done@{PRIMARY}']:.1f}" for r in cells) + " |")
    lines += ["", "## Paired differences, points (95% CI)", "", "| comparison | setting | difference |", "|---|---|---|"]
    for g in gains:
        lines.append(f"| {LABELS[g['a']]} minus {LABELS[g['b']]} | {label(g['setting'])} "
                     f"| {g['gain_points']:+.1f} ({g['gain_lo']:+.1f} to {g['gain_hi']:+.1f}) |")
    if grid_gain:
        lines += ["", "## Fixture-tuned minus stock on the full fault grid", "",
                  "| setting | difference, points (95% CI) |", "|---|---|"]
        lines += [f"| {label(g['setting'])} | {g['gain_points']:+.1f} ({g['gain_lo']:+.1f} to {g['gain_hi']:+.1f}) |"
                  for g in grid_gain]
        lines += grid_cost(grid_gain)
    for title, gain in (long_gain or {}).items():
        lines += ["", f"## Fixture-tuned ({title}) minus stock on the full fault grid", "",
                  "| setting | difference, points (95% CI) |", "|---|---|"]
        lines += [f"| {label(g['setting'])} | {g['gain_points']:+.1f} ({g['gain_lo']:+.1f} to {g['gain_hi']:+.1f}) |"
                  for g in gain]
        lines += grid_cost(gain)
    if slow:
        lines += ["", "## 20 s episodes instead of 10 s", "",
                  ("Same policies and layouts; the policies never trained past 10 s. Median ticks is when the peg "
                   "first seated, among the episodes that end seated (15 ticks per second)."), "",
                  "| policy | setting | 10 s | 20 s | difference, points (95% CI) | median ticks |", "|---|---|---|---|---|---|"]
        lines += [f"| {LABELS[g['arm']]} | {label(g['setting'])} | {100 * g['rate_10s']:.1f} | {100 * g['rate_20s']:.1f} "
                  f"| {g['gain_points']:+.1f} ({g['gain_lo']:+.1f} to {g['gain_hi']:+.1f}) | {g['median_ticks_20s']:.0f} |"
                  for g in slow]
    if slow_gain:
        lines += ["", "## Paired differences with 20 s episodes, points (95% CI)", "",
                  "| comparison | setting | difference |", "|---|---|---|"]
        lines += [f"| {LABELS[g['a']]} minus {LABELS[g['b']]} | {label(g['setting'])} "
                  f"| {g['gain_points']:+.1f} ({g['gain_lo']:+.1f} to {g['gain_hi']:+.1f}) |" for g in slow_gain]
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="results/cell/fixture")
    ap.add_argument("--grid-dir", default="results/cell/fixture_grid")
    ap.add_argument("--long-dir", default="results/cell/fixture_long")
    ap.add_argument("--long-grid-dir", default="results/cell/fixture_long_grid")
    ap.add_argument("--time-dir", default="results/cell/fixture_20s")
    ap.add_argument("--out", default="results/cell")
    ap.add_argument("--figures", default="docs/figures")
    a = ap.parse_args()
    runs = load(a.eval_dir)
    if not runs:
        raise SystemExit(f"no evals in {a.eval_dir}")
    if Path(a.long_dir).exists():
        runs.update(load(a.long_dir))
    rows = rows_for(runs)
    gains = []
    for x, y in (("fixture", "stock"), ("aware", "stock"), ("stock+peck", "stock"),
                 ("fixture+peck", "fixture"), ("aware+peck", "aware"),
                 ("fixture200", "fixture"), ("fixture300", "fixture"), ("fixture300", "stock"),
                 ("fixture20", "fixture"), ("fixture20", "stock")):
        gains += versus(runs, x, y)
    grid = load(a.grid_dir) if Path(a.grid_dir).exists() else {}
    grid_gain = versus(grid, "fixture", "stock")
    if Path(a.long_grid_dir).exists():
        grid.update(load(a.long_grid_dir))
    long_gain = {"300 its": versus(grid, "fixture300", "stock"), "20 s episodes": versus(grid, "fixture20", "stock")}
    long_gain = {k: v for k, v in long_gain.items() if v}
    slow_runs = load(a.time_dir) if Path(a.time_dir).exists() else {}
    slow = longer_episodes(runs, slow_runs) if slow_runs else []
    slow_gain = versus(slow_runs, "fixture20", "fixture") + versus(slow_runs, "fixture20", "stock")
    out = Path(a.out)
    (out / "fixture.json").write_text(json.dumps({"rows": rows, "differences": gains, "grid": grid_gain,
                                                  "grid_long": long_gain, "episode_20s": slow,
                                                  "differences_20s": slow_gain}, indent=1))
    (out / "fixture.md").write_text(summary_md(rows, gains, grid_gain, long_gain, slow, slow_gain))
    figure(rows, grid_gain, Path(a.figures) / "cell_fixture.png")
    print((out / "fixture.md").read_text())


if __name__ == "__main__":
    main()
