"""Two faults at once: does a pair of tolerable faults stay tolerable?

    python -m study.cell.pairs

Reads results/cell/pairs/; writes results/cell/pairs.{md,json} and docs/figures/cell_pairs.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from study.analyze import paired_bootstrap, wilson
from study.cell.analyze import ARMS, FAULTS, MIN_DROP, PRIMARY, false_done, load, stack

SHORT = {"act_lag": "latency", "act_drop": "lost cmds", "ft_offset": "F/T offset", "ft_stale": "F/T stalls",
         "pose_lag": "pose lag", "fixture_offset": "fixture"}


def interaction(ab, a, b, clean, reps=4000, seed=0):
    """Pair drop minus the two single drops added, in points, with a 95% CI.

    Positive means the pair costs more than the two faults separately. All four are (seeds, envs)
    arrays on the same layouts, so envs and seeds are resampled jointly.
    """
    def stat(x_ab, x_a, x_b, x_c):
        return 100 * ((x_c - x_ab) - (x_c - x_a) - (x_c - x_b))

    point = stat(ab.mean(), a.mean(), b.mean(), clean.mean())
    rng = np.random.default_rng(seed)
    S, E = ab.shape
    out = np.empty(reps)
    for r in range(reps):
        e, s = rng.integers(0, E, E), rng.integers(0, S, S)
        ix = np.ix_(s, e)
        out[r] = stat(ab[ix].mean(), a[ix].mean(), b[ix].mean(), clean[ix].mean())
    return point, float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def table(runs):
    rows = []
    for arm, seeds in runs.items():
        settings = next(iter(seeds.values()))[0]["settings"]
        ok = {n: stack(seeds, n, "success").astype(float) for n in settings}
        clean = ok["clean"]
        single = {next(iter(s["faults"])): n for n, s in settings.items() if len(s["faults"]) == 1}
        for name, s in settings.items():
            x = ok[name]
            k, n = int(x.sum()), x.size
            lo, hi = wilson(k, n)
            r = {"arm": arm, "setting": name, "faults": s["faults"], "seeds": len(seeds), "n": n, "rate": k / n,
                 "wilson_lo": lo, "wilson_hi": hi, f"false_done@{PRIMARY}": float(false_done(seeds, name).mean())}
            if name != "clean":
                d = 100 * (x.mean() - clean.mean())
                dlo, dhi = paired_bootstrap(x, clean)
                r.update({"diff_points": d, "diff_lo": dlo, "diff_hi": dhi, "harmful": bool(dhi < 0 and -d >= MIN_DROP)})
            if len(s["faults"]) == 2:
                fa, fb = s["faults"]
                p, plo, phi = interaction(x, ok[single[fa]], ok[single[fb]], clean)
                r.update({"extra_points": p, "extra_lo": plo, "extra_hi": phi,
                          "additive_drop": -100 * ((ok[single[fa]].mean() - clean.mean()) + (ok[single[fb]].mean() - clean.mean()))})
            rows.append(r)
    return rows


def gains(runs):
    if "stock" not in runs or "aware" not in runs:
        return []
    out = []
    for name in next(iter(runs["stock"].values()))[0]["settings"]:
        a = stack(runs["aware"], name, "success").astype(float)
        b = stack(runs["stock"], name, "success").astype(float)
        lo, hi = paired_bootstrap(a, b)
        out.append({"setting": name, "gain_points": 100 * (a.mean() - b.mean()), "gain_lo": lo, "gain_hi": hi})
    return out


def figure(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = list(FAULTS)
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    fig, axes = plt.subplots(1, len(arms), figsize=(5.2 * len(arms), 4.9), squeeze=False)
    for ax, arm in zip(axes[0], arms):
        m = np.full((6, 6), np.nan)
        harmful = np.zeros((6, 6), bool)
        for r in rows:
            if r["arm"] != arm or not r["faults"]:
                continue
            ks = [kinds.index(k) for k in r["faults"]]
            i, j = (ks[0], ks[0]) if len(ks) == 1 else (max(ks), min(ks))
            m[i, j] = 100 * r["rate"]
            harmful[i, j] = r["harmful"]
        im = ax.imshow(m, cmap="cividis", vmin=70, vmax=100)
        for i in range(6):
            for j in range(i + 1):
                if np.isnan(m[i, j]):
                    continue
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if m[i, j] < 86 else "black",
                        fontweight="bold" if harmful[i, j] else "normal")
                if harmful[i, j]:
                    ax.add_patch(plt.Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, lw=1.6, ec="#e8590c"))
        ax.set_xticks(range(6), [SHORT[k] for k in kinds], rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(6), [SHORT[k] for k in kinds], fontsize=8)
        clean = next(r for r in rows if r["arm"] == arm and not r["faults"])
        ax.set_title(f"{ARMS[arm]} (clean {100 * clean['rate']:.0f}%)", fontsize=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="success (%)")
    fig.text(0.01, 0.01, "diagonal: one fault; below it: both at once. Boxed: harmful (drop >= 10 points, CI excludes 0).",
             fontsize=7.5, color="#555")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def label(faults):
    return " + ".join(f"{SHORT[k]} {v:g}" for k, v in faults.items()) or "clean"


def summary_md(rows, gain):
    lines = ["# Assembly cell: two faults at once", "",
             "Generated by `python -m study.cell.pairs`; do not edit by hand.", "",
             ("Each fault is at the largest level that wasn't harmful on its own for stock FORGE in the main grid "
              "(`configs/cell/pairs.yaml`). Every setting runs on the same 1,024 layouts with the arm homed before "
              f"each reset. Harmful = the 95% CI of the drop excludes zero and the drop is at least {MIN_DROP:g} points. "
              "Extra = the pair's drop minus the two single drops added; positive means the faults make each other worse."), ""]
    for arm, name in ARMS.items():
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        lines += [f"## {name} ({rs[0]['seeds']} seeds, {rs[0]['n']} episodes per setting)", "",
                  f"| setting | success % (95% CI) | change, points (95% CI) | harmful | sum of single drops | extra, points (95% CI) | false done @{PRIMARY}, % |",
                  "|---|---|---|---|---|---|---|"]
        for r in rs:
            fd = 100 * r[f"false_done@{PRIMARY}"]
            base = f"| {label(r['faults'])} | {100 * r['rate']:.1f} ({100 * r['wilson_lo']:.0f}-{100 * r['wilson_hi']:.0f}) "
            if not r["faults"]:
                lines.append(base + f"| | | | | {fd:.1f} |")
                continue
            ch = f"{r['diff_points']:+.1f} ({r['diff_lo']:+.1f} to {r['diff_hi']:+.1f})"
            if "extra_points" in r:
                ex = f"| {-r['additive_drop']:+.1f} | {r['extra_points']:+.1f} ({r['extra_lo']:+.1f} to {r['extra_hi']:+.1f}) "
            else:
                ex = "| | "
            lines.append(base + f"| {ch} | {'yes' if r['harmful'] else 'no'} {ex}| {fd:.1f} |")
        pairs = [r for r in rs if len(r["faults"]) == 2]
        singles = [r for r in rs if len(r["faults"]) == 1]
        worse = [r for r in pairs if r["extra_lo"] > 0]
        lines += ["", (f"{sum(r['harmful'] for r in singles)} of {len(singles)} single faults and "
                       f"{sum(r['harmful'] for r in pairs)} of {len(pairs)} pairs are harmful. "
                       f"In {len(worse)} of {len(pairs)} pairs the faults make each other worse "
                       "(CI of the extra drop above zero)."), ""]
    if gain:
        lines += ["## Fault-aware minus stock", "", "| setting | success gain, points (95% CI) |", "|---|---|"]
        lines += [f"| {label(next(r['faults'] for r in rows if r['setting'] == g['setting']))} "
                  f"| {g['gain_points']:+.1f} ({g['gain_lo']:+.1f} to {g['gain_hi']:+.1f}) |" for g in gain]
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="results/cell/pairs")
    ap.add_argument("--out", default="results/cell")
    ap.add_argument("--figures", default="docs/figures")
    a = ap.parse_args()
    runs = load(a.eval_dir)
    if not runs:
        raise SystemExit(f"no evals in {a.eval_dir}")
    rows = table(runs)
    gain = gains(runs)
    out = Path(a.out)
    (out / "pairs.json").write_text(json.dumps({"rows": rows, "aware_minus_stock": gain}, indent=1))
    (out / "pairs.md").write_text(summary_md(rows, gain))
    figure(rows, Path(a.figures) / "cell_pairs.png")
    print((out / "pairs.md").read_text())


if __name__ == "__main__":
    main()
