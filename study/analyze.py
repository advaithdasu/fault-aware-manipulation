"""Turn grid results into dose-response and detection tables, figures, and a summary.

    python -m study.analyze --tier 1     # dose-response and detection
    python -m study.analyze --tier cam   # detection only (camera defects)
    python -m study.analyze --tier rl    # Tier 2 recovery curves

Reads results/eval, results/scan and the injection manifests. Writes JSON tables and a markdown
summary under results/, and figures under docs/figures/.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

DEFECT_CHECK = {"D1": "lag", "D2": "timing", "D3": "frozen", "D4": "sync", "D5": "sync", "D6": "stale", "D7": "sync"}
DEFECT_NAME = {
    "D1": "action latency", "D2": "dropped ticks", "D3": "frozen joints", "D4": "timing jitter",
    "D5": "camera lag", "D6": "stale camera", "D7": "camera clock drift",
}
LEVEL_UNIT = {"D1": "ticks", "D2": "share of ticks", "D3": "share of ticks", "D4": "ticks (std)",
              "D5": "ticks", "D6": "share of ticks", "D7": "ticks"}


def score(defect: str, ep: dict) -> float:
    """One number per episode, higher = more evidence of this defect. Calibration thresholds this."""
    f = ep["findings"]

    def top(kind, stream=None):
        vals = [x["value"] for x in f if x["kind"] == kind and (stream is None or x["stream"] == stream) and x["value"] is not None]
        return max(vals, default=0.0)

    if defect == "D1":
        lag = ep["measurements"].get("lag", {}).get("lag_ticks")
        return -lag if lag is not None else float("nan")
    if defect == "D2":
        return top("dropped_pct")
    if defect == "D3":
        return top("frozen_ms")
    if defect == "D4":
        return top("spread_ms", "state")
    if defect == "D5":
        return max(top("age_ms", s) for s in ("front", "wrist", "table")) if f else 0.0
    if defect == "D6":
        return max(top("stall_ms"), top("video_stall_ms"))
    if defect == "D7":
        return top("drift_ms")
    raise KeyError(defect)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def paired_bootstrap(cell: np.ndarray, ctrl: np.ndarray, reps=4000, seed=0):
    """cell, ctrl: (seeds, envs) 0/1 arrays on the same eval envs.

    Resamples envs jointly and training seeds within each arm. Returns the 95% CI of the difference
    in points.
    """
    rng = np.random.default_rng(seed)
    E = cell.shape[1]
    out = np.empty(reps)
    for r in range(reps):
        e = rng.integers(0, E, E)
        sc = rng.integers(0, cell.shape[0], cell.shape[0])
        sk = rng.integers(0, ctrl.shape[0], ctrl.shape[0])
        out[r] = cell[np.ix_(sc, e)].mean() - ctrl[np.ix_(sk, e)].mean()
    return 100 * np.percentile(out, 2.5), 100 * np.percentile(out, 97.5)


def tier_dir(tier):
    return "t1" if str(tier) == "1" else str(tier)


def parse_name(name: str):
    if name == "control":
        return "control", 0.0, 1.0
    d, lv, f = name.split("_")
    return d, float(lv), float(f[1:])


def load_evals(tier):
    runs = defaultdict(dict)
    for p in sorted(Path(f"results/eval/{tier_dir(tier)}").glob("*.json")):
        name, seed = p.stem.rsplit("_s", 1)
        runs[name][int(seed)] = json.loads(p.read_text())
    return runs


def dose_response(tier, grid):
    runs = load_evals(tier)
    if "control" not in runs:
        raise SystemExit(f"no control results in results/eval/{tier_dir(tier)}")
    ctrl_runs = runs["control"]
    ctrl = np.array([ctrl_runs[s]["success"] for s in sorted(ctrl_runs)])
    ref_hash = next(iter(ctrl_runs.values()))["init_hash"]
    min_drop = grid["harm_min_drop"]
    rows, warnings = [], []

    for name, by_seed in sorted(runs.items()):
        for s, r in by_seed.items():
            if r["init_hash"] != ref_hash:
                warnings.append(f"{name} seed {s}: eval initial states differ from control; pairing broken")
        d, lv, frac = parse_name(name)
        mat = np.array([by_seed[s]["success"] for s in sorted(by_seed)])
        k, n = int(mat.sum()), mat.size
        lo, hi = wilson(k, n)
        row = {
            "name": name, "defect": d, "level": lv, "fraction": frac,
            "seeds": sorted(by_seed), "seed_rates": [float(x) for x in mat.mean(1)],
            "rollouts": n, "successes": k, "rate": k / n, "wilson_lo": lo, "wilson_hi": hi,
        }
        fps = by_seed[sorted(by_seed)[0]]["rates"]["fps"]
        if LEVEL_UNIT.get(d, "").startswith("ticks"):
            row["level_ms"] = lv / fps * 1e3
        if d != "control":
            diff = 100 * (mat.mean() - ctrl.mean())
            dlo, dhi = paired_bootstrap(mat, ctrl)
            row.update({"diff_points": diff, "diff_lo": dlo, "diff_hi": dhi, "harmful": bool(dhi < 0 and -diff >= min_drop)})
        rows.append(row)
    seed_spread = 100 * (ctrl.mean(1).max() - ctrl.mean(1).min()) if len(ctrl) > 1 else None
    return {
        "tier": tier,
        "harm_rule": f"harmful = 95% CI of the drop excludes zero and the drop is at least {min_drop} points",
        "control": {"rate": float(ctrl.mean()), "seed_rates": [float(x) for x in ctrl.mean(1)], "seed_spread_points": seed_spread},
        "rows": rows,
        "warnings": warnings,
    }


def detection(tier, scan_dir=None):
    out = {"control": None, "cells": []}
    for p in sorted(Path(scan_dir or f"results/scan/{tier_dir(tier)}").glob("*.json")):
        name = p.stem
        d, lv, frac = parse_name(name)
        scan = json.loads(p.read_text())
        man_path = Path(f"data/injected/{tier_dir(tier)}/{name}/ground_truth_defects.json")
        manifest = json.loads(man_path.read_text())["episodes"] if man_path.exists() else {}
        eps = {e["episode"]: e for e in scan["episodes"]}
        affected = [k for k, m in manifest.items() if m["affected"]]
        clean = [k for k in eps if k not in set(affected)]

        def rate(keys, pred):
            keys = [k for k in keys if k in eps]
            return (sum(pred(eps[k]) for k in keys) / len(keys)) if keys else None

        flagged_any = lambda e: e["verdict"] in ("check", "problem")  # noqa: E731
        by_check = {
            c: (lambda e, c=c: any(f["check"] == c and f["severity"] != "info" for f in e["findings"]))
            for c in ("timing", "sync", "stale", "frozen", "jumps", "lag", "missing", "idle")
        }
        row = {
            "name": name, "defect": d, "level": lv, "fraction": frac,
            "episodes": len(eps), "affected": len(affected),
            "time_modes": scan["summary"]["time_modes"],
            "flag_rate_affected": rate(affected, flagged_any),
            "flag_rate_unaffected": rate(clean, flagged_any),
            "by_check_affected": {c: rate(affected, fn) for c, fn in by_check.items()},
            "by_check_unaffected": {c: rate(clean, fn) for c, fn in by_check.items()},
        }
        if d == "control":
            row["scores"] = {D: [score(D, e) for e in scan["episodes"]] for D in DEFECT_CHECK}
            out["control"] = row
        else:
            row["expected_check"] = DEFECT_CHECK[d]
            row["recall"] = row["flag_rate_affected"]
            row["recall_expected_check"] = row["by_check_affected"][DEFECT_CHECK[d]]
            row["scores_affected"] = [score(d, eps[k]) for k in affected if k in eps]
            row["scores_unaffected"] = [score(d, eps[k]) for k in clean]
            out["cells"].append(row)
    if out["control"]:
        out["false_positive_rate"] = out["control"]["flag_rate_unaffected"]
    return out


def figures(dr, det, tier, outdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in dr["rows"] if r["defect"] != "control" and r["fraction"] == 1.0] if dr else []
    defects = sorted({r["defect"] for r in rows} or {c["defect"] for c in det["cells"]})
    if not defects:
        return []
    paths = []
    if rows:
        paths.append(dose_figure(dr, rows, defects, outdir / f"dose_response_{tier_dir(tier)}.png", plt))
    cells = [c for c in det["cells"] if c["fraction"] == 1.0]
    if cells:
        paths.append(recall_figure(cells, defects, outdir / f"recall_{tier_dir(tier)}.png", plt))
    return paths


def dose_figure(dr, rows, defects, p, plt):
    ctrl = dr["control"]["rate"] * 100
    c = next(r for r in dr["rows"] if r["defect"] == "control")
    fig, axes = plt.subplots(1, len(defects), figsize=(3.2 * len(defects), 3.0), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], defects):
        rs = sorted([r for r in rows if r["defect"] == d], key=lambda r: r["level"])
        x = [0.0] + [r["level"] for r in rs]
        y = [ctrl] + [100 * r["rate"] for r in rs]
        lo = [100 * c["wilson_lo"]] + [100 * r["wilson_lo"] for r in rs]
        hi = [100 * c["wilson_hi"]] + [100 * r["wilson_hi"] for r in rs]
        ax.axhline(ctrl, color="#9a9a9a", lw=1, ls="--", zorder=1)
        ax.fill_between(x, lo, hi, color="#257de0", alpha=0.15, lw=0)
        ax.plot(x, y, color="#257de0", lw=2, marker="o", ms=5, zorder=3)
        for r in rs:
            if r.get("harmful"):
                ax.plot(r["level"], 100 * r["rate"], "o", ms=9, mfc="none", mec="#dc3c3d", mew=2, zorder=4)
        ax.set_title(f"{d} {DEFECT_NAME[d]}", fontsize=10)
        ax.set_xlabel(LEVEL_UNIT[d], fontsize=9)
        ax.grid(axis="y", color="#ececea")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("success rate (%)")
    axes[0][0].set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def recall_figure(cells, defects, p, plt):
    fig, axes = plt.subplots(1, len(defects), figsize=(3.2 * len(defects), 2.6), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], defects):
        cs = sorted([c for c in cells if c["defect"] == d], key=lambda c: c["level"])
        ax.plot([c["level"] for c in cs], [100 * (c["recall"] or 0) for c in cs], color="#257de0", lw=2, marker="o", ms=5, label="any check")
        ax.plot([c["level"] for c in cs], [100 * (c["recall_expected_check"] or 0) for c in cs], color="#f47230", lw=2, marker="s", ms=5, label=f"{DEFECT_CHECK[d]} check")
        ax.set_title(f"{d} {DEFECT_NAME[d]}", fontsize=10)
        ax.set_xlabel(LEVEL_UNIT[d], fontsize=9)
        ax.grid(axis="y", color="#ececea")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    axes[0][0].set_ylabel("episodes flagged (%)")
    axes[0][0].set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def summary_md(dr, det, tier):
    lines = [f"# Tier {tier} results", "", "Generated by `python -m study.analyze`; do not edit by hand.", "",
             f"Control success: {100 * dr['control']['rate']:.1f}% (per seed: {', '.join(f'{100 * x:.0f}' for x in dr['control']['seed_rates'])}).",
             f"Rule: {dr['harm_rule']}.", ""]
    lines += ["| defect | level | episodes affected | success % (95% CI) | change vs control, points (95% CI) | harmful | flagged % | expected check % |",
              "|---|---|---|---|---|---|---|---|"]
    det_by = {c["name"]: c for c in det["cells"]}
    for r in sorted(dr["rows"], key=lambda r: (r["defect"], r["fraction"], r["level"])):
        if r["defect"] == "control":
            continue
        c = det_by.get(r["name"], {})
        lvl = f"{r['level']:g}" + (f" ({r['level_ms']:.0f} ms)" if "level_ms" in r else "")
        frac = "all" if r["fraction"] == 1.0 else f"{100 * r['fraction']:.0f}%"
        pct = lambda v: "–" if v is None else f"{100 * v:.0f}"  # noqa: E731
        lines.append(
            f"| {r['defect']} {DEFECT_NAME[r['defect']]} | {lvl} | {frac} | {100 * r['rate']:.1f} ({100 * r['wilson_lo']:.0f}–{100 * r['wilson_hi']:.0f}) "
            f"| {r['diff_points']:+.1f} ({r['diff_lo']:+.1f} to {r['diff_hi']:+.1f}) | {'yes' if r['harmful'] else 'no'} "
            f"| {pct(c.get('recall'))} | {pct(c.get('recall_expected_check'))} |"
        )
    if det.get("false_positive_rate") is not None:
        lines += ["", f"epcheck false-positive rate on the control dataset: {100 * det['false_positive_rate']:.1f}% of episodes flagged."]
    if dr["warnings"]:
        lines += ["", "Warnings:"] + [f"- {w}" for w in dr["warnings"]]
    return "\n".join(lines) + "\n"


def detection_md(det, title="Camera defects: detection", cmd="--tier cam",
                 note="No policy is trained on these datasets, so there is no damage measurement."):
    pct = lambda v: "–" if v is None else f"{100 * v:.0f}"  # noqa: E731
    lines = [f"# {title}", "", f"Generated by `python -m study.analyze {cmd}`; do not edit by hand.", *([note] if note else []), "",
             "| defect | level | episodes affected | flagged % | expected check % |", "|---|---|---|---|---|"]
    for c in sorted(det["cells"], key=lambda c: (c["defect"], c["fraction"], c["level"])):
        lines.append(f"| {c['defect']} {DEFECT_NAME[c['defect']]} | {c['level']:g} | {c['affected']} | {pct(c['recall'])} | {pct(c['recall_expected_check'])} |")
    if det.get("false_positive_rate") is not None:
        lines += ["", f"epcheck false-positive rate on the control dataset: {100 * det['false_positive_rate']:.1f}% of episodes flagged."]
    return "\n".join(lines) + "\n"


# Tier 2: residual RL

def parse_rl_name(stem: str):
    """'D1_1_f1_s0_r1_u100' -> ('D1_1_f1_s0', 1, 100)"""
    base, rest = stem.rsplit("_r", 1)
    seed, updates = rest.split("_u")
    return base, int(seed), int(updates)


def recovery():
    t1 = {p.stem: json.loads(p.read_text()) for p in Path("results/eval/t1").glob("*.json")}
    ctrl = [v for k, v in t1.items() if k.startswith("control_s")]
    if not ctrl:
        raise SystemExit("no Tier 1 control results in results/eval/t1")
    target = float(np.mean([c["success"] for c in ctrl]))
    runs = defaultdict(lambda: defaultdict(dict))
    for p in sorted(Path("results/eval/rl").glob("*.json")):
        b, seed, u = parse_rl_name(p.stem)
        runs[b][u][seed] = json.loads(p.read_text())
    rows, warnings = [], []
    for b in sorted(runs):
        if b not in t1:
            warnings.append(f"{b}: no Tier 1 result for the base policy")
            continue
        base = np.array([t1[b]["success"]])
        curve = []
        for u in sorted(runs[b]):
            by_seed = runs[b][u]
            for s, r in by_seed.items():
                if r["init_hash"] != t1[b]["init_hash"]:
                    warnings.append(f"{b} seed {s} at {u} updates: eval layouts differ from the base policy's; pairing broken")
            mat = np.array([by_seed[s]["success"] for s in sorted(by_seed)])
            lo, hi = wilson(int(mat.sum()), mat.size)
            glo, ghi = paired_bootstrap(mat, base)
            curve.append({"updates": u, "env_steps": next(iter(by_seed.values()))["env_steps"], "seeds": sorted(by_seed),
                          "seed_rates": [float(x) for x in mat.mean(1)], "rate": float(mat.mean()), "wilson_lo": lo, "wilson_hi": hi,
                          "gain_points": 100 * float(mat.mean() - base.mean()), "gain_lo": glo, "gain_hi": ghi})
        d, lv, frac = parse_name(b.rsplit("_s", 1)[0])
        rows.append({"base": b, "defect": d, "level": lv, "fraction": frac, "base_rate": float(base.mean()), "curve": curve,
                     "steps_to_clean_bc": next((c["env_steps"] for c in curve if c["rate"] >= target), None)})
    return {"clean_bc_rate": target, "clean_bc_runs": sorted(k for k in t1 if k.startswith("control_s")),
            "rows": rows, "warnings": warnings}


def recovery_md(rec):
    lines = ["# Tier 2: residual RL on Tier 1 policies", "", "Generated by `python -m study.analyze --tier rl`; do not edit by hand.", "",
             f"Clean-data imitation policy (Tier 1 control, all seeds): {100 * rec['clean_bc_rate']:.1f}% success. "
             "Gain is paired against the same base policy on the same 100 eval layouts; RL seeds pooled.", "",
             "| base policy | base success % | after RL % (95% CI) | gain, points (95% CI) | env steps | steps to reach clean level |",
             "|---|---|---|---|---|---|"]
    for r in rec["rows"]:
        if not r["curve"]:
            continue
        c = r["curve"][-1]
        label = "control" if r["defect"] == "control" else f"{r['defect']} {DEFECT_NAME[r['defect']]} {r['level']:g}"
        reach = "not reached" if r["steps_to_clean_bc"] is None else f"{r['steps_to_clean_bc'] / 1e6:.1f} M"
        lines.append(f"| {label} | {100 * r['base_rate']:.0f} | {100 * c['rate']:.1f} ({100 * c['wilson_lo']:.0f}–{100 * c['wilson_hi']:.0f}) "
                     f"| {c['gain_points']:+.1f} ({c['gain_lo']:+.1f} to {c['gain_hi']:+.1f}) | {c['env_steps'] / 1e6:.1f} M | {reach} |")
    if rec["warnings"]:
        lines += ["", "Warnings:"] + [f"- {w}" for w in rec["warnings"]]
    return "\n".join(lines) + "\n"


def recovery_figure(rec, p):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rec["rows"] if r["curve"]]
    if not rows:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(rows), figsize=(3.0 * len(rows), 3.0), sharey=True, squeeze=False)
    for ax, r in zip(axes[0], rows):
        x = [0.0] + [c["env_steps"] / 1e6 for c in r["curve"]]
        y = [100 * r["base_rate"]] + [100 * c["rate"] for c in r["curve"]]
        lo = [y[0]] + [100 * c["wilson_lo"] for c in r["curve"]]
        hi = [y[0]] + [100 * c["wilson_hi"] for c in r["curve"]]
        ax.axhline(100 * rec["clean_bc_rate"], color="#9a9a9a", lw=1, ls="--", zorder=1)
        ax.fill_between(x, lo, hi, color="#257de0", alpha=0.15, lw=0)
        ax.plot(x, y, color="#257de0", lw=2, marker="o", ms=4, zorder=3)
        title = "control" if r["defect"] == "control" else f"{r['defect']} {r['level']:g}"
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("RL env steps (M)", fontsize=9)
        ax.grid(axis="y", color="#ececea")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("success rate (%)")
    axes[0][0].set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="1", choices=["1", "cam", "rl"])
    ap.add_argument("--grid", default="configs/grid.yaml")
    ap.add_argument("--figures", default="docs/figures")
    ap.add_argument("--scans", help="scan directory to score instead of results/scan/<tier> (detection only)")
    ap.add_argument("--tag", help="suffix for the outputs of a --scans run")
    a = ap.parse_args()
    grid = yaml.safe_load(Path(a.grid).read_text())
    Path("results").mkdir(exist_ok=True)
    td = tier_dir(a.tier)

    if a.tier == "rl":
        rec = recovery()
        Path("results/recovery_rl.json").write_text(json.dumps(rec, indent=1))
        Path("results/summary_rl.md").write_text(recovery_md(rec))
        fig = recovery_figure(rec, Path(a.figures) / "recovery_rl.png")
        print(f"wrote results/recovery_rl.json, results/summary_rl.md{', ' + str(fig) if fig else ''}")
        return

    if a.scans:
        tag = f"_{a.tag}" if a.tag else ""
        det = detection(a.tier, a.scans)
        Path(f"results/detection_{td}{tag}.json").write_text(json.dumps(det, indent=1))
        cmd = f"--tier {a.tier} --scans {a.scans}" + (f" --tag {a.tag}" if a.tag else "")
        Path(f"results/summary_{td}{tag}.md").write_text(detection_md(det, f"Detection from {a.scans}", cmd, ""))
        print(f"wrote results/detection_{td}{tag}.json, results/summary_{td}{tag}.md")
        return

    det = detection(a.tier)
    Path(f"results/detection_{td}.json").write_text(json.dumps(det, indent=1))
    if a.tier == "cam":
        Path(f"results/summary_{td}.md").write_text(detection_md(det))
        dr = None
    else:
        dr = dose_response(a.tier, grid)
        Path(f"results/dose_response_{td}.json").write_text(json.dumps(dr, indent=1))
        Path(f"results/summary_{td}.md").write_text(summary_md(dr, det, a.tier))
    for p in figures(dr, det, a.tier, Path(a.figures)):
        print(f"wrote {p}")
    print(f"wrote results/detection_{td}.json, results/summary_{td}.md" + (f", results/dose_response_{td}.json" if dr else ""))


if __name__ == "__main__":
    main()
