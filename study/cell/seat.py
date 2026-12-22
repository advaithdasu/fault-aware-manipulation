"""A seat check the cell can actually run, from fingertip depth.

    python -m study.cell.seat

Reads results/cell/seat_cal/ (clean runs for the threshold) and results/cell/seat/; writes
results/cell/seat.{md,json}. The traces in seat/ are too big to commit, see scripts/reproduce_cell.sh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from study.analyze import wilson
from study.cell.analyze import load
from study.cell.retry import DONE, HZ, LABELS, TIMEOUTS, label, paired

DWELL = 3          # ticks the depth must hold, 0.2 s
SETTLE = 7         # "peg stopped": the height moved less than SETTLE_MM over this many ticks
SETTLE_MM = 0.5
PCT = 99           # threshold: share of seated ticks that pass
SOCKET_MM = 25.0
OFF_AXIS_MM = 2.5  # a peg this far off can't be in the hole
SWEEP = (50, 90, 95, 99, 99.9)
COMPARE = (("depth", "seat"), ("settled", "seat"), ("pred+depth", "pred"), ("settled", "pred"))
RULES = {"pred": "policy says done", "depth": "depth check", "pred+depth": "policy says done, depth confirms",
         "settled": "depth check, peg stopped", "seat": "ideal seat check"}


def held(ok, k):
    """True at tick t if ok held for the k ticks ending at t."""
    out = ok.copy()
    for i in range(1, k):
        out[:, i:] &= ok[:, :-i]
        out[:, :i] = False
    return out


def stop_at(fire, seated, timeout_s):
    """Per episode: stop tick, whether the signal fired, seated at the stop."""
    n, T = seated.shape
    last = min(int(timeout_s * HZ), T) - 1
    f = fire[:, : last + 1]
    hit = f.any(1)
    t = np.where(hit, f.argmax(1), last)
    return t, hit, seated[np.arange(n), t]


def threshold(cal, pct=PCT):
    """The depth (in m) below which pct% of truly seated ticks fall, on known-good runs."""
    h = np.concatenate([arr["clean/cell_h"][arr["clean/seated"]] for _, arr in cal.values()])
    return float(np.percentile(h, pct)) / 1e5


def still(h, k, tol):
    """True at tick t if the height moved less than tol over the k ticks before it."""
    out = np.zeros(h.shape, bool)
    out[:, k:] = np.abs(h[:, k:] - h[:, :-k]) < tol
    return out


def signals(arr, setting, thr):
    seated = arr[f"{setting}/seated"]
    h = arr[f"{setting}/cell_h"] / 1e5
    depth = held(h <= thr, DWELL)
    pred = arr[f"{setting}/pred"] >= DONE
    settled = depth & still(h, SETTLE, SETTLE_MM / 1e3)
    return seated, {"pred": pred, "depth": depth, "pred+depth": pred & depth, "settled": settled, "seat": seated}


def score(seeds, setting, rule, timeout_s, thr):
    """(seeds, envs) arrays at the stop: seated, false seat, cycle time (s), and the peg's true height
    over home and distance off the axis (mm)."""
    ok, fs, cyc, dz, xy = [], [], [], [], []
    for _, arr in seeds.values():
        seated, sig = signals(arr, setting, thr)
        t, hit, s = stop_at(sig[rule], seated, timeout_s)
        i = np.arange(len(t))
        ok.append(s)
        fs.append(hit & ~s)
        cyc.append((t + 1) / HZ)
        dz.append(arr[f"{setting}/true_dz"][i, t] / 100)
        k = f"{setting}/true_xy"
        xy.append(arr[k][i, t] / 100 if k in arr else np.full(len(t), np.nan))
    return tuple(np.stack(x) for x in (ok, fs, cyc, dz, xy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="results/cell/seat")
    ap.add_argument("--cal-dir", default="results/cell/seat_cal")
    ap.add_argument("--out", default="results/cell")
    a = ap.parse_args()
    runs, cal = load(a.eval_dir), load(a.cal_dir).get("stock", {})
    if not runs or not cal:
        raise SystemExit(f"need traces in {a.eval_dir} and {a.cal_dir}")
    thr = threshold(cal)
    cal_h = np.concatenate([arr["clean/cell_h"][arr["clean/seated"]] for _, arr in cal.values()]) / 100
    arms = [x for x in LABELS if x in runs]
    settings = list(next(iter(runs[arms[0]].values()))[0]["settings"])

    rows = []
    for arm in arms:
        for name in settings:
            for rule in RULES:
                for to in TIMEOUTS:
                    ok, fs, cyc, dz, xy = score(runs[arm], name, rule, to, thr)
                    k, n = int(ok.sum()), ok.size
                    lo, hi = wilson(k, n)
                    bad, off = dz[fs], xy[fs]
                    rows.append({"arm": arm, "setting": name, "rule": rule, "timeout_s": to, "n": n,
                                 "seated": k / n, "seated_lo": lo, "seated_hi": hi,
                                 "false_seat": float(fs.mean()), "cycle_s": float(cyc.mean()),
                                 "false_seat_mm_median": float(np.median(bad)) if bad.size else None,
                                 "false_seat_below_rim": float((bad < SOCKET_MM).mean()) if bad.size else None,
                                 "false_seat_off_axis": float((off >= OFF_AXIS_MM).mean())
                                 if bad.size and not np.isnan(off).any() else None,
                                 "false_seat_off_axis_mm_median": float(np.median(off[off >= OFF_AXIS_MM]))
                                 if bad.size and (off >= OFF_AXIS_MM).any() else None})

    # each rule against a reference rule, paired on the same episodes, 20 s timeout
    cmp = []
    for rule, ref in COMPARE:
        for arm in arms:
            for name in settings:
                x, y = score(runs[arm], name, rule, 20, thr), score(runs[arm], name, ref, 20, thr)
                c = {"rule": rule, "ref": ref, "arm": arm, "setting": name}
                for i, (key, k) in enumerate((("seated", 100), ("false_seat", 100), ("cycle_s", 1))):
                    d = (x[i].astype(float), y[i].astype(float))
                    c[key] = k * float(d[0].mean() - d[1].mean())
                    c[key + "_ci"] = [k * v for v in paired(*d)]
                cmp.append(c)

    sweep = []
    arm = "fixture" if "fixture" in runs else arms[0]
    for pct in SWEEP:
        t_ = threshold(cal, pct)
        for name in ("clean", "fixture_offset_6"):
            if name not in settings:
                continue
            ok, fs, cyc, _, _ = score(runs[arm], name, "depth", 20, t_)
            sweep.append({"arm": arm, "pct": pct, "threshold_mm": 1e3 * t_, "setting": name,
                          "seated": float(ok.mean()), "false_seat": float(fs.mean()), "cycle_s": float(cyc.mean())})

    check = {}
    ref = Path("results/cell/retry")
    for arm in arms:
        for s, (_, arr) in runs[arm].items():
            p = ref / f"{arm}_s{s}.npz"
            if p.exists():
                old = np.load(p)
                check[f"{arm}_s{s}"] = all(np.array_equal(old[f"{n}/{k}"], arr[f"{n}/{k}"])
                                           for n in settings for k in ("seated", "pred"))

    cal_info = {"threshold_mm": 1e3 * thr, "pct": PCT, "dwell_ticks": DWELL, "seated_ticks": int(cal_h.size),
                "seated_h_mm": {q: float(np.percentile(cal_h, q)) for q in (1, 50, 99)}}
    out = Path(a.out)
    (out / "seat.json").write_text(json.dumps({"calibration": cal_info, "rules": rows, "compare": cmp,
                                               "sweep": sweep, "matches_retry": check}, indent=1))
    (out / "seat.md").write_text(summary_md(cal_info, rows, cmp, sweep, check, arms, settings))
    print((out / "seat.md").read_text())


def summary_md(cal, rows, cmp, sweep, check, arms, settings):
    h = cal["seated_h_mm"]
    lines = ["# Assembly cell: a seat check the cell can run", "",
             "Generated by `python -m study.cell.seat`; do not edit by hand.", "",
             ("The cell measures how high the fingertip sits above its socket estimate, from the arm's joint "
              "readings, and calls a part seated once that height stays at or below a threshold for "
              f"{cal['dwell_ticks']} ticks. The threshold comes from known-good cycles on separate layouts: "
              f"{cal['seated_ticks']:,} truly seated ticks from clean runs of the stock policies read "
              f"{h[1]:.1f} to {h[99]:.1f} mm (1st to 99th percentile, median {h[50]:.1f}), and the threshold is "
              f"the {cal['pct']}th percentile, {cal['threshold_mm']:.1f} mm. \"Depth check, peg stopped\" also needs "
              f"the height to have moved less than {SETTLE_MM:g} mm over the last {SETTLE} ticks; that rule was added "
              "after seeing the first run. False seat: the cell stops believing the part is seated and it isn't. "
              "Same 1,024 layouts per setting, three seeds per policy, 20 s traces."), ""]
    for arm in arms:
        lines += [f"## {LABELS[arm]}", "",
                  "| stop rule | timeout | " + " | ".join(label(s) for s in settings) + " |",
                  "|---|---|" + "---|" * len(settings)]
        for rule in RULES:
            for to in TIMEOUTS:
                rs = {r["setting"]: r for r in rows if r["arm"] == arm and r["rule"] == rule and r["timeout_s"] == to}
                cells = []
                for s in settings:
                    r = rs[s]
                    fs = f", {100 * r['false_seat']:.1f}% false" if rule != "seat" else ""
                    cells.append(f"{100 * r['seated']:.1f}% in {r['cycle_s']:.1f} s{fs}")
                lines.append(f"| {RULES[rule]} | {to} s | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## False seats", "",
              ("Where the pegs were when a depth rule stopped on them wrongly, 20 s timeout: median height above "
               "home, the share below the socket rim, and the share at least 2.5 mm off the hole's axis, which "
               "can't be inside the hole (with their median distance off it)."), "",
              "| policy | setting | " + " | ".join(RULES[r] for r in ("depth", "settled")) + " |", "|---|---|---|---|"]
    for arm in arms:
        for name in settings:
            cells = []
            for rule in ("depth", "settled"):
                r = next(r for r in rows if r["arm"] == arm and r["setting"] == name and r["rule"] == rule
                         and r["timeout_s"] == 20)
                off = r["false_seat_off_axis"]
                cells.append("-" if r["false_seat_mm_median"] is None else
                             f"{100 * r['false_seat']:.1f}%, {r['false_seat_mm_median']:.1f} mm, "
                             f"{100 * r['false_seat_below_rim']:.0f}% below rim"
                             + ("" if off is None else f", {100 * off:.0f}% off axis")
                             + ("" if r["false_seat_off_axis_mm_median"] is None
                                else f" ({r['false_seat_off_axis_mm_median']:.0f} mm)"))
            lines.append(f"| {LABELS[arm]} | {label(name)} | " + " | ".join(cells) + " |")
    for rule, ref in COMPARE:
        lines += ["", f"## {RULES[rule]} minus {RULES[ref]}, 20 s timeout", "",
                  "| policy | setting | seated, points (95% CI) | false seats, points (95% CI) | cycle, s (95% CI) |",
                  "|---|---|---|---|---|"]
        for c in (c for c in cmp if c["rule"] == rule and c["ref"] == ref):
            cells = [f"{c[k]:+.{d}f} ({c[k + '_ci'][0]:+.{d}f} to {c[k + '_ci'][1]:+.{d}f})"
                     for k, d in (("seated", 1), ("false_seat", 1), ("cycle_s", 2))]
            lines.append(f"| {LABELS[c['arm']]} | {label(c['setting'])} | " + " | ".join(cells) + " |")
    if sweep:
        lines += ["", f"## Threshold sweep: {LABELS[sweep[0]['arm']]}, depth check alone, 20 s timeout", "",
                  "| seated ticks passing | threshold | clean | 6 mm |", "|---|---|---|---|"]
        for pct in SWEEP:
            rs = {r["setting"]: r for r in sweep if r["pct"] == pct}
            cells = [f"{100 * rs[s]['seated']:.1f}% in {rs[s]['cycle_s']:.1f} s, {100 * rs[s]['false_seat']:.1f}% false"
                     if s in rs else "-" for s in ("clean", "fixture_offset_6")]
            thr = next(iter(rs.values()))["threshold_mm"]
            lines.append(f"| {pct:g}% | {thr:.1f} mm | " + " | ".join(cells) + " |")
    if check:
        same = [k for k, v in check.items() if v]
        lines += ["", f"Reruns identical to `results/cell/retry/` tick for tick: {len(same)} of {len(check)}."]
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
