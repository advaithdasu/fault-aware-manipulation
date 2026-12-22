from __future__ import annotations

import numpy as np

from epcheck.checks.base import CheckResult, Finding, downsample


def run(ep, cfg, profile=None) -> CheckResult:
    res = CheckResult()
    if ep.t_true is None:
        res.skipped = "nominal timestamps: tick timing cannot be measured"
        return res

    t = ep.t_true
    ok = np.isfinite(t)
    t = t[ok]
    if len(t) < 3:
        res.skipped = "too few timestamps"
        return res

    dt = np.diff(t)
    positive = dt[dt > 1e-9]
    if len(positive) == 0:
        res.findings.append(Finding("timing", "duplicate_time", None, 0, 0, len(dt), "ticks", "all timestamps identical"))
        return res
    med = float(np.median(positive))
    gap_limit = cfg["gap_factor"] * med

    for i in np.flatnonzero(dt < -1e-9):
        res.findings.append(Finding(
            "timing", "non_monotonic", None, t[i + 1], t[i], 1, "events",
            f"time goes backwards by {-dt[i] * 1e3:.1f} ms",
        ))
    dup = np.flatnonzero(np.abs(dt) <= 1e-9)
    if len(dup):
        res.findings.append(Finding(
            "timing", "duplicate_time", None, t[dup[0]], t[dup[-1] + 1], len(dup), "ticks",
            f"{len(dup)} repeated timestamps",
        ))

    total_missing = 0
    for i in np.flatnonzero(dt > gap_limit):
        missing = max(1, int(round(dt[i] / med)) - 1)
        total_missing += missing
        res.findings.append(Finding(
            "timing", "dropped_ticks", None, t[i], t[i + 1], missing, "ticks",
            f"{dt[i] * 1e3:.1f} ms step, about {missing} missing tick(s)",
        ))

    normal = dt[(dt > 1e-9) & (dt <= gap_limit)]
    jitter = 100.0 * float(np.std(normal)) / med if len(normal) > 1 else 0.0
    dropped_pct = 100.0 * total_missing / (len(t) + total_missing)
    if total_missing:
        res.findings.append(Finding(
            "timing", "dropped_pct", None, t[0], t[-1], dropped_pct, "%",
            f"{total_missing} missing ticks ({dropped_pct:.1f}% of expected)",
        ))
    res.findings.append(Finding(
        "timing", "jitter_pct", None, t[0], t[-1], jitter, "%",
        f"tick interval std is {jitter:.1f}% of the median interval",
    ))

    res.measurements = {
        "median_dt_ms": med * 1e3,
        "rate_hz": 1.0 / med,
        "missing_ticks": total_missing,
        "dropped_pct": dropped_pct,
        "jitter_pct": jitter,
    }
    res.series["tick_interval_ms"] = downsample(t[1:], dt * 1e3)
    return res
