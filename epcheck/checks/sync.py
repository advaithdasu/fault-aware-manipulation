from __future__ import annotations

import numpy as np

from epcheck.checks.base import CheckResult, Finding, downsample


def _new_samples(ct: np.ndarray) -> np.ndarray:
    fresh = np.ones(len(ct), bool)
    fresh[1:] = np.abs(np.diff(ct)) > 1e-9
    return fresh & np.isfinite(ct)


def run(ep, cfg, profile=None) -> CheckResult:
    res = CheckResult()
    clock = ep.clock
    edge = cfg["edge_fraction"]

    for name, s in ep.streams.items():
        if s.capture_time is not None and len(s.capture_time) == ep.n:
            fresh = _new_samples(s.capture_time)
            if fresh.sum() < 4:
                continue
            idx = np.flatnonzero(fresh)
            age = (clock[idx] - s.capture_time[idx]) * 1e3
            k = max(1, int(len(age) * edge))
            early, late = float(np.median(age[:k])), float(np.median(age[-k:]))
            drift = late - early
            spread = float(np.percentile(age, 95) - np.percentile(age, 5))
            med = float(np.median(age))
            t0, t1 = float(clock[0]), float(clock[-1])

            res.findings.append(Finding("sync", "age_ms", name, t0, t1, med, "ms", f"median sample age {med:.1f} ms"))
            res.findings.append(Finding(
                "sync", "drift_ms", name, t0, t1, abs(drift), "ms",
                f"sample age changes by {drift:+.1f} ms from start to end",
            ))
            res.findings.append(Finding(
                "sync", "spread_ms", name, t0, t1, spread, "ms", f"sample age p5-p95 spread {spread:.1f} ms",
            ))
            if age.min() < -0.5:
                j = int(np.argmin(age))
                res.findings.append(Finding(
                    "sync", "future_sample_ms", name, float(clock[idx[j]]), float(clock[idx[j]]), -float(age.min()), "ms",
                    "sample is timestamped after the control tick that uses it",
                ))
            res.measurements[name] = {"median_age_ms": med, "drift_ms": drift, "spread_ms": spread}
            res.series[f"age_ms:{name}"] = downsample(clock[idx], age)

        elif s.pts is not None and len(s.pts) >= 4:
            nominal = np.arange(len(s.pts)) / ep.fps
            off = (s.pts - nominal) * 1e3
            k = max(1, int(len(off) * edge))
            drift = float(np.median(off[-k:]) - np.median(off[:k]))
            if abs(drift) > 0:
                res.findings.append(Finding(
                    "sync", "pts_drift_ms", name, 0.0, float(s.pts[-1]), abs(drift), "ms",
                    f"video timestamps drift {drift:+.1f} ms against the nominal frame rate",
                ))
            res.measurements[name] = {"pts_drift_ms": drift}

    if not res.measurements:
        res.skipped = "no per-stream capture times or video timestamps"
    return res
