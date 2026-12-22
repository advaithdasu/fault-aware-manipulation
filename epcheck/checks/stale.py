from __future__ import annotations

import numpy as np

from epcheck.checks.base import CheckResult, Finding, runs
from epcheck.motion import motion


def _repeat_runs(values: np.ndarray, same) -> list[tuple[int, int]]:
    """Runs of rows that repeat the previous row's sample, returned as (first, end) row ranges."""
    rep = np.zeros(len(values), bool)
    rep[1:] = same
    out = []
    for a, b in runs(rep):
        out.append((a - 1, b))
    return out


def _all_runs(n: int, repeats: list[tuple[int, int]]) -> np.ndarray:
    singles = n - sum(b - a for a, b in repeats)
    rl = [b - a for a, b in repeats]
    return np.array(rl + [1] * max(singles, 0))


def run(ep, cfg, profile=None) -> CheckResult:
    res = CheckResult()
    dt = ep.dt
    q = cfg["normal_quantile"]
    excess = cfg["min_excess_ticks"]
    motion_per_row = None

    for name, s in ep.streams.items():
        if s.capture_time is not None and len(s.capture_time) == ep.n and ep.n > 2:
            ct = s.capture_time
            reps = _repeat_runs(ct, np.abs(np.diff(ct)) <= 1e-9)
            lengths = _all_runs(ep.n, reps)
            normal = max(1, int(np.ceil(np.quantile(lengths, q))))
            limit = normal + excess
            stalled = 0
            for a, b in reps:
                if b - a >= limit:
                    stalled += b - a
                    res.findings.append(Finding(
                        "stale", "stall_ms", name, ep.clock[a], ep.clock[b - 1], (b - a) * dt * 1e3, "ms",
                        f"{b - a} rows share one sample (usual repeat: {normal})",
                    ))
            pct = 100.0 * stalled / ep.n
            if stalled:
                res.findings.append(Finding(
                    "stale", "stall_pct", name, ep.clock[0], ep.clock[-1], pct, "%", f"{pct:.1f}% of rows in stalls",
                ))
            res.measurements[name] = {"usual_repeat": normal, "stalled_pct": pct}

        if s.frame_change is not None and len(s.frame_change) > 2:
            if motion_per_row is None:
                motion_per_row = motion(ep, profile)
            same = s.frame_change[1:] < cfg["video_eps"]
            reps = _repeat_runs(s.frame_change, same)
            lengths = _all_runs(len(s.frame_change), reps)
            normal = max(1, int(np.ceil(np.quantile(lengths, q))))
            limit = normal + excess
            row_of = _frame_rows(s, ep)
            for a, b in reps:
                if b - a < limit:
                    continue
                rows = row_of[a + 1:b]
                if len(rows) == 0 or np.median(motion_per_row[rows]) < cfg["video_motion"]:
                    continue
                res.findings.append(Finding(
                    "stale", "video_stall_ms", name, float(s.pts[a]), float(s.pts[b - 1]), (b - a) * dt * 1e3, "ms",
                    f"{b - a} identical frames while the robot moves",
                ))
            res.measurements.setdefault(name, {})["usual_video_repeat"] = normal

    if not res.measurements:
        res.skipped = "no stream timestamps or video"
    return res


def _frame_rows(s, ep) -> np.ndarray:
    if len(s.pts) == ep.n:
        return np.arange(ep.n)
    rows = np.rint(s.pts * ep.fps).astype(int)
    return np.clip(rows, 0, ep.n - 1)
