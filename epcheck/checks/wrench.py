from __future__ import annotations

import numpy as np

from epcheck.checks.base import CheckResult, Finding, runs


def _groups(ep, cfg):
    keys = cfg["groups"]
    return [(k, g) for k, g in ep.groups.items() if any(s in k.lower() for s in keys)]


def run(ep, cfg, profile=None) -> CheckResult:
    """Stalled force readings (exact repeats on every axis) and a sensor that wasn't re-tared.

    Assumes episodes start out of contact, so the first readings should be near zero.
    """
    res = CheckResult()
    found = _groups(ep, cfg)
    if not found or ep.n < 3:
        res.skipped = "no force/torque channels"
        return res
    t = ep.clock
    for name, g in found:
        v = g.values[:, : cfg["axes"]]
        ok = np.isfinite(v).all(1)
        same = np.zeros(ep.n, bool)
        same[1:] = np.all(np.diff(v, axis=0) == 0, axis=1) & ok[1:] & ok[:-1]
        pct = 100.0 * same.sum() / max(1, ep.n - 1)
        longest = max((b - a for a, b in runs(same)), default=0)
        res.measurements[f"{name}.stall_pct"] = pct
        if same.any():
            a, b = max(runs(same), key=lambda r: r[1] - r[0])
            res.findings.append(Finding(
                "wrench", "ft_stall_pct", name, t[a - 1], t[b - 1], pct, "%",
                f"{name} repeats its exact previous reading on {pct:.0f}% of ticks",
            ))
            res.findings.append(Finding(
                "wrench", "ft_stall_ms", name, t[a - 1], t[b - 1], 1000.0 * longest / ep.fps, "ms",
                f"{name} held one reading for {longest + 1} ticks",
            ))

        w = max(3, round(cfg["rest_window_s"] * ep.fps))
        head = v[:w][ok[:w]]
        if len(head) >= 3:
            off = float(np.linalg.norm(np.median(head, axis=0)))
            res.measurements[f"{name}.rest_offset"] = off
            res.findings.append(Finding(
                "wrench", "ft_rest_offset", name, t[0], t[min(w, ep.n - 1)], off, cfg["unit"],
                f"{name} reads {off:.2f} {cfg['unit']} at the start of the episode, before any contact; tare the sensor?",
            ))
    return res
