from __future__ import annotations

import numpy as np

from epcheck.checks.base import CheckResult, Finding


def unexplained_step(d: np.ndarray) -> np.ndarray:
    """Part of each one-tick change that the neighbouring changes don't account for.

    Small for smooth motion, even fast motion; large for a teleport or skipped ticks.
    """
    r = np.full_like(d, np.nan)
    if len(d) >= 3:
        r[1:-1] = d[1:-1] - 0.5 * (d[:-2] + d[2:])
    if len(d) >= 2:
        r[0] = d[0] - d[1]
        r[-1] = d[-1] - d[-2]
    return r


def is_angle(values: np.ndarray) -> bool:
    """Looks like an angle in (-pi, pi] that uses most of the circle."""
    lo, hi = values.min(), values.max()
    return lo >= -np.pi - 0.05 and hi <= np.pi + 0.05 and hi - lo > 1.5 * np.pi


def skip_group(name: str, cfg: dict) -> bool:
    last = name.split(".")[-1].lower()
    return any(s in last for s in cfg.get("ignore_groups") or [])


def run(ep, cfg, profile=None) -> CheckResult:
    res = CheckResult()
    t = ep.clock
    ignore = cfg.get("ignore_channels") or []
    worst = 0.0

    delta_actions = profile is not None and profile.lag.get("mode") == "delta"
    for gname, g in ep.groups.items():
        if g.values.shape[0] < 4 or skip_group(gname, cfg):
            continue
        if gname == "action" and delta_actions and cfg.get("skip_delta_actions", True):
            continue
        d = np.diff(g.values, axis=0)
        for j, name in enumerate(g.names):
            if any(s in name for s in ignore):
                continue
            col = g.values[:, j]
            finite = col[np.isfinite(col)]
            if len(np.unique(finite)) < cfg["min_distinct"]:
                continue
            rng = float(finite.max() - finite.min())
            scale = profile.scales.get(gname) if profile is not None else None
            if scale is not None and len(scale) == g.dim and np.isfinite(scale[j]):
                rng = max(rng, float(scale[j]))
            if rng <= 0:
                continue
            dj = d[:, j]
            if is_angle(finite):
                wraps = np.flatnonzero(np.abs(dj) > np.pi)
                for i in wraps[:10]:
                    res.findings.append(Finding(
                        "jumps", "angle_wrap", f"{gname}/{name}", t[i], t[i + 1], abs(dj[i]), "rad",
                        f"angle wraps from {col[i]:+.2f} to {col[i + 1]:+.2f} rad",
                    ))
                dj = np.where(np.abs(dj) > np.pi, dj - np.sign(dj) * 2 * np.pi, dj)
            r = unexplained_step(dj)
            ok = np.isfinite(r)
            if ok.sum() < 3:
                continue
            mad = 1.4826 * np.median(np.abs(r[ok] - np.median(r[ok])))
            big = (
                ok
                & (np.abs(r) > cfg["mad_factor"] * mad)
                & (np.abs(dj) > cfg["range_frac"] * rng)
                & (np.abs(r) > cfg["unexplained_frac"] * np.abs(dj))
            )
            for i in np.flatnonzero(big):
                pct = 100.0 * abs(dj[i]) / rng
                worst = max(worst, pct)
                res.findings.append(Finding(
                    "jumps", "jump_pct_range", f"{gname}/{name}", t[i], t[i + 1], pct, "%",
                    f"one-tick change of {dj[i]:+.4g} ({pct:.0f}% of range) that its neighbours don't explain",
                ))
    res.measurements["largest_jump_pct_range"] = worst
    return res
