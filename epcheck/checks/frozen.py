from __future__ import annotations

import math

import numpy as np

from epcheck.checks.base import CheckResult, Finding, runs
from epcheck.checks.jumps import skip_group
from epcheck.motion import channel_scale


def run(ep, cfg, profile=None) -> CheckResult:
    res = CheckResult()
    min_len = max(cfg["min_ticks"], math.ceil(cfg["min_s"] * ep.fps))
    t = ep.clock
    delta_actions = profile is not None and profile.lag.get("mode") == "delta"

    for gname, g in ep.groups.items():
        if skip_group(gname, cfg):
            continue
        x = g.values
        if len(x) < min_len + 1:
            continue
        d = np.diff(x, axis=0)
        still = d == 0
        scale = profile.scales.get(gname) if profile is not None else None
        if scale is None or len(scale) != g.dim:
            scale = channel_scale(x)
        eps = cfg["moving_eps"]
        step = np.where(np.isfinite(d), np.abs(d), 0.0) / np.maximum(scale, 1e-12)
        lo_all = profile.lo.get(gname) if profile is not None else None
        hi_all = profile.hi.get(gname) if profile is not None else None

        candidates = []
        ignore = cfg.get("ignore_channels") or []
        for j, name in enumerate(g.names):
            col = x[:, j]
            finite = col[np.isfinite(col)]
            if len(finite) == 0 or any(s in name.lower() for s in ignore):
                continue
            if np.all(finite == finite[0]):
                res.findings.append(Finding("frozen", "constant_channel", f"{gname}/{name}", t[0], t[-1], 0, "", "constant for the whole episode"))
                continue
            if still[:, j].mean() > cfg["skip_constant_frac"]:
                continue
            if len(np.unique(finite)) < cfg["min_distinct"]:
                continue
            candidates.append(j)

        if len(candidates) < 2:
            continue
        cmask = np.zeros(g.dim, bool)
        cmask[candidates] = True

        for j in candidates:
            col = x[:, j]
            lo, hi = np.nanmin(col), np.nanmax(col)
            if lo_all is not None and len(lo_all) == g.dim:
                lo, hi = min(lo, lo_all[j]), max(hi, hi_all[j])
            tol = cfg["limit_tol"] * (hi - lo)
            others = cmask.copy()
            others[j] = False
            for a, b in runs(still[:, j]):
                # a zero-diff run over diffs a..b-1 means rows a..b hold one value
                length = b - a + 1
                if length < min_len:
                    continue
                held = col[a]
                if held - lo <= tol or hi - held <= tol:
                    continue
                if held == 0 and gname == "action" and delta_actions and cfg.get("allow_zero_delta_holds", True):
                    continue
                moving_share = (step[a:b][:, others].mean(axis=0) > eps).mean()
                if moving_share < cfg["min_others_moving"]:
                    continue
                if not _stuck(col, a, b, cfg):
                    continue
                res.findings.append(Finding(
                    "frozen", "frozen_ms", f"{gname}/{g.names[j]}", t[a], t[b], length / ep.fps * 1e3, "ms",
                    f"held at {held:.4g} for {length} ticks while the rest of {gname} moves",
                ))
    return res


def _stuck(col, a, b, cfg):
    """A still joint starts moving again smoothly; a stuck reading jumps to the true value. For holds
    that run to the end of the episode, check that the channel was moving just before."""
    d = np.abs(np.diff(col))
    moving = d[np.isfinite(d) & (d > 0)]
    if len(moving) == 0:
        return False
    typical = float(np.median(moving))
    if b < len(d):
        return d[b] >= cfg["catchup_factor"] * typical
    before = d[max(0, a - 3):a]
    return len(before) > 0 and float(before.mean()) >= typical
