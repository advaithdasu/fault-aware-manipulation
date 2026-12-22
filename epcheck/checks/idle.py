from __future__ import annotations

import numpy as np

from epcheck.checks.base import CheckResult, Finding
from epcheck.motion import motion


def run(ep, cfg, profile=None) -> CheckResult:
    res = CheckResult()
    if ep.n < 3 or not ep.groups:
        res.skipped = "too short"
        return res
    m = motion(ep, profile)
    active = m[1:] >= cfg["motion_eps"]
    t = ep.clock
    if not active.any():
        lead, tail = ep.n, 0
    else:
        lead = int(np.argmax(active))
        tail = int(np.argmax(active[::-1]))
    min_rows = cfg["min_s"] * ep.fps

    total = 0
    if lead >= min_rows:
        total += lead
        res.findings.append(Finding(
            "idle", "idle_lead", None, t[0], t[min(lead, ep.n - 1)], 100.0 * lead / ep.n, "%",
            f"no motion for the first {lead / ep.fps:.1f} s",
        ))
    if tail >= min_rows and lead < ep.n:
        total += tail
        res.findings.append(Finding(
            "idle", "idle_tail", None, t[ep.n - 1 - tail], t[-1], 100.0 * tail / ep.n, "%",
            f"no motion for the last {tail / ep.fps:.1f} s",
        ))
    pct = 100.0 * total / ep.n
    if total:
        res.findings.append(Finding("idle", "idle_total_pct", None, t[0], t[-1], pct, "%", f"{pct:.0f}% of the episode is idle"))
        start = t[lead] if lead < ep.n else t[0]
        end = t[ep.n - 1 - tail] if lead < ep.n else t[0]
        res.measurements["trim_s"] = [float(start), float(end)]
    res.measurements["idle_pct"] = pct
    return res
