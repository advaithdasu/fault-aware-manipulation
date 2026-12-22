from __future__ import annotations

import numpy as np


def channel_scale(values: np.ndarray) -> np.ndarray:
    lo = np.nanpercentile(values, 1, axis=0)
    hi = np.nanpercentile(values, 99, axis=0)
    return hi - lo


def motion(ep, profile=None, group: str = "state") -> np.ndarray:
    """Per-row motion: the largest per-tick change across channels, as a share of each channel's range."""
    g = ep.groups.get(group) or next(iter(ep.groups.values()), None)
    out = np.zeros(ep.n)
    if g is None or ep.n < 2:
        return out
    scale = None
    if profile is not None:
        scale = profile.scales.get(group if group in ep.groups else next(iter(ep.groups)))
    if scale is None or len(scale) != g.dim:
        scale = channel_scale(g.values)
    use = scale > 1e-9
    if not use.any():
        return out
    d = np.abs(np.diff(g.values[:, use], axis=0)) / scale[use]
    out[1:] = np.nan_to_num(d, nan=0.0).max(axis=1)
    return out
