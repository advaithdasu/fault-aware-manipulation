from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Finding:
    check: str
    kind: str
    stream: str | None
    t_start: float
    t_end: float
    value: float
    unit: str
    message: str
    severity: str = "info"

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("t_start", "t_end", "value"):
            d[k] = None if d[k] is None or not np.isfinite(d[k]) else round(float(d[k]), 6)
        return d


@dataclass
class CheckResult:
    findings: list[Finding] = field(default_factory=list)
    measurements: dict = field(default_factory=dict)
    series: dict = field(default_factory=dict)
    skipped: str | None = None


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end (exclusive) index pairs of consecutive True values."""
    if len(mask) == 0:
        return []
    m = np.concatenate([[False], mask.astype(bool), [False]])
    edges = np.flatnonzero(np.diff(m.astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def downsample(x: np.ndarray, y: np.ndarray, max_points: int = 400) -> dict:
    """Keep a series small for the report; take min and max per bucket so spikes survive."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) > max_points:
        buckets = np.array_split(np.arange(len(x)), max_points // 2)
        idx = []
        for b in buckets:
            lo, hi = b[np.argmin(y[b])], b[np.argmax(y[b])]
            idx.extend(sorted({lo, hi}))
        x, y = x[idx], y[idx]
    return {"x": np.round(x, 4).tolist(), "y": np.round(y, 4).tolist()}
