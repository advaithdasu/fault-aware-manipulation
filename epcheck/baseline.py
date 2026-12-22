"""Compare a whole log against known-good runs.

Some faults shift every episode a little, like commands that always arrive late or a force sensor
nobody re-tared. No single episode stands out, but the median over the log moves. `epcheck calibrate
--clean` stores the medians of known-good runs, and a scan reports how far its own have moved.
"""

from __future__ import annotations

import numpy as np

from epcheck.checks.base import Finding
from epcheck.verdict import assign


def _lag(m):
    lag = m.get("lag", {})
    # at the edge of the search window the peak wasn't found
    return None if lag.get("at_bound") else lag.get("lag_ticks")


# dataset statistic -> (finding kind, unit, how to read it from one episode's measurements)
STATS = {
    "lag_median_ticks": ("lag_shift_ticks", "ticks", _lag),
    "ft_rest_offset_median": ("ft_offset_shift", "N", lambda m: next(
        (v for k, v in m.get("wrench", {}).items() if k.endswith(".rest_offset")), None)),
}


def per_episode(episodes: list[dict]) -> dict[str, np.ndarray]:
    out = {}
    for key, (_, _, get) in STATS.items():
        vals = [get(e.get("measurements", {})) for e in episodes]
        out[key] = np.array([v for v in vals if v is not None and np.isfinite(v)], float)
    return out


def stats(episodes: list[dict], min_episodes: int = 10) -> dict:
    return {k: float(np.median(v)) if len(v) >= min_episodes else None for k, v in per_episode(episodes).items()}


def compare(stat_values: dict, cfg: dict, thresholds: dict) -> list[dict]:
    ref = cfg.get("reference") or {}
    found = []
    for key, (kind, unit, _) in STATS.items():
        if ref.get(key) is None or stat_values.get(key) is None:
            continue
        shift = stat_values[key] - ref[key]
        found.append(Finding(
            "baseline", kind, None, float("nan"), float("nan"), abs(shift), unit,
            f"median {key.replace('_median', '').replace('_', ' ')} is {stat_values[key]:.2f} against "
            f"{ref[key]:.2f} in known-good runs ({shift:+.2f} {unit})",
        ).to_dict())
    return assign(found, thresholds)


def tolerances(episodes: list[dict], batch: int, quantile: float, reps: int = 4000, seed: int = 0) -> dict:
    """Shift of a `batch`-episode median that clean runs exceed with probability 1 - quantile."""
    rng = np.random.default_rng(seed)
    out = {}
    for key, v in per_episode(episodes).items():
        if len(v) < batch:
            continue
        ref = float(np.median(v))
        meds = np.median(rng.choice(v, size=(reps, batch), replace=True), axis=1)
        out[key] = {"reference": ref, "tolerance": float(np.quantile(np.abs(meds - ref), quantile))}
    return out
