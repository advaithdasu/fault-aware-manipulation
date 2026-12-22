from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from epcheck.checks import lag
from epcheck.motion import channel_scale


@dataclass
class Profile:
    scales: dict[str, np.ndarray] = field(default_factory=dict)
    lo: dict[str, np.ndarray] = field(default_factory=dict)
    hi: dict[str, np.ndarray] = field(default_factory=dict)
    motion_eps: float = 0.002
    lag: dict = field(default_factory=dict)
    n_sampled: int = 0

    def summary(self) -> dict:
        return {
            "n_sampled": self.n_sampled,
            "lag_mode": self.lag.get("mode"),
            "lag_pairs": self.lag.get("pair_names", []),
        }


def build(episodes: list, thresholds: dict) -> Profile:
    p = Profile(motion_eps=thresholds["idle"]["motion_eps"], n_sampled=len(episodes))
    if not episodes:
        return p
    names = set.intersection(*(set(e.groups) for e in episodes))
    for g in names:
        dims = {e.groups[g].dim for e in episodes}
        if len(dims) == 1:
            allv = np.concatenate([e.groups[g].values for e in episodes])
            p.scales[g] = channel_scale(allv)
            with np.errstate(all="ignore"):
                p.lo[g], p.hi[g] = np.nanmin(allv, axis=0), np.nanmax(allv, axis=0)
    p.lag = lag.build_profile(episodes, thresholds["lag"])
    return p
