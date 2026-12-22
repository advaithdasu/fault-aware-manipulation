import copy

import numpy as np
import pytest

from epcheck.config import load_thresholds
from epcheck.profile import build
from epcheck.scan import check_episode
from epcheck.synthetic import clean_episode, to_episode
from epcheck.verdict import assign, verdict


@pytest.fixture(scope="session")
def thresholds():
    return load_thresholds()


@pytest.fixture(scope="session")
def profile(thresholds):
    return build([to_episode(clean_episode(s)) for s in range(1000, 1024)], thresholds)


@pytest.fixture
def raw():
    return copy.deepcopy(_base())


_cache = {}


def _base():
    if "raw" not in _cache:
        _cache["raw"] = clean_episode(7)
    return _cache["raw"]


def moving_rows(raw, min_len=20):
    """A stretch of rows in the middle of a movement phase."""
    q = raw["state"][:, :7]
    speed = np.abs(np.diff(q, axis=0)).max(axis=1)
    fast = speed > 0.3 * speed.max()
    best, start = (0, 0), None
    for i, f in enumerate(np.append(fast, False)):
        if f and start is None:
            start = i
        if not f and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    assert best[1] - best[0] >= min_len // 2
    return best


def run_checks(raw, thresholds, profile, true_time=True):
    ep = to_episode(raw, true_time=true_time)
    r = check_episode(ep, thresholds, profile)
    assign(r["findings"], thresholds)
    r["verdict"] = verdict(r["findings"])
    return r


def flagged(r, check=None, kind=None, min_severity="warn"):
    order = {"info": 0, "warn": 1, "critical": 2}
    return [
        f for f in r["findings"]
        if (check is None or f["check"] == check)
        and (kind is None or f["kind"] == kind)
        and order[f["severity"]] >= order[min_severity]
    ]
