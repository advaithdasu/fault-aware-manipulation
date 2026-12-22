import numpy as np

from epcheck import baseline
from epcheck.config import load_thresholds


def episodes(lags, offsets=None, at_bound=None):
    out = []
    for i, lag in enumerate(lags):
        m = {"lag": {"lag_ticks": lag, "at_bound": bool(at_bound and at_bound[i])}}
        if offsets is not None:
            m["wrench"] = {"ft_force.rest_offset": offsets[i]}
        out.append({"measurements": m})
    return out


def th(reference):
    t = load_thresholds()
    t["baseline"]["reference"] = reference
    return t


def test_shift_against_reference_warns():
    eps = episodes([3.0] * 20, [0.8] * 20)
    t = th({"lag_median_ticks": 0.0, "ft_rest_offset_median": 0.8})
    found = {f["kind"]: f for f in baseline.compare(baseline.stats(eps), t["baseline"], t)}
    assert found["lag_shift_ticks"]["severity"] == "critical"
    assert found["ft_offset_shift"]["severity"] == "info"


def test_bound_estimates_are_left_out():
    eps = episodes([-15.0] * 12 + [1.0] * 10, at_bound=[True] * 12 + [False] * 10)
    assert baseline.stats(eps)["lag_median_ticks"] == 1.0


def test_too_few_episodes_gives_no_statistic():
    assert baseline.stats(episodes([1.0] * 5))["lag_median_ticks"] is None


def test_tolerance_shrinks_with_batch_size():
    rng = np.random.default_rng(0)
    eps = episodes(rng.normal(0, 3, 400).tolist())
    small = baseline.tolerances(eps, 16, 0.99)["lag_median_ticks"]["tolerance"]
    large = baseline.tolerances(eps, 64, 0.99)["lag_median_ticks"]["tolerance"]
    assert large < small * 0.7


def test_no_reference_means_no_findings():
    t = load_thresholds()
    assert baseline.compare(baseline.stats(episodes([5.0] * 20)), t["baseline"], t) == []
