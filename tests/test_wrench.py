import numpy as np
import pytest

from epcheck.checks import wrench
from epcheck.config import load_thresholds
from epcheck.episode import Episode, Group
from epcheck.verdict import assign

FPS, N = 15.0, 150


def episode(force):
    return Episode("e0", FPS, len(force), np.arange(len(force)) / FPS,
                   groups={"observation.ft_force": Group(force, ["fx", "fy", "fz"])})


def contact_force(seed=0, bias=(0.0, 0.0, 0.0)):
    """Free space for the first 4 s, then pressing down with a growing force, plus 1 N noise."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 1.0, (N, 3))
    f[60:, 2] += np.linspace(2, 15, N - 60)
    return f + np.array(bias)


def flagged(force, kind):
    th = load_thresholds()
    found = [f.to_dict() for f in wrench.run(episode(force), th["wrench"]).findings]
    return [f for f in assign(found, th) if f["kind"] == kind and f["severity"] != "info"]


def test_clean_reading_passes():
    for s in range(20):
        f = contact_force(s)
        assert not flagged(f, "ft_stall_pct") and not flagged(f, "ft_rest_offset")


def test_stalled_sensor_flagged():
    f = contact_force()
    for a in (30, 80, 110):
        f[a:a + 6] = f[a - 1]
    hits = flagged(f, "ft_stall_pct")
    assert hits and hits[0]["value"] == pytest.approx(100 * 18 / (N - 1))


@pytest.mark.parametrize("mag", [5.0, 10.0])
def test_untared_sensor_flagged(mag):
    d = np.array([0.6, -0.8, 0.0])
    assert flagged(contact_force(1, mag * d), "ft_rest_offset")


def test_no_force_channels_skipped():
    ep = Episode("e0", FPS, N, np.arange(N) / FPS, groups={"state": Group(np.zeros((N, 3)), list("abc"))})
    assert wrench.run(ep, load_thresholds()["wrench"]).skipped
