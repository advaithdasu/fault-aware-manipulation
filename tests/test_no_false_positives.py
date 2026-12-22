import pytest

from epcheck.synthetic import clean_episode
from tests.conftest import flagged, run_checks


@pytest.mark.slow
def test_200_clean_episodes_have_no_warnings(thresholds, profile):
    bad = {}
    for seed in range(200):
        r = run_checks(clean_episode(seed), thresholds, profile)
        hits = flagged(r)
        if hits:
            bad[seed] = [(h["check"], h["kind"], h["stream"]) for h in hits]
    assert bad == {}


@pytest.mark.slow
def test_clean_episodes_with_idle_and_slow_cameras(thresholds, profile):
    bad = {}
    for seed in range(40):
        raw = clean_episode(
            seed,
            camera_period={"front": 1 + seed % 3, "wrist": 1 + (seed // 3) % 2},
            idle_lead_s=0.3 * (seed % 4),
            idle_tail_s=0.25 * (seed % 3),
        )
        hits = flagged(run_checks(raw, thresholds, profile))
        if hits:
            bad[seed] = [(h["check"], h["kind"], h["stream"]) for h in hits]
    assert bad == {}
