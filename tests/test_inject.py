import numpy as np
import pytest

from epcheck.synthetic import clean_episode
from study.inject import DEFECTS, inject_episodes
from tests.conftest import flagged, run_checks

LEVELS = {"D1": 3, "D2": 0.05, "D3": 0.05, "D4": 0.5, "D5": 3, "D6": 0.1, "D7": 6}


@pytest.fixture(scope="module")
def episodes():
    eps = []
    for i in range(6):
        e = clean_episode(100 + i)
        e["episode_index"] = i
        e["capture_time"]["state"] = e["sim_time"].copy()
        eps.append(e)
    return eps


def same(a, b):
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, dict):
            if not same(x, y):
                return False
        elif isinstance(x, np.ndarray):
            if x.shape != y.shape or not np.array_equal(x, y):
                return False
        elif x != y:
            return False
    return True


@pytest.mark.parametrize("defect", list(DEFECTS))
def test_level_zero_is_identity(episodes, defect):
    out, manifest = inject_episodes(episodes, defect, 0, seed=1)
    assert all(same(a, b) for a, b in zip(episodes, out))
    assert not any(m["affected"] for m in manifest["episodes"].values())


@pytest.mark.parametrize("defect", list(DEFECTS))
def test_injection_is_deterministic(episodes, defect):
    a, ma = inject_episodes(episodes, defect, LEVELS[defect], seed=3)
    b, mb = inject_episodes(episodes, defect, LEVELS[defect], seed=3)
    assert ma == mb
    assert all(same(x, y) for x, y in zip(a, b))


def test_input_is_not_modified(episodes):
    before = [e["state"].copy() for e in episodes]
    inject_episodes(episodes, "D3", 0.1, seed=0)
    assert all(np.array_equal(b, e["state"]) for b, e in zip(before, episodes))


def test_episode_fraction(episodes):
    _, m = inject_episodes(episodes, "D2", 0.05, seed=0, fraction=0.5)
    assert sum(v["affected"] for v in m["episodes"].values()) == 3


def test_dropped_ticks_manifest_matches(episodes):
    out, m = inject_episodes(episodes, "D2", 0.05, seed=0)
    for ep, new in zip(episodes, out):
        ev = m["episodes"][str(ep["episode_index"])]
        removed = sum(e["length"] for e in ev["events"])
        assert len(new["state"]) == len(ep["state"]) - removed == ev["rows_after"]
        dropped = set()
        for e in ev["events"]:
            dropped |= set(range(e["start"], e["start"] + e["length"]))
        keep = [i for i in range(len(ep["state"])) if i not in dropped]
        assert np.array_equal(new["sim_time"], ep["sim_time"][keep])


def test_frozen_manifest_matches(episodes):
    out, m = inject_episodes(episodes, "D3", 0.05, seed=0)
    for ep, new in zip(episodes, out):
        changed = np.flatnonzero((new["state"] != ep["state"]).any(axis=1))
        rows = set()
        for e in m["episodes"][str(ep["episode_index"])]["events"]:
            a, L = e["start"], e["length"]
            rows |= set(range(a, a + L))
            assert np.all(new["state"][a:a + L, e["joints"]] == ep["state"][a - 1, e["joints"]])
            others = [j for j in range(new["state"].shape[1]) if j not in e["joints"]]
            assert np.array_equal(new["state"][a:a + L, others], ep["state"][a:a + L, others])
        assert set(changed.tolist()) <= rows


def test_action_latency_pairs(episodes):
    out, _ = inject_episodes(episodes, "D1", 2, seed=0)
    ep, new = episodes[0], out[0]
    assert np.array_equal(new["state"][0], ep["state"][2])
    assert np.array_equal(new["action"][0], ep["action"][0])
    assert len(new["state"]) == len(new["action"]) == len(ep["state"]) - 2


def test_stale_camera_repeats_frames(episodes):
    out, m = inject_episodes(episodes, "D6", 0.1, seed=0)
    for e in m["episodes"]["0"]["events"]:
        cam, a, L = e["camera"], e["start"], e["length"]
        fr = out[0]["frames"][cam]
        assert all(np.array_equal(fr[i], fr[a - 1]) for i in range(a, a + L))
        ct = out[0]["capture_time"][cam]
        assert np.all(ct[a:a + L] == ct[a - 1])


def test_jitter_samples_never_from_the_future(episodes):
    out, _ = inject_episodes(episodes, "D4", 1.0, seed=0)
    for new in out:
        assert np.all(new["capture_time"]["state"] <= new["sim_time"] + 1e-12)


@pytest.mark.parametrize("defect,check", [
    ("D1", "lag"), ("D2", "timing"), ("D3", "frozen"), ("D4", "sync"),
    ("D5", "sync"), ("D6", "stale"), ("D7", "sync"),
])
def test_epcheck_sees_strong_defects(episodes, thresholds, profile, defect, check):
    strong = {"D1": 4, "D2": 0.1, "D3": 0.1, "D4": 1.0, "D5": 4, "D6": 0.2, "D7": 8}[defect]
    out, _ = inject_episodes(episodes, defect, strong, seed=0)
    hits = [bool(flagged(run_checks(e, thresholds, profile), check)) for e in out]
    assert sum(hits) >= len(out) - 1, hits
