import numpy as np
import pytest

from epcheck.scan import check_episode
from epcheck.synthetic import clean_episode, to_episode
from tests.conftest import flagged, moving_rows, run_checks


def drop_rows(raw, rows):
    keep = np.setdiff1d(np.arange(len(raw["state"])), rows)
    raw["state"], raw["action"], raw["sim_time"] = raw["state"][keep], raw["action"][keep], raw["sim_time"][keep]
    raw["capture_time"] = {k: v[keep] for k, v in raw["capture_time"].items()}
    raw["frames"] = {k: v[keep] for k, v in raw["frames"].items()}
    return raw


def test_clean_episode_is_clean(raw, thresholds, profile):
    r = run_checks(raw, thresholds, profile)
    assert flagged(r) == []
    assert r["verdict"] in ("clean", "trim")


# timing

def test_dropped_ticks_counted(raw, thresholds, profile):
    r = run_checks(drop_rows(raw, [50, 51, 52, 120]), thresholds, profile)
    gaps = flagged(r, "timing", "dropped_ticks")
    assert sorted(f["value"] for f in gaps) == [1, 3]
    assert abs(gaps[0]["t_start"] - 49 / 30) < 1e-6


def test_backwards_time_is_critical(raw, thresholds, profile):
    raw["sim_time"][80] = raw["sim_time"][78]
    r = run_checks(raw, thresholds, profile)
    assert flagged(r, "timing", "non_monotonic", "critical")


def test_nominal_mode_skips_timing(raw, thresholds, profile):
    r = run_checks(drop_rows(raw, [50, 51]), thresholds, profile, true_time=False)
    assert "timing" in r["skipped"]
    assert not flagged(r, "timing")


# sync

def test_constant_camera_delay(raw, thresholds, profile):
    k = 4
    raw["capture_time"]["front"] = np.concatenate([np.zeros(k), raw["sim_time"][:-k]])
    r = run_checks(raw, thresholds, profile)
    age = r["measurements"]["sync"]["front"]["median_age_ms"]
    assert age == pytest.approx(k / 30 * 1e3, abs=1)
    assert flagged(r, "sync", "age_ms")


def test_camera_clock_drift(raw, thresholds, profile):
    t = raw["sim_time"]
    lag_ticks = np.floor(np.linspace(0, 6, len(t))).astype(int)
    idx = np.clip(np.arange(len(t)) - lag_ticks, 0, None)
    raw["capture_time"]["wrist"] = t[idx]
    r = run_checks(raw, thresholds, profile)
    drift = r["measurements"]["sync"]["wrist"]["drift_ms"]
    assert drift == pytest.approx(4.5 / 30 * 1e3, abs=40)
    assert flagged(r, "sync", "drift_ms")


def test_healthy_slower_camera_is_not_flagged(thresholds, profile):
    raw = clean_episode(11, camera_period={"front": 2, "wrist": 3})
    r = run_checks(raw, thresholds, profile)
    assert flagged(r) == []
    assert r["measurements"]["stale"]["front"]["usual_repeat"] == 2
    assert r["measurements"]["stale"]["wrist"]["usual_repeat"] == 3


def test_sample_from_the_future(raw, thresholds, profile):
    raw["capture_time"]["front"] = raw["capture_time"]["front"] + 0.02
    r = run_checks(raw, thresholds, profile)
    assert flagged(r, "sync", "future_sample_ms", "critical")


# stale

def test_stalled_stream_timestamps(raw, thresholds, profile):
    a, _ = moving_rows(raw)
    raw["capture_time"]["front"][a:a + 12] = raw["capture_time"]["front"][a]
    r = run_checks(raw, thresholds, profile)
    stalls = flagged(r, "stale", "stall_ms")
    assert len(stalls) == 1
    assert stalls[0]["value"] == pytest.approx(12 / 30 * 1e3)


def test_frozen_video_while_moving(raw, thresholds, profile):
    a, _ = moving_rows(raw)
    raw["frames"]["wrist"][a:a + 10] = raw["frames"]["wrist"][a]
    r = run_checks(raw, thresholds, profile)
    assert flagged(r, "stale", "video_stall_ms")


def test_static_video_while_idle_is_fine(thresholds, profile):
    raw = clean_episode(5, idle_lead_s=3.0)
    r = run_checks(raw, thresholds, profile)
    assert not flagged(r, "stale")


# frozen

def test_frozen_joint_detected(raw, thresholds, profile):
    a, b = moving_rows(raw)
    n = min(20, b - a)
    raw["state"][a:a + n, 3] = raw["state"][a, 3]
    r = run_checks(raw, thresholds, profile)
    hits = flagged(r, "frozen", "frozen_ms")
    assert [h["stream"] for h in hits] == ["state/panda_joint4"]
    assert hits[0]["value"] == pytest.approx(n / 30 * 1e3)


def test_short_hold_is_ignored(raw, thresholds, profile):
    a, _ = moving_rows(raw)
    raw["state"][a:a + 5, 3] = raw["state"][a, 3]
    r = run_checks(raw, thresholds, profile)
    assert not flagged(r, "frozen")


def test_gripper_at_its_limit_is_not_frozen(raw, thresholds, profile):
    fingers = raw["state"][:, 7]
    assert (fingers == fingers.max()).mean() > 0.3
    r = run_checks(raw, thresholds, profile)
    assert not [f for f in r["findings"] if f["check"] == "frozen" and "finger" in (f["stream"] or "")]


def test_quantized_joint_that_pauses_is_not_frozen(raw, thresholds, profile):
    # real encoders report the exact same count while a joint is still; that is not a fault
    a, b = moving_rows(raw)
    q = raw["state"][:, 3].copy()
    v = np.gradient(q)
    v[a:a + 25] *= np.concatenate([np.linspace(1, 0, 6), np.zeros(13), np.linspace(0, 1, 6)])
    q = q[0] + np.cumsum(v) - v[0]
    raw["state"][:, 3] = np.round(q / 1e-3) * 1e-3
    r = run_checks(raw, thresholds, profile)
    assert not [f for f in flagged(r, "frozen") if f["stream"] == "state/panda_joint4"]


def test_idle_robot_is_not_frozen(thresholds, profile):
    raw = clean_episode(3, idle_lead_s=2.0, idle_tail_s=2.0)
    r = run_checks(raw, thresholds, profile)
    assert not flagged(r, "frozen")


def test_delta_action_held_at_zero_is_not_frozen(raw, thresholds, profile):
    assert profile.lag.get("mode") == "delta"
    a, b = moving_rows(raw)
    raw["action"][a:a + 20, 0] = 0.0
    r = run_checks(raw, thresholds, profile)
    assert not [f for f in flagged(r, "frozen") if f["stream"] == "action/dx"]


def test_object_poses_are_not_checked(thresholds, profile):
    from epcheck.episode import Group

    ep = to_episode(clean_episode(3, with_frames=False))
    pose = np.zeros((ep.n, 2))
    pose[ep.n // 2:] = [0.05, 0.3]   # a cube knocked across the table in one tick
    pose[:, 1] += np.linspace(0, 1e-3, ep.n)
    ep.groups["observation.environment_state"] = Group(pose, ["cube_x", "cube_qx"])
    r = check_episode(ep, thresholds, profile)
    assert not [f for f in r["findings"] if (f["stream"] or "").startswith("observation.environment_state")]


# jumps

def test_teleport_detected(raw, thresholds, profile):
    a, _ = moving_rows(raw)
    raw["state"][a + 5:, 0] += 0.4
    r = run_checks(raw, thresholds, profile)
    hits = flagged(r, "jumps")
    assert any(h["stream"] == "state/panda_joint1" and abs(h["t_start"] - (a + 4) / 30) < 1e-6 for h in hits)


def test_angle_wrap_is_reported_as_a_wrap(raw, thresholds, profile):
    yaw = np.linspace(2.6, 3.6, len(raw["state"]))
    raw["state"][:, 15] = (yaw + np.pi) % (2 * np.pi) - np.pi
    r = run_checks(raw, thresholds, profile)
    kinds = {f["kind"] for f in r["findings"] if f["stream"] == "state/ee_qz"}
    assert "angle_wrap" in kinds and "jump_pct_range" not in kinds


def test_effort_channels_are_not_checked_for_jumps(thresholds, profile):
    from epcheck.episode import Group
    from epcheck.scan import check_episode
    from epcheck.synthetic import to_episode

    ep = to_episode(clean_episode(3, with_frames=False))
    spiky = np.random.default_rng(0).normal(0, 1, (ep.n, 2))
    ep.groups["observation.effort"] = Group(spiky, ["j1", "j2"])
    r = check_episode(ep, thresholds, profile)
    assert not [f for f in r["findings"] if (f["stream"] or "").startswith("observation.effort")]


def test_gripper_steps_are_not_jumps(raw, thresholds, profile):
    assert len(np.unique(raw["action"][:, 6])) == 2
    r = run_checks(raw, thresholds, profile)
    assert not [f for f in r["findings"] if f["check"] == "jumps" and "gripper" in f["stream"]]


def test_finger_snapping_shut_is_not_a_jump(raw, thresholds, profile):
    a, _ = moving_rows(raw)
    raw["state"][a:, 7] = raw["state"][:, 7].min()
    r = run_checks(raw, thresholds, profile)
    assert not [f for f in r["findings"] if f["check"] == "jumps" and "finger" in f["stream"]]


# lag

def test_lag_of_clean_data_is_one_tick(raw, thresholds, profile):
    r = run_checks(raw, thresholds, profile)
    assert profile.lag["mode"] == "delta"
    assert r["measurements"]["lag"]["lag_ticks"] == pytest.approx(1.0, abs=0.2)


@pytest.mark.parametrize("k", [2, 4])
def test_action_latency_shows_as_lag_shift(raw, thresholds, profile, k):
    raw["action"] = np.concatenate([np.repeat(raw["action"][:1], k, axis=0), raw["action"][:-k]])
    r = run_checks(raw, thresholds, profile)
    assert r["measurements"]["lag"]["lag_ticks"] == pytest.approx(1.0 - k, abs=0.3)
    assert flagged(r, "lag", "lag_below_min_ticks")


def test_lag_change_within_episode(raw, thresholds, profile):
    n = len(raw["action"])
    k = 5
    late = raw["action"].copy()
    late[n // 2 + k:] = raw["action"][n // 2:n - k]
    raw["action"] = late
    r = run_checks(raw, thresholds, profile)
    assert r["measurements"]["lag"]["lag_range_ticks"] >= 3


def test_absolute_actions_pick_absolute_mode(thresholds):
    from epcheck.profile import build
    from epcheck.synthetic import to_episode

    eps = []
    for s in range(12):
        raw = clean_episode(s, with_frames=False)
        target = np.roll(raw["state"][:, :7], -2, axis=0)
        target[-2:] = raw["state"][-1, :7]
        raw["action"] = np.concatenate([target, raw["action"][:, 6:]], axis=1)
        raw["action_names"] = [f"q{i}_target" for i in range(7)] + ["gripper"]
        eps.append(to_episode(raw))
    p = build(eps, thresholds)
    assert p.lag["mode"] == "absolute"


# idle

def test_idle_lead_and_tail_suggest_trim(thresholds, profile):
    raw = clean_episode(4, idle_lead_s=0.8, idle_tail_s=1.0)
    r = run_checks(raw, thresholds, profile)
    kinds = {f["kind"] for f in r["findings"] if f["check"] == "idle"}
    assert {"idle_lead", "idle_tail"} <= kinds
    assert r["verdict"] == "trim"
    start, end = r["measurements"]["idle"]["trim_s"]
    assert 0.8 <= start <= 1.1  # min-jerk start is slow, so motion crosses the threshold a little late


def test_mostly_idle_episode_warns(thresholds, profile):
    raw = clean_episode(4, idle_lead_s=5.0, idle_tail_s=2.0)
    r = run_checks(raw, thresholds, profile)
    assert flagged(r, "idle", "idle_total_pct")


def test_robot_that_never_moves(thresholds, profile):
    raw = clean_episode(4, with_frames=False)
    raw["state"][:] = raw["state"][0]
    raw["action"][:, :6] = 0
    r = run_checks(raw, thresholds, profile)
    assert flagged(r, "idle")
    assert not flagged(r, "frozen")
    assert not flagged(r, "jumps")


# missing

def test_nan_action_is_critical(raw, thresholds, profile):
    raw["action"][40:43, 2] = np.nan
    r = run_checks(raw, thresholds, profile)
    hits = flagged(r, "missing", "nonfinite_action", "critical")
    assert hits and hits[0]["value"] == 3


def test_missing_video_frames(raw, thresholds, profile):
    raw["frames"]["front"] = raw["frames"]["front"][:-6]
    r = run_checks(raw, thresholds, profile)
    hits = flagged(r, "missing", "missing_frames")
    assert hits and hits[0]["value"] == 6
