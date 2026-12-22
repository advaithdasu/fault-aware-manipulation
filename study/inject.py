"""Defect injectors.

Each one takes an episode (layout in lerobot_io.py), a severity and a numpy Generator, and returns
(new_episode, events). Events record what changed, in the original row numbers.
"""

from __future__ import annotations

import copy
import zlib

import numpy as np

ARM_JOINTS = 7


def _copy(ep):
    return copy.deepcopy(ep)


def _rows(ep):
    return len(ep["state"])


def _take_rows(ep, keep_obs, keep_act=None):
    keep_act = keep_obs if keep_act is None else keep_act
    out = _copy(ep)
    out["state"] = ep["state"][keep_obs]
    out["sim_time"] = ep["sim_time"][keep_obs]
    out["capture_time"] = {k: v[keep_obs] for k, v in ep.get("capture_time", {}).items()}
    out["frames"] = {k: v[keep_obs] for k, v in ep.get("frames", {}).items()}
    out["action"] = ep["action"][keep_act]
    return out


def _pick_runs(rng, T, target, length_fn, margin=2, max_tries=10_000):
    """Non-overlapping [start, end) runs covering roughly `target` rows."""
    taken = np.zeros(T, bool)
    runs, covered, tries = [], 0, 0
    while covered < target and tries < max_tries:
        tries += 1
        L = max(1, int(length_fn()))
        if T - 2 * margin - L <= 0:
            break
        a = int(rng.integers(margin, T - margin - L))
        if taken[max(0, a - 1):a + L + 1].any():
            continue
        taken[a:a + L] = True
        runs.append((a, a + L))
        covered += L
    return sorted(runs)


def action_latency(ep, k, rng=None):
    """Logged actions trail the observations by k ticks (row t pairs obs t with the command from t-k)."""
    k = int(k)
    if k == 0:
        return _copy(ep), []
    T = _rows(ep)
    out = _take_rows(ep, np.arange(k, T), np.arange(0, T - k))
    return out, [{"type": "action_latency", "k": k, "rows_trimmed": k}]


def dropped_ticks(ep, frac, rng, mean_burst=2.0):
    """Delete bursts of rows without re-timing what is left."""
    if frac == 0:
        return _copy(ep), []
    T = _rows(ep)
    target = int(round(frac * T))
    if target == 0:
        target = 1 if rng.random() < frac * T else 0
    if target == 0:
        return _copy(ep), []
    runs = _pick_runs(rng, T, target, lambda: rng.geometric(1.0 / mean_burst), margin=2)
    drop = np.zeros(T, bool)
    for a, b in runs:
        drop[a:b] = True
    out = _take_rows(ep, np.flatnonzero(~drop))
    return out, [{"type": "dropped_ticks", "start": a, "length": b - a, "t": float(ep["sim_time"][a])} for a, b in runs]


def frozen_state(ep, frac, rng, run_len=(5, 40), max_joints=3):
    """Hold a few arm joints at their last value for short runs."""
    if frac == 0:
        return _copy(ep), []
    out = _copy(ep)
    T = _rows(ep)
    target = int(round(frac * T))
    runs = _pick_runs(rng, T, max(target, 1), lambda: rng.integers(run_len[0], run_len[1] + 1), margin=1)
    events = []
    for a, b in runs:
        joints = sorted(rng.choice(ARM_JOINTS, size=int(rng.integers(1, max_joints + 1)), replace=False).tolist())
        hold = out["state"][a - 1, joints]
        out["state"][a:b, joints] = hold
        events.append({"type": "frozen_state", "start": a, "length": b - a, "joints": joints, "t": float(ep["sim_time"][a])})
    return out, events


def timing_jitter(ep, std_ticks, rng, log_capture_time=True):
    """Each observation was really sampled |N(0, std)| before its tick; values are interpolated to match."""
    if std_ticks == 0:
        return _copy(ep), []
    out = _copy(ep)
    t = ep["sim_time"]
    dt = float(np.median(np.diff(t)))
    offset = -np.abs(rng.normal(0.0, std_ticks * dt, len(t)))
    ts = np.clip(t + offset, t[0], t[-1])
    out["state"] = np.stack([np.interp(ts, t, ep["state"][:, j]) for j in range(ep["state"].shape[1])], axis=1)
    if log_capture_time:
        out.setdefault("capture_time", {})["state"] = ts
    return out, [{"type": "timing_jitter", "std_ticks": float(std_ticks), "mean_offset_ms": float(-offset.mean() * 1e3)}]


def _shift_stream(out, ep, cam, idx):
    if cam in ep.get("frames", {}):
        out["frames"][cam] = ep["frames"][cam][idx]
    if cam in ep.get("capture_time", {}):
        out["capture_time"][cam] = ep["capture_time"][cam][idx]


def camera_lag(ep, k, rng=None):
    """Every camera shows the frame from k ticks earlier."""
    k = int(k)
    if k == 0:
        return _copy(ep), []
    out = _copy(ep)
    idx = np.clip(np.arange(_rows(ep)) - k, 0, None)
    for cam in ep.get("frames", {}):
        _shift_stream(out, ep, cam, idx)
    return out, [{"type": "camera_lag", "k": k}]


def stale_camera(ep, frac, rng, run_len=(3, 30)):
    """Cameras repeat one frame for a stretch of ticks. Each camera stalls independently."""
    if frac == 0:
        return _copy(ep), []
    out = _copy(ep)
    T = _rows(ep)
    events = []
    for cam in ep.get("frames", {}):
        runs = _pick_runs(rng, T, max(int(round(frac * T)), 1), lambda: rng.integers(run_len[0], run_len[1] + 1), margin=1)
        idx = np.arange(T)
        for a, b in runs:
            idx[a:b] = a - 1
        _shift_stream(out, ep, cam, idx)
        events += [{"type": "stale_camera", "camera": cam, "start": a, "length": b - a, "t": float(ep["sim_time"][a])} for a, b in runs]
    return out, events


def camera_drift(ep, total_ticks, rng=None):
    """Camera delay grows linearly from zero to total_ticks over the episode."""
    if total_ticks == 0:
        return _copy(ep), []
    out = _copy(ep)
    T = _rows(ep)
    delay = np.round(np.linspace(0, total_ticks, T)).astype(int)
    idx = np.clip(np.arange(T) - delay, 0, None)
    for cam in ep.get("frames", {}):
        _shift_stream(out, ep, cam, idx)
    return out, [{"type": "camera_drift", "total_ticks": float(total_ticks)}]


DEFECTS = {
    "D1": ("action_latency", action_latency, "ticks"),
    "D2": ("dropped_ticks", dropped_ticks, "fraction"),
    "D3": ("frozen_state", frozen_state, "fraction"),
    "D4": ("timing_jitter", timing_jitter, "ticks (std)"),
    "D5": ("camera_lag", camera_lag, "ticks"),
    "D6": ("stale_camera", stale_camera, "fraction"),
    "D7": ("camera_drift", camera_drift, "ticks"),
}


def episode_rng(seed: int, defect: str, episode_index: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(defect.encode()), int(episode_index)])


def affected_episodes(indices, fraction: float, seed: int, defect: str) -> set:
    indices = sorted(indices)
    if fraction >= 1.0:
        return set(indices)
    rng = np.random.default_rng([int(seed), zlib.crc32(defect.encode()), 999_983])
    n = int(round(fraction * len(indices)))
    return set(rng.choice(indices, size=n, replace=False).tolist())


def iter_inject(episodes, indices, defect: str, level: float, seed: int, fraction: float, manifest: dict):
    """Apply one defect to a fixed subset of `indices`, one episode at a time. Fills `manifest`."""
    name, fn, unit = DEFECTS[defect]
    hit = affected_episodes(indices, fraction, seed, defect) if level else set()
    for ep in episodes:
        i = ep["episode_index"]
        if i in hit:
            new, events = fn(ep, level, episode_rng(seed, defect, i))
        else:
            new, events = _copy(ep), []
        manifest[str(i)] = {"affected": i in hit and bool(events), "rows_before": _rows(ep), "rows_after": _rows(new), "events": events}
        yield new


def manifest_header(defect: str, level: float, seed: int, fraction: float, fps: float | None) -> dict:
    name, _, unit = DEFECTS[defect]
    return {
        "defect": defect,
        "name": name,
        "level": level,
        "unit": unit,
        "level_ms": level / fps * 1e3 if fps and unit.startswith("ticks") else None,
        "seed": seed,
        "episode_fraction": fraction,
        "fps": fps,
    }


def inject_episodes(episodes, defect: str, level: float, seed: int, fraction: float = 1.0):
    """Apply one defect to a fixed subset of episodes. Returns (episodes, manifest)."""
    episodes = list(episodes)
    manifest = {}
    out = list(iter_inject(episodes, [e["episode_index"] for e in episodes], defect, level, seed, fraction, manifest))
    fps = episodes[0]["fps"] if episodes else None
    return out, {**manifest_header(defect, level, seed, fraction, fps), "episodes": manifest}


def main():
    import argparse
    import json
    from pathlib import Path

    from epcheck.io.lerobot_v3 import LeRobotSource, ReadOptions
    from study.lerobot_io import read_dataset, write_dataset

    ap = argparse.ArgumentParser(description="Write a corrupted copy of the training split.")
    ap.add_argument("--src", required=True)
    ap.add_argument("--split", help="split.json; defaults to <src>/split.json")
    ap.add_argument("--defect", required=True, choices=sorted(DEFECTS))
    ap.add_argument("--level", type=float, required=True)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", action="store_true", help="decode and rewrite videos (camera defects)")
    ap.add_argument("--drop-env-state", action="store_true", help="leave out object poses, so a vision policy has to use its cameras")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    split = json.loads(Path(a.split or Path(a.src, "split.json")).read_text())
    level = int(a.level) if a.level.is_integer() and DEFECTS[a.defect][2].startswith("ticks") else a.level
    order, by_source = [], {}

    def source():
        # one at a time: a decoded camera dataset doesn't fit in memory
        for ep in read_dataset(a.src, frames=a.frames, episodes=split["train"]):
            if a.drop_env_state:
                ep.pop("env_state", None)
                ep.pop("env_state_names", None)
            order.append(ep["episode_index"])
            yield ep

    fps = LeRobotSource(a.src, ReadOptions(decode_video=False)).fps
    n = write_dataset(a.out, iter_inject(source(), split["train"], a.defect, level, a.seed, a.fraction, by_source),
                      fps=fps, repo_id=f"local/{Path(a.out).name}")
    # the writer renumbers episodes 0..n-1
    manifest = {
        **manifest_header(a.defect, level, a.seed, a.fraction, fps),
        "episodes": {str(j): {"source_episode": i, **by_source[str(i)]} for j, i in enumerate(order)},
        "source": str(a.src),
        "env_state_dropped": bool(a.drop_env_state),
    }
    Path(a.out, "ground_truth_defects.json").write_text(json.dumps(manifest, indent=1))
    hit = sum(m["affected"] for m in manifest["episodes"].values())
    print(f"{a.defect} level {level}: {hit}/{n} episodes changed -> {a.out}")


if __name__ == "__main__":
    main()
