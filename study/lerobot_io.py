"""Read and write LeRobot v3 datasets as plain-array episodes.

An episode is a dict with keys: fps, state (T, Ds), action (T, Da), sim_time (T,),
capture_time {stream: (T,)}, frames {camera: (T, H, W[, 3]) uint8}, state_names,
action_names, and optionally env_state (T, De) with env_state_names for object poses.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from epcheck.io.lerobot_v3 import LeRobotSource, ReadOptions, _matrix, _scalar

TASK = "stack the cubes"


def features_for(ep: dict) -> dict:
    feats = {
        "observation.state": {"dtype": "float32", "shape": (ep["state"].shape[1],), "names": list(ep["state_names"])},
        "action": {"dtype": "float32", "shape": (ep["action"].shape[1],), "names": list(ep["action_names"])},
        "sim_time": {"dtype": "float64", "shape": (1,), "names": None},
    }
    if ep.get("env_state") is not None:
        feats["observation.environment_state"] = {
            "dtype": "float32", "shape": (ep["env_state"].shape[1],), "names": list(ep["env_state_names"]),
        }
    for s in ep.get("capture_time", {}):
        feats[f"capture_time.{s}"] = {"dtype": "float64", "shape": (1,), "names": None}
    for cam, fr in ep.get("frames", {}).items():
        h, w = fr.shape[1:3]
        feats[f"observation.images.{cam}"] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    return feats


def write_dataset(root: str | Path, episodes, fps: float, repo_id: str = "local/robot-data-defects", robot_type: str = "franka_panda", overwrite: bool = True):
    """Write an iterable of episodes. The first episode fixes the schema."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    if root.exists():
        if not overwrite:
            raise FileExistsError(root)
        shutil.rmtree(root)
    root.parent.mkdir(parents=True, exist_ok=True)

    it = iter(episodes)
    first = next(it)
    feats = features_for(first)
    ds = LeRobotDataset.create(repo_id, fps=int(round(fps)), features=feats, root=root, robot_type=robot_type, use_videos=True)
    n = 0
    for ep in _chain(first, it):
        T = len(ep["state"])
        state = ep["state"].astype(np.float32)
        action = ep["action"].astype(np.float32)
        env_state = ep["env_state"].astype(np.float32) if ep.get("env_state") is not None else None
        for t in range(T):
            frame = {
                "observation.state": state[t],
                "action": action[t],
                "sim_time": np.array([ep["sim_time"][t]], np.float64),
                "task": TASK,
            }
            if env_state is not None:
                frame["observation.environment_state"] = env_state[t]
            for s, ct in ep.get("capture_time", {}).items():
                frame[f"capture_time.{s}"] = np.array([ct[t]], np.float64)
            for cam, fr in ep.get("frames", {}).items():
                img = fr[t]
                frame[f"observation.images.{cam}"] = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
            ds.add_frame(frame)
        ds.save_episode()
        n += 1
    ds.finalize()
    return n


def _chain(first, rest):
    yield first
    yield from rest


def read_dataset(root: str | Path, frames: bool = False, episodes: list[int] | None = None):
    """Yield episodes back as plain arrays. Full-resolution frames are decoded only when asked."""
    src = LeRobotSource(root, ReadOptions(decode_video=False))
    info = src.info
    names_s = info["features"]["observation.state"].get("names")
    names_a = info["features"]["action"].get("names")
    cap_cols = [k for k in info["features"] if k.startswith("capture_time.")]
    wanted = None if episodes is None else set(episodes)

    for unit in src.units():
        table = pq.read_table(Path(root) / unit.data_file)
        ep_col = table.column("episode_index").to_numpy()
        for rec in unit.episodes:
            if wanted is not None and rec["episode_index"] not in wanted:
                continue
            sub = table.filter(pa.array(ep_col == rec["episode_index"])).sort_by("frame_index")
            ep = {
                "episode_index": rec["episode_index"],
                "fps": src.fps,
                "state": _matrix(sub, "observation.state"),
                "action": _matrix(sub, "action"),
                "sim_time": _scalar(sub, "sim_time") if "sim_time" in sub.column_names else np.arange(sub.num_rows) / src.fps,
                "capture_time": {c.split(".", 1)[1]: _scalar(sub, c) for c in cap_cols},
                "frames": {},
                "state_names": names_s,
                "action_names": names_a,
            }
            if "observation.environment_state" in sub.column_names:
                ep["env_state"] = _matrix(sub, "observation.environment_state")
                ep["env_state_names"] = info["features"]["observation.environment_state"].get("names")
            if frames:
                for k in src.video_keys:
                    path, t0, t1 = rec[f"video:{k}"]
                    ep["frames"][k.split(".")[-1]] = decode_frames(Path(root) / path, t0, t1, src.fps)
            yield ep


def decode_frames(path: Path, t0: float, t1: float, fps: float) -> np.ndarray:
    import av

    half = 0.5 / fps
    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(max(0, int((t0 - 1.0) / s.time_base)), stream=s, backward=True)
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t < t0 - half:
                continue
            if t >= t1 - half:
                break
            out.append(f.to_ndarray(format="rgb24"))
    return np.stack(out)
