"""Synthetic pick-and-place episodes with a known answer, for tests and the bundled example."""

from __future__ import annotations

import numpy as np

from epcheck.episode import Episode, Group, Stream
from epcheck.io.video import frame_change

JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGERS = ["panda_finger_joint1", "panda_finger_joint2"]
EE = ["ee_x", "ee_y", "ee_z", "ee_qw", "ee_qx", "ee_qy", "ee_qz"]
STATE_NAMES = JOINTS + FINGERS + EE
ACTION_NAMES = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
OPEN, CLOSED = 0.04, 0.021
HOME = np.array([0.0, -0.57, 0.0, -2.81, 0.0, 3.04, 0.74])


def _min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0, 1, n)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _fk(q: np.ndarray) -> np.ndarray:
    # not real Franka kinematics, just a smooth map with roughly the right workspace
    x = 0.45 + 0.25 * np.sin(q[:, 0] * 0.8) * np.cos(q[:, 1] + 0.57) + 0.08 * q[:, 3] + 0.22
    y = 0.30 * np.sin(q[:, 0]) + 0.04 * q[:, 2]
    z = 0.45 + 0.25 * (q[:, 1] + 0.57) - 0.12 * (q[:, 3] + 2.81) + 0.03 * q[:, 5]
    yaw = 0.5 * q[:, 6] - 0.37 + 0.1 * q[:, 0]
    quat = np.stack([np.zeros_like(yaw), np.cos(yaw / 2), np.sin(yaw / 2), np.zeros_like(yaw)], axis=1)
    quat[:, 0] = 0.02 * np.sin(q[:, 4])
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return np.concatenate([np.stack([x, y, z], axis=1), quat], axis=1)


def clean_episode(
    seed: int,
    fps: float = 30.0,
    camera_period: dict | None = None,
    idle_lead_s: float = 0.0,
    idle_tail_s: float = 0.0,
    image_size: int = 64,
    with_frames: bool = True,
) -> dict:
    """One pick-and-place-like episode as plain arrays.

    Keys: state (T, 16), action (T, 7), sim_time (T,), capture_time {stream: (T,)},
    frames {camera: (T, H, W) uint8}, plus channel names.
    """
    rng = np.random.default_rng(seed)
    camera_period = {"front": 1, "wrist": 1} if camera_period is None else camera_period

    def seg(lo, hi):
        return int(rng.integers(int(lo * fps), int(hi * fps) + 1))

    phases = [
        ("approach", seg(1.2, 2.0), 1),
        ("descend", seg(0.6, 1.0), 1),
        ("grasp", seg(0.3, 0.5), 0),
        ("lift", seg(0.6, 1.0), 1),
        ("move", seg(1.0, 1.8), 1),
        ("place", seg(0.6, 1.0), 1),
        ("release", seg(0.3, 0.5), 0),
        ("retreat", seg(0.6, 1.0), 1),
    ]
    q = HOME + rng.normal(0, 0.05, 7)
    qs, grip_cmd, finger = [], [], []
    closed = False
    lead = int(idle_lead_s * fps)
    if lead:
        qs.append(np.repeat(q[None], lead, axis=0))
        grip_cmd += [1.0] * lead
        finger += [OPEN] * lead
    for name, n, moves in phases:
        if moves:
            target = q + rng.normal(0, 0.25, 7) * np.array([1, 0.6, 1, 0.5, 1, 0.5, 1])
            path = q + _min_jerk(n)[:, None] * (target - q)
            q = target
        else:
            path = np.repeat(q[None], n, axis=0) + rng.normal(0, 2e-6, (n, 7))
        qs.append(path)
        if name == "grasp":
            closed = True
        if name == "release":
            closed = False
        grip_cmd += [-1.0 if closed else 1.0] * n
        finger += [CLOSED if closed else OPEN] * n
    tail = int(idle_tail_s * fps)
    if tail:
        qs.append(np.repeat(q[None], tail, axis=0))
        grip_cmd += [1.0] * tail
        finger += [OPEN] * tail

    q_all = np.concatenate(qs)
    T = len(q_all)
    finger = np.asarray(finger)
    # fingers lag the command by a few ticks and jitter a little while squeezing the cube
    finger = np.convolve(np.pad(finger, (4, 0), mode="edge"), np.ones(5) / 5, mode="valid")
    finger = np.where(np.abs(finger - OPEN) < 1e-12, OPEN, finger + rng.normal(0, 2e-6, T) * (finger < OPEN - 1e-4))
    fingers = np.stack([finger, finger], axis=1)
    ee = _fk(q_all)
    state = np.concatenate([q_all, fingers, ee], axis=1)

    action = np.zeros((T, 7))
    scale = 0.01
    action[:-1, :3] = (ee[1:, :3] - ee[:-1, :3]) / scale
    yaw = np.unwrap(2 * np.arctan2(ee[:, 6], ee[:, 5]))
    action[:-1, 5] = np.diff(yaw) / scale
    action[-1, :6] = action[-2, :6]
    action[:, :6] += rng.normal(0, 1e-3, (T, 6))
    action[:, 6] = grip_cmd

    sim_time = np.arange(T) / fps
    capture, frames = {}, {}
    for cam, period in camera_period.items():
        held = (np.arange(T) // period) * period
        capture[cam] = sim_time[held]
        if with_frames:
            frames[cam] = _render(ee[held], finger[held], q_all[held], cam, image_size)
    return {
        "fps": fps,
        "state": state.astype(np.float32).astype(np.float64),
        "action": action.astype(np.float32).astype(np.float64),
        "sim_time": sim_time,
        "capture_time": capture,
        "frames": frames,
        "state_names": list(STATE_NAMES),
        "action_names": list(ACTION_NAMES),
    }


def _render(ee: np.ndarray, finger: np.ndarray, q: np.ndarray, cam: str, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size] / size
    out = np.empty((len(ee), size, size), np.uint8)

    def blob(cx, cy, r):
        return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r**2))

    for i, (p, f) in enumerate(zip(ee, finger)):
        if cam == "wrist":
            # table texture seen from the hand: shifts with position, rotates with yaw, scales with height
            yaw = 2 * np.arctan2(p[5], p[4])
            u, v = xx - 0.5, yy - 0.5
            c, sn = np.cos(yaw), np.sin(yaw)
            zoom = 6.0 / max(p[2], 0.05)
            tx = (c * u - sn * v) * zoom / 10 + p[0] * 8
            ty = (sn * u + c * v) * zoom / 10 + p[1] * 8
            img = 110 + 45 * np.sin(2 * np.pi * tx * 1.7) * np.cos(2 * np.pi * ty * 1.3) + 25 * np.sin(2 * np.pi * (tx + ty))
            gap = 0.5 * f / OPEN * 0.3
            fingers = (np.abs(xx - 0.5 + gap) < 0.04) | (np.abs(xx - 0.5 - gap) < 0.04)
            img = np.where(fingers & (yy > 0.7), 230, img)
        else:
            qi = q[i]
            hand = blob(0.5 + 1.2 * p[1], 1.1 - 1.2 * p[2], 0.07)
            elbow = blob(0.5 + 0.4 * np.sin(qi[0]) + 0.1 * qi[2], 0.45 - 0.25 * (qi[1] + 0.57) - 0.05 * qi[4], 0.09)
            wrist = blob(0.5 + 0.3 * qi[6] - 0.2, 0.7 + 0.1 * (qi[3] + 2.81) - 0.1 * (qi[5] - 3.0), 0.06)
            img = 40 + 150 * hand + 120 * elbow + 100 * wrist + 30 * yy + 40 * (f / OPEN) * hand
        out[i] = np.clip(img, 0, 255).astype(np.uint8)
    return out


def to_episode(raw: dict, episode_id: str = "0", true_time: bool = True) -> Episode:
    fps = raw["fps"]
    n = len(raw["state"])
    streams = {}
    for name, ct in raw.get("capture_time", {}).items():
        streams[name] = Stream(name, capture_time=np.asarray(ct, float))
    for name, fr in raw.get("frames", {}).items():
        s = streams.setdefault(name, Stream(name))
        s.pts = np.arange(len(fr)) / fps
        s.frame_change = frame_change(_thumb(fr))
    return Episode(
        episode_id=episode_id,
        fps=fps,
        n=n,
        t_nominal=np.arange(n) / fps,
        t_true=np.asarray(raw["sim_time"], float) if true_time and raw.get("sim_time") is not None else None,
        time_source="sim_time" if true_time and raw.get("sim_time") is not None else None,
        groups={
            "state": Group(np.asarray(raw["state"], float), list(raw["state_names"])),
            "action": Group(np.asarray(raw["action"], float), list(raw["action_names"])),
        },
        streams=streams,
        expected_length=n,
    )


def _thumb(frames: np.ndarray, size: int = 64) -> np.ndarray:
    f = frames if frames.ndim == 3 else frames.mean(axis=3)
    if f.shape[1] == size and f.shape[2] == size:
        return f.astype(np.uint8)
    h, w = f.shape[1] // size, f.shape[2] // size
    return f[:, : h * size, : w * size].reshape(len(f), size, h, size, w).mean(axis=(2, 4)).astype(np.uint8)
