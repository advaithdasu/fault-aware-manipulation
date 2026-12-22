from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Group:
    """A block of numeric channels that belong together, e.g. joint state or the action vector."""

    values: np.ndarray  # (T, D)
    names: list[str]

    @property
    def dim(self) -> int:
        return self.values.shape[1]


@dataclass
class Stream:
    """A sensor stream that can run on its own clock (camera, or a separately timestamped state feed)."""

    name: str
    capture_time: np.ndarray | None = None  # per row, seconds; repeats when the row reuses an old sample
    pts: np.ndarray | None = None  # decoded frame times, episode-relative seconds
    frame_change: np.ndarray | None = None  # per decoded frame, mean abs pixel change vs the previous one
    video_missing: bool = False

    @property
    def n_frames(self) -> int | None:
        return None if self.pts is None else len(self.pts)


@dataclass
class Episode:
    episode_id: str
    fps: float
    n: int
    t_nominal: np.ndarray
    t_true: np.ndarray | None = None
    time_source: str | None = None
    groups: dict[str, Group] = field(default_factory=dict)
    streams: dict[str, Stream] = field(default_factory=dict)
    expected_length: int | None = None

    @property
    def time_mode(self) -> str:
        return "true" if self.t_true is not None else "nominal"

    @property
    def clock(self) -> np.ndarray:
        return self.t_true if self.t_true is not None else self.t_nominal

    @property
    def dt(self) -> float:
        return 1.0 / self.fps


def is_uniform(t: np.ndarray, fps: float, tol: float = 1e-4) -> bool:
    if len(t) < 2:
        return True
    d = np.diff(t.astype(np.float64))
    return bool(np.all(np.abs(d - 1.0 / fps) < max(tol, 1e-3 / fps)))
