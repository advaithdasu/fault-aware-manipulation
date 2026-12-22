from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

THUMB = 64


@dataclass
class DecodedVideo:
    times: np.ndarray  # presentation time of each frame, seconds
    thumbs: np.ndarray  # (N, THUMB, THUMB) uint8 grayscale


def decode_thumbnails(path: str | Path, size: int = THUMB, start: float = 0.0, end: float = float("inf")) -> DecodedVideo:
    """Grayscale thumbnails of the frames with start <= time < end."""
    import av

    times, thumbs = [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if start > 0:
            container.seek(int(max(0.0, start - 1.0) / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * stream.time_base)
            if t < start:
                continue
            if t >= end:
                break
            times.append(t)
            small = frame.reformat(width=size, height=size, format="gray")
            thumbs.append(small.to_ndarray())
    if not thumbs:
        return DecodedVideo(np.zeros(0), np.zeros((0, size, size), np.uint8))
    order = np.argsort(times)
    return DecodedVideo(np.asarray(times)[order], np.stack(thumbs)[order])


def frame_change(thumbs: np.ndarray) -> np.ndarray:
    """Mean absolute change against the previous frame, in 0-255 units. First entry is NaN."""
    out = np.full(len(thumbs), np.nan)
    if len(thumbs) > 1:
        d = np.abs(np.diff(thumbs.astype(np.int16), axis=0))
        out[1:] = d.reshape(len(d), -1).mean(axis=1)
    return out
