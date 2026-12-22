from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from epcheck.episode import Episode, Group, Stream, is_uniform
from epcheck.io.video import decode_thumbnails, frame_change

DEFAULT_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
GROUP_ALIASES = {"observation.state": "state", "action": "action"}


@dataclass
class ReadOptions:
    time_columns: tuple[str, ...] = ("sim_time", "log_time", "wall_time", "true_timestamp")
    capture_prefixes: tuple[str, ...] = ("capture_time.", "observation.capture_time.")
    decode_video: bool = True
    groups: tuple[str, ...] | None = None  # feature keys to scan; None = action and numeric observation.*


@dataclass
class Unit:
    """A slice of work for one worker: one data file and the episodes stored in it."""

    data_file: str
    episodes: list[dict] = field(default_factory=list)


def _feature_names(key: str, feat: dict) -> list[str]:
    dim = int(np.prod(feat.get("shape", [1])))
    names = feat.get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()), None)
    if isinstance(names, list) and len(names) == dim and all(isinstance(n, str) for n in names):
        return list(names)
    return [f"{key}[{i}]" for i in range(dim)]


class LeRobotSource:
    format = "lerobot"

    def __init__(self, root: str | Path, options: ReadOptions | None = None):
        self.root = Path(root)
        self.opt = options or ReadOptions()
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.version = str(self.info.get("codebase_version", "v3.0"))
        self.fps = float(self.info["fps"])
        self.features = self.info["features"]
        self.video_keys = [k for k, f in self.features.items() if f.get("dtype") == "video"]
        self.episodes = self._read_episode_meta()
        self.name = self.root.name

    @property
    def n_episodes(self) -> int:
        return len(self.episodes)

    def _read_episode_meta(self) -> list[dict]:
        if self.version.startswith("v2"):
            rows = [json.loads(l) for l in (self.root / "meta" / "episodes.jsonl").read_text().splitlines() if l]
            chunks = int(self.info.get("chunks_size", 1000))
            out = []
            for r in rows:
                ep = int(r["episode_index"])
                chunk = ep // chunks
                rec = {
                    "episode_index": ep,
                    "length": int(r["length"]),
                    "data_file": self.info["data_path"].format(episode_chunk=chunk, episode_index=ep),
                }
                for k in self.video_keys:
                    rec[f"video:{k}"] = (
                        self.info["video_path"].format(episode_chunk=chunk, video_key=k, episode_index=ep),
                        0.0,
                        None,
                    )
                out.append(rec)
            return out

        files = sorted((self.root / "meta" / "episodes").rglob("*.parquet"))
        cols = None
        out = []
        for f in files:
            schema = pq.read_schema(f)
            cols = [c for c in schema.names if not c.startswith("stats/")]
            t = pq.read_table(f, columns=cols).to_pydict()
            for i in range(len(t["episode_index"])):
                rec = {
                    "episode_index": int(t["episode_index"][i]),
                    "length": int(t["length"][i]),
                    "data_file": self.info["data_path"].format(
                        chunk_index=t["data/chunk_index"][i], file_index=t["data/file_index"][i]
                    ),
                }
                for k in self.video_keys:
                    if f"videos/{k}/chunk_index" not in t:
                        continue
                    rec[f"video:{k}"] = (
                        self.info["video_path"].format(
                            video_key=k,
                            chunk_index=t[f"videos/{k}/chunk_index"][i],
                            file_index=t[f"videos/{k}/file_index"][i],
                        ),
                        float(t[f"videos/{k}/from_timestamp"][i]),
                        float(t[f"videos/{k}/to_timestamp"][i]),
                    )
                out.append(rec)
        out.sort(key=lambda r: r["episode_index"])
        return out

    def units(self, episode_indices: list[int] | None = None, chunk: int = 16) -> list[Unit]:
        """v3 packs many episodes per file, so work is split into small runs of episodes."""
        wanted = None if episode_indices is None else set(episode_indices)
        by_file: dict[str, list] = {}
        for rec in self.episodes:
            if wanted is not None and rec["episode_index"] not in wanted:
                continue
            by_file.setdefault(rec["data_file"], []).append(rec)
        return [Unit(f, recs[i:i + chunk]) for f, recs in by_file.items() for i in range(0, len(recs), chunk)]

    def _group_keys(self, columns: list[str]) -> list[str]:
        if self.opt.groups is not None:
            return [k for k in self.opt.groups if k in columns]
        keys = []
        for k, f in self.features.items():
            if k in DEFAULT_COLUMNS or k in self.opt.time_columns or k not in columns:
                continue
            if f.get("dtype") in ("video", "image", "string") or self._capture_stream(k):
                continue
            if k != "action" and not k.startswith("observation."):
                continue
            if f.get("dtype", "").startswith(("float", "int", "bool")):
                keys.append(k)
        return keys

    def _capture_stream(self, key: str) -> str | None:
        for p in self.opt.capture_prefixes:
            if key.startswith(p):
                return key[len(p):]
        return None

    def load_unit(self, unit: Unit):
        wanted = pa.array([r["episode_index"] for r in unit.episodes])
        table = pq.read_table(self.root / unit.data_file, filters=pc.field("episode_index").isin(wanted))
        columns = table.column_names
        group_keys = self._group_keys(columns)
        time_col = next((c for c in self.opt.time_columns if c in columns), None)
        capture_cols = {self._capture_stream(c): c for c in columns if self._capture_stream(c)}
        ep_col = table.column("episode_index").to_numpy()

        for rec in unit.episodes:
            mask = ep_col == rec["episode_index"]
            sub = table.filter(pa.array(mask))
            if "frame_index" in columns:
                sub = sub.sort_by("frame_index")
            yield self._episode(rec, sub, group_keys, time_col, capture_cols)

    def _episode(self, rec, sub: pa.Table, group_keys, time_col, capture_cols) -> Episode:
        n = sub.num_rows
        if "timestamp" in sub.column_names:
            t_nominal = _scalar(sub, "timestamp")
        else:
            t_nominal = np.arange(n) / self.fps

        t_true, source = None, None
        if time_col is not None:
            t_true, source = _scalar(sub, time_col), time_col
        elif not is_uniform(t_nominal, self.fps):
            t_true, source = t_nominal, "timestamp"

        groups = {}
        for k in group_keys:
            vals = _matrix(sub, k)
            groups[GROUP_ALIASES.get(k, k)] = Group(vals, _feature_names(k, self.features[k]))

        t0 = 0.0
        if t_true is not None and n and np.isfinite(t_true[0]):
            t0 = float(t_true[0])
        streams: dict[str, Stream] = {}
        for name, col in capture_cols.items():
            streams[name] = Stream(name, capture_time=_scalar(sub, col) - t0)

        if self.opt.decode_video:
            for k in self.video_keys:
                if f"video:{k}" not in rec:
                    continue
                path, v0, v1 = rec[f"video:{k}"]
                if not (self.root / path).exists():
                    streams.setdefault(k.split(".")[-1], Stream(k.split(".")[-1])).video_missing = True
                    continue
                half = 0.5 / self.fps
                vid = decode_thumbnails(self.root / path, start=v0 - half, end=(v1 - half) if v1 is not None else np.inf)
                name = k.split(".")[-1]
                s = streams.setdefault(name, Stream(name))
                s.pts = vid.times - v0
                s.frame_change = frame_change(vid.thumbs)

        return Episode(
            episode_id=str(rec["episode_index"]),
            fps=self.fps,
            n=n,
            t_nominal=t_nominal - (t_nominal[0] if n else 0.0),
            t_true=None if t_true is None else t_true - t0,
            time_source=source,
            groups=groups,
            streams=streams,
            expected_length=rec["length"],
        )


def _scalar(t: pa.Table, col: str) -> np.ndarray:
    c = t.column(col).combine_chunks()
    if pa.types.is_list(c.type) or pa.types.is_fixed_size_list(c.type):
        c = pc.list_flatten(c)
    return np.asarray(c.to_numpy(zero_copy_only=False), dtype=np.float64)


def _matrix(t: pa.Table, col: str) -> np.ndarray:
    c = t.column(col).combine_chunks()
    n = t.num_rows
    if c.null_count:
        rows = c.to_pylist()
        width = max((len(r) if isinstance(r, list) else 1) for r in rows if r is not None) if n else 0
        out = np.full((n, max(width, 1)), np.nan)
        for i, r in enumerate(rows):
            if r is not None:
                out[i, : len(r) if isinstance(r, list) else 1] = [np.nan if v is None else v for v in (r if isinstance(r, list) else [r])]
        return out
    if pa.types.is_list(c.type) or pa.types.is_fixed_size_list(c.type) or pa.types.is_large_list(c.type):
        flat = pc.list_flatten(c).to_numpy(zero_copy_only=False).astype(np.float64)
        return flat.reshape(n, -1) if n else flat.reshape(0, 0)
    return c.to_numpy(zero_copy_only=False).astype(np.float64).reshape(n, 1)
