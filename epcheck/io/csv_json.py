from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from epcheck.episode import Episode, Group, Stream

SUFFIXES = (".csv", ".tsv", ".txt", ".json", ".jsonl", ".ndjson")
TIME_NAMES = ("timestamp", "time", "t", "sim_time", "stamp", "log_time")
EPISODE_NAMES = ("episode_index", "episode", "episode_id", "ep")
UNIT_SCALE = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
LIST_CELL = re.compile(r"^\s*\[.*\]\s*$")


@dataclass
class TableOptions:
    time_column: str | None = None
    time_unit: str | None = None  # s, ms, us, ns; guessed from the median step when None
    episode_column: str | None = None
    state_prefixes: tuple[str, ...] = ("observation.state", "state", "obs", "joint")
    action_prefixes: tuple[str, ...] = ("action", "cmd", "command")
    capture_prefixes: tuple[str, ...] = ("capture_time.",)
    fps: float | None = None


def guess_time_unit(t: np.ndarray) -> str:
    d = np.diff(t[np.isfinite(t)])
    d = d[d > 0]
    if len(d) == 0:
        return "s"
    step = float(np.median(d))
    for unit in ("s", "ms", "us", "ns"):
        rate = 1.0 / (step * UNIT_SCALE[unit])
        if 0.5 <= rate <= 5000:
            return unit
    return "s"


def _flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}{k}."))
    elif isinstance(obj, (list, tuple)) and obj and all(isinstance(v, (int, float, type(None))) for v in obj):
        for i, v in enumerate(obj):
            out[f"{prefix[:-1]}.{i}"] = v
    else:
        out[prefix[:-1]] = obj
    return out


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        rows = [_flatten(json.loads(l)) for l in path.read_text().splitlines() if l.strip()]
        return pd.DataFrame(rows)
    if suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [data])
        return pd.DataFrame([_flatten(r) for r in data])

    sample = path.read_text(errors="replace")[:8192]
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=",\t;| ").delimiter
    except csv.Error:
        sep = ","
    df = pd.read_csv(path, sep=sep, skipinitialspace=True)
    for col in list(df.columns):
        if _is_text(df[col]) and df[col].notna().any() and df[col].dropna().astype(str).str.match(LIST_CELL).all():
            parts = df[col].fillna("[]").map(lambda s: json.loads(s) if s.strip() != "[]" else [])
            width = parts.map(len).max()
            expanded = pd.DataFrame(
                [list(p) + [np.nan] * (width - len(p)) for p in parts], columns=[f"{col}.{i}" for i in range(width)]
            )
            df = pd.concat([df.drop(columns=[col]), expanded], axis=1)
    return df


def _is_text(col: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(col) or pd.api.types.is_string_dtype(col)


def _base(col: str) -> str:
    """Group name for a column: `force.0`, `force[1]` and `force.x` all belong to `force`."""
    if "." in col:
        return col.rsplit(".", 1)[0]
    return re.sub(r"[\[_]?\d+\]?$", "", col)


class TableSource:
    format = "table"

    def __init__(self, path: str | Path, options: TableOptions | None = None):
        self.path = Path(path)
        self.opt = options or TableOptions()
        if self.path.is_dir():
            self.files = sorted(p for p in self.path.rglob("*") if p.suffix.lower() in SUFFIXES)
        else:
            self.files = [self.path]
        self.name = self.path.stem if self.path.is_file() else self.path.name
        self.fps = self.opt.fps
        self._index = None

    def _episodes_in(self, f: Path):
        df = read_table(f)
        ep_col = self.opt.episode_column or next((c for c in EPISODE_NAMES if c in df.columns), None)
        if ep_col is None:
            yield f.stem, df
        else:
            for ep, sub in df.groupby(ep_col, sort=True):
                yield f"{f.stem}:{ep}" if len(self.files) > 1 else str(ep), sub.reset_index(drop=True)

    @property
    def n_episodes(self) -> int:
        if self._index is None:
            self._index = [eid for f in self.files for eid, _ in self._episodes_in(f)]
        return len(self._index)

    def units(self, episode_indices=None):
        return [str(f) for f in self.files]

    def load_unit(self, unit: str):
        for eid, df in self._episodes_in(Path(unit)):
            yield self._episode(eid, df)

    def _episode(self, eid: str, df: pd.DataFrame) -> Episode:
        n = len(df)
        tcol = self.opt.time_column or next((c for c in TIME_NAMES if c in df.columns), None)
        t_true, t0, unit = None, 0.0, self.opt.time_unit
        if tcol is not None:
            raw = pd.to_numeric(df[tcol], errors="coerce").to_numpy(np.float64)
            unit = unit or guess_time_unit(raw)
            t0 = raw[0] if n and np.isfinite(raw[0]) else np.nanmin(raw)
            t_true = (raw - t0) * UNIT_SCALE[unit]

        fps = self.opt.fps
        if fps is None and t_true is not None:
            d = np.diff(t_true)
            d = d[np.isfinite(d) & (d > 0)]
            fps = 1.0 / float(np.median(d)) if len(d) else 1.0
        fps = fps or 1.0

        streams = {}
        skip = {tcol} if tcol else set()
        for c in df.columns:
            p = next((p for p in self.opt.capture_prefixes if c.startswith(p)), None)
            if p is None:
                continue
            raw = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)
            cu = unit or guess_time_unit(raw)
            base = t0 if tcol else raw[0]
            streams[c[len(p):]] = Stream(c[len(p):], capture_time=(raw - base) * UNIT_SCALE[cu])
            skip.add(c)

        ep_cols = {self.opt.episode_column, *EPISODE_NAMES}
        numeric = []
        for c in df.columns:
            if c in skip or c in ep_cols:
                continue
            col = df[c]
            if pd.api.types.is_numeric_dtype(col):
                numeric.append(c)
            elif _is_text(col):
                conv = pd.to_numeric(col.replace(r"^\s*$", np.nan, regex=True), errors="coerce")
                if conv.notna().sum() >= 0.5 * max(1, col.notna().sum()):
                    df[c] = conv
                    numeric.append(c)

        groups: dict[str, list[str]] = {"state": [], "action": []}
        for c in numeric:
            lc = c.lower()
            if any(lc.startswith(p) for p in self.opt.action_prefixes):
                groups["action"].append(c)
            elif any(lc.startswith(p) for p in self.opt.state_prefixes):
                groups["state"].append(c)
            else:
                groups.setdefault(_base(c) or c, []).append(c)

        out = {}
        for g, cols in groups.items():
            if cols:
                out[g] = Group(df[cols].to_numpy(np.float64), cols)

        return Episode(
            episode_id=eid,
            fps=fps,
            n=n,
            t_nominal=np.arange(n) / fps,
            t_true=t_true,
            time_source=tcol,
            groups=out,
            streams=streams,
        )
