from __future__ import annotations

from pathlib import Path

from epcheck.io.csv_json import SUFFIXES, TableOptions, TableSource
from epcheck.io.lerobot_v3 import LeRobotSource, ReadOptions


def open_source(path: str | Path, read: ReadOptions | None = None, table: TableOptions | None = None):
    p = Path(path)
    if (p / "meta" / "info.json").exists():
        return LeRobotSource(p, read)
    if p.is_file() and p.suffix.lower() in SUFFIXES:
        return TableSource(p, table)
    if p.is_dir() and any(q.suffix.lower() in SUFFIXES for q in p.rglob("*")):
        return TableSource(p, table)
    raise ValueError(f"{path}: not a LeRobot dataset (no meta/info.json) or a CSV/JSON log")


__all__ = ["open_source", "LeRobotSource", "TableSource", "ReadOptions", "TableOptions"]
