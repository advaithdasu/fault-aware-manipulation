from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS = Path(__file__).with_name("defaults.yaml")


def merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_thresholds(path: str | Path | None = None) -> dict:
    cfg = yaml.safe_load(DEFAULTS.read_text())
    if path:
        cfg = merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    return cfg
