from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata

PACKAGES = ["numpy", "pandas", "pyarrow", "torch", "lerobot", "rsl-rl-lib", "isaaclab", "isaacsim", "av"]


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def provenance() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    sha = _run(["git", "rev-parse", "HEAD"])
    dirty = bool(_run(["git", "status", "--porcelain", "--untracked-files=no"]))
    if not sha and os.path.exists(".revision"):
        # copies made with git archive have no .git
        sha, dirty = open(".revision").read().strip(), None
    gpu = _run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"])
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "gpus": gpu.splitlines() if gpu else [],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
