"""Time `epcheck scan` on N state-only synthetic episodes (about 285 ticks each at 40 fps), one core, no video."""

import argparse
import json
import platform
import time
from pathlib import Path

from epcheck.scan import scan
from epcheck.synthetic import clean_episode
from study.lerobot_io import write_dataset


def episodes(n):
    for i in range(n):
        ep = clean_episode(i, fps=40.0, with_frames=False)
        ep["capture_time"] = {"state": ep["sim_time"].copy()}
        yield ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--root", default="data/bench_1000")
    ap.add_argument("--out", default="results/bench_scan.json")
    a = ap.parse_args()

    if not Path(a.root, "meta", "info.json").exists():
        write_dataset(a.root, episodes(a.n), fps=40, repo_id="local/bench")
    t = time.perf_counter()
    res = scan(a.root, jobs=1, decode_video=False, progress=False)
    elapsed = time.perf_counter() - t
    rows = sum(e["rows"] for e in res["episodes"])
    out = {
        "episodes": len(res["episodes"]),
        "rows": rows,
        "seconds": round(elapsed, 2),
        "jobs": 1,
        "video": False,
        "machine": platform.platform(),
        "processor": platform.processor(),
        "verdicts": res["summary"]["verdicts"],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
