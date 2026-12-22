"""Boil epcheck scans down to the numbers the docs quote (full scans are too big to commit).

    python scripts/scan_summary.py results/scan/clean_state.json results/scan/clean_vision.json --out results/clean_scans.json
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np


def summarize(path):
    s = json.loads(Path(path).read_text())
    eps = s["episodes"]
    found = collections.Counter(
        f"{f['check']}/{f['kind']}/{f['severity']}"
        for e in eps for f in e["findings"] if f.get("severity") in ("warn", "critical")
    )
    lag = [e["measurements"]["lag"]["lag_ticks"] for e in eps if "lag_ticks" in e["measurements"].get("lag", {})]
    out = {
        "scan": str(path),
        "episodes": len(eps),
        "verdicts": s["summary"]["verdicts"],
        "flagged_findings": dict(found.most_common()),
        "epcheck_version": s.get("epcheck_version"),
    }
    if lag:
        out["lag_ticks_percentiles"] = dict(zip(["p1", "p5", "p50", "p95", "p99"], np.round(np.percentile(lag, [1, 5, 50, 95, 99]), 3).tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scans", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {Path(p).stem: summarize(p) for p in a.scans if Path(p).exists()}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
