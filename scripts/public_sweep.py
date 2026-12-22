"""Scan public LeRobot v3 datasets and keep only aggregate patterns.

Raw data goes to data/public/ (gitignored) and is never redistributed. Full scans stay there too;
results/public_sweep.json holds verdict shares and the most common findings per dataset.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from epcheck.scan import scan

DATASETS = [
    # repo id, kind, decode video
    ("lerobot/aloha_sim_insertion_human", "sim", True),
    ("lerobot/xarm_lift_medium", "sim", True),
    ("lerobot/svla_so101_pickplace", "real", True),
    ("lerobot/droid_100", "real", True),
    ("lerobot/koch_pick_place_5_lego", "real", False),
    ("lerobot/aloha_static_coffee", "real", False),
]


def kinds_per_episode(res, top=6):
    c = Counter()
    for e in res["episodes"]:
        for k in {(f["check"], f["kind"]) for f in e["findings"] if f["severity"] != "info"}:
            c[k] += 1
    n = len(res["episodes"])
    return [{"finding": f"{a}/{b}", "share": round(v / n, 3)} for (a, b), v in c.most_common(top)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/public")
    ap.add_argument("--out", default="results/public_sweep.json")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()

    api = HfApi()
    rows = []
    for repo, kind, video in DATASETS:
        local = Path(a.root) / repo.split("/")[1]
        patterns = ["meta/*", "meta/**", "data/**"] + (["videos/**"] if video else [])
        snapshot_download(repo, repo_type="dataset", revision="v3.0", local_dir=local, allow_patterns=patterns)
        info = api.dataset_info(repo, revision="v3.0")
        license_ = (info.card_data or {}).get("license") if info.card_data else None
        res = scan(local, jobs=a.jobs, decode_video=video, progress=False)
        res["dataset"]["path"] = f"data/public/{local.name}"
        (local / "epcheck_scan.json").write_text(json.dumps(res))
        n = res["dataset"]["episodes_scanned"]
        rows.append({
            "dataset": repo,
            "revision": "v3.0",
            "license": license_,
            "kind": kind,
            "fps": res["dataset"]["fps"],
            "episodes": n,
            "video_decoded": video,
            "time_modes": res["summary"]["time_modes"],
            "verdict_share": {k: round(v / n, 3) for k, v in res["summary"]["verdicts"].items()},
            "lag_mode": res["profile"]["lag_mode"],
            "lag_pairs": len(res["profile"]["lag_pairs"]),
            "lag_median_ticks": res["dataset"].get("lag_median_ticks"),
            "top_findings": kinds_per_episode(res),
            "scan_seconds": res["elapsed_s"],
        })
        print(repo, rows[-1]["verdict_share"], rows[-1]["top_findings"][:3])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"datasets": rows}, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
