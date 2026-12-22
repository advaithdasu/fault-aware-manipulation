"""Check a dataset: it loads in LeRobot, row counts match the metadata, and videos decode fully.

    python -m study.check_dataset data/clean_state --out results/g1_clean_state.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def check(root: str | Path, video_episodes: int = 20) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from epcheck.io.lerobot_v3 import LeRobotSource, ReadOptions
    from study.lerobot_io import decode_frames

    root = Path(root)
    src = LeRobotSource(root, ReadOptions(decode_video=False))
    ds = LeRobotDataset(f"local/{root.name}", root=root)
    out = {
        "root": str(root),
        "fps": src.fps,
        "episodes_meta": src.n_episodes,
        "frames_meta": int(src.info["total_frames"]),
        "lerobot_len": len(ds),
        "lerobot_episodes": ds.num_episodes,
    }

    bad_rows = []
    for unit in src.units():
        import pyarrow.parquet as pq

        ep_col = pq.read_table(root / unit.data_file, columns=["episode_index"]).column("episode_index").to_numpy()
        counts = dict(zip(*np.unique(ep_col, return_counts=True)))
        for rec in unit.episodes:
            if counts.get(rec["episode_index"], 0) != rec["length"]:
                bad_rows.append(int(rec["episode_index"]))
    out["row_count_mismatches"] = bad_rows

    # decoding every video is slow, so check a spread of episodes
    bad_video = []
    if src.video_keys:
        recs = [r for u in src.units() for r in u.episodes]
        pick = np.linspace(0, len(recs) - 1, min(video_episodes, len(recs))).round().astype(int)
        for i in sorted(set(pick)):
            rec = recs[i]
            for k in src.video_keys:
                path, t0, t1 = rec[f"video:{k}"]
                n = len(decode_frames(root / path, t0, t1, src.fps))
                if n != rec["length"]:
                    bad_video.append({"episode": int(rec["episode_index"]), "key": k, "decoded": n, "expected": int(rec["length"])})
        out["video_episodes_checked"] = len(set(pick))
    out["video_mismatches"] = bad_video

    sample = ds[0]
    out["sample_keys"] = sorted(sample.keys())
    out["ok"] = (
        out["lerobot_len"] == out["frames_meta"]
        and out["lerobot_episodes"] == out["episodes_meta"]
        and not bad_rows
        and not bad_video
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--video-episodes", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = check(a.root, a.video_episodes)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
