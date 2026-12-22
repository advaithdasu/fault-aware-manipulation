"""Build examples/tiny_dataset: 16 synthetic episodes in LeRobot v3 format, some with known defects.

Needs the study extra (lerobot). The output is committed so `epcheck scan` can be tried without it.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from epcheck.synthetic import clean_episode
from study import inject
from study.lerobot_io import write_dataset

PLAN = {
    3: ("D2", 0.05),
    5: ("D3", 0.10),
    7: ("D6", 0.15),
    9: ("D5", 4),
    11: ("D1", 3),
    13: ("D7", 6),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/tiny_dataset")
    ap.add_argument("--episodes", type=int, default=16)
    a = ap.parse_args()

    episodes, truth = [], {}
    for i in range(a.episodes):
        idle = 1.5 if i == 14 else 0.0
        ep = clean_episode(500 + i, image_size=64, idle_lead_s=idle)
        ep["episode_index"] = i
        ep["capture_time"] = {"state": ep["sim_time"].copy(), **ep["capture_time"]}
        if i in PLAN:
            code, level = PLAN[i]
            _, fn, _ = inject.DEFECTS[code]
            ep, events = fn(ep, level, np.random.default_rng(i))
            truth[str(i)] = {"defect": code, "name": inject.DEFECTS[code][0], "level": level, "events": events}
        elif idle:
            truth[str(i)] = {"defect": None, "name": "idle_lead", "level": idle, "events": []}
        episodes.append(ep)

    n = write_dataset(a.out, episodes, fps=30, repo_id="local/epcheck-tiny")
    Path(a.out, "ground_truth_defects.json").write_text(json.dumps(truth, indent=1))
    print(f"wrote {n} episodes to {a.out}")


if __name__ == "__main__":
    main()
