"""Build a small mixed dataset for the sample report: clean val episodes plus a few injected ones."""

import argparse
import json
from pathlib import Path

from study.lerobot_io import read_dataset, write_dataset

PICKS = [  # (injected dataset, how many affected episodes to take)
    ("data/injected/cam/D5_4_f1", 2),
    ("data/injected/cam/D6_0.1_f1", 2),
    ("data/injected/cam/D7_8_f1", 1),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="data/clean_vision")
    ap.add_argument("--n-clean", type=int, default=12)
    ap.add_argument("--out", default="data/sample_mix")
    a = ap.parse_args()

    split = json.loads(Path(a.clean, "split.json").read_text())
    eps, truth = [], {}
    for ep in read_dataset(a.clean, frames=True, episodes=split["val"][: a.n_clean]):
        truth[str(len(eps))] = {"source": a.clean, "defect": None}
        ep.pop("env_state", None)  # the injected camera sets drop cube poses
        ep.pop("env_state_names", None)
        eps.append(ep)
    for root, k in PICKS:
        if k == 0 or not Path(root).exists():
            continue
        man = json.loads(Path(root, "ground_truth_defects.json").read_text())
        hit = [int(i) for i, m in man["episodes"].items() if m["affected"]][:k]
        for ep in read_dataset(root, frames=True, episodes=hit):
            truth[str(len(eps))] = {"source": root, "defect": man["defect"], "level": man["level"]}
            eps.append(ep)
    write_dataset(a.out, eps, fps=eps[0]["fps"], repo_id="local/sample_mix")
    Path(a.out, "ground_truth_defects.json").write_text(json.dumps(truth, indent=1))
    print(f"{len(eps)} episodes -> {a.out}")


if __name__ == "__main__":
    main()
