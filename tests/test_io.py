import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from epcheck.cli import main
from epcheck.io import open_source
from epcheck.io.csv_json import guess_time_unit
from epcheck.scan import rescore, scan
from epcheck.synthetic import clean_episode

EXAMPLE = Path(__file__).parent.parent / "examples" / "tiny_dataset"


@pytest.fixture(scope="module")
def example_scan():
    return scan(EXAMPLE, progress=False)


def test_example_dataset_reads(example_scan):
    src = open_source(EXAMPLE)
    assert src.n_episodes == 16
    assert src.fps == 30
    ep = next(src.load_unit(src.units()[0]))
    assert ep.time_mode == "true"
    assert set(ep.streams) == {"state", "front", "wrist"}
    assert ep.streams["front"].n_frames == ep.n
    assert ep.groups["state"].names[0] == "panda_joint1"


def test_example_verdicts_match_ground_truth(example_scan):
    truth = json.loads((EXAMPLE / "ground_truth_defects.json").read_text())
    for e in example_scan["episodes"]:
        t = truth.get(e["episode"])
        if t is None:
            assert e["verdict"] == "clean", e["episode"]
        elif t["defect"] is None:
            assert e["verdict"] == "trim"
        else:
            assert e["verdict"] in ("check", "problem"), (e["episode"], t["defect"])


def test_capture_times_share_the_control_clock(example_scan):
    # every episode's stream times start where its control clock starts
    for e in example_scan["episodes"]:
        assert not [f for f in e["findings"] if f["kind"] == "future_sample_ms"], e["episode"]


def test_parallel_scan_matches_serial(example_scan):
    par = scan(EXAMPLE, jobs=2, progress=False)
    assert [e["verdict"] for e in par["episodes"]] == [e["verdict"] for e in example_scan["episodes"]]


def test_rescore_with_looser_thresholds(example_scan, tmp_path):
    loose = tmp_path / "loose.yaml"
    big = "{warn: 100000, critical: 100000}"
    loose.write_text(f"stale:\n  severity:\n    stall_ms: {big}\n    stall_pct: {big}\n    video_stall_ms: {big}\n")
    res = rescore(json.loads(json.dumps(example_scan)), loose)
    assert not any(f["check"] == "stale" and f["severity"] != "info" for e in res["episodes"] for f in e["findings"])


def test_cli_scan_and_report(tmp_path):
    out, html = tmp_path / "scan.json", tmp_path / "report.html"
    main(["scan", str(EXAMPLE), "--out", str(out), "--quiet", "--jobs", "1", "--no-video"])
    main(["report", str(out), "--out", str(html)])
    page = html.read_text()
    assert "http://" not in page.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in page
    assert '"episodes_scanned":16' in page


def test_cli_ignore_sample_times(tmp_path):
    out = tmp_path / "scan.json"
    main(["scan", str(EXAMPLE), "--out", str(out), "--quiet", "--jobs", "1", "--no-video", "--ignore-sample-times"])
    res = json.loads(out.read_text())
    assert "true" not in res["summary"]["time_modes"]
    assert not any(e["streams"] for e in res["episodes"])


@pytest.mark.parametrize("step,unit", [(0.02, "s"), (20.0, "ms"), (20_000.0, "us"), (2e7, "ns")])
def test_time_unit_guess(step, unit):
    assert guess_time_unit(np.arange(50) * step + 1e3 * step) == unit


def _log_frame(seed=0, drop=()):
    raw = clean_episode(seed, with_frames=False)
    keep = np.setdiff1d(np.arange(len(raw["state"])), drop)
    df = pd.DataFrame({"t_ms": raw["sim_time"][keep] * 1e3 + 1.7e12})
    df["joint_pos"] = [json.dumps(np.round(r[:7], 6).tolist()) for r in raw["state"][keep]]
    df["action"] = [json.dumps(np.round(r, 6).tolist()) for r in raw["action"][keep]]
    return df


def test_csv_log_with_list_cells(tmp_path):
    df = _log_frame(drop=[40, 41, 42])
    path = tmp_path / "run1.csv"
    df.rename(columns={"t_ms": "timestamp"}).to_csv(path, sep=";", index=False)
    src = open_source(path)
    ep = next(src.load_unit(src.units()[0]))
    assert ep.time_mode == "true"
    assert ep.fps == pytest.approx(30, rel=1e-3)
    assert ep.groups["state"].dim == 7
    assert ep.groups["action"].dim == 7
    res = scan(path, progress=False)
    gaps = [f for f in res["episodes"][0]["findings"] if f["kind"] == "dropped_ticks"]
    assert [g["value"] for g in gaps] == [3]


def test_jsonl_log_with_nested_records(tmp_path):
    raw = clean_episode(2, with_frames=False)
    path = tmp_path / "log.jsonl"
    with path.open("w") as f:
        for ep in (0, 1):
            for t in range(len(raw["state"])):
                rec = {"episode": ep, "time": raw["sim_time"][t], "obs": {"joint": raw["state"][t, :7].tolist()}, "action": raw["action"][t].tolist()}
                f.write(json.dumps(rec) + "\n")
    src = open_source(path)
    eps = list(src.load_unit(src.units()[0]))
    assert len(eps) == 2
    assert eps[0].groups["state"].dim == 7
    assert eps[0].t_true is not None
