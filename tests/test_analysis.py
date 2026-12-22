"""Analysis and calibration on made-up result files (written to a temp dir, never to results/)."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from epcheck.calibrate import calibrate, pick_threshold
from study import analyze

ENVS = 100


def write_eval(name, seed, rate, rng):
    p = Path(f"results/eval/t1/{name}_s{seed}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    succ = (rng.random(ENVS) < rate).astype(int).tolist()
    p.write_text(json.dumps({"success": succ, "init_hash": [f"h{i}" for i in range(ENVS)], "rates": {"fps": 20.0}}))


def write_scan(name, scores, affected):
    eps = []
    for i, s in enumerate(scores):
        findings = [{"check": "timing", "kind": "dropped_pct", "stream": None, "value": s, "severity": "warn" if s >= 1 else "info"}] if s > 0 else []
        eps.append({"episode": str(i), "verdict": "check" if s >= 1 else "clean", "findings": findings, "measurements": {}})
    p = Path(f"results/scan/t1/{name}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"episodes": eps, "summary": {"time_modes": {"true": len(eps)}}}))
    m = Path(f"data/injected/t1/{name}/ground_truth_defects.json")
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps({"episodes": {str(i): {"affected": a} for i, a in enumerate(affected)}}))


@pytest.fixture
def fake_grid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    rates = {"control": 0.8, "D2_0.01_f1": 0.79, "D2_0.05_f1": 0.6, "D2_0.2_f1": 0.2}
    for name, r in rates.items():
        for s in range(3):
            write_eval(name, s, r, rng)
    write_scan("control", [0.0] * 50, [False] * 50)
    write_scan("D2_0.01_f1", list(rng.uniform(0.3, 1.5, 50)), [True] * 50)
    write_scan("D2_0.05_f1", list(rng.uniform(3, 7, 50)), [True] * 50)
    write_scan("D2_0.2_f1", list(rng.uniform(15, 25, 50)), [True] * 50)
    return {"harm_min_drop": 10}


def test_wilson_bounds():
    lo, hi = analyze.wilson(80, 100)
    assert lo == pytest.approx(0.711, abs=0.002) and hi == pytest.approx(0.867, abs=0.002)


def test_bootstrap_brackets_true_difference():
    rng = np.random.default_rng(1)
    ctrl = (rng.random((3, 100)) < 0.8).astype(float)
    cell = (rng.random((3, 100)) < 0.5).astype(float)
    lo, hi = analyze.paired_bootstrap(cell, ctrl, reps=1000)
    assert lo < -20 < hi < 0


def test_dose_response_marks_harm(fake_grid):
    dr = analyze.dose_response(1, fake_grid)
    harm = {r["name"]: r["harmful"] for r in dr["rows"] if r["defect"] != "control"}
    assert harm == {"D2_0.01_f1": False, "D2_0.05_f1": True, "D2_0.2_f1": True}
    assert not dr["warnings"]


def test_broken_pairing_is_reported(fake_grid):
    p = Path("results/eval/t1/D2_0.2_f1_s0.json")
    r = json.loads(p.read_text())
    r["init_hash"][3] = "different"
    p.write_text(json.dumps(r))
    assert analyze.dose_response(1, fake_grid)["warnings"]


def test_detection_and_calibration(fake_grid):
    dr = analyze.dose_response(1, fake_grid)
    det = analyze.detection(1)
    Path("results/dose.json").write_text(json.dumps(dr))
    Path("results/det.json").write_text(json.dumps(det))
    assert det["false_positive_rate"] == 0.0
    cell = next(c for c in det["cells"] if c["name"] == "D2_0.2_f1")
    assert cell["recall"] == 1.0

    out = calibrate("results/dose.json", "results/det.json", "configs/thr.yaml")
    text = Path("configs/thr.yaml").read_text()
    assert text.startswith("# Sim-derived")
    sev = yaml.safe_load(text)["timing"]["severity"]
    T = sev["dropped_pct"]["warn"]
    assert sev["dropped_ticks"] is None
    assert 1.5 < T <= min(next(c for c in det["cells"] if c["name"] == "D2_0.05_f1")["scores_affected"])
    assert "D2" in out


def test_pick_threshold_respects_fpr_cap():
    r = pick_threshold(pos=[5, 6, 7], neg_sub=[1, 2], ctrl=[0, 0, 0, 4], max_fpr=0.0)
    assert r["threshold"] > 4 and r["control_fpr"] == 0.0


def test_rl_names():
    assert analyze.parse_rl_name("D2_0.01_f1_s0_r1_u100") == ("D2_0.01_f1_s0", 1, 100)
    assert analyze.parse_rl_name("control_s0_r0_u25") == ("control_s0", 0, 25)


def test_recovery(fake_grid):
    # fake_grid's Tier 1 control is about 80%; a base at 20% climbs to it with RL
    rng = np.random.default_rng(1)
    for u, rate in ((25, 0.4), (50, 0.85)):
        for seed in (0, 1):
            p = Path(f"results/eval/rl/D2_0.2_f1_s0_r{seed}_u{u}.json")
            p.parent.mkdir(parents=True, exist_ok=True)
            succ = (rng.random(ENVS) < rate).astype(int).tolist()
            p.write_text(json.dumps({"success": succ, "init_hash": [f"h{i}" for i in range(ENVS)], "env_steps": u * 1000}))
    rec = analyze.recovery()
    (row,) = rec["rows"]
    assert row["defect"] == "D2" and row["level"] == 0.2
    assert [c["updates"] for c in row["curve"]] == [25, 50]
    assert row["curve"][-1]["gain_lo"] > 0
    assert row["steps_to_clean_bc"] == 50_000
    assert not rec["warnings"]
    assert "not reached" not in analyze.recovery_md(rec)
