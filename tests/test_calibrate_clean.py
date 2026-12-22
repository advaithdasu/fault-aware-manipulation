import json

import yaml

from epcheck.calibrate import from_clean


def scan(values, kind=("lag", "lag_ms")):
    eps = []
    for v in values:
        f = [] if v is None else [{"check": kind[0], "kind": kind[1], "value": v}]
        eps.append({"findings": f})
    return {"episodes": eps}


def test_raises_warn_to_clean_quantile(tmp_path):
    p = tmp_path / "scan.json"
    p.write_text(json.dumps(scan([100.0] * 90 + [400.0] * 9 + [700.0])))
    report = from_clean(p, tmp_path / "t.yaml", quantile=0.95)
    new = yaml.safe_load((tmp_path / "t.yaml").read_text())["lag"]["severity"]["lag_ms"]
    assert new["warn"] > 400 and new["warn"] < 401
    assert new["critical"] == 600
    assert report["lag/lag_ms"]["clean_q"] == 400


def test_never_lowers_thresholds(tmp_path):
    p = tmp_path / "scan.json"
    p.write_text(json.dumps(scan([10.0] * 100)))
    assert from_clean(p, tmp_path / "t.yaml") == {}
    assert yaml.safe_load((tmp_path / "t.yaml").read_text()) == {}


def test_missing_findings_count_as_clean(tmp_path):
    p = tmp_path / "scan.json"
    p.write_text(json.dumps(scan([None] * 99 + [900.0])))
    assert from_clean(p, tmp_path / "t.yaml", quantile=0.98) == {}
