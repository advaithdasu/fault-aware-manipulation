from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from epcheck.io import ReadOptions, TableOptions


def _write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False))


def cmd_scan(a):
    from epcheck.scan import scan

    episodes = None
    if a.episodes:
        episodes = [int(x) for x in a.episodes.split(",")]
    read = ReadOptions()
    if a.time_column:
        read.time_columns = (a.time_column,)
    table = TableOptions(time_column=a.time_column, time_unit=a.time_unit, fps=a.fps)
    if a.ignore_sample_times:
        read.time_columns, read.capture_prefixes, table.capture_prefixes = (), (), ()
    res = scan(
        a.path,
        thresholds_path=a.thresholds,
        jobs=a.jobs,
        decode_video=not a.no_video,
        episodes=episodes,
        read=read,
        table=table,
        progress=not a.quiet,
    )
    _write_json(res, a.out)
    s = res["summary"]
    v = s["verdicts"]
    print(
        f"{res['dataset']['episodes_scanned']} episodes in {res['elapsed_s']} s  "
        f"clean {v['clean']}  trim {v['trim']}  check {v['check']}  problem {v['problem']}  "
        f"(timestamps: {', '.join(f'{k} {n}' for k, n in s['time_modes'].items())})"
    )
    for t in s["top_findings"][:5]:
        print(f"  {t['check']}/{t['kind']}: {t['episodes']} episodes")
    print(f"wrote {a.out}")


def cmd_report(a):
    from epcheck.report.html import render

    res = json.loads(Path(a.scan).read_text())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(render(res, title=a.title))
    print(f"wrote {a.out}")


def cmd_rescore(a):
    import yaml

    from epcheck.scan import rescore

    res = rescore(json.loads(Path(a.scan).read_text()), a.thresholds)
    over = yaml.safe_load(Path(a.thresholds).read_text()) or {}
    rescan = [f"{c}.{k}" for c, v in over.items() if isinstance(v, dict) for k in v if k != "severity"]
    if rescan:
        print(f"note: rescore only re-applies severity rules; {', '.join(rescan)} take effect on a new scan")
    _write_json(res, a.out or a.scan)
    print(res["summary"]["verdicts"])


def cmd_calibrate(a):
    from epcheck.calibrate import calibrate, from_clean

    if a.clean:
        out = from_clean(a.clean, a.out, quantile=1 - a.max_fpr)
    elif a.dose and a.detection:
        out = calibrate(a.dose, a.detection, a.out, criterion_points=a.min_drop, max_fpr=a.max_fpr)
    else:
        raise SystemExit("calibrate needs --clean SCAN, or --dose and --detection")
    print(f"wrote {a.out}")
    for check, row in out.items():
        print(f"  {check}: {row}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="epcheck", description="Quality checks for robot episode logs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="scan a LeRobot dataset or a CSV/JSON log")
    s.add_argument("path")
    s.add_argument("--out", default="scan.json")
    s.add_argument("--thresholds", help="YAML file merged over the defaults")
    s.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--no-video", action="store_true", help="skip video decoding")
    s.add_argument("--episodes", help="comma-separated episode indices")
    s.add_argument("--time-column", help="column holding true sample times")
    s.add_argument("--time-unit", choices=["s", "ms", "us", "ns"])
    s.add_argument("--fps", type=float, help="nominal rate for CSV/JSON logs")
    s.add_argument("--ignore-sample-times", action="store_true",
                   help="ignore logged sample-time columns (sim_time, capture_time.*), as if the log never had them")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_scan)

    r = sub.add_parser("report", help="render a scan as one self-contained HTML file")
    r.add_argument("scan")
    r.add_argument("--out", default="report.html")
    r.add_argument("--title")
    r.set_defaults(fn=cmd_report)

    rs = sub.add_parser("rescore", help="re-apply thresholds to an existing scan without rescanning")
    rs.add_argument("scan")
    rs.add_argument("--thresholds", required=True)
    rs.add_argument("--out")
    rs.set_defaults(fn=cmd_rescore)

    c = sub.add_parser("calibrate", help="derive thresholds from known-good runs, or from dose-response results")
    c.add_argument("--clean", help="scan.json of known-good runs; raises each warning to fit them")
    c.add_argument("--dose", help="dose_response.json from study/analyze.py")
    c.add_argument("--detection", help="detection.json from study/analyze.py")
    c.add_argument("--out", default="configs/thresholds.sim_derived.yaml")
    c.add_argument("--min-drop", type=float, default=10.0, help="success-rate drop (points) that counts as harmful")
    c.add_argument("--max-fpr", type=float, default=0.01, help="largest share of clean/control episodes a threshold may flag")
    c.set_defaults(fn=cmd_calibrate)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
