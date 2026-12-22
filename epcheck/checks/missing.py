from __future__ import annotations

import numpy as np

from epcheck.checks.base import CheckResult, Finding, runs


def _nonfinite(res, kind, label, bad, t):
    if not bad.any():
        return
    for a, b in runs(bad)[:20]:
        res.findings.append(Finding("missing", kind, label, t[a], t[b - 1], b - a, "rows", f"{b - a} non-finite row(s)"))


def run(ep, cfg, profile=None) -> CheckResult:
    res = CheckResult()
    t = np.where(np.isfinite(ep.clock), ep.clock, ep.t_nominal)

    if ep.t_true is not None:
        _nonfinite(res, "nonfinite_time", ep.time_source, ~np.isfinite(ep.t_true), t)
    for name, g in ep.groups.items():
        bad = ~np.isfinite(g.values).all(axis=1)
        _nonfinite(res, "nonfinite_action" if name == "action" else "nonfinite_state", name, bad, t)
    for name, s in ep.streams.items():
        if s.capture_time is not None:
            _nonfinite(res, "nonfinite_capture", name, ~np.isfinite(s.capture_time), t)
        if s.video_missing:
            res.findings.append(Finding("missing", "video_file_missing", name, t[0], t[-1], 1, "", "video file listed in metadata is not on disk"))
        if s.n_frames is not None and s.n_frames != ep.n:
            diff = ep.n - s.n_frames
            kind = "missing_frames" if diff > 0 else "extra_frames"
            res.findings.append(Finding(
                "missing", kind, name, t[0], t[-1], abs(diff), "frames",
                f"{s.n_frames} video frames for {ep.n} rows",
            ))

    if ep.expected_length is not None and ep.expected_length != ep.n:
        res.findings.append(Finding(
            "missing", "row_count_mismatch", None, t[0] if ep.n else 0, t[-1] if ep.n else 0,
            abs(ep.expected_length - ep.n), "rows", f"metadata says {ep.expected_length} rows, found {ep.n}",
        ))
    res.measurements = {"rows": ep.n, **{f"frames:{k}": s.n_frames for k, s in ep.streams.items() if s.n_frames is not None}}
    return res
