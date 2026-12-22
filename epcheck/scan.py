from __future__ import annotations

import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from epcheck import __version__
from epcheck.checks import CHECKS
from epcheck.checks.base import Finding
from epcheck.config import load_thresholds
from epcheck.io import ReadOptions, TableOptions, open_source
from epcheck.profile import Profile, build
from epcheck.verdict import ORDER, assign, verdict

PROFILE_SAMPLE = 32


def check_episode(ep, thresholds: dict, profile: Profile | None) -> dict:
    findings, measurements, series, skipped = [], {}, {}, {}
    for name, fn in CHECKS.items():
        r = fn(ep, thresholds[name], profile)
        findings += [f.to_dict() for f in r.findings]
        if r.measurements:
            measurements[name] = _plain(r.measurements)
        series.update({f"{name}:{k}": v for k, v in r.series.items()})
        if r.skipped:
            skipped[name] = r.skipped
    return {
        "episode": ep.episode_id,
        "rows": ep.n,
        "duration_s": round(float(ep.n / ep.fps), 3),
        "fps": ep.fps,
        "time_mode": ep.time_mode,
        "time_source": ep.time_source,
        "streams": sorted(ep.streams),
        "findings": findings,
        "measurements": measurements,
        "series": series,
        "skipped": skipped,
    }


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def _worker(path, read, table, unit, thresholds, profile):
    src = open_source(path, read, table)
    return [check_episode(ep, thresholds, profile) for ep in src.load_unit(unit)]


def _sample_units(units, k):
    if len(units) <= k:
        return units
    idx = np.linspace(0, len(units) - 1, k).round().astype(int)
    return [units[i] for i in sorted(set(idx))]


def build_profile(src, units, thresholds) -> Profile:
    episodes = []
    for u in _sample_units(units, PROFILE_SAMPLE):
        for ep in src.load_unit(u):
            episodes.append(ep)
            if len(episodes) >= PROFILE_SAMPLE:
                break
        if len(episodes) >= PROFILE_SAMPLE:
            break
    return build(episodes, thresholds)


def dataset_pass(episodes: list[dict], thresholds: dict) -> dict:
    lags = [e["measurements"].get("lag", {}).get("lag_ticks") for e in episodes]
    lags = [x for x in lags if x is not None]
    ref = float(np.median(lags)) if len(lags) >= 5 else None
    if ref is not None:
        for e in episodes:
            lt = e["measurements"].get("lag", {}).get("lag_ticks")
            if lt is None:
                continue
            dev = abs(lt - ref)
            e["findings"].append(Finding(
                "lag", "lag_vs_dataset_ticks", None, 0.0, e["duration_s"], dev, "ticks",
                f"lag {lt:.2f} ticks vs dataset median {ref:.2f}",
            ).to_dict())
    return {"lag_median_ticks": ref}


def baseline_pass(episodes: list[dict], thresholds: dict) -> dict | None:
    from epcheck import baseline

    cfg = thresholds.get("baseline") or {}
    if not cfg.get("reference"):
        return None
    st = baseline.stats(episodes, cfg.get("min_episodes", 10))
    return {"stats": st, "findings": baseline.compare(st, cfg, thresholds)}


def finalize(episodes: list[dict], thresholds: dict) -> None:
    for e in episodes:
        assign(e["findings"], thresholds)
        e["verdict"] = verdict(e["findings"])
        e["worst"] = max((ORDER[f["severity"]] for f in e["findings"]), default=0)


def summarize(episodes: list[dict]) -> dict:
    verdicts = Counter(e["verdict"] for e in episodes)
    kinds = Counter()
    for e in episodes:
        for k in {(f["check"], f["kind"]) for f in e["findings"] if f["severity"] != "info"}:
            kinds[k] += 1
    return {
        "verdicts": {v: verdicts.get(v, 0) for v in ("clean", "trim", "check", "problem")},
        "time_modes": dict(Counter(e["time_mode"] for e in episodes)),
        "top_findings": [{"check": c, "kind": k, "episodes": n} for (c, k), n in kinds.most_common(10)],
    }


def scan(
    path: str | Path,
    thresholds_path: str | Path | None = None,
    jobs: int = 1,
    decode_video: bool = True,
    episodes: list[int] | None = None,
    read: ReadOptions | None = None,
    table: TableOptions | None = None,
    progress: bool = True,
) -> dict:
    t_start = time.perf_counter()
    thresholds = load_thresholds(thresholds_path)
    read = read or ReadOptions()
    read.decode_video = decode_video
    src = open_source(path, read, table)
    units = src.units(episodes)

    quick = ReadOptions(**{**asdict(read), "decode_video": False})
    profile = build_profile(open_source(path, quick, table), units, thresholds)

    results = []
    bar = _bar(progress, getattr(src, "n_episodes", None) if episodes is None else len(episodes))
    if jobs <= 1 or len(units) <= 1:
        for u in units:
            for ep in src.load_unit(u):
                results.append(check_episode(ep, thresholds, profile))
                bar.update(1)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futs = [pool.submit(_worker, str(path), read, table, u, thresholds, profile) for u in units]
            for f in as_completed(futs):
                out = f.result()
                results += out
                bar.update(len(out))
    bar.close()

    results.sort(key=lambda e: _sort_key(e["episode"]))
    ds = dataset_pass(results, thresholds)
    finalize(results, thresholds)
    base = baseline_pass(results, thresholds)
    if base is not None:
        ds["baseline"] = base

    return {
        "epcheck_version": __version__,
        "dataset": {
            "path": str(path),
            "name": src.name,
            "format": src.format,
            "fps": src.fps,
            "episodes_scanned": len(results),
            "video_decoded": decode_video,
            **ds,
        },
        "profile": profile.summary(),
        "thresholds": thresholds,
        "summary": summarize(results),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "episodes": results,
    }


def rescore(scan_result: dict, thresholds_path: str | Path | None) -> dict:
    thresholds = load_thresholds(thresholds_path)
    finalize(scan_result["episodes"], thresholds)
    base = baseline_pass(scan_result["episodes"], thresholds)
    scan_result["dataset"].pop("baseline", None)
    if base is not None:
        scan_result["dataset"]["baseline"] = base
    scan_result["thresholds"] = thresholds
    scan_result["summary"] = summarize(scan_result["episodes"])
    return scan_result


def _sort_key(eid: str):
    return (0, int(eid), "") if eid.isdigit() else (1, 0, eid)


class _NoBar:
    def update(self, n):
        pass

    def close(self):
        pass


def _bar(enabled, total):
    if not enabled or os.environ.get("EPCHECK_NO_PROGRESS"):
        return _NoBar()
    from tqdm import tqdm

    return tqdm(total=total, unit="ep", desc="scan")
