from __future__ import annotations

import numpy as np

from epcheck.checks.base import CheckResult, Finding


def max_lag(ep, cfg, n=None) -> int:
    n = ep.n if n is None else n
    return int(max(1, min(cfg["max_lag_ticks"], round(cfg["max_lag_s"] * ep.fps), n // 3)))


def usable(values: np.ndarray, min_distinct: int) -> np.ndarray:
    keep = np.zeros(values.shape[1], bool)
    for j in range(values.shape[1]):
        col = values[:, j]
        col = col[np.isfinite(col)]
        keep[j] = len(col) > 0 and len(np.unique(col)) >= min_distinct and np.std(col) > 0
    return keep


def signals(ep, mode: str):
    a = ep.groups["action"].values
    s = ep.groups["state"].values
    y = np.full_like(s, np.nan)
    y[1:] = np.diff(s, axis=0)
    if mode == "delta":
        x = a.copy()
    else:
        x = np.full_like(a, np.nan)
        x[1:] = np.diff(a, axis=0)
    return x, y


def xcorr(x: np.ndarray, y: np.ndarray, L: int, parts: bool = False):
    """Pearson correlation of x[t] with y[t + lag] for lag in -L..L.

    x is (T, P) and y is (T, Q); returns (P, Q, 2L+1). parts=True returns numerator and denominator.
    """
    T = len(x)
    num_all = np.full((x.shape[1], y.shape[1], 2 * L + 1), np.nan)
    den_all = np.full_like(num_all, np.nan)
    for k, lag in enumerate(range(-L, L + 1)):
        if lag >= 0:
            xs, ys = x[: T - lag], y[lag:]
        else:
            xs, ys = x[-lag:], y[: T + lag]
        ok = np.isfinite(xs).all(axis=1) & np.isfinite(ys).all(axis=1)
        if ok.sum() < 8:
            continue
        xs, ys = xs[ok], ys[ok]
        xs = xs - xs.mean(axis=0)
        ys = ys - ys.mean(axis=0)
        with np.errstate(all="ignore"):
            num_all[:, :, k] = xs.T @ ys
            den_all[:, :, k] = np.sqrt((xs**2).sum(axis=0))[:, None] * np.sqrt((ys**2).sum(axis=0))[None, :]
    if parts:
        return num_all, den_all
    with np.errstate(all="ignore"):
        return np.where(den_all > 0, num_all / den_all, np.nan)


def pooled_curve(x, y, pairs, L):
    """Correlation pooled over channel pairs, weighted by how much each moves."""
    if not pairs:
        return None
    ai = sorted({p[0] for p in pairs})
    si = sorted({p[1] for p in pairs})
    num, den = xcorr(x[:, ai], y[:, si], L, parts=True)
    nums = np.stack([sign * num[ai.index(i), si.index(j)] for i, j, sign in pairs])
    dens = np.stack([den[ai.index(i), si.index(j)] for i, j, sign in pairs])
    with np.errstate(all="ignore"):
        curve = np.nansum(nums, axis=0) / np.nansum(dens, axis=0)
    curve[~np.isfinite(curve)] = np.nan
    if not np.isfinite(curve).any():
        return None
    return curve


def peak(curve: np.ndarray, L: int):
    if curve is None or not np.isfinite(curve).any():
        return None, 0.0
    k = int(np.nanargmax(curve))
    value = float(curve[k])
    shift = 0.0
    if 0 < k < len(curve) - 1 and np.isfinite(curve[k - 1]) and np.isfinite(curve[k + 1]):
        a, b, c = curve[k - 1], curve[k], curve[k + 1]
        den = a - 2 * b + c
        if den < 0:
            shift = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return k - L + shift, value


def run(ep, cfg, profile=None) -> CheckResult:
    res = CheckResult()
    if "action" not in ep.groups or "state" not in ep.groups:
        res.skipped = "needs both state and action channels"
        return res
    lp = profile.lag if profile is not None else None
    if not lp or not lp.get("pairs"):
        res.skipped = "no action/state channel pair with enough correlation in this dataset"
        return res

    mode, pairs = lp["mode"], [tuple(p) for p in lp["pairs"]]
    x, y = signals(ep, mode)
    # scale each channel, so pairs count equally over the episode and by motion inside a window
    with np.errstate(all="ignore"):
        x = x / np.nanstd(x, axis=0)
        y = y / np.nanstd(y, axis=0)
    L = max_lag(ep, cfg)
    t = ep.clock
    lag, corr = peak(pooled_curve(x, y, pairs, L), L)
    if lag is None or corr < cfg["min_corr"]:
        res.findings.append(Finding(
            "lag", "lag_no_signal", None, t[0], t[-1], corr, "corr",
            f"not enough signal to estimate lag (peak correlation {corr:.2f})",
        ))
        res.measurements = {"mode": mode, "peak_corr": corr}
        return res

    # short episodes get shorter windows so there are still a few to compare
    win = min(int(round(cfg["window_s"] * ep.fps)), max(cfg["min_window_ticks"], ep.n // 3))
    step = max(1, int(round(win * cfg["step_s"] / cfg["window_s"])))
    centers, lags = [], []
    if ep.n >= 1.5 * win:
        for a in range(0, ep.n - win + 1, step):
            Lw = max_lag(ep, cfg, win)
            lw, cw = peak(pooled_curve(x[a:a + win], y[a:a + win], pairs, Lw), Lw)
            if lw is not None and cw >= cfg.get("window_min_corr", cfg["min_corr"]):
                centers.append(float(t[min(a + win // 2, ep.n - 1)]))
                lags.append(lw)
    spread = float(max(lags) - min(lags)) if len(lags) >= 2 else 0.0

    ms = lag * ep.dt * 1e3
    res.findings.append(Finding("lag", "lag_ms", None, t[0], t[-1], ms, "ms", f"action-to-state lag {lag:.2f} ticks ({ms:.0f} ms)"))
    if lag < cfg["min_ticks"]:
        res.findings.append(Finding(
            "lag", "lag_below_min_ticks", None, t[0], t[-1], cfg["min_ticks"] - lag, "ticks",
            f"state responds {abs(lag):.2f} ticks {'before' if lag < 0 else 'after'} the logged action",
        ))
    if len(lags) >= 2:
        i, j = int(np.argmin(lags)), int(np.argmax(lags))
        res.findings.append(Finding(
            "lag", "lag_range_ticks", None, min(centers[i], centers[j]), max(centers[i], centers[j]), spread, "ticks",
            f"lag varies by {spread:.1f} ticks within the episode",
        ))
    res.measurements = {"mode": mode, "lag_ticks": lag, "lag_ms": ms, "peak_corr": corr, "lag_range_ticks": spread,
                        "at_bound": bool(abs(lag) >= L - 0.5)}
    if lags:
        res.series["lag_ticks"] = {"x": np.round(centers, 4).tolist(), "y": np.round(lags, 3).tolist()}
    return res


def build_profile(episodes, cfg) -> dict:
    """Choose the signal mode and the action/state channel pairs from a sample of episodes."""
    eps = [e for e in episodes if "action" in e.groups and "state" in e.groups and e.n >= 24]
    if not eps:
        return {}
    a_keep = np.all([usable(e.groups["action"].values, cfg["min_distinct"]) for e in eps], axis=0)
    s_keep = np.all([usable(e.groups["state"].values, cfg["min_distinct"]) for e in eps], axis=0)
    ai, si = np.flatnonzero(a_keep), np.flatnonzero(s_keep)
    if len(ai) == 0 or len(si) == 0:
        return {}

    best = {}
    for mode in ("delta", "absolute"):
        peaks, signs = [], []
        for e in eps:
            x, y = signals(e, mode)
            c = xcorr(x[:, ai], y[:, si], max_lag(e, cfg))
            k = np.nanargmax(np.abs(np.nan_to_num(c)), axis=2)
            pk = np.take_along_axis(c, k[..., None], axis=2)[..., 0]
            peaks.append(np.abs(np.nan_to_num(pk)))
            signs.append(np.sign(np.nan_to_num(pk)))
        P = np.mean(peaks, axis=0)
        S = np.sign(np.sum(signs, axis=0))
        pairs = []
        for r, i in enumerate(ai):
            q = int(np.argmax(P[r]))
            if P[r, q] >= cfg.get("pair_min_corr", cfg["min_corr"]) and S[r, q] != 0:
                pairs.append((int(i), int(si[q]), int(S[r, q]), float(P[r, q])))
        score = float(np.mean([p[3] for p in pairs])) if pairs else 0.0
        best[mode] = (score, pairs)

    mode = max(best, key=lambda m: best[m][0])
    score, pairs = best[mode]
    if not pairs:
        return {"mode": mode, "pairs": [], "score": 0.0}
    a_names = eps[0].groups["action"].names
    s_names = eps[0].groups["state"].names
    return {
        "mode": mode,
        "score": score,
        "pairs": [[i, j, sgn] for i, j, sgn, _ in pairs],
        "pair_names": [[a_names[i], s_names[j], sgn, round(p, 3)] for i, j, sgn, p in pairs],
    }
