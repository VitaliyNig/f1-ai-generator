"""Paired SI residuals on a common clock axis, independent of any game adapter."""

from __future__ import annotations

import math
from collections import defaultdict
import statistics

import numpy as np


def residuals(delta):
    a = np.asarray(delta, float)
    if a.size == 0:
        return {"count": 0}
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite residual")
    return dict(
        count=a.size,
        bias=float(a.mean()),
        mae=float(np.abs(a).mean()),
        rmse=float(np.sqrt(np.mean(a * a))),
        max_abs=float(np.abs(a).max()),
    )


def errors(observed, generated):
    a, b = (np.asarray(x, float) for x in (observed, generated))
    if a.shape != b.shape:
        raise ValueError("Comparison axes disagree")
    return residuals(b - a)


def clock_error(observed, generated, step_m):
    """Unfiltered interval errors across every row. No clock extrapolation."""
    a, b = (np.asarray(x, float) for x in (observed, generated))
    if (
        a.ndim != 2
        or a.shape != b.shape
        or a.shape[0] < 1
        or a.shape[1] < 2
        or not math.isfinite(step_m)
        or step_m <= 0
    ):
        raise ValueError("Expected paired time tables and a positive spatial step")
    da, db = (np.diff(x, axis=1) for x in (a, b))
    if not (np.isfinite(da).all() and np.isfinite(db).all() and (da > 0).all() and (db > 0).all()):
        raise ValueError("Clocks must be finite and strictly increasing")
    return dict(
        rows=len(a),
        extent_m=(a.shape[1] - 1) * step_m,
        end_s=errors(a[:, -1] - a[:, 0], b[:, -1] - b[:, 0]),
        speed_mps=residuals(step_m / db - step_m / da),
    )


def episodes(mid, accel):
    """Open observation interval. Never bridge the unobserved timing seam."""
    mask = np.asarray(accel) < -1.0
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [(float(mid[start]), float(mid[stop]), float(-np.min(accel[start:stop]))) for start, stop in edges]


def brake_error(native, model):
    pairs = []
    for i, (a, b, _) in enumerate(native):
        for j, (c, d, _) in enumerate(model):
            overlap = min(b, d) - max(a, c)
            if overlap > 0:
                pairs.append((-overlap, i, j))
    used = set()
    taken = set()
    starts, ends, distances, peaks = [], [], [], []
    for _, i, j in sorted(pairs):
        if i in used or j in taken:
            continue
        used.add(i)
        taken.add(j)
        a, b, v = native[i]
        c, d, w = model[j]
        starts.append(c - a)
        ends.append(d - b)
        distances.append((d - c) - (b - a))
        peaks.append(w - v)
    return dict(
        paired=len(used),
        missed=len(native) - len(used),
        extra=len(model) - len(taken),
        start_m=residuals(starts),
        end_m=residuals(ends),
        length_m=residuals(distances),
        peak_deceleration_mps2=residuals(peaks),
    )


def _smooth_speed(stations, clock):
    """Ratio of total distance to total time for three adjacent intervals."""

    def window(x):
        d = np.pad(np.diff(x), 1, mode="edge")
        return d[2:] + d[1:-1] + d[:-2]

    return window(stations) / window(clock)


def speed_traces(stations, observed, models):
    """Mean signed speed residual per ten intervals, keeping the final partial bin."""
    s = np.asarray(stations, float)
    ix = np.arange(0, len(s) - 1, 10)
    if s.ndim != 1 or not ix.size or not np.isfinite(s).all() or np.any(np.diff(s) <= 0):
        raise ValueError("Invalid trace axis")
    lengths = np.diff(np.r_[ix, len(s) - 1])

    def group(x):
        return np.add.reduceat(x, ix) / lengths

    def speeds(clock):
        t = np.asarray(clock, float)
        if t.shape != s.shape or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("Invalid trace clock")
        return _smooth_speed(s, t)

    base = speeds(observed)
    return dict(
        stations_m=group((s[:-1] + s[1:]) * 0.5).tolist(),
        intervals_per_bin=10,
        errors_mps={key: group(speeds(values) - base).tolist() for key, values in models.items()},
    )


def _corners(mid, velocities, windows):
    observed, generated = velocities
    delta = generated - observed
    entries, apices, exits = [], [], []
    missing = 0
    for start, stop in windows:
        if not math.isfinite(start) or not math.isfinite(stop):
            raise ValueError("Nonfinite corner marker")
        if not mid[0] <= start < stop <= mid[-1]:
            missing += 1
            continue
        indices = np.flatnonzero((mid >= start) & (mid <= stop))
        if not indices.size:
            missing += 1
            continue
        apex = indices[np.argmin(observed[indices])]
        entries.append(np.interp(start, mid, delta))
        apices.append(delta[apex])
        exits.append(np.interp(stop, mid, delta))
    return dict(
        outside=missing, entry_mps=residuals(entries), apex_mps=residuals(apices), exit_mps=residuals(exits)
    )


def motion(stations, observed, generated, curvature, *, sectors=(), corners=()):
    """Position-aligned error, including the model at the *observed* apex."""
    s, a, b, k = (np.asarray(x, float) for x in (stations, observed, generated, curvature))
    if (
        s.ndim != 1
        or s.size < 3
        or any(x.shape != s.shape or not np.isfinite(x).all() for x in (s, a, b, k))
        or any(np.any(np.diff(x) <= 0) for x in (s, a, b))
    ):
        raise ValueError("Nonfinite or mismatched clocks, distances or curvature")
    cuts = np.r_[s[0], np.asarray(sectors, float), s[-1]]
    if not np.isfinite(cuts).all() or np.any(np.diff(cuts) <= 0):
        raise ValueError("Invalid sector boundaries")
    mid = (s[1:] + s[:-1]) / 2
    v = tuple(_smooth_speed(s, x) for x in (a, b))
    accel = tuple(np.diff(x * x) / (2 * np.diff(mid)) for x in v)
    lat = tuple(x * x * (k[1:] + k[:-1]) / 2 for x in v)
    delta = (b - b[0]) - (a - a[0])
    return dict(
        speed_mps=errors(*v),
        peak_delta_mps=float(v[1].max() - v[0].max()),
        end_delta_s=float(delta[-1]),
        sector_delta_s=np.diff(np.interp(cuts, s, delta)).tolist() if len(cuts) > 2 else [],
        longitudinal_mps2=errors(*accel),
        lateral_mps2=errors(*lat),
        corners=_corners(mid, v, corners),
        braking=brake_error(*(episodes(mid, x) for x in accel)),
    )


def transfer(cells):
    """Leave a whole circuit family out. Each cell has one team-condition-model."""
    groups = defaultdict(list)
    for row in cells:
        groups[row["condition"], row["model"]].append(row)
    result = []
    for (condition, model), rows in sorted(groups.items()):
        classes = sorted({x["category"] for x in rows})
        families = sorted({x["family"] for x in rows})
        for category in classes:
            for family in families:
                test = [x for x in rows if x["category"] == category and x["family"] == family]
                if not test:
                    continue
                fold = dict(family=family, category=category, condition=condition, model=model, count=len(test))
                second = statistics.mean(r["error"]["rmse"] ** 2 for r in test)
                mean = statistics.mean(r["error"]["bias"] for r in test)
                fold["raw_rmse_mps"] = math.sqrt(second)
                for key, same in (("same_class", True), ("other_classes", False)):
                    train = defaultdict(list)
                    for x in rows:
                        if x["family"] != family and (x["category"] == category) == same:
                            train[x["family"]].append(x["error"]["bias"])
                    if not train:
                        fold[key] = None
                        continue
                    offset = statistics.median(statistics.mean(v) for v in train.values())
                    # E[(delta-offset)^2] = Var(delta) + (E[delta]-offset)^2.
                    corrected = math.sqrt(max(0.0, second - mean * mean) + (mean - offset) ** 2)
                    fold[key] = dict(train_families=len(train), offset_mps=offset, rmse_mps=corrected)
                result.append(fold)
    return result
