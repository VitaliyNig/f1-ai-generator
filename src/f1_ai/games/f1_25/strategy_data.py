"""Native fuel, ERS and tyre shape contracts and interpolation helpers."""

import copy
from decimal import Decimal, InvalidOperation, ROUND_FLOOR

import numpy as np

GRID = np.linspace(0, 1, 500)


def strict_laps(length_metres, threshold_metres):
    if isinstance(length_metres, bool) or isinstance(threshold_metres, bool):
        raise ValueError("Invalid distance")
    try:
        length = Decimal(str(length_metres))
        threshold = Decimal(str(threshold_metres))
    except InvalidOperation as e:
        raise ValueError("Invalid distance") from e
    if not length.is_finite() or not threshold.is_finite() or min(length, threshold) <= 0:
        raise ValueError("Invalid distance")
    return int((threshold / length).to_integral_value(rounding=ROUND_FLOOR)) + 1


def curvature(P):
    a = P[:, [0, 2]] - np.roll(P[:, [0, 2]], 1, 0)
    b = np.roll(P[:, [0, 2]], -1, 0) - P[:, [0, 2]]
    turn = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
    return turn / ((np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1)) / 2)


def kappa(P, closed):
    k = np.abs(curvature(P))
    if not closed:
        k[0], k[-1] = k[1], k[-2]
        return np.convolve(np.r_[[k[0]] * 3, k, [k[-1]] * 3], np.ones(7) / 7, "valid")
    return np.convolve(np.r_[k[-3:], k, k[:3]], np.ones(7) / 7, "valid")


def number(value):
    return float(value.split()[1])


def select_times(entries, mass):
    """Fixed-category fresh/full-performance proxy trace for each mass.

    VP header[4] is NOT a proven tyre identifier (2025 has two categories while
    fuel has three compounds). Use category 0 consistently for every fuel row;
    fit each fuel compound/mix separately against this common kinematic proxy.
    Thus this is an empirical mapping, not a claim to reconstruct wet-tyre pace.
    Fix all other header fields before interpolating mass.
    """
    selected = [
        (h, t)
        for h, t in entries
        if h[4] == 0 and h[0] == 0 and h[3] == 0 and abs(h[2] - 1) < 1e-6 and abs(h[6] - 1) < 1e-6
    ]
    if not selected:
        raise ValueError("No supported fresh/full-performance VP category")
    category = max(h[1] for h, t in selected)
    anchors = {h[5]: (h, t) for h, t in selected if h[1] == category}
    if not anchors:
        raise ValueError("No supported VP mass anchors")
    masses = np.array(sorted(anchors))
    clamped = float(np.clip(mass, masses[0], masses[-1]))
    lo = masses[masses <= clamped][-1]
    hi = masses[masses >= clamped][0]
    h0, t0 = anchors[lo]
    h1, t1 = anchors[hi]
    weight = 0 if hi == lo else (clamped - lo) / (hi - lo)
    t = t0 * (1 - weight) + t1 * weight
    return t, dict(requested_mass=mass, used_mass=clamped, headers=[h0, h1], weight=float(weight))


def values(a):
    return np.array([number(v) for v in a], float)


def numeric(value):
    if isinstance(value, dict):
        return {k: numeric(v) for k, v in value.items()}
    if isinstance(value, list):
        return [numeric(v) for v in value]
    if isinstance(value, str) and value.startswith("fp32 "):
        return float(np.float32(number(value)))
    return value


def samples(increment, start):
    """Sparse equal-wear sampling like the official tables, with explicit endpoints."""
    e = np.asarray(increment, float)
    if (
        len(e) != 500
        or not np.isfinite(e).all()
        or e[0] != 0
        or np.any(np.diff(e) < -1e-12)
        or not 0 <= start <= 1
    ):
        raise ValueError("Invalid wear curve")
    if start == 1:
        return np.array([0.0]), np.array([1.0])
    if e[-1] <= 0:
        raise ValueError("No tyre wear before terminal state")
    # Locate exhaustion on the uncapped curve; inverse interpolation of a
    # capped plateau would otherwise move the first fully worn point to lap end.
    end = min(e[-1], 1 - start)
    levels = np.unique(np.r_[0.0, np.arange(0.001, end, 0.001), end])
    p = np.interp(levels, e, GRID)
    p[0] = 0
    if e[-1] >= 1 - start:
        i = int(np.searchsorted(e, 1 - start, side="left"))
        p[-1] = np.interp(1 - start, e[i - 1 : i + 1], GRID[i - 1 : i + 1])
        if p[-1] < 1:
            p = np.r_[p, 1.0]
            levels = np.r_[levels, end]
    else:
        p[-1] = 1
    y = start + levels
    p = np.array([float(f"{v:.7g}") for v in p])
    y = np.array([float(f"{v:.7g}") for v in y])
    # Two nearby final samples can coincide at the native decimal precision.
    p, y = repair_coordinates(p, y)
    if np.any(np.diff(p) <= 0):
        raise ValueError("Tyre sample coordinates collapsed after serialization")
    return p, y


def repair_coordinates(progress, ending_wear):
    """Retain the last value at a repeated position, including the original lap end."""
    p, e = np.asarray(progress, float), np.asarray(ending_wear, float)
    if (
        len(p) != len(e)
        or not len(p)
        or not np.isfinite(p).all()
        or not np.isfinite(e).all()
        or np.any(np.diff(p) < 0)
        or np.any(np.diff(e) < -1e-7)
    ):
        raise ValueError("Invalid legacy tyre curve")
    keep = np.r_[np.diff(p) > 0, True]
    return p[keep], e[keep]


def starting_progress(wears, increments):
    wears = np.asarray(wears, float)
    inc = np.asarray(increments, float)
    if (
        len(wears) != len(inc)
        or len(wears) < 2
        or not np.isfinite(wears).all()
        or wears[0] != 0
        or wears[-1] != 1
        or np.any(np.diff(wears) <= 0)
        or not np.isfinite(inc).all()
        or np.any(inc[:-1] <= 0)
        or inc[-1] != 0
    ):
        raise ValueError("Invalid tyre life table")
    return np.r_[0.0, np.cumsum(np.diff(wears) / inc[:-1])]


def contract(before, after, kind):
    """Only the payloads owned by this stage may differ; keep opaque metadata."""
    a, b = copy.deepcopy(before), copy.deepcopy(after)
    for j in (a, b):
        if kind in ("fuel", "ers"):
            key, samples = (
                ("fuel_mix_list", "fuel_burn_samples")
                if kind == "fuel"
                else ("ers_mode_list", "ers_use_samples")
            )
            for row in next(iter(j.values()))[key]:
                row.pop(samples)
        else:
            for t in j["TTWD"]["tyre_list"]:
                for m in t["mass_list"]:
                    for d in m["difficulty_list_"]:
                        for w in d["startingWears_list"]:
                            for key in ("samples_progress", "samples_endingWear", "startingProgress"):
                                w.pop(key)
    if numeric(a) != numeric(b):
        raise ValueError("Native metadata changed: " + kind)


def validate(document, kind):
    if kind in ("fuel", "ers"):
        rows = next(iter(document.values()))["fuel_mix_list" if kind == "fuel" else "ers_mode_list"]
        for row in rows:
            curve = values(row["fuel_burn_samples" if kind == "fuel" else "ers_use_samples"])
            if (
                len(curve) != 500
                or not np.isfinite(curve).all()
                or len(curve) != int(number(row["number_of_samples"]))
            ):
                raise ValueError("Invalid native sample count/value")
            if kind == "fuel" and np.any(np.diff(curve) < 0):
                raise ValueError("Negative fuel burn")
    else:
        for t in document["TTWD"]["tyre_list"]:
            for m in t["mass_list"]:
                for d in m["difficulty_list_"]:
                    progress = []
                    for w in d["startingWears_list"]:
                        p, y = values(w["samples_progress"]), values(w["samples_endingWear"])
                        start = number(w["wear"])
                        if (
                            len(p) != len(y)
                            or not len(p)
                            or not np.isfinite(p).all()
                            or not np.isfinite(y).all()
                            or p[0] != 0
                            or np.any(np.diff(p) <= 0)
                            or np.any(np.diff(y) < 0)
                            or y.min() < start - 1e-6
                            or y.max() > 1 + 1e-6
                        ):
                            raise ValueError("Invalid native wear curve")
                        if start < 1 and p[-1] != 1:
                            raise ValueError("Missing tyre lap endpoint")
                        progress.append(number(w["startingProgress"]))
                    if not np.isfinite(progress).all() or np.any(np.diff(progress) < 0):
                        raise ValueError("Invalid tyre life progression")
