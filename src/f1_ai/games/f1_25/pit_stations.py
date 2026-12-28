"""Map AI pit gates to the polyline station domain used by vp_times.

Only an unambiguous, close, ordered match is accepted. MAIN fork/join gates
are endpoint anchors, not extra distances prepended/appended to pit_1.
No native cubic/runtime progress contract is inferred here.
"""

import numpy as np


def _gate_span(gate_el, center):
    """Return `(A, B)` 3D lateral cross-section segment of a gate from its own limits, or `None`."""
    if gate_el is None:
        return None
    n_el = gate_el.find('normal')
    wp_el = gate_el.find('waypoints')
    if n_el is None or wp_el is None:
        return None
    try:
        nrm = np.array([float(n_el.get(ax)) for ax in ('x', 'y', 'z')], dtype=float)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(nrm).all() or float(np.linalg.norm(nrm)) < 1e-9:
        return None
    wps = {}
    for w in wp_el.findall('waypoint'):
        t = w.get('type')
        if t in ('left_track_limit', 'right_track_limit', 'left_white_line', 'right_white_line'):
            try:
                val = float(w.get('length'))
                if np.isfinite(val):
                    wps[t] = val
            except (TypeError, ValueError):
                pass
    if 'left_track_limit' in wps and 'right_track_limit' in wps:
        lo, hi = wps['left_track_limit'], wps['right_track_limit']
    elif 'left_white_line' in wps and 'right_white_line' in wps:
        lo, hi = wps['left_white_line'], wps['right_white_line']
    else:
        return None
    if hi - lo <= 1e-6:
        return None
    return center + lo * nrm, center + hi * nrm


def _segment_to_polyline(start, delta, length_sq, seg_a, seg_b):
    """Exact vectorized 3D closest parameter `t` and distance from polyline segments to `[seg_a, seg_b]`."""
    g = seg_b - seg_a
    c = float(np.dot(g, g))
    w0 = start - seg_a
    a = length_sq
    b = (delta * g).sum(axis=1)
    d = (delta * w0).sum(axis=1)
    e = (w0 * g).sum(axis=1)
    denom = a * c - b * b

    # Candidate 0: interior / clamped closest pair
    safe = np.where(denom > 1e-12, denom, 1.0)
    t0 = np.where(denom > 1e-12, np.clip((b * e - c * d) / safe, 0.0, 1.0), 0.0)
    u0 = np.clip((b * t0 + e) / c, 0.0, 1.0)
    t0 = np.clip((b * u0 - d) / a, 0.0, 1.0)
    # Boundary candidates: u=0, u=1, t=0, t=1
    candidates = [
        (t0, u0),
        (np.clip(-d / a, 0.0, 1.0), np.zeros_like(a)),
        (np.clip((b - d) / a, 0.0, 1.0), np.ones_like(a)),
        (np.zeros_like(a), np.clip(e / c, 0.0, 1.0)),
        (np.ones_like(a), np.clip((b + e) / c, 0.0, 1.0)),
    ]
    best_dist = np.full(len(a), np.inf, dtype=float)
    best_t = np.zeros(len(a), dtype=float)
    for tc, uc in candidates:
        diff = w0 + tc[:, None] * delta - uc[:, None] * g
        dist = np.linalg.norm(diff, axis=1)
        better = dist < best_dist
        best_dist = np.where(better, dist, best_dist)
        best_t = np.where(better, tc, best_t)
    return best_t, best_dist


def validate_tolerance(tolerance_m):
    """Reject invalid options before an adapter starts reading its files."""
    try:
        tolerance_m = float(tolerance_m)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('VP mapping tolerance must be finite and nonnegative') from exc
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError('VP mapping tolerance must be finite and nonnegative')
    return tolerance_m


def mapping(root, ts, *, tolerance_m=1.0):
    from .corner_guard import routes

    tolerance_m = validate_tolerance(tolerance_m)
    seqs, positions = routes(root)
    pit_ids = seqs['pit']
    gates = positions(pit_ids)
    gate_els = {int(g.get('id')): g for g in root.findall('./gates/gate') if g.get('id') is not None}
    spline = ts.find("TrackSpaceSpline[@name='pit_1']")
    if spline is None:
        raise ValueError('No pit_1 spline for VP station mapping')
    points = np.array(
        [[float(v) for v in k.get('position').split(',')] for k in spline.findall('Knot')], dtype=float
    )
    if (
        len(points) < 2
        or points.shape != (len(points), 3)
        or not np.isfinite(points).all()
        or not np.isfinite(gates).all()
        or len(gates) < 3
    ):
        raise ValueError('Invalid pit geometry for VP station mapping')
    delta = np.diff(points, axis=0)
    length = np.linalg.norm(delta, axis=1)
    valid = length > 1e-9
    if not valid.any():
        raise ValueError('Zero-length pit_1 spline')
    start = points[:-1][valid]
    delta = delta[valid]
    cumulative = np.r_[0.0, np.cumsum(length)]
    base = cumulative[:-1][valid]
    length = length[valid]
    length_sq = length**2
    result = [0.0]
    residuals = []
    for gid, point in zip(pit_ids[1:-1], gates[1:-1]):
        span = _gate_span(gate_els.get(int(gid)), point)
        if span is not None:
            t, distance = _segment_to_polyline(start, delta, length_sq, span[0], span[1])
        else:
            t = np.clip(((point - start) * delta).sum(axis=1) / length_sq, 0.0, 1.0)
            distance = np.linalg.norm(start + t[:, None] * delta - point, axis=1)
        best = float(distance.min())
        if best > tolerance_m:
            raise ValueError(f'AI pit gate is {best:.3f} m from pit_1; VP mapping unavailable')
        at = base + t * length
        close = at[distance <= best + 1e-6]
        if float(np.ptp(close)) > 1e-3:
            raise ValueError('Ambiguous pit_1 projection; VP mapping unavailable')
        station = float(at[int(distance.argmin())])
        if station < result[-1] - 1e-6:
            raise ValueError('AI pit gates reverse along pit_1; VP mapping unavailable')
        result.append(max(result[-1], station))
        residuals.append(best)
    result.append(float(cumulative[-1]))
    return dict(
        coordinate='vp_pit_1_station_m',
        stations_m=result,
        source='AI gate projection onto supplied pit_1 polyline; fork/join anchored to endpoints',
        spline='pit_1',
        max_residual_m=max(residuals, default=0.0),
        tolerance_m=tolerance_m,
        native_runtime_verified=False,
    )
