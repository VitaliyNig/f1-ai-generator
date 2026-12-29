"""Additional PLNK bounds on a continuous floor with local TRN kerb overlays.

Only the nominal wheel rays are considered. For a fixed suspension solution
we vary the height of each support, the plane through the supports and the
floor under the plank. No choice of collision material is inferred.
"""

from dataclasses import dataclass

import numpy as np

from . import plank_surface as P
from . import terrain as trn
from .edge_support import MAX_HEIGHT_M
from .edge_support import DECK_WINDOW_M

# Distance to the underlying sheet, not between two separate overlays.
_LIMIT_M = MAX_HEIGHT_M + P.ZERO_M


def _pairs(left, right, chunk=32768):
    """Stream same-station pairs. Dense tessellation must not explode RAM."""
    order = np.argsort(right, kind="stable")
    keys = right[order]
    start = np.searchsorted(keys, left)
    size = np.searchsorted(keys, left, side="right") - start
    end = np.cumsum(size)
    if not len(end):
        return
    offset = start + size - end
    for pos in range(0, end[-1], chunk):
        pairs = np.arange(pos, min(pos + chunk, end[-1]))
        i = np.searchsorted(end, pairs, side="right")
        yield i, order[pairs + offset[i]]


def _cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _areas(vertices, faces, n):
    prev, _ = P._previous(faces)
    return 0.5 * abs(np.bincount(faces, weights=_cross(vertices[prev], vertices), minlength=n))


def _near_base(tri, ids, kerb, envelope, valid):
    """Check all patches, including changes in slope inside a kerb triangle.

    Height difference is affine on each intersection of a kerb triangle
    and a base triangle. Testing the kerb's original corners alone misses
    extrema where an edge crosses a seam in the underlying floor.
    """
    P._exclude_edge_on(tri, ids, envelope, valid, DECK_WINDOW_M)
    vertices, faces, _ = P._rectangle(tri, ids, envelope, valid)
    if not len(vertices):
        valid[:] = False
        return
    area = _areas(vertices, faces, len(ids))
    lo, hi = np.full(len(ids), np.inf), np.full(len(ids), -np.inf)
    np.minimum.at(lo, faces, vertices[:, 2])
    np.maximum.at(hi, faces, vertices[:, 2])
    active = (area > 5.0e-14) & (lo <= DECK_WINDOW_M) & (hi >= -DECK_WINDOW_M)
    valid[ids[active & ((lo < -DECK_WINDOW_M) | (hi > DECK_WINDOW_M))]] = False
    top = np.flatnonzero(active & kerb & valid[ids])
    base = np.flatnonzero(active & ~kerb & valid[ids])
    valid &= np.bincount(ids[top], minlength=len(valid)) > 0
    if not valid.any():
        return
    lower, upper = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
    covered = np.zeros(len(ids))
    for i, j in _pairs(ids[top], ids[base]):
        k, b = top[i], base[j]
        near = ((lower[k] <= upper[b]) & (lower[b] <= upper[k])).all(axis=1)
        if near.any():
            _patches(tri, ids, k[near], b[near], envelope, valid, covered)
    valid[ids[top[abs(covered[top] - area[top]) > 1.0e-8]]] = False


def _patches(tri, ids, k, b, envelope, valid, covered):
    """Clip each kerb to the envelope and to its candidate base triangle."""
    verts, pair, _ = P._rectangle(tri[k], ids[k], envelope, valid)
    a, u, v = np.moveaxis(tri[b], 1, 0)
    det = _cross(u - a, v - a)
    for start, end in ((a, u), (u, v), (v, a)):
        if not len(verts):
            break
        d = _cross((end - start)[pair], verts - start[pair]) * np.sign(det[pair])
        verts, pair = P._clip_signed(verts, pair, d)
    if not len(verts):
        return
    np.add.at(covered, k, _areas(verts, pair, len(k)))
    delta = verts - a[pair]
    ab, ac = (u - a)[pair], (v - a)[pair]
    y = (_cross(delta, ac) * ab[:, 2] + _cross(ab, delta) * ac[:, 2]) / det[pair]
    valid[ids[k[pair[abs(delta[:, 2] - y) > _LIMIT_M]]]] = False


def _hits(tri, points, i, j):
    a, b, c = np.moveaxis(tri[j], 1, 0)
    ab, ac = b - a, c - a
    delta = points[i] - a[:, :2]
    det = _cross(ab, ac)
    good = abs(det) > 1.0e-12
    denominator = np.where(good, det, 1.0)
    u, v = _cross(delta, ac) / denominator, _cross(ab, delta) / denominator
    y = a[:, 2] + u * ab[:, 2] + v * ac[:, 2]
    hit = good & (u >= -1.0e-8) & (v >= -1.0e-8) & (u + v <= 1.0 + 1.0e-8) & (abs(y) <= DECK_WINDOW_M)
    return i[hit], j[hit], y[hit]


def _intervals(tri, ids, kind, points, stations, valid):
    """Full vertical intervals at the rays and at the clipped plank vertices."""
    low, high = np.full(len(points), np.inf), np.full(len(points), -np.inf)
    bot, top = low.copy(), high.copy()
    lower, upper = tri[:, :, :2].min(axis=1), tri[:, :, :2].max(axis=1)
    # Enclose the barycentric tolerance even for large or narrow triangles.
    pad = (upper - lower) * 3.0e-8 + 1.0e-10
    lower, upper = lower - pad, upper + pad
    for i, j in _pairs(stations, ids):
        near = ((lower[j] <= points[i]) & (points[i] <= upper[j])).all(axis=1)
        if not near.any():
            continue
        i, j, y = _hits(tri, points, i[near], j[near])
        base = np.isin(kind[j], (trn.KIND_ROAD, trn.KIND_RUNOFF))
        valid[ids[j[~base & (kind[j] != trn.KIND_KERB)]]] = False
        np.minimum.at(low, i, y)
        np.maximum.at(high, i, y)
        np.minimum.at(bot, i[base], y[base])
        np.maximum.at(top, i[base], y[base])
    ok = np.isfinite(bot) & (top - bot <= 2.0e-6) & (high - bot <= _LIMIT_M) & (top - low <= _LIMIT_M)
    valid[stations[~ok]] = False
    return low, high


@dataclass(frozen=True)
class _Bounds:
    stations: np.ndarray
    first: np.ndarray
    ids: np.ndarray
    x: np.ndarray
    front: np.ndarray
    lower_m: np.ndarray
    upper_m: np.ndarray
    wheel_span_m: np.ndarray

    def gaps(self, front_m, rear_m, roll_rad):
        hf, hr, roll = (np.asarray(a)[self.ids] for a in (front_m, rear_m, roll_rad))
        plane = hr + (hf - hr) * self.front - roll * self.x
        return (
            np.minimum.reduceat(plane + self.lower_m, self.first),
            np.minimum.reduceat(plane + self.upper_m, self.first),
        )

    def summary(self, front_m, rear_m, roll_rad, loaded, warned):
        ok = np.asarray(loaded, dtype=bool)[self.stations]
        ids = self.stations[ok]
        low, high = (v[ok] for v in self.gaps(front_m, rear_m, roll_rad))
        above, below = low > P.ZERO_M, high <= P.ZERO_M
        clean = np.ones(len(ids), bool) if warned is None else ~np.asarray(warned, dtype=bool)[ids]
        result = dict(
            assessed_samples=len(ids),
            unloaded_samples=int((~ok).sum()),
            positive_samples=int(above.sum()),
            nonpositive_samples=int(below.sum()),
            unresolved_samples=int((~above & ~below).sum()),
            unflagged_nonpositive_samples=int((below & clean).sum()),
        )
        if len(ids):
            # Lower and upper bounds on the minimum over eligible stations
            # need not attain their extrema at the same station. Round out.
            result.update(
                min_lower_mm=float(np.floor(low.min() * 1.0e6) / 1.0e3),
                min_upper_mm=float(np.ceil(high.min() * 1.0e6) / 1.0e3),
                min_lower_sample=int(ids[np.argmin(low)]),
                min_upper_sample=int(ids[np.argmin(high)]),
                widest_wheel_interval_mm=float(np.ceil(self.wheel_span_m[ok].max() * 1.0e6) / 1.0e3),
            )
        return result


def bounds(tri, ids, kind, available, spec, known):
    """Add evidence only outside the ordinary single-sheet comparison."""
    valid = np.array(available, dtype=bool, copy=True)
    valid[known] = False
    kerb = kind == trn.KIND_KERB
    valid &= np.bincount(ids[kerb], minlength=len(valid)) > 0
    if not valid.any():
        return None
    envelope, plank = P._rectangles(spec)
    base = ~kerb & valid[ids]
    allowed = np.isin(kind[base], (trn.KIND_ROAD, trn.KIND_RUNOFF))
    P._sheet(tri[base], ids[base], kind[base], allowed, envelope, valid, DECK_WINDOW_M)
    if not valid.any():
        return None
    take = valid[ids]
    tri, ids, kind, kerb = tri[take], ids[take], kind[take], kerb[take]
    _near_base(tri, ids, kerb, envelope, valid)
    stations = np.flatnonzero(valid)
    if not len(stations):
        return None
    wheels = np.tile(spec.wheels, (len(stations), 1))
    low, high = _intervals(tri, ids, kind, wheels, np.repeat(stations, 4), valid)
    vertices, faces, _ = P._rectangle(tri, ids, plank, valid)
    keep = abs(vertices[:, 2]) <= DECK_WINDOW_M
    vertices, station = vertices[keep], ids[faces[keep]]
    bottom, top = _intervals(tri, ids, kind, vertices[:, :2], station, valid)
    # Include the generating face even for vertices on a very narrow sliver.
    bottom = np.minimum(vertices[:, 2], bottom)
    top = np.maximum(vertices[:, 2], top)
    idx = np.flatnonzero(valid[station])
    if not len(idx):
        return None
    idx = idx[np.argsort(station[idx], kind="stable")]
    rows = station[idx]
    unique, first = np.unique(rows, return_index=True)
    x, z = vertices[idx, :2].T
    # Unit responses give the signed height weights for all five planes.
    # A lifted wheel can lower a remote corner. Absolute weights bound both
    # directions and the extrema include all convex mixtures of the planes.
    coeff, ok = P._planes(np.broadcast_to(spec.wheels, (4, 4, 2)), np.eye(4))
    if not ok.all():
        return None
    weights = np.einsum("va,ija->vji", np.column_stack((x, z, np.ones(len(x)))), coeff)
    which = np.searchsorted(stations, rows)
    centre = ((high + low) * 0.5).reshape(-1, 4)[which]
    radius = ((high - low) * 0.5).reshape(-1, 4)[which]
    mean = np.einsum("vji,vi->vj", weights, centre)
    error = np.einsum("vji,vi->vj", abs(weights), radius)
    # A nonpositive upper bound needs one common point, even when the
    # lowest possible floor is a kerb below the underlying road.
    return _Bounds(
        unique,
        first,
        rows,
        x,
        (z - spec.rear_z) / (spec.front_z - spec.rear_z),
        (mean - error).min(axis=1) - top[idx],
        (mean + error).max(axis=1) - bottom[idx],
        2.0 * radius[first].max(axis=1),
    )
