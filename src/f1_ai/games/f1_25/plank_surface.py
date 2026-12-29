"""Check a frozen, small-angle plank pose against the classified TRN sheet.

Local X points left, Z forward and height follows the road normal. The
suspension solution is an input. These clearances do not exert a force
or certify contact, kerb passage or the space between sampled stations.
"""

from dataclasses import dataclass, replace
from threading import Lock

import numpy as np

# Treat sub-picometre roundoff on coincident planes as zero. This is
# unrelated to the deck selection window or any in-game collision margin.
ZERO_M = 1.0e-12


@dataclass(frozen=True)
class Footprint:
    front_z: float
    rear_z: float
    front_half_track: float
    rear_half_track: float
    x: float
    z: float
    half_width: float
    half_length: float

    @classmethod
    def from_car(cls, car, plank):
        g = car.wheel_geometry
        return cls(
            g["front_z_m"],
            g["rear_z_m"],
            g["front_track_m"] / 2,
            g["rear_track_m"] / 2,
            plank["offset_x_m"],
            plank["offset_z_m"] - g["com_z_m"],
            plank["extent_x_m"],
            plank["extent_z_m"],
        )

    @property
    def wheels(self):
        xf, xr = self.front_half_track, self.rear_half_track
        return np.array([[xf, self.front_z], [-xf, self.front_z], [xr, self.rear_z], [-xr, self.rear_z]])


def _previous(ids):
    """Previous vertex of each oriented polygon in a compact face stream."""
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    prev = np.arange(len(ids)) - 1
    prev[starts] = np.r_[starts[1:], len(ids)] - 1
    return prev, starts


def _clip(vertices, faces, axis, bound, sign):
    """Sutherland-Hodgman in one half-plane for all surviving faces."""
    level = bound if np.ndim(bound) == 0 else bound[faces]
    return _clip_signed(vertices, faces, (vertices[:, axis] - level) * sign)


def _clip_signed(vertices, faces, d):
    prev, _ = _previous(faces)
    keep = d >= 0.0
    crossing = d[prev] * d < 0.0
    count = keep.astype(int) + crossing
    end = np.cumsum(count)
    out = np.empty((end[-1], 3))
    out[end[keep] - 1] = vertices[keep]
    a, b = d[prev[crossing]], d[crossing]
    old = vertices[prev[crossing]]
    out[end[crossing] - count[crossing]] = old + (vertices[crossing] - old) * (a / (a - b))[:, None]
    return out, np.repeat(faces, count)


def _check_edges(p, q, stations, limits, valid):
    """Require opposite directed interior edges, including height, to a micrometre.

    Together with the projected area this rejects holes, steps, overlapping
    decks and even matched areas of missing and duplicated sheet. Unresolved
    T junctions are deliberately treated as missing evidence.
    """
    inside = np.ones(len(p), bool)
    for axis, level, _ in limits:
        if np.ndim(level):
            level = level[stations]
        inside &= (np.abs(p[:, axis] - level) > 1.0e-8) | (np.abs(q[:, axis] - level) > 1.0e-8)
    if not inside.any():
        return
    a, b = (np.rint(x[inside] * 1.0e6).astype(np.int64) for x in (p, q))

    def ordered(first, second):
        edges = np.column_stack((stations[inside], first, second))
        return edges[np.lexsort(edges.T[::-1])]

    forward, reverse = ordered(a, b), ordered(b, a)
    valid[forward[np.any(forward != reverse, axis=1), 0]] = False


def _exclude_edge_on(tri, ids, rect, valid, window):
    """Do not fall through a floor nearly parallel to the local rays.

    Check before clipping. Rotation can move an edge on a wheel ray one
    ulp outside the rectangle. Reject the entire ambiguous bounding box.
    """
    a, b, c = np.moveaxis(tri, 1, 0)
    u, v = b - a, c - a
    normal = np.cross(u, v)
    # Reject grazing projections that can amplify a 1 nm lateral
    # displacement beyond the 1 micrometre edge resolution.
    threshold = np.maximum(1.0e-12, 1.0e-3 * np.linalg.norm(normal, axis=1))
    bad = np.flatnonzero(abs(normal[:, 2]) <= threshold)
    if not len(bad):
        return
    rows = ids[bad]
    left, right, back, front = rect
    near = np.ones(len(rows), bool)
    for axis, lo, hi in ((0, left, right), (1, back, front), (2, -window, window)):
        lower = lo if np.ndim(lo) == 0 else lo[rows]
        upper = hi if np.ndim(hi) == 0 else hi[rows]
        v = tri[bad, :, axis]
        near &= (v.max(axis=1) >= lower - 1.0e-8) & (v.min(axis=1) <= upper + 1.0e-8)
    valid[rows[near]] = False


def _wheel_support(tri, ids, kind, allowed, wheels, valid, window):
    """Intersect the four suspension reference rays with one local road layer."""
    a, b, c = np.moveaxis(tri, 1, 0)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    usable = np.abs(det) > 1.0e-12
    denom = np.where(usable, det, 1.0)
    heights = np.zeros((len(valid), 4))
    material = np.zeros((len(valid), 4), np.uint8)
    for j in range(4):
        x, z = wheels[j] if wheels.ndim == 2 else wheels[ids, j].T
        dx, dz = x - a[:, 0], z - a[:, 1]
        l, r = (dx * v[:, 1] - dz * v[:, 0]) / denom, (dz * u[:, 0] - dx * u[:, 1]) / denom
        y = a[:, 2] + l * u[:, 2] + r * v[:, 2]
        hit = usable & (l >= -1.0e-8) & (r >= -1.0e-8) & (l + r <= 1.0 + 1.0e-8) & (np.abs(y) <= window)
        hi, lo = np.full(len(valid), -np.inf), np.full(len(valid), np.inf)
        np.maximum.at(hi, ids[hit], y[hit])
        np.minimum.at(lo, ids[hit], y[hit])
        # A boundary triangle can touch just one reference ray, contributing
        # no projected area to the support rectangle.
        valid[ids[hit & ~allowed]] = False
        valid &= np.isfinite(hi) & (hi - lo <= 2.0e-6)
        heights[:, j] = np.where(valid, hi, 0.0)
        # A reference point precisely on a material seam sees both faces.
        np.bitwise_or.at(material[:, j], ids[hit], 1 << kind[hit].astype(np.uint8))
    return heights, material


def _rectangle(tri, ids, rect, valid):
    left, right, back, front = rect
    limits = ((0, left, 1), (0, right, -1), (1, back, 1), (1, front, -1))
    sel = valid[ids]
    for axis, level, sign in limits:
        edge = level if np.ndim(level) == 0 else level[ids, None]
        sel &= ((tri[:, :, axis] - edge) * sign >= 0.0).any(axis=1)
    faces = np.repeat(np.flatnonzero(sel), 3)
    vertices = tri[sel].reshape(-1, 3)
    for axis, level, sign in limits:
        if not len(vertices):
            break
        bound = level if np.ndim(level) == 0 else level[ids]
        vertices, faces = _clip(vertices, faces, axis, bound, sign)
    return vertices, faces, limits


def _sheet(tri, ids, kind, allowed, rect, valid, window, *, mixed=None):
    """Require one continuous floor over a rectangle. Keep every clipped kink."""
    from . import terrain as trn

    left, right, back, front = rect
    _exclude_edge_on(tri, ids, rect, valid, window)
    vertices, faces, limits = _rectangle(tri, ids, rect, valid)
    if not len(vertices):
        valid[:] = False
        return vertices, ids[faces]
    prev, starts = _previous(faces)
    x, z, y = vertices.T
    twice = np.add.reduceat(x[prev] * z - z[prev] * x, starts)
    bot, top = np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)
    keep = (np.abs(twice) > 1.0e-13) & (bot <= window) & (top >= -window)
    original = faces[starts]
    per_face = ids[original]
    valid[per_face[keep & ((bot < -window) | (top > window) | ~allowed[original])]] = False
    area = np.bincount(per_face[keep], weights=np.abs(twice[keep]) * 0.5, minlength=len(valid))
    valid &= np.abs(area - (right - left) * (front - back)) <= 1.0e-8
    if mixed is not None:
        mixed[per_face[keep & (kind[original] != trn.KIND_ROAD)]] = True
    size = np.diff(np.r_[starts, len(vertices)])
    edge = np.repeat(keep & valid[per_face], size)
    invert = np.repeat(twice < 0.0, size)[edge, None]
    p, q = vertices[prev[edge]], vertices[edge]
    stations = ids[faces[edge]]
    _check_edges(np.where(invert, q, p), np.where(invert, p, q), stations, limits, valid)
    use = valid[stations]
    return q[use], stations[use]


@dataclass(frozen=True)
class _Support:
    stations: np.ndarray  # distinct stations with a complete support sheet
    mixed: np.ndarray  # any wheel or plank patch on kerb or runoff
    errors_m: np.ndarray  # minimax plane residual
    first: np.ndarray  # first vertex for each station
    ids: np.ndarray  # station per vertex
    x: np.ndarray
    front: np.ndarray  # longitudinal interpolation weight per vertex
    correction_m: np.ndarray  # one minimax plane and four three-wheel planes
    z: np.ndarray
    y: np.ndarray
    material: np.ndarray  # material mask at each wheel
    mixed_patch: np.ndarray  # plank alone, unchanged when a wheel ray moves
    overlay: object | None = None  # optional bounds outside the single-sheet domain

    def _values(self, front_m, rear_m, roll_rad):
        hf, hr, roll = (np.asarray(a)[self.ids] for a in (front_m, rear_m, roll_rad))
        plane = hr + (hf - hr) * self.front - roll * self.x
        return self.correction_m + plane

    def gaps(self, front_m, rear_m, roll_rad):
        """Minimum separation at each supported station for each choice of plane."""
        values = self._values(front_m, rear_m, roll_rad)
        return np.minimum.reduceat(values, self.first, axis=1)

    def compare(self, shifted, front_m, rear_m, roll_rad, eligible):
        """Compare reference rays on exactly the same four-wheel poses."""
        use = eligible[shifted.stations]
        result = dict(compared_samples=int(use.sum()))
        if not use.any():
            return result
        indices = np.searchsorted(self.stations, shifted.stations[use])

        def minima(s, idx):
            v = s._values(front_m, rear_m, roll_rad)
            gap = np.minimum.reduceat(v[0], s.first)[idx]
            common = np.minimum.reduceat(v.max(axis=0), s.first)[idx] <= ZERO_M
            return gap, common

        before, common0 = minima(self, indices)
        after, common1 = minima(shifted, use)
        delta = np.abs(after - before)
        different = self.material[indices] != shifted.material[use]
        result.update(
            sign_change_samples=int(((before <= ZERO_M) != (after <= ZERO_M)).sum()),
            common_change_samples=int((common0 != common1).sum()),
            material_change_samples=int(different.any(axis=1).sum()),
            max_difference_mm=round(1000.0 * float(delta.max()), 5),
            max_difference_sample=int(shifted.stations[use][np.argmax(delta)]),
        )
        return result

    def summary(self, front_m, rear_m, roll_rad, loaded, local_m, *, warned=None):
        ok = np.asarray(loaded)[self.stations]
        result = dict(
            geometry_missing_samples=len(loaded) - len(ok),
            unloaded_samples=int((~ok).sum()),
            supported_samples=int(ok.sum()),
        )
        if self.overlay is not None:
            result["overlay"] = self.overlay.summary(front_m, rear_m, roll_rad, loaded, warned)
        if not ok.any():
            return result
        ids = self.stations[ok]
        values = self._values(front_m, rear_m, roll_rad)
        alternatives = np.minimum.reduceat(values, self.first, axis=1)[:, ok]
        gap = alternatives[0]
        nonpositive = alternatives <= ZERO_M
        unanimous = nonpositive.all(axis=0)
        uncertain = nonpositive.any(axis=0) & ~unanimous
        # A separate minimum for each plane is not a common witness. At
        # this vertex every convex mixture also has a nonpositive gap.
        common = np.minimum.reduceat(values.max(axis=0), self.first)[ok] <= ZERO_M
        clean = np.ones(len(ids), bool) if warned is None else ~np.asarray(warned, dtype=bool)[ids]
        local = np.asarray(local_m)[ids]
        result.update(
            mixed_samples=int(self.mixed[ok].sum()),
            nonpositive_samples=int(nonpositive[0].sum()),
            support_sensitive_samples=int(uncertain.sum()),
            unanimous_nonpositive_samples=int(unanimous.sum()),
            common_vertex_samples=int(common.sum()),
            unflagged_samples=int(clean.sum()),
            unflagged_common_vertex_samples=int((common & clean).sum()),
            sign_change_samples=int((nonpositive[0] != (local <= ZERO_M)).sum()),
            min_mm=round(1000.0 * float(gap.min()), 4),
            min_sample=int(ids[np.argmin(gap)]),
            support_error_max_mm=round(1000.0 * float(self.errors_m[ok].max()), 4),
        )
        return result


def _rectangles(spec):
    xmin, xmax = spec.x - spec.half_width, spec.x + spec.half_width
    zmin, zmax = spec.z - spec.half_length, spec.z + spec.half_length
    span = max(spec.front_half_track, spec.rear_half_track)
    envelope = min(-span, xmin), max(span, xmax), min(spec.rear_z, zmin), max(spec.front_z, zmax)
    return envelope, (xmin, xmax, zmin, zmax)


def project(tri, ids, kind, available, spec):
    """Construct the per-road, per-geometry data once, outside the profile loop."""
    from .edge_support import DECK_WINDOW_M
    from . import terrain as trn

    valid = np.array(available, dtype=bool, copy=True)
    allowed = np.isin(kind, (trn.KIND_ROAD, trn.KIND_KERB, trn.KIND_RUNOFF))
    h, material = _wheel_support(tri, ids, kind, allowed, spec.wheels, valid, DECK_WINDOW_M)
    mixed = np.zeros(len(valid), bool)
    # Four unambiguous hits and a fully covered plank can still be on
    # disconnected islands. Require continuous support across their envelope.
    envelope, plank = _rectangles(spec)
    _sheet(tri, ids, kind, allowed, envelope, valid, DECK_WINDOW_M)
    vertices, station = _sheet(tri, ids, kind, allowed, plank, valid, DECK_WINDOW_M, mixed=mixed)
    order = np.argsort(station, kind="stable")
    ids = station[order]
    x, z, y = vertices[order].T
    stations, first = np.unique(ids, return_index=True)
    length = spec.front_z - spec.rear_z
    f = (z - spec.rear_z) / length
    # Mean height at each axle. The two measured cross slopes generally
    # disagree. Their half-track-weighted mean minimizes the worst residual.
    hf, hr = (h[:, 0] + h[:, 1]) * 0.5, (h[:, 2] + h[:, 3]) * 0.5
    xf, xr = spec.front_half_track, spec.rear_half_track
    af, ar = (h[:, 0] - h[:, 1]) / (2 * xf), (h[:, 2] - h[:, 3]) / (2 * xr)
    slope = (xf * af + xr * ar) / (xf + xr)
    error = np.abs(af - ar) * xf * xr / (xf + xr)
    sheets = [hr[ids] + (hf[ids] - hr[ids]) * f + x * slope[ids]]
    # Each triplet contains one complete axle and one wheel on the other.
    for sign in (-1.0, 1.0):
        sheets.append(sheets[0] + (af - slope)[ids] * x + (1.0 - f) * sign * xr * (ar - af)[ids])
        sheets.append(sheets[0] + (ar - slope)[ids] * x + f * sign * xf * (af - ar)[ids])
    mixed_patch = mixed[stations]
    combined = mixed_patch | (material[stations] != (1 << trn.KIND_ROAD)).any(axis=1)
    return _Support(
        stations,
        combined,
        error[stations],
        first,
        ids,
        x,
        f,
        np.asarray(sheets) - y,
        z,
        y,
        material[stations],
        mixed_patch,
    )


def _planes(wheels, height):
    """Five planes through asymmetric contact locations, in X,Z,constant order.

    The weighted mean of the four tripods, with weights equal to their
    projected areas, minimizes the largest absolute vertical residual.
    Its residuals have the signs of the left null vector of [X,Z,1]
    (or all opposite), so it attains the L-infinity lower bound.
    """
    fits, weights = [], []
    valid = np.ones(len(wheels), bool)
    for i, j, k in ((0, 1, 2), (0, 1, 3), (2, 3, 0), (2, 3, 1)):
        x, z = wheels[:, i].T
        u, v = (wheels[:, j] - wheels[:, i]).T
        p, q = (wheels[:, k] - wheels[:, i]).T
        a, b = height[:, j] - height[:, i], height[:, k] - height[:, i]
        det = u * q - v * p
        valid &= (det if i == 0 else -det) > 1.0e-10
        denominator = np.where(valid, det, 1.0)
        dx, dz = (a * q - b * v) / denominator, (u * b - p * a) / denominator
        fits.append(np.column_stack((dx, dz, height[:, i] - dx * x - dz * z)))
        weights.append(abs(det))
    area = np.stack(weights, axis=1)
    tripods = np.stack(fits, axis=1)
    mean = (tripods * area[:, :, None]).sum(axis=1) / np.where(valid, area.sum(axis=1), 1.0)[:, None]
    return np.concatenate((mean[:, None], tripods), axis=1), valid


class PlankSampler:
    """One cache per synthesis. Workers share only immutable geometric results."""

    def __init__(self, terrain, frames):
        self._terrain = terrain
        self._frames = frames
        self._cache = {}
        self._domains = {}
        self._lock = Lock()

    def get(self, spec, finish_m, samples):
        key = spec, finish_m, samples
        with self._lock:
            if key not in self._cache:
                mesh = self._mesh(spec, finish_m, samples, 0.0)
                plate = project(*mesh, spec)
                if len(plate.stations) < samples:
                    from .plank_overlay import bounds

                    plate = replace(plate, overlay=bounds(*mesh, spec, plate.stations))
                self._cache[key] = plate
            return self._cache[key]

    def _mesh(self, spec, finish_m, samples, pad):
        from .edge_support import _faces
        from .edge_support import DECK_WINDOW_M

        origin, basis, valid = self._frames(finish_m, samples)
        t = self._terrain
        half = [
            max(spec.front_half_track, spec.rear_half_track, abs(spec.x) + spec.half_width) + pad,
            max(abs(spec.front_z), abs(spec.rear_z), abs(spec.z) + spec.half_length) + pad,
            DECK_WINDOW_M,
        ]
        radius = np.abs(basis) @ np.asarray(half) + 1.0e-7
        bins = t._ensure_bins()
        rows, faces = _faces(
            bins,
            (origin - radius)[:, [0, 2]],
            (origin + radius)[:, [0, 2]],
            t.cell,
            bounds=t._lookup[-1] if t._lookup is not None else None,
        )
        # Include unclassified faces when testing continuity and conflicts.
        use = valid[rows]
        rows, faces = rows[use], faces[use]
        xyz = (t.t[faces] - origin[rows, None, :]) @ basis[rows]
        near = (
            (xyz.min(axis=1) <= np.asarray(half) + 1.0e-7) & (xyz.max(axis=1) >= -np.asarray(half) - 1.0e-7)
        ).all(axis=1)
        return xyz[near], rows[near], t.kinds[faces[near]], valid

    def _domain(self, spec, finish, samples, pad, plate):
        """Cache a sufficient coverage test. A miss takes the exact smaller test."""
        from . import terrain as trn
        from .edge_support import DECK_WINDOW_M

        key = spec, finish, samples, pad
        with self._lock:
            if key not in self._domains:
                tri, ids, kind, _ = self._mesh(spec, finish, samples, pad)
                known = np.zeros(samples, bool)
                known[plate.stations] = True
                sel = known[ids]
                tri, ids, kind = tri[sel], ids[sel], kind[sel]
                allowed = np.isin(kind, (trn.KIND_ROAD, trn.KIND_KERB, trn.KIND_RUNOFF))
                span = max(spec.front_half_track, spec.rear_half_track, abs(spec.x) + spec.half_width) + pad
                envelope = (
                    -span,
                    span,
                    min(spec.rear_z, spec.z - spec.half_length) - pad,
                    max(spec.front_z, spec.z + spec.half_length) + pad,
                )
                _sheet(tri, ids, kind, allowed, envelope, known, DECK_WINDOW_M)
                self._domains[key] = tri, ids, kind, allowed, known
            return self._domains[key]

    def shifted(self, spec, finish_m, offsets):
        """Freeze the pose and move the four rays by the actual VTF XZ offsets."""
        from . import terrain as trn
        from .edge_support import DECK_WINDOW_M

        samples = len(offsets)
        if offsets.shape != (samples, 4, 2) or not np.isfinite(offsets).all() or not samples:
            raise ValueError("Expected finite XZ offsets for four wheels per station")
        plate = self.get(spec, finish_m, samples)
        wheels = spec.wheels + offsets
        # Round up the broad phase only. Never truncate a wheel displacement
        # or require the padded rectangle when a smaller one would suffice.
        pad = max(1.0, np.ceil(10.0 * np.max(abs(offsets)))) * 0.1
        tri, ids, kind, allowed, covered = self._domain(spec, finish_m, samples, pad, plate)
        valid = np.zeros(samples, bool)
        valid[plate.stations] = True
        height, material = _wheel_support(tri, ids, kind, allowed, wheels, valid, DECK_WINDOW_M)
        need = valid & ~covered
        if need.any():
            width = max(spec.front_half_track, spec.rear_half_track, abs(spec.x) + spec.half_width)
            span = np.maximum(abs(wheels[:, :, 0]).max(axis=1), width)
            back = np.minimum(wheels[:, :, 1].min(axis=1), min(spec.rear_z, spec.z - spec.half_length))
            front = np.maximum(wheels[:, :, 1].max(axis=1), max(spec.front_z, spec.z + spec.half_length))
            sel = need[ids]
            _sheet(tri[sel], ids[sel], kind[sel], allowed[sel], (-span, span, back, front), need, DECK_WINDOW_M)
            valid &= covered | need
        coeff, ok = _planes(wheels, height)
        valid &= ok
        keep = valid[plate.ids]
        station = plate.ids[keep]
        unique, first = np.unique(station, return_index=True)
        x, z, y = plate.x[keep], plate.z[keep], plate.y[keep]
        slopes = coeff[station]
        correction = slopes[:, :, 0] * x[:, None] + slopes[:, :, 1] * z[:, None] + slopes[:, :, 2] - y[:, None]
        centre = coeff[unique, 0]
        error = abs((wheels[unique] * centre[:, None, :2]).sum(axis=2) + centre[:, None, 2] - height[unique])
        mixed_patch = plate.mixed_patch[valid[plate.stations]]
        mixed = mixed_patch | (material[unique] != (1 << trn.KIND_ROAD)).any(axis=1)
        return _Support(
            unique,
            mixed,
            error.max(axis=1),
            first,
            station,
            x,
            plate.front[keep],
            correction.T,
            z,
            y,
            material[unique],
            mixed_patch,
        )


def sampler(terrain, grid, curve):
    """Keep the original cubic under the whole footprint, including tight bends."""
    from . import terrain as trn

    if not isinstance(terrain, trn.TrnRoadSource) or not curve or not grid.get("racing_line_complete"):
        return None
    from . import native_ai_curve as nc
    from .track_surface_grid import reference_floor
    from .edge_support import MAX_HEIGHT_M
    from .edge_support import DECK_WINDOW_M

    coeff, phase = curve
    length = grid["length_m"]
    offset = np.where(grid["bank_valid"], grid["surface_y"] - grid["points_xyz"][:, 1], 0.0)

    def frames(finish, n):
        edges = np.linspace(0.0, finish, n + 1)
        mids = 0.5 * (edges[1:] + edges[:-1])
        q = np.interp(mids, grid["heading_stations_m"], phase)
        piece = coeff[np.floor(q).astype(int) % len(coeff)]
        u = q - np.floor(q)
        origin = nc.evaluate(piece, u)
        d = nc.evaluate(piece, u, 1)
        t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1.0e-12)
        right = np.column_stack((-t[:, 2], np.zeros(n), t[:, 0]))
        horizontal = np.linalg.norm(right, axis=1)
        right /= np.maximum(horizontal, 1.0e-12)[:, None]

        def at(a):
            return np.interp(mids, grid["stations_m"], a, period=length)

        angle = at(grid["qss_banking_rad"])
        beta = np.arctan2(np.sin(angle) * horizontal, np.cos(angle))[:, None]
        across = right * np.cos(beta) + np.cross(right, t) * np.sin(beta)
        up = np.cross(across, t)
        valid = (at(grid["bank_valid"].astype(float)) == 1.0) & (horizontal > 1.0e-8) & (up[:, 1] > 1.0e-8)
        # AISpline may ride decimetres above the track. Preserve cubic XZ
        # and anchor Y vertically before casting rays along the local normal.
        # A lower deck in a gap must not silently replace the sampled sheet.
        height, _, hit = reference_floor(terrain, origin, classified=True)
        delta = height - origin[:, 1]
        valid &= hit & (np.abs(delta) <= DECK_WINDOW_M) & (np.abs(delta - at(offset)) <= MAX_HEIGHT_M)
        origin[valid, 1] = height[valid]
        return origin, np.stack((-across, t, up), axis=2), valid

    return PlankSampler(terrain, frames)
