"""Static containment in the three bands of each F1 25 TS volume.

TS is distinct from the TrackSpace spline resource used for the VP clocks.
Horizontal and vertical bounds are applied before testing the six planes.
The game's volume lookup order and assignment of a winning ID are outside
the containment check.
"""

from itertools import chain
import numpy as np


# Indices into four top (+3 m), then four bottom (-2 m) corners.
_FACES = ((2, 3, 7), (1, 0, 4), (3, 0, 4), (2, 6, 5), (1, 0, 3), (5, 4, 7))


def _corners(volume):
    gates = volume.findall("Gates")
    if len(gates) != 1 or len(gates[0]) != 2:
        raise ValueError("A TS volume needs exactly two cross sections")
    values = []
    for gate in gates[0]:
        for i in range(1, 5):
            item = gate.get(f"point{i}", "")
            if len(item) > 192 or item.count(",") != 2:
                raise ValueError("Invalid TS corner")
            values.append([float(c) for c in item.split(",")])
    raw = np.asarray(values, float)
    if not np.isfinite(raw).all() or np.max(np.abs(raw)) > 1.0e6:
        raise ValueError("TS coordinate out of range")
    return raw.astype(np.float32).reshape(2, 4, 3)


def _band(gates, i):
    rim = gates[[1, 1, 0, 0], [i, i + 1, i + 1, i]]
    corners = np.concatenate((rim + [0, 3, 0], rim + [0, -2, 0]))
    centre = corners.mean(0)
    planes = np.empty((6, 4))
    for j, (a, b, c) in enumerate(_FACES):
        cross = np.cross(corners[b] - corners[a], corners[c] - corners[a])
        length = np.linalg.norm(cross)
        normal = cross / length if length > 1.0e-10 else np.zeros(3)
        planes[j, :3] = normal
        planes[j, 3] = normal @ corners[a]
        if normal @ centre > planes[j, 3]:
            planes[j] *= -1
    return planes, corners.min(0), corners.max(0)


class NativeTrackSpace:
    """Union and per-route masks for arbitrarily ordered XYZ queries."""

    epsilon = float(np.finfo(np.float32).eps)

    def __init__(self, root):
        self.rows = []
        self._index = None
        for group in root.findall("VolumeList"):
            kind = group.get("type")
            if not kind or len(kind) > 64:
                raise ValueError("Invalid TS route name")
            for volume in group.findall("Volume"):
                if len(self.rows) >= 3 * 8192:
                    raise ValueError("TS volume budget exceeded")
                points = _corners(volume)
                self.rows.extend((kind, *_band(points, band)) for band in range(3))
        if not self.rows:
            raise ValueError("No native TrackSpace volumes")

    def covered(self, points, route=None):
        return self.coverage_masks(points, (route,))[route]

    def _build(self):
        from scipy.spatial import cKDTree

        kinds, planes, low, high = map(np.asarray, zip(*self.rows))
        centres = (low[:, (0, 2)] + high[:, (0, 2)]) / 2
        half_width = np.linalg.norm((high - low)[:, (0, 2)] / 2, axis=1)
        level = np.ceil(np.log2(np.maximum(half_width, 1))).astype(int)
        trees = []
        for power in np.unique(level):
            ids = np.flatnonzero(level == power)
            trees.append((cKDTree(centres[ids]), ids, 2.0**power + 2 * self.epsilon))
        self._index = (kinds, planes, low - self.epsilon, high + self.epsilon, trees)

    @staticmethod
    def _pairs(xyz, low, high, trees):
        # A dense batch often fits inside just a few longitudinal bands.
        if len(xyz) >= 64:
            ids = np.flatnonzero(((xyz.min(0) <= high) & (xyz.max(0) >= low)).all(1))
            if len(ids) <= 64:
                hit = np.ones((len(xyz), len(ids)), bool)
                for k in (0, 2, 1):
                    hit &= (xyz[:, k, None] >= low[ids, k]) & (xyz[:, k, None] <= high[ids, k])
                p, i = np.nonzero(hit)
                yield p, ids[i]
                return
        for tree, ids, radius in trees:
            # Bound peak allocations even for overlapping or badly scaled bands.
            size = max(1, min(len(xyz), 200_000 // len(ids)))
            for start in range(0, len(xyz), size):
                q = xyz[start : start + size]
                rows = tree.query_ball_point(q[:, (0, 2)], radius)
                sizes = np.fromiter(map(len, rows), dtype=np.intp, count=len(q))
                n = int(sizes.sum())
                if not n:
                    continue
                i = ids[np.fromiter(chain.from_iterable(rows), dtype=np.intp, count=n)]
                p = np.repeat(np.arange(len(q)), sizes)
                ok = ((q[p] >= low[i]) & (q[p] <= high[i])).all(1)
                yield start + p[ok], i[ok]

    def coverage_masks(self, points, routes):
        xyz = np.asarray(points, float).reshape(-1, 3)
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite TrackSpace query")
        if self._index is None:
            self._build()
        kinds, planes, low, high, trees = self._index
        result = {key: np.zeros(len(xyz), bool) for key in routes}
        for start in range(0, len(xyz), 4096):
            block = xyz[start : start + 4096]
            for p, i in self._pairs(block, low, high, trees):
                if not len(i):
                    continue
                distance = np.einsum("nc,npc->np", block[p], planes[i, :, :3]) - planes[i, :, 3]
                contained = np.all(distance <= self.epsilon, axis=1)
                for route, mask in result.items():
                    keep = contained if route is None else contained & (kinds[i] == route)
                    mask[start + p[keep]] = True
        return result
