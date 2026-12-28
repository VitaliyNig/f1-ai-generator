"""Read the supported collision tiles directly from a native TRN fragment.

Only the open triangle geometry needed by the surface sampler is decoded.
The fourth float of a vertex is a packed property, never a coordinate.
"""
from __future__ import annotations

import re
import struct
import numpy as np

from .track_surface_grid import KIND_ROAD, KIND_KERB, KIND_RUNOFF

KIND_OFFTRACK = 0
FLOOR_NY = .2
MAX_ENTRIES = 1500
MAX_TRIANGLES = 1_500_000


def entries(raw):
    """Bound even ignored sign tiles and include them in the retail object count."""
    if len(raw) < 32 or len(raw) > 128 << 20 or raw[:4] != b"JPAK":
        raise ValueError("Invalid TRN archive")
    _, count, align, _, strings = struct.unpack_from("<5I", raw, 4)
    if not 1 <= count <= MAX_ENTRIES or align != 16 or strings != 32*(count+1):
        raise ValueError("Unsupported JPAK or too many collision objects")
    if len(raw) < strings:
        raise ValueError("Truncated JPAK table")
    names = set()
    rows = []
    end_names = strings
    for i in range(count):
        name, size, offset, packed = struct.unpack_from("<4I", raw, 32+32*i)
        end = raw.find(b"\0", name, name+128)
        if (name < strings or end < 0 or offset % align or packed != size
                or size < 80 or offset+size > len(raw)):
            raise ValueError("Invalid JPAK payload")
        label = raw[name:end].decode("ascii")
        if label in names or not re.fullmatch(r"qt(?:_[0-9_]+|sign[0-9_]*)\.vcqtc", label):
            raise ValueError("Unknown or duplicate TRN entry")
        names.add(label)
        rows.append((label, offset, size))
        end_names = max(end_names, end+1)
    for _, offset, size in sorted(rows, key=lambda row: row[1]):
        if offset < end_names:
            raise ValueError("Overlapping JPAK entries")
        end_names = offset+size
    if not any(k.startswith("qt_") for k in names):
        raise ValueError("No terrain tiles")
    return rows


def _tile(blob, remaining):
    if len(blob) < 80 or struct.unpack_from("<HH", blob) != (4, 2):
        raise ValueError("Unknown VCQTC version")
    nt, nv, nm = map(abs, struct.unpack_from("<3i", blob, 28))
    vo, no, to, ro = struct.unpack_from("<I4xI4xI4xI", blob, 40)
    if (not 1 <= nm <= 8 or not 1 <= nt <= remaining or not 3 <= nv <= 1279
            or not (80+4*nm <= vo and vo+16*nv <= no <= to and to+4*nt <= ro <= len(blob))):
        raise ValueError("Invalid VCQTC layout or face count")
    codes = []
    for i in range(nm):
        item = bytes(blob[80+i*4:84+i*4])
        value = "0x00000000" if item == bytes(4) else item.decode("ascii")
        if not value.isprintable():
            raise ValueError("Invalid terrain material code")
        codes.append(value.upper())
    vertices = np.frombuffer(blob, "<f4", 4*nv, vo).reshape(-1, 4)[:, :3]
    if not np.isfinite(vertices).all() or np.max(np.abs(vertices)) > 1e6:
        raise ValueError("Invalid TRN vertex")
    faces = np.frombuffer(blob, np.uint8, 4*nt, to).reshape(-1, 4).astype(np.int32)
    base = faces[:, 1] | ((faces[:, 0] & 3) << 8)
    indices = np.stack((base, base+faces[:, 2], base+faces[:, 3]), axis=1)
    materials = (faces[:, 0] >> 2) & 7
    if indices.max() >= nv or materials.max() >= nm:
        raise ValueError("VCQTC index outside vertex or material table")
    return vertices[indices].astype(np.float64), codes, materials


def _normal(triangles):
    n = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    length = np.linalg.norm(n, axis=1)
    return n/np.maximum(length[:, None], 1e-15), length


ROAD_CODES = frozenset({
    'SDT+', 'MKNG', 'BUMP', 'PDT+',
    'ROAD', 'PIT', 'PITS', 'PITLANE', 'TARMAC', 'PIT_TARMAC',
})
KERB_CODES = frozenset({'RMBL', 'RMBO', 'RMBC', 'KERB', 'CURB'})
CONCRETE_CODES = frozenset({'CON+', 'CONCRETE', 'HARD_SURFACE_F1'})
RUNOFF_CODES = frozenset({
    'DDT+', 'DDTC', 'DTAC', 'SDTE',
    'CON+', 'CONCRETE', 'HARD_SURFACE_F1', 'RUNOFF',
})


def barrier_material(code):
    """Native barrier FourCCs and known physical mesh names for obstacle queries."""
    code = str(code).strip().upper()
    return (code in {'DEFA','WALL','SCON','SMET','SPLA','TYRW','SIGN','BARR','TYRE','FENC','POST','RAIL','WIRE'}
            or any(token in code for token in ('WALL','BARR','FENC','GUARDRAIL','ARMCO','TYRE')))


def _surface_pairs(start, count):
    """Expand consecutive face ranges in order. Empty bins produce no pairs."""
    row = np.repeat(np.arange(len(count)), count)
    column = np.arange(len(row))
    column += (start - (np.cumsum(count) - count))[row]
    return row, column


def _surface_candidates(points, bins, counts, starts, ids, bounds):
    """Reject disjoint run/triangle boxes before expanding dense probe paths.

    Runs never cross a bin boundary or mix missing and occupied bins. The
    original padded XZ tests are repeated per point. Stable filtering keeps
    the exact face order for equal heights, materials and deck distances.
    """
    split = (bins[1:] != bins[:-1]) | (counts[1:] != counts[:-1])
    split[15::16] = True
    if 3 * (np.count_nonzero(split) + 1) > len(points):
        return None
    runs = np.r_[0, np.flatnonzero(split) + 1]
    if 2 * counts[runs].sum() > counts.sum():
        return None
    row, column = _surface_pairs(starts[bins[runs]], counts[runs])
    face = ids[column]
    x0, z0, x1, z1 = bounds.take(face, axis=0).T
    # Barycentric tolerance also admits points just outside long triangle boxes.
    tol = 2.e-6*np.maximum(x1-x0, z1-z0) + 1.e-10
    x0, z0, x1, z1 = x0-tol, z0-tol, x1+tol, z1+tol
    x, z = points.T
    keep = ((x0 <= np.maximum.reduceat(x, runs)[row]) & (x1 >= np.minimum.reduceat(x, runs)[row])
            & (z0 <= np.maximum.reduceat(z, runs)[row]) & (z1 >= np.minimum.reduceat(z, runs)[row]))
    kept = np.flatnonzero(keep)
    width = np.diff(np.r_[runs, len(points)])
    size = np.bincount(row[kept], minlength=len(runs))
    row, column = _surface_pairs(np.repeat(np.cumsum(size) - size, width), np.repeat(size, width))
    k = kept[column]
    x, z = points[row, 0], points[row, 1]
    near = (x >= x0[k]) & (z >= z0[k]) & (x <= x1[k]) & (z <= z1[k])
    return row[near], face[k[near]]


class TrnRoadSource:
    """Classified ground and deck queries on measured collision triangles."""

    supports_unique_hit = True

    def __init__(
        self,
        triangles: np.ndarray,
        normals: np.ndarray,
        kinds: np.ndarray,
        wall_tris: np.ndarray | None = None,
        cell: float = 10.0,
        codes: np.ndarray | None = None,
        low_barrier_tris: np.ndarray | None = None,
        codes_normalized: bool = False,
    ):
        self.t = np.asarray(triangles, dtype=np.float64)
        self.normals = np.asarray(normals, dtype=np.float64)
        self.kinds = np.asarray(kinds, dtype=np.uint8)
        self.codes = None if codes is None else (codes if codes_normalized else np.char.upper(np.asarray(codes, dtype='U24')))
        self.wall_tris = (
            np.zeros((0, 3, 3), dtype=np.float64)
            if wall_tris is None
            else np.asarray(wall_tris, dtype=np.float64)
        )
        # Additional labelled vertical faces below the legacy wall raster's 20 cm
        # threshold. Keep them separate so the existing ribbon/raster stays identical.
        self.low_barrier_tris = (np.empty((0,3,3)) if low_barrier_tris is None
                                 else np.asarray(low_barrier_tris,dtype=np.float64))
        self.cell = float(cell)
        self._bins: dict[tuple[int, int], np.ndarray] | None = None
        self._lookup = None
        self._bonus = np.where(self.kinds == KIND_KERB, 0.0085, np.where(self.kinds == KIND_ROAD, 0.0080, 0.0))
        self._raster_cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._wall_mask_cache: dict[float, np.ndarray] = {}

        road_sel = self.kinds == KIND_ROAD
        self._road_fallback = False
        if not np.any(road_sel):
            if self.codes is not None:
                conc_sel = np.isin(self.codes, list(CONCRETE_CODES))
                if np.any(conc_sel):
                    road_sel = conc_sel
                    self._road_fallback = True
            if not np.any(road_sel) and np.any(self.kinds == KIND_RUNOFF):
                road_sel = self.kinds == KIND_RUNOFF
                self._road_fallback = True
        self.road_tris = self.t[road_sel]
        self.kerb_tris = self.t[self.kinds == KIND_KERB]
        self.concrete_tris = (
            self.t[np.isin(self.codes, list(CONCRETE_CODES))]
            if self.codes is not None
            else np.zeros((0, 3, 3), dtype=np.float64)
        )

    def _ensure_bins(self) -> dict[tuple[int, int], np.ndarray]:
        """Retain the public cell dictionary and a compact, vectorized lookup of the same bins."""
        if self._bins is not None:
            return self._bins
        if not len(self.t):
            self._bins = {}
            return self._bins
        xz = self.t[:, :, [0, 2]]
        lower, upper = xz.min(axis=1), xz.max(axis=1)
        lo = np.floor(lower / self.cell).astype(np.int64)
        hi = np.floor(upper / self.cell).astype(np.int64)
        origin = lo.min(axis=0)
        shape = hi.max(axis=0) - origin + 1
        size = hi - lo + 1
        count = size[:, 0] * size[:, 1]
        if count.max() > 200_000 or int(count.sum()) > 10_000_000:
            raise ValueError('TRN spatial index exceeds budget')
        # Match the old stable tie-break: single-cell triangles, then spanning triangles.
        single = np.flatnonzero(count == 1)
        wide = np.flatnonzero(count > 1)
        repeated = np.repeat(wide, count[wide])
        local = np.arange(len(repeated)) - np.repeat(np.cumsum(count[wide]) - count[wide], count[wide])
        ids = np.concatenate((single, repeated)).astype(np.int32)
        coords = lo[ids] - origin
        coords[len(single):, 0] += local // size[repeated, 1]
        coords[len(single):, 1] += local % size[repeated, 1]
        keys = coords[:, 0] * shape[1] + coords[:, 1]
        # With finer native bins, preserve the old 10 m single/spanning priority
        # for coincident faces of the same height and material class.
        if self.cell != 10.:
            coarse = (np.floor(lower/10.) != np.floor(upper/10.)).any(axis=1)
            order = np.lexsort((ids, coarse[ids], keys))
        else:
            order = np.argsort(keys, kind='stable')
        keys, ids = keys[order], ids[order]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(ids)]
        unique = keys[starts[:-1]]
        cells = coords[order[starts[:-1]]] + origin
        self._bins = {(int(x), int(z)): ids[a:b] for (x,z), a,b in zip(cells, starts, starts[1:])}
        self._lookup = origin, shape, unique, starts, ids, np.column_stack((lower, upper))
        return self._bins

    @classmethod
    def from_trn_bytes(cls, data: bytes) -> 'TrnRoadSource | None':
        items = entries(data)
        tris, nrms, kinds, raw_codes, walls, low_walls = [], [], [], [], [], []
        remaining = MAX_TRIANGLES
        for name, offset, size in items:
            if not name.startswith('qt_'):
                continue
            t, materials, material = _tile(memoryview(data)[offset:offset+size], remaining)
            remaining -= len(t)
            n, area = _normal(t)
            valid = area >= 1e-8
            keep = valid & (np.abs(n[:, 1]) > FLOOR_NY)
            if np.any(keep):
                t_f = t[keep]
                n_f = n[keep]
                n_f = np.where(n_f[:, 1:2] < 0.0, -n_f, n_f)
                c_f = np.asarray(materials)[material[keep]]
                tris.append(t_f)
                nrms.append(n_f)
                table = [KIND_ROAD if code in ROAD_CODES else KIND_KERB if code in KERB_CODES
                         else KIND_RUNOFF if code in RUNOFF_CODES else KIND_OFFTRACK for code in materials]
                kinds.append(np.asarray(table, dtype=np.uint8)[material[keep]])
                raw_codes.append(c_f)
            wall_sel = valid & (np.abs(n[:, 1]) <= FLOOR_NY) & ((t[:, :, 1].max(axis=1) - t[:, :, 1].min(axis=1)) >= 0.20)
            if np.any(wall_sel):
                walls.append(t[wall_sel])
            low = valid & ~keep & ~wall_sel
            if low.any():
                semantic = np.array([barrier_material(c) for c in materials])[material[low]]
                if semantic.any():
                    low_walls.append(t[low][semantic])
        w_arr = np.concatenate(walls, axis=0) if walls else np.zeros((0, 3, 3))
        low_arr = np.concatenate(low_walls) if low_walls else None
        if not tris:
            raise ValueError('No TRN floor faces')
        result = cls(
            np.concatenate(tris, axis=0),
            np.concatenate(nrms, axis=0),
            np.concatenate(kinds, axis=0),
            w_arr,
            codes=np.concatenate(raw_codes, axis=0),
            codes_normalized=True,
            cell=3.,
            low_barrier_tris=low_arr,
        )
        result.entry_count = len(items)
        result.face_count = MAX_TRIANGLES-remaining
        if result._road_fallback or not len(result.road_tris):
            raise ValueError('The measured calculation needs a classified road surface')
        return result

    def query_surface(
        self,
        xz: np.ndarray,
        ref_y: np.ndarray | None = None,
        window_y: float = 4.5,
        *,
        triangle_index: np.ndarray | None = None,
        unique_hit: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (y, upward_normals, kind, hit_mask) at (M, 2) world XZ coordinates.

        An optional int64 output buffer records the selected triangle or -1
        on a miss. Use that same witness to recover the exact material code.
        Never project a second time on a subset of triangles at a bridge.
        unique_hit marks a finite result with exactly one barycentric hit
        before any height, deck or material filtering.
        """
        pts = np.asarray(xz, dtype=np.float64)
        m = len(pts)
        if unique_hit is not None:
            if (not isinstance(unique_hit, np.ndarray) or unique_hit.shape != (m,)
                    or unique_hit.dtype != np.bool_ or not unique_hit.flags.writeable):
                raise ValueError('Expected a writable boolean unique_hit of shape (M,)')
            unique_hit.fill(False)
        if triangle_index is not None:
            if (not isinstance(triangle_index, np.ndarray) or triangle_index.shape != (m,)
                    or triangle_index.dtype != np.int64 or not triangle_index.flags.writeable):
                raise ValueError('Expected a writable int64 triangle_index of shape (M,)')
            triangle_index.fill(-1)
        ys = np.full(m, np.nan, dtype=np.float64)
        up = np.tile(np.array([0.0, 1.0, 0.0]), (m, 1))
        kinds = np.full(m, KIND_OFFTRACK, dtype=np.uint8)
        if m == 0 or len(self.t) == 0:
            return ys, up, kinds, np.zeros(m, dtype=bool)
        self._ensure_bins()
        origin, shape, keys, starts, ids, bounds = self._lookup
        ref = None if ref_y is None else np.broadcast_to(np.asarray(ref_y, dtype=np.float64), (m,))
        cells = np.floor(pts / self.cell).astype(np.int64) - origin
        key = cells[:, 0]*shape[1] + cells[:, 1]
        idx = np.minimum(np.searchsorted(keys, key), len(keys)-1)
        present = ((cells >= 0) & (cells < shape)).all(axis=1) & (keys[idx] == key)
        counts = np.where(present, starts[idx+1]-starts[idx], 0)
        # Limit the number of point/triangle pairs in a chunk (dense scenery and batch probes).
        ends = np.cumsum(counts)
        first = 0
        while first < m:
            last = max(first+1, int(np.searchsorted(ends, (ends[first-1] if first else 0)+200_000, side='right')))
            start = first
            first = last
            size = counts[start:last]
            grouped = (_surface_candidates(pts[start:last], idx[start:last], size, starts, ids, bounds)
                       if len(size) >= 16 else None)
            if grouped is not None:
                point, candidates = grouped
                if not len(point):
                    continue
                point += start
            else:
                point = np.repeat(np.arange(start, last), size)
                if not len(point):
                    continue
                rel = np.arange(len(point)) - np.repeat(size.cumsum()-size, size)
                candidates = ids[starts[idx[point]] + rel]
                x, z = pts[point, 0], pts[point, 1]
                x0, z0, x1, z1 = bounds[candidates].T
                tol = 2.e-6*np.maximum(x1-x0, z1-z0) + 1.e-10
                near = (x >= x0-tol) & (z >= z0-tol) & (x <= x1+tol) & (z <= z1+tol)
                if not near.any():
                    continue
                point, candidates = point[near], candidates[near]
            faces = self.t.take(candidates, axis=0) if self.t.flags.c_contiguous else self.t[candidates]
            a, b, c = faces.transpose(1, 0, 2)
            ux, uz, vx, vz = b[:,0]-a[:,0], b[:,2]-a[:,2], c[:,0]-a[:,0], c[:,2]-a[:,2]
            dx, dz = pts[point,0]-a[:,0], pts[point,1]-a[:,2]
            det = ux*vz - vx*uz
            with np.errstate(divide='ignore', invalid='ignore'):
                s = (dx*vz - dz*vx)/det
                t = (ux*dz - uz*dx)/det
                valid = (abs(det)>1.e-10) & (s>=-1.e-6) & (t>=-1.e-6) & (s+t<=1.+1.e-6)
            if not valid.any():
                continue
            y0 = a[valid,1]
            h = y0 + s[valid]*(b[valid,1]-y0) + t[valid]*(c[valid,1]-y0)
            point, candidates = point[valid], candidates[valid]
            # Group consecutive hits by query; the first equal score wins deterministically.
            cuts = np.r_[0, np.flatnonzero(point[1:] != point[:-1])+1]
            unique = point[cuts]
            if unique_hit is not None:
                unique_hit[unique] = np.diff(np.r_[cuts, len(point)]) == 1
            if len(point) == len(unique):
                best = cuts
            else:
                repeats = np.diff(np.r_[cuts, len(point)])
                score = h + self._bonus[candidates]
                seq = np.arange(len(point))
                if ref is not None:
                    dy = np.abs(h-ref[point])
                    dy[~np.isfinite(dy)] = np.inf
                    closest = np.minimum.reduceat(dy, cuts)
                    match = dy == np.repeat(closest, repeats)
                    deck = h[np.minimum.reduceat(np.where(match, seq, len(point)), cuts)]
                    deck = np.repeat(deck, repeats)
                    active = (h >= deck-.05) & (h <= deck+.50)
                    active &= (dy <= window_y) | np.repeat(closest > window_y, repeats)
                    score = np.where(active | ~np.isfinite(ref[point]), score, -np.inf)
                take = score == np.repeat(np.maximum.reduceat(score, cuts), repeats)
                best = np.minimum.reduceat(np.where(take, seq, len(point)), cuts)
            chosen = candidates[best]
            ys[unique] = h[best]
            up[unique] = self.normals[chosen]
            kinds[unique] = self.kinds[chosen]
            if triangle_index is not None:
                triangle_index[unique] = chosen
        hit = np.isfinite(ys)
        if unique_hit is not None:
            unique_hit &= hit
        if triangle_index is not None:
            triangle_index[~hit] = -1
        return ys, up, kinds, hit


def has_native_query(terrain):
    """Reuse probes only for explicitly declared types with the original method."""
    return (isinstance(terrain, TrnRoadSource)
            and vars(type(terrain)).get("supports_unique_hit") is True
            and getattr(terrain, "supports_unique_hit", False) is True
            and getattr(terrain.query_surface, "__func__", None) is TrnRoadSource.query_surface)


def load_road_source(source):
    """Accept classified measurements or a native TRN payload. Hosts resolve paths."""
    if source is None or hasattr(source, 'query_surface'):
        return source
    if isinstance(source, (bytes, bytearray, memoryview)):
        return TrnRoadSource.from_trn_bytes(bytes(source))
    # Let diagnostics distinguish an absent input from a malformed payload.
    from pathlib import Path
    if isinstance(source, (str, Path)) and not Path(source).is_file():
        return None
    raise ValueError("Provide TRN bytes or a classified terrain source")
