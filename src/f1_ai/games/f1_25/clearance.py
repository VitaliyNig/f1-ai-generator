"""Sample authored tyre envelopes, full TRN support and oriented body clearance.

The static body uses one reserve. Wheel grids sample typed surfaces at
the authored centres. The optional ray backend is loaded on first use.
"""

import numpy as np
from scipy.spatial import cKDTree

CLEARANCE = 0.30
FRONT_LENGTH = 3.15
REAR_LENGTH = 2.55
BODY_HALF_WIDTH = 1.01
FLOOR_SEAM_TOLERANCE = 0.03
HARD_ROAD_CODES = ('SDT+', 'RMBL', 'RMBO', 'RMBC', 'MKNG', 'BUMP', 'PDT+')
PIT_HARD_ROAD_CODES = (*HARD_ROAD_CODES, 'CON+')


NON_WALL_CODES = (
    'SIGN',
    '0x00000000',
    'SDT+',
    'DDT+',
    'RMBL',
    'RMBC',
    'RMBO',
    'CON+',
    'COB+',
    'MKNG',
    'BUMP',
    'DDTC',
    'DTAC',
    'PDT+',
    'SDTE',
    'GRS+',
    'ASTR',
    'HDG+',
    'DRT+',
)


def body_offsets(reserve=True):
    """Declared rectangle over all 36 native hulls; not a collision solver.

    Native hull union is X +/-1.001, Z -2.536..3.144. The separate
    horizontal .30 m safety reserve is applied exactly once here.
    """
    margin = CLEARANCE if reserve else 0.0
    return np.array(
        [
            (x, z)
            for x in (-BODY_HALF_WIDTH - margin, 0, BODY_HALF_WIDTH + margin)
            for z in np.linspace(-REAR_LENGTH - margin, FRONT_LENGTH + margin, 5)
        ]
    )


def _paved_body_side(terrain, allowed, points, body, support, ok, centre_y, centre_ok, raw_codes=None):
    """Fill only one outer column of missing Main floor probes on verified paving.

    The ordinary footprint comes from the road-only Embree mesh. Check its
    witnesses against the winning triangles of the complete TRN, including
    the centre between the five longitudinal rows. Never infer a new seam.
    """
    hard = ok.reshape(len(points), 3, 5)
    complete = hard.all(axis=2)
    poses = np.flatnonzero(allowed & centre_ok & complete[:, 1] & (complete[:, 0] ^ complete[:, 2]))
    if not len(poses):
        return 0
    from . import edge_support
    from . import terrain as trn

    if not edge_support.available(terrain):
        return 0
    xyz = np.concatenate((body[poses], points[poses, None]), axis=1).reshape(-1, 3)
    ids = np.full(len(xyz), -1, dtype=np.int64)
    y, up, kind, hit = terrain.query_surface(xyz[:, [0, 2]], ref_y=xyz[:, 1], window_y=1.0, triangle_index=ids)
    valid = (
        hit
        & (ids >= 0)
        & (ids < len(terrain.codes))
        & np.isfinite(up).all(axis=1)
        & (up[:, 1] > 0.5)
        & (np.abs(y - xyz[:, 1]) < 1.0)
    )
    code = terrain.codes[np.where(valid, ids, 0)]
    road = (kind == trn.KIND_ROAD) & np.isin(code, edge_support.ROAD)
    kerb = (kind == trn.KIND_KERB) & np.isin(code, edge_support.KERB)
    edge = (kind == trn.KIND_RUNOFF) & np.isin(code, edge_support.PAVED)
    # A filtered mesh can see through a different deck or an obstacle.
    # Require direct agreement for every existing support, including the
    # actual car centre. Only an exact paved hit can restore a missing ray.
    y = y.reshape(-1, 16)
    prior = np.column_stack((support.reshape(-1, 15)[poses], centre_y[poses]))
    known = np.column_stack((hard[poses].reshape(-1, 15), centre_ok[poses]))
    same = np.where(known, np.abs(y - prior) <= FLOOR_SEAM_TOLERANCE, edge.reshape(-1, 16))
    accept = (valid & (road | kerb | edge)).reshape(-1, 16).all(1) & same.all(1)
    if raw_codes is not None:
        # Even a failed hard-material test is a real top hit. It must
        # describe the same deck and material in the unfiltered TRN.
        accept &= (np.abs(y - prior) <= FLOOR_SEAM_TOLERANCE).all(axis=1)
        accept &= (raw_codes[poses] == code.reshape(-1, 16)).all(axis=1)
    outer = np.where(complete[poses, 0], 2, 0)
    row = np.arange(len(poses))
    paved = edge.reshape(-1, 16)
    # Each longitudinal station has its own opposite SDT+/MKNG witness.
    accept &= ~paved[:, 5:10].any(1) & ~paved[:, 15]
    accept &= road.reshape(-1, 16)[:, :15].reshape(-1, 3, 5)[row, 2 - outer].all(1)
    i, j = np.nonzero(accept[:, None] & paved[:, :15].reshape(-1, 3, 5)[row, outer])
    if not len(i):
        return 0
    out, ref = 5 * outer[i] + j, 5 * (2 - outer[i]) + j
    xyz = xyz.reshape(-1, 16, 3)
    normal = up.reshape(-1, 16, 3)[i, ref]
    # paved_edge queries at the opposite road plane. The raw body query,
    # referenced to car height, must not have selected another paved deck.
    delta = xyz[i, out] - xyz[i, ref]
    delta[:, 1] = y[i, out] - y[i, ref]
    continuous = np.abs(np.einsum('ij,ij->i', delta, normal)) <= edge_support.MAX_HEIGHT_M
    continuous &= edge_support.paved_edge(
        terrain, xyz[i, out][:, [0, 2]], xyz[i, ref][:, [0, 2]], y[i, ref], normal
    )
    accept[i[~continuous]] = False
    # Keep all original heights so the wall-test interval can only expand.
    i, j = np.nonzero(accept[:, None] & ~known[:, :15])
    support.reshape(-1, 15)[poses[i], j] = y[i, j]
    ok.reshape(-1, 15)[poses[i], j] = True
    return int(accept.sum())


def _pavement_hits(mask, local, half, floor, plane, valid, paved, advance):
    """Filter only a proven continuation of the local floor under this box."""
    from .pit_pavement import raised_hits
    selected = mask & valid & paved
    if selected.any():
        coeff = plane[selected].copy()
        coeff[:, 2] += coeff[:, 1] * advance
        mask[selected] = raised_hits(local[selected], half[selected], floor[selected], coeff,
                                     FLOOR_SEAM_TOLERANCE, Surface._triangle_box)


class Surface:
    """Geometry-only queries shared by static pit and racing-line checks."""

    @classmethod
    def from_triangles(cls, triangles, codes, *, pit=False):
        tri = np.asarray(triangles, float)
        codes = np.asarray(codes)
        if tri.shape != (len(codes), 3, 3) or codes.ndim != 1 or not np.isfinite(tri).all():
            raise ValueError('Invalid collision triangle table')
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ny = n[:, 1] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
        wallmask = (abs(ny) <= 0.5) & ~np.isin(codes, NON_WALL_CODES)
        obj = cls.__new__(cls)
        obj.wall_triangles = tri[wallmask].astype('f4')
        obj.ground_triangles = tri[ny > 0.5].astype('f4')
        obj.ground_codes = codes[ny > 0.5]
        if not len(obj.ground_codes):
            raise ValueError('No upward TRN support faces')
        if pit:
            from .pit_pavement import connected_pavement
            obj.pit_paved = connected_pavement(obj.ground_triangles, obj.ground_codes, PIT_HARD_ROAD_CODES)
        return obj

    def _hard_codes(self, *, pit=False):
        # PIT already includes concrete. Testing the whole mesh here cannot
        # change that answer and used to scan it twice per tracking pose.
        if pit:
            return PIT_HARD_ROAD_CODES
        base = HARD_ROAD_CODES
        if (
            hasattr(self, 'ground_codes')
            and not np.isin(self.ground_codes, base).any()
            and np.isin(self.ground_codes, PIT_HARD_ROAD_CODES).any()
        ):
            return PIT_HARD_ROAD_CODES
        return base

    @staticmethod
    def trace(scene, origins, directions):
        r = scene.run(
            np.ascontiguousarray(origins, np.float32), np.ascontiguousarray(directions, np.float32), output=1
        )
        return np.where(r['geomID'] < 0, np.inf, r['tfar'])

    def height(self, points):
        p = np.asarray(points).reshape(-1, 3)
        o = p + [0, 1.25, 0]
        directions = np.broadcast_to([0.0, -1, 0], o.shape)
        distance = self.trace(self.floor, o, directions)
        y = o[:, 1] - distance
        ok = np.isfinite(y) & (abs(y - p[:, 1]) < 1.0)
        # Source road/kerb meshes have centimetre seams. Bound the horizontal
        # tolerance explicitly; never search metres away for a different deck.
        missing = np.where(~ok)[0]
        for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            if not len(missing):
                break
            delta = np.array([dx, 0, dz], float)
            delta *= FLOOR_SEAM_TOLERANCE / np.linalg.norm(delta)
            yy = o[missing, 1] - self.trace(self.floor, o[missing] + delta, directions[missing])
            good = np.isfinite(yy) & (abs(yy - p[missing, 1]) < 1.0)
            y[missing[good]] = yy[good]
            ok[missing[good]] = True
            missing = missing[~good]
        return y, ok

    def _ground_hit_raw(self, points, *, pavement=None):
        if not hasattr(self, '_ground_scene'):
            from embreex import rtcore_scene
            from embreex.mesh_construction import TriangleMesh

            triangles = np.asarray(self.ground_triangles, np.float32)
            if triangles.shape != (len(self.ground_codes), 3, 3):
                raise ValueError('Invalid native ground identity')
            self._ground_scene = rtcore_scene.EmbreeScene()
            if len(triangles):
                TriangleMesh(self._ground_scene, triangles)
        p = np.asarray(points, float).reshape(-1, 3)
        ys = np.full(len(p), np.nan)
        codes = np.full(len(p), '', object)
        valid = np.zeros(len(p), bool)
        missing = np.ones(len(p), bool)
        if not len(self.ground_codes):
            return ys, codes, valid, missing
        for a in range(0, len(p), 65536):
            b = min(a + 65536, len(p))
            origin = np.asarray(p[a:b] + [0, 1.25, 0], np.float32)
            r = self._ground_scene.run(
                origin, np.broadcast_to(np.array([0.0, -1, 0], np.float32), origin.shape).copy(), output=1
            )
            hit = (r['geomID'] >= 0) & (r['primID'] >= 0) & (r['primID'] < len(self.ground_codes))
            missing[a:b] = ~hit
            y = origin[:, 1] - r['tfar']
            hit &= np.isfinite(y) & (abs(y - p[a:b, 1]) < 1.0)
            ix = np.flatnonzero(hit) + a
            ys[ix] = y[hit]
            codes[ix] = np.asarray(self.ground_codes)[r['primID'][hit]]
            valid[ix] = True
            if pavement is not None:
                pavement[ix] = self.pit_paved[r['primID'][hit]]
        return ys, codes, valid, missing

    def ground_hit(self, points, *, return_details=False, infer_seams=True, hard_codes=None, pavement=None):
        """Highest hit; infer only a missing microscopic surrounded-hard seam.

        Existing material/height hits are never replaced. All eight raw hits on
        a 2 mm ring must be HARD and span at most 5 mm vertically. This bounded
        inference is not a measured contact patch or proof of continuous paving.
        """
        p = np.asarray(points, float).reshape(-1, 3)
        if pavement is None:
            y, c, v, missing = self._ground_hit_raw(p)
        else:
            pavement.fill(False)
            y, c, v, missing = self._ground_hit_raw(p, pavement=pavement)
        inferred = np.zeros(len(p), bool)
        ix = np.flatnonzero(missing) if infer_seams else np.empty(0, int)
        if len(ix):
            codes_ok = self._hard_codes(pit=True) if hard_codes is None else hard_codes
            angles = np.arange(8) * np.pi / 4
            delta = np.column_stack([np.cos(angles), np.zeros(8), np.sin(angles)]) * 0.002
            yy, cc, vv, _ = self._ground_hit_raw(p[ix, None] + delta[None])
            yy, cc, vv = yy.reshape(-1, 8), cc.reshape(-1, 8), vv.reshape(-1, 8)
            accept = (vv & np.isin(cc, codes_ok)).all(1) & (np.ptp(yy, axis=1) <= 0.005)
            selected = ix[accept]
            # Keep a witnessed HARD identity; mixed SDT+/RMBL remains recorded
            # as inferred rather than claiming an exact source material there.
            y[selected] = np.mean(yy[accept], axis=1)
            c[selected] = cc[accept, 0]
            v[selected] = True
            inferred[selected] = True
        detail = dict(
            inferred_hard_seam_samples=int(inferred.sum()),
            raw_missing_samples=int(missing.sum()),
            seam_radius_m=0.002,
            seam_max_height_span_m=0.005,
        )
        return (y, c, v, detail) if return_details else (y, c, v)

    def wheel_support(
        self, points, tangent, profiles, *, policy='PAVED', grass_edge=0.15, max_step=0.05, sample_step=0.10,
        unresolved=None, centre_not_paved=None
    ):
        """Sample full authored tyre projections; allow at most one GRS+ patch.

        A grass sample needs an actual nearby hard-road hit on the same deck.
        No interpolation, lower hidden floor, unknown code or void is accepted.
        """
        if policy not in ('PAVED', 'ONE_WHEEL') or not (
            0 < grass_edge <= 0.20 and 0 < max_step <= 0.10 and 0 < sample_step <= 0.10
        ):
            raise ValueError('Invalid PIT wheel-support policy')
        points = np.asarray(points, float)
        tangent = np.asarray(tangent, float).copy()
        tangent[:, 1] = 0
        if (
            not np.isfinite(points).all()
            or not np.isfinite(tangent).all()
            or np.any(np.linalg.norm(tangent, axis=1) < 1e-8)
        ):
            raise ValueError('Invalid wheel-support pose')
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        right = np.cross(tangent, [0, 1, 0])
        unique = {}
        for profile in profiles:
            wheels = profile['wheels']
            if len(wheels) != 4:
                raise ValueError('Wheel-support profile needs four wheels')
            key = tuple(tuple(w[k] for k in ('x', 'z', 'half_width', 'half_length')) for w in wheels)
            if not np.isfinite(key).all():
                raise ValueError('Invalid native wheel geometry')
            unique[key] = wheels
        if not unique:
            raise ValueError('No native wheel-support profiles')
        pit_codes = self._hard_codes(pit=True)
        good = np.ones(len(points), bool)
        bad_material = np.zeros(len(points), bool)
        bad_step = bad_material.copy()
        bad_edge = bad_material.copy()
        grass_used = bad_material.copy()
        sample_count = 0
        inferred_count = 0
        paved_count = 0
        bank_count = 0
        check_paving = hasattr(self, "pit_paved")
        for wheels in unique.values():
            for a in range(0, len(points), 512):
                b = min(a + 512, len(points))
                p = points[a:b]
                f = tangent[a:b]
                r = right[a:b]
                wheel_hard = []
                wheel_valid = []
                grass_data = []
                for wheel in wheels:
                    half = np.array([wheel['half_width'], wheel['half_length']], float)
                    if not np.isfinite(half).all() or np.any(half <= 0):
                        raise ValueError('Invalid tyre support dimensions')
                    axes = [np.linspace(-v, v, 2 * max(1, int(np.ceil(v / sample_step))) + 1) for v in half]
                    nx, nz = len(axes[0]), len(axes[1])
                    sx = float(axes[0][1] - axes[0][0]) if nx > 1 else 1.0
                    sz = float(axes[1][1] - axes[1][0]) if nz > 1 else 1.0
                    offsets = np.array([(x + wheel['x'], z + wheel['z']) for x in axes[0] for z in axes[1]])
                    positions = (
                        p[:, None] + r[:, None] * offsets[None, :, 0, None] + f[:, None] * offsets[None, :, 1, None]
                    )
                    shape = (len(p), len(offsets))
                    paving = np.empty(len(p) * len(offsets), bool) if check_paving else None
                    y, c, v, ground_detail = self.ground_hit(
                        positions, return_details=True, hard_codes=pit_codes, pavement=paving
                    )
                    inferred_count += ground_detail['inferred_hard_seam_samples']
                    y, c, v = y.reshape(shape), c.reshape(shape), v.reshape(shape)
                    if unresolved is not None:
                        unresolved[a:b] |= ~v.all(1)
                    hard = v & np.isin(c, pit_codes)
                    if paving is not None:
                        hard |= v & paving.reshape(shape)
                        paved_count += int(paving.sum())
                    if centre_not_paved is not None:
                        # Both grid dimensions are odd. This is the authored
                        # wheel centre, with the same seam policy as every ray.
                        centre_not_paved[a:b] |= ~hard[:, (nx // 2) * nz + nz // 2]
                    grass = v & (c == 'GRS+')
                    accepted = (hard | grass).all(1)
                    # Detrend smooth longitudinal grade / banking (clamped <= 16%) so hilly pit lanes
                    # do not trip max_step, while still rejecting any sharp >= max_step drop or curb.
                    max_grade = 0.16
                    local_xy = offsets - np.array([wheel['x'], wheel['z']], float)
                    pinv = np.linalg.pinv(np.column_stack([local_xy[:, 0], local_xy[:, 1], np.ones(len(offsets))]))
                    coef = np.where(v, y, 0.0) @ pinv.T
                    gmag = np.hypot(coef[:, 0], coef[:, 1])
                    gscale = np.minimum(1.0, max_grade / np.maximum(gmag, 1e-12))
                    y_flat = (
                        y
                        - (coef[:, 0] * gscale)[:, None] * local_xy[None, :, 0]
                        - (coef[:, 1] * gscale)[:, None] * local_xy[None, :, 1]
                    )
                    step = np.max(np.where(v, y_flat, -np.inf), axis=1) - np.min(
                        np.where(v, y_flat, np.inf), axis=1
                    )
                    yg, vg = y.reshape(len(p), nx, nz), v.reshape(len(p), nx, nz)
                    adj_x = np.where(
                        vg[:, 1:, :] & vg[:, :-1, :], np.abs(yg[:, 1:, :] - yg[:, :-1, :]) - max_grade * sx, 0.0
                    )
                    adj_z = np.where(
                        vg[:, :, 1:] & vg[:, :, :-1], np.abs(yg[:, :, 1:] - yg[:, :, :-1]) - max_grade * sz, 0.0
                    )
                    adj_excess = np.maximum(adj_x.max(axis=(1, 2)), adj_z.max(axis=(1, 2)))
                    adjacent = adj_excess <= max_step * 0.65 + 1e-6
                    stable = v.all(1) & (step <= max_step + 1e-6) & adjacent
                    if check_paving:
                        # Keep the absolute adjacent-step guard on every bank.
                        rows = np.flatnonzero(~stable & hard.all(1) & adjacent & (np.abs(coef[:, 0]) > max_grade))
                        if len(rows):
                            from .pit_pavement import follows_bank
                            stable[rows] = follows_bank(self, p[rows], r[rows], f[rows], body_offsets(False),
                                                        positions[rows], FLOOR_SEAM_TOLERANCE, max_step)
                            bank_count += int(stable[rows].sum())
                    wheel_hard.append(hard.all(1))
                    wheel_valid.append(accepted & stable)
                    grass_data.append((positions, y, grass))
                    bad_material[a:b] |= ~accepted
                    bad_step[a:b] |= ~stable
                    sample_count += positions.shape[0] * positions.shape[1]
                hard_count = np.stack(wheel_hard).sum(0)
                valid = np.stack(wheel_valid).all(0)
                allowed = valid & (hard_count == 4 if policy == 'PAVED' else hard_count >= 3)
                if policy == 'ONE_WHEEL':
                    for positions, y, grass in grass_data:
                        bi, si = np.where(grass & allowed[:, None])
                        if not len(bi):
                            continue
                        q = positions[bi, si]
                        witness = np.zeros(len(q), bool)
                        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                            delta = np.array([dx, 0, dz], float)
                            delta *= grass_edge / np.linalg.norm(delta)
                            yy, cc, vv = self.ground_hit(q + delta, infer_seams=False)
                            witness |= vv & np.isin(cc, pit_codes) & (abs(yy - y[bi, si]) <= max_step + 1e-6)
                        failed = np.unique(bi[~witness])
                        allowed[failed] = False
                        bad_edge[a + failed] = True
                    grass_used[a:b] |= allowed & (hard_count == 3)
                good[a:b] &= allowed
        return good, dict(
            policy=policy,
            profiles=len(profiles),
            geometry_profiles=len(unique),
            bad=int((~good).sum()),
            bad_material=int(bad_material.sum()),
            bad_height=int(bad_step.sum()),
            bad_grass_edge=int(bad_edge.sum()),
            one_wheel_grass=int((grass_used & good).sum()),
            sample_step_m=sample_step,
            grass_edge_m=grass_edge,
            max_step_m=max_step,
            ground_samples=sample_count,
            connected_paving_samples=paved_count,
            banked_wheel_grids=bank_count,
            inferred_hard_seam_samples=inferred_count,
            inferred_count_scope='Evaluated wheel-grid samples, including repeats across poses/wheels/unique geometry profiles; not unique physical locations.',
            scope='Finite full-tyre-projection grid at authored nominal wheel positions; bounded missing-only seam inference, not measured contact patches.',
        )

    @staticmethod
    def _triangle_box(tri, half):
        """Exact separating-axis test, including thin/degenerate wall faces."""
        edges = np.roll(tri, -1, axis=1) - tri
        axes = np.concatenate(
            [
                np.broadcast_to(np.eye(3), (len(tri), 3, 3)),
                np.cross(edges[:, 0], edges[:, 1])[:, None],
                np.cross(edges[:, :, None], np.eye(3)[None, None]).reshape(-1, 9, 3),
            ],
            axis=1,
        )
        projected = np.einsum('nvc,nac->nva', tri, axes)
        radius = np.abs(axes) @ half if np.ndim(half) == 1 else np.einsum('nac,nc->na', np.abs(axes), half)
        return ((projected.min(1) <= radius + 1e-7) & (projected.max(1) >= -radius - 1e-7)).all(1)

    def _body_walls(self, points, right, tangent, floor_y, floor_top, *, core_hits=None, road=None):
        # Size-binned BVHs avoid testing each body against the complete track.
        # Triangles are indexed by their XZ enclosing circle, never just centroid.
        if not hasattr(self, '_body_wall_index'):
            triangles = np.asarray(self.wall_triangles, float)
            centres = triangles[:, :, [0, 2]].mean(1)
            radii = np.linalg.norm(triangles[:, :, [0, 2]] - centres[:, None], axis=2).max(1)
            bins = np.ceil(np.log2(np.maximum(radii, 1.0))).astype(int)
            self._body_wall_index = [
                (cKDTree(centres[bins == b]), np.flatnonzero(bins == b), 2.0**b) for b in np.unique(bins)
            ]
        width = BODY_HALF_WIDTH + CLEARANCE
        front = FRONT_LENGTH + CLEARANCE
        rear = REAR_LENGTH + CLEARANCE
        radius = np.hypot(width, max(front, rear))
        wall = np.zeros(len(points), bool)
        low = wall.copy()
        for start in range(0, len(points), 256):
            stop = min(start + 256, len(points))
            pairs = []
            for tree, ids, bound in self._body_wall_index:
                centres = points[start:stop][:, [0, 2]]
                counts = tree.query_ball_point(centres, radius + bound, return_length=True)
                if counts.sum() + sum(len(row[0]) for row in pairs) > 200_000:
                    raise ValueError('Excessive wall density in PIT body check')
                if counts.sum():
                    neighbors = tree.query_ball_point(centres, radius + bound)
                    pairs.append(
                        (np.repeat(np.arange(start, stop), counts), ids[np.concatenate(neighbors).astype(int)])
                    )
            if not pairs:
                continue
            ix = np.concatenate([p[0] for p in pairs])
            ti = np.concatenate([p[1] for p in pairs])
            span = np.maximum(floor_top[ix] - floor_y[ix], 0.0)
            half = np.column_stack(
                [np.full(len(ix), width), 0.575 + span / 2, np.full(len(ix), (front + rear) / 2)]
            )
            delta = self.wall_triangles[ti] - points[ix, None]
            local = np.stack(
                [
                    np.einsum('nvc,nc->nv', delta, right[ix]),
                    self.wall_triangles[ti, :, 1] - floor_y[ix, None] - 0.625 - span[:, None] / 2,
                    np.einsum('nvc,nc->nv', delta, tangent[ix]) - (front - rear) / 2,
                ],
                axis=2,
            )
            # Cheap box-axis broadphase before the full triangle/box SAT.
            keep = ((local.min(1) <= half) & (local.max(1) >= -half)).all(1)
            ti = ti[keep]
            local = local[keep]
            ix = ix[keep]
            half = half[keep]
            span = span[keep]
            if not len(ix):
                continue
            hit = self._triangle_box(local, half)
            if road is not None and hit.any():
                plane, valid = road
                floor = floor_y[ix] + 0.625 + span / 2
                advance = (front - rear) / 2
                _pavement_hits(hit, local, half, floor, plane[ix], valid[ix], self.pit_paved[ti], advance)
            wall[ix[hit]] = True
            if core_hits is not None and hit.any():
                # Same centre, height and faces. The horizontal reserve is
                # symmetric, so the smaller box is a subset of every SAT test.
                inner = half[hit].copy()
                inner[:, 0] = BODY_HALF_WIDTH
                inner[:, 2] = (FRONT_LENGTH + REAR_LENGTH) / 2
                core = self._triangle_box(local[hit], inner)
                if road is not None:
                    rows = ix[hit]
                    _pavement_hits(core, local[hit], inner, floor[hit], plane[rows], valid[rows],
                                   self.pit_paved[ti[hit]], advance)
                core_hits[ix[hit][core]] = True
            near = local[hit].copy()
            near[:, :, 1] += 0.425
            lowhalf = half[hit].copy()
            lowhalf[:, 1] = 0.15 + span[hit] / 2
            low[ix[hit][self._triangle_box(near, lowhalf)]] = True
        return wall, low

    def body(self, points, tangent, *, allow_wing_overhang=False, edge_terrain=None, edge_allowed=None,
             failures=None, core_hits=None):
        """Native-bounds safety rectangle, floor probes and continuous wall test.

        Triangle/box SAT clips source walls to floor+.05..1.20 and the full
        footprint. It catches small rails between the former sparse rays.
        The measured centre floor anchors Y, never the rail's own top.
        """
        points = np.asarray(points, float)
        tangent = np.asarray(tangent).copy()
        tangent[:, 1] = 0
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        right = np.cross(tangent, [0, 1, 0])
        probes = body_offsets(False)
        body = (
            points[:, None]
            + right[:, None] * probes[None, :, 0, None]
            + tangent[:, None] * probes[None, :, 1, None]
        )
        raw_codes = None
        if allow_wing_overhang:
            pit_codes = self._hard_codes(pit=True)
            support, _, ok = self.ground_hit(body, infer_seams=True, hard_codes=pit_codes)
            centre_y, _, centre_ok = self.ground_hit(points, infer_seams=True, hard_codes=pit_codes)
        elif hasattr(self, 'ground_codes'):
            main_codes = self._hard_codes(pit=False)
            support, code, ok = self.ground_hit(body, infer_seams=False)
            ok &= np.isin(code, main_codes)
            centre_y, centre_code, centre_ok = self.ground_hit(points, infer_seams=False)
            centre_ok &= np.isin(centre_code, main_codes)
            if edge_terrain is not None:
                ok &= code != 'BUMP'
                centre_ok &= centre_code != 'BUMP'
                raw_codes = np.column_stack((code.reshape(-1, 15), centre_code))
        else:
            support, ok = self.height(body)
            centre_y, centre_ok = self.height(points)
        edge_stats = {}
        if edge_terrain is not None and edge_allowed is not None and not allow_wing_overhang:
            edge_stats['paved_edge_bodies'] = _paved_body_side(
                edge_terrain, edge_allowed, points, body, support, ok, centre_y, centre_ok, raw_codes
            )
        floor = ok.reshape(len(points), -1).all(1)
        # A narrow rail top under the centre cannot lift all collision checks.
        # Enclose the measured support-height range instead of treating that
        # isolated highest hit as the floor for the complete rigid body.
        support = support.reshape(len(points), -1)
        valid = ok.reshape(len(points), -1)
        low = np.min(np.where(valid, support, np.inf), axis=1)
        high = np.max(np.where(valid, support, -np.inf), axis=1)
        low = np.where(np.isfinite(low), low, points[:, 1])
        high = np.where(np.isfinite(high), high, points[:, 1])
        low = np.minimum(low, np.where(centre_ok, centre_y, low))
        high = np.maximum(high, np.where(centre_ok, centre_y, high))
        wall, low_wall = self._body_walls(points, right, tangent, low, high, core_hits=core_hits)
        if allow_wing_overhang:
            # An upward unknown rail cap is not harmless supporting ground.
            # Test it continuously too, including caps between tyre samples.
            if not hasattr(self, '_pit_raised_obstacles'):
                extra = Surface.__new__(Surface)
                mask = ~np.isin(self.ground_codes, (*self._hard_codes(pit=True), 'GRS+'))
                extra.wall_triangles = np.asarray(self.ground_triangles)[mask]
                if hasattr(self, "pit_paved"):
                    extra.pit_paved = self.pit_paved[mask]
                self._pit_raised_obstacles = extra
            road = None
            if hasattr(self, "pit_paved"):
                from .pit_pavement import road_planes
                road = road_planes(probes, support, centre_y, floor & centre_ok, FLOOR_SEAM_TOLERANCE)
            extra, extra_low = self._pit_raised_obstacles._body_walls(
                points, right, tangent, low, high, core_hits=core_hits, road=road
            )
            wall |= extra
            low_wall |= extra_low
        floor &= centre_ok
        if failures is not None:
            failures.update(floor=~floor, wall=wall)
        return floor & ~wall, dict(
            floor_bad=int((~floor).sum()), wall_bad=int(wall.sum()), low_wall_bad=int(low_wall.sum()), **edge_stats
        )
