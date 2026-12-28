"""Local Main-line edge support. No change to TRN material classes or the cut rules.

A paved apron may support the OUTER tyre only. A complete road-to-apron
section, the opposite tyre and the selected deck must all agree. This says
nothing about permission to leave the track. W, R/T, walls, the contact
audit, branch locks and the body envelope are separate constraints.
"""
from __future__ import annotations

import copy
import math

import numpy as np
from . import terrain as TR

ROAD = ('SDT+', 'MKNG')
KERB = ('RMBL', 'RMBO', 'RMBC')
PAVED = ('DDT+', 'CON+')
MAX_HEIGHT_M = .04
DECK_WINDOW_M = 0.85
MAX_KERB_SEAM_M = .035
MAX_KERB_SEAM_STEP_M = .015
_COS_FLAT = math.cos(math.radians(8.))
_COS_BEVEL = math.cos(math.radians(22.))


def available(terrain):
    return (isinstance(terrain, TR.TrnRoadSource) and not terrain._road_fallback
            and terrain.codes is not None and terrain.codes.shape == (len(terrain.t),)
            and len(terrain.t) > 0)


def for_main(terrain):
    """Enable explicit paired support for one Main solve without changing a shared TRN."""
    if not available(terrain) or enabled(terrain):
        return terrain
    terrain._ensure_bins()
    scoped = copy.copy(terrain)
    scoped._main_edge_support = True
    return scoped


def enabled(terrain):
    return getattr(terrain, '_main_edge_support', False) is True and available(terrain)


def _faces(index, minimum, maximum, cell, bounds=None, *, first_id=0):
    """Enumerate XZ segment / triangle candidate pairs using the TRN bins."""
    lo, hi = np.floor(minimum / cell).astype(int), np.floor(maximum / cell).astype(int)
    if not len(lo):
        return np.empty(0, int), np.empty(0, int)
    tiles = np.column_stack((lo, hi))
    order = np.lexsort(tiles.T[::-1])
    sorted_tiles = tiles[order]
    cuts = np.flatnonzero((sorted_tiles[1:] != sorted_tiles[:-1]).any(axis=1))+1
    groups = np.split(order, cuts)
    tiles = sorted_tiles[np.r_[0, cuts]]
    rows, faces = [], []
    for (x, z, end_x, end_z), group in zip(tiles, groups):
        nearby = [index[i, j] for i in range(x, end_x+1) for j in range(z, end_z+1)
                  if (i, j) in index]
        if nearby:
            ids = nearby[0] if len(nearby) == 1 else np.unique(np.concatenate(nearby))
            if first_id:
                ids = ids[ids >= first_id]
                if not len(ids):
                    continue
            if bounds is None:
                rows.append(np.repeat(group, len(ids)))
                faces.append(np.tile(ids, len(group)))
            else:
                # Reject disjoint boxes before expanding a dense TRN tile
                # into thousands of repeated row/triangle pairs.
                x0, z0, x1, z1 = bounds[ids].T
                lo_x, lo_z = minimum[group].T
                hi_x, hi_z = maximum[group].T
                which, candidate = np.nonzero(
                    (x1 >= lo_x[:,None]) & (x0 <= hi_x[:,None])
                    & (z1 >= lo_z[:,None]) & (z0 <= hi_z[:,None]))
                rows.append(group[which])
                faces.append(ids[candidate])
    if not rows:
        return np.empty(0, int), np.empty(0, int)
    return np.concatenate(rows), np.concatenate(faces)


def _barrier(terrain, start, end, y0, y1):
    """Veto any nearby barrier AABB on this deck. The full body test still runs."""
    from .kerb_passage import _hazards
    out = np.zeros(len(start), bool)
    _, nkerbs, bins, lo, hi = _hazards(terrain)
    if nkerbs == len(lo):
        return out
    lower, upper = np.minimum(start, end)-.12, np.maximum(start, end)+.12
    row, face = _faces(bins, lower, upper, terrain.cell, first_id=nkerbs)
    if len(row):
        near = ((hi[face, 0] >= lower[row, 0]) & (lo[face, 0] <= upper[row, 0])
                & (hi[face, 2] >= lower[row, 1]) & (lo[face, 2] <= upper[row, 1])
                & (hi[face, 1] >= np.minimum(y0, y1)[row]-.08)
                & (lo[face, 1] <= np.maximum(y0, y1)[row]+1.10))
        out[row[near]] = True
    return out


def _sections(terrain, start, end, y, up):
    """Clip the complete segment against projected triangles in barycentric space.

    No fixed transverse sampling pitch. A narrow uncovered gap, a superposed
    patch of grass or a steep kerb fails even between the two wheel probes.
    Ignore other decks without ever using them to fill a gap on this deck.
    """
    good = np.zeros(len(y), bool)
    low, high = np.minimum(start, end), np.maximum(start, end)
    bins = terrain._ensure_bins()
    bounds = None if terrain._lookup is None else terrain._lookup[-1]
    row, face = _faces(bins, low, high, terrain.cell, bounds)
    if not len(row):
        return good
    a, b, c = terrain.t[face].transpose(1, 0, 2)
    ux, uz = b[:,0]-a[:,0], b[:,2]-a[:,2]
    vx, vz = c[:,0]-a[:,0], c[:,2]-a[:,2]
    det = ux*vz-uz*vx

    def weights(xz):
        dx, dz = xz[row, 0]-a[:, 0], xz[row, 1]-a[:, 2]
        s = (dx*vz-dz*vx)/det
        t = (ux*dz-uz*dx)/det
        return np.stack((1.-s-t, s, t))

    with np.errstate(divide='ignore', invalid='ignore'):
        w = weights(start)
        delta = weights(end)-w
        ratio = -w/delta
        entry = np.maximum(0., np.max(np.where(delta > 1.e-13, ratio, -np.inf), axis=0))
        leave = np.minimum(1., np.min(np.where(delta < -1.e-13, ratio, np.inf), axis=0))
    crosses = ((abs(det) > 1.e-10) & (leave-entry > 1.e-10)
               & ~((abs(delta) <= 1.e-13) & (w < -1.e-10)).any(axis=0))
    if not crosses.any():
        return good
    row, face = row[crosses], face[crosses]
    entry, leave = entry[crosses], leave[crosses]
    normals = up[row]
    heights = terrain.t[face, :, 1]
    h = (np.einsum('ij,ij->i', heights, w[:,crosses].T)-y[row])*normals[:, 1]
    dh = (np.einsum('ij,ij->i', heights, delta[:,crosses].T)*normals[:, 1]
          + np.einsum('ij,ij->i', (end-start)[row], normals[:, [0, 2]]))
    d0, d1 = h+dh*entry, h+dh*leave
    same = (np.maximum(d0, d1) >= -.12) & (np.minimum(d0, d1) <= 1.10)
    step = np.maximum(abs(d0), abs(d1))
    alignment = np.einsum('ij,ij->i', terrain.normals[face], normals)
    # A 5 cm survey revisits the same face many times. Classify material
    # once per unique face in this batch without caching mutable TRN data.
    if len(face) > 512:
        distinct, inverse = np.unique(face, return_inverse=True)
        inverse = inverse.ravel()
    else:
        distinct, inverse = face, slice(None)
    code, kind = terrain.codes[distinct], terrain.kinds[distinct]
    kerb = ((kind == TR.KIND_KERB) & np.isin(code, KERB))[inverse]
    road = ((kind == TR.KIND_ROAD) & np.isin(code, ROAD))[inverse]
    paved = ((kind == TR.KIND_RUNOFF) & np.isin(code, PAVED))[inverse]
    flat = (alignment >= _COS_FLAT) | (kerb & (step <= .018) & (alignment >= _COS_BEVEL))
    accepted = same & (road | kerb | paved) & (step <= MAX_HEIGHT_M) & flat
    veto = row[(same & ~accepted) | ~np.isfinite(step)]
    if not accepted.any():
        return good
    # A second road beyond the apron can be a pit lane or another branch.
    # Require monotone material bands and reject conflicting same-deck
    # overlaps, even if the ray-caster happened to choose a legal material.
    # A contiguous road strip may tuck flush beneath the inner lip of a flat
    # RMBL kerb strictly before any DDT+/CON+ apron.
    road_end = np.zeros(len(y))
    kerb_start = np.ones(len(y))
    kerb_end = np.zeros(len(y))
    paved_start = np.ones(len(y))
    for mask, target, reduce, values in ((road, road_end, np.maximum, leave),
                                         (kerb, kerb_start, np.minimum, entry),
                                         (kerb, kerb_end, np.maximum, leave),
                                         (paved, paved_start, np.minimum, entry)):
        use = mask & accepted
        reduce.at(target, row[use], values[use])
    has_kerb = kerb_end > 0.
    road_limit = np.where(has_kerb, np.minimum(kerb_end, paved_start), paved_start)
    eligible = (road_end <= road_limit+1.e-7) & (kerb_end <= paved_start+1.e-7)
    eligible[veto] = False
    # A +39 mm kerb next to a -39 mm apron is a 78 mm step even
    # though both faces separately lie within 40 mm of the road plane.
    minimum, maximum = np.zeros(len(y)), np.zeros(len(y))
    r = row[accepted]
    np.minimum.at(minimum, r, np.minimum(d0[accepted], d1[accepted]))
    np.maximum.at(maximum, r, np.maximum(d0[accepted], d1[accepted]))
    eligible &= maximum-minimum <= MAX_HEIGHT_M+1.e-9
    # Only the surviving rows need an interval sort. Keep their row numbers
    # unchanged so the prefix maximum has identical floating-point behaviour.
    order = np.flatnonzero(accepted & eligible[row])
    if not len(order):
        return good
    order = order[np.lexsort((entry[order], row[order]))]
    r = row[order]
    first = np.r_[True, r[1:] != r[:-1]]
    last = np.r_[first[1:], True]
    reach = np.maximum.accumulate(leave[order]+2.*r)-2.*r
    prev = np.where(first, 0., np.roll(reach, 1))
    good[r[last]] = reach[last] >= 1.-1.e-7
    gap = entry[order] > prev+1.e-7
    if gap.any():
        # Allow a single <= 35 mm empty vertex seam ONLY at the SDT+ -> RMBL
        # boundary when vertical continuity is <= 15 mm and zero veto faces
        # exist; DDT+/CON+ aprons and RMBL -> RMBL stay strictly 0 mm.
        seg_len = np.linalg.norm(end-start, axis=1)
        road_d_lo = np.full(len(y), np.inf)
        road_d_hi = np.full(len(y), -np.inf)
        kerb_d_lo = np.full(len(y), np.inf)
        kerb_d_hi = np.full(len(y), -np.inf)
        at_rd = accepted & road & (abs(leave-road_end[row]) <= 1.e-7)
        at_kb = accepted & kerb & (abs(entry-kerb_start[row]) <= 1.e-7)
        if at_rd.any():
            np.minimum.at(road_d_lo, row[at_rd], d1[at_rd])
            np.maximum.at(road_d_hi, row[at_rd], d1[at_rd])
        if at_kb.any():
            np.minimum.at(kerb_d_lo, row[at_kb], d0[at_kb])
            np.maximum.at(kerb_d_hi, row[at_kb], d0[at_kb])
        gap_m = (entry[order]-prev)*seg_len[r]
        seam_step = np.maximum(abs(kerb_d_hi[r]-road_d_lo[r]), abs(kerb_d_lo[r]-road_d_hi[r]))
        kerb_seam_ok = (~first & kerb[order]
                        & (abs(prev-road_end[r]) <= 1.e-7)
                        & (abs(entry[order]-kerb_start[r]) <= 1.e-7)
                        & (gap_m <= MAX_KERB_SEAM_M+1.e-9)
                        & np.isfinite(seam_step)
                        & (seam_step <= MAX_KERB_SEAM_STEP_M+1.e-9))
        good[r[gap & ~kerb_seam_ok]] = False
    order_r = order[road[order]]
    if len(order_r):
        # Road itself must stay contiguous (no second disconnected road island inside a kerb).
        rr = row[order_r]
        rr_first = np.r_[True, rr[1:] != rr[:-1]]
        rr_reach = np.maximum.accumulate(leave[order_r]+2.*rr)-2.*rr
        rr_prev = np.where(rr_first, 0., np.roll(rr_reach, 1))
        good[rr[entry[order_r] > rr_prev+1.e-7]] = False
    return good


def paved_edge(terrain, outer_xz, ref_xz, ref_y, ref_up):
    """Check a batch of opposite ROAD to outer DDT+/CON+ tyre sections.

    Native section clipping is continuous. ref_y and ref_up locate the
    inner road contact, not the car centre.
    """
    return measured_band(terrain, outer_xz, ref_xz, ref_y, ref_up, paved_only=True)


def _resolve(terrain, xz, expected, single=None):
    """Reuse only single-face hits at the identical XZ in this one audit.

    An isolated triangle is selected independently of the vertical reference.
    All competing faces, seams, new points and misses take the full deck query.
    The caller still verifies the height relative to the new reference.
    """
    if single is None:
        ids = np.empty(len(xz), np.int64)
        h, up, kind, hit = terrain.query_surface(xz, ref_y=expected, window_y=.45, triangle_index=ids)
        return h, up, kind, hit, ids
    ids, h = single
    missing = np.flatnonzero(ids < 0)
    if len(missing):
        ids, h = ids.copy(), h.copy()
        selected = np.empty(len(missing), np.int64)
        h[missing] = terrain.query_surface(xz[missing], ref_y=expected[missing], window_y=.45,
                                           triangle_index=selected)[0]
        ids[missing] = selected
    hit = ids >= 0
    if not len(terrain.normals):
        return (h, np.tile([0., 1., 0.], (len(ids), 1)),
                np.full(len(ids), TR.KIND_OFFTRACK, dtype=np.uint8), hit, ids)
    safe = np.maximum(ids, 0)
    return (h,
            np.where(hit[:, None], terrain.normals[safe], [0., 1., 0.]),
            np.where(hit, terrain.kinds[safe], np.uint8(TR.KIND_OFFTRACK)),
            hit, ids)


def measured_band(terrain, outer_xz, ref_xz, ref_y, ref_up, *, paved_only=False,
                  outer_witness=None, _single=None):
    """Check a full planned band from Main out to the specified lateral limit."""
    start = np.asarray(ref_xz, float)
    end = np.asarray(outer_xz, float)
    y = np.asarray(ref_y, float)
    up = np.asarray(ref_up, float)
    n = len(start)
    if (start.shape != (n, 2) or end.shape != start.shape or y.shape != (n,)
            or up.shape != (n, 3)):
        raise ValueError('Expected paired XZ sections with a road height and normal per row.')
    result = np.zeros(n, bool)
    if not n or not available(terrain):
        return result
    delta = end-start
    distance = np.linalg.norm(delta, axis=1)
    valid = (np.isfinite(start).all(axis=1) & np.isfinite(end).all(axis=1)
             & np.isfinite(y) & np.isfinite(up).all(axis=1) & (up[:, 1] > .7)
             & (abs(np.linalg.norm(up, axis=1)-1.) <= .001)
             & (distance > 1.e-6) & (distance <= 3.5))
    rows = np.flatnonzero(valid)
    if not len(rows):
        return result
    a, b, plane = start[rows], end[rows], up[rows]
    predicted = y[rows]-np.einsum('ij,ij->i', delta[rows], plane[:, [0, 2]])/plane[:, 1]
    expected = np.r_[y[rows], predicted]
    cached = None
    if _single is not None:
        inner, outer = _single
        cached = (np.concatenate((inner[rows], outer[rows])),
                  np.concatenate((y[rows], outer_witness[1][rows])))
    h, normals, k, hit, ids = _resolve(terrain, np.vstack((a, b)), expected, cached)
    codes = terrain.codes[np.maximum(ids, 0)]
    matched = (hit & (ids >= 0) & (abs(h-expected) <= MAX_HEIGHT_M)
               & (np.einsum('ij,ij->i', normals, np.vstack((plane, plane))) >= _COS_FLAT))
    road, outer = np.split(matched, 2)
    m = len(rows)
    materials = (k[m:] == TR.KIND_RUNOFF) & np.isin(codes[m:], PAVED)
    if not paved_only:
        materials |= (((k[m:] == TR.KIND_ROAD) & np.isin(codes[m:], ROAD))
                      | ((k[m:] == TR.KIND_KERB) & np.isin(codes[m:], KERB)))
    ok = road & outer & (k[:m] == TR.KIND_ROAD) & np.isin(codes[:m], ROAD) & materials
    if outer_witness is not None:
        # The tyre ray and the opposite-road plane must resolve the same
        # triangle. Re-projecting on another deck cannot repair a bad hit.
        original_id, original_y = outer_witness
        ok &= ((ids[m:] == np.asarray(original_id)[rows])
               & (abs(h[m:]-np.asarray(original_y)[rows]) <= 1.e-6))
    ids = np.flatnonzero(ok)
    for begin in range(0, len(ids), 512):
        i = ids[begin:begin+512]
        surviving = i[_sections(terrain, a[i], b[i], h[i], normals[i])]
        if len(surviving):
            result[rows[surviving]] = ~_barrier(terrain, a[surviving], b[surviving],
                                                h[surviving], h[m+surviving])
    return result


def paired_support(terrain, outer_xz, opposite_xz, expect_y, *, outer_id, outer_y,
                   paved_only=True, _single=None):
    """Resolve the actual inner tyre normal when the caller has only a centre pose."""
    n = len(outer_xz)
    if not n or not enabled(terrain):
        return np.zeros(n, bool)
    if _single is None:
        y, up, kind, hit = terrain.query_surface(opposite_xz, ref_y=expect_y, window_y=.45)
    else:
        inner, midpoint, outer = _single
        y, up, kind, hit, _ = _resolve(terrain, opposite_xz, expect_y, inner)
    road = hit & (kind == TR.KIND_ROAD) & (abs(y-expect_y) <= .45)
    supported = np.zeros(n, bool)
    if road.any():
        center = .5*(outer_xz+opposite_xz)
        if _single is None:
            cy, _, ck, ch = terrain.query_surface(center, ref_y=y, window_y=.45)
        else:
            cy, _, ck, ch, _ = _resolve(terrain, center, y, midpoint)
        road &= ch & (abs(cy-y) <= .45) & ((ck == TR.KIND_ROAD) | (ck == TR.KIND_KERB))
    if road.any():
        supported[road] = measured_band(
            terrain, outer_xz[road], opposite_xz[road], y[road], up[road], paved_only=paved_only,
            outer_witness=(outer_id[road], outer_y[road]),
            _single=None if _single is None else (inner[0][road], outer[road]))
    return supported
