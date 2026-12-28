"""Validate a native line edit independently of the optimizer."""
import copy
import xml.etree.ElementTree as ET

import numpy as np


TOL_M = 2e-3          # world position of a limit / gate shift off its normal (XML stores %g floats)


def main_route(root):
    route, = [r for r in root.find('routes') if r.get('type') == 'track']
    links = {int(e.get('id')): e for e in root.find('links')}
    return [int(links[i].get('to_gate')) for i in range(int(route.get('from_link')), int(route.get('to_link')) + 1)]


def _point_to_polyline_window_dist(pt_xz, poly_xz, idx):
    m = len(poly_xz)
    win = m if m <= 16 else 16
    start = 0 if m <= 16 else idx - win // 2
    best_sq = float('inf')
    for step_idx in range(win):
        k = (start + step_idx) % m
        a = poly_xz[k]
        ab = poly_xz[(k + 1) % m] - a
        ab_sq = float(ab[0] * ab[0] + ab[1] * ab[1])
        if ab_sq <= 1e-18:
            diff = pt_xz - a
        else:
            u = min(1.0, max(0.0, float(((pt_xz[0] - a[0]) * ab[0] + (pt_xz[1] - a[1]) * ab[1]) / ab_sq)))
            diff = pt_xz - (a + u * ab)
        d_sq = float(diff[0] * diff[0] + diff[1] * diff[1])
        if d_sq < best_sq:
            best_sq = d_sq
    return float(np.sqrt(best_sq))


def _is_azimuth_banking_tilt(n0, n1):
    """True when n1 is a unit 3D banking tilt preserving n0's horizontal XZ azimuth."""
    if not (np.isfinite(n0).all() and np.isfinite(n1).all()):
        return False
    if abs(float(np.linalg.norm(n1)) - 1.0) > 2e-4 or abs(float(n1[1])) > 0.35:
        return False
    n0_xz = float(np.hypot(n0[0], n0[2]))
    n1_xz = float(np.hypot(n1[0], n1[2]))
    if n0_xz < 1e-6 or n1_xz < 1e-6:
        return False
    cos_az = float((n0[0] * n1[0] + n0[2] * n1[2]) / (n0_xz * n1_xz))
    return cos_az >= 1.0 - 1e-6


def _geometry_xz(geom):
    out = {}
    for k, arr in geom.items():
        xz = arr.copy()
        xz[:, 1] = 0.0
        out[k] = xz
    return out


def validate_line(old, new, *, allow_3d_banking_tilt=False):
    """old/new aispline roots: only main-route gates shifted along their normals with every limit kept in the world"""
    from . import boundary_drift as boundary
    main = main_route(old)
    if main != main_route(new):
        raise ValueError('Racing-line overlay changed the main route')
    a, b = copy.deepcopy(old), copy.deepcopy(new)
    ga = {int(g.get('id')): g for g in a.find('gates')}
    gb = {int(g.get('id')): g for g in b.find('gates')}
    if ga.keys() != gb.keys():
        raise ValueError('Racing-line overlay changed the gates')

    m = len(main)
    P0 = np.array([[float(ga[gid].find('position').get(c)) for c in 'xyz'] for gid in main], dtype=float)
    N0 = np.array([[float(ga[gid].find('normal').get(c)) for c in 'xyz'] for gid in main], dtype=float)
    P1 = np.array([[float(gb[gid].find('position').get(c)) for c in 'xyz'] for gid in main], dtype=float)
    N1 = np.array([[float(gb[gid].find('normal').get(c)) for c in 'xyz'] for gid in main], dtype=float)
    if not (np.isfinite(P1).all() and np.isfinite(N1).all()):
        raise ValueError('Racing-line overlay produced non-finite gate coordinates')

    # Detect pure 3D banking-tilt mode (same XZ azimuth, tilted normal.y matching Gen 2 TRN banking).
    # Legacy flat-normal edits without normal tilt keep the strict 3D world_xyz check intact.
    changed_normals = [i for i, gid in enumerate(main)
                       if ga[gid].find('normal').attrib != gb[gid].find('normal').attrib]
    banking_tilt_mode = bool(allow_3d_banking_tilt) or (
        bool(changed_normals)
        and all(_is_azimuth_banking_tilt(N0[i], N1[i]) for i in changed_normals)
        and any(abs(float(N1[i, 1] - N0[i, 1])) > 1e-6 for i in changed_normals)
    )
    geom_a = boundary.geometry(ga, main)
    geom_b = boundary.geometry(gb, main)
    if banking_tilt_mode:
        drift_vals = boundary.per_gate(_geometry_xz(geom_a), _geometry_xz(geom_b))
        drift_space = 'world_xz_3d_banked'
        if np.max(drift_vals) >= 1e-3:
            raise ValueError(f'gate {main[int(np.argmax(drift_vals))]}: measured boundary moved in world XZ ({np.max(drift_vals):.6f} m)')
    else:
        drift_vals = boundary.per_gate(geom_a, geom_b)
        drift_space = 'world_xyz'
        if np.max(drift_vals) >= 1e-3:
            raise ValueError(f'gate {main[int(np.argmax(drift_vals))]}: measured boundary moved in world XYZ ({np.max(drift_vals):.6f} m)')

    t1_unit = None
    if m >= 4:
        from . import native_ai_curve as NC
        s1 = np.vstack([P1[-1:], P1, P1[:2]])
        t1 = NC.evaluate(NC.coefficients(s1), 0.0, 1)
        t1_unit = t1 / np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-9)

    shifts = []
    normals_reoriented = 0
    heights_updated = 0
    for i, gid in enumerate(main):
        x, y = ga[gid], gb[gid]
        p0, n0, p1, n1 = P0[i], N0[i], P1[i], N1[i]
        n0_xz_len = max(float(np.hypot(n0[0], n0[2])), 1e-9)
        n1_xz_len = max(float(np.hypot(n1[0], n1[2])), 1e-9)
        n0_xz_hat = n0[[0, 2]] / n0_xz_len
        d = float((p1 - p0)[[0, 2]] @ n0_xz_hat)
        if np.linalg.norm((p1 - p0)[[0, 2]] - d * n0_xz_hat) > TOL_M:
            raise ValueError(f'gate {gid}: moved off its normal')
        dy_limit = TOL_M if abs(d) < 1e-3 else max(TOL_M, abs(d) * 1.0 + 0.5)
        if abs(p1[1] - p0[1]) > dy_limit:
            raise ValueError(f'gate {gid}: invalid vertical shift')
        if abs(p1[1] - p0[1]) > TOL_M:
            heights_updated += 1

        normal_changed = x.find('normal').attrib != y.find('normal').attrib
        if normal_changed:
            if abs(float(np.linalg.norm(n1)) - 1.0) > 2e-4:
                raise ValueError(f'gate {gid}: non-unit 3D normal')
            if float(n1[[0, 2]] @ n0[[0, 2]]) <= 0.5 * n1_xz_len * n0_xz_len:
                raise ValueError(f'gate {gid}: normal flipped or rotated excessively')
            if banking_tilt_mode and _is_azimuth_banking_tilt(n0, n1):
                pass  # Pure 3D TRN banking tilt preserves centerline XZ azimuth (Gen 2 standard)
            else:
                if m < 4 or t1_unit is None:
                    raise ValueError(f'gate {gid}: normal changed without 3D BuildGraph route')
                if abs(float(n1 @ t1_unit[i])) > 2e-3:
                    raise ValueError(f'gate {gid}: normal not orthogonal to 3D BuildGraph tangent')
            normals_reoriented += 1

        wa, wb = list(x.find('waypoints')), list(y.find('waypoints'))
        if [(w.get('id'), w.get('type')) for w in wa] != [(w.get('id'), w.get('type')) for w in wb]:
            raise ValueError(f'gate {gid}: waypoints changed')
        for u, v in zip(wa, wb):
            wtype = u.get('type')
            l0, l1 = float(u.get('length')), float(v.get('length'))
            if wtype == 'racing_line':
                if abs(l1 - l0) > TOL_M:
                    raise ValueError(f'gate {gid}: racing_line moved from gate')
            elif not normal_changed:
                keep = l0 - d / n0_xz_len
                if abs(l1 - keep) > TOL_M:
                    raise ValueError(f'gate {gid}: {wtype} moved in the world')
            elif banking_tilt_mode and _is_azimuth_banking_tilt(n0, n1):
                keep = (l0 * n0_xz_len - d) / n1_xz_len
                if abs(l1 - keep) > TOL_M:
                    raise ValueError(f'gate {gid}: {wtype} moved in world XZ')
            v.set('length', u.get('length'))
        y.find('position').attrib = dict(x.find('position').attrib)
        y.find('normal').attrib = dict(x.find('normal').attrib)
        shifts.append(d)
    if ET.tostring(a) != ET.tostring(b):
        raise ValueError('Racing-line overlay changed data other than main-route gate shifts')
    s = np.abs(shifts)
    return dict(main_route_gates=len(main), gates_shifted=int(np.sum(s >= 1e-3)), max_shift_m=round(float(s.max()), 3),
                normals_reoriented=normals_reoriented, heights_updated=heights_updated,
                max_boundary_drift_m=float(np.max(drift_vals)), boundary_drift_space=drift_space)
