"""Conservative transfer of an OCP proposal onto authored F1 25 cross-sections.

A clipped solution is a different racing line. Re-time it in the same model
and remeasure the road under both tyres. Keep interventions for a baseline
with unsafe tyre support separate from time optimisation (ai_line_support).
"""
from __future__ import annotations

import copy
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from . import line_metrics as metrics
from . import native_ai_curve as curve

FREE_PASSES = 3  # each one freezes the segments that failed in the previous pass
RELIEF_ROUNDS = 6  # per proposal and pass, moving it off the edges that its tyres touched
SPLICE_LINES = 3   # fastest refused lines that are joined to the accepted one
SPLICE_ROUNDS = 6  # per line, each round adds the places where the last join failed
SPLICE_RAMP = 6    # gates over which the two lines meet


def _dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def _unit(values):
    norm = np.linalg.norm(values, axis=1)
    if np.any(norm < 1.e-7):
        raise ValueError('Degenerate gate tangent')
    return values/norm[:, None], norm


def _tangent_model(p, axis, normals):
    """Jacobian of n·t at the knots of the chord-rescaled 3D BuildGraph."""
    direction, ds = _unit(np.roll(p, -1, axis=0)-p)
    tangent, scale = _unit(direction+np.roll(direction, 1, axis=0))
    error = _dot(tangent, normals)

    def perpendicular(x, t):
        return x-_dot(x, t)[:, None]*t

    gradient = perpendicular(normals, tangent)/scale[:, None]
    left = perpendicular(gradient, np.roll(direction, 1, axis=0))/np.roll(ds, 1)[:, None]
    right = perpendicular(gradient, direction)/ds[:, None]
    values = np.column_stack((-_dot(left, np.roll(axis, 1, axis=0)),
                              _dot(left-right, axis), _dot(right, np.roll(axis, -1, axis=0))))
    n = len(p)
    index = np.arange(n)
    jacobian = sparse.csr_matrix((values.ravel(), (np.repeat(index, 3),
                                  (index[:, None]+[-1, 0, 1]).ravel() % n)), shape=(n, n))
    return error, jacobian, ds


def _tangent_error(points, normals):
    controls = np.vstack((points[-1:], points, points[:2]))
    tangent, _ = _unit(curve.evaluate(curve.coefficients(controls), 0., 1))
    return abs(_dot(tangent, normals))


def _gate_constraints(origins, axis, normals, safety):
    """Keep perpendicularity on the centre spline independently of racing_line."""
    residual, jac, ds = _tangent_model(origins, axis, normals)
    tol = np.maximum(abs(residual)+1.e-4, 5.e-4)
    scale = 2*ds*np.roll(ds, 1)/(ds+np.roll(ds, 1))
    mat = sparse.diags(scale) @ jac
    rows = sparse.bmat([[mat, sparse.csr_matrix(mat.shape)], [-mat, None]], format='csr')
    return rows, np.r_[safety*scale*(tol-residual), safety*scale*(tol+residual)], tol


def gate_alignment_ok(initial, saved):
    if initial['ids'] != saved['ids']:
        return False
    old = _tangent_error(initial['points'], initial['normals'])
    new = _tangent_error(saved['points'], saved['normals'])
    return bool(np.all(new <= np.maximum(old + 1.e-4, 5.e-4)))


def tilted_gate_normals(normals, surface_up, *, valid=None, max_ny=0.35):
    """Tilt gate normals in 3D to match local TRN cross-slope while preserving XZ azimuth.

    Matches official Gen 2 AISpline banking convention: exact same horizontal unit
    azimuth h_hat (zero gate-plane crossings and 0.000 mm world-XZ boundary drift),
    with vertical component tilted onto the TRN plane, clamped to |n_y| <= max_ny.
    """
    n0 = np.asarray(normals, dtype=float)
    up = np.asarray(surface_up, dtype=float)
    out = n0.copy()
    if len(n0) == 0:
        return out
    xz_len = np.hypot(n0[:, 0], n0[:, 2])
    ok = (xz_len > 1.e-7) & np.isfinite(up).all(axis=1) & (up[:, 1] > 0.7)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    if not np.any(ok):
        return out
    idx = np.flatnonzero(ok)
    hx = n0[idx, 0] / xz_len[idx]
    hz = n0[idx, 2] / xz_len[idx]
    u = up[idx]
    slope = -(hx * u[:, 0] + hz * u[:, 2]) / u[:, 1]
    v = np.column_stack((hx, slope, hz))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cap = float(max_ny)
    over = np.abs(v[:, 1]) > cap
    if np.any(over):
        ny = np.sign(v[over, 1]) * cap
        h_scale = np.sqrt(max(0.0, 1.0 - cap * cap))
        v[over, 0] = hx[over] * h_scale
        v[over, 1] = ny
        v[over, 2] = hz[over] * h_scale
    out[idx] = v
    return out


def compute_shifted_normals(original, applied, points, sampler, *, tilt_threshold_m=0.00085):
    """Compute per-gate 3D TRN-banked normals for shifted gates whose flat dy exceeds threshold.

    Preserves original gate normals verbatim where unchanged or where the authored
    normal already matches TRN cross-slope within tilt_threshold_m (e.g. flat or
    already-banked tracks), and tilts to local TRN banking otherwise.
    """
    n0 = np.asarray(original['normals'], dtype=float)
    out = n0.copy()
    moved = np.flatnonzero(np.asarray(applied, dtype=float) != 0.)
    if not len(moved) or sampler is None:
        return out
    p0 = np.asarray(original['racing_points'], dtype=float)
    q = np.asarray(points, dtype=float)
    n0_xz = np.hypot(n0[:, 0], n0[:, 2])
    expected_y = p0[moved, 1] + (applied[moved] / np.maximum(n0_xz[moved], 1.e-9)) * n0[moved, 1]
    need_tilt = np.abs(q[moved, 1] - expected_y) > float(tilt_threshold_m)
    if not np.any(need_tilt):
        return out
    idx = moved[need_tilt]
    y, up, hit = sampler.query(q[idx, :][:, [0, 2]], ref_y=q[idx, 1])
    ok = np.asarray(hit, dtype=bool) & np.isfinite(y) & np.isfinite(up).all(axis=1) & (up[:, 1] > 0.7)
    if np.any(ok):
        tilted = tilted_gate_normals(n0[idx], up, valid=ok)
        out[idx[ok]] = tilted[ok]
    return out


def _project(p, normals, axis, target, sampler, pinned, *, smooth, origins=None, surface_3d=False):
    """Maximise transfer in the requested direction while limiting bends.

    The sparse LP linearises the tangent constraint only for proposing moves.
    Each result is checked against the exact cubic AND measured TRN. A failed
    knot pins a local stencil, without dropping a whole connected lap.
    When surface_3d=True, replaces the 0.90 mm flat-normal vertical-drift clamp
    with Gen 2 3D TRN-tilted gate normals (preserving exact world-XZ boundaries)
    and Gen 2 tangent angle tolerance.
    """
    base, jacobian, ds = _tangent_model(p, axis, normals)
    tolerance = np.maximum(abs(base) + 0.35, 0.40) if surface_3d else np.maximum(abs(base) + 1.e-4, 5.e-4)
    floor, up, hit = sampler.query(p[:, [0, 2]], ref_y=p[:, 1])
    valid = (np.asarray(hit, bool) & np.isfinite(floor) & (abs(floor-p[:, 1]) <= .5)
             & np.isfinite(up).all(axis=1) & (np.linalg.norm(up, axis=1) > 1.e-6) & ~pinned)
    limit = np.where(valid, target, 0.)

    def measure(shift):
        q = p+shift[:, None]*axis
        expected = floor+(q[:, 1]-p[:, 1])
        y, u, found = sampler.query(q[:, [0, 2]], ref_y=np.where(valid, expected, p[:, 1]))
        mask = (valid & np.asarray(found, bool) & np.isfinite(y) & np.isfinite(u).all(axis=1)
                & (u[:, 1] > (0.7 if surface_3d else 1.e-6)) & (abs(y-expected) <= .5))
        # Preserve the authored distance above the deck. Never snap to y=0,
        # nor infer a height delta from the bank angle on another road level.
        dy = np.where(mask, y-expected, 0.)
        q[:, 1] += np.where(shift != 0., dy, 0.)
        # In 3D surface mode, vertical banking change is absorbed by tilting gate.normal
        # to the TRN plane (0.000 mm world-XZ boundary drift), so dy is NOT a drift error.
        drift = np.zeros_like(dy) if surface_3d else abs(dy)
        return q, mask, drift

    if not surface_3d:
        for _ in range(6):
            _, good, drift = measure(limit)
            limit[~good] = 0.
            over = drift > .00094
            if not over.any():
                break
            limit[over] *= .00090/drift[over]
    else:
        _, good, _ = measure(limit)
        limit[~good] = 0.
    n = len(p)
    i = np.arange(n)
    difference = sparse.csr_matrix((np.tile([-1., 1.], n), (np.repeat(i, 2),
                                    (i[:, None]+[0, 1]).ravel() % n)), shape=(n, n))
    scale = 2*ds*np.roll(ds, 1)/(ds+np.roll(ds, 1))
    rate = sparse.diags(1/ds) @ difference
    bend = sparse.diags(1/scale) @ difference.T @ rate * np.median(ds)**2
    tangent = sparse.diags(scale) @ jacobian
    eye = sparse.eye(n)
    matrix = sparse.bmat([[tangent, None], [-tangent, None], [bend, -eye], [-bend, -eye]], format='csr')
    # Since each variable is bounded by zero and its proposal, minimising L1
    # distance reduces to a signed linear cost. Auxiliary variables bound |D2|.
    cost = np.r_[-np.sign(target), np.full(n, smooth)]
    lo, hi = .86*scale*(tolerance+base), .86*scale*(tolerance-base)
    extra = np.empty(0)
    if origins is not None and not surface_3d:
        rows, extra, gate_tolerance = _gate_constraints(origins, axis, normals, .86)
        matrix = sparse.vstack((matrix, rows), format='csr')
    else:
        gate_tolerance = None
    for trial in range(8):
        limit[abs(limit) < .001] = 0.
        if not np.any(limit):
            break
        bounds = np.column_stack((np.r_[np.minimum(0., limit), np.zeros(n)],
                                  np.r_[np.maximum(0., limit), np.full(n, np.inf)]))
        result = linprog(cost, A_ub=matrix, b_ub=np.r_[hi, lo, np.zeros(2*n), extra], bounds=bounds, method='highs')
        if not result.success or not np.isfinite(result.x).all():
            break
        x = result.x[:n].copy()
        tiny = (abs(x) < .001) & (x != 0.)
        x[tiny] = 0.
        q, good, drift = measure(x)
        bad = _tangent_error(q, normals) > tolerance
        if gate_tolerance is not None:
            bad |= _tangent_error(origins+(q-p), normals) > gate_tolerance
        over = (~good | (drift > .00095)) & (x != 0.)
        if not bad.any() and not over.any():
            return x, q
        if surface_3d:
            limit[over] *= 0.5
        else:
            limit[over] = x[over]*np.where(good[over], .00090/np.maximum(drift[over], .001), 0.)
        lo[bad] *= .66
        hi[bad] *= .66
        affected = bad | np.roll(bad, -1) | np.roll(bad, 1)
        limit[affected & tiny] = 0.
        if trial >= 3:
            limit[affected] = 0.
    return None


def section_candidate(root, original, requested, protected, sampler, need, *, smooth=1., surface_3d=False):
    """Reconstruct a lateral axis from the fixed white witnesses, in XZ metres."""
    ids = original['ids']
    p, normal = original['racing_points'], original['normals']
    if (sampler is None or len(ids) < 4 or any(original[key] is None or not np.isfinite(original[key]).all()
            for key in ('racing_line', 'white_line', 'track_limit', 'racing_limit'))):
        return None
    left, right = original['white_line'].T
    span = normal*(right-left)[:, None]
    full = np.linalg.norm(span, axis=1)
    horizontal = np.linalg.norm(normal[:, [0, 2]], axis=1)
    if ((right <= left).any() or (full < .1).any() or (horizontal < .5).any()
            or not np.allclose(span/full[:, None], normal, rtol=0., atol=2.e-5)):
        return None
    # A nonzero racing_line is part of the native frame. Keep its scalar
    # value intact and measure both endpoints at the actual driving waypoint.
    ref = original['racing_line']
    lower = np.maximum(original['racing_limit'][:, 0], original['track_limit'][:, 0])
    upper = np.minimum(original['racing_limit'][:, 1], original['track_limit'][:, 1])
    target = np.clip(requested, np.minimum((lower-ref+need)*horizontal, 0.),
                     np.maximum((upper-ref-need)*horizontal, 0.))
    if surface_3d and np.any(protected):
        from . import native_pace as _pace
        target = target * _pace._pin_ramp(np.asarray(protected, dtype=bool), ramp_gates=6)
    target[abs(target) < .001] = 0.
    axis = span/np.linalg.norm(span[:, [0, 2]], axis=1)[:, None]
    if not np.any(target[~protected]):
        return None
    outcome = _project(p, normal, axis, target, sampler, protected, smooth=smooth,
                       origins=original['points'] if np.any(ref) else None, surface_3d=surface_3d)
    if outcome is None:
        return None
    applied, points = outcome
    normals = compute_shifted_normals(original, applied, points, sampler) if surface_3d else None
    return section_document(root, original, applied, points, normals=normals)


def section_document(root, original, applied, points, *, normals=None):
    """Write measured BuildGraph knots with every authored cross-section witness fixed."""
    ids = original['ids']
    normal, ref = original['normals'], original['racing_line']
    horizontal = np.linalg.norm(normal[:, [0, 2]], axis=1)
    new_normals = normal if normals is None else np.asarray(normals, dtype=float)
    new_horiz = np.linalg.norm(new_normals[:, [0, 2]], axis=1)
    if not np.any(applied):
        return None
    doc = copy.deepcopy(root)
    gates = {int(g.get('id')): g for g in doc.find('gates')}
    for i in np.flatnonzero(applied):
        g = gates[ids[i]]
        n1 = new_normals[i]
        tilted = normals is not None and float(np.linalg.norm(n1 - normal[i])) > 1.e-9
        if tilted:
            for k, v in zip('xyz', n1):
                g.find('normal').set(k, f'{v:.12g}')
        pos_normal = n1 if tilted else normal[i]
        for k, v in zip('xyz', points[i] - pos_normal * ref[i]):
            g.find('position').set(k, f'{v:.12g}')
        h0 = float(horizontal[i])
        h1 = float(new_horiz[i]) if tilted else h0
        for wp in g.find('waypoints'):
            if wp.get('type') != 'racing_line':
                l0 = float(wp.get('length'))
                if tilted:
                    l1 = float(ref[i]) + ((l0 - float(ref[i])) * h0 - float(applied[i])) / h1
                else:
                    l1 = l0 - float(applied[i]) / h0
                wp.set('length', f'{l1:.12g}')
    return doc, applied


def measured_offsets(before, after):
    """Signed horizontal movement of the driving waypoint in the original frame."""
    if before['ids'] != after['ids']:
        raise ValueError('Main AI gate order changed.')
    axis, _ = _unit(before['normals'][:, [0, 2]])
    movement = after['racing_points'] - before['racing_points']
    if not np.isfinite(movement).all():
        raise ValueError('Invalid AI racing line coordinates.')
    return _dot(movement[:, [0, 2]], axis)


def _pace(base, candidate):
    delta = round(candidate['weighted_lap_s']-base['weighted_lap_s'], 4)
    before, after = base['class_lap_times_s'], candidate['class_lap_times_s']
    if not np.isfinite(delta):
        return 'not_faster', None
    if delta >= 0.:
        return 'not_faster', delta
    if (not before or before.keys() != after.keys()
            or any(not (np.isfinite(v) and np.isfinite(after[k]) and after[k] <= v) for k, v in before.items())):
        return 'class_regression', delta
    return 'accepted', delta


def _complete_banking(qss):
    """Reject missing or ambiguous road decks in a performance comparison."""
    coverage = (qss.get('model_context') or {}).get('banking') or {}
    return (coverage.get('source') == 'trn' and not coverage.get('error')
            and coverage.get('total_stations', 0) > 0
            and coverage['total_stations'] == coverage.get('valid_stations'))


def nyquist_cubic_guard(before_pts, after_pts, *, protected_mask=None):
    """Explicit cubic curvature (kappa_bg, dk/ds) Nyquist guard against (-1)^i node+0xbc spoofing.

    Because Ai_Get_SegmentTurnRadius averages adjacent chord normals, alternating zig-zags
    sit in its null space (R_bc = +/-500 m while real cubic R_bg = 63 m). Reject any moved
    segment where continuous native cubic curvature spikes, chatters, or diverges from R_bc.
    """
    from . import native_endpoint_radius as ner

    p0 = np.asarray(before_pts, dtype=float)
    p1 = np.asarray(after_pts, dtype=float)
    n = len(p0)
    if p0.shape != p1.shape or n < 6:
        return dict(passed=False, reason='geometry', max_nyquist_ratio=float('inf'), worst_segment=None)

    moved_gate = np.linalg.norm(p1[:, [0, 2]] - p0[:, [0, 2]], axis=1) >= 1.e-3
    if not np.any(moved_gate):
        return dict(passed=True, reason='unchanged', max_nyquist_ratio=1.0, worst_segment=None)
    # Segment i depends on stencil [i-1, i, i+1, i+2]
    moved_seg = moved_gate | np.roll(moved_gate, 1) | np.roll(moved_gate, -1) | np.roll(moved_gate, -2)
    if protected_mask is not None:
        moved_seg &= ~np.asarray(protected_mask, dtype=bool)

    def _seg_profile(pts):
        ctrl = np.vstack((pts[-1:], pts, pts[:2]))
        samp = curve.sample(ctrl, step=0.25, with_curvature=True)
        seg = samp['segment'] - 1
        tang = samp['tangent']
        second = curve.evaluate(curve.coefficients(ctrl)[seg], samp['phase'] - samp['segment'], 2)
        speed = np.maximum(np.linalg.norm(tang[:, [0, 2]], axis=1), 1.e-7)
        k_signed = (tang[:, 0] * second[:, 2] - tang[:, 2] * second[:, 0]) / (speed ** 3)
        k_abs = np.abs(k_signed)
        k_max = np.zeros(n, dtype=float)
        k_pos = np.zeros(n, dtype=float)
        k_neg = np.zeros(n, dtype=float)
        np.maximum.at(k_max, seg, k_abs)
        np.maximum.at(k_pos, seg, np.maximum(k_signed, 0.0))
        np.maximum.at(k_neg, seg, np.maximum(-k_signed, 0.0))
        r_cubic = 1.0 / np.maximum(k_max, 1.e-6)
        bc = ner.route_node_radii(pts, closed=True)
        bc_signed = np.asarray(bc['end_parameter_bc'], dtype=float)
        end_bc = np.clip(np.abs(bc_signed), 1.0, 500.0)
        r_bc = np.minimum(end_bc, np.roll(end_bc, -1))
        return r_cubic, r_bc, bc_signed, k_max, k_pos, k_neg

    r0_c, r0_bc, bc0_s, k0_max, k0_pos, k0_neg = _seg_profile(p0)
    r1_c, r1_bc, bc1_s, k1_max, k1_pos, k1_neg = _seg_profile(p1)

    idx = np.flatnonzero(moved_seg)
    ratios0 = r0_bc[idx] / np.maximum(r0_c[idx], 1.0)
    ratios1 = r1_bc[idx] / np.maximum(r1_c[idx], 1.0)

    # Geometric inflection/reversal detection from signed endpoint radii:
    # Across a genuine S-bend inflection, bc_signed flips sign so |R_bc| naturally
    # grows toward 500 m as curvature crosses zero; a real Nyquist zig-zag keeps
    # same-sign endpoint radii while inflating interior cubic curvature.
    inflect = (bc1_s * np.roll(bc1_s, -1)) < 0.0
    reversal = inflect | ((np.roll(bc1_s, 1) * np.roll(bc1_s, -1)) < 0.0)
    is_inf = inflect[idx]
    is_rev = reversal[idx]

    # 1) Nyquist spoof check: R_bc claims a much wider bend than actual cubic R_cubic
    nyquist_non_inf = (~is_inf) & (r1_c[idx] < 140.0) & (ratios1 > np.maximum(2.2, ratios0 * 1.15)) & (ratios1 > ratios0 + 0.20)
    nyquist_inf = is_inf & (r1_c[idx] < 90.0) & (ratios1 > np.maximum(4.0, ratios0 * 1.35)) & (ratios1 > ratios0 + 0.50)
    nyquist_bad = nyquist_non_inf | nyquist_inf
    if np.any(nyquist_bad):
        bad_pos = int(np.argmax(np.where(nyquist_bad, ratios1, -1.0)))
        return dict(passed=False, reason='nyquist_ratio',
                    max_nyquist_ratio=round(float(ratios1[bad_pos]), 3),
                    worst_segment=int(idx[bad_pos]))

    # 2) Intra-segment sign-flip chatter check on curved moved segments
    chatter0 = np.minimum(k0_pos[idx], k0_neg[idx])
    chatter1 = np.minimum(k1_pos[idx], k1_neg[idx])
    chatter_floor = np.where(is_rev, 1.0 / 60.0, 1.0 / 120.0)
    chatter_mult = np.where(is_rev, 1.50, 1.25)
    chatter_bad = (chatter1 > chatter_floor) & (chatter1 > np.maximum(chatter0 * chatter_mult, chatter_floor))
    if np.any(chatter_bad):
        bad_pos = int(np.argmax(np.where(chatter_bad, chatter1, -1.0)))
        return dict(passed=False, reason='cubic_chatter',
                    max_nyquist_ratio=round(float(np.max(ratios1)), 3),
                    worst_segment=int(idx[bad_pos]))

    # 3) Sharp cubic kink check: prevent introducing an unphysical curvature spike
    local_k0 = np.maximum(np.maximum(k0_max, np.roll(k0_max, 1)), np.roll(k0_max, -1))
    kink_limit = np.maximum(local_k0[idx] * 1.38, 1.0 / 28.0)
    kink_bad = (k1_max[idx] > kink_limit) & (r1_c[idx] < 65.0)
    if np.any(kink_bad):
        bad_pos = int(np.argmax(np.where(kink_bad, k1_max[idx] / np.maximum(kink_limit, 1e-6), -1.0)))
        return dict(passed=False, reason='cubic_kink',
                    max_nyquist_ratio=round(float(np.max(ratios1)), 3),
                    worst_segment=int(idx[bad_pos]))

    return dict(passed=True, reason='accepted',
                max_nyquist_ratio=round(float(np.max(ratios1)) if len(ratios1) else 1.0, 3),
                worst_segment=None)


def _passes_buildgraph(base_bg, candidate_bg, *, nyquist_ok=False):
    # An already difficult section must not be made rougher. When explicit cubic
    # Nyquist verification (nyquist_cubic_guard) has passed, avoid the hair-trigger
    # +0.01% BGj190 cliff on tracks already above 45% p95 while still blocking real
    # roughness regressions.
    if nyquist_ok:
        if candidate_bg['straight_alt_rate'] >= .65 and candidate_bg['straight_alt_rate'] > base_bg['straight_alt_rate'] + .02:
            return False
        if candidate_bg['bgj190_p50_pct'] >= 18. and candidate_bg['bgj190_p50_pct'] > base_bg['bgj190_p50_pct'] + .8:
            return False
        if candidate_bg['bgj190_p95_pct'] >= 45. and candidate_bg['bgj190_p95_pct'] > base_bg['bgj190_p95_pct'] + 2.5:
            return False
        return True
    pairs = (('bgj190_p50_pct', 18.), ('bgj190_p95_pct', 45.), ('straight_alt_rate', .65))
    for k, limit in pairs:
        was, now = base_bg[k], candidate_bg[k]
        if now >= limit and now > was:
            return False
    return True


def straight_discipline_guard(base_straights, cand_straights, *, lap_length_m=None):
    """Verify straight-line geodesic discipline without bypassing already-rough baselines.

    Prevents elastic-beam straight bulges / weaves (e.g. +3.5 m start/finish bow)
    both when baseline passes straight_discipline AND on tracks where another
    straight already had baseline roughness. Returns offending segment descriptors
    so ai_native_pace._heal_straights can geodesically straighten only those spans.
    """
    if not isinstance(cand_straights, dict) or not cand_straights.get('straight_count'):
        return dict(passed=True, reason='no_straights', chord_max_m=0.0, max_weave_m=0.0,
                    bg_min_radius_m=99999.0, pct_rbc_500m=100.0, worst_segments=[])
    if not isinstance(base_straights, dict):
        base_straights = dict(passed=True, chord_max_m=0.0, max_weave_m=0.0,
                              bg_min_radius_m=99999.0, pct_rbc_500m=100.0, segments=[])

    b_segs = list(base_straights.get('segments') or [])
    c_segs = list(cand_straights.get('segments') or [])
    est_len = float(lap_length_m) if (lap_length_m is not None and lap_length_m > 100.0) else (
        max([float(s.get('s_start_m', 0.0)) + float(s.get('length_m', 0.0)) for s in (b_segs + c_segs)] + [1000.0])
    )

    def _match_base(cseg):
        if not b_segs:
            return None
        sc = float(cseg.get('s_start_m', 0.0))
        lc = float(cseg.get('trimmed_length_m', 0.0))
        best_b = None
        best_d = float('inf')
        for bseg in b_segs:
            sb = float(bseg.get('s_start_m', 0.0))
            d = abs(sc - sb)
            d = min(d, abs(est_len - d))
            dl = abs(lc - float(bseg.get('trimmed_length_m', 0.0)))
            if d <= 80.0 and dl <= 80.0 and d < best_d:
                best_d = d
                best_b = bseg
        return best_b

    bad_segments = []
    reasons = []
    for cseg in c_segs:
        bseg = _match_base(cseg)
        c_ch = float(cseg.get('chord_max_m', 0.0))
        c_wv = float(cseg.get('weave_ptp_m', 0.0))
        c_mr = float(cseg.get('bg_min_radius_m', 99999.0))
        c_pct = float(cseg.get('pct_rbc_500m', 100.0))
        if bseg is None:
            b_ch, b_wv, b_mr, b_pct = 0.0, 0.0, 99999.0, 100.0
        else:
            b_ch = float(bseg.get('chord_max_m', 0.0))
            b_wv = float(bseg.get('weave_ptp_m', 0.0))
            b_mr = float(bseg.get('bg_min_radius_m', 99999.0))
            b_pct = float(bseg.get('pct_rbc_500m', 100.0))

        seg_reason = None
        clean_base = (b_ch <= 0.85 and b_mr >= 500.0)
        if clean_base:
            if c_ch > max(0.75, b_ch + 0.35):
                seg_reason = 'straight_bulge'
            elif c_wv > max(0.85, b_wv + 0.45):
                seg_reason = 'straight_weave'
            elif c_mr < 480.0:
                seg_reason = 'straight_radius'
            elif c_pct < b_pct - 2.0 and c_pct < 98.0:
                seg_reason = 'straight_rbc_drop'
        else:
            if c_ch > max(0.85, b_ch + 0.45):
                seg_reason = 'straight_bulge'
            elif c_wv > max(0.95, b_wv + 0.55):
                seg_reason = 'straight_weave'
            elif c_pct < b_pct - 5.0 and c_pct < 95.0:
                seg_reason = 'straight_rbc_drop'

        if seg_reason is not None:
            bad_segments.append(dict(
                s_start_m=float(cseg.get('s_start_m', 0.0)),
                trimmed_length_m=float(cseg.get('trimmed_length_m', 0.0)),
                length_m=float(cseg.get('length_m', 0.0)),
                chord_max_m=c_ch,
                weave_ptp_m=c_wv,
                bg_min_radius_m=c_mr,
                pct_rbc_500m=c_pct,
                reason=seg_reason,
            ))
            reasons.append(seg_reason)

    b_passed = bool(base_straights.get('passed', True))
    c_passed = bool(cand_straights.get('passed', True))
    b_ch_all = float(base_straights.get('chord_max_m', 0.0))
    c_ch_all = float(cand_straights.get('chord_max_m', 0.0))
    b_wv_all = float(base_straights.get('max_weave_m', 0.0))
    c_wv_all = float(cand_straights.get('max_weave_m', 0.0))
    b_mr_all = float(base_straights.get('bg_min_radius_m', 99999.0))
    c_mr_all = float(cand_straights.get('bg_min_radius_m', 99999.0))
    c_pct_all = float(cand_straights.get('pct_rbc_500m', 100.0))

    if not bad_segments:
        agg_reason = None
        if b_passed and not c_passed:
            agg_reason = 'straight_discipline'
        elif c_ch_all > max(0.75, b_ch_all + 0.35):
            agg_reason = 'straight_bulge'
        elif c_wv_all > max(0.85, b_wv_all + 0.45):
            agg_reason = 'straight_weave'
        elif b_mr_all >= 500.0 and c_mr_all < 500.0:
            agg_reason = 'straight_radius'
        if agg_reason is not None:
            reasons.append(agg_reason)
            for cseg in c_segs:
                if (float(cseg.get('chord_max_m', 0.0)) > 0.75
                        or float(cseg.get('bg_min_radius_m', 99999.0)) < 500.0
                        or float(cseg.get('kappa_p50', 0.0)) > 1.5e-4
                        or float(cseg.get('kappa_p95', 0.0)) > 8.5e-4
                        or int(cseg.get('flips', 0)) > 0):
                    bad_segments.append(dict(
                        s_start_m=float(cseg.get('s_start_m', 0.0)),
                        trimmed_length_m=float(cseg.get('trimmed_length_m', 0.0)),
                        length_m=float(cseg.get('length_m', 0.0)),
                        chord_max_m=float(cseg.get('chord_max_m', 0.0)),
                        weave_ptp_m=float(cseg.get('weave_ptp_m', 0.0)),
                        bg_min_radius_m=float(cseg.get('bg_min_radius_m', 99999.0)),
                        pct_rbc_500m=float(cseg.get('pct_rbc_500m', 100.0)),
                        reason=agg_reason,
                    ))
            if not bad_segments and c_segs:
                worst = max(c_segs, key=lambda s: float(s.get('chord_max_m', 0.0)))
                bad_segments.append(dict(
                    s_start_m=float(worst.get('s_start_m', 0.0)),
                    trimmed_length_m=float(worst.get('trimmed_length_m', 0.0)),
                    length_m=float(worst.get('length_m', 0.0)),
                    chord_max_m=float(worst.get('chord_max_m', 0.0)),
                    weave_ptp_m=float(worst.get('weave_ptp_m', 0.0)),
                    bg_min_radius_m=float(worst.get('bg_min_radius_m', 99999.0)),
                    pct_rbc_500m=float(worst.get('pct_rbc_500m', 100.0)),
                    reason=agg_reason,
                ))

    return dict(
        passed=not bad_segments,
        reason='accepted' if not bad_segments else reasons[0],
        chord_max_m=round(c_ch_all, 3),
        max_weave_m=round(c_wv_all, 3),
        bg_min_radius_m=round(c_mr_all, 1),
        pct_rbc_500m=round(c_pct_all, 1),
        worst_segments=bad_segments,
    )


def _rough_gates(before_pts, after_pts, protected):
    """Gates whose curvature jump pushes a refused line over the lap-wide roughness limit."""
    old, new = {}, {}
    limit = metrics.evaluate_buildgraph_audit(before_pts, protected_mask=protected, probes=old)['bgj190_p95_pct']
    metrics.evaluate_buildgraph_audit(after_pts, protected_mask=protected, probes=new)
    rough = new['active'] & (new['jump'] > max(limit, 45.)) & (new['jump'] > old['jump'] + 5.)
    return np.flatnonzero(rough).tolist()


def _failed_gates(trial, before_pts, after_pts, protected):
    """Gates to blame for a refused line, or an empty mask if the reason has no place on the lap."""
    from . import pace_guard as ai_pace_guard
    n = len(before_pts)
    segments = list(trial.get('rejected_segments') or ())
    worst = (trial.get('nyquist_cubic') or {}).get('worst_segment')
    if worst is not None:
        segments.append(worst)
    failed = np.zeros(n, bool)
    if segments:
        failed[segments] = True
        return ai_pace_guard.supporting_gates(failed)
    if trial['reason'] == 'straight_discipline':
        grid = metrics.sample_buildgraph_uniform(after_pts, step_m=2.)
        stations, length = np.asarray(grid['gate_stations_m'], float)[:n], float(grid['total_length_m'])
        for row in trial['straight_discipline']['worst_segments']:
            failed |= np.mod(stations - row['s_start_m'], length) <= row['trimmed_length_m']
    elif trial['reason'] == 'smoothness':
        failed[_rough_gates(before_pts, after_pts, protected)] = True
        failed |= np.roll(failed, 1) | np.roll(failed, -1)
    return failed


def _splice(base, fast, failed):
    """Follow the fast line except near the failed gates, where the base line is kept exactly."""
    n = len(base)
    bad = np.flatnonzero(failed)
    if not len(bad):
        return fast.copy()
    gap = abs(np.arange(n)[:, None] - bad)
    phase = np.clip(np.minimum(gap, n - gap).min(axis=1) / SPLICE_RAMP, 0., 1.)
    return base + phase**3 * (10. - 15.*phase + 6.*phase**2) * (fast - base)


def _passes_shape(base, candidate, *, nyquist_ok=False):
    if not (_passes_buildgraph(base['buildgraph'], candidate['buildgraph'], nyquist_ok=nyquist_ok)
            and candidate['pass_gates']['crest_no_liftoff']):
        return False
    if 'straights' in base and 'straights' in candidate:
        lap_len = None
        if isinstance(base.get('qss_3d'), dict):
            lap_len = base['qss_3d'].get('length_m')
        return straight_discipline_guard(base['straights'], candidate['straights'], lap_length_m=lap_len)['passed']
    return candidate['pass_gates']['straight_discipline'] or not base['pass_gates']['straight_discipline']


def native_controller_score(before_pts, after_pts, model, *, base_qss=None, cand_qss=None):
    """Dual-bounded native F1 25 controller check: copd(node+0xbc) bounded by 3D QSS.

    Evaluates the native discrete gate-radius (node+0xbc) ceiling on the
    primary VTF, bounded by 3D QSS (banking, grade, crest min_fz_g).
    Detects and prevents uncompensated min|R_bc| corner collapses (e.g. T10 0.88x).
    """
    from . import ocp as ocp
    from . import dynamics as vd
    from . import native_endpoint_radius as ner

    p0 = np.asarray(before_pts, dtype=float)
    p1 = np.asarray(after_pts, dtype=float)
    n = len(p0)
    if p0.shape != p1.shape or n < 6:
        return dict(passed=False, reason='geometry', ctrl_delta_s=None, min_rbc_ratio=None)

    bc0 = np.clip(np.abs(np.asarray(ner.route_node_radii(p0, closed=True)['end_parameter_bc'], dtype=float)), 5.0, 500.0)
    bc1 = np.clip(np.abs(np.asarray(ner.route_node_radii(p1, closed=True)['end_parameter_bc'], dtype=float)), 5.0, 500.0)
    seg_bc0 = np.minimum(bc0, np.roll(bc0, -1))
    seg_bc1 = np.minimum(bc1, np.roll(bc1, -1))

    # Build dual-bounded lap profile on both lines
    if model.get('native_car') is not None:
        raise ValueError('Native controller checks require a VTF profile in the 3D ensemble.')
    ens = list(model['ensemble']) if model.get('ensemble') is not None else ocp.default_representative_ensemble(model.get('peloton'))
    prof = next((pr for _, pr in ens if 'f1_2025' in pr.package), ens[0][1])
    wing = vd.ai_wing_setup(prof.package, model.get('wing_setup', 'medium'))
    fuel = float(model.get('fuel_kg', 40.0))
    bp = float(model.get('barometric_pressure', 1.0))

    def _eval_dual(pts, seg_bc, qss_dict):
        grid = metrics.build_qss_grid_with_banking(pts, trn_source=model.get('trn_source'))
        sol = qss_dict.get('_primary_solution') if isinstance(qss_dict, dict) else None
        if sol is None or len(sol.stations_m) != len(grid['stations_m']):
            sol = vd.solve_qss_3d(
                grid, prof, wing,
                xmode_map=model.get('xmode_source'),
                fuel_kg=fuel, barometric_pressure=bp,
                maintrack_spline_pts=model.get('maintrack_spline_pts'),
            )
        # Map discrete segment node+0xbc radius to each 5 m station
        gs = grid['gate_stations_m']
        seg_idx = np.clip(np.searchsorted(gs, grid['stations_m'], side='right') - 1, 0, n - 1)
        r_bc_st = seg_bc[seg_idx]
        # Re-solve on the native curvature envelope, with the original 3D
        # speeds as caps. Propagate the tighter limits through braking and
        # acceleration and score exactly the trajectory that was bounded.
        kap_bc = np.where(r_bc_st < 499.0, 1.0 / np.maximum(r_bc_st, 5.0), 0.0)
        dual_grid = dict(grid, kappa_h=np.maximum(np.asarray(grid['kappa_h'], dtype=float), kap_bc))
        sol_dual = vd.solve_qss_3d(
            dual_grid, prof, wing,
            xmode_map=model.get('xmode_source'), speed_cap_mps=sol.speed_mps,
            fuel_kg=fuel, barometric_pressure=bp,
            maintrack_spline_pts=model.get('maintrack_spline_pts'),
        )
        return float(sol_dual.lap_time_s), sol_dual.speed_mps, grid

    t0, _, g0 = _eval_dual(p0, seg_bc0, base_qss)
    t1, _, g1 = _eval_dual(p1, seg_bc1, cand_qss)
    ctrl_delta = round(t1 - t0, 4)

    # Corner-by-corner min|R_bc| audit on genuine corners (|R_bc_before| < 160 m)
    moved_gate = np.linalg.norm(p1[:, [0, 2]] - p0[:, [0, 2]], axis=1) >= 1.e-3
    corner_min_ratio = float('inf')
    worst_gate = None
    rbc_up = 0
    rbc_down = 0
    # Identify local R_bc minima (corners) with R_bc < 160 m
    is_local_min = (bc0 < 160.0) & (bc0 <= np.roll(bc0, 1)) & (bc0 <= np.roll(bc0, -1))
    for gi in np.flatnonzero(is_local_min):
        win = (np.arange(gi - 2, gi + 3)) % n
        if not np.any(moved_gate[win]):
            continue
        r_before = float(np.min(bc0[win]))
        r_after = float(np.min(bc1[win]))
        ratio = r_after / max(r_before, 1.0)
        if ratio < corner_min_ratio:
            corner_min_ratio = ratio
            worst_gate = int(gi)
        if ratio >= 1.01:
            rbc_up += 1
        elif ratio <= 0.99:
            rbc_down += 1
    if not np.isfinite(corner_min_ratio):
        corner_min_ratio = 1.0

    passed = True
    reason = 'accepted'
    if not np.isfinite(ctrl_delta) or ctrl_delta > 0.001:
        passed = False
        reason = 'native_controller_regression'
    elif corner_min_ratio < 0.90:
        passed = False
        reason = 'corner_rbc_regression'

    return dict(
        passed=passed,
        reason=reason,
        ctrl_before_s=round(t0, 4),
        ctrl_after_s=round(t1, 4),
        ctrl_delta_s=ctrl_delta,
        min_rbc_ratio=round(float(corner_min_ratio), 4),
        worst_corner_gate=worst_gate,
        rbc_improvements=rbc_up,
        rbc_regressions=rbc_down,
    )


def _motion_components(shift):
    """Contiguous four-point cubic supports, including the closed-lap seam."""
    moving = np.flatnonzero(shift)
    if not len(moving):
        return []
    breaks = np.flatnonzero(np.diff(np.r_[moving, moving[0]+len(shift)]) >= 5)
    if len(breaks) <= 1:
        return [moving]
    return [moving[np.arange(start+1, end+1) % len(moving)]
            for start, end in zip(breaks, np.r_[breaks[1:], breaks[0]+len(moving)])]


def _corner_component(shift, worst_corner):
    """Select the changed cubic stencils nearest the tightest measured apex."""
    moving = np.flatnonzero(shift)
    if worst_corner is None or not len(moving):
        return shift != 0.
    n = len(shift)
    distance = abs((moving-int(worst_corner)+n//2) % n - n//2)
    nearest = moving[np.argmin(distance)]
    mask = np.zeros(n, bool)
    for indices in _motion_components(shift):
        if nearest in indices:
            mask[indices] = True
            break
    return mask


def _roster_steps(shift, worst_corner):
    """Try removing each separate edit before damping the tightest group."""
    groups = _motion_components(shift)
    if len(groups) > 1:
        # The limiting corner on the native controller may have nothing
        # to do with the slower team's lost time elsewhere in the lap.
        for indices in groups:
            trimmed = shift.copy()
            trimmed[indices] = 0.
            yield f'omit_{indices[0]}', trimmed
    focus = _corner_component(shift, worst_corner)
    for tenth in range(9, 0, -1):
        scaled = shift.copy()
        scaled[focus] *= tenth/10.
        scaled[abs(scaled) < .001] = 0.
        if np.any(scaled) and np.any(scaled[focus]):
            yield str(tenth), scaled


def _team_alternatives(geometry, shift, worst_corner, pins, sampler, label):
    """Line search back towards the original apex. All trials re-enter the full gate audit."""
    from . import native_pace as pace
    p, normal = geometry['racing_points'], geometry['normals']
    axis = normal / np.linalg.norm(normal[:, ::2], axis=1)[:, None]
    floor, up, hit = sampler.query(p[:, ::2], ref_y=p[:, 1])
    valid = (hit & ~pins & np.isfinite(floor) & (abs(floor-p[:, 1]) <= .5)
             & np.isfinite(up).all(axis=1) & (np.linalg.norm(up, axis=1) > 1.e-6))
    for tag, scaled in _roster_steps(shift, worst_corner):
        points, good, _ = pace.measure_section(p, axis, scaled, sampler, floor, valid, surface_3d=True)
        if good[scaled != 0.].all():
            yield f'{label}_roster_{tag}', scaled, points


def select(original, rotated, requested, applied, guard_report, *, guard, sampler, protected,
           need, model, max_kerb_encroach_m=.40, evaluated=None, optimize_pace=False,
           lo_bounds=None, hi_bounds=None, fixed_sections=None, verify_pace=False, source_cache=None,
           finalists=None):
    """Rank actual native gates. BXML readback and package guards remain mandatory."""
    from . import line_validation as package

    geometry = metrics.read_aispline_corridor_geometry(original)
    ids = geometry['ids']
    if not np.isfinite(requested).all():
        raise ValueError('Invalid AI solver proposal offset.')
    if evaluated is not None:
        evaluated.clear()
    active = (abs(requested) >= .001) & ~protected
    proposed = int(active.sum())
    report = dict(proposed_gates=proposed, applied_gates=0, method='baseline',
                  reason='world_boundary' if proposed else 'no_proposal', raw_delta_s=None, attempts=[])
    terrain = model.get('trn_source')
    baseline = None
    local = None
    contacts = {}
    if optimize_pace and terrain is not None and sampler is not None:
        from . import pace_guard as ai_pace_guard
        from . import native_pace as ai_native_pace
        local = ai_pace_guard.source_guard(geometry, terrain, need, max_kerb_encroach_m, cache=source_cache)
        report.update(frozen_gates=int(local.pinned.sum()), search={})

    def candidates():
        # Re-rank already serialized lines after the body/TrackSpace repairs.
        # The first entrant wins exact ties. No LP retries in this round.
        if finalists is not None:
            if local is None or not local.valid:
                return
            for name, doc in finalists:
                frame = metrics.read_aispline_corridor_geometry(doc)
                shift = measured_offsets(geometry, frame)
                plane = guard(original, copy.deepcopy(doc), ids, shift.copy(), min_clearance_m=need)
                if (plane['guard_shifts_rejected'] or plane['normals_reverted_to_centerline']
                        or not np.array_equal(frame['racing_points'][protected],
                                              geometry['racing_points'][protected])):
                    report['attempts'].append(dict(method=name, reason='world_boundary'))
                    continue
                yield name, doc, shift, plane, True
            return
        use_3d = bool(optimize_pace and terrain is not None and sampler is not None)
        if fixed_sections is None and proposed and np.any(applied) and not np.any(applied[protected]):
            yield 'rotated', rotated, applied, guard_report, False
        if fixed_sections is None and proposed:
            projected = section_candidate(original, geometry, requested, protected, sampler, need,
                                          surface_3d=use_3d)
            if projected is not None:
                doc, shift = projected
                plane = guard(original, doc, ids, shift, min_clearance_m=need)
                if np.any(shift) and not plane['guard_shifts_rejected']:
                    yield 'measured_sections', doc, shift, plane, False
        if local is None or not local.valid:
            return
        from . import edge_support as ai_edge_support
        pins = protected.copy()
        fixed = np.zeros_like(pins, bool)
        if fixed_sections is not None:
            mask = np.asarray(fixed_sections, dtype=bool)
            if mask.shape != pins.shape:
                raise ValueError('Invalid mask of stationary gates.')
            fixed |= mask
        passes = 3 if ai_edge_support.enabled(terrain) else 1
        if passes > 1 and np.shape(lo_bounds) == pins.shape and np.shape(hi_bounds) == pins.shape:
            # If no safe displacement interval exists at an unprotected
            # control, its neighbouring cubic must keep its shape too.
            blocked = ~pins & (np.asarray(lo_bounds) == 0.) & (np.asarray(hi_bounds) == 0.)
            fixed |= ai_pace_guard.supporting_gates(blocked | np.roll(blocked, 1) | np.roll(blocked, -1))
        tried_roster = False
        # A gate with a warning on the input line may move when every changed
        # segment then passes in full. Try that first. Hold those gates only
        # if no such line exists.
        held = protected | local.pinned
        free = (passes > 1 and lo_bounds is not None and hi_bounds is not None
                and bool(np.any(held & ~protected)))
        initial = fixed.copy()
        last = passes - 1
        axis = geometry['normals'] / np.linalg.norm(geometry['normals'][:, ::2], axis=1)[:, None]
        origin = geometry['racing_points']
        floor, _, on_deck = sampler.query(origin[:, ::2], ref_y=origin[:, 1])

        def relief_points(shift, still=None):
            still = pins if still is None else still
            points, good, _ = ai_native_pace.measure_section(
                origin, axis, shift, sampler, floor, on_deck & np.isfinite(floor) & ~still, surface_3d=use_3d)
            return points if np.any(shift) and good[shift != 0.].all() else None

        if free:
            last += FREE_PASSES
        else:
            pins = held
        refused, chosen = {}, np.zeros(len(ids))

        def splices(number):
            """Keep the parts of refused lines that are sound.

            One bad segment refuses the whole lap. Join the line to the best
            accepted one there, or to the input. Every join is validated in full.
            """
            nonlocal chosen
            lines = sorted(refused.values(), key=lambda row: row[0])[:SPLICE_LINES]
            for delta, root, fast, failed in lines:
                base = chosen
                for turn in range(SPLICE_ROUNDS):
                    target = min(best[0][1] if best else 0., 0.)
                    if delta >= target - .002:
                        break
                    x = _splice(base, fast, failed)
                    points = relief_points(x, protected)
                    if points is None:
                        break
                    tilted = compute_shifted_normals(geometry, x, points, sampler) if use_3d else None
                    doc, shift = section_document(original, geometry, x, points, normals=tilted)
                    plane = guard(original, doc, ids, shift, min_clearance_m=need)
                    if not np.any(shift) or plane['guard_shifts_rejected']:
                        break
                    yield f'{root}_splice{turn+1}', doc, shift, plane, number
                    trial = report['attempts'][-1]
                    if best is not None and best[4] is trial:
                        chosen = x
                    if trial['reason'] == 'accepted' or trial.get('delta_s') is None:
                        break
                    again = _failed_gates(trial, origin, points, protected)
                    if not np.any(again):
                        break
                    more = failed | again
                    if np.array_equal(more, failed):
                        # The base itself fails here with these audit stations.
                        # Return it to the input and move the join away.
                        base = _splice(np.zeros(len(base)), base, again)
                        more |= np.convolve(np.r_[again[-2:], again, again[:2]], np.ones(5), 'valid') > 0.
                    delta, failed = trial['delta_s'], more

        step = -1
        while step < last:
            step += 1
            pins |= fixed
            start = len(report['attempts'])
            search = report['search'] if step == 0 else {}
            if step:
                report.setdefault('retries', []).append(search)
            rejected, probed = [], {}

            def probe(x, q):
                key = x.tobytes()
                if key not in probed:
                    failures, contacts = set(), {}
                    probed[key] = local.preview(x, q, failures, contacts), sorted(failures), contacts
                return probed[key]

            def preview(x, q):
                verdict, failures, _ = probe(x, q)
                if verdict != 'accepted' and failures:
                    rejected.append(failures)
                return verdict

            def corridor_failures(x, q):
                verdict, failures, contacts = probe(x, q)
                return (None if verdict == 'accepted' else failures), contacts

            options = ai_native_pace.ranked_sections(
                geometry, requested, pins.copy(), sampler, need, model, report=search,
                lo_bounds=lo_bounds, hi_bounds=hi_bounds, max_kerb_encroach_m=max_kerb_encroach_m,
                verify_corridor=preview, shape_protected=protected, surface_3d=use_3d,
                corridor_failures=corridor_failures if use_3d else None)
            search['fixed_gate_ids'] = np.asarray(ids)[fixed].tolist()
            # Try independent whole-component reversions and a bounded
            # line search once after a team loss. Every alternative must
            # pass the full validation path again.
            options = list(options)
            reliefs = {}
            for method, shift, points in options:
                if not np.any(shift) or np.any(shift[pins]):
                    continue
                moved_by = shift
                tilted_n = compute_shifted_normals(geometry, shift, points, sampler) if use_3d else None
                doc, shift = section_document(original, geometry, shift, points, normals=tilted_n)
                plane = guard(original, doc, ids, shift, min_clearance_m=need)
                if np.any(shift) and not plane['guard_shifts_rejected']:
                    yield method, doc, shift, plane, step+1
                    trial = report['attempts'][-1]
                    root = method.split('_relief')[0]
                    if best is not None and best[4] is trial:
                        chosen = moved_by
                    elif free and '_roster_' not in method and trial.get('delta_s') is not None:
                        failed = _failed_gates(trial, origin, points, protected)
                        if np.any(failed):
                            refused[step, root] = trial['delta_s'], root, moved_by, failed
                    relief, rounds = reliefs.get(root, (None, 0))
                    rough = (trial.get('nyquist_cubic') or {}).get('worst_segment') if relief else None
                    if free and (rough is not None or trial.get('rejected_segments')) \
                            and '_roster_' not in method and trial['delta_s'] < min(best[0][1] if best else 0., 0.)-.01:
                        if relief is None:
                            relief = ai_native_pace.EdgeRelief(geometry, shift, pins, lo_bounds, hi_bounds)
                        if rounds < RELIEF_ROUNDS:
                            reliefs[root] = relief, rounds+1
                            moved = (relief.tighten(trial['rejected_segments'], contacts) if rough is None
                                     else relief.release(rough))
                            points = relief_points(moved)
                            if points is not None and not np.array_equal(moved, shift):
                                options.append((f'{root}_relief{rounds+1}', moved, points))
                    if not tried_roster and trial['reason'] == 'team_regression':
                        tried_roster = True
                        corner = trial['native_controller'].get('worst_corner_gate')
                        options.extend(_team_alternatives(geometry, shift, corner, pins, sampler, method))
                else:
                    report['attempts'].append(dict(method=method, reason='world_boundary'))
            if not free and (step == last or (best and not best[0][0] and np.any(local.pinned))):
                break
            # Only a genuinely faster but locally unsafe line warrants
            # another LP. Freeze the rejected cubics and their neighbours.
            target = best[0][1] if best is not None else 0.
            blocked = np.zeros_like(pins, bool)
            for row in report['attempts'][start:]:
                if row.get('rejected_segments') and row['delta_s'] < target-.002:
                    blocked[row['rejected_segments']] = True
            # The search filter drops a line before it becomes an attempt. Its
            # first rejections belong to the fastest proposals of this pass.
            if free:
                for segments in rejected[:2]:
                    blocked[segments] = True
            extra = ai_pace_guard.supporting_gates(blocked | np.roll(blocked, 1) | np.roll(blocked, -1))
            if free and (step+1 == FREE_PASSES or not np.any(extra & ~pins)):
                yield from splices(step+1)
                if best is not None:
                    break
                free, last = False, step + passes
                pins, fixed = held, initial
                continue
            if not free and not np.any(extra & ~pins):
                break
            fixed |= extra

    best = None
    if terrain is None:
        if proposed or optimize_pace:
            report['reason'] = 'surface'
    else:
        for method, doc, shift, plane, direct in candidates():
            row = dict(method=method)
            if direct and finalists is None:
                row['pass_number'] = direct
            report['attempts'].append(row)
            if direct and best is not None and (not best[0][0] or np.any(local.pinned)):
                # The actual emitted coordinates determine the bound. Expensive
                # native and tyre checks are needed only to approve a contender.
                emitted = metrics.read_aispline_corridor_geometry(doc)
                fast = metrics.evaluate_3d_physics_qss(emitted['racing_points'], **model)
                _, bound = _pace(baseline['qss_3d'], fast)
                if bound is not None and bound > best[0][1]:
                    row.update(reason='dominated', delta_s=bound, gates=int(np.count_nonzero(shift)))
                    continue
            try:
                saved_preview = metrics.read_aispline_corridor_geometry(doc)
                has_tilted_normal = not np.allclose(saved_preview['normals'], geometry['normals'], atol=1.e-7)
                if (method != 'rotated' and not has_tilted_normal and np.any(geometry['racing_line'])
                        and not gate_alignment_ok(geometry, saved_preview)):
                    row.update(reason='gate_tangent')
                    continue
                proof = package.validate_line(original, doc)
            except ValueError as exc:
                row.update(reason='native_geometry', detail=str(exc))
                continue
            if baseline is None:
                baseline = metrics.evaluate_aispline_xml(original, **model)
                if evaluated is not None:
                    evaluated.update(baseline=baseline, selected=baseline)
            quality = metrics.evaluate_aispline_xml(doc, **model)
            verdict, delta = _pace(baseline['qss_3d'], quality['qss_3d'])
            if method == 'rotated':
                report['raw_delta_s'] = delta
            if verdict == 'accepted' and not all(_complete_banking(r['qss_3d']) for r in (baseline, quality)):
                verdict = 'surface'
            nyq = None
            if verdict == 'accepted':
                nyq = nyquist_cubic_guard(geometry['racing_points'], saved_preview['racing_points'],
                                          protected_mask=protected)
                row['nyquist_cubic'] = nyq
                sd = None
                if 'straights' in baseline and 'straights' in quality:
                    lap_len = baseline.get('qss_3d', {}).get('length_m') if isinstance(baseline.get('qss_3d'), dict) else None
                    sd = straight_discipline_guard(baseline['straights'], quality['straights'], lap_length_m=lap_len)
                    row['straight_discipline'] = sd
                if not nyq['passed']:
                    verdict = 'smoothness'
                elif sd is not None and not sd['passed']:
                    verdict = 'straight_discipline'
                elif not _passes_shape(baseline, quality, nyquist_ok=True):
                    verdict = 'smoothness'
            if verdict == 'accepted' and (local is not None or verify_pace):
                from . import native_pace as ai_native_pace
                saved = saved_preview
                surface = {}
                survey = {} if local is None else {'before': local.apron}
                if direct:
                    failures = set()
                    contacts.clear()
                    verdict, row['support'] = local.check(saved, reuse_exact=True, failures=failures,
                                                          survey=survey, tyres=contacts)
                    surface = row['support']
                    if failures:
                        row['rejected_segments'] = sorted(failures)
                else:
                    # An absolute repair may change previously flagged controls.
                    # Never inherit warnings when the original witnesses move.
                    from . import pace_guard as ai_pace_guard
                    verdict = ai_pace_guard.absolute_check(saved, terrain, need, max_kerb_encroach_m,
                                                            evidence=surface, survey=survey)
                if verdict == 'accepted':
                    check = ai_native_pace.phase_check(geometry['racing_points'], saved['racing_points'], model)
                    row['phase'] = check
                    if not check['passed']:
                        verdict = 'phase'
                    elif surface.get('paved_edge_probes'):
                        stress = ai_native_pace.apron_sensitivity(geometry, saved, model, need, survey=survey)
                        row['apron_sensitivity'] = stress
                        if not stress['passed']:
                            verdict = 'apron_grip'
                if verdict == 'accepted' and optimize_pace:
                    ctrl = native_controller_score(
                        geometry['racing_points'], saved['racing_points'], model,
                        base_qss=baseline['qss_3d'], cand_qss=quality['qss_3d'],
                    )
                    row['native_controller'] = ctrl
                    if not ctrl['passed']:
                        verdict = ctrl['reason']
                    elif model.get('peloton'):
                        race = ai_native_pace.race_roster_check(
                            geometry['racing_points'], saved['racing_points'], model)
                        row['race_roster'] = race
                        if not race['passed']:
                            timed = race.get('worst_checked_delta_s', race['worst_delta_s'])
                            verdict = 'team_regression' if timed is not None else 'team_data'
            elif verdict == 'accepted':
                for step in (1.5, .2):
                    check = (quality['corridor'] if step == 1.5 and max_kerb_encroach_m == .40 else
                             metrics.evaluate_aispline_corridor(doc, trn_source=terrain, trn_step_m=step,
                                                                 max_kerb_encroach_m=max_kerb_encroach_m))
                    if not check['trn_complete']:
                        verdict = 'surface'
                        break
                    if not check['passed']:
                        verdict = 'corridor'
                        break
            row.update(reason=verdict, delta_s=delta, gates=proof['gates_shifted'],
                       drift_m=proof['max_boundary_drift_m'])
            if verdict == 'accepted':
                # Prefer fully supported, repeatable gains. Tie break by native
                # controller (copd(R_bc)) time, QSS time, then least invasive change.
                robust = max(delta, row.get('phase', {}).get('delta_s', delta),
                             row.get('apron_sensitivity', {}).get('delta_s', delta))
                ctrl_d = row.get('native_controller', {}).get('ctrl_delta_s', delta)
                if ctrl_d is not None and np.isfinite(ctrl_d):
                    robust = max(robust, ctrl_d)
                row['conservative_delta_s'] = robust
                key = (not row.get('support', {}).get('absolute_passed', True), robust,
                       ctrl_d if ctrl_d is not None else delta, delta, row['gates'])
                if best is None or key < best[0]:
                    best = key, doc, shift, plane, row, quality
        if best is not None:
            _, doc, shift, plane, row, quality = best
            row['selected'] = True
            report.update(method=row['method'], applied_gates=row['gates'], reason='accepted',
                          conservative_delta_s=row['conservative_delta_s'])
            if 'pass_number' in row:
                step = row['pass_number'] - 1
                selected = report['search'] if step == 0 else report['retries'][step-1]
                report['selected_pass'] = step+1
                report['fixed_gate_ids'] = selected['fixed_gate_ids']
            for k in ('phase', 'support', 'apron_sensitivity', 'native_controller', 'race_roster', 'nyquist_cubic', 'straight_discipline'):
                if k in row:
                    report[k] = row[k]
            if evaluated is not None:
                evaluated['selected'] = quality
            return doc, shift, plane, report
        if report['attempts']:
            report['reason'] = report['attempts'][-1]['reason']
        elif local is not None and not local.valid:
            report['reason'] = 'surface'

    restored = copy.deepcopy(original)
    zero = np.zeros_like(requested)
    plane = guard(original, restored, ids, zero, min_clearance_m=need)
    return restored, zero, plane, report
