"""Move selected gates while preserving measured boundaries and height."""
import math

import numpy as np


def _estimate_surface_normals(P3, N3):
    f = np.roll(P3, -1, axis=0) - np.roll(P3, 1, axis=0)
    t = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
    up = np.cross(N3, t)
    un = np.linalg.norm(up, axis=1, keepdims=True)
    fallback = un[:, 0] < 1e-6
    up = np.divide(up, np.maximum(un, 1e-9))
    up[fallback] = np.array([0.0, 1.0, 0.0])
    return np.where(up[:, 1:2] < 0.0, -up, up)


def _world_strips(points, normals, lengths):
    return {key: points+normals*row[:,None] for key,row in lengths.items()}


def _fit_shifted_lengths(points, normals, old_strips, old_lengths, moved, shift):
    """Intersect the two incident measured segments with the candidate gate in XZ.
    The caller independently verifies the two continuous boundaries in XYZ.
    """
    lengths = {}
    pxz, ray = points[:,[0,2]], normals[:,[0,2]]
    def cross(a,b):
        return a[:,0]*b[:,1]-a[:,1]*b[:,0]
    for key, poly in old_strips.items():
        anchor = poly[:,[0,2]]
        expected = old_lengths[key]-shift
        best = expected.copy()
        difference = np.full(len(points),np.inf)
        for k in (-1,1):
            segment = np.roll(anchor,k,axis=0)-anchor
            delta = anchor-pxz
            det = cross(ray,segment)
            valid = np.isfinite(det) & (np.abs(det)>1e-10)
            t = np.divide(cross(delta,ray),det,out=np.zeros(len(points)),where=valid)
            length = np.divide(cross(delta,segment),det,out=np.zeros(len(points)),where=valid)
            d = abs(length-expected)
            use = valid & (t>=-1e-8) & (t<=1+1e-8) & (d<difference)
            best[use],difference[use] = length[use],d[use]
        lengths[key] = np.where(moved,best,old_lengths[key])
    return lengths


def shift_route_gates(gates, ids, off, need, *, trn_sampler=None, protected_ids=(), reorient_normals=True,
                      diagnostics=None):
    """Shift the route only where TRN, the gate frame and the measured XYZ boundaries agree."""
    from . import native_ai_curve as NC
    from . import boundary_drift as drift

    m = len(ids)
    off = np.asarray(off,dtype=float)
    if off.shape != (m,) or not np.isfinite(off).all():
        raise ValueError('Expected one finite offset per gate.')
    rows = [gates[i] for i in ids]
    p0 = np.array([[float(g.find('position').get(c)) for c in 'xyz'] for g in rows])
    n0 = np.array([[float(g.find('normal').get(c)) for c in 'xyz'] for g in rows])
    horizontal = np.linalg.norm(n0[:,[0,2]],axis=1)
    if np.any(horizontal < 1e-8):
        raise ValueError('Invalid native gate normal.')
    lengths = {}
    line_in = np.zeros(m)
    for i,g in enumerate(rows):
        for wp in g.findall('waypoints/waypoint'):
            key = wp.get('type')
            if key == 'racing_line':
                val = float(wp.get('length'))
                if np.isfinite(val):
                    line_in[i] = val
                continue
            if key not in lengths:
                lengths[key] = np.full(m,np.nan)
            lengths[key][i] = float(wp.get('length'))
    old_strips = _world_strips(p0,n0,lengths)
    protected = np.isin(ids,list(protected_ids))
    do_rotate = reorient_normals and m>=4
    left_lim = lengths['left_racing_limit']
    right_lim = lengths['right_racing_limit']
    if 'left_track_limit' in lengths:
        left_lim = np.maximum(left_lim, lengths['left_track_limit'])
    if 'right_track_limit' in lengths:
        right_lim = np.minimum(right_lim, lengths['right_track_limit'])
    lo = np.minimum((left_lim - line_in + need) * horizontal, 0.)
    hi = np.maximum((right_lim - line_in - need) * horizontal, 0.)
    applied = np.clip(off,lo,hi)
    applied[protected | (abs(applied)<1e-3)] = 0.
    proposed = applied.copy()
    def tangent(points):
        padded = np.vstack((points[-1:],points,points[:2]))
        t = NC.evaluate(NC.coefficients(padded),0.,1)
        return t / np.maximum(np.linalg.norm(t,axis=1)[:,None],1e-12)

    p0_line = p0 + n0 * line_in[:, None]
    if do_rotate and np.any(applied):
        t0 = tangent(p0_line)
        up0 = _estimate_surface_normals(p0_line,n0)
    if trn_sampler is not None and np.any(applied):
        ground0,_,hit_base = trn_sampler.query(p0_line[:,[0,2]],ref_y=p0_line[:,1])
        supported = np.asarray(hit_base,dtype=bool) & np.isfinite(ground0) & (abs(ground0-p0_line[:,1])<=.5)
        applied[~supported] = 0.
    retries = 0
    worst = 0.
    initial_drift = 0.
    initial_over = 0
    while np.any(applied):
        shifted = applied!=0
        shift = applied/horizontal
        p_line = p0_line + n0*shift[:,None]
        up = up0 if do_rotate else None
        if trn_sampler is not None:
            expected_ground = ground0+(p_line[:,1]-p0_line[:,1])
            y,u,hit = trn_sampler.query(p_line[:,[0,2]],ref_y=expected_ground)
            hit = supported & np.asarray(hit,dtype=bool) & np.isfinite(y) & (abs(y-expected_ground)<=.5)
            if do_rotate:
                hit &= np.isfinite(u).all(axis=1) & (np.linalg.norm(u,axis=1)>1e-8)
                up = np.where(hit[:,None],u,up0)
            if np.any(shifted & ~hit):
                applied[~hit] = 0.
                continue
            # Some native gate planes are authored above the asphalt. Move by
            # its measured change in elevation, preserving that authoring offset.
            p_line[shifted,1] = p0_line[shifted,1] + y[shifted]-ground0[shifted]
        n = n0.copy()
        rotated = np.zeros(m,dtype=bool)
        if do_rotate:
            t = tangent(p_line)
            tangent_error = abs(np.sum(n0*t,axis=1))
            native_error = abs(np.sum(n0*t0,axis=1))
            rotated = ~protected & (shifted | (tangent_error>np.maximum(native_error+1e-4,5e-4)))
            raw = np.cross(t,up)
            size = np.linalg.norm(raw,axis=1)
            raw *= np.where(np.sum(raw[:,[0,2]]*n0[:,[0,2]],axis=1)<0.,-1.,1.)[:,None]
            n[rotated] = raw[rotated]/np.maximum(size[rotated,None],1e-12)
        p = p_line - n * line_in[:, None]
        changed = shifted | rotated
        new_lengths = _fit_shifted_lengths(p,n,old_strips,lengths,changed,shift)
        errors = drift.per_gate(old_strips,_world_strips(p,n,new_lengths))
        if not retries:
            initial_drift = float(np.max(errors))
            initial_over = int(np.count_nonzero(errors>=.001))
        bad = errors >= 0.00099  # leave headroom for serialization
        if do_rotate:
            bad |= rotated & (size<1e-6)
        for key in ('left_racing_limit','right_racing_limit','left_track_limit','right_track_limit'):
            if key in lengths:
                base_clear = np.abs(lengths[key]-line_in)
                reference = np.minimum(need,base_clear)
                new_clear = np.abs(new_lengths[key]-line_in)
                same_side = (lengths[key]-line_in)*(new_lengths[key]-line_in)>=0.0
                bad |= changed & ((new_clear<reference-1e-6) | ~same_side)
        if not np.any(bad):
            worst = float(np.max(errors))
            for i in np.flatnonzero(changed):
                g = rows[i]
                if shifted[i]:
                    for c,v in zip('xyz',p[i]):
                        g.find('position').set(c,f'{v:.12g}')
                if rotated[i]:
                    for c,v in zip('xyz',n[i]):
                        g.find('normal').set(c,f'{v:.12g}')
                for wp in g.findall('waypoints/waypoint'):
                    if wp.get('type') in new_lengths:
                        wp.set('length',f"{new_lengths[wp.get('type')][i]:.12g}")
            break
        # A knot's normal depends on its adjacent centers. Recompute the whole
        # tangent stencil after reducing a failed proposal, before publishing any XML.
        affected = bad | np.roll(bad,1) | np.roll(bad,-1) | np.roll(bad,2) | np.roll(bad,-2)
        if not np.any(affected & shifted):
            raise ValueError('Unreliable XYZ boundary profile outside the edited sections.')
        if retries >= 8:
            # Drop connected offsets at the failing stencil. Other independent
            # stretches of the lap retain their verified proposals.
            active = applied != 0
            while True:
                region = affected | (active & (np.roll(affected,1)|np.roll(affected,-1)))
                if np.array_equal(region,affected): break
                affected = region
            applied[affected] = 0.
        else:
            applied[affected] *= .25
            applied[abs(applied)<1e-3] = 0.
        retries += 1
    if diagnostics is not None:
        diagnostics.update(shifts_rejected=int(np.count_nonzero((proposed!=0)&(applied==0))),
                           shifts_reduced=int(np.count_nonzero((applied!=0)&(abs(applied)<abs(proposed)))),
                           proposed_drift_bound_m=initial_drift if np.isfinite(initial_drift) else None,
                           proposed_gates_over_drift_limit=initial_over,
                           boundary_drift_space='world_xyz',max_boundary_drift_m=worst)
    return applied
