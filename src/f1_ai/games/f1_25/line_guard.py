"""Limit edits at pit branches and verify the resulting gate planes."""
import numpy as np


def protected_main_gates(root, *, stencil_radius=1):
    """Main-route gates touching pit fork/join cubic stencils (matching race_ai.line_pit_scope; radius=3 for T-08 OCP)."""
    routes = root.find('routes')
    if routes is None:
        return set()
    pits = [r for r in routes if r.get('type') == 'pit']
    if not pits:
        return set()
    main, = [r for r in routes if r.get('type') == 'track']
    links = {int(e.get('id')): e for e in root.find('links')}
    medges = [links[i] for i in range(int(main.get('from_link')), int(main.get('to_link')) + 1)]
    main_ids = [int(e.get('to_gate')) for e in medges]
    id_to_idx = {gid: idx for idx, gid in enumerate(main_ids)}
    n = len(main_ids)
    protected = set()
    rad = max(1, int(stencil_radius))
    for pit in pits:
        pedges = [links[i] for i in range(int(pit.get('from_link')), int(pit.get('to_link')) + 1)]
        fork_g = int(pedges[0].get('from_gate'))
        join_g = int(pedges[-1].get('to_gate'))
        protected.update((fork_g, join_g))
        protected.update(int(e.get('from_gate')) for e in medges if int(e.get('to_gate')) == fork_g)
        protected.update(int(e.get('to_gate')) for e in medges if int(e.get('from_gate')) == join_g)
        if rad > 1 and n > 0:
            for anchor in (fork_g, join_g):
                if anchor in id_to_idx:
                    ci = id_to_idx[anchor]
                    for d in range(-rad, rad + 1):
                        protected.add(main_ids[(ci + d) % n])
    return protected


def _segments_intersect_xz(a0, a1, b0, b1):
    """Return True if open/closed 2D XZ segments (a0,a1) and (b0,b1) cross."""
    r = a1 - a0
    s = b1 - b0
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) <= 1e-10:
        return False
    qp = b0 - a0
    t = float((qp[0] * s[1] - qp[1] * s[0]) / denom)
    u = float((qp[0] * r[1] - qp[1] * r[0]) / denom)
    return (1e-4 < t < 1.0 - 1e-4) and (1e-4 < u < 1.0 - 1e-4)


def _guard_shifted_gate_planes(old_root, new_root, ids, applied, *, max_drift_m=1e-3, min_clearance_m=None,
                               allow_3d_banking_tilt=False):
    """Check clearance, crossing and continuous boundary drift on the final gate data."""
    from . import boundary_drift as drift
    from . import line_validation as V4
    old = {int(g.get('id')):g for g in old_root.find('gates')}
    new = {int(g.get('id')):g for g in new_root.find('gates')}
    original = drift.geometry(old,ids)
    before = np.asarray(applied).copy()
    protected = protected_main_gates(old_root,stencil_radius=0)
    def span(g):
        p,n = [np.array([float(g.find(k).get(c)) for c in 'xz']) for k in ('position','normal')]
        w = {e.get('type'):float(e.get('length')) for e in g.findall('waypoints/waypoint')}
        return (p+n*w.get('left_track_limit',w['left_racing_limit']),
                p+n*w.get('right_track_limit',w['right_racing_limit']))
    def crossings(gates):
        spans = [span(gates[i]) for i in ids]
        return {i for i in range(len(ids)) if _segments_intersect_xz(*spans[i],*spans[(i+1)%len(ids)])}
    def changes(g,j):
        return any(g.find(k).attrib != old[ids[j]].find(k).attrib for k in ('position','normal')) or any(
            x.attrib!=y.attrib for x,y in zip(g.find('waypoints'),old[ids[j]].find('waypoints'),strict=True))
    def restore(j):
        a,b = old[ids[j]],new[ids[j]]
        for k in ('position','normal'):
            b.find(k).attrib = dict(a.find(k).attrib)
        for x,y in zip(a.find('waypoints'),b.find('waypoints'),strict=True):
            y.attrib = dict(x.attrib)
        applied[j] = 0.
    initially_changed = np.array([changes(new[gid],j) for j,gid in enumerate(ids)])
    blocked = np.array([gid in protected for gid in ids])
    for j in np.flatnonzero(blocked & initially_changed):
        restore(j)
    original_cross = crossings(old)
    changed_normals = [j for j, gid in enumerate(ids)
                       if old[gid].find('normal').attrib != new[gid].find('normal').attrib]
    def _nvec(g):
        return np.array([float(g.find('normal').get(c)) for c in 'xyz'], dtype=float)
    banking_tilt_mode = bool(allow_3d_banking_tilt) or (
        bool(changed_normals)
        and all(V4._is_azimuth_banking_tilt(_nvec(old[ids[j]]), _nvec(new[ids[j]])) for j in changed_normals)
        and any(abs(float(_nvec(new[ids[j]])[1] - _nvec(old[ids[j]])[1])) > 1e-6 for j in changed_normals)
    )
    original_cmp = V4._geometry_xz(original) if banking_tilt_mode else original
    drift_space = 'world_xz_3d_banked' if banking_tilt_mode else 'world_xyz'
    def bad_rows():
        cur_geom = drift.geometry(new,ids)
        errors = drift.per_gate(original_cmp, V4._geometry_xz(cur_geom) if banking_tilt_mode else cur_geom)
        bad = errors >= max_drift_m
        if min_clearance_m is not None:
            for i in np.flatnonzero(initially_changed):
                a, b = old[ids[i]], new[ids[i]]
                rl_old = next((float(w.get('length')) for w in a.find('waypoints') if w.get('type') == 'racing_line'), 0.0)
                rl_new = next((float(w.get('length')) for w in b.find('waypoints') if w.get('type') == 'racing_line'), 0.0)
                for x, y in zip(a.find('waypoints'), b.find('waypoints'), strict=True):
                    if x.get('type') not in ('left_racing_limit', 'right_racing_limit', 'left_track_limit', 'right_track_limit'):
                        continue
                    old_clear = abs(float(x.get('length')) - rl_old)
                    target = min(min_clearance_m, old_clear)
                    new_clear = abs(float(y.get('length')) - rl_new)
                    same_side = (float(x.get('length')) - rl_old) * (float(y.get('length')) - rl_new) >= 0.0
                    if new_clear < target - 1e-6 or not same_side:
                        bad[i] = True
        crossed = crossings(new)
        for i in crossed-original_cross:
            bad[[i,(i+1)%len(ids)]] = True
        return bad,errors,crossed

    bad,errors,crossed = bad_rows()
    adjusted = np.flatnonzero(bad & initially_changed & ~blocked) if not banking_tilt_mode else np.empty(0, dtype=int)
    for i in adjusted:
        # Try the original lateral plane at the terrain-corrected center. The
        # XYZ check below still rejects a center vertically detached from it.
        a,b = old[ids[i]],new[ids[i]]
        b.find('normal').attrib = dict(a.find('normal').attrib)
        horizontal = np.hypot(*(float(a.find('normal').get(c)) for c in 'xz'))
        for x,y in zip(a.find('waypoints'),b.find('waypoints'),strict=True):
            if x.get('type')!='racing_line':
                y.set('length',f"{float(x.get('length'))-applied[i]/horizontal:.12g}")
    if len(adjusted):
        bad,errors,crossed = bad_rows()
        if len(ids)>=4:
            from . import native_ai_curve as NC
            p0_arr = np.array([[float(old[g].find('position').get(c)) for c in 'xyz'] for g in ids])
            t0 = NC.evaluate(NC.coefficients(np.vstack((p0_arr[-1:], p0_arr, p0_arr[:2]))), 0., 1)
            t0 /= np.linalg.norm(t0, axis=1)[:, None]
            p = np.array([[float(new[g].find('position').get(c)) for c in 'xyz'] for g in ids])
            t = NC.evaluate(NC.coefficients(np.vstack((p[-1:],p,p[:2]))),0.,1)
            t /= np.linalg.norm(t,axis=1)[:,None]
            for i in adjusted:
                n0_vec = np.array([float(old[ids[i]].find('normal').get(c)) for c in 'xyz'])
                native_err = abs(float(n0_vec @ t0[i]))
                n = np.array([float(new[ids[i]].find('normal').get(c)) for c in 'xyz'])
                if applied[i] and abs(n @ t[i]) > max(native_err + 1e-4, 5e-4):
                    bad[i] = True
    if np.any(bad):
        # Restoring a center changes both adjacent BuildGraph tangent stencils.
        # Roll back connected modified gates, leaving independent stretches intact.
        affected = bad | np.roll(bad,1) | np.roll(bad,-1)
        while True:
            expanded = affected | (initially_changed & (np.roll(affected,1)|np.roll(affected,-1)))
            if np.array_equal(expanded,affected): break
            affected = expanded
        for i in np.flatnonzero(affected & initially_changed):
            restore(i)
        bad,errors,crossed = bad_rows()
        if np.any(bad):
            raise ValueError('Could not preserve the route boundaries in world space.')
    return dict(gate_plane_crossings=len(crossed),max_boundary_drift_m=float(np.max(errors)),
                boundary_drift_space=drift_space,normals_reverted_to_centerline=len(adjusted),
                guard_shifts_rejected=int(np.count_nonzero((before!=0)&(np.asarray(applied)==0))))
