"""Local, speed-dependent TRN kerb screening in game XYZ (Y is up).

The trial follows the supplied heading through a short swept tyre/body envelope.
Speed, available downward normal acceleration and loaded floor clearance are
scenario inputs. No tyre or suspension contact state is inferred from absence
of a collision or from a white-line waypoint.
"""
import math
import weakref

import numpy as np

from . import edge_support as Edge
from . import terrain as TR


WHEELS = ('FL', 'FR', 'RL', 'RR')
G = 9.80665
DECK_WINDOW_M = Edge.DECK_WINDOW_M
FOLLOW_CHORD_M = 0.30  # physical finite-difference length on either side, independent of sample step
_INDICES = weakref.WeakKeyDictionary()
_EXITS = weakref.WeakKeyDictionary()


def _widths(value):
    if isinstance(value, dict):
        return {key: float(value[key]) for key in WHEELS}
    return {key: float(value) for key in WHEELS}


def _clip(poly, axis, limit, sign):
    """Clip an XYZ triangle/polygon in the local vehicle frame against a plane."""
    if not len(poly):
        return poly
    dist = sign * (poly[:, axis] - limit)
    if (dist >= -1.e-9).all():
        return poly
    if (dist < -1.e-9).all():
        return poly[:0]
    out = []
    for i, current in enumerate(poly):
        previous = poly[i - 1]
        a, b = dist[i - 1], dist[i]
        if (a < 0) != (b < 0):
            out.append(previous + (current - previous) * (a / (a - b)))
        if b >= 0:
            out.append(current)
    return np.asarray(out).reshape(-1, 3)


def _inside(tri, s0, s1, l0, l1, h0, h1):
    poly = tri
    for axis, a, b in ((0, s0, s1), (1, l0, l1), (2, h0, h1)):
        poly = _clip(_clip(poly, axis, a, 1), axis, b, -1)
        if not len(poly):
            break
    return poly


def _hazards(road):
    cached = _INDICES.get(road)
    if cached is not None:
        return cached
    mask = np.zeros(len(road.t), bool)
    if road.codes is not None:
        for code in np.unique(road.codes):
            if TR.barrier_material(code):
                mask |= road.codes == code
    kerbs = road.t[road.kinds == TR.KIND_KERB]
    tris = np.concatenate((kerbs, road.t[mask], road.wall_tris, road.low_barrier_tris))
    # Reuse the TRN binning implementation, including its fast path for single-cell faces.
    proxy = TR.TrnRoadSource(tris, np.zeros((len(tris),3)), np.zeros(len(tris),np.uint8), cell=road.cell)
    cached = (tris, len(kerbs), proxy._ensure_bins(), tris.min(axis=1), tris.max(axis=1))
    _INDICES[road] = cached
    return cached


def _in_box(index, lo, hi, cell):
    _, _, bins, tlo, thi = index
    a = np.floor(lo[[0,2]] / cell).astype(int)
    b = np.floor(hi[[0,2]] / cell).astype(int)
    chunks = [bins[(i,j)] for i in range(a[0], b[0]+1) for j in range(a[1], b[1]+1) if (i,j) in bins]
    if not chunks:
        return np.empty(0, int)
    ids = np.unique(np.concatenate(chunks))
    return ids[((thi[ids] >= lo) & (tlo[ids] <= hi)).all(axis=1)]


def _query(road, pts, ref, triangle_index=None):
    kwargs = {} if triangle_index is None else dict(triangle_index=triangle_index)
    y, normal, kind, hit = road.query_surface(pts, ref_y=ref, window_y=DECK_WINDOW_M, **kwargs)
    # query_surface has a nearest-deck fallback for other callers. A hole with
    # a bridge or road below is a missing sample here.
    return y, normal, kind, hit & (np.abs(y - ref) <= DECK_WINDOW_M)


def _survey(road, pts, ref, right, triangle_index=None):
    """Return contact height/direction relative to nearest same-deck ROAD tangent plane."""
    y, normal, kind, hit = _query(road, pts, ref, triangle_index)
    plane = np.full(len(pts),np.nan)
    rise = np.full(len(pts),np.nan)
    angle = np.full(len(pts),np.nan)
    # ROAD itself supports its own tangent. Other classes are compared against
    # physical ROAD only. Stop a reference ray across any unmeasured gap, grass or runoff.
    direct = hit & (kind == TR.KIND_ROAD)
    plane[direct], rise[direct], angle[direct] = y[direct], 0., 0.
    # Only kerb rise is used by this screen. A Main apron uses its own full
    # transverse section below, never the eighteen tangent-plane search rays.
    idx = np.flatnonzero(hit & ((kind==TR.KIND_KERB) if triangle_index is not None else ~direct))
    if len(idx):
        distances = np.array([-.10,.10,-.25,.25,-.50,.50,-.80,.80,-1.2,1.2,
                              -1.6,1.6,-2.,2.,-2.5,2.5,-3.,3.])
        refs = pts[idx,None,:] + distances[None,:,None]*right
        ry, rn, rk, rhit = _query(road, refs.reshape(-1,2), np.repeat(ref[idx],len(distances)))
        ry, rn = ry.reshape(refs.shape[:2]), rn.reshape(*refs.shape[:2],3)
        rhit, rk = rhit.reshape(refs.shape[:2]), rk.reshape(refs.shape[:2])
        connected = rhit & ((rk==TR.KIND_ROAD) | (rk==TR.KIND_KERB))
        for side in (0,1):
            connected[:,side::2] = np.logical_and.accumulate(connected[:,side::2],axis=1)
        road_ref = connected & (rk==TR.KIND_ROAD) & (rn[:,:,1]>.2)
        rows = np.flatnonzero(road_ref.any(axis=1))
        cols = np.argmax(road_ref[rows],axis=1)
        ni = rn[rows,cols]
        target = idx[rows]
        xz_delta = pts[target]-refs[rows,cols]
        plane[target] = ry[rows,cols] - np.sum(xz_delta*ni[:,[0,2]],axis=1)/ni[:,1]
        rise[target] = (y[target]-plane[target])*ni[:,1]
        angle[target] = np.rad2deg(np.arccos(np.clip(np.sum(normal[target]*ni,axis=1),-1.,1.)))
    return y, kind, hit, rise, angle


def _frame(center, forward, right, grade, crossfall, tri):
    delta = tri - center
    s = delta[..., [0,2]]@forward
    lateral = delta[..., [0,2]]@right
    return np.stack((s, lateral, delta[...,1] - grade*s - crossfall*lateral),axis=-1)


def _reason(code, *, wheel=None, s=None, lateral=None):
    return dict(code=code, wheel=wheel, offset_m=None if s is None else float(s),
                lateral_m=None if lateral is None else float(lateral))


def _unique_reasons(rows):
    seen = set()
    result = []
    for row in rows:
        key = (row['code'],row['wheel'])
        if key not in seen:
            result.append(row)
            seen.add(key)
    return result


def _lane_intervals(tris, lane, extent):
    """Midpoints of every floor-triangle interval on a tyre probe, including gaps."""
    if not len(tris):
        return []
    sel = ((tris[:,:,1].min(axis=1)<=lane) & (tris[:,:,1].max(axis=1)>=lane) &
           (tris[:,:,2].min(axis=1)<=DECK_WINDOW_M) & (tris[:,:,2].max(axis=1)>=-DECK_WINDOW_M))
    a = tris[sel]
    b = np.roll(a,1,axis=1)
    span = b[:,:,1]-a[:,:,1]
    t = np.divide(lane-a[:,:,1],span,out=np.full_like(span,np.nan),where=abs(span)>1.e-10)
    crosses = a[:,:,0]+t*(b[:,:,0]-a[:,:,0])
    ends = np.r_[crosses[(t>=0)&(t<=1)], a[:,:,0][abs(a[:,:,1]-lane)<1.e-9]]
    cuts = np.unique(np.clip(np.r_[-extent,extent,ends],-extent,extent))
    return (cuts[1:]+cuts[:-1])[np.diff(cuts)>1.e-8]*.5


def _strip_offsets(tris, lo, hi, extent, offsets):
    """Include the interior of short patches between the tyre profiles."""
    near = ((tris[:,:,0].min(axis=1)<=extent) & (tris[:,:,0].max(axis=1)>=-extent)
            & (tris[:,:,1].min(axis=1)<=hi) & (tris[:,:,1].max(axis=1)>=lo)
            & (tris[:,:,2].min(axis=1)<=1.1) & (tris[:,:,2].max(axis=1)>=-DECK_WINDOW_M))
    a = tris[near]
    b = np.roll(a,1,axis=1)
    span = b[:,:,1]-a[:,:,1]
    cuts = [[-extent,extent], a[:,:,0][(a[:,:,1]>=lo) & (a[:,:,1]<=hi)]]
    for lane in (lo,hi):
        t = np.divide(lane-a[:,:,1],span,out=np.full_like(span,np.nan),where=abs(span)>1.e-10)
        cuts.append((a[:,:,0]+t*(b[:,:,0]-a[:,:,0]))[(t>0)&(t<1)])
    cuts = np.unique(np.clip(np.concatenate(cuts), -extent, extent))
    extra = (cuts[1:]+cuts[:-1])[np.diff(cuts)>1.e-8]*.5
    return np.unique(np.r_[offsets, extra])


def _paved_strip(road, name, center, peer, forward, right, grade, crossfall, tire,
                 offsets, ids, error, floor_tris, extent):
    """Prove every affected section, including off-grid triangle witnesses.

    The full outside-to-outside section includes all three tread probes. This
    also rejects a paved sliver followed by another road under the same tyre.
    Both contact patches and the centre must be on the expected deck.
    """
    other, half_width = peer
    sign = 1. if name[1]=='R' else -1.
    delta = (center-other)[[0,2]]
    shift_s = delta@forward
    if (sign*(delta@right)<=tire+half_width or abs(shift_s+(center[1]-other[1])*grade)>1.e-4
            or (ids<0).any() or not np.isin(road.codes[ids], Edge.PAVED).all()
            or not (np.abs(error)<=Edge.MAX_HEIGHT_M).all()):
        return False
    # A true 3D axle need not project perpendicular to travel on a banked
    # slope. Move the opposite witness to the exact same XZ section.
    other = other + shift_s*np.array([forward[0],grade,forward[1]])
    lo, hi = sorted((-(delta@right)-sign*half_width, sign*tire))
    s = _strip_offsets(floor_tris, lo, hi, extent, offsets)
    n = len(s)
    shift = s[:,None]*forward
    inside = other[[0,2]]+shift-sign*half_width*right
    outside = center[[0,2]]+shift+sign*tire*right
    middle = .5*(center+other)
    pts = np.vstack((inside, middle[[0,2]]+shift, outside))
    expected = np.r_[other[1]+s*grade-sign*half_width*crossfall,
                     middle[1]+s*grade, center[1]+s*grade+sign*tire*crossfall]
    faces = np.empty(3*n, np.int64)
    y, up, kind, hit = _query(road, pts, expected, faces)
    if (not (hit & (faces>=0) & (abs(y-expected)<=Edge.MAX_HEIGHT_M)).all()
            or not (kind[:2*n]==TR.KIND_ROAD).all()
            or not (kind[2*n+np.searchsorted(s, offsets)]==TR.KIND_RUNOFF).all()
            or not np.isin(road.codes[faces[:2*n]], Edge.ROAD).all()):
        return False
    # A transverse proof alone misses a longitudinal step from -39 to +39 mm.
    # Use one affine datum across every tread and sub-grid witness of this
    # tyre, including adjacent ROAD/KERB and the extra outside sections.
    outer_error = y[2*n:]-expected[2*n:]
    spread = max(error.max(), outer_error.max())-min(error.min(), outer_error.min())
    if spread>Edge.MAX_HEIGHT_M+1.e-9:
        return False
    # Extra intervals may lie before or after a tapered apron.
    return bool(Edge.measured_band(road, outside, inside, y[:n], up[:n], paved_only=False,
                                   outer_witness=(faces[2*n:], y[2*n:])).all())


def _screen_wheel(road, name, center, forward, right, grade, crossfall, tire,
                  extent, step, hazards, floor_tris, speed, load, floor, *, peer=None):
    lanes = [-tire, 0., tire]
    witness = []
    for tri in hazards:
        poly = _inside(tri,-extent,extent,-tire,tire,-DECK_WINDOW_M,DECK_WINDOW_M)
        if len(poly):
            mid = poly.mean(axis=0)
            # Detect features narrower or shorter than the regular tyre grid.
            witness.extend(poly[:,:2]*.9999 + mid[:2]*.0001)
            witness.append(mid[:2])
            if not any(poly[:,1].min() <= a <= poly[:,1].max() for a in lanes):
                lanes.append(float(mid[1]))
    n = math.ceil(extent/step)
    station = np.linspace(-extent,extent,2*n+1)
    ds = extent/n
    lanes = np.asarray(lanes)
    for lane in lanes:
        witness.extend((s,lane) for s in _lane_intervals(floor_tris,lane,extent))
    along = np.broadcast_to(station,(len(lanes),len(station))).ravel()
    lat = np.repeat(lanes,len(station))
    regular_size = len(along)
    if witness:
        extra = np.unique(np.asarray(witness),axis=0)
        along = np.r_[along,extra[:,0]]
        lat = np.r_[lat,extra[:,1]]
    pts = center[[0,2]] + along[:,None]*forward + lat[:,None]*right
    ref = center[1] + along*grade + lat*crossfall
    ids = None if peer is None else np.empty(len(pts), np.int64)
    surface_y, kind, hit, rise, angle = _survey(road, pts, ref, right, ids)
    kerb = hit & (kind == TR.KIND_KERB)
    observed = kerb & np.isfinite(rise)
    unsafe, unknown = [], []

    def at(code, index):
        return _reason(code,wheel=name,s=along[index],lateral=lat[index])

    if (~hit).any():
        unknown.append(at('missing_surface', np.flatnonzero(~hit)[0]))
    if (kerb & ~observed).any():
        unknown.append(at('missing_road_plane', np.flatnonzero(kerb & ~observed)[0]))
    runoff = hit & (kind==TR.KIND_RUNOFF)
    off = hit & (kind==TR.KIND_OFFTRACK)
    ordinary = (ids is not None and (hit & (ids>=0) & (kind==TR.KIND_ROAD)).all()
                and (abs(surface_y-ref)<=Edge.MAX_HEIGHT_M).all()
                and np.ptp(surface_y-ref)<=Edge.MAX_HEIGHT_M+1.e-9
                and np.isin(road.codes[ids], Edge.ROAD).all())
    paved = None
    if runoff.any():
        reason = at('runoff_in_wheel_path', np.flatnonzero(runoff)[0])
        if ids is not None and _paved_strip(road,name,center,peer,forward,right,grade,crossfall,tire,
                                           along[runoff],ids[runoff],surface_y-ref,
                                           floor_tris,extent):
            paved = (reason,int(runoff.sum()))
        else:
            unsafe.append(reason)
    if off.any():
        # OFFTRACK also represents unrecognised FourCCs. They cannot establish
        # a surface type, traction or an actual mechanical failure.
        unknown.append(at('offtrack_or_unknown_material',np.flatnonzero(off)[0]))
    worst = max_rise = min_relief = max_angle = None
    if observed.any():
        worst = int(np.argmax(np.where(observed,np.abs(rise),-1.)))
        max_rise = max(0.,float(rise[observed].max()))
        min_relief = min(0.,float(rise[observed].min()))
        max_angle = float(angle[observed].max())
        high = observed & ((abs(rise)>.06) | ((angle>10.) & (abs(rise)>.025)) | (angle>28.))
        marginal = observed & ((abs(rise)>.04) | ((angle>8.) & (abs(rise)>.025)))
        if high.any():
            unsafe.append(at('raised_or_steep_kerb', np.flatnonzero(high)[0]))
        elif marginal.any():
            unknown.append(at('marginal_kerb_geometry',np.flatnonzero(marginal)[0]))
    # Different neighbouring road triangles can have different tilts. Differentiating
    # their extrapolated planes invents bumps on a perfectly smooth kerb. Use one
    # affine datum per ray and the actual contact heights, including attached road.
    traversable = hit & ((kind==TR.KIND_ROAD) | (kind==TR.KIND_KERB))
    if paved is not None:
        traversable |= runoff
    heights = np.where(traversable,surface_y-ref,np.nan)[:regular_size].reshape(len(lanes),-1)
    k = kerb[:regular_size].reshape(len(lanes),-1)
    jump = np.where(k[:,1:] | k[:,:-1], abs(np.diff(heights)),np.nan)
    step_m = float(np.nanmax(jump)) if np.isfinite(jump).any() else None
    if step_m is not None and step_m>.06:
        i,j = np.unravel_index(np.nanargmax(jump),jump.shape)
        unsafe.append(at('step_in_wheel_path',i*len(station)+j+1))

    demand = None
    if speed is not None and observed.any():
        stride = max(1, round(FOLLOW_CHORD_M/ds))
        chord = stride*ds
        # Downward acceleration required to follow a convexity. A positive
        # upward bump acceleration is not a measured loss of normal force.
        slope = (heights[:,2*stride:]-heights[:,:-2*stride])/(2*chord) + grade
        second = (heights[:,2*stride:]-2*heights[:,stride:-stride]+heights[:,:-2*stride])/chord**2
        curv = second/(1.+slope*slope)**1.5
        mask = k[:,2*stride:] | k[:,stride:-stride] | k[:,:-2*stride]
        demand_g = np.where(mask,np.maximum(-curv,0.)*speed**2/G,np.nan)
        if np.isfinite(demand_g).any():
            demand=float(np.nanmax(demand_g))
            if load is not None and demand >= load:
                i,j = np.unravel_index(np.nanargmax(demand_g),demand_g.shape)
                unsafe.append(at('normal_load_exhausted',i*len(station)+j+stride))
        if demand is None:
            unknown.append(_reason('unresolved_dynamic_profile',wheel=name))
        elif not k.any():
            unknown.append(_reason('subsample_kerb',wheel=name))
    return (dict(kerb_hit=bool(kerb.any()), max_rise_m=max_rise, min_relief_m=min_relief,
                 max_step_m=step_m, max_angle_deg=max_angle,
                 vertical_demand_g=demand, worst_offset_m=None if worst is None else float(along[worst]),
                 clearance_margin_m=None if floor is None or max_rise is None else floor-max_rise,
                 checked_samples=int(hit.sum()), expected_samples=len(hit)), unsafe, unknown, ordinary, paved)


def _assess(terrain, wheels_xyz, forward_xyz, speed_mps, *, tyre_half_width_m=None,
                   floor_clearance_m=None, normal_load_g=None, body_half_width_m=None,
                   floor_half_width_m=None,profile_step_m=.10, profile_extent_m=1.5, obstacle_tris=None):
    """TRN screening at one pose. Scalar or per-wheel tyre half widths are in metres.

    Output statuses are pass, unsafe, unknown and no_kerb. 'pass' only covers
    this rigid heading/speed scenario and the sampled TRN. Reasons carry offsets
    along and across the tyre's path. The body lower envelope spans its axles.
    """
    result = dict(status='unknown',reasons=[],wheels={},speed_mps=None, max_rise_m=None,
                  max_step_m=None,max_angle_deg=None,vertical_demand_g=None,clearance_margin_m=None,
                  model='local_heading_trn_screen',floor_clearance_m=None,normal_load_g=None)
    road=terrain
    if road is None:
        result['reasons']=[_reason('missing_trn')]
        return result
    try:
        wheels = np.array([wheels_xyz[k] for k in WHEELS],float)
        heading = np.asarray(forward_xyz,float)
        extent, step = float(profile_extent_m), float(profile_step_m)
        if wheels.shape!=(4,3) or heading.shape!=(3,) or not np.isfinite(wheels).all() or not np.isfinite(heading).all():
            raise ValueError
        if not .015<=step<=.20 or not 1.<=extent<=5.:
            raise ValueError
        hnorm = np.linalg.norm(heading[[0,2]])
        if hnorm<1.e-5:
            raise ValueError
        forward = heading[[0,2]]/hnorm
        right = np.array([forward[1],-forward[0]])
        axles = .5*(wheels[[1,3]]-wheels[[0,2]]).sum(axis=0)
        spread = axles[[0,2]]@right
        if abs(spread)<.1:
            raise ValueError
        if spread<0:
            right=-right
            spread=-spread
        grade=heading[1]/hnorm
        crossfall=axles[1]/spread
        widths = _widths(0. if tyre_half_width_m is None else tyre_half_width_m)
        if tyre_half_width_m is not None and not all(math.isfinite(x) and 0<x<=.5 for x in widths.values()):
            raise ValueError
        for opt in (speed_mps,normal_load_g,floor_clearance_m,body_half_width_m,floor_half_width_m):
            if opt is not None and (not math.isfinite(opt) or opt<=0):
                raise ValueError
        if floor_half_width_m and body_half_width_m and floor_half_width_m>body_half_width_m:
            raise ValueError
    except (ValueError,TypeError,KeyError):
        result['reasons']=[_reason('invalid_pose_or_parameters')]
        return result
    result.update(speed_mps=speed_mps,normal_load_g=normal_load_g,floor_clearance_m=floor_clearance_m,
                  profile_extent_m=extent,profile_step_m=step)
    unsafe, unknown = [], []
    mid=wheels.mean(axis=0)
    pos=_frame(mid,forward,right,grade,crossfall,wheels)
    # Use at least the tyre envelope for barriers; body may be wider than track.
    width=max(body_half_width_m or 0.,max(abs(x[1])+widths[k] for k,x in zip(WHEELS,pos)))
    index=_hazards(road)
    margin=extent+width+1.
    ids=_in_box(index,wheels.min(axis=0)-[margin,2.,margin],wheels.max(axis=0)+[margin,2.,margin],road.cell)
    tris,nkerb=index[:2]
    body_tris=_frame(mid,forward,right,grade,crossfall,tris[ids])
    low, high=wheels.min(axis=0)-[margin,2.,margin],wheels.max(axis=0)+[margin,2.,margin]
    bins=road._ensure_bins()
    ax,az=np.floor(low[[0,2]]/road.cell).astype(int)
    bx,bz=np.floor(high[[0,2]]/road.cell).astype(int)
    chunks=[bins[x,z] for x in range(ax,bx+1) for z in range(az,bz+1) if (x,z) in bins]
    floor_ids=np.unique(np.concatenate(chunks)) if chunks else np.empty(0,int)
    floor_tris=_frame(mid,forward,right,grade,crossfall,road.t[floor_ids])
    exit_tris=floor_tris[np.isin(road.kinds[floor_ids],(TR.KIND_RUNOFF,TR.KIND_OFFTRACK))]
    walls=body_tris[ids>=nkerb]
    if obstacle_tris is not None:
        raw=np.asarray(obstacle_tris,float).reshape(-1,3,3)
        lo,hi=wheels.min(axis=0)-[margin,2.,margin],wheels.max(axis=0)+[margin,2.,margin]
        nearby=raw[((raw.max(axis=1)>=lo)&(raw.min(axis=1)<=hi)).all(axis=1)]
        walls=np.concatenate((walls,_frame(mid,forward,right,grade,crossfall,nearby)))
    s0,s1=pos[:,0].min(),pos[:,0].max()
    for tri in walls:
        poly=_inside(tri,s0-extent,s1+extent,-width,width,-.12,1.05)
        if len(poly):
            point=poly.mean(axis=0)
            unsafe.append(_reason('barrier_in_body_envelope',s=point[0],lateral=point[1]))
            break
    kerbs=body_tris[ids<nkerb]
    tyre_hazards=np.concatenate((kerbs,exit_tris))
    floor_pts=[]
    body_kerb=False
    floor_width=floor_half_width_m or body_half_width_m or width
    result.update(floor_half_width_m=float(floor_width),
                  floor_footprint_source='explicit_rect' if floor_half_width_m else 'outer_envelope',
                  potential_floor_margin_m=None)
    for tri in kerbs:
        poly=_inside(tri,s0-extent,s1+extent,-floor_width,floor_width,-DECK_WINDOW_M,DECK_WINDOW_M)
        if len(poly):
            center=poly.mean(axis=0)
            floor_pts.extend(poly[:,:2]*.9999+center[:2]*.0001)
            floor_pts.append(center[:2])
    if floor_pts:
        sl=np.unique(floor_pts,axis=0)
        pts=mid[[0,2]]+sl[:,0,None]*forward+sl[:,1,None]*right
        ref=mid[1]+sl[:,0]*grade+sl[:,1]*crossfall
        _,kind,hit,rise,_=_survey(road,pts,ref,right)
        supported=hit & (kind==TR.KIND_KERB)
        body_kerb=bool(supported.any())
        if (supported & ~np.isfinite(rise)).any() or (~hit).any():
            unknown.append(_reason('unresolved_floor_surface'))
        if supported.any() and floor_clearance_m is not None and np.isfinite(rise[supported]).any():
            peak=int(np.argmax(np.where(supported & np.isfinite(rise),rise,-np.inf)))
            gap=float(floor_clearance_m-max(0.,rise[peak]))
            result['potential_floor_margin_m']=gap
            # A positive margin even over an enclosing body rectangle is a
            # conservative lower bound. A negative margin inside a tyre strip
            # alone cannot prove bottoming without an actual floor footprint.
            if floor_half_width_m or gap>0:
                result['clearance_margin_m']=gap
            if gap<=0.:
                if floor_half_width_m:
                    unsafe.append(_reason('insufficient_floor_clearance',s=sl[peak,0],lateral=sl[peak,1]))
                else:
                    unknown.append(_reason('floor_footprint_unknown',s=sl[peak,0],lateral=sl[peak,1]))
    paired = tyre_half_width_m is not None and Edge.enabled(road)
    ordinary, paved = {}, {}
    for i,(name,p,wp) in enumerate(zip(WHEELS,pos,wheels)):
        peer = (wheels[i^1], widths[WHEELS[i^1]]) if paired else None
        row,bad,uncertain,ordinary[name],proof = _screen_wheel(
            road,name,wp,forward,right,grade,crossfall,widths[name],extent,step,
            tyre_hazards-p,floor_tris-p,speed_mps,normal_load_g,floor_clearance_m,peer=peer)
        result['wheels'][name]=row
        if proof is not None:
            paved[name]=proof
        unsafe.extend(bad)
        unknown.extend(uncertain)
    # A local paired witness cannot excuse a second exit on the opposite
    # side of either axle. Preserve the original hazard on incomplete proof.
    for name,(reason,count) in paved.items():
        if all(ordinary[k] for k in WHEELS if k[1]!=name[1]):
            result['wheels'][name]['paved_edge_samples']=count
        else:
            unsafe.append(reason)
    touched=body_kerb or any(row['kerb_hit'] for row in result['wheels'].values())
    if touched:
        for value,reason in ((speed_mps,'unknown_speed'),(tyre_half_width_m,'unknown_tyre_width'),
                             (floor_clearance_m,'unknown_loaded_clearance'),(normal_load_g,'unknown_normal_load')):
            if value is None:
                unknown.append(_reason(reason))
    elif tyre_half_width_m is None and len(kerbs):
        unknown.append(_reason('unknown_tyre_width'))
    for field in ('max_rise_m','max_step_m','max_angle_deg','vertical_demand_g'):
        values=[row[field] for row in result['wheels'].values() if row[field] is not None]
        result[field]=max(values) if values else None
    result.update(status='unsafe' if unsafe else 'unknown' if unknown else 'pass' if touched else 'no_kerb',
                  reasons=_unique_reasons(unsafe+unknown),kerb_encountered=touched)
    return result


def assess_passage(terrain,wheels_xyz,forward_xyz,speed_mps,*,tyre_half_width_m=None,
                   floor_clearance_m=None,normal_load_g=None,body_half_width_m=None,floor_half_width_m=None,
                   profile_step_m=.10,profile_extent_m=1.5,obstacle_tris=None):
    """Screen a local driving scenario; repeat kerb profiles at half step.

    The speed is m/s. normal_load_g is the available downward load budget
    in g at this speed. floor_clearance_m is the minimum effective loaded
    clearance over the assumed floor footprint. Positive results are local
    to these inputs, the heading and this swept TRN envelope.
    """
    kwargs=dict(tyre_half_width_m=tyre_half_width_m,floor_clearance_m=floor_clearance_m,
                normal_load_g=normal_load_g,body_half_width_m=body_half_width_m,
                floor_half_width_m=floor_half_width_m,profile_extent_m=profile_extent_m,obstacle_tris=obstacle_tris)
    try:
        terrain=TR.load_road_source(terrain)
    except (ValueError,TypeError,OSError,RuntimeError,IndexError,KeyError):
        terrain=None
    rough=_assess(terrain,wheels_xyz,forward_xyz,speed_mps,profile_step_m=profile_step_m,**kwargs)
    if not rough.get('kerb_encountered') or profile_step_m<.03:
        return rough
    fine=_assess(terrain,wheels_xyz,forward_xyz,speed_mps,profile_step_m=profile_step_m*.5,**kwargs)
    stable=rough['status']==fine['status']
    if rough.get('vertical_demand_g') is not None and fine.get('vertical_demand_g') is not None:
        delta=abs(fine['vertical_demand_g']-rough['vertical_demand_g'])
        stable &= delta<=max(.10,.20*fine['vertical_demand_g'])
    if stable and rough.get('max_rise_m') is not None and fine.get('max_rise_m') is not None:
        stable=abs(fine['max_rise_m']-rough['max_rise_m'])<=.005
    fine['refinement']=dict(coarse_step_m=profile_step_m,fine_step_m=profile_step_m*.5,
                            coarse_status=rough['status'],fine_status=fine['status'],stable=bool(stable))
    if not stable:
        # A wall intersection or geometric height/clearance failure has its own
        # triangle witness. Dynamic load near its threshold needs convergence.
        proofs={'barrier_in_body_envelope','raised_or_steep_kerb','insufficient_floor_clearance',
                'runoff_in_wheel_path','step_in_wheel_path'}
        retained=[r for r in rough['reasons']+fine['reasons'] if r['code'] in proofs]
        fine['status']='unsafe' if retained else 'unknown'
        fine['reasons']=_unique_reasons(retained+fine['reasons']+[_reason('profile_not_converged')])
    return fine


def _swept_exits(road, wheels, next_wheels, widths, heads, ok, out):
    """Triangle/rectangle separating-axis tests for off-road patches between poses.

    Batch by shared grid cells; a small patch wholly between two wheel-centre
    samples must still trigger a detailed surface check. Conservative planar
    rectangles include both end caps for changes in heading.
    """
    cached=_EXITS.get(road)
    if cached is None:
        selected=np.isin(road.kinds,(TR.KIND_RUNOFF,TR.KIND_OFFTRACK))
        tri=road.t[selected]
        kinds=road.kinds[selected]
        proxy=TR.TrnRoadSource(tri,np.zeros((len(tri),3)),kinds,cell=road.cell)
        cached=tri, kinds, proxy._ensure_bins()
        _EXITS[road]=cached
    tri, kinds, bins=cached
    stations=np.flatnonzero(ok)
    if not len(stations) or not len(tri):
        return
    start=wheels[stations].reshape(-1,3)
    end=next_wheels[stations].reshape(-1,3)
    radius=np.tile(widths,len(stations))
    origin=(start[:,[0,2]]+end[:,[0,2]])*.5
    delta=end[:,[0,2]]-start[:,[0,2]]
    length=np.linalg.norm(delta,axis=1)
    longitudinal=np.divide(delta,length[:,None],out=np.repeat(heads[stations],4,axis=0),where=length[:,None]>1.e-7)
    right=longitudinal[:,[1,0]]*[1.,-1.]
    half_length=length*.5+radius
    envelope=abs(longitudinal)*half_length[:,None]+abs(right)*radius[:,None]
    groups=np.floor(np.c_[origin-envelope,origin+envelope]/road.cell).astype(int)
    order=np.lexsort(groups.T)
    breaks=np.r_[0,np.flatnonzero(np.any(np.diff(groups[order],axis=0),axis=1))+1,len(order)]
    for lower,upper in zip(breaks,breaks[1:]):
        items=order[lower:upper]
        ax,az,bx,bz=groups[items[0]]
        parts=[bins[x,z] for x in range(ax,bx+1) for z in range(az,bz+1) if (x,z) in bins]
        if not parts:
            continue
        ids=np.unique(np.concatenate(parts))
        boxes=tri[ids]
        low=boxes[:,:,1].min(axis=1)
        high=boxes[:,:,1].max(axis=1)
        xz=boxes[:,:,[0,2]]
        # Edge normals provide the remaining SAT axes after testing the two
        # rectangle axes. Zero-length projected edges contribute no constraint.
        edges=np.roll(xz,-1,axis=1)-xz
        axes=edges[:,:,[1,0]]*[1.,-1.]
        project=np.einsum('tvd,ted->tve',xz,axes)
        min_edge,max_edge=project.min(axis=1),project.max(axis=1)
        chunk=max(1,10000//len(ids))
        for offset in range(0,len(items),chunk):
            ii=items[offset:offset+chunk]
            points=xz[None,:,:,:]-origin[ii,None,None,:]
            axis_s=np.einsum('btvd,bd->btv',points,longitudinal[ii])
            axis_l=np.einsum('btvd,bd->btv',points,right[ii])
            intersects=((axis_s.min(axis=2)<=half_length[ii,None]) & (axis_s.max(axis=2)>=-half_length[ii,None])
                        & (axis_l.min(axis=2)<=radius[ii,None]) & (axis_l.max(axis=2)>=-radius[ii,None])
                        & (low<=np.maximum(start[ii,1],end[ii,1])[:,None]+DECK_WINDOW_M)
                        & (high>=np.minimum(start[ii,1],end[ii,1])[:,None]-DECK_WINDOW_M))
            if not intersects.any():
                continue
            mid=np.einsum('ted,bd->bte',axes,origin[ii])
            support=(abs(np.einsum('ted,bd->bte',axes,longitudinal[ii]))*half_length[ii,None,None]
                     +abs(np.einsum('ted,bd->bte',axes,right[ii]))*radius[ii,None,None])
            intersects &= ((mid+support>=min_edge-1.e-9) & (mid-support<=max_edge+1.e-9)).all(axis=2)
            for key,kind in (('runoff',TR.KIND_RUNOFF),('offtrack',TR.KIND_OFFTRACK)):
                hits=intersects[:,kinds[ids]==kind].any(axis=1)
                out[key][stations[ii[hits]//4]]=True


def _skin_covers(tri, start, end):
    """Clip each chord against triangle barycentric planes and its observed deck.

    Interpolating the actual endpoint hit heights defines a local deck reference.
    A floor straying >15 mm from that chord cannot establish continuity here;
    curved/stepped surfaces then require a finer or local survey.
    """
    a=tri[:,0]
    ab=tri[:,1]-a
    ac=tri[:,2]-a
    det=ab[:,0]*ac[:,2]-ab[:,2]*ac[:,0]
    usable=abs(det)>1.e-10
    inv=np.divide(1.,det,out=np.zeros_like(det),where=usable)
    def bary(pts):
        x=pts[:,None,0]-a[:,0]
        z=pts[:,None,2]-a[:,2]
        u=(x*ac[:,2]-z*ac[:,0])*inv
        v=(z*ab[:,0]-x*ab[:,2])*inv
        dy=a[:,1]+u*ab[:,1]+v*ac[:,1]-pts[:,None,1]
        return u,v,dy
    u0,v0,h0=bary(start)
    u1,v1,h1=bary(end)
    lo=np.zeros_like(u0)
    hi=np.ones_like(u0)
    valid=np.broadcast_to(usable,lo.shape).copy()
    # Each inequality is affine in the parameter t on a straight chord.
    for c0,c1 in ((u0,u1),(v0,v1),(1-u0-v0,1-u1-v1),(.015-h0,.015-h1),(.015+h0,.015+h1)):
        eps=1.e-10
        valid &= (c0>=-eps) | (c1>=-eps)
        enter=(c0< -eps)&(c1>=-eps)
        leave=(c0>=-eps)&(c1< -eps)
        cut=np.divide(-eps-c0,c1-c0,out=np.zeros_like(lo),where=enter|leave)
        lo=np.where(enter,np.maximum(lo,cut),lo)
        hi=np.where(leave,np.minimum(hi,cut),hi)
    valid &= hi>=lo
    single=(valid & (lo<=1.e-9) & (hi>=1.-1.e-9)).any(axis=1)
    ii=np.flatnonzero(~single)
    if len(ii):
        left=np.where(valid[ii],lo[ii],2.)
        right=np.where(valid[ii],hi[ii],-1.)
        order=np.argsort(left,axis=1)
        left=np.take_along_axis(left,order,axis=1)
        right=np.maximum.accumulate(np.take_along_axis(right,order,axis=1),axis=1)
        gap=(left[:,1:]<=1.) & (left[:,1:]>right[:,:-1]+1.e-9)
        single[ii]=(left[:,0]<=1.e-9)&(right[:,-1]>=1.-1.e-9)&~gap.any(axis=1)
    return single


def _missing_between(road, paths, next_station):
    """Continuous support test on the centre and two tread-edge chords per tyre."""
    n=len(paths)
    start=paths.reshape(-1,3)
    end=paths[next_station].reshape(-1,3)
    valid=np.isfinite(start).all(axis=1)&np.isfinite(end).all(axis=1)
    indices=np.flatnonzero(valid)
    covered=np.zeros(len(start),bool)
    if not len(indices):
        return np.ones(n,bool)
    lo=np.minimum(start[indices][:,[0,2]],end[indices][:,[0,2]])
    hi=np.maximum(start[indices][:,[0,2]],end[indices][:,[0,2]])
    cells=np.floor(np.c_[lo,hi]/road.cell).astype(int)
    order=np.lexsort(cells.T)
    breaks=np.r_[0,np.flatnonzero(np.any(np.diff(cells[order],axis=0),axis=1))+1,len(order)]
    bins=road._ensure_bins()
    for a,b in zip(breaks,breaks[1:]):
        group=order[a:b]
        ax,az,bx,bz=cells[group[0]]
        parts=[bins[x,z] for x in range(ax,bx+1) for z in range(az,bz+1) if (x,z) in bins]
        if not parts:
            continue
        tris=road.t[np.unique(np.concatenate(parts))]
        # Exact-world AABB of this group is usually much smaller than the 10 m
        # grid cell. This cull matters for dense native meshes near the verge.
        l=np.minimum(start[indices[group]].min(axis=0),end[indices[group]].min(axis=0))-[0,.015,0]
        h=np.maximum(start[indices[group]].max(axis=0),end[indices[group]].max(axis=0))+[0,.015,0]
        tris=tris[((tris.max(axis=1)>=l-1.e-9)&(tris.min(axis=1)<=h+1.e-9)).all(axis=1)]
        if not len(tris):
            continue
        chunk=max(1,18000//len(tris))
        for offset in range(0,len(group),chunk):
            ii=indices[group[offset:offset+chunk]]
            covered[ii]=_skin_covers(tris,start[ii],end[ii])
    return ~covered.reshape(n,12).all(axis=1)


def _swept_hazards(road,wheels,heads,following,valid,widths,body_half_width,out):
    """Same-deck triangle vs oriented swept body/wheel envelope, including its ends."""
    center=wheels[:,:,[0,2]].mean(axis=1)
    offsets=wheels[:,:,[0,2]]-center[:,None,:]
    right=heads[:,[1,0]]*[1.,-1.]
    along=np.einsum('nvd,nd->nv',offsets,heads)
    across=np.einsum('nvd,nd->nv',offsets,right)
    # Match the local passage survey's 1.5 m fore/aft reach. Each exposed tyre
    # and the full rectangle under the car lie inside the endpoint footprint.
    half_width=np.maximum(body_half_width or 0.,(np.abs(across)+widths).max(axis=1))
    front=along.max(axis=1)+1.5
    rear=along.min(axis=1)-1.5
    signs=np.array([-1.,1.,1.,-1.])
    corners=(center[:,None,:]+np.stack([rear,rear,front,front],axis=1)[:,:,None]*heads[:,None,:]
             +half_width[:,None,None]*signs[None,:,None]*right[:,None,:])
    # A rectangle aligned with the mean heading encloses both endpoint polygons.
    # An additional sagitta covers corners rotating between the poses; include
    # transverse centreline excursion for a turn over the measured chord.
    mid_axis=heads+heads[following]
    norm=np.linalg.norm(mid_axis,axis=1)
    mid_axis=np.divide(mid_axis,norm[:,None],out=heads.copy(),where=norm[:,None]>1.e-7)
    mid_right=mid_axis[:,[1,0]]*[1.,-1.]
    cos_half=np.clip(norm*.5,0.,1.)
    sine_half=np.sqrt(1.-cos_half**2)
    radius=np.hypot(np.maximum(abs(front),abs(rear)),half_width)
    margin=np.maximum(radius,radius[following])*(1.-cos_half)
    margin+=.5*np.linalg.norm(center-center[following],axis=1)*sine_half
    ref=(center+center[following])*.5
    all_corners=np.concatenate((corners,corners[following]),axis=1)-ref[:,None,:]
    s=np.einsum('nvd,nd->nv',all_corners,mid_axis)
    l=np.einsum('nvd,nd->nv',all_corners,mid_right)
    mid=ref+.5*(s.max(axis=1)+s.min(axis=1))[:,None]*mid_axis+.5*(l.max(axis=1)+l.min(axis=1))[:,None]*mid_right
    half_s=.5*np.ptp(s,axis=1)+margin
    half_l=.5*np.ptp(l,axis=1)+margin
    extent=abs(mid_axis)*half_s[:,None]+abs(mid_right)*half_l[:,None]
    heights=wheels[:,:,1]
    ymin=np.minimum(heights.min(axis=1),heights[following].min(axis=1))-DECK_WINDOW_M
    ymax=np.maximum(heights.max(axis=1),heights[following].max(axis=1))+1.05
    low,high=mid-extent,mid+extent
    index=_hazards(road)
    for i in np.flatnonzero(valid):
        ids=_in_box(index,np.array([low[i,0],ymin[i],low[i,1]]),
                    np.array([high[i,0],ymax[i],high[i,1]]),road.cell)
        if not len(ids):
            continue
        xz=index[0][ids][:,:,[0,2]]-mid[i]
        tri=np.stack((xz@mid_axis[i],xz@mid_right[i]),axis=-1)
        half=np.array([half_s[i],half_l[i]])
        keep=((tri.min(axis=1)<=half+1.e-8)&(tri.max(axis=1)>=-half-1.e-8)).all(axis=1)
        # Rectangle axes alone miss long, diagonal triangles. Also test the
        # normals of its three projected edges, including zero-area wall faces.
        edges=np.roll(tri,1,axis=1)-tri
        axes=edges[:,:,[1,0]]*[1.,-1.]
        proj=np.einsum('tvd,ted->tve',tri,axes)
        span=np.abs(axes)@half
        keep &= ((proj.min(axis=1)<=span+1.e-8)&(proj.max(axis=1)>=-span-1.e-8)).all(axis=1)
        out['kerb'][i]|=np.any(ids[keep]<index[1])
        out['obstacle'][i]|=np.any(ids[keep]>=index[1])


def candidate_stations(terrain,wheels_xyz,forwards_xyz,*,tyre_half_width_m=None,closed=True,body_half_width_m=None):
    """Broad phase: intersects an oriented swept envelope with same-deck kerb and barrier triangles.

    The mask at i includes the segment i -> i+1. Hits are deliberately over-inclusive.
    Continuous support is checked on the wheel centre and two tread edges of each
    straight chord. Adaptive native-curve subdivision is the caller's responsibility.
    """
    wheels=np.stack([np.asarray(wheels_xyz[k],float) for k in WHEELS],axis=1)
    n=len(wheels)
    out={k:np.zeros(n,bool) for k in ('candidate','kerb','obstacle','missing','support_break','runoff','offtrack')}
    if n==0:
        return out
    road=TR.load_road_source(terrain)
    if road is None:
        out['missing'][:]=out['candidate'][:]=True
        return out
    if wheels.shape!=(n,4,3) or np.shape(forwards_xyz)!=(n,3):
        raise ValueError('Expected four XYZ tyre paths and one heading per station.')
    heads=np.asarray(forwards_xyz,float)
    length=np.linalg.norm(heads[:,[0,2]],axis=1)
    ok=np.isfinite(wheels).all(axis=(1,2)) & np.isfinite(heads).all(axis=1) & (length>1.e-5)
    widths=np.array(list(_widths(.5 if tyre_half_width_m is None else tyre_half_width_m).values()))
    paths=np.full((n,4,3,3),np.nan)
    if ok.any():
        right=heads[ok][:,[2,0]]*[1.,-1.]/length[ok,None]
        lateral=np.array([-1.,0.,1.])[None,None,:,None]*widths[None,:,None,None]*right[:,None,None,:]
        pts=wheels[ok][:,:,[0,2]][:,:,None,:]+lateral
        y=np.broadcast_to(wheels[ok][:,:,None,1],pts.shape[:-1])
        actual_y,_,k,hit=_query(road,pts.reshape(-1,2),y.ravel())
        paths[ok]=np.stack((pts[:,:,:,0],np.where(hit,actual_y,np.nan).reshape(pts.shape[:-1]),pts[:,:,:,1]),axis=-1)
        out['missing'][ok]=~hit.reshape(-1,12).all(axis=1)
        for key,kind in (('kerb',TR.KIND_KERB),('runoff',TR.KIND_RUNOFF),('offtrack',TR.KIND_OFFTRACK)):
            out[key][ok]=(hit & (k==kind)).reshape(-1,12).any(axis=1)
    out['missing']|=~ok
    jj=np.r_[np.arange(1,n),0 if closed else n-1]
    out['support_break']=_missing_between(road,paths,jj)
    out['missing']|=out['support_break']
    heading_xz=np.divide(heads[:,[0,2]],length[:,None],out=np.zeros((n,2)),where=length[:,None]>1.e-5)
    _swept_exits(road,wheels,wheels[jj],widths,heading_xz,ok & ok[jj],out)
    _swept_hazards(road,wheels,heading_xz,jj,ok & ok[jj],widths,body_half_width_m,out)
    out['candidate']=out['kerb']|out['missing']|out['obstacle']|out['runoff']|out['offtrack']
    return out
