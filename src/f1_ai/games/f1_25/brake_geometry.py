"""Native marker basins and sampled signed curvature, all distances in metres."""
from bisect import bisect_left
import numpy as np
from . import native_ai_curve as N

SMOOTH = 3
APEX_RADIUS_M = 120.0
WINDOW_M = 10.0
SAMPLES_PER_SEGMENT = 64


def signed_curvature(P, closed):
    """curvature (1/m) at every gate, signed (left/right), smoothed over SMOOTH gates each side"""
    a = P[:, [0, 2]] - np.roll(P[:, [0, 2]], 1, 0); b = np.roll(P[:, [0, 2]], -1, 0) - P[:, [0, 2]]
    turn = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
    k = turn / np.maximum((np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1)) / 2, 1e-6)
    if not closed: k[0] = k[-1] = 0
    pad = np.r_[k[-SMOOTH:], k, k[:SMOOTH]] if closed else np.r_[[0] * SMOOTH, k, [0] * SMOOTH]
    return np.convolve(pad, np.ones(2 * SMOOTH + 1) / (2 * SMOOTH + 1), 'valid')


def signed_apexes(P, closed, max_radius=None):
    """(index, radius) of curvature peaks; curvature keeps its sign so an S-bend yields two apexes."""
    max_radius = APEX_RADIUS_M if max_radius is None else max_radius
    k = signed_curvature(P, closed)
    n = len(k); out = []
    for i in range(n):
        w = [(i + d) % n if closed else i + d for d in range(-3, 4)]
        w = [j for j in w if 0 <= j < n and np.sign(k[j]) == np.sign(k[i])]
        if abs(k[i]) > 0 and abs(k[i]) >= max(abs(k[j]) for j in w) and 1 / abs(k[i]) < max_radius:
            out.append((i, 1 / abs(k[i])))
    return out


def main_brake_basins(root, ids, station):
    """Return ordered MAIN windows for both marker repair and brake synthesis.

    The route channels have independent IDs. As in ai_corner_events, each
    END takes the last strictly preceding START, wrapping on MAIN. Authoring
    additionally needs one unambiguous window per marker. A leading PIT END
    (Melbourne) and the PIT START shared with 910 are never MAIN candidates.
    """
    n = len(ids)
    where = {gid: i for i, gid in enumerate(ids)}
    gates = {int(g.get('id')) for g in root.find('gates')}

    def channel(name):
        events = [(int(e.get('id')), int(e.get('gate_id'))) for e in root.find(name)]
        if len(set(i for i, _ in events)) != len(events):
            raise ValueError('Duplicate IDs in ' + name)
        if any(g not in gates for _, g in events):
            raise ValueError(name + ' references a missing gate')
        return [(where[g], i) for i, g in events if g in where]

    starts = sorted(channel('corner_start_lines'))
    ends = channel('corner_end_lines')
    markers = sorted((idx, bid) for idx, bid in channel('brake_lines') if bid < 900)
    for events in (starts, ends, markers):
        if len({idx for idx, _ in events}) != len(events):
            raise ValueError('Multiple markers share one MAIN gate')
    if len(starts) != len(ends):
        raise ValueError('Missing MAIN corner start/end pairing')
    start_indices = [i for i, _ in starts]
    paired = {}
    for b, _ in ends:
        a, cid = starts[bisect_left(start_indices, b) - 1]
        if a == b or a in paired:
            raise ValueError('Collapsed or ambiguous MAIN corner zone')
        paired[a] = (cid, b if b > a else b + n)

    def st(i):
        return float(station[i % n] + (i // n) * station[-1])

    assigned = {a: [] for a in paired}
    for index, bid in markers:
        matches = [(a, index if index >= a else index + n) for a, (_, b) in paired.items()
                   if a <= (index if index >= a else index + n) <= b]
        if len(matches) != 1:
            raise ValueError('Missing or ambiguous authored corner for brake ' + str(bid))
        a, i = matches[0]
        assigned[a].append((i, bid))

    result = []
    for a, _ in starts:
        cid, b = paired[a]
        group = sorted(assigned[a])
        if not group:
            continue
        cuts = [st(a)] + [(st(p[0]) + st(q[0])) / 2 for p, q in zip(group, group[1:])] + [st(b)]
        result.append((cid, a, b, [(i, bid, cuts[k], cuts[k + 1])
                                   for k, (i, bid) in enumerate(group)]))
    return result


def window_curvature(coeff,ids,station,length,n,ia,ib,lo,hi,window=WINDOW_M):
    """Maximum mean curvature over an arc-length window inside the ordered basin.

    The native spline is local Catmull-Rom (C1 only): curvature jumps at every gate knot,
    so a pointwise maximum picks a one-sided knot spike instead of the corner radius.
    Mean curvature over a window = tangent turn angle / arc length between window ends.
    """
    pad=int(np.ceil(window/max(1e-6,float(np.min(length)))))+1
    segments=np.arange(ia-pad,ib+pad)
    u=np.linspace(0.,1.,SAMPLES_PER_SEGMENT,endpoint=False)
    starts=station[segments%n]+(segments//n)*station[-1]
    chord=(starts[:,None]+u*length[segments%n,None]).ravel()
    pts=N.evaluate(coeff[segments%n,None],u).reshape(-1,3)
    step=np.diff(pts,axis=0);seg=np.linalg.norm(step,axis=1)
    if not np.all(seg>1e-9):raise ValueError('Degenerate basin samples')
    tangent=step/seg[:,None];arc=np.r_[0.,np.cumsum(seg)];mid=(arc[:-1]+arc[1:])/2
    windows=np.flatnonzero((lo<=chord[:-1]) & (chord[:-1]<=hi))
    a0=mid[windows]-window/2
    a1=mid[windows]+window/2
    if np.any(a0<mid[0]) or np.any(a1>mid[-1]):raise ValueError('Basin window outside sampled corner')
    k0=np.searchsorted(mid,a0)
    k1=np.searchsorted(mid,a1)-1
    ok=k1>k0
    if not np.any(ok):return None
    k0,k1=k0[ok],k1[ok]
    dot=(tangent[k0,None,:] @ tangent[k1,:,None]).ravel()
    angles=np.arccos(np.clip(dot,-1.,1.))
    spans=mid[k1]-mid[k0]
    curvature=angles/spans
    # First maximum in original gate/parameter order, as in the scalar scan.
    best=int(np.argmax(curvature))
    j=int(windows[ok][best])
    i=segments[j//SAMPLES_PER_SEGMENT]
    return dict(curvature=float(curvature[best]),interval_start_gate=ids[i%n],interval_end_gate=ids[(i+1)%n],
                parameter=float(u[j%SAMPLES_PER_SEGMENT]),world_xyz=pts[j].tolist(),window_m=window,
                window_arc_m=float(spans[best]),turn_rad=float(angles[best]))
