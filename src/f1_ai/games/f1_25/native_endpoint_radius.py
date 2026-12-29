"""Native AI endpoint-radius intersection parameter, separate from cubic curvature.

Decoded BuildGraph writer 0x14067debd--0x14067e07e on the pinned game below.
This mathematical counterpart preserves signs and degenerate sentinels. Native
SIMD rsqrt/Newton rounding is not claimed bit-exact; no runtime file is needed.
"""
import numpy as np

METHOD = 'native-buildgraph-planar-chord-normal-intersection/1'
GAME_SHA256 = 'd873a1c8d2044cef2fd76c99c9d5a97649c5b815d055540995105f46619865ae'
STEAM_127_SHA256 = '46009bd31f49d93a92d73cbd0b66131d2b37964a92da7293168d3c3a872d9389'
KNOWN_GAME_BUILDS = {
    GAME_SHA256: '1.0.141.7865',
    STEAM_127_SHA256: '1.0.145.2472',
}

# PE unwind bounds and field reads verified on the installed retail executable.
SEGMENT_RADIUS_BINDINGS = {
    STEAM_127_SHA256: dict(start_rva=0x60DAF0, end_rva=0x60DDAD,
                           node_radius_offset=0xBC, clamp_m=500.0),
}

EPS=float(np.finfo(np.float32).eps);MAX=float(np.finfo(np.float32).max)
TURN_RADIUS_CLAMP=500.0

def endpoint_radii(points):
    p=np.asarray(points,float)
    if p.shape!=(4,3) or not np.isfinite(p).all():raise ValueError('Four finite XYZ native lane points required')
    a,b,c,d=p.copy();length=np.linalg.norm(c-b)
    previous=np.linalg.norm(b-a);following=np.linalg.norm(d-c)
    # Native rescales the outer FULL-XYZ chord before planar unit directions.
    if previous>0:a=b+(a-b)*length/previous
    if following>0:d=c+(d-c)*length/following
    directions=np.diff(np.array([a,b,c,d])[:,[0,2]],axis=0)
    lengths=np.linalg.norm(directions,axis=1)
    unit=np.divide(directions,lengths[:,None],out=np.zeros_like(directions),where=lengths[:,None]>0)
    normals=np.c_[-unit[:,1],unit[:,0]]
    n1=(normals[0]+normals[1])*.5;n2=(normals[1]+normals[2])*.5
    delta=b[[0,2]]-c[[0,2]];det=float(n1[0]*n2[1]-n2[0]*n1[1])
    fallback=abs(det)<EPS
    r1=MAX if fallback else float((delta[0]*n2[1]-n2[0]*delta[1])/det)
    r2=MAX if fallback else float((delta[1]*n1[0]-delta[0]*n1[1])/det)
    return dict(start_parameter_b8=r1,end_parameter_bc=r2,determinant=det,
        float_max_fallback=fallback,zero_planar_chord=bool(np.any(lengths==0)),
        first_normal=n1.tolist(),second_normal=n2.tolist())


def route_node_radii(points, *, closed=True):
    """Vectorized BuildGraph (0x14067debd..0x14067e07e) node+0xb8/+0xbc across a 3D route."""
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError('Finite (N, 3) XYZ native lane points required')
    if closed and len(pts) >= 2 and np.linalg.norm(pts[0] - pts[-1]) < 1e-9:
        pts = pts[:-1]
    min_pts = 3 if closed else 2
    if len(pts) < min_pts:
        raise ValueError(f'At least {min_pts} route points required')
    if closed:
        padded = np.vstack([pts[-1:], pts, pts[:2]])
    else:
        padded = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    a = padded[:-3].copy()
    b = padded[1:-2].copy()
    c = padded[2:-1].copy()
    d = padded[3:].copy()

    length = np.linalg.norm(c - b, axis=1)
    previous = np.linalg.norm(b - a, axis=1)
    following = np.linalg.norm(d - c, axis=1)
    a = np.where((previous > 0)[:, None], b + (a - b) * np.divide(length, previous, out=np.zeros_like(length), where=previous > 0)[:, None], a)
    d = np.where((following > 0)[:, None], c + (d - c) * np.divide(length, following, out=np.zeros_like(length), where=following > 0)[:, None], d)

    quad_xz = np.stack([a[:, [0, 2]], b[:, [0, 2]], c[:, [0, 2]], d[:, [0, 2]]], axis=1)
    directions = np.diff(quad_xz, axis=1)  # (M, 3, 2)
    chords_xz = np.linalg.norm(directions, axis=2)  # (M, 3)
    unit = np.divide(directions, chords_xz[:, :, None], out=np.zeros_like(directions), where=chords_xz[:, :, None] > 0)
    normals = np.stack([-unit[:, :, 1], unit[:, :, 0]], axis=2)
    n1 = 0.5 * (normals[:, 0] + normals[:, 1])
    n2 = 0.5 * (normals[:, 1] + normals[:, 2])
    delta = b[:, [0, 2]] - c[:, [0, 2]]
    det = n1[:, 0] * n2[:, 1] - n2[:, 0] * n1[:, 1]
    fallback = np.abs(det) < EPS
    safe_det = np.where(fallback, 1.0, det)
    r1 = np.where(fallback, MAX, (delta[:, 0] * n2[:, 1] - n2[:, 0] * delta[:, 1]) / safe_det)
    r2 = np.where(fallback, MAX, (delta[:, 1] * n1[:, 0] - delta[:, 0] * n1[:, 1]) / safe_det)
    stations = np.r_[0.0, np.cumsum(length)]
    return dict(
        start_parameter_b8=r1,
        end_parameter_bc=r2,
        determinant=det,
        float_max_fallback=fallback,
        zero_planar_chord=np.any(chords_xz == 0, axis=1),
        segment_lengths=length,
        stations=stations,
        total_length=float(stations[-1]),
        closed=bool(closed),
    )


def gate_clamped_radii(end_bc, *, closed=True, lateral_offset=0.0, clamp=TURN_RADIUS_CLAMP):
    """Per-gate clamped radius from Ai_Get_SegmentTurnRadius (see SEGMENT_RADIUS_BINDINGS):
    v_out = out_link node+0xbc, v_in = in_link node+0xbc (default 1e38),
    keep whichever of (v - lateral_offset) has smaller magnitude, clamp to [-500, +500]."""
    end_bc = np.asarray(end_bc, float)
    m = len(end_bc)
    if m == 0:
        return np.array([clamp], dtype=float)
    lat = float(lateral_offset)
    lim = float(clamp)
    if closed:
        v_out = end_bc
        v_in = np.roll(end_bc, 1)
    else:
        v_out = np.r_[end_bc, MAX]
        v_in = np.r_[MAX, end_bc]
    c_out = v_out - lat
    c_in = v_in - lat
    picked = np.where(np.abs(c_out) <= np.abs(c_in), c_out, c_in)
    return np.clip(picked, -lim, lim)


def segment_turn_radius(points_or_nodes, distances=None, *, closed=True, lateral_offset=0.0,
                        signed=False, clamp=TURN_RADIUS_CLAMP):
    """Exact Ai_Get_SegmentTurnRadius (see SEGMENT_RADIUS_BINDINGS) / Ai_Get_TurnRadiusAtDistance (0x14060d830).

    - Same sign on segment endpoints (a * b >= 0): a + (b - a) * t.
    - Opposite signs (a * b < 0): passes through +-clamp (straight) at t0 = |a| / (|a| + |b|),
      equaling +clamp at t == t0.
    Returns unsigned |R| in (0, clamp] by default, or signed R in [-clamp, +clamp] when signed=True.
    """
    nodes = points_or_nodes if isinstance(points_or_nodes, dict) else route_node_radii(points_or_nodes, closed=closed)
    closed = bool(nodes['closed'])
    stations = nodes['stations']
    lengths = nodes['segment_lengths']
    total = float(nodes['total_length'])
    lim = float(clamp)
    if total <= 1e-9 or len(lengths) == 0:
        out = np.full(1 if distances is None else len(np.atleast_1d(distances)), lim, dtype=float)
        return out

    gate_r = gate_clamped_radii(nodes['end_parameter_bc'], closed=closed, lateral_offset=lateral_offset, clamp=lim)
    if closed:
        seg_a = gate_r
        seg_b = np.roll(gate_r, -1)
    else:
        seg_a = gate_r[:-1]
        seg_b = gate_r[1:]

    if distances is None:
        distances = stations[:-1]
    d = np.asarray(distances, dtype=float)
    scalar = d.ndim == 0
    q = np.atleast_1d(d)
    q = np.mod(q, total) if closed else np.clip(q, 0.0, total)
    idx = np.clip(np.searchsorted(stations, q, side='right') - 1, 0, len(lengths) - 1)
    seg_len = np.maximum(lengths[idx], 1e-12)
    t = np.clip((q - stations[idx]) / seg_len, 0.0, 1.0)

    a = seg_a[idx]
    b = seg_b[idx]
    same = (a * b) >= 0.0
    r_same = a + (b - a) * t

    denom = np.maximum(np.abs(a) + np.abs(b), 1e-12)
    t0 = np.abs(a) / denom
    sa = np.where(a >= 0.0, lim, -lim)
    sb = np.where(b >= 0.0, lim, -lim)
    t_left = np.divide(t, np.maximum(t0, 1e-12))
    t_right = np.divide(t - t0, np.maximum(1.0 - t0, 1e-12))
    r_opp = np.where(
        t < t0,
        a + (sa - a) * t_left,
        np.where(t > t0, sb + (b - sb) * t_right, lim),
    )
    r = np.where(same, r_same, r_opp)
    if not signed:
        r = np.abs(r)
    return float(r[0]) if scalar else r


def provenance():
    return dict(method=METHOD, game_sha256=GAME_SHA256,
        verified_game_builds=dict(KNOWN_GAME_BUILDS),
        writer_range=['0x14067debd', '0x14067e07e'],
        fields=dict(start_parameter='node+0xb8 at 0x14067e075', end_parameter='node+0xbc at 0x14067e07e'),
        half_literal=dict(address='0x145382218', value=.5),
        determinant_epsilon=EPS, parallel_fallback=MAX,
        geometry='Full-XYZ outer chord rescaling followed by XZ unit-chord normal averaging and a 2x2 intersection.',
        limitation='Mathematical normalization; not SIMD rsqrt bit identity, continuous cubic minimum or verified live controller selection.')
