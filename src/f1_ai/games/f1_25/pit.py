"""Pit-only sensitivity on the native TrackSpace knot axis."""
import numpy as np

from . import dynamics as vd


def route(package):
    if not {"TrackSpace", "TM"} <= package.roots.keys():
        raise ValueError("Pit analysis requires TrackSpace and TM")
    spline, = [s for s in package.roots["TrackSpace"].iter("TrackSpaceSpline") if s.get("name") == "pit_1"]
    pts = np.array([[float(v) for v in k.get("position").split(",")] for k in spline.iter("Knot")])
    if len(pts) < 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError("Invalid pit_1 geometry")
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if (np.diff(s) <= 1e-8).any() or s[-1] > 50000:
        raise ValueError("Degenerate or oversized pit_1")
    marker, = [m for m in package.roots["TM"].iter("MarkupElement")
               if m.get("Name") == "pit_limiter_on" and m.get("SplineName") == "pit_1"]
    lo, hi = [float(marker.get(k)) for k in ("Start", "End")]
    if not 0 <= lo < hi <= 1:
        raise ValueError("Invalid limiter interval")
    arc = np.interp(np.array([lo, hi])*(len(s)-1), np.arange(len(s)), s)
    return pts, arc/s[-1], arc


def solve(geometry, car, wing, fuel, grip, cap, entry, exit_speed):
    points, fractions, arc = geometry
    if not all(np.isfinite(v) and v > 0. for v in (cap, entry, exit_speed)):
        raise ValueError("Provide positive finite pit speeds in m/s")
    sol = vd.solve_pit_qss_3d(points, car, wing_setup=wing, limiter_range_frac=fractions,
                              pit_speed_limit_mps=cap, v_fork_mps=entry, v_join_mps=exit_speed,
                              fuel_kg=fuel, grip_scale=grip)
    s = sol.stations_m
    inside = (s >= arc[0]) & (s <= arc[1])
    if not inside.any() or not np.isfinite(sol.speed_mps).all() or np.any(sol.speed_mps[inside] > cap):
        raise ValueError("Pit speed cap violation or missing observations")
    return dict(stations_m=s.tolist(), speed_mps=sol.speed_mps.tolist(), limiter_m=arc.tolist(),
                max_in_limiter_mps=float(sol.speed_mps[inside].max()), time_s=sol.lap_time_s)
