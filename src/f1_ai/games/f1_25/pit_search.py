"""Bounded lateral proposals on the native open pit curve, in metres.

All proposals require separate readback and physical verification. The planner
does not edit the track or use the name of the circuit.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import native_ai_curve as curve


MAX_SHIFT = 1.5
MAX_ACTIVE = 64
MAX_CUTS = 256


@dataclass(frozen=True)
class Section:
    segment: int
    phase: float
    origin: np.ndarray
    right: np.ndarray
    low: float
    high: float


def _bands(grid, good):
    """Erode every connected sample run. Isolated hits are never a lane."""
    indices = np.flatnonzero(good)
    runs = [r for r in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
            if len(r) >= 2 and grid[r[-1]] - grid[r[0]] > 0.045]
    intervals = []
    for run in runs:
        lo, hi = float(grid[run[0]]), float(grid[run[-1]])
        margin = min(.08, .20*(hi-lo))
        intervals.append((lo + margin, hi - margin))
    return intervals


def _coherent(choices):
    """Resolve disconnected valid bands along the route, without alternating sides on one bend."""
    result = []
    for part in np.split(np.arange(len(choices)), np.flatnonzero(
            np.diff([x[0] for x in choices]) > 3.)+1):
        if not len(part):
            continue
        paths = []
        last = None
        for index in part:
            phase, options = choices[index]
            best = []
            for lo, hi in options:
                central = np.clip(0., lo, hi)
                cost = central**2 + .04/(hi-lo+.1)**2
                if last is None:
                    best.append((cost, [(lo, hi)]))
                    continue
                trials = []
                for prior, path in paths:
                    a, b = path[-1]
                    gap = max(lo-b, a-hi, 0.)
                    step = (a+b-lo-hi)*.5
                    move = (8.*gap**2 + .05*step**2)/max(.10, phase-last)
                    trials.append((prior+cost+move, path+[(lo, hi)]))
                best.append(min(trials))
            last, paths = phase, best
        result.extend(min(paths)[1])
    return result


def sections(plan, faults, safety, *, axes=None, limit=MAX_CUTS):
    """Search cross sections of failing cubics, including their first and last failing phases."""
    sample = []
    for segment in np.unique(plan["segment"][faults]):
        rows = np.flatnonzero(faults & (plan["segment"] == segment))
        n = min(len(rows), 7)
        sample.extend(rows[np.linspace(0, len(rows)-1, n).round().astype(int)])
    if not sample:
        return [], set()
    if len(sample) > limit:
        raise ValueError("Too many independent pit probes for the bounded search")
    sample = np.asarray(sample, int)
    p = plan["points"][sample]
    u = plan["tangent"][sample].copy()
    u[:, 1] = 0.
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    right = np.cross(u, [0., 1., 0.])
    if axes is not None:
        phase = plan["phase"][sample]
        exact = phase == np.floor(phase)
        right[exact] = axes[phase[exact].astype(int)]
    grid = np.linspace(-MAX_SHIFT, MAX_SHIFT, 61)
    points = (p[:, None] + grid[None, :, None]*right[:, None]).reshape(-1, 3)
    heading = np.repeat(u, len(grid), axis=0)
    good = safety.pit_coverage(points)
    ix = np.flatnonzero(good)
    if len(ix):
        good[ix] &= safety.trackspace(points[ix], heading[ix])
    ix = np.flatnonzero(good)
    if len(ix):
        good[ix], _ = safety.body(points[ix], heading[ix])
    choices, rows, blocked = [], [], set()
    for i, mask in enumerate(good.reshape(len(p), -1)):
        j = sample[i]
        segment = int(plan['segment'][j])
        bands = _bands(grid, mask)
        if not bands:
            blocked.add(segment)
        else:
            choices.append((float(plan['phase'][j]), bands))
            rows.append((segment, float(plan['phase'][j]-segment), p[i], right[i]))
    return [Section(*row, *window) for row, window in zip(rows, _coherent(choices), strict=True)], blocked


def influence(count, active):
    """Segment s uses controls s-1, s, s+1, s+2, numbered as on the open native curve."""
    return {i + delta for i in active for delta in (-2, -1, 0, 1) if 1 <= i + delta <= count-3}


def windows(count, requested, frozen, cuts=()):
    """Close blocked stencils first. A shared endpoint cannot move independently."""
    frozen = set(frozen)
    while True:
        earlier = len(frozen)
        for cut in cuts:
            if cut.phase not in (0., 1.) or cut.low <= 0. <= cut.high:
                continue
            idx = int(cut.segment+cut.phase)
            if influence(count, [idx]) & frozen:
                frozen.add(cut.segment)
        if earlier == len(frozen):
            break
    available = sorted(set(requested) - frozen)
    if not available:
        return
    for part in np.split(available, np.flatnonzero(np.diff(available) > 3)+1):
        wanted = {int(i) for i in part}
        controls = [i for i in range(max(1, min(wanted)-1), min(count-1, max(wanted)+3))
                    if not (influence(count, [i]) & frozen)]
        if controls and len(controls) <= MAX_ACTIVE:
            yield wanted, np.array(controls, int)


def _values(coeff, phase):
    """Planar curvature sampled on a fixed grid. Final proof uses continuous extrema."""
    t = phase
    v = .5*coeff[:, 1, None] + coeff[:, 2, None]*t + 1.5*coeff[:, 3, None]*t**2
    a = coeff[:, 2, None] + 3*coeff[:, 3, None]*t
    return (v[:, :, 0]*a[:, :, 2]-v[:, :, 2]*a[:, :, 0]) / np.maximum(
        v[:, :, 0]**2+v[:, :, 2]**2, 1.e-12)**1.5


def solve(points, right, low, high, active, target, cuts, *, junctions=None):
    """Minimize offset and lateral oscillation subject to measured cuts and a radius budget."""
    allowed = np.asarray(active, int)
    segments = np.array(sorted(influence(len(points), allowed)), int)
    if not len(allowed) or len(allowed) > MAX_ACTIVE or not len(segments):
        return None
    if np.any(low[allowed] > high[allowed]) or not np.isfinite(target) or target <= 0:
        return None
    selected = [c for c in cuts if c.segment in segments]
    indices = np.array([c.segment-1 for c in selected], int)
    phase = np.array([c.phase for c in selected])
    starts = np.array([c.origin for c in selected])
    direction = np.array([c.right for c in selected])
    minimum = np.array([c.low for c in selected])
    maximum = np.array([c.high for c in selected])
    grid = np.linspace(0., 1., 9)[None, :, None]
    basis = (np.arange(len(points))[:, None] == allowed).astype(float)
    d1 = np.diff(basis, axis=0)
    d2 = np.diff(d1, axis=0)
    cost = np.eye(len(allowed)) + 1.5*d1.T@d1 + 3.*d2.T@d2
    margin = 1.01

    ends = np.array([allowed.min() <= 2, allowed.max() >= len(points)-3])
    if junctions is not None and ends.any():
        from .pit_transfer import end_radii

        before = end_radii(points, junctions)
        thresholds = np.where(before >= target, target*margin, before)

    def constraints(x):
        new = points.copy()
        new[allowed] += right[allowed]*x[:, None]
        c = curve.coefficients(new)
        k = _values(c[segments-1], grid).ravel()*target*margin
        terms = [1.-k, 1.+k]
        if junctions is not None and ends.any():
            link = curve.coefficients(np.vstack([junctions[:2], new[1:-1], junctions[2:]]))[[0, -1]]
            turn = (_values(link[ends], grid)*thresholds[ends, None]).ravel()
            terms.extend((1.-turn, 1.+turn))
        if len(indices):
            shift = ((curve.evaluate(c[indices], phase)-starts)*direction).sum(1)
            terms.extend((shift-minimum, maximum-shift))
        return np.concatenate(terms)

    result = minimize(lambda x: x@cost@x, np.zeros(len(allowed)), method="SLSQP",
                      jac=lambda x: 2.*(cost@x), bounds=list(zip(low[allowed], high[allowed])),
                      constraints=dict(type="ineq", fun=constraints),
                      options=dict(ftol=1.e-7, maxiter=90))
    if not result.success or not np.isfinite(result.x).all() or np.min(constraints(result.x)) < -1.e-6:
        return None
    offsets = np.zeros(len(points))
    offsets[allowed] = result.x
    offsets[np.abs(offsets) < .001] = 0.
    return offsets
