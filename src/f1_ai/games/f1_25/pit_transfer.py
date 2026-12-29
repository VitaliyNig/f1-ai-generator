"""Transfer bounded lateral offsets to exclusive native pit gates.

Keep the measured plan-view strips fixed. Reproject the authored height offset
and the cross slope onto the same TRN deck. The TrackSpace spline is read-only.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
import xml.etree.ElementTree as ET

import numpy as np

from . import bxml, layout_guards, pit_sampling, pit_stations, native_ai_curve as curve
from .clearance import PIT_HARD_ROAD_CODES
from .formats import parse_bxml
from .line_application import forward_bound
from .pit_search import MAX_SHIFT, influence


@dataclass
class Controls:
    ids: list
    points: np.ndarray
    right: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    junctions: np.ndarray


def _xyz(rows, field):
    return np.array([[float(g.find(field).get(dim)) for dim in "xyz"] for g in rows])


def _junctions(root):
    from .connectors import _route_data

    info = _route_data(root)
    order = info["main_ids"]
    p = info["P3"]
    a, b = info["entry_gate"], info["exit_gate"]
    return np.array([p[order[order.index(a)-1]], p[a], p[b], p[order[(order.index(b)+1) % len(order)]]])


def end_radii(points, join):
    chains = np.vstack([join[:2], points[1:-1], join[2:]])
    end = curve.coefficients(chains)[[0, -1]]
    return np.array([1./max(1.e-9, curve.coefficient_max_curvature([c])["curvature"]) for c in end])


def controls(root):
    gates, ids = pit_sampling.pit_layout(root)
    rows = [gates[i] for i in ids]
    _, lanes = pit_sampling.lane_points(root)
    normal = _xyz(rows, "normal")
    width = np.linalg.norm(normal[:, [0, 2]], axis=1)
    if np.min(width) < .9:
        raise ValueError("Unsupported pit cross slope")
    direction = normal.copy()
    direction[:, 1] = 0.
    direction /= width[:, None]
    lines = np.array([[float(w.get("length")) for w in list(g.find("waypoints"))[:7]] for g in rows])
    if np.any(lines[1:-1, 4] != 0.):
        raise ValueError("Pit fitting requires the authored centre to be the racing waypoint")
    low = np.maximum.reduce((np.full(len(ids), -MAX_SHIFT), lines[:, 0]*width+.15, lines[:, 2]*width+.30))
    high = np.minimum.reduce((np.full(len(ids), MAX_SHIFT), lines[:, 1]*width-.15, lines[:, 3]*width-.30))
    if np.any(low[1:-1] > 0) or np.any(high[1:-1] < 0):
        raise ValueError("Existing centre outside the usable pit gate bounds")
    low[[0, -1]] = high[[0, -1]] = 0.
    return Controls(list(ids), lanes["racing_line"], direction, low, high, _junctions(root))


def _project(surface, old, target, right):
    width = .10
    samples = np.vstack([old, target, target-width*right, target+width*right])
    y, codes, ok = surface.ground_hit(samples, infer_seams=False)
    if (not ok.all() or not np.isfinite(y).all() or np.max(abs(y-samples[:, 1])) > .50
            or not np.isin(codes[len(old):], PIT_HARD_ROAD_CODES).all()):
        raise ValueError("Missing same-deck pit road witness")
    base, centre, left, far = np.split(y, 4)
    grade = (far-left)/(2.*width)
    if np.max(abs(grade)) > .16 or np.max(abs(centre-.5*(left+far))) > .015:
        raise ValueError("Discontinuous pit cross slope")
    point = target.copy()
    point[:, 1] = old[:, 1] + centre - base
    normal = right.copy()
    normal[:, 1] = grade
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return point, normal


def _update(gate, point, normal):
    old_p = _xyz([gate], "position")[0]
    old_n = _xyz([gate], "normal")[0]
    scale = normal[[0, 2]] @ normal[[0, 2]]
    for field, values in (("position", point), ("normal", normal)):
        for dim, value in zip("xyz", values):
            gate.find(field).set(dim, format(value, ".12g"))
    for mark in gate.find("waypoints"):
        if mark.get("type") == "racing_line":
            continue
        vector = old_p + old_n*float(mark.get("length")) - point
        mark.set("length", format(vector[[0, 2]] @ normal[[0, 2]] / scale, ".12g"))


def readback(package, data, shifts, surface, *, cap):
    """Build and re-read only a local proposal. No mutation of the original package."""
    source = package.roots["AISplineData"]
    mask = shifts != 0.
    if (shifts.shape != (len(data.ids),) or not np.isfinite(shifts).all() or not mask.any()
            or np.any(shifts < data.lower-1.e-7) or np.any(shifts > data.upper+1.e-7)
            or mask[0] or mask[-1]):
        raise ValueError("Pit shift outside its measured gate")
    indices = np.flatnonzero(mask)
    old, right = data.points[mask], data.right[mask]
    points, normals = _project(surface, old, old+right*shifts[mask, None], right)
    candidate = deepcopy(source)
    gates, ids = pit_sampling.pit_layout(candidate)
    for i, point, normal in zip(indices, points, normals):
        _update(gates[ids[i]], point, normal)
    (item,) = (r for r in package.records.values() if r["type"] == "AISplineData")
    parts = bxml.checked_fragments(candidate, item["data"])
    saved = parse_bxml(parts[0])
    independent = _verify(source, saved, indices, points, normals)
    trial = replace(package, roots=dict(package.roots, AISplineData=saved))
    layout = layout_guards.validate(trial, pit_kph=cap)
    pit_stations.mapping(saved, package.roots["TrackSpace"])
    return saved, independent, layout


def _verify(source, saved, indices, expected, direction):
    """Check all gate identities, unchanged fields and world strips on the parsed candidate."""
    restored = deepcopy(saved)
    before, ids = pit_sampling.pit_layout(source)
    gates, second = pit_sampling.pit_layout(restored)
    moved = [ids[i] for i in indices]
    if ids != second or set(moved) & {ids[0], ids[-1]}:
        raise ValueError("Pit fitting changed a shared control")
    rows = [gates[gid] for gid in moved]
    p, n = _xyz(rows, "position"), _xyz(rows, "normal")
    if (np.max(abs(p-expected)) > 1.e-6 or np.max(abs(n-direction)) > 1.e-7
            or not np.isfinite(p).all() or not np.isfinite(n).all()):
        raise ValueError("Pit surface mismatch after serialization")
    _, original = pit_sampling.lane_points(source)
    _, revised = pit_sampling.lane_points(saved)
    first, last = original["racing_line"], revised["racing_line"]
    error = max(float(np.max(np.linalg.norm((revised[k]-original[k])[:, [0, 2]], axis=1)))
                for k in original if k != "racing_line")
    if not error < .001:
        raise ValueError("Pit boundaries moved in the ground plane")
    alignment = np.cross(curve.gate_tangents(last)[indices], [0., 1., 0.])
    if np.min((alignment*n).sum(1)) < .94:
        raise ValueError("Pit gate misaligned with the new heading")
    for gid in moved:
        for field in ("position", "normal"):
            for dim in "xyz":
                gates[gid].find(field).set(dim, before[gid].find(field).get(dim))
        for a, b in zip(before[gid].find("waypoints"), gates[gid].find("waypoints"), strict=True):
            if a.get("type") != "racing_line":
                b.set("length", a.get("length"))
    if ET.tostring(source) != ET.tostring(restored):
        raise ValueError("Protected pit fields changed")
    return dict(gates=moved, max_boundary_drift_xz_m=error, segments=sorted(influence(len(ids), indices.tolist())),
                max_shift_m=float(np.max(np.linalg.norm((first-last)[:, [0, 2]], axis=1))),
                max_height_change_m=float(np.max(abs(first[:, 1]-last[:, 1]))),
                forward_lower_bound=forward_bound(first, last, closed=False), readback=True)


def overlay(root, fitted, moved):
    """Make the original main-line control case use the very same fitted pit branch."""
    result = deepcopy(root)
    target, ids = pit_sampling.pit_layout(result)
    source, new_ids = pit_sampling.pit_layout(fitted)
    if ids != new_ids or not set(moved) <= set(ids[1:-1]):
        raise ValueError("Unrelated pit route in the approach comparison")
    for gid in moved:
        target[gid][:] = deepcopy(list(source[gid]))
    return result
