"""Static tracking envelope and sampled coverage of a native PIT curve."""

import numpy as np
from .clearance import body_offsets


class PitSafety:
    """Declared tracking envelope, not a fitted native controller model."""

    def __init__(
        self,
        surface,
        profiles,
        coverage,
        policy,
        pit_coverage=None,
        *,
        tracking_position_m=1.0,
        tracking_yaw_deg=10.0,
    ):
        if policy not in ('PAVED', 'ONE_WHEEL'):
            raise ValueError('Unknown PIT shoulder policy')
        self.surface, self.profiles, self.coverage, self.policy = surface, profiles, coverage, policy
        self.pit_coverage = pit_coverage
        self.tracking_position_m = float(tracking_position_m)
        self.tracking_yaw_deg = float(tracking_yaw_deg)
        if not (0 <= self.tracking_position_m <= 10 and 0 <= self.tracking_yaw_deg < 90):
            raise ValueError("Invalid PIT tracking envelope")

    def with_tracking(self, position_m, yaw_deg):
        return PitSafety(
            self.surface,
            self.profiles,
            self.coverage,
            self.policy,
            self.pit_coverage,
            tracking_position_m=position_m,
            tracking_yaw_deg=yaw_deg,
        )

    def poses(self, points, tangent):
        points = np.asarray(points, float)
        t = np.asarray(tangent, float).copy()
        t[:, 1] = 0
        if not np.isfinite(t).all() or not np.isfinite(points).all() or np.any(np.linalg.norm(t, axis=1) < 1e-8):
            raise ValueError('Invalid PIT tracking heading')
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        right = np.cross(t, [0, 1, 0])
        for drift in (0.0, -self.tracking_position_m, self.tracking_position_m):
            p = points + right * drift
            for angle in (0.0, -self.tracking_yaw_deg, self.tracking_yaw_deg):
                a = np.deg2rad(angle)
                h = t.copy()
                h[:, 0] = t[:, 0] * np.cos(a) - t[:, 2] * np.sin(a)
                h[:, 2] = t[:, 0] * np.sin(a) + t[:, 2] * np.cos(a)
                yield p, h

    def body(self, points, tangent, *, progress=None, failures=None):
        good = np.ones(len(points), bool)
        if failures is not None:
            failures.update({k: np.zeros(len(points), bool) for k in ("wall", "floor", "wheel", "unresolved")})
        detail = dict(
            floor_bad=0,
            wall_bad=0,
            low_wall_bad=0,
            wheel_bad=0,
            tracking_pose_checks=0,
            inferred_hard_seam_samples=0,
            inferred_count_scope='Evaluated wheel-grid samples including repeated poses/wheels/geometry profiles; general body-floor queries excluded.',
        )
        for pose, (p, t) in enumerate(self.poses(points, tangent)):
            if progress is not None:
                progress(pose, 9, "Body and wheel support")
            ix = np.flatnonzero(good)
            if not len(ix):
                break
            local = {} if failures is not None else None
            physical, checked = self.surface.body(p[ix], t[ix], allow_wing_overhang=True, failures=local)
            if failures is not None:
                for key, mask in local.items():
                    failures[key][ix[mask]] = True
            detail['tracking_pose_checks'] += len(ix)
            for key in ('floor_bad', 'wall_bad', 'low_wall_bad'):
                detail[key] += checked[key]
            good[ix[~physical]] = False
            active = ix[physical]
            if len(active):
                unresolved = np.zeros(len(active), bool) if failures is not None else None
                wheels, report = self.surface.wheel_support(
                    p[active], t[active], self.profiles, policy=self.policy, unresolved=unresolved)
                if failures is not None:
                    failures["wheel"][active[~wheels]] = True
                    failures["unresolved"][active[unresolved]] = True
                good[active[~wheels]] = False
                detail['wheel_bad'] += int((~wheels).sum())
                detail['inferred_hard_seam_samples'] += report['inferred_hard_seam_samples']
        return good, detail

    def trackspace(self, points, tangent):
        good = np.ones(len(points), bool)
        for p, t in self.poses(points, tangent):
            ix = np.flatnonzero(good)
            if not len(ix):
                break
            covered = (
                np.asarray(self.coverage(footprint(p[ix], t[ix]).reshape(-1, 3)), bool).reshape(len(ix), -1).all(1)
            )
            good[ix[~covered]] = False
        return good


def footprint(points, tangent, *, reserve=True):
    tangent = np.asarray(tangent, float).copy()
    tangent[:, 1] = 0
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    right = np.cross(tangent, [0, 1, 0])
    offset = body_offsets(reserve)
    return points[:, None] + right[:, None] * offset[None, :, 0, None] + tangent[:, None] * offset[None, :, 1, None]


TRACKING_TIERS = (
    dict(
        name='standard',
        total_lateral_m=1.0,
        residual_tracking_m=0.75,
        total_yaw_deg=10.0,
        halfwidth_m=0.25,
        authored_halfwidth_m=0.249,
    ),
    dict(
        name='narrow',
        total_lateral_m=0.50,
        residual_tracking_m=0.35,
        total_yaw_deg=6.0,
        halfwidth_m=0.15,
        authored_halfwidth_m=0.149,
    ),
    dict(
        name='street_narrow',
        total_lateral_m=0.25,
        residual_tracking_m=0.15,
        total_yaw_deg=4.0,
        halfwidth_m=0.10,
        authored_halfwidth_m=0.099,
    ),
)
STEP_M = 0.2
MAX_SAMPLES = 65_536


def pit_layout(root):
    """Bind the two main controls and the exclusive pit chain."""
    from .side_markers import graph

    gates, routes = graph(root)
    (main,) = [r for r in routes if r["type"] == "track"]
    (pit,) = [r for r in routes if r["type"] == "pit"]
    shared = set(main["gates"])
    ids = pit["gates"]
    if (
        not main["closed"]
        or pit["closed"]
        or not 5 <= len(ids) <= 4096
        or ids[0] not in shared
        or ids[-1] not in shared
        or shared.intersection(ids[1:-1])
    ):
        raise ValueError("Unsupported shared pit gate topology")
    return gates, ids


def lane_points(root):
    """Use every lane to determine sampling density, including both limit channels."""
    from .space_lines import validate_waypoints

    gates, ids = pit_layout(root)
    rows = []
    for gid in ids:
        gate = gates[gid]
        validate_waypoints(gate, required=True)
        rows.append({w.get("type"): float(w.get("length")) for w in gate.find("waypoints")})
    p, n = (
        np.array([[float(gates[g].find(name).get(c)) for c in "xyz"] for g in ids])
        for name in ("position", "normal")
    )
    if (
        not np.isfinite(p).all()
        or np.max(np.abs(p)) > 1.0e6
        or not np.isfinite(n).all()
        or not np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=0.02)
    ):
        raise ValueError("Invalid PIT position or gate normal")
    lanes = {}
    for kind in rows[1]:
        offsets = np.asarray([row.get(kind, np.nan) for row in rows])
        if not np.isfinite(offsets).all() or np.max(np.abs(offsets)) > 1000:
            raise ValueError("Missing or invalid PIT waypoint")
        lanes[kind] = p + n * offsets[:, None]
    return ids, lanes


def sampling_counts(lanes, step=STEP_M):
    from . import native_ai_curve as curve

    if not np.isfinite(step) or step <= 0:
        raise ValueError("Invalid native curve sampling distance")
    counts = np.maximum.reduce([curve._sample_counts(curve.coefficients(p), step) for p in lanes.values()])
    if counts.sum() > MAX_SAMPLES:
        raise ValueError("PIT sampling budget exceeded")
    return counts


def pit_axis(root):
    from . import native_ai_curve as curve

    ids, lanes = lane_points(root)
    counts = sampling_counts(lanes)
    line = lanes['racing_line']
    return ids, curve.sample(line, counts=counts), curve.coefficient_max_curvature(curve.coefficients(line))
