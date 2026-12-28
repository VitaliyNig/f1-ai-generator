"""Limits of the elastic tyre reaction for a given quasi-static solution.

Hold the two axle loads and the achieved roll moment fixed. Allow arbitrary
changes of front/rear load transfer, even those precluded by the actual
suspension. Failure of this relaxed test rules out spring-only support at
the specified loads. Passing it is not proof of equilibrium or contact.
"""

from dataclasses import dataclass

import numpy as np


# A numerical threshold in N, above the tolerance of the wheel solver.
# It is unrelated to measurement error or the precision of the game data.
_FORCE_EPS_N = 1.0e-6
_WHEELS = ("FL", "FR", "RL", "RR")
# In the order of the eight rows of demand below. For example, rear_left
# is a bound on the rear left even with all front load on the left.
_CONSTRAINTS = (
    "front_axle",
    "rear_axle",
    "left",
    "right",
    "rear_left",
    "rear_right",
    "front_left",
    "front_right",
)


def _positive(values, size):
    a = np.asarray(values)
    if a.shape != (size,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all() or np.any(a <= 0.0):
        raise ValueError(f"Expected {size} positive finite values")
    return a.astype(float, copy=False)


@dataclass(frozen=True)
class Capacity:
    excess_n: np.ndarray  # FL, FR, RL, RR at the modelled load split
    assigned: np.ndarray  # at least one assigned load above its spring limit
    axle: np.ndarray  # either axle total exceeds the sum of its limits
    moment: np.ndarray  # otherwise the achieved roll moment cannot be held
    _shortfall: np.ndarray
    _weights: np.ndarray

    def per_constraint(self, rates):
        """Per-wheel shortfall for each independent constraint and station."""
        return self._shortfall / (self._weights @ _positive(rates, 4))[:, None]

    def minimum_peak(self, rates):
        """Least common ceiling on the extra reaction divided by each rate.

        Use unit rates for newtons or positive VCMPD damping in N s/m for
        m/s along the local normal. This does not estimate a measured speed.
        """
        return self.per_constraint(rates).max(axis=0)


def _constraints(tracks_m):
    tf, tr = _positive(tracks_m, 2)
    # With loads F_a and limits U_as, a left load at axle a must lie in
    # [max(0,F_a-U_aR), min(F_a,U_aL)]. The total moment fixes the sum
    # of left loads weighted by track width. The right side supplies the
    # equivalent lower bound. Expand the two minima for each side, omitting
    # the trivial case where both are bounded by F. Each row then requires
    # A @ loads <= max(A,0) @ U, including the two axle constraints.
    axle = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    side = np.array([[tf, 0.0, tr, 0.0], [0.0, tf, 0.0, tr]])
    demand = np.vstack((axle, side, side - tf * axle[0], side - tr * axle[1]))
    return demand, np.maximum(demand, 0.0)


def signed_excess(wheels_n, limits_n, tracks_m, label):
    """Signed N for one named constraint, including any remaining margin.

    Compare exactly the same side or wheel at the other sampling point,
    even if its largest violation belongs to a different constraint.
    """
    loads = np.asarray(wheels_n)
    if (
        loads.shape != (4,)
        or loads.dtype.kind not in "iuf"
        or not np.isfinite(loads).all()
        or np.any(loads < 0.0)
    ):
        raise ValueError("Expected four finite nonnegative wheel loads")
    limits = _positive(limits_n, 4)
    if label in _WHEELS:
        i = _WHEELS.index(label)
        value = loads[i] - limits[i]
    else:
        i = _CONSTRAINTS.index(label)
        demand, weights = _constraints(tracks_m)
        value = (demand[i] @ loads - weights[i] @ limits) / weights[i].sum()
    return float(value) if abs(value) > _FORCE_EPS_N else 0.0


def capacity(wheels_n, limits_n, tracks_m):
    """Solve the relaxed four-wheel problem using eight linear inequalities."""
    loads = np.asarray(wheels_n)
    if (
        loads.ndim != 2
        or loads.shape[0] != 4
        or not loads.size
        or loads.dtype.kind not in "iuf"
        or not np.isfinite(loads).all()
        or np.any(loads < 0.0)
    ):
        raise ValueError("Expected four finite nonnegative wheel loads per station")
    limits = _positive(limits_n, 4)
    demand, weights = _constraints(tracks_m)
    margin = demand @ loads - (weights @ limits)[:, None]
    shortfall = np.where(margin > _FORCE_EPS_N * weights.sum(axis=1)[:, None], margin, 0.0)
    delta = loads - limits[:, None]
    excess = np.where(delta > _FORCE_EPS_N, delta, 0.0)
    axle_bad = (shortfall[:2] > 0.0).any(axis=0)
    return Capacity(
        excess,
        (excess > 0.0).any(axis=0),
        axle_bad,
        ~axle_bad & (shortfall[2:] > 0.0).any(axis=0),
        shortfall,
        weights,
    )


def _damping(row):
    values = []
    for axle in ("front", "rear"):
        for side in ("left", "right"):
            x = row[axle][side].get("SpringDamping")
            if x is not None and (not np.isfinite(x) or x < 0.0):
                raise ValueError("Invalid tyre damping")
            values.append(None if x is None else float(x))
    return tuple(values)


def _section(excess, labels):
    """Keep the peak and adjacent centres violating the *same* constraint.

    An opposite-side overload in the next bend does not extend the first
    observation. Main may omit a final time span. Never join across it.
    """
    peak = int(excess.max(axis=0).argmax())
    row = int(excess[:, peak].argmax())
    active = excess[row] > 0.0
    stops = np.flatnonzero(~active)
    split = int(np.searchsorted(stops, peak))
    first = int(stops[split - 1]) + 1 if split else 0
    last = int(stops[split]) - 1 if split < len(stops) else len(active) - 1
    return dict(
        constraint=labels[row],
        peak_n=float(excess[row, peak]),
        peak_sample=peak,
        first_sample=first,
        last_sample=last,
    )


def summary(wheels_n, limits_n, tracks_m, conditions):
    """Keep distinct damping groups even when the four spring rates agree."""
    known = np.array([v is not None for v in limits_n])
    if not known.any():
        return None
    if known.all():
        test = capacity(wheels_n, limits_n, tracks_m)
        extra = test.excess_n
    else:
        test = None
        # A legacy source can specify just one axle. Keep that evidence
        # without an inference about redistributing all four loads.
        delta = wheels_n - np.array([np.inf if x is None else x for x in limits_n])[:, None]
        extra = np.where(delta > _FORCE_EPS_N, delta, 0.0)
    peak = extra.max(axis=1)
    result = dict(
        elastic_limit_n=[None if x is None else float(x) for x in limits_n],
        peak_excess_n=[float(x) if ok else None for x, ok in zip(peak, known)],
        peak_excess_sample=[int(i) if x > 0.0 else None for i, x in zip(extra.argmax(axis=1), peak)],
    )
    if test is not None:
        demand = test.per_constraint(np.ones(4))
        free = demand.max(axis=0)
        result.update(
            assigned_samples=int(test.assigned.sum()),
            axle_samples=int(test.axle.sum()),
            moment_samples=int(test.moment.sum()),
            peak_unavoidable_n=float(free.max()),
            peak_unavoidable_sample=int(free.argmax()) if free.any() else None,
        )
    if not peak.any():
        return result
    result["assigned_section"] = _section(extra, _WHEELS)
    if test is not None and free.any():
        result["unavoidable_section"] = _section(demand, _CONSTRAINTS)
    groups = {}
    for name, row in conditions.items():
        groups.setdefault(_damping(row), []).append(name)
    result["normal_speed"] = []
    for rates, names in groups.items():
        assigned = [float(x / c) if ok and c else None for x, c, ok in zip(peak, rates, known)]
        # A missing or zero damper must not turn a positive shortfall into
        # a reported required speed of zero.
        free = test.minimum_peak(rates) if test is not None and all(rates) else None
        result["normal_speed"].append(
            dict(
                compounds=names,
                damping_ns_m=list(rates),
                peak_by_wheel_mps=assigned,
                minimum_peak_mps=None if free is None else float(free.max()),
                minimum_peak_sample=int(free.argmax()) if free is not None and free.any() else None,
            )
        )
    return result
