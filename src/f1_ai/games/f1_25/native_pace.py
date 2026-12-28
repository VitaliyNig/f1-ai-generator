"""Search for pace on the native F1 gate sections, in horizontal metres.

Only an in-memory proposal generator. The caller must still check the written
AISpline, continuous boundaries, shape, fine TRN coverage and all class times.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from . import line_metrics as metrics
from . import dynamics as dynamics


def _acceleration_sections(grid, solution):
    """Gate intervals from a corner's speed minimum through its exit run."""
    s = grid['gate_stations_m'][:-1]
    speed = np.interp(s, solution.stations_m, solution.speed_mps)
    k = np.interp(s, solution.stations_m, grid['kappa_h'])
    rising = np.roll(speed, -1) > speed
    minima = np.flatnonzero(rising & ~np.roll(rising, 1) & (k > 1. / 500.))
    mask = np.zeros(len(s), bool)
    for i in minima:
        j = i
        while rising[j] and not mask[j]:
            mask[j] = True
            j = (j + 1) % len(s)
    return mask, len(minima)


def _gate_intervals(grid, solution):
    """Elapsed seconds between corresponding BuildGraph gates, including the seam."""
    clock = np.interp(grid['gate_stations_m'], np.r_[solution.stations_m, grid['length_m']],
                      np.r_[solution.elapsed_time_s, solution.lap_time_s])
    return np.diff(clock)


def _windows(grid, solution, free):
    """Disjoint finite-difference probes, including the following acceleration.

    Perturbing knot i affects four native cubic pieces. Include braking before
    them and follow the car beyond the apex to the next sustained braking.
    Grouping is only an approximation for generating directions. Neither the
    timings nor the decision on a delivered line use independent sectors.
    """
    s = np.asarray(grid['gate_stations_m'])
    n, lap = len(s) - 1, s[-1]
    gates = s[:-1]
    acc = solution.longitudinal_accel_mps2
    braking = solution.stations_m[:-1][(acc < -1.) & (np.roll(acc, -1) < -1.)]
    braking = np.r_[braking, braking + lap, braking + 2. * lap]
    extended = np.r_[gates - lap, gates, gates + lap, gates + 2. * lap]
    groups, used = [], []
    for i in np.flatnonzero(free):
        # The window is anchored to gate indices even when a proposal changes
        # the length of the lap. Include at least the full support + a halo.
        k = n + int(i)
        left = min(k - 3, np.searchsorted(extended, gates[i] - 140., side='right') - 1)
        exit_gate = k + 2
        tail = max(gates[i] + 100., extended[exit_gate] + 30.)
        j = np.searchsorted(braking, tail)
        end = min(tail + 500., braking[j]) if j < len(braking) else tail + 180.
        right = min(left + n, np.searchsorted(extended, end))
        if right <= exit_gate:
            left, right = k - n // 3, k - n // 3 + n
        section = np.arange(left - 2, right + 2) % n
        slot = next((j for j, mask in enumerate(used) if not mask[section].any()), len(used))
        if slot == len(used):
            groups.append([])
            used.append(np.zeros(n, bool))
        used[slot][section] = True
        groups[slot].append((i, left - n, exit_gate - n, right - n))
    return groups


class _Phase:
    """Differentiate the line without moving the sampling lattice across TRN.

    Preserve the original bank, grade, vertical curvature and aero zone limits.
    Only the horizontal curvature and travelled distances vary. This is a
    paired stability test of geometry, not an alternative road measurement.
    """

    def __init__(self, grid, model):
        from . import ocp as ocp

        self.grid = grid
        phase = grid['native_phase']
        self.n = len(grid['gate_stations_m']) - 1
        self.knot = np.floor(phase).astype(int) % self.n
        self.frac = phase - np.floor(phase)
        points = grid['points_xyz']
        self.lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        self.station = np.r_[grid['stations_m'], grid['length_m']]
        self.intervals = np.diff(self.station)
        self.fuel = model.get('fuel_kg', 40.)
        self.pressure = model.get('barometric_pressure', 1.)
        self.configs = []
        ensemble = model.get('ensemble')
        if ensemble is None:
            ensemble = ocp.default_representative_ensemble(model.get('peloton'))
        for weight, profile in ensemble:
            wings = dynamics.build_aero_activation_map(
                # solve_qss_3d applies the curvature cut on each individual
                # trial. Filtering here as well can only close eligible flaps.
                grid['stations_m'], grid['length_m'], profile, model.get('xmode_source'), kappa_h=None,
                maintrack_spline_pts=model.get('maintrack_spline_pts'))
            setup = dynamics.ai_wing_setup(profile.package, model.get('wing_setup', 'medium'))
            self.configs.append((float(weight), profile, setup, wings))
        self.weight = sum(c[0] for c in self.configs)
        if not np.isfinite(self.weight) or self.weight <= 0. or any(c[0] < 0. for c in self.configs):
            raise ValueError('Native pace requires positive total vehicle weight')

    @cached_property
    def before(self):
        return self.laps(self.grid)

    def displaced(self, points):
        from . import native_ai_curve as curve

        coeff = curve.coefficients(np.vstack((points[-1:], points, points[:2])))
        sample = curve.evaluate(coeff[self.knot], self.frac)
        chord = np.linalg.norm(np.roll(sample, -1, axis=0) - sample, axis=1)
        # Keep the original arc-length quadrature correction for each interval.
        # The same curve is an identity transform, including a short closing edge.
        station = np.r_[0., np.cumsum(self.intervals + (chord - self.lengths))]
        if self.lengths[-1] < 1.e-8 and len(sample) > 3:
            k = dynamics._planar_curvature(sample[:-1])
            k = np.r_[k, k[0]]
        else:
            k = dynamics._planar_curvature(sample)
        kh = (.65 * dynamics._gaussian_filter1d(abs(k), .8)
              + .35 * dynamics._maximum_filter1d_3(abs(k)))
        return dict(self.grid, stations_m=station[:-1], length_m=station[-1], kappa_h=kh)

    def solutions(self, grid, *, grip=None):
        for weight, profile, setup, wings in self.configs:
            sol = dynamics.solve_qss_3d(grid, profile, setup, xmode_map=wings, local_grip_scale=grip,
                                        fuel_kg=self.fuel, barometric_pressure=self.pressure)
            yield weight, profile.package, sol

    def clock(self, points):
        """Map elapsed time to matching native gate phases for both probes."""
        clock = np.zeros(self.n + 1)
        for weight, _, sol in self.solutions(self.displaced(points)):
            clock += weight * np.interp(self.grid['gate_stations_m'], self.station,
                                        np.r_[sol.elapsed_time_s, sol.lap_time_s])
        return clock / self.weight

    def dual_clock(self, points):
        """Dual-bounded native controller clock: max(kappa_spline, 1/|node+0xbc|) inside 3D QSS.

        Directly exposes discrete F1 25 gate-radius (node+0xbc) dips to the LP gradient
        while staying strictly bounded by 3D banking, grade, and crest physics.
        """
        from . import native_endpoint_radius as ner

        moved = self.displaced(points)
        bc = np.clip(np.abs(np.asarray(ner.route_node_radii(points, closed=True)['end_parameter_bc'], dtype=float)), 5.0, 500.0)
        seg_bc = np.minimum(bc, np.roll(bc, -1))
        r_st = seg_bc[self.knot]
        kap_bc = np.where(r_st < 499.0, 1.0 / np.maximum(r_st, 5.0), 0.0)
        dual = dict(moved, kappa_h=np.maximum(moved['kappa_h'], kap_bc))
        clock = np.zeros(self.n + 1)
        for weight, _, sol in self.solutions(dual):
            clock += weight * np.interp(self.grid['gate_stations_m'], self.station,
                                        np.r_[sol.elapsed_time_s, sol.lap_time_s])
        return clock / self.weight

    def laps(self, grid, *, grip=None):
        by_class = {}
        weighted = 0.
        for weight, package, sol in self.solutions(grid, grip=grip):
            if weight > 0.:
                by_class.setdefault(package, []).append((weight, sol.lap_time_s))
                weighted += weight * sol.lap_time_s
        times = {key: round(float(np.average([t for w, t in rows], weights=[w for w, t in rows])), 4)
                 for key, rows in by_class.items()}
        return dict(weighted_lap_s=round(weighted / self.weight, 4), class_lap_times_s=times)

    def check(self, points):
        from . import gate_transfer as transfer

        moved = self.displaced(points)
        after = self.laps(moved)
        reason, delta = transfer._pace(self.before, after)
        a, b = self.before['class_lap_times_s'], after['class_lap_times_s']
        return dict(passed=reason == 'accepted', reason=reason, delta_s=delta,
                    before_s=self.before['weighted_lap_s'], after_s=after['weighted_lap_s'],
                    class_deltas_s={k: round(b[k] - a[k], 4) for k in a},
                    class_before_s=a.copy(), class_after_s=b,
                    length_before_m=float(self.station[-1]), length_after_m=float(moved['length_m']),
                    samples=len(self.knot), measured_banking=int(np.sum(self.grid['bank_valid'])))


def _confirmed_surface(grid):
    """A missing or competing floor at even one QSS station invalidates a clock."""
    coverage = dynamics.surface_grid_summary(grid)
    return (coverage['source'] == 'trn' and not coverage['error']
            and coverage['total_stations'] > 0
            and coverage['valid_stations'] == coverage['total_stations'])


def roster_sensitivity(before, after, model, *, fuel_kg=10., _grids=None):
    """Report the paired difference at one fuel mass for each available VTF.

    Change mass only, retaining the pressure, wings, energy model and tyre
    assumptions of the primary clock. This is not a qualifying session.
    """
    if not np.isfinite(fuel_kg) or fuel_kg < 0:
        raise ValueError('Invalid fuel mass')
    result = dict(status='insufficient_data', fuel_kg=float(fuel_kg), classes={})
    peloton = model.get('peloton')
    if not peloton:
        return dict(result, reason='no_vtf')
    roster, info = dynamics._race_roster(peloton, use_provided_roster=False)
    profiles = [car for cars in roster.values() for car in cars]
    if not profiles:
        return dict(result, reason='no_vtf')
    terrain = model.get('trn_source')
    if terrain is None:
        return dict(result, reason='surface')
    if _grids:
        orig, moved = _grids
    else:
        orig, moved = (metrics.build_qss_grid_with_banking(p, trn_source=terrain) for p in (before, after))
        if not _confirmed_surface(orig) or not _confirmed_surface(moved):
            return dict(result, reason='surface')
        if _grids is not None:
            _grids.extend((orig, moved))
    by_class = {}
    for name, cars in roster.items():
        for car in cars:
            setup = dynamics.ai_wing_setup(car.package, model.get('wing_setup', 'medium'))
            times = [dynamics.solve_qss_3d(grid, car, setup, xmode_map=model.get('xmode_source'),
                         maintrack_spline_pts=model.get('maintrack_spline_pts'), fuel_kg=fuel_kg,
                         barometric_pressure=model.get('barometric_pressure', 1.)).lap_time_s
                     for grid in (orig, moved)]
            if not all(np.isfinite(t) and t > 0. for t in times):
                return dict(result, reason='timing')
            group = by_class.setdefault(car.package, dict(stock_complete=info[name]['stock_complete'],
                                                           vehicles={}))
            group['vehicles'][car.car] = float(times[1]-times[0])
    for group in by_class.values():
        values = list(group['vehicles'].values())
        group.update(faster=sum(t < -.001 for t in values), slower=sum(t > .001 for t in values),
                     median_delta_s=float(np.median(values)), min_delta_s=min(values), max_delta_s=max(values))
    return dict(result, status='modelled', classes=by_class)


def race_roster_check(before, after, model):
    """Certify the same line for the stock grid at representative race fuel loads.

    These are paired sensitivity tests of the dry pace model, not an estimate of
    a team's starting fuel. Keep the primary mass first, then test light cars
    early. A candidate may be rejected at the first demonstrated regression.
    """
    primary = float(model.get('fuel_kg', 40.))
    loads = dict.fromkeys((primary, 10., 5., 15., 20., 25., 30., 35., 40.))
    grids = []  # local to one exact before/after pair, never shared across lines
    checks = []
    for mass in loads:
        report = roster_sensitivity(before, after, model, fuel_kg=mass, _grids=grids)
        groups = report.get('classes', {})
        complete = all(groups.get(package, {}).get('stock_complete') and
                       groups[package]['vehicles'].keys() == dynamics._QUALIFYING_ROSTER[category]
                       for category, package in dynamics._QUALIFYING_PACKAGES.items())
        times = [delta for group in groups.values() for delta in group['vehicles'].values()]
        valid = report['status'] == 'modelled' and complete and times and np.isfinite(times).all()
        worst = max(times) if valid else None
        checks.append(dict(report, worst_delta_s=worst))
        if worst is None or worst > 0.:
            break
    valid = all(row['worst_delta_s'] is not None for row in checks)
    worst = max(checks, key=lambda row: row['worst_delta_s']) if valid else checks[-1]
    return dict(checks[0], fuel_checks=checks[1:], worst_fuel_kg=worst.get('fuel_kg'),
                worst_checked_delta_s=worst['worst_delta_s'],
                passed=bool(valid and len(checks) == len(loads) and worst['worst_delta_s'] <= 0.))


def phase_check(before_points, after_points, model):
    """Check a delivered line at the original native phases in all classes.

    Use driving waypoints, not gate origins. The caller must independently
    evaluate the newly sampled surface and reject any actual class regression.
    """
    before = np.asarray(before_points, float)
    after = np.asarray(after_points, float)
    failed = dict(passed=False, reason='geometry', delta_s=None, before_s=None, after_s=None, class_deltas_s={})
    if (before.ndim != 2 or before.shape[1] != 3 or len(before) < 4 or after.shape != before.shape
            or any(not np.isfinite(p).all()
                   or np.any(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) < 1.e-4)
                   for p in (before, after))):
        return failed
    terrain = model.get('trn_source')
    if terrain is None:
        return dict(failed, reason='surface')
    grid = metrics.build_qss_grid_with_banking(before, trn_source=terrain)
    if not _confirmed_surface(grid):
        return dict(failed, reason='surface')
    # Even though the paired clock deliberately holds banking fixed, the
    # delivered line must also have a fully measured road of its own.
    if not np.array_equal(before, after):
        moved = metrics.build_qss_grid_with_banking(after, trn_source=terrain)
        if not _confirmed_surface(moved):
            return dict(failed, reason='surface')
    return _Phase(grid, model).check(after)


# Dry proGrip values from the stock wheel-surface table. For this
# sensitivity the entire car gets the outer tyre's lower factor for the
# two adjacent QSS nodes. Actual tyre loads and mixing in F1 25 are unknown.
_APRON_FACTORS = {'DDT+': .90, 'CON+': .99}


def _apron_nodes(stations, phases, materials, gate_count):
    """Bracket measured tyre hits in native phase, wrapping the closing link."""
    stations = np.asarray(stations, float)
    phases = np.asarray(phases, float)
    materials = np.asarray(materials)
    if (stations.ndim != 1 or len(stations) < 2 or np.any(np.diff(stations) <= 0.)
            or not np.isfinite(stations).all() or not np.isfinite(phases).all()
            or phases.ndim != 1 or phases.shape != materials.shape
            or not np.isin(materials, tuple(_APRON_FACTORS)).all()):
        raise ValueError('Invalid native phase or unconfirmed paved surface')
    factors = np.ones(len(stations))
    u = phases % gate_count
    right = np.searchsorted(stations, u)
    left = (right-1) % len(stations)
    right %= len(stations)
    left[stations[right] == u] = right[stations[right] == u]
    for code, scale in _APRON_FACTORS.items():
        active = materials == code
        for indices in (left[active], right[active]):
            np.minimum.at(factors, indices, scale)
    return factors


def _apron_witness(geometry, terrain, width, stations, survey=None):
    from . import pace_guard as guard

    points = geometry['racing_points']
    if isinstance(survey, guard._ApronHits) and survey.matches(geometry, terrain, width):
        phases, codes = survey.phases, survey.codes
    else:
        samples = guard._exact(points, .05, with_phase=True)
        contacts = []
        audit = metrics._audit_corridor_trn(points, geometry['points'], terrain, width, .05,
                                            grid=samples, paved_contacts=contacts)
        if audit['trn_reason'] not in (None, 'missing_samples'):
            return None, {}
        if not contacts:
            return np.ones(len(stations)), {}
        ids, codes = (np.concatenate(values) for values in zip(*contacts))
        phases = samples['native_phase'][ids]
    if not len(codes):
        return np.ones(len(stations)), {}
    factors = _apron_nodes(stations, phases, codes, len(points))
    by_code = {c: int(np.count_nonzero(codes == c)) for c in _APRON_FACTORS}
    return factors, by_code


def apron_sensitivity(original, saved, model, width=1., *, survey=None):
    """Can a nominal winner still improve under adverse local tyre grip?

    Bind the material to native phase using the mandatory 5 cm audit.
    If no exact audit is available repeat the full tyre survey. BXML
    readback uses its own freshly surveyed output. Both paths use the
    same car, aerodynamic deployment and banking grid.
    The stress time is never substituted for the nominal prediction.
    """
    from . import gate_transfer as transfer
    from . import edge_support as edge

    failed = dict(passed=False, reason='surface', delta_s=None)
    terrain = model.get('trn_source')
    if not edge.enabled(terrain) or original['ids'] != saved['ids']:
        return failed
    grid = metrics.build_qss_grid_with_banking(original['racing_points'], trn_source=terrain)
    if not _confirmed_surface(grid):
        return failed
    survey = survey or {}
    before, initial = _apron_witness(original, terrain, width, grid['native_phase'], survey.get('before'))
    after, final = _apron_witness(saved, terrain, width, grid['native_phase'], survey.get('after'))
    if before is None or after is None or not final:
        # A coarser positive hit without a fine material witness is ambiguous.
        return failed
    phase = _Phase(grid, model)
    a = phase.laps(grid, grip=before)
    b = phase.laps(phase.displaced(saved['racing_points']), grip=after)
    reason, delta = transfer._pace(a, b)
    old, new = a['class_lap_times_s'], b['class_lap_times_s']
    return dict(passed=reason == 'accepted', reason=reason, delta_s=delta,
                method='whole_car_outer_tyre_sensitivity', factors=dict(_APRON_FACTORS),
                before_probes=initial, after_probes=final, before_nodes=int(np.sum(before < 1.)),
                after_nodes=int(np.sum(after < 1.)),
                class_deltas_s={k:round(new[k]-old[k], 4) for k in old})


def _sensitivity(p, axis, low, high, phase, reference, report, *, use_dual=False):
    """Approximate lap/exit gradients. Only full re-timing can qualify a line."""
    grid = phase.grid
    n = len(p)
    ds = np.diff(grid['gate_stations_m'])
    step = np.clip(np.minimum(ds, np.roll(ds, 1)) * .001, .002, .025)
    minus, plus = np.maximum(low, -step), np.minimum(high, step)
    free = (plus - minus) >= .001
    groups = _windows(grid, reference, free)
    report['probe_groups'] = len(groups)
    gradient = np.zeros(n)
    downstream = np.zeros(n)
    ctrl_gradient = np.zeros(n) if use_dual else None
    for group in groups:
        idx, before, exit_gate, end = np.asarray(group, dtype=int).T
        clocks = []
        dual_clocks = []
        for shift in (minus, plus):
            q = p.copy()
            q[idx] += shift[idx, None] * axis[idx]
            clocks.append(phase.clock(q))
            if use_dual:
                dual_clocks.append(phase.dual_clock(q))
        delta = clocks[1] - clocks[0]

        def at(arr, index):
            return arr[index % n] + (index // n) * arr[-1]

        distance = plus[idx] - minus[idx]
        gradient[idx] = (at(delta, end) - at(delta, before)) / distance
        downstream[idx] = (at(delta, end) - at(delta, exit_gate)) / distance
        if use_dual:
            dd = dual_clocks[1] - dual_clocks[0]
            ctrl_gradient[idx] = (at(dd, end) - at(dd, before)) / distance
    if use_dual:
        return gradient, downstream, ctrl_gradient
    return gradient, downstream


def _jump_jacobian(points, axis, indices):
    """Derivative of the signed relative knot jump on its five-knot stencil."""
    def jumps(q):
        plus, minus, peak = metrics._buildgraph_knot_curvatures(q)
        return 100. * (abs(plus) - abs(minus)) / np.maximum(peak, 1.e-9)

    n = len(points)
    cols = (indices[:, None] + np.arange(-2, 3)) % n
    # Colour non-overlapping stencils together. The final incomplete group
    # must be treated separately to avoid collisions across the lap seam.
    end = n - n % 5
    groups = [np.arange(k, end, 5) for k in range(5)]
    groups.extend([k] for k in range(end, n))
    values = np.empty(cols.shape)
    h = .0001
    for group in groups:
        included = np.zeros(n, bool)
        included[group] = True
        row, side = np.nonzero(included[cols])
        if not len(row):
            continue
        change = np.zeros_like(points)
        change[group] = h * axis[group]
        derivative = (jumps(points + change) - jumps(points - change)) / (2. * h)
        values[row, side] = derivative[indices[row]]
    jacobian = sparse.csr_matrix((values.ravel(), (np.repeat(np.arange(len(indices)), 5),
                                 cols.ravel())), shape=(len(indices), n))
    return jacobian, jumps(points)[indices]


def _smooth_projection(p, axis, proposal, shape, objective, matrix, rhs, bounds):
    """Repeat the speed LP with constraints on worsening native curvature jumps."""
    from . import gate_transfer as transfer

    mask, baseline, original = shape
    x = proposal.copy()
    x[abs(x) < .001] = 0.
    q = p + x[:, None] * axis
    local = {}
    audit = metrics.evaluate_buildgraph_audit(q, protected_mask=mask, probes=local)
    if transfer._passes_buildgraph(baseline, audit):
        return
    active = original['active']
    if not np.any(active):
        return
    # A knot which enters the R=190 m set may have a large pre-existing
    # discontinuity. Smooth it towards the interior of the original tail.
    # Do not constrain radius or shift a knot out of the audit population.
    median, upper = np.percentile(original['jump'][active], [50., 90.])
    worsening = local['jump'] > original['jump'] + 1.e-6
    entering = ~active & (local['jump'] > upper)
    bad = local['active'] & (entering | (worsening & (local['jump'] >= median)))
    indices = np.flatnonzero(bad)
    if not len(indices):
        return
    jac, value = _jump_jacobian(q, axis, indices)
    target = np.where(active[indices], original['jump'][indices], upper)
    anchor = value - jac @ x
    extra = sparse.hstack((jac, sparse.csr_matrix(jac.shape)), format='csr')
    problem = linprog(objective, A_ub=sparse.vstack((matrix, extra, -extra), format='csr'),
                      b_ub=np.r_[rhs, target - anchor, target + anchor], bounds=bounds, method='highs')
    if problem.success and np.isfinite(problem.x).all():
        return np.clip(problem.x[:len(x)], bounds[:len(x), 0], bounds[:len(x), 1])
    return None


def _pin_ramp(pins, ramp_gates=6):
    """Smooth C^2 cosine ramp from 0 at pinned gates to 1 at >= ramp_gates distance."""
    n = len(pins)
    if not np.any(pins) or ramp_gates <= 0:
        return np.ones(n, dtype=float)
    pin_idx = np.flatnonzero(pins)
    idx = np.arange(n)[:, None]
    d = np.abs(idx - pin_idx[None, :])
    dist = np.minimum(d, n - d).min(axis=1).astype(float)
    u = np.clip(dist / float(ramp_gates), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * u))


def _taper_to_pins(requested, low, high, ds, *, ramp_gates=6, smooth_w=1.0):
    """Smoothly C^2-taper a nonlinear OCP proposal into pinned gates inside [low, high].

    Eliminates 1-gate step cliffs next to frozen baseline pins while preserving
    full-corridor kerb-riding shifts on free corner arcs.
    """
    from scipy.sparse.linalg import spsolve

    n = len(requested)
    pins = (low == 0.) & (high == 0.)
    clipped = np.clip(np.asarray(requested, dtype=float), low, high)
    ramped = clipped * _pin_ramp(pins, ramp_gates=ramp_gates)
    free = ~pins
    if not np.any(free) or smooth_w <= 0.0:
        ramped[pins] = 0.0
        ramped[np.abs(ramped) < 1.e-3] = 0.0
        return ramped
    i = np.arange(n)
    diff = sparse.csr_matrix((np.tile([-1., 1.], n), (np.repeat(i, 2),
                              (i[:, None] + [0, 1]).ravel() % n)), shape=(n, n))
    scale = 2. * ds * np.roll(ds, 1) / (ds + np.roll(ds, 1))
    d2 = sparse.diags(1. / scale) @ diff.T @ sparse.diags(1. / ds) @ diff * (np.median(ds) ** 2)
    # Solve min ||x - ramped||_free^2 + smooth_w * ||D2 x||^2 with x[pins] = 0 exactly
    A = sparse.eye(n, format='csc') + float(smooth_w) * (d2.T @ d2).tocsc()
    free_idx = np.flatnonzero(free)
    A_ff = A[free_idx][:, free_idx]
    x_out = np.zeros(n, dtype=float)
    try:
        sol = spsolve(A_ff, ramped[free_idx])
        if np.all(np.isfinite(sol)):
            x_out[free_idx] = sol
        else:
            x_out = ramped.copy()
    except Exception:
        x_out = ramped.copy()
    # Keep smooth envelope strictly inside [low, high] and cleanly ramped to 0 at pins
    x_out = np.clip(x_out, low, high) * _pin_ramp(pins, ramp_gates=max(3, ramp_gates - 2))
    x_out = np.clip(x_out, low, high)
    x_out[pins] = 0.0
    x_out[np.abs(x_out) < 1.e-3] = 0.0
    return x_out


def _directions(p, axis, normal, low, high, requested, gradient, downstream, shape, origins, *,
                surface_3d=False, ctrl_gradient=None):
    """Linearised tangent constraints and an L1 penalty on bend of the offset."""
    from . import gate_transfer as transfer

    n = len(p)
    residual, jacobian, ds = transfer._tangent_model(p, axis, normal)
    tol = np.maximum(abs(residual) + 0.35, 0.40) if surface_3d else np.maximum(abs(residual) + 1.e-4, 5.e-4)
    i = np.arange(n)
    diff = sparse.csr_matrix((np.tile([-1., 1.], n), (np.repeat(i, 2),
                              (i[:, None] + [0, 1]).ravel() % n)), shape=(n, n))
    scale = 2. * ds * np.roll(ds, 1) / (ds + np.roll(ds, 1))
    tangent = sparse.diags(scale) @ jacobian
    bend = sparse.diags(1. / scale) @ diff.T @ sparse.diags(1. / ds) @ diff * np.median(ds)**2
    eye = sparse.eye(n)
    matrix = sparse.bmat([[tangent, None], [-tangent, None], [bend, -eye], [-bend, -eye]], format='csr')
    rhs = np.r_[.80 * scale * (tol - residual), .80 * scale * (tol + residual), np.zeros(2 * n)]
    if origins is not None and not surface_3d:
        rows, extra, _ = transfer._gate_constraints(origins, axis, normal, .80)
        matrix = sparse.vstack((matrix, rows), format='csr')
        rhs = np.r_[rhs, extra]

    # When surface_3d unlocks the full +/-4.5 m Gen 2 corridor:
    # 1) Yield the smoothly C^2-tapered nonlinear CasADi OCP line directly across the
    #    full [low, high] corridor (kerb-to-kerb, zero 1-gate cliffs next to pins);
    # 2) Constrain first-order linear-gradient LPs to a pin-ramped trust region (+/-0.85 m)
    #    so linear gradients stay in their valid local regime without bang-bang oscillation.
    if surface_3d and np.any(requested):
        for lbl, rg, sw in (('ocp_direct', 4, 0.45), ('ocp_smooth', 4, 0.90)):
            tapered = _taper_to_pins(requested, low, high, ds, ramp_gates=rg, smooth_w=sw)
            if np.any(tapered):
                yield lbl, tapered, tol

    if surface_3d:
        pins = (low == 0.) & (high == 0.)
        trust = 0.85 * _pin_ramp(pins, ramp_gates=5)
        lp_low = np.maximum(low, -trust)
        lp_high = np.minimum(high, +trust)
        lp_low[pins] = lp_high[pins] = 0.0
    else:
        lp_low, lp_high = low, high
    bounds = np.column_stack((np.r_[lp_low, np.zeros(n)], np.r_[lp_high, np.full(n, np.inf)]))

    def scaled(value):
        active = abs(value[(lp_low < 0.) | (lp_high > 0.)])
        if not len(active):
            return np.zeros_like(value)
        unit = max(float(np.percentile(active, 85.)), 1.e-8)
        return np.clip(value / unit, -4., 4.)

    # Exit sensitivity is an alternative search direction, never a bonus
    # subtracted from the physical lap time. Preserve a role for OCP guidance.
    time_cost = scaled(gradient)
    s_mult = 3.0 if surface_3d else 1.0
    choices = [('time', time_cost, 1. * s_mult),
               ('exit', scaled(gradient + downstream), 1. * s_mult),
               ('smooth', time_cost, 4. * s_mult)]
    if ctrl_gradient is not None and np.any(ctrl_gradient):
        ctrl_cost = scaled(ctrl_gradient)
        choices.insert(0, ('controller', 0.5 * time_cost + 0.5 * ctrl_cost, 1.5 * s_mult))
    if np.any(requested):
        choices.append(('ocp', time_cost - .6 * scaled(requested), 2. * s_mult))
    for label, cost, smooth in choices:
        objective = np.r_[cost, np.full(n, smooth)]
        problem = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=bounds, method='highs')
        if problem.success and np.isfinite(problem.x).all():
            proposal = np.clip(problem.x[:n], lp_low, lp_high)
            yield label, proposal, tol
            if label in ('controller', 'time', 'exit'):
                corrected = _smooth_projection(p, axis, proposal, shape, objective, matrix, rhs, bounds)
                if corrected is not None:
                    yield label + '_fit', corrected, tol


def _combine_runs(p, options, phase, *, use_dual=False):
    """Select a move per disjoint cubic stencil, then re-time the whole lap."""
    if len(options) < 2:
        return None
    n = len(p)
    moved = np.flatnonzero(np.any([x != 0. for x, _ in options], axis=0))
    gaps = np.diff(np.r_[moved, moved[0] + n])
    cuts = gaps >= 5
    if np.count_nonzero(cuts) < 2:
        return None
    # Keep most of each unchanged gap with the preceding exit. This is only
    # a proposal: acceleration and braking can couple even disjoint stretches.
    ends = (moved[cuts] + 2 * gaps[cuts] // 3) % n
    ends.sort()
    clock_fn = phase.dual_clock if (use_dual and hasattr(phase, 'dual_clock')) else phase.clock
    durations = np.array([np.diff(clock_fn(q)) for _, q in options])
    delta = durations - np.diff(clock_fn(p))
    result = np.zeros(n)
    for begin, end in zip(ends, np.r_[ends[1:], ends[0] + n]):
        section = np.arange(begin, end) % n
        changes = np.sum(delta[:, section], axis=1)
        best = int(np.argmin(changes))
        if changes[best] < 0.:
            result[section] = options[best][0][section]
    return result


def _combine_sectors(p, options, phase, low, high, ds, *, grid, use_dual=True):
    """Select the fastest candidate per straight/pin-delimited sector with C^2 blending.

    Handles wide Gen 2 corridors where a frozen baseline pin sits inside one corner
    complex (degrading the OCP line locally) while other corners gain full kerb-riding
    pace. Every sector may choose any evaluated option or baseline (0).
    """
    if not options:
        return None
    n = len(p)
    pins = (low == 0.) & (high == 0.)
    gs = grid['gate_stations_m']
    st = grid['stations_m']
    kh = np.asarray(grid['kappa_h'], dtype=float)
    gate_k = np.zeros(n, dtype=float)
    for gi in range(n):
        m = (st >= gs[gi]) & (st < gs[gi + 1])
        if np.any(m):
            gate_k[gi] = float(np.max(kh[m]))

    # Natural sector cut zones: pinned stretches or genuine straights (R > 260 m)
    cut_zone = pins | (gate_k < 1.0 / 260.0)
    if np.all(cut_zone) or not np.any(cut_zone):
        return None
    # Rotate start to a non-cut gate so wrapped runs are detected intact
    first_non = int(np.flatnonzero(~cut_zone)[0])
    rolled = np.roll(cut_zone, -first_non)
    cuts = []
    in_run = False
    start = 0
    for i in range(n):
        if rolled[i] and not in_run:
            in_run = True
            start = i
        elif not rolled[i] and in_run:
            in_run = False
            if i - start >= 3:
                cuts.append(((start + i) // 2 + first_non) % n)
    if in_run and (n - start >= 3):
        cuts.append(((start + n) // 2 + first_non) % n)
    cuts = sorted(set(cuts))
    if len(cuts) < 2:
        return None

    base_qss = np.diff(phase.clock(p))
    base_dual = np.diff(phase.dual_clock(p)) if (use_dual and hasattr(phase, 'dual_clock')) else base_qss
    pool = [(np.zeros(n, dtype=float), p)] + list(options)
    d_qss = np.zeros((len(pool), n), dtype=float)
    d_dual = np.zeros((len(pool), n), dtype=float)
    for k, (_, q) in enumerate(pool[1:], start=1):
        d_qss[k] = np.diff(phase.clock(q)) - base_qss
        d_dual[k] = (np.diff(phase.dual_clock(q)) - base_dual) if (use_dual and hasattr(phase, 'dual_clock')) else d_qss[k]

    x_blend = np.zeros(n, dtype=float)
    w_sum = np.zeros(n, dtype=float)
    hw = 3
    for si, a in enumerate(cuts):
        b = cuts[(si + 1) % len(cuts)]
        sec = np.arange(a, b if b > a else b + n) % n
        scores = np.maximum(np.sum(d_qss[:, sec], axis=1), np.sum(d_dual[:, sec], axis=1))
        best_k = int(np.argmin(scores))
        chosen = pool[best_k][0]
        length = len(sec)
        w = np.ones(length, dtype=float)
        r = min(hw, length // 2)
        if r > 0:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, r + 1) / float(r + 1)))
            w[:r] = ramp
            w[-r:] = ramp[::-1]
        x_blend[sec] += w * chosen[sec]
        w_sum[sec] += w

    x_sec = np.where(w_sum > 1.e-9, x_blend / np.maximum(w_sum, 1.e-9), 0.0)
    if not np.any(np.abs(x_sec) >= 1.e-3):
        return None
    return _taper_to_pins(x_sec, low, high, ds, ramp_gates=4, smooth_w=0.20)


def measure_section(p, axis, x, sampler, floor, valid, *, surface_3d):
    """Re-query the same deck after a horizontal shift, preserving the original clearance."""
    q = p + x[:, None] * axis
    expected = floor + q[:, 1] - p[:, 1]
    y, u, found = sampler.query(q[:, [0, 2]], ref_y=np.where(valid, expected, p[:, 1]))
    good = (valid & np.asarray(found, bool) & np.isfinite(y) & np.isfinite(u).all(axis=1)
            & (u[:, 1] > (0.7 if surface_3d else 1.e-6)) & (abs(y - expected) <= .5))
    dy = np.where(good, y - expected, 0.)
    q[:, 1] += np.where(x != 0., dy, 0.)
    # TRN-tilted normals absorb the change of banking in surface mode.
    return q, good, np.zeros_like(dy) if surface_3d else abs(dy)


class EdgeRelief:
    """Move a line away from the edge only where one of its tyres failed.

    Damping towards the input over a few gates puts a kink into a fast bend and
    loses more time than the move gains. It also leads nowhere if the input
    itself clips that edge. Limit the failed gates on the side of the failed
    tyre, in growing steps, and refit the line with the least change of curvature.
    """

    STEPS = (.05, .1, .2, .4)

    def __init__(self, geometry, x, fixed, low, high):
        p, normal = geometry['racing_points'], geometry['normals']
        self.x = np.where(fixed, 0., x)
        self.fixed = np.array(fixed, bool)
        self.low, self.high = np.minimum(low, self.x), np.maximum(high, self.x)
        self.count = np.zeros(len(p), int)
        self.current = self.x
        self.spacing = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        ahead = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
        # Positive if a positive shift goes to the right of travel.
        self.right = np.sign(ahead[:, 0]*normal[:, 2] - ahead[:, 2]*normal[:, 0])

    def tighten(self, segments, contacts):
        """Return the refitted shift after failures on these segments."""
        from .pace_guard import supporting_gates
        failed = np.zeros(len(self.x), bool)
        failed[list(segments)] = True
        ends = (failed | np.roll(failed, 1)) & ~self.fixed

        def touched(key):
            mask = contacts.get(key, np.zeros(len(failed), bool)) & failed
            return mask | np.roll(mask, 1)

        side = self.right * (touched('right').astype(float) - touched('left'))
        side = np.where(side == 0., np.sign(self.current), side)
        soft = ends & (side != 0.) & (self.count < len(self.STEPS))
        step = np.asarray(self.STEPS)[np.minimum(self.count, len(self.STEPS)-1)]
        above, below = soft & (side > 0.), soft & (side < 0.)
        self.high[above] = np.minimum(self.high, self.current-step)[above]
        self.low[below] = np.maximum(self.low, self.current+step)[below]
        self.count[ends] += 1
        # No room on either side. Only the exact input stencil is acceptable.
        crossed = self.low > self.high
        spent = failed & ~(soft | np.roll(soft, -1)) | crossed | np.roll(crossed, -1)
        self.fixed |= supporting_gates(spent)
        return self._refit()

    def release(self, segment):
        """Return one segment that failed the smoothness guard to the exact input."""
        from .pace_guard import supporting_gates
        self.fixed |= supporting_gates(np.arange(len(self.x)) == segment)
        return self._refit()

    def _refit(self):
        from .ocp import _smooth_corridor_project_gates
        x = _smooth_corridor_project_gates(self.x, np.minimum(self.low, self.high), self.high,
                                           self.fixed, self.spacing, min_exceed_m=0.,
                                           w_d1=0., w_d2=600., maxiter=4000)
        x[abs(x) < .001] = 0.
        self.current = x
        return x


def ranked_sections(geometry, requested, protected, sampler, need, model, *,
                    lo_bounds=None, hi_bounds=None, max_kerb_encroach_m=.40,
                    max_candidates=4, report=None, verify_corridor=None, shape_protected=None,
                    surface_3d=False, corridor_failures=None):
    """Return (name, horizontal shift, measured driving points) in increasing lap time.

    Optional OCP bounds use the original racing waypoint as origin, in XZ
    metres. Never move a protected gate or snap an unknown surface to zero.
    A supplied verify_corridor(shift, points) must return 'accepted', 'surface'
    or 'corridor'. Without one, require the standard full coarse TRN audit.
    corridor_failures(shift, points) returns the failed segments and the tyres
    that failed there, so that a fast line can be moved off that edge. The
    segments are None if the line was accepted.
    """
    from . import gate_transfer as transfer

    meta = {} if report is None else report
    meta.clear()
    meta.update(method='native_sections', probe_groups=0, trials=[], returned=0)
    if sampler is None or model.get('trn_source') is None or max_candidates <= 0:
        meta['reason'] = 'surface' if max_candidates > 0 else 'disabled'
        return []
    p = np.asarray(geometry['racing_points'], float)
    n = len(p)
    normal = np.asarray(geometry['normals'], float)
    requested = np.asarray(requested, float)
    protected = np.asarray(protected, bool)
    if (p.shape != (n, 3) or normal.shape != p.shape or requested.shape != (n,)
            or protected.shape != (n,) or not np.isfinite(requested).all()):
        raise ValueError('Invalid native pace proposal or gate dimensions')
    if not (np.isfinite(need) and need > 0. and np.isfinite(max_kerb_encroach_m) and max_kerb_encroach_m >= 0.):
        raise ValueError('Invalid native pace clearances')
    if (n < 6 or not np.isfinite(p).all() or not np.isfinite(normal).all()
            or np.any(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) < 1.e-4)):
        meta['reason'] = 'geometry'
        return []
    ref = geometry.get('racing_line')
    lanes = [geometry.get(k) for k in ('white_line', 'racing_limit', 'track_limit')]
    span = np.hypot(normal[:, 0], normal[:, 2])
    if (ref is None or np.shape(ref) != (n,) or not np.isfinite(ref).all()
            or any(a is None or np.shape(a) != (n, 2) or not np.isfinite(a).all()
                   or (a[:, 0] >= a[:, 1]).any() for a in lanes)
            or np.any(span < .5) or np.any(abs(np.linalg.norm(normal, axis=1) - 1.) > 2.e-5)):
        meta['reason'] = 'geometry'
        return []
    axis = normal / span[:, None]
    white, racing, track = lanes
    low = np.maximum(np.maximum(racing[:, 0], track[:, 0]) + need,
                     white[:, 0] - max_kerb_encroach_m)
    high = np.minimum(np.minimum(racing[:, 1], track[:, 1]) - need,
                      white[:, 1] + max_kerb_encroach_m)
    low, high = (low - ref) * span, (high - ref) * span
    for extra in (lo_bounds, hi_bounds):
        if extra is not None and (np.shape(extra) != (n,) or not np.isfinite(extra).all()):
            raise ValueError('Expected finite OCP bounds in XZ metres for every main gate')
    if lo_bounds is not None:
        low = np.maximum(low, lo_bounds)
    if hi_bounds is not None:
        high = np.minimum(high, hi_bounds)
    # Safety repairs are deliberately separate. Never relax a bound just
    # because the authored line already lies outside it.
    floor, up, hit = sampler.query(p[:, [0, 2]], ref_y=p[:, 1])
    valid = (np.asarray(hit, bool) & np.isfinite(floor) & (abs(floor - p[:, 1]) <= .5)
             & np.isfinite(up).all(axis=1) & (np.linalg.norm(up, axis=1) > 1.e-6)
             & ~protected & (low <= 0.) & (high >= 0.))
    low[~valid] = high[~valid] = 0.

    def measure(x):
        return measure_section(p, axis, x, sampler, floor, valid, surface_3d=surface_3d)

    # Trust only the part of each original section supported by the same
    # measured deck while retaining sub-millimetre world-boundary drift.
    for side in (low, high):
        if surface_3d:
            # Shrink only gates that leave TRN coverage (never clamp banking dy to 0.9 mm)
            for _ in range(5):
                _, good, _ = measure(side)
                bad_side = (~good) & (side != 0.)
                if not bad_side.any():
                    break
                side[bad_side] *= 0.5
        else:
            for _ in range(5):
                _, good, drift = measure(side)
                side[~good] = 0.
                over = drift > .00090
                if not over.any():
                    break
                side[over] *= .00085 / drift[over]
        side[abs(side) < .001] = 0.
    meta['free_gates'] = int(np.count_nonzero((low < 0.) | (high > 0.)))
    if not meta['free_gates']:
        meta['reason'] = 'fixed'
        return []

    grid = {}
    baseline = metrics.evaluate_3d_physics_qss(p, _grid_out=grid, **model)
    if len(grid['gate_stations_m']) != n + 1:
        meta['reason'] = 'geometry'
        return []
    if not _confirmed_surface(grid) or not transfer._complete_banking(baseline):
        meta['reason'] = 'surface'
        return []
    phase = _Phase(grid, model)
    primary = baseline['_primary_solution']
    exit_mask, meta['primary_exit_count'] = _acceleration_sections(grid, primary)
    base_intervals = _gate_intervals(grid, primary)
    if surface_3d:
        gradient, downstream, ctrl_gradient = _sensitivity(
            p, axis, low, high, phase, primary, meta, use_dual=True)
    else:
        gradient, downstream = _sensitivity(
            p, axis, low, high, phase, primary, meta)
        ctrl_gradient = None
    # The geometry audit excludes only fork/join stencils. Extra pins imposed
    # by surface evidence constrain moves without removing any audit samples.
    mask = protected if shape_protected is None else np.asarray(shape_protected, bool)
    if mask.shape != (n,):
        raise ValueError('Invalid native pace shape protection mask')
    original = {}
    base_shape = metrics.evaluate_buildgraph_audit(p, protected_mask=mask, probes=original)
    shape = mask, base_shape, original
    straight_ref = geometry['points'] + (0.5 * (white[:, 0] + white[:, 1]))[:, None] * normal
    lap_len = float(grid['length_m'])
    gate_s = np.asarray(grid['gate_stations_m'], dtype=float)[:n]
    base_straights = metrics.evaluate_straight_discipline(p, ref_points_3d=straight_ref)
    trials = []
    seen = set()
    options = []

    origins = geometry['points'] if np.any(ref) else None
    if origins is not None and not surface_3d:
        gate_tol = np.maximum(transfer._tangent_error(origins, normal) + 1.e-4, 5.e-4)
    else:
        gate_tol = None

    def _damp_around(x_in, center_idx, *, radius=5, strength=0.60):
        idx_arr = np.arange(n)
        d = np.abs(idx_arr - int(center_idx))
        dist = np.minimum(d, n - d).astype(float)
        w = np.where(dist < radius, 1.0 - strength * 0.5 * (1.0 + np.cos(np.pi * dist / float(radius))), 1.0)
        out = np.clip(x_in * w, low, high)
        out[np.abs(out) < 1.e-3] = 0.0
        return out

    def _heal_nyquist(x_in, nyq_in, *, max_iters=16):
        """Iteratively damp only local Nyquist hotspot segments until nyquist_cubic_guard passes."""
        healed = x_in.copy()
        cur = nyq_in
        for _ in range(max_iters):
            if cur['passed'] or cur.get('worst_segment') is None:
                break
            healed = _damp_around(healed, cur['worst_segment'], radius=6, strength=0.65)
            if not np.any(healed):
                return None
            q_h, good_h, drift_h = measure(healed)
            if np.any((~good_h | (drift_h > .00095)) & (healed != 0.)):
                return None
            cur = transfer.nyquist_cubic_guard(p, q_h, protected_mask=mask)
        return healed if (cur['passed'] and np.any(healed)) else None

    def _straight_gate_seq(seg):
        """Return travel-ordered gate indices spanning an offending straight (wrap-safe)."""
        s0 = float(seg.get('s_start_m', 0.0))
        tlen = max(float(seg.get('trimmed_length_m', 0.0)), 10.0)
        s_a = (s0 - 15.0) % lap_len
        s_b = (s0 + tlen + 15.0) % lap_len
        g_start = int(np.argmin(np.abs(((gate_s - s_a + 0.5 * lap_len) % lap_len) - 0.5 * lap_len)))
        g_end = int(np.argmin(np.abs(((gate_s - s_b + 0.5 * lap_len) % lap_len) - 0.5 * lap_len)))
        span_len = (g_end - g_start) % n
        if span_len < 2 or span_len >= n - 2:
            return []
        return [(g_start + k) % n for k in range(span_len + 1)]

    def _heal_straights(x_in, bad_segments):
        """Geodesically straighten offending straight segments without hurting corner apexes."""
        if not bad_segments or not base_straights.get('straight_count'):
            return None
        pins = (low == 0.) & (high == 0.)

        def _verify_candidate(cand):
            cand = np.clip(cand, low, high)
            cand[pins] = 0.0
            cand[np.abs(cand) < 1.e-3] = 0.0
            if not np.any(cand):
                return None
            q_c, good_c, drift_c = measure(cand)
            if np.any((~good_c | (drift_c > .00095)) & (cand != 0.)):
                return None
            nyq_c = transfer.nyquist_cubic_guard(p, q_c, protected_mask=mask)
            if not nyq_c['passed']:
                cand = _heal_nyquist(cand, nyq_c, max_iters=12)
                if cand is None:
                    return None
                q_c, good_c, drift_c = measure(cand)
                if np.any((~good_c | (drift_c > .00095)) & (cand != 0.)):
                    return None
            sd_c = transfer.straight_discipline_guard(
                base_straights,
                metrics.evaluate_straight_discipline(q_c, ref_points_3d=straight_ref),
                lap_length_m=lap_len,
            )
            return cand if sd_c['passed'] else None

        # Strategy 1: Project interior straight gates onto exact XZ geodesic chord(s)
        geo = x_in.copy()
        for seg in bad_segments:
            seq = _straight_gate_seq(seg)
            if len(seq) < 3:
                continue
            # Split at any internal pinned gates so each sub-run connects valid anchors
            split_pos = [0] + [i for i in range(1, len(seq) - 1) if pins[seq[i]]] + [len(seq) - 1]
            for a_pos, b_pos in zip(split_pos[:-1], split_pos[1:]):
                sub = seq[a_pos:b_pos + 1]
                if len(sub) < 3:
                    continue
                ga, gb = sub[0], sub[-1]
                qa = p[ga] + geo[ga] * axis[ga]
                qb = p[gb] + geo[gb] * axis[gb]
                u = qb[[0, 2]] - qa[[0, 2]]
                u_norm = float(np.hypot(u[0], u[1]))
                if u_norm < 10.0:
                    continue
                nc0, nc1 = -u[1] / u_norm, u[0] / u_norm
                for g in sub[1:-1]:
                    if pins[g]:
                        continue
                    denom = float(axis[g, 0] * nc0 + axis[g, 2] * nc1)
                    if abs(denom) > 0.25:
                        x_geo = -((p[g, 0] - qa[0]) * nc0 + (p[g, 2] - qa[2]) * nc1) / denom
                        geo[g] = float(np.clip(x_geo, low[g], high[g]))
                # Smooth corner-to-straight shoulder transitions (1-pass 0.25/0.5/0.25 on anchor)
                for anchor in (ga, gb):
                    if not pins[anchor]:
                        prev_g = (anchor - 1) % n
                        next_g = (anchor + 1) % n
                        geo[anchor] = float(np.clip(
                            0.25 * geo[prev_g] + 0.50 * geo[anchor] + 0.25 * geo[next_g],
                            low[anchor], high[anchor],
                        ))
        ok_geo = _verify_candidate(geo)
        if ok_geo is not None:
            return ok_geo

        # Strategy 2 fallback: smoothly damp offending straight span back to baseline straight
        damped = x_in.copy()
        w_all = np.ones(n, dtype=float)
        ramp_g = 4
        idx_arr = np.arange(n)
        for seg in bad_segments:
            seq = _straight_gate_seq(seg)
            if not seq:
                continue
            in_seq = np.zeros(n, dtype=bool)
            in_seq[seq] = True
            seq_idx = np.flatnonzero(in_seq)
            d = np.abs(idx_arr[:, None] - seq_idx[None, :])
            dist = np.minimum(d, n - d).min(axis=1).astype(float)
            u_r = np.clip(dist / float(ramp_g), 0.0, 1.0)
            w_seg = 0.5 * (1.0 - np.cos(np.pi * u_r))
            w_all = np.minimum(w_all, w_seg)
        damped *= w_all
        return _verify_candidate(damped)

    def _relieve_edges(x_in, q_in, *, max_iters=10):
        """Repair a fast line at its failed segments. None if nothing had to or could be done."""
        failed, contacts = corridor_failures(x_in, q_in)
        if not failed:
            return None
        relief = EdgeRelief(geometry, x_in, ~valid | ((low == 0.) & (high == 0.)), low, high)
        rough = None
        for _ in range(max_iters):
            if failed:
                x_r = relief.tighten(failed, contacts)
            elif rough is not None:
                x_r = relief.release(rough)
            else:
                return None
            if not np.any(x_r):
                return None
            q_r, good_r, drift_r = measure(x_r)
            if np.any((~good_r | (drift_r > .00095)) & (x_r != 0.)):
                return None
            failed, contacts = corridor_failures(x_r, q_r)
            if failed is None:
                rough = transfer.nyquist_cubic_guard(p, q_r, protected_mask=mask).get('worst_segment')
                if rough is None:
                    return x_r
            elif not failed:
                return None
        return None

    extra_repairs = []
    post_repairs = []

    def variants():
        _, _, ds = transfer._tangent_model(p, axis, normal)
        for mode, proposal, tol in _directions(p, axis, normal, low, high, requested, gradient, downstream,
                                               shape, origins, surface_3d=surface_3d, ctrl_gradient=ctrl_gradient):
            count = len(trials)
            factors = (1., .75, .5, .25) if mode in ('ocp_direct', 'ocp_smooth') else (1., .5, .25, .125, .0625, .03125)
            for factor in factors:
                if factor < .25 and (len(trials) > count or mode in ('smooth', 'ocp')):
                    break
                x = proposal * factor
                x[abs(x) < .001] = 0.
                if not x.any():
                    break
                yield mode, x, factor, tol
        for mode, x, tol in extra_repairs:
            yield mode, x, 1., tol
        blk_tol = (np.maximum(transfer._tangent_error(p, normal) + 0.35, 0.40) if surface_3d
                   else np.maximum(transfer._tangent_error(p, normal) + 1.e-4, 5.e-4))
        if surface_3d:
            sectoral = _combine_sectors(p, options, phase, low, high, ds, grid=grid, use_dual=True)
            if sectoral is not None and np.any(sectoral):
                yield 'sectors', sectoral, 1., blk_tol
        combined = _combine_runs(p, options, phase, use_dual=surface_3d)
        if combined is not None:
            yield 'blocks', combined, 1., blk_tol
        for mode, x, tol in post_repairs:
            yield mode, x, 1., tol

    for mode, x, multiplier, tolerance in variants():
        key = np.rint(x * 1.e5).astype(np.int64).tobytes()
        if not np.any(x) or key in seen:
            continue
        q, good, drift = measure(x)
        if multiplier == 1.:
            suffix = ''
        elif abs(1. / multiplier - round(1. / multiplier)) < 1.e-6:
            suffix = f'_div{int(round(1. / multiplier))}'
        else:
            suffix = f'_s{int(round(multiplier * 100.))}'
        label = 'native_' + mode + suffix
        row = dict(method=label, scale=multiplier, gates=int(np.count_nonzero(x)))
        meta['trials'].append(row)
        over = np.any((~good | (drift > .00095)) & (x != 0.))
        skew = gate_tol is not None and np.any(transfer._tangent_error(origins+(q-p), normal) > gate_tol)
        if over or skew or np.any(transfer._tangent_error(q, normal) > tolerance):
            fixed = (transfer._project(p, normal, axis, x, sampler, ~valid, smooth=1.,
                                       origins=origins, surface_3d=surface_3d)
                     if multiplier == 1. else None)
            if fixed is None or not fixed[0].any():
                row['reason'] = 'surface' if over else 'tangent'
                continue
            x, q = fixed
            key = np.rint(x * 1.e5).astype(np.int64).tobytes()
            row.update(refit=True, gates=int(np.count_nonzero(x)))
            if key in seen:
                row['reason'] = 'duplicate'
                continue
        seen.add(key)
        nyq = transfer.nyquist_cubic_guard(p, q, protected_mask=mask)
        row['nyquist_cubic'] = nyq
        candidate_shape = metrics.evaluate_buildgraph_audit(q, protected_mask=mask)
        row['buildgraph'] = {k: candidate_shape[k] for k in
                             ('bgj190_p50_pct', 'bgj190_p95_pct', 'straight_alt_rate')}
        if not nyq['passed'] or not transfer._passes_buildgraph(base_shape, candidate_shape, nyquist_ok=surface_3d):
            row['reason'] = 'smoothness'
            # Local multi-hotspot healing for nonlinear OCP proposals: iteratively damp
            # only offending segments (inner loop, strict nyquist_cubic_guard unchanged)
            # instead of discarding kerb-riding gains across all other corners.
            if (surface_3d and not nyq['passed'] and nyq.get('worst_segment') is not None
                    and ((mode in ('ocp_direct', 'ocp_smooth') and multiplier in (1., .75) and len(extra_repairs) < 12)
                         or (mode in ('sectors', 'blocks') and multiplier == 1. and len(post_repairs) < 4))):
                healed = _heal_nyquist(x, nyq, max_iters=16)
                if healed is not None:
                    dest = post_repairs if mode in ('sectors', 'blocks') else extra_repairs
                    dest.append((mode + suffix + '_heal', healed, tolerance))
            continue
        if base_straights.get('straight_count'):
            cand_straights = metrics.evaluate_straight_discipline(q, ref_points_3d=straight_ref)
            sd = transfer.straight_discipline_guard(base_straights, cand_straights, lap_length_m=lap_len)
            row['straight_discipline'] = sd
            if not sd['passed']:
                row['reason'] = 'straight_discipline'
                is_post = mode in ('sectors', 'blocks')
                can_heal = (len(post_repairs) < 6) if is_post else (
                    (mode in ('ocp_direct', 'ocp_smooth') or mode.endswith('_heal') or multiplier == 1.)
                    and len(extra_repairs) < 16
                )
                if not mode.endswith('_straight') and can_heal:
                    healed_s = _heal_straights(x, sd.get('worst_segments'))
                    if healed_s is not None:
                        dest = post_repairs if is_post else extra_repairs
                        dest.append((mode + suffix + '_straight', healed_s, tolerance))
                continue
        candidate_grid = {}
        score = metrics.evaluate_3d_physics_qss(q, _grid_out=candidate_grid, **model)
        if not transfer._complete_banking(score):
            row['reason'] = 'surface'
            continue
        options.append((x, q))
        verdict, delta = transfer._pace(baseline, score)
        row.update(reason=verdict, delta_s=delta)
        if verdict == 'accepted':
            # Report only the measured time change over the same baseline
            # exit intervals. This car-specific diagnostic is not added to
            # the ensemble lap time and need not have the same sign.
            durations = _gate_intervals(candidate_grid, score['_primary_solution'])
            if len(durations) != n:
                row['reason'] = 'geometry'
                continue
            row['primary_exit_delta_s'] = round(float(np.sum((durations - base_intervals)[exit_mask])), 6)
            check = phase.check(q)
            row['phase'] = check
            if not check['passed']:
                row['reason'] = 'phase'
                continue
            rank_score = max(delta, check['delta_s'])
            if surface_3d:
                ctrl = transfer.native_controller_score(p, q, model, base_qss=baseline, cand_qss=score)
                row['native_controller'] = ctrl
                if not ctrl['passed']:
                    row['reason'] = ctrl['reason']
                    if (mode.startswith('ocp_') and mode.count('_rbc') < 3
                            and ctrl['reason'] == 'corner_rbc_regression'
                            and ctrl.get('worst_corner_gate') is not None
                            and len(extra_repairs) < 12):
                        healed = _damp_around(x, ctrl['worst_corner_gate'], radius=6, strength=0.65)
                        if np.any(healed):
                            q_h, good_h, drift_h = measure(healed)
                            if not np.any((~good_h | (drift_h > .00095)) & (healed != 0.)):
                                nyq_h = transfer.nyquist_cubic_guard(p, q_h, protected_mask=mask)
                                if not nyq_h['passed']:
                                    healed = _heal_nyquist(healed, nyq_h, max_iters=12)
                                if healed is not None and np.any(healed):
                                    extra_repairs.append((mode + suffix + '_rbc', healed, tolerance))
                    continue
                if ctrl.get('ctrl_delta_s') is not None:
                    rank_score = max(rank_score, ctrl['ctrl_delta_s'])
            row['reason'] = 'model_only'
            row['robust_delta_s'] = max(delta, check['delta_s'])
            trials.append((rank_score, label, x, q, row))
            if corridor_failures is not None and not mode.endswith('_edge'):
                is_post = mode.startswith(('sectors', 'blocks'))
                dest = post_repairs if is_post else extra_repairs
                if sum(m.endswith('_edge') for m, _, _ in dest) < (4 if is_post else 6):
                    relieved = _relieve_edges(x, q)
                    if relieved is not None:
                        dest.append((mode + suffix + '_edge', relieved, tolerance))

    results = []
    for _, label, x, q, row in sorted(trials, key=lambda a: a[0]):
        if verify_corridor is None:
            shifted = x[:, None] / span[:, None]
            corridor = metrics.evaluate_corridor_safety(
                q, q - normal * ref[:, None], normal,
                white_lim_lr=white - shifted, racing_lim_lr=racing - shifted, track_lim_lr=track - shifted,
                trn_source=model['trn_source'], car_half_width_m=need,
                max_kerb_encroach_m=max_kerb_encroach_m, native_signed=True)
            verdict = 'accepted' if corridor['passed'] else 'corridor'
            if not corridor['trn_complete']:
                verdict = 'surface'
        else:
            verdict = verify_corridor(x, q)
            if verdict not in ('accepted', 'surface', 'corridor'):
                raise ValueError('Unexpected native pace corridor verdict')
        if verdict != 'accepted':
            row.update(reason=verdict)
            continue
        row.update(reason='shortlisted')
        results.append((label, x, q))
        if len(results) >= max_candidates:
            break
    meta.update(returned=len(results), reason='shortlisted' if results else 'no_verified_gain')
    return results
