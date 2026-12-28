"""Controller limits for fast, load-enhanced bends.

The native signed radius and AICO curves are decoded game inputs. Selection,
bank projection and pressure response approximate the offline VP producer.
Nothing here reads track speeds, existing BLS modifiers or track identities.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import dynamics as VD
from .native_endpoint_radius import TURN_RADIUS_CLAMP


# Same physical window as VP's fast-bend blend. A single compression sample
# or an unmeasured gap between two turns must not enable an entire sector.
SUPPORT_M = 35.
# Upper radius modifier already used for a flat-out pass in brake settings.
FLAT_GUARD_LIMIT = 1.43


@dataclass(frozen=True)
class _Onset:
    """Continuous edges of one supported interval, in local station coordinates."""
    speed_mps: float
    left: int
    right: int
    before: float
    after: float

    def hold(self, speed):
        """Continue the boundary floor into the shoulders without inventing a second dip."""
        lo, hi = self.left, self.right
        if not np.all(np.isfinite(speed[lo-1:hi+2])):
            return np.full_like(speed, np.inf)
        out = speed.copy()
        for i, j, weight, section in ((lo, lo-1, self.before, slice(None, lo)),
                                      (hi, hi+1, self.after, slice(hi+1, None))):
            v = np.sqrt((1.-weight)*speed[i]**2 + weight*speed[j]**2)
            out[section] = np.maximum(speed[section], v)
        return out


def _onset_window(load, speed):
    """Interpolate the 1g crossings between adjacent moving-window centres."""
    hot = np.flatnonzero(load >= 1.)
    if not len(hot) or hot[-1]-hot[0]+1 != len(hot):
        return None

    def fraction(i, j):
        if j < 0 or j >= len(load):
            return 0.
        return float((load[i]-1.)/(load[i]-load[j]))

    off = int(round(SUPPORT_M / VD.STEP_M))//2
    first, last = int(hot[0]), int(hot[-1])
    return _Onset(float(speed), first+off, last+off, fraction(first, first-1), fraction(last, last+1))


@dataclass(frozen=True)
class Turn:
    indices: np.ndarray
    entry_mps: float
    target_mps: float
    ceiling_mps: float
    controller_loaded: bool
    approach_indices: np.ndarray
    onset: _Onset | None = None

    @property
    def high_entry(self):
        return self.entry_mps > self.ceiling_mps

    def summary(self, grid):
        s = grid['stations_m']
        info = dict(entry_m=float(s[self.indices[0]]), last_m=float(s[self.indices[-1]]),
                    stations=len(self.indices), entry_mps=self.entry_mps, target_mps=self.target_mps,
                    ceiling_mps=self.ceiling_mps, controller_loaded=self.controller_loaded,
                    approach_stations=len(self.approach_indices))
        if self.onset is not None:
            length = grid['length_m']
            onset = self.onset
            local = s[self.indices]

            def crossing(i, j, fraction):
                return float((local[i] + fraction*((local[j]-local[i]) % length)) % length)

            info.update(onset_mps=onset.speed_mps,
                        onset_start_m=crossing(onset.left-1, onset.left, 1.-onset.before),
                        onset_end_m=crossing(onset.right, onset.right+1, onset.after))
        return info


def _at_pressure(speed, mass, pressure, lift, exponent):
    # First-order change at the table speed. Re-solving aero equilibrium here
    # would reintroduce the very positive feedback this controller bounds.
    weight = mass * VD.GRAVITY
    load = lift * speed**2
    return speed * ((weight + pressure*load)/(weight + load))**(.5*(1.-exponent))


def projected_speed(radius, bank, grade, pair, mass, pressure, lift, exponent):
    """Table speed at the radius giving the same lateral acceleration in the road plane."""
    x, y = pair
    flat = np.interp(radius, x, y)
    # v²/Re = v²/R cos(beta) - g cos(theta) sin(beta), evaluated once at
    # the flat-ground speed. Compression enters the QSS and the trigger below.
    ratio = np.cos(bank) - VD.GRAVITY*radius*np.cos(grade)*np.sin(bank)/flat**2
    effective = np.divide(radius, ratio, out=np.full_like(flat, np.inf), where=ratio > 0.)
    speed = np.interp(effective, x, y)
    valid = (radius >= x[0]) & (radius <= x[-1]) & (effective >= x[0]) & (effective <= x[-1])
    return np.where(valid, _at_pressure(speed, mass, pressure, lift, exponent), np.inf)


def _signed_runs(labels):
    """Ordered runs on a closed lap. A constant label has no distinct entry."""
    changes = np.flatnonzero(labels != np.roll(labels, 1))
    if not len(changes):
        return
    n = len(labels)
    for start, end in zip(changes, np.r_[changes[1:], changes[0]+n]):
        if labels[start]:
            yield np.arange(start, end) % n


def _approach_run(speeds, stop):
    """Edges leading from the previous minimum, including a possible lap seam."""
    start = int(stop)
    while start > stop-len(speeds)+1 and speeds[start] > speeds[start-1]:
        start -= 1
    return np.arange(start, stop, dtype=np.intp) % len(speeds)


def _plateau_centres(mask):
    """Midpoints of connected equal extrema. Never average disjoint bends."""
    edges = np.diff(np.r_[0, mask, 0])
    return .5*(np.flatnonzero(edges == 1) + np.flatnonzero(edges == -1) - 1)


def _uphill_arc(grid, ix, radius, pair):
    """Require one continuous measured climb with no controller extrapolation."""
    if 'points_xyz' not in grid or 'bank_valid' not in grid or not grid['bank_valid'][ix].all():
        return None
    y = grid['points_xyz'][ix, 1]
    q = radius * FLAT_GUARD_LIMIT
    x = pair[0]
    if (not np.isfinite(y).all() or not np.all(np.diff(y) > 0.) or
            not np.all((q >= x[0]) & (q <= x[-1]))):
        return None
    return q, y


def measured_directions(grid, *, link_only=False):
    """Signed turns on native and cubic geometry with measured banking.

    Only for ordering consecutive limits, allow shallower curvature with
    matching signs. Never add those connecting stations to a speed cap.
    """
    rr = grid['native_turn_radius_m']
    r, sign = np.abs(rr), np.sign(rr)
    signed = grid['kappa_h_signed']*sign
    valid = grid['bank_valid'] & (r < TURN_RADIUS_CLAMP) & (signed > 0.)
    if not link_only:
        # QSS smooths short straight gaps. Test the actual signed cubic too.
        valid &= (grid['kappa_h'] >= 1./TURN_RADIUS_CLAMP) & (signed >= 1./TURN_RADIUS_CLAMP)
    return np.where(valid, sign, 0.)


def find_turns(grid, car, wing, pressure, *, pilot, approach):
    """Freeze the affected bends before solving any VP row.

    The dry full-grip pilot and its AICO use the same fuel load. This is
    also the pilot already solved in the brake settings pass. Defer that
    solve on ordinary VP grids until geometry warrants a check.
    """
    if 'native_turn_radius_m' not in grid or not np.any(grid.get('bank_valid', False)):
        return ()
    rr = grid['native_turn_radius_m']
    r = np.abs(rr)
    kh = grid['kappa_h']
    directions = measured_directions(grid)
    valid = directions != 0.
    if not np.any(valid):
        return ()
    bank, grade = grid['banking_in_rad'], grid['grade_rad']
    cos_grade = np.cos(grade)
    gravity = VD.GRAVITY*cos_grade*np.cos(bank)
    kn = grid['kappa_v'] + kh*np.sin(bank)
    mass, pair = pilot
    lift = car.q_aero*float(car.aero_coefficients(wing, front_open=0., rear_open=0.)[0])
    ceiling = _at_pressure(np.max(pair[1]), mass, pressure, lift, car.k_load)
    top2 = ceiling**2
    if not np.any(valid & (kn*top2 > gravity)):
        return ()
    ref = projected_speed(r, bank, grade, pair, mass, pressure, lift, car.k_load)
    where = valid & np.isfinite(ref) & (gravity > 0.)
    support = np.divide(kn, gravity, out=np.zeros_like(kn), where=where)
    # Use the same normal force and lateral tyre law as the QSS solver.
    normal_per_v2 = kn + pressure*lift/mass
    bank_help = VD.GRAVITY*cos_grade*np.sin(bank)
    load_floor = VD.MIN_FZ_GRAVITY_FRAC*VD.GRAVITY

    def reserve(ix, speed2, *, flat=False):
        response = pressure*lift/mass if flat else normal_per_v2[ix]
        fz = mass*np.maximum(load_floor, gravity[ix]+response*speed2)
        mu = car.mu_lat0*(fz/VD.FZ_REF_N)**(-car.k_load)/(1.+car.wheelbase_k*kh[ix])
        return mu*fz/mass + bank_help[ix] - speed2*kh[ix]

    window = int(round(SUPPORT_M / VD.STEP_M))
    weights = np.full(window, 1./window)
    solution = None
    turns = []
    for ix in _signed_runs(directions):
        if len(ix) < window or not np.any(support[ix]*top2 > 1.):
            continue
        if np.max(np.convolve(support[ix]*top2, weights, 'valid')) <= 1.:
            continue
        if solution is None:
            solution = approach()
        pilot_v = solution[ix]
        entry = float(pilot_v[0])
        target = float(np.min(ref[ix]))
        if not target < entry:
            continue

        apex = np.argmin(r[ix])
        centres = _plateau_centres(r[ix] == r[ix[apex]])
        # Hold the speed at first contact with the minimum radius over the
        # whole aperture. At fixed geometry the available lateral force is
        # concave in v² for 0 <= k_load <= 1 above the normal-load floor.
        # The two endpoints give a conservative mean over that energy
        # interval, not a claim that the car can reach the last AICO knot.
        lower2 = min(pilot_v[apex]**2, top2)
        bottom, top = reserve(ix, lower2), reserve(ix, top2)
        margin = .5*(bottom+top)
        clipped = gravity[ix]+normal_per_v2[ix]*top2 < load_floor
        margin[clipped] = np.minimum(bottom, top)[clipped]
        # Sample the energy margin one station either side as well.
        # Keep the pilot check centred on the actual throat so wider
        # shoulders cannot make an already infeasible turn look flat.
        avg = np.convolve(margin, weights, 'valid')
        nearby = np.convolve(np.pad(avg, 1, mode='edge'), np.full(3, 1./3.), 'valid')
        current = np.convolve(bottom, weights, 'valid')

        def viable(points):
            starts = np.clip(points-window//2, 0, len(avg)-1)
            left, right = np.floor(starts).astype(int), np.ceil(starts).astype(int)
            return np.all(current[left]+current[right] >= 0.) and np.all(nearby[left]+nearby[right] >= 0.)

        peaks = _plateau_centres(kh[ix] == np.max(kh[ix]))
        # A separate case occurs just below 1g. The driver has not braked
        # through the throat, but the road is carrying a turn that the same
        # car on flat ground cannot sustain. The last table speed need not
        # be attainable. Check the actual speed and the onset of support
        # at every radius/curvature extremum, without extrapolating AICO.
        extra = support[ix]
        if (entry <= ceiling and entry-pilot_v[apex] < 1.5 and
                np.max(np.convolve(extra*pilot_v**2, weights, 'valid')) < 1. and
                np.max(np.convolve(extra*np.where(where[ix], ref[ix], 0.)**2, weights, 'valid')) < 1.):
            offsets = np.clip(np.r_[centres, peaks]-window//2, 0, len(ix)-window)
            starts = np.unique(np.r_[np.floor(offsets), np.ceil(offsets)].astype(int))
            area = starts[:, None] + np.arange(window)
            mean = extra[area].mean(axis=1)
            if (np.all(where[ix[area]]) and np.all(pilot_v[area] > ref[ix[area]]) and
                    np.all(mean*top2 >= 1.)):
                actual = pilot_v[apex]**2
                threshold = 1./mean
                if (np.all(reserve(ix[area], actual, flat=True).mean(axis=1) < 0.) and
                        np.all(reserve(ix[area], actual).mean(axis=1) >= 0.) and
                        np.all(reserve(ix[area], threshold[:, None]).mean(axis=1) >= 0.)):
                    onset = _onset_window(np.convolve(extra, weights, 'valid')*top2, np.sqrt(threshold.min()))
                    if onset is not None:
                        turns.append(Turn(ix, entry, target, float(ceiling), False,
                                          np.empty(0, dtype=np.intp), onset))
            continue
        if not (viable(centres) or viable(peaks)):
            continue

        def loaded(speed):
            extra = support[ix]*np.where(where[ix], speed, 0.)**2
            return np.flatnonzero(np.convolve(extra, weights, 'valid') > 1.) + window//2

        reference_load = loaded(ref[ix])
        # Compression only after the throat must not impose the full
        # projection on turn-in. If the controller never overloads the
        # road, also require a missed braking event in the original QSS.
        if not len(reference_load):
            # A dip already recovered by the apex is not a lasting speed loss.
            if entry-pilot_v[apex] >= 1.5 or not len(loaded(pilot_v)):
                continue
        controller_loaded = bool(len(reference_load) and reference_load[0] <= centres[0])
        if entry > ceiling:
            # Beyond the last AICO speed a clipped pilot can hide braking.
            # Only admit a flat-out climb with a complete loaded window
            # BEFORE the throat, and check both extrema at the true peak.
            if (not controller_loaded or reference_load[0]+window//2 > centres[0] or
                    np.min(pilot_v) < ceiling or np.any(np.maximum.accumulate(pilot_v)-pilot_v >= 1.5) or
                    not where[ix].all() or _uphill_arc(grid, ix, r[ix], pair) is None):
                continue
            offsets = np.clip(np.r_[centres, peaks]-window//2, 0, len(ix)-window)
            starts = np.unique(np.r_[np.floor(offsets), np.ceil(offsets)].astype(int))
            area = starts[:, None] + np.arange(window)
            peak2 = np.max(pilot_v)**2
            normal = gravity[ix] + normal_per_v2[ix]*peak2
            safe = np.minimum(top, reserve(ix, peak2))
            if not (np.all(normal[area] >= load_floor) and np.all(safe[area].mean(axis=1) >= 0.)):
                continue
        turns.append(Turn(ix, entry, target, float(ceiling), controller_loaded,
                          _approach_run(solution, int(ix[0]))))
    return tuple(turns)


def _entry_radius(r, bank, grade, kv, entry, m, pressure, lift, car, grip):
    """One contact-load estimate at entry, then the BLS equivalent flat radius.

    This is used only when the pilot creates the overload. Iterating the speed
    back into the normal force would again allow the corner to become flat.
    The flat inversion is at the reference AICO pressure.
    """
    g = VD.GRAVITY*np.cos(grade)
    kn = kv + np.sin(bank)/r
    normal = np.maximum(VD.MIN_FZ_GRAVITY_FRAC*m*VD.GRAVITY,
                        m*g*np.cos(bank) + (m*kn + pressure*lift)*entry**2)
    mu = car.mu_lat0*grip*(normal/VD.FZ_REF_N)**(-car.k_load)/(1.+car.wheelbase_k/r)
    v2 = r*np.maximum(.20*VD.GRAVITY, mu*normal/m + g*np.sin(bank))
    flat = m*VD.GRAVITY + lift*v2
    flat_force = car.mu_lat0*grip*(flat/VD.FZ_REF_N)**(-car.k_load)*flat
    a = m*v2/np.maximum(flat_force, 1.)
    return .5*(a+np.sqrt(a*(a+4.*car.wheelbase_k)))


def _load_speed(v2, gravity_v2, normal_g, kn, aero, exponent):
    """Re-estimate only the tyre contribution to v² at the new normal force."""
    ratio = (normal_g + (kn+aero)*v2) / (VD.GRAVITY + aero*v2)
    gain = np.maximum(1., ratio)**(1.-exponent) - 1.
    return np.sqrt(v2 + gain*np.maximum(0., v2-gravity_v2))


def row_limit(grid, turns, pair, mass, pressure, lift, car, grip):
    """Constrain each 5 m interval at both ends, strictly within a single bend."""
    limit = np.full(len(grid['stations_m']), np.inf)
    if pair is None:
        return limit
    for turn in turns:
        ix = turn.indices
        radius = np.abs(grid['native_turn_radius_m'][ix])
        bank, grade = grid['banking_in_rad'][ix], grid['grade_rad'][ix]
        speed = projected_speed(radius, bank, grade, pair, mass, pressure, lift, car.k_load)
        if turn.high_entry:
            arc = _uphill_arc(grid, ix, radius, pair)
            if arc is None or not np.isfinite(speed).all():
                continue
            q, y = arc
            # Limit specific energy from the binding station, without
            # applying the climb before that station twice. The solver
            # still integrates traction and road grade in the usual way.
            v = _at_pressure(np.interp(q, *pair), mass, pressure, lift, car.k_load)
            dh = 2.*VD.GRAVITY*(y-y[0])
            remaining = np.minimum.accumulate(v*v+dh)-dh
            if not (np.isfinite(remaining).all() and np.all(remaining > 0.)):
                continue
            speed = np.sqrt(remaining)
        elif turn.onset is not None:
            # One evaluation at the projected speed. Only tyre force scales
            # with normal load. Gravity in the road plane must not scale too.
            v = np.where(np.isfinite(speed), speed, 0.)
            effective = _entry_radius(radius, bank, grade, grid['kappa_v'][ix],
                                      np.minimum(v, turn.entry_mps), mass, pressure, lift, car, grip)
            frozen = np.maximum(speed, np.interp(effective, *pair))
            z = VD.GRAVITY*np.cos(grade)
            gravity = z*np.cos(bank)
            kn = grid['kappa_v'][ix] + grid['kappa_h'][ix]*np.sin(bank)
            helped = _load_speed(v*v, z*np.sin(bank)*radius/np.maximum(np.cos(bank), 1.e-6),
                                 gravity, kn, pressure*lift/mass, car.k_load)
            floor = np.minimum(min(turn.entry_mps, turn.onset.speed_mps), helped)
            speed = turn.onset.hold(np.maximum(frozen, floor))
        elif not turn.controller_loaded:
            effective = _entry_radius(radius, bank, grade, grid['kappa_v'][ix], turn.entry_mps,
                                      mass, pressure, lift, car, grip)
            speed = np.maximum(speed, np.interp(effective, *pair))
        edge = np.minimum(speed[:-1], speed[1:])
        bound = np.minimum(np.r_[speed[0], edge], np.r_[edge, speed[-1]])
        limit[ix] = np.where(np.isfinite(speed), bound, np.inf)
    return limit


def gate_banks(grid, turns, corners):
    """Only MAIN markers in selected turns, using the bank at the actual gate."""
    if not turns or 'gate_stations_m' not in grid:
        return {}
    length = grid['length_m']
    s = grid['stations_m']
    active = np.zeros(len(s), bool)
    for turn in turns:
        # A high-entry climb uses the existing flat-out modifier unchanged.
        if not turn.high_entry and turn.onset is None:
            active[turn.indices] = True
    result = {}
    for bid, corner in corners.items():
        if bid >= 900 or 'gate_index' not in corner:
            continue
        gate = grid['gate_stations_m'][corner['gate_index']]
        distance = np.abs(s-gate)
        if active[np.argmin(np.minimum(distance, length-distance))]:
            result[bid] = float(np.interp(gate, s, grid['banking_in_rad'], period=length))
    return result


def guard_modifier(radius, low, current, pair):
    """Retain the flat-out guard's 1.5 m/s margin on the first rising segment.

    AICO has real local decreases. Interpolating on a reversed speed axis
    can select an unrelated crossing or even increase the controller speed.
    """
    if pair is None or low >= current:
        return current
    x, y = pair
    lo, hi = radius*low, radius*current
    if lo < x[0] or hi > x[-1]:
        return current
    goal = np.interp(lo, x, y) + 1.5
    if np.interp(hi, x, y) <= goal:
        return current
    r = np.r_[lo, x[(x > lo) & (x < hi)], hi]
    v = np.interp(r, x, y)
    j = np.flatnonzero(v >= goal)[0]
    crossing = r[j-1] + (goal-v[j-1])*(r[j]-r[j-1])/(v[j]-v[j-1])
    return float(crossing/radius)
