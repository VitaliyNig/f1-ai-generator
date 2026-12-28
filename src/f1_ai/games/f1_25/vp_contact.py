"""Offline VP Main estimates for sustained tyre loads on measured turns.

The rear reaction is a risk estimate at the static ride pose. It is not
a bound on the time-dependent suspension. Keep the two roll assumptions,
the native tyre travel and the independent dynamics audit distinct.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from . import gamedb_read as game_db
from . import loaded_turns as LT
from . import suspension as suspension
from . import suspension_rest as rest
from . import suspension_setup as tuning
from . import tyre_conditions as tyres
from . import dynamics as VD


_G = VD.GRAVITY
_WINDOW = int(round(LT.SUPPORT_M / VD.STEP_M))
_DB = 'game_package/gamedatabases/gamedatabases.2025.bin'


def source_hashes(assets, packages):
    """Cover both file changes and availability in the prepared profile cache."""
    assets = Path(assets)
    files = [assets.parent / _DB]
    files.extend(tyres.compound_path(assets, pkg) for pkg in packages)
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files if p is not None and p.is_file()}


@lru_cache(maxsize=1)
def _database(raw):
    # The many team/wing pairs in a worker share only identical GVDB bytes.
    return game_db.Database(raw)


def mechanical_rates(package, tables, psi):
    """One pressure response must hold for every possible dry and wet grade."""
    grades = ('HAR', 'MED', 'SOF', 'SUP', 'WET')
    if not package.startswith('f2_'):
        grades += ('USO', 'HSO', 'INT')
    if not tables or set(tables) != {code+a for code in grades for a in 'FR'}:
        return None
    rates = []
    fields = ('PressureMin', 'PressureMax', 'SpringConstantMin', 'SpringConstantMax')
    for axis, suffix in (('front', 'F'), ('rear', 'R')):
        left = psi.get(axis+'_left')
        if left is None or left != psi.get(axis+'_right'):
            return None
        responses = {tuple(tables[g+suffix]['pressure'][k] for k in fields) for g in grades}
        if len(responses) != 1:
            return None
        values = dict(zip(fields, responses.pop()))
        if not (0. < values['PressureMin'] < values['PressureMax'] and
                0. < values['SpringConstantMin'] <= values['SpringConstantMax']):
            return None
        value = tyres._pressure_values(values, left, ('SpringConstant',))['SpringConstant']
        rates.append(value)
    return tuple(rates)


def minimum_stop_load(axle, rest_length):
    """Minimum elastic reaction in N at first contact of the outside bump stop.

    Let x be the outside compression from neutral and y the axle mean.
    Ignoring damping and hub reactions the elastic force is
    k*x + bar*(x-y) + .5*third*max(y,0). With y <= x, the minimum is
    attained at zero mean or in pure heave. Each motion ratio is local.
    """
    stop = axle['bump_stop_height_m']
    x = max(0., stop - (axle['max_height_m']-rest_length))

    def rate(key):
        curve = axle[key+'_ratio']
        ratio = np.interp(stop, *zip(*curve)) if curve else 1.
        return axle[key+'_npm']*ratio**2

    return x*(rate('spring') + min(rate('antiroll'), .5*rate('third_spring')))


def resolve(car, wing, pressure):
    """Use only the installation that actually supplied the VTF."""
    root = getattr(car, 'asset_root', None)
    if not (root and car.suspension and car.wheel_geometry and car.ride_aero and car.tyre_pressure):
        return None
    if ('CentreOfDragYOffset' not in car.ride_aero or
            'tyre_max_compression_m' not in car.suspension.get('rear', {})):
        return None
    path = Path(root).parent / _DB
    if not path.is_file():
        return None
    tables = tyres.load_compounds(root, car.package)
    if not tables:
        return None
    db = _database(path.read_bytes())
    setup = tuning.resolve_setup(db, car.package, wing, car.suspension, diagnostic=True)
    if (not setup or 'handling_version' not in setup or
            'tyre_max_compression_m' not in setup.get('rear', {})):
        return None
    psi = tyres._pressures(db, car, setup['ai_preset'])
    rates = mechanical_rates(car.package, tables, psi)
    if not rates:
        return None
    # The reset reads the mean spring endpoints of the front tyre.
    # Their invariance was established above, no race allocation is inferred.
    pose = rest.static_rest(car, setup, tables['HARF'])
    if any(pose['travel_limited']) or any(pose['bump_stop_gap']):
        return None
    _, rear, drag = car.axle_aero_coefficients(wing, 0., 0.)
    body = car.body_drag_min + car.body_drag_ride_ratio*(car.body_drag_max-car.body_drag_min)
    q = pressure*suspension._CLEAN_AIR_Q
    return Mechanics(car, setup, *rates, tuple(pose['loaded_travel_m']), q*rear, q*drag,
                     q*body*car.ride_aero['CentreOfDragYOffset'],
                     minimum_stop_load(setup['rear'], pose['rest_lengths_m'][1]))


@dataclass(frozen=True)
class Mechanics:
    car: object
    setup: dict
    front_npm: float
    rear_npm: float
    travel_m: tuple
    rear_lift: float
    drag: float
    drag_moment: float
    rear_stop_n: float

    @property
    def capacity(self):
        return self.rear_npm*self.setup['rear']['tyre_max_compression_m']

    def _reaction(self, grid, ix, mass, ax, both):
        """Rear axle and its outside wheel, each affine in speed squared.

        On the rear, the tyre is the remaining compliance in the stiff
        suspension limit. On the front, use the suspension in series with
        the tyre. The less rear-biased test uses tyre compliance on both
        axles. Neither calculation says which bump stops are engaged.
        """
        geo = self.car.wheel_geometry
        tf, tr, wb = (geo[k] for k in ('front_track_m', 'rear_track_m', 'wheelbase_m'))
        cy, front = suspension._mass_centre(self.car, self.setup, mass)
        height = (front*(self.car.wheel_radius_front_m-self.travel_m[0]) +
                  (1.-front)*(self.car.wheel_radius_rear_m-self.travel_m[1]) - cy)
        if not np.all(height > 0.):
            raise ValueError('Nonpositive centre height in VP contact estimate')
        jf, jr = self.front_npm*tf**2, self.rear_npm*tr**2
        if not both:
            a = self.setup['front']
            rate = a['spring_npm'] + a['antiroll_npm']
            jf *= rate/(rate+self.front_npm)
        leverage = mass*height/tr*(jr/(jf+jr))
        kh = grid['kappa_h'][ix]
        beta = grid['banking_in_rad'][ix]
        slope = grid['grade_rad'][ix]
        kn = grid['kappa_v'][ix] + kh*np.sin(beta)
        gz = _G*np.cos(slope)
        lateral_g = gz*np.sin(beta)
        # Pitch acts on the whole axle first, before limiting the load
        # transfer by its actual available reaction (inner wheel at zero).
        r0 = (1.-front)*mass*gz*np.cos(beta) + mass*(ax+_G*np.sin(slope))*height/wb
        r2 = (1.-front)*mass*kn + self.rear_lift + (self.drag*height+self.drag_moment)/wb
        return r0, r2, .5*r0-leverage*lateral_g, .5*r2+leverage*kh

    def excess(self, grid, ix, mass, speed, ax):
        r0, r2, o0, o2 = self._reaction(grid, ix, mass, ax, False)
        return np.minimum(r0+r2*speed**2, o0+o2*speed**2) - self.capacity

    def locked_margin(self, grid, ix, mass, speed, ax):
        """Require both a tyre risk and a reachable stop for the stiff-rear test."""
        extra = max(0., self.rear_stop_n-self.capacity)
        return self.excess(grid, ix, mass, speed, ax) - extra

    def axle_grid(self, grid, ix, d, mass):
        """Check roll sensitivity to the slopes under the two axles.

        The static front reaction fraction also locates the centre between
        the axles. Interpolate cross slopes, not angles. Only use complete
        footprints within this same measured, signed turn.
        """
        length = self.car.wheel_geometry['wheelbase_m']
        _, front = suspension._mass_centre(self.car, self.setup, mass)
        x, y = d+(1.-front)*length, d-front*length
        bank = grid['banking_in_rad'].copy()
        slope = np.tan(bank[ix])
        # Do not let a coincident seam knot join two observations, or
        # disable the footprint check on the rest of the same turn.
        for segment in np.split(np.arange(len(d)), np.flatnonzero(np.diff(d) <= 0.)+1):
            t = d[segment]
            full = segment[(x[segment] <= t[-1]) & (y[segment] >= t[0])]
            a = slope[segment]
            bank[ix[full]] = np.arctan(front*np.interp(x[full], t, a) +
                                       (1.-front)*np.interp(y[full], t, a))
        return dict(grid, banking_in_rad=bank)

    def critical_speed(self, grid, ix, mass, *, both=False):
        r0, r2, o0, o2 = self._reaction(grid, ix, mass, 0., both)
        # Both increasing branches have to reach the tyre limit.
        def root(offset, rate):
            return np.divide(self.capacity-offset, rate, out=np.full_like(rate, np.inf),
                             where=(rate > 0.) & (offset < self.capacity))

        v2 = np.maximum(root(o0, o2), root(r0, r2))
        lateral_g = _G*np.cos(grid['grade_rad'][ix])*np.sin(grid['banking_in_rad'][ix])
        return np.sqrt(np.where(grid['kappa_h'][ix]*v2 > lateral_g, v2, np.inf))


def heavy_header(headers):
    """The actual heaviest dry Main reference, with intact engine and tyres."""
    if not len(headers):
        return None
    mass = max(h[5] for h in headers)
    efficiency = max(h[1] for h in headers)
    return next((h for h in headers if tuple(h) == (0, efficiency, 1., 0, 0, mass, 1.)), None)


def acceleration(grid, speed):
    """Centred kinetic-energy derivative, including the actual closing span."""
    s = grid['stations_m']
    length = grid['length_m']
    ds = np.diff(np.r_[s-s[0], length])
    # The route may sample its start again at exactly one lap. QSS
    # already merges this short closing span. Use its two real neighbours.
    joined = ds[-1] <= .05
    if joined:
        ds, speed = ds[:-1].copy(), speed[:-1]
        ds[-1] = length-(s[-2]-s[0])
    edges = .5*(np.roll(speed**2, -1)-speed**2)/ds
    acc = .5*(edges+np.roll(edges, 1))
    return np.r_[acc, acc[0]] if joined else acc


def positive_intervals(d, signals):
    """Intersection of positive intervals on a single measured arc.

    Resolve each zero separately. Interpolating the minimum instead can
    shorten a window when a different inequality becomes active at the edge.
    """
    vals = np.stack(signals)
    good = np.all(np.isfinite(vals) & (vals > 0.), axis=0)
    if not np.any(good):
        return []
    cuts = np.diff(np.r_[0, good, 0])
    left = np.flatnonzero(cuts == 1)
    right = np.flatnonzero(cuts == -1)-1

    def boundary(i, j):
        a, b = vals[:, i], vals[:, j]
        # At a missing observation the last valid station is the boundary.
        fractions = np.divide(a, a-b, out=np.ones_like(a, dtype=float), where=np.isfinite(b) & (b <= 0.))
        fractions[~np.isfinite(b)] = 0.
        return d[i] + (d[j]-d[i])*fractions.min(axis=0)

    start, end = d[left].astype(float), d[right].astype(float)
    i = left[left > 0]
    start[left > 0] = boundary(i, i-1)
    j = right[right+1 < len(d)]
    end[right+1 < len(d)] = boundary(j, j+1)
    return list(zip(start, end))


def exposure(d, demand, neutral, moving, support, speed_fraction=None, *, axle_test=None):
    """Confirm an entire 35 m event, then cover only its connected demand."""
    active = np.zeros(len(d), bool)
    if len(d) <= _WINDOW:
        return active
    # Resolve each crossing before intersection: the limiting channel
    # can change between stations. Never narrow the original demand.
    static = [*demand, neutral]
    pitched = [moving]
    if axle_test is not None:
        static.append(axle_test[0])
        pitched.append(axle_test[1])
    events = positive_intervals(d, static)
    if not events:
        return active
    both = positive_intervals(d, [*static, *pitched])
    load = np.convolve(support, np.full(_WINDOW, 1./_WINDOW), 'valid')
    centres = np.arange(_WINDOW//2, len(d)-_WINDOW//2)[load > 1.]
    for start, end in positive_intervals(d, demand):
        for lo, hi in events:
            if hi-lo < LT.SUPPORT_M or lo < start or hi > end:
                continue
            # A braking pilot unloads the rear. Keep the event only if
            # it persists with pitch or the same throat could supply 1g at
            # a speed reached by the pilot up to that point, within AICO.
            sustained = any(min(b, hi)-max(a, lo) >= LT.SUPPORT_M for a, b in both)
            near = centres[(d[centres] >= lo-VD.STEP_M) & (d[centres] <= hi+VD.STEP_M)]
            nearby = bool(len(near))
            if nearby and speed_fraction is not None:
                speed = np.where((d >= lo) & (d <= hi), np.minimum(1., speed_fraction), 0.)
                reached = np.maximum.accumulate(speed)[near]
                nearby = np.any(load[near-_WINDOW//2]*reached**2 > 1.)
            if sustained or nearby:
                active |= (d >= start) & (d <= end)
                break
    return active & np.all(np.asarray(demand) > 0., axis=0)


def recovery_anchor(nominal, flat, pilot, support):
    """Locate a binding apex followed by renewed acceleration inside a long bank."""
    if len(pilot) < 2*_WINDOW+1:
        return None
    throat = int(np.argmin(nominal))
    if throat < _WINDOW or np.max(pilot[:throat]) <= nominal[throat]:
        return None
    speed = pilot[throat+1:]
    if len(speed) < _WINDOW:
        return None
    reference = flat[throat+1:]
    gain = speed > np.maximum(nominal[throat], reference)
    load = support[throat+1:]*np.minimum(speed, reference)**2
    enough = np.convolve(load, np.full(_WINDOW, 1./_WINDOW), 'valid') > 1.
    if np.any(enough & np.lib.stride_tricks.sliding_window_view(gain, _WINDOW).all(axis=1)):
        return throat
    return None


def recovery_limit(original, critical, one_g):
    """A rising speed ceiling during recovery. Never raise an existing limit."""
    valid = np.all(np.isfinite(critical), axis=1, keepdims=True)
    rising = np.minimum.accumulate(critical[:, ::-1], axis=1)[:, ::-1]
    floor = np.minimum(original[:, :1], one_g)
    return np.where(valid, np.minimum(original, np.maximum(floor, rising)), original)


@dataclass(frozen=True)
class Plan:
    mechanics: Mechanics
    joint: tuple
    recovery: tuple

    def summary(self, grid):
        d = grid['stations_m']
        return [dict(kind=kind, first_m=float(d[ix[0]]), last_m=float(d[ix[-1]]), stations=len(ix))
                for kind, spans in (('joint', self.joint), ('recovery', self.recovery)) for ix in spans]

    def constrain_recovery(self, grid, speeds, masses):
        """Apply before expanding the deduplicated apex states."""
        for ix in self.recovery:
            b = grid['banking_in_rad'][ix]
            kn = grid['kappa_v'][ix] + grid['kappa_h'][ix]*np.sin(b)
            one_g = np.sqrt(_G*np.cos(grid['grade_rad'][ix])*np.cos(b)/kn)
            limit = self.mechanics.critical_speed(grid, ix, masses)
            speeds[:, ix] = recovery_limit(speeds[:, ix], limit, one_g)

    def joint_limit(self, grid, out, full_grip, mass, pressure, lift):
        """Do not reduce the table a second time for low grip or driver skill.

        Use its full-grip peak as an upper limit on lateral demand, with the
        road contribution evaluated once. QSS still enforces the row's grip,
        power and braking. Keep the more restrictive mechanical limit.
        """
        car = self.mechanics.car
        v = LT._at_pressure(full_grip[1], mass, pressure, lift, car.k_load)
        peak = np.max(v*v/full_grip[0])
        for ix in self.joint:
            kh = grid['kappa_h'][ix]
            b, grade = grid['banking_in_rad'][ix], grid['grade_rad'][ix]
            gz = _G*np.cos(grade)
            gravity_v2 = gz*np.sin(b)/kh
            kn = grid['kappa_v'][ix]+kh*np.sin(b)
            ref = LT.projected_speed(np.abs(grid['native_turn_radius_m'][ix]), b, grade,
                                     full_grip, mass, pressure, lift, car.k_load)
            v2 = peak/kh+gravity_v2
            bound = LT._load_speed(np.maximum(v2, 0.), gravity_v2, gz*np.cos(b), kn,
                                   pressure*lift/mass, car.k_load)
            valid = np.isfinite(ref) & (v2 > 0.)
            bound = np.where(valid, bound, np.inf)
            # Same adjacent-endpoint check as the ordinary AICO path.
            edge = np.minimum(bound[:-1], bound[1:])
            bound = np.minimum(np.r_[bound[0], edge], np.r_[edge, bound[-1]])
            limit = np.minimum(bound, self.mechanics.critical_speed(grid, ix, mass))
            out[ix] = np.minimum(out[ix], np.where(valid, limit, np.inf))


def _recoveries(lines, car, mass, pilot, kh, kn, cos_att, bank_help, lift):
    """The same physical reference defines the entry and both apex solves."""
    labels = np.where((kn > 0.) & (bank_help > 0.) & (cos_att > 0.), lines, 0.)
    spans = [ix for ix in LT._signed_runs(labels) if len(ix) >= 2*_WINDOW+1]
    if not spans:
        return
    wb = 1./(1.+kh*car.wheelbase_k)
    coeff = np.full(kh.shape, lift)
    flat = VD.qss_apex_speeds(car, mass, 1., kh, np.minimum(kn, 0.), cos_att, bank_help, wb, coeff)
    nominal = speed = None
    for ix in spans:
        support = kn[ix]/(_G*cos_att[ix])
        # Without the pilot this is only an upper bound on the trigger.
        if np.max(np.convolve(support*flat[ix]**2, np.ones(_WINDOW), 'valid')) <= _WINDOW:
            continue
        if nominal is None:
            nominal = VD.qss_apex_speeds(car, mass, 1., kh, kn, cos_att, bank_help, wb, coeff)
            speed = pilot()
        start = recovery_anchor(nominal[ix], flat[ix], speed[ix], support)
        if start is not None:
            yield ix, ix[start:]


def _pieces(ix, active):
    ends = np.diff(np.r_[0, active, 0])
    return [ix[a:b] for a, b in zip(np.flatnonzero(ends == 1), np.flatnonzero(ends == -1), strict=True)]


def recheck_linked(directions, windows, retest):
    """Check a following exposure at the speed left by earlier caps.

    Order follows the same measured bend through the lap seam. A short
    flattening can link two events but never acquires a cap of its own.
    The second pass may only shrink the original candidate windows.
    """
    if len(windows) < 2:
        return windows
    starts = {ix[0]: i for i, ix in enumerate(windows)}
    result = [[ix] for ix in windows]
    for arc in LT._signed_runs(directions):
        chain = [starts[j] for j in arc if j in starts]
        if len(chain) < 2:
            continue
        kept = [windows[chain[0]]]
        for j in chain[1:]:
            ix = windows[j]
            result[j] = _pieces(ix, retest(tuple(kept))[ix])
            kept.extend(result[j])
    return [ix for parts in result for ix in parts]


def _demand_runs(grid, lines, signals):
    """Reject short or unmeasured demands before reading the suspension data."""
    d = grid['stations_m']
    hot = (lines != 0.) & np.all(np.asarray(signals) > 0., axis=0)
    if not hot.any():
        return
    for ix in LT._signed_runs(lines):
        if len(ix) <= _WINDOW or not hot[ix].any():
            continue
        distance = np.where(d[ix] < d[ix[0]], d[ix]+grid['length_m'], d[ix])
        demand = tuple(s[ix] for s in signals)
        if any(hi-lo >= LT.SUPPORT_M for lo, hi in positive_intervals(distance, demand)):
            yield ix, distance, demand


def _wheelbase_arc(source, length, at, span, sign):
    """Signed heading change along one wheelbase, including a timing seam."""
    s, theta = source

    # Use the actual winding of the route, including a figure of eight.
    def heading(p):
        laps, q = np.divmod(p - s[0], length)
        return np.interp(s[0]+q, s, theta) + laps*(theta[-1]-theta[0])

    def segment(p, side):
        laps, q = np.divmod(p - s[0], length)
        return laps.astype(np.intp)*(len(s)-1) + np.searchsorted(s, s[0]+q, side=side)

    # Include every measured tangent interval intersecting the footprint.
    a, b = at-.5*span, at+.5*span
    start, stop = segment(a, 'right')-1, segment(b, 'left')
    first = start[0]
    knots = np.arange(first, stop[-1])
    slopes = sign*np.diff(theta)[knots % (len(s)-1)]
    wrong = np.r_[0, np.cumsum(slopes <= 0.)]
    valid = wrong[stop-first] == wrong[start-first]
    return np.where(valid, sign*(heading(b)-heading(a))/span, 0.)


def _peak_extension(d, v, peak):
    """Right-hand uncertainty of a single sampled peak during turn-in.

    Fit v² through the peak and both neighbours at their actual distances.
    The following braking chord must also place the switch to braking on
    that side. No fitted speed enters the vehicle or controller equations.
    """
    if peak < 1 or peak+2 >= len(d):
        return 0.
    rounded = v.astype(np.float32)
    if np.count_nonzero(rounded == rounded[peak]) != 1:
        return 0.
    sl = slice(peak-1, peak+3)
    h = np.diff(d[sl])
    if not np.all(h > 0.):
        return 0.
    left, right, brake = np.diff(v[sl]**2)/h
    if not left > 0. > right > brake:
        return 0.
    vertex = .5*(left*h[1]+right*h[0])/(left-right)
    switch = h[1]*(right-brake)/(left-brake)
    return max(0., min(vertex, switch, .5*h[1]))


def _entry_impulse(grid, system, speed, ax, mass, top, lateral_peak, project, aero,
                   arc, lower, upper, sign, blocked, extension=0.):
    """Confirm a wheel-load impulse in the last support length up to the peak."""
    d = grid['stations_m']
    length = grid['length_m']
    wb = system.car.wheel_geometry['wheelbase_m']
    resolution = .1
    lo = max(lower-.5*VD.STEP_M, upper-LT.SUPPORT_M)
    # Anchor the 0.1 m probes on the measured peak, even across a lap
    # seam. The origin of the track must not hide a break at this point.
    first_step = np.ceil((lo-upper-1.e-8)/resolution)
    last_step = np.floor((extension+1.e-8)/resolution)
    at = upper+np.arange(first_step, last_step+1)*resolution
    if not len(at):
        return False

    x = (at-d[0]) % length + d[0]
    j = np.searchsorted(d, x, side='right') % len(d)
    i = (j-1) % len(d)
    dx = np.where(j == 0, d[0]+length, d[j])-d[i]
    f = (x-d[i])/dx
    nearest = np.where(f < .5, i, j)
    # The control component alone can supply the centre of a cell. On
    # its outer half both bracketing observations must remain compatible.
    measured = grid['bank_valid'] & ~blocked & (sign*grid['kappa_h_signed'] > 0.)
    eligible = (np.isin(nearest, arc) & measured[i] & (measured[j] | (f == 0.)))
    if not np.any(eligible):
        return False
    i, j, f = i[eligible], j[eligible], f[eligible]
    j = np.where(f == 0., i, j)

    def sample(field):
        return field[i]+f*(field[j]-field[i])

    # Re-evaluate the native radius at the probe. Interpolating two
    # table speeds across a change of curvature sign would skip the straight.
    offset = at[eligible]-d[0]
    kh = _wheelbase_arc(grid['_vp_heading'], length, offset, wb, sign)
    radius = sign*VD.vp_native_radius(grid, offset)
    slope = sample(grid['grade_rad'])
    b = sample(grid['banking_in_rad'])
    kv = sample(grid['kappa_v'])
    kn = kv+kh*np.sin(b)
    gz = _G*np.cos(slope)
    v = np.minimum(sample(speed), top)
    required = ((radius > 0.) & (radius < LT.TURN_RADIUS_CLAMP) &
                (v > project(np.abs(radius), b, slope)+1.5) &
                (kh*v**2-gz*np.sin(b) > lateral_peak) &
                (gz*np.cos(b)+(kn+aero)*v**2 > _G+aero*top**2))
    if np.count_nonzero(required) < 6:
        return False

    # At v <= top, excess normal force proves kn > 0. A neutral tyre
    # risk with this force removed also implies a risk with it present.
    road = dict(kappa_h=kh, kappa_v=kv, grade_rad=slope, banking_in_rad=b)
    flat = dict(road, kappa_v=-kh*np.sin(b))
    ix = np.flatnonzero(required)
    zero = system.locked_margin(flat, ix, mass, v[ix], 0.)
    pitched = system.locked_margin(road, ix, mass, v[ix], sample(ax)[ix])
    hit = np.zeros(len(x), bool)
    hit[np.flatnonzero(eligible)[ix]] = (zero > 0.) & (pitched > 0.)
    # Resolve each crossing at 0.1 m and require at least half a metre.
    flags = np.diff(np.r_[0, hit, 0])
    first = np.flatnonzero(flags > 0)
    count = np.flatnonzero(flags < 0)-first
    return np.any((count >= 6) & (at[first] < upper-1.e-8))


def _braking_windows(grid, mechanics, lines, speed, mass, top, lateral_peak, project, aero, demand, blocked):
    """Late braking where a 5 m average can miss a short angular impulse.

    A real slowdown in the same sustained lateral demand is required.
    Never extend the cap into the half-cell used to validate turn-in.
    """
    ax = None
    for ix, d, tests in _demand_runs(grid, lines, demand):
        for start, end in positive_intervals(d, tests):
            if end-start < LT.SUPPORT_M:
                continue
            inside = (d >= start) & (d <= end) & np.all(np.asarray(tests) > 0., axis=0)
            zone = ix[inside]
            v = speed[zone]
            peak = int(np.argmax(v))
            if v[peak]-np.min(v[peak:]) < 1.5:
                continue
            system = mechanics()
            if system is None:
                return
            if ax is None:
                ax = acceleration(grid, speed)
            positions = d[inside]
            extension = _peak_extension(positions, v, peak)
            if _entry_impulse(grid, system, speed, ax, mass, top, lateral_peak, project, aero,
                              ix, start, positions[peak], lines[ix[0]], blocked, extension):
                yield zone


class _Envelope:
    """A single full-grip AICO, evaluated at this pilot's own mass."""

    def __init__(self, grid, car, pair, mass, pressure, lift):
        self.pair, self.mass = pair, mass
        self.pressure, self.lift, self.k_load = pressure, lift, car.k_load
        self.kh = grid['kappa_h']
        slope, bank = grid['grade_rad'], grid['banking_in_rad']
        gz = _G*np.cos(slope)
        self.kn = grid['kappa_v']+self.kh*np.sin(bank)
        self.gravity = gz*np.cos(bank)
        self.bank_help = gz*np.sin(bank)
        peaks = LT._at_pressure(pair[1], mass, pressure, lift, car.k_load)
        self.lateral_peak = np.max(peaks**2/pair[0])
        self.top = peaks.max()
        self.aero = pressure*lift/mass
        self.projected = self.project(np.abs(grid['native_turn_radius_m']), bank, slope)

    def project(self, radius, bank, slope):
        return LT.projected_speed(radius, bank, slope, self.pair, self.mass,
                                  self.pressure, self.lift, self.k_load)

    def isolated_apex(self, car, ix, v, peak):
        """Check only three full-grip, closed-wing observations.

        A finite-iteration QSS apex can clip one station even though the
        lateral force balance still permits the peak speed. Require that
        exact signature, with both neighbours off their apex limits.
        """
        kh = self.kh[ix]
        wb = 1./(1.+car.wheelbase_k*kh)
        apex = VD.qss_apex_speeds(car, self.mass, 1., kh, self.kn[ix], self.gravity[ix]/_G,
                                  self.bank_help[ix]/_G, wb, np.full(3, self.aero*self.mass))
        q = v.astype(np.float32)
        a = apex.astype(np.float32)
        # Re-evaluating the closed-wing products can round differently.
        # An FP32 tie alone is insufficient to identify the active bound.
        match = abs(apex[1]-v[1]) <= 64*np.finfo(float).eps*max(abs(v[1]), abs(apex[1]))
        if not (a[0] > q[0] and match and a[2] > q[2]):
            return False
        j = ix[1]
        fz = self.mass*(self.gravity[j]+(self.kn[j]+self.aero)*peak**2)
        if not fz > VD.MIN_FZ_GRAVITY_FRAC*self.mass*_G:
            return False
        mu = car.mu_lat0*wb[1]*(fz/VD.FZ_REF_N)**(-car.k_load)
        return mu*fz > self.mass*(kh[1]*peak**2-self.bank_help[j])

    def marked(self, lines):
        return np.where(np.isfinite(self.projected) & (self.gravity > 0.), lines, 0.)

    def demand(self, speed):
        lateral = self.kh*speed**2 - self.bank_help - self.lateral_peak
        normal = self.gravity+(self.kn+self.aero)*speed**2 - (_G+self.aero*self.top**2)
        return lateral, normal, speed-self.projected-1.5


def _joint_windows(grid, car, lines, links, mass, u, heavy, pair, pressure, lift, mechanics, blocked):
    envelope = _Envelope(grid, car, pair, mass, pressure, lift)
    marked = envelope.marked(lines)
    demand = envelope.demand
    original = demand(u)
    spans = list(_demand_runs(grid, marked, original))
    fine = '_vp_heading' in grid and '_vp_radius' in grid
    if not spans and not fine:
        return []
    if spans and mechanics() is None:
        return []

    def confirmed(speed, extra=()):
        if not spans:
            return
        system = mechanics()
        ax = acceleration(grid, speed)
        for ix, distance, base in spans:
            signals = base + tuple(s[ix] for s in extra)
            neutral = system.locked_margin(grid, ix, mass, speed[ix], 0.)
            moving = system.locked_margin(grid, ix, mass, speed[ix], ax[ix])
            support = envelope.kn[ix]*envelope.top**2/envelope.gravity[ix]
            use = exposure(distance, signals, neutral, moving, support, speed[ix]/envelope.top)
            if np.any(use):
                # A point sample of the bank can push a marginal exposure
                # across 35 m. Require the same interval on the footprint.
                other = system.axle_grid(grid, ix, distance, mass)
                check = (system.locked_margin(other, ix, mass, speed[ix], 0.),
                         system.locked_margin(other, ix, mass, speed[ix], ax[ix]))
                use &= exposure(distance, signals, neutral, moving, support, speed[ix]/envelope.top,
                                axle_test=check)
            yield from _pieces(ix, use)

    def recheck(windows, select):
        def retest(prior):
            cap = np.full_like(u, np.inf)
            Plan(mechanics(), prior, ()).joint_limit(grid, cap, pair, mass, pressure, lift)
            updated = heavy(cap)
            current = np.zeros(len(u), bool)
            for ix in select(updated):
                current[ix] = True
            return current
        return recheck_linked(links, windows, retest)

    steady = recheck(list(confirmed(u)), lambda v: confirmed(v, demand(v)))
    if not fine:
        return steady

    # A primary limit already governs the response of its entire bend.
    # Do not let a second detector reinstate a rejected downstream window.
    if steady:
        occupied = np.zeros(len(u), bool)
        for ix in steady:
            occupied[ix] = True
        for arc in LT._signed_runs(links):
            if np.any(occupied[arc]):
                marked[arc] = 0.

    lateral, _, head = original

    def late(speed, extra=()):
        # Require the whole support length inside the common demand.
        # Intersecting two independently confirmed windows afterwards
        # can retain a short fragment that contains neither impulse.
        return _braking_windows(grid, mechanics, marked, speed, mass, envelope.top,
                                envelope.lateral_peak, envelope.project, envelope.aero,
                                (lateral, head, *extra), blocked)

    def repeat(speed):
        new_lateral, _, new_head = demand(speed)
        return late(speed, (new_lateral, new_head))

    return steady + recheck(list(late(u)), repeat)


def _mean_support(d, lower, upper, load, normal):
    """Both moving means must stay positive through a full VP step of starts.

    Linear interpolation between observations makes the integral over 35 m
    quadratic until either end crosses a knot. Its zeros need not coincide
    with stations. Keep partial cells and split even a tangency to zero.
    """
    from scipy.interpolate import PPoly

    span, step = LT.SUPPORT_M, VD.STEP_M
    right = (upper-lower)-span
    if right < step-1.e-8 or lower < d[0] or upper > d[-1]:
        return False

    # Ignore a repeated timing knot outside the tested interval. Never
    # integrate across a zero-length segment inside it.
    lo = np.searchsorted(d, lower, side='right')-1
    hi = np.searchsorted(d, upper, side='left')+1
    x = np.asarray(d[lo:hi], dtype=float)-lower
    if np.any(np.diff(x) <= 0.):
        return False
    knots = np.r_[x, x-span]
    q = np.unique(np.r_[0., knots[(knots > 0.) & (knots < right)], right])
    roundoff = 64*np.finfo(float).eps*max(abs(lower), abs(upper), upper-lower)
    cuts = [q[[0, -1]]]
    curves = []
    for field in (load, normal):
        y = np.asarray(field[lo:hi], dtype=float)
        if not np.all(np.isfinite(y)) or np.max(y) <= 0.:
            return False
        # The derivative is the value arriving at the moving window's
        # right edge minus the one leaving at its left edge.
        slope = np.interp(q+span, x, y)-np.interp(q, x, y)
        first = np.r_[0., x[(x > 0.) & (x < span)], span]
        f = np.interp(first, x, y)
        value = np.sum(.5*np.diff(first)*(f[1:]+f[:-1]))
        value -= roundoff*np.max(np.abs(y))
        area = value+np.r_[0., np.cumsum(.5*np.diff(q)*(slope[1:]+slope[:-1]))]
        curve = PPoly([.5*np.diff(slope)/np.diff(q), slope[:-1], area[:-1]], q, extrapolate=False)
        roots = curve.roots()
        cuts.extend((roots[np.isfinite(roots)], q[area <= 0.]))
        curves.append(curve)

    # Every connected positive interval is between cuts. If its width
    # equals one step exactly, both endpoints must themselves be positive.
    edges = np.unique(np.concatenate(cuts))
    width = np.diff(edges)
    if len(width) == 1 and width[0] >= step-1.e-8:
        return all(np.all(c(edges) > 0.) for c in curves)
    mid = (edges[:-1]+.5*width)[width > step+1.e-8]
    return bool(np.any((curves[0](mid) > 0.) & (curves[1](mid) > 0.)))


def _rising_load(d, zone, start, end, speed, normal, margin, top, *, apex_dip=None):
    """Require a continuous acceleration supporting both positive moving means."""
    # A numerical tie must neither move the first peak nor certify
    # acceleration. Test the controller ceiling on the unrounded speeds.
    rounded = speed.astype(np.float32)
    peak = zone[np.argmax(rounded[zone])]
    leaving = peak == zone[-1]
    if np.max(speed[zone]) > top or (not leaving and normal[peak] >= 0.):
        return False

    # The shared cap covers the whole demand, including any braking tail.
    # Require net kinetic energy gain across those exact boundaries before
    # looking for the final uninterrupted rise. On a partial step interpolate
    # v² by distance (constant acceleration), then compare at VP precision.
    entry, exit_speed = np.sqrt(np.interp((start, end), d, speed*speed)).astype(np.float32)
    if not exit_speed > entry:
        return False

    rising = np.diff(rounded) > 0.
    if not peak or not rising[peak-1]:
        return False
    breaks = np.flatnonzero(~rising[:peak])
    low = max(start, d[breaks[-1]+1]) if len(breaks) else start
    right = d[peak]
    if leaving and peak < len(rising) and rising[peak]:
        # A fractional final cell can complete the support even though
        # its next station must not receive a limit. Stay inside AICO.
        fraction = (top-speed[peak])/(speed[peak+1]-speed[peak])
        right = min(end, d[peak]+min(fraction, 1.)*(d[peak+1]-d[peak]))
    if _mean_support(d, low, right, margin, normal):
        return True

    # A single QSS dip after the last normal threshold crossing may
    # shift the global maximum. Prove the entire earlier rise by itself.
    # Never join two pieces of acceleration across the dip.
    if apex_dip is None or not len(breaks):
        return False
    first = breaks[-1]
    dip = first+1
    if (first <= zone[0] or dip >= peak or rounded[first] <= rounded[dip] or
            (len(breaks) > 1 and breaks[-2] >= zone[0]) or d[peak]-d[first] >= LT.SUPPORT_M or
            not np.all(normal[first:zone[-1]+1] < 0.)):
        return False
    low = max(start, d[breaks[-2]+1]) if len(breaks) > 1 else start
    if not _mean_support(d, low, d[first], margin, normal):
        return False
    # The dip must not undo the energy gained since the normal signal
    # last crossed zero. A plateau at zero cannot locate the crossing.
    crossings = np.flatnonzero(normal[:first] >= 0.)
    if not len(crossings) or not normal[crossings[-1]] > 0.:
        return False
    i = crossings[-1]
    at_zero = np.interp(0., -normal[i:i+2], speed[i:i+2]**2)
    return rounded[dip] > np.float32(np.sqrt(at_zero)) and apex_dip(dip, peak)


def _unoccupied(lines, links, blocked, joint):
    """Reserve each connected signed bend for the controller that owns it."""
    busy = blocked.copy()
    for ix in joint:
        busy[ix] = True
    free = lines.copy()
    for arc in LT._signed_runs(links):
        if np.any(busy[arc]):
            free[arc] = 0.
    return free


def _accelerating_windows(grid, car, lines, probes, pressure, lift, mechanics):
    """Keep load, controller and longitudinal history on one physical row."""
    for mass, pair, speed in probes:
        envelope = _Envelope(grid, car, pair, mass, pressure, lift)
        lateral, normal, head = envelope.demand(speed)
        marked = envelope.marked(lines)
        ax = None
        for ix, d, tests in _demand_runs(grid, marked, (lateral, head)):
            for start, end in positive_intervals(d, tests):
                if end-start < LT.SUPPORT_M+VD.STEP_M-1.e-8:
                    continue
                zone = np.flatnonzero((d >= start) & (d <= end) & (tests[0] > 0.) & (tests[1] > 0.))
                system = mechanics()
                if system is None:
                    return
                if ax is None:
                    ax = acceleration(grid, speed)
                v = speed[ix]
                neutral = system.locked_margin(grid, ix, mass, v, 0.)
                moving = system.locked_margin(grid, ix, mass, v, ax[ix])

                def apex_dip(j, peak):
                    near = slice(j-1, j+2)
                    return envelope.isolated_apex(car, ix[near], v[near], v[peak])

                if _rising_load(d, zone, start, end, v, normal[ix], np.minimum(neutral, moving),
                                envelope.top, apex_dip=apex_dip):
                    yield ix[zone]


def _additional_windows(grid, car, lines, links, blocked, primary, additional, pressure, lift, mechanics):
    free = _unoccupied(lines, links, blocked, primary.joint if primary else ())
    # Skip a second QSS solve without enough contiguous, measured support.
    if not any(len(ix) >= _WINDOW+2 for ix in LT._signed_runs(free)):
        return []
    windows = _accelerating_windows(grid, car, free, additional(primary), pressure, lift, mechanics)
    # A single confirmed window per bend. Prefer the earliest one in
    # driving order, even where an arc crosses the start line.
    entries = {}
    for ix in windows:
        entries.setdefault(ix[0], ix)
    added = []
    if entries:
        for arc in LT._signed_runs(links):
            for i in arc:
                if i in entries:
                    added.append(entries[i])
                    break
    return added


def plan(grid, car, open_wing, turns, *, heavy_mass, heavy, pilot_mass, pilot, pair, pressure, wing, lift,
         table_pressure, additional=None):
    """Freeze the affected intervals before solving the full VP roster.

    The shorter, full-tank exposure needs the matching controller. The
    sustained reacceleration check is independent of AICO, including when
    the target wing does not exist in that team's package.
    """
    blocked = np.array(open_wing, dtype=bool, copy=True)
    for turn in turns:
        blocked[turn.indices] = True
    lines = LT.measured_directions(grid)
    lines[blocked] = 0.
    if not np.any(lines):
        return None
    kh, b = grid['kappa_h'], grid['banking_in_rad']
    kn = grid['kappa_v']+kh*np.sin(b)
    grade = np.cos(grid['grade_rad'])
    candidates = tuple(_recoveries(lines, car, pilot_mass, pilot, kh, kn, grade*np.cos(b),
                                   grade*np.sin(b), pressure*lift))
    if not candidates and pair is None:
        return None

    @lru_cache(maxsize=1)
    def mechanics():
        # Keep actual track pressure for physical reactions. Only the VP
        # table comparison and limit use the calibrated density response.
        return resolve(car, wing, pressure)

    u = heavy()
    recovery = []
    for span, ix in candidates:
        # Keep the whole recovery independent of AICO, even on a miss.
        blocked[span] = True
        lines[span] = 0.
        system = mechanics()
        if system is None:
            return None
        # A second, less rear-biased split must independently flag this
        # acceleration. This does not imply both stops are active.
        test = system.critical_speed(grid, ix, heavy_mass, both=True)
        if np.all(np.isfinite(test)) and np.any(u[ix] > test):
            recovery.append(ix)
    joint = []
    if pair is not None:
        links = LT.measured_directions(grid, link_only=True)
        links[blocked] = 0.
        joint = _joint_windows(grid, car, lines, links, heavy_mass, u, heavy, pair,
                               table_pressure, lift, mechanics, blocked)
    primary = Plan(mechanics(), tuple(joint), tuple(recovery)) if joint or recovery else None
    if additional is not None and pair is not None:
        # Link across shallow shoulders of an existing bend but never
        # through a wing opening. Primary detections always take priority.
        links = LT.measured_directions(grid, link_only=True)
        links[open_wing] = 0.
        added = _additional_windows(grid, car, lines, links, blocked, primary, additional,
                                    table_pressure, lift, mechanics)
        if added:
            return Plan(mechanics(), tuple(joint+added), tuple(recovery))
    return primary
