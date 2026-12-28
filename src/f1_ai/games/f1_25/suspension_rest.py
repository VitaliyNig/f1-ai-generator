"""Static spring lengths from the F1 25 Steam 1.27 setup path for handling >= 2024.

The two mapped lengths use the native reset load and the same front tyre
reference. A separate static force balance checks stops and travel limits.
"""
from collections.abc import Mapping
import math
from numbers import Real

import numpy as np

from .suspension_setup import validate_setup
from .wheel_loads import suspension_forces, validate_geometry


_AXES = ('front', 'rear')
_RESET_GRAVITY = 9.81  # Native setup literal, independent of the VP solver.
_FORCE_TOL_N = 1.e-8


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0.:
        raise ValueError(f'Expected positive finite {label}')
    return float(value)


def _reference_rate(front_compound):
    if not isinstance(front_compound, Mapping) or not isinstance(front_compound.get('pressure'), Mapping):
        raise ValueError('Static setup requires the VCMPD front pressure table')
    name = front_compound.get('name')
    if name is not None and (not isinstance(name, str) or not name.endswith('F')):
        raise ValueError('Expected a front VCMPD compound')
    p = front_compound['pressure']
    lo, hi = (_positive(p.get(k), k) for k in ('SpringConstantMin', 'SpringConstantMax'))
    if lo > hi:
        raise ValueError('Reversed VCMPD tyre spring rates')
    return .5*lo + .5*hi


def _rest_length(a, t, force):
    def ratio(key):
        points = a[key]
        return float(np.interp(t, *zip(*points))) if points else 1.

    rate = (a['spring_npm'] * ratio('spring_ratio')**2
            + .5 * a['third_spring_npm'] * ratio('third_spring_ratio')**2)
    raw = a['max_height_m'] - t + force / _positive(rate, 'heave rate')
    # The inverse and forward mappings share an interior nominal knot.
    # Clip values outside that interval as a conservative model policy.
    lo, hi = a['rest_length_m_range']
    return min(hi, max(lo, raw)), not lo <= raw <= hi


def _balance(a, target, residual):
    """Bracket an equal-wheel static solution, reporting an unreachable force jump."""
    lo, hi = a['min_height_m'], a['max_height_m']
    stop = a['bump_stop_height_m']
    if lo <= target <= hi and abs(residual(target)) <= _FORCE_TOL_N:
        return target, False
    if residual(lo) >= 0.:
        return lo, False
    if residual(hi) <= 0.:
        return hi, False
    # A finite preload is applied only above the threshold. In its gap no
    # exact stationary solution exists. Keep the threshold and its residual.
    at_stop = residual(stop)
    if at_stop >= 0.:
        hi = stop
    elif at_stop + a['bump_stop_initial_n'] >= 0.:
        return stop, True
    else:
        lo = stop
    for _ in range(60):
        t = .5*(lo+hi)
        f = residual(t)
        if abs(f) <= _FORCE_TOL_N:
            return t, False
        if f < 0.:
            lo = t
        else:
            hi = t
    raise ValueError('Static suspension force balance did not converge')


def static_rest(car, setup, front_compound):
    """Estimate working rest lengths and loaded travel, ordered front then rear.

    Use the nominal geometry and base chassis mass, without fuel or aero.
    wheel_load_n is the chassis contribution per wheel. The reference tyre
    compression additionally includes one front wheel's weight on both axles.
    loaded_travel_m solves the zero-speed suspension forces including stops.
    At a hard limit or a stop preload gap, inspect residual_n (support minus
    load) before treating this diagnostic pose as an equilibrium.
    """
    s = validate_setup(setup)
    if 'handling_version' not in s or int(s['handling_version'][8:]) < 2024:
        raise ValueError('Static setup requires VTF handling2024 or later and rest-length data')
    g = validate_geometry(getattr(car, 'wheel_geometry', None))
    if g is None:
        raise ValueError('Static setup requires VTF wheel geometry')
    mass = _positive(getattr(car, 'base_mass_kg', None), 'base chassis mass')
    kt = _reference_rate(front_compound)
    front = (-g['rear_z_m'] - g['com_z_m']) / g['wheelbase_m']
    # Steam 0x154bc629f / 0x154bd15aa both read wheel slot 2 (front left).
    mt = s['front']['tyre_mass_kg']
    loads = [.5*_RESET_GRAVITY*mass*f for f in (front, 1.-front)]
    compression = [(n + mt*_RESET_GRAVITY)/kt for n in loads]
    targets = [s['aero_plane_m'] - s[a]['ride_height_m'] - d for a, d in zip(_AXES, compression)]
    if not all(map(math.isfinite, (*loads, *targets))):
        raise ValueError('Non-finite static setup load or travel')
    lengths, limited = zip(*(_rest_length(s[a], t, n) for a, t, n in zip(_AXES, targets, loads)))
    result = dict(reference_tyre_npm=kt, reference_tyre_compression_m=compression,
                  wheel_load_n=loads, target_travel_m=targets, rest_lengths_m=list(lengths),
                  rest_limited=list(limited), neutral_travel_m=[], loaded_travel_m=[],
                  bump_stop_clearance_m=[], bump_stop_active=[], bump_stop_gap=[],
                  travel_limited=[], residual_n=[])
    # Both wheels on a given axle move together in the reset calculation.
    positions = np.repeat(np.array(targets)[:, None], 2, axis=1)
    for i, axis in enumerate(_AXES):
        a = s[axis]

        def residual(t):
            positions[i] = t
            return float(suspension_forces(s, positions, lengths)['total_n'][i, 0]) - loads[i]

        t, gap = _balance(a, targets[i], residual)
        clearance = a['bump_stop_height_m'] - t
        result['neutral_travel_m'].append(a['max_height_m'] - lengths[i])
        result['loaded_travel_m'].append(t)
        result['bump_stop_clearance_m'].append(clearance)
        result['bump_stop_active'].append(clearance < 0.)
        result['bump_stop_gap'].append(gap)
        result['travel_limited'].append(t <= a['min_height_m'] or t >= a['max_height_m'])
        result['residual_n'].append(residual(t))
    return result
