"""VTF suspension diagnostics and quasi-static contact loads for wear.

UseModelPositions may replace the nominal wheel centres in-game. The COM
sign convention and roll split below are approximations, not measured tyre
forces. This model does not update the VP grip or acceleration envelope.
"""
from collections.abc import Mapping
import math

import numpy as np

from .suspension_setup import validate_setup


_FIELDS = ('wheelbase_m', 'front_track_m', 'rear_track_m', 'front_z_m', 'rear_z_m',
           'com_z_m', 'com_y_m')


def validate_geometry(mapping):
    """Validate cached JSON geometry, preserving absence in older car settings."""
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise ValueError('Expected wheel geometry mapping')
    geom = {}
    for key in _FIELDS:
        x = mapping.get(key)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f'Invalid wheel geometry field {key}')
        geom[key] = float(x)
    wheelbase = geom['front_z_m'] - geom['rear_z_m']
    if (wheelbase <= 0. or geom['wheelbase_m'] <= 0.
            or not math.isclose(geom['wheelbase_m'], wheelbase, rel_tol=1.e-6)):
        raise ValueError('Inconsistent VTF wheelbase or reversed axles')
    if min(geom['front_track_m'], geom['rear_track_m']) <= 0.:
        raise ValueError('Invalid VTF track width')
    if not geom['rear_z_m'] < -geom['com_z_m'] < geom['front_z_m']:
        raise ValueError('VTF centre of mass outside wheelbase')
    return geom


def geometry_settings(root):
    """Read nominal full tracks and axle locations in metres, or None for old XML."""
    nodes = root.findall('SuspensionSystem/Suspension')
    if not nodes:
        return None
    if len(nodes) != 2 or {n.get('name') for n in nodes} != {'Front', 'Rear'}:
        raise ValueError('Expected one Front and one Rear VTF suspension')

    def read(node, field):
        elements = node.findall(field)
        if len(elements) != 1:
            raise ValueError(f'Missing or duplicate VTF {field}')
        try:
            return float(elements[0].get('value'))
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Invalid VTF {field}') from exc

    geom = dict(com_y_m=read(root, 'Chassis/COMY'), com_z_m=read(root, 'Chassis/COMZ'))
    for node in nodes:
        axle = node.get('name').lower()
        geom[axle + '_track_m'] = 2. * abs(read(node, 'LocalRestPositionX'))
        geom[axle + '_z_m'] = read(node, 'LocalRestPositionZ')
    geom['wheelbase_m'] = geom['front_z_m'] - geom['rear_z_m']
    return validate_geometry(geom)


def _finite_array(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'Expected finite numeric {name}')
    return a.astype(float, copy=False)


def roll_stiffness(geometry, setup, tyre_npm=None):
    """Estimate elastic axle roll rates (N m/rad) at fixed total axle loads.

    Assumes small angles, both wheels in contact, no stops and unit spring
    and bar motion ratios. Hold the third spring ratio fixed across the axle.
    Tyre rates are per wheel in N/m, shape (front/rear, left/right). None
    means rigid tyres. The elastic share excludes geometric load transfer.
    """
    geom = validate_geometry(geometry)
    if geom is None:
        raise ValueError('Roll stiffness requires VTF geometry')
    axles = validate_setup(setup)
    tyres = None if tyre_npm is None else _finite_array(tyre_npm, 'tyre rates')
    if tyres is not None and (tyres.shape != (2, 2) or np.any(tyres <= 0.)):
        raise ValueError('Expected positive per-wheel tyre rates of shape (2, 2)')
    rates = []
    for i, axis in enumerate(('front', 'rear')):
        a = axles[axis]
        if any(r != 1. for key in ('spring_ratio', 'antiroll_ratio') for _, r in a[key]):
            raise ValueError('Linear roll estimate requires unit spring and bar motion ratios')
        # Native bar force uses wheel travel minus axle mean (half difference).
        # Opposing tyre load increments add the two tyre compliances in roll.
        rate = a['spring_npm'] + a['antiroll_npm']
        if tyres is not None:
            left, right = map(float, tyres[i])
            rate = 1. / (1. / rate + (.5 / left + .5 / right))
        track = geom[axis+'_track_m']
        rates.append(.5 * rate * track * track)
    front, rear = rates
    if min(rates) <= 0. or not math.isfinite(front + rear):
        raise ValueError('Invalid effective roll stiffness')
    return dict(front_nm_per_rad=front, rear_nm_per_rad=rear, front_fraction=front/(front+rear))


def suspension_forces(setup, wheel_heights_m, rest_lengths_m):
    """Quasi-static elastic reactions in N, positive in compression.

    Supply absolute suspension travel (..., front/rear, left/right) and two
    working rest lengths in metres. Ride-height settings cannot substitute
    for either. Return the elastic terms before wheel-axis projection, with
    the opposite sign to the native forces on the wheels. Damping, inertia,
    hard travel-limit reactions and tyre contact are outside this calculation.
    """
    axles = validate_setup(setup)
    heights = _finite_array(wheel_heights_m, 'suspension travel')
    rest = _finite_array(rest_lengths_m, 'working rest lengths')
    if heights.shape[-2:] != (2, 2) or rest.shape != (2,) or np.any(rest <= 0.):
        raise ValueError('Expected (..., 2, 2) wheel travel and two positive rest lengths')
    result = {key: np.empty_like(heights) for key in
              ('clamped_heights_m', 'spring_n', 'antiroll_n', 'third_spring_n', 'bump_stop_n')}
    for i, axis in enumerate(('front', 'rear')):
        a = axles[axis]
        t = np.clip(heights[..., i, :], a['min_height_m'], a['max_height_m'])
        result['clamped_heights_m'][..., i, :] = t

        # Steam v1.27 0x1446de62e..6e7 and 0x1446e42a9..45f8. Each wheel
        # samples its own ratio, including for the shared third spring.
        def rate(key):
            curve = a[key+'_ratio']
            ratio = np.interp(t, *zip(*curve)) if curve else 1.
            return a[key+'_npm'] * ratio**2

        mean = t.mean(axis=-1, keepdims=True)
        neutral = a['max_height_m'] - rest[i]
        result['spring_n'][..., i, :] = rate('spring') * (t - neutral)
        result['antiroll_n'][..., i, :] = rate('antiroll') * (t - mean)
        result['third_spring_n'][..., i, :] = .5 * rate('third_spring') * np.maximum(mean - neutral, 0.)
        d = np.maximum(0., t - a['bump_stop_height_m'])
        result['bump_stop_n'][..., i, :] = (
            (d > 0.) * a['bump_stop_initial_n'] + d * (a['bump_stop_npm'] + d*a['bump_stop_rising_npm2']))
    result['total_n'] = result['spring_n'] + result['antiroll_n'] + result['third_spring_n'] + result['bump_stop_n']
    if not np.isfinite(result['total_n']).all():
        raise ValueError('Non-finite elastic suspension force')
    return result


def normal_loads(car, mass_kg, ax_mps2, ay_mps2, lift_front_n, lift_rear_n, *, roll_front_fraction=None):
    """Four wheel reactions in N, ordered front +/− then rear +/−.

    Positive ay loads wheels 0 and 2. Positive ax is forward tyre demand
    including slope and resistance. Positive lift here means downforce.
    Axle lift is already resolved at the wheelbase. Split the whole lateral
    moment by static weight or by the supplied share until an inner wheel
    lifts. Using an elastic share for the entire moment is an approximation.
    """
    g = validate_geometry(car.wheel_geometry)
    if g is None:
        raise ValueError('Wheel loads require VTF suspension geometry')
    radii = (car.wheel_radius_front_m, car.wheel_radius_rear_m)
    if any(r is None or not math.isfinite(r) or r <= 0. for r in radii):
        raise ValueError('Invalid wheel radius')
    height = .5 * sum(radii) - g['com_y_m']
    if not math.isfinite(height) or height <= 0.:
        raise ValueError('Invalid effective centre of mass height')
    mass, ax, ay, lf, lr = np.broadcast_arrays(*[
        np.asarray(a, dtype=float) for a in (mass_kg, ax_mps2, ay_mps2, lift_front_n, lift_rear_n)])
    if not all(np.isfinite(a).all() for a in (mass, ax, ay, lf, lr)):
        raise ValueError('Non-finite wheel load input')
    if np.any(mass <= 0.) or np.any(lf < 0.) or np.any(lr < 0.):
        raise ValueError('Expected positive mass and nonnegative axle downforce')

    length = g['wheelbase_m']
    fraction = (-g['com_z_m'] - g['rear_z_m']) / length
    split = fraction
    if roll_front_fraction is not None:
        split = _finite_array(roll_front_fraction, 'front roll fraction')
        if np.any((split < 0.) | (split > 1.)):
            raise ValueError('Front roll fraction outside [0, 1]')
    weight = mass * 9.80665
    total = weight + lf + lr
    front = np.clip(weight * fraction + lf - mass * ax * height / length, 0., total)
    return distribute_roll(g, front, total - front, mass * ay * height, split)


def distribute_roll(g, front, rear, roll_nm, split):
    """Split validated, nonnegative axle loads, preserving feasible roll moment."""
    # Each axle can carry at most half-track times axle load in roll moment.
    # Transfer any excess moment to the other axle before saturating both.
    tf, tr = g['front_track_m'], g['rear_track_m']
    mf, mr = .5 * front * tf, .5 * rear * tr
    moment = np.clip(roll_nm, -mf - mr, mf + mr)
    front_m = np.clip(split * moment, np.maximum(-mf, moment - mr), np.minimum(mf, moment + mr))
    a = np.clip(.5 * front + front_m / tf, 0., front)
    c = np.clip(.5 * rear + (moment - front_m) / tr, 0., rear)
    return np.stack((a, front - a, c, rear - c))
