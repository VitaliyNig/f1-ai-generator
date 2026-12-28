"""F1 25 v1.27 AI brake balance and brake torque reaction on the suspension.

All pairs are front, rear. Torques are per wheel in N m. The UDP percentage
labels a slider, while VTF torques interpolate through the nominal values.
This diagnostic does not infer a pedal input or a tyre force from acceleration.
"""
from collections.abc import Mapping

import numpy as np

from .suspension_setup import _PRESETS, _curve, _index, _number, _pair, _scalar


_AXES = ('Front', 'Rear')
_TORQUES = {'nominal_nm': '', 'backwards_nm': 'Backwards', 'forwards_nm': 'Forwards'}


def _array(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'Expected finite numeric {name}')
    return a.astype(float, copy=False)


def _geometry(data):
    limits, curves = data.get('travel_range_m'), data.get('hub_rotation')
    if not all(isinstance(a, (list, tuple)) and len(a) == 2 for a in (limits, curves)):
        raise ValueError('Expected two brake suspension axes')
    for axis, bounds, points in zip(_AXES, limits, curves):
        lo, hi = _pair(bounds, 'travel_range_m')
        if hi-lo < .01:
            raise ValueError(f'Insufficient {axis} travel for hub derivative')
        curve = _array(points, 'hub rotation')
        if curve.shape != (0,) and (curve.ndim != 2 or curve.shape[1] != 2 or
                                    len(curve) < 2 or np.any(np.diff(curve[:, 0]) <= 0)):
            raise ValueError(f'Invalid {axis} hub rotation curve')
        yield [lo, hi], curve


def validate_brakes(mapping):
    """Check a JSON brake profile and copy its mutable data."""
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise ValueError('Expected a brake settings mapping')
    out = {k: _pair(mapping.get(k), k) for k in _TORQUES}
    lo, hi = out['pressure_range'] = _pair(mapping.get('pressure_range'), 'pressure_range')
    out['migration_nm'] = _number(mapping.get('migration_nm'), 'migration_nm')
    if (not 0 <= lo <= hi or hi <= 0 or out['migration_nm'] < 0 or
            any(min(out[k]) < 0 or max(out[k]) == 0 for k in _TORQUES)):
        raise ValueError('Invalid brake pressure, torque or migration')
    limits, curves = zip(*_geometry(mapping))
    out.update(travel_range_m=list(limits), hub_rotation=[a.tolist() for a in curves])
    return out


def brake_settings(root):
    """Read VTF BrakeECU, tuning and hub geometry. Older XML can lack this group."""
    if (any(root.find('BrakeECU/Brake'+a+s) is None for a in _AXES for s in _TORQUES.values())
            or root.find('BrakeECU/BrakeMigrationTorqueAI') is None
            or any(root.find('F1Tuning/BrakePressure'+s) is None for s in ('Min', 'Max'))):
        return None
    if len(root.findall('BrakeECU')) != 1 or len(root.findall('F1Tuning')) != 1:
        raise ValueError('Duplicate BrakeECU or F1Tuning')
    axles = root.findall('SuspensionSystem/Suspension')
    if not axles:
        return None
    if len(axles) != 2 or {a.get('name') for a in axles} != set(_AXES):
        raise ValueError('Expected one Front and one Rear brake suspension')
    ordered = sorted(axles, key=lambda a: _AXES.index(a.get('name')))
    data = {k: [_scalar(root, 'BrakeECU/Brake'+a+suffix) for a in _AXES]
            for k, suffix in _TORQUES.items()}
    data.update(migration_nm=_scalar(root, 'BrakeECU/BrakeMigrationTorqueAI'),
                pressure_range=[_scalar(root, 'F1Tuning/BrakePressure'+s) for s in ('Min','Max')],
                travel_range_m=[[_scalar(a, s+'Height') for s in ('Min','Max')] for a in ordered],
                hub_rotation=[_curve(a, 'HeightToHubRotation') for a in ordered])
    return validate_brakes(data)


def resolve_brakes(db, package, level, brakes):
    """Apply the AI preset to VTF per-wheel torques before pedal and migration."""
    preset = _PRESETS.get(level.strip().lower()) if isinstance(level, str) else None
    if db is None or brakes is None or not preset:
        return None
    row = db.find('car_setup.presets', 'vehicle_package_setups', package)
    if not row:
        return None
    sliders = {db.get(p+'._metadata_'): p for p in db.rows('car_setup.sliders', 'slider')}
    if 'brake_bias' not in sliders and 'brake_pressure' not in sliders:
        return None

    def slider(field):
        path = sliders.get(field)
        if path is None:
            raise ValueError(f'Missing GVDB slider {field}')
        index = _index(db, f'{row}.ai.{preset}.{field}')
        steps = _index(db, path+'.steps')
        lo, hi = (_number(db.get(path+'.'+k), field, text=True) for k in ('min','max'))
        if not steps or index > steps or not 0 <= lo < hi <= 100:
            raise ValueError(f'Invalid GVDB brake slider or index for {field}')
        t = index / steps
        return t, int(np.float32(lo)+(np.float32(hi)-np.float32(lo))*np.float32(t))

    data = validate_brakes(brakes)
    bias, udp_bias = slider('brake_bias')
    fraction, udp_pressure = slider('brake_pressure')
    lo, hi = data['pressure_range']
    pressure = lo+(hi-lo)*fraction
    # Steam 0x144743196..0x144743289. At t=.5 both wheels use BrakeFront/Rear.
    end = data['backwards_nm' if bias <= .5 else 'forwards_nm']
    full = [pressure*(a+abs(2*bias-1)*(b-a)) for a,b in zip(data['nominal_nm'], end)]
    return dict(ai_preset=preset, udp_bias_pct=udp_bias, udp_pressure_pct=udp_pressure,
                full_nm=full, migration_nm=pressure*data['migration_nm'],
                travel_range_m=data['travel_range_m'], hub_rotation=data['hub_rotation'])


def brake_torques(config, b):
    """Return commanded friction torques (2, ...) for effective AI pedal b in [0,1].

    Handling 2025/26 with nominal efficiency, no handbrake, no asymmetric
    stability intervention. Engine braking and recuperation are separate.
    """
    if not isinstance(config, Mapping):
        raise ValueError('Expected resolved brake settings')
    f, r = _pair(config.get('full_nm'), 'full_nm')
    migration = _number(config.get('migration_nm'), 'migration_nm')
    pedal = _array(b, 'brake pedal')
    if min(f, r, migration) < 0 or np.any((pedal < 0) | (pedal > 1)):
        raise ValueError('Negative brake torque or pedal outside [0,1]')
    delta = (1-pedal)*migration
    return np.stack((pedal*np.maximum(0., f-delta), pedal*(r+delta)))


def hub_reaction(config, travel_m, torque_nm):
    """Return added upward chassis force (N) for rolling forward without lock.

    Travel has shape (2 axes, 2 sides, ...). Per-wheel torque matches this
    shape or has shape (2, ...) for equal left and right torques. A constant
    pair is also accepted. On a two-sample grid, (2, 2) is per axle and sample.
    Use (2, 2, 1) for constant individual wheel torques on that grid.
    This skips the near-lock angular momentum limit.
    """
    if not isinstance(config, Mapping):
        raise ValueError('Expected resolved brake settings')
    travel = _array(travel_m, 'suspension travel')
    torque = _array(torque_nm, 'brake torque')
    if travel.shape[:2] != (2, 2) or torque.shape[:1] != (2,) or np.any(torque < 0):
        raise ValueError('Expected four wheel travels and nonnegative brake torques')
    if torque.ndim == 1:
        torque = torque.reshape((2,)+(1,)*(travel.ndim-1))
    elif torque.shape == (2, 2) and travel.shape[2:] != (2,):
        torque = torque.reshape((2, 2)+(1,)*(travel.ndim-2))
    elif torque.ndim == travel.ndim-1:
        torque = torque[:, None, ...]
    if torque.ndim != travel.ndim:
        raise ValueError('Incompatible brake torque dimensions')
    torque = np.broadcast_to(torque, travel.shape)
    out = np.zeros_like(travel)
    for i, ((lo, hi), curve) in enumerate(_geometry(config)):
        if len(curve):
            # Steam 0x1446bbf20..0x1446bbfa4. Sample the curve 5 mm either side.
            x = np.clip(travel[i], lo+.005, hi-.005)
            slope = (np.interp(x+.005, *curve.T)-np.interp(x-.005, *curve.T))/.010
            out[i] = torque[i]*slope
    return out
