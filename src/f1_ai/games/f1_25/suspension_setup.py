"""VTF axle data and AI suspension settings from the F1 25 GVDB.

The same normalized slider drives two different ranges. UDP reports the
display scale. The physical setting uses the team's F1Tuning endpoints,
with the nominal VTF ride height at half travel of the height slider.
Neither value measures the instantaneous height of the moving vehicle.
"""
from collections.abc import Mapping
import math
import re

import numpy as np


_PRESETS = {'very_low': 'max_speed', 'low': 'med_speed', 'medium': 'balanced',
            'high': 'med_downforce', 'very_high': 'max_downforce'}
_AXES = ('front', 'rear')
_TUNING = {
    'spring_npm': ('SuspensionSpringConstant', 'suspension'),
    'third_spring_npm': ('SuspensionThirdSpring', 'suspension'),
    'antiroll_npm': ('SuspensionAntiRollBar', 'antiroll_bar'),
    'ride_height_m': ('RideHeight', 'suspension_height'),
}
_LIMITS = {
    'min_height_m': 'MinHeight', 'max_height_m': 'MaxHeight',
    'bump_stop_height_m': 'BumpStopHeight', 'bump_stop_initial_n': 'BumpStopInitialForce',
    'bump_stop_npm': 'BumpStopSpringConst', 'bump_stop_rising_npm2': 'BumpStopRisingSpring',
}
_CURVES = {
    'spring_ratio': 'HeightToSpringMotionRatio',
    'third_spring_ratio': 'HeightTo3rdSpringMotionRatio',
    'antiroll_ratio': 'HeightToAntiRollMotionRatio',
}
_STATIC = ('tyre_mass_kg', 'rest_length_nominal_m', 'ride_height_nominal_m', 'ride_height_offset_m')
_FUEL = {'fuel_com_y_m':'FuelTank/COMY', 'fuel_com_z_m':'FuelTank/COMZ'}
_PLANK = {f'{name.lower()}_{axis.lower()}_m':name+axis
          for name in ('Offset','Extent') for axis in 'XYZ'}


def _number(value, field, *, text=False):
    if isinstance(value, bool) or not (isinstance(value, (int, float)) or
                                       (text and isinstance(value, str))):
        raise ValueError(f'Invalid suspension field {field}')
    try:
        x = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f'Invalid suspension field {field}') from exc
    if not math.isfinite(x):
        raise ValueError(f'Non-finite suspension field {field}')
    return x


def _pair(values, field):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f'Expected a pair for suspension field {field}')
    return [_number(v, field) for v in values]


def _validate(data, *, ranges):
    result = {}
    for axis in _AXES:
        if not isinstance(data, Mapping) or not isinstance(data.get(axis), Mapping):
            raise ValueError(f'Missing {axis} suspension')
        src = data[axis]
        out = result[axis] = {k: _number(src.get(k), k) for k in _LIMITS}
        if 'local_y_m' in src:
            out['local_y_m'] = _number(src['local_y_m'], 'local_y_m')
        if 'tyre_max_compression_m' in src:
            limit = _number(src['tyre_max_compression_m'], 'tyre_max_compression_m')
            if limit <= 0.:
                raise ValueError(f'Invalid {axis} tyre compression limit')
            out['tyre_max_compression_m'] = limit
        low, high = out['min_height_m'], out['max_height_m']
        if low >= high or not low <= out['bump_stop_height_m'] <= high:
            raise ValueError(f'Invalid {axis} suspension travel or bump stop height')
        if min(out['bump_stop_initial_n'], out['bump_stop_npm'], out['bump_stop_rising_npm2']) < 0:
            raise ValueError(f'Negative {axis} bump stop parameter')
        for key in _CURVES:
            points = src.get(key)
            if not isinstance(points, (list, tuple)) or len(points) == 1:
                raise ValueError(f'Invalid {axis} {key} curve')
            curve = out[key] = [_pair(p, key) for p in points]
            if any(y <= 0 for x, y in curve) or any(a[0] >= b[0] for a, b in zip(curve, curve[1:])):
                raise ValueError(f'Invalid {axis} {key} motion ratio')
        for key in _TUNING:
            if ranges:
                name = key+'_range'
                lo, hi = out[name] = _pair(src.get(name), name)
            else:
                lo = hi = out[key] = _number(src.get(key), key)
            if lo > hi or lo < 0 or (key == 'spring_npm' and lo == 0):
                raise ValueError(f'Invalid {axis} {key}')
    if any(key in data for key in _FUEL):
        result.update({k:_number(data.get(k), k) for k in _FUEL})
    if 'plank' in data:
        plank = data['plank']
        if not isinstance(plank,Mapping):
            raise ValueError('Expected VTF plank geometry')
        result['plank'] = {k:_number(plank.get(k),k) for k in _PLANK}
        if any(result['plank']['extent_'+axis+'_m']<=0. for axis in 'xyz'):
            raise ValueError('Invalid VTF plank half extents')
    # Explicit force inputs can omit the entire static setup. A VTF profile
    # must keep it intact so its nominal height and rest limits survive JSON.
    if (ranges or 'handling_version' in data or 'aero_plane_m' in data
            or any(k in data[a] for a in _AXES for k in (*_STATIC, 'rest_length_m_range'))):
        version = data.get('handling_version')
        if not isinstance(version, str) or not re.fullmatch('handling20[0-9]{2}', version):
            raise ValueError('Invalid suspension handling version')
        result['handling_version'] = version
        result['aero_plane_m'] = _number(data.get('aero_plane_m'), 'aero_plane_m')
        if result['aero_plane_m'] <= 0:
            raise ValueError('Invalid VTF aero reference plane height')
        for axis in _AXES:
            src, out = data[axis], result[axis]
            out.update({k: _number(src.get(k), k) for k in _STATIC})
            lo, hi = out['rest_length_m_range'] = _pair(src.get('rest_length_m_range'), 'rest_length_m_range')
            if not 0 < lo < out['rest_length_nominal_m'] < hi:
                raise ValueError(f'Invalid {axis} suspension rest length interval')
            if out['tyre_mass_kg'] <= 0 or out['ride_height_nominal_m'] < 0:
                raise ValueError(f'Invalid {axis} tyre mass or nominal ride height')
            if ranges:
                lo, hi = out['ride_height_m_range']
                if not lo <= out['ride_height_nominal_m'] <= hi:
                    raise ValueError(f'Nominal {axis} ride height outside tuning range')
    return result


def validate_suspension(data):
    """Return a checked, JSON-safe copy, preserving absent legacy settings."""
    return None if data is None else _validate(data, ranges=True)


def validate_setup(setup):
    """Extract the two complete physical axles for force and roll calculations."""
    return _validate(setup, ranges=False)


def _value(node, tag):
    values = node.findall(tag)
    if len(values) != 1 or not values[0].get('value'):
        raise ValueError(f'Missing or duplicate suspension field {tag}')
    return values[0].get('value')


def _scalar(node, tag):
    return _number(_value(node, tag), tag, text=True)


def _curve(node, tag):
    nodes = node.findall(tag)
    if not nodes:
        return []  # Empty lookup uses a unit motion ratio in the native solver.
    points = nodes[0].findall('SplineElement')
    if len(nodes) != 1 or nodes[0].get('numVertices') != str(len(points)):
        raise ValueError(f'Invalid suspension curve {tag}')
    return [[_number(p.get(k), tag, text=True) for k in ('x', 'y')] for p in points]


def suspension_settings(root):
    """Read VTF ranges and individual axle limits. Old XML may omit this capability."""
    tags = {a.title()+tag+suffix for a in _AXES for tag, _ in _TUNING.values()
            for suffix in ('Min', 'Max')}
    tuning = root.findall('F1Tuning')
    if not any(n.tag in tags for t in tuning for n in t):
        return None
    axles = root.findall('SuspensionSystem/Suspension')
    if len(tuning) != 1 or len(axles) != 2 or {n.get('name') for n in axles} != {'Front', 'Rear'}:
        raise ValueError('Expected one F1Tuning and one Front and Rear suspension')
    data = dict(handling_version=_value(root, 'Chassis/HandlingVersion'),
                aero_plane_m=_scalar(root, 'F1Aero/AeroReferencePlaneHeight'))
    if any(root.find(tag) is not None for tag in _FUEL.values()):
        data.update({k:_scalar(root,tag) for k,tag in _FUEL.items()})
    # Base geometry only. Upgrades can contain a separate partial F1Plank.
    if root.find('F1Plank') is not None:
        if len(root.findall('F1Plank'))!=1:
            raise ValueError('Duplicate VTF plank')
        data['plank'] = {k:_scalar(root,'F1Plank/'+tag) for k,tag in _PLANK.items()}
    tyres = root.findall('SuspensionSystem/Tyre')
    for axle in axles:
        name = axle.get('name')
        tyre_type = _value(axle, 'TyreType')
        matches = [t for t in tyres if t.get('name') == tyre_type]
        if len(matches) != 1:
            raise ValueError(f'Missing or ambiguous {name} suspension tyre {tyre_type}')
        out = data[name.lower()] = {key: _scalar(axle, tag) for key, tag in _LIMITS.items()}
        if axle.find('LocalRestPositionY') is not None:
            out['local_y_m'] = _scalar(axle, 'LocalRestPositionY')
        if matches[0].find('MaxCompression') is not None:
            out['tyre_max_compression_m'] = _scalar(matches[0], 'MaxCompression')
        out.update({key: _curve(axle, tag) for key, tag in _CURVES.items()})
        out.update(tyre_mass_kg=_scalar(matches[0], 'Mass'),
                   rest_length_nominal_m=_scalar(axle, 'RestLength'),
                   ride_height_nominal_m=_scalar(axle, 'RideHeight'),
                   ride_height_offset_m=_scalar(axle, 'RideHeightOffset'),
                   rest_length_m_range=[_scalar(tuning[0], name+'SuspensionRestLength'+s)
                                        for s in ('Min', 'Max')])
        for key, (tag, _) in _TUNING.items():
            out[key+'_range'] = [_scalar(tuning[0], name+tag+s) for s in ('Min', 'Max')]
    return validate_suspension(data)


def _index(db, path):
    item = db.tagged(path)
    if item is None or item[0] != 0 or not re.fullmatch('[0-9]{1,10}', str(item[1])):
        raise ValueError(f'Expected a nonnegative GVDB integer at {path}')
    value = int(item[1])
    if value > 0x7fffffff:
        raise ValueError(f'GVDB integer outside signed range at {path}')
    return value


def resolve_setup(db, package, level, suspension, *, diagnostic=False):
    """Resolve one named AI preset. Missing sources or manual wings carry no preset.

    Steam v1.27 divides setup indices by slider.steps (0x140c12ae7 ff.).
    The UDP writer uses the same fractions with slider.min/max, then truncates
    to integers (0x142d019a8 ff.). Rear F1 2026 has different VTF endpoints.
    Raw settings validation stays strict. For the report, replay the native
    rear height saturation and keep evidence of the original out-of-range index.
    """
    preset = _PRESETS.get(level.strip().lower()) if isinstance(level, str) else None
    if db is None or suspension is None or not preset:
        return None
    row = db.find('car_setup.presets', 'vehicle_package_setups', package)
    if not row:
        return None
    sliders = {db.get(p+'._metadata_'): p for p in db.rows('car_setup.sliders', 'slider')}
    if not sliders:
        return None
    result = validate_suspension(suspension)
    result['ai_preset'] = preset
    for axis in _AXES:
        axle = result[axis]
        indices, udp, fractions = {}, {}, {}
        for name in ('suspension', 'antiroll_bar', 'suspension_height'):
            field = axis+'_'+name
            slider = sliders.get(field)
            if slider is None:
                raise ValueError(f'Missing GVDB slider {field}')
            steps = _index(db, slider+'.steps')
            index = indices[name] = _index(db, f'{row}.ai.{preset}.{field}')
            lo, hi = (_number(db.get(slider+'.'+k), field, text=True) for k in ('min', 'max'))
            if not steps or not 0 <= lo < hi <= 255:
                raise ValueError(f'Invalid GVDB slider or index for {field}')
            if index > steps:
                if not diagnostic or field != 'rear_suspension_height':
                    raise ValueError(f'Invalid GVDB slider or index for {field}')
                # Steam 0x140c12c73..95 (tuning) and 0x142d01c45..70 (UDP).
                # The stock Story 2024 med_downforce preset supplies 23/20.
                result['rear_height_clamp'] = dict(index=index,steps=steps,applied=steps)
                index = steps
            fraction = fractions[name] = index / steps
            udp[name] = int(np.float32(lo) + (np.float32(hi)-np.float32(lo))*np.float32(fraction))
        for key, (_, name) in _TUNING.items():
            lo, hi = axle.pop(key+'_range')
            t = fractions[name]
            if key == 'ride_height_m':
                # Steam 0x154bc4dd0 and 0x154bcd910. The interpolation
                # crosses the declared nominal value even for asymmetric VTFs.
                nominal = axle['ride_height_nominal_m']
                if t <= .5:
                    hi, t = nominal, 2.*t
                else:
                    lo, t = nominal, 2.*(t-.5)
            axle[key] = lo + (hi-lo)*t
        axle.update(indices=indices, udp=udp)
    return result
