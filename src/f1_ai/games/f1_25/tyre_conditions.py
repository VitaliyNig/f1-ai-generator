"""Read-only tyre diagnostics for F1 25. Never infer lap temperatures from weather or grip."""
import math
import xml.etree.ElementTree as ET

import numpy as np


from .suspension_setup import _PRESETS, _index
_GRADES = {'C1':'HAR', 'C2':'MED', 'C3':'SOF', 'C4':'SUP', 'C5':'USO', 'C6':'HSO',
           'F2_Hard':'HAR', 'F2_Medium':'MED', 'F2_Soft':'SOF', 'F2_SuperSoft':'SUP',
           'Intermediate':'INT', 'Wet':'WET'}
_PACKAGES = {s+'_vehicle_package' for s in ('f1_2025','f1_2026','f2_2024','f2_2025','f2_2026')}
# These have their own VTF, AI presets and VCMPD, but no matching
# TrackDataSet in the retail database. Do not borrow a season allocation.
SPECIAL_PACKAGES = frozenset(('f1_2024_story_vehicle_package','f1_2025_story_vehicle_package',
                              'f1_2025_world_vehicle_package'))
_DRY_CODES = ('HAR','MED','SOF','SUP','USO','HSO')


def _number(value):
    if value is None or isinstance(value, bool):
        raise ValueError(f'Invalid tyre condition {value!r}')
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f'Non-finite tyre condition {value!r}')
    return x


def pressure_settings(root):
    """Extract PSI setup ranges from VTF. These are not VCMPD interpolation endpoints."""
    tuning = root.find('F1Tuning')
    if tuning is None:
        return None
    settings = {}
    for axis in ('front', 'rear'):
        nodes = [tuning.find(axis.title()+'TyrePressure'+s) for s in ('Min','Max')]
        if any(n is None or n.get('value') is None for n in nodes):
            return None
        lo, hi = (_number(n.attrib['value']) for n in nodes)
        if not 0 < lo < hi:
            raise ValueError(f'Invalid VTF {axis} tyre pressure range')
        settings[axis] = [lo, hi]
    return settings


def _curve(temp, key):
    node = temp.find(key)
    if node is None:
        raise ValueError(f'Missing VCMPD {key} temperature curve')
    points = [(_number(p.attrib['x'])-273.15, _number(p.attrib['y']))
              for p in node.findall('SplineElement')]
    if (len(points) < 2 or len(points) != int(node.attrib['numVertices'])
            or any(a[0] >= b[0] for a,b in zip(points, points[1:]))):
        raise ValueError(f'Invalid VCMPD {key} temperature curve')
    return tuple(zip(*points))


def compound_path(game_dir, package):
    """Share the exact package lookup with the editor's preparation checks."""
    if not game_dir or (package not in _PACKAGES and package not in SPECIAL_PACKAGES):
        return None
    from .dynamics import game_asset_root
    return game_asset_root(game_dir)/package/'tyrecompounds'/'tyrecompounds.erp'


def lateral_table(compound):
    """Pressure endpoints of the MNC lateral response, with load in N per tyre."""
    model = compound.find('.//ModelType')
    if model is None or model.get('value') != 'MNC':
        raise ValueError(f'Expected an MNC tyre, got {compound.get("name")}')
    keys = ('Load', 'PeakMin', 'PeakMax', 'DownSlope', 'UpSlope', 'Shape')
    table = tuple(tuple(_number(p.get(k)) for k in keys)
                  for p in compound.findall('.//LateralLoad'))
    if (len(table) < 2 or table[0][0] != 0.
            or any(a[0] >= b[0] for a, b in zip(table, table[1:]))
            or any(min(row[1:5]) <= 0. or row[5] > 1. for row in table)):
        raise ValueError(f'Invalid MNC lateral response in {compound.get("name")}')
    return table


def load_compounds(game_dir, package, *, include_lateral=False, reader=None):
    """Load one package once per strategy job, keyed by VCMPD compound and axle, e.g. MEDF."""
    path = compound_path(game_dir,package)
    if path is None or not path.is_file():
        return None
    if reader is None:
        from .formats import read_erp_selected as reader
    records = reader(path, lambda name,kind: name.endswith('.vcmpd'))
    if not records:
        return None
    record, = records.values()
    root = ET.fromstring(record['data'][0])
    for node in root.iter():
        node.tag = node.tag.split('}')[-1]
    result = {}
    for node in root.findall('Compound'):
        name = node.attrib['name']
        key = name[-4:]
        temp, pressure = node.find('Temperature'), node.find('Pressure')
        if temp is None or pressure is None:
            raise ValueError(f'Missing VCMPD pressure or temperature data in {name}')
        release = temp.find('PitReleaseTemperature')
        kelvin = _number(release.get('value')) if release is not None else None
        p = {item.tag:_number(item.get('value')) for item in pressure}
        required = ('Pressure','WearRate','SpringConstant','SpringDamping','RollingResistance')
        if any(k+s not in p for k in required for s in ('Min','Max')):
            raise ValueError(f'Missing VCMPD pressure limits in {name}')
        if key in result or not 0 < p['PressureMin'] < p['PressureMax']:
            raise ValueError(f'Invalid or ambiguous VCMPD compound {name}')
        result[key] = dict(name=name, pressure=p, surface=_curve(temp,'TemperatureGrip'),
                           carcass=_curve(temp,'TemperatureGripCarcas'),
                           pit_release_c=kelvin-273.15 if kelvin and kelvin > 0 else None)
        if include_lateral:
            result[key]['lateral'] = lateral_table(node)
    return result or None


def _pressure_values(p,pressure_psi,fields):
    psi = _number(pressure_psi)
    if psi <= 0:
        raise ValueError('Tyre pressure must be positive in PSI')
    t = min(1.,max(0.,(psi-p['PressureMin'])/(p['PressureMax']-p['PressureMin'])))
    out = dict(pressure_psi=psi)
    for key in fields:
        lo,hi = p[key+'Min'],p[key+'Max']
        out[key] = lo+(hi-lo)*t
    return out


def condition_at(compound, *, pressure_psi=None, surface_c=None, carcass_c=None):
    """Evaluate explicit wheel conditions. The product assumes both grip tables enabled.

    No estimate of contact-patch temperature, optimum temperature, thermal wear
    or final vehicle grip. Pressure uses the AI setting without player heating.
    """
    out = {}
    if pressure_psi is not None:
        out = _pressure_values(compound['pressure'],pressure_psi,
                               ('WearRate','SpringConstant','SpringDamping','RollingResistance'))
    for part,c in (('surface', surface_c), ('carcass', carcass_c)):
        if c is not None:
            c = _number(c)
            if c <= -273.15:
                raise ValueError('Invalid tyre temperature in Celsius')
            out[part+'_factor'] = float(np.interp(c, *compound[part]))
    if surface_c is not None and carcass_c is not None:
        out['thermal_grip_multiplier'] = out['surface_factor']*out['carcass_factor']
    return out


def temperature_references(compound):
    """Compound reset targets in °C, independent of pit release or measured heat.

    Steam 0x154b5eff0..f0ed uses the first and last maximum abscissae
    separately for the carcass and surface. The two targets can differ.
    """
    out = {}
    for part in ('surface','carcass'):
        x,y = compound[part]
        peak = max(y)
        at_peak = [c for c,g in zip(x,y) if g==peak]
        out[part+'_target_c'] = .5*(at_peak[0]+at_peak[-1])
    return out


def _pressures(database, car, preset):
    """Use the four AI setup indices applied by tuning, also on a compound reset.

    The adjacent inter/wet slider sets are separately stored. Neither the
    observed setup path nor the compound setter selects them for the AI.
    """
    ranges = getattr(car, 'tyre_pressure', None)
    if not (database and ranges and preset):
        return {}
    row = database.find('car_setup.presets', 'vehicle_package_setups', car.package)
    if not row:
        return {}
    rows = database.rows('car_setup.sliders','slider') if hasattr(database,'rows') else ()
    sliders = {database.get(p+'._metadata_'):p for p in rows}

    def integer(path):
        if hasattr(database,'tagged'):
            return _index(database,path)
        value = _number(database.get(path))
        if not value.is_integer():
            raise ValueError(f'Expected an integer at {path}')
        return int(value)
    result = {}
    for axis in ('front', 'rear'):
        if axis not in ranges:
            continue
        lo,hi = map(_number, ranges[axis])
        if not 0 < lo < hi:
            raise ValueError(f'Invalid VTF {axis} tyre pressure range')
        for side in ('left','right'):
            wheel = axis+'_'+side
            field = wheel+'_tyre_pressure'
            path = f'{row}.ai.{preset}.{field}'
            if database.get(path) is None:
                continue
            # Steam 0x140c13720..138aa uses the GVDB step count and the
            # VTF range. Legacy table subsets lack the slider definitions.
            slider = sliders.get(field)
            steps = integer(slider+'.steps') if slider else (hi-lo)*10.
            step = integer(path)
            if steps <= 0:
                raise ValueError(f'Invalid GVDB {wheel} pressure steps')
            if not 0 <= step <= steps+1e-8:
                raise ValueError(f'AI {wheel} pressure index outside VTF range')
            result[wheel] = lo+(step/10. if steps==(hi-lo)*10. else (hi-lo)*step/steps)
    return result


def _shared_dry(compounds,psi):
    """Return only mechanical properties invariant across every possible dry pair.

    Check both endpoints of all three ranges, including the pressure axis
    and the constants used for the static reset. Equal interpolated stiffness
    at the current pressure is insufficient. New or missing grades are ambiguous.
    """
    dry = {code+s for code in _DRY_CODES for s in ('F','R')}
    if set(compounds)-{'INTF','INTR','WETF','WETR'} != dry:
        return None
    fields = [k+s for k in ('Pressure','SpringConstant','SpringDamping') for s in ('Min','Max')]
    shared = {}
    for axle,suffix in (('front','F'),('rear','R')):
        curves = {tuple(c['pressure'][k] for k in fields) for name,c in compounds.items()
                  if name in dry and name.endswith(suffix)}
        if len(curves)!=1:
            return None
        limits = dict(zip(fields,curves.pop()))
        a = shared[axle] = dict(pressure=limits)
        for side in ('left','right'):
            value = psi.get(axle+'_'+side)
            if value is not None:
                # The same interpolation as condition_at, restricted to
                # known properties. No surrogate grade or wear parameters.
                a[side] = _pressure_values(limits,value,('SpringConstant','SpringDamping'))
    return shared


def condition_report(compounds, database, car, level, allocations):
    """Reference data only. Pit evaluation is an equal-temperature scenario, not telemetry."""
    if not compounds:
        return {}
    preset = _PRESETS.get(level.strip().lower()) if isinstance(level,str) else None
    psi = _pressures(database, car, preset)
    labels = {k:(v or {}).get('value') for k,v in (allocations or {}).items()}
    labels.update(Intermediate='Intermediate', Wet='Wet')
    report = {}
    for relative,grade in labels.items():
        code = _GRADES.get(grade)
        if not code or not all(code+s in compounds for s in ('F','R')):
            continue
        entry = report[relative] = dict(grade=grade)
        for axle in ('front','rear'):
            table = compounds[code+axle[0].upper()]
            ref = table['pit_release_c']
            item = entry[axle] = dict(compound=table['name'], pit_release_c=ref,
                                      **temperature_references(table))
            for part in ('surface','carcass'):
                x,_ = table[part]
                item[part+'_table_c'] = [x[0],x[-1]]
            if ref is not None:
                pit = condition_at(table,surface_c=ref,carcass_c=ref)
                item['pit_equal_temperature_grip_multiplier'] = pit['thermal_grip_multiplier']
            for side in ('left','right'):
                p = psi.get(axle+'_'+side)
                if p is not None:
                    item[side] = condition_at(table,pressure_psi=p)
    result = dict(ai_preset=preset,compounds=report)
    if not allocations and getattr(car,'package',None) in SPECIAL_PACKAGES:
        shared = _shared_dry(compounds,psi)
        if shared:
            result['shared_dry'] = shared
    return result
