"""Checked native base-car characteristics; never substitute FIA/UDP values.

R&D modifiers remain explicit declarations, not silently applied to a VP axis.
This describes game settings, not an independent engine/thermal simulation.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .wheel_loads import geometry_settings
from .tyre_conditions import pressure_settings
from .suspension_setup import suspension_settings
from .suspension_axis import axis_settings
from .brake_setup import brake_settings

NATIVE_ERS_NAMES = {0: 'none', 1: 'medium', 2: 'overtake', 3: 'hotlap'}

# Front/rear brake torques, MGU-K torque (Nm), front/rear tyre radii (m).
# Used per missing field by both the XML reader and synthetic profiles.
DEFAULT_BRAKES_BY_GROUP = {
    'f1_2025': (3105.0, 2295.0, 200.0, 0.360, 0.360),
    'f1_2026': (3035.0, 2065.0, 500.0, 0.351, 0.354),
    'f2_2024': (2340.0, 1560.0, 0.0, 0.353, 0.353),
    'f2_2025': (2340.0, 1560.0, 0.0, 0.353, 0.353),
    'f2_2026': (2340.0, 1560.0, 0.0, 0.353, 0.353),
}


def _validate_ers_declaration(root):
    if root.tag != 'VTF':
        raise ValueError('Expected native vehicle VTF')
    systems = root.findall('EnergyRecoverySystem')
    if len(systems) != 1:
        raise ValueError('Missing/ambiguous base ERS declaration')
    system = systems[0]
    modes = system.findall('Mode')
    if system.get('numModeTypes') != '4' or len(modes) != 4:
        raise ValueError('Unobserved native ERS mode count')
    result = {}
    for mode in modes:
        key, names = mode.get('name'), mode.findall('Name')
        if key not in ('0', '1', '2', '3') or int(key) in result or len(names) != 1:
            raise ValueError('Invalid/duplicate native mode key or name')
        name = names[0].get('value')
        if name not in ('None', 'Medium', 'Overtake', 'Hotlap'):
            raise ValueError('Unknown native ERS name')
        result[int(key)] = name.lower()
    if result != NATIVE_ERS_NAMES:
        raise ValueError('Native VTF mapping changed; do not fall back to UDP')
    return result

GEARS = ('First', 'Second', 'Third', 'Fourth', 'Fifth', 'Sixth', 'Seventh', 'Eighth')
GEAR_RATIOS = ('1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th')
REQUIRED_AERO_SCALARS = (
    'BodyDragCoeffMin',
    'BodyDragCoeffMax',
    'FrontCoeffLiftMultiplier',
    'RearCoeffLiftMultiplier',
    'NumFrontWingSettings',
    'NumRearWingSettings',
    'FrontWingCoL0',
    'FrontWingCoL1',
    'FrontWingCoL2',
    'FrontWingCoD0',
    'FrontWingCoD1',
    'FrontWingCoD2',
    'RearWingCoL0',
    'RearWingCoL1',
    'RearWingCoL2',
    'RearWingCoD0',
    'RearWingCoD1',
    'RearWingCoD2',
    'm_aero_wing_front_drag',
    'm_aero_wing_front_force',
    'm_aero_wing_rear_drag',
    'm_aero_wing_rear_force',
)


def scalar(root, path):
    elements = root.findall(path)
    if len(elements) != 1:
        raise ValueError('Missing/ambiguous native vehicle setting: '+path)
    value = float(elements[0].get('value'))
    if not np.isfinite(value):
        raise ValueError('Nonfinite vehicle setting: '+path)
    return value


def spline(root, path):
    elements = root.findall(path)
    if len(elements) != 1:
        raise ValueError('Missing/ambiguous native spline: '+path)
    element = elements[0]
    points = [[float(p.get('x')), float(p.get('y'))] for p in element.findall('SplineElement')]
    a = np.asarray(points)
    if (len(points) != int(element.get('numVertices')) or len(points) < 2
            or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0)):
        raise ValueError('Invalid base native spline: '+path)
    return points


def aero_scalars(root_or_aero):
    """Extract and validate numeric Car_F1Aero_OnReset scalars from VTF XML or aero dict."""
    if isinstance(root_or_aero, dict):
        raw = root_or_aero
    else:
        aero_el = root_or_aero if root_or_aero.tag == 'F1Aero' else root_or_aero.find('F1Aero')
        if aero_el is None:
            raise ValueError('Missing F1Aero block in native VTF')
        raw = {e.tag: e.get('value') for e in aero_el if not len(e)}
    parsed = {}
    for key in REQUIRED_AERO_SCALARS:
        if key not in raw or raw[key] is None:
            raise ValueError('Missing native F1Aero scalar: ' + key)
        val = float(raw[key])
        if not np.isfinite(val):
            raise ValueError('Nonfinite native F1Aero scalar: ' + key)
        parsed[key] = val
    for key, val in raw.items():
        if key in parsed or val in (None, 'true', 'false'):
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fval):
            parsed[key] = fval
    if parsed['BodyDragCoeffMin'] <= 0 or parsed['BodyDragCoeffMax'] < parsed['BodyDragCoeffMin']:
        raise ValueError('Invalid native BodyDragCoeff bounds')
    if parsed['FrontCoeffLiftMultiplier'] <= 0 or parsed['RearCoeffLiftMultiplier'] <= 0:
        raise ValueError('Invalid native CoeffLiftMultiplier')
    if parsed['NumFrontWingSettings'] < 1 or parsed['NumRearWingSettings'] < 1:
        raise ValueError('Invalid native wing settings count')
    return parsed


def ride_height_lift_splines(root):
    """Extract Front/RearCoeffLiftVsRideHeight splines (with fallback keys per car.md)."""
    aero_el = root if root.tag == 'F1Aero' else root.find('F1Aero')
    if aero_el is None:
        raise ValueError('Missing F1Aero block in native VTF')
    out = {}
    for side, primary, fallback in (
        ('front', 'FrontCoeffLiftVsRideHeight', 'FrontForceRideHeightMultiplier'),
        ('rear', 'RearCoeffLiftVsRideHeight', 'RearForceRideHeightMultiplier'),
    ):
        tag = primary if aero_el.find(primary) is not None else fallback
        out[side] = spline(aero_el, tag)
    return out


def _ride_aero(root):
    """Signed axle height difference in metres, independent of the height lookup."""
    tags = {side: f'F1Aero/{side.title()}CoeffLiftVsChassisRake' for side in ('front', 'rear')}
    if not any(root.find(path) is not None for path in tags.values()):
        return None
    return {side: spline(root, path) for side, path in tags.items()}


def gearbox_ratios(root):
    """Return (final_drive, active_forward_gear_ratios) for 8-speed F1 or 6-speed F2 VTF."""
    final_drive = scalar(root, 'GearBox/FinalDriveRatio')
    if final_drive <= 0:
        raise ValueError('Invalid FinalDriveRatio')
    ratios = []
    for g in GEAR_RATIOS:
        el = root.find('GearBox/GearRatio' + g)
        if el is None:
            continue
        val = float(el.get('value'))
        if not np.isfinite(val) or val < 0:
            raise ValueError('Invalid GearRatio' + g)
        if val > 0:
            ratios.append(val)
    if len(ratios) < 5:
        raise ValueError('Insufficient forward gear ratios in VTF')
    return final_drive, ratios


def upshift_settings(root):
    """AI automatic upshift data, or None when a legacy VTF omits it.

    Steam 1.27 (0x46a9229, 0x14b27520) scales the shaft speed at the highest
    knot of RevsPowerSpline by GearUpSpeedMultiple of the current gear.
    GearUpPeakMaxFraction moves this reference, zero in every shipped VTF.
    """
    box = root.find('GearBox')
    up = [float(e.get('value')) for e in box if e.tag.startswith('GearUpSpeedMultiple')]
    inertia, cut = root.find('Engine/Inertia'), box.find('TimeOffThrottleGearUp')
    fraction = box.find('GearUpPeakMaxFraction')
    if not up or inertia is None or cut is None or fraction is None or float(fraction.get('value')) != 0.:
        return None
    values = dict(multiples=up, engine_inertia_kgm2=float(inertia.get('value')), cut_s=float(cut.get('value')))
    if (not np.isfinite([*up, *list(values.values())[1:]]).all() or min(up) <= 0.
            or values['engine_inertia_kgm2'] < 0. or not 0. <= values['cut_s'] < 1.):
        raise ValueError('Invalid native upshift settings')
    return values


def _opt_scalar(parent, path, default):
    if parent is None:
        return float(default)
    el = parent.find(path)
    if el is None or el.get('value') is None:
        return float(default)
    try:
        val = float(el.get('value'))
    except (TypeError, ValueError):
        return float(default)
    return val if np.isfinite(val) else float(default)


def tyre_radii(root, defaults=DEFAULT_BRAKES_BY_GROUP['f1_2025']):
    """Extract (front_radius_m, rear_radius_m) from VTF SuspensionSystem/Tyre (car.md#suspension)."""
    front = rear = None
    for tyre in root.findall('SuspensionSystem/Tyre'):
        name = str(tyre.get('name', '')).strip().lower()
        rad = _opt_scalar(tyre, 'TyreRadius', 0.0)
        if rad <= 0.1 or rad > 1.0:
            continue
        if 'front' in name:
            front = rad
        elif 'rear' in name:
            rear = rad
    return (front if front is not None else defaults[3], rear if rear is not None else defaults[4])


def brake_ecu_scalars(root, defaults=DEFAULT_BRAKES_BY_GROUP['f1_2025']):
    """Extract Car_Read_BrakeECU (0x1446752f0) torque & AI scalars from VTF BrakeECU."""
    be = root.find('BrakeECU')
    return dict(
        BrakeFront=_opt_scalar(be, 'BrakeFront', defaults[0]),
        BrakeRear=_opt_scalar(be, 'BrakeRear', defaults[1]),
        BrakeFrontBackwards=_opt_scalar(be, 'BrakeFrontBackwards', 2190.0),
        BrakeRearBackwards=_opt_scalar(be, 'BrakeRearBackwards', 2960.0),
        BrakeFrontForwards=_opt_scalar(be, 'BrakeFrontForwards', 3345.0),
        BrakeRearForwards=_opt_scalar(be, 'BrakeRearForwards', 2005.0),
        BrakePressure=_opt_scalar(be, 'BrakePressure', 0.9),
        BrakeMigrationTorque=_opt_scalar(be, 'BrakeMigrationTorque', 250.0),
        BrakeMigrationTorqueAI=_opt_scalar(be, 'BrakeMigrationTorqueAI', 450.0),
    )


def tyre_downslope_scalars(root):
    """Extract Car_Tyre_GripScale (0x1446b7240) wet/speed downslope scalars from SuspensionSystem/Tyre."""
    tyre = root.find('SuspensionSystem/Tyre')
    return dict(
        WetnessDownslopeFactor=_opt_scalar(tyre, 'WetnessDownslopeFactor', 0.1),
        WetnessDownslopeFactorAI=_opt_scalar(tyre, 'WetnessDownslopeFactorAI', _opt_scalar(tyre, 'WetnessDownslopeFactor', 0.1)),
        SpeedDownslopeFactor=_opt_scalar(tyre, 'SpeedDownslopeFactor', 0.1),
        SpeedDownslopeFactorAI=_opt_scalar(tyre, 'SpeedDownslopeFactorAI', _opt_scalar(tyre, 'SpeedDownslopeFactor', 0.1)),
        SpeedDownslopeRotRate=_opt_scalar(tyre, 'SpeedDownslopeRotRate', 149.0),
        DownslopeScaleMinimum=_opt_scalar(tyre, 'DownslopeScaleMinimum', 0.75),
    )


def fuel_tank_model(root):
    """Extract Car_FuelTank_StepBurn (0x14468edb0, car.md#fuel-tank) BSFC fields from VTF FuelTank."""
    ft = root.find('FuelTank')
    return dict(
        FuelBsfcMin=_opt_scalar(ft, 'FuelBsfcMin', 4.75e-5),
        FuelBsfcMax=_opt_scalar(ft, 'FuelBsfcMax', 4.83e-5),
        FuelOptimalRevs=_opt_scalar(ft, 'FuelOptimalRevs', 1250.0),
        FuelOptimalTorque=_opt_scalar(ft, 'FuelOptimalTorque', 500.0),
        FuelRevsLinear=_opt_scalar(ft, 'FuelRevsLinear', 0.019),
        FuelTorqueLinear=_opt_scalar(ft, 'FuelTorqueLinear', 0.056),
        FuelCapacity=_opt_scalar(ft, 'FuelCapacity', 110.0),
    )


def _limiter_settings(root):
    limiter = scalar(root, 'Engine/LimiterRotationRate')
    max_limiter_factor = scalar(root, 'Engine/MaxLimiterRateFactor')
    revs_scale = scalar(root, 'FuelECU/FuelRevsScaleStandard')
    if limiter <= 0.0 or max_limiter_factor < 1.0 or revs_scale <= 0.0:
        raise ValueError('Invalid native engine limiter or standard revs scale')
    return limiter, max_limiter_factor


def _handling_version(root):
    rows = root.findall('Chassis/HandlingVersion')
    if len(rows) != 1 or rows[0].get('value') not in ('handling2025', 'handling2026'):
        raise ValueError('Missing, ambiguous or unknown native HandlingVersion')
    return rows[0].get('value')


def f2_settings(xml, expected_group=None):
    """Validated native VTF reader for Formula 2 (no physical ERS; full F1Aero + 6-speed GearBox)."""
    root = ET.fromstring(xml)
    if root.tag != 'VTF' or root.findall('EnergyRecoverySystem'):
        raise ValueError('Unexpected F2 physical ERS declaration')
    handling = _handling_version(root)
    group = root.find('Chassis/TyrePhysicsGroup').get('value')
    if expected_group is not None and group != expected_group:
        raise ValueError('Wrong F2 tyre physics identity')
    mass, capacity = scalar(root, 'Chassis/Mass'), scalar(root, 'FuelTank/FuelCapacity')
    power = spline(root, 'Engine/RevsPowerSpline')
    if min(mass, capacity) <= 0 or np.any(np.asarray(power)[:, 1] < 0):
        raise ValueError('Invalid F2 native powertrain limits')
    limiter, max_limiter_factor = _limiter_settings(root)
    final_drive, ratios = gearbox_ratios(root)
    defaults = DEFAULT_BRAKES_BY_GROUP.get(group, DEFAULT_BRAKES_BY_GROUP['f2_2025'])
    r_front, r_rear = tyre_radii(root, defaults)
    brake_ecu = brake_ecu_scalars(root, defaults)
    downslope = tyre_downslope_scalars(root)
    ft_model = fuel_tank_model(root)
    ecu_el = root.find('FuelECU')
    ecu = {e.tag: float(e.get('value')) for e in ecu_el} if ecu_el is not None else {}
    aero_el = root.find('F1Aero')
    aero_scalars(root)  # explicit ValueError when the F1Aero block is missing
    year = int(group.split('_')[1]) if '_' in group and group.split('_')[1].isdigit() else 2025
    return dict(
        year=year,
        base_mass_kg=mass,
        fuel_capacity_kg=capacity,
        storage_capacity_j=0.,
        common_ERS={},
        modes={},
        ers_applicable=False,
        tyre_physics_group=group,
        handling_version=handling,
        ICE_power_spline=power,
        limiter_rotation_rate=limiter,
        max_limiter_rate_factor=max_limiter_factor,
        peak_base_ICE_power_w=max(p[1] for p in power),
        fuel_ECU=ecu,
        fuel_tank=ft_model,
        fuel_bsfc=[ft_model['FuelBsfcMin'], ft_model['FuelBsfcMax']],
        final_drive=final_drive,
        gear_ratios=ratios,
        upshift=upshift_settings(root),
        tyre_radius_front_m=r_front,
        tyre_radius_rear_m=r_rear,
        brake_ECU=brake_ecu,
        tyre_downslope=downslope,
        aero={e.tag: e.get('value') for e in aero_el if not len(e)},
        ride_height_lift_splines=ride_height_lift_splines(root),
        ride_aero=_ride_aero(root),
        wheel_geometry=geometry_settings(root),
        suspension=suspension_settings(root),
        suspension_axis=axis_settings(root),
        brake_setup=brake_settings(root),
        tyre_pressure=pressure_settings(root),
        upgrades_applied=False,
    )


def coast_braking_settings(root):
    """Optional VTF data needed to evaluate a closed-throttle recovery interval."""
    cut = 'Engine/RevsEngineBrakingSpline'
    minimum = 'Engine/MaxEngineBrakingTorqueEngagedClutch'
    low, high = 'F1Tuning/EngineBrakingMin', 'F1Tuning/EngineBrakingMax'
    harvest = 'EnergyRecoverySystem/Common/SpeedHarvestSpline'
    if any(root.find(k) is None for k in (cut, minimum, low, high, harvest)):
        return None
    curve, speed = spline(root, cut), spline(root, harvest)
    limit, start, end = scalar(root, minimum), scalar(root, low), scalar(root, high)
    if (limit < 0. or not 0. <= start <= end <= 1. or any(x < 0. or y < 0. for x, y in curve)
            or any(x < 0. or not 0. <= y <= 1. for x, y in speed)):
        raise ValueError('Invalid native coast torque or harvest curve')
    return dict(torque_nm=curve, minimum_nm=limit, setup_range=[start,end], harvest=speed)


def ers_track_settings(root):
    """Keep track-specific ERS changes separate from the shared VTF defaults."""
    tracks = {}
    for row in root.findall('EnergyRecoverySystem/TrackSettings'):
        labels = row.findall('Track')
        code = labels[0].get('value') if len(labels) == 1 else None
        if not code or code in tracks:
            raise ValueError('Missing or duplicate ERS TrackSettings track')
        values = {}
        for field in ('MediumDeployFactor', 'HotLapDeployFactor', 'PowerReductionRateLimit',
                      'MediumDerateFactor', 'HotLapDerateFactor', 'HarvestTorqueFactor',
                      'HarvestLimitMGUK', 'HarvestLimitQualifyingMGUK'):
            if row.find(field) is not None:
                values[field] = scalar(row, field)
        for field in ('SpeedDeploySpline', 'SpeedDeployOverrideSpline'):
            if row.find(field) is not None:
                points = spline(row, field)
                if any(x < 0 or not 0 <= y <= 1 for x, y in points):
                    raise ValueError(f'Invalid ERS curve for {code}: {field}')
                values[field] = points
        tracks[code] = values
    return tracks


def settings(xml):
    root = ET.fromstring(xml)
    _validate_ers_declaration(root)
    handling = _handling_version(root)
    year = 2026 if handling == 'handling2026' else 2025
    power = spline(root, 'Engine/RevsPowerSpline')
    limiter, max_limiter_factor = _limiter_settings(root)
    common = root.find('EnergyRecoverySystem/Common')
    override = common.findall('OverrideModeAvailable')
    if len(override) > 1 or (override and override[0].get('value') not in ('true', 'false')):
        raise ValueError('Invalid native ERS OverrideModeAvailable')
    common_scalars = {e.tag: float(e.get('value')) for e in common
                      if not len(e) and e.get('value') not in ('true', 'false')}
    if not np.isfinite(list(common_scalars.values())).all():
        raise ValueError('Nonfinite native ERS setting')
    modes = {}
    for mode in root.findall('EnergyRecoverySystem/Mode'):
        key = int(mode.get('name'))
        modifiers = [scalar(mode, gear+'GearModifier') for gear in GEARS]
        if np.any(np.asarray(modifiers) < 0):
            raise ValueError('Negative native mode power modifier')
        modes[key] = dict(name=NATIVE_ERS_NAMES[key], gear_modifiers=modifiers,
            nominal_gear_power_w=(np.asarray(modifiers)*common_scalars['MaxDeployPower']).tolist(),
            derate_start_speed=scalar(mode, 'DerateStartSpeed') if mode.find('DerateStartSpeed') is not None else None)
    mass, capacity = scalar(root, 'Chassis/Mass'), scalar(root, 'FuelTank/FuelCapacity')
    storage, maximum = common_scalars['EnergyStoreCapacity'], common_scalars['MaxDeployPower']
    if min(mass, capacity, storage, maximum) <= 0 or np.any(np.asarray(power)[:, 1] < 0):
        raise ValueError('Invalid native base powertrain limits')
    ecu = {e.tag: float(e.get('value')) for e in root.find('FuelECU')}
    defaults = DEFAULT_BRAKES_BY_GROUP[f'f1_{year}']
    r_front, r_rear = tyre_radii(root, defaults)
    brake_ecu = brake_ecu_scalars(root, defaults)
    downslope = tyre_downslope_scalars(root)
    ft_model = fuel_tank_model(root)
    # These are native base settings. Upgrades may replace/add/multiply them;
    # retain the exact declarations instead of guessing an R&D configuration.
    upgrade_declarations = [ET.tostring(e, encoding='unicode') for e in root.findall('Upgrade')
                            if any(e.find(tag) is not None for tag in
                                   ('Engine', 'Chassis', 'FuelTank', 'FuelECU', 'EnergyRecoverySystem', 'F1Aero'))]
    return dict(year=year, base_mass_kg=mass, fuel_capacity_kg=capacity, storage_capacity_j=storage,
        ICE_power_spline=power, peak_base_ICE_power_w=max(p[1] for p in power),
        limiter_rotation_rate=limiter, max_limiter_rate_factor=max_limiter_factor,
        fuel_ECU=ecu, fuel_tank=ft_model, fuel_bsfc=[scalar(root, 'FuelTank/FuelBsfcMin'), scalar(root, 'FuelTank/FuelBsfcMax')],
        common_ERS=common_scalars, modes=modes, ers_tracks=ers_track_settings(root),
        coast_braking=coast_braking_settings(root) if year == 2026 else None,
        ers_override_available=bool(override and override[0].get('value') == 'true'),
        speed_deploy_spline=spline(root, 'EnergyRecoverySystem/Common/SpeedDeploySpline'),
        speed_override_spline=spline(root, 'EnergyRecoverySystem/Common/SpeedDeployOverrideSpline') if
            common.find('SpeedDeployOverrideSpline') is not None else None,
        final_drive=scalar(root, 'GearBox/FinalDriveRatio'),
        upshift=upshift_settings(root),
        gear_ratios=[scalar(root, 'GearBox/GearRatio'+g) for g in
                     ('1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th')],
        tyre_radius_front_m=r_front, tyre_radius_rear_m=r_rear,
        brake_ECU=brake_ecu, tyre_downslope=downslope,
        tyre_physics_group=root.find('Chassis/TyrePhysicsGroup').get('value'),
        handling_version=handling,
        aero={e.tag: e.get('value') for e in root.find('F1Aero') if not len(e)},
        ride_height_lift_splines=ride_height_lift_splines(root),
        ride_aero=_ride_aero(root),
        wheel_geometry=geometry_settings(root),
        suspension=suspension_settings(root),
        suspension_axis=axis_settings(root),
        brake_setup=brake_settings(root),
        tyre_pressure=pressure_settings(root),
        upgrade_declarations=upgrade_declarations, upgrades_applied=False,
        native_mode_is_not_FIA_override=True)


class Vehicle:
    def __init__(self, registry, package, car):
        self.package, self.car = package, car
        witnesses = registry.witnesses(package, car)
        candidates = [settings(Path(w['xml']).read_text(encoding='utf-8-sig')) for w in witnesses]
        signatures = {json.dumps(c, sort_keys=True) for c in candidates}
        if len(signatures) != 1:
            raise ValueError('Conflicting vehicle characteristics; exact variant is required')
        self.data = candidates[0]
        if self.data['year'] != (2026 if package == 'f1_2026_vehicle_package' else 2025):
            raise ValueError('Native handling generation disagrees with vehicle package')
        self.sources = witnesses
        self.mass = self.data['base_mass_kg']
        self.fuel_capacity = self.data['fuel_capacity_kg']
        self.storage_capacity = self.data['storage_capacity_j']

    def report(self):
        return dict(package=self.package, car=self.car, **self.data, sources=self.sources,
                    settings_sha256=hashlib.sha256(json.dumps(self.data, sort_keys=True).encode()).hexdigest())

    def fuel_mass_bounds(self):
        return self.mass, self.mass+self.fuel_capacity
