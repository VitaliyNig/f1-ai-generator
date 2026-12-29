"""MGU-K lap allowances and F1 2026 zero-pedal recovery.

The signed electrical request is upstream of the pedal split. At zero gas,
the charging power is accounted in the harvest counter. It must not be added
a second time to the engine braking torque applied to the wheels.
"""
import math
import numpy as np


def _number(common, name, default=None):
    value = common.get(name, default)
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
            or not math.isfinite(float(value))):
        raise ValueError(f'Expected a finite {name}')
    return float(value)


def harvest_limit_j(car, *, qualifying=False, overtake_available=False):
    """Steam 1.27 at 0x14251a09d. Availability is sampled at the reset, not during the lap."""
    if type(qualifying) is not bool or type(overtake_available) is not bool:
        raise ValueError('Expected boolean session and overtake availability flags')
    if not car.has_ers:
        return 0.
    common = car.ers_common
    base = _number(common, 'HarvestLimitMGUK')
    bonus = 0.
    if qualifying:
        base = _number(common, 'HarvestLimitQualifyingMGUK', base)
    elif overtake_available and car.uses_2026_handling and car.has_ers_override:
        bonus = _number(common, 'HarvestOverrideBonusMGUK')
    if base < 0. or bonus < 0. or not math.isfinite(base+bonus):
        raise ValueError('Invalid MGU-K harvest allowance')
    return base+bonus


def harvest_limits(car):
    """Report alternatives. A static racing table has no live overtake availability."""
    if car is None or not car.has_ers or not car.uses_2026_handling:
        return None
    common = car.ers_common
    base = harvest_limit_j(car) if 'HarvestLimitMGUK' in common else None
    qual = harvest_limit_j(car,qualifying=True) if base is not None and 'HarvestLimitQualifyingMGUK' in common else None
    known = base is not None and 'HarvestOverrideBonusMGUK' in common and car.has_ers_override
    return dict(race_j=base, qualifying_j=qual,
                race_overtake_available_j=harvest_limit_j(car,overtake_available=True) if known else None,
                torque_factor=_number(common,'HarvestTorqueFactor') if 'HarvestTorqueFactor' in common else None)


def coast_power_w(car, *, omega_rad_s, gear, speed_mps, request_w):
    """Return (ICE braking magnitude, gross MGU-K harvest), both positive watts.

    Conditional on released pedals, engaged clutch, no shift, healthy equipment,
    room in the store, and remaining lap allowance. High-speed plateau only.
    RPM and gear can come from measurements or a labelled held-gear scenario.
    No longitudinal force, elapsed time or net battery change is inferred here.
    """
    cfg = car.coast_braking
    if not (cfg and car.package == 'f1_2026_vehicle_package' and car.uses_2026_handling and car.has_ers):
        raise ValueError('Expected F1 2026 base VTF coast settings')
    common = car.ers_common
    f = _number(common, 'HarvestTorqueFactor')
    cap = -_number(common, 'MaxDeratePower')
    torque_cap = _number(common, 'MaxBrakeTorqueMGUK', car.max_brake_torque_mguk_nm)
    minimum = _number(cfg, 'minimum_nm')
    low, high = cfg['setup_range']
    if (not 0. <= low == high <= 1. or not 0. <= f <= 1. or minimum < 0.
            or cap <= 0. or torque_cap <= 0. or _number(common,'EnergyHarvestEfficencyMGUK') != 1.):
        raise ValueError('Unsupported F1 2026 braking, harvest factor or efficiency')
    raw = (omega_rad_s, gear, speed_mps, request_w)
    if any(np.asarray(x).dtype.kind not in 'iuf' for x in raw):
        raise ValueError('Expected numeric coast inputs')
    omega, gears, speed, request = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in raw))
    if (not all(np.isfinite(x).all() for x in (omega,gears,speed,request))
            or np.any((gears != np.floor(gears)) | (gears < 3.) | (gears > len(car.gear_ratios)))
            or np.any(speed <= 42.) or np.any(omega < cap/torque_cap)):
        raise ValueError('Expected a high-speed coast without a torque-limited motor')
    rev, force = np.asarray(cfg['torque_nm'],dtype=float).T
    v, ratio = np.asarray(cfg['harvest'],dtype=float).T
    if (np.any((omega < rev[0]) | (omega > rev[-1])) or np.any((speed < v[0]) | (speed > v[-1]))
            or np.any(np.interp(speed,v,ratio) != 1.)):
        raise ValueError('Outside the VTF braking curve or full speed harvest plateau')

    # 0x1446e505a..5091. Gears 3 and >=4 use half and all of the setup scale.
    strength = np.clip(.5*(gears-2.), 0., 1.)*low
    ice = omega*(minimum+strength*(np.interp(omega,rev,force)-minimum))
    # 0x1446e5c6e..5cb6, 0x1446e6038..60da. Negative requests have no
    # positive deployment split, so the minimum torque offset is absent.
    gross = (1.-f)*ice+f*cap-np.where(request < 0., 0., minimum*omega)
    return ice, np.clip(gross, 0., cap)
