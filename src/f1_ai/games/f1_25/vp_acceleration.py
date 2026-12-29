"""Estimate a power allowance for approaches to load-enhanced VP bends.

AIAC stores flat-run samples, not a local speed cap. Convert kinetic energy
per metre back to shaft power with closed wings. QSS still applies the VTF
powertrain, local grade, drag, tyre forces, DRS and lap energy constraints.
The mode selection and use on these approaches are offline approximations.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from itertools import product

import numpy as np

from . import dynamics as VD
from .native_endpoint_radius import TURN_RADIUS_CLAMP


@dataclass(frozen=True)
class AccelerationLimit:
    mask: np.ndarray
    drs: np.ndarray
    closed: np.ndarray
    opened: np.ndarray

    def fraction(self, rows, iv, fv, station):
        """One interpolation for scalar, multi-lane and whole-lap work paths."""
        def at(table):
            return table[rows, iv]*(1.-fv) + table[rows, iv+1]*fv

        base = at(self.closed)
        return np.where(self.mask[station], base + self.drs[station]*(at(self.opened)-base), 1.)


def _token(row, field, default=''):
    values = str(row.get(field, default)).split()
    return values[-1] if values else ''


def _sample(row):
    x, ds = (np.array([float(str(v).split()[-1]) for v in row[field]], dtype=float)
             for field in ('speedList', 'distanceList'))
    if (len(x) < 2 or x.shape != ds.shape or x[0] != 0. or ds[0] != 0.
            or not np.isfinite(x).all() or not np.isfinite(ds).all()
            or np.any(np.diff(x) <= 0.) or np.any(np.diff(ds) <= 0.)):
        raise ValueError('Invalid AIAC speed/distance sample')
    return .5*(x[1:]+x[:-1]), .5*np.diff(x*x)/np.diff(ds), float(x[-1])


@dataclass(frozen=True)
class _Prepared:
    vehicle: str
    wing: str
    tables: dict


def shared_source(source, car, wing, turns):
    """Reuse the matching AIAC only within one Main or preview solve."""
    if source is None or not turns or car.package != 'f1_2025_vehicle_package':
        return source

    @cache
    def load():
        return _Prepared(car.car, wing, _tables(source, car, wing))

    return load


def _tables(source, car, wing):
    doc = source() if callable(source) else source
    if isinstance(doc, _Prepared):
        return doc.tables if doc.vehicle == car.car and doc.wing == wing else {}
    if doc is None:
        return {}
    if not isinstance(doc, Mapping):
        from . import pkg as ai_pkg
        doc = ai_pkg.read(doc)
    body = doc.get('AIAC', {})
    if _token(body, 'vehicle') != car.car or _token(body, 'variation') != wing:
        return {}
    tables = {}
    for row in body.get('sampleSetList', ()):
        tyre, mode = _token(row, 'weather_tyre'), _token(row, 'ers_mode')
        if (tyre not in ('Dry', 'Wet') or mode not in ('medium', 'hotlap')
                or _token(row, 'fuel_map') != 'standard'):
            continue
        table = tables.setdefault((int(tyre == 'Wet'), int(mode == 'hotlap')), {})
        try:
            axes = (float(_token(row, 'engine_efficiency', '1')), float(_token(row, 'mass')),
                    float(_token(row, 'grip')))
            if not all(np.isfinite(v) and v > 0. for v in axes) or axes in table:
                raise ValueError('duplicate or invalid axes')
            table[axes] = _sample(row)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f'Invalid AIAC {tyre}/{mode} sample: {exc}') from exc
    return tables


def _weights(axis, value):
    pos = np.interp(value, axis, np.arange(len(axis)))
    lo = int(pos)
    if pos-lo < 1.e-6:
        return [(axis[lo], 1.)]
    return [(axis[lo], lo+1-pos), (axis[lo+1], pos-lo)]


def _allowance(table, header, speed, mass, resistance, eta, engine_mass=0.):
    axes = [sorted(set(a)) for a in zip(*table)]
    values = (header[1], header[5], header[6])
    if (not all(np.isfinite(x) and x > 0. for x in values)
            or not axes[2][0]-1.e-6 <= values[2] <= axes[2][-1]+1.e-6):
        return None
    power = np.zeros_like(speed)
    for (e, we), (m, wm), (g, wg) in product(*map(_weights, axes, values)):
        if (e, m, g) not in table:
            return None
        mid, acc, end = table[e, m, g]
        # Hold the last measured power above the final knot. Extending
        # constant acceleration there would manufacture power as v³.
        v = np.minimum(speed, end)
        force = (mass+engine_mass)*np.interp(v, mid, acc) + mass*VD.GRAVITY*VD.ROLLING_RESISTANCE_COEFF
        power += (we*wm*wg/eta)*(force+resistance*v*v)*v
    return power


def build_limit(grid, car, wing, pressure, keys, headers, turns, source, aero_response, *,
                xmode=None, maintrack=None):
    """Build only from a matching AIAC. Defer opening the PKG until needed."""
    if not turns or source is None or car.package != 'f1_2025_vehicle_package':
        return None
    mask = np.zeros(len(grid['stations_m']), dtype=bool)
    for turn in turns:
        mask[turn.approach_indices] = True
    mask &= grid['kappa_h'] <= 1./TURN_RADIUS_CLAMP
    if not mask.any():
        return None
    tables = _tables(source, car, wing)
    if not tables:
        return None
    _, drs = VD.build_aero_activation_map(grid['stations_m'], grid['length_m'], car, xmode,
                                          grid['kappa_h'], maintrack_spline_pts=maintrack)
    drag = VD.qss_bank_and_drag(grid, car)[1]*pressure
    rolling = car.q_aero*pressure*VD.ROLLING_RESISTANCE_COEFF
    cl, cd = car.aero_coefficients(wing, front_open=0., rear_open=0.)
    full_cl, full_cd = car.aero_coefficients(wing, front_open=0., rear_open=1.)
    speed = np.arange((VD.SPEED_LUT_MAX_MPS+1)*VD.DRIVE_STEPS_PER_MPS+1)/VD.DRIVE_STEPS_PER_MPS
    closed = np.ones((len(keys), len(speed)))
    opened = np.ones_like(closed)
    for i, (key, header) in enumerate(zip(keys, headers, strict=True)):
        tyre, group = int(header[0]), int(header[4])
        kind = (tyre, group)
        if kind not in tables or key[4] != (1, 3)[group]:
            continue
        fw, rw, wet = aero_response(car, tyre, group, 0., 1.)
        cap = _allowance(tables[kind], header, speed, key[0], cd*drag*wet+cl*rolling, car.eta_trans,
                         car.engine_mass_lut() if car.gear_schedule == 'native' else 0.)
        if cap is None:
            continue
        # Only remove the part of the DRS benefit not in the effective
        # VP aero response already. Never infer DRS from a straight.
        bonus = 0.
        if not tyre and np.any(drs[mask]):
            lift_eff, drag_eff = car.aero_coefficients(wing, front_open=fw, rear_open=rw)
            saving = (drag_eff-full_cd)*drag + (lift_eff-full_cl)*rolling
            bonus = saving*speed**3/car.eta_trans
        available = np.maximum(car.drive_lut(engine_efficiency=key[3], ers_mode=key[4]), 1.e-8)
        for out, allowance in ((closed, cap), (opened, cap+bonus)):
            out[i] = np.where(speed >= 12., np.clip(allowance/available, 0., 1.), 1.)
    return AccelerationLimit(mask, drs, closed, opened) if np.any(closed < 1.) else None
