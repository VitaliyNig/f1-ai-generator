"""Optional dry VP Main comparison using the measured form of the lateral tyre losses.

Approximate the projection of wheel force and the extra resistance along
the velocity with the same positive term S. No live yaw, camber, pitch,
thermal state or trajectory feedback is available in these VP inputs.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from . import vp_contact as contact
from . import tyre_conditions as tyres


# Invert the increasing branch up to 20 degrees. B in the file is per degree.
_MAX_ANGLE = np.pi/9.
_LOAD_STEP = 125.
_LOAD_MAX = 50000.
_LEVELS = 96


def _pair(curve, rise, normal, side_demand):
    """Stop transferring load when the inside wheel lifts."""
    side = np.minimum(.5*normal, side_demand*rise)
    z = np.stack((.5*normal+side, .5*normal-side))
    load, peak, c, b, e = curve
    return (z*np.interp(z, load, peak), np.interp(z, load, c),
            np.interp(z, load, b)*(180./np.pi), np.interp(z, load, e))


def _response(params, angle, *, derivative=False):
    d, c, b, e = params
    w = angle*b
    z = w-e*(w-np.arctan(w))
    sy = c*np.arctan(z)
    if derivative:
        result = d*c*b*np.cos(sy)*(1.-e*w*w/(1.+w*w))/(1.+z*z)
    else:
        result = d*np.sin(sy)
    return result[0]+result[1]


def _peak(params, steps):
    left = np.zeros_like(params[0][0])
    right = np.full_like(left, _MAX_ANGLE)
    for _ in range(steps):
        mid = .5*(left+right)
        before = _response(params, mid, derivative=True) > 0.
        left, right = np.where(before, mid, left), np.where(before, right, mid)
    angle = .5*(left+right)
    return angle, _response(params, angle)


def _capacity(curve, rise, normal, steps=32):
    """Peak axle force under the load transfer produced by that same force.

    Near a flat maximum the angle error scales with the square root of
    the residual force. Refine the transfer fixed point beyond the angle LUT.
    """
    left, right = np.zeros_like(normal), 3.*normal
    for _ in range(steps):
        mid = .5*(left+right)
        _, possible = _peak(_pair(curve, rise, normal, mid), steps)
        before = possible > mid
        left, right = np.where(before, mid, left), np.where(before, right, mid)
    limit = .5*(left+right)
    _, achieved = _peak(_pair(curve, rise, normal, limit), steps)
    if not (np.max(abs(achieved-limit)) < .04 and np.min(limit) > 0.):
        raise ValueError('MNC axle peak failed to converge')
    return limit


def _loss(curve, rise, normal, demand, steps=23):
    coeff = _pair(curve, rise, normal, demand)
    end, maximum = _peak(coeff, steps)
    target = np.minimum(maximum, demand)
    left, right = np.zeros_like(target), end.copy()
    for _ in range(steps):
        mid = .5*(left+right)
        before = _response(coeff, mid) < target
        left, right = np.where(before, mid, left), np.where(before, right, mid)
    angle = np.where(demand >= maximum, end, .5*(left+right))
    if not (np.min(maximum) >= 0. and np.max(abs(_response(coeff, angle)-target)) < .2):
        raise ValueError('MNC ascending branch failed to converge')
    return target*np.sin(angle), maximum


@dataclass(frozen=True)
class Axle:
    rise: float
    max_wheel_n: float
    stride: int
    peak: np.ndarray
    losses: np.ndarray

    def _index(self, n):
        pos = np.minimum(np.maximum(n, 0.), _LOAD_MAX)/_LOAD_STEP
        i = np.minimum(pos.astype(np.intp), len(self.peak)-2)
        u = pos-i
        cap = self.peak[i]+u*(self.peak[i+1]-self.peak[i])
        return i, u, cap

    def capacity(self, n):
        return self._index(n)[2]

    def loss(self, n, y):
        """One longitudinal loss term, in N. Both arguments are nonnegative."""
        i, u, cap = self._index(n)
        ratio = y/np.maximum(cap, 1.e-3)
        # Interpolate densely near the peak. Beyond the peak the force
        # saturates but transfer can still change until the inside wheel lifts.
        end = self.stride-1
        left = 1.-ratio
        v = _LEVELS*(1.-np.sqrt(np.maximum(0., left)))
        if left.size and left.min() < 0.:
            tail = np.minimum(1., np.maximum(0., y-cap)/np.maximum(1.e-6, n*(.5/self.rise)-cap))
            v = v+(end-_LEVELS)*tail
        j = np.minimum(v.astype(np.intp), end-1)
        ix = i*self.stride+j
        take = self.losses.take
        a, c = take(ix), take(ix+1)
        z = a+u*(take(ix+self.stride)-a)
        return z+(v-j)*(c+u*(take(ix+self.stride+1)-c)-z)

    def flags(self, normal, y):
        cap = self.capacity(normal)
        ratio = y/np.maximum(cap, 1.e-3)
        side = np.minimum(.5*normal, self.rise*y)
        return dict(over_peak=int((y > cap).sum()), peak_ratio=float(ratio.max()) if ratio.size else None,
                    above_table=int((.5*normal+side > self.max_wheel_n).sum()),
                    above_surface=int((normal > _LOAD_MAX).sum()),
                    inside_unloaded=int((side >= .5*normal).sum()))


@lru_cache(maxsize=40)
def axle_surface(table, low, high, psi, rise):
    """Cache by immutable VCMPD contents, PSI and centre height / track width."""
    if not (math.isfinite(psi) and 0. < low <= psi <= high and low < high and 0. < rise < 1.):
        raise ValueError('Invalid MNC pressure or load transfer')
    knots, pmin, pmax, c, b, e = np.asarray(table, dtype=float).T
    weight = (psi-low)/(high-low)
    curve = (knots, (1.-weight)*pmin+weight*pmax, c, b, e)
    normal = np.arange(_LOAD_STEP, _LOAD_MAX+.01, _LOAD_STEP)
    cap = _capacity(curve, rise, normal)
    levels = 1.-np.linspace(1., 0., _LEVELS+1)**2
    end = np.maximum(cap, .5*normal/rise)
    extra = np.linspace(0., 1., _LEVELS//2+1)[1:]
    y = np.column_stack((cap[:, None]*levels, cap[:, None]+(end-cap)[:, None]*extra))
    loss, response = _loss(curve, rise, normal[:, None], y)
    if not (np.min((response-y)[:, :_LEVELS+1]) > -.1 and np.max((response-y)[:, _LEVELS+1:]) < .1
            and np.max(abs(loss[:, 0])) == 0. and np.min(loss) >= 0.):
        raise ValueError('Invalid MNC force or peak crossing')
    peak = np.r_[0., cap]
    losses = np.pad(loss, ((1, 0), (0, 0))).flatten()
    peak.flags.writeable = losses.flags.writeable = False
    return Axle(rise, float(knots[-1]), y.shape[1], peak, losses)


@dataclass(frozen=True)
class TyreWork:
    front: Axle
    rear: Axle
    fraction: float
    pressures_psi: tuple[float, float]
    dry: np.ndarray        # rows that lose work, normally the slicks
    wets: bool = False     # wet tyres use the same slip curve

    def offsets(self, car, wing, keys, q_cl, front_open, q):
        slicks = [not k[5].startswith('wet_') for k in keys]
        if len(keys) != len(self.dry) or not (self.wets or np.array_equal(self.dry, slicks)):
            raise ValueError('Main dry mask does not match the tyre categories')
        front, rear, _ = car.axle_aero_coefficients(wing)
        extra = car.axle_aero_coefficients(wing, 1., 1.)[0]-front
        # The VP E0 reference uses 75% of front travel. DRS moves only the rear.
        factor = np.array([1. if key[5] == 'xmode' else .75 if key[5] == 'vp_xmode' else 0.
                           for key in keys])
        actual = q*(front+extra*np.asarray(front_open)[:, None]*factor)
        return np.ascontiguousarray(actual-self.fraction*q_cl), q*front-self.fraction*q*(front+rear)

    def loss(self, n, y, bias):
        f = self.fraction
        front = np.minimum(n, np.maximum(0., f*n+bias))
        return self.front.loss(front, f*y)+self.rear.loss(n-front, (1.-f)*y)

    def summary(self, n, y, bias, masses, physical):
        """Final forward grid only. Flag extrapolation separately from force saturation."""
        active = self.dry & physical
        z, demand = n[active], y[active]
        f = self.fraction
        front = np.minimum(z, np.maximum(0., f*z+bias[active]))
        loss = self.loss(n, y, bias)
        if not (np.isfinite(loss).all() and np.min(loss) >= -1.e-5 and not loss[~self.dry].any()):
            raise ValueError('Non-physical VP tyre work')
        acc = loss/np.asarray(masses)[:, None]
        return dict(compound='SUP', psi=list(self.pressures_psi), terms=2,
                    dry=int(self.dry.sum()), mass_in_range=int(active.sum()), physical_nodes=int(z.size),
                    mean_one_term_mps2=float(acc[active].mean()) if z.size else None,
                    max_one_term_mps2=float(acc[active].max()) if z.size else None,
                    all_dry_mean_one_term_mps2=float(acc[self.dry].mean()) if self.dry.any() else None,
                    all_dry_max_one_term_mps2=float(acc[self.dry].max()) if self.dry.any() else None,
                    front=self.front.flags(front, f*demand),
                    rear=self.rear.flags(z-front, (1.-f)*demand))


def prepare(car, wing, headers, *, wets=False):
    """Use the team VTF, symmetric AI preset and the nominal dry SUP pair."""
    if not car.asset_root or not car.wheel_geometry or not car.suspension:
        raise ValueError('Missing VTF geometry or game assets for the VP tyre work comparison')
    g = car.wheel_geometry
    fraction = (-g['com_z_m']-g['rear_z_m'])/g['wheelbase_m']
    height = .5*(car.wheel_radius_front_m+car.wheel_radius_rear_m)-g['com_y_m']
    if not (0. < fraction < 1. and 0. < height < .6 and min(g['front_track_m'], g['rear_track_m']) > 0.):
        raise ValueError('Invalid centre of mass or axle width for VP tyre work')
    db = contact._database((Path(car.asset_root).parent/contact._DB).read_bytes())
    setup = contact.tuning.resolve_setup(db, car.package, wing, car.suspension, diagnostic=True)
    if not setup or 'ai_preset' not in setup:
        raise ValueError('Missing AI setup for VP tyre work')
    psi = tyres._pressures(db, car, setup['ai_preset'])
    if not psi or psi['front_left'] != psi['front_right'] or psi['rear_left'] != psi['rear_right']:
        raise ValueError('Expected symmetric AI preset pressures')
    tables = tyres.load_compounds(car.asset_root, car.package, include_lateral=True)
    if not tables or 'SUPF' not in tables or 'SUPR' not in tables:
        raise ValueError('Missing dry SUP compounds for VP tyre work')

    def surface(axis):
        compound = tables['SUP'+axis[0].upper()]
        limits = compound['pressure']
        return axle_surface(compound['lateral'], limits['PressureMin'], limits['PressureMax'],
                            psi[axis+'_left'], height/g[axis+'_track_m'])

    return TyreWork(surface('front'), surface('rear'), fraction, (psi['front_left'], psi['rear_left']),
                    np.array([wets or int(h[0]) == 0 for h in headers]), wets)
