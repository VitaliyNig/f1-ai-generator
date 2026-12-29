"""Inverse elastic suspension at four contact patches for a given load and roll moment.

Use one independent quantity per wheel and one front roll moment. Eliminate
the latter by requiring the same body angle at both axles. No yaw, tyre slip,
unsprung inertia, damping, flex or floor support is solved here.
"""
from dataclasses import dataclass

import numpy as np

from .suspension_setup import validate_setup


@dataclass(frozen=True)
class WheelState:
    wheels_n: np.ndarray       # (front +/-, rear +/-), as in normal_loads
    travel_m: np.ndarray       # (axle, side, ...) in VTF suspension coordinates
    compression_m: np.ndarray  # body displacement including hub and tyre deflection
    roll_rad: np.ndarray
    stop_gap: np.ndarray       # required force within the stop preload discontinuity
    travel_limited: np.ndarray
    roll_limited: np.ndarray   # wheel unloading or moment saturation
    residual_n: float          # largest remaining Newton correction in wheel coordinates
    tyre_compression_m: np.ndarray  # required deflection for the computed loads
    tyre_limited: np.ndarray       # exceeds the VTF elastic range
    preload_reaction_n: np.ndarray  # required support within the step at first contact


def _pair(x, name):
    v = np.asarray(x)
    if v.shape != (2,) or v.dtype.kind not in 'iuf' or not np.isfinite(v).all() or np.any(v<=0.):
        raise ValueError(f'Expected two positive {name}')
    return v.astype(float,copy=False)


class WheelBalance:
    """Precompute the constant axle terms for repeated solves on a single setup."""

    def __init__(self, setup, rest_lengths_m, tracks_m, tyre_npm):
        s = validate_setup(setup)
        axles = s['front'],s['rear']
        self.curves = []
        for i,a in enumerate(axles):
            if any(r!=1. for key in ('spring_ratio','antiroll_ratio') for _,r in a[key]):
                raise ValueError('Elastic inverse requires unit spring and bar motion ratios')
            if a['third_spring_ratio']:
                t,r = np.array(a['third_spring_ratio']).T
                if np.any(np.diff(r)<0.):
                    raise ValueError('Elastic inverse requires nondecreasing third spring ratios')
                if not np.all(r==1.):
                    self.curves.append((i,t,r,np.r_[0.,np.diff(r)/np.diff(t),0.]))

        def column(name):
            return np.array([a[name] for a in axles])[:,None,None]

        tyres = np.asarray(tyre_npm)
        if (tyres.dtype.kind not in 'iuf' or tyres.shape != (2,2)
                or not np.isfinite(tyres).all() or np.any(tyres<=0.)):
            raise ValueError('Expected positive per-wheel tyre rates')
        self.tyre = 1./tyres[:,:,None]
        self.tyre_limit = np.array([a.get('tyre_max_compression_m',np.inf) for a in axles])[:,None,None]
        self.track = _pair(tracks_m,'track widths')[:,None]
        self.low = column('min_height_m')
        self.high = column('max_height_m')
        self.n = self.high-_pair(rest_lengths_m,'working rest lengths')[:,None,None]
        self.bar = column('antiroll_npm')
        self.rate = column('spring_npm')+self.bar
        self.third = column('third_spring_npm')
        self.stop = column('bump_stop_height_m')
        self.preload = column('bump_stop_initial_n')
        self.quad = column('bump_stop_rising_npm2')
        self.linear = self.rate+column('bump_stop_npm')
        self.at_stop = self.rate*(self.stop-self.n)
        self.unit = np.array([1.,-1.])[None,:,None]/self.track[:,None,:]
        self._seed = None

    def _inverse(self, s):
        # s = (spring+bar)*(t-neutral) + stop(t). Use the stable root.
        # At a discontinuity or limit the excess becomes constraint force.
        excess = s-self.at_stop
        q = np.maximum(0.,excess-self.preload)
        d = 2.*q/(self.linear+np.sqrt(self.linear**2+4.*self.quad*q))
        t = self.stop+np.minimum(excess,0.)/self.rate+d
        limited = (t<=self.low)|(t>=self.high)
        deriv = np.where(excess<=0.,1./self.rate,np.where(q>0.,1./(self.linear+2.*self.quad*d),0.))
        return np.clip(t,self.low,self.high), np.where(limited,0.,deriv), (excess>0.)&(q==0.), limited

    def _tangent(self,s,t,dt):
        # The third spring shares the axle's mean compression but samples
        # its motion ratio separately at each wheel. Differentiate w.r.t. s.
        mean = .5*(t[:,:1]+t[:,1:])-self.n
        pos = np.maximum(0.,mean)
        third = .5*self.third
        diag = 1.
        if self.curves:
            third = np.broadcast_to(third,t.shape).copy()
            diag = np.ones_like(t)
            for i,knots,ratios,slopes in self.curves:
                r = np.interp(t[i],knots,ratios)
                slope = slopes[np.searchsorted(knots,t[i],side='right')]
                diag[i] += self.third[i]*r*slope*pos[i]*dt[i]
                third[i] *= r*r
        load = s-self.bar*mean+third*pos
        # J is diagonal plus a rank-one term from the shared mean.
        cross = .5*(third*(mean>0.)-self.bar)
        coupling = cross/diag
        denom = 1.+(coupling*dt).sum(axis=1,keepdims=True)

        def solve(rhs):
            x = rhs/diag
            return x-coupling*((dt*x).sum(axis=1,keepdims=True)/denom)
        return load,solve

    def solve(self, axle_n, roll_nm, *, tyre_preload_n=(0.,0.), hub_n=None, hub_y_m=None, reuse=False):
        """Return equilibrium over any broadcast station grid, with axle first.

        axle_n excludes the two optional tyre weight terms. They contribute
        only to tyre compression. Travel limits and preload gaps are reported
        separately since a constraint reaction is then needed for balance.
        hub_n is an additional internal reaction (positive up on the body).
        hub_y_m is the wheel centre height from pivot rotation. It affects
        the geometric roll constraint, leaving the spring coordinate intact.
        reuse is only for consecutive iterations on the same station grid.
        """
        axle,roll,pre = map(np.asarray,(axle_n,roll_nm,tyre_preload_n))
        if (axle.shape[:1]!=(2,) or pre.shape!=(2,)
                or any(not x.size or x.dtype.kind not in 'iuf' or not np.isfinite(x).all()
                       for x in (axle,roll,pre)) or (axle<0.).any() or (pre<0.).any()):
            raise ValueError('Invalid axle loads, roll moment or tyre preload')
        a,b,m = np.broadcast_arrays(axle[0],axle[1],roll)
        for value in (hub_n,hub_y_m):
            if value is not None:
                w = np.asarray(value)
                if (w.shape[:2]!=(2,2) or not w.size or w.dtype.kind not in 'iuf'
                        or not np.isfinite(w).all()):
                    raise ValueError('Expected four finite hub reactions or offsets')
                a,b,m,_ = np.broadcast_arrays(a,b,m,w[0,0])
        shape = a.shape
        def grid(value):
            w = np.asarray(value)
            w = w.reshape((2,2)+(1,)*(len(shape)+2-w.ndim)+w.shape[2:])
            return np.broadcast_to(w,(2,2)+shape).reshape(2,2,-1)
        force = None if hub_n is None else grid(hub_n)
        offset = 0. if hub_y_m is None else grid(hub_y_m)
        half = .5*np.array([a,b]).reshape(2,1,-1)
        mf,mr = half[:,0]*self.track
        moment = np.clip(m.reshape(-1),-mf-mr,mf+mr)
        lo,hi = np.maximum(-mf,moment-mr),np.minimum(mf,moment+mr)
        pre = pre[:,None,None]
        warm = reuse and self._seed is not None and self._seed.shape[2:]==shape
        if warm:
            s = self._seed.reshape(2,2,-1)
        else:
            # Start on the unit-ratio elastic branch, without roll.
            s = np.broadcast_to(half*self.rate/(self.rate-self.bar+.5*self.third),(2,2,half.shape[-1]))
        for step in range(48):
            t,dt,gap,limited = self._inverse(s)
            load,solve = self._tangent(s,t,dt)
            if force is not None:
                load = load+force
            centre = solve(half-load)
            response = solve(self.unit)
            base = t+dt*centre+(half+pre)*self.tyre+offset
            slope = dt*response+self.unit*self.tyre
            angle = (base[:,0]-base[:,1])/self.track
            gain = (slope[:,0]-slope[:,1])/self.track
            p = (angle[1]-angle[0]+gain[1]*moment)/(gain[0]+gain[1])
            front = np.clip(p,lo,hi)
            pair = np.array([front,moment-front])[:,None,:]
            change = centre+response*pair
            residual = float(np.max(np.abs(change)))
            if residual<=1.e-7:
                break
            # Fall back to a relaxed step when crossing multiple knots.
            s = s+change*(1. if step<8 else .5)
        else:
            if warm:
                # Retry independently if a large change crossed a difficult branch.
                self._seed = None
                return self.solve(axle,roll,tyre_preload_n=tyre_preload_n,
                                  hub_n=hub_n,hub_y_m=hub_y_m,reuse=True)
            raise ValueError(f'Wheel balance did not converge (residual {residual:g} N)')

        if reuse:
            self._seed = s.reshape((2,2)+shape)
        wheels = np.maximum(0.,half+pair*self.unit)
        # A required deflection above MaxCompression cannot be supported
        # by the tyre spring alone. Flag the extrapolation without deleting
        # part of the reaction or inventing a rigid stop at the contact.
        tyre = (wheels+pre)*self.tyre
        dz = t+tyre+offset
        angles = (dz[:,0]-dz[:,1])/self.track
        lifted = (wheels<=1.e-8).any(axis=1)
        # A lifted wheel gives an inequality for the angle. If both axles
        # saturate, choose the smallest tilt keeping both inner wheels clear.
        free = half[:,0]<=1.e-8
        phi = np.where(lifted[0],angles[1],angles[0])
        both = lifted.all(axis=0)&~free.any(axis=0)
        tilt = np.where(moment>=0.,np.maximum(*angles),np.minimum(*angles))
        phi = np.where(both,tilt,np.where(free[1],angles[0],phi))
        phi = np.where(free.all(axis=0),0.,phi)
        delta = .5*phi*self.track
        limit = np.minimum(dz[:,0]-delta,dz[:,1]+delta)
        centre = np.where(lifted,limit,.5*(dz[:,0]+dz[:,1]))
        return WheelState(wheels.reshape((4,)+shape),t.reshape((2,2)+shape),
                          centre.reshape((2,)+shape),phi.reshape(shape),
                          gap.reshape((2,2)+shape),limited.reshape((2,2)+shape),
                          lifted.any(axis=0).reshape(shape),residual,
                          tyre.reshape((2,2)+shape),(tyre>self.tyre_limit).reshape((2,2)+shape),
                          np.where(gap,s-self.at_stop,0.).reshape((2,2)+shape))
