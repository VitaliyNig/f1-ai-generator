"""Quasi-static ride and roll estimates at a sequence of road stations.

With working spring lengths solve the individual wheel travel and the
height of the centre of mass together. A relative linear model is available
without them. Zero is a reference plane, not evidence of plank contact.
"""
from dataclasses import dataclass

import numpy as np

from .brake_setup import brake_torques, hub_reaction
from .suspension_balance import WheelBalance, WheelState
from .wheel_loads import distribute_roll, roll_stiffness


_GRAVITY = 9.80665
# StepVehicle, Steam 1.27, handling2025/26, no slipstream or damage.
# Both lift and drag use xmm7. The tuned VP envelope has its own multipliers.
_CLEAN_AIR_Q = .91875
_MAX_ITERATIONS = 64
_TOLERANCE_M = 1.e-8
_AXES = ('front', 'rear')


def tyre_rates(condition):
    """Per-wheel VCMPD rates in N/m from one resolved compound, or no estimate."""
    if not condition:
        return None
    rates = [[condition.get(a, {}).get(s, {}).get('SpringConstant') for s in ('left','right')]
             for a in _AXES]
    if any(x is None for pair in rates for x in pair):
        return None
    rates = np.asarray(rates)
    if rates.dtype.kind not in 'iuf' or not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ValueError('Expected positive finite VCMPD tyre rates')
    return rates.astype(float,copy=False)


@dataclass(frozen=True)
class RideState:
    heights_m: np.ndarray         # front, rear, nonnegative display values
    aero_heights_m: np.ndarray    # signed axle heights supplied to the aero model
    floor_limited: np.ndarray     # model reaches or crosses its zero reference
    lift_n: np.ndarray            # positive down, front and rear
    drag_n: np.ndarray
    wheels_n: np.ndarray          # front +/−, rear +/− as in normal_loads
    roll_rad: np.ndarray          # small angle, check balance.roll_limited at saturation
    front_fraction: float         # elastic share only
    iterations: int
    residual_m: float
    arm_m: np.ndarray             # net moment arm of lateral forces
    pitch_arm_m: np.ndarray       # net moment arm of longitudinal forces
    balance: WheelState | None
    forward_n: np.ndarray
    hub_n: np.ndarray | None      # internal reaction for explicit pedal or wheel-axis runs
    hub_y_m: np.ndarray | None    # wheel centre offset from steering pivot rotation
    hub_residual_n: float
    lateral_fraction: np.ndarray  # fraction supported by the available roll moment


def _mass_centre(car, setup, m):
    """Shift the VTF centre for fuel, keeping out-of-range VP mass anchors."""
    g = car.wheel_geometry
    y, z = g['com_y_m'], g['com_z_m']
    if 'fuel_com_y_m' in setup:
        # Steam 0x14467acb5. A virtual low-mass TTWD row cannot supply
        # negative fuel. Preserve that row's inertia and use the dry centre.
        fuel = np.clip(m-car.base_mass_kg, 0., car.fuel_capacity_kg)
        ratio = fuel/(car.base_mass_kg+fuel)
        y = y+(setup['fuel_com_y_m']-y)*ratio
        z = z+(setup['fuel_com_z_m']-z)*ratio
    f = (-z-g['rear_z_m'])/g['wheelbase_m']
    if np.any((f<=0.) | (f>=1.)) or not np.isfinite(y+f).all():
        raise ValueError('Invalid loaded centre of mass')
    return y, f


def _force_arms(balance, offsets, front, bias, symmetric_braking, hub_y):
    """Approximate each tyre's share of its axle demand by normal load."""
    loads = balance.wheels_n.reshape(balance.travel_m.shape)
    total = loads.sum(axis=1)
    left = np.divide(loads[:,0],total,out=np.full_like(total,.5),where=total>1.e-8)
    # Steam 0x1446df9c6. Use suspension position and tyre radius for
    # the moment arm. Tyre compression belongs in the aero clearance.
    centres = balance.travel_m if hub_y is None else balance.travel_m+hub_y
    arms = offsets-left*centres[:,0]-(1.-left)*centres[:,1]
    lateral = front*arms[0]+(1.-front)*arms[1]
    brakes = offsets-centres.mean(axis=1) if symmetric_braking else arms
    if not np.isfinite(arms).all() or np.any(arms<=0.):
        raise ValueError('Invalid suspension moment arm')
    return lateral, np.stack((arms[1],bias*brakes[0]+(1.-bias)*brakes[1]))


def _project_forces(axis, balance, lateral, forward, bias, hub, project_forward):
    """Project tyre forces and an optional brake couple onto the travel axis.

    The first wheel is at positive VTF X. Positive road ay loads this
    wheel, so tyre force points towards negative X. The opposite wheel
    already has its own mirrored X slope. Share axle demand by normal
    load, except for symmetric, explicitly commanded friction torques.
    """
    dx,dz,inv_y,offset = axis.projection(balance.travel_m)
    loads = balance.wheels_n.reshape(balance.travel_m.shape)
    total = loads.sum(axis=1, keepdims=True)
    share = np.divide(loads, total, out=np.zeros_like(loads), where=total>1.e-8)
    correction = lateral[:,None]*share*dx
    if hub is None and not project_forward:
        return correction,offset
    front = np.minimum(forward,0.)*bias
    drive = np.stack((front,forward-front))[:,None]
    if hub is None:
        return correction - drive*share*dz,offset
    return correction - .5*drive*dz + hub*inv_y,offset


def ride_equilibrium(car, wing, setup, tyre_npm, speed_mps, mass_kg, *,
                     ax_mps2=None, ay_mps2=0., normal_extra_mps2=0.,
                     front_open=0., rear_open=0., air_density_ratio=1.,
                     rest_lengths_m=None, brakes=None, brake_pedal=None, axis=None,
                     project_forward=False):
    """Solve the coupled axle load and height equations with relaxed iteration.

    ax is forward acceleration including grade, before adding drag. ay is
    signed lateral demand. normal_extra is additional acceleration into the
    road beyond 1g. The caller supplies tyre rates for both sides of both
    axles, setup heights at rest and explicit wing opening fractions.
    Pass working spring lengths from static_rest for the absolute model.
    The linear model takes the nominal heights at the given mass as datum.

    Supplying brake_pedal instead of ax gives a friction-only scenario
    with equal commanded torque on both sides, no lockup or recuperation.
    It requires resolve_brakes and working spring lengths. No brake pedal
    or hub torque is inferred from a VP speed trace.

    An AxisModel adds steering geometry and the lateral projection.
    The longitudinal projection is paired with an explicit brake pedal.
    For sensitivity runs without a pedal, project_forward=True assumes
    rear drive and full brake bias, without a brake couple.
    """
    g = car.wheel_geometry
    rates = roll_stiffness(g, setup, tyre_npm)
    if tyre_npm is None:
        raise ValueError('Ride equilibrium requires tyre spring rates')
    explicit = brake_pedal is not None
    if explicit and (ax_mps2 is not None or brakes is None or rest_lengths_m is None):
        raise ValueError('Brake pedal replaces ax and requires brake settings and working rest lengths')
    if axis is not None and rest_lengths_m is None:
        raise ValueError('Suspension axis projection requires working rest lengths')
    if project_forward and axis is None:
        raise ValueError('Longitudinal projection requires a suspension axis')
    demand = brake_pedal if explicit else (0. if ax_mps2 is None else ax_mps2)
    fields = [np.asarray(x) for x in (speed_mps, mass_kg, demand, ay_mps2, normal_extra_mps2,
                                      front_open, rear_open, air_density_ratio)]
    if not all(x.size and x.dtype.kind in 'iuf' and np.isfinite(x).all() for x in fields):
        raise ValueError('Expected finite numeric ride inputs')
    v,m,demand,ay,az,fw,rw,rho = np.broadcast_arrays(*(x.astype(float,copy=False) for x in fields))
    if (np.any(v < 0) or np.any(m <= 0) or np.any(rho <= 0)
            or (rest_lengths_m is None and np.any(az < -_GRAVITY))
            or np.any((fw < 0) | (fw > 1) | (rw < 0) | (rw > 1))):
        raise ValueError('Invalid speed, mass, normal acceleration, wing opening or density')
    if not car.ride_aero or 'CentreOfDragYOffset' not in car.ride_aero:
        raise ValueError('Missing VTF centre of drag')
    h = .5 * (car.wheel_radius_front_m + car.wheel_radius_rear_m) - g['com_y_m']
    if not np.isfinite(h) or h <= 0:
        raise ValueError('Invalid effective centre of mass height')
    length = g['wheelbase_m']
    f = (-g['com_z_m'] - g['rear_z_m']) / length
    q = _CLEAN_AIR_Q*rho*v**2
    shape = (2,) + (1,)*v.ndim
    base = np.array([setup[a]['ride_height_m'] for a in _AXES]).reshape(shape)
    balance = None
    hub = None
    hub_y = None
    hub_error = 0.
    pitch = h
    if rest_lengths_m is not None:
        if 'aero_plane_m' not in setup:
            raise ValueError('Absolute travel requires VTF aero reference and setup data')
        system = WheelBalance(setup,rest_lengths_m,[g[a+'_track_m'] for a in _AXES],tyre_npm)
        y,f = _mass_centre(car,setup,m)
        offset = np.array([setup[a]['ride_height_offset_m'] for a in _AXES]).reshape(shape)
        rest_y = np.array([setup[a].get('local_y_m',0.) for a in _AXES]).reshape(shape)
        datum = setup['aero_plane_m']-offset
        radii = np.array([car.wheel_radius_front_m,car.wheel_radius_rear_m]).reshape(shape)
        offsets = radii-rest_y-offset-y
        if brakes is None:
            torque = car.brake_front_nm+car.brake_rear_nm
            bias = car.brake_front_nm/torque if torque>0. else f
        else:
            torque = brake_torques(brakes,demand if explicit else 1.)
            if not explicit:
                torque = torque.reshape(shape)
            force = 2.*torque/radii
            magnitude = force.sum(axis=0)
            bias = np.divide(force[0],magnitude,out=np.zeros_like(magnitude),where=magnitude>0.)
            if explicit and np.any((v<=0.) & (magnitude>0.)):
                raise ValueError('Hub reaction requires forward rolling without lockup')
        if explicit or axis is not None:
            hub = np.zeros((2,2)+v.shape)
        if axis is not None:
            lateral_demand = np.stack((f*m*ay,(1.-f)*m*ay))
            hub_y = np.zeros_like(hub)
        # Converge both arms, even where the net longitudinal force
        # crosses zero as the drag estimate changes between iterations.
        pitch_pair = np.full((2,)+v.shape,h)
    else:
        weight = m*_GRAVITY
        static = np.array([weight*f, weight*(1.-f)])
        heave = np.array([2.*setup[a]['spring_npm'] + setup[a]['third_spring_npm'] for a in _AXES])
        tyre_compliance = .25 * np.sum(1./np.asarray(tyre_npm,dtype=float),axis=1)
        compliance = (1./heave + tyre_compliance).reshape(shape)
    y_drag = car.ride_aero['CentreOfDragYOffset']
    cd_range = car.body_drag_max - car.body_drag_min
    _,_,wf,wr,cd0 = car._aero_components(wing,fw,rw,None,None)
    cd_wings = cd0 - (car.body_drag_min + car.body_drag_ride_ratio*cd_range)
    z = np.broadcast_to(base, (2,)+v.shape).copy()
    for iteration in range(1, _MAX_ITERATIONS + 1):
        cf,cr,ratio = car._ride_body(z,None)
        down = q*np.array([cf*car.front_lift_mult + wf, cr*car.rear_lift_mult + wr])
        drag_body = q*(car.body_drag_min + cd_range*ratio)
        drag = drag_body + q*cd_wings
        # The wing forces act at the axles. Only the body drag has a Y arm.
        forward = -magnitude if explicit else m*demand+drag
        if rest_lengths_m is not None:
            pitch = np.where(forward<0.,pitch_pair[1],pitch_pair[0])
        transfer = (forward*pitch + drag_body*y_drag)/length
        # A crest may subtract more than 1g before the aero support is
        # added. Bound only the net reaction. A free axle cannot pull down.
        total = np.maximum(0.,m*(_GRAVITY + az) + down.sum(axis=0))
        if np.any(down < 0) or np.any(drag < 0) or not np.isfinite(total+drag).all():
            raise ValueError('Invalid ride aerodynamic forces')
        front = np.clip(m*(_GRAVITY + az)*f + down[0] - transfer, 0., total)
        rear = total - front
        # WheelBalance caps the roll moment once both inner wheels lift.
        # Project only the matching side force. A collision impulse beyond
        # that bound has no quasi-static equilibrium on four tyres.
        moment = m*ay*h
        capacity = .5*(front*g['front_track_m']+rear*g['rear_track_m'])
        requested = np.abs(moment)
        supported = np.divide(capacity,requested,out=np.ones_like(requested),where=requested>capacity)
        if rest_lengths_m is None:
            free = base - compliance*(np.array([front,rear]) - static)
            delta = np.maximum(0.,free) - z
        else:
            balance = system.solve(np.array([front,rear]),moment,hub_n=hub,hub_y_m=hub_y,reuse=True)
            # Steam 0x1446cd870 and 0x1446e00eb..265: average t and tyre
            # compression at both wheels, excluding steering offsets. The
            # axle heights enter rake before clamping the aero references.
            free = datum-(balance.travel_m+np.minimum(balance.tyre_compression_m,1.)).mean(axis=1)
            delta = free-z
        residual = float(np.max(np.abs(delta)))
        if balance is not None:
            lateral,longitudinal = _force_arms(balance,offsets,f,bias,explicit,hub_y)
            dh,dp = lateral-h,longitudinal-pitch_pair
            residual = max(residual,float(np.max(np.abs(dh))),float(np.max(np.abs(dp))))
            if hub is not None:
                next_hub = hub_reaction(brakes,balance.travel_m,torque) if explicit else None
                if axis is not None:
                    next_hub,next_y = _project_forces(axis,balance,lateral_demand*supported,forward,bias,
                                                     next_hub,project_forward)
                    residual = max(residual,float(np.max(np.abs(next_y-hub_y))))
                hub_error = float(np.max(np.abs(next_hub-hub)))
        if residual <= _TOLERANCE_M and hub_error<=1.e-5:
            break
        z += .7*delta
        if balance is not None:
            h = h+.7*dh
            pitch_pair += .7*dp
            if hub is not None:
                hub = next_hub if axis is None else hub+.7*(next_hub-hub)
                if axis is not None:
                    hub_y = next_y
    else:
        raise ValueError(f'Ride equilibrium did not converge (residual {residual:g} m, hub {hub_error:g} N)')
    fraction = rates['front_fraction']
    if balance is None:
        wheels = distribute_roll(g, front, rear, moment, fraction)
        angle = moment*supported/(rates['front_nm_per_rad']+rates['rear_nm_per_rad'])
    else:
        wheels,angle = balance.wheels_n,balance.roll_rad
    return RideState(np.maximum(0.,z),z,free<=0.,down,drag,wheels,angle,fraction,iteration,residual,
                     np.broadcast_to(h,v.shape),np.broadcast_to(pitch,v.shape),balance,
                     forward,hub,hub_y,hub_error,supported)
