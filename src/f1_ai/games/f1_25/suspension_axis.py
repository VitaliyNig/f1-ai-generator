"""Suspension direction for the F1 25 v1.27 wheel solver.

Per-wheel arrays start with (front/rear, positive/negative lateral side).
Travel increases in compression. VTF X is lateral, Y up, Z forward.
The static travel centres the alignment curves once, before the dynamic
contact positions are sampled. Front steering angles are explicit inputs.
No compliance or tyre deflection is included.
"""
from collections.abc import Mapping
import math

import numpy as np

from .suspension_setup import _PRESETS, _curve, _index, _number, _pair, _scalar, _value


_AXES = ('front', 'rear')
_ANGLES = ('camber', 'toe')
_GEOMETRY = {
    'min_height_m': 'MinHeight', 'max_height_m': 'MaxHeight',
    'castor_rad': 'Castor', 'inclination_rad': 'SteerInclination',
    'inboard_m': 'SteerPivotOffsetInboard', 'forward_m': 'SteerPivotOffsetFwd',
}
_CURVES = {
    'x_m': 'HeightToXOffset', 'z_m': 'HeightToZOffset',
    'camber_offset_rad': 'HeightToCamberOffset', 'toe_offset_rad': 'HeightToToeOffset',
}
_HALF = .005  # Steam 0x1446dd87e..0x1446dd909
_SIDE = np.array([[1.], [-1.]])
_STEERING = {'max_lock_rad':'MaxSteeringLock', 'ackermann_rad':'AckermannSteering'}


def _limits(data):
    if not isinstance(data, Mapping):
        raise ValueError('Expected steering limits')
    limits = {k: _number(data.get(k),k) for k in _STEERING}
    h = limits['max_lock_rad']
    if h <= 0. or h+limits['ackermann_rad'] <= 0.:
        raise ValueError('Invalid steering lock or Ackermann angle')
    return limits


def _validate(data, *, resolved):
    if not isinstance(data, Mapping):
        raise ValueError('Expected suspension axis settings')
    result = {}
    if data.get('steering') is not None:
        src = data['steering']
        result['steering'] = _limits(src)
        if 'very_high' in src:
            result['steering']['very_high'] = _limits(src['very_high'])
    for axis in _AXES:
        src = data.get(axis)
        if not isinstance(src, Mapping):
            raise ValueError(f'Missing {axis} suspension axis')
        out = result[axis] = {k: _number(src.get(k), k) for k in _GEOMETRY}
        if out['max_height_m']-out['min_height_m'] < 2*_HALF:
            raise ValueError(f'Insufficient {axis} travel for contact direction')
        for field in _ANGLES:
            key = field+'_rad'+('' if resolved else '_range')
            # Rear toe endpoints decrease with increasing slider position.
            out[key] = (_number if resolved else _pair)(src.get(key), key)
        for key in _CURVES:
            points = src.get(key)
            if not isinstance(points, (list, tuple)) or len(points) < 2:
                raise ValueError(f'Missing {axis} {key} curve')
            curve = out[key] = [_pair(p, key) for p in points]
            if any(a[0] >= b[0] for a,b in zip(curve,curve[1:])):
                raise ValueError(f'Unordered {axis} {key} curve')
    return result


def validate_axis(data):
    """Check a JSON profile and copy its mutable inputs."""
    return None if data is None else _validate(data, resolved=False)


def axis_settings(root):
    """Read both VTF suspension axes, returning None for incomplete legacy data."""
    if root.find('Chassis/HandlingVersion') is None:
        return None
    if _value(root, 'Chassis/HandlingVersion') not in ('handling2024','handling2025','handling2026'):
        return None
    axles = root.findall('SuspensionSystem/Suspension')
    if not all(any(a.get('name') == key.title() for a in axles) for key in _AXES):
        return None
    if len(axles) != 2 or len(root.findall('F1Tuning')) > 1:
        raise ValueError('Ambiguous VTF suspension axes or F1Tuning')
    data = {}
    if all(root.find('Steering/'+tag) is not None for tag in _STEERING.values()):
        limits = data['steering'] = {k:_scalar(root,'Steering/'+tag) for k,tag in _STEERING.items()}
        upgrades = root.findall('Upgrade[@name="very_high"]/Steering')
        if len(upgrades) > 1:
            raise ValueError('Ambiguous very_high steering limits')
        if upgrades:
            alt = limits.copy()
            for key,tag in _STEERING.items():
                item = upgrades[0].find(tag)
                if item is not None:
                    if item.get('op') is not None:
                        raise ValueError(f'Unsupported steering upgrade operation for {tag}')
                    alt[key] = _scalar(upgrades[0],tag)
            limits['very_high'] = alt
    for a in axles:
        name = a.get('name')
        if any(a.find(tag) is None for tag in (*_GEOMETRY.values(), *_CURVES.values())):
            return None
        out = data[name.lower()] = {k: _scalar(a, tag) for k,tag in _GEOMETRY.items()}
        for key,tag in _CURVES.items():
            out[key] = _curve(a, tag)
            if not out[key]:
                return None
        for field in _ANGLES:
            paths = ['F1Tuning/'+name+'Suspension'+field.title()+s for s in ('Min','Max')]
            if any(root.find(path) is None for path in paths):
                return None
            out[field+'_rad_range'] = [_scalar(root, path) for path in paths]
    return validate_axis(data)


def resolve_axis(db, package, level, data):
    """Interpolate camber and toe in VTF radians at the named AI slider indices."""
    preset = _PRESETS.get(level.strip().lower()) if isinstance(level, str) else None
    if db is None or data is None or not preset:
        return None
    row = db.find('car_setup.presets', 'vehicle_package_setups', package)
    if not row:
        return None
    sliders = {db.get(p+'._metadata_'): p for p in db.rows('car_setup.sliders', 'slider')}
    result = validate_axis(data)
    for axis in _AXES:
        for field in _ANGLES:
            name = axis+'_'+field
            path = f'{row}.ai.{preset}.{name}'
            if name not in sliders or db.tagged(path) is None:
                return None
            steps = _index(db, sliders[name]+'.steps')
            index = _index(db, path)
            if steps == 0 or index > steps:
                raise ValueError(f'Invalid GVDB slider or index for {name}')
            lo,hi = result[axis].pop(field+'_rad_range')
            result[axis][field+'_rad'] = lo+(hi-lo)*(index/steps)
    result['ai_preset'] = preset
    return result


def udp_steering(config, steer, *, very_high_upgrade=False):
    """Convert measured UDP m_steer to right-positive front angles (L,R,...).

    Assumes undamaged wheels and full individual lock limits. Select the
    very_high VTF upgrade explicitly when the session used that upgrade.
    A legacy profile without Steering has no measured-angle conversion.
    """
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise ValueError('Expected suspension axis settings')
    data = config.get('steering')
    if data is None:
        return None
    if not isinstance(very_high_upgrade, bool):
        raise ValueError('Expected a boolean steering upgrade flag')
    limits = _limits(data)
    if very_high_upgrade and 'very_high' in data:
        limits = _limits(data['very_high'])
    m = np.asarray(steer)
    if not m.size or m.dtype.kind not in 'iuf' or not np.isfinite(m).all():
        raise ValueError('Expected finite UDP steering samples')
    # 0x142cfc48d..4bc transmits -state/H. 0x1446aa1b7..295 clamps
    # angles first, then scales only the inner front wheel by (H+A)/H.
    h = limits['max_lock_rad']
    angle = h*np.clip(m.astype(float,copy=False),-1.,1.)
    angle = np.where(np.abs(angle) <= 1.e-7, 0., angle)
    inner = angle*((h+limits['ackermann_rad'])/h)
    return np.stack((np.where(angle < 0.,inner,angle), np.where(angle > 0.,inner,angle)))


def _wheels(value, name, *, pair=False):
    a = np.asarray(value)
    if pair and a.shape == (2,):
        a = np.broadcast_to(a[:,None], (2,2))
    if (a.shape[:2] != (2,2) or not a.size or a.dtype.kind not in 'iuf'
            or not np.isfinite(a).all()):
        raise ValueError(f'Expected four finite {name}')
    return a.astype(float, copy=False)


class _Axle:
    def __init__(self, a, loaded, radii):
        self.lo, self.hi = a['min_height_m'], a['max_height_m']
        self.radii = radii.copy()
        self.x, self.z, self.camber, self.toe = (np.array(a[k]).T.copy() for k in _CURVES)
        caster, inc = a['castor_rad'], a['inclination_rad']
        self.toe0 = a['toe_rad']-np.interp(loaded, *self.toe)
        self.camber0 = (a['camber_rad']+math.sin(caster)*a['toe_rad']
                        - np.interp(loaded, *self.camber))
        # Rz(inclination) Rx(castor) Y. Reflect the final X coordinates,
        # with steering already expressed in each side's local convention.
        self.k = k = np.array([-math.sin(inc)*math.cos(caster),
                               math.cos(inc)*math.cos(caster), math.sin(caster)])
        v = np.array([a['inboard_m'], 0., -a['forward_m']])
        self.cross = np.cross(k,v)
        self.radial = k*np.dot(k,v)-v

    def yaw(self, t):
        angle = self.toe0+np.interp(t, *self.toe)
        return np.sin(angle), 1.-np.cos(angle)

    def position(self, t, contact):
        # The wheel centre and its spin axis both turn about the kingpin.
        # Rodrigues rotation gives (R-I)v for the pivot displacement.
        sa, versine = self.yaw(t)
        x,y,z = (sa*a+versine*b for a,b in zip(self.cross,self.radial))
        x += np.interp(t, *self.x)
        z += np.interp(t, *self.z)
        if not contact:
            return x*_SIDE,y,z
        c = -self.camber0-np.interp(t, *self.camber)
        sc, cc = np.sin(c), np.cos(c)
        kx,ky,kz = self.k
        ca = 1.-versine
        proj = versine*(kx*cc+ky*sc)
        nx = ca*cc-sa*kz*sc+proj*kx
        ny = ca*sc+sa*kz*cc+proj*ky
        nz = sa*(kx*sc-ky*cc)+proj*kz
        # Subtract R * normalize(Y - dot(Y,n) n) from the centre.
        length = np.hypot(nx,nz)
        if np.any(length < 1.e-12):
            raise ValueError('Undefined contact point for vertical spin axis')
        scale = self.radii*ny/length
        return (x+scale*nx)*_SIDE, t+y-self.radii*length, z+scale*nz


class AxisModel:
    """Precompute alignment for fixed loaded travels and unloaded tyre radii.

    Loaded travel and radii accept axle pairs or four values per station.
    Travel begins with (2 axes, 2 sides). Positive steering turns right.
    steer_rad is a scalar or station grid shared by the front wheels.
    For individual front angles use front_steer_rad with a leading axis
    of length two (left, right). These are wheel angles before toe.
    Steering is independent of the normalized UDP control.
    """
    def __init__(self, config, loaded_travel_m, radii_m, *, steer_rad=0., front_steer_rad=None):
        data = _validate(config, resolved=True)
        loaded = _wheels(loaded_travel_m, 'loaded travels', pair=True)
        radii = _wheels(radii_m, 'tyre radii', pair=True)
        if np.any(radii <= 0.):
            raise ValueError('Expected positive tyre radii')
        steer = np.asarray(steer_rad)
        if front_steer_rad is not None:
            if steer.ndim or steer.dtype.kind not in 'iuf' or steer != 0.:
                raise ValueError('Specify shared or individual front steering angles')
            steer = np.asarray(front_steer_rad)
            if steer.shape[:1] != (2,):
                raise ValueError('Expected two front steering angles')
        else:
            steer = np.broadcast_to(steer, (2,)+steer.shape)
        if not steer.size or steer.dtype.kind not in 'iuf' or not np.isfinite(steer).all():
            raise ValueError('Expected finite steering angles')
        grids = {a.shape[2:] for a in (loaded,radii) if a.size != 4}
        if steer.size != 2:
            grids.add(steer.shape[1:])
        if len(grids) > 1:
            raise ValueError('Incompatible static suspension grids')
        self._grid = next(iter(grids), ())
        self._axles = [_Axle(data[k], loaded[i].reshape(2,-1), radii[i].reshape(2,-1))
                       for i,k in enumerate(_AXES)]
        front = self._axles[0]
        front.toe0 = front.toe0-_SIDE*steer.reshape(2,-1)

    def _evaluate(self, travel_m, contact, with_y=False, *, ray=False):
        travel = _wheels(travel_m, 'suspension travels')
        if self._grid and travel.shape[2:] != self._grid:
            raise ValueError('Travel and static suspension grids differ')
        out = np.empty((4 if with_y else 3,2,2,travel.size//4))
        for i,axis in enumerate(self._axles):
            t = travel[i].reshape(2,-1)
            if with_y:
                # Centre displacement uses the actual travel, independently
                # of the inward shift of the contact stencil at a hard limit.
                sa, versine = axis.yaw(t)
                out[3,i] = sa*axis.cross[1]+versine*axis.radial[1]
            if contact:
                t = np.clip(t, axis.lo+_HALF, axis.hi-_HALF)
                x,y,z = axis.position(np.stack((t-_HALF,t+_HALF)), True)
                dy = y[1]-y[0]
                if np.any(dy <= 0.):
                    raise ValueError('Nonpositive vertical contact displacement')
                u,v = (x[1]-x[0])/dy, (z[1]-z[0])/dy
                out[:3,i] = u,v,np.sqrt(1.+u*u+v*v)
            else:
                out[:,i] = axis.position(t, ray)
        if not np.isfinite(out).all():
            raise ValueError('Non-finite suspension direction or offset')
        return tuple(out.reshape((len(out),)+travel.shape))

    def slopes(self, travel_m):
        """Return (uX/uY, uZ/uY, 1/uY) including the signed lateral mirror.

        Flat-road equilibrium uses S = N + F_lateral*uX/uY + F_forward*uZ/uY
        - P/uY, with P the hub reaction along the unit direction u.
        """
        return self._evaluate(travel_m, True)

    def projection(self, travel_m):
        """Return the three slopes and wheel centre Y offset in metres."""
        return self._evaluate(travel_m, True, with_y=True)

    def wheel_offsets(self, travel_m):
        """Return centre (dx,dy,dz) in metres relative to the VTF base plus tY.

        Use for chassis moment arms. The absolute X/Z curves and the pivot
        displacement are included, without the contact or radius terms.
        """
        return self._evaluate(travel_m, False)

    def contact_offsets(self, travel_m):
        """Return X and Z displacements of the tyre reference point.

        Evaluate the full tyre radius at the actual travel. The inward
        shift of the finite-difference stencil applies only to slopes.
        Vertical tyre compliance already enters the body displacement.
        """
        x,_,z = self._evaluate(travel_m, False, ray=True)
        return x,z
