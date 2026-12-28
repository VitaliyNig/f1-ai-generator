"""Per-team VTF aero/chassis model and 3D QSS speed simulator across F1 2025, F1 2026, and F2 (T-06).

Implements the decompiled native F1_25.exe aerodynamics & step physics:
  - Car_F1Aero_OnReset (0x1446c9680): wing lift & drag polynomials
      CoL0 + CoL1*s + (CoL2*s)^2,  CoD0 + CoD1*s + (CoD2*s)^2
    for front/rear wing settings s in [0..50], combined with per-team
    Front/RearCoeffLiftMultiplier, BodyDragCoeffMin/Max, and ride-height floor downforce.
  - Car_Physics_StepVehicle (0x1446dceb0): active-aero / DRS wing opening via
    m_aero_wing_{front,rear}_{force,drag} (2026 X-mode Full opens front+rear; Partial
    opens front only via +0x19ac; 2025/F2 DRS opens rear flap only).
  - 3D Quasi-Steady-State (QSS) solver on the native 5.0 m station grid
    (matching Ai_Build_SpeedProfileAhead 0x140650f90 and VPTimes Block 0 / Block 1)
    with 3D slope theta, banking phi, vertical curvature kappa_v (clamped Fz >= 0.15*m*g),
    load-sensitive tyre friction ellipse, VTF ICE/gearbox + ERS deploy curves, and
    controller braking safety margin eta_brake in [0.78, 0.88] (EXP-10).
"""
from __future__ import annotations

import dataclasses
import json
import math
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from . import native_ai_curve as NC
from . import native_endpoint_radius as NER
from . import track_surface_grid as TS
from . import ers_recovery as ER


def _planar_curvature(pts: np.ndarray) -> np.ndarray:
    """Signed XZ curvature matching racing_line.curvature without importing scipy."""
    xz = pts[:, [0, 2]]
    a = xz - np.roll(xz, 1, axis=0)
    b = np.roll(xz, -1, axis=0) - xz
    turn = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))
    return turn / np.maximum((np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1)) / 2.0, 1e-12)


def _straight_open_samples(points, stations, knots, arc):
    """Interior 5 m triples with no resolvable XZ turn on an open polyline."""
    xz = points[:, (0, 2)]
    edge = np.diff(xz, axis=0)
    a, b = edge[:-1], edge[1:]
    # A whole triple inside one source chord is straight by construction.
    left = np.searchsorted(arc, stations[:-2], side='right')
    right = np.searchsorted(arc, stations[2:], side='left')
    # A straight can span several survey knots. Bound each component of the
    # orientation determinant separately, so a large X does not erase a small
    # but measurable Z bend. Use the interpolation endpoints even near zero.
    j = np.searchsorted(arc, stations, side='right').clip(1, len(arc)-1)
    scale = np.abs(knots[:, (0, 2)])
    u = np.finfo(float).eps / 2.
    # Five rounded operations for (s-s0)*(x1-x0)/(s1-s0), with |x1-x0| <= 2M.
    # Allow 16u*M for those operations, endpoint rounding and the final sum.
    err = 16.*u*np.maximum(scale[j-1], scale[j])
    delta = err[1:] + err[:-1] + u*np.abs(edge)
    da, db = delta[:-1], delta[1:, ::-1]
    aa, bb = np.abs(a), np.abs(b[:, ::-1])
    bound = np.sum(aa*db + bb*da + da*db + 2.*u*aa*bb, axis=1)
    cross = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    forward = np.sum(a*b, axis=1) > 0.
    return (left == right) | (forward & (np.abs(cross) <= bound))


def _gaussian_filter1d(arr: np.ndarray, sigma: float, mode: str = 'wrap', truncate: float = 4.0) -> np.ndarray:
    """Pure-NumPy 1D Gaussian filter matching scipy.ndimage.gaussian_filter1d (Blender-safe)."""
    x = np.asarray(arr, dtype=float)
    radius = int(truncate * float(sigma) + 0.5)
    if radius <= 0 or len(x) == 0:
        return x.copy()
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / float(sigma)) ** 2)
    kernel /= float(kernel.sum())
    pad_mode = 'wrap' if mode == 'wrap' else 'edge'
    return np.convolve(np.pad(x, radius, mode=pad_mode), kernel, mode='valid')


def _maximum_filter1d_3(arr: np.ndarray, mode: str = 'wrap') -> np.ndarray:
    """Pure-NumPy 3-tap 1D maximum filter matching scipy.ndimage.maximum_filter1d(..., size=3)."""
    x = np.asarray(arr, dtype=float)
    if len(x) == 0:
        return x.copy()
    pad_mode = 'wrap' if mode == 'wrap' else 'edge'
    p = np.pad(x, 1, mode=pad_mode)
    return np.maximum(np.maximum(p[:-2], p[1:-1]), p[2:])

from ...core.contracts import EnergyPolicy
from ...core.qss import (
    GRAVITY, STEP_M, FZ_REF_N, MIN_FZ_GRAVITY_FRAC, ROLLING_RESISTANCE_COEFF,
    WHEEL_RADIUS_M, SPEED_LUT_MAX_MPS, DRIVE_STEPS_PER_MPS, SpeedSolution3D,
    _accepted_harvest, qss_crest_speed, qss_apex_speeds, solve_grid,
)

PARTIAL_XMODE_ERS_CAP_W = 250_000.0  # F1Aero+0x19ac (car.md:1102, PR #477 verified)

# Default VTF FuelTank baselines when constructed synthetically
_DEFAULT_FUEL_TANK_BY_GROUP: dict[str, dict[str, float]] = {
    'f1_2025': dict(FuelBsfcMin=4.75e-5, FuelBsfcMax=4.83e-5, FuelOptimalRevs=1250.0, FuelOptimalTorque=500.0, FuelRevsLinear=0.019, FuelTorqueLinear=0.056),
    'f1_2026': dict(FuelBsfcMin=4.60e-5, FuelBsfcMax=4.66e-5, FuelOptimalRevs=1220.0, FuelOptimalTorque=380.0, FuelRevsLinear=0.019, FuelTorqueLinear=0.050),
    'f2_2024': dict(FuelBsfcMin=8.20e-5, FuelBsfcMax=8.30e-5, FuelOptimalRevs=660.0, FuelOptimalTorque=570.0, FuelRevsLinear=0.010, FuelTorqueLinear=0.015),
    'f2_2025': dict(FuelBsfcMin=8.20e-5, FuelBsfcMax=8.30e-5, FuelOptimalRevs=660.0, FuelOptimalTorque=570.0, FuelRevsLinear=0.010, FuelTorqueLinear=0.015),
    'f2_2026': dict(FuelBsfcMin=8.20e-5, FuelBsfcMax=8.30e-5, FuelOptimalRevs=660.0, FuelOptimalTorque=570.0, FuelRevsLinear=0.010, FuelTorqueLinear=0.015),
}

# F1 2025 player presets. Only the package-independent parser and unknown
# packages use this fallback. Named AI presets are resolved by ai_wing_setup.
WING_PRESETS_BY_DOWNFORCE: dict[str, tuple[float, float]] = {
    'very_low': (0.0, 0.0),      # max_speed
    'low': (12.0, 12.0),         # med_speed
    'medium': (23.0, 23.0),      # balanced
    'high': (36.0, 36.0),        # med_downforce
    'very_high': (48.0, 48.0),   # max_downforce
}

# Legacy settings-only snapshots lack both ride-height curves. These estimates
# are not substitutes for the team's actual VTF when the curves are present.
_BODY_CL_BASELINES: dict[str, tuple[float, float]] = {
    'f1_2025': (0.82, 1.15),
    'f1_2026': (0.62, 0.95),
    'f2_2024': (0.38, 0.58),
    'f2_2025': (0.38, 0.58),
    'f2_2026': (0.38, 0.58),
}

# Calibrated tyre-group physical constants:
# (q_lift, q_drag, mu_lat0, mu_drv0, mu_brk0, k_load, eta_trans, eta_brake, wheelbase_k)
# These are effective VP parameters. Steam 1.27 StepVehicle uses a common
# clean-air factor for body lift and drag (0x1446dfd98, 0x1446e07ac).
_TYRE_GROUP_PHYSICS: dict[str, tuple[float, float, float, float, float, float, float, float, float]] = {
    # Effective QSS coefficients for VTF cars, fitted against EA VP rows
    # 2025 and F2 drag rebased to closed AI medium wings (vp_tyre_aero_20261216).
    'f1_2025': (0.9384, 0.759, 1.74, 1.64, 2.24, 0.060, 0.95, 0.82, 2.85),
    'f1_2026': (0.8346, 0.8056, 1.835, 1.65, 2.22, 0.080, 0.95, 0.82, 2.22),
    'f2_2024': (0.74, 0.709, 1.81, 1.56, 2.02, 0.080, 0.91, 0.80, 1.45),
    'f2_2025': (0.74, 0.709, 1.81, 1.56, 2.02, 0.080, 0.91, 0.80, 1.45),
    'f2_2026': (0.74, 0.709, 1.81, 1.56, 2.02, 0.080, 0.91, 0.80, 1.45),
}

# Import after module constants so transitive imports (ai_profiles -> ai_multiclass_brakes_vp -> VD.STEP_M) never race.
from . import vehicle_powertrain as VP  # noqa: E402


def _lift_curve(curves: Mapping, axle: str, kind: str) -> np.ndarray:
    try:
        points = np.asarray(curves[axle], dtype=float)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError(f'Invalid {kind} spline for {axle}') from exc
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0)):
        raise ValueError(f'Invalid {kind} spline for {axle}')
    return points


def _ride_aero_data(vdict: Mapping) -> dict | None:
    """Keep legacy snapshots usable without inventing rake or reference geometry."""
    curves = vdict.get('ride_aero')
    data = {}
    if 'CentreOfDragYOffset' in vdict['aero']:
        y = vdict['aero']['CentreOfDragYOffset']
        if isinstance(y, bool) or not isinstance(y, (str, float, int)) or not math.isfinite(float(y)):
            raise ValueError('Invalid CentreOfDragYOffset')
        data['CentreOfDragYOffset'] = float(y)
    for axle in ('front', 'rear'):
        if curves is not None:
            data[axle] = _lift_curve(curves, axle, 'chassis rake').tolist()
        lo = f'm_aero_min_{axle}_height'
        hi = f'm_aero_max_{axle}_height'
        for key in (lo, hi, f'AeroReferenceOffset{axle.title()}Z'):
            if key in vdict['aero']:
                raw = vdict['aero'][key]
                if (not isinstance(raw, (str, float, int)) or isinstance(raw, bool)
                        or not math.isfinite(float(raw))):
                    raise ValueError(f'Invalid ride-height scalar {key}')
                data[key] = float(raw)
        if lo in data and hi in data and data[lo] >= data[hi]:
            raise ValueError(f'Invalid ride-height range for {axle}')
    return data or None


def _canonical_tyre_group(package: str, tyre_group: str | None) -> str:
    if tyre_group:
        tg = str(tyre_group).strip().lower()
        if tg in _TYRE_GROUP_PHYSICS:
            return tg
        if '2026' in tg and 'f2' not in tg:
            return 'f1_2026'
        if 'f2' in tg:
            return 'f2_2025'
    pkg = str(package or '').lower()
    if 'f1_2026' in pkg:
        return 'f1_2026'
    if pkg.startswith('f2_'):
        for y in ('2024', '2025', '2026'):
            if y in pkg:
                return f'f2_{y}'
        return 'f2_2025'
    return 'f1_2025'


@dataclasses.dataclass(frozen=True)
class WingSetup:
    front_wing: float
    rear_wing: float
    preset_name: str | None = None

    @classmethod
    def from_spec(cls, spec: 'WingSetup | str | Sequence[float] | float | None') -> 'WingSetup':
        if spec is None:
            fw, rw = WING_PRESETS_BY_DOWNFORCE['medium']
            return cls(front_wing=fw, rear_wing=rw, preset_name='medium')
        if isinstance(spec, cls):
            return spec
        if isinstance(spec, str):
            key = spec.strip().lower()
            if key not in WING_PRESETS_BY_DOWNFORCE:
                raise ValueError(f'Unknown downForceLevel / wing preset: {spec!r}')
            fw, rw = WING_PRESETS_BY_DOWNFORCE[key]
            return cls(front_wing=fw, rear_wing=rw, preset_name=key)
        if isinstance(spec, (int, float)) and not isinstance(spec, bool):
            val = float(spec)
            if not (math.isfinite(val) and 0.0 <= val <= 50.0):
                raise ValueError('Wing setting must be finite in [0, 50]')
            return cls(front_wing=val, rear_wing=val)
        if isinstance(spec, (list, tuple, np.ndarray)) and len(spec) == 2:
            fw, rw = float(spec[0]), float(spec[1])
            if not (math.isfinite(fw) and math.isfinite(rw) and 0.0 <= fw <= 50.0 and 0.0 <= rw <= 50.0):
                raise ValueError('Front/rear wing settings must be finite in [0, 50]')
            return cls(front_wing=fw, rear_wing=rw)
        raise ValueError(f'Unsupported wing_setup specification: {spec!r}')


@dataclasses.dataclass
class CarAeroChassisProfile:
    package: str
    car: str
    year: int
    tyre_physics_group: str
    base_mass_kg: float
    fuel_capacity_kg: float
    body_drag_min: float
    body_drag_max: float
    front_lift_mult: float
    rear_lift_mult: float
    body_cl_front_base: float
    body_cl_rear_base: float
    fw_col: tuple[float, float, float]
    fw_cod: tuple[float, float, float]
    rw_col: tuple[float, float, float]
    rw_cod: tuple[float, float, float]
    wing_front_force_open: float
    wing_front_drag_open: float
    wing_rear_force_open: float
    wing_rear_drag_open: float
    num_front_wing_settings: int
    num_rear_wing_settings: int
    ice_power_spline: np.ndarray
    peak_ice_power_w: float
    final_drive: float
    gear_ratios: tuple[float, ...]
    ers_modes: dict[int, dict]
    speed_deploy_spline: np.ndarray | None
    speed_override_spline: np.ndarray | None
    q_aero: float
    q_drag: float
    mu_lat0: float
    mu_drv0: float
    mu_brk0: float
    k_load: float
    eta_trans: float
    eta_brake: float
    wheelbase_k: float
    body_drag_ride_ratio: float = 0.22
    wheel_radius_front_m: float | None = None
    wheel_radius_rear_m: float | None = None
    brake_front_nm: float | None = None
    brake_rear_nm: float | None = None
    brake_pressure: float = 1.0
    max_brake_torque_mguk_nm: float | None = None
    ers_common: dict = dataclasses.field(default_factory=dict)
    ers_tracks: dict = dataclasses.field(default_factory=dict, repr=False)
    _ers_defaults: tuple | None = dataclasses.field(default=None, repr=False, compare=False)
    fuel_tank: dict = dataclasses.field(default_factory=dict)
    fuel_ecu: dict = dataclasses.field(default_factory=dict)
    tyre_downslope: dict = dataclasses.field(default_factory=dict)
    vtf_source: str | None = None
    vtf_xml_sha256: str | None = None
    limiter_rotation_rate: float | None = None  # rad/s, before FuelECU revs scaling
    max_limiter_rate_factor: float = 1.0
    handling_version: str | None = None
    ers_override_available: bool | None = None
    wheel_geometry: dict | None = None
    tyre_pressure: dict | None = None
    ride_aero: dict | None = None
    ride_height_lift_splines: dict | None = None
    suspension: dict | None = None
    suspension_axis: dict | None = None
    brake_setup: dict | None = None
    # Retain provenance across for_track(). XML-only profiles are isolated.
    asset_root: Path | None = dataclasses.field(default=None, repr=False, compare=False)
    ers_power_basis: str = 'vp'  # Existing VP calibration or an explicit shaft-power comparison.
    coast_braking: dict | None = dataclasses.field(default=None, repr=False)
    upshift: dict | None = dataclasses.field(default=None, repr=False)  # VTF automatic gearbox data
    gear_schedule: str = 'envelope'  # Best power at each speed, or the 'native' AI upshift speeds.
    _power_cache: dict = dataclasses.field(default_factory=dict, init=False, repr=False, compare=False)
    _gear_cache: dict = dataclasses.field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.ers_power_basis not in ('vp', 'shaft'):
            raise ValueError('Unknown ERS power basis')
        if self.ers_power_basis == 'shaft':
            _ = self.deploy_efficiency
        if self.gear_schedule not in ('envelope', 'native'):
            raise ValueError('Unknown gear schedule')
        if self.gear_schedule == 'native':
            _ = self.upshift_speeds_mps
        if self.handling_version not in (None, 'handling2025', 'handling2026'):
            raise ValueError('Unknown native HandlingVersion')
        if self.ers_override_available is not None and not isinstance(self.ers_override_available, bool):
            raise ValueError('Invalid native ERS OverrideModeAvailable')
        # Backfill tyre-group defaults when constructed synthetically without VTF BrakeECU/FuelTank fields
        tg = _canonical_tyre_group(self.package, self.tyre_physics_group)
        bf_d, br_d, mguk_d, rf_d, rr_d = VP.DEFAULT_BRAKES_BY_GROUP[tg]
        if self.package == 'f1_safetycar_package' or 'safety_car' in str(self.car):
            bf_d, br_d, mguk_d, rf_d, rr_d = (2600.0, 1800.0, 0.0, 0.350, 0.350)
        if not self.fuel_tank:
            self.fuel_tank = dict(_DEFAULT_FUEL_TANK_BY_GROUP[tg])
        if self.brake_front_nm is None:
            self.brake_front_nm = bf_d
        if self.brake_rear_nm is None:
            self.brake_rear_nm = br_d
        if self.max_brake_torque_mguk_nm is None:
            self.max_brake_torque_mguk_nm = mguk_d if self.has_ers else 0.
        if self.wheel_radius_front_m is None:
            self.wheel_radius_front_m = rf_d
        if self.wheel_radius_rear_m is None:
            self.wheel_radius_rear_m = rr_d

    @property
    def uses_2026_handling(self) -> bool:
        # F2 2026 still declares handling2025. Only old JSON and synthetic
        # profiles can lack the validated native HandlingVersion.
        if self.handling_version is not None:
            return self.handling_version == 'handling2026'
        return self.year >= 2026 and self.package == 'f1_2026_vehicle_package'

    @property
    def supports_xmode(self) -> bool:
        return self.uses_2026_handling

    @property
    def has_ers(self) -> bool:
        return bool(self.ers_modes)

    @property
    def has_ers_override(self) -> bool:
        available = self.ers_override_available
        return self.has_ers and (self.uses_2026_handling if available is None else available)

    @property
    def deploy_limit_j(self) -> float | None:
        """A missing lap allowance does not mean that deployment is disabled."""
        value = self.ers_common.get('DeployLimitMGUK')
        if value is None:
            return None
        if isinstance(value, (bool, np.bool_)) or not math.isfinite(float(value)) or float(value) < 0.:
            raise ValueError('Invalid DeployLimitMGUK')
        return float(value)

    @property
    def native_deploy_efficiency(self) -> float:
        """Steam 1.27 inherits K recovery efficiency if the deploy tag is absent."""
        common = self.ers_common
        value = common.get('EnergyDeployEfficiencyMGUK', common.get('EnergyHarvestEfficencyMGUK', 1.))
        if isinstance(value, (bool, np.bool_)) or value is None or not 0. < float(value) <= 1.:
            raise ValueError('Invalid EnergyDeployEfficiencyMGUK')
        return float(value)

    @property
    def deploy_efficiency(self) -> float:
        """Retain the original gross-work calibration on older VP profiles."""
        if self.ers_power_basis == 'vp' and 'EnergyDeployEfficiencyMGUK' not in self.ers_common:
            return 1.
        return self.native_deploy_efficiency

    @property
    def traction_ers_factor(self) -> float:
        """Convert positive source watts to the selected QSS traction basis."""
        return self.deploy_efficiency if self.ers_power_basis == 'shaft' else 1.

    def with_shaft_ers(self) -> 'CarAeroChassisProfile':
        """Use physical positive MGU-K shaft watts, keeping the cached VP profile unchanged."""
        if self.ers_power_basis == 'shaft':
            return self
        return dataclasses.replace(self, ers_power_basis='shaft')

    def for_track(self, track_code: str, ers: Mapping | None = None) -> 'CarAeroChassisProfile':
        """Resolve one verified binding without mutating the cached team VTF."""
        if not self.has_ers or not (self.ers_tracks or self.uses_2026_handling or self._ers_defaults):
            return self
        from .ers_binding import TrackERS
        key = ers.entry(track_code, self.ers_tracks) if isinstance(ers, TrackERS) else track_code
        changes = dict(self.ers_tracks.get(key, {}))
        # Only scalar fields supported by Swofty's manifest can override the native track.
        for field in ('MediumDeployFactor', 'HotLapDeployFactor', 'MediumDerateFactor',
                      'HotLapDerateFactor', 'HarvestLimitMGUK',
                      'HarvestLimitQualifyingMGUK', 'HarvestTorqueFactor'):
            if ers and field in ers:
                value = ers[field]
                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f'Invalid ERS setting {field} for {track_code}') from exc
                valid = -5. <= number <= 5. if field == 'HarvestTorqueFactor' else number >= 0.
                if isinstance(value, (bool, np.bool_)) or not math.isfinite(number) or not valid:
                    raise ValueError(f'Invalid ERS setting {field} for {track_code}')
                changes[field] = number
        if not changes and self._ers_defaults is None:
            return self
        base = self._ers_defaults or (self.ers_common, self.speed_deploy_spline, self.speed_override_spline)
        def curve(name, default):
            return np.asarray(changes.pop(name), dtype=float) if name in changes else default
        deploy = curve('SpeedDeploySpline', base[1])
        override = curve('SpeedDeployOverrideSpline', base[2])
        return dataclasses.replace(self, _ers_defaults=base, ers_common={**base[0], **changes},
                                   speed_deploy_spline=deploy, speed_override_spline=override)

    @classmethod
    def from_vehicle_dict(
        cls,
        vdict: Mapping,
        *,
        body_cl_override: tuple[float, float] | None = None,
    ) -> 'CarAeroChassisProfile':
        from .wheel_loads import validate_geometry
        from .suspension_setup import validate_suspension
        from .suspension_axis import validate_axis
        from .brake_setup import validate_brakes

        pkg = str(vdict.get('package', 'f1_2025_vehicle_package'))
        car = str(vdict.get('car', 'generic'))
        year = int(vdict.get('year', 2026 if '2026' in pkg else 2025))
        tgroup = _canonical_tyre_group(pkg, vdict.get('tyre_physics_group'))
        aero = VP.aero_scalars(vdict['aero'])
        lift_curves = None
        if 'ride_height_lift_splines' in vdict:
            lift_curves = {axle: _lift_curve(vdict['ride_height_lift_splines'], axle, 'ride-height')
                           for axle in ('front', 'rear')}
        if body_cl_override is not None:
            b_front, b_rear = body_cl_override
        elif lift_curves is not None:
            # Compressed-floor proxy for VP and QSS without measured clearance.
            b_front = np.percentile(lift_curves['front'][:, 1], 90.)
            b_rear = np.percentile(lift_curves['rear'][:, 1], 90.)
        else:
            b_front, b_rear = _BODY_CL_BASELINES[tgroup]
        q_aero, q_drag, mu_lat0, mu_drv0, mu_brk0, k_load, eta_trans, eta_brake, wb_k = _TYRE_GROUP_PHYSICS[tgroup]
        bf_d, br_d, mguk_d, rf_d, rr_d = VP.DEFAULT_BRAKES_BY_GROUP[tgroup]

        ice_sp = np.asarray(vdict['ICE_power_spline'], dtype=float)
        peak_ice = float(vdict.get('peak_base_ICE_power_w', float(np.max(ice_sp[:, 1]))))
        fd = float(vdict.get('final_drive', 3.5 if pkg.startswith('f1_') else 3.1))
        raw_gears = vdict.get('gear_ratios') or (
            [3.2, 2.35, 1.85, 1.52, 1.30, 1.14, 1.02, 0.93]
            if pkg.startswith('f1_')
            else [3.635, 2.538, 1.944, 1.575, 1.325, 1.130]
        )
        gears = tuple(float(g) for g in raw_gears if float(g) > 0.0)

        modes_in = vdict.get('modes') or {}
        ers_modes: dict[int, dict] = {}
        for k, mval in modes_in.items():
            ers_modes[int(k)] = dict(mval)

        common_ers = dict(vdict.get('common_ERS') or {})
        brake_ecu = dict(vdict.get('brake_ECU') or {})
        ft_model = dict(vdict.get('fuel_tank') or _DEFAULT_FUEL_TANK_BY_GROUP[tgroup])
        if 'fuel_bsfc' in vdict and len(vdict['fuel_bsfc']) >= 2 and 'fuel_tank' not in vdict:
            ft_model['FuelBsfcMin'] = float(vdict['fuel_bsfc'][0])
            ft_model['FuelBsfcMax'] = float(vdict['fuel_bsfc'][1])
        fuel_ecu = dict(vdict.get('fuel_ECU') or {})
        tyre_ds = dict(vdict.get('tyre_downslope') or {})

        r_front = float(vdict.get('tyre_radius_front_m', rf_d))
        r_rear = float(vdict.get('tyre_radius_rear_m', rr_d))
        b_front_nm = float(brake_ecu.get('BrakeFront', bf_d))
        b_rear_nm = float(brake_ecu.get('BrakeRear', br_d))
        # AI race/quali setup applies brake_pressure = 1.0 (car.md:991, T113)
        b_press = max(float(brake_ecu.get('BrakePressure', 1.0)), 1.0)
        mguk_brk_nm = float(common_ers.get('MaxBrakeTorqueMGUK', mguk_d if ers_modes else 0.0))

        sds = vdict.get('speed_deploy_spline')
        sos = vdict.get('speed_override_spline')
        return cls(
            package=pkg,
            car=car,
            year=year,
            handling_version=vdict.get('handling_version'),
            ers_override_available=vdict.get('ers_override_available'),
            wheel_geometry=validate_geometry(vdict.get('wheel_geometry')),
            suspension=validate_suspension(vdict.get('suspension')),
            suspension_axis=validate_axis(vdict.get('suspension_axis')),
            brake_setup=validate_brakes(vdict.get('brake_setup')),
            tyre_pressure=vdict.get('tyre_pressure'),
            ride_aero=_ride_aero_data(vdict),
            ride_height_lift_splines={k: v.tolist() for k, v in lift_curves.items()} if lift_curves else None,
            tyre_physics_group=tgroup,
            base_mass_kg=float(vdict['base_mass_kg']),
            fuel_capacity_kg=float(vdict.get('fuel_capacity_kg', 110.0)),
            body_drag_min=aero['BodyDragCoeffMin'],
            body_drag_max=aero['BodyDragCoeffMax'],
            front_lift_mult=aero['FrontCoeffLiftMultiplier'],
            rear_lift_mult=aero['RearCoeffLiftMultiplier'],
            body_cl_front_base=float(b_front),
            body_cl_rear_base=float(b_rear),
            fw_col=(aero['FrontWingCoL0'], aero['FrontWingCoL1'], aero['FrontWingCoL2']),
            fw_cod=(aero['FrontWingCoD0'], aero['FrontWingCoD1'], aero['FrontWingCoD2']),
            rw_col=(aero['RearWingCoL0'], aero['RearWingCoL1'], aero['RearWingCoL2']),
            rw_cod=(aero['RearWingCoD0'], aero['RearWingCoD1'], aero['RearWingCoD2']),
            wing_front_force_open=aero['m_aero_wing_front_force'],
            wing_front_drag_open=aero['m_aero_wing_front_drag'],
            wing_rear_force_open=aero['m_aero_wing_rear_force'],
            wing_rear_drag_open=aero['m_aero_wing_rear_drag'],
            num_front_wing_settings=int(round(aero['NumFrontWingSettings'])),
            num_rear_wing_settings=int(round(aero['NumRearWingSettings'])),
            ice_power_spline=ice_sp,
            peak_ice_power_w=peak_ice,
            limiter_rotation_rate=vdict.get('limiter_rotation_rate'),
            max_limiter_rate_factor=float(vdict.get('max_limiter_rate_factor', 1.0)),
            final_drive=fd,
            gear_ratios=gears,
            ers_modes=ers_modes,
            speed_deploy_spline=None if sds is None else np.asarray(sds, dtype=float),
            speed_override_spline=None if sos is None else np.asarray(sos, dtype=float),
            q_aero=q_aero,
            q_drag=q_drag,
            mu_lat0=mu_lat0,
            mu_drv0=mu_drv0,
            mu_brk0=mu_brk0,
            k_load=k_load,
            eta_trans=eta_trans,
            eta_brake=eta_brake,
            wheelbase_k=wb_k,
            wheel_radius_front_m=r_front,
            wheel_radius_rear_m=r_rear,
            brake_front_nm=b_front_nm,
            brake_rear_nm=b_rear_nm,
            brake_pressure=b_press,
            max_brake_torque_mguk_nm=mguk_brk_nm,
            ers_common=common_ers,
            ers_tracks=vdict.get('ers_tracks', {}),
            coast_braking=vdict.get('coast_braking'),
            upshift=vdict.get('upshift'),
            fuel_tank=ft_model,
            fuel_ecu=fuel_ecu,
            tyre_downslope=tyre_ds,
        )

    @classmethod
    def from_vtf_xml(cls, xml_text: str, *, package: str, car: str) -> 'CarAeroChassisProfile':
        if package.startswith('f2_'):
            vdict = VP.f2_settings(xml_text, expected_group=package.removesuffix('_vehicle_package'))
        else:
            vdict = VP.settings(xml_text)
        vdict = dict(package=package, car=car, **vdict)
        profile = cls.from_vehicle_dict(vdict)
        profile.vtf_xml_sha256 = hashlib.sha256(xml_text.encode('utf-8')).hexdigest()
        profile.vtf_source = f'VTF XML sha256:{profile.vtf_xml_sha256}'
        return profile

    def ride_coordinates(self, ride_heights_m, wheelbase_m=None):
        """Return signed rake in m and the two normalized VTF lookup positions."""
        if (not isinstance(ride_heights_m, (tuple, list, np.ndarray))
                or getattr(ride_heights_m, 'ndim', 1) == 0 or len(ride_heights_m) != 2):
            raise ValueError('Expected ride_heights_m=(front_m, rear_m)')
        heights = tuple(np.asarray(x) for x in ride_heights_m)
        if any(x.dtype.kind not in 'iuf' or not x.size for x in heights):
            raise ValueError('Expected numeric front and rear ride heights in metres')
        front, rear = np.broadcast_arrays(*(x.astype(float, copy=False) for x in heights))
        if not np.isfinite(front).all() or not np.isfinite(rear).all():
            raise ValueError('Expected finite front and rear ride heights in metres')
        data = self.ride_aero
        if not data or not self.ride_height_lift_splines:
            raise ValueError('Explicit ride heights require VTF lift, rake and ride-height data')
        if wheelbase_m is None:
            wheelbase_m = (self.wheel_geometry or {}).get('wheelbase_m')
        if (np.ndim(wheelbase_m) != 0 or np.asarray(wheelbase_m).dtype.kind not in 'iuf'
                or not math.isfinite(float(wheelbase_m)) or float(wheelbase_m) <= 0.):
            raise ValueError('Expected a positive finite wheelbase_m')
        # Steam v1.27 0x1446cd870 / 0x1446cdad0. Rake uses the original
        # axle heights. Only the two positions at the aero references clamp.
        rake = rear - front
        def coordinate(axle, height):
            try:
                lo, hi = data[f'm_aero_min_{axle}_height'], data[f'm_aero_max_{axle}_height']
                offset_z = data[f'AeroReferenceOffset{axle.title()}Z']
            except KeyError as exc:
                raise ValueError(f'Missing VTF ride-height geometry for {axle}') from exc
            adjusted = height - offset_z * rake / float(wheelbase_m)
            return (np.clip(adjusted, lo, hi) - lo) / (hi - lo)
        return rake,coordinate('front',front),coordinate('rear',rear)

    def _ride_body(self, ride_heights_m, wheelbase_m):
        """Return unscaled body lift on both axles and the native body drag ratio."""
        if ride_heights_m is None:
            if wheelbase_m is not None:
                raise ValueError('wheelbase_m requires explicit ride_heights_m')
            return self.body_cl_front_base, self.body_cl_rear_base, self.body_drag_ride_ratio
        rake,ratio_f,ratio_r = self.ride_coordinates(ride_heights_m,wheelbase_m)

        def axle_body(axle, ratio):
            lift = _lift_curve(self.ride_height_lift_splines, axle, 'ride-height')
            correction = _lift_curve(self.ride_aero, axle, 'chassis rake')
            return np.interp(ratio, *lift.T) + np.interp(rake, *correction.T)

        f = axle_body('front', ratio_f)
        r = axle_body('rear', ratio_r)
        # 0x1446e0844..0x1446e085c: there is no second clamp on this blend.
        return f, r, 1.5 * ratio_r - 0.5 * ratio_f

    def with_ride_heights(self, front_m: float, rear_m: float, *, wheelbase_m: float | None = None):
        """Use one measured pair of axle clearances throughout a solve, leaving the VTF unchanged."""
        if np.ndim(front_m) or np.ndim(rear_m):
            raise ValueError('with_ride_heights requires scalar axle heights')
        f, r, ratio = self._ride_body((front_m, rear_m), wheelbase_m)
        return dataclasses.replace(self, body_cl_front_base=float(f), body_cl_rear_base=float(r),
                                   body_drag_ride_ratio=float(ratio))

    def _aero_components(self, wing_setup, front_open, rear_open, ride_heights_m, wheelbase_m):
        ws = ai_wing_setup(self.package, wing_setup)
        if not self.supports_xmode:
            front_open = np.zeros_like(front_open) if np.ndim(front_open) else 0.
        sfw = float(np.clip(ws.front_wing, 0.0, self.num_front_wing_settings))
        srw = float(np.clip(ws.rear_wing, 0.0, self.num_rear_wing_settings))

        # Car_F1Aero_OnReset (0x1446c9680): lift = CoL0 + CoL1*s + (CoL2*s)^2 (squared product!)
        l_fw0 = self.fw_col[0] + self.fw_col[1] * sfw + (self.fw_col[2] * sfw) ** 2
        l_rw0 = self.rw_col[0] + self.rw_col[1] * srw + (self.rw_col[2] * srw) ** 2
        d_fw0 = self.fw_cod[0] + self.fw_cod[1] * sfw + (self.fw_cod[2] * sfw) ** 2
        d_rw0 = self.rw_cod[0] + self.rw_cod[1] * srw + (self.rw_cod[2] * srw) ** 2

        body_f, body_r, drag_ratio = self._ride_body(ride_heights_m, wheelbase_m)
        cd_body = self.body_drag_min + drag_ratio * (self.body_drag_max - self.body_drag_min)
        wing_f = l_fw0 * (1.0 + (self.wing_front_force_open - 1.0) * front_open)
        wing_r = l_rw0 * (1.0 + (self.wing_rear_force_open - 1.0) * rear_open)
        cd = (
            cd_body
            + d_fw0 * (1.0 + (self.wing_front_drag_open - 1.0) * front_open)
            + d_rw0 * (1.0 + (self.wing_rear_drag_open - 1.0) * rear_open)
        )
        return body_f * self.front_lift_mult, body_r * self.rear_lift_mult, wing_f, wing_r, cd

    def axle_aero_coefficients(
        self,
        wing_setup: WingSetup | str | Sequence[float] | float = 'medium',
        front_open: np.ndarray | float = 0.0,
        rear_open: np.ndarray | float = 0.0,
        *,
        ride_heights_m=None,
        wheelbase_m: float | None = None,
    ):
        """Front and rear lift including their wings, and total vehicle drag.

        Supply (front, rear) axle clearances in metres, either scalar or
        broadcastable arrays. The VTF rest-position wheelbase is a fallback
        when the live axle spacing is unknown.
        """
        f, r, fw, rw, cd = self._aero_components(
            wing_setup, front_open, rear_open, ride_heights_m, wheelbase_m)
        if np.ndim(cd):
            return tuple(np.broadcast_arrays(f + fw, r + rw, cd))
        return f + fw, r + rw, cd

    def aero_coefficients(
        self,
        wing_setup: WingSetup | str | Sequence[float] | float = 'medium',
        front_open: np.ndarray | float = 0.0,
        rear_open: np.ndarray | float = 0.0,
        *,
        ride_heights_m=None,
        wheelbase_m: float | None = None,
    ) -> tuple[np.ndarray | float, np.ndarray | float]:
        """Total lift and drag. Unknown axle heights retain the calibrated body estimates."""
        f, r, fw, rw, cd = self._aero_components(
            wing_setup, front_open, rear_open, ride_heights_m, wheelbase_m)
        # Preserve the order of addition in existing VP, OCP and scalar QSS runs.
        return f + r + fw + rw, cd

    def _ice_key(self) -> tuple:
        return (self.limiter_rotation_rate, self.max_limiter_rate_factor,
                self.fuel_ecu.get('FuelRevsScaleStandard', 1.0), self.wheel_radius_rear_m,
                self.final_drive, tuple(self.gear_ratios), _spline_key(self.ice_power_spline),
                None if self.gear_schedule == 'envelope' else tuple(self.upshift_speeds_mps))

    @property
    def upshift_speeds_mps(self) -> np.ndarray:
        """Zero-slip speeds at which the AI gearbox leaves gears 1..n-1."""
        up = (self.upshift or {}).get('multiples', ())
        if len(up) != len(self.gear_ratios) - 1 or not len(up) or self.limiter_rotation_rate is None:
            raise ValueError('Native upshifts need one VTF multiple per gear below the top and a rev limiter')
        curve = np.asarray(self.ice_power_spline, dtype=float)
        scale = self.fuel_ecu.get('FuelRevsScaleStandard', 1.0)
        peak = curve[np.argmax(curve[:, 1]), 0] * scale
        ratio = np.asarray(self.gear_ratios[:-1]) * self.final_drive
        speeds = np.minimum(peak * np.asarray(up, dtype=float), self.limiter_rotation_rate * scale)
        speeds = speeds * max(float(self.wheel_radius_rear_m), .20) / ratio
        if np.any(np.diff(speeds) <= 0.):
            raise ValueError('Native upshift speeds must increase')
        return speeds

    def engine_mass_lut(self) -> np.ndarray:
        """Engine inertia reduced to the driven wheels, in kg on the drive LUT speeds."""
        gear = self._gear_ice_tables(steps_per_mps=DRIVE_STEPS_PER_MPS)[0]
        ratio = np.asarray(self.gear_ratios, dtype=float) * self.final_drive / max(float(self.wheel_radius_rear_m), .20)
        return float(self.upshift['engine_inertia_kgm2']) * ratio[gear]**2

    def limiter_speeds_mps(self) -> tuple[float, float] | None:
        """Top-gear speeds at throttle cut onset and full cut, assuming zero slip."""
        if self.limiter_rotation_rate is None:
            return None
        limit = self.limiter_rotation_rate * self.fuel_ecu.get('FuelRevsScaleStandard', 1.0)
        onset = limit * self.wheel_radius_rear_m / (self.final_drive * self.gear_ratios[-1])
        return onset, onset * (1.0 + 0.1 * (self.max_limiter_rate_factor - 1.0))

    def ice_cut_cell(self):
        """LUT cell containing top-gear full cut, its speed and interpolation correction.

        For a smooth throttle ramp ending at fractional index u the ICE weight
        is max(1-f/u, 0), so subtract min(f*(1/u-1), 1-f) from the normal 1-f.
        For an instantaneous cut extrapolate the powered side to a virtual
        right endpoint, then switch to zero exactly at the physical threshold.
        """
        limits = self.limiter_speeds_mps()
        if limits is None or limits[1] >= SPEED_LUT_MAX_MPS + 1:
            return -1, math.inf, None, 0.
        onset, full = limits
        index = full * DRIVE_STEPS_PER_MPS
        node = math.ceil(index) - 1
        fraction = index - node
        if full == onset:
            left = float(self.drive_lut(ers_mode=0)[node])
            edge = float(self.ice_power_w(math.nextafter(full, -math.inf)))
            return node, full, None, left + (edge-left) / fraction
        if fraction == 1.:
            return -1, math.inf, None, 0.  # A smooth ramp already ends at a LUT knot.
        return node, full, 1. / fraction - 1., 0.

    def ice_lut_at(self, speed):
        """Interpolate shaft power for the QSS energy balance as in the drive sweeps."""
        lut = self.drive_lut(ers_mode=0)
        axis = np.arange(len(lut), dtype=float)
        node, full, slope, hard_right = self.ice_cut_cell()
        if slope is not None:
            axis[node+1] = full * DRIVE_STEPS_PER_MPS
        elif node >= 0:
            lut = lut.copy()
            lut[node+1] = hard_right
        watts = np.interp(np.asarray(speed) * DRIVE_STEPS_PER_MPS, axis, lut)
        return np.where(np.asarray(speed) >= full, 0., watts) if node >= 0 else watts

    def _gear_ice_tables(self, *, steps_per_mps: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cache gear index, shaft rad/s and base ICE watts for each speed grid."""
        key = (steps_per_mps, self._ice_key())
        if key not in self._gear_cache:
            axis = np.arange((SPEED_LUT_MAX_MPS + 1) * steps_per_mps + 1, dtype=float) / steps_per_mps
            self._gear_cache[key] = self._gear_ice_at(axis)
        return self._gear_cache[key]

    def _gear_ice_at(self, speed_mps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vg = np.asarray(speed_mps, dtype=float)
        sp = self.ice_power_spline
        w_min = float(sp[1, 0]) if len(sp) > 1 else 314.0
        w_shift_max = float(sp[-2, 0]) if len(sp) > 3 else float(sp[-1, 0])
        r_rear = max(float(self.wheel_radius_rear_m), 0.20)
        limiter = self.limiter_rotation_rate
        if limiter is not None:
            scale = self.fuel_ecu.get('FuelRevsScaleStandard', 1.0)
            limit = limiter * scale
            # Steam 1.0.145.2472, 0x14468b48b..4d9. Only one tenth of the
            # overspeed margin is used for throttle cut. The shaft limit at
            # 0x14468b7ee is separate. QSS omits the sub-frame cut timer.
            cut_factor = 1.0 + 0.1 * (self.max_limiter_rate_factor - 1.0)
        if self.gear_schedule == 'native':
            gear = np.searchsorted(self.upshift_speeds_mps, vg, side='right')
            ratio = np.asarray(self.gear_ratios, dtype=float)[gear] * self.final_drive
            omega = np.maximum(vg / r_rear * ratio, w_min * scale)
            onset = limit * r_rear / ratio
            throttle = (np.clip((onset * cut_factor - vg) / (onset * (cut_factor - 1.0)), 0., 1.)
                        if cut_factor > 1.0 else (vg < onset).astype(float))
            omega = np.minimum(omega, limit * self.max_limiter_rate_factor)
            return gear, omega, np.interp(omega / scale, sp[:, 0], sp[:, 1]) * throttle
        p_ice = np.full_like(vg, -1.0)
        best_gear = np.zeros_like(vg, dtype=np.intp)
        best_omega = np.full_like(vg, w_min)
        for g_idx, g_ratio in enumerate(self.gear_ratios):
            tot_ratio = g_ratio * self.final_drive
            if limiter is None:
                # Legacy/synthetic profiles have no measured cutoff.
                omega = np.maximum(vg / r_rear * tot_ratio, w_min)
                pw = np.interp(omega, sp[:, 0], sp[:, 1])
                better = (omega <= w_shift_max * 1.03) & (pw > p_ice)
            else:
                omega = np.maximum(vg / r_rear * tot_ratio, w_min * scale)
                onset = limit * r_rear / tot_ratio
                throttle = (np.interp(vg, (onset, onset * cut_factor), (1.0, 0.0))
                            if cut_factor > 1.0 else (vg < onset))
                omega = np.minimum(omega, limit * self.max_limiter_rate_factor)
                pw = np.interp(omega / scale, sp[:, 0], sp[:, 1]) * throttle
                # Keep the highest gear when every gear is past redline.
                better = (pw > p_ice) | ((pw == 0.0) & (p_ice == 0.0))
            p_ice = np.where(better, pw, p_ice)
            best_gear = np.where(better, g_idx, best_gear)
            best_omega = np.where(better, omega, best_omega)
        uncovered = p_ice < 0.0
        if limiter is None and np.any(uncovered) and self.gear_ratios:
            top_idx = len(self.gear_ratios) - 1
            omega_top = np.maximum(vg / r_rear * (self.gear_ratios[top_idx] * self.final_drive), w_min)
            pw_top = np.interp(omega_top, sp[:, 0], sp[:, 1])
            p_ice = np.where(uncovered, pw_top, p_ice)
            best_gear = np.where(uncovered, top_idx, best_gear)
            best_omega = np.where(uncovered, omega_top, best_omega)
        return best_gear, best_omega, p_ice

    def ice_power_w(self, speed_mps, *, engine_efficiency: float = 1.0,
                    fuel_power_scale: float | None = None) -> np.ndarray:
        """Available ICE watts at arbitrary speeds, before transmission losses."""
        scale = self.fuel_ecu.get('FuelPowerScaleStandard', 1.0) if fuel_power_scale is None else fuel_power_scale
        return self._gear_ice_at(speed_mps)[2] * float(engine_efficiency) * float(scale)

    def max_mechanical_brake_force_n(self, *, brake_pressure: float | None = None) -> float:
        """Maximum 4-wheel mechanical + MGU-K braking force (N) from Car_BrakeEcu_ApplyBias (0x144676250, car.md:476)."""
        bp = self.brake_pressure if brake_pressure is None else float(brake_pressure)
        r_f = max(float(self.wheel_radius_front_m), 0.20)
        r_r = max(float(self.wheel_radius_rear_m), 0.20)
        f_caliper = 2.0 * (float(self.brake_front_nm) / r_f + float(self.brake_rear_nm) / r_r) * max(bp, 0.2)
        # Rear MGU-K regenerative braking torque (MaxBrakeTorqueMGUK: 200 Nm 2025, 500 Nm 2026, 0 F2)
        # multiplied through effective rear driveline ratio (~2.5..3.0 across braking gears)
        f_mguk = (float(self.max_brake_torque_mguk_nm) / r_r) * 2.5 if self.has_ers else 0.0
        return float(f_caliper + f_mguk)

    def tyre_downslope_scale(self, speed_mps: np.ndarray | float, wetness: float = 0.0, *, ai: bool = True) -> np.ndarray | float:
        """Exact Car_Tyre_GripScale (0x1446b7240, car.md:1096) wet & wheel-speed downslope multiplier."""
        ds = self.tyre_downslope or {}
        wet_k = float(ds.get('WetnessDownslopeFactorAI' if ai else 'WetnessDownslopeFactor', 0.1))
        spd_k = float(ds.get('SpeedDownslopeFactorAI' if ai else 'SpeedDownslopeFactor', 0.1))
        rot_ref = max(float(ds.get('SpeedDownslopeRotRate', 149.0)), 1.0)
        min_sc = float(ds.get('DownslopeScaleMinimum', 0.75))
        r_r = max(float(self.wheel_radius_rear_m), 0.20)
        w_clamped = min(max(float(wetness) / 0.2, 0.0), 1.0)
        f1 = 1.0 - wet_k * w_clamped
        v_arr = np.asarray(speed_mps, dtype=float)
        rot = np.maximum(v_arr, 0.0) / r_r
        f2 = 1.0 - spd_k * np.clip((rot_ref - rot) / rot_ref, 0.0, 1.0)
        out = np.maximum(min_sc, f1 * f2)
        return float(out) if np.ndim(speed_mps) == 0 else out

    def fuel_flow_rate_kg_s(
        self,
        speed_mps: np.ndarray,
        ice_power_w: np.ndarray,
        *,
        fuel_mix: str = 'Standard',
    ) -> np.ndarray:
        """Exact Car_FuelTank_StepBurn (0x14468edb0, car.md:288-291) instantaneous fuel burn rate (kg/s)."""
        v = np.asarray(speed_mps, dtype=float)
        p_ice = np.maximum(np.asarray(ice_power_w, dtype=float), 0.0)
        # A shift changes the shaft speed discontinuously between nearby LUT samples.
        omega = self._gear_ice_at(np.clip(v, 0.0, SPEED_LUT_MAX_MPS))[1]
        omega = np.maximum(omega, 250.0)
        torque = p_ice / omega

        ft = self.fuel_tank or _DEFAULT_FUEL_TANK_BY_GROUP[_canonical_tyre_group(self.package, self.tyre_physics_group)]
        bsfc_min = float(ft.get('FuelBsfcMin', 4.75e-5))
        bsfc_max = float(ft.get('FuelBsfcMax', 4.83e-5))
        opt_w = float(ft.get('FuelOptimalRevs', 1250.0))
        opt_t = float(ft.get('FuelOptimalTorque', 500.0))
        w_lin = float(ft.get('FuelRevsLinear', 0.019))
        t_lin = float(ft.get('FuelTorqueLinear', 0.056))

        d = np.hypot((torque - opt_t) * t_lin, (omega - opt_w) * w_lin)
        bsfc = bsfc_min + (bsfc_max - bsfc_min) * d
        mix_key = f'FuelBurnScale{fuel_mix}'
        burn_scale = float(self.fuel_ecu.get(mix_key, 1.0)) if self.fuel_ecu else 1.0
        # car.md:290: fuel_flow = omega * torque * bsfc * active_burn_scale * 0.001 kg/s
        return p_ice * bsfc * burn_scale * 0.001

    def power_lut(
        self,
        *,
        engine_efficiency: float = 1.0,
        ers_mode: int | str | None = None,
        fuel_power_scale: float | None = None,
        partial_xmode: bool = False,
    ) -> np.ndarray:
        """Static full-throttle envelope in watts at 1 m/s. Derating needs the elapsed time along a path."""
        return self.drive_lut(engine_efficiency=engine_efficiency, ers_mode=ers_mode,
                              fuel_power_scale=fuel_power_scale, partial_xmode=partial_xmode)[::DRIVE_STEPS_PER_MPS]

    def drive_lut(
        self,
        *,
        engine_efficiency: float = 1.0,
        ers_mode: int | str | None = None,
        fuel_power_scale: float | None = None,
        partial_xmode: bool = False,
    ) -> np.ndarray:
        """Static envelope on the finer speed grid used by the forward dynamics sweeps."""
        return self._drive_lut(engine_efficiency, ers_mode, fuel_power_scale, partial_xmode,
                               self.traction_ers_factor)

    def _drive_lut(self, engine_efficiency, ers_mode, fuel_power_scale, partial_xmode, deploy_factor):
        if not math.isfinite(engine_efficiency) or engine_efficiency <= 0.0:
            raise ValueError('engine_efficiency must be positive and finite')
        mode_id = _resolve_ers_mode_id(self.ers_modes, ers_mode, default_hotlap=False)
        fps_val = float(self.fuel_ecu.get('FuelPowerScaleStandard', 1.0)) if (fuel_power_scale is None and self.fuel_ecu) else float(1.0 if fuel_power_scale is None else fuel_power_scale)
        p_xm = bool(partial_xmode and self.supports_xmode)
        factor_key = {1: 'MediumDeployFactor', 3: 'HotLapDeployFactor'}.get(mode_id)
        factor = float(self.ers_common.get(factor_key, 1.0))
        mrow = self.ers_modes.get(mode_id, {})
        gears = mrow.get('nominal_gear_power_w')
        gear_pw = () if gears is None else tuple(gears)
        if not gear_pw and 'max_power_w' in mrow:
            gear_pw = (float(mrow['max_power_w']),)
        spline = _deploy_spline(self, mode_id)
        cache_key = (float(engine_efficiency), mode_id, fps_val, p_xm, self._ice_key(), factor,
                     self.ers_common.get('MaxDeployPower'), self.uses_2026_handling, self.has_ers_override,
                     gear_pw, _spline_key(spline), deploy_factor if mode_id else 1.)
        cached = self._power_cache.get(cache_key)
        if cached is not None:
            return cached

        best_gear, _, p_ice_base = self._gear_ice_tables(steps_per_mps=DRIVE_STEPS_PER_MPS)
        vg = np.arange(len(best_gear), dtype=float) / DRIVE_STEPS_PER_MPS
        p_ice = p_ice_base * float(engine_efficiency) * fps_val

        p_ers = np.zeros_like(vg)
        if mode_id is not None and mode_id in self.ers_modes and mode_id > 0:
            if gear_pw and max(gear_pw) > 0.0:
                if len(gear_pw) >= len(self.gear_ratios):
                    pw_arr = np.asarray(gear_pw, dtype=float)
                    nom_w_v = pw_arr[np.clip(best_gear, 0, len(pw_arr) - 1)]
                else:
                    nom_w_v = np.full_like(vg, float(max(gear_pw)))
                # Steam 1.0.145.2472, 0x1446e5146..51e5 and 0x1446e5250..52ea:
                # 2025 scales the gear request; 2026 caps it against the full MGU-K rating.
                max_w = float(self.ers_common.get('MaxDeployPower', max(gear_pw)))
                requested = np.clip(nom_w_v * factor, 0.0, max_w)
                mult = _speed_deploy_fraction(self, vg, mode_id)
                p_ers = np.minimum(requested, mult * max_w) if self.uses_2026_handling else requested * mult
                # 2026 F1Aero+0x19ac Partial X-Mode caps ERS deploy at 250 kW (car.md:1102)
                if p_xm:
                    p_ers = np.minimum(p_ers, PARTIAL_XMODE_ERS_CAP_W)
        res = p_ice + p_ers * deploy_factor
        self._power_cache[cache_key] = res
        return res

    def ggv_envelope(
        self,
        speed_mps: np.ndarray | float,
        wing_setup: WingSetup | str | Sequence[float] | float = 'medium',
        *,
        mass_kg: float | None = None,
        grip_scale: float = 1.0,
        grade_rad: float = 0.0,
        banking_rad: float = 0.0,
        kappa_v: float = 0.0,
        front_open: float = 0.0,
        rear_open: float = 0.0,
        engine_efficiency: float = 1.0,
        ers_mode: int | str | None = None,
        eta_brake: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate GGV accelerations (ay_max, ax_fwd_max, ax_brk_max) and normal load Fz."""
        v = np.atleast_1d(np.asarray(speed_mps, dtype=float))
        m = self.base_mass_kg if mass_kg is None else float(mass_kg)
        eb = self.eta_brake if eta_brake is None else float(eta_brake)
        cl, cd = self.aero_coefficients(wing_setup, front_open=front_open, rear_open=rear_open)
        fz_min = MIN_FZ_GRAVITY_FRAC * m * GRAVITY
        fz = np.maximum(
            fz_min,
            m * (GRAVITY * math.cos(grade_rad) * math.cos(banking_rad) + v * v * kappa_v) + self.q_aero * cl * v * v,
        )
        load_factor = (fz / FZ_REF_N) ** (-self.k_load) * float(grip_scale)
        mu_lat = self.mu_lat0 * load_factor
        mu_drv = self.mu_drv0 * load_factor
        mu_brk = self.mu_brk0 * load_factor

        ay_max = (mu_lat * fz + m * GRAVITY * math.cos(grade_rad) * math.sin(banking_rad)) / m
        partial_xm = bool(self.supports_xmode and float(front_open) > 0.5 and float(rear_open) < 0.5)
        p_lut = self.drive_lut(engine_efficiency=engine_efficiency, ers_mode=ers_mode, partial_xmode=partial_xm)
        ice = self.drive_lut(engine_efficiency=engine_efficiency, ers_mode=0)
        # The 2026 cutoff spans less than 0.1 m/s. Evaluate the ICE directly
        # here so even samples inside this short interval retain their torque.
        p_w = self.ice_power_w(v, engine_efficiency=engine_efficiency) + np.interp(
            v * DRIVE_STEPS_PER_MPS, np.arange(len(p_lut), dtype=float), p_lut - ice)
        f_tr = np.minimum(self.eta_trans * p_w / np.maximum(v, 12.0), mu_drv * fz)
        f_drag = self.q_drag * cd * v * v + ROLLING_RESISTANCE_COEFF * fz
        ax_fwd = (f_tr - f_drag) / m - GRAVITY * math.sin(grade_rad)
        f_brk_cap = self.max_mechanical_brake_force_n()
        f_brk = np.minimum(eb * mu_brk * fz, f_brk_cap * (eb / max(self.eta_brake, 1e-6)))
        ax_brk = (f_brk + f_drag) / m + GRAVITY * math.sin(grade_rad)
        return dict(
            speed_mps=v,
            normal_load_n=fz,
            ay_max_mps2=ay_max,
            ax_fwd_max_mps2=ax_fwd,
            ax_brk_max_mps2=ax_brk,
            cl=np.broadcast_to(cl, v.shape),
            cd=np.broadcast_to(cd, v.shape),
        )


def _resolve_ers_mode_id(ers_modes: Mapping[int, dict], ers_mode: int | str | None, *, default_hotlap: bool) -> int | None:
    if not ers_modes:
        return None
    if ers_mode is None:
        if not default_hotlap:
            return 1 if 1 in ers_modes else 0
        return 3 if 3 in ers_modes else max(ers_modes)
    if isinstance(ers_mode, (int, np.integer)) and not isinstance(ers_mode, bool):
        return int(ers_mode)
    name = str(ers_mode).strip().lower()
    for mid, mdata in ers_modes.items():
        if str(mdata.get('name', '')).lower() == name:
            return int(mid)
    raise ValueError(f'Unknown ERS mode: {ers_mode!r}')


def _spline_key(values):
    if values is None:
        return None
    curve = np.asarray(values, dtype=float)
    return curve.shape, curve.tobytes()


def _deploy_spline(car, mode):
    # VP has no live override-window state. Mode 2 is the existing proxy for it.
    if car.has_ers_override and mode == 2 and car.speed_override_spline is not None:
        return car.speed_override_spline
    return car.speed_deploy_spline


def _speed_deploy_fraction(car, speeds, mode):
    spline = _deploy_spline(car, mode)
    if spline is None:
        return np.ones_like(speeds)
    return np.clip(np.interp(speeds, spline[:, 0], spline[:, 1]), 0., 1.)


def _derate_parameters(car, mode):
    if not car.has_ers or not mode:
        return None
    start = car.ers_modes.get(mode, {}).get('derate_start_speed')
    rate = car.ers_common.get('PowerReductionRateLimit')
    if not start or not rate:
        return None
    return float(start), float(rate), float(car.ers_common.get('PowerReductionSpeedMin', 0.))


def _ramp_deploy(speed, dt, available, params, closed, floor=0.):
    """Full-throttle QSS approximation of 0x1446e53aa..54af, one or more traces on the last axis.

    Above DerateStartSpeed the requested positive power is zero. Reduce the previous state
    by rate * elapsed seconds and apply the speed ceiling. An open trace starts fresh.
    For a flying lap the state at station zero includes the final interval of the last lap.
    """
    start, rate, speed_min = params
    high = speed >= start
    if not np.any(high):
        return available
    prev = np.roll(speed, 1, axis=-1)
    fall = np.roll(dt, 1, axis=-1) * rate
    # Only the fraction after crossing the threshold counts. Assume linear speed in time.
    crossing = high & (prev < start)
    fall[crossing] *= (speed[crossing] - start) / (speed[crossing] - prev[crossing])
    if not closed:
        fall[..., 0] = 0.
    # p[i] = min(available[i], max(floor, p[i-1] - fall[i])). Translated by cumulative
    # fall this is a prefix minimum. A low-speed sample resets the minimum to its own
    # request. Subtract more than a full lap of decay to separate successive runs.
    reset = np.sum(fall, axis=-1, keepdims=True) + np.max(available, axis=-1, keepdims=True) + 1.
    offset = np.cumsum(np.where(high, fall, -reset), axis=-1)
    prefix = np.minimum.accumulate(available + offset, axis=-1)
    if closed:
        carry = prefix[..., -1:] - offset[..., -1:]
        # A lap wholly above the threshold cannot sustain positive deploy indefinitely.
        carry = np.where(np.all(high, axis=-1, keepdims=True), floor, carry)
        np.minimum(prefix, carry, out=prefix)
    ramp = np.maximum(floor, prefix - offset)
    return np.where(high, np.where(speed >= speed_min, np.minimum(ramp, available), floor), available)


def _ers_envelope(car_profile, speed_mps, dt_s, ers_mode, partial_xmode, closed, floor):
    mode = _resolve_ers_mode_id(car_profile.ers_modes, ers_mode, default_hotlap=False)
    speed = np.asarray(speed_mps, dtype=float)
    dt = np.broadcast_to(np.asarray(dt_s, dtype=float), speed.shape)
    if speed.ndim < 1 or not np.isfinite(speed).all() or not np.isfinite(dt).all() or np.any(dt < 0.):
        raise ValueError('Expected finite ERS speed samples and non-negative interval durations')
    if not mode or not speed.size:
        return np.zeros_like(speed)
    # The VTF speed ceiling, partial cap and rate limiter all use source watts.
    grid = car_profile._drive_lut(1., mode, None, False, 1.) - car_profile.drive_lut(ers_mode=0)
    available = np.interp(speed * DRIVE_STEPS_PER_MPS, np.arange(len(grid)), grid)
    if car_profile.supports_xmode:
        available = np.where(partial_xmode, np.minimum(available, PARTIAL_XMODE_ERS_CAP_W), available)
    if 'MaxDeployPower' in car_profile.ers_common:
        ceiling = float(car_profile.ers_common['MaxDeployPower']) * _speed_deploy_fraction(car_profile, speed, mode)
        available = np.minimum(available, ceiling)
    params = _derate_parameters(car_profile, mode)
    if params is not None:
        available = _ramp_deploy(speed, dt, available, params, closed, floor)
    return available


def ers_deploy_cap(car_profile, speed_mps, dt_s, ers_mode, *, partial_xmode=False, closed=True):
    """Positive MGU-K envelope (W) before lap budgets. dt[i] is the interval starting at speed[i]."""
    source = _ers_envelope(car_profile, speed_mps, dt_s, ers_mode, partial_xmode, closed, 0.)
    return source * car_profile.traction_ers_factor


def ers_power_request(car_profile, speed_mps, dt_s, ers_mode, *, partial_xmode=False, closed=True):
    """Signed QSS request in W. Only positive delivery uses the selected power basis."""
    source = ers_source_request(car_profile, speed_mps, dt_s, ers_mode, partial_xmode=partial_xmode, closed=closed)
    factor = car_profile.traction_ers_factor
    return source if factor == 1. else np.where(source > 0., source * factor, source)


def ers_source_request(car_profile, speed_mps, dt_s, ers_mode, *, partial_xmode=False, closed=True):
    """Signed request before positive discharge losses, independent of the VP comparison mode."""
    mode = _resolve_ers_mode_id(car_profile.ers_modes, ers_mode, default_hotlap=False)
    key = {1: 'MediumDerateFactor', 3: 'HotLapDerateFactor'}.get(mode)
    common = car_profile.ers_common
    floor = min(0., float(common.get(key, 0.)) * float(common.get('MaxDeratePower', 0.)))
    return _ers_envelope(car_profile, speed_mps, dt_s, mode, partial_xmode, closed, floor)


def _qss_ers_limits(car, speed, ds, mode, partial, closed, mass, efficiency, drag, fraction=1.):
    """Signed MGU-K request based on the first pass, before the VP budget repeat.

    Steam 0x1446e538b/545e: after the positive ramp the target can be negative, only
    with charge headroom and remaining harvest budget. QSS has no live battery data.
    Start full, count only measured extra shaft work over ICE as room, and reserve
    braking recovery before allowing extra engine-driven harvesting on the straight.
    """
    common = car.ers_common
    vn = np.roll(speed, -1, axis=-1)
    dt = ds / np.maximum(0.5 * (speed + vn), 0.5)
    request = fraction * ers_power_request(car, speed, dt, mode, partial_xmode=partial, closed=closed)
    if not np.any(request < 0.):
        return request
    capacity = float(common.get('EnergyStoreCapacity', 0.))
    harvest_limit = ER.harvest_limit_j(car) if 'HarvestLimitMGUK' in common else 0.
    if capacity <= 0. or harvest_limit <= 0.:
        return np.maximum(request, 0.)
    wheel = 0.5 * mass * (vn**2 - speed**2) + drag * ds
    ice_w = efficiency * car.ice_lut_at(speed)
    drive_time = ds / np.maximum(speed, 12.)
    spent = np.clip(wheel / car.eta_trans - ice_w * drive_time, 0.,
                    np.maximum(request, 0.) * drive_time)
    # Only the mechanical comparison has already reduced positive work by eta.
    # Return it to the source side before accounting for room in the store.
    spent /= car.traction_ers_factor
    spent = np.diff(np.minimum(np.cumsum(spent, axis=-1), float(common.get('DeployLimitMGUK', 0.))),
                    prepend=0., axis=-1)
    regen_force = car.max_brake_torque_mguk_nm * 2.5 / car.wheel_radius_rear_m
    brake = np.minimum(np.maximum(-wheel, 0.) * car.eta_trans,
                       np.minimum(regen_force * ds, abs(common['MaxDeratePower']) * drive_time))
    extra = np.where(wheel > 0., np.maximum(-request, 0.) * drive_time, 0.)
    allowed = np.minimum(extra, _accepted_harvest(spent, brake + extra, capacity, harvest_limit))
    return np.maximum(request, -allowed / np.maximum(drive_time, 1e-12))


def _estimate_gate_bank(grid, gates):
    """Estimate crossfall from the plane spanned by travel and the gate axis.

    Gate normals are authored vectors across the road, not surface normals.
    Keep this estimate separate from measured banking and its validity mask.
    """
    normals = [gate.find('normal') for gate in gates]
    if any(n is None for n in normals):
        return
    axes = np.array([[float(n.get(c, 'nan')) for c in 'xyz'] for n in normals])
    if not np.all(np.isfinite(axes)) or not np.any(axes[:, 1]):
        return
    stations = grid['stations_m']
    axis = np.column_stack([np.interp(stations, grid['gate_stations_m'], np.r_[v, v[0]])
                            for v in axes.T])
    tangent = grid['tangent_xyz']
    up = np.cross(axis, tangent)
    # Do not infer a plane from nearly longitudinal or degenerate gate axes.
    if np.any(np.abs(up[:, 1]) < .5 * np.maximum(np.linalg.norm(axis, axis=1), 1e-8)):
        return
    bank, valid = TS.upward_surface_bank(tangent, up)
    # A gate spans the whole road. Steep banked tracks need the local TRN
    # plane instead. Do not extrapolate the moderate-bank fit past 10°.
    if not np.all(valid) or np.any(np.abs(bank) > math.radians(10.)):
        return
    inward = -np.sign(grid['kappa_h_signed']) * bank
    # Mean normal acceleration from bank per unit v², in 1/m. The flat QSS
    # fit already absorbs ordinary crossfall. Blend in only the excess on
    exposure = float(np.mean(grid['kappa_h'] * np.sin(inward)))
    unit = math.radians(1.) / 100.
    weight = float(np.clip((exposure - unit) / (.5 * unit), 0., 1.))
    if weight:
        grid['gate_bank_estimate_rad'] = inward
        grid['gate_bank_weight'] = weight


def gate_bank_weight(grid, car):
    if (grid.get('gate_bank_weight') and car.supports_xmode
            and grid.get('bank_source') == 'xyz_flat_assumption' and not np.any(grid['bank_valid'])):
        return grid['gate_bank_weight']
    return 0.


def qss_bank_and_drag(grid, car):
    """The unmeasured F1 2026 fit is shared by the single and batch solvers."""
    weight = gate_bank_weight(grid, car)
    if weight:
        # Coupled effective drag correction for the faster corner exits.
        return grid['gate_bank_estimate_rad'] * (.75 * weight), car.q_drag * (1. + .015 * weight)
    return np.asarray(grid['banking_in_rad'], dtype=float), car.q_drag


def _turn_radius_at_phase(nodes, position):
    """Convert the cubic segment parameter to BuildGraph chord distance."""
    chord = np.interp(position, np.arange(len(nodes['stations'])), nodes['stations'])
    return NER.segment_turn_radius(nodes, chord, signed=True)


def vp_native_radius(grid, offset):
    """Native signed radius at offsets from the first VP station on the closed route."""
    s, _ = grid['_vp_heading']
    phase, nodes = grid['_vp_radius']
    at = (offset-s[0]) % grid['length_m'] + s[0]
    return _turn_radius_at_phase(nodes, np.interp(at, s, phase))


def sample_track_grid_5m(
    ribbon_or_curve,
    *,
    step_m: float = STEP_M,
    closed: bool = True,
    trn_source=None,
    native_curve: bool = False,
    endpoint_grade_y: Mapping[int, float] | None = None,
    with_heading: bool = False,
    surface_sampler=TS.measure_surface,
) -> dict:
    """Sample a TrackRibbon3D, PitRibbon3D, AISpline XML, or 3D polyline onto the 5.0 m QSS grid."""
    if endpoint_grade_y and (closed or isinstance(ribbon_or_curve, dict)):
        raise ValueError('Grade support requires an open route with its original knots')
    if isinstance(ribbon_or_curve, dict) and 'kappa_h' in ribbon_or_curve and 'stations_m' in ribbon_or_curve:
        st = np.asarray(ribbon_or_curve['stations_m'], dtype=float)
        kh = np.asarray(ribbon_or_curve['kappa_h'], dtype=float)
        n = len(st)
        result = dict(ribbon_or_curve)
        result.update(
            stations_m=st,
            length_m=float(ribbon_or_curve.get('length_m', st[-1] + (step_m if closed else 0.0))),
            kappa_h_signed=np.asarray(ribbon_or_curve.get('kappa_h_signed', kh), dtype=float),
            kappa_h=np.abs(kh),
            grade_rad=np.asarray(ribbon_or_curve.get('grade_rad', np.zeros(n)), dtype=float),
            banking_in_rad=np.asarray(ribbon_or_curve.get('banking_in_rad', np.zeros(n)), dtype=float),
            kappa_v=np.asarray(ribbon_or_curve.get('kappa_v', np.zeros(n)), dtype=float),
        )
        result.setdefault('bank_source', 'prepared' if 'banking_in_rad' in ribbon_or_curve else 'xyz_flat_assumption')
        result.setdefault('bank_valid', np.zeros(n, bool))
        result.setdefault('curvature_sign_known', 'kappa_h_signed' in ribbon_or_curve or bool(np.any(kh < 0)))
        if trn_source is not None:
            if not all(key in result for key in ('points_xyz', 'tangent_xyz')) or not result['curvature_sign_known']:
                raise ValueError('Resampling TRN requires XYZ stations, tangents and signed curvature')
            surface = surface_sampler(result['points_xyz'], result['tangent_xyz'], trn_source, qss_support=True)
            result.pop('kerb_support_error', None)
            if 'racing_line_valid' in result:
                surface['bank_valid'] &= result['racing_line_valid']
                surface['banking_rad'] = np.where(surface['bank_valid'], surface['banking_rad'], 0.)
                surface['kerb_support_valid'] &= surface['bank_valid']
                surface['qss_banking_rad'][~surface['bank_valid']] = 0.
            result.update(surface, bank_source='trn',
                          banking_in_rad=-np.sign(result['kappa_h_signed']) * surface['qss_banking_rad'])
        return result

    bank_src = None
    src_s = None
    gate_known = None
    gate_nodes = None
    native_coeff = None
    if not np.isfinite(step_m) or step_m <= 0:
        raise ValueError('Station spacing must be finite and positive')
    if hasattr(ribbon_or_curve, 'center_xyz') and hasattr(ribbon_or_curve, 'banking_rad'):
        pts_in = np.asarray(ribbon_or_curve.center_xyz, dtype=float)
        bank_src = np.asarray(ribbon_or_curve.banking_rad, dtype=float)
        src_s = np.asarray(ribbon_or_curve.stations_m, dtype=float)
    elif hasattr(ribbon_or_curve, 'points_xyz') and hasattr(ribbon_or_curve, 'banking_rad'):
        pts_in = np.asarray(ribbon_or_curve.points_xyz, dtype=float)
        bank_src = np.asarray(ribbon_or_curve.banking_rad, dtype=float)
        src_s = np.asarray(ribbon_or_curve.stations_m, dtype=float)
    elif isinstance(ribbon_or_curve, ET.Element):
        rtype = 'track' if closed else 'pit'
        route, = [r for r in ribbon_or_curve.find('routes') if r.get('type') == rtype]
        links = {int(e.get('id')): e for e in ribbon_or_curve.find('links')}
        sel = [links[i] for i in range(int(route.get('from_link')), int(route.get('to_link')) + 1)]
        ids = [int(e.get('to_gate')) for e in sel]
        if not closed:
            ids = [int(sel[0].get('from_gate')), *ids]
        gs = {int(g.get('id')): g for g in ribbon_or_curve.find('gates')}
        pts_in = np.array([[float(gs[i].find('position').get(c)) for c in 'xyz'] for i in ids])
        gates = [gs[i] for i in ids]
        lane = [g.find("waypoints/*[@type='racing_line']") for g in gates]
        offsets = np.array([float(wp.get('length', 'nan')) if wp is not None else np.nan for wp in lane])
        gate_known = np.isfinite(offsets)
        for i in np.flatnonzero(gate_known & (offsets != 0.)):
            normal = gates[i].find('normal')
            pts_in[i] += offsets[i] * np.array([float(normal.get(c)) for c in 'xyz'])
    else:
        pts_raw = np.asarray(ribbon_or_curve, dtype=float)
        if pts_raw.ndim != 2 or pts_raw.shape[1] not in (2, 3) or len(pts_raw) < (3 if closed else 2) or not np.isfinite(pts_raw).all():
            raise ValueError('Invalid open or closed 2D/3D track curve')
        if pts_raw.shape[1] == 2:
            pts_raw = np.c_[pts_raw[:, 0], np.zeros(len(pts_raw)), pts_raw[:, 1]]
        if closed and len(pts_raw) > 4 and np.linalg.norm(pts_raw[0] - pts_raw[-1]) < 1e-6:
            pts_raw = pts_raw[:-1]
        pts_in = pts_raw

    if closed and len(pts_in) >= 4 and bank_src is None:
        chords = np.linalg.norm(np.roll(pts_in, -1, axis=0) - pts_in, axis=1)
        if gate_known is not None or native_curve or float(np.median(chords)) > 2.5:
            if gate_known is not None:
                # The controller indexes the offset 3D gates, before resampling.
                gate_nodes = NER.route_node_radii(pts_in)
            wrapped = np.vstack([pts_in[-1:], pts_in, pts_in[:2]])
            native_coeff = NC.coefficients(wrapped)
            fine = NC.sample(wrapped, 1.0)
            # One entry per distinct position; the last sample closes the lap exactly.
            keep = np.r_[True, np.linalg.norm(np.diff(fine['points'], axis=0), axis=1) > 1e-9]
            phase = fine['phase'][keep] - 1.
            pts_in = fine['points'][keep][:-1]

    q = np.vstack([pts_in, pts_in[:1]]) if closed else pts_in
    seg_d = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s_cum = np.r_[0.0, np.cumsum(seg_d)]
    total_len = float(s_cum[-1])
    if total_len <= 1e-6:
        raise ValueError('Zero-length track curve')

    stations = np.arange(int(total_len / step_m) + 1, dtype=float) * float(step_m)
    if len(stations) < 2:
        stations = np.array([0., total_len])
    p5 = np.stack([np.interp(stations, s_cum, q[:, c]) for c in range(3)], axis=1)
    mode = 'wrap' if closed else 'nearest'

    if native_coeff is not None:
        at = np.interp(stations, s_cum, phase)
        segment = np.floor(at).astype(int) % len(native_coeff)
        u = at - np.floor(at)
        coeff = native_coeff[segment]
        p5 = NC.evaluate(coeff, u)
        d1 = NC.evaluate(coeff, u, 1)
        d2 = NC.evaluate(coeff, u, 2)
        k_signed = (d1[:,0]*d2[:,2] - d1[:,2]*d2[:,0]) / np.maximum(np.hypot(d1[:,0], d1[:,2]) ** 3, 1e-12)
    else:
        # Probe either side at equal arc distances, including across a short closing segment.
        ds = min(0.5 * step_m, total_len * .1)
        at = np.column_stack((stations-ds, stations+ds))
        at = np.mod(at, total_len) if closed else np.clip(at, 0., total_len)
        adjacent = np.stack([np.interp(at, s_cum, q[:, c]) for c in range(3)], axis=2)
        d1 = adjacent[:,1] - adjacent[:,0]
        k_signed = _planar_curvature(p5)
    tangent = d1 / np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-12)
    if not closed and len(k_signed) >= 3:
        # Bank towards the inside of a turn is undefined on a straight.
        # Roundoff in an interpolated chord must not choose left or right.
        straight = _straight_open_samples(p5, stations, q, s_cum)
        k_signed[1:-1] = np.where(straight, 0., k_signed[1:-1])
        k_signed[0], k_signed[-1] = k_signed[1], k_signed[-2]
    elif not closed:
        k_signed.fill(0.)
    # QSS uses curvature averaged over its 5 m braking interval. The local
    # analytic signed curvature above identifies the turn at the contact point.
    interval_k = _planar_curvature(p5) if closed else k_signed
    if closed and len(p5) > 3 and np.linalg.norm(p5[0]-p5[-1]) < 1e-8:
        distinct_k = _planar_curvature(p5[:-1])
        interval_k = np.r_[distinct_k, distinct_k[0]]
    k_abs_raw = np.abs(interval_k)
    kappa_h = 0.65 * _gaussian_filter1d(k_abs_raw, 0.8, mode=mode) + 0.35 * _maximum_filter1d_3(k_abs_raw, mode=mode)

    grade = np.arctan2(tangent[:,1], np.hypot(tangent[:,0], tangent[:,2]))
    if endpoint_grade_y:
        # Use the same chord probes and original arc as above. Only the
        # grade derivative uses the road height at an unsupported endpoint.
        if (not set(endpoint_grade_y).issubset({0, len(q)-1})
                or not all(math.isfinite(v) for v in endpoint_grade_y.values())):
            raise ValueError('Grade support is limited to open-route endpoints')
        y = q[:, 1].copy()
        for idx, level in endpoint_grade_y.items():
            y[idx] = level
        dy = np.diff(np.interp(at, s_cum, y), axis=1)[:, 0]
        grade = np.arctan2(dy, np.hypot(d1[:,0], d1[:,2]))
    grade_sm = _gaussian_filter1d(grade, 1.5, mode=mode)
    if closed:
        step = min(step_m, total_len*.25)
        kappa_v = (np.interp(stations+step, stations, grade_sm, period=total_len)
                   - np.interp(stations-step, stations, grade_sm, period=total_len)) / (2.*step)
    else:
        kappa_v = np.gradient(grade_sm, stations)

    if trn_source is not None:
        surface = surface_sampler(p5, tangent, trn_source, qss_support=True, keep_source=with_heading)
        source = 'trn'
    elif bank_src is not None and src_s is not None and len(bank_src) == len(src_s):
        raw = np.interp(stations, src_s, bank_src, period=total_len if closed else None)
        valid = np.isfinite(raw)
        surface = dict(banking_rad=np.where(valid, raw, 0.), bank_valid=valid)
        source = 'ribbon'
    else:
        surface = dict(banking_rad=np.zeros(len(stations)), bank_valid=np.zeros(len(stations), bool))
        source = 'xyz_flat_assumption'

    grid = dict(
        **surface,
        bank_source=source,
        stations_m=stations,
        points_xyz=p5,
        tangent_xyz=tangent,
        length_m=total_len,
        kappa_h_signed=k_signed,
        kappa_h=kappa_h,
        grade_rad=grade_sm,
        banking_in_rad=-np.sign(k_signed) * surface.get('qss_banking_rad', surface['banking_rad']),
        kappa_v=kappa_v,
    )
    if endpoint_grade_y:
        grid['endpoint_grade_y'] = dict(endpoint_grade_y)
    if native_coeff is not None:
        grid['native_phase'] = at
        grid['gate_stations_m'] = np.interp(np.arange(len(native_coeff) + 1), phase, s_cum)
        controller = gate_nodes is not None and len(gate_nodes['segment_lengths']) == len(native_coeff)
        if with_heading or controller:
            # Unwrap before interpolating, including on figure-of-eight circuits.
            heading = fine['tangent'][keep]
            angle = np.unwrap(np.arctan2(heading[:, 2], heading[:, 0]))
        if controller:
            grid['native_turn_radius_m'] = _turn_radius_at_phase(gate_nodes, at)
            # Retain the fine cubic for VP turn-in without retaining the terrain
            # or changing the optional heading channels of the ride calculation.
            grid['_vp_heading'] = (s_cum-stations[0], angle)
            grid['_vp_radius'] = (phase, gate_nodes)
        if with_heading:
            grid['heading_stations_m'] = s_cum
            grid['heading_rad'] = angle
            if '_trn_source' in grid:
                grid['_ride_curve'] = native_coeff, phase
    if gate_known is not None:
        grid['racing_line_complete'] = bool(np.all(gate_known))
        if native_coeff is not None:
            stencil = (segment[:, None]+np.array([-1, 0, 1, 2])) % len(gate_known)
            known = np.all(gate_known[stencil], axis=1)
        else:
            segment = np.clip(np.searchsorted(s_cum, stations, side='right')-1, 0, len(q)-2)
            known = gate_known[segment] & gate_known[(segment+1) % len(gate_known)]
        grid['racing_line_valid'] = known
        grid['bank_valid'] &= known
        grid['banking_rad'] = np.where(known, grid['banking_rad'], 0.)
        if 'kerb_support_valid' in grid:
            grid['kerb_support_valid'] &= known
            grid['qss_banking_rad'][~known] = 0.
        grid['banking_in_rad'] = np.where(known, grid['banking_in_rad'], 0.)
        if closed and trn_source is None and grid['racing_line_complete'] and native_coeff is not None:
            _estimate_gate_bank(grid, gates)
    return grid


def surface_grid_summary(grid):
    """Summarize measured raw crossfall, keeping true zero distinct from no data."""
    count = len(grid['stations_m'])
    valid = np.asarray(grid.get('bank_valid', np.zeros(count, bool)), bool)
    raw = np.asarray(grid.get('banking_rad', np.zeros(count)), float)
    values = np.rad2deg(raw[valid & np.isfinite(raw)])
    summary = dict(source=grid.get('bank_source', 'xyz_flat_assumption'), valid_stations=len(values),
                   total_stations=count, min_deg=float(values.min()) if values.size else None,
                   max_deg=float(values.max()) if values.size else None, error=grid.get('bank_error'))
    if 'endpoint_grade_y' in grid:
        summary['endpoint_grade_y'] = {str(i): y for i,y in grid['endpoint_grade_y'].items()}
    if 'kerb_support_valid' in grid:
        summary['kerb_support_stations'] = int(np.count_nonzero(valid & grid['kerb_support_valid']))
        if grid.get('kerb_support_error'):
            summary['kerb_support_error'] = grid['kerb_support_error']
    return summary


def build_aero_activation_map(
    stations_m: np.ndarray,
    length_m: float,
    car_profile: CarAeroChassisProfile,
    xmode_map=None,
    kappa_h: np.ndarray | None = None,
    *,
    maintrack_spline_pts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (front_open, rear_open) arrays in [0, 1] along `stations_m`."""
    n = len(stations_m)
    u_fw = np.zeros(n, dtype=float)
    u_rw = np.zeros(n, dtype=float)
    if xmode_map is None:
        return u_fw, u_rw

    u_frac = stations_m / max(float(length_m), 1e-6)
    knot_to_arc = None
    if maintrack_spline_pts is not None:
        pts_m = np.asarray(maintrack_spline_pts, dtype=float)
        if pts_m.ndim == 2 and len(pts_m) >= 2:
            seg = np.linalg.norm(np.diff(pts_m, axis=0), axis=1)
            s_k = np.r_[0.0, np.cumsum(seg)]
            close_gap = float(np.linalg.norm(pts_m[0] - pts_m[-1]))
            med_seg = max(float(np.median(seg)), 1.0)
            if 1e-6 < close_gap <= 3.0 * med_seg:
                total_arc = float(s_k[-1]) + close_gap
                knot_to_arc = (
                    np.arange(len(pts_m) + 1, dtype=float),
                    np.r_[s_k, total_arc] / max(total_arc, 1e-6),
                    float(len(pts_m)),
                )
            elif s_k[-1] > 1e-6:
                knot_to_arc = (
                    np.arange(len(pts_m), dtype=float),
                    s_k / float(s_k[-1]),
                    float(len(pts_m) - 1),
                )

    def _tm_arc_frac(val: float) -> float:
        u_val = float(val)
        if knot_to_arc is None:
            return u_val
        k_idx, u_arc, k_scale = knot_to_arc
        return float(np.interp(np.clip(u_val, 0.0, 1.0) * k_scale, k_idx, u_arc))

    def _fit_1d_mask(arr_in) -> np.ndarray:
        arr = np.clip(np.asarray(arr_in, dtype=float), 0.0, 1.0)
        if arr.ndim == 0 or arr.size == 1:
            return np.full(n, float(arr.reshape(-1)[0]), dtype=float)
        if len(arr) == n:
            return arr.copy()
        src_u = np.linspace(0.0, 1.0, len(arr), endpoint=False)
        return np.interp(u_frac, src_u, arr, period=1.0)

    if isinstance(xmode_map, (str, Path)):
        from . import formats as Audit
        xmode_map = Audit.parse_xml(Path(xmode_map).read_bytes())
    elif isinstance(xmode_map, (bytes, bytearray)):
        from . import formats as Audit
        xmode_map = Audit.parse_xml(bytes(xmode_map))
    elif isinstance(xmode_map, Mapping):
        xmode_map = [xmode_map]

    if isinstance(xmode_map, tuple) and len(xmode_map) == 2 and not isinstance(xmode_map[0], Mapping):
        u_fw = _fit_1d_mask(xmode_map[0])
        u_rw = _fit_1d_mask(xmode_map[1])
    elif isinstance(xmode_map, np.ndarray) or (isinstance(xmode_map, list) and xmode_map and isinstance(xmode_map[0], (bool, int, float))):
        arr = _fit_1d_mask(xmode_map)
        if car_profile.supports_xmode:
            u_fw = arr.copy()
            u_rw = arr.copy()
        else:
            u_rw = arr.copy()
    elif isinstance(xmode_map, ET.Element):
        for elem in xmode_map.iter('MarkupElement'):
            if elem.get('SplineName') != 'maintrack':
                continue
            st = _tm_arc_frac(float(elem.get('Start', 0.0)))
            en = _tm_arc_frac(float(elem.get('End', 0.0)))
            mask = ((u_frac >= st) & (u_frac <= en)) if st <= en else ((u_frac >= st) | (u_frac <= en))
            for attr in elem.findall('Attributes/Attribute'):
                atype = attr.get('Type', '')
                if car_profile.supports_xmode and atype == 'x_mode':
                    props = {pr.get('Type'): pr.get('Value') for pr in attr.findall('Properties/Property')}
                    u_fw[mask] = 1.0
                    if props.get('type', 'Full') == 'Full':
                        u_rw[mask] = 1.0
                elif not car_profile.supports_xmode and atype in ('drs_act', 'drz'):
                    u_rw[mask] = 1.0
    elif isinstance(xmode_map, (list, tuple)):
        for zone in xmode_map:
            if not isinstance(zone, Mapping):
                continue
            st = _tm_arc_frac(float(zone.get('start', zone.get('Start', 0.0))))
            en = _tm_arc_frac(float(zone.get('end', zone.get('End', 0.0))))
            ztype = str(zone.get('type', 'Full')).strip()
            mask = ((u_frac >= st) & (u_frac <= en)) if st <= en else ((u_frac >= st) | (u_frac <= en))
            if car_profile.supports_xmode:
                if ztype.lower() in ('full', 'active', 'x_mode'):
                    u_fw[mask] = 1.0
                    u_rw[mask] = 1.0
                elif ztype.lower() == 'partial':
                    u_fw[mask] = 1.0
            else:
                if ztype.lower() in ('drs', 'drs_act', 'drz', 'full', 'active'):
                    u_rw[mask] = 1.0
    else:
        raise TypeError(f'Unsupported xmode_map type: {type(xmode_map).__name__}')

    if kappa_h is not None:
        safe_straight = np.asarray(kappa_h, dtype=float) < (1.0 / 280.0)
        u_fw *= safe_straight
        u_rw *= safe_straight
    # Explicit (front, rear) masks must obey the same DRS-only constraint
    # as a TrackMarkup input, including for non-hybrid F2 cars.
    if not car_profile.supports_xmode:
        u_fw.fill(0.)
    return np.clip(u_fw, 0.0, 1.0), np.clip(u_rw, 0.0, 1.0)


def solve_qss_3d(
    ribbon_or_curve,
    car_profile: CarAeroChassisProfile,
    wing_setup: WingSetup | str | Sequence[float] | float = 'medium',
    xmode_map=None,
    grip_scale: float = 1.0,
    *,
    mass_kg: float | None = None,
    fuel_kg: float = 0.0,
    engine_efficiency: float = 1.0,
    ers_mode: int | str | None = None,
    eta_brake: float | None = None,
    barometric_pressure: float = 1.0,
    closed: bool = True,
    v_entry: float | None = None,
    v_exit: float | None = None,
    speed_cap_mps: np.ndarray | float | None = None,
    local_grip_scale: np.ndarray | None = None,
    ers_power_fraction: float = 1.0,
    periodic_flying_lap: bool = False,
    maintrack_spline_pts: np.ndarray | None = None,
    lateral_model=None,
) -> SpeedSolution3D:
    """Solve 3D quasi-steady-state speed profile on a 5.0 m grid (< 8 ms for 1000 nodes)."""
    if not (math.isfinite(grip_scale) and grip_scale > 0.0):
        raise ValueError('grip_scale must be positive and finite')
    if not (math.isfinite(barometric_pressure) and 0.5 <= barometric_pressure <= 1.2):
        raise ValueError('barometric_pressure must be finite in [0.5, 1.2]')
    if fuel_kg < 0.0 or not math.isfinite(fuel_kg):
        raise ValueError('fuel_kg must be non-negative and finite')

    m = (car_profile.base_mass_kg + float(fuel_kg)) if mass_kg is None else float(mass_kg)
    if not (math.isfinite(m) and m > 0.0):
        raise ValueError('Vehicle mass must be positive and finite')
    eb = car_profile.eta_brake if eta_brake is None else float(eta_brake)
    if not (math.isfinite(eb) and 0.1 <= eb <= 1.2):
        raise ValueError('eta_brake out of valid range')

    grid = sample_track_grid_5m(ribbon_or_curve, step_m=STEP_M, closed=closed)


    bank, drag = qss_bank_and_drag(grid, car_profile)
    activation = build_aero_activation_map(
        grid['stations_m'], grid['length_m'], car_profile, xmode_map, grid['kappa_h'],
        maintrack_spline_pts=maintrack_spline_pts,
    )
    mode = _resolve_ers_mode_id(car_profile.ers_modes, ers_mode, default_hotlap=False)
    params = _derate_parameters(car_profile, mode) if ers_power_fraction and car_profile.deploy_limit_j else None

    def drive_lut(*, engine_efficiency, ers_mode, partial_aero=False):
        return car_profile.drive_lut(engine_efficiency=engine_efficiency, ers_mode=ers_mode,
                                     partial_xmode=partial_aero)

    return solve_grid(
        grid, car_profile, wing_setup=wing_setup, grip_scale=grip_scale, m=m,
        engine_efficiency=engine_efficiency, ers_mode=ers_mode, eb=eb,
        barometric_pressure=barometric_pressure, closed=closed, v_entry=v_entry, v_exit=v_exit,
        speed_cap_mps=speed_cap_mps, local_grip_scale=local_grip_scale,
        ers_power_fraction=ers_power_fraction, periodic_flying_lap=periodic_flying_lap,
        phi_in=bank, drag_coefficient=drag, activation=activation,
        power_policy=EnergyPolicy(mode, params, _qss_ers_limits), drive_lut=drive_lut,
        split_supported=car_profile.supports_xmode, lateral_model=lateral_model,
    )


def solve_pit_qss_3d(
    pit_ribbon_or_points,
    car_profile: CarAeroChassisProfile,
    *,
    wing_setup: WingSetup | str | Sequence[float] | float = 'medium',
    limiter_range_frac: tuple[float, float] = (0.15, 0.85),
    pit_speed_limit_mps: float = 22.222,
    stop_station_m: float | None = None,
    v_fork_mps: float = 60.0,
    v_join_mps: float = 65.0,
    grip_scale: float = 1.0,
    mass_kg: float | None = None,
    fuel_kg: float = 0.0,
    engine_efficiency: float = 1.0,
    ers_mode: int | str | None = 0,
) -> SpeedSolution3D:
    """Solve 3D QSS speed profile for VPTimes Block 1 (`pit_1`) with limiter cap & optional box stop."""
    grid = sample_track_grid_5m(pit_ribbon_or_points, step_m=STEP_M, closed=False)
    stations = np.asarray(grid['stations_m'], dtype=float)
    total_len = max(float(grid['length_m']), 1e-6)
    u_frac = stations / total_len

    cap = np.full(len(stations), float(SPEED_LUT_MAX_MPS), dtype=float)
    lo_f, hi_f = float(limiter_range_frac[0]), float(limiter_range_frac[1])
    in_lim = (u_frac >= lo_f) & (u_frac <= hi_f)
    cap[in_lim] = min(float(pit_speed_limit_mps), float(SPEED_LUT_MAX_MPS))

    if stop_station_m is not None:
        stop_idx = int(np.argmin(np.abs(stations - float(stop_station_m))))
        cap[stop_idx] = 2.0  # quasi-stationary launch/stop boundary on 5 m grid

    return solve_qss_3d(
        grid,
        car_profile,
        wing_setup=wing_setup,
        xmode_map=None,
        grip_scale=grip_scale,
        mass_kg=mass_kg,
        fuel_kg=fuel_kg,
        engine_efficiency=engine_efficiency,
        ers_mode=ers_mode,
        closed=False,
        v_entry=v_fork_mps,
        v_exit=v_join_mps,
        speed_cap_mps=cap,
    )


def game_asset_root(game_dir: str | Path) -> Path:
    """``2025_asset_groups`` of an F1 25 install given either the install or that folder."""
    gpath = Path(game_dir)
    return gpath if gpath.name.casefold() == '2025_asset_groups' else (gpath / '2025_asset_groups')


def team_vtf_erps(asset_root: str | Path, package: str) -> list[Path]:
    """Team ERPs searched for VTFs, in the first-wins order load_peloton_profiles reads them."""
    teams_dir = Path(asset_root) / package / 'teams'
    if not teams_dir.is_dir():
        return []
    erps = [teams_dir / 'common.erp'] if (teams_dir / 'common.erp').is_file() else []
    for sub in sorted(teams_dir.iterdir()):
        wep = sub / 'wep' / (sub.name + '.erp')
        if sub.is_dir() and wep.is_file():
            erps.append(wep)
    return erps


def peloton_for_track(peloton, track_code, ers=None):
    """Apply target-specific limits without modifying a cached fleet."""
    if not track_code and not ers:
        return peloton
    return {pkg: [car.for_track(track_code, ers) for car in cars] for pkg, cars in peloton.items()}


# Canonical reference tracks per downForceLevel (verified in gamedatabases.2025.bin, EXP-14)
DOWNFORCE_LEVELS: tuple[str, ...] = ('very_low', 'low', 'medium', 'high', 'very_high')

CANONICAL_REFERENCE_TRACKS_BY_LEVEL: dict[str, str] = {
    'very_low': 'monza',
    'low': 'austria',
    'medium': 'bahrain',
    'high': 'catalunya',
    'very_high': 'monaco',
}

PRESET_MODE_BY_LEVEL: dict[str, str] = {
    'very_low': 'VERY_LOW',
    'low': 'LOW',
    'medium': 'BAHRAIN',
    'high': 'HIGH',
    'very_high': 'VERY_HIGH',
}

# GVDB car_setup.presets.vehicle_package_setups[package].ai, in level order
# max_speed, med_speed, balanced, med_downforce, max_downforce.
AI_WING_PRESETS_BY_PACKAGE: dict[str, dict[str, tuple[float, float]]] = {
    'f1_2025_vehicle_package': {
        'very_low': (0.0, 0.0),
        'low': (10.0, 12.0),
        'medium': (21.0, 23.0),
        'high': (34.0, 36.0),
        'very_high': (46.0, 48.0),
    },
    'f1_2026_vehicle_package': {
        'very_low': (3.0, 0.0),
        'low': (14.0, 11.0),
        'medium': (27.0, 24.0),
        'high': (40.0, 37.0),
        'very_high': (48.0, 45.0),
    },
    'f2_2025_vehicle_package': {
        'very_low': (0.0, 0.0),
        'low': (8.0, 11.0),
        'medium': (20.0, 22.0),
        'high': (32.0, 34.0),
        'very_high': (45.0, 48.0),
    },
}

# All five AI pairs match in these additional rows of the installed GVDB.
AI_WING_PRESETS_BY_PACKAGE.update({
    pkg: dict(AI_WING_PRESETS_BY_PACKAGE['f1_2025_vehicle_package'])
    for pkg in ('f1_2024_story_vehicle_package', 'f1_2025_story_vehicle_package', 'f1_2025_world_vehicle_package')
})
AI_WING_PRESETS_BY_PACKAGE.update({
    pkg: dict(AI_WING_PRESETS_BY_PACKAGE['f2_2025_vehicle_package'])
    for pkg in ('f2_2024_vehicle_package', 'f2_2026_vehicle_package')
})


def ai_wing_setup(package, spec):
    """Resolve a named native AI preset for this package, preserving explicit wing settings."""
    if isinstance(spec, WingSetup):
        return spec
    setup = WingSetup.from_spec(spec)
    angles = AI_WING_PRESETS_BY_PACKAGE.get(package, {}).get(setup.preset_name)
    return WingSetup(*angles, preset_name=setup.preset_name) if angles is not None else setup


# Empirical stint costs (EXP-14). Timed ERS and the revised drag model already
# charge part of the straight-line deficit in the simulated lap itself.
# J(L) = T_lap(L)
#      + C_FUEL_DRAG * E_drag_mj(L)
#      + C_INDUCED_DRAG * bp * (f_straight^2) * (s_norm^2) * length_km
#      + C_TRAP_DEFENSE * str_km * (vmax(very_low) - vmax(L))
#      + C_TYRE_STABILITY * max(0, S_OPT_BASE - bp*(0.55 + 0.45*s_norm))^2 * ((1 - f_straight)^1.5) * length_km
_STINT_WEIGHTS: tuple[float, float, float, float, float] = (0.3000, 0.2550, 0.0400, 9.5000, 0.7650)


def _race_roster(peloton, use_provided_roster):
    """Resolve one VTF per entry and report stock coverage by ID for each package."""
    roster, report = {}, {}
    for category, package in _QUALIFYING_PACKAGES.items():
        profiles = list(peloton.get(package) or ())
        if any(car.package != package for car in profiles):
            raise ValueError(f'Race VTF package mismatch in {package}')
        available = {car.car for car in profiles}
        stock = _QUALIFYING_ROSTER[category]
        selected = available if use_provided_roster else (available & stock or available)
        if not selected:
            selection = 'empty'
        elif use_provided_roster or selected - stock:
            selection = 'provided'
        else:
            selection = 'stock' if selected == stock else 'stock_subset'
        cars = {}
        for car in profiles:
            if car.car not in selected:
                continue
            previous = cars.setdefault(car.car, car)
            if previous is not car and not (car.vtf_xml_sha256 and car.vtf_xml_sha256 == previous.vtf_xml_sha256):
                raise ValueError(f'Ambiguous VTF for {category}/{car.car}')
        names = sorted(selected)
        roster[category] = [cars[name] for name in names]
        report[category] = dict(selection=selection, selected=names, excluded=sorted(available - selected),
                                missing_stock=sorted(stock - selected), stock_complete=selected == stock)
    return roster, report


def optimize_track_downforce(
    ribbon_or_curve,
    peloton: Mapping[str, Sequence[CarAeroChassisProfile]],
    *,
    xmode_map=None,
    maintrack_spline_pts: np.ndarray | None = None,
    barometric_pressure: float = 1.0,
    grip_scale: float = 1.0,
    weights: tuple[float, ...] | None = None,
    category: str = 'all',
    objective: str = 'race',
    fuel_kg: float = 55.0,
    use_provided_roster: bool = False,
) -> dict:
    """Rank the five presets by class-weighted race-trim lap time or stint score."""
    import time as _time

    t_start = _time.perf_counter()
    keys = ('f1_2025', 'f1_2026', 'f2_2025')
    if objective not in ('race', 'fastest_lap') or category not in ('all', *keys):
        raise ValueError('Unknown wing objective or category')
    grid = sample_track_grid_5m(ribbon_or_curve, step_m=STEP_M, closed=True)
    stations = np.asarray(grid['stations_m'], dtype=float)
    length_m = float(grid['length_m'])
    length_km = length_m * 1e-3
    kap_h = np.asarray(grid['kappa_h'], dtype=float)

    # Full-throttle straight fraction & longest uninterrupted straight (loop-seam invariant)
    straight_mask = kap_h < (1.0 / 450.0)
    bends = np.flatnonzero(~straight_mask)
    if bends.size:
        max_straight_m = float((np.max(np.diff(np.r_[bends, bends[0] + len(straight_mask)])) - 1) * STEP_M)
    else:
        max_straight_m = length_m
    f_straight = float(np.mean(straight_mask))

    roster, roster_report = _race_roster(peloton, use_provided_roster)
    p25, p26, p_f2 = roster['F1_2025'], roster['F1_2026'], roster['F2']
    classes = dict(zip(keys, (p25, p26, p_f2)))
    # Each selected constructor (one spec VTF in F2) contributes equally by default.
    # Preserve the meaning of explicitly supplied legacy two-class weights.
    weights = tuple(weights) if weights is not None else tuple(len(classes[key]) for key in keys)
    if len(weights) == 2:
        weights += (0.,)
    if len(weights) != 3 or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError('Invalid peloton weights')

    selected = {k: (w if category == 'all' else float(k == category))
                for k, w in zip(keys, weights) if classes[k]}
    total_weight = sum(selected.values())
    if total_weight <= 0:
        raise ValueError('No VTF profiles for the selected category and weights.')
    selected = {k: w / total_weight for k, w in selected.items() if w > 0}

    # Race-trim active aero: 2025 DRS closed on normal race lap; 2026 X-mode active on straights / TrackMarkup x_mode zones
    act_26 = None
    if p26:
        xm_src = xmode_map if xmode_map is not None else straight_mask.astype(float)
        act_26 = build_aero_activation_map(
            stations, length_m, p26[0], xmode_map=xm_src, kappa_h=kap_h,
            maintrack_spline_pts=maintrack_spline_pts,
        )

    bp = float(barometric_pressure)
    raw_rows: dict[str, dict] = {}
    for lv in DOWNFORCE_LEVELS:
        fw_p, rw_p = WING_PRESETS_BY_DOWNFORCE[lv]
        s_norm = 0.5 * (fw_p + rw_p) / 48.0

        times = {key: [] for key in keys}
        means = {}
        for key, cars in classes.items():
            for car in cars:
                wing = AI_WING_PRESETS_BY_PACKAGE.get(car.package, {}).get(lv, (fw_p, rw_p))
                sol = solve_qss_3d(
                    grid, car, wing, xmode_map=act_26 if key == 'f1_2026' else None,
                    grip_scale=grip_scale, fuel_kg=min(fuel_kg, car.fuel_capacity_kg),
                    ers_mode=1 if car.has_ers else 0, barometric_pressure=bp,
                )
                ds = np.diff(sol.stations_m)
                vm = 0.5 * (sol.speed_mps[:-1] + sol.speed_mps[1:])
                cd = 0.5 * (sol.cd_profile[:-1] + sol.cd_profile[1:])
                _, drag_coefficient = qss_bank_and_drag(grid, car)
                drag_mj = float(np.sum(drag_coefficient * bp * cd * vm ** 2 * ds)) * 1e-6
                times[key].append((car.car, sol.lap_time_s, sol.vmax_mps, drag_mj))
            if cars:
                means[key] = np.mean([row[1:] for row in times[key]], axis=0)
        weighted_lap, vmax_mean, edrag_mean = sum(w * means[k] for k, w in selected.items())

        def _team_stats(rows_c: list[tuple[str, float, float, float]]) -> dict | None:
            if not rows_c:
                return None
            fastest = min(rows_c, key=lambda r: r[1])
            slowest = max(rows_c, key=lambda r: r[1])
            return dict(
                count=len(rows_c),
                mean_vmax_mps=float(np.mean([r[2] for r in rows_c])),
                mean_drag_energy_mj=float(np.mean([r[3] for r in rows_c])),
                mean_s=float(np.mean([r[1] for r in rows_c])),
                min_s=float(fastest[1]),
                max_s=float(slowest[1]),
                spread_s=float(slowest[1] - fastest[1]),
                fastest_car=fastest[0],
                slowest_car=slowest[0],
                per_car={r[0]: round(float(r[1]), 4) for r in rows_c},
            )

        raw_rows[lv] = dict(
            level=lv,
            wings=(int(fw_p), int(rw_p)),
            ai_wings={
                pkg: tuple(int(w) for w in wmap[lv])
                for pkg, wmap in AI_WING_PRESETS_BY_PACKAGE.items()
            },
            s_norm=s_norm,
            raw_lap_s=float(weighted_lap),
            drag_energy_mj=float(edrag_mean),
            vmax_mps=float(vmax_mean),
            vmax_kph=float(vmax_mean * 3.6),
            **{key: _team_stats(rows) for key, rows in times.items()},
            f2_2025_mean_s=float(means['f2_2025'][0]) if p_f2 else None,
        )

    c_fuel, c_ind, c_trap, c_tyre, s_opt_base = _STINT_WEIGHTS
    vmax_vl = raw_rows['very_low']['vmax_mps']
    str_km = max(0.0, max_straight_m - 250.0) * 1e-3
    for lv in DOWNFORCE_LEVELS:
        r = raw_rows[lv]
        s_n = r['s_norm']
        eff_df = bp * (0.55 + 0.45 * s_n)
        stint_s = (
            r['raw_lap_s']
            + c_fuel * r['drag_energy_mj']
            + c_ind * bp * (f_straight ** 2) * (s_n ** 2) * length_km
            + c_trap * str_km * (vmax_vl - r['vmax_mps'])
            + c_tyre * ((max(0.0, s_opt_base - eff_df)) ** 2) * ((1.0 - f_straight) ** 1.5) * length_km
        )
        r['stint_score_s'] = float(stint_s)

    criterion = 'raw_lap_s' if objective == 'fastest_lap' else 'stint_score_s'
    optimal_level = min(DOWNFORCE_LEVELS, key=lambda lv: raw_rows[lv][criterion])
    best_stint = min(row['stint_score_s'] for row in raw_rows.values())
    best_raw = min(row['raw_lap_s'] for row in raw_rows.values())

    level_table = []
    for lv in DOWNFORCE_LEVELS:
        r = dict(raw_rows[lv])
        r.pop('s_norm', None)
        r['delta_s'] = float(r[criterion] - raw_rows[optimal_level][criterion])
        r['stint_delta_s'] = float(r['stint_score_s'] - best_stint)
        r['raw_delta_s'] = float(r['raw_lap_s'] - best_raw)
        level_table.append(r)

    elapsed_ms = (_time.perf_counter() - t_start) * 1000.0
    opt_row = next(r for r in level_table if r['level'] == optimal_level)
    return dict(
        method='physical_qss_3d',
        optimal_level=optimal_level,
        recommended_preset=PRESET_MODE_BY_LEVEL[optimal_level],
        reference_track=CANONICAL_REFERENCE_TRACKS_BY_LEVEL[optimal_level],
        barometric_pressure=bp,
        grip_scale=float(grip_scale),
        objective=objective, category=category, criterion=criterion, weights=selected,
        length_m=length_m,
        straight_fraction=f_straight,
        max_straight_m=max_straight_m,
        race_roster=roster_report,
        peloton_counts={
            'f1_2025': len(p25),
            'f1_2026': len(p26),
            'f2_2025': len(p_f2),
            'total_f1': len(p25) + len(p26),
        },
        peloton_spread_s={
            'f1_2025': opt_row['f1_2025']['spread_s'] if opt_row['f1_2025'] else 0.0,
            'f1_2026': opt_row['f1_2026']['spread_s'] if opt_row['f1_2026'] else 0.0,
        },
        levels=level_table,
        elapsed_ms=float(elapsed_ms),
    )


_QUALIFYING_PACKAGES = {
    'F1_2025': 'f1_2025_vehicle_package', 'F1_2026': 'f1_2026_vehicle_package',
    'F2': 'f2_2025_vehicle_package',
}
_F1_2025_CONSTRUCTORS = frozenset(('ferrari', 'force_india', 'haas', 'lotus', 'mclaren',
                                   'mercedes', 'redbull', 'sauber', 'toro_rosso', 'williams'))
_QUALIFYING_ROSTER = {'F1_2025': _F1_2025_CONSTRUCTORS,
                      'F1_2026': _F1_2025_CONSTRUCTORS | {'gm_cadillac'}, 'F2': {'f2_car'}}


def _charge_on_lap(draw, regen_k, regen_h, cap, k_limit, initial):
    """Causal storage estimate in J. The lap allowance applies to accepted MGU-K charge.

    The QSS grid cannot resolve direct H-to-K delivery. Route estimated H to
    the store only, after K, and never credit either source above capacity.
    Preserve a negative minimum so a later recovery cannot mask a deficit.
    """
    energy = minimum = initial
    accepted_k = accepted_h = 0.
    for spent, k, h in zip(draw.tolist(), regen_k.tolist(), regen_h.tolist(), strict=True):
        energy -= spent
        minimum = min(minimum, energy)
        room = max(cap - energy, 0.)
        stored_k = min(k, room, max(k_limit - accepted_k, 0.))
        stored_h = min(h, max(room - stored_k, 0.))
        accepted_k += stored_k
        accepted_h += stored_h
        energy += stored_k + stored_h
    return energy, minimum, accepted_k, accepted_h


def _qualifying_energy(grid, car, sol, fuel_kg, bp, initial_fraction, power_fraction):
    """Reconstruct motor work from the same left-end forces as the forward speed pass."""
    common = car.ers_common
    cap = float(common['EnergyStoreCapacity'])
    discharge_limit = float(common['DeployLimitMGUK'])
    recovery_limit = ER.harvest_limit_j(car, qualifying=True)
    discharge_eff = car.deploy_efficiency
    recovery_eff = float(common['EnergyHarvestEfficencyMGUK'])
    if not (0 < cap < math.inf and 0 <= discharge_limit < math.inf and 0 <= recovery_limit < math.inf
            and 0 <= recovery_eff <= 1 and 0 <= initial_fraction <= 1 and 0 <= power_fraction <= 1):
        raise ValueError(f'Invalid native ERS limits for {car.car}')
    v = sol.speed_mps
    ds = np.diff(np.r_[sol.stations_m, grid['length_m']])
    mass = car.base_mass_kg + fuel_kg
    _, drag_coefficient = qss_bank_and_drag(grid, car)
    resistance = (drag_coefficient * bp * sol.cd_profile * v*v +
                  ROLLING_RESISTANCE_COEFF * sol.normal_load_n + mass * GRAVITY * np.sin(grid['grade_rad']))
    wheel_work = 0.5 * mass * (np.roll(v, -1)**2 - v*v) + resistance * ds
    ds_over_v = ds / np.maximum(v, 12.0)
    partial = (sol.wing_open_front > 0.5) & (sol.wing_open_rear < 0.5)
    dt = ds / np.maximum(0.5 * (v + np.roll(v, -1)), 0.5)
    deploy_w = ers_deploy_cap(car, v, dt, 3, partial_xmode=partial)
    pw_ice = car.ice_lut_at(v)
    # ICE supplies the requested wheel work first. Spend electrical energy only on
    # extra shaft work delivered to the tyres under the interpolated hybrid power cap.
    motor_work = np.clip(wheel_work / car.eta_trans - pw_ice * ds_over_v, 0.,
                         power_fraction * deploy_w * ds_over_v)
    draw = motor_work / discharge_eff
    # Same rear MGU-K torque contribution used in max_mechanical_brake_force_n.
    # Credit dissipative braking within motor, transmission, MaxDeratePower, and VTF limits;
    # for 2025 cars (MGU-H present), include continuous exhaust MGU-H recovery on positive throttle.
    regen_force = car.max_brake_torque_mguk_nm * 2.5 / car.wheel_radius_rear_m
    max_mguk_harv_w = min(
        float(common['MaxDeployPower']),
        abs(float(common.get('MaxDeratePower', -common['MaxDeployPower']))),
    )
    regen = recovery_eff * np.minimum(np.maximum(-wheel_work, 0.) * car.eta_trans,
                                      np.minimum(regen_force * ds, max_mguk_harv_w * ds_over_v))
    if sol.derate_harvest_w is not None:
        regen += recovery_eff * np.where(wheel_work > 0., sol.derate_harvest_w * ds_over_v, 0.)
    exhaust = np.zeros_like(regen)
    mguh_model = 'none'
    if not car.supports_xmode:
        mguh_eff = float(common.get('EnergyHarvestEfficencyMGUH', 0.0))
        exh_coeff = float(common.get('ExhaustPowerCoefficient', 0.0))
        if not (0. <= mguh_eff <= 1. and 0. <= exh_coeff < math.inf):
            raise ValueError(f'Invalid MGU-H efficiency or exhaust coefficient for {car.car}')
        if mguh_eff > 0.0 and exh_coeff > 0.0:
            mguh_model = 'estimated_to_store_only'
            throttle_frac = np.clip((wheel_work / np.maximum(car.eta_trans * np.maximum(pw_ice, 1.0) * ds_over_v, 1.0)), 0.0, 1.0)
            mguh_w = min(110_000.0, exh_coeff * 1200.0 * 3.8 * mguh_eff)
            exhaust = mguh_w * throttle_frac * ds_over_v
    if any(not np.isfinite(flow).all() or np.any(flow < 0.) for flow in (draw, regen, exhaust)):
        raise ValueError(f'Invalid ERS energy transfer for {car.car}')
    initial = cap * initial_fraction
    energy, minimum, stored_k, stored_h = _charge_on_lap(draw, regen, exhaust, cap, recovery_limit, initial)
    deployed = float(draw.sum())
    return dict(capacity_j=cap, initial_j=initial, final_j=float(energy), minimum_j=float(minimum),
                deployed_j=deployed, harvested_j=stored_k + stored_h, deploy_limit_j=discharge_limit,
                harvested_mguk_j=stored_k, harvested_mguh_j=stored_h, mguh_model=mguh_model,
                power_basis=car.ers_power_basis, harvest_limit_j=recovery_limit,
                deploy_efficiency=discharge_eff, hotlap_power_fraction=power_fraction,
                feasible=bool(minimum >= 0. and deployed <= discharge_limit))


def _qualifying_team_lap(grid, car, wing, aero, fractions, conditions, *, return_solution=False):
    fuel = conditions['fuel_kg']
    if fuel > car.fuel_capacity_kg:
        raise ValueError(f'Qualifying fuel exceeds VTF capacity for {car.car}')
    def evaluate(fraction):
        sol = solve_qss_3d(grid, car, wing, xmode_map=aero, grip_scale=conditions['grip_scale'],
                           fuel_kg=fuel, ers_mode=3 if car.has_ers else 0,
                           barometric_pressure=conditions['barometric_pressure'], ers_power_fraction=fraction,
                           periodic_flying_lap=True)
        if sol.cycle_residual_mps >= 1e-5 or not np.isfinite(sol.lap_time_s):
            raise ValueError(f'Flying-lap speed did not converge for {car.car}')
        if not car.has_ers:
            return sol, dict(capacity_j=0., initial_j=0., final_j=0., minimum_j=0., deployed_j=0.,
                             harvested_j=0., harvested_mguk_j=0., harvested_mguh_j=0., mguh_model='none',
                             power_basis='none', deploy_limit_j=0., harvest_limit_j=0., hotlap_power_fraction=0.,
                             feasible=True)
        return sol, _qualifying_energy(grid, car, sol, fuel, conditions['barometric_pressure'],
                                       conditions['initial_ers_fraction'], fraction)
    solution, energy = evaluate(1.)
    if not energy['feasible']:
        # Find a feasible common multiplier for the native hotlap map, with a fresh
        # periodic speed solution and causal state-of-charge trace at every trial.
        lo, hi = 0., 1.
        solution, energy = evaluate(0.)
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            trial, budget = evaluate(mid)
            if budget['feasible']:
                lo, solution, energy = mid, trial, budget
            else:
                hi = mid
    s = np.r_[solution.stations_m, grid['length_m']]
    t = np.r_[solution.elapsed_time_s, solution.lap_time_s]
    v = np.r_[solution.speed_mps, solution.speed_mps[0]]
    sectors = None
    if fractions is not None:
        # Interpolate time under constant interval acceleration; a timing gate may
        # split a single grid interval, including the wrap interval before the line.
        at = np.asarray(fractions) * grid['length_m']
        i = np.clip(np.searchsorted(s, at, side='right') - 1, 0, len(s)-2)
        offset = at - s[i]
        v_at = np.sqrt(np.maximum(0., v[i]**2 + (v[i+1]**2 - v[i]**2) * offset / (s[i+1] - s[i])))
        crossings = t[i] + 2. * offset / (v[i] + v_at)
        sectors = np.diff(np.r_[0., crossings, solution.lap_time_s]).tolist()
    ds = np.diff(s)
    fw, rw = solution.wing_open_front > 0., solution.wing_open_rear > 0.
    report = dict(car=car.car, lap_s=solution.lap_time_s, sectors_s=sectors, vtf_source=car.vtf_source,
                wing_settings=list(wing), ers=energy, active_aero_m=float(ds[fw | rw].sum()),
                front_open_m=float(ds[fw].sum()), rear_open_m=float(ds[rw].sum()),
                flying_start_mps=float(v[0]), cycle_residual_mps=solution.cycle_residual_mps)
    return (report, solution) if return_solution else report


def qualifying_roster(peloton, selected):
    """Resolve stock VTF profiles and evidence of complete, unambiguous category coverage."""
    report = {}
    roster = {}
    for key in selected:
        package = _QUALIFYING_PACKAGES[key]
        cars = {}
        for car in peloton.get(package, ()):
            if car.package != package or car.car not in _QUALIFYING_ROSTER[key]:
                continue
            # F2's native stock chassis is shared by the teams (one f2_car VTF).
            if key != 'F2' and (not car.has_ers or 3 not in car.ers_modes or
                not {'EnergyStoreCapacity','DeployLimitMGUK','HarvestLimitMGUK','EnergyHarvestEfficencyMGUK',
                     'MaxDeployPower'}.issubset(car.ers_common)):
                report['reason'] = f'Missing VTF hotlap ERS limits for {key}/{car.car}'
                return roster, report
            if car.car in cars:
                previous = cars[car.car]
                same_xml = car.vtf_xml_sha256 and car.vtf_xml_sha256 == previous.vtf_xml_sha256
                if not same_xml and (car.vtf_source != previous.vtf_source or
                                     car.vtf_xml_sha256 != previous.vtf_xml_sha256):
                    report['reason'] = f'Ambiguous VTF for {key}/{car.car}'
                    return roster, report
            else:
                cars[car.car] = car
        roster[key] = [cars[name] for name in sorted(cars)]
    missing = [k for k in roster if not roster[k]]
    missing_teams = {k: sorted(_QUALIFYING_ROSTER[k] - {c.car for c in cars}) for k,cars in roster.items()}
    report.update(missing_classes=missing, team_counts={k:len(v) for k,v in roster.items()},
                  missing_teams=missing_teams, roster_complete=not any(missing_teams.values()))
    if not report['roster_complete']:
        report['reason'] = 'Missing qualifying VTF: ' + '; '.join(
            k + '/' + ', '.join(names) for k,names in missing_teams.items() if names)
        return roster, report
    return roster, report


def optimize_qualifying_downforce(
    ribbon_or_curve, peloton, *, sector_fractions=None, drs_map=None, xmode_map=None, category='all',
    fuel_kg=10., initial_ers_fraction=1., barometric_pressure=1., grip_scale=1.,
    maintrack_spline_pts: np.ndarray | None = None,
):
    """Rank the five package-specific wing settings on the same closed dry flying lap."""
    aliases = {k.lower(): k for k in _QUALIFYING_PACKAGES}
    aliases.update({v: k for k, v in _QUALIFYING_PACKAGES.items()})
    aliases.update({'f2_2025': 'F2', 'f1_25': 'F1_2025', 'f1_26': 'F1_2026'})
    selected = list(_QUALIFYING_PACKAGES) if str(category).lower() == 'all' else [aliases[str(category).lower()]]
    if not (0 <= initial_ers_fraction <= 1 and math.isfinite(fuel_kg) and fuel_kg >= 0 and
            math.isfinite(grip_scale) and grip_scale > 0 and 0.5 <= barometric_pressure <= 1.2):
        raise ValueError('Invalid qualifying fuel, charge, density or grip')
    fractions = None if sector_fractions is None else list(sector_fractions)
    if fractions is not None:
        if len(fractions) == 4 and fractions[0] == 0 and fractions[-1] == 1:
            fractions = fractions[1:3]
        if len(fractions) != 2 or not 0 < fractions[0] < fractions[1] < 1:
            raise ValueError('Qualifying needs two ordered timing gates strictly inside the lap')
    conditions = dict(fuel_kg=fuel_kg, initial_ers_fraction=initial_ers_fraction,
                      barometric_pressure=barometric_pressure, grip_scale=grip_scale, weather='dry',
                      tyre_state='fresh dry reference grip, fixed for the lap', flying_start='periodic speed',
                      active_aero_max_abs_curvature_per_m=1./280.,
                      ers_policy='VTF hotlap, uniform power scaling, ICE first. K recovery has a lap cap. '
                                 'Estimated MGU-H recovery, where present, feeds the battery only.')
    weights = {k: 1. / len(selected) for k in selected}
    report = dict(method='qualifying_flying_lap_qss_3d', objective='qualifying', category=category,
                  weights=weights, conditions=conditions, optimal_level=None, levels=[], runner_up_gap_s=None,
                  status='insufficient_data', numerical_sensitivity=None)
    roster, coverage = qualifying_roster(peloton, selected)
    report.update(coverage)
    if coverage.get('reason'):
        return report
    grid = sample_track_grid_5m(ribbon_or_curve, closed=True)
    st = grid['stations_m']
    if len(st) >= 4 and abs(float(st[-1]) - float(grid['length_m'])) <= 1e-9:
        n_orig = len(st)
        grid = {
            k: (val[:-1] if isinstance(val, np.ndarray) and val.ndim and len(val) == n_orig else val)
            for k, val in grid.items()
        }
        st = grid['stations_m']
    if (len(st) < 3 or st[0] != 0. or st[-1] >= grid['length_m'] or
        not np.isfinite(grid['length_m']) or np.any(np.diff(st) <= 0.) or
        any(np.shape(grid[k]) != st.shape or not np.isfinite(grid[k]).all()
            for k in ('stations_m','kappa_h','kappa_v','grade_rad','banking_in_rad'))):
        raise ValueError('Expected finite ordered periodic stations in [0, lap length)')
    masks = {}
    for key in selected:
        zones = xmode_map if key == 'F1_2026' else drs_map
        front, rear = build_aero_activation_map(
            st, grid['length_m'], roster[key][0], zones, grid['kappa_h'],
            maintrack_spline_pts=maintrack_spline_pts,
        )
        masks[key] = (front if key == 'F1_2026' else np.zeros_like(rear), rear)

    def evaluate_level(level, sample, aero):
        classes = {}
        for key in selected:
            wing = AI_WING_PRESETS_BY_PACKAGE[_QUALIFYING_PACKAGES[key]][level]
            teams = [_qualifying_team_lap(sample, car, wing, aero[key], fractions, conditions) for car in roster[key]]
            classes[key] = dict(lap_s=float(np.mean([t['lap_s'] for t in teams])), teams=teams,
                                sectors_s=np.mean([t['sectors_s'] for t in teams], axis=0).tolist() if fractions else None)
        return dict(level=level, weighted_lap_s=sum(weights[k]*classes[k]['lap_s'] for k in selected),
                    classes=classes, sectors_s=[sum(weights[k]*classes[k]['sectors_s'][i] for k in selected)
                                                for i in range(3)] if fractions else None)

    rows = [evaluate_level(level, grid, masks) for level in DOWNFORCE_LEVELS]
    ranked = sorted(rows, key=lambda row: (row['weighted_lap_s'], DOWNFORCE_LEVELS.index(row['level'])))
    winner, second = ranked[:2]
    gap = second['weighted_lap_s'] - winner['weighted_lap_s']
    for row in rows:
        row['delta_s'] = row['weighted_lap_s'] - winner['weighted_lap_s']
        for key, result in row['classes'].items():
            result['delta_s'] = result['lap_s'] - min(r['classes'][key]['lap_s'] for r in rows)
            for i, t in enumerate(result['teams']):
                t['delta_s'] = t['lap_s'] - min(r['classes'][key]['teams'][i]['lap_s'] for r in rows)
    step = float(np.median(np.diff(st)))
    resolution = None
    if len(st) >= 6:
        coarse = {k:(v[::2] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(st) else v)
                  for k,v in grid.items()}
        coarse_masks = {k:(fw[::2], rw[::2]) for k,(fw,rw) in masks.items()}
        co_times = [evaluate_level(r['level'], coarse, coarse_masks)['weighted_lap_s'] for r in (winner, second)]
        coarse_gap = co_times[1] - co_times[0]
        change = abs(gap - coarse_gap)
        resolution = dict(fine_step_m=step, coarse_step_m=float(np.median(np.diff(coarse['stations_m']))),
                          fine_gap_s=gap, coarse_gap_s=coarse_gap, gap_change_s=change,
                          resolved=bool(gap > change and coarse_gap > 0.))
    return dict(report, status='ok', optimal_level=winner['level'], runner_up_level=second['level'],
                runner_up_gap_s=gap, levels=rows, numerical_sensitivity=resolution, grid_step_m=step,
                length_m=float(grid['length_m']), stations=len(st), sector_fractions=fractions)
