"""Zero-donor multi-class <brake_line> union, per-corner .brakelinesettings, and 3D QSS .vp_times synthesis (T-09).

Eliminates donor-track data dependencies for custom tracks across all three AI synthesis stages:
  1. Unified Multi-Category `.aispline` `<brake_line>` / `<corner_start_line>` / `<corner_end_line>` synthesis:
     - Covers the union of physical 3D braking/lift zones across `F1 2025`, `F1 2026`, and `F2` in both dry
       (`grip = 1.0`) and wet (`grip = 0.68`) conditions, merged with signed curvature apexes.
     - Guarantees `S < B < E`, single `<brake_line>` per gate (`Gate+0xd0`), `>= 2` gates separation from
       pit `fork`/`join` where zone span permits (never on `fork`/`join`), `< 256` markers per channel
       `ch0..ch6`, and `endpoint_radii` (`node+0xbc`) apex alignment (`native_brake_markers.repair` changes == 0).
  2. Physics-based per-corner & per-category `.brakelinesettings` (`AIBrakeSettings`):
     - Computes individualized `curvature_modifiers` per corner and per `(tyre_set, mass_bias, grip)` row from
       3D QSS cornering/braking physics (`grade`, `banking`, `kappa_v` crests, `barometricReferencePressure`,
       per-team VTF aero/mass) mapped against native `endpoint_radii` (`retail 1.0.145.2472 RVA 0x60daf0`) and `.copd` (`AICornering`).
     - Prevents phantom lifts in `F1 2025` dry on `F2`/wet-only medium-fast sweepers while preserving accurate
       braking for `F2` and wet rows, Safety Car empty wet blocks, and `id=910` `max_speed` in m/s.
  3. Direct 3D QSS `.vp_times` (`VPTimes`) synthesis without donor track scaling:
     - Evaluates Block 0 (`main` on `5.0` m grid) and Block 1 (`TrackSpaceSpline[@name='pit_1']` on `5.0` m grid)
       directly via vectorized 3D QSS dynamics across all `(tyre_cat, engine_eff, vp_difficulty, damage, ers_cat,
       mass_kg, grip)` rows, obeying conservative FP32 pit-limiter vertex capping (`pit_velocity_cap_check`).
"""
from __future__ import annotations

import copy
import dataclasses
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy import ndimage

from . import dynamics as VD
from . import loaded_turns as LT
from . import vp_physics as VPP
from . import vp_acceleration as AC
from . import vp_contact as VC
from .vp_budget import DeployAudit
from . import ers_recovery as ER
from . import vp_f2 as F2
from . import native_ai_curve as NC
from . import vp_times as VPT
from .brake_geometry import signed_apexes, signed_curvature, WINDOW_M, window_curvature, main_brake_basins
from .track_surface_grid import KIND_ROAD
from .native_endpoint_radius import endpoint_radii

# Radius separating regular braking corners from fast sweepers in the default fit.
APEX_RADIUS_M = 195.

# Canonical official AIBrakeSettings (mass_bias, grip) grids verified on F1 25 v1.27
CANONICAL_BRAKE_GRIDS: dict[str, dict[str, tuple[tuple[float, ...], tuple[float, ...]]]] = {
    'f1_2025_vehicle_package': {
        'slicks': ((-250.0, -200.0, -150.0, -100.0, -50.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
        'wets':   ((-250.0, -200.0, -150.0, -100.0, -50.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
    },
    'f1_2025_world_vehicle_package': {
        'slicks': ((-250.0, -200.0, -150.0, -100.0, -50.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
        'wets':   ((-250.0, -200.0, -150.0, -100.0, -50.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
    },
    'f1_2026_vehicle_package': {
        'slicks': ((-220.0, -165.0, -110.0, -55.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
        'wets':   ((-220.0, -165.0, -110.0, -55.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
    },
    'f2_2025_vehicle_package': {
        'slicks': ((-70.0, -35.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
        'wets':   ((-70.0, -35.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
    },
    'f1_2024_story_vehicle_package': {
        'slicks': ((-50.0, -25.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
        'wets':   ((-50.0, -25.0, 0.0, 55.0, 110.0),
                   (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)),
    },
    'f1_safetycar_package': {
        'slicks': ((0.0,), (0.85, 0.8, 0.75, 0.7)),
        'wets':   ((), ()),  # Official Safety Car wet blocks are intentionally empty
    },
}

DEFAULT_DIFFICULTY_KNOTS: dict[str, tuple[float, ...]] = {
    'f1_2025_vehicle_package': (0.0, 0.415, 0.5, 0.605, 0.7, 0.835, 0.91, 1.0),
    'f1_2025_world_vehicle_package': (0.0, 0.425, 0.495, 0.58, 0.7, 0.83, 0.905, 1.0),
    'f1_2026_vehicle_package': (0.0, 0.28, 0.37, 0.48, 0.625, 0.78, 0.87, 1.0),
    'f2_2025_vehicle_package': (0.0, 0.34, 0.43, 0.56, 0.66, 0.81, 0.89, 1.0),
    'f1_2024_story_vehicle_package': (0.0, 0.57, 0.65, 0.73, 0.815, 0.905, 0.95, 1.0),
}

MODIFIER_MIN = 0.82
MODIFIER_MAX = 1.45

VEHICLE_PACKAGES = ('f1_2025_vehicle_package', 'f1_2026_vehicle_package', 'f2_2025_vehicle_package')
# The three core classes are mandatory. Other packages are resolved only when
# requested by a track. All of them have their own VTF in the game.
VTF_PACKAGES = VEHICLE_PACKAGES + (
    'f1_2025_world_vehicle_package', 'f1_2024_story_vehicle_package', 'f1_2025_story_vehicle_package',
    'f2_2024_vehicle_package', 'f2_2026_vehicle_package',
)

def _synthetic_vtf_profile(package: str, car: str = 'generic') -> VD.CarAeroChassisProfile:
    """Self-contained physical CarAeroChassisProfile calibrated to VTF fleet medians (offline fallback)."""
    pkg = str(package or 'f1_2025_vehicle_package')
    if pkg == 'f1_safetycar_package' or 'safety_car' in str(car):
        ice_sp = np.array([[100.0, 140000.0], [450.0, 380000.0], [680.0, 490000.0], [760.0, 470000.0]], dtype=float)
        return VD.CarAeroChassisProfile(
            package='f1_safetycar_package',
            car=car or 'safety_car',
            year=2025,
            tyre_physics_group='f2_2025',
            base_mass_kg=1644.0,
            fuel_capacity_kg=80.0,
            body_drag_min=0.42,
            body_drag_max=0.48,
            front_lift_mult=0.35,
            rear_lift_mult=0.40,
            body_cl_front_base=0.22,
            body_cl_rear_base=0.30,
            fw_col=(0.05, 0.002, 0.0),
            fw_cod=(0.02, 0.0005, 0.0),
            rw_col=(0.08, 0.003, 0.0),
            rw_cod=(0.03, 0.0008, 0.0),
            wing_front_force_open=1.0,
            wing_front_drag_open=1.0,
            wing_rear_force_open=1.0,
            wing_rear_drag_open=1.0,
            num_front_wing_settings=50,
            num_rear_wing_settings=50,
            ice_power_spline=ice_sp,
            peak_ice_power_w=490000.0,
            final_drive=3.15,
            gear_ratios=(3.80, 2.62, 1.92, 1.48, 1.20, 1.00, 0.85),
            ers_modes={},
            speed_deploy_spline=None,
            speed_override_spline=None,
            q_aero=0.60,
            q_drag=0.72,
            mu_lat0=1.28,
            mu_drv0=1.22,
            mu_brk0=1.38,
            k_load=0.06,
            eta_trans=0.90,
            eta_brake=0.78,
            wheelbase_k=1.80,
        )
    if pkg.startswith('f2_'):
        ice_sp = np.array([[200.0, 160000.0], [650.0, 390000.0], [880.0, 462000.0], [940.0, 448000.0]], dtype=float)
        return VD.CarAeroChassisProfile(
            package=pkg,
            car=car or 'f2_car',
            year=2025,
            tyre_physics_group='f2_2025',
            base_mass_kg=785.0,
            fuel_capacity_kg=94.0,
            body_drag_min=0.46,
            body_drag_max=0.56,
            front_lift_mult=0.96,
            rear_lift_mult=0.96,
            body_cl_front_base=0.38,
            body_cl_rear_base=0.58,
            fw_col=(0.24, 0.0065, 0.0006),
            fw_cod=(0.065, 0.0014, 0.0004),
            rw_col=(0.38, 0.0085, 0.0008),
            rw_cod=(0.135, 0.0028, 0.0008),
            wing_front_force_open=1.0,
            wing_front_drag_open=1.0,
            wing_rear_force_open=0.38,
            wing_rear_drag_open=0.32,
            num_front_wing_settings=50,
            num_rear_wing_settings=50,
            ice_power_spline=ice_sp,
            peak_ice_power_w=462000.0,
            final_drive=3.10,
            gear_ratios=(3.635, 2.538, 1.944, 1.575, 1.325, 1.130),
            ers_modes={},
            speed_deploy_spline=None,
            speed_override_spline=None,
            q_aero=0.74,
            q_drag=0.70,
            mu_lat0=1.81,
            mu_drv0=1.56,
            mu_brk0=2.02,
            k_load=0.080,
            eta_trans=0.91,
            eta_brake=0.80,
            wheelbase_k=1.45,
        )
    if '2026' in pkg:
        ice_sp = np.array([[300.0, 220000.0], [850.0, 395000.0], [1100.0, 425000.0], [1220.0, 415000.0]], dtype=float)
        sds = np.array([[0.0, 1.0], [80.5, 1.0], [95.8, 0.20], [98.6, 0.0]], dtype=float)
        sos = np.array([[0.0, 1.0], [93.6, 1.0], [98.6, 0.0]], dtype=float)
        return VD.CarAeroChassisProfile(
            package='f1_2026_vehicle_package',
            car=car or 'mercedes',
            year=2026,
            tyre_physics_group='f1_2026',
            base_mass_kg=774.0,
            fuel_capacity_kg=110.0,
            body_drag_min=0.40,
            body_drag_max=0.50,
            front_lift_mult=0.96,
            rear_lift_mult=0.96,
            body_cl_front_base=0.62,
            body_cl_rear_base=0.95,
            fw_col=(0.44, 0.0085, 0.0008),
            fw_cod=(0.085, 0.0018, 0.0005),
            rw_col=(0.62, 0.0110, 0.0010),
            rw_cod=(0.185, 0.0038, 0.0011),
            wing_front_force_open=0.40,
            wing_front_drag_open=0.50,
            wing_rear_force_open=0.06,
            wing_rear_drag_open=0.30,
            num_front_wing_settings=50,
            num_rear_wing_settings=50,
            ice_power_spline=ice_sp,
            peak_ice_power_w=425000.0,
            final_drive=3.50,
            gear_ratios=(3.20, 2.35, 1.85, 1.52, 1.30, 1.14, 1.02, 0.93),
            ers_common={
                'EnergyStoreCapacity': 4_000_000.0,
                'DeployLimitMGUK': 13_000_000.0,
                'HarvestLimitMGUK': 8_500_000.0,
                'HarvestLimitQualifyingMGUK': 8_500_000.0,
                'EnergyDeployEfficiencyMGUK': 1.0,
                'EnergyHarvestEfficencyMGUK': 1.0,
                'MaxDeployPower': 350_000.0,
                'MaxDeratePower': -250_000.0,
            },
            ers_modes={
                0: {'name': 'None', 'nominal_gear_power_w': [0.0], 'derate_start_speed': 75.0},
                1: {'name': 'Medium', 'nominal_gear_power_w': [200000.0], 'derate_start_speed': 75.0},
                2: {'name': 'Overtake', 'nominal_gear_power_w': [350000.0], 'derate_start_speed': 100.0},
                3: {'name': 'Hotlap', 'nominal_gear_power_w': [300000.0], 'derate_start_speed': 75.0},
            },
            speed_deploy_spline=sds,
            speed_override_spline=sos,
            q_aero=0.78,
            q_drag=0.76,
            mu_lat0=1.835,
            mu_drv0=1.65,
            mu_brk0=2.22,
            k_load=0.080,
            eta_trans=0.95,
            eta_brake=0.82,
            wheelbase_k=2.22,
        )
    # Default: F1 2025 / F1 2025 World / F1 2024 Story
    base_mass = 825.0 if ('world' in pkg or '2024' in pkg) else 804.0
    ice_sp = np.array([[300.0, 280000.0], [850.0, 560000.0], [1120.0, 622000.0], [1240.0, 608000.0]], dtype=float)
    sds = np.array([[0.0, 1.0], [88.0, 1.0], [96.0, 0.35], [102.0, 0.0]], dtype=float)
    return VD.CarAeroChassisProfile(
        package=pkg,
        car=car or 'mercedes',
        year=2025,
        tyre_physics_group='f1_2025',
        base_mass_kg=base_mass,
        fuel_capacity_kg=110.0,
        body_drag_min=0.45,
        body_drag_max=0.56,
        front_lift_mult=0.96,
        rear_lift_mult=0.96,
        body_cl_front_base=0.82,
        body_cl_rear_base=1.15,
        fw_col=(0.54, 0.0095, 0.0009),
        fw_cod=(0.105, 0.0022, 0.0006),
        rw_col=(0.76, 0.0130, 0.0012),
        rw_cod=(0.225, 0.0045, 0.0013),
        wing_front_force_open=1.0,
        wing_front_drag_open=1.0,
        wing_rear_force_open=0.34,
        wing_rear_drag_open=0.29,
        num_front_wing_settings=50,
        num_rear_wing_settings=50,
        ice_power_spline=ice_sp,
        peak_ice_power_w=622000.0,
        final_drive=3.50,
        gear_ratios=(3.20, 2.35, 1.85, 1.52, 1.30, 1.14, 1.02, 0.93),
        ers_modes={
            0: {'name': 'None', 'nominal_gear_power_w': [0.0]},
            1: {'name': 'Medium', 'nominal_gear_power_w': [100000.0]},
            2: {'name': 'Overtake', 'nominal_gear_power_w': [120000.0]},
            3: {'name': 'Hotlap', 'nominal_gear_power_w': [120000.0]},
        },
        speed_deploy_spline=sds,
        speed_override_spline=sds,
        q_aero=0.92,
        q_drag=0.74,
        mu_lat0=1.74,
        mu_drv0=1.64,
        mu_brk0=2.24,
        k_load=0.060,
        eta_trans=0.95,
        eta_brake=0.82,
        wheelbase_k=2.85,
    )


# ---------------------------------------------------------------------------
# 1. Unified Multi-Category `.aispline` <brake_line> & Corner Zone Synthesis
# ---------------------------------------------------------------------------

def synthesize_multiclass_corners_and_brakes(
    main_points: np.ndarray,
    entry_gate: int,
    exit_gate: int,
    *,
    class_profiles: Mapping[str, VD.CarAeroChassisProfile] | None = None,
    downforce_level: str = 'medium',
    barometric_pressure: float = 1.0,
    apex_radius_m: float = APEX_RADIUS_M,
    sweeper_max_radius_m: float = 310.0,
    wet_grip: float = 0.68,
    min_connector_sep: int = 2,
    max_main_corners: int = 44,
) -> dict:
    """Synthesize ordered MAIN corner zones and <brake_line> gates across F1 2025, F1 2026, and F2 (dry + wet).

    Returns dict with:
      - `zones`: list of `(start_gate, end_gate, [apex_gates...])`
      - `track_lines`: sorted list of unique `<brake_line>` gate indices (`< n`)
      - `radius_by_apex`: `{apex_gate: planar_radius_m}`
      - `class_envelopes`: per-(class, condition) lap time & peak deceleration diagnostics
    """
    pts = np.asarray(main_points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 16 or not np.isfinite(pts).all():
        raise ValueError('MAIN route points must be finite (N, 3) with N >= 16')
    n = len(pts)
    entry_gate = int(entry_gate) % n
    exit_gate = int(exit_gate) % n

    profiles = dict(class_profiles or {})
    if not all(profiles.get(package) for package in VEHICLE_PACKAGES):
        raise ValueError('Pass explicit profiles for each of the three vehicle classes')
    grid = VD.sample_track_grid_5m(pts, step_m=VD.STEP_M, closed=True)
    grid_s = np.asarray(grid['stations_m'], dtype=float)
    kap_h = np.asarray(grid['kappa_h'], dtype=float)
    straight_xmode = (kap_h < (1.0 / 450.0)).astype(float)

    # Gate cumulative stations
    seg_g = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    s_gate = np.r_[0.0, np.cumsum(seg_g)][:-1]
    total_gate_len = max(float(np.sum(seg_g)), 1e-6)
    mean_gate_step = max(float(np.median(seg_g)), 1.0)

    # Evaluate 6 multi-category x weather 3D QSS envelopes: (F1 2025, F1 2026, F2) x (dry=1.0, wet=wet_grip)
    gate_speeds: dict[str, np.ndarray] = {}
    gate_accels: dict[str, np.ndarray] = {}
    envelope_meta: dict[str, dict] = {}
    for pkg_key in ('f1_2025_vehicle_package', 'f1_2026_vehicle_package', 'f2_2025_vehicle_package'):
        prof = profiles.get(pkg_key) or _synthetic_vtf_profile(pkg_key)
        fuel = min(45.0, prof.fuel_capacity_kg * 0.5)
        for cond, grip in (('dry', 1.0), ('wet', float(wet_grip))):
            xm = straight_xmode if (prof.supports_xmode and cond == 'dry') else None
            sol = VD.solve_qss_3d(
                grid,
                prof,
                downforce_level,
                xmode_map=xm,
                grip_scale=grip,
                fuel_kg=fuel,
                barometric_pressure=barometric_pressure,
            )
            tag = f'{pkg_key}:{cond}'
            v_g = np.interp(s_gate, grid_s, sol.speed_mps)
            s_mid = 0.5 * (grid_s[:-1] + grid_s[1:])
            ax_g = np.interp(np.clip(s_gate, s_mid[0], s_mid[-1]), s_mid, sol.longitudinal_accel_mps2)
            gate_speeds[tag] = v_g
            gate_accels[tag] = ax_g
            envelope_meta[tag] = dict(lap_time_s=sol.lap_time_s, vmin_mps=sol.vmin_mps, vmax_mps=sol.vmax_mps)

    # Precompute native endpoint_radii (node+0xbc) on every gate
    bc_radii = np.full(n, 1e6, dtype=float)
    for i in range(n):
        er = endpoint_radii(np.array([pts[(i + d) % n] for d in (-1, 0, 1, 2)]))
        if not er['zero_planar_chord'] and not er['float_max_fallback'] and abs(er['end_parameter_bc']) > 1e-6:
            bc_radii[i] = float(er['end_parameter_bc'])

    # Geometric apexes up to `apex_radius_m` PLUS broader sweepers/crests up to `sweeper_max_radius_m`
    # where ANY class/wet envelope actively brakes or lifts!
    strict_found = dict(signed_apexes(pts, True, apex_radius_m))
    broad_found = dict(signed_apexes(pts, True, sweeper_max_radius_m))
    k_signed = signed_curvature(pts, True)

    def _max_class_speed_drop_mps(ap_idx: int) -> tuple[float, float]:
        lookback = max(6, int(round(180.0 / mean_gate_step)))
        idx_win = (np.arange(ap_idx - lookback, ap_idx + 3)) % n
        near_win = (np.arange(ap_idx - 2, ap_idx + 3)) % n
        brk_win = (np.arange(ap_idx - max(4, lookback // 2), ap_idx + 2)) % n
        max_drop = 0.0
        min_ax = 0.0
        for tag, vg in gate_speeds.items():
            drop = float(np.max(vg[idx_win]) - np.min(vg[near_win]))
            ax_min = float(np.min(gate_accels[tag][brk_win]))
            if drop > max_drop:
                max_drop = drop
            if ax_min < min_ax:
                min_ax = ax_min
        return max_drop, min_ax

    candidate_radii: dict[int, float] = {}
    for ap_i, r_val in sorted(broad_found.items()):
        if ap_i in strict_found:
            candidate_radii[ap_i] = float(r_val)
            continue
        max_drop, min_ax = _max_class_speed_drop_mps(ap_i)
        # Include medium-fast sweepers / downhill bends / crests where F2 or wet must brake/lift!
        if max_drop >= 2.2 or min_ax <= -1.8:
            candidate_radii[ap_i] = float(r_val)

    # Also catch severe crest / downhill braking minima not aligned with a planar curvature peak (including across s=0)
    f2_wet_v = gate_speeds['f2_2025_vehicle_package:wet']
    for i in range(n):
        if any(min((i - ex) % n, (ex - i) % n) <= 6 for ex in candidate_radii):
            continue
        loc = np.array([f2_wet_v[(i - 3 + d) % n] for d in range(7)], dtype=float)
        if f2_wet_v[i] <= float(np.min(loc)) and f2_wet_v[i] < 68.0:
            max_drop, min_ax = _max_class_speed_drop_mps(i)
            if max_drop >= 8.5 and min_ax <= -3.0 and abs(bc_radii[i]) < 500.0:
                candidate_radii[i] = min(abs(bc_radii[i]), sweeper_max_radius_m)

    # Cap total corners if extremely dense track to stay far below < 256 marker channel ceiling
    if len(candidate_radii) > max_main_corners:
        ranked = sorted(candidate_radii.items(), key=lambda kv: kv[1])[:max_main_corners]
        candidate_radii = dict(sorted(ranked))

    apexes = sorted(candidate_radii.keys())
    if not apexes:
        # Degenerate pure-circle/oval fallback: place one safe apex at Tightest node+0xbc away from junctions
        safe_candidates = [i for i in range(4, n - 4) if abs(i - entry_gate) > 2 and abs(i - exit_gate) > 2]
        best_i = min(safe_candidates, key=lambda i: abs(bc_radii[i]))
        apexes = [best_i]
        candidate_radii[best_i] = float(min(abs(bc_radii[best_i]), 250.0))

    # Group close SAME-SIGN apexes into multi-apex complex zones (never merge opposite-sign S-bends!),
    # including across the closed s=0 boundary, and coalesce constant-radius arc plateaus into one primary apex.
    raw_groups: list[list[int]] = []
    for ap in apexes:
        if (
            raw_groups
            and (ap - raw_groups[-1][-1]) <= 10
            and np.sign(k_signed[ap]) == np.sign(k_signed[raw_groups[-1][-1]])
        ):
            raw_groups[-1].append(ap)
        else:
            raw_groups.append([ap])
    if (
        len(raw_groups) >= 2
        and (raw_groups[0][0] + n - raw_groups[-1][-1]) <= 10
        and np.sign(k_signed[raw_groups[0][0]]) == np.sign(k_signed[raw_groups[-1][-1]])
    ):
        seam_grp = raw_groups[-1] + [a + n for a in raw_groups[0]]
        raw_groups = raw_groups[1:-1] + [seam_grp]

    groups: list[list[int]] = []
    entry_hints: dict[int, int] = {}
    exit_hints: dict[int, int] = {}
    for grp in raw_groups:
        if len(grp) <= 1:
            groups.append(grp)
            continue
        clusters: list[list[int]] = [[grp[0]]]
        for ap in grp[1:]:
            prev = clusters[-1][-1]
            span_k = np.abs(k_signed[np.arange(prev, ap + 1) % n])
            valley = float(np.min(span_k))
            ref_min = min(abs(float(k_signed[prev % n])), abs(float(k_signed[ap % n])))
            if valley < 0.82 * ref_min and (ap - prev) >= 5:
                clusters.append([ap])
            else:
                clusters[-1].append(ap)
        distinct: list[int] = []
        for cl in clusters:
            max_k = max(abs(float(k_signed[a % n])) for a in cl)
            near_peak = [a for a in cl if abs(float(k_signed[a % n])) >= 0.96 * max_k]
            chosen_ap = near_peak[len(near_peak) // 2]
            if (chosen_ap % n) not in candidate_radii:
                candidate_radii[chosen_ap % n] = float(1.0 / max(abs(float(k_signed[chosen_ap % n])), 1e-5))
            entry_hints[chosen_ap] = cl[0]
            exit_hints[chosen_ap] = cl[-1]
            distinct.append(chosen_ap)
        groups.append(distinct)

    min_lead_gates = max(5, int(math.ceil(22.0 / mean_gate_step)))

    def _corner_entry_gate(ap: int, *, allow_wrap: bool) -> int:
        hint_lo = entry_hints.get(ap, ap)
        i = hint_lo
        steps = 0
        while (ap - i) < 36 and (allow_wrap or i > 1) and steps < max(n // 2, 1):
            prev_idx = (i - 1) % n
            if np.sign(k_signed[prev_idx]) != np.sign(k_signed[ap % n]) or abs(k_signed[prev_idx]) < 0.5 * abs(k_signed[ap % n]):
                break
            i -= 1
            steps += 1
        raw_entry = min(i - 4, hint_lo - min_lead_gates)
        return raw_entry if allow_wrap else max(1, raw_entry)

    def _zone_span_lo(z: list) -> int:
        return min(entry_hints.get(a, a) for a in z[2])

    def _zone_span_hi(z: list) -> int:
        return max(exit_hints.get(a, a) for a in z[2])

    min_tail_gates = max(6, int(math.ceil(22.0 / mean_gate_step)))
    zones = []
    for g in groups:
        wraps_start = g[0] == 0 or g[-1] >= n
        wraps_end = g[0] == 0 or g[-1] >= n - 1
        zs_g = _corner_entry_gate(g[0], allow_wrap=wraps_start)
        ze_raw = max(g[-1], exit_hints.get(g[-1], g[-1])) + min_tail_gates
        ze_g = ze_raw if wraps_end else min(n - 2, ze_raw)
        zones.append([zs_g, ze_g, list(g)])

    def _merge_adjacent_zones(prev_z: list, z_next: list) -> bool:
        """Resolve overlap between adjacent unwrapped zones; return True if merged in-place."""
        if prev_z[1] < z_next[0]:
            return False
        prev_hi = _zone_span_hi(prev_z)
        next_lo = _zone_span_lo(z_next)
        if next_lo - prev_hi >= 3:
            mid = (prev_hi + next_lo) // 2
            prev_z[1] = max(prev_hi + 1, min(mid, next_lo - 2))
            z_next[0] = max(prev_z[1] + 1, min(z_next[0], next_lo - 1))
            return False
        prev_z[1] = max(prev_z[1], z_next[1])
        for ap_u in z_next[2]:
            if all(a % n != ap_u % n for a in prev_z[2]):
                if ap_u in entry_hints:
                    entry_hints[ap_u] = entry_hints[ap_u]
                prev_z[2].append(ap_u)
        prev_z[2].sort()
        return True

    # Resolve overlapping adjacent zones (including tail-to-head across closed s=0)
    merged_zones: list[list] = []
    for z in zones:
        if not merged_zones or not _merge_adjacent_zones(merged_zones[-1], z):
            merged_zones.append(z)
    if len(merged_zones) >= 2:
        head = merged_zones[0]
        head_unw = [head[0] + n, head[1] + n, [a + n for a in head[2]]]
        # Carry any hints on unwrapped head apexes
        for a_orig, a_unw in zip(head[2], head_unw[2]):
            if a_orig in entry_hints:
                entry_hints[a_unw] = entry_hints[a_orig] + n
            if a_orig in exit_hints:
                exit_hints[a_unw] = exit_hints[a_orig] + n
        if _merge_adjacent_zones(merged_zones[-1], head_unw):
            merged_zones.pop(0)
        elif head_unw[0] != head[0] + n:
            head[0] = head_unw[0] - n
    zones = merged_zones

    # Enforce connector separation around `entry_gate` and `exit_gate`
    strict_forbidden = {entry_gate, exit_gate}
    padded_forbidden = {
        (g + d) % n
        for g in (entry_gate, exit_gate)
        for d in range(-min_connector_sep, min_connector_sep + 1)
    }

    for idx, z in enumerate(zones):
        lo_bound = (zones[-1][1] - n + 1) if (idx == 0 and len(zones) > 1) else (zones[idx - 1][1] + 1 if idx > 0 else z[0] - 8)
        hi_bound = (zones[0][0] + n - 1) if (idx == len(zones) - 1 and len(zones) > 1) else (zones[idx + 1][0] - 1 if idx < len(zones) - 1 else z[1] + 8)
        lo_bound = max(lo_bound, z[1] - (n - 3))
        hi_bound = min(hi_bound, z[0] + (n - 3))
        max_start = _zone_span_lo(z) - 1
        min_end = _zone_span_hi(z) + 1

        for forbid in (padded_forbidden, strict_forbidden):
            if (z[0] % n) in forbid:
                shifted = False
                for step in range(1, 5):
                    cand_earlier = z[0] - step
                    if cand_earlier >= lo_bound and (cand_earlier % n) not in forbid:
                        z[0] = cand_earlier
                        shifted = True
                        break
                    cand_later = z[0] + step
                    if cand_later <= max_start and (cand_later % n) not in forbid:
                        z[0] = cand_later
                        shifted = True
                        break
                if shifted:
                    break

        for forbid in (padded_forbidden, strict_forbidden):
            if (z[1] % n) in forbid:
                shifted = False
                for step in range(1, 5):
                    cand_later = z[1] + step
                    if cand_later <= hi_bound and (cand_later % n) not in forbid:
                        z[1] = cand_later
                        shifted = True
                        break
                    cand_earlier = z[1] - step
                    if cand_earlier >= min_end and (cand_earlier % n) not in forbid:
                        z[1] = cand_earlier
                        shifted = True
                        break
                if shifted:
                    break

    def _s_unw(u_idx: int) -> float:
        return float(s_gate[u_idx % n]) + (u_idx // n) * total_gate_len

    # Select optimal `<brake_line>` gate per apex strictly inside `(z[0], z[1])`,
    # operating in unwrapped index coordinates so s=0 wrapping corners get valid entry brake leads.
    track_lines: list[int] = []
    used_gates: set[int] = set()
    for z_start, z_end, grp in zones:
        chosen_in_zone: list[int] = []
        for k_idx, ap in enumerate(grp):
            lo_g = z_start + 1 if k_idx == 0 else max(z_start + 1, (chosen_in_zone[-1] + ap) // 2 + 1)
            hi_g = z_end - 1 if k_idx + 1 == len(grp) else min(z_end - 1, (ap + grp[k_idx + 1]) // 2)
            if lo_g > hi_g:
                lo_g = hi_g = int(np.clip(ap, z_start + 1, z_end - 1))

            ap_entry = entry_hints.get(ap, ap)
            near_lo = max(lo_g, min(ap, ap_entry) - 3)
            near_hi = min(hi_g, ap + 2)
            max_after_apex_m = 14.75
            within_entry = lambda g: (_s_unw(g) - _s_unw(ap_entry)) <= max_after_apex_m
            within_apex = lambda g: (_s_unw(g) - _s_unw(ap)) <= max_after_apex_m
            cands = [g for g in range(near_lo, near_hi + 1) if (g % n) not in padded_forbidden and (g % n) not in used_gates and within_entry(g)]
            if not cands:
                cands = [g for g in range(lo_g, hi_g + 1) if (g % n) not in strict_forbidden and (g % n) not in used_gates and within_entry(g)]
            if not cands:
                cands = [g for g in range(z_start + 1, z_end) if (g % n) not in strict_forbidden and (g % n) not in used_gates and within_entry(g)]
            if not cands:
                cands = [g for g in range(near_lo, near_hi + 1) if (g % n) not in padded_forbidden and (g % n) not in used_gates and within_apex(g)]
            if not cands:
                cands = [g for g in range(lo_g, hi_g + 1) if (g % n) not in strict_forbidden and (g % n) not in used_gates and within_apex(g)]
            if not cands:
                cands = [g for g in range(z_start + 1, min(z_end, ap + 1)) if (g % n) not in strict_forbidden and (g % n) not in used_gates]
            if not cands:
                cands = [g for g in range(z_start + 1, z_end) if (g % n) not in strict_forbidden and (g % n) not in used_gates]
            if not cands:
                continue

            basin_cands = [g for g in range(lo_g, hi_g + 1) if (g % n) not in strict_forbidden and abs(bc_radii[g % n]) < 9e5]
            picks: list[int] = []
            if basin_cands:
                basin_best = min(basin_cands, key=lambda g: abs(bc_radii[g % n]))
                best_near = min(cands, key=lambda g: abs(bc_radii[g % n]))
                if (
                    abs(bc_radii[best_near % n]) > 1.85 * max(abs(bc_radii[basin_best % n]), 1e-3)
                    and (basin_best % n) not in used_gates
                ):
                    if within_entry(basin_best):
                        picks = [basin_best]
                    elif best_near < basin_best and abs(bc_radii[best_near % n]) < 9e5:
                        picks = [best_near, basin_best]
                    else:
                        picks = [best_near] if abs(bc_radii[best_near % n]) < 9e5 else [basin_best]
                else:
                    picks = [best_near]
            else:
                picks = [min(cands, key=lambda g: abs(g - max(z_start + 1, min(ap, ap_entry) - 1)))]

            for pick in picks:
                chosen_in_zone.append(pick)
                used_gates.add(pick % n)
                track_lines.append(pick % n)

    # Final safety filter: drop any zone with invalid/empty span or missing interior brake line (supporting s=0 wrap)
    def _gate_in_wrapped_zone(gm: int, zs_m: int, ze_m: int) -> bool:
        return (zs_m < gm < ze_m) if zs_m < ze_m else (gm > zs_m or gm < ze_m)

    valid_zones = []
    final_lines_set = set(track_lines)
    for zs_u, ze_u, grp in zones:
        if ze_u <= zs_u or (ze_u - zs_u) >= n:
            continue
        zs_m, ze_m = zs_u % n, ze_u % n
        if zs_m in strict_forbidden or ze_m in strict_forbidden or zs_m == ze_m:
            continue
        z_brakes = [g for g in final_lines_set if _gate_in_wrapped_zone(g, zs_m, ze_m)]
        if z_brakes:
            valid_zones.append([zs_m, ze_m, [a % n for a in grp]])
    valid_line_gates = sorted(
        g for g in final_lines_set
        if g not in strict_forbidden and any(_gate_in_wrapped_zone(g, zs_m, ze_m) for zs_m, ze_m, _ in valid_zones)
    )

    return dict(
        zones=valid_zones,
        track_lines=valid_line_gates,
        radius_by_apex=candidate_radii,
        class_envelopes=envelope_meta,
    )


# ---------------------------------------------------------------------------
# 2. Zero-Donor Physics-Based `.brakelinesettings` (AIBrakeSettings) Synthesis
# ---------------------------------------------------------------------------

def parse_copd_curves(copd_doc: Mapping | None) -> list[dict]:
    """Parse `!pkg` AICornering (`AICO`) document into fast numeric interpolation curves."""
    if not copd_doc or 'AICO' not in copd_doc:
        return []
    raw_list = copd_doc['AICO'].get('sampleSetList') or []
    curves = []
    for entry in raw_list:
        if not isinstance(entry, Mapping):
            raise ValueError('Invalid AICO controller record')
        weather = str(entry.get('weather_tyre', 'stri Dry')).lower().split()
        if not weather or weather[-1] not in ('dry', 'slicks', 'wet', 'wets'):
            raise ValueError('Unknown AICO weather tyre')
        wt = weather[-1]
        try:
            grip = float(str(entry['grip']).split()[-1])
            mass = float(str(entry['mass']).split()[-1])
            radii = np.array([float(str(x).split()[-1]) for x in entry['distanceList']], dtype=float)
            speeds = np.array([float(str(x).split()[-1]) for x in entry['speedList']], dtype=float)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError('Invalid AICO controller sample') from exc
        if len(radii) != len(speeds):
            raise ValueError('Inconsistent AICO distance and speed axes')
        order = np.argsort(radii)
        curves.append(dict(
            weather_tyre='wets' if wt in ('wet', 'wets') else 'slicks',
            has_weather_key=('weather_tyre' in entry),
            grip=grip,
            mass=mass,
            radii=radii[order],
            speeds=speeds[order],
        ))
    return curves


def _copd_speed_at_radius(
    curves: Sequence[dict],
    tyre_kind: str,
    mass_kg: float,
    grip: float,
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Bilinearly interpolate `(radii, speeds)` curve from `.copd` at `(tyre_kind, mass_kg, grip)`."""
    if not curves:
        return None
    sub = [c for c in curves if (not c['has_weather_key']) or c['weather_tyre'] == tyre_kind]
    if not sub:
        sub = list(curves)
    r_grid = sub[0]['radii']
    grips = sorted({round(c['grip'], 4) for c in sub})
    g_clamped = float(np.clip(grip, grips[0], grips[-1]))
    g_lo = max(g for g in grips if g <= g_clamped + 1e-6)
    g_hi = min(g for g in grips if g >= g_clamped - 1e-6)
    wg = 0.0 if abs(g_hi - g_lo) < 1e-6 else (g_clamped - g_lo) / (g_hi - g_lo)

    def _interp_mass(g_target: float) -> np.ndarray:
        # Use the same axis identity as the bracketing knots. A wider
        # tolerance can mix two curves and make the result row-order dependent.
        rows = sorted((c for c in sub if round(c['grip'], 4) == g_target), key=lambda c: c['mass'])
        if len(rows) == 1:
            return np.interp(r_grid, rows[0]['radii'], rows[0]['speeds'])
        m_vals = [r['mass'] for r in rows]
        mc = float(np.clip(mass_kg, m_vals[0], m_vals[-1]))
        lo_r = max((r for r in rows if r['mass'] <= mc + 1e-5), key=lambda r: r['mass'])
        hi_r = min((r for r in rows if r['mass'] >= mc - 1e-5), key=lambda r: r['mass'])
        wm = 0.0 if abs(hi_r['mass'] - lo_r['mass']) < 1e-5 else (mc - lo_r['mass']) / (hi_r['mass'] - lo_r['mass'])
        v0 = np.interp(r_grid, lo_r['radii'], lo_r['speeds'])
        v1 = np.interp(r_grid, hi_r['radii'], hi_r['speeds'])
        return (1.0 - wm) * v0 + wm * v1

    v_lo = _interp_mass(g_lo)
    v_hi = v_lo if wg == 0.0 else _interp_mass(g_hi)
    return r_grid, (1.0 - wg) * v_lo + wg * v_hi


def extract_corner_3d_metrics(aispline_root: ET.Element, ribbon_banking: tuple[np.ndarray, np.ndarray] | None = None,
                              *, main_grid=None) -> dict[int, dict]:
    """Extract per-`<brake_line>` 3D geometric & physical descriptors from `.aispline`."""
    gates = {int(g.get('id')): g for g in aispline_root.find('gates')}
    links = {int(e.get('id')): e for e in aispline_root.find('links')}
    main_route = next(r for r in aispline_root.find('routes') if r.get('type') == 'track')
    medges = [links[i] for i in range(int(main_route.get('from_link')), int(main_route.get('to_link')) + 1)]
    ids = [int(e.get('to_gate')) for e in medges]
    n = len(ids)
    where = {gid: idx for idx, gid in enumerate(ids)}

    pos = np.array([[float(gates[gid].find('position').get(c)) for c in 'xyz'] for gid in ids], dtype=float)
    nrm = np.array([[float(gates[gid].find('normal').get(c)) for c in 'xyz'] for gid in ids], dtype=float)
    off = np.array([
        float(next(
            (w.get('length') for w in (() if gates[gid].find('waypoints') is None else gates[gid].find('waypoints')) if w.get('type') == 'racing_line'),
            0.0,
        ))
        for gid in ids
    ], dtype=float)
    pts = pos + nrm * off[:, None]

    lengths = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    station = np.r_[0.0, np.cumsum(lengths)]
    coeff = NC.coefficients(np.vstack([pts[-1:], pts, pts[:2]]))

    # Smooth 3D grade, vertical curvature, and inward banking along gates
    dy = np.roll(pts[:, 1], -1) - np.roll(pts[:, 1], 1)
    ds2 = np.maximum(lengths + np.roll(lengths, 1), 1e-3)
    grade_raw = np.arcsin(np.clip(dy / ds2, -0.65, 0.65))
    grade_sm = ndimage.gaussian_filter1d(grade_raw, 1.5, mode='wrap')
    mean_ds = max(float(np.median(lengths)), 1.0)
    kappa_v = ndimage.gaussian_filter1d(np.roll(grade_sm, -1) - np.roll(grade_sm, 1), 1.2, mode='wrap') / (2.0 * mean_ds)
    k_signed = signed_curvature(pts, True)

    if main_grid is not None and 'gate_stations_m' in main_grid:
        grid_s = main_grid['stations_m']
        gate_s = main_grid['gate_stations_m'][:-1]
        period = main_grid['length_m']
        # A partial/unmeasured station contributes zero to solver physics.
        banking_in = np.interp(gate_s, grid_s, main_grid['banking_in_rad'], period=period)
    elif ribbon_banking is not None:
        src_s, src_b = ribbon_banking
        b_interp = np.interp(np.mod(station[:-1], float(src_s[-1])), src_s, src_b)
        banking_in = -np.sign(k_signed) * b_interp
    else:
        # Estimate track camber from gate.normal.y if tilted in 3D, matching `-np.sign(k_signed) * banking_rad`
        banking_in = -np.sign(k_signed) * np.arcsin(np.clip(nrm[:, 1], -0.45, 0.45))

    basins = main_brake_basins(aispline_root, ids, station)
    windows = {bid: (cid, ia, ib, lo, hi) for cid, ia, ib, group in basins for _, bid, lo, hi in group}
    metrics: dict[int, dict] = {}
    for brake in aispline_root.find('brake_lines'):
        bid, gid = int(brake.get('id')), int(brake.get('gate_id'))
        if bid not in windows:
            continue
        idx = where[gid]
        cid, ia, ib, lo_s, hi_s = windows[bid]

        er = endpoint_radii(np.array([pts[(idx + d) % n] for d in (-1, 0, 1, 2)]))
        if not er['zero_planar_chord'] and not er['float_max_fallback'] and abs(er['end_parameter_bc']) > 1.0:
            r_gate = float(np.clip(abs(er['end_parameter_bc']), 12.0, 500.0))
        else:
            r_gate = float(np.clip(1.0 / max(abs(k_signed[idx]), 1e-4), 12.0, 500.0))

        try:
            win = window_curvature(coeff, ids, station, lengths, n, ia, ib, lo_s, hi_s, window=WINDOW_M)
            r_basin = float(np.clip(1.0 / max(win['curvature'], 1e-4), 12.0, 500.0)) if win else r_gate
        except ValueError:
            r_basin = r_gate

        # Braking approach window (~75 m upstream of brake/apex gate)
        n_brk = max(4, int(round(75.0 / mean_ds)))
        brk_indices = (np.arange(idx - n_brk, idx + 1)) % n
        apex_indices = (np.arange(idx - 2, idx + 3)) % n
        approach_idx = (idx - max(n_brk + 3, int(round(130.0 / mean_ds)))) % n
        r_spline = float(np.clip(1.0 / max(float(np.max(np.abs(k_signed[apex_indices]))), 1e-4), 12.0, 500.0))

        metrics[bid] = dict(
            brake_id=bid,
            gate_id=gid,
            corner_id=cid,
            ordered_basin_station_m=(lo_s, hi_s),
            gate_index=idx,
            station_m=float(station[idx]),
            approach_station_m=float(station[approach_idx]),
            zone_stations_m=(float(station[ia % n]), float(station[ib % n])),
            r_gate_m=r_gate,
            r_basin_m=r_basin,
            r_spline_m=r_spline,
            grade_brk_rad=float(np.mean(grade_sm[brk_indices])),
            grade_apex_rad=float(np.mean(grade_sm[apex_indices])),
            banking_in_rad=float(np.mean(banking_in[apex_indices])),
            kappa_v_apex=float(np.min(kappa_v[apex_indices])),
        )
    return metrics


def _build_default_brake_schema(package: str, lines: Sequence[tuple[int, int]], pit_speed_limit_mps: float) -> ET.Element:
    """Construct canonical zero-donor `brake_line_settings` XML schema for `package`."""
    grid_spec = CANONICAL_BRAKE_GRIDS.get(package) or (
        CANONICAL_BRAKE_GRIDS['f2_2025_vehicle_package']
        if str(package).startswith('f2_')
        else CANONICAL_BRAKE_GRIDS['f1_2025_vehicle_package']
    )
    root = ET.Element('brake_line_settings')
    ET.SubElement(
        root,
        'info',
        start_date='01/01/2025',
        start_time='00:00:00',
        end_date='01/01/2025',
        end_time='00:00:00',
    )
    cap_str = f'{float(np.float32(pit_speed_limit_mps)):.6f}'
    for t_kind in ('slicks', 'wets'):
        masses, grips = grid_spec[t_kind]
        t_el = ET.SubElement(root, f'brake_line_tyre_sets_{t_kind}')
        for bid, _ in lines:
            bid_i = int(bid)
            is_cap = (bid_i == 910)
            bl = ET.SubElement(
                t_el,
                'brake_line',
                id=str(bid_i),
                curvature_gate='false' if is_cap else 'true',
                max_speed=cap_str if is_cap else '1000.000000',
            )
            bm = ET.SubElement(bl, 'braking_modifiers')
            cm = ET.SubElement(bl, 'curvature_modifiers')
            for m_bias in masses:
                for gr in grips:
                    ET.SubElement(bm, 'data', mass_bias=f'{m_bias:.6f}', grip=f'{gr:.6f}', modifier='1.000000')
                    ET.SubElement(cm, 'data', mass_bias=f'{m_bias:.6f}', grip=f'{gr:.6f}', modifier='1.000000')
    return root


def _extract_schema_identities(schema_root: ET.Element, lines: Sequence[tuple[int, int]], pit_speed_limit_mps: float,
                               *, safety_car: bool = False) -> ET.Element:
    """Extract clean `(tag, attrib, (mass_bias, grip))` structure from `schema_root`, discarding all donor modifiers."""
    ids = [int(bid) for bid, _ in lines]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Empty or duplicate target brake IDs')
    out = ET.Element(schema_root.tag, dict(schema_root.attrib))
    cap_str = format(float(np.float32(pit_speed_limit_mps)), '.9g')
    tyres = sorted(e.tag for e in schema_root if e.tag.startswith('brake_line_tyre_sets'))
    if tyres != ['brake_line_tyre_sets_slicks', 'brake_line_tyre_sets_wets']:
        raise ValueError('Expected exactly one slicks and one wets block in brake schema')

    for child in schema_root:
        if not child.tag.startswith('brake_line_tyre_sets'):
            out.append(copy.deepcopy(child))
            continue
        tyre_el = ET.SubElement(out, child.tag, dict(child.attrib))
        old_lines = list(child)
        if not old_lines or len({int(line.get('id')) for line in old_lines}) != len(old_lines):
            raise ValueError('Missing or duplicated reference brake IDs')
        track_lines = [e for e in old_lines if int(e.get('id')) < 900]
        pit_map = {int(e.get('id')): e for e in old_lines if int(e.get('id')) >= 900}
        ref_lines = track_lines if track_lines else old_lines

        # Collect exact unique FP32 (mass_bias, grip) row identities (preserving empty blocks on Safety Car wet!)
        row_templates: dict[str, list[ET.Element]] = {'braking_modifiers': [], 'curvature_modifiers': []}
        for block_name in ('braking_modifiers', 'curvature_modifiers'):
            if any(len(ln.findall(block_name)) != 1 for ln in old_lines):
                raise ValueError(f'Missing or duplicated {block_name} block in brake schema')
            blocks = [ln.find(block_name) for ln in ref_lines]
            if safety_car and child.tag == 'brake_line_tyre_sets_wets' and all(len(b) == 0 for b in blocks):
                row_templates[block_name] = []
                continue
            if any(not len(b) for b in blocks):
                raise ValueError(f'Empty {block_name} block in brake schema')
            identities: dict[tuple, ET.Element] = {}
            for b in blocks:
                seen = set()
                for row in b:
                    if not {'mass_bias','grip','modifier'} <= row.attrib.keys():
                        raise ValueError('Missing brake category or modifier')
                    mb = float(np.float32(float(row.get('mass_bias'))))
                    gr = float(np.float32(float(row.get('grip'))))
                    value = float(row.get('modifier'))
                    if not (math.isfinite(mb) and math.isfinite(gr) and math.isfinite(value)):
                        raise ValueError('Nonfinite brake category or modifier')
                    mb = 0.0 if mb == 0.0 else mb
                    gr = 0.0 if gr == 0.0 else gr
                    ident = (row.tag, tuple(sorted((k, mb if k == 'mass_bias' else gr if k == 'grip' else v)
                                                   for k, v in row.attrib.items() if k != 'modifier')))
                    if ident in seen:
                        raise ValueError('Duplicate brake category in one line')
                    seen.add(ident)
                    if ident not in identities:
                        r_clean = copy.deepcopy(row)
                        r_clean.set('modifier', '1.000000')
                        identities[ident] = r_clean
            ordered = sorted(
                identities.keys(),
                key=lambda key: (float(identities[key].get('mass_bias')), -float(identities[key].get('grip')), key),
            )
            row_templates[block_name] = [identities[k] for k in ordered]
        if bool(row_templates['braking_modifiers']) != bool(row_templates['curvature_modifiers']):
            raise ValueError('Mixed empty/nonempty brake categories')

        base_attrib = dict(track_lines[0].attrib) if track_lines else {'id': '0', 'curvature_gate': 'true', 'max_speed': '1000.000000'}
        base_attrib['curvature_gate'] = 'true'
        base_attrib['max_speed'] = '1000.000000'

        for bid in ids:
            if bid == 910:
                p910 = dict(pit_map[910].attrib) if 910 in pit_map else {'id': '910', 'curvature_gate': 'false', 'max_speed': cap_str}
                p910['id'] = '910'
                p910['curvature_gate'] = 'false'
                p910['max_speed'] = cap_str
                bl = ET.SubElement(tyre_el, 'brake_line', p910)
            elif bid == 911 and 911 in pit_map:
                p911 = dict(pit_map[911].attrib)
                p911['id'] = '911'
                bl = ET.SubElement(tyre_el, 'brake_line', p911)
            else:
                att = dict(base_attrib)
                att['id'] = str(bid)
                bl = ET.SubElement(tyre_el, 'brake_line', att)

            for block_name in ('braking_modifiers', 'curvature_modifiers'):
                b_el = ET.SubElement(bl, block_name)
                for r_tpl in row_templates[block_name]:
                    b_el.append(copy.deepcopy(r_tpl))
    return out


def _corner_steady_speed_3d(
    car_profile: VD.CarAeroChassisProfile,
    wing_setup: str,
    radius_m: float,
    *,
    mass_kg: float,
    grip_eff: float,
    grade_rad: float,
    banking_in_rad: float,
    kappa_v: float,
    barometric_pressure: float,
) -> float:
    """Solve 3D steady-state cornering speed at `(radius_m, grade, banking, kappa_v, barometric_pressure)`."""
    cl, _ = car_profile.aero_coefficients(wing_setup, front_open=0.0, rear_open=0.0)
    cl_f = float(cl)
    q_aero = car_profile.q_aero * float(barometric_pressure)
    kh = 1.0 / max(float(radius_m), 8.0)
    wb = 1.0 / (1.0 + car_profile.wheelbase_k * kh)
    cos_att = math.cos(grade_rad) * math.cos(banking_in_rad)
    sb = math.cos(grade_rad) * math.sin(banking_in_rad)
    fz_min = VD.MIN_FZ_GRAVITY_FRAC * mass_kg * VD.GRAVITY

    kn = kappa_v + kh * math.sin(banking_in_rad)
    v_crest = VD.qss_crest_speed(cos_att, kn, q_aero * cl_f / mass_kg)

    v = min(42.0, v_crest)
    for _ in range(6):
        fz = max(
            fz_min,
            mass_kg * (VD.GRAVITY * cos_att + v * v * kn) + q_aero * cl_f * v * v,
        )
        mu = car_profile.mu_lat0 * wb * ((fz / VD.FZ_REF_N) ** (-car_profile.k_load)) * grip_eff
        rhs = max(mu * fz + mass_kg * VD.GRAVITY * sb, 0.20 * mass_kg * VD.GRAVITY)
        v = min(math.sqrt(rhs / (mass_kg * kh)), v_crest)
    return float(v)


def _equiv_flat_radius(
    car_profile: VD.CarAeroChassisProfile,
    wing_setup: str,
    v_target: float,
    *,
    mass_kg: float,
    grip_eff: float,
) -> float:
    """Compute exact sea-level flat-ground radius `R_flat` whose steady speed equals `v_target`."""
    cl, _ = car_profile.aero_coefficients(wing_setup, front_open=0.0, rear_open=0.0)
    cl_f = float(cl)
    fz = max(
        VD.MIN_FZ_GRAVITY_FRAC * mass_kg * VD.GRAVITY,
        mass_kg * VD.GRAVITY + car_profile.q_aero * cl_f * v_target * v_target,
    )
    mu0 = car_profile.mu_lat0 * ((fz / VD.FZ_REF_N) ** (-car_profile.k_load)) * grip_eff
    # Solve: mu0 / (1 + k_wb / R) * fz = m * v^2 / R  =>  (mu0 * fz) * R = m * v^2 * (1 + k_wb / R)
    # Wait: R * mu0 * fz = m * v^2  when k_wb=0; with wb = R / (R + k_wb):
    # mu0 * fz * R / (R + k_wb) = m * v^2 / R  =>  mu0 * fz * R^2 - m * v^2 * R - m * v^2 * k_wb = 0!
    a_q = max(mu0 * fz, 1.0)
    b_q = mass_kg * v_target * v_target
    c_q = b_q * car_profile.wheelbase_k
    disc = b_q * b_q + 4.0 * a_q * c_q
    r_req = (b_q + math.sqrt(max(disc, 0.0))) / (2.0 * a_q)
    return float(np.clip(r_req, 8.0, 650.0))


def synthesize_brakelinesettings(
    aispline_or_metrics: ET.Element | Mapping[int, dict],
    lines: Sequence[tuple[int, int]],
    car_profile: VD.CarAeroChassisProfile,
    *,
    downforce_level: str = 'medium',
    barometric_pressure: float = 1.0,
    pit_speed_limit_mps: float = 22.222222,
    copd_doc: Mapping | None = None,
    schema_root: ET.Element | None = None,
    ribbon_banking: tuple[np.ndarray, np.ndarray] | None = None,
    main_grid: Mapping | None = None,
    xmode_source=None,
    maintrack_spline_pts: np.ndarray | None = None,
) -> tuple[ET.Element, dict]:
    """Synthesize zero-donor per-corner, per-`(mass_bias, grip)` `AIBrakeSettings` XML root and diagnostics."""
    if not (math.isfinite(pit_speed_limit_mps) and pit_speed_limit_mps > 0.0):
        raise ValueError('Invalid pit_speed_limit_mps')
    if not (math.isfinite(barometric_pressure) and 0.5 <= barometric_pressure <= 1.2):
        raise ValueError('barometric_pressure out of range [0.5, 1.2]')

    if isinstance(aispline_or_metrics, ET.Element):
        ais_root = aispline_or_metrics
        corner_metrics = extract_corner_3d_metrics(ais_root, ribbon_banking=ribbon_banking, main_grid=main_grid)
        grid_5m = main_grid if main_grid is not None else VD.sample_track_grid_5m(ais_root)
    else:
        ais_root = None
        corner_metrics = dict(aispline_or_metrics)
        # Metrics are shared within one preparation only. Per-car QSS still
        # requires the exact same measured 5 m grid, including its TRN data.
        grid_5m = main_grid

    if schema_root is not None:
        out_root = _extract_schema_identities(schema_root, lines, pit_speed_limit_mps,
                                              safety_car=car_profile.package == 'f1_safetycar_package')
    else:
        out_root = _build_default_brake_schema(car_profile.package, lines, pit_speed_limit_mps)

    copd_curves = parse_copd_curves(copd_doc)

    # Precompute 3D QSS full-lap approach & basin speeds at reference fuel across grip levels
    # so we detect flat-out sweepers vs genuine braking corners for THIS specific vehicle class!
    qss_by_tyre_grip: dict[tuple[str, float], VD.SpeedSolution3D] = {}
    if grid_5m is not None:
        kap_h = np.asarray(grid_5m['kappa_h'], dtype=float)
        if xmode_source is not None:
            xm = VD.build_aero_activation_map(
                grid_5m['stations_m'], grid_5m['length_m'], car_profile,
                xmode_source, kap_h, maintrack_spline_pts=maintrack_spline_pts,
            )
        else:
            xm = (kap_h < (1.0 / 450.0)).astype(float) if car_profile.supports_xmode else None
        for t_kind in ('slicks', 'wets'):
            for gr_anchor in (1.0, 0.85, 0.70, 0.55):
                g_eff = gr_anchor * (0.96 if (t_kind == 'wets' and gr_anchor > 0.80) else 1.0)
                qss_by_tyre_grip[(t_kind, gr_anchor)] = VD.solve_qss_3d(
                    grid_5m,
                    car_profile,
                    downforce_level,
                    xmode_map=xm if t_kind == 'slicks' else None,
                    grip_scale=g_eff,
                    fuel_kg=_reference_fuel(car_profile),
                    barometric_pressure=barometric_pressure,
                )

    matched = _matching_curves(copd_doc, car_profile, downforce_level, parsed=copd_curves)
    turns = _loaded_turns(grid_5m, car_profile, downforce_level, barometric_pressure, matched,
                          xmode_source, maintrack_spline_pts, dry_run=qss_by_tyre_grip.get(('slicks', 1.)))
    gate_banks = LT.gate_banks(grid_5m, turns, corner_metrics)
    if gate_banks:
        # Same car, fuel load and pressure as the unmodified approach run.
        ceiling = turns[0].ceiling_mps
        # A marker can have a different approach from the entry to the whole bend.
        pilot = qss_by_tyre_grip['slicks', 1.]
        for bid in list(gate_banks):
            cm = corner_metrics[bid]
            apex = cm['station_m'] + np.linspace(-30., 30., 13)
            speed = np.interp(np.r_[cm['approach_station_m'], apex], pilot.stations_m,
                              pilot.speed_mps, period=grid_5m['length_m'])
            if max(speed[0], speed[1:].min()) > ceiling:
                del gate_banks[bid]
    loaded_rows = {}
    per_corner_summary: list[dict] = []
    for tyre_el in out_root:
        if not tyre_el.tag.startswith('brake_line_tyre_sets'):
            continue
        t_kind = 'wets' if 'wet' in tyre_el.tag.lower() else 'slicks'

        for bl in tyre_el:
            bid = int(bl.get('id'))
            if bid == 910 or bl.get('curvature_gate') == 'false':
                for row in bl.find('braking_modifiers'):
                    row.set('modifier', '1.000000')
                for row in bl.find('curvature_modifiers'):
                    row.set('modifier', '1.000000')
                continue

            cm_block = bl.find('curvature_modifiers')
            bm_block = bl.find('braking_modifiers')
            if cm_block is None or bm_block is None:
                continue
            for row in bm_block:
                row.set('modifier', '1.000000')
            if len(cm_block) == 0:
                # Preserve Safety Car empty wet blocks verbatim
                continue

            cm = corner_metrics.get(bid)
            if cm is None:
                # Geometric pit entry/exit brake line (e.g. 909, 911): conservative neutral 1.000000
                for row in cm_block:
                    row.set('modifier', '1.000000')
                continue

            r_gate = float(cm['r_gate_m'])
            r_basin = float(cm['r_basin_m'])
            r_spline = float(cm.get('r_spline_m', r_basin))
            # Smooth 3D cubic arc radius (only used for fast/light-lift dry-slicks bends;
            # genuine heavy/hairpin/downhill braking zones stay strictly on conservative r_basin).
            r_arc_fast = max(r_basin, min(r_spline, 1.25 * r_gate))
            is_f1_pkg = ('f1_' in car_profile.package and 'safetycar' not in car_profile.package)
            grade_brk = float(cm['grade_brk_rad'])
            grade_ap = float(cm['grade_apex_rad'])
            bank_in = float(cm['banking_in_rad'])
            kap_v = float(cm['kappa_v_apex'])

            # Check QSS speed drop into this corner for closest grip anchor
            speeds_by_anchor: dict[float, tuple[float, float]] = {}
            def _qss_corner_speeds(grip_val: float) -> tuple[float, float] | None:
                if not qss_by_tyre_grip or grid_5m is None:
                    return None
                nearest_g = min((1.0, 0.85, 0.70, 0.55), key=lambda ga: abs(ga - grip_val))
                if nearest_g in speeds_by_anchor:
                    return speeds_by_anchor[nearest_g]
                sol = qss_by_tyre_grip[(t_kind, nearest_g)]
                st = sol.stations_m
                tot = float(grid_5m['length_m'])
                s_ap = float(cm['station_m'])
                s_in = float(cm['approach_station_m'])
                v_in = float(np.interp(s_in % tot, st, sol.speed_mps))
                # Min speed in +/- 30 m around apex
                win_s = np.mod(s_ap + np.linspace(-30.0, 30.0, 13), tot)
                v_min_b = float(np.min(np.interp(win_s, st, sol.speed_mps)))
                speeds_by_anchor[nearest_g] = (v_in, v_min_b)
                return speeds_by_anchor[nearest_g]

            mods_recorded: list[float] = []
            flat_guard_hits = 0
            for row in cm_block:
                m_bias = float(row.get('mass_bias'))
                grip = float(row.get('grip'))
                mass_kg = float(np.clip(car_profile.base_mass_kg + m_bias, 500.0, 1850.0))
                grip_eff = grip * (0.965 if (t_kind == 'wets' and grip > 0.80) else 1.0)

                # Always evaluate base braking requirement on conservative tightest-apex r_basin
                # so heavy braking zones, hairpins, downhill corners, F2, and wet tyres never over-crank.
                v_3d = _corner_steady_speed_3d(
                    car_profile,
                    downforce_level,
                    r_basin,
                    mass_kg=mass_kg,
                    grip_eff=grip_eff,
                    grade_rad=grade_ap,
                    banking_in_rad=bank_in,
                    kappa_v=kap_v,
                    barometric_pressure=barometric_pressure,
                )
                r_req_phys = _equiv_flat_radius(
                    car_profile,
                    downforce_level,
                    v_3d,
                    mass_kg=mass_kg,
                    grip_eff=grip_eff,
                )

                # Native controller C1-knot / apex-entry trail-braking margin; F2/SC kept slightly
                # more conservative than F1 aero cars so lower-downforce classes never exceed F1.
                if is_f1_pkg:
                    knot_margin = 1.02 + 0.05 * math.exp(-r_basin / 95.0)
                else:
                    knot_margin = 1.01 + 0.045 * math.exp(-r_basin / 95.0)
                # 3D approach-grade braking distance compensation (EXP-02: lower modifier -> earlier braking on downhills,
                # higher modifier -> later braking on uphills; heavier mass amplifies slope effect)
                mass_ratio = mass_kg / max(car_profile.base_mass_kg, 600.0)
                grade_factor = 1.0 + 0.62 * mass_ratio * math.sin(grade_brk)

                mod_val = (r_req_phys / max(r_gate, 8.0)) * knot_margin * grade_factor
                before_guard = mod_val

                # Multi-category flat-out & fast-sweeper phantom-braking guard (EXP-07 + Link C):
                # 1) QSS flat-out: dv_qss < 1.2 m/s and v_3d >= v_in_qss - 1.0 (any class/tyre).
                # 2) Fast/light-lift dry-slicks bends ONLY (r_gate >= 72 m, grade_brk >= -0.025,
                #    dv_qss <= 15.0 m/s = 54 km/h — strictly excludes heavy/hairpin/downhill zones):
                #    (a) copd_flat: approach speed <= native 3D-banked copd(r_arc) + 1.5 m/s -> lift
                #        into Gen 2 flat/lift band (1.18..1.43 for F1; capped conservative for F2);
                #    (b) F1 high-speed aero-lift sweepers (r_gate >= 80 m, v_min >= 48 m/s = 173 km/h):
                #        recover smooth arc r_arc_fast + bounded aero-drag lift factor (1.12..1.24)
                #        so fast sweepers (e.g. T7/T11) stop phantom-braking while staying below flat-out.
                qss_pair = _qss_corner_speeds(grip)
                if qss_pair is not None:
                    v_in_qss, v_min_qss = qss_pair
                    dv_qss = v_in_qss - v_min_qss
                    copd_pair = _copd_speed_at_radius(copd_curves, t_kind, mass_kg, grip, r_gate)
                    qss_flat = dv_qss < 1.2 and v_3d >= v_in_qss - 1.0
                    is_fast_dry_bend = (
                        t_kind == 'slicks' and grip >= 0.88
                        and r_gate >= 72.0 and grade_brk >= -0.025
                        and dv_qss <= 15.0
                    )
                    copd_flat = False
                    v_copd_arc = 0.0
                    if not qss_flat and is_fast_dry_bend and copd_pair is not None:
                        r_arr, v_arr = copd_pair
                        r_eval = r_arc_fast if is_f1_pkg else (r_basin + 0.5 * (r_arc_fast - r_basin))
                        bank_scale = math.sqrt(max(0.85, 1.0 + 0.5 * math.sin(bank_in)))
                        v_copd_arc = float(np.interp(r_eval, r_arr, v_arr)) * bank_scale
                        if v_in_qss <= v_copd_arc + 1.5 and dv_qss < 14.0:
                            copd_flat = True
                    if qss_flat or copd_flat:
                        v_need = max(v_in_qss + 1.5, v_3d, v_copd_arc)
                        if copd_pair is not None:
                            r_arr, v_arr = copd_pair
                            if v_need >= float(v_arr[-1]) - 0.5:
                                r_copd_req = float(r_arr[-1])
                            else:
                                r_copd_req = float(np.interp(v_need, v_arr, r_arr))
                            mod_flat = r_copd_req / max(r_gate, 8.0)
                        flat_cap = LT.FLAT_GUARD_LIMIT if (is_f1_pkg or qss_flat) else 1.22
                        flat_floor = 1.18 if (is_f1_pkg or qss_flat) else 1.14
                        if copd_pair is None:
                            mod_flat = max(flat_floor, _equiv_flat_radius(car_profile, downforce_level, v_need, mass_kg=mass_kg, grip_eff=grip_eff) / max(r_gate, 8.0))
                        mod_val = max(mod_val, min(max(mod_flat, flat_floor), flat_cap))
                        if t_kind == 'slicks':
                            flat_guard_hits += 1
                    elif is_fast_dry_bend and is_f1_pkg and r_gate >= 80.0 and v_min_qss >= 48.0:
                        v_3d_arc = _corner_steady_speed_3d(
                            car_profile, downforce_level, r_arc_fast,
                            mass_kg=mass_kg, grip_eff=grip_eff,
                            grade_rad=grade_ap, banking_in_rad=bank_in,
                            kappa_v=kap_v, barometric_pressure=barometric_pressure,
                        )
                        r_req_arc = _equiv_flat_radius(
                            car_profile, downforce_level, v_3d_arc,
                            mass_kg=mass_kg, grip_eff=grip_eff,
                        )
                        lift_scale = 1.0 + 0.14 * min(1.0, (v_min_qss - 44.0) / 12.0) * (1.0 - min(max(dv_qss, 0.0) / 22.0, 0.55))
                        mod_lift = (r_req_arc / max(r_gate, 8.0)) * knot_margin * grade_factor * lift_scale
                        mod_val = max(mod_val, min(mod_lift, 1.24))
                        flat_guard_hits += 1

                    if (bid in gate_banks and mod_val > before_guard
                            and any(not c['has_weather_key'] or c['weather_tyre'] == t_kind for c in matched)):
                        low = max(before_guard, MODIFIER_MIN, (1.+math.sin(gate_banks[bid]))*knot_margin)
                        current = min(mod_val, MODIFIER_MAX)
                        limited = LT.guard_modifier(r_gate, low, current, copd_pair)
                        if limited < current:
                            loaded_rows[bid] = loaded_rows.get(bid, 0) + 1
                            mod_val = limited
                mod_clamped = float(np.float32(np.clip(mod_val, MODIFIER_MIN, MODIFIER_MAX)))
                row.set('modifier', f'{mod_clamped:.6f}')
                if t_kind == 'slicks':
                    mods_recorded.append(mod_clamped)

            if t_kind == 'slicks' and mods_recorded:
                per_corner_summary.append(dict(
                    brake_id=bid,
                    corner_id=cm.get('corner_id'),
                    ordered_basin_station_m=cm.get('ordered_basin_station_m'),
                    r_gate_m=round(r_gate, 2),
                    r_basin_m=round(r_basin, 2),
                    r_spline_m=round(r_spline, 2),
                    r_arc_m=round(r_arc_fast, 2),
                    grade_brk_deg=round(math.degrees(grade_brk), 2),
                    banking_in_deg=round(math.degrees(bank_in), 2),
                    flat_out_guard=bool(flat_guard_hits > 0),
                    modifier_min=round(float(min(mods_recorded)), 4),
                    modifier_max=round(float(max(mods_recorded)), 4),
                    modifier_mean=round(float(np.mean(mods_recorded)), 4),
                ))

    return out_root, dict(
        method='zero-donor-3d-qss-brakelines/1',
        table_source='synthesized',
        schema_source='reference-identities' if schema_root is not None else 'default-identities',
        corner_geometry='ordered-main-marker-basins' if isinstance(aispline_or_metrics, ET.Element) or
                         all('ordered_basin_station_m' in cm for cm in corner_metrics.values()) else 'provided',
        car_qss=grid_5m is not None,
        includes_gate_radius_ratio=True,
        package=car_profile.package,
        car=car_profile.car,
        downforce_level=downforce_level,
        barometric_pressure=float(barometric_pressure),
        pit_speed_limit_mps=float(np.float32(pit_speed_limit_mps)),
        flat_out_corners=[c['brake_id'] for c in per_corner_summary if c.get('flat_out_guard')],
        loaded_turn_rows=loaded_rows,
        corners=per_corner_summary,
    )


def _prune_universally_flat_brake_lines(
    aispline_root: ET.Element,
    main_grid: Mapping,
    class_profiles: Mapping[str, VD.CarAeroChassisProfile],
    *,
    downforce_level: str = 'medium',
    barometric_pressure: float = 1.0,
    wet_grip: float = 0.68,
    xmode_source=None,
    maintrack_spline_pts: np.ndarray | None = None,
) -> tuple[ET.Element, list[int]]:
    """Prune main <brake_line>s ONLY when flat-out for ALL 3 classes in BOTH dry AND wet.

    Strictly preserves pit brake lines (>= 900, esp. 910), any corner with r_gate < 195 m,
    any corner where F2 or wet brakes (dv >= 1.5 m/s or min_ax <= -1.5 m/s^2), and keeps
    <corner_start_lines>/<corner_end_lines> consistent (never leaving an empty main set).
    """
    import copy

    root = copy.deepcopy(aispline_root)
    bl_parent = root.find('brake_lines')
    if bl_parent is None:
        return root, []
    main_bls = [el for el in bl_parent if int(el.get('id')) < 900]
    if len(main_bls) <= 1:
        return root, []

    cm = extract_corner_3d_metrics(root, main_grid=main_grid)
    st = np.asarray(main_grid['stations_m'], dtype=float)
    tot = float(main_grid['length_m'])
    s_mid = 0.5 * (st[:-1] + st[1:])
    kap_h = np.asarray(main_grid['kappa_h'], dtype=float)

    envelopes = []
    for pkg_key in VEHICLE_PACKAGES:
        prof = class_profiles.get(pkg_key) or _synthetic_vtf_profile(pkg_key)
        fuel = min(45.0, prof.fuel_capacity_kg * 0.5)
        if xmode_source is not None:
            xm = VD.build_aero_activation_map(st, tot, prof, xmode_source, kap_h,
                                              maintrack_spline_pts=maintrack_spline_pts)
        else:
            xm = (kap_h < (1.0 / 450.0)).astype(float) if prof.supports_xmode else None
        for cond, grip in (('dry', 1.0), ('wet', float(wet_grip))):
            sol = VD.solve_qss_3d(
                main_grid, prof, downforce_level,
                xmode_map=xm if cond == 'dry' else None,
                grip_scale=grip, fuel_kg=fuel,
                barometric_pressure=barometric_pressure,
            )
            envelopes.append(sol)

    pruned: list[int] = []
    for el in list(main_bls):
        if len(main_bls) - len(pruned) <= 1:
            break
        bid = int(el.get('id'))
        d = cm.get(bid)
        if d is None:
            continue
        if float(d['r_gate_m']) < APEX_RADIUS_M or float(d['r_basin_m']) < 175.0 or float(d['grade_brk_rad']) < -0.04:
            continue
        s_ap = float(d['station_m'])
        s_in = float(d['approach_station_m'])
        win_s = np.mod(s_ap + np.linspace(-30.0, 30.0, 13), tot)
        brk_s = np.mod(s_ap + np.linspace(-90.0, 10.0, 21), tot)
        max_dv = 0.0
        min_ax = 0.0
        for sol in envelopes:
            v_in = float(np.interp(s_in % tot, sol.stations_m, sol.speed_mps))
            v_min = float(np.min(np.interp(win_s, sol.stations_m, sol.speed_mps)))
            ax_min = float(np.min(np.interp(np.clip(brk_s, s_mid[0], s_mid[-1]), s_mid, sol.longitudinal_accel_mps2)))
            max_dv = max(max_dv, v_in - v_min)
            min_ax = min(min_ax, ax_min)
        if max_dv < 1.5 and min_ax > -1.5:
            bl_parent.remove(el)
            pruned.append(bid)

    return root, pruned


# ---------------------------------------------------------------------------

def _pit_grade_support(points, main, terrain):
    """Estimate grade only at unsupported zero-height junctions.

    The authored 3D knots still define the pit distance, speed-limit
    intervals and sample count. Do not repair a valid zero or choose a
    deck on the strength of the adjacent knot alone.
    """
    if (not getattr(terrain, 'supports_unique_hit', False) or 'points_xyz' not in main
            or isinstance(points, dict)):
        return {}
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 4:
        return {}
    support = {}
    for end, inner in ((0, 1), (len(p)-1, len(p)-2)):
        if p[end, 1] != 0. or abs(p[inner, 1]) <= 1.5:
            continue
        span = np.linalg.norm((p[end] - p[inner])[[0, 2]])
        if not 0. < span <= VD.STEP_M or abs(p[inner, 1]) <= .5 * span:
            continue
        probe = p[[end, inner, 2 * inner - end]].copy()
        probe[0, 1] = probe[1, 1]
        unique = np.zeros(3, dtype=bool)
        height, _, kind, hit = terrain.query_surface(
            probe[:, [0, 2]], ref_y=probe[:, 1], window_y=1.5, unique_hit=unique)
        if not (unique & hit & (kind == KIND_ROAD) & np.isfinite(height)).all():
            continue
        offsets = probe[1:, 1] - height[1:]
        if (abs(height[0]) <= 1.5 or np.max(np.abs(offsets)) > .25
                or abs(offsets[0] - offsets[1]) > .1):
            continue
        # Preserve the offset between the spline and the measured surface.
        dy = height[0] - height[1]
        if abs(dy) > .25 * span:
            continue
        level = float(p[inner, 1] + dy)
        offset = main['points_xyz'] - p[end]
        near = np.hypot(offset[:, 0], offset[:, 2]) <= 2. * VD.STEP_M
        if np.any(near & (np.abs(offset[:, 1] - level) <= 1.5)):
            support[end] = level
    return support


def vp_route_grids(main_curve_or_root, pit_1_points, trn_source=None, *, sample=VD.sample_track_grid_5m):
    """Measure each route once. VP block 1 uses the open TrackSpace pit_1 knots."""
    terrain = trn_source
    main = sample(main_curve_or_root, trn_source=terrain)
    support = _pit_grade_support(pit_1_points, main, terrain)
    pit = sample(pit_1_points, closed=False, trn_source=terrain, endpoint_grade_y=support)
    return main, pit


def vp_main_stations(curve_or_root, grid, count, *, report=None):
    """Map the native VP lookup stations to the physical line used by QSS."""
    def mapped(values, source, step):
        if report is not None:
            report.update(axis=source, lookup_step_m=step, samples=len(values),
                          qss_length_m=float(grid['length_m']), last_qss_station_m=float(values[-1]))
        return values

    if count is None:
        return mapped(grid['stations_m'], 'qss-line', VD.STEP_M)
    if count < 2:
        raise ValueError('Invalid native VP station count')
    if isinstance(curve_or_root, ET.Element):
        centers = VPT.racing_line(curve_or_root)
        centers_s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(np.vstack((centers, centers[:1])), axis=0), axis=1))]
        # Editor contract. Installed tables can have a different count, so
        # distinguish a rescaled lookup rather than assuming a native grid.
        if count == int(centers_s[-1] / VD.STEP_M) + 1:
            native_s = np.arange(count, dtype=float) * VD.STEP_M
            source, step = 'gate-centres', VD.STEP_M
        elif count == len(grid['stations_m']):
            # The physical 5 m grid is also a supported native width. Preserve
            # the existing projection onto gate centres for these VP tables.
            native_s = np.linspace(0., centers_s[-1], count)
            source, step = 'gate-centres-rescaled', float(centers_s[-1] / (count - 1))
        else:
            raise ValueError(f'Incompatible VP Main width {count}: expected '
                             f'{int(centers_s[-1] / VD.STEP_M) + 1} gate-centre or '
                             f'{len(grid["stations_m"])} physical 5 m samples')
        return mapped(np.interp(native_s, centers_s, grid['gate_stations_m']), source, step)
    if count == len(grid['stations_m']):
        return mapped(grid['stations_m'], 'qss-line', VD.STEP_M)
    raise ValueError(f'Incompatible VP Main width {count}: expected {len(grid["stations_m"])} physical samples')


def sample_vp_rows(rows, stations, queries):
    """One linear station-to-station mapping for every native roster row."""
    if np.array_equal(stations, queries):
        return rows
    idx = np.clip(np.searchsorted(stations, queries, side='right') - 1, 0, len(stations) - 2)
    weight = (queries - stations[idx]) / (stations[idx + 1] - stations[idx])
    left = np.take(rows, idx, axis=1)
    values = np.take(rows, idx + 1, axis=1)
    values -= left
    values *= weight.astype(rows.dtype, copy=False)
    values += left
    return values



_VP_FAST_EXPONENT = {'f1_2025_vehicle_package': 1.0, 'f1_2026_vehicle_package': 1.30}
_VP_WET_DRAG = {'f1_2025_vehicle_package': 1.15, 'f1_2026_vehicle_package': 1.10}


def _vp_fast_mask(grid, package, turns=(), *, contact=None):
    """Blend difficulty weights across bends once per closed VP Main route.

    Switching at a single 5 m node added up to 30 m/s² of acceleration
    on intermediate rows. Smooth only the weight, never the QSS velocities,
    brake markers or aero zones. See vp_common_20261216/grip_integral.py.
    """
    kappa = np.asarray(grid['kappa_h'], dtype=float)
    generic = package not in _VP_FAST_EXPONENT and not F2.supports(package)
    # A contact cap can separate low- and high-difficulty trajectories.
    # A hard weight switch at 350 m then looks like an acceleration spike.
    # Keep the continuous base weight without forcing these windows fast.
    if generic and not turns and not contact:
        return (kappa < 1./350.).astype(np.float32)
    weight = np.clip(1.5 - 350.*kappa, 0., 1.)
    if generic:
        # A highly loaded bend remains fast despite its small radius.
        # Apply the generic fast response only within the bend, then
        # smooth the periodic transition. Preserve the calibrated classes.
        for turn in turns:
            weight[turn.indices] = 1.
    stations = np.asarray(grid['stations_m'], dtype=float)
    length = float(grid['length_m'])
    # The final span to the seam is generally shorter than the other steps.
    # Filter on a uniform periodic axis, then return to the physical grid.
    count = len(stations) - int(stations[-1] == length)
    spacing = length / count
    uniform = np.arange(count) * spacing
    y = np.interp(uniform, stations[:count], weight[:count], period=length)
    y = ndimage.gaussian_filter1d(y, LT.SUPPORT_M/spacing, mode='wrap')
    return np.interp(stations, uniform, y, period=length).astype(np.float32)


def vp_pressure(car_profile, barometric_pressure: float) -> float:
    """Bound the density response of VP tables, never the physical track pressure.

    Below the calibrated range, linear extrapolation greatly overstates peak
    speed. Avoid normalising the whole calendar (see vp_consistency_20261216).
    """
    p = float(barometric_pressure)
    if not math.isfinite(p) or not 0.5 <= p <= 1.2:
        raise ValueError('VP pressure ratio must be finite and in [0.5, 1.2]')
    if F2.supports(car_profile.package):
        return F2.vp_atmosphere(p)[0]
    if car_profile.package in _VP_FAST_EXPONENT:
        # Lowest non-outlying reference pressure in the 28 measured layouts.
        # Rounding to 0.90 also alters Las Vegas and worsens 2025 lap times.
        return max(.897, p)
    return p


def vp_drs_mode(car_profile, tyre_cat, ers_cat):
    """Match the rear-wing key of a dry VP row without applying its map twice."""
    if (tyre_cat or not car_profile.has_ers or car_profile.supports_xmode
            or F2.supports(car_profile.package)):
        return 'closed'
    if VPP.calibrated(car_profile):
        # Shipped dry rows open the rear wing in the zones for the race as well.
        return 'vp_drs' if ers_cat else 'vp_drs_race'
    if not ers_cat:
        return 'closed'
    # Only the regular 2025 F1 VP table has the calibrated 80% response.
    return 'vp_drs' if car_profile.package == 'f1_2025_vehicle_package' else 'drs'


def vp_aero_response(car_profile, tyre_cat, ers_cat, front, rear):
    """Effective VP wing amplitudes and drag multiplier shared with fuel synthesis."""
    pkg = car_profile.package
    if tyre_cat == 1 and VPP.calibrated(car_profile):
        return 0.0, 0.0, VPP.wet_drag(car_profile, ers_cat)
    if F2.supports(pkg):
        return 0.0, 0.0, F2.WET_DRAG if tyre_cat == 1 else 1.0
    if tyre_cat == 1:
        # Effective wet VP resistance with both wings closed. The matched
        # groups need less additional loss than Medium (response_wet.py).
        if pkg == 'f1_2026_vehicle_package' and ers_cat in (1, 2):
            return 0.0, 0.0, 1.03
        wet = pkg == 'f1_2025_vehicle_package' or ers_cat == 0
        return 0.0, 0.0, _VP_WET_DRAG.get(pkg, 1.0) if wet else 1.0
    if car_profile.supports_xmode:
        scale = .75 if ers_cat == 0 else 1.0
        return front * scale, rear * scale, 1.0
    drs = vp_drs_mode(car_profile, tyre_cat, ers_cat)
    if drs in ('vp_drs', 'vp_drs_race') and VPP.calibrated(car_profile):
        return front, rear * VPP.drs_opening(car_profile, ers_cat), 1.0
    if drs == 'vp_drs':
        return front, rear * .80, 1.0
    if drs == 'drs':
        return front, rear, 1.0
    return 0.0, 0.0, 1.0


def _vp_main_profile(car: VD.CarAeroChassisProfile, keys) -> VD.CarAeroChassisProfile:
    """Approximate VP group 2 with HotLap demand under the Override speed envelope.

    The roster has no live overtake button state. Keep mode 2's own speed ceiling
    and gear limits, and leave the VTF profile and its cached drive LUTs intact.
    """
    if car.package != 'f1_2026_vehicle_package' or not any(k[4] == 2 for k in keys):
        return car
    override = car.ers_modes.get(2, {})
    hotlap = car.ers_modes.get(3, {})
    a = override.get('nominal_gear_power_w')
    b = hotlap.get('nominal_gear_power_w')
    start = hotlap.get('derate_start_speed')
    if not start or start <= 0 or a is None or b is None or not len(a) or len(a) != len(b):
        return car
    bounded = dict(override, nominal_gear_power_w=np.minimum(a, b).tolist(),
                   derate_start_speed=min(start, override.get('derate_start_speed') or start))
    return dataclasses.replace(car, ers_modes={**car.ers_modes, 2: bounded})


def _matching_curves(doc, car, wing, *, parsed=None):
    """Controller tables are scoped to one car and setup. Never borrow another tyre class."""
    body = (doc or {}).get('AICO')
    if not body:
        return []
    for field, expected in (('vehicle', car.car), ('variation', wing)):
        if str(body.get(field, '')).split()[-1:] != [expected]:
            return []
    curves = parse_copd_curves(doc) if parsed is None else parsed
    seen = set()
    for row in curves:
        kinds = (row['weather_tyre'],) if row['has_weather_key'] else ('slicks', 'wets')
        for kind in kinds:
            axis = (kind, row['mass'], round(row['grip'], 4))
            if axis in seen:
                raise ValueError('Duplicate AICO tyre, mass and grip')
            seen.add(axis)
        x, y = row['radii'], row['speeds']
        if (len(x) < 2 or not np.isfinite(row['mass']) or not np.isfinite(row['grip'])
                or row['mass'] <= 0. or row['grip'] <= 0.
                or not np.all(np.isfinite(x) & (x > 0.)) or np.any(np.diff(x) <= 0.)
                or not np.all(np.isfinite(y) & (y > 0.))):
            raise ValueError('Invalid AICO controller sample')
    return curves


def _reference_fuel(car):
    return min(40., car.fuel_capacity_kg*.4)


def _loaded_turns(grid, car, wing, pressure, curves, xmode, maintrack, *, dry_run=None):
    if not curves or grid is None or 'native_turn_radius_m' not in grid:
        return ()
    dry = [q for q in curves if not q['has_weather_key'] or q['weather_tyre'] == 'slicks']
    if not dry or max(q['grip'] for q in dry) < 1.-1.e-6:
        return ()
    fuel = _reference_fuel(car)

    def approach():
        if dry_run is not None:
            return dry_run.speed_mps
        if xmode is not None:
            xm = VD.build_aero_activation_map(
                grid['stations_m'], grid['length_m'], car, xmode, grid['kappa_h'],
                maintrack_spline_pts=maintrack)
        else:
            xm = (grid['kappa_h'] < 1./450.).astype(float) if car.supports_xmode else None
        return VD.solve_qss_3d(grid, car, wing, xmode_map=xm, fuel_kg=fuel,
                               barometric_pressure=pressure).speed_mps

    mass = car.base_mass_kg + fuel
    pilot = (mass, _copd_speed_at_radius(dry, 'slicks', mass, 1., 0.))
    return LT.find_turns(grid, car, wing, pressure, pilot=pilot, approach=approach)


def _contact_curve(samples, kind, mass):
    """The native reference must bracket this physical mass at full grip."""
    full = [row for row in samples if abs(row['grip']-1.) <= 1.e-6]
    # VP keys are rounded to the gram before anchor deduplication.
    if not full or not min(r['mass'] for r in full)-.001 <= mass <= max(r['mass'] for r in full)+.001:
        return None
    # The generic interpolator honours the first radius axis. An endpoint
    # repeated outside a different row's support would invent a force peak.
    if any(not np.array_equal(row['radii'], full[0]['radii']) for row in full[1:]):
        exact = [row for row in full if abs(row['mass']-mass) <= .001]
        if len(exact) != 1:
            return None
        return exact[0]['radii'], exact[0]['speeds']
    return _copd_speed_at_radius(full, kind, mass, 1., 0.)


def _contact_pilots(car, headers, full):
    """Change one input of the full-tank dry reference at a time.

    Use a real base-mass Medium or a real full-tank Hotlap row. Group 2
    needs a button state absent from VP, so its approximated power cannot
    establish a new speed limit shared by every other mode.
    """
    primary = _head_to_phys_key(full, car)
    result = {}
    for h in headers:
        if h[:4] != full[:4] or h[6] != full[6]:
            continue
        base = h[4] == 0 and abs(h[5]-car.base_mass_kg) <= .001
        hot = (h[4] == 1 and h[5] == full[5] and car.has_ers and 3 in car.ers_modes
               and abs(h[5]-(car.base_mass_kg+car.fuel_capacity_kg)) <= .001)
        if not (base or hot):
            continue
        key = _head_to_phys_key(h, car)
        if key != primary and (base or key[4] == 3):
            result.setdefault(key, h)
    return dict(sorted(result.items()))


def vp_contact_plan(grid, car, wing, pressure, headers, curves, turns, xmode, maintrack, *, aiac_source=None):
    """Plan the shared limits before expanding the VP roster."""
    if (not getattr(car, 'asset_root', None) or 'native_turn_radius_m' not in grid or
            not np.any(grid.get('bank_valid', False))):
        return None
    header = VC.heavy_header(headers)
    if header is None:
        return None
    key = _head_to_phys_key(header, car)
    dry = [q for q in curves if not q['has_weather_key'] or q['weather_tyre'] == 'slicks']
    pair = _contact_curve(dry, 'slicks', key[0])
    fuel = _reference_fuel(car)
    # The contact model assumes closed wings. Exclude every mode the VP
    # pass can open, including its partial DRS fallback without markup.
    closed_only = F2.supports(car.package) or not car.has_ers
    source = None if closed_only else xmode
    if source is None and car.supports_xmode and not closed_only:
        source = (grid['kappa_h'] < 1./450.).astype(float)
    aero = VD.build_aero_activation_map(grid['stations_m'], grid['length_m'], car, source,
                                        grid['kappa_h'], maintrack_spline_pts=maintrack)

    open_wing = (aero[0] > 0.) | (aero[1] > 0.)
    if not closed_only and not car.supports_xmode and xmode is None and any(h[4] for h in headers):
        open_wing = grid['kappa_h'] < 1./450.

    def approach():
        return VD.solve_qss_3d(grid, car, wing, xmode_map=aero, fuel_kg=fuel,
                               barometric_pressure=pressure).speed_mps

    def heavy(cap=None):
        v, _ = solve_vp_main_batch(grid, car, wing, [key], barometric_pressure=pressure,
                                    xmode_source=xmode, maintrack_spline_pts=maintrack,
                                    speed_cap_mps=cap[None, :] if cap is not None else None,
                                    recheck_deploy=cap is not None)
        return v[0, :len(grid['stations_m'])]

    lift = car.q_aero*float(car.aero_coefficients(wing, front_open=0., rear_open=0.)[0])
    def additional(primary):
        states = _contact_pilots(car, headers, header)
        pairs = {k: _contact_curve(dry, 'slicks', k[0]) for k in states}
        keys = [k for k in states if pairs[k] is not None]
        if not keys:
            return
        # The acceleration has to survive the existing apex limits,
        # AIAC, the activation map and the actual per-lap ERS budget.
        controls = vp_controller_options(grid, car, wing, pressure, keys,
                                         [states[k] for k in keys], curves, turns,
                                         aiac_source, xmode, maintrack, contact=primary)
        controls['recheck_deploy'] = True
        speed, _ = solve_vp_main_batch(grid, car, wing, keys, barometric_pressure=pressure,
                                        xmode_source=xmode, maintrack_spline_pts=maintrack, **controls)
        for k, row in zip(keys, speed, strict=True):
            yield k[0], pairs[k], row[:len(grid['stations_m'])]

    return VC.plan(grid, car, open_wing, turns,
                   heavy_mass=key[0], heavy=heavy, pilot_mass=car.base_mass_kg+fuel,
                   pilot=approach, pair=pair, pressure=pressure, wing=wing, lift=lift,
                   table_pressure=vp_pressure(car, pressure), additional=additional)


def _vp_turn_caps(grid, car, wing, pressure, keys, tyres, curves, turns, *, contact=None):
    if not turns and not (contact and contact.joint):
        return None
    bp = vp_pressure(car, pressure)
    lift = car.q_aero*float(car.aero_coefficients(wing, front_open=0., rear_open=0.)[0])
    rows = {kind: [q for q in curves if not q['has_weather_key'] or q['weather_tyre'] == kind]
            for kind in ('slicks', 'wets')}
    cache = {}
    references = {}
    limits = []
    for (mass, grip, *_), tyre in zip(keys, tyres, strict=True):
        kind = 'wets' if tyre == 1 else 'slicks'
        key = (mass, grip, kind)
        if key not in cache:
            samples = rows[kind]
            pair = None
            if (samples and min(q['grip'] for q in samples)-1.e-6 <= grip
                    <= max(q['grip'] for q in samples)+1.e-6):
                pair = _copd_speed_at_radius(samples, kind, mass, grip, 0.)
            cache[key] = LT.row_limit(grid, turns, pair, mass, bp, lift, car, grip)
            if pair is not None and contact and contact.joint:
                if (kind, mass) not in references:
                    references[kind, mass] = _contact_curve(samples, kind, mass)
                full = references[kind, mass]
                if full is not None:
                    contact.joint_limit(grid, cache[key], full, mass, bp, lift)
        limits.append(cache[key])
    return np.stack(limits) if limits else None


def vp_controller_options(grid, car, wing, pressure, keys, headers, curves, turns,
                          aiac_source, xmode, maintrack, *, contact=None, drive_car=None):
    """Use the same row limits in the provisional and the final main solve.

    drive_car is the profile that supplies the power of the solve when it
    differs from the one that planned the speed limits.
    """
    drive = AC.build_limit(grid, drive_car or car, wing, vp_pressure(car, pressure), keys, headers,
                           turns, aiac_source, vp_aero_response, xmode=xmode, maintrack=maintrack)
    caps = _vp_turn_caps(grid, car, wing, pressure, keys, [int(h[0]) for h in headers], curves,
                         turns, contact=contact)
    check = bool(turns or contact)
    return dict(speed_cap_mps=caps, drive_limit=drive, recheck_deploy=check,
                budget_report={} if car.has_ers else None,
                recovery=contact if contact and contact.recovery else None)


def solve_vp_main_batch(grid, car_profile, wing_setup, phys_keys, *,
                        barometric_pressure=1.0, closed=True, **kwargs):
    """Use exactly the VP Main calibration for provisional and exported curves."""
    if not closed:
        raise ValueError('VP Main requires a closed route')
    pressure = vp_pressure(car_profile, barometric_pressure)
    if F2.supports(car_profile.package):
        ice = F2.vp_atmosphere(float(barometric_pressure))[1]
        if ice != 1.:
            # Keep the original PIT keys and cached VTF profile intact.
            phys_keys = [(m, g, br, round(eff * ice, 6), mode, aero)
                         for m, g, br, eff, mode, aero in phys_keys]
    return solve_qss_3d_batch(
        grid, _vp_main_profile(car_profile, phys_keys), wing_setup, phys_keys,
        barometric_pressure=pressure, closed=True, **kwargs)


def _head_to_phys_key(head: tuple, car_profile: VD.CarAeroChassisProfile) -> tuple:
    """Map 7-tuple `head` `(tyre_cat, eff, diff, damage, ers_cat, mass, grip)` to rounded physical solver parameters."""
    tyre_cat = int(head[0])
    eff = float(head[1]) if math.isfinite(head[1]) and head[1] > 0.1 else 1.0
    diff = min(max(float(head[2]), 0.0), 1.0) if math.isfinite(head[2]) else 1.0
    damage = int(head[3])
    ers_cat = int(head[4])
    mass_kg = float(head[5]) if math.isfinite(head[5]) and head[5] > 300.0 else car_profile.base_mass_kg
    grip = min(max(float(head[6]), 0.25), 1.3) if math.isfinite(head[6]) and head[6] > 0.0 else 1.0

    native = VPP.calibrated(car_profile)
    if F2.supports(car_profile.package):
        # Braking effort and throttle of a native row belong to VPP.Driver.
        mu, brake, power = ((VPP.lateral_grip(car_profile, tyre_cat, grip, diff), 1.0, 1.0) if native
                            else F2.f2_row_response(tyre_cat, grip, diff))
        return (round(mass_kg, 3), round(mu, 5), round(car_profile.eta_brake * brake, 5),
                round(eff * power * (0.92 if damage > 0 else 1.0), 5), 0,
                'wet_closed' if tyre_cat == 1 else 'closed')

    # Wet tyre compound (`tyre_cat == 1`): on dry/damp asphalt (`grip > 0.72`) apply overheat + VTF
    # Car_Tyre_GripScale (0x1446b7240, car.md:1096) downslope penalty; at wet grip <= 0.72 the grip axis
    # already represents track wetness directly (keeping unique physical states compact for fast batch QSS).
    if tyre_cat == 1 and grip > VPP.WET_GRIP and not native:
        ds_scale = float(car_profile.tyre_downslope_scale(32.0, 0.04, ai=True))
        grip_base = grip * (1.0 - 0.12 * (grip - 0.72)) * (0.98 + 0.02 * ds_scale)
    else:
        grip_base = grip

    # Empirical F1 VP response. The local
    # EXP-16 speed ratio overstates the loss when applied to all three forces.
    power_scale = 0.94 + 0.06 * diff
    if native:
        grip_lat_drv = VPP.lateral_grip(car_profile, tyre_cat, grip, diff)
        eta_brk, power_scale = car_profile.eta_brake, 1.0
    elif car_profile.package in _VP_FAST_EXPONENT:
        loss = 1.0 - diff
        damp = min(0.5, max(0.0, 1.0 - grip))
        grip_lat_drv = grip_base * (1.0 - loss * (0.36 - 0.16 * damp))
        # Matched dry/wet VP rows show extra unused grip at low difficulty
        # only for 2025 slicks. Leave the full-skill VTF response untouched.
        if car_profile.package == 'f1_2025_vehicle_package' and tyre_cat == 0:
            grip_lat_drv *= 1.0 - 0.02 * grip * loss
        eta_brk = car_profile.eta_brake * (1.0 - loss * (0.15 + 0.46 * damp))
    else:
        grip_lat_drv = grip_base * (0.55 + 0.45 * diff)
        eta_brk = car_profile.eta_brake * (0.62 + 0.38 * diff)
    power_scale *= 0.92 if damage > 0 else 1.0

    # Resolve ERS mode & active aero mode from `ers_cat`:
    # - 2026: ers_cat=0 -> Medium (1) + X-mode; ers_cat=1 -> Hotlap (3) + X-mode; ers_cat=2 -> Overtake (2) + X-mode
    # - 2025: ers_cat=0 -> Medium (1), DRS on for the native car only; ers_cat=1 -> Hotlap (3) + DRS on
    # - F2:   ers_cat=0/1 -> no ERS, DRS off
    if not car_profile.has_ers:
        ers_mode_id = 0
        aero_mode = 'closed'
    elif car_profile.supports_xmode:
        if ers_cat == 0:
            ers_mode_id = 1
            aero_mode = 'xmode' if tyre_cat == 0 else 'closed'
        elif ers_cat == 1:
            ers_mode_id = 3 if 3 in car_profile.ers_modes else 1
            aero_mode = 'xmode' if tyre_cat == 0 else 'closed'
        else:
            ers_mode_id = 2 if 2 in car_profile.ers_modes else 3
            aero_mode = 'xmode' if tyre_cat == 0 else 'closed'
    else:
        if ers_cat == 0:
            ers_mode_id = 1
        else:
            ers_mode_id = 3 if 3 in car_profile.ers_modes else max(car_profile.ers_modes)
        aero_mode = vp_drs_mode(car_profile, tyre_cat, ers_cat)

    # Separate before deduplication even when the grip values coincide.
    if car_profile.package == 'f1_2025_vehicle_package':
        if tyre_cat == 1:
            aero_mode = 'wet_closed'
    elif car_profile.package == 'f1_2026_vehicle_package':
        if tyre_cat == 1 and ers_cat in (1, 2):
            aero_mode = 'wet_closed_fast'
        elif ers_cat == 0 and car_profile.supports_xmode:
            aero_mode = 'vp_xmode' if tyre_cat == 0 else 'wet_closed'

    return (
        round(mass_kg, 3),
        round(grip_lat_drv, 5),
        round(eta_brk, 5),
        round(eff * power_scale, 5),
        int(ers_mode_id),
        aero_mode,
    )


def _qss_sections(speeds, ds, closed):
    """Split long laps for vectorized sweeps. Never fix a speed at a split."""
    n = len(speeds)
    count = min(8, n // 150)
    if not closed or count < 2 or not np.all(ds > 1e-6):
        return None
    # Prefer low speed limits to reduce replay across boundaries. Any cuts
    # are valid, including on an uninterrupted straight.
    width = n // count
    radius = width // 3
    fastest = speeds.max(axis=1)
    cuts = [0]
    for at in range(width, width * count, width):
        lo, hi = at - radius, at + radius
        cuts.append(lo + int(np.argmin(fastest[lo:hi])))
    cuts.append(n)
    return cuts


def solve_qss_3d_batch(
    grid: Mapping,
    car_profile: VD.CarAeroChassisProfile,
    wing_setup: str,
    phys_keys: Sequence[tuple],
    *,
    barometric_pressure: float = 1.0,
    xmode_source=None,
    closed: bool = True,
    v_entry: np.ndarray | None = None,
    v_exit: np.ndarray | None = None,
    speed_cap_mps: np.ndarray | None = None,
    drive_limit: AC.AccelerationLimit | None = None,
    recheck_deploy: bool = False,
    budget_report: dict | None = None,
    recovery: VC.Plan | None = None,
    tyre_work=None,
    driver: VPP.Driver | None = None,
    work_report: dict | None = None,
    observe_main=None,
    maintrack_spline_pts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized batch 3D QSS solver over `R` state rows on `N` 5.0 m stations.

    Returns `(velocities_mps, elapsed_times_s)` of shape `(R, N)`.
    """
    if budget_report is not None:
        budget_report.clear()
    if work_report is not None:
        work_report.clear()
    if tyre_work is not None and not closed:
        raise ValueError('VP tyre work comparison requires a closed Main route')
    if recovery is not None and not closed:
        raise ValueError('VP contact recovery requires a closed Main route')
    r_cnt = len(phys_keys)
    stations = np.asarray(grid['stations_m'], dtype=float)
    total_len = float(grid['length_m'])
    kap_h = np.asarray(grid['kappa_h'], dtype=float)
    theta = np.asarray(grid['grade_rad'], dtype=float)
    phi_in, drag_coefficient = VD.qss_bank_and_drag(grid, car_profile)
    kap_v = np.asarray(grid['kappa_v'], dtype=float)
    n = len(stations)
    if r_cnt == 0:
        return np.zeros((0, n)), np.zeros((0, n))

    # Effective VP response is applied before braking, deployment and energy sweeps.
    straight_mask = (kap_h < (1.0 / 450.0)).astype(float)
    aero_profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cl0, cd0 = car_profile.aero_coefficients(wing_setup, front_open=0.0, rear_open=0.0)
    aero_profiles['closed'] = (np.full(n, float(cl0)), np.full(n, float(cd0)))
    aero_profiles['wet_closed'] = aero_profiles['closed']
    aero_profiles['wet_closed_fast'] = aero_profiles['closed']
    partial_mask = None
    xm_rows = np.array([k[5] in ('xmode', 'vp_xmode') for k in phys_keys])
    if car_profile.supports_xmode:
        xm_src = xmode_source if xmode_source is not None else straight_mask
        ufw, urw = VD.build_aero_activation_map(
            stations, total_len, car_profile, xmode_map=xm_src, kappa_h=kap_h,
            maintrack_spline_pts=maintrack_spline_pts,
        )
        partial_mask = (ufw > 0.5) & (urw < 0.5)
        clx, cdx = car_profile.aero_coefficients(wing_setup, front_open=ufw, rear_open=urw)
        aero_profiles['xmode'] = (np.broadcast_to(clx, (n,)).copy(), np.broadcast_to(cdx, (n,)).copy())
        # Medium VP uses less of the zone benefit. Determine Partial from
        # the original marker amplitudes, before this empirical response.
        if closed and any(k[5] == 'vp_xmode' for k in phys_keys):
            front, rear, _ = vp_aero_response(car_profile, 0, 0, ufw, urw)
            aero_profiles['vp_xmode'] = car_profile.aero_coefficients(
                wing_setup, front_open=front, rear_open=rear)
    else:
        aero_profiles['xmode'] = aero_profiles['closed']
    if xmode_source is not None and not car_profile.supports_xmode:
        ufw_d, urw_d = VD.build_aero_activation_map(
            stations, total_len, car_profile, xmode_map=xmode_source, kappa_h=kap_h,
            maintrack_spline_pts=maintrack_spline_pts,
        )
    else:
        ufw_d, urw_d = np.zeros(n), straight_mask * 0.35
    cld, cdd = car_profile.aero_coefficients(wing_setup, front_open=ufw_d, rear_open=urw_d)
    aero_profiles['drs'] = (np.broadcast_to(cld, (n,)).copy(), np.broadcast_to(cdd, (n,)).copy())
    for ers_cat, name in enumerate(('vp_drs_race', 'vp_drs')):
        if closed and any(k[5] == name for k in phys_keys):
            # Fraction of the full 2025 rear-wing effect observed across VP zones.
            front, rear, _ = vp_aero_response(car_profile, 0, ers_cat, ufw_d, urw_d)
            aero_profiles[name] = car_profile.aero_coefficients(
                wing_setup, front_open=front, rear_open=rear)

    masses = np.array([k[0] for k in phys_keys], dtype=float)
    if not np.all(np.isfinite(masses) & (masses > 0.)):
        raise ValueError('QSS masses must be finite and positive')
    grips = np.array([k[1] for k in phys_keys], dtype=float)
    # A cautious driver leaves lateral grip unused. The tyre itself does not
    # lose it, so traction and braking keep the grip of the surface.
    if driver is not None:
        if not closed:
            raise ValueError('VP driver response requires a closed Main route')
        driver.check(r_cnt, n)
    axle_grips = grips if driver is None else driver.grip
    eta_brks = np.array([k[2] for k in phys_keys], dtype=float)

    cl_mat = np.empty((r_cnt, n), dtype=float)
    cd_mat = np.empty((r_cnt, n), dtype=float)
    lut_scale = VD.DRIVE_STEPS_PER_MPS
    p_luts = np.empty((r_cnt, (VD.SPEED_LUT_MAX_MPS + 1) * lut_scale + 1), dtype=float)
    limit = car_profile.deploy_limit_j
    no_deploy = limit == 0.
    for r_i, (_, _, _, eff_p, ers_id, amode) in enumerate(phys_keys):
        cl_r, cd_r = aero_profiles[amode if closed else 'closed']
        cl_mat[r_i] = cl_r
        cd_mat[r_i] = cd_r
        p_luts[r_i] = car_profile.drive_lut(engine_efficiency=eff_p, ers_mode=0 if no_deploy else ers_id)
    has_partial_xm = bool(partial_mask is not None and closed and np.any(partial_mask))
    p_luts_partial = p_luts.copy() if has_partial_xm else p_luts
    if has_partial_xm and not no_deploy:
        for r_i, (_, _, _, eff_p, ers_id, amode) in enumerate(phys_keys):
            if xm_rows[r_i]:
                p_luts_partial[r_i] = car_profile.drive_lut(
                    engine_efficiency=eff_p, ers_mode=ers_id, partial_xmode=True,
                )

    bp = float(barometric_pressure)
    q_aero = car_profile.q_aero * bp
    q_drag = drag_coefficient * bp
    mu_lat0 = car_profile.mu_lat0
    mu_drv0 = car_profile.mu_drv0
    mu_brk0 = car_profile.mu_brk0
    k_load = car_profile.k_load
    neg_k = -k_load
    inv_fz_ref = 1.0 / VD.FZ_REF_N
    eta_tr = car_profile.eta_trans
    wb_arr = 1.0 / (1.0 + car_profile.wheelbase_k * kap_h)
    fz_min_r = VD.MIN_FZ_GRAVITY_FRAC * masses * VD.GRAVITY

    cos_att = np.cos(theta) * np.cos(phi_in)
    sth = np.sin(theta)
    sphi = np.sin(phi_in)
    cth_sphi = np.cos(theta) * sphi
    g_val = VD.GRAVITY
    rr_c = VD.ROLLING_RESISTANCE_COEFF

    # 1. The crest and corner limits depend only on mass, grip and lift.
    # Rows differing in engine, braking or ERS can share those five nonlinear
    # iterations. Expand before applying the per-row caps and driving sweeps.
    limits = {}
    first = []
    take = []
    for i, key in enumerate(phys_keys):
        state = (key[0], key[1], key[5] if closed and key[5] not in ('wet_closed','wet_closed_fast') else 'closed')
        if state not in limits:
            limits[state] = len(first)
            first.append(i)
        take.append(limits[state])
    kv_eff = kap_v + kap_h * sphi
    v_ap = VD.qss_apex_speeds(car_profile, masses[first, None], grips[first, None],
                              kap_h, kv_eff, cos_att, cth_sphi, wb_arr, q_aero * cl_mat[first])
    if recovery is not None:
        recovery.constrain_recovery(grid, v_ap, masses[first, None])
    if len(first) != r_cnt:
        v_ap = v_ap[take]
    if driver is not None:
        v_ap = driver.anticipate(v_ap, stations)

    if speed_cap_mps is not None:
        v_ap = np.minimum(v_ap, np.broadcast_to(np.asarray(speed_cap_mps, dtype=float), (r_cnt, n)))
    if not closed:
        if v_entry is not None:
            v_ap[:, 0] = np.minimum(v_ap[:, 0], np.asarray(v_entry, dtype=float))
        if v_exit is not None:
            v_ap[:, -1] = np.minimum(v_ap[:, -1], np.asarray(v_exit, dtype=float))

    # 3. Vectorized backward/forward sweeps on C-contiguous (N, R) slices with precomputed constants
    if not np.all(np.isfinite(v_ap) & (v_ap >= 0.)):
        raise ValueError('Invalid QSS speed cap or boundary velocity')
    v_T = np.ascontiguousarray(v_ap.T)
    del v_ap
    max_lut_idx = p_luts.shape[1] - 2
    n_passes = 2 if closed else 1
    ds_arr = np.diff(stations)

    g_ca = g_val * cos_att
    g_sth = g_val * sth
    g_cs = g_val * cth_sphi
    q_cl_T = np.ascontiguousarray((q_aero * cl_mat).T)
    # Effective wet resistance calibrated from tyre pairs. Both sweeps
    # use closed wings on these rows. Pit retains its own closed-wing model.
    row_drag = np.full(r_cnt, q_drag, dtype=float)
    if closed:
        for label, group in (('wet_closed', 0), ('wet_closed_fast', 1)):
            wet = np.array([k[5] == label for k in phys_keys])
            if wet.any():
                row_drag[wet] *= vp_aero_response(car_profile, 1, group, 0., 0.)[2]
    q_cd_T = np.ascontiguousarray((row_drag[:, None] * cd_mat).T)
    del cl_mat, cd_mat
    ds_l = ds_arr.tolist()
    q_cl_closed = float(q_aero * cl0)
    q_cd_closed = row_drag * cd0
    m_inv = 1.0 / masses
    eb_mubrk_g = eta_brks * mu_brk0 * axle_grips
    f_brk_cap_r = car_profile.max_mechanical_brake_force_n() * (eta_brks / max(car_profile.eta_brake, 1e-6))
    if driver is not None:
        brake_share = np.ascontiguousarray(driver.brake_share())
    accel_cap = None
    mudrv_g = mu_drv0 * axle_grips
    mulat_g = mu_lat0 * axle_grips
    if driver is not None:
        mulat_g = mulat_g * driver.side

    # Fast 1024-entry load-sensitivity LUT replacing 2M+ transcendental pow(fz/FZ_REF, -k_load) calls
    lf_lut_max_ratio = 6.0
    lf_lut_scale = 1023.0 / lf_lut_max_ratio
    lf_lut_x = np.maximum(np.linspace(0.0, lf_lut_max_ratio, 1024), 0.05)
    lf_lut = lf_lut_x ** neg_k
    fz_to_lut = inv_fz_ref * lf_lut_scale

    # Each step operates on short state vectors. Use float64 array operands
    # throughout so NumPy does not have to promote Python scalars at every
    # station. Share the driving step with the ERS-limited repeat sweep.
    rem_w = total_len - float(stations[-1])
    fields = (kv_eff, g_ca, g_cs, g_sth, kap_h, wb_arr, 2.0 * np.r_[ds_arr, rem_w])
    scalar_fields = tuple(list(map(np.asarray, col)) for col in fields)
    curved = kap_h > 1e-5
    zero, one, min_b, min_el, lat_max, min_v2, min_v = map(np.asarray, (0., 1., 0.25, 0.06, 0.96, 4., 12.))
    cl_closed, cd_closed, rr, fz_scale, lf_max, eta = map(
        np.asarray, (q_cl_closed, q_cd_closed, rr_c, fz_to_lut, 1023., eta_tr),
    )
    max_iv = np.asarray(max_lut_idx, dtype=np.intp)
    minimum, maximum, sqrt = np.minimum, np.maximum, np.sqrt

    timed_cap = None
    ice_lut = car_profile.drive_lut(ers_mode=0)
    engine_eff = np.array([k[3] for k in phys_keys])
    cut_node, full_cut, cut_slope, hard_right = car_profile.ice_cut_cell()
    has_cut = cut_node >= 0 and ice_lut[cut_node] > 0.
    # The native gearbox changes gear at fixed shaft speeds. Accelerating the
    # engine takes wheel force and each upshift briefly removes the drive.
    native_box = closed and car_profile.gear_schedule == 'native'
    if native_box:
        engine_mass = car_profile.engine_mass_lut()
        gear_lut = car_profile._gear_ice_tables(steps_per_mps=lut_scale)[0]
        # First LUT node in each gear, so that a completed shift is not repeated.
        shift_speeds = np.searchsorted(gear_lut, np.arange(len(car_profile.gear_ratios))) / lut_scale + 1e-9
        shift_cut = float(car_profile.upshift['cut_s'])

    if tyre_work is not None:
        offset_t, offset_closed = tyre_work.offsets(
            car_profile, wing_setup, phys_keys, q_cl_T,
            ufw if car_profile.supports_xmode else np.zeros(n), q_aero)

    def driven_mass(mass, speed):
        """Only the drivetrain accelerates the engine. Braking work remains a wheel balance."""
        if not native_box:
            return mass
        extra = engine_mass[np.clip((speed * lut_scale).astype(np.intp), 0, max_lut_idx)]
        return mass + np.where(np.roll(speed, -1, axis=-1) > speed, extra, 0.)

    def tyre_loads(selected, v2, normal):
        mass = masses[selected, None]
        need = np.where(curved & tyre_work.dry[selected, None], maximum(v2*kap_h-g_cs, 0.)*mass, 0.)
        return normal, need, offset_t.T[selected]*v2

    def _sweep(speeds, subset=None, *, opening=None):
        braking = subset is None
        rows = slice(None) if braking else subset
        ms, inv_ms = masses[rows], m_inv[rows]
        min_load = fz_min_r[rows]
        lateral, driving = mulat_g[rows], mudrv_g[rows]
        cls = np.ascontiguousarray(q_cl_T[:, rows])
        if driver is not None:
            timid, gentle = driver.timid[rows], driver.gentle * ms
        if tyre_work is not None:
            bias = np.ascontiguousarray(offset_t[:, rows])
            dry = tyre_work.dry[rows]
        cds = np.ascontiguousarray(q_cd_T[:, rows])
        if accel_cap is not None and not braking:
            ramp = np.ascontiguousarray(accel_cap[:, rows])
        if has_cut:
            cut_power = ice_lut[cut_node] * engine_eff[rows]
            powered_right = hard_right * engine_eff[rows]
        if timed_cap is not None:
            caps = np.ascontiguousarray(timed_cap[rows].T)
            factors = engine_eff[rows]
            starts = thresholds[rows]
        # Flatten the LUT row index so adjacent samples use cheap 1-D gathers.
        pl = p_luts[rows].ravel()
        if drive_limit is not None:
            drive_rows = np.arange(r_cnt)[rows]
        offsets = np.arange(len(ms), dtype=np.intp) * p_luts.shape[1]
        if has_partial_xm:
            offsets = offsets + pl.size * partial_mask[:, None]
            pl = np.concatenate((pl, p_luts_partial[rows].ravel()))

        def _make_step(index=None):
            if timed_cap is not None:
                power_cap = caps if index is None else caps[index]
                cap_active = np.any(np.isfinite(power_cap), axis=tuple(range(1, power_cap.ndim))).tolist()
            if index is None:
                values = scalar_fields
                lift, drag_coeff, lut_base = cls, cds, offsets
                corner = curved.tolist()
            else:
                values = tuple(col[index, None] for col in fields)
                lift, drag_coeff = cls[index], cds[index]
                lut_base = offsets[index] if has_partial_xm else offsets
                corner = curved[index, None]
            kv_l, ca_l, cs_l, grade_l, kh_l, wb_l, twice_ds = values
            if tyre_work is not None:
                open_bias = bias if index is None else bias[index]
            if driver is not None and braking:
                effort = brake_share if index is None else brake_share[index]
            if accel_cap is not None and not braking:
                ramp_cap = ramp if index is None else ramp[index]
            if drive_limit is not None:
                active_drive = drive_limit.mask if index is None else np.any(drive_limit.mask[index], axis=1)

            def _move(vp, i, segment, brake):
                v2 = vp * vp
                cl, cd = (cl_closed, cd_closed) if brake else (lift[i], drag_coeff[i])
                fz = maximum((v2 * kv_l[i] + ca_l[i]) * ms + cl * v2, min_load)
                drag = cd * v2 + fz * rr
                idx = minimum(fz * fz_scale, lf_max).astype(np.intp)
                lf = lf_lut[idx] * fz
                force = lf * (eb_mubrk_g if brake else driving)
                scrub = zero
                if index is not None or corner[i]:
                    lateral_req = maximum((v2 * kh_l[i] - cs_l[i]) * ms, zero)
                    lateral_cap = maximum(lf * lateral * wb_l[i], one)
                    util = minimum(lateral_req / lateral_cap, lat_max)
                    limited = force * sqrt(maximum(one - util * util, min_el))
                    force = limited if index is None else np.where(corner[i], limited, force)
                    if tyre_work is not None:
                        need = np.where(dry & corner[i], lateral_req, 0.)
                        scrub = tyre_work.loss(fz, need, (offset_closed if brake else open_bias[i])*v2)
                if brake:
                    brake_cap = f_brk_cap_r
                    if driver is not None:
                        force, brake_cap = force * effort[i], brake_cap * effort[i]
                    braking_force = minimum(force, brake_cap)
                    if tyre_work is not None:
                        braking_force = minimum(force, brake_cap + scrub) + scrub
                    decel = maximum((braking_force + drag) * inv_ms + grade_l[i], min_b)
                    return sqrt(decel * twice_ds[segment] + v2)
                if driver is not None:
                    force = force - timid * maximum(force - gentle, zero)
                scaled_v = vp * lut_scale
                iv = minimum(scaled_v.astype(np.intp), max_iv)
                fv = minimum(scaled_v - iv, one)
                lookup = (lut_base[i] if has_partial_xm else lut_base) + iv
                power = pl[lookup] * (one - fv) + pl[lookup + 1] * fv
                if timed_cap is not None and cap_active[i]:
                    ice = (ice_lut[iv] * (one - fv) + ice_lut[iv + 1] * fv) * factors
                    power = np.where(vp >= starts, minimum(power, ice + power_cap[i]), power)
                if has_cut:
                    # Preserve all electrical power in the cell straddling ICE cut.
                    if cut_slope is None:
                        # Work on the scaled speed: at a grid-aligned cut the
                        # previous float can round to the same integer index.
                        power += np.where(vp < full_cut, powered_right * maximum(scaled_v - cut_node, zero),
                                          -cut_power * maximum(cut_node + 1 - scaled_v, zero))
                    else:
                        loss = minimum(fv * cut_slope, one - fv)
                        power -= np.where(iv == cut_node, cut_power * loss, zero)
                if drive_limit is not None and active_drive[i]:
                    station = i if index is None else index[i, :, None]
                    power *= drive_limit.fraction(drive_rows, iv, fv, station)
                wheel = power * eta / maximum(vp, min_v)
                if native_box:
                    resist = drag + scrub + grade_l[i] * ms
                    accel = minimum((wheel - scrub - resist) / (ms + engine_mass[iv]), (force - resist) * inv_ms)
                    if accel_cap is not None and not braking:
                        accel = minimum(accel, ramp_cap[i])
                    result = sqrt(maximum(accel * twice_ds[segment] + v2, min_v2))
                    gear = gear_lut[minimum((result * lut_scale).astype(np.intp), max_iv)]
                    shifted = gear > gear_lut[iv]
                    if shifted.any():
                        # Coast for the cut, never below the speed that caused the shift.
                        slower = result - maximum(accel + resist * inv_ms, zero) * shift_cut
                        result = np.where(shifted, maximum(slower, minimum(result, shift_speeds[gear])), result)
                    return result
                thrust = (minimum(wheel, force) if tyre_work is None
                          else minimum(wheel - scrub, force) - scrub)
                accel = (thrust - drag) * inv_ms - grade_l[i]
                return sqrt(maximum(accel * twice_ds[segment] + v2, min_v2))

            return _move

        step = _make_step()
        if opening is not None:
            # The throttle opens at a finite rate after each apex. Where braking
            # or the apex speed binds, the limit restarts from the acceleration
            # in use. The second lap starts from the state of the first one.
            state = np.full(speeds.shape[1], np.inf)
            for i in (*range(n), *range(n)):
                j, length = (i + 1, ds_arr[i]) if i < n - 1 else (0, rem_w)
                if length <= .05:
                    minimum(speeds[j], speeds[i], out=speeds[j])
                    continue
                state = state + opening * length / maximum(speeds[i], min_v2)
                ramp[i] = state
                cand = step(speeds[i], i, i if j else -1, False)
                held = cand > speeds[j]
                if held.any():
                    used = maximum((speeds[j] * speeds[j] - speeds[i] * speeds[i]) / (2. * length), zero)
                    state = np.where(held, minimum(state, used), state)
                minimum(speeds[j], cand, out=speeds[j])
            return
        cuts = _qss_sections(speeds, ds_arr, closed)
        if cuts:
            # First pass only. Advance the sections together in one NumPy
            # vector, masking padding after the end of each shorter section.
            spans = np.diff(cuts)
            size = max(spans)
            index = np.minimum(np.asarray(cuts[:-1]) + np.arange(size)[:, None], np.asarray(cuts[1:]) - 1)
            active = (index[1:] != index[:-1])[:, :, None]
            move = _make_step(index)
            for reverse in ((True, False) if braking else (False,)):
                part = speeds[index]
                for i in (range(size - 1, 0, -1) if reverse else range(size - 1)):
                    j = i - 1 if reverse else i + 1
                    edge = min(i, j)
                    cand = move(part[i], i, edge, reverse)
                    minimum(part[j], cand, out=part[j], where=active[edge])
                # Replay each cut in travel order against the original caps.
                # No monotonicity assumption: stop only on exact agreement,
                # when the rest of the section has identical input again.
                lanes = range(len(spans))
                for lane in (reversed(lanes) if reverse else lanes):
                    begin, end = cuts[lane:lane + 2]
                    result = part[:end - begin, lane]
                    upstream = end if reverse else begin - 1
                    if 0 <= upstream < n:
                        prev = speeds[upstream]
                        for j in (range(end - 1, begin - 1, -1) if reverse else range(begin, end)):
                            i = j + 1 if reverse else j - 1
                            prev = minimum(speeds[j], step(prev, i, min(i, j), reverse))
                            if np.array_equal(prev, result[j - begin]):
                                break
                            result[j - begin] = prev
                    speeds[begin:end] = result
                del part
            cand = speeds[-1] if rem_w <= 0.05 else step(speeds[-1], n - 1, -1, False)
            minimum(speeds[0], cand, out=speeds[0])
        for p_iter in range(1 if cuts else 0, n_passes):
            if braking:
                if closed and p_iter > 0:
                    cand = speeds[0] if rem_w <= 0.05 else step(speeds[0], 0, -1, True)
                    minimum(speeds[-1], cand, out=speeds[-1])
                for i in range(n - 2, -1, -1):
                    if ds_l[i] <= 1e-6:
                        cand = speeds[i + 1]
                        if not np.any(cand < speeds[i]):
                            if p_iter > 0:
                                break
                            continue
                    else:
                        cand = step(speeds[i + 1], i + 1, i, True)
                        if p_iter > 0 and not np.any(cand < speeds[i] - 1e-7):
                            break
                    minimum(speeds[i], cand, out=speeds[i])

            for i in range(n - 1):
                if ds_l[i] <= 1e-6:
                    cand = speeds[i]
                    if not np.any(cand < speeds[i + 1]):
                        if p_iter > 0:
                            break
                        continue
                else:
                    cand = step(speeds[i], i, i, False)
                    if p_iter > 0 and not np.any(cand < speeds[i + 1] - 1e-7):
                        break
                minimum(speeds[i + 1], cand, out=speeds[i + 1])
            if closed:
                cand = speeds[-1] if rem_w <= 0.05 else step(speeds[-1], n - 1, -1, False)
                minimum(speeds[0], cand, out=speeds[0])

    _sweep(v_T)
    if driver is not None:
        accel_cap = np.full((n, r_cnt), np.inf)
        _sweep(v_T, slice(None), opening=driver.jerk)
    v = np.ascontiguousarray(v_T.T)

    # Estimate elapsed time once on the unconstrained envelope. Replay only affected
    # rows. The cap is station-based so section splitting cannot restart the timer.
    modes = np.zeros(r_cnt, dtype=int) if no_deploy else np.array([k[4] for k in phys_keys])
    thresholds = np.full(r_cnt, np.inf)
    for mode in np.unique(modes):
        params = VD._derate_parameters(car_profile, mode)
        if params is None:
            continue
        start = params[0]
        selected = np.flatnonzero((modes == mode) & (v.max(axis=1) >= start))
        if not len(selected):
            continue
        speed = v[selected]
        partial = False
        if has_partial_xm:
            partial = xm_rows[selected, None] & partial_mask
        ds = np.r_[ds_arr, rem_w if closed else 0.]
        mass = masses[selected, None]
        fz = np.maximum(fz_min_r[selected, None],
                        mass * (g_ca + kv_eff * speed**2) + q_cl_T.T[selected] * speed**2)
        drag = q_cd_T.T[selected] * speed**2 + rr_c * fz + mass * g_sth
        if tyre_work is not None:
            drag += 2.*tyre_work.loss(*tyre_loads(selected, speed**2, fz))
        cap = VD._qss_ers_limits(car_profile, speed, ds, mode, partial, closed, driven_mass(mass, speed),
                                 engine_eff[selected, None], drag)
        if timed_cap is None:
            timed_cap = np.full_like(v, np.inf)
        timed_cap[selected] = np.where(speed >= start, cap, np.inf)
        thresholds[selected] = start
    if timed_cap is not None:
        subset = np.flatnonzero(np.isfinite(thresholds))
        speeds = np.ascontiguousarray(v[subset].T)
        _sweep(speeds, subset)
        v[subset] = speeds.T

    # Steam 0x1446e52cb compares deployed energy with DeployLimitMGUK in every
    # deploy mode. HarvestOverrideBonusMGUK affects recovery, not this allowance.
    budget_rows = [r_i for r_i, k in enumerate(phys_keys) if k[4] in (1, 2, 3)]
    if closed and car_profile.has_ers and limit is not None and budget_rows:
        lim_base = limit
        deploy_eff = car_profile.deploy_efficiency
        lap_ds = np.r_[ds_arr, rem_w]
        audit = (DeployAudit(car_profile, phys_keys, budget_rows, lim_base, deploy_eff, lap_ds)
                 if budget_report is not None else None)

        def deployed(b_idx):
            vr_b = v[b_idx]
            vn_b = np.roll(vr_b, -1, axis=1)
            v2_b = vr_b * vr_b
            ds_over_v_b = lap_ds / np.maximum(vr_b, 12.0)
            m_b = masses[b_idx, None]
            fz_b = np.maximum(
                fz_min_r[b_idx, None],
                m_b * (g_ca + kv_eff * v2_b) + q_cl_T.T[b_idx] * v2_b,
            )
            res_b = q_cd_T.T[b_idx] * v2_b + rr_c * fz_b + m_b * g_sth
            if tyre_work is not None:
                res_b += 2.*tyre_work.loss(*tyre_loads(b_idx, v2_b, fz_b))
            wheel_work_b = 0.5 * driven_mass(m_b, vr_b) * (vn_b * vn_b - v2_b) + res_b * lap_ds
            iv_b = np.clip((vr_b * lut_scale).astype(np.intp), 0, max_lut_idx)
            fv_b = np.clip(vr_b * lut_scale - iv_b, 0.0, 1.0)
            p_r_all = p_luts[b_idx[:, None], iv_b] * (1.0 - fv_b) + p_luts[b_idx[:, None], iv_b + 1] * fv_b
            if has_partial_xm:
                xm_b = xm_rows[b_idx, None] & partial_mask
                if np.any(xm_b):
                    p_rp = p_luts_partial[b_idx[:, None], iv_b] * (1.0 - fv_b) + p_luts_partial[b_idx[:, None], iv_b + 1] * fv_b
                    p_r_all = np.where(xm_b, p_rp, p_r_all)
            p_i_base = ice_lut[iv_b] * (1.0 - fv_b) + ice_lut[iv_b + 1] * fv_b
            p_ice_b = p_i_base * engine_eff[b_idx, None]
            if has_cut:
                affected = iv_b == cut_node
                if np.any(affected):
                    corrected = car_profile.ice_lut_at(vr_b[affected])
                    corrected *= np.broadcast_to(engine_eff[b_idx, None], vr_b.shape)[affected]
                    p_r_all[affected] -= p_ice_b[affected] - corrected
                    p_ice_b[affected] = corrected
            if timed_cap is not None:
                p_r_all = np.where(vr_b >= thresholds[b_idx, None],
                                   np.minimum(p_r_all, p_ice_b + timed_cap[b_idx]), p_r_all)
            if drive_limit is not None:
                factor = drive_limit.fraction(b_idx[:, None], iv_b, fv_b, slice(None))
                p_ice_b *= factor
                p_r_all *= factor
            request = wheel_work_b / max(eta_tr, 1e-6) - p_ice_b * ds_over_v_b
            motor_work_b = np.clip(request, 0., np.maximum(p_r_all - p_ice_b, 0.) * ds_over_v_b)
            # ICE interpolation before vs after multiplying the efficiency
            # can differ by one ULP. A disabled motor supplies exactly zero.
            if no_deploy:
                motor_work_b.fill(0.)
            else:
                motor_work_b[applied[b_idx] == 0.] = 0.
            work = np.sum(motor_work_b / deploy_eff, axis=1)
            if audit is not None:
                audit.record(b_idx, motor_work_b, request, work)
            return work

        def reduce_power(r_i, scale):
            if timed_cap is not None:
                # Preserve the unconstrained sentinel and don't claim extra
                # recovery once the projected draw has changed.
                row_cap = timed_cap[r_i]
                row_cap[row_cap < 0.] = 0.
                row_cap[np.isfinite(row_cap)] *= scale
            p_i_row = ice_lut * phys_keys[r_i][3]
            p_luts[r_i] = p_i_row + (p_luts[r_i] - p_i_row) * scale
            if has_partial_xm:
                if xm_rows[r_i]:
                    p_luts_partial[r_i] = p_i_row + (p_luts_partial[r_i] - p_i_row) * scale
                else:
                    p_luts_partial[r_i] = p_luts[r_i]

        # A new speed changes the ICE share and time spent deploying.
        # Re-measure only the still-over-budget anchors on the controller
        # path. Preserve the existing single pass elsewhere.
        subset = np.asarray(budget_rows, dtype=np.intp)
        applied = np.ones(r_cnt)
        last_scale = np.ones(r_cnt)
        last_work = np.zeros(r_cnt)
        for ntry in range(10):
            work = deployed(subset)
            if not np.isfinite(work).all():
                raise ValueError('Non-finite QSS deploy estimate')
            over = work > lim_base
            if audit is not None:
                audit.pass_complete(ntry)
            if not over.any():
                break
            if ntry == 9:
                raise ValueError('QSS deploy estimate still exceeds the lap allowance with ERS disabled')
            subset = subset[over]
            for r_i, e_dep in zip(subset, work[over], strict=True):
                scale = lim_base / e_dep
                if ntry:
                    # Secant on the measured energy response. Keep each
                    # update conservative and leave a <= 1 J rounding margin.
                    goal = lim_base - min(1., .001*lim_base)
                    scale = goal / e_dep
                    if last_work[r_i] > e_dep and applied[r_i] > 0.:
                        delta = (e_dep-goal)*(last_scale[r_i]-applied[r_i])/(last_work[r_i]-e_dep)
                        scale = min(scale, max(0., 1.-delta/applied[r_i]))
                    if ntry == 8:
                        scale = 0.
                last_work[r_i] = e_dep
                last_scale[r_i] = applied[r_i]
                applied[r_i] *= scale
                if audit is not None and not scale:
                    audit.report['zero'] += 1
                reduce_power(r_i, scale)
            speeds = np.ascontiguousarray(v[subset].T)
            _sweep(speeds, subset)
            v[subset] = speeds.T
            if not recheck_deploy:
                if audit is not None:
                    deployed(subset)
                    audit.pass_complete(1)
                break
        if audit is not None:
            audit.export(budget_report)

    if observe_main is not None:
        observe_main(grid=grid, car=car_profile, keys=phys_keys, speeds=v,
                     q_cl=q_cl_T.T, q_cd=q_cd_T.T, q_cl_closed=q_cl_closed, q_cd_closed=q_cd_closed,
                     kv=kv_eff, ca=g_ca, cs=g_cs, slope=g_sth, kappa=kap_h, floor=fz_min_r,
                     rolling=rr_c, tyre_work=tyre_work, bias=offset_t.T if tyre_work is not None else None,
                     bias_closed=offset_closed if tyre_work is not None else None)
    if tyre_work is not None and work_report is not None:
        v2 = v*v
        normal = maximum(fz_min_r[:, None], masses[:, None]*(g_ca+kv_eff*v2)+q_cl_T.T*v2)
        valid = ((masses >= car_profile.base_mass_kg-.001)
                 & (masses <= car_profile.base_mass_kg+car_profile.fuel_capacity_kg+.001))
        work_report.update(tyre_work.summary(*tyre_loads(slice(None), v2, normal), masses, valid))

    v_mid = np.maximum(0.5 * (v[:, :-1] + v[:, 1:]), 0.5)
    dt = ds_arr[None, :] / v_mid
    t_cum = np.concatenate([np.zeros((r_cnt, 1), dtype=float), np.cumsum(dt, axis=1)], axis=1)
    return v, t_cum


def synthesize_vp_times(
    main_curve_or_root,
    pit_1_points,
    car_profile: VD.CarAeroChassisProfile,
    *,
    downforce_level: str = 'medium',
    barometric_pressure: float = 1.0,
    pit_limiter_arc_frac: tuple[float, float] = (0.15, 0.85),
    pit_speed_limit_mps: float = 22.222222,
    pit_in_idx: int | None = None,
    pit_out_idx: int | None = None,
    expected_counts: tuple[int, int] | None = None,
    trn_source=None,
    route_grids=None,
    xmode_source=None,
    roster_blocks: Sequence[tuple[int, int, Sequence[tuple]]] | None = None,
    vp_chars_doc: Mapping | None = None,
    copd_doc: Mapping | None = None,
    aiac_source=None,
    track_code: str | None = None,
    out_path: str | Path | None = None,
    maintrack_spline_pts: np.ndarray | None = None,
    comparison=None,
    roster_provider=None,
) -> tuple[list[tuple[int, int, list[tuple[tuple, np.ndarray]]]], dict]:
    """Synthesize complete Block 0 (`main`) & Block 1 (`pit_1`) `.vp_times` without any donor track scaling."""
    if out_path is not None and (comparison is not None or car_profile.ers_power_basis != 'vp'):
        raise ValueError('out_path is disabled during a VP comparison')
    if comparison is not None:
        car_profile = comparison.profile(car_profile)
    if not (math.isfinite(pit_speed_limit_mps) and pit_speed_limit_mps > 0.0):
        raise ValueError('Invalid pit_speed_limit_mps')
    a_lim, b_lim = float(pit_limiter_arc_frac[0]), float(pit_limiter_arc_frac[1])
    if not (0.0 <= a_lim < b_lim <= 1.0):
        raise ValueError(f'Invalid pit_limiter_arc_frac: {pit_limiter_arc_frac!r}')

    pit_pts = np.asarray(pit_1_points, dtype=float)
    if pit_pts.ndim != 2 or pit_pts.shape[1] != 3 or len(pit_pts) < 2 or not np.isfinite(pit_pts).all():
        raise ValueError('Invalid TrackSpaceSpline pit_1 3D polyline')

    n_main_exp = expected_counts[0] if expected_counts is not None else None
    n_pit_exp = expected_counts[1] if expected_counts is not None else None

    main_grid, pit_grid = route_grids if route_grids is not None else vp_route_grids(main_curve_or_root, pit_pts, trn_source)
    main_axis = {}
    main_queries = vp_main_stations(main_curve_or_root, main_grid, n_main_exp, report=main_axis)
    # Validate the actual axis, not only its count. A stale shifted grid of
    # the same length would otherwise pass and move all limiter intervals.
    pit_xyz, pit_poly_len = VPT.resample(pit_pts, False)
    pit_poly_len = float(pit_poly_len)
    if (len(pit_xyz) < 2 or not np.array_equal(pit_grid['stations_m'], np.arange(len(pit_xyz)) * VD.STEP_M)
            or not np.allclose(pit_xyz, pit_grid['points_xyz'], atol=1e-6, rtol=0.)
            or not math.isclose(pit_grid['length_m'], pit_poly_len, abs_tol=1e-6)):
        raise ValueError('VP PIT grid does not match TrackSpaceSpline pit_1 at 5 m')

    n_pit = len(pit_grid['stations_m'])
    if n_pit_exp is not None and n_pit_exp != n_pit:
        raise ValueError('Native VP PIT count differs from TrackSpaceSpline pit_1 at 5 m')
    def junction_index(native_idx, endpoint):
        if native_idx is None:
            return int(np.argmin(np.linalg.norm(main_grid['points_xyz'] - endpoint, axis=1)))
        return int(np.argmin(np.abs(main_grid['stations_m'] - main_queries[int(np.clip(native_idx, 0, len(main_queries) - 1))])))
    pit_in_idx = junction_index(pit_in_idx, pit_pts[0])
    pit_out_idx = junction_index(pit_out_idx, pit_pts[-1])

    # Build or normalize header roster (keeping ONLY `(ver, h, head)` metadata if `roster_blocks` passed)
    if roster_blocks is not None:
        if len(roster_blocks) != 2:
            raise ValueError('Expected 2 VPTimes blocks (MAIN and PIT)')
        norm_roster = []
        for ver, h_id, rows in roster_blocks:
            heads = [r[0] if (isinstance(r, tuple) and len(r) == 2 and isinstance(r[0], tuple)) else tuple(r) for r in rows]
            norm_roster.append((int(ver), int(h_id), heads))
    else:
        if roster_provider is None:
            raise ValueError('Supply native Main and Pit row headers or an explicit roster provider')
        norm_roster = roster_provider(car_profile, vp_chars_doc=vp_chars_doc, track_code=track_code)

    curves = _matching_curves(copd_doc, car_profile, downforce_level)
    turns = _loaded_turns(main_grid, car_profile, downforce_level, barometric_pressure, curves,
                          xmode_source, maintrack_spline_pts)
    aiac_source = AC.shared_source(aiac_source, car_profile, downforce_level, turns)
    contact = vp_contact_plan(main_grid, car_profile, downforce_level, barometric_pressure,
                              norm_roster[0][2], curves, turns, xmode_source, maintrack_spline_pts,
                              aiac_source=aiac_source)

    # Solve 3D QSS on compact 2x3 `(diff in {0.0, 1.0}) x (grip in {0.5, 0.75, 1.0})` anchor grid
    # (~72..84 states vs 1188), then bilinearly evaluate `v(s; d, g)` in sqrt-grip space before exact integration!
    native = (VPP.supports(car_profile) and VPP.measured(main_grid)
              and (comparison is None or comparison.native))
    main_car = VPP.main_car(car_profile) if native else car_profile
    main_weight = _vp_fast_mask(main_grid, car_profile.package) if native else None
    drive_grid = VPP.main_grid(car_profile, main_grid) if native else main_grid
    sqrt_d0 = math.sqrt(0.55)
    fast_exponent = (F2.FAST_EXPONENT if F2.supports(car_profile.package)
                     else _VP_FAST_EXPONENT.get(car_profile.package, 1.7))
    inv_span_d = 1.0 / (1.0 - sqrt_d0)
    key_index: dict[tuple, int] = {}
    unique_keys: list[tuple] = []
    anchor_headers = []

    def _get_or_add_pkey(pkey: tuple, header: tuple) -> int:
        # Some Story/World rows share the QSS state but have distinct AICO tyres.
        # The driver response also depends on difficulty and grip separately.
        identity = ((pkey, header[0], header[2], header[6]) if native
                    else (pkey, int(header[0])) if turns or (contact and contact.joint) else pkey)
        idx = key_index.get(identity)
        if idx is None:
            idx = len(unique_keys)
            key_index[identity] = idx
            unique_keys.append(pkey)
            anchor_headers.append(header)
        return idx

    def _grip_bracket(g_val: float) -> tuple[float, float, float]:
        if g_val <= 0.5001:
            return 0.5, 0.5, 0.0
        if g_val >= 0.9999:
            return 1.0, 1.0, 1.0
        if g_val <= 0.75:
            sg, s0, s1 = math.sqrt(g_val), math.sqrt(0.5), math.sqrt(0.75)
            return 0.5, 0.75, (sg - s0) / (s1 - s0)
        sg, s0, s1 = math.sqrt(g_val), math.sqrt(0.75), 1.0
        return 0.75, 1.0, (sg - s0) / (s1 - s0)

    def _bracket(knots, value):
        """Neighbouring anchors and the weight between them in square-root space."""
        if value <= knots[0]:
            return knots[0], knots[0], 0.
        for left, right in zip(knots, knots[1:]):
            if value <= right:
                return left, right, (math.sqrt(value)-math.sqrt(left))/(math.sqrt(right)-math.sqrt(left))
        return knots[-1], knots[-1], 0.

    head_idx_cache: dict[tuple, int] = {}

    def _idx_for_head(h_tpl: tuple) -> int:
        idx = head_idx_cache.get(h_tpl)
        if idx is None:
            idx = _get_or_add_pkey(_head_to_phys_key(h_tpl, main_car), h_tpl)
            head_idx_cache[h_tpl] = idx
        return idx

    # Each row stores `(i00, i01, i10, i11, w00, w01, w10, w11, wd_delta, wg)`
    block_blend: list[list[tuple[int, int, int, int, float, float, float, float, float, float]]] = [[], []]
    for bi in (0, 1):
        if bi == 1 and norm_roster[1][2] == norm_roster[0][2]:
            block_blend[1] = block_blend[0]
            break
        for hd in norm_roster[bi][2]:
            d_raw = min(max(float(hd[2]), 0.0), 1.0) if math.isfinite(hd[2]) else 1.0
            g_raw = min(max(float(hd[6]), 0.25), 1.3) if math.isfinite(hd[6]) and hd[6] > 0.0 else 1.0
            if native:
                # The wet step separates two grip branches, never blend across it.
                g0, g1, wg = ((g_raw, g_raw, 0.) if not VPP.GRIP_ANCHORS[0][0]-.001 <= g_raw <= 1.001 else
                              _bracket(VPP.GRIP_ANCHORS[g_raw > VPP.WET_GRIP], g_raw))
                # Shipped rows sit on the anchors, only other values need two solves.
                if abs(wg-round(wg)) < 1e-5:
                    g0 = g1 = g1 if wg > .5 else g0
                    wg = 0.
                d0, d1, wd = _bracket(VPP.difficulty_anchors(main_car), VPP.cornering_share(main_car, d_raw))
                corners = [_idx_for_head((*hd[:2], VPP.difficulty_of(main_car, d), *hd[3:6], g))
                           for d in (d0, d1) for g in (g0, g1)]
                block_blend[bi].append((*corners, (1.-wd)*(1.-wg), (1.-wd)*wg, wd*(1.-wg), wd*wg, 0., wg))
                continue
            if g_raw < 0.49 or g_raw > 1.01:
                g0 = g1 = g_raw
                wg = 0.0
            else:
                g0, g1, wg = _grip_bracket(g_raw)
            wd = 0.0 if d_raw <= 1e-5 else 1.0 if d_raw >= 1.0 - 1e-5 else (math.sqrt(0.55 + 0.45 * d_raw) - sqrt_d0) * inv_span_d
            w_fast = wd if wd in (0., 1.) else 1.0 - (1.0 - d_raw) ** fast_exponent
            wd_delta = w_fast - wd

            i00 = _idx_for_head((hd[0], hd[1], 0.0, hd[3], hd[4], hd[5], g0))
            i01 = i00 if g1 == g0 else _idx_for_head((hd[0], hd[1], 0.0, hd[3], hd[4], hd[5], g1))
            i10 = i00 if wd == 0.0 else _idx_for_head((hd[0], hd[1], 1.0, hd[3], hd[4], hd[5], g0))
            i11 = i10 if g1 == g0 else (i01 if wd == 0.0 else _idx_for_head((hd[0], hd[1], 1.0, hd[3], hd[4], hd[5], g1)))
            if wd == 1.0:
                i00, i01 = i10, i11

            w00 = (1.0 - wd) * (1.0 - wg)
            w01 = (1.0 - wd) * wg
            w10 = wd * (1.0 - wg)
            w11 = wd * wg
            block_blend[bi].append((i00, i01, i10, i11, w00, w01, w10, w11, wd_delta, wg))

    def solve_main(keys, headers, *, sample=False):
        controls = vp_controller_options(
            main_grid, car_profile, downforce_level, barometric_pressure, keys, headers,
            curves, turns, aiac_source, xmode_source, maintrack_spline_pts, contact=contact, drive_car=main_car)
        if native:
            controls.update(VPP.main_options(main_car, downforce_level, headers, main_weight))
        if comparison is not None:
            controls.update(comparison.options(car_profile, downforce_level, headers, sample=sample))
        speeds, _ = solve_vp_main_batch(
            drive_grid, main_car, downforce_level, keys, barometric_pressure=barometric_pressure,
            xmode_source=xmode_source, closed=True, maintrack_spline_pts=maintrack_spline_pts, **controls)
        return speeds, controls

    v_main_u, controller = solve_main(unique_keys, anchor_headers)
    if comparison is not None and comparison.sample_mass_kg is not None:
        # Keep the contact pilots, interpolation roster and both clock tables unchanged.
        hd = (0, 1., 1., 0, 0, float(comparison.sample_mass_kg), 1.)
        solve_main([_head_to_phys_key(hd, main_car)], [hd], sample=True)

    # Conservative interval-vertex cap on Block 1 (`pit_1`) matching `_pit_cap_grid` in `race_ai_presets.py`
    pit_stations = np.arange(n_pit, dtype=float) * VD.STEP_M
    lim_intervals, lim_vertices, (start_m, end_m) = VPT.pit_cap_grid(
        pit_poly_len, n_pit, (a_lim, b_lim))
    pit_cap_arr = np.full(n_pit, float(VD.SPEED_LUT_MAX_MPS), dtype=float)
    pit_cap_arr[lim_vertices] = float(pit_speed_limit_mps) * (1.0 - 1e-6)

    # Pit keeps its own force balance and takes only the junction speeds from Main.
    pit_keys = [_head_to_phys_key(h, car_profile) for h in anchor_headers] if native else unique_keys
    v_pit_u, _ = solve_qss_3d_batch(
        pit_grid,
        car_profile,
        downforce_level,
        pit_keys,
        barometric_pressure=barometric_pressure,
        xmode_source=None,
        closed=False,
        v_entry=v_main_u[:, pit_in_idx],
        v_exit=v_main_u[:, pit_out_idx],
        speed_cap_mps=pit_cap_arr,
    )

    def _blend_and_integrate_fp32(
        v_basis: np.ndarray,
        ds_seg: np.ndarray,
        blend_rows: Sequence[tuple[int, int, int, int, float, float, float, float, float, float]],
        cap_vec: np.ndarray | None = None,
        fast_mask: np.ndarray | None = None,
        query_axis=None,
    ) -> np.ndarray:
        m_rows = len(blend_rows)
        n_out = len(query_axis[1]) if query_axis is not None else v_basis.shape[1]
        rows = np.empty((m_rows, n_out), dtype=np.float32)
        vb32 = v_basis.astype(np.float32)
        blend = np.asarray(blend_rows)
        # Reuse the same compact working set for blending and integration.
        # Each row is independent. The cumulative sum remains float64 along
        # the entire station axis, including the final seam span.
        for start in range(0, m_rows, 64):
            block = slice(start, start + 64)
            times = _integrate_rows(vb32, ds_seg, blend[block], cap_vec, fast_mask)
            rows[block] = times if query_axis is None else sample_vp_rows(times, *query_axis)
        return rows

    def _integrate_rows(vb32, ds_seg, b_arr, cap_vec, fast_mask):
        i00 = b_arr[:, 0].astype(np.intp)
        i01 = b_arr[:, 1].astype(np.intp)
        i10 = b_arr[:, 2].astype(np.intp)
        i11 = b_arr[:, 3].astype(np.intp)
        if fast_mask is not None:
            wd = (b_arr[:, 6:7] + b_arr[:, 7:8]).astype(np.float32)
            wd_delta = b_arr[:, 8:9].astype(np.float32)
            wg = b_arr[:, 9:10].astype(np.float32)
            v_full = vb32[i00]
            tmp = vb32[i01]
            tmp -= v_full
            tmp *= wg
            v_full += tmp
            v1 = vb32[i10]
            np.take(vb32, i11, axis=0, out=tmp, mode='clip')
            tmp -= v1
            tmp *= wg
            v1 += tmp
            v1 -= v_full
            np.multiply(wd_delta, fast_mask[None, :], out=tmp)
            tmp += wd
            v1 *= tmp
            v_full += v1
        else:
            w00 = b_arr[:, 4:5].astype(np.float32)
            w01 = b_arr[:, 5:6].astype(np.float32)
            w10 = b_arr[:, 6:7].astype(np.float32)
            w11 = b_arr[:, 7:8].astype(np.float32)
            v_full = vb32[i00]
            v_full *= w00
            tmp = vb32[i01]
            tmp *= w01
            v_full += tmp
            np.take(vb32, i10, axis=0, out=tmp, mode='clip')
            tmp *= w10
            v_full += tmp
            np.take(vb32, i11, axis=0, out=tmp, mode='clip')
            tmp *= w11
            v_full += tmp
        if cap_vec is not None:
            np.minimum(v_full, cap_vec.astype(np.float32)[None, :], out=v_full)
        v_mid32 = tmp[:, :-1]
        np.add(v_full[:, :-1], v_full[:, 1:], out=v_mid32)
        v_mid32 *= np.float32(0.5)
        np.maximum(v_mid32, np.float32(0.5), out=v_mid32)
        dt = ds_seg[None, :] / v_mid32
        t32 = v_full
        t32[:, 0] = np.float32(0.0)
        t32[:, 1:] = np.cumsum(dt, axis=1, out=dt)
        if np.any(t32[:, 1:] <= t32[:, :-1]):
            for j in range(1, t32.shape[1]):
                bad = t32[:, j] <= t32[:, j - 1]
                t32[bad, j] = np.nextafter(t32[bad, j - 1], np.float32(np.inf))
        return t32

    main_stations = np.asarray(main_grid['stations_m'], dtype=float)
    fast_mask = None if native else _vp_fast_mask(main_grid, car_profile.package, turns, contact=contact)
    if main_queries[-1] > main_stations[-1]:
        main_stations = np.r_[main_stations, main_grid['length_m']]
        v_main_u = np.column_stack((v_main_u, v_main_u[:, 0]))
        fast_mask = None if fast_mask is None else np.r_[fast_mask, fast_mask[0]]
    ds_main = np.diff(main_stations)
    ds_pit = np.diff(np.asarray(pit_grid['stations_m'], dtype=float))
    t_main_32 = _blend_and_integrate_fp32(
        v_main_u, ds_main, block_blend[0], fast_mask=fast_mask, query_axis=(main_stations, main_queries),
    )
    t_pit_32 = _blend_and_integrate_fp32(v_pit_u, ds_pit, block_blend[1], cap_vec=pit_cap_arr)

    blocks_out = [
        (norm_roster[0][0], norm_roster[0][1], [(hd, t_main_32[r_idx]) for r_idx, hd in enumerate(norm_roster[0][2])]),
        (norm_roster[1][0], norm_roster[1][1], [(hd, t_pit_32[r_idx]) for r_idx, hd in enumerate(norm_roster[1][2])]),
    ]
    if out_path is not None:
        VPT.write(str(out_path), blocks_out)

    # Reference dry race lap time (`tyre=0, eff=1.0, diff=1.0, ers=0, grip=1.0` near base mass)
    dry_laps = [
        float(t[-1])
        for hd, t in blocks_out[0][2]
        if hd[0] == 0 and abs(hd[1] - 1.0) < 0.05 and abs(hd[2] - 1.0) < 1e-3 and hd[4] == 0 and abs(hd[6] - 1.0) < 1e-3
    ]
    rep_lap = float(np.median(dry_laps)) if dry_laps else (float(blocks_out[0][2][0][1][-1]) if blocks_out[0][2] else 0.0)
    pit_laps = [
        float(t[-1])
        for hd, t in blocks_out[1][2]
        if hd[0] == 0 and abs(hd[1] - 1.0) < 0.05 and abs(hd[2] - 1.0) < 1e-3 and hd[4] == 0 and abs(hd[6] - 1.0) < 1e-3
    ]
    rep_pit = float(np.median(pit_laps)) if pit_laps else (float(blocks_out[1][2][0][1][-1]) if blocks_out[1][2] else 0.0)

    report = dict(
        method='zero-donor-3d-qss-vptimes/1',
        table_source='synthesized',
        header_source='reference' if roster_blocks is not None else 'generated',
        stations=dict(main=main_axis, pit_1=dict(
            axis='trackspace-pit_1', lookup_step_m=VD.STEP_M, samples=n_pit,
            length_m=pit_poly_len, last_station_m=float(pit_stations[-1]),
            limiter_start_m=start_m, limiter_end_m=end_m,
            limiter_intervals=int(np.count_nonzero(lim_intervals)))),
        package=car_profile.package,
        car=car_profile.car,
        downforce_level=downforce_level,
        barometric_pressure=float(barometric_pressure),
        unique_physical_states=len(unique_keys),
        main_model='native-vtf' if native else 'class-envelope',
        vp_main_pressure=vp_pressure(car_profile, barometric_pressure),
        loaded_turns=[turn.summary(main_grid) for turn in turns],
        contact_turns=contact.summary(main_grid) if contact else [],
        approach_stations=(int(controller['drive_limit'].mask.sum()) if controller['drive_limit'] else 0),
        deploy_check=controller['budget_report'],
        harvest_limits=ER.harvest_limits(car_profile),
        emitted_rows=[len(blocks_out[0][2]), len(blocks_out[1][2])],
        expected_samples=[len(main_queries), n_pit],
        estimated_gate_bank_weight=VD.gate_bank_weight(main_grid, main_car),
        surface_geometry={'main': VD.surface_grid_summary(main_grid), 'pit_1': VD.surface_grid_summary(pit_grid)},
        pit_length_m=pit_poly_len,
        pit_limiter_arc_fraction=(a_lim, b_lim),
        pit_speed_limit_mps=float(pit_speed_limit_mps),
        target_lap_s=rep_lap,
        target_pit_s=rep_pit,
    )
    if comparison is not None:
        report['comparison'] = dict(name=comparison.name, tyre_work=controller.get('work_report'))
    return blocks_out, report
