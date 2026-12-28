"""3D Clothoid Minimum-Time Direct-Collocation Racing-Line OCP Solver for F1 25.

Four-stage optimal control with guarded fallback.
  - Stage 0: Two-zone lateral corridor (zero-penalty asphalt + hard limit/kerb/wall/fold-over)
    and periodic C^3 coordinate-free 3D FLU Darboux reference ribbon (e_t, e_n, e_m) with exact
    (Omega_x, Omega_y, Omega_z) and gravity (g_t, g_n, g_m). Corridor bounds are measured strictly
    against raw immutable world boundary polylines (zero Taubin apex slicing).
  - Stage 1: Curvature-adaptive spatial mesh with exact nodes at pinned pit fork/join
    gates, convex corridor-feasible minimum-curvature + geodesic-straight QP (no out-of-corridor
    box clipping), and periodic 2-pass 3D forward-backward QSS velocity profile.
  - Stage 2A & 2B (CasADi 3.8.2 + IPOPT): Direct orthogonal collocation (Gauss-Radau IIA d=2)
    in spatial arc length s with clothoid state [n, chi, v, kappa], controls [u_kappa, a_drv,
    a_brk], two-zone kerb slacks [sigma_L, sigma_R], O(1) variable/objective scaling, full 3D
    Darboux crest/compression/banking physics, load-sensitive tire grip with kerb attenuation,
    asymmetric 4-wheel aero braking vs RWD traction + VTF power curve, smooth C^inf friction
    superellipses (p=2.0 -> p_d=1.65, p_b=1.85 via primal+dual warm-start), and speed-weighted
    singular-arc regularization.
  - Guarded deterministic fallback (never silent): Kapania-Subosits-Gerdes (2016) 3D sequential
    two-step convex optimizer when CasADi/IPOPT is unavailable or fails to converge.
  - Exact continuous collocation polynomial evaluation onto discrete gates (no destructive
    post-smoothing or Nyquist BuildGraph checkerboard polishing).
"""
from __future__ import annotations

import copy
import dataclasses
import math
import time
import xml.etree.ElementTree as ET
from typing import Mapping, Sequence

import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.optimize import minimize
from scipy.sparse import csc_matrix, csr_matrix, diags, eye as speye
from scipy.sparse.linalg import spsolve

from . import line_metrics as ALM
from . import dynamics as VD
from . import track_surface_grid as TS
from . import native_ai_curve as NC

from ...core.optimization import (
    _OcpVehicleModel, FOLD_EPS, RADAU_SPEED_SCALE, RADAU_INITIAL_TOL, _build_adaptive_mesh,
    _mesh_diff_operators, _solve_convex_path_qp, _straight_core_profile, _straight_geodesic_targets,
    _path_kinematics_from_n, _section_roll, _solve_3d_qss_on_mesh, _eval_poly_sx,
    _instant_cut_bound, _radau_power_model, _radau_vehicle_problem, _gate_hermite_rows,
    _joint_radau_problem, _solve_casadi_radau_ocp, _solve_fallback_2step_3d, _eval_radau_poly_dense,
)


from ...core.qss import GRAVITY, FZ_REF_N, ROLLING_RESISTANCE_COEFF

DEFAULT_MAX_KERB_ENCROACH_M = 0.40


DEFAULT_CLASS_WEIGHTS: dict[str, float] = {
    'f1_2025_vehicle_package': 0.45,
    'f1_2026_vehicle_package': 0.35,
    'f2_2025_vehicle_package': 0.20,
}


def has_casadi() -> bool:
    """Return True if CasADi with IPOPT is importable in the active Python environment."""
    try:
        from ...core.solver_runtime import ipopt
        ipopt()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Public dataclasses (backward-compatible + rich diagnostics)
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class CorridorBounds3D:
    lo_alpha: np.ndarray
    hi_alpha: np.ndarray
    kerb_allow_left_m: np.ndarray
    kerb_allow_right_m: np.ndarray
    protected_mask: np.ndarray
    surface_up_xyz: np.ndarray
    banking_sin: np.ndarray
    asph_lo_alpha: np.ndarray | None = None
    asph_hi_alpha: np.ndarray | None = None
    unpinned_lo_alpha: np.ndarray | None = None
    unpinned_hi_alpha: np.ndarray | None = None
    unpinned_asph_lo_alpha: np.ndarray | None = None
    unpinned_asph_hi_alpha: np.ndarray | None = None
    fold_margin_min: float | None = 1.0
    corridor_width_median_m: float = 0.0
    native_lo_alpha: np.ndarray | None = None
    native_hi_alpha: np.ndarray | None = None
    authored_mask: np.ndarray | None = None  # gates whose input offset (zero) is a proven centre position


@dataclasses.dataclass
class OcpTrajectoryResult:
    alpha_m: np.ndarray
    points_3d: np.ndarray
    surface_normals_3d: np.ndarray
    corridor: CorridorBounds3D
    backend_used: str
    converged: bool
    fell_back_to_warmstart: bool
    solve_time_s: float
    iterations: int
    solver_status: str
    jump_before_p95_pct: float
    jump_after_p95_pct: float
    jump_after_median_pct: float
    class_lap_times_before_s: dict[str, float]
    class_lap_times_after_s: dict[str, float]
    weighted_lap_before_s: float
    weighted_lap_after_s: float
    downforce_level: str
    refined_downforce_level: str | None = None
    solver_tier: str = 'casadi_stage2b'
    ipopt_status: str = ''
    lap_time_qss_s: float = 0.0
    lap_time_min_curv_qss_s: float = 0.0
    lap_time_vs_min_curv_s: float = 0.0
    gate_normals_3d: np.ndarray | None = None
    speed_profile_mps: np.ndarray | None = None
    curvature_profile_inv_m: np.ndarray | None = None
    kerb_slack_left_m: np.ndarray | None = None
    kerb_slack_right_m: np.ndarray | None = None
    min_gz_g: float = 1.0
    min_fold_factor: float | None = 1.0
    metrics: dict = dataclasses.field(default_factory=dict)


OCPResult = OcpTrajectoryResult


# ---------------------------------------------------------------------------
# BuildGraph helpers & backward-compatible utilities
# ---------------------------------------------------------------------------
def buildgraph_gate_curvatures(points_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return exact one-sided BuildGraph planar curvatures (k_plus, k_minus) at closed route gates."""
    pts = np.asarray(points_3d, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 4:
        raise ValueError('Closed 3D BuildGraph route requires at least 4 XYZ points.')
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-9:
        pts = pts[:-1]
    wrapped = np.vstack([pts[-1:], pts, pts[:2]])
    coeff = NC.coefficients(wrapped)
    n = len(coeff)
    z0 = np.zeros(n, dtype=float)
    z1 = np.ones(n, dtype=float)
    d10 = NC.evaluate(coeff, z0, 1)
    d20 = NC.evaluate(coeff, z0, 2)
    d11 = NC.evaluate(coeff, z1, 1)
    d21 = NC.evaluate(coeff, z1, 2)
    s0 = np.maximum(np.hypot(d10[:, 0], d10[:, 2]), 1e-9)
    s1 = np.maximum(np.hypot(d11[:, 0], d11[:, 2]), 1e-9)
    k_plus = (d10[:, 0] * d20[:, 2] - d10[:, 2] * d20[:, 0]) / (s0 ** 3)
    k_minus = np.roll((d11[:, 0] * d21[:, 2] - d11[:, 2] * d21[:, 0]) / (s1 ** 3), 1)
    return k_plus, k_minus


def buildgraph_gate_jump_metrics(
    points_3d: np.ndarray,
    *,
    min_curvature: float = 1.0 / 190.0,
    protected_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute EXP-06 relative BuildGraph C^1 knot curvature-magnitude jump across interior corner gates."""
    audit = ALM.evaluate_buildgraph_audit(
        points_3d, protected_mask=protected_mask, min_curvature=min_curvature
    )
    return {
        'median_pct': float(audit['bgj190_p50_pct']),
        'p95_pct': float(audit['bgj190_p95_pct']),
        'max_pct': float(audit['bgj190_max_pct']),
        'active_gates': int(audit['active_corner_gates']),
    }


def polish_buildgraph_jumps(
    C0: np.ndarray,
    N0: np.ndarray,
    alpha0: np.ndarray,
    lo_a: np.ndarray,
    hi_a: np.ndarray,
    prot_mask: np.ndarray,
    *,
    max_delta: float = 0.50,
    passes: int = 8,
    reg: float = 0.135,
) -> np.ndarray:
    """Deprecated safe non-destructive helper (corridor clip + pin only).

    The former Gauss-Newton loop over (k_plus - k_minus) / max(|kp|, |km|, 0.004) injected
    Nyquist (-1)^i checkerboard oscillations into straights and is permanently removed.
    """
    _ = (C0, N0, max_delta, passes, reg)
    a = np.clip(np.asarray(alpha0, dtype=float).copy(), np.asarray(lo_a, dtype=float), np.asarray(hi_a, dtype=float))
    if prot_mask is not None:
        a[np.asarray(prot_mask, dtype=bool)] = 0.0
    return a


def protected_fork_join_mask(
    root: ET.Element,
    main_ids: Sequence[int] | None = None,
    *,
    stencil_radius: int = 1,
) -> np.ndarray:
    """Return boolean mask pinning +-stencil_radius main-route gates around pit fork and join.

    Default stencil_radius=1 pins only the exact pit fork/join cubic stencil gates without freezing
    nearby corners. Callers may explicitly pass a larger radius if desired.
    """
    routes = root.find('routes')
    if routes is None:
        return np.zeros(0 if main_ids is None else len(main_ids), dtype=bool)
    main = next((r for r in routes if r.get('type') == 'track'), None)
    if main is None:
        return np.zeros(0 if main_ids is None else len(main_ids), dtype=bool)
    links = {int(e.get('id')): e for e in root.find('links')}
    if main_ids is None:
        main_ids = [
            int(links[i].get('to_gate'))
            for i in range(int(main.get('from_link')), int(main.get('to_link')) + 1)
        ]
    n = len(main_ids)
    mask = np.zeros(n, dtype=bool)
    pits = [r for r in routes if r.get('type') == 'pit']
    if not pits or n == 0:
        return mask
    id_to_idx = {int(gid): idx for idx, gid in enumerate(main_ids)}
    rad = max(0, int(stencil_radius))
    for pit in pits:
        pedges = [links[i] for i in range(int(pit.get('from_link')), int(pit.get('to_link')) + 1)]
        if not pedges:
            continue
        fork_g = int(pedges[0].get('from_gate'))
        join_g = int(pedges[-1].get('to_gate'))
        if rad == 1:
            # Exact line_pit_scope stencil: fork_prev, fork, join, join_next
            if fork_g in id_to_idx:
                ci = id_to_idx[fork_g]
                mask[ci] = True
                mask[(ci - 1) % n] = True
            if join_g in id_to_idx:
                ci = id_to_idx[join_g]
                mask[ci] = True
                mask[(ci + 1) % n] = True
        else:
            for anchor_g in (fork_g, join_g):
                if anchor_g in id_to_idx:
                    ci = id_to_idx[anchor_g]
                    for d in range(-rad, rad + 1):
                        mask[(ci + d) % n] = True
    return mask


# ---------------------------------------------------------------------------
# Vehicle profiles & physics adapter
# ---------------------------------------------------------------------------
def _synthetic_default_profile(package: str) -> VD.CarAeroChassisProfile:
    """Fallback physical profile when no external VTF directory is supplied."""
    pkg = str(package).lower()
    revs = np.linspace(4000.0, 12500.0, 18)
    if 'f2' in pkg:
        p_w = 462000.0 * (1.0 - 0.35 * ((revs - 10600.0) / 6500.0) ** 2)
        ice = np.c_[revs, p_w]
        return VD.CarAeroChassisProfile(
            package=package, car='f2_car', year=2025, tyre_physics_group='f2_2025', vtf_source='synthetic fallback',
            base_mass_kg=785.0, fuel_capacity_kg=105.0,
            body_drag_min=0.56, body_drag_max=0.68,
            front_lift_mult=1.0, rear_lift_mult=1.0,
            body_cl_front_base=0.38, body_cl_rear_base=0.58,
            fw_col=(0.45, 0.0085, 0.0008), fw_cod=(0.08, 0.0018, 0.0003),
            rw_col=(0.62, 0.0105, 0.0010), rw_cod=(0.14, 0.0032, 0.0005),
            wing_front_force_open=1.0, wing_front_drag_open=1.0,
            wing_rear_force_open=0.68, wing_rear_drag_open=0.72,
            num_front_wing_settings=51, num_rear_wing_settings=51,
            ice_power_spline=ice, peak_ice_power_w=462000.0,
            final_drive=3.65, gear_ratios=(3.10, 2.35, 1.88, 1.54, 1.30, 1.12),
            ers_modes={}, speed_deploy_spline=None, speed_override_spline=None,
            q_aero=0.74, q_drag=0.70, mu_lat0=1.81, mu_drv0=1.56, mu_brk0=2.02,
            k_load=0.080, eta_trans=0.91, eta_brake=0.80, wheelbase_k=1.45,
        )
    is_2026 = '2026' in pkg
    p_ice = (430000.0 if is_2026 else 575000.0) * (1.0 - 0.28 * ((revs - 11000.0) / 7000.0) ** 2)
    p_ers = 350000.0 if is_2026 else 120000.0
    spd_dep = np.array([[0.0, 1.0], [80.0, 1.0], [95.0, 0.55 if is_2026 else 0.95], [115.0, 0.15 if is_2026 else 0.90]])
    return VD.CarAeroChassisProfile(
        package=package, car='mercedes', year=2026 if is_2026 else 2025, vtf_source='synthetic fallback',
        tyre_physics_group='f1_2026' if is_2026 else 'f1_2025',
        base_mass_kg=772.0 if is_2026 else 800.0, fuel_capacity_kg=100.0 if is_2026 else 110.0,
        body_drag_min=0.52 if is_2026 else 0.62, body_drag_max=0.66 if is_2026 else 0.78,
        front_lift_mult=1.0, rear_lift_mult=1.0,
        body_cl_front_base=0.62 if is_2026 else 0.82, body_cl_rear_base=0.95 if is_2026 else 1.15,
        fw_col=(0.55, 0.011, 0.0010), fw_cod=(0.09, 0.0022, 0.0004),
        rw_col=(0.78, 0.014, 0.0012), rw_cod=(0.18, 0.0040, 0.0006),
        wing_front_force_open=0.55 if is_2026 else 1.0, wing_front_drag_open=0.60 if is_2026 else 1.0,
        wing_rear_force_open=0.52 if is_2026 else 0.65, wing_rear_drag_open=0.55 if is_2026 else 0.68,
        num_front_wing_settings=51, num_rear_wing_settings=51,
        ice_power_spline=np.c_[revs, p_ice], peak_ice_power_w=float(np.max(p_ice)),
        final_drive=3.80, gear_ratios=(3.25, 2.52, 2.04, 1.70, 1.45, 1.26, 1.11, 0.99),
        ers_modes={0: {'max_power_w': 0.0}, 1: {'max_power_w': p_ers}, 3: {'max_power_w': p_ers}},
        speed_deploy_spline=spd_dep, speed_override_spline=spd_dep,
        q_aero=0.78 if is_2026 else 0.92, q_drag=0.76 if is_2026 else 0.74,
        mu_lat0=1.835 if is_2026 else 1.74, mu_drv0=1.65 if is_2026 else 1.64,
        mu_brk0=2.22 if is_2026 else 2.24, k_load=0.080 if is_2026 else 0.060,
        eta_trans=0.95, eta_brake=0.82, wheelbase_k=2.22 if is_2026 else 2.85,
    )


def default_representative_ensemble(
    peloton: Mapping[str, Sequence[VD.CarAeroChassisProfile]] | None = None,
) -> list[tuple[float, VD.CarAeroChassisProfile]]:
    """Use synthetic profiles for absent groups only in low-level diagnostics.

    Build weighted 3-category ensemble (F1 2025 leader/backmarker + F1 2026 + F2, 0.45 / 0.35 / 0.20)."""
    pel = dict(peloton or {})
    out: list[tuple[float, VD.CarAeroChassisProfile]] = []

    roster, _ = VD._race_roster(pel, use_provided_roster=False)
    f1_25 = roster['F1_2025']
    if len(f1_25) >= 2:
        ranked_25 = sorted(f1_25, key=lambda c: float(c.aero_coefficients('medium')[0]), reverse=True)
        out.append((0.25, ranked_25[0]))
        out.append((0.20, ranked_25[-1]))
    elif len(f1_25) == 1:
        out.append((0.45, f1_25[0]))
    else:
        out.append((0.45, _synthetic_default_profile('f1_2025_vehicle_package')))

    f1_26 = roster['F1_2026']
    if f1_26:
        ranked_26 = sorted(f1_26, key=lambda c: float(c.aero_coefficients('medium')[0]), reverse=True)
        out.append((0.35, ranked_26[len(ranked_26) // 2]))
    else:
        out.append((0.35, _synthetic_default_profile('f1_2026_vehicle_package')))

    f2_25 = roster['F2'] or list(pel.get('f2_2026_vehicle_package') or ())
    if f2_25:
        out.append((0.20, f2_25[0]))
    else:
        out.append((0.20, _synthetic_default_profile('f2_2025_vehicle_package')))

    w_sum = sum(w for w, _ in out)
    return [(w / w_sum, prof) for w, prof in out]


def _build_vehicle_model(
    car_params: VD.CarAeroChassisProfile | Mapping[str, float] | None,
    ensemble: Sequence[tuple[float, VD.CarAeroChassisProfile]],
    *,
    wing_setup: str,
    barometric_pressure: float,
    fuel_kg: float,
) -> _OcpVehicleModel:
    """Construct a physical model for one representative VTF profile."""
    bp = float(barometric_pressure)
    if isinstance(car_params, VD.CarAeroChassisProfile):
        prof = car_params
    elif isinstance(car_params, Mapping):
        base_prof = next((p for _, p in ensemble if 'f1_2025' in p.package), ensemble[0][1])
        m = float(car_params.get('mass_kg', base_prof.base_mass_kg + fuel_kg))
        cl, cd = map(float, base_prof.aero_coefficients(wing_setup))
        qa_cl = float(car_params.get('qa_cl', base_prof.q_aero * bp * cl))
        qd_cd = float(car_params.get('qd_cd', base_prof.q_drag * bp * cd))
        if 'cl_a' in car_params:
            qa_cl = 0.5 * 1.225 * bp * float(car_params['cl_a'])
        if 'cd_a' in car_params:
            qd_cd = 0.5 * 1.225 * bp * float(car_params['cd_a'])
        p_peak = float(car_params.get('peak_power_w', 735000.0))
        p_lut = np.full(VD.SPEED_LUT_MAX_MPS + 2, p_peak, dtype=float)
        v_grid = np.linspace(12.0, 105.0, 48)
        u_grid = (v_grid - 55.0) / 45.0
        p_poly = np.polyfit(u_grid, np.full_like(v_grid, p_peak), 3)
        return _OcpVehicleModel(
            mass_kg=m,
            qa_cl=qa_cl,
            qd_cd=qd_cd,
            mu_lat0=float(car_params.get('mu_lat0', base_prof.mu_lat0)),
            mu_drv0=float(car_params.get('mu_drv0', base_prof.mu_drv0)),
            mu_brk_eff=float(car_params.get('mu_brk_eff', base_prof.eta_brake * base_prof.mu_brk0)),
            k_load=float(car_params.get('k_load', base_prof.k_load)),
            wheelbase_k=float(car_params.get('wheelbase_k', base_prof.wheelbase_k)),
            eta_trans=float(car_params.get('eta_trans', base_prof.eta_trans)),
            a_brk_mech_max=float(car_params.get('a_brk_mech_max', base_prof.max_mechanical_brake_force_n() / m)),
            p_poly_coeffs=p_poly,
            p_lut=p_lut,
            delta_mu_kerb=float(car_params.get('delta_mu_kerb', 0.015)),
        )
    else:
        prof = next((p for _, p in ensemble if 'f1_2025' in p.package), ensemble[0][1])

    m = float(prof.base_mass_kg + fuel_kg)
    cl, cd = map(float, prof.aero_coefficients(wing_setup))
    qa_cl = float(prof.q_aero * bp * cl)
    qd_cd = float(prof.q_drag * bp * cd)
    p_lut = np.asarray(prof.drive_lut(ers_mode=1 if prof.has_ers else 0), dtype=float)
    limiter = prof.limiter_speeds_mps()
    cut_node, _, cut_slope, cut_right = prof.ice_cut_cell()
    cut_ice = float(prof.drive_lut(ers_mode=0)[cut_node]) if cut_node >= 0 else 0.
    # Fitting the discontinuity at redline would bias the entire power band.
    # Apply the throttle envelope separately in the symbolic constraint.
    fit_stop = 105.0
    if limiter:
        # Last grid point strictly below onset, even for an instant cut.
        fit_stop = min(fit_stop, (math.ceil(limiter[0] * VD.DRIVE_STEPS_PER_MPS) - 1) / VD.DRIVE_STEPS_PER_MPS)
        if fit_stop <= 0.0:
            raise ValueError('Engine cutoff below OCP power grid resolution')
    v_grid = np.linspace(min(12.0, 0.5 * fit_stop), fit_stop, 94)
    p_vals = np.interp(v_grid * VD.DRIVE_STEPS_PER_MPS, np.arange(len(p_lut), dtype=float), p_lut)
    u_grid = (v_grid - 55.0) / 45.0
    p_poly = np.polyfit(u_grid, p_vals, 4)

    return _OcpVehicleModel(
        mass_kg=m,
        qa_cl=qa_cl,
        qd_cd=qd_cd,
        mu_lat0=float(prof.mu_lat0),
        mu_drv0=float(prof.mu_drv0),
        mu_brk_eff=float(prof.eta_brake * prof.mu_brk0),
        k_load=float(prof.k_load),
        wheelbase_k=float(prof.wheelbase_k),
        eta_trans=float(prof.eta_trans),
        a_brk_mech_max=float(prof.max_mechanical_brake_force_n() / m),
        p_poly_coeffs=p_poly,
        p_lut=p_lut,
        power_steps_per_mps=VD.DRIVE_STEPS_PER_MPS,
        limiter_speeds_mps=limiter,
        cut_node=cut_node, cut_slope=cut_slope, cut_right_w=cut_right, cut_ice_w=cut_ice,
        has_ers=prof.has_ers,
    )


# ---------------------------------------------------------------------------
# Stage 0: Safe Two-Zone Corridor & Coordinate-Free 3D Darboux Ribbon
# ---------------------------------------------------------------------------
def _estimate_up_normals(points_3d: np.ndarray, normals_3d: np.ndarray) -> np.ndarray:
    fwd = np.roll(points_3d, -1, axis=0) - np.roll(points_3d, 1, axis=0)
    t = fwd / np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-9)
    # Right-hand F1 normal n_F1 = t x up -> up = n_F1 x t
    up = np.cross(normals_3d, t)
    un = np.linalg.norm(up, axis=1, keepdims=True)
    bad = un[:, 0] < 1e-6
    up = np.divide(up, np.maximum(un, 1e-9))
    up[bad] = np.array([0.0, 1.0, 0.0])
    return np.where(up[:, 1:2] < 0.0, -up, up)


def _despike_isolated_glitches(arr: np.ndarray, *, max_jump_m: float = 2.5) -> np.ndarray:
    """Filter ONLY isolated single-gate NaN/inf/raycast glitch spikes without shrinking wide corners."""
    x = np.asarray(arr, dtype=float).copy()
    n = len(x)
    if n < 5:
        return x
    bad = ~np.isfinite(x)
    if np.any(bad):
        good = np.flatnonzero(~bad)
        if len(good) >= 2:
            idx = np.arange(n, dtype=float)
            x = np.interp(idx, good.astype(float), x[good], period=float(n))
        else:
            x[:] = 0.0
    prev_v = np.roll(x, 1)
    next_v = np.roll(x, -1)
    hi_env = np.maximum(prev_v, next_v)
    lo_env = np.minimum(prev_v, next_v)
    # Single-gate outward spike exceeding both immediate neighbors by > max_jump_m
    spike_hi = x > hi_env + float(max_jump_m)
    spike_lo = x < lo_env - float(max_jump_m)
    if np.any(spike_hi | spike_lo):
        mid_nb = 0.5 * (prev_v + next_v)
        x = np.where(spike_hi | spike_lo, mid_nb, x)
    return x


def _native_gate_bounds(lo, hi, measured, protected, *, trust_m=.08, authored=None):
    """Separate cubic controls from the additional padded straight-chord test.

    Stay inside the measured band, including its wall clearance and original
    W/R/T. Only the direct Main solver has dense cubic, body and volume checks
    on the resulting spline. Its search near the input can therefore use a
    small trust interval even if the padded chord cut across the verge.
    """
    if measured is None:
        return None, None
    left, right = measured
    low = np.maximum(left, np.minimum(lo, -trust_m))
    high = np.minimum(right, np.maximum(hi, trust_m))
    if authored is not None:
        # The shipped line may cross the measured band by a few centimetres at
        # an apex while it stays inside its own limits. Let such a gate return
        # to the band. The transfer refuses every changed cubic that does not.
        back = authored & (low <= high)
        low = np.where(back, np.minimum(low, 0.), low)
        high = np.where(back, np.maximum(high, 0.), high)
    # A missing/invalid interval or an unsafe authored control is a repair,
    # never permission for pace optimisation to move it to the nearest edge.
    fixed = protected | ~(np.isfinite(low) & np.isfinite(high) & (low <= 0.) & (high >= 0.))
    return np.where(fixed, 0., low), np.where(fixed, 0., high)


def _authored_line_inside_limits(lanes, protected, half_width, *, tolerance=.03):
    """Gates where the input line itself is a proven path for the car centre.

    EA lines keep the centre one half width inside racing_limit and cross the
    white line at apexes by up to 0.4 m. A TRN probe that rejects such a point
    describes the probe, not the road. Pinned fork/join gates stay on the input
    line in any case, so a corridor without it only forces a kink there. The
    transfer still audits the delivered line, including every contact kept here.
    """
    keep = np.ones(len(protected), dtype=bool)
    _, racing, track = lanes
    for pair in (racing, track):
        if pair is not None:
            keep &= (-pair[0] >= half_width-tolerance) & (pair[1] >= half_width-tolerance)
    return (keep if racing is not None else np.zeros_like(keep)) | protected


def compute_trn_safe_corridor(
    points_3d: np.ndarray,
    normals_3d: np.ndarray,
    left_widths: np.ndarray,
    right_widths: np.ndarray,
    *,
    white_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    racing_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    track_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    runoff_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    trn_source=None,
    trn_sampler=None,
    car_half_width_m: float = 1.00,
    white_margin_m: float = 0.05,
    limit_margin_m: float = 0.02,
    wall_margin_m: float = 0.35,
    edge_buffer_m: float | None = None,
    max_kerb_encroach_m: float = DEFAULT_MAX_KERB_ENCROACH_M,
    max_kerb_step_m: float = 0.04,
    max_kerb_angle_deg: float = 8.0,
    protected_mask: np.ndarray | None = None,
    despike: bool = True,
    native_signed: bool = False,
    racing_line_input: bool = False,
) -> CorridorBounds3D:
    """Compute exact two-zone lateral corridor [asph_lo..asph_hi] inside [lo_alpha..hi_alpha].

    All bounds are signed F1 25 offsets along right-pointing `normals_3d` (left < 0 < right).
    Never double-insets `racing_limit`, never slices wide corners via median clamping, and
    verifies flat contiguous kerbs vs runoff/walls/OFF against TRN whenever `trn_source` is available.
    """
    _ = runoff_lim_lr
    pts = np.asarray(points_3d, dtype=float)
    nrm = np.asarray(normals_3d, dtype=float)
    n = len(pts)
    nxz = nrm[:, [0, 2]]
    nxz_norm = np.maximum(np.linalg.norm(nxz, axis=1, keepdims=True), 1e-9)
    rxz = nxz / nxz_norm

    wl = np.abs(np.asarray(left_widths, dtype=float)).copy()
    wr = np.abs(np.asarray(right_widths, dtype=float)).copy()
    if despike:
        wl = np.maximum(_despike_isolated_glitches(wl), 0.25)
        wr = np.maximum(_despike_isolated_glitches(wr), 0.25)

    wht_parsed = ALM.normalize_lr_lanes(white_lim_lr, n, native_signed=native_signed)
    rac_parsed = ALM.normalize_lr_lanes(racing_lim_lr, n, native_signed=native_signed)
    trk_parsed = ALM.normalize_lr_lanes(track_lim_lr, n, native_signed=native_signed)
    original_lanes = wht_parsed, rac_parsed, trk_parsed
    measured_limits = None
    gate_lo = gate_hi = None
    if despike:
        if wht_parsed is not None:
            wht_parsed = (_despike_isolated_glitches(wht_parsed[0]), _despike_isolated_glitches(wht_parsed[1]))
        if rac_parsed is not None:
            rac_parsed = (_despike_isolated_glitches(rac_parsed[0]), _despike_isolated_glitches(rac_parsed[1]))
        if trk_parsed is not None:
            trk_parsed = (_despike_isolated_glitches(trk_parsed[0]), _despike_isolated_glitches(trk_parsed[1]))

    prot = np.zeros(n, dtype=bool) if protected_mask is None else np.asarray(protected_mask, dtype=bool).copy()
    up_surf = _estimate_up_normals(pts, nrm)

    road_src = None
    allow_runoff = False
    if trn_source is not None:
        from . import terrain as TR
        road_src = _ocp_road_source(trn_source)

    if road_src is not None or trn_sampler is not None:
        tangent = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        measured = TS.measure_surface(pts, tangent, road_src if road_src is not None else trn_sampler)
        up_surf = np.where(measured['bank_valid'][:, None], measured['surface_up_xyz'], up_surf)
    if road_src is not None:
        allow_runoff = ALM.trn_runoff_is_fallback_road(road_src, pts)

    w_half = float(car_half_width_m)
    m_white = float(white_margin_m)
    m_lim = float(limit_margin_m)
    m_wall = float(wall_margin_m)
    max_enc = max(0.0, float(max_kerb_encroach_m))
    has_multilane = (wht_parsed is not None) or (rac_parsed is not None) or (trk_parsed is not None)

    if has_multilane:
        # 1. Inner zero-penalty asphalt corridor from white_line (or fallback widths)
        if wht_parsed is not None:
            l_wht, r_wht = wht_parsed
        elif trk_parsed is not None:
            l_wht, r_wht = trk_parsed
        else:
            l_wht, r_wht = rac_parsed
        asph_lo = l_wht + (w_half + m_white)
        asph_hi = r_wht - (w_half + m_white)

        # 2. Outer hard limit from racing_limit / track_limit (NO double inset!)
        hard_lo_cands = []
        hard_hi_cands = []
        lim_out_l = np.full(n, max_enc + w_half, dtype=float)
        lim_out_r = np.full(n, max_enc + w_half, dtype=float)
        if rac_parsed is not None:
            hard_lo_cands.append(rac_parsed[0] + (w_half + m_lim))
            hard_hi_cands.append(rac_parsed[1] - (w_half + m_lim))
            lim_out_l = np.minimum(lim_out_l, np.maximum(0.0, l_wht - rac_parsed[0]))
            lim_out_r = np.minimum(lim_out_r, np.maximum(0.0, rac_parsed[1] - r_wht))
        if trk_parsed is not None:
            hard_lo_cands.append(trk_parsed[0] + (w_half + m_lim))
            hard_hi_cands.append(trk_parsed[1] - (w_half + m_lim))
            lim_out_l = np.minimum(lim_out_l, np.maximum(0.0, l_wht - trk_parsed[0]))
            lim_out_r = np.minimum(lim_out_r, np.maximum(0.0, trk_parsed[1] - r_wht))
        if not hard_lo_cands:
            buf_fb = float(edge_buffer_m) if edge_buffer_m is not None else (w_half + m_lim)
            hard_lo_cands.append(-wl + buf_fb)
            hard_hi_cands.append(+wr - buf_fb)

        # Editor planning reserve for the centre. W is not necessarily measured paint.
        hard_lo_cands.append(l_wht - max_enc)
        hard_hi_cands.append(r_wht + max_enc)

        hard_lo = np.maximum.reduce(hard_lo_cands)
        hard_hi = np.minimum.reduce(hard_hi_cands)

        # If TRN is provided, verify contiguous outward kerb march from white_line and block runoff/walls/OFF
        if road_src is not None:
            from . import terrain as TR
            from . import edge_support as edge
            use_edge = (edge.enabled(road_src) and native_signed and not allow_runoff
                        and all(x is not None for x in (wht_parsed, rac_parsed, trk_parsed)))
            pxz = pts[:, [0, 2]]
            ref_y = pts[:, 1]
            cos_lim = math.cos(math.radians(float(max_kerb_angle_deg)))
            max_step = float(max_kerb_step_m)
            max_probe = min(max_enc + w_half, 1.80)
            n_steps = max(1, int(math.ceil(max_probe / 0.10 - 1e-9)))
            probe_dists = [min(0.10 * (k + 1), max_probe) for k in range(n_steps)]

            # Contiguous outward march beyond white_line (0.10 m steps; never teleports across barriers!)
            cos_bevel = math.cos(math.radians(22.0))
            for sgn, w_edge_s, lim_out_s, hard_b_is_lo in (
                (-1.0, l_wht, lim_out_l, True),
                (+1.0, r_wht, lim_out_r, False),
            ):
                # Reference road height & surface normal inside white line (step inward if 0.20 m lands on kerb)
                inward_off = w_edge_s - sgn * 0.20
                p_ref_xz = pxz + inward_off[:, None] * rxz
                yr, ur, kr, hr = road_src.query_surface(p_ref_xz, ref_y=ref_y, window_y=3.0)
                is_road_ref = hr & ((kr == TR.KIND_ROAD) | (allow_runoff & (kr == TR.KIND_RUNOFF)))
                for d_in in (0.70, 1.40):
                    need_ref = ~is_road_ref
                    if not np.any(need_ref):
                        break
                    ni = np.flatnonzero(need_ref)
                    p_try = pxz[ni] + (w_edge_s[ni] - sgn * d_in)[:, None] * rxz[ni]
                    y_t, u_t, k_t, h_t = road_src.query_surface(p_try, ref_y=ref_y[ni], window_y=3.0)
                    ok_t = h_t & ((k_t == TR.KIND_ROAD) | (allow_runoff & (k_t == TR.KIND_RUNOFF)))
                    if np.any(ok_t):
                        hit_i = ni[ok_t]
                        p_ref_xz[hit_i] = p_try[ok_t]
                        yr[hit_i] = y_t[ok_t]
                        ur[hit_i] = u_t[ok_t]
                        kr[hit_i] = k_t[ok_t]
                        hr[hit_i] = True
                        is_road_ref[hit_i] = True
                on_road_ref = is_road_ref | (hr & (kr == TR.KIND_KERB))

                active = on_road_ref.copy()
                has_apron = np.zeros(n, dtype=bool)
                before_apron = np.zeros(n)
                seen_kerb = np.zeros(n, dtype=bool)
                has_flat_kerb = np.zeros(n, dtype=bool)
                total_ext = np.zeros(n, dtype=float)
                prev_y = yr.copy()
                near_wall_off = np.zeros(n, dtype=bool)

                for d_ext in probe_dists:
                    if not np.any(active):
                        break
                    act_idx = np.flatnonzero(active)
                    qp = pxz[act_idx] + (w_edge_s[act_idx] + sgn * d_ext)[:, None] * rxz[act_idx]
                    witness = np.empty(len(act_idx), np.int64) if use_edge else None
                    yk, uk, kk, hk = road_src.query_surface(
                        qp, ref_y=prev_y[act_idx], window_y=3.0,
                        **({'triangle_index': witness} if use_edge else {}))

                    # Banking-safe plane-relative vertical step & normal tilt vs reference road inside white_line
                    dq_xz = qp - p_ref_xz[act_idx]
                    ur_a = ur[act_idx]
                    step_n = dq_xz[:, 0] * ur_a[:, 0] + (yk - yr[act_idx]) * ur_a[:, 1] + dq_xz[:, 1] * ur_a[:, 2]
                    abs_step = np.abs(step_n)
                    dot_u = np.sum(uk * ur_a, axis=1)
                    # Allow <= 18 mm flush sawtooth riffle bevels up to 22 deg; enforce strict max_kerb_angle_deg otherwise
                    ang_ok = (dot_u >= cos_lim) | ((abs_step <= 0.018) & (dot_u >= cos_bevel))
                    flat_ok = (abs_step <= max_step) & ang_ok

                    is_road_k = hk & ((kk == TR.KIND_ROAD) | (allow_runoff & (kk == TR.KIND_RUNOFF)))
                    is_flat_kerb_k = hk & (kk == TR.KIND_KERB) & flat_ok
                    if use_edge and np.any((~hk) & (~seen_kerb[act_idx])):
                        # If a 10 cm probe lands directly inside a <=35 mm SDT+ -> RMBL vertex seam,
                        # peek 4 cm outward; measured_band below still enforces exact <=35 mm / <=15 mm / zero-veto.
                        seam_loc = np.flatnonzero((~hk) & (~seen_kerb[act_idx]))
                        qp_s = qp[seam_loc] + (sgn * 0.04) * rxz[act_idx[seam_loc]]
                        ys, us, ks, hs = road_src.query_surface(qp_s, ref_y=prev_y[act_idx[seam_loc]], window_y=3.0)
                        dqs = qp_s - p_ref_xz[act_idx[seam_loc]]
                        urs = ur_a[seam_loc]
                        sns = np.abs(dqs[:, 0] * urs[:, 0] + (ys - yr[act_idx[seam_loc]]) * urs[:, 1] + dqs[:, 1] * urs[:, 2])
                        dus = np.sum(us * urs, axis=1)
                        ang_s = (dus >= cos_lim) | ((sns <= 0.018) & (dus >= cos_bevel))
                        hit_kerb_s = hs & (ks == TR.KIND_KERB) & (sns <= max_step) & ang_s
                        if np.any(hit_kerb_s):
                            sel = seam_loc[hit_kerb_s]
                            hk[sel] = True
                            kk[sel] = ks[hit_kerb_s]
                            yk[sel] = ys[hit_kerb_s]
                            uk[sel] = us[hit_kerb_s]
                            is_flat_kerb_k[sel] = True
                    is_wall_off_k = (~hk) | (kk == TR.KIND_OFFTRACK)

                    if d_ext <= 0.25 + 1e-6:
                        near_wall_off[act_idx] |= is_wall_off_k

                    within = d_ext <= lim_out_s[act_idx] + 1e-6
                    pre_kerb_road_ok = (~seen_kerb[act_idx]) & is_road_k & within
                    step_ok = is_flat_kerb_k | pre_kerb_road_ok
                    if use_edge:
                        code = road_src.codes[np.maximum(witness, 0)]
                        # Only one contiguous apron after the original road or
                        # flat kerb. A full, continuous material check follows.
                        apron = (hk & (witness >= 0) & within & (kk == TR.KIND_RUNOFF)
                                 & np.isin(code, edge.PAVED) & flat_ok & (dot_u >= cos_lim)
                                 & is_road_ref[act_idx] & ~prot[act_idx])
                        step_ok = (step_ok & ~has_apron[act_idx]) | apron
                        has_apron[act_idx[apron]] = True
                        before_apron[act_idx[step_ok & ~apron]] = d_ext

                    ok_idx = act_idx[step_ok]
                    bad_idx = act_idx[~step_ok]
                    if len(ok_idx):
                        total_ext[ok_idx] = d_ext
                        prev_y[ok_idx] = yk[step_ok]
                        kerb_now = is_flat_kerb_k[step_ok]
                        seen_kerb[ok_idx] |= kerb_now
                        has_flat_kerb[ok_idx] |= kerb_now
                    if len(bad_idx):
                        active[bad_idx] = False

                measured = np.zeros(n, bool)
                if use_edge:
                    test = np.flatnonzero(is_road_ref & ~prot & (total_ext > .05) & (abs(yr-ref_y) <= 1.5))
                    if len(test):
                        outside = pxz[test]+(w_edge_s[test]+sgn*total_ext[test])[:, None]*rxz[test]
                        measured[test] = edge.measured_band(
                            road_src, outside, p_ref_xz[test], yr[test], ur[test])
                    # A failed continuous check overrides the 10 cm march.
                    # Retain only a shorter, independently covered section,
                    # including on a kerb with a narrow gap under the tyre.
                    unresolved = np.flatnonzero(~measured & (total_ext > .05) & ~prot)
                    if len(unresolved):
                        lower = np.zeros(len(unresolved))
                        upper = total_ext[unresolved]
                        for _ in range(5):
                            mid = .5*(lower+upper)
                            outside = pxz[unresolved]+(w_edge_s[unresolved]+sgn*mid)[:, None]*rxz[unresolved]
                            ok = (is_road_ref[unresolved] & (abs(yr[unresolved]-ref_y[unresolved]) <= 1.5)
                                  & edge.measured_band(road_src, outside, p_ref_xz[unresolved],
                                                       yr[unresolved], ur[unresolved]))
                            lower = np.where(ok, mid, lower)
                            upper = np.where(ok, upper, mid)
                        total_ext[unresolved] = lower
                        measured[unresolved] = lower > .05
                # Require neighbour support so isolated single-triangle noise never triggers kerb cutting
                has_ext = total_ext > 0.05
                safe_flat_ext = np.where(has_ext & (np.roll(has_ext, 1) | np.roll(has_ext, -1)), total_ext, 0.0)
                verified_flat_kerb = has_flat_kerb & (np.roll(has_flat_kerb, 1) | np.roll(has_flat_kerb, -1))
                verified_band = measured & (np.roll(measured, 1) | np.roll(measured, -1))
                if use_edge:
                    # No isolated apron extension, even next to ordinary asphalt.
                    new = has_apron & verified_band
                    contiguous = new & (np.roll(new, 1) | np.roll(new, -1))
                    safe_flat_ext = np.where(has_apron & ~contiguous,
                                             np.minimum(safe_flat_ext, before_apron), safe_flat_ext)
                    verified_band &= ~has_apron | contiguous
                    # Release the artificial W - 1.05 m zero-penalty pinch wherever
                    # TRN verifies continuous flat kerb/apron support: allow the
                    # outer tyre across W up to car centre ~= W - m_white without
                    # fake penalty, while retaining progressive cost past W.
                    soft = np.where(verified_band, np.minimum(w_half, safe_flat_ext), 0.)
                    if hard_b_is_lo:
                        asph_lo -= soft
                    else:
                        asph_hi += soft
                elif verified_flat_kerb.any():
                    # Even without paved-apron scope, allow verified flat RMBL kerb
                    # usage (strictly smaller than use_edge when an apron is present).
                    soft = np.where(verified_flat_kerb, np.minimum(0.35, safe_flat_ext), 0.)
                    if hard_b_is_lo:
                        asph_lo -= soft
                    else:
                        asph_hi += soft
                center_cap_m = np.where(verified_band if use_edge else verified_flat_kerb, max_enc, 0.0)
                # A paved apron can support the outside tyre, never the centre.
                center_cap_m = np.where(has_apron, np.minimum(center_cap_m, before_apron), center_cap_m)

                # Outer tyre (w_half) must remain inside white_line + safe_flat_ext;
                # if no kerb/road extends past white_line and OFFTRACK/wall starts immediately outside, keep wall margin
                qp_off = pxz + (w_edge_s + sgn * 0.25)[:, None] * rxz
                _, _, k_out, h_out = road_src.query_surface(qp_off, ref_y=ref_y, window_y=3.0)
                wall_or_off = (safe_flat_ext < 0.05) & (near_wall_off | (~h_out) | (k_out == TR.KIND_OFFTRACK))

                if hard_b_is_lo:
                    trn_kerb_lo = (l_wht - safe_flat_ext) + w_half
                    trn_wall_lo = np.where(wall_or_off, l_wht + (w_half + min(m_wall, 0.25)), trn_kerb_lo)
                    trn_center_lo = l_wht - center_cap_m
                    hard_lo = np.maximum(hard_lo, np.maximum(np.maximum(trn_kerb_lo, trn_wall_lo), trn_center_lo))
                else:
                    trn_kerb_hi = (r_wht + safe_flat_ext) - w_half
                    trn_wall_hi = np.where(wall_or_off, r_wht - (w_half + min(m_wall, 0.25)), trn_kerb_hi)
                    trn_center_hi = r_wht + center_cap_m
                    hard_hi = np.minimum(hard_hi, np.minimum(np.minimum(trn_kerb_hi, trn_wall_hi), trn_center_hi))

            if use_edge:
                # The denoising pass may widen an isolated native limit.
                # Retain the unfiltered values for actual AISpline controls.
                white, racing, track = original_lanes
                measured_limits = (
                    np.maximum.reduce((hard_lo, white[0]-max_enc,
                                       racing[0]+w_half+m_lim, track[0]+w_half+m_lim)),
                    np.minimum.reduce((hard_hi, white[1]+max_enc,
                                       racing[1]-w_half-m_lim, track[1]-w_half-m_lim)))
            # The continuous OCP keeps the full padded chord guard; native cubic
            # gate bounds use the Pass 1 at-gate TRN bounds (no straight-chord sag)
            # intersected with measured_limits, since the direct solver verifies
            # the actual curved cubic at 5 cm pitch via ai_pace_guard + body + TrackSpace.
            if use_edge:
                hard_lo, hard_hi, gate_lo, gate_hi = _guard_corridor_trn_offtrack(
                    pxz, rxz, ref_y, hard_lo, hard_hi, w_half, road_src,
                    pad_m=0.14, allow_runoff=allow_runoff, ref_up=up_surf,
                    paired_edges=True, return_gate_bounds=True,
                )
            else:
                gate_lo = gate_hi = None
                hard_lo, hard_hi = _guard_corridor_trn_offtrack(
                    pxz, rxz, ref_y, hard_lo, hard_hi, w_half, road_src,
                    pad_m=0.14, allow_runoff=allow_runoff, ref_up=up_surf, paired_edges=False,
                )
    else:
        # Legacy single-lane call: left_widths / right_widths are road/asphalt edges
        b_edge = float(edge_buffer_m) if edge_buffer_m is not None else (w_half + m_white)
        asph_lo = -(wl - b_edge)
        asph_hi = +(wr - b_edge)
        kerb_l = np.zeros(n, dtype=float)
        kerb_r = np.zeros(n, dtype=float)

        if road_src is not None and max_enc > 1e-6:
            from . import terrain as TR
            pxz = pts[:, [0, 2]]
            ref_y = pts[:, 1]
            cos_lim = math.cos(math.radians(float(max_kerb_angle_deg)))
            max_step = float(max_kerb_step_m)
            n_st = max(1, int(math.ceil(max_enc / 0.10 - 1e-9)))
            depths = sorted({min(0.10 * (k + 1), max_enc) for k in range(n_st)} | {max_enc})
            for sgn, w_side, k_out in ((-1.0, wl, kerb_l), (+1.0, wr, kerb_r)):
                road_probe = pxz + sgn * np.maximum(w_side - 0.15, 0.10)[:, None] * rxz
                yr, ur, kr, hr = road_src.query_surface(road_probe, ref_y=ref_y, window_y=3.0)
                on_road_ref = hr & (
                    (kr == TR.KIND_ROAD) | (kr == TR.KIND_KERB) | (allow_runoff & (kr == TR.KIND_RUNOFF))
                )
                still_ok = on_road_ref.copy()
                for depth in depths:
                    if depth <= 1e-6 or not np.any(still_ok):
                        continue
                    kp_xz = pxz + sgn * (w_side + depth)[:, None] * rxz
                    yk, uk, kk, hk = road_src.query_surface(kp_xz, ref_y=ref_y, window_y=3.0)
                    dq_xz = kp_xz - road_probe
                    step_n = dq_xz[:, 0] * ur[:, 0] + (yk - yr) * ur[:, 1] + dq_xz[:, 1] * ur[:, 2]
                    is_kerb = hk & (kk == TR.KIND_KERB)
                    dy_ok = np.abs(step_n) <= max_step
                    ang_ok = np.sum(uk * ur, axis=1) >= cos_lim
                    ok = still_ok & is_kerb & dy_ok & ang_ok
                    ok_clean = ok & (np.roll(ok, 1) | np.roll(ok, -1))
                    k_out[ok_clean] = np.maximum(k_out[ok_clean], min(depth, max_enc))
                    still_ok = ok

        hard_lo = asph_lo - kerb_l
        hard_hi = asph_hi + kerb_r
        if road_src is not None:
            hard_lo, hard_hi = _guard_corridor_trn_offtrack(
                pts[:, [0, 2]], rxz, pts[:, 1], hard_lo, hard_hi, w_half, road_src,
                pad_m=0.38, allow_runoff=allow_runoff, ref_up=up_surf,
            )

    keep = None
    if native_signed and racing_line_input:
        keep = _authored_line_inside_limits(original_lanes, prot, w_half)
        hard_lo = np.where(keep, np.minimum(hard_lo, 0.), hard_lo)
        hard_hi = np.where(keep, np.maximum(hard_hi, 0.), hard_hi)

    # Graceful feasibility guard for narrow street sections / chicanes (lo <= hi always!)
    inv_h = hard_lo > hard_hi - 0.02
    if np.any(inv_h):
        mid_h = 0.5 * (hard_lo + hard_hi)
        hard_lo = np.where(inv_h, mid_h - 0.015, hard_lo)
        hard_hi = np.where(inv_h, mid_h + 0.015, hard_hi)

    # Ensure inner asphalt corridor is always a feasible subset of [hard_lo, hard_hi]
    asph_lo = np.clip(asph_lo, hard_lo, hard_hi)
    asph_hi = np.clip(asph_hi, hard_lo, hard_hi)
    inv_a = asph_lo > asph_hi
    if np.any(inv_a):
        mid_a = 0.5 * (asph_lo + asph_hi)
        asph_lo = np.where(inv_a, mid_a, asph_lo)
        asph_hi = np.where(inv_a, mid_a, asph_hi)

    kerb_allow_l = np.maximum(0.0, asph_lo - hard_lo)
    kerb_allow_r = np.maximum(0.0, hard_hi - asph_hi)

    unp_hard_lo = hard_lo.copy()
    unp_hard_hi = hard_hi.copy()
    unp_asph_lo = asph_lo.copy()
    unp_asph_hi = asph_hi.copy()

    hard_lo[prot] = 0.0
    hard_hi[prot] = 0.0
    asph_lo[prot] = 0.0
    asph_hi[prot] = 0.0
    kerb_allow_l[prot] = 0.0
    kerb_allow_r[prot] = 0.0

    # Banking sign convention:
    # bank_sin = -dot(up_surf, right_3d) > 0 when right edge is higher than left edge
    # (surface normal tilts LEFT -> favorable inward banking for LEFT turns, matching VD.sample_track_grid_5m).
    r3 = np.c_[rxz[:, 0], np.zeros(n), rxz[:, 1]]
    # This field is for displacements along the native gate normal. Its
    # orientation may differ from the physical right of an exported route.
    gate_bank = np.arctan2(-np.sum(up_surf * r3, axis=1), up_surf[:,1])
    banking_sin = np.sin(gate_bank)

    if measured_limits is not None and gate_lo is not None and gate_hi is not None:
        native_lo, native_hi = _native_gate_bounds(gate_lo, gate_hi, measured_limits, prot, authored=keep)
    else:
        native_lo, native_hi = _native_gate_bounds(hard_lo, hard_hi, measured_limits, prot, authored=keep)
    return CorridorBounds3D(
        native_lo_alpha=native_lo,
        native_hi_alpha=native_hi,
        authored_mask=keep,
        lo_alpha=hard_lo,
        hi_alpha=hard_hi,
        kerb_allow_left_m=kerb_allow_l,
        kerb_allow_right_m=kerb_allow_r,
        protected_mask=prot,
        surface_up_xyz=up_surf,
        banking_sin=banking_sin,
        asph_lo_alpha=asph_lo,
        asph_hi_alpha=asph_hi,
        unpinned_lo_alpha=unp_hard_lo,
        unpinned_hi_alpha=unp_hard_hi,
        unpinned_asph_lo_alpha=unp_asph_lo,
        unpinned_asph_hi_alpha=unp_asph_hi,
        corridor_width_median_m=float(np.median(unp_hard_hi - unp_hard_lo)),
    )


def _probe_tyre(road_src, q_xz, c_xz, c_y, allow_runoff, paired_edges):
    """Surface under one tyre and whether it is off the track.

    With paired_edges a paved apron or flat kerb may carry the outer tyre, as in
    the contact audit. Corridor and repair must share the rule: otherwise the
    repair pushes the line back from positions the corridor has just allowed.
    """
    ids = np.empty(len(q_xz), np.int64) if paired_edges else None
    yq, uq, kq, hq = road_src.query_surface(
        q_xz, ref_y=c_y, window_y=3.5, **({'triangle_index': ids} if paired_edges else {}))
    off = ALM.trn_is_offtrack(kq, hq, allow_runoff=allow_runoff)
    if paired_edges:
        from . import edge_support as edge
        from . import terrain as TR
        off |= hq & (road_src.codes[np.maximum(ids, 0)] == 'BUMP')
        on_kerb = hq & (kq == TR.KIND_KERB)
        off |= on_kerb
        rows = np.flatnonzero(hq & ((kq == TR.KIND_RUNOFF) | on_kerb) & (abs(yq-c_y) <= .45))
        if len(rows):
            opposite = 2.*c_xz[rows]-q_xz[rows]
            supported = edge.paired_support(
                road_src, q_xz[rows], opposite, 2.*c_y[rows]-yq[rows],
                outer_id=ids[rows], outer_y=yq[rows], paved_only=False)
            off[rows[supported]] = False
    return yq, uq, kq, hq, off


def _guard_corridor_trn_offtrack(
    pxz: np.ndarray,
    rxz: np.ndarray,
    ref_y: np.ndarray,
    hard_lo: np.ndarray,
    hard_hi: np.ndarray,
    w_half: float,
    road_src,
    *,
    pad_m: float = 0.25,
    allow_runoff: bool = False,
    paired_edges: bool = False,
    ref_up: np.ndarray | None = None,
    max_sausage_step_m: float = 0.06,
    max_sausage_angle_deg: float = 10.0,
    return_gate_bounds: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pull hard_lo / hard_hi inward wherever outer tyres (+pad_m) or mid-chords touch TRN OFFTRACK/RUNOFF/sausage kerb.

    Guards against:
      1. Large discrepancies between XML white_line/racing_limit and actual TRN road polygons (up to 6.0 m).
      2. BuildGraph normal rotation (up to ~15-20 deg relative to N0) via explicit +pad_m safety margin.
      3. Mid-chord cubic sagitta, blocked KIND_RUNOFF aprons, and raised/sausage kerbs between adjacent gates.
    """
    n = len(pxz)
    lo = hard_lo.copy()
    hi = hard_hi.copy()
    pad = float(max(pad_m, 0.0))
    up_fb = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1)) if ref_up is None else np.asarray(ref_up, dtype=float)

    def _is_bad_probe(q_xz, c_xz, c_y, c_u):
        yq, uq, kq, hq, off = _probe_tyre(road_src, q_xz, c_xz, c_y, allow_runoff, paired_edges)
        sausage = ALM.trn_is_sausage_kerb(
            q_xz, yq, uq, kq, hq, c_xz, c_y, c_u,
            max_step_m=max_sausage_step_m, max_angle_deg=max_sausage_angle_deg,
        )
        return off | sausage

    # Pass 1: Gate-level 8-step binary search (~0.023 m precision, up to 6.0 m search span)
    max_span = np.clip(0.85 * np.maximum(hi - lo - 0.10, 0.0), 1.60, 6.00)
    for is_lo, sgn in ((True, -1.0), (False, +1.0)):
        edge = lo if is_lo else hi
        # Local car-center road reference at edge (crown- and banking-safe for sausage kerb check)
        cen_p = pxz + edge[:, None] * rxz
        yc_e, uc_e, kc_e, hc_e = road_src.query_surface(cen_p, ref_y=ref_y, window_y=3.5)
        cen_valid = hc_e & (~ALM.trn_is_offtrack(kc_e, hc_e, allow_runoff=allow_runoff))
        y_ref_e = np.where(cen_valid, yc_e, ref_y)
        u_ref_e = np.where(cen_valid[:, None], uc_e, up_fb)

        # Check padded tyre envelope
        tyre_p = pxz + (edge + sgn * (w_half + pad))[:, None] * rxz
        need_in = _is_bad_probe(tyre_p, cen_p, y_ref_e, u_ref_e)
        if np.any(need_in):
            b_lo = np.zeros(n, dtype=float)
            b_hi = np.where(need_in, max_span, 0.0)
            for _ in range(8):
                b_mid = 0.5 * (b_lo + b_hi)
                # Moving inward from edge means (-sgn * b_mid)
                tq = pxz + (edge - sgn * b_mid + sgn * (w_half + pad))[:, None] * rxz
                moved_center = cen_p-(sgn*b_mid)[:, None]*rxz if paired_edges else cen_p
                ok_t = ~_is_bad_probe(tq, moved_center, y_ref_e, u_ref_e)
                b_hi = np.where(ok_t, b_mid, b_hi)
                b_lo = np.where(ok_t, b_lo, b_mid)
            if is_lo:
                lo = np.where(need_in, lo + b_hi, lo)
            else:
                hi = np.where(need_in, hi - b_hi, hi)

    inv1 = lo > hi - 0.04
    if np.any(inv1):
        mid1 = 0.5 * (lo + hi)
        lo = np.where(inv1, mid1 - 0.02, lo)
        hi = np.where(inv1, mid1 + 0.02, hi)
    gate_lo, gate_hi = lo.copy(), hi.copy()

    # Pass 2: Quarter- & mid-span tyre checks between adjacent gates (catches local TRN bays, runoff & sausage kerbs).
    # On closed tracks, follow the native cubic spline instead of a straight chord so tight-corner
    # circular sagitta (ds^2/(8R) ~ 0.3-0.9 m) never falsely shoves the OCP corridor away from apexes.
    mid_pad = max(0.08, 0.72 * pad)
    is_closed = False
    if paired_edges and n >= 6:
        seg_d = np.linalg.norm(np.diff(pxz, axis=0), axis=1)
        med_d = float(np.median(seg_d)) if len(seg_d) else 0.0
        if med_d > 1e-6 and float(np.linalg.norm(pxz[0] - pxz[-1])) <= 3.0 * med_d:
            is_closed = True
    if is_closed:
        from . import native_ai_curve as _nac
        def _span_eval(pts2d, frac_t):
            p3 = np.column_stack((pts2d[:, 0], np.zeros(n), pts2d[:, 1]))
            coeff = _nac.coefficients(np.vstack((p3[-1:], p3, p3[:2])))
            return _nac.evaluate(coeff, float(frac_t))[:, [0, 2]]
    else:
        def _span_eval(pts2d, frac_t):
            return (1.0 - frac_t) * pts2d + frac_t * np.roll(pts2d, -1, axis=0)
    rxz_next = np.roll(rxz, -1, axis=0)
    ref_y_next = np.roll(ref_y, -1)
    up_next = np.roll(up_fb, -1, axis=0)
    for frac in (0.25, 0.50, 0.75):
        w0, w1 = 1.0 - frac, frac
        f_y = w0 * ref_y + w1 * ref_y_next
        rxz_f = w0 * rxz + w1 * rxz_next
        rxz_f /= np.maximum(np.linalg.norm(rxz_f, axis=1, keepdims=True), 1e-9)
        up_f = w0 * up_fb + w1 * up_next
        up_f /= np.maximum(np.linalg.norm(up_f, axis=1, keepdims=True), 1e-9)
        for is_lo, sgn in ((True, -1.0), (False, +1.0)):
            edge = lo if is_lo else hi
            p_cen = pxz + edge[:, None] * rxz
            m_cen = _span_eval(p_cen, frac)
            yc_m, uc_m, kc_m, hc_m = road_src.query_surface(m_cen, ref_y=f_y, window_y=3.5)
            mc_ok = hc_m & (~ALM.trn_is_offtrack(kc_m, hc_m, allow_runoff=allow_runoff))
            y_ref_m = np.where(mc_ok, yc_m, f_y)
            u_ref_m = np.where(mc_ok[:, None], uc_m, up_f)

            p_tyre = pxz + (edge + sgn * (w_half + mid_pad))[:, None] * rxz
            m_tyre = _span_eval(p_tyre, frac)
            bad_m = _is_bad_probe(m_tyre, m_cen, y_ref_m, u_ref_m)
            if not np.any(bad_m):
                continue
            b_lo = np.zeros(n, dtype=float)
            b_hi = np.where(bad_m, 2.2, 0.0)
            for _ in range(6):
                b_mid = 0.5 * (b_lo + b_hi)
                mq = m_tyre - (sgn * b_mid)[:, None] * rxz_f
                moved_center = m_cen-(sgn*b_mid)[:, None]*rxz_f if paired_edges else m_cen
                ok_m = ~_is_bad_probe(mq, moved_center, y_ref_m, u_ref_m)
                b_hi = np.where(ok_m, b_mid, b_hi)
                b_lo = np.where(ok_m, b_lo, b_mid)
            pull = np.where(bad_m, b_hi + 0.05, 0.0)
            pull_gate = np.maximum(pull, np.roll(pull, 1))
            if is_lo:
                lo = np.minimum(lo + pull_gate, hi - 0.06)
            else:
                hi = np.maximum(hi - pull_gate, lo + 0.06)

    if return_gate_bounds:
        return lo, hi, gate_lo, gate_hi
    return lo, hi


def _ray_polyline_local(
    origins_xz: np.ndarray,
    dirs_xz: np.ndarray,
    poly_xz: np.ndarray,
    center_indices: np.ndarray,
    fallback_t: np.ndarray,
    window: int = 12,
) -> np.ndarray:
    """Intersect 2D rays (origins_xz, dirs_xz) with local periodic window of raw poly_xz (overpass-safe)."""
    m = len(origins_xz)
    n_p = len(poly_xz)
    out = np.asarray(fallback_t, dtype=float).copy()
    seg_a = poly_xz
    seg_v = np.roll(poly_xz, -1, axis=0) - seg_a
    w = min(int(window), max(2, n_p // 4))
    shifts = sorted(range(-w, w + 1), key=abs)
    for i in range(m):
        ox, oz = float(origins_xz[i, 0]), float(origins_xz[i, 1])
        dx, dz = float(dirs_xz[i, 0]), float(dirs_xz[i, 1])
        c_k = int(center_indices[i]) % n_p
        best_t = None
        best_sc = 1e12
        best_shift = 0
        for sh in shifts:
            # The other two score terms are nonnegative. Farther segments
            # cannot improve the chosen hit once their shift exceeds its score.
            shift_cost = abs(sh)
            if shift_cost > best_sc:
                break
            k = (c_k + sh) % n_p
            vx, vz = float(seg_v[k, 0]), float(seg_v[k, 1])
            det = dx * vz - dz * vx
            if abs(det) < 1e-10:
                continue
            rx = float(seg_a[k, 0]) - ox
            rz = float(seg_a[k, 1]) - oz
            s = (rx * dz - rz * dx) / det
            if -1e-3 <= s <= 1.001:
                t = (rx * vz - rz * vx) / det
                sc = shift_cost + abs(s - 0.5) * 0.25 + abs(t - float(fallback_t[i])) * 0.05
                # Preserve the original increasing-shift order on exact ties.
                if sc < best_sc or (sc == best_sc and best_t is not None and sh < best_shift):
                    best_sc = sc
                    best_shift = sh
                    best_t = t
        if best_t is not None and math.isfinite(best_t):
            out[i] = best_t
    return out


def _periodic_tikhonov_smooth(
    pts: np.ndarray,
    lam2: float | np.ndarray,
    lam3: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Solve (I + D2^T diag(lam2) D2 + D3^T diag(lam3) D3) X = pts on a uniform periodic grid."""
    m = len(pts)
    idx = np.arange(m)
    D2 = csr_matrix(
        (
            np.column_stack([np.ones(m), -2.0 * np.ones(m), np.ones(m)]).ravel(),
            (np.repeat(idx, 3), np.column_stack([(idx - 1) % m, idx, (idx + 1) % m]).ravel()),
        ),
        shape=(m, m),
    )
    if np.ndim(lam2) == 0:
        A = speye(m, format='csc') + float(lam2) * (D2.T @ D2).tocsc()
    else:
        w2 = np.asarray(lam2, dtype=float)
        A = speye(m, format='csc') + (D2.T @ diags(w2, format='csr') @ D2).tocsc()
    has_l3 = (float(lam3) > 0.0) if np.ndim(lam3) == 0 else bool(np.max(lam3) > 0.0)
    if has_l3:
        D3 = csr_matrix(
            (
                np.column_stack([-np.ones(m), 3.0 * np.ones(m), -3.0 * np.ones(m), np.ones(m)]).ravel(),
                (
                    np.repeat(idx, 4),
                    np.column_stack([(idx - 1) % m, idx, (idx + 1) % m, (idx + 2) % m]).ravel(),
                ),
            ),
            shape=(m, m),
        )
        if np.ndim(lam3) == 0:
            A = A + float(lam3) * (D3.T @ D3).tocsc()
        else:
            w3 = np.asarray(lam3, dtype=float)
            A = A + (D3.T @ diags(w3, format='csr') @ D3).tocsc()
    return np.column_stack([spsolve(A, pts[:, c]) for c in range(pts.shape[1])])


def _straight_chord_spans(points, normals, white, ribbon):
    """Room for bending on each straight that the transfer later checks for discipline.

    Without this limit the solver bows a straight by 1-2.6 m for a few
    milliseconds. The whole line is then refused, or straightened afterwards
    with a kink at both ends that costs up to a second.
    """
    centre = points + (.5 * (white[0] + white[1]))[:, None] * normals
    report = ALM.evaluate_straight_discipline(points, ref_points_3d=centre)
    grid = ALM.sample_buildgraph_uniform(points, step_m=2.)
    stations = np.asarray(grid['gate_stations_m'], float)[:len(points)]
    total, length = float(grid['total_length_m']), float(ribbon.L_ref)
    gates = np.unwrap(np.asarray(ribbon.gate_s, float), period=length)
    at = lambda s: np.interp(s, np.r_[stations, stations + total, stations + 2.*total],
                             np.r_[gates, gates + length, gates + 2.*length])
    spans = []
    for row in report.get('segments') or ():
        bow, size = float(row['chord_max_m']), float(row['trimmed_length_m'])
        clean = bow <= .85 and float(row['bg_min_radius_m']) >= 500.
        room = max(.75 - bow, .35) if clean else max(.85 - bow, .45)
        start = float(row['s_start_m'])
        a, b = at(start), at(start + size)
        spans.append((float(a % length), float(b - a), .85 * room, clean))
    return tuple(spans)


@dataclasses.dataclass
class _DarbouxRibbon3D:
    s_fine: np.ndarray        # uniform arc-length grid [0, L_ref)
    L_ref: float
    r_fine: np.ndarray        # (M, 3) smooth C^3 centerline spine
    e_t: np.ndarray           # (M, 3) unit forward tangent
    e_n: np.ndarray           # (M, 3) unit LEFT surface tangent (carries 3D banking Y!)
    e_m: np.ndarray           # (M, 3) unit UP surface normal
    Omega_x: np.ndarray       # (M,) torsion e_n' . e_m
    Omega_y: np.ndarray       # (M,) normal curvature -e_t' . e_m (>0 crest, <0 dip/inward bank)
    Omega_z: np.ndarray       # (M,) geodesic curvature e_t' . e_n (>0 left, <0 right)
    g_t: np.ndarray           # (M,) -g * e_t_Y (<0 uphill)
    g_n: np.ndarray           # (M,) -g * e_n_Y (>0 inward-banked left)
    g_m: np.ndarray           # (M,) -g * e_m_Y (<0)
    # Exact periodic C^2 CubicSplines eliminating 2m linear-interp sagitta jitter in gate mapping!
    cs_r: CubicSpline
    cs_et: CubicSpline
    cs_em: CubicSpline
    cs_ox: CubicSpline
    cs_oy: CubicSpline
    cs_oz: CubicSpline
    # Raw immutable world boundary polylines (for exact zero-slicing ray projection!)
    Lw_hard_xz: np.ndarray
    Rw_hard_xz: np.ndarray
    Lw_asph_xz: np.ndarray
    Rw_asph_xz: np.ndarray
    gate_s: np.ndarray        # (N_gates,) mapped station of each input gate on r_fine
    gate_n_flu: np.ndarray    # (N_gates,) lateral FLU offset of C0[i] relative to r(gate_s[i])
    gate_chi: np.ndarray      # (N_gates,) heading of C0 tangent relative to e_t(gate_s[i])
    terrain: object = None
    reference_is_input: bool = False
    straight_spans: tuple = ()  # (start, length, lateral room about the chord, limit the radius too) per straight of the input line

    def dynamics_frame(self, s_query, right_limit, left_limit):
        """Bank changes across this section feed both the NLP and the fallback QSS."""
        frame = self.eval_frame(s_query)
        if self.terrain is None:
            return frame
        right_limit = np.minimum(right_limit, -1.e-4)
        left_limit = np.maximum(left_limit, 1.e-4)
        # Sample four equal lateral intervals on each side. This resolves
        # facet changes and crowns which a centre/edge interpolation misses.
        fraction = np.linspace(-1., 1., 9)[:, None]
        offsets = np.where(fraction < 0., -fraction*right_limit, fraction*left_limit)
        p = frame['r'] + offsets[:,:,None] * frame['e_n']
        tangent = np.broadcast_to(frame['e_t'], p.shape)
        measured = TS.measure_surface(p.reshape(-1,3), tangent.reshape(-1,3), self.terrain)
        up = measured['surface_up_xyz'].reshape(p.shape)
        # Contact normal rotated toward Darboux-left by roll. At missing
        # observations measure_surface supplies world-up (uncertified flat).
        roll = np.arctan2(np.sum(up*frame['e_n'], axis=2), np.sum(up*frame['e_m'], axis=2))
        frame['bank_sections'] = offsets, roll
        frame['bank_section_valid'] = measured['bank_valid'].reshape(offsets.shape)
        return frame

    def eval_frame(self, s_query: np.ndarray) -> dict[str, np.ndarray]:
        sq = np.mod(np.asarray(s_query, dtype=float), self.L_ref)
        r_q = self.cs_r(sq)
        et_q = self.cs_et(sq)
        et_q /= np.maximum(np.linalg.norm(et_q, axis=1, keepdims=True), 1e-9)
        em_q = self.cs_em(sq)
        em_q = em_q - np.sum(em_q * et_q, axis=1, keepdims=True) * et_q
        em_q /= np.maximum(np.linalg.norm(em_q, axis=1, keepdims=True), 1e-9)
        en_q = np.cross(em_q, et_q)
        en_q /= np.maximum(np.linalg.norm(en_q, axis=1, keepdims=True), 1e-9)
        return dict(
            r=r_q,
            e_t=et_q,
            e_n=en_q,
            e_m=em_q,
            Omega_x=self.cs_ox(sq),
            Omega_y=self.cs_oy(sq),
            Omega_z=self.cs_oz(sq),
            g_t=-GRAVITY * et_q[:, 1],
            g_n=-GRAVITY * en_q[:, 1],
            g_m=-GRAVITY * em_q[:, 1],
        )

    def eval_corridor_flu(self, s_query: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project RAW immutable world boundary polylines onto ribbon at s_query in FLU left-positive coords.

        Returns (n_hard_R, n_asph_R, n_asph_L, n_hard_L) with fold-over guard 1 - n*Omega_z >= FOLD_EPS.
        """
        sq = np.mod(np.asarray(s_query, dtype=float), self.L_ref)
        fr = self.eval_frame(sq)
        r_xz = fr['r'][:, [0, 2]]
        en_xz = fr['e_n'][:, [0, 2]]
        en_xz_len = np.maximum(np.linalg.norm(en_xz, axis=1), 1e-6)
        en_hat_xz = en_xz / en_xz_len[:, None]

        # Local gate index center for overpass-safe ray search
        n_g = len(self.gate_s)
        order = np.argsort(self.gate_s)
        s_sorted = self.gate_s[order]
        pos = np.searchsorted(s_sorted, sq) % n_g
        c_idx = order[pos]

        def _proj(poly_xz: np.ndarray) -> np.ndarray:
            fb_xz = np.sum((poly_xz[c_idx] - r_xz) * en_hat_xz, axis=1)
            t_xz = _ray_polyline_local(r_xz, en_hat_xz, poly_xz, c_idx, fb_xz, window=14)
            # Guard against extreme tangent miss by sanity check against fallback
            bad = (~np.isfinite(t_xz)) | (np.abs(t_xz - fb_xz) > 12.0)
            t_xz = np.where(bad, fb_xz, t_xz)
            # Convert horizontal XZ offset along e_n_hat_xz to true 3D along-surface offset along e_n
            return t_xz / en_xz_len

        n_hard_L = _proj(self.Lw_hard_xz)
        n_hard_R = _proj(self.Rw_hard_xz)
        n_asph_L = _proj(self.Lw_asph_xz)
        n_asph_R = _proj(self.Rw_asph_xz)

        # Enforce hard fold-over box clamp: 1 - n * Omega_z >= FOLD_EPS (0.20)
        oz = fr['Omega_z']
        lim_pos = (1.0 - FOLD_EPS) / np.maximum(oz, 1e-9)
        lim_neg = (1.0 - FOLD_EPS) / np.minimum(oz, -1e-9)
        n_hard_L = np.where(oz > 1e-6, np.minimum(n_hard_L, lim_pos), n_hard_L)
        n_hard_R = np.where(oz < -1e-6, np.maximum(n_hard_R, lim_neg), n_hard_R)

        # Guarantee strict ordering n_hard_R <= n_asph_R <= n_asph_L <= n_hard_L
        inv_h = n_hard_R > n_hard_L - 0.02
        if np.any(inv_h):
            mid = 0.5 * (n_hard_R + n_hard_L)
            n_hard_R = np.where(inv_h, mid - 0.01, n_hard_R)
            n_hard_L = np.where(inv_h, mid + 0.01, n_hard_L)
        n_asph_R = np.clip(n_asph_R, n_hard_R, n_hard_L)
        n_asph_L = np.clip(n_asph_L, n_hard_R, n_hard_L)
        inv_a = n_asph_R > n_asph_L
        if np.any(inv_a):
            mid_a = 0.5 * (n_asph_R + n_asph_L)
            n_asph_R = np.where(inv_a, mid_a, n_asph_R)
            n_asph_L = np.where(inv_a, mid_a, n_asph_L)

        return n_hard_R, n_asph_R, n_asph_L, n_hard_L


def _build_darboux_ribbon(
    C0: np.ndarray,
    N0: np.ndarray,
    corridor: CorridorBounds3D,
    *,
    trn_source=None,
    trn_sampler=None,
) -> _DarbouxRibbon3D:
    """Build C^3 coordinate-free FLU Darboux ribbon without touching raw world boundary polylines."""
    n = len(C0)
    nxz = N0[:, [0, 2]]
    nxz_len = np.maximum(np.linalg.norm(nxz, axis=1, keepdims=True), 1e-9)
    n0_xz = nxz / nxz_len
    # True 3D right-pointing unit normal preserving cross-slope elevation
    N0_unit = N0 / np.maximum(np.linalg.norm(N0, axis=1, keepdims=True), 1e-9)

    # Use UNPINNED physical road bounds for world boundary polylines & spine centerline
    # so pinned pit gates do NOT collapse the road corridor to a zero-width pinch!
    hard_lo_w = corridor.unpinned_lo_alpha if corridor.unpinned_lo_alpha is not None else corridor.lo_alpha
    hard_hi_w = corridor.unpinned_hi_alpha if corridor.unpinned_hi_alpha is not None else corridor.hi_alpha
    asph_lo_w = corridor.unpinned_asph_lo_alpha if corridor.unpinned_asph_lo_alpha is not None else (
        corridor.asph_lo_alpha if corridor.asph_lo_alpha is not None else hard_lo_w
    )
    asph_hi_w = corridor.unpinned_asph_hi_alpha if corridor.unpinned_asph_hi_alpha is not None else (
        corridor.asph_hi_alpha if corridor.asph_hi_alpha is not None else hard_hi_w
    )

    # Raw immutable world boundary polylines in XZ (NEVER smoothed!)
    Lw_hard_xz = C0[:, [0, 2]] + hard_lo_w[:, None] * n0_xz
    Rw_hard_xz = C0[:, [0, 2]] + hard_hi_w[:, None] * n0_xz
    Lw_asph_xz = C0[:, [0, 2]] + asph_lo_w[:, None] * n0_xz
    Rw_asph_xz = C0[:, [0, 2]] + asph_hi_w[:, None] * n0_xz

    # Geometric asphalt centerline midpoint (immune to kerb/TRN-offtrack edge jumps, with true 3D Y!)
    mid_off = 0.5 * (asph_lo_w + asph_hi_w)
    if corridor.authored_mask is not None:
        # The native input line is already a smooth path between the limits. The
        # corridor midpoint jumps with every kerb, pit mouth and width change; its
        # curvature noise (up to 0.03 1/m inside a 120 m bend) aliases between
        # collocation points, and the solved curvature no longer describes the road.
        mid_off = np.zeros_like(mid_off)
    mid_xyz = np.c_[
        C0[:, 0] + mid_off * n0_xz[:, 0],
        C0[:, 1] + mid_off * (N0_unit[:, 1] / np.maximum(nxz_len[:, 0], 0.5)),
        C0[:, 2] + mid_off * n0_xz[:, 1],
    ]
    # Note: if N0[:, 1] was zero (flat synthetic normal) but surface_up has banking, include banking Y!
    bank_y_slope = corridor.banking_sin / np.sqrt(np.maximum(1.0 - corridor.banking_sin ** 2, 0.25))
    if float(np.max(np.abs(N0[:, 1]))) < 1e-5 and float(np.max(np.abs(bank_y_slope))) > 1e-4:
        mid_xyz[:, 1] = C0[:, 1] + mid_off * bank_y_slope

    # Sample midpoint smoothly onto uniform ~2.0 m periodic grid
    seg_m = np.linalg.norm(np.roll(mid_xyz, -1, axis=0) - mid_xyz, axis=1)
    s_raw = np.r_[0.0, np.cumsum(seg_m)]
    L_raw = float(s_raw[-1])
    m_fine = max(200, min(3600, int(round(L_raw / 2.0))))
    s_unif = np.linspace(0.0, L_raw, m_fine, endpoint=False)
    ds_u = L_raw / m_fine
    cs_mid = CubicSpline(s_raw, np.vstack([mid_xyz, mid_xyz[:1]]), bc_type='periodic')
    r_unif = cs_mid(s_unif)

    # Regularized periodic C^3 Tikhonov smoothing of reference spine chart ONLY (raw Lw/Rw polylines
    # stay 100% immutable!). Keep crisp (3.5 m, 2.4 m) smoothing on smooth authored/synthetic splines
    # (zero Gibbs ringing at straight-to-corner transitions); when Morozov curvature-residual check
    # detects persistent TRN-raster roughness across the lap (p50(|k_raw - k_3.5|) >= 5e-5 and
    # p50(|k_3.5 - k_5.5|) >= 1.2e-4), step up chart smoothing to (7.5 m, 5.0 m) subject to
    # max_dev <= 0.45 * min_half_w so 10-25 m TRN wobble never aliases into BuildGraph or straights.
    lam2 = max(1.0, (3.5 / max(ds_u, 0.5)) ** 4 * 0.25)
    lam3 = max(0.5, (2.4 / max(ds_u, 0.5)) ** 6 * 0.05)
    r_sm = _periodic_tikhonov_smooth(r_unif, lam2=lam2, lam3=lam3)

    def _planar_k(r_pts: np.ndarray) -> np.ndarray:
        x = r_pts[:, [0, 2]]
        d1 = (np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0)) / (2.0 * max(ds_u, 1e-6))
        d2 = (np.roll(x, -1, axis=0) - 2.0 * x + np.roll(x, 1, axis=0)) / (max(ds_u, 1e-6) ** 2)
        return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (np.maximum(d1[:, 0] ** 2 + d1[:, 1] ** 2, 1e-9) ** 1.5)

    k_raw = _planar_k(r_unif)
    k_35 = _planar_k(r_sm)
    hf_med = float(np.median(np.abs(k_raw - k_35)))
    if hf_med >= 5.0e-5:
        lam2_55 = max(1.0, (5.5 / max(ds_u, 0.5)) ** 4 * 0.25)
        lam3_55 = max(0.5, (3.6 / max(ds_u, 0.5)) ** 6 * 0.05)
        r_55 = _periodic_tikhonov_smooth(r_unif, lam2=lam2_55, lam3=lam3_55)
        mf_med = float(np.median(np.abs(k_35 - _planar_k(r_55))))
        if mf_med >= 1.2e-4:
            min_half_w = max(1.5, float(np.percentile(0.5 * (hard_hi_w - hard_lo_w), 5)))
            lam2_75 = max(1.0, (7.5 / max(ds_u, 0.5)) ** 4 * 0.25)
            lam3_75 = max(0.5, (5.0 / max(ds_u, 0.5)) ** 6 * 0.05)
            r_75 = _periodic_tikhonov_smooth(r_unif, lam2=lam2_75, lam3=lam3_75)
            dev_75 = float(np.max(np.linalg.norm(r_75[:, [0, 2]] - r_unif[:, [0, 2]], axis=1)))
            dev_55 = float(np.max(np.linalg.norm(r_55[:, [0, 2]] - r_unif[:, [0, 2]], axis=1)))
            if dev_75 <= 0.45 * min_half_w:
                r_sm = r_75
                lam2, lam3 = lam2_75, lam3_75
            elif dev_55 <= 0.45 * min_half_w:
                r_sm = r_55
                lam2, lam3 = lam2_55, lam3_55

    # Re-parameterize r_sm by exact 3D arc length
    seg_sm = np.linalg.norm(np.roll(r_sm, -1, axis=0) - r_sm, axis=1)
    s_sm_cum = np.r_[0.0, np.cumsum(seg_sm)]
    L_ref = float(s_sm_cum[-1])
    s_fine = np.linspace(0.0, L_ref, m_fine, endpoint=False)
    ds_f = L_ref / m_fine
    cs_r = CubicSpline(s_sm_cum, np.vstack([r_sm, r_sm[:1]]), bc_type='periodic')
    r_fine = cs_r(s_fine)
    dr_ds = cs_r(s_fine, 1)
    d2r_ds2 = cs_r(s_fine, 2)

    # Refresh Y on TRN along r_fine if TRN available (then gently smooth Y so crest Omega_y is C^2)
    up_fine = np.column_stack([
        np.interp(s_fine * (L_raw / max(L_ref, 1e-6)), s_raw[:-1], corridor.surface_up_xyz[:, c], period=L_raw)
        for c in range(3)
    ])
    lam2_y = max(1.0, (4.0 / max(ds_f, 0.5)) ** 4 * 0.25)
    lam3_y = max(0.2, (2.5 / max(ds_f, 0.5)) ** 6 * 0.05)
    road_src = None
    if trn_source is not None:
        from . import terrain as TR
        road_src = _ocp_road_source(trn_source)
    terrain = road_src if road_src is not None else trn_sampler
    if terrain is not None:
        measured = TS.measure_surface(r_fine, dr_ds, terrain)
        yq, hit = measured['surface_y'], measured['bank_valid']
        up_fine = measured['surface_up_xyz']
        if np.any(hit):
            r_fine[:, 1] = np.where(hit, yq, r_fine[:, 1])
            r_fine[:, 1] = _periodic_tikhonov_smooth(r_fine[:, 1:2], lam2=lam2_y, lam3=lam3_y)[:, 0]
            cs_r = CubicSpline(np.r_[s_fine, L_ref], np.vstack([r_fine, r_fine[:1]]), bc_type='periodic')
            dr_ds = cs_r(s_fine, 1)
            d2r_ds2 = cs_r(s_fine, 2)

    # Smooth road upward normal gently (~6 m length scale) to eliminate TRN facet jitter in Omega_x
    lam_u = max(1.0, (4.0 / max(ds_f, 0.5)) ** 4 * 0.25)
    up_sm = _periodic_tikhonov_smooth(up_fine, lam2=lam_u)
    up_sm = np.where(up_sm[:, 1:2] < 0.0, -up_sm, up_sm)

    # Exact FLU Darboux triad [e_t, e_n, e_m]
    spd = np.maximum(np.linalg.norm(dr_ds, axis=1, keepdims=True), 1e-9)
    e_t = dr_ds / spd
    # Exact derivative of unit tangent e_t' = (r'' - (r'' . e_t) e_t) / ||r'||
    de_t = (d2r_ds2 - np.sum(d2r_ds2 * e_t, axis=1, keepdims=True) * e_t) / spd

    # Gram-Schmidt road surface normal e_m orthogonal to e_t
    e_m = up_sm - np.sum(up_sm * e_t, axis=1, keepdims=True) * e_t
    e_m /= np.maximum(np.linalg.norm(e_m, axis=1, keepdims=True), 1e-9)
    e_m = np.where(e_m[:, 1:2] < 0.0, -e_m, e_m)

    # Left-pointing unit surface tangent e_n = e_m x e_t (strictly right-handed FLU!)
    e_n = np.cross(e_m, e_t)
    e_n /= np.maximum(np.linalg.norm(e_n, axis=1, keepdims=True), 1e-9)

    # Derivative de_n/ds via periodic cubic spline
    cs_en = CubicSpline(np.r_[s_fine, L_ref], np.vstack([e_n, e_n[:1]]), bc_type='periodic')
    de_n = cs_en(s_fine, 1)

    # Coordinate-free Darboux spatial rates (exact in Y-up FLU!)
    Omega_z = np.sum(de_t * e_n, axis=1)    # >0 left turn, <0 right turn
    Omega_y = -np.sum(de_t * e_m, axis=1)   # >0 crest unloading, <0 dip / inward-banked loading
    Omega_x = np.sum(de_n * e_m, axis=1)    # torsion / banking rate

    # Check if extreme hairpin causes fold-over > 0.78 on spine; if so, add gentle spine smoothing
    max_half_w = float(np.percentile(0.5 * (corridor.hi_alpha - corridor.lo_alpha), 95))
    if float(np.max(np.abs(Omega_z))) * max_half_w > 0.78:
        r_sm2 = _periodic_tikhonov_smooth(r_fine, lam2=lam2 * 4.0, lam3=lam3 * 2.0)
        seg2 = np.linalg.norm(np.roll(r_sm2, -1, axis=0) - r_sm2, axis=1)
        s2_cum = np.r_[0.0, np.cumsum(seg2)]
        L_ref = float(s2_cum[-1])
        s_fine = np.linspace(0.0, L_ref, m_fine, endpoint=False)
        cs_r = CubicSpline(s2_cum, np.vstack([r_sm2, r_sm2[:1]]), bc_type='periodic')
        r_fine = cs_r(s_fine)
        dr_ds = cs_r(s_fine, 1)
        d2r_ds2 = cs_r(s_fine, 2)
        spd = np.maximum(np.linalg.norm(dr_ds, axis=1, keepdims=True), 1e-9)
        e_t = dr_ds / spd
        de_t = (d2r_ds2 - np.sum(d2r_ds2 * e_t, axis=1, keepdims=True) * e_t) / spd
        e_m = up_sm - np.sum(up_sm * e_t, axis=1, keepdims=True) * e_t
        e_m /= np.maximum(np.linalg.norm(e_m, axis=1, keepdims=True), 1e-9)
        e_n = np.cross(e_m, e_t)
        e_n /= np.maximum(np.linalg.norm(e_n, axis=1, keepdims=True), 1e-9)
        cs_en = CubicSpline(np.r_[s_fine, L_ref], np.vstack([e_n, e_n[:1]]), bc_type='periodic')
        de_n = cs_en(s_fine, 1)
        Omega_z = np.sum(de_t * e_n, axis=1)
        Omega_y = -np.sum(de_t * e_m, axis=1)
        Omega_x = np.sum(de_n * e_m, axis=1)

    g_t = -GRAVITY * e_t[:, 1]
    g_n = -GRAVITY * e_n[:, 1]
    g_m = -GRAVITY * e_m[:, 1]

    # Map each input gate C0[i] onto its closest local station s_gate[i] on r_fine (overpass-safe!)
    gate_s = np.zeros(n, dtype=float)
    gate_n_flu = np.zeros(n, dtype=float)
    gate_chi = np.zeros(n, dtype=float)
    t_gate = np.roll(C0, -1, axis=0) - np.roll(C0, 1, axis=0)
    t_gate /= np.maximum(np.linalg.norm(t_gate, axis=1, keepdims=True), 1e-9)
    win_f = max(25, int(round(80.0 / max(L_ref / m_fine, 0.5))))
    for i in range(n):
        guess_idx = int(round((s_raw[i] / max(L_raw, 1e-6)) * m_fine)) % m_fine
        cand_idx = (guess_idx + np.arange(-win_f, win_f + 1)) % m_fine
        d3 = r_fine[cand_idx] - C0[i]
        dist2 = np.sum(d3 * d3, axis=1)
        best_j = int(cand_idx[int(np.argmin(dist2))])
        # Sub-sample projection along e_t[best_j]
        delta = C0[i] - r_fine[best_j]
        ds_sub = float(np.dot(delta, e_t[best_j]))
        s_i = (s_fine[best_j] + ds_sub) % L_ref
        gate_s[i] = s_i
        p_ref = r_fine[best_j] + ds_sub * e_t[best_j]
        gate_n_flu[i] = float(np.dot(C0[i] - p_ref, e_n[best_j]))
        ct = float(np.dot(t_gate[i], e_t[best_j]))
        st = float(np.dot(t_gate[i], e_n[best_j]))
        gate_chi[i] = float(np.clip(math.atan2(st, max(ct, 1e-4)), -0.40, 0.40))

    s_per = np.r_[s_fine, L_ref]
    cs_r_out = CubicSpline(s_per, np.vstack([r_fine, r_fine[:1]]), bc_type='periodic')
    cs_et_out = CubicSpline(s_per, np.vstack([e_t, e_t[:1]]), bc_type='periodic')
    cs_em_out = CubicSpline(s_per, np.vstack([e_m, e_m[:1]]), bc_type='periodic')
    cs_ox_out = CubicSpline(s_per, np.r_[Omega_x, Omega_x[0]], bc_type='periodic')
    cs_oy_out = CubicSpline(s_per, np.r_[Omega_y, Omega_y[0]], bc_type='periodic')
    cs_oz_out = CubicSpline(s_per, np.r_[Omega_z, Omega_z[0]], bc_type='periodic')

    return _DarbouxRibbon3D(
        s_fine=s_fine,
        L_ref=L_ref,
        r_fine=r_fine,
        e_t=e_t,
        e_n=e_n,
        e_m=e_m,
        Omega_x=Omega_x,
        Omega_y=Omega_y,
        Omega_z=Omega_z,
        g_t=g_t,
        g_n=g_n,
        g_m=g_m,
        cs_r=cs_r_out,
        cs_et=cs_et_out,
        cs_em=cs_em_out,
        cs_ox=cs_ox_out,
        cs_oy=cs_oy_out,
        cs_oz=cs_oz_out,
        Lw_hard_xz=Lw_hard_xz,
        Rw_hard_xz=Rw_hard_xz,
        Lw_asph_xz=Lw_asph_xz,
        Rw_asph_xz=Rw_asph_xz,
        gate_s=gate_s,
        gate_n_flu=gate_n_flu,
        gate_chi=gate_chi,
        terrain=terrain,
        reference_is_input=corridor.authored_mask is not None,
    )


def _project_points_3d(
    C0: np.ndarray,
    N0: np.ndarray,
    alpha: np.ndarray,
    base_up: np.ndarray,
    banking_sin: np.ndarray,
    *,
    trn_source=None,
    trn_sampler=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift gate points along N0 with true 3D cross-slope elevation and TRN height projection."""
    nxz = N0[:, [0, 2]]
    nxz_len = np.maximum(np.linalg.norm(nxz, axis=1), 1e-9)
    nxz_hat = nxz / nxz_len[:, None]
    xz = C0[:, [0, 2]] + alpha[:, None] * nxz_hat

    # Use true 3D normal Y when present; else derive cross-slope elevation from banking_sin!
    # banking_sin > 0 means right edge higher -> moving +alpha (right) increases Y by +alpha * tan(phi).
    if float(np.max(np.abs(N0[:, 1]))) > 1e-5:
        y = C0[:, 1] + alpha * (N0[:, 1] / nxz_len)
    else:
        tan_bank = banking_sin / np.sqrt(np.maximum(1.0 - banking_sin ** 2, 0.25))
        y = C0[:, 1] + alpha * tan_bank

    up = base_up.copy()
    moved = np.abs(alpha) >= 1e-4
    if np.any(moved) and (trn_source is not None or trn_sampler is not None):
        trial = np.c_[xz[:, 0], y, xz[:, 1]]
        tangent = np.roll(trial, -1, axis=0) - np.roll(trial, 1, axis=0)
        measured = TS.measure_surface(trial, tangent, trn_source if trn_source is not None else trn_sampler)
        y = np.where(moved & measured['bank_valid'], measured['surface_y'], y)
        up = np.where(measured['bank_valid'][:, None], measured['surface_up_xyz'], up)
    return np.c_[xz[:, 0], y, xz[:, 1]], up


def _compute_3d_gate_normals(points_3d: np.ndarray, surface_up_xyz: np.ndarray, ref_N0: np.ndarray) -> np.ndarray:
    """Compute 3D banked right-pointing unit gate normals normalize(tangent x up)."""
    pts = np.asarray(points_3d, dtype=float)
    up = np.asarray(surface_up_xyz, dtype=float)
    fwd = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    t = fwd / np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-9)
    n_right = np.cross(t, up)
    n_norm = np.linalg.norm(n_right, axis=1, keepdims=True)
    bad = n_norm[:, 0] < 1e-6
    n_right = np.divide(n_right, np.maximum(n_norm, 1e-9))
    if np.any(bad):
        n_right[bad] = ref_N0[bad] / np.maximum(np.linalg.norm(ref_N0[bad], axis=1, keepdims=True), 1e-9)
    # Verify right-handed sign agreement with ref_N0
    flip = np.sum(n_right * ref_N0, axis=1) < 0.0
    if np.any(flip):
        n_right[flip] = -n_right[flip]
    return n_right


def _repair_buildgraph_trn_clips(
    C0: np.ndarray,
    N0: np.ndarray,
    alpha: np.ndarray,
    corridor: CorridorBounds3D,
    trn_source,
    *,
    car_half_width_m: float = 1.00,
    trn_sampler=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Surgical C^2 cosine-bell inward nudge on any free gate whose BuildGraph spline clips OFF/RUNOFF/sausage kerb."""
    from . import terrain as TR

    road_src = TR.load_road_source(trn_source) if trn_source is not None else None
    a = np.asarray(alpha, dtype=float).copy()
    P_out, up_out = _project_points_3d(
        C0, N0, a, corridor.surface_up_xyz, corridor.banking_sin,
        trn_source=trn_source, trn_sampler=trn_sampler,
    )
    if road_src is None:
        return a, P_out, up_out, _compute_3d_gate_normals(P_out, up_out, N0)

    allow_runoff = ALM.trn_runoff_is_fallback_road(road_src, C0)
    from . import edge_support as edge
    paired_edges = edge.enabled(road_src) and corridor.authored_mask is not None and not allow_runoff
    n_g = len(a)
    prot = corridor.protected_mask
    w_half = float(car_half_width_m)
    gate_ds = np.linalg.norm(np.diff(np.vstack([C0, C0[:1]]), axis=0), axis=1)

    for _ in range(6):
        unif = ALM.sample_buildgraph_uniform(P_out, step_m=1.5)
        pu = np.asarray(unif['points_3d'], dtype=float)
        tu = np.asarray(unif['tangent_xz'], dtype=float)
        ru = np.c_[-tu[:, 1], tu[:, 0]]
        p_xz = pu[:, [0, 2]]
        gs = np.asarray(unif['gate_stations_m'], dtype=float)
        L_u = float(unif['total_length_m'])

        yc, uc, kc, hc = road_src.query_surface(p_xz, ref_y=pu[:, 1], window_y=3.5)
        y_ref_c = np.where(hc, yc, pu[:, 1])
        u_ref_c = np.where(hc[:, None], uc, np.array([[0.0, 1.0, 0.0]]))

        ql_xz = p_xz - w_half * ru
        qr_xz = p_xz + w_half * ru
        yl, ul, kl, hl, off_l = _probe_tyre(road_src, ql_xz, p_xz, y_ref_c, allow_runoff, paired_edges)
        yr, ur, kr, hr, off_r = _probe_tyre(road_src, qr_xz, p_xz, y_ref_c, allow_runoff, paired_edges)

        bad_c = ALM.trn_is_offtrack(kc, hc, allow_runoff=allow_runoff)
        has_rt_c = np.zeros(len(pu), dtype=bool)
        rt_xz_c = np.zeros_like(p_xz)
        rt_y_c = np.zeros_like(y_ref_c)
        rt_u_c = np.zeros_like(u_ref_c)
        if np.any(hc & (kc == TR.KIND_KERB)):
            l_road = hl & ((kl == TR.KIND_ROAD) | (allow_runoff & (kl == TR.KIND_RUNOFF)))
            r_road = hr & ((kr == TR.KIND_ROAD) | (allow_runoff & (kr == TR.KIND_RUNOFF)))
            has_rt = l_road | r_road
            if np.any(has_rt):
                rt_xz = np.where(l_road[:, None], ql_xz, qr_xz)
                rt_y = np.where(l_road, yl, yr)
                rt_u = np.where(l_road[:, None], ul, ur)
                saus_c = ALM.trn_is_sausage_kerb(
                    p_xz, yc, uc, kc, hc, rt_xz, rt_y, rt_u,
                    max_step_m=0.06, max_angle_deg=10.0,
                )
                hit_rt = has_rt & saus_c
                has_rt_c |= hit_rt
                rt_xz_c = rt_xz
                rt_y_c = rt_y
                rt_u_c = rt_u
                bad_c = bad_c | hit_rt

        bad_l = off_l | ALM.trn_is_sausage_kerb(
            ql_xz, yl, ul, kl, hl, p_xz, y_ref_c, u_ref_c, max_step_m=0.06, max_angle_deg=10.0,
        )
        bad_r = off_r | ALM.trn_is_sausage_kerb(
            qr_xz, yr, ur, kr, hr, p_xz, y_ref_c, u_ref_c, max_step_m=0.06, max_angle_deg=10.0,
        )

        if corridor.authored_mask is not None:
            # Contact at or inside the input line is contact the track already
            # ships with. Moving its neighbours cannot remove it.
            offset = np.interp(np.asarray(unif['stations_m'], float), np.r_[gs, gs[0] + L_u], np.r_[a, a[0]], period=L_u)
            known = np.interp(np.asarray(unif['stations_m'], float), np.r_[gs, gs[0] + L_u],
                              np.r_[corridor.authored_mask, corridor.authored_mask[0]].astype(float), period=L_u) > .999
            bad_l &= ~(known & (offset >= -.02))
            bad_r &= ~(known & (offset <= .02))
            bad_c &= ~(known & (np.abs(offset) <= .02))

        # Accumulate required inward shift per free gate (positive shifts right/inward from left edge, negative left)
        delta_pos = np.zeros(n_g, dtype=float)
        delta_neg = np.zeros(n_g, dtype=float)
        hit_pos, hit_neg = np.zeros(n_g), np.zeros(n_g)
        any_free_hit = False

        for lat, bad_mask in ((0.0, bad_c), (-w_half, bad_l), (+w_half, bad_r)):
            bad = np.flatnonzero(bad_mask)
            if not len(bad):
                continue
            for bi in bad:
                sb = float(unif['stations_m'][bi])
                # Map to nearest bracketing gates (handle periodic wrap)
                d_g = (gs - sb + 0.5 * L_u) % L_u - 0.5 * L_u
                gi = int(np.argmin(np.abs(d_g)))
                gj = (gi + 1) % n_g if d_g[gi] < 0.0 else (gi - 1) % n_g
                if prot[gi] and prot[gj]:
                    continue
                if abs(lat) < 1e-6:
                    # Centerline hit: push toward corridor midpoint
                    mid_g = 0.5 * (corridor.lo_alpha[gi] + corridor.hi_alpha[gi])
                    sgn = -1.0 if a[gi] <= mid_g else +1.0
                else:
                    sgn = -1.0 if lat < 0.0 else +1.0
                # Binary search exact inward distance along ru[bi] until off OFF/RUNOFF/sausage kerb
                b_lo, b_hi = 0.0, 3.0
                if abs(lat) < 1e-6 and has_rt_c[bi]:
                    ref_xz_i = rt_xz_c[bi:bi + 1]
                    ref_y_i = rt_y_c[bi:bi + 1]
                    ref_u_i = rt_u_c[bi:bi + 1]
                else:
                    ref_xz_i = p_xz[bi:bi + 1]
                    ref_y_i = y_ref_c[bi:bi + 1]
                    ref_u_i = u_ref_c[bi:bi + 1]
                for _ in range(8):
                    b_mid = 0.5 * (b_lo + b_hi)
                    q_in = (p_xz[bi] + (lat - sgn * b_mid) * ru[bi])[None, :]
                    y2, u2, k2, h2, off2 = _probe_tyre(
                        road_src, q_in, (p_xz[bi] - sgn * b_mid * ru[bi])[None, :], ref_y_i, allow_runoff,
                        paired_edges and lat != 0.0)
                    off2 = off2[0]
                    saus2 = ALM.trn_is_sausage_kerb(
                        q_in, y2, u2, k2, h2, ref_xz_i, ref_y_i, ref_u_i,
                        max_step_m=0.06, max_angle_deg=10.0,
                    )[0]
                    if (not off2) and (not saus2):
                        b_hi = b_mid
                    else:
                        b_lo = b_mid
                need = b_hi + 0.12
                any_free_hit = True
                for g in (gi, gj):
                    if not prot[g]:
                        side = hit_pos if sgn < 0.0 else hit_neg
                        side[g] = max(side[g], b_hi + 0.03)
                # Apply smooth C^2 cosine-bell over +-2 neighboring free gates so BuildGraph stays C^2 smooth!
                for g_center, w_c in ((gi, 1.0), (gj, 0.75)):
                    if prot[g_center]:
                        continue
                    for sh in (-2, -1, 0, 1, 2):
                        idx = (g_center + sh) % n_g
                        if prot[idx]:
                            continue
                        w_bell = w_c * 0.5 * (1.0 + math.cos(math.pi * abs(sh) / 3.0))
                        if sgn < 0.0:
                            delta_pos[idx] = max(delta_pos[idx], need * w_bell)
                        else:
                            delta_neg[idx] = max(delta_neg[idx], need * w_bell)

        if not any_free_hit:
            break
        if corridor.authored_mask is None:
            a = np.clip(a + delta_pos - delta_neg, corridor.lo_alpha, corridor.hi_alpha)
        else:
            # Tighten the limits at the contact only and spread the move. A bell
            # over +-2 gates cures 10 cm but puts a 1.5 s kink into a fast bend.
            # The input line is the last resort: a contact held by a pinned gate
            # cannot be cured beyond it.
            lo_hit = np.where(hit_pos > 0., np.minimum(a + hit_pos, np.maximum(a, 0.)), corridor.lo_alpha)
            hi_hit = np.where(hit_neg > 0., np.maximum(a - hit_neg, np.minimum(a, 0.)), corridor.hi_alpha)
            a = _smooth_corridor_project_gates(
                a, np.clip(lo_hit, corridor.lo_alpha, corridor.hi_alpha),
                np.clip(hi_hit, corridor.lo_alpha, corridor.hi_alpha),
                prot, gate_ds, w_d1=0., w_d2=600., maxiter=4000)
        a[prot] = 0.0
        P_out, up_out = _project_points_3d(
            C0, N0, a, corridor.surface_up_xyz, corridor.banking_sin,
            trn_source=trn_source, trn_sampler=trn_sampler,
        )

    return a, P_out, up_out, _compute_3d_gate_normals(P_out, up_out, N0)


def _smooth_corridor_project_gates(
    alpha_raw: np.ndarray,
    lo_a: np.ndarray,
    hi_a: np.ndarray,
    prot_mask: np.ndarray,
    gate_ds: np.ndarray,
    *,
    min_exceed_m: float = 0.01,
    w_d1: float = 6.0,
    w_d2: float = 3.0,
    maxiter: int = 240,
) -> np.ndarray:
    """Overdamped arc-length C^1/C^2 projection onto [lo_a, hi_a] replacing brutal single-gate np.clip.

    Triggers only when a gate exceeds [lo_a, hi_a] by > min_exceed_m (e.g. a real 0.15-0.30 m TRN
    corridor notch at a local marker), and uses overdamped (w_d1 > w_d2, zero D3) weights so
    there are NO negative Gibbs ringing lobes leaking onto adjoining straights.
    """
    a_r = np.asarray(alpha_raw, dtype=float)
    lo = np.asarray(lo_a, dtype=float).copy()
    hi = np.asarray(hi_a, dtype=float).copy()
    pm = np.asarray(prot_mask, dtype=bool)
    lo[pm] = 0.0
    hi[pm] = 0.0
    bad = lo > hi
    if np.any(bad):
        mid = 0.5 * (lo + hi)
        lo = np.where(bad, mid, lo)
        hi = np.where(bad, mid, hi)
    lo_dx = lo - a_r
    hi_dx = hi - a_r
    max_exceed = float(max(np.max(np.maximum(lo_dx, 0.0)), np.max(np.maximum(-hi_dx, 0.0))))
    if max_exceed <= float(min_exceed_m):
        out = np.clip(a_r, lo, hi)
        out[pm] = 0.0
        return out

    ds_arr = np.asarray(gate_ds, dtype=float)
    ds_med = max(float(np.median(ds_arr)), 1.0) if len(ds_arr) else 10.0
    h_rel = np.clip(0.5 * (ds_arr + np.roll(ds_arr, 1)) / ds_med, 0.35, 3.5)
    inv_h = 1.0 / h_rel
    inv_h2 = inv_h * inv_h

    def _obj(dx: np.ndarray) -> tuple[float, np.ndarray]:
        d1 = (np.roll(dx, -1) - dx) * inv_h
        d2 = (np.roll(dx, 1) - 2.0 * dx + np.roll(dx, -1)) * inv_h2
        val = float(
            np.sum(dx * dx)
            + w_d1 * np.sum(d1 * d1)
            + w_d2 * np.sum(d2 * d2)
        )
        u1 = 2.0 * w_d1 * d1 * inv_h
        g1 = np.roll(u1, 1) - u1
        u2 = 2.0 * w_d2 * d2 * inv_h2
        g2 = np.roll(u2, -1) - 2.0 * u2 + np.roll(u2, 1)
        return val, 2.0 * dx + g1 + g2

    dx0 = np.clip(np.zeros_like(a_r), lo_dx, hi_dx)
    res = minimize(
        _obj,
        dx0,
        method='L-BFGS-B',
        jac=True,
        bounds=list(zip(lo_dx.tolist(), hi_dx.tolist())),
        options=dict(maxiter=maxiter, maxfun=4 * maxiter, ftol=1e-11),
    )
    dx = np.clip(res.x if np.isfinite(res.x).all() else dx0, lo_dx, hi_dx)
    out = np.clip(a_r + dx, lo, hi)
    out[pm] = 0.0
    return out


def _disjoint_circular_color_groups(n_g: int, span: int) -> list[np.ndarray]:
    """Partition 0..n_g-1 into groups with circular spacing >= span (exact wrap-safe banded Jacobian)."""
    out: list[np.ndarray] = []
    used = np.zeros(n_g, dtype=bool)
    for start in range(n_g):
        if used[start]:
            continue
        grp: list[int] = []
        idx = start
        while idx < n_g:
            if not used[idx] and (not grp or (n_g - idx + grp[0]) >= span):
                grp.append(idx)
                used[idx] = True
                idx += span
                continue
            idx += 1
        if grp:
            out.append(np.asarray(grp, dtype=np.int64))
    return out


def refine_buildgraph_smoothness(
    C0: np.ndarray,
    N0: np.ndarray,
    alpha0: np.ndarray,
    lo_a: np.ndarray,
    hi_a: np.ndarray,
    prot_mask: np.ndarray,
    *,
    trigger_p95_pct: float = 42.0,
    w_bg: float = 1.4,
    w_dk_seg: float = 0.75,
    w_kmax: float = 12.0,
    w_d3: float = 0.35,
    w_stay: float = 0.05,
    w_d2_str: float = 12.0,
    max_shift: float = 0.32,
    maxiter: int = 200,
) -> np.ndarray:
    """Single-pass corridor-bounded BuildGraph C^2 refinement with Nyquist, peak-curvature, and straight guards.

    Unlike the retired Gauss-Newton polisher (which used a dynamic denominator and injected (-1)^i
    checkerboards into straights), this helper:
      1. Runs ONLY when initial ``bgj190_p95_pct > trigger_p95_pct`` (zero cost on smooth circuits).
      2. Uses strictly fixed reference curvature weights (zero dynamic-denominator gaming) with zero
         BuildGraph jump pull on straightaways (``|k| < 0.0030``), smooth corner-gated intra-segment
         Nyquist suppression ``w_dk_v``, and overdamped ``100x`` stay + ``D2(da)`` straight-guard
         damping so corner edits never leak S-waves onto adjoining straights.
      3. Jointly penalizes inter-segment ``(kp - km)`` AND intra-segment ``(km[i+1] - kp[i])`` plus
         arc-length ``D3(da)`` (which maximally penalizes ``(-1)^i`` Nyquist waves) and a soft
         peak-curvature cap ``max(|k| - k_cap, 0)`` so tight hairpin apexes never pinch.
      4. Enforces an acceptance guard: keeps the refined offsets ONLY if ``bgj190_p95_pct`` improves
         by >= 0.5% without degrading ``straight_alt_rate``, ``bg_vs_rbc_err_p95_pct``, or ``p50``.
    """
    n_g = len(alpha0)
    lo_c = np.asarray(lo_a, dtype=float)
    hi_c = np.asarray(hi_a, dtype=float)
    pm = np.asarray(prot_mask, dtype=bool)
    a0 = np.clip(np.asarray(alpha0, dtype=float).copy(), lo_c, hi_c)
    a0[pm] = 0.0
    if n_g < 12:
        return a0

    P_init = C0 + a0[:, None] * N0
    bg0 = ALM.evaluate_buildgraph_audit(P_init, protected_mask=pm)
    if float(bg0['bgj190_p95_pct']) <= float(trigger_p95_pct):
        return a0

    lo = np.maximum(lo_c, a0 - float(max_shift))
    hi = np.minimum(hi_c, a0 + float(max_shift))
    lo[pm] = 0.0
    hi[pm] = 0.0
    bad = lo > hi
    if np.any(bad):
        lo = np.where(bad, a0, lo)
        hi = np.where(bad, a0, hi)

    kp0, km0 = buildgraph_gate_curvatures(P_init)
    wrapped0 = np.vstack([P_init[-1:], P_init, P_init[:2]])
    c0_seg = NC.coefficients(wrapped0)
    k_seg0 = np.maximum(np.abs(kp0), np.abs(km0))
    for u_val in (0.25, 0.50, 0.75):
        d1 = NC.evaluate(c0_seg, np.full(n_g, u_val), 1)
        d2 = NC.evaluate(c0_seg, np.full(n_g, u_val), 2)
        spd = np.maximum(np.hypot(d1[:, 0], d1[:, 2]), 1e-9)
        k_seg0 = np.maximum(k_seg0, np.abs((d1[:, 0] * d2[:, 2] - d1[:, 2] * d2[:, 0]) / (spd ** 3)))
    k_seg0 = np.maximum(k_seg0, np.roll(k_seg0, 1))

    t_crn = np.clip((k_seg0 - 0.0030) / 0.0025, 0.0, 1.0)
    w_crn = t_crn * t_crn * (3.0 - 2.0 * t_crn)
    k_ref = np.maximum(k_seg0, 0.00526)
    rel0 = np.abs(kp0 - km0) / k_ref
    boost = 1.0 + 1.2 * np.clip((rel0 - 0.25) / 0.25, 0.0, 1.0)
    w_node = (w_crn / k_ref) * boost
    for pi in np.flatnonzero(pm):
        for sh in range(-2, 3):
            w_node[(int(pi) + sh) % n_g] = 0.0

    ds0 = np.linalg.norm(np.diff(np.vstack([P_init, P_init[:1]]), axis=0), axis=1)
    h_rel = np.maximum(0.5 * (ds0 + np.roll(ds0, 1)), 2.5) / 10.0
    inv_h2 = 1.0 / (h_rel * h_rel)
    w_stay_v = float(w_stay) * (1.0 + 100.0 * (1.0 - w_crn))
    w_d2_v = float(w_d2_str) * (1.0 - w_crn)
    w_crn_seg = np.minimum(w_crn, np.roll(w_crn, -1))
    # Keep zero intra-segment curvature pull on straightaways so BuildGraph refinement never injects straight kinks
    w_dk_v = np.sqrt(w_crn_seg) / (k_ref * np.maximum(ds0 / 10.0, 0.5))
    k_cap = np.maximum(k_seg0, 0.015)

    groups = _disjoint_circular_color_groups(n_g, 5)
    eps = 1e-5

    def _eval(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        P = C0 + a[:, None] * N0
        kp, km = buildgraph_gate_curvatures(P)
        r_j = (kp - km) * w_node
        r_s = (np.roll(km, -1) - kp) * w_dk_v
        ep = np.maximum(np.abs(kp) - k_cap, 0.0) / k_cap
        em = np.maximum(np.abs(km) - k_cap, 0.0) / k_cap
        return r_j, r_s, ep, em

    def _obj(a: np.ndarray) -> tuple[float, np.ndarray]:
        r_j, r_s, ep, em = _eval(a)
        val = (
            float(w_bg) * float(np.sum(r_j * r_j))
            + float(w_dk_seg) * float(np.sum(r_s * r_s))
            + float(w_kmax) * float(np.sum(ep * ep + em * em))
        )
        g_bg = np.zeros(n_g, dtype=float)
        for cols in groups:
            ap = a.copy()
            ap[cols] += eps
            rj_p, rs_p, ep_p, em_p = _eval(ap)
            dr_j = (rj_p - r_j) / eps
            dr_s = (rs_p - r_s) / eps
            dep = (ep_p - ep) / eps
            dem = (em_p - em) / eps
            for sh in (-2, -1, 0, 1, 2):
                rows = (cols + sh) % n_g
                g_bg[cols] += (
                    2.0 * float(w_bg) * r_j[rows] * dr_j[rows]
                    + 2.0 * float(w_dk_seg) * r_s[rows] * dr_s[rows]
                    + 2.0 * float(w_kmax) * (ep[rows] * dep[rows] + em[rows] * dem[rows])
                )
        da = a - a0
        d3 = (np.roll(da, -2) - 3.0 * np.roll(da, -1) + 3.0 * da - np.roll(da, 1)) * inv_h2
        val += float(w_d3) * float(np.sum(d3 * d3)) + float(np.sum(w_stay_v * da * da))
        u3 = 2.0 * float(w_d3) * d3 * inv_h2
        g_d3 = np.roll(u3, 2) - 3.0 * np.roll(u3, 1) + 3.0 * u3 - np.roll(u3, -1)
        d2 = (np.roll(da, 1) - 2.0 * da + np.roll(da, -1)) * inv_h2
        val += float(np.sum(w_d2_v * d2 * d2))
        u2 = 2.0 * w_d2_v * d2 * inv_h2
        g_d2 = np.roll(u2, -1) - 2.0 * u2 + np.roll(u2, 1)
        g = g_bg + g_d3 + g_d2 + 2.0 * w_stay_v * da
        g[pm] = 0.0
        return val, g

    opt = minimize(
        _obj,
        a0,
        method='L-BFGS-B',
        jac=True,
        bounds=list(zip(lo.tolist(), hi.tolist())),
        options=dict(maxiter=int(maxiter), ftol=1e-11),
    )
    a_cand = np.clip(opt.x if np.isfinite(opt.x).all() else a0, lo, hi)
    a_cand[pm] = 0.0

    bg1 = ALM.evaluate_buildgraph_audit(C0 + a_cand[:, None] * N0, protected_mask=pm)
    improved = float(bg1['bgj190_p95_pct']) < float(bg0['bgj190_p95_pct']) - 0.5
    safe_alt = float(bg1['straight_alt_rate']) <= max(float(bg0['straight_alt_rate']) + 0.04, 0.35)
    safe_rbc = float(bg1['bg_vs_rbc_err_p95_pct']) <= max(float(bg0['bg_vs_rbc_err_p95_pct']) + 3.0, 38.0)
    safe_p50 = float(bg1['bgj190_p50_pct']) <= max(float(bg0['bgj190_p50_pct']) + 1.5, 16.5)
    if improved and safe_alt and safe_rbc and safe_p50:
        return a_cand
    return a0


def _map_ribbon_solution_to_gates(
    ribbon: _DarbouxRibbon3D,
    s_nodes: np.ndarray,
    sol_dict: dict[str, np.ndarray],
    C0: np.ndarray,
    N0: np.ndarray,
    corridor: CorridorBounds3D,
    *,
    trn_source=None,
    trn_sampler=None,
    car_half_width_m: float = 1.00,
    refine_buildgraph: bool = True,
) -> dict[str, np.ndarray]:
    """Evaluate exact C^2 local quintic Hermite clothoid curve (n, dn, d2n) onto discrete input gates."""
    L = ribbon.L_ref
    fr_n = ribbon.eval_frame(s_nodes)
    n_k = np.asarray(sol_dict['n'], dtype=float)
    chi_k = np.asarray(sol_dict['chi'], dtype=float)
    kap_k = np.asarray(sol_dict['kappa'], dtype=float)

    # Exact Darboux spatial derivatives dn/ds and d2n/ds2 from clothoid state (n, chi, kappa):
    oz_k = fr_n['Omega_z']
    doz_k = ribbon.cs_oz(np.mod(s_nodes, L), 1)
    sf_k = np.maximum(1.0 - n_k * oz_k, FOLD_EPS)
    cos_k = np.cos(chi_k)
    tan_k = np.tan(chi_k)
    dn_k = sf_k * tan_k
    dchi_k = (sf_k / cos_k) * kap_k - oz_k
    d2n_k = (-dn_k * oz_k - n_k * doz_k) * tan_k + (sf_k / (cos_k * cos_k)) * dchi_k

    s_ext = np.r_[s_nodes, s_nodes[0] + L]
    y_derivs = np.column_stack([
        np.r_[n_k, n_k[0]],
        np.r_[dn_k, dn_k[0]],
        np.r_[d2n_k, d2n_k[0]],
    ])
    # Local C^2 quintic Hermite: exact (n, n', n'') at every mesh node, zero Runge overshoot at pins/walls!
    poly_n = BPoly.from_derivatives(s_ext, y_derivs)

    m_dense = max(1600, int(round(L / 0.25)))
    s_dense = np.linspace(0.0, L, m_dense, endpoint=False)
    s_eval = s_nodes[0] + np.mod(s_dense - s_nodes[0], L)
    n_dense = poly_n(s_eval)
    fr_d = ribbon.eval_frame(s_dense)
    P_dense_3d = fr_d['r'] + n_dense[:, None] * fr_d['e_n']
    P_dense_xz = P_dense_3d[:, [0, 2]]

    p0_xz = C0[:, [0, 2]]
    n0_xz = N0[:, [0, 2]] / np.maximum(np.linalg.norm(N0[:, [0, 2]], axis=1, keepdims=True), 1e-9)

    c_idx_d = np.mod(np.round((ribbon.gate_s / L) * m_dense).astype(int), m_dense)
    fb = np.sum((P_dense_xz[c_idx_d] - p0_xz) * n0_xz, axis=1)
    alpha_raw = _ray_polyline_local(p0_xz, n0_xz, P_dense_xz, c_idx_d, fb, window=96)
    bad = (~np.isfinite(alpha_raw)) | (np.abs(alpha_raw - fb) > 8.0)
    alpha_raw = np.where(bad, fb, alpha_raw)

    gate_ds = np.linalg.norm(np.diff(np.vstack([C0, C0[:1]]), axis=0), axis=1)
    alpha = _smooth_corridor_project_gates(
        alpha_raw, corridor.lo_alpha, corridor.hi_alpha, corridor.protected_mask, gate_ds,
    )
    lo_safe = corridor.lo_alpha.copy()
    hi_safe = corridor.hi_alpha.copy()
    if trn_source is not None:
        alpha_trn, _, _, _ = _repair_buildgraph_trn_clips(
            C0, N0, alpha, corridor, trn_source,
            car_half_width_m=car_half_width_m, trn_sampler=trn_sampler,
        )
        pulled = np.abs(alpha_trn - alpha) > 1e-4
        if np.any(pulled):
            hi_safe = np.where(pulled & (alpha_trn < alpha), np.minimum(hi_safe, alpha_trn), hi_safe)
            lo_safe = np.where(pulled & (alpha_trn > alpha), np.maximum(lo_safe, alpha_trn), lo_safe)
        alpha = alpha_trn
    if refine_buildgraph:
        alpha = refine_buildgraph_smoothness(
            C0, N0, alpha, lo_safe, hi_safe, corridor.protected_mask,
        )

    P_out, up_out = _project_points_3d(
        C0, N0, alpha, corridor.surface_up_xyz, corridor.banking_sin,
        trn_source=trn_source, trn_sampler=trn_sampler,
    )
    if trn_source is not None:
        alpha, P_out, up_out, gate_n3d = _repair_buildgraph_trn_clips(
            C0, N0, alpha, corridor, trn_source,
            car_half_width_m=car_half_width_m, trn_sampler=trn_sampler,
        )
    else:
        gate_n3d = _compute_3d_gate_normals(P_out, up_out, N0)

    # Interpolate continuous OCP diagnostics onto discrete gate stations
    def _ip_mesh(arr: np.ndarray) -> np.ndarray:
        return np.interp(ribbon.gate_s, s_nodes, arr, period=L)

    v_gate = _ip_mesh(sol_dict['v'])
    k_gate = _ip_mesh(sol_dict['kappa'])
    sigL_gate = _ip_mesh(sol_dict['sigL'])
    sigR_gate = _ip_mesh(sol_dict['sigR'])

    return dict(
        alpha_m=alpha,
        points_3d=P_out,
        surface_up_xyz=up_out,
        gate_normals_3d=gate_n3d,
        speed_mps=v_gate,
        kappa_inv_m=k_gate,
        sigL_m=sigL_gate,
        sigR_m=sigR_gate,
    )


def _evaluate_ensemble_laps(
    points_3d: np.ndarray,
    ensemble: Sequence[tuple[float, VD.CarAeroChassisProfile]],
    *,
    surface_up_xyz: np.ndarray | None = None,
    trn_source=None,
    wing_setup: str,
    barometric_pressure: float,
    fuel_kg: float,
    xmode_source=None,
    maintrack_spline_pts: np.ndarray | None = None,
) -> tuple[dict[str, float], float, float]:
    """Independent 3D QSS evaluation across all classes WITH true 3D banking."""
    q = ALM.evaluate_3d_physics_qss(
        points_3d,
        surface_up_xyz=surface_up_xyz,
        trn_source=trn_source,
        ensemble=ensemble,
        wing_setup=wing_setup,
        barometric_pressure=barometric_pressure,
        fuel_kg=fuel_kg,
        xmode_source=xmode_source,
        maintrack_spline_pts=maintrack_spline_pts,
    )
    return q['class_lap_times_s'], float(q['weighted_lap_s']), float(q['min_gz_g'])


def _applied_surface_up(points, gate_normals, trn_source, trn_sampler):
    """Measure banking on the delivered line, on the same road level used for the audit."""
    if trn_source is None and trn_sampler is None:
        return _estimate_up_normals(points, gate_normals)
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    measured = TS.measure_surface(points, tangent, trn_source if trn_source is not None else trn_sampler)
    return measured['surface_up_xyz']


def _ocp_road_source(trn_source):
    if trn_source is None or hasattr(trn_source, 'query_surface'):
        return trn_source
    from . import terrain as TR
    source = TR.load_road_source(trn_source)
    if source is None:
        raise ValueError('Cannot resolve the supplied TRN for the OCP')
    return source


# ---------------------------------------------------------------------------
# Main Public Solver Entry Point
# ---------------------------------------------------------------------------
def solve_trajectory_ocp(
    points_3d: np.ndarray,
    normals_3d: np.ndarray,
    left_widths: np.ndarray,
    right_widths: np.ndarray,
    *,
    white_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    racing_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    track_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    runoff_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    car_params: VD.CarAeroChassisProfile | Mapping[str, float] | None = None,
    ensemble: Sequence[tuple[float, VD.CarAeroChassisProfile]] | None = None,
    peloton: Mapping[str, Sequence[VD.CarAeroChassisProfile]] | None = None,
    wing_setup: str = 'medium',
    barometric_pressure: float = 1.0,
    fuel_kg: float = 40.0,
    trn_source=None,
    trn_sampler=None,
    protected_mask: np.ndarray | None = None,
    gate_mask_pin: np.ndarray | None = None,
    car_half_width_m: float = 1.00,
    white_margin_m: float = 0.05,
    limit_margin_m: float = 0.02,
    wall_margin_m: float = 0.35,
    edge_buffer_m: float | None = None,
    max_kerb_encroach_m: float = DEFAULT_MAX_KERB_ENCROACH_M,
    max_kerb_step_m: float = 0.04,
    max_kerb_angle_deg: float = 8.0,
    limit_straights: bool = True,
    backend: str = 'auto',
    target_mesh_intervals: int | None = None,
    max_cpu_time_s: float | None = None,
    lambda_jump: float = 0.0,
    lambda_jerk: float = 0.0,
    despike_corridor: bool = True,
    refine_downforce: bool = False,
    native_signed: bool = False,
    xmode_source=None,
    maintrack_spline_pts: np.ndarray | None = None,
) -> OcpTrajectoryResult:
    """Solve 3D clothoid minimum-time racing-line OCP with exact Darboux physics and guarded fallback."""
    _ = (lambda_jump, lambda_jerk)  # Legacy parameters retired
    t_start = time.perf_counter()
    trn_source = _ocp_road_source(trn_source)
    terrain = trn_source if trn_source is not None else trn_sampler

    C0 = np.asarray(points_3d, dtype=float).copy()
    N0_in = np.asarray(normals_3d, dtype=float).copy()
    if C0.ndim != 2 or C0.shape[1] != 3 or len(C0) < 12 or not np.isfinite(C0).all():
        raise ValueError('solve_trajectory_ocp requires at least 12 finite 3D gate positions.')
    if backend not in ('auto', 'casadi', 'fallback', 'scipy'):
        raise ValueError(f'Unsupported OCP backend: {backend!r}')

    n_g = len(C0)
    nxz_len = np.maximum(np.hypot(N0_in[:, 0], N0_in[:, 2]), 1e-9)
    N0 = N0_in / nxz_len[:, None]

    # Combine protected_mask and gate_mask_pin cleanly
    prot_comb = np.zeros(n_g, dtype=bool)
    if protected_mask is not None:
        prot_comb |= np.asarray(protected_mask, dtype=bool)
    if gate_mask_pin is not None:
        prot_comb |= np.asarray(gate_mask_pin, dtype=bool)

    # Stage 0a: Exact two-zone corridor
    corridor = compute_trn_safe_corridor(
        C0,
        N0,
        left_widths,
        right_widths,
        white_lim_lr=white_lim_lr,
        racing_lim_lr=racing_lim_lr,
        track_lim_lr=track_lim_lr,
        runoff_lim_lr=runoff_lim_lr,
        trn_source=trn_source,
        trn_sampler=trn_sampler,
        car_half_width_m=car_half_width_m,
        white_margin_m=white_margin_m,
        limit_margin_m=limit_margin_m,
        wall_margin_m=wall_margin_m,
        edge_buffer_m=edge_buffer_m,
        max_kerb_encroach_m=max_kerb_encroach_m,
        max_kerb_step_m=max_kerb_step_m,
        max_kerb_angle_deg=max_kerb_angle_deg,
        protected_mask=prot_comb,
        despike=despike_corridor,
        native_signed=native_signed,
        racing_line_input=native_signed,
    )
    prot = corridor.protected_mask
    ens = list(ensemble) if ensemble is not None else default_representative_ensemble(peloton)
    if not ens or any(not math.isfinite(w) or w < 0 for w, _ in ens) or sum(w for w, _ in ens) <= 0:
        raise ValueError('OCP ensemble needs positive finite total weight')
    total_weight = sum(w for w, _ in ens)
    ens = [(w / total_weight, p) for w, p in ens if w > 0]
    if isinstance(car_params, VD.CarAeroChassisProfile):
        for i, (w, prof) in enumerate(ens):
            if prof.package == car_params.package and (prof.car == car_params.car or
                    not any(p.package == prof.package and p.car == car_params.car for _, p in ens)):
                ens[i] = (w, car_params)
                break

    jump_before = buildgraph_gate_jump_metrics(C0, protected_mask=prot)['p95_pct']
    laps_base, w_base, _ = _evaluate_ensemble_laps(
        C0, ens, surface_up_xyz=corridor.surface_up_xyz, trn_source=terrain,
        wing_setup=wing_setup, barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
        xmode_source=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
    )

    # Stage 0b: C^3 coordinate-free FLU Darboux reference spine & curvature-adaptive mesh
    ribbon = _build_darboux_ribbon(C0, N0, corridor, trn_source=trn_source, trn_sampler=trn_sampler)
    if target_mesh_intervals is None and len(ens) > 1:
        # Keep the joint collocation within the interactive solve budget. The adaptive density
        # and exact fork/join nodes still concentrate resolution in corners and crests.
        target_mesh_intervals = int(np.clip(round(ribbon.L_ref / 14.), 230, 355))
    if limit_straights and ribbon.reference_is_input and white_lim_lr is not None:
        white = ALM.normalize_lr_lanes(white_lim_lr, len(C0), native_signed=native_signed)
        ribbon.straight_spans = _straight_chord_spans(C0, N0, white, ribbon)
    s_nodes, pin_map = _build_adaptive_mesh(ribbon, prot, target_intervals=target_mesh_intervals)
    nhR, naR, naL, nhL = ribbon.eval_corridor_flu(s_nodes)
    fr_mesh = ribbon.dynamics_frame(s_nodes, nhR, nhL)
    for k_pin, (n_p, _) in pin_map.items():
        np_c = float(np.clip(n_p, nhR[k_pin], nhL[k_pin]))
        nhR[k_pin] = nhL[k_pin] = naR[k_pin] = naL[k_pin] = np_c

    # Stage 1a: Convex corridor-feasible Cartesian Heilmeier min-curvature + straight geodesic warmstart
    # PLUS same-corridor exact Min-Curvature benchmark (hard corridor)
    w_str_ws, str_runs_ws = _straight_core_profile(ribbon, s_nodes, pin_map)
    n_ws_asph = _solve_convex_path_qp(
        s_nodes, ribbon.L_ref, fr_mesh['r'], fr_mesh['e_n'], naR, naL,
        w_curv=1.0 + 2.0 * w_str_ws,
        w_len=2e-5 + 0.02 * w_str_ws,
        w_d3=0.15,
    )
    if str_runs_ws:
        tn_ws, tw_ws = _straight_geodesic_targets(
            n_ws_asph, s_nodes, ribbon.L_ref, fr_mesh['r'], fr_mesh['e_n'], naR, naL, str_runs_ws,
        )
        if np.any(tw_ws > 0.0):
            n_ws_asph = _solve_convex_path_qp(
                s_nodes, ribbon.L_ref, fr_mesh['r'], fr_mesh['e_n'], naR, naL,
                w_curv=1.0 + 4.0 * w_str_ws,
                w_len=2e-5 + 0.02 * w_str_ws,
                w_d3=0.15,
                n_init=n_ws_asph,
                w_anchor=0.02 * tw_ws,
                n_anchor=tn_ws,
            )
    # Exact Heilmeier Min-Curvature over the same hard corridor for fair benchmarking
    n_mc_hard = _solve_convex_path_qp(
        s_nodes, ribbon.L_ref, fr_mesh['r'], fr_mesh['e_n'], nhR, nhL,
        w_len=np.full(len(s_nodes), 1e-6), w_d3=0.05,
    )

    h_mesh = np.diff(np.r_[s_nodes, s_nodes[0] + ribbon.L_ref])
    s_mid = (s_nodes + h_mesh / 3.) % ribbon.L_ref
    kh_mid = np.interp(s_mid, ribbon.s_fine, np.abs(ribbon.Omega_z), period=ribbon.L_ref)

    def aero_at(profile, setup, stations, curvature):
        if xmode_source is None:
            return None
        front, rear = VD.build_aero_activation_map(stations, ribbon.L_ref, profile, xmode_map=xmode_source,
                                                   kappa_h=curvature, maintrack_spline_pts=maintrack_spline_pts)
        cl, cd = profile.aero_coefficients(setup, front_open=front, rear_open=rear)
        return (np.broadcast_to(cl, stations.shape) * profile.q_aero * barometric_pressure,
                np.broadcast_to(cd, stations.shape) * profile.q_drag * barometric_pressure)

    model_terms = []
    for i, (weight, profile) in enumerate(ens):
        params = car_params if i == 0 and isinstance(car_params, Mapping) else profile
        setup = VD.ai_wing_setup(profile.package, wing_setup)
        vehicle = _build_vehicle_model(params, ens, wing_setup=setup,
                                       barometric_pressure=barometric_pressure, fuel_kg=fuel_kg)
        model_terms.append((weight, vehicle, aero_at(profile, setup, s_nodes, np.abs(fr_mesh['Omega_z'])),
                            aero_at(profile, setup, s_mid, kh_mid)))
    _, veh, aero_node_arg, aero_mid_arg = model_terms[0]

    def _pack_simple_sol(n_vec: np.ndarray) -> dict[str, np.ndarray]:
        chi_v, kap_v, uk_v = _path_kinematics_from_n(n_vec, s_nodes, ribbon.L_ref, fr_mesh['Omega_z'])
        qss_v = _solve_3d_qss_on_mesh(
            s_nodes, ribbon.L_ref, fr_mesh, n_vec, chi_v, kap_v, veh,
            qa_cl_vec=aero_node_arg[0] if aero_node_arg is not None else None,
            qd_cd_vec=aero_node_arg[1] if aero_node_arg is not None else None,
        )
        h_v = np.diff(np.r_[s_nodes, s_nodes[0] + ribbon.L_ref])
        s_m = (s_nodes + (1.0 / 3.0) * h_v) % ribbon.L_ref
        s_e = np.r_[s_nodes, s_nodes[0] + ribbon.L_ref]
        n_m = CubicSpline(s_e, np.r_[n_vec, n_vec[0]], bc_type='periodic')(s_m)
        return dict(
            n=n_vec, n_mid=n_m, chi=chi_v, v=qss_v['v'], kappa=kap_v, u_kappa=uk_v,
            sigL=np.maximum(0.0, n_vec - naL), sigR=np.maximum(0.0, naR - n_vec),
        )

    ws_mapped = _map_ribbon_solution_to_gates(
        ribbon, s_nodes, _pack_simple_sol(n_ws_asph), C0, N0, corridor,
        trn_source=trn_source, trn_sampler=trn_sampler, car_half_width_m=car_half_width_m,
        refine_buildgraph=False,
    )
    mc_mapped = _map_ribbon_solution_to_gates(
        ribbon, s_nodes, _pack_simple_sol(n_mc_hard), C0, N0, corridor,
        trn_source=trn_source, trn_sampler=trn_sampler, car_half_width_m=car_half_width_m,
        refine_buildgraph=False,
    )
    laps_ws, w_ws, gz_ws = _evaluate_ensemble_laps(
        ws_mapped['points_3d'], ens, surface_up_xyz=ws_mapped['surface_up_xyz'], trn_source=terrain,
        wing_setup=wing_setup, barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
        xmode_source=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
    )
    laps_mc, w_mc, _ = _evaluate_ensemble_laps(
        mc_mapped['points_3d'], ens, surface_up_xyz=mc_mapped['surface_up_xyz'], trn_source=terrain,
        wing_setup=wing_setup, barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
        xmode_source=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
    )

    # The local solver keeps the topology of its start. The input line is a smooth
    # complete lap and gives the better optimum on finished tracks. A synthesised
    # input can be slower than minimum curvature. Then solve from both.
    starts = [n_ws_asph]
    if ribbon.reference_is_input:
        starts.insert(0, np.clip(np.interp(s_nodes, ribbon.gate_s, ribbon.gate_n_flu, period=ribbon.L_ref),
                                 nhR, nhL))
        if w_base <= w_mc:
            starts.pop()

    def _clock(line):
        return _evaluate_ensemble_laps(
            line['points_3d'], ens, surface_up_xyz=line['surface_up_xyz'], trn_source=terrain,
            wing_setup=wing_setup, barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
            xmode_source=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
        )[1]

    # Stage 2A & 2B: CasADi/IPOPT 3D Clothoid OCP
    cand_mapped = None
    cand_sol_raw = None
    backend_used = 'fallback_warmstart'
    solver_tier = 'fallback_warmstart'
    ipopt_status = 'not_run'
    ipopt_stages = {}
    converged = False
    iters = 0

    try_casadi = (backend == 'casadi') or (backend == 'auto' and has_casadi())
    if try_casadi:
        for n_start in starts:
            try:
                ca_out = _solve_casadi_radau_ocp(
                    ribbon, s_nodes, pin_map, n_start, veh, max_cpu_time_s=max_cpu_time_s,
                    aero_node=aero_node_arg, aero_mid=aero_mid_arg, model_terms=model_terms,
                )
                if cand_mapped is None:
                    ipopt_status = str(ca_out['ipopt_status'])
                    ipopt_stages = ca_out.get('stage_statuses', {})
                    iters = int(ca_out['iterations'])
                if ca_out['converged'] and ca_out['sol'] is not None:
                    mapped = _map_ribbon_solution_to_gates(
                        ribbon, s_nodes, ca_out['sol'], C0, N0, corridor,
                        trn_source=trn_source, trn_sampler=trn_sampler, car_half_width_m=car_half_width_m,
                    )
                    if ribbon.reference_is_input:
                        # The refinement starts at a fixed 42 % gate jump, below the
                        # 46-54 % of official lines, and can cost over a second.
                        # Keep it only when the independent clock agrees.
                        plain = _map_ribbon_solution_to_gates(
                            ribbon, s_nodes, ca_out['sol'], C0, N0, corridor,
                            trn_source=trn_source, trn_sampler=trn_sampler, car_half_width_m=car_half_width_m,
                            refine_buildgraph=False,
                        )
                        if (np.any(np.abs(plain['alpha_m'] - mapped['alpha_m']) > 1e-6)
                                and _clock(plain) < _clock(mapped)):
                            mapped = plain
                    if np.all(np.isfinite(mapped['alpha_m'])) and (
                            cand_mapped is None or _clock(mapped) < _clock(cand_mapped)):
                        cand_mapped = mapped
                        cand_sol_raw = ca_out['sol']
                        ipopt_status = str(ca_out['ipopt_status'])
                        ipopt_stages = ca_out.get('stage_statuses', {})
                        iters = int(ca_out['iterations'])
                        backend_used = 'casadi'
                        solver_tier = str(ca_out['solver_tier'])
                        converged = True
            except Exception as exc:
                if cand_mapped is None:
                    ipopt_status = f'casadi_error: {exc}'

    # Guarded deterministic 2-step 3D convex fallback (never silent!)
    need_fallback = (
        backend in ('fallback', 'scipy')
        or (backend == 'auto' and (cand_mapped is None or not converged))
    )
    if need_fallback:
        try:
            fb_out = _solve_fallback_2step_3d(ribbon, s_nodes, pin_map, n_ws_asph, veh, model_terms=model_terms)
            if fb_out['sol'] is not None:
                mapped_fb = _map_ribbon_solution_to_gates(
                    ribbon, s_nodes, fb_out['sol'], C0, N0, corridor,
                    trn_source=trn_source, trn_sampler=trn_sampler, car_half_width_m=car_half_width_m,
                )
                if np.all(np.isfinite(mapped_fb['alpha_m'])):
                    cand_mapped = mapped_fb
                    cand_sol_raw = fb_out['sol']
                    backend_used = 'fallback_2step_3d'
                    solver_tier = 'fallback_2step_3d'
                    converged = bool(fb_out['converged'])
                    iters = int(fb_out['iterations'])
                    if ipopt_status == 'not_run':
                        ipopt_status = str(fb_out['ipopt_status'])
                    else:
                        ipopt_status += ', fallback_2step_3d'
        except Exception as exc:
            ipopt_status = f'{ipopt_status}; fallback_error: {exc}'
            cand_mapped = None

    # Honest safe-rollback guard using independent 3D QSS + BuildGraph straight-weave check!
    fell_back = False
    if cand_mapped is None:
        chosen = ws_mapped
        chosen_sol = _pack_simple_sol(n_ws_asph)
        laps_final, w_final, min_gz = laps_ws, w_ws, gz_ws
        backend_used = 'fallback_warmstart'
        solver_tier = 'fallback_warmstart'
        ipopt_status += ', fallback_warmstart'
        converged = False
        fell_back = True
    else:
        laps_cand, w_cand, gz_cand = _evaluate_ensemble_laps(
            cand_mapped['points_3d'], ens, surface_up_xyz=cand_mapped['surface_up_xyz'], trn_source=terrain,
            wing_setup=wing_setup, barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
            xmode_source=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
        )
        bg_cand = ALM.evaluate_buildgraph_audit(cand_mapped['points_3d'], protected_mask=prot)
        checkerboard_detected = (
            bg_cand['straight_alt_rate'] > 0.78 and bg_cand['bgj190_p95_pct'] > 65.0
        )
        # Never accept a candidate slower than feasible Stage 1 warmstart (unless within tiny 0.05 s noise)
        # or hiding checkerboard oscillations — AND NEVER replace a faster CasADi solution with a slower fallback!
        if checkerboard_detected or (w_cand > w_ws + 0.05):
            # Try fallback_2step_3d if we haven't already
            if solver_tier != 'fallback_2step_3d' and backend == 'auto':
                try:
                    fb2 = _solve_fallback_2step_3d(ribbon, s_nodes, pin_map, n_ws_asph, veh, model_terms=model_terms)
                    m_fb2 = _map_ribbon_solution_to_gates(
                        ribbon, s_nodes, fb2['sol'], C0, N0, corridor,
                        trn_source=trn_source, trn_sampler=trn_sampler, car_half_width_m=car_half_width_m,
                    )
                    if not np.all(np.isfinite(m_fb2['alpha_m'])):
                        raise RuntimeError('fallback_2step_3d produced non-finite offsets')
                    bg_fb2 = ALM.evaluate_buildgraph_audit(m_fb2['points_3d'], protected_mask=prot)
                    if bg_fb2['straight_alt_rate'] > 0.78 and bg_fb2['bgj190_p95_pct'] > 65.0:
                        raise RuntimeError('fallback_2step_3d checkerboard detected')
                    laps_fb2, w_fb2, gz_fb2 = _evaluate_ensemble_laps(
                        m_fb2['points_3d'], ens, surface_up_xyz=m_fb2['surface_up_xyz'], trn_source=terrain,
                        wing_setup=wing_setup, barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
                        xmode_source=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
                    )
                    if w_fb2 <= w_ws + 0.02 and (checkerboard_detected or w_fb2 < w_cand - 0.02):
                        chosen = m_fb2
                        chosen_sol = fb2['sol']
                        laps_final, w_final, min_gz = laps_fb2, w_fb2, gz_fb2
                        backend_used = 'fallback_2step_3d'
                        solver_tier = 'fallback_2step_3d'
                        iters = int(fb2.get('iterations', iters))
                        ipopt_status += ', fallback_2step_3d'
                        converged = bool(fb2.get('converged', True))
                        fell_back = False
                    else:
                        raise RuntimeError('fallback_2step_3d did not improve over candidate/warmstart')
                except Exception:
                    chosen = ws_mapped
                    chosen_sol = _pack_simple_sol(n_ws_asph)
                    laps_final, w_final, min_gz = laps_ws, w_ws, gz_ws
                    backend_used = 'fallback_warmstart'
                    solver_tier = 'fallback_warmstart'
                    iters = 0
                    ipopt_status += ', fallback_warmstart'
                    converged = False
                    fell_back = True
            else:
                chosen = ws_mapped
                chosen_sol = _pack_simple_sol(n_ws_asph)
                laps_final, w_final, min_gz = laps_ws, w_ws, gz_ws
                backend_used = 'fallback_warmstart'
                solver_tier = 'fallback_warmstart'
                iters = 0
                ipopt_status += ', fallback_warmstart'
                converged = False
                fell_back = True
        else:
            chosen = cand_mapped
            chosen_sol = cand_sol_raw
            laps_final, w_final, min_gz = laps_cand, w_cand, gz_cand

    # Fold-over margin verification along chosen continuous solution
    min_fold = float(np.min(1.0 - chosen_sol['n'] * fr_mesh['Omega_z']))
    corridor.fold_margin_min = min_fold

    # Optional downforce refinement
    refined_level = None
    if refine_downforce:
        pel_map: dict[str, list[VD.CarAeroChassisProfile]] = {}
        if peloton:
            for k, v in peloton.items():
                pel_map[k] = list(v)
        else:
            for _, prof in ens:
                pel_map.setdefault(prof.package, []).append(prof)
        df_res = VD.optimize_track_downforce(
            ALM.build_qss_grid_with_banking(chosen['points_3d'], surface_up_xyz=chosen['surface_up_xyz'],
                                            trn_source=terrain),
            pel_map, xmode_map=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
            barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
        )
        refined_level = str(df_res['optimal_level'])

    # Full quantitative motorsport quality audit
    quality = ALM.evaluate_line_quality(
        chosen['points_3d'],
        ref_points_3d=C0,
        ref_normals_3d=N0,
        surface_up_xyz=chosen['surface_up_xyz'],
        white_lim_lr=white_lim_lr,
        racing_lim_lr=racing_lim_lr,
        track_lim_lr=track_lim_lr,
        runoff_lim_lr=runoff_lim_lr,
        protected_mask=prot,
        trn_source=trn_source,
        ensemble=ens,
        wing_setup=wing_setup,
        barometric_pressure=barometric_pressure,
        fuel_kg=fuel_kg,
        baseline_points_3d=C0,
        min_curv_points_3d=mc_mapped['points_3d'],
        native_signed=native_signed,
        car_half_width_m=car_half_width_m,
        max_kerb_encroach_m=max_kerb_encroach_m,
        xmode_source=xmode_source,
        maintrack_spline_pts=maintrack_spline_pts,
    )
    if trn_source is None and terrain is not None and isinstance(quality, dict):
        cmp_q = quality.setdefault('comparisons', {})
        cmp_q['vs_baseline'] = dict(
            weighted_delta_s=round(w_final - w_base, 4),
            class_deltas_s={k: round(laps_final[k] - laps_base[k], 4) for k in laps_final if k in laps_base},
        )
        cmp_q['vs_min_curvature'] = dict(
            weighted_delta_s=round(w_final - w_mc, 4),
            class_deltas_s={k: round(laps_final[k] - laps_mc[k], 4) for k in laps_final if k in laps_mc},
        )
        quality.setdefault('pass_gates', {})['beats_min_curvature'] = bool((w_final - w_mc) < 0.0)
    quality['optimizer_objective'] = dict(
        criterion='weighted_lap_time', shared_path=True, ipopt_stages=ipopt_stages,
        ipopt_time_budget_s=max_cpu_time_s,
        vehicles=[dict(package=p.package, car=p.car, weight=w, vtf_source=p.vtf_source) for w, p in ens],
        class_weights={key: sum(w for w, p in ens if p.package == key) for key in sorted({p.package for _, p in ens})})
    bg_q = quality['buildgraph']
    if 'bank_section_valid' in fr_mesh:
        valid = fr_mesh['bank_section_valid']
        quality['optimizer_banking'] = dict(source='trn', sections=len(s_nodes),
                                            lateral_samples_per_section=valid.shape[0],
                                            measured=int(valid.sum()), total=int(valid.size))
    dt = time.perf_counter() - t_start

    return OcpTrajectoryResult(
        alpha_m=chosen['alpha_m'],
        points_3d=chosen['points_3d'],
        surface_normals_3d=chosen['surface_up_xyz'],
        corridor=corridor,
        backend_used=backend_used,
        converged=converged,
        fell_back_to_warmstart=fell_back,
        solve_time_s=float(dt),
        iterations=iters,
        solver_status=ipopt_status,
        jump_before_p95_pct=float(jump_before),
        jump_after_p95_pct=float(bg_q['bgj190_p95_pct']),
        jump_after_median_pct=float(bg_q['bgj190_p50_pct']),
        class_lap_times_before_s=laps_base,
        class_lap_times_after_s=laps_final,
        weighted_lap_before_s=float(w_base),
        weighted_lap_after_s=float(w_final),
        downforce_level=str(wing_setup),
        refined_downforce_level=refined_level,
        solver_tier=solver_tier,
        ipopt_status=ipopt_status,
        lap_time_qss_s=float(w_final),
        lap_time_min_curv_qss_s=float(w_mc),
        lap_time_vs_min_curv_s=float(w_final - w_mc),
        gate_normals_3d=chosen['gate_normals_3d'],
        speed_profile_mps=chosen['speed_mps'],
        curvature_profile_inv_m=chosen['kappa_inv_m'],
        kerb_slack_left_m=chosen['sigL_m'],
        kerb_slack_right_m=chosen['sigR_m'],
        min_gz_g=float(min_gz),
        min_fold_factor=float(min_fold),
        metrics=quality,
    )


def solve_and_shift_aispline(
    aispline_root: ET.Element,
    *,
    peloton: Mapping[str, Sequence[VD.CarAeroChassisProfile]] | None = None,
    ensemble: Sequence[tuple[float, VD.CarAeroChassisProfile]] | None = None,
    wing_setup: str = 'medium',
    barometric_pressure: float = 1.0,
    fuel_kg: float = 40.0,
    trn_source=None,
    trn_sampler=None,
    backend: str = 'auto',
    edge_buffer_m: float | None = None,
    max_kerb_encroach_m: float = DEFAULT_MAX_KERB_ENCROACH_M,
    stencil_radius: int = 1,
    optimize_pace: bool = False,
    refine_downforce: bool = True,
    max_cpu_time_s: float | None = None,
    target_mesh_intervals: int | None = None,
    xmode_source=None,
    maintrack_spline_pts: np.ndarray | None = None,
) -> tuple[ET.Element, OcpTrajectoryResult]:
    """Optimize 3D racing line on an AISpline XML root, apply T-03 3D gate shift, and refine L*."""
    from . import gate_shift as AP

    out_root = copy.deepcopy(aispline_root)
    routes = out_root.find('routes')
    main = next(r for r in routes if r.get('type') == 'track')
    links = {int(e.get('id')): e for e in out_root.find('links')}
    ids = [int(links[i].get('to_gate')) for i in range(int(main.get('from_link')), int(main.get('to_link')) + 1)]
    gates = {int(g.get('id')): g for g in out_root.find('gates')}

    P3 = np.array([[float(gates[i].find('position').get(c)) for c in 'xyz'] for i in ids], dtype=float)
    N3 = np.array([[float(gates[i].find('normal').get(c)) for c in 'xyz'] for i in ids], dtype=float)

    baseline = ALM.read_aispline_corridor_geometry(aispline_root)
    offsets = np.where(np.isfinite(baseline['racing_line']), baseline['racing_line'], 0.)
    bounds = {k: baseline[k] for k in ('white_line', 'racing_limit', 'track_limit', 'run_off')}
    bounds = {k: v if v is not None and np.isfinite(v).all() else None for k,v in bounds.items()}
    line_in, normal_in, bounds = TS.native_racing_frame(P3, N3, offsets, bounds)
    wht_lr, rac_lr, trk_lr, run_lr = (bounds[k] for k in ('white_line', 'racing_limit', 'track_limit', 'run_off'))
    fallback_lr = trk_lr if trk_lr is not None else rac_lr
    if fallback_lr is None:
        raise ValueError('AISpline gates require at least track_limit or racing_limit waypoints.')

    prot_mask = protected_fork_join_mask(out_root, ids, stencil_radius=stencil_radius)
    prot_ids = {gid for gid, m in zip(ids, prot_mask) if m}

    trn_source = _ocp_road_source(trn_source)
    if trn_sampler is None and trn_source is not None:
        trn_sampler = TS.GateSurfaceSampler(trn_source)
    terrain = trn_source if trn_source is not None else trn_sampler

    res = solve_trajectory_ocp(
        line_in,
        normal_in,
        np.abs(fallback_lr[:, 0]),
        np.abs(fallback_lr[:, 1]),
        white_lim_lr=wht_lr,
        racing_lim_lr=rac_lr,
        track_lim_lr=trk_lr,
        runoff_lim_lr=run_lr,
        ensemble=ensemble,
        peloton=peloton,
        wing_setup=wing_setup,
        barometric_pressure=barometric_pressure,
        fuel_kg=fuel_kg,
        trn_source=trn_source,
        trn_sampler=trn_sampler,
        protected_mask=prot_mask,
        edge_buffer_m=edge_buffer_m,
        max_kerb_encroach_m=max_kerb_encroach_m,
        backend=backend, max_cpu_time_s=max_cpu_time_s, target_mesh_intervals=target_mesh_intervals,
        refine_downforce=False,
        native_signed=True,
        xmode_source=xmode_source,
        maintrack_spline_pts=maintrack_spline_pts,
    )

    # Apply exact T-03 discrete 3D gate shift (position.y from TRN + gate.normal reorientation + world limit preservation)
    # Full transfer also tests the 2 m body envelope on the native gates.
    effective_need = 1.0 if optimize_pace else 0.0
    applied = AP.shift_route_gates(
        gates,
        ids,
        res.alpha_m,
        effective_need,
        trn_sampler=trn_sampler,
        protected_ids=prot_ids,
        reorient_normals=True,
    )

    transfer_report = None
    if trn_source is not None:
        from . import gate_transfer as transfer
        from .line_guard import _guard_shifted_gate_planes
        guard = _guard_shifted_gate_planes(aispline_root, out_root, ids, applied, min_clearance_m=effective_need)
        settings = dict(trn_source=trn_source, ensemble=ensemble, peloton=peloton, wing_setup=wing_setup,
                        barometric_pressure=barometric_pressure, fuel_kg=fuel_kg, xmode_source=xmode_source,
                        maintrack_spline_pts=maintrack_spline_pts)
        out_root, applied, _, transfer_report = transfer.select(
            aispline_root, out_root, res.alpha_m, applied, guard, guard=_guard_shifted_gate_planes,
            sampler=trn_sampler, protected=prot_mask, need=effective_need, model=settings,
            max_kerb_encroach_m=max_kerb_encroach_m, optimize_pace=optimize_pace,
            verify_pace=optimize_pace, lo_bounds=res.corridor.lo_alpha, hi_bounds=res.corridor.hi_alpha)
        gates = {int(g.get('id')): g for g in out_root.find('gates')}
    P_after = np.array([[float(gates[i].find('position').get(c)) for c in 'xyz'] for i in ids], dtype=float)
    N_after = np.array([[float(gates[i].find('normal').get(c)) for c in 'xyz'] for i in ids], dtype=float)
    res.points_3d = P_after
    res.gate_normals_3d = N_after
    ens = list(ensemble) if ensemble is not None else default_representative_ensemble(peloton)
    altered = not np.array_equal(applied, res.alpha_m)
    g = ALM.read_aispline_corridor_geometry(out_root)
    line = g['racing_points']
    lane_rotation = (N_after-N3)*offsets[:, None]
    if altered or np.any(np.linalg.norm(lane_rotation, axis=1) > 1e-5) or not np.isfinite(baseline['racing_line']).all():
        # A partial application is a new path. Optimizer state profiles and its
        # continuous fold certificate are valid only on the proposed solution.
        res.surface_normals_3d = _applied_surface_up(line, N_after, trn_source, trn_sampler)
        audit = ALM.evaluate_line_quality(
            line, ref_points_3d=P_after, ref_normals_3d=N_after, surface_up_xyz=res.surface_normals_3d,
            white_lim_lr=g['white_line'], racing_lim_lr=g['racing_limit'], track_lim_lr=g['track_limit'],
            runoff_lim_lr=g['run_off'], protected_mask=prot_mask, trn_source=trn_source,
            ensemble=ens, wing_setup=wing_setup, barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
            max_kerb_encroach_m=max_kerb_encroach_m, native_signed=True,
            racing_line_known=np.isfinite(g['racing_line']),
            xmode_source=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
        )
        qss = audit['qss_3d']
        laps_post, w_post, gz_post = qss['class_lap_times_s'], qss['weighted_lap_s'], qss['min_gz_g']
        base_line = baseline['racing_points']
        base_qss = ALM.evaluate_3d_physics_qss(
            base_line, surface_up_xyz=_applied_surface_up(base_line, N3, trn_source, trn_sampler), trn_source=terrain,
            ensemble=ens, wing_setup=wing_setup, barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
            xmode_source=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
        )
        res.class_lap_times_before_s = base_qss['class_lap_times_s']
        res.weighted_lap_before_s = base_qss['weighted_lap_s']
        audit['comparisons']['vs_baseline'] = dict(
            weighted_delta_s=round(w_post-res.weighted_lap_before_s,4),
            primary_delta_s=round(qss['primary_lap_s']-base_qss['primary_lap_s'],4),
            class_deltas_s={k:round(v-res.class_lap_times_before_s[k],4) for k,v in laps_post.items()},
        )
        delta = round(w_post - res.lap_time_min_curv_qss_s, 4)
        audit['comparisons']['vs_min_curvature'] = dict(weighted_delta_s=delta)
        audit['pass_gates']['beats_min_curvature'] = delta < 0.
        changed = applied != res.alpha_m
        audit['gate_shift'] = dict(
            status=('applied' if not altered else 'partially_applied') if np.any(applied) else 'baseline_retained',
            changed_proposals=int(np.count_nonzero(changed)),
            rejected_gates=int(np.count_nonzero(changed & (applied == 0))),
            reduced_gates=int(np.count_nonzero(changed & (applied != 0))),
            solver_min_fold_factor=res.min_fold_factor,
        )
        for key in ('optimizer_banking', 'optimizer_objective'):
            if key in res.metrics:
                audit[key] = res.metrics[key]
        res.metrics = audit
        res.min_fold_factor = res.corridor.fold_margin_min = None
        res.speed_profile_mps = res.curvature_profile_inv_m = None
        res.kerb_slack_left_m = res.kerb_slack_right_m = None
    else:
        laps_post, w_post, gz_post = _evaluate_ensemble_laps(
            line, ens, surface_up_xyz=res.surface_normals_3d, trn_source=terrain,
            wing_setup=wing_setup, barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
            xmode_source=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
        )
    if transfer_report is not None:
        res.metrics['transfer'] = transfer_report
    res.alpha_m = applied
    j_post = buildgraph_gate_jump_metrics(line, protected_mask=prot_mask)
    res.jump_after_p95_pct = float(j_post['p95_pct'])
    res.jump_after_median_pct = float(j_post['median_pct'])

    res.class_lap_times_after_s = laps_post
    res.weighted_lap_after_s = w_post
    res.lap_time_qss_s = w_post
    res.lap_time_vs_min_curv_s = w_post - res.lap_time_min_curv_qss_s
    res.min_gz_g = gz_post

    if refine_downforce:
        pel_map: dict[str, list[VD.CarAeroChassisProfile]] = {}
        if peloton:
            for k, v in peloton.items():
                pel_map[k] = list(v)
        else:
            for _, prof in ens:
                pel_map.setdefault(prof.package, []).append(prof)
        df_res = VD.optimize_track_downforce(
            (VD.sample_track_grid_5m(out_root, trn_source=terrain) if terrain is not None
             else ALM.build_qss_grid_with_banking(line, surface_up_xyz=res.surface_normals_3d)),
            pel_map, xmode_map=xmode_source, maintrack_spline_pts=maintrack_spline_pts,
            barometric_pressure=barometric_pressure, fuel_kg=fuel_kg,
        )
        res.refined_downforce_level = str(df_res['optimal_level'])

    return out_root, res
