"""Quantitative motorsport racing-line quality metrics, BuildGraph audit, and 3D QSS evaluation.

Evaluation of an F1 25 racing line with measured and diagnostic modes.
  - Native BuildGraph cubic curvature & knot jump audit (BGj190, 2m |dk/ds|, Nyquist check,
    node+0xbc vs cubic consistency, and real curvature_jump_points for diagnostics).
  - Straight-line discipline (geodesic chord RMS/max, weave amplitude, curvature flips/100m,
    and |R_bc| == 500 m straight coverage).
  - Hard corridor safety & kerb usage (white_line, racing_limit, track_limit, run_off, TRN).
  - Corner segmentation, Type 1/2/3 classification, apex timing alpha_apex, entry/exit
    asymmetry k_in/k_out, and threshold vs trail braking metrics.
  - Independent 3D QSS multi-class physics evaluation (F1 2025, F1 2026, F2 2025) with true
    3D banking and vertical crest normal-load tracking (min_gz_g).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Mapping, Sequence

import numpy as np

from . import dynamics as VD
from . import native_ai_curve as NC
from . import native_endpoint_radius as NR

from ...core.qss import GRAVITY


def _clean_closed_xyz(points_3d: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_3d, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 4 or not np.isfinite(pts).all():
        raise ValueError('Closed 3D route requires at least 4 finite (N, 3) XYZ points.')
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-9:
        pts = pts[:-1]
    if len(pts) < 4:
        raise ValueError('Closed 3D route requires at least 4 distinct XYZ points.')
    return pts


def normalize_lr_lanes(
    lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None,
    n: int,
    *, native_signed: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Normalize (N, 2) or (left, right) boundary arrays into signed (left <= right) F1 25 offsets.

    In F1 25 `.aispline` coordinates along right-pointing `gate.normal`:
      left_signed <= right_signed (typically left_signed < 0 < right_signed, though left_signed
      may be slightly positive if the gate sits past the left white line onto an exit kerb).
    If unsigned positive widths `(w_left >= 0, w_right >= 0)` are provided (detected cleanly by
    `median(left) > 0 and min(left) >= 0 and min(right) >= 0`), `left` is negated automatically.
    """
    if lim_lr is None:
        return None
    if isinstance(lim_lr, tuple) and len(lim_lr) == 2:
        l_arr = np.asarray(lim_lr[0], dtype=float).ravel()
        r_arr = np.asarray(lim_lr[1], dtype=float).ravel()
    else:
        arr = np.asarray(lim_lr, dtype=float)
        if arr.ndim != 2 or arr.shape != (n, 2):
            raise ValueError(f'Boundary array must have shape ({n}, 2), got {arr.shape}.')
        l_arr = arr[:, 0].copy()
        r_arr = arr[:, 1].copy()
    if len(l_arr) != n or len(r_arr) != n:
        raise ValueError(f'Boundary arrays must have length {n}, got ({len(l_arr)}, {len(r_arr)}).')
    if not native_signed and np.median(l_arr) > 0 and np.min(l_arr) >= 0 and np.min(r_arr) >= 0:
        l_arr = -l_arr
    return l_arr, r_arr


def _estimate_up_normals(points_3d: np.ndarray, normals_3d: np.ndarray | None = None) -> np.ndarray:
    pts = _clean_closed_xyz(points_3d)
    n = len(pts)
    if normals_3d is None:
        return np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
    nrm = np.asarray(normals_3d, dtype=float)
    fwd = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    t = fwd / np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-9)
    # Right-hand F1 normal n_F1 = t x up -> up = n_F1 x t
    up = np.cross(nrm, t)
    un = np.linalg.norm(up, axis=1, keepdims=True)
    bad = un[:, 0] < 1e-6
    up = np.divide(up, np.maximum(un, 1e-9))
    up[bad] = np.array([0.0, 1.0, 0.0])
    return np.where(up[:, 1:2] < 0.0, -up, up)


def _gaussian_periodic(arr: np.ndarray, sigma: float) -> np.ndarray:
    x = np.asarray(arr, dtype=float)
    if sigma <= 1e-6 or len(x) < 3:
        return x.copy()
    rad = max(1, int(round(3.5 * sigma)))
    rad = min(rad, len(x) - 1)
    g = np.arange(-rad, rad + 1, dtype=float)
    ker = np.exp(-0.5 * (g / sigma) ** 2)
    ker /= float(np.sum(ker))
    return np.convolve(np.pad(x, rad, mode='wrap'), ker, mode='valid')


def sample_buildgraph_uniform(
    points_3d: np.ndarray,
    *,
    step_m: float = 2.0,
    sub_per_seg: int = 12,
) -> dict[str, np.ndarray | float]:
    """Sample exact native BuildGraph 3D cubic spline onto a uniform arc-length grid."""
    pts = _clean_closed_xyz(points_3d)
    n = len(pts)
    wrapped = np.vstack([pts[-1:], pts, pts[:2]])
    coeff = NC.coefficients(wrapped)

    sub = max(4, int(sub_per_seg))
    u = np.linspace(0.0, 1.0, sub, endpoint=False)
    seg_idx = np.repeat(np.arange(n), sub)
    u_all = np.tile(u, n)
    sel = coeff[seg_idx]
    pos = NC.evaluate(sel, u_all, 0)
    d1 = NC.evaluate(sel, u_all, 1)
    d2 = NC.evaluate(sel, u_all, 2)

    spd_xz = np.maximum(np.hypot(d1[:, 0], d1[:, 2]), 1e-9)
    # F1 25 planar XZ signed curvature: + right turn, - left turn
    k_signed_fine = (d1[:, 0] * d2[:, 2] - d1[:, 2] * d2[:, 0]) / (spd_xz ** 3)

    pos_loop = np.vstack([pos, pos[:1]])
    ds_fine = np.linalg.norm(np.diff(pos_loop, axis=0), axis=1)
    s_fine = np.r_[0.0, np.cumsum(ds_fine[:-1])]
    total_len = float(np.sum(ds_fine))

    n_unif = max(16, int(round(total_len / float(step_m))))
    ds_u = total_len / n_unif
    s_u = np.arange(n_unif, dtype=float) * ds_u

    s_ext = np.r_[s_fine, total_len]
    pts_u = np.column_stack([
        np.interp(s_u, s_ext, np.r_[pos[:, c], pos[0, c]]) for c in range(3)
    ])
    k_u = np.interp(s_u, s_ext, np.r_[k_signed_fine, k_signed_fine[0]])
    t_xz = np.column_stack([
        np.interp(s_u, s_ext, np.r_[d1[:, 0] / spd_xz, d1[0, 0] / spd_xz[0]]),
        np.interp(s_u, s_ext, np.r_[d1[:, 2] / spd_xz, d1[0, 2] / spd_xz[0]]),
    ])
    t_xz /= np.maximum(np.linalg.norm(t_xz, axis=1, keepdims=True), 1e-9)

    dkds_u = (np.roll(k_u, -1) - np.roll(k_u, 1)) / (2.0 * ds_u)
    d2kds2_u = (np.roll(k_u, -1) - 2.0 * k_u + np.roll(k_u, 1)) / (ds_u ** 2)
    gate_s = s_fine[::sub]

    return dict(
        stations_m=s_u,
        ds_m=ds_u,
        total_length_m=total_len,
        points_3d=pts_u,
        tangent_xz=t_xz,
        kappa_signed=k_u,
        dkds=dkds_u,
        d2kds2=d2kds2_u,
        gate_stations_m=gate_s,
    )


def build_qss_grid_with_banking(
    points_3d,
    *,
    trn_source=None,
    surface_up_xyz: np.ndarray | None = None,
    normals_3d: np.ndarray | None = None,
    step_m: float = VD.STEP_M,
) -> dict:
    """Prefer a local TRN measurement. Preserve explicit gate frames for older callers."""
    grid = VD.sample_track_grid_5m(points_3d, step_m=step_m, closed=True, trn_source=trn_source, native_curve=True)
    if trn_source is not None or isinstance(points_3d, dict) or (surface_up_xyz is None and normals_3d is None):
        return grid
    if isinstance(points_3d, ET.Element):
        pts = read_aispline_corridor_geometry(points_3d)['racing_points']
    else:
        pts = _clean_closed_xyz(points_3d)
    up = np.asarray(surface_up_xyz, float) if surface_up_xyz is not None else _estimate_up_normals(pts, normals_3d)
    if up.shape != pts.shape or not np.isfinite(up).all():
        return grid
    up = np.where(up[:, 1:2] < 0, -up, up)
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
    gate_s = grid.get('gate_stations_m')
    if gate_s is None:
        gate_s = np.r_[0., np.cumsum(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1))]
    station_up = np.column_stack([np.interp(grid['stations_m'], gate_s, np.r_[up[:,i], up[0,i]])
                                  for i in range(3)])
    from .track_surface_grid import upward_surface_bank
    bank, valid = upward_surface_bank(grid['tangent_xyz'], station_up)
    if 'racing_line_valid' in grid:
        valid &= grid['racing_line_valid']
        bank = np.where(valid, bank, 0.)
    grid.update(banking_rad=bank, bank_valid=valid, banking_in_rad=-np.sign(grid['kappa_h_signed'])*bank,
                bank_source='supplied_normals' if surface_up_xyz is not None else 'gate_normals')
    return grid


def _buildgraph_knot_curvatures(pts):
    """Native one-sided knot values and segment maxima for auditing and fitting."""
    n = len(pts)
    wrapped = np.vstack([pts[-1:], pts, pts[:2]])
    coeff = NC.coefficients(wrapped)

    # One-sided endpoint curvatures & segment max curvature
    u_grid = np.linspace(0.0, 1.0, 11)
    k_plus = np.zeros(n, dtype=float)
    k_minus = np.zeros(n, dtype=float)
    k_seg_max = np.zeros(n, dtype=float)
    for idx_u, u_val in enumerate(u_grid):
        d1 = NC.evaluate(coeff, np.full(n, u_val), 1)
        d2 = NC.evaluate(coeff, np.full(n, u_val), 2)
        spd = np.maximum(np.hypot(d1[:, 0], d1[:, 2]), 1e-9)
        ks = (d1[:, 0] * d2[:, 2] - d1[:, 2] * d2[:, 0]) / (spd ** 3)
        if idx_u == 0:
            k_plus = ks
        elif idx_u == len(u_grid) - 1:
            k_minus = np.roll(ks, 1)
        k_seg_max = np.maximum(k_seg_max, np.abs(ks))
    return k_plus, k_minus, k_seg_max


def evaluate_buildgraph_audit(
    points_3d: np.ndarray,
    *,
    protected_mask: np.ndarray | None = None,
    min_curvature: float = 1.0 / 190.0,
    jump_threshold_pct: float = 35.0,
    probes: dict | None = None,
) -> dict:
    """Comprehensive native BuildGraph cubic & node+0xbc geometry audit."""
    pts = _clean_closed_xyz(points_3d)
    n = len(pts)
    k_plus, k_minus, k_seg_max = _buildgraph_knot_curvatures(pts)

    free = np.ones(n, dtype=bool)
    if protected_mask is not None and len(protected_mask) == n and np.any(protected_mask):
        for p_i in np.flatnonzero(protected_mask):
            for sh in range(-2, 3):
                free[(int(p_i) + sh) % n] = False

    mc = float(min_curvature)
    kp_abs = np.abs(k_plus)
    km_abs = np.abs(k_minus)
    active = free & (kp_abs > mc) & (km_abs > mc)
    if int(np.sum(active)) < 4:
        active = free & (k_seg_max > mc)

    rel_all = np.abs(kp_abs - km_abs) / np.maximum(k_seg_max, 1e-9) * 100.0
    rel_signed = np.abs(k_plus - k_minus) / np.maximum(k_seg_max, 1e-9) * 100.0
    if probes is not None:
        probes.update(active=active, jump=rel_all, signed=rel_signed,
                      plus=k_plus, minus=k_minus, peak=k_seg_max)
    if np.any(active):
        rel_act = rel_all[active]
        bgj_p50 = float(np.median(rel_act))
        bgj_p95 = float(np.percentile(rel_act, 95))
        bgj_max = float(np.max(rel_act))
        active_cnt = int(np.sum(active))
    else:
        bgj_p50 = bgj_p95 = bgj_max = 0.0
        active_cnt = 0

    # Flag BOTH knot curvature discontinuities AND Nyquist gate-to-gate sign-flip oscillations
    # Pure (-1)^i checkerboards lie in the nullspace of k_plus - k_minus.
    kp_next = np.roll(k_plus, -1)
    nyquist_flip = free & ((k_plus * kp_next) < 0.0) & (np.minimum(kp_abs, np.abs(kp_next)) > mc)
    jump_mask = (active & (rel_signed > float(jump_threshold_pct))) | nyquist_flip
    jump_indices = [int(i) for i in np.flatnonzero(jump_mask)]
    jump_points = [[round(float(v), 4) for v in pts[i]] for i in jump_indices]

    # Native BuildGraph node+0xbc radii (Ai_Get_SegmentTurnRadius retail 1.0.145.2472 RVA 0x60daf0)
    nodes = NR.route_node_radii(pts, closed=True)
    r_bc = NR.gate_clamped_radii(nodes['end_parameter_bc'], closed=True)
    abs_rbc = np.abs(r_bc)
    rbc_500_pct = float(np.mean(abs_rbc >= NR.TURN_RADIUS_CLAMP - 1e-3) * 100.0)
    corner_rbc = abs_rbc[abs_rbc < NR.TURN_RADIUS_CLAMP - 1.0]
    rbc_min = float(np.min(abs_rbc))
    rbc_p25 = float(np.percentile(corner_rbc, 25)) if len(corner_rbc) else 500.0
    rbc_p50 = float(np.median(corner_rbc)) if len(corner_rbc) else 500.0

    # Consistency between 1/|R_bc| and cubic |k_bg| on corners (detects hidden Nyquist zig-zags!)
    k_bg_gate = 0.5 * (kp_abs + km_abs)
    k_rbc_gate = np.where(abs_rbc < 499.0, 1.0 / np.maximum(abs_rbc, 1e-3), 0.0)
    cm = k_bg_gate > mc
    if np.any(cm):
        rel_err = np.abs(k_bg_gate[cm] - k_rbc_gate[cm]) / np.maximum(k_bg_gate[cm], 1e-6) * 100.0
        bg_vs_rbc_p50 = float(np.median(rel_err))
        bg_vs_rbc_p95 = float(np.percentile(rel_err, 95))
    else:
        bg_vs_rbc_p50 = bg_vs_rbc_p95 = 0.0

    # Straight Nyquist sign-alternation check on k_plus
    straight_g = abs_rbc >= 250.0
    if int(np.sum(straight_g)) >= 4:
        sg_idx = np.flatnonzero(straight_g)
        consec = sg_idx[np.diff(np.r_[sg_idx, -10]) == 1]
        if len(consec) >= 2:
            kp_a = k_plus[consec]
            kp_b = k_plus[(consec + 1) % n]
            # Deadband 3e-4 m^-1 so 50 km float noise is not flagged as Nyquist chatter
            nonzero = (np.abs(kp_a) > 3e-4) & (np.abs(kp_b) > 3e-4)
            straight_alt_rate = float(np.mean((kp_a[nonzero] * kp_b[nonzero]) < 0.0)) if np.any(nonzero) else 0.0
        else:
            straight_alt_rate = 0.0
    else:
        straight_alt_rate = 0.0

    # Uniform 2.0 m cubic smoothness metrics
    unif = sample_buildgraph_uniform(pts, step_m=2.0)
    k2 = np.abs(np.asarray(unif['kappa_signed'], dtype=float))
    dk2 = np.abs(np.asarray(unif['dkds'], dtype=float))
    d2k2 = np.abs(np.asarray(unif['d2kds2'], dtype=float))

    # Gate spacing & chord turn angle stats
    chords = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    ds = np.linalg.norm(chords, axis=1)
    adj_ratio = np.maximum(ds / np.maximum(np.roll(ds, 1), 1e-6), np.roll(ds, 1) / np.maximum(ds, 1e-6))
    u_xz = chords[:, [0, 2]] / np.maximum(np.linalg.norm(chords[:, [0, 2]], axis=1, keepdims=True), 1e-9)
    u_prev = np.roll(u_xz, 1, axis=0)
    dpsi_deg = np.degrees(np.abs(np.arctan2(
        u_prev[:, 0] * u_xz[:, 1] - u_prev[:, 1] * u_xz[:, 0],
        u_prev[:, 0] * u_xz[:, 0] + u_prev[:, 1] * u_xz[:, 1],
    )))
    corner_dpsi = dpsi_deg[k_bg_gate > mc] if np.any(k_bg_gate > mc) else dpsi_deg

    return dict(
        n_gates=n,
        length_m=round(float(unif['total_length_m']), 2),
        bgj190_p50_pct=round(bgj_p50, 2),
        bgj190_p95_pct=round(bgj_p95, 2),
        bgj190_max_pct=round(bgj_max, 2),
        active_corner_gates=active_cnt,
        rbc_500m_pct=round(rbc_500_pct, 2),
        rbc_min_m=round(rbc_min, 2),
        rbc_p25_m=round(rbc_p25, 2),
        rbc_p50_m=round(rbc_p50, 2),
        bg_vs_rbc_err_p50_pct=round(bg_vs_rbc_p50, 2),
        bg_vs_rbc_err_p95_pct=round(bg_vs_rbc_p95, 2),
        straight_alt_rate=round(straight_alt_rate, 3),
        kappa_2m_p95=round(float(np.percentile(k2, 95)), 6),
        kappa_2m_max=round(float(np.max(k2)), 6),
        dkds_2m_p95=round(float(np.percentile(dk2, 95)), 6),
        dkds_2m_p99=round(float(np.percentile(dk2, 99)), 6),
        dkds_2m_max=round(float(np.max(dk2)), 6),
        d2kds2_2m_p95=round(float(np.percentile(d2k2, 95)), 7),
        ds_min_m=round(float(np.min(ds)), 2),
        ds_p50_m=round(float(np.median(ds)), 2),
        ds_p95_m=round(float(np.percentile(ds, 95)), 2),
        ds_max_m=round(float(np.max(ds)), 2),
        adj_step_ratio_p95=round(float(np.percentile(adj_ratio, 95)), 3),
        corner_dpsi_p95_deg=round(float(np.percentile(corner_dpsi, 95)), 2),
        corner_dpsi_max_deg=round(float(np.max(corner_dpsi)), 2),
        curvature_jump_count=len(jump_indices),
        curvature_jump_indices=jump_indices,
        curvature_jump_points=jump_points,
    )


from ...core.optimization import _find_periodic_runs


def _project_onto_reference_uniform(
    pts_u: np.ndarray,
    t_xz_u: np.ndarray,
    ref_unif: dict[str, np.ndarray | float],
    k_ref_sm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Spatially project uniform 3D path samples onto a closed reference curve (overpass-safe).

    Avoids fractional arc-length mapping ``s_u * (L_ref / L_u)``, which drifts by 20-50+ m whenever
    ``points_3d`` and ``ref_points_3d`` differ in ``s=0`` anchor or total lap length (e.g. retail F1 25
    ``TrackSpaceSpline`` vs ``.aispline``). Uses weighted 3D distance + tangent alignment so figure-8
    overpasses (e.g. Suzuka) never cross-match perpendicular bridge decks.
    """
    r_p = np.asarray(ref_unif['points_3d'], dtype=float)
    r_t = np.asarray(ref_unif['tangent_xz'], dtype=float)
    n_u = len(pts_u)
    m_r = len(r_p)

    # Detect global winding orientation (+1 same direction, -1 reversed) from a small subsample
    sub_step = max(1, n_u // 32)
    p_sub = pts_u[::sub_step]
    t_sub = t_xz_u[::sub_step]
    d2_sub = (
        (p_sub[:, None, 0] - r_p[None, :, 0]) ** 2
        + (p_sub[:, None, 2] - r_p[None, :, 2]) ** 2
        + 4.0 * (p_sub[:, None, 1] - r_p[None, :, 1]) ** 2
    )
    ni_sub = np.argmin(d2_sub, axis=1)
    align_sign = -1.0 if float(np.median(np.sum(t_sub * r_t[ni_sub], axis=1))) < 0.0 else 1.0

    # The nearest weighted-XYZ sample is exact if it has no direction
    # penalty and is unique. Use the original exhaustive score for ties
    # (including coincident bridges), poor alignment or very small grids.
    ni = np.empty(n_u, dtype=np.int64)
    remaining = np.arange(n_u)
    if m_r >= 32 and n_u >= 32 and np.isfinite(r_p).all() and np.isfinite(pts_u).all():
        from scipy.spatial import cKDTree
        weights = np.array([1., 2., 1.])
        distances, indices = cKDTree(r_p * weights).query(pts_u * weights, k=2)
        ni[:] = indices[:, 0]
        align = align_sign * np.sum(t_xz_u * r_t[ni], axis=1)
        certain = (align >= .2) & (distances[:, 1] > distances[:, 0] * (1. + 1.e-12) + 1.e-10)
        remaining = np.flatnonzero(~certain)
    blk = 256
    for i0 in range(0, len(remaining), blk):
        subset = remaining[i0:i0 + blk]
        pb = pts_u[subset]
        tb = t_xz_u[subset]
        d2 = (
            (pb[:, None, 0] - r_p[None, :, 0]) ** 2
            + (pb[:, None, 2] - r_p[None, :, 2]) ** 2
            + 4.0 * (pb[:, None, 1] - r_p[None, :, 1]) ** 2
        )
        tdot = align_sign * (tb[:, None, 0] * r_t[None, :, 0] + tb[:, None, 1] * r_t[None, :, 1])
        score = np.where(tdot >= 0.2, d2, d2 + 1.0e6)
        ni[subset] = np.argmin(score, axis=1)

    # Sub-segment linear interpolation onto the local reference chord for continuous ref_pts_u & k_det
    ni_next = (ni + 1) % m_r
    ni_prev = (ni - 1) % m_r
    v_fwd = r_p[ni_next] - r_p[ni]
    t_fwd = np.sum((pts_u - r_p[ni]) * v_fwd, axis=1) / np.maximum(np.sum(v_fwd * v_fwd, axis=1), 1e-12)
    v_bwd = r_p[ni] - r_p[ni_prev]
    t_bwd = np.sum((pts_u - r_p[ni_prev]) * v_bwd, axis=1) / np.maximum(np.sum(v_bwd * v_bwd, axis=1), 1e-12)

    use_fwd = t_fwd >= 0.0
    wf = np.clip(t_fwd, 0.0, 1.0)
    wb = np.clip(t_bwd, 0.0, 1.0)
    k_det = np.where(
        use_fwd,
        (1.0 - wf) * k_ref_sm[ni] + wf * k_ref_sm[ni_next],
        (1.0 - wb) * k_ref_sm[ni_prev] + wb * k_ref_sm[ni],
    )
    ref_pts_u = np.where(
        use_fwd[:, None],
        (1.0 - wf)[:, None] * r_p[ni] + wf[:, None] * r_p[ni_next],
        (1.0 - wb)[:, None] * r_p[ni_prev] + wb[:, None] * r_p[ni],
    )
    return k_det, ref_pts_u


def evaluate_straight_discipline(
    points_3d: np.ndarray,
    ref_points_3d: np.ndarray | None = None,
    *,
    min_straight_len_m: float = 150.0,
    straight_kappa_thresh: float = 1.0e-3,
    trim_m: float = 30.0,
) -> dict:
    """Evaluate straight-line geodesic discipline, weave amplitude, and spurious bends."""
    pts = _clean_closed_xyz(points_3d)
    unif = sample_buildgraph_uniform(pts, step_m=2.0)
    ds_u = float(unif['ds_m'])
    pts_u = np.asarray(unif['points_3d'], dtype=float)
    t_xz_u = np.asarray(unif['tangent_xz'], dtype=float)
    k_u = np.asarray(unif['kappa_signed'], dtype=float)
    n_u = len(pts_u)

    ref_pts_u = None
    if ref_points_3d is not None:
        ref_pts = _clean_closed_xyz(ref_points_3d)
        ref_unif = sample_buildgraph_uniform(ref_pts, step_m=2.0)
        k_ref_sm = _gaussian_periodic(np.abs(np.asarray(ref_unif['kappa_signed'], dtype=float)), sigma=4.0)
        k_det, ref_pts_u = _project_onto_reference_uniform(pts_u, t_xz_u, ref_unif, k_ref_sm)
    else:
        k_det = _gaussian_periodic(np.abs(k_u), sigma=4.0)

    is_str = k_det < float(straight_kappa_thresh)
    runs = _find_periodic_runs(is_str)
    min_cnt = max(4, int(round(float(min_straight_len_m) / ds_u)))

    # Also precompute BuildGraph node+0xbc at gates for straight coverage
    nodes = NR.route_node_radii(pts, closed=True)
    abs_rbc = np.abs(NR.gate_clamped_radii(nodes['end_parameter_bc'], closed=True))
    gate_s = np.asarray(unif['gate_stations_m'], dtype=float)
    L_u = float(unif['total_length_m'])

    seg_reports = []
    all_k_abs = []
    all_rbc_500 = []
    total_trim_len = 0.0
    total_flips = 0
    max_chord_dev = 0.0
    max_weave = 0.0
    max_inflections = 0
    chord_sq_sum = 0.0
    chord_n = 0

    for st_idx, length_cnt in runs:
        seg_len_m = length_cnt * ds_u
        if length_cnt < min_cnt:
            continue
        trim_cnt = min(int(round(float(trim_m) / ds_u)), max(0, (length_cnt - 10) // 2))
        use_cnt = length_cnt - 2 * trim_cnt
        if use_cnt < 5:
            continue
        idxs = (np.arange(st_idx + trim_cnt, st_idx + length_cnt - trim_cnt) % n_u).astype(int)
        seg_xz = pts_u[idxs][:, [0, 2]]
        seg_k = k_u[idxs]
        trim_len_m = (use_cnt - 1) * ds_u

        # Straight chord from start to end of trimmed straight
        v_ch = seg_xz[-1] - seg_xz[0]
        v_len = float(np.linalg.norm(v_ch))
        if v_len < 10.0:
            continue
        # Skip gently curved arcs whose OWN centerline bends > 3.5 m away from a straight chord
        if ref_pts_u is not None:
            ref_xz = ref_pts_u[idxs][:, [0, 2]]
            rv_ch = ref_xz[-1] - ref_xz[0]
            rv_len = float(np.linalg.norm(rv_ch))
            if rv_len > 10.0:
                ru_ch = rv_ch / rv_len
                rn_ch = np.array([-ru_ch[1], ru_ch[0]])
                ref_dev_max = float(np.max(np.abs((ref_xz - ref_xz[0]) @ rn_ch)))
                if ref_dev_max > 3.5:
                    continue
        u_ch = v_ch / v_len
        n_ch = np.array([-u_ch[1], u_ch[0]])
        d_perp = (seg_xz - seg_xz[0]) @ n_ch
        ch_rms = float(np.sqrt(np.mean(d_perp ** 2)))
        ch_max = float(np.max(np.abs(d_perp)))
        weave_ptp = float(np.ptp(d_perp))

        # Count curvature sign flips above deadband 3e-4 m^-1
        sig_k = seg_k[np.abs(seg_k) > 3e-4]
        flips = int(np.sum(sig_k[1:] * sig_k[:-1] < 0.0)) if len(sig_k) >= 2 else 0

        # Lateral derivative inflections (counting oscillatory cycles in d_perp)
        d_sm = np.convolve(np.pad(d_perp, 2, mode='edge'), np.ones(5) / 5.0, mode='valid')
        slope = np.diff(d_sm) / ds_u
        sig_s = slope[np.abs(slope) > 0.0025]
        inflections = int(np.sum(sig_s[1:] * sig_s[:-1] < 0.0)) if len(sig_s) >= 2 else 0

        # Gate R_bc coverage inside this trimmed straight
        s0 = float(unif['stations_m'][idxs[0]])
        s1 = float(unif['stations_m'][idxs[-1]])
        if s0 <= s1:
            g_in = (gate_s >= s0) & (gate_s <= s1)
        else:
            g_in = (gate_s >= s0) | (gate_s <= s1)
        if np.any(g_in):
            rbc_seg_500 = float(np.mean(abs_rbc[g_in] >= NR.TURN_RADIUS_CLAMP - 1e-3) * 100.0)
            all_rbc_500.extend((abs_rbc[g_in] >= NR.TURN_RADIUS_CLAMP - 1e-3).tolist())
        else:
            rbc_seg_500 = 100.0

        k_abs_seg = np.abs(seg_k)
        min_r_seg = float(1.0 / max(float(np.max(k_abs_seg)), 1e-9))
        all_k_abs.append(k_abs_seg)
        total_trim_len += trim_len_m
        total_flips += flips
        max_chord_dev = max(max_chord_dev, ch_max)
        max_weave = max(max_weave, weave_ptp)
        max_inflections = max(max_inflections, inflections)
        chord_sq_sum += float(np.sum(d_perp ** 2))
        chord_n += len(d_perp)

        seg_reports.append(dict(
            s_start_m=round(s0, 1),
            length_m=round(seg_len_m, 1),
            trimmed_length_m=round(trim_len_m, 1),
            kappa_p50=round(float(np.median(k_abs_seg)), 6),
            kappa_p95=round(float(np.percentile(k_abs_seg, 95)), 6),
            bg_min_radius_m=round(min(min_r_seg, 99999.0), 1),
            chord_rms_m=round(ch_rms, 3),
            chord_max_m=round(ch_max, 3),
            weave_ptp_m=round(weave_ptp, 3),
            flips=flips,
            inflections=inflections,
            pct_rbc_500m=round(rbc_seg_500, 1),
        ))

    if not seg_reports:
        return dict(
            straight_count=0,
            total_straight_m=0.0,
            kappa_p50=0.0,
            kappa_p95=0.0,
            chord_rms_m=0.0,
            chord_max_m=0.0,
            max_weave_m=0.0,
            inflection_count_max=0,
            sign_flips_per_100m=0.0,
            bg_min_radius_m=99999.0,
            pct_rbc_500m=100.0,
            passed=True,
            segments=[],
        )

    k_cat = np.concatenate(all_k_abs)
    k_p50 = float(np.median(k_cat))
    k_p95 = float(np.percentile(k_cat, 95))
    bg_min_r = float(1.0 / max(float(np.max(k_cat)), 1e-9))
    chord_rms = math.sqrt(chord_sq_sum / max(chord_n, 1))
    flips_100m = total_flips / max(total_trim_len / 100.0, 1e-6)
    pct_500 = float(np.mean(all_rbc_500) * 100.0) if all_rbc_500 else 100.0

    passed = (
        k_p50 <= 1.5e-4
        and k_p95 <= 8.5e-4
        and max_chord_dev <= 1.0
        and flips_100m <= 0.35
    )

    return dict(
        straight_count=len(seg_reports),
        total_straight_m=round(total_trim_len, 1),
        kappa_p50=round(k_p50, 6),
        kappa_p95=round(k_p95, 6),
        chord_rms_m=round(chord_rms, 3),
        chord_max_m=round(max_chord_dev, 3),
        max_weave_m=round(max_weave, 3),
        inflection_count_max=int(max_inflections),
        sign_flips_per_100m=round(flips_100m, 3),
        bg_min_radius_m=round(min(bg_min_r, 99999.0), 1),
        pct_rbc_500m=round(pct_500, 1),
        passed=bool(passed),
        segments=seg_reports,
    )


def _located_trn_samples(y, kind, hit, ref_y, window_y):
    from . import terrain as TR

    return (np.equal(hit, True) & (np.abs(np.asarray(y) - ref_y) <= window_y)
            & np.isin(kind, (TR.KIND_ROAD, TR.KIND_KERB, TR.KIND_RUNOFF, TR.KIND_OFFTRACK)))


def confirmed_trn_samples(y, up, kind, hit, ref_y, window_y=3.5):
    """Mask of classified TRN hits with valid normals on the requested road deck."""
    up = np.asarray(up)
    return (_located_trn_samples(y, kind, hit, ref_y, window_y) & np.isfinite(up).all(axis=1)
            & (np.linalg.norm(up, axis=1) > 1e-9))


def trn_runoff_policy(road_src, ref_pts_3d: np.ndarray) -> bool | None:
    """Whether RUNOFF is legacy road, or None if the source cannot establish that policy."""
    from . import terrain as TR

    kinds_attr = getattr(road_src, 'kinds', None)
    if kinds_attr is not None:
        k_arr = np.asarray(kinds_attr)
        if np.any(k_arr == TR.KIND_ROAD):
            return False
        return bool(np.any(k_arr == TR.KIND_RUNOFF))
    pts = np.asarray(ref_pts_3d, dtype=float)
    if pts.ndim != 2 or len(pts) == 0:
        return None
    yc, uc, kc, hc = road_src.query_surface(pts[:, [0, 2]], ref_y=pts[:, 1], window_y=3.5)
    valid = confirmed_trn_samples(yc, uc, kc, hc, pts[:, 1])
    if np.any(valid & (kc == TR.KIND_ROAD)):
        return False
    if not np.all(valid):
        return None
    return bool(np.any(kc == TR.KIND_RUNOFF))


def trn_runoff_is_fallback_road(road_src, ref_pts_3d: np.ndarray) -> bool:
    """The solver may use RUNOFF only when the legacy-road exception is established."""
    return trn_runoff_policy(road_src, ref_pts_3d) is True


def trn_is_offtrack(kind: np.ndarray, hit: np.ndarray, *, allow_runoff: bool = False) -> np.ndarray:
    """Return mask of non-drivable TRN samples: miss, KIND_OFFTRACK, or blocked KIND_RUNOFF."""
    from . import terrain as TR

    bad = (~hit) | (kind == TR.KIND_OFFTRACK)
    if not allow_runoff:
        bad = bad | (kind == TR.KIND_RUNOFF)
    return bad


def trn_is_sausage_kerb(
    q_xz: np.ndarray,
    yq: np.ndarray,
    uq: np.ndarray,
    kind: np.ndarray,
    hit: np.ndarray,
    ref_xz: np.ndarray,
    ref_y: np.ndarray,
    ref_u: np.ndarray,
    *,
    max_step_m: float = 0.06,
    max_angle_deg: float = 10.0,
) -> np.ndarray:
    """Return mask of raised/steep (sausage) KIND_KERB probes relative to nearby road reference plane."""
    from . import terrain as TR

    is_kerb = hit & (kind == TR.KIND_KERB)
    if not np.any(is_kerb):
        return np.zeros(len(kind), dtype=bool)
    dq = np.asarray(q_xz, dtype=float) - np.asarray(ref_xz, dtype=float)
    ru = np.asarray(ref_u, dtype=float)
    dy_rel = (
        dq[:, 0] * ru[:, 0]
        + (np.asarray(yq, dtype=float) - np.asarray(ref_y, dtype=float)) * ru[:, 1]
        + dq[:, 1] * ru[:, 2]
    )
    abs_dy = np.abs(dy_rel)
    dot_u = np.sum(np.asarray(uq, dtype=float) * ru, axis=1)
    cos_lim = math.cos(math.radians(float(max_angle_deg)))
    cos_wall = math.cos(math.radians(28.0))
    # Reject raised steps (> max_step_m), sloped kerbs (> max_angle_deg with > 2.5 cm rise so 6 mm flat
    # sawtooth riffles aren't misclassified as sausage kerbs), or very steep kerb walls (> 28 deg).
    steep_raised = (dot_u < cos_lim) & (abs_dy > 0.025)
    steep_wall = dot_u < cos_wall
    return is_kerb & ((abs_dy > float(max_step_m)) | steep_raised | steep_wall)


def _audit_corridor_trn(pts, ref, trn_source, w_half, step_m, *, probes=None, grid=None, sample_counts=None,
                        paved_contacts=None):
    """Audit centre and tyre probes. Optional counters preserve hits per station.

    The guard only requests boolean masks through probes. Pass a separate
    sample_counts dict for split totals without allocating these arrays on
    the path used by the optimiser or including them in the JSON audit.
    """
    report = dict(trn_complete=False, trn_reason='missing_source', trn_expected_samples=None,
                  trn_checked_samples=0, trn_missing_samples=None,
                  trn_off_hits=0, trn_runoff_hits=0, trn_sausage_kerb_hits=0, trn_kerb_tyre_samples=0,
                  trn_paved_edge_hits=0)
    if pts is None:
        if trn_source is not None:
            report['trn_reason'] = 'missing_geometry'
        return report
    unif = grid if grid is not None else sample_buildgraph_uniform(pts, step_m=step_m)
    centers = unif['points_3d']
    n = len(centers)
    if probes is not None:
        # Keep localisation out of the serialised audit. Exact cubic samples
        # can include both sides of a knot, hence their explicit segment IDs.
        probes['segment'] = (unif['segment'] if 'segment' in unif else
                             np.searchsorted(unif['gate_stations_m'], unif['stations_m'], side='right') - 1)
        probes['unsupported'] = np.zeros(n, bool)
        probes['raised'] = np.zeros(n, bool)
        probes['missing'] = np.zeros(n, bool)
        # Which tyre failed, seen in the direction of travel.
        probes['left'] = np.zeros(n, bool)
        probes['right'] = np.zeros(n, bool)
    if sample_counts is not None:
        sample_counts.update(kerb_samples=np.zeros(n, np.uint8), raised_kerb_samples=np.zeros(n, np.uint8),
                             off_track_samples=np.zeros(n, np.uint8), missing_samples=np.full(n, 3, np.uint8))
    report.update(trn_expected_samples=3 * n, trn_missing_samples=3 * n)
    if trn_source is None:
        return report
    try:
        from . import terrain as TR
        terrain = TR.load_road_source(trn_source)
    except FileNotFoundError as exc:
        report['trn_error'] = str(exc)
        return report
    except Exception as exc:
        report.update(trn_reason='load_error', trn_error=str(exc))
        return report
    if terrain is None:
        if not (isinstance(trn_source, (str, os.PathLike)) and not Path(trn_source).exists()):
            report['trn_reason'] = 'load_error'
        return report
    try:
        runoff_policy = trn_runoff_policy(terrain, ref)
    except Exception as exc:
        runoff_policy = None
        report.update(trn_reason='query_error', trn_error=str(exc))
    else:
        report['trn_reason'] = None
    allow_runoff = runoff_policy is True

    from . import edge_support as edge
    check_edge = edge.enabled(terrain) and runoff_policy is False
    unique = check_edge and TR.has_native_query(terrain)
    if check_edge and sample_counts is not None:
        sample_counts['paved_edge_samples'] = np.zeros(n, np.uint8)

    def surface(xz, ref_y, window_y):
        try:
            ids = np.empty(n, np.int64) if check_edge else None
            kwargs = {'triangle_index': ids} if check_edge else {}
            if unique:
                kwargs['unique_hit'] = np.empty(n, bool)
            y, up, kind, hit = terrain.query_surface(xz, ref_y=ref_y, window_y=window_y, **kwargs)
            y, up, kind, hit = map(np.asarray, (y, up, kind, hit))
            if y.shape != (n,) or kind.shape != (n,) or hit.shape != (n,) or up.shape != (n, 3):
                raise ValueError('TRN probe result does not match the requested sample count.')
            singles = np.where(kwargs['unique_hit'], ids, -1) if unique else None
            return y, up, kind, hit, ids, singles
        except Exception as exc:
            return exc

    def query(xz, ref_y, window_y, *, tyre=False, raw=None, peer=None, side=None):
        try:
            if raw is None:
                raw = surface(xz, ref_y, window_y)
            if isinstance(raw, Exception):
                raise raw
            y, up, kind, hit, ids, singles = raw
            # query_surface can return the nearest deck outside its search window.
            located = _located_trn_samples(y, kind, hit, ref_y, window_y)
            valid = located & np.isfinite(up).all(axis=1) & (np.abs(up[:, 1]) > 1.e-8)
            if runoff_policy is None:
                located &= kind != TR.KIND_RUNOFF
                valid &= kind != TR.KIND_RUNOFF
            checked = int(np.count_nonzero(valid))
            report['trn_checked_samples'] += checked
            report['trn_missing_samples'] -= checked
            off = located & trn_is_offtrack(kind, located, allow_runoff=allow_runoff)
            if check_edge:
                off |= located & (terrain.codes[np.maximum(ids, 0)] == 'BUMP')
            if check_edge and tyre:
                # A supported outside tyre remains a RUNOFF observation. It
                # does not change the centre test or certify a legal lap.
                on_kerb = valid & (kind == TR.KIND_KERB)
                off |= on_kerb
                rows = np.flatnonzero(valid & center_hit & ((kind == TR.KIND_RUNOFF) | on_kerb)
                                      & ((center_kind == TR.KIND_ROAD) | (center_kind == TR.KIND_KERB)))
                if len(rows):
                    inside = 2.*center_xz[rows]-xz[rows]
                    expected = 2.*center_y[rows]-ref_y[rows]
                    reuse = {}
                    if peer is not None and center_single is not None:
                        # The reflected ray can differ from its partner even
                        # by one ULP. Re-query every such point and every
                        # multi-face hit, including apparently flat seams.
                        other_xz, other_y, other_single = peer
                        same = (inside == other_xz[rows]).all(axis=1)
                        mid = (.5*(xz[rows]+inside) == center_xz[rows]).all(axis=1)
                        reuse['_single'] = ((np.where(same, other_single[rows], -1), other_y[rows]),
                                            (np.where(mid, center_single[rows], -1), center_y[rows]),
                                            singles[rows])
                    supported = rows[edge.paired_support(
                        terrain, xz[rows], inside, expected, outer_id=ids[rows], outer_y=y[rows],
                        paved_only=False, **reuse)]
                    off[supported] = False
                    apron = supported[kind[supported] == TR.KIND_RUNOFF]
                    report['trn_paved_edge_hits'] += len(apron)
                    if paved_contacts is not None and len(apron):
                        paved_contacts.append((apron, terrain.codes[ids[apron]]))
                    if sample_counts is not None:
                        sample_counts['paved_edge_samples'][apron] += 1
            if probes is not None:
                probes['unsupported'] |= off
                probes['missing'] |= ~valid
                if side is not None:
                    probes[side] |= off | ~valid
            if sample_counts is not None:
                sample_counts['off_track_samples'] += off
                sample_counts['missing_samples'] -= valid
            report['trn_off_hits'] += int(np.count_nonzero(off))
            report['trn_runoff_hits'] += int(np.count_nonzero(located & (kind == TR.KIND_RUNOFF) & (not allow_runoff)))
            return y, up, kind, valid, singles
        except Exception as exc:
            report.update(trn_reason='query_error', trn_error=str(exc))
            return ref_y, np.zeros((n, 3)), np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=bool), None

    center_xz = centers[:, [0, 2]]
    # The centre must lie within the same 1.5 m search window as the QSS
    # floor. At either tyre use the centre triangle's actual cross-slope.
    # A hit on a lower deck is missing support, even if classified ROAD.
    center_y, center_up, center_kind, center_hit, center_single = query(center_xz, centers[:, 1], 1.5)
    tangent = unif['tangent_xz']
    right = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    center_sausage = np.zeros(n, dtype=bool)
    def tyre_ray(sign):
        tyre_xz = center_xz + sign * w_half * right
        height_change = np.divide(
            -sign*w_half*(right[:, 0]*center_up[:, 0] + right[:, 1]*center_up[:, 2]),
            center_up[:, 1], out=np.zeros(n), where=center_hit)
        ref_y = np.where(center_hit, center_y+height_change, centers[:, 1])
        return tyre_xz, ref_y, surface(tyre_xz, ref_y, .45) if unique else None

    rays = [tyre_ray(sign) for sign in (-1,1)] if unique else None
    for i, sign in enumerate((-1,1)):
        tyre_xz, ref_y, raw = rays[i] if rays is not None else tyre_ray(sign)
        peer = None
        if rays is not None:
            xz, _, other = rays[1-i]
            if not isinstance(other, Exception):
                peer = (xz, other[0], other[-1])
        # Same deck separation as reference_floor. A missing centre stays
        # missing even when an independent wheel has a usable observation.
        side = 'left' if sign < 0 else 'right'
        y, up, kind, hit, _ = query(tyre_xz, ref_y, .45, tyre=True, raw=raw, peer=peer, side=side)
        kerb = hit & (kind == TR.KIND_KERB)
        report['trn_kerb_tyre_samples'] += int(np.count_nonzero(kerb))
        sausage = trn_is_sausage_kerb(tyre_xz, y, up, kind, hit & center_hit,
                                      center_xz, center_y, center_up)
        if probes is not None:
            probes['raised'] |= sausage
            probes[side] |= sausage
        if sample_counts is not None:
            sample_counts['kerb_samples'] += kerb
            sample_counts['raised_kerb_samples'] += sausage
        report['trn_sausage_kerb_hits'] += int(np.count_nonzero(sausage))
        road_ref = hit & ((kind == TR.KIND_ROAD) | (allow_runoff & (kind == TR.KIND_RUNOFF)))
        center_sausage |= trn_is_sausage_kerb(center_xz, center_y, center_up, center_kind,
                                              center_hit & road_ref, tyre_xz, y, up)
    if probes is not None:
        probes['raised'] |= center_sausage
    if sample_counts is not None:
        sample_counts['raised_kerb_samples'] += center_sausage
    report['trn_sausage_kerb_hits'] += int(np.count_nonzero(center_sausage))
    if report['trn_reason'] is None and report['trn_missing_samples']:
        report['trn_reason'] = 'missing_samples'
    report['trn_complete'] = report['trn_reason'] is None
    return report


def evaluate_corridor_safety(
    points_3d: np.ndarray,
    ref_points_3d: np.ndarray,
    ref_normals_3d: np.ndarray,
    *,
    white_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    racing_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    track_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    runoff_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    trn_source=None,
    car_half_width_m: float = 1.00,
    max_kerb_encroach_m: float = 0.40,
    trn_step_m: float = 1.5,
    straight_mask: np.ndarray | None = None,
    native_signed: bool = False,
    racing_line_known: np.ndarray | None = None,
    probes: dict | None = None,
) -> dict:
    """Report confirmed violations and whether all required boundary/TRN evidence is available."""
    pts = _clean_closed_xyz(points_3d)
    ref = _clean_closed_xyz(ref_points_3d)
    nrm = np.asarray(ref_normals_3d, dtype=float)
    n = len(ref)
    if len(pts) != n or nrm.shape != (n, 3):
        raise ValueError(f'Mismatched gate lengths: pts={len(pts)}, ref={n}, nrm={len(nrm)}.')
    if not (math.isfinite(car_half_width_m) and car_half_width_m > 0
            and math.isfinite(max_kerb_encroach_m) and max_kerb_encroach_m >= 0
            and math.isfinite(trn_step_m) and trn_step_m > 0):
        raise ValueError('Corridor widths, encroachment and sample step must be valid finite distances.')

    # Waypoint lengths are coefficients along the full gate normal, including banking.
    norm_sq = np.sum(nrm * nrm, axis=1)
    valid_normal = np.isfinite(norm_sq) & (np.linalg.norm(nrm[:, [0, 2]], axis=1) > 1e-9)
    valid_lane = np.ones(n, dtype=bool) if racing_line_known is None else np.asarray(racing_line_known, dtype=bool)
    if valid_lane.shape != (n,):
        raise ValueError('Expected one racing line validity flag per gate.')
    path_complete = bool(np.all(valid_lane))
    alpha = np.divide(np.sum((pts - ref) * nrm, axis=1), norm_sq,
                      out=np.full(n, np.nan), where=valid_normal & valid_lane)

    w_half = float(car_half_width_m)

    def _clearances(lim_lr):
        parsed = normalize_lr_lanes(lim_lr, n, native_signed=native_signed)
        if parsed is None:
            return None, False
        l_s, r_s = parsed
        inverted = np.isfinite(l_s) & np.isfinite(r_s) & (l_s > r_s)
        d_l = np.where(np.isfinite(l_s) & ~inverted, alpha - l_s, np.nan)
        d_r = np.where(np.isfinite(r_s) & ~inverted, r_s - alpha, np.nan)
        complete = bool(np.all(np.isfinite(l_s) & np.isfinite(r_s) & ~inverted & valid_normal))
        return np.fmin(d_l, d_r), complete

    d_wht, white_complete = _clearances(white_lim_lr)
    d_rac, racing_complete = _clearances(racing_lim_lr)
    d_trk, track_complete = _clearances(track_lim_lr)
    d_run, _ = _clearances(runoff_lim_lr)
    missing_boundaries = [name for name, complete in (
        ('white_line', white_complete), ('racing_limit', racing_complete), ('track_limit', track_complete)
    ) if not complete]
    if not path_complete:
        missing_boundaries.append('racing_line')

    # A gate exactly on the inclusive tolerance can differ by roundoff after projection.
    eps = 1e-9
    tolerance_m = 0.02
    rac_viol = d_rac < w_half - tolerance_m - eps if d_rac is not None else np.zeros(n, dtype=bool)
    trk_viol = d_trk < w_half - tolerance_m - eps if d_trk is not None else np.zeros(n, dtype=bool)
    hard_viol_rac = np.count_nonzero(rac_viol)
    hard_viol_trk = np.count_nonzero(trk_viol)
    hard_violations = np.count_nonzero(rac_viol | trk_viol)
    fia_kerb_cap_viol = (
        int(np.sum(d_wht < -(float(max_kerb_encroach_m) + tolerance_m + eps)))
        if d_wht is not None
        else 0
    )

    if probes is not None:
        probes['gates'] = rac_viol | trk_viol
        if d_wht is not None:
            probes['gates'] |= d_wht < -(float(max_kerb_encroach_m) + tolerance_m + eps)

    def minimum(clearances):
        if clearances is None:
            return None
        usable = clearances[np.isfinite(clearances)]
        return round(float(usable.min()), 3) if len(usable) else None

    valid_wht = d_wht[np.isfinite(d_wht)] if d_wht is not None else np.empty(0)
    out = dict(
        car_half_width_m=w_half, max_kerb_encroach_m=float(max_kerb_encroach_m),
        comparison_tolerance_m=tolerance_m, trn_step_m=float(trn_step_m),
        geometry_complete=not missing_boundaries,
        missing_boundaries=missing_boundaries,
        hard_violations=int(hard_violations),
        hard_violations_racing_limit=int(hard_viol_rac),
        hard_violations_track_limit=int(hard_viol_trk),
        # Old key is kept for readers of earlier receipts. This is a
        # centre planning reserve. No FIA cut decision follows from it.
        planning_cap_violations=int(fia_kerb_cap_viol),
        fia_kerb_cap_violations=int(fia_kerb_cap_viol),
        min_d_rac_m=minimum(d_rac),
        min_d_trk_m=minimum(d_trk),
        min_d_wht_m=minimum(d_wht),
        min_d_runoff_m=minimum(d_run),
        tyre_over_white_pct=round(float(np.mean(valid_wht < w_half) * 100.0), 2) if len(valid_wht) else 0.0,
        center_over_white_pct=round(float(np.mean(valid_wht < 0.0) * 100.0), 2) if len(valid_wht) else 0.0,
        max_tyre_cut_m=round(float(max(0.0, w_half - valid_wht.min())), 3) if len(valid_wht) else 0.0,
        max_center_past_white_m=round(float(max(0.0, -valid_wht.min())), 3) if len(valid_wht) else 0.0,
    )

    if d_wht is not None and straight_mask is not None and len(straight_mask) == n and np.any(straight_mask):
        sm = np.asarray(straight_mask, dtype=bool) & np.isfinite(d_wht)
        str_exc = np.maximum(0.0, w_half - d_wht[sm])
        out['straight_kerb_excursion_m'] = round(float(np.max(str_exc, initial=0.0)), 3)
    else:
        out['straight_kerb_excursion_m'] = 0.0

    out.update(_audit_corridor_trn(pts if path_complete else None, ref, trn_source, w_half, float(trn_step_m),
                                   probes=probes))
    if hard_violations or fia_kerb_cap_viol or out['trn_off_hits'] or out['trn_sausage_kerb_hits']:
        status = 'violation'
    elif missing_boundaries or not out['trn_complete']:
        status = 'insufficient_data'
    else:
        status = 'passed'
    out['status'] = status
    out['passed'] = status == 'passed'
    return out


def evaluate_corners_and_apexes(
    points_3d: np.ndarray,
    ref_points_3d: np.ndarray | None = None,
    ref_normals_3d: np.ndarray | None = None,
    *,
    white_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    racing_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    speed_sol: VD.SpeedSolution3D | None = None,
    corner_kappa_thresh: float = 0.004,
    native_signed: bool = False,
) -> dict:
    """Segment real geometric corners, measure Type 1/2/3 apex timing, and braking-zone geometry."""
    pts = _clean_closed_xyz(points_3d)
    unif = sample_buildgraph_uniform(pts, step_m=2.0)
    s_u = np.asarray(unif['stations_m'], dtype=float)
    ds_u = float(unif['ds_m'])
    L_u = float(unif['total_length_m'])
    pts_u = np.asarray(unif['points_3d'], dtype=float)
    k_u = np.asarray(unif['kappa_signed'], dtype=float)
    dk_u = np.asarray(unif['dkds'], dtype=float)
    n_u = len(pts_u)

    # Detect geometric corners on reference centerline (or line itself) so corner indexing is invariant
    if ref_points_3d is not None:
        ref_pts = _clean_closed_xyz(ref_points_3d)
        ref_u = sample_buildgraph_uniform(ref_pts, step_m=2.0)
        k_ref = _gaussian_periodic(np.asarray(ref_u['kappa_signed'], dtype=float), sigma=3.0)
        s_ref = np.asarray(ref_u['stations_m'], dtype=float)
        L_ref = float(ref_u['total_length_m'])
        k_seg_src = np.interp(s_u * (L_ref / max(L_u, 1e-6)), s_ref, k_ref, period=L_ref)
    else:
        k_seg_src = _gaussian_periodic(k_u, sigma=3.0)

    # Compute lateral offset & white-line clearance on 2 m grid if reference frame + boundaries given
    d_wht_l_u = d_wht_r_u = n_u_lat = None
    if ref_points_3d is not None and ref_normals_3d is not None:
        ref = _clean_closed_xyz(ref_points_3d)
        nrm = np.asarray(ref_normals_3d, dtype=float)
        ng = len(ref)
        nxz_hat = nrm[:, [0, 2]] / np.maximum(np.linalg.norm(nrm[:, [0, 2]], axis=1, keepdims=True), 1e-9)
        alpha_g = np.sum((pts[:, [0, 2]] - ref[:, [0, 2]]) * nxz_hat, axis=1)
        gate_s = np.asarray(unif['gate_stations_m'], dtype=float)
        n_u_lat = np.interp(s_u, gate_s, alpha_g, period=L_u)
        wht = normalize_lr_lanes(white_lim_lr, ng, native_signed=native_signed)
        if wht is not None:
            wl_g, wr_g = wht
            d_wht_l_u = n_u_lat - np.interp(s_u, gate_s, wl_g, period=L_u)
            d_wht_r_u = np.interp(s_u, gate_s, wr_g, period=L_u) - n_u_lat

    # Segment contiguous corners by sign (L: k < -thresh, R: k > +thresh)
    raw_corners = []
    for sgn, label in ((+1.0, 'R'), (-1.0, 'L')):
        mask = (sgn * k_seg_src) > float(corner_kappa_thresh)
        for st, cnt in _find_periodic_runs(mask):
            idxs = (np.arange(st, st + cnt) % n_u).astype(int)
            arc_m = cnt * ds_u
            turn_deg = float(np.degrees(np.sum(np.abs(k_seg_src[idxs])) * ds_u))
            if arc_m >= 12.0 and turn_deg >= 12.0:
                raw_corners.append((st, cnt, sgn, label, turn_deg))

    raw_corners.sort(key=lambda r: r[0])

    # Merge same-sign fragments separated by < 22 m
    merged = []
    for item in raw_corners:
        if merged and merged[-1][2] == item[2]:
            prev_st, prev_cnt, prev_sgn, prev_lbl, _ = merged[-1]
            prev_end = (prev_st + prev_cnt) % n_u
            gap = (item[0] - prev_end) % n_u
            if gap * ds_u < 22.0:
                new_cnt = prev_cnt + gap + item[1]
                idxs = (np.arange(prev_st, prev_st + new_cnt) % n_u).astype(int)
                t_deg = float(np.degrees(np.sum(np.abs(k_seg_src[idxs])) * ds_u))
                merged[-1] = (prev_st, new_cnt, prev_sgn, prev_lbl, t_deg)
                continue
        merged.append(item)

    # Interpolate speed profile onto 2 m grid if provided
    v_u = ax_u = None
    if speed_sol is not None:
        v_s = np.asarray(speed_sol.stations_m, dtype=float)
        v_spd = np.asarray(speed_sol.speed_mps, dtype=float)
        L_v = float(v_s[-1] + (v_s[1] - v_s[0]) if len(v_s) > 1 else L_u)
        v_u = np.interp(s_u * (L_v / max(L_u, 1e-6)), v_s, v_spd, period=L_v)
        ax_u = (np.roll(v_u, -1) ** 2 - np.roll(v_u, 1) ** 2) / (4.0 * ds_u)

    corners_out = []
    n_c = len(merged)
    for ci, (st, cnt, sgn, label, turn_deg) in enumerate(merged):
        idxs = (np.arange(st, st + cnt) % n_u).astype(int)
        arc_m = cnt * ds_u
        end_idx = (st + cnt) % n_u
        if n_c >= 2:
            nxt_st = merged[(ci + 1) % n_c][0]
            follow_m = float(((nxt_st - end_idx) % n_u) * ds_u)
        else:
            follow_m = float(max(0.0, L_u - arc_m))

        k_seg = np.abs(k_u[idxs])
        half = max(1, cnt // 2)
        k_in = float(np.mean(k_seg[:half]))
        k_out = float(np.mean(k_seg[half:]))
        k_in_out = k_in / max(k_out, 1e-6)
        r_min = float(1.0 / max(float(np.max(k_seg)), 1e-9))

        # Apex timing alpha_apex: min inside white-line clearance (or peak |kappa| if no white_line)
        d_in = None
        if sgn > 0 and d_wht_r_u is not None:
            d_in = d_wht_r_u[idxs]
        elif sgn < 0 and d_wht_l_u is not None:
            d_in = d_wht_l_u[idxs]

        if d_in is not None and np.isfinite(d_in).any():
            ap_loc = int(np.nanargmin(d_in))
            d_wht_apex = float(d_in[ap_loc])
        else:
            ap_loc = int(np.argmax(k_seg))
            d_wht_apex = None
        alpha_apex = float(ap_loc / max(cnt - 1, 1))

        v_min_kph = float(np.min(v_u[idxs]) * 3.6) if v_u is not None else None
        exit_idx = (end_idx + int(round(30.0 / ds_u))) % n_u
        v_exit_kph = float(v_u[exit_idx] * 3.6) if v_u is not None else None

        if follow_m >= 250.0 and (v_min_kph is None or v_min_kph < 205.0):
            ctype = 'type1'
        elif v_min_kph is not None and v_min_kph >= 185.0:
            ctype = 'type3'
        else:
            ctype = 'type2'

        corners_out.append(dict(
            index=ci + 1,
            s_start_m=round(float(s_u[st]), 1),
            arc_m=round(arc_m, 1),
            dir=label,
            turn_deg=round(turn_deg, 1),
            following_straight_m=round(follow_m, 1),
            corner_type=ctype,
            alpha_apex=round(alpha_apex, 3),
            k_in_out=round(k_in_out, 3),
            r_min_m=round(r_min, 1),
            d_wht_apex_m=round(d_wht_apex, 3) if d_wht_apex is not None else None,
            v_min_kph=round(v_min_kph, 1) if v_min_kph is not None else None,
            v_exit_kph=round(v_exit_kph, 1) if v_exit_kph is not None else None,
        ))

    # Physical braking-zone threshold (first 60%) vs trail (last 40%) stats
    braking_stats = dict(
        zone_count=0,
        threshold_kappa_p50=0.0,
        threshold_r_p50_m=99999.0,
        threshold_angle_p50_deg=0.0,
        trail_kappa_p50=0.0,
        trail_dkds_p50=0.0,
    )
    if v_u is not None and ax_u is not None:
        brk_runs = _find_periodic_runs(ax_u < -4.0)
        th_k, th_ang, tr_k, tr_dk = [], [], [], []
        dn_ds_deg = np.degrees(np.abs(np.gradient(n_u_lat, ds_u))) if n_u_lat is not None else None
        z_cnt = 0
        for st, cnt in brk_runs:
            idxs = (np.arange(st, st + cnt) % n_u).astype(int)
            dv = float(v_u[idxs[0]] - v_u[idxs[-1]])
            if cnt < 5 or dv < 10.0:  # >= 36 km/h heavy braking zone
                continue
            z_cnt += 1
            split = max(1, int(round(0.60 * cnt)))
            i_th = idxs[:split]
            i_tr = idxs[split:]
            th_k.append(np.abs(k_u[i_th]))
            if dn_ds_deg is not None:
                th_ang.append(dn_ds_deg[i_th])
            if len(i_tr):
                tr_k.append(np.abs(k_u[i_tr]))
                tr_dk.append(np.abs(dk_u[i_tr]))
        if z_cnt > 0 and th_k:
            tk_all = np.concatenate(th_k)
            tk_p50 = float(np.median(tk_all))
            braking_stats = dict(
                zone_count=z_cnt,
                threshold_kappa_p50=round(tk_p50, 6),
                threshold_r_p50_m=round(min(1.0 / max(tk_p50, 1e-9), 99999.0), 1),
                threshold_angle_p50_deg=round(float(np.median(np.concatenate(th_ang))), 2) if th_ang else 0.0,
                trail_kappa_p50=round(float(np.median(np.concatenate(tr_k))), 6) if tr_k else 0.0,
                trail_dkds_p50=round(float(np.median(np.concatenate(tr_dk))), 6) if tr_dk else 0.0,
            )

    t1 = [c['alpha_apex'] for c in corners_out if c['corner_type'] == 'type1']
    apx_dw = [c['d_wht_apex_m'] for c in corners_out if c['d_wht_apex_m'] is not None]
    return dict(
        corner_count=len(corners_out),
        type1_count=len(t1),
        type1_alpha_apex_median=round(float(np.median(t1)), 3) if t1 else None,
        apex_d_wht_p50_m=round(float(np.median(apx_dw)), 3) if apx_dw else None,
        apex_kerb_usage_pct=round(float(np.mean([d < 1.0 for d in apx_dw]) * 100.0), 1) if apx_dw else 0.0,
        braking_zones=braking_stats,
        corners=corners_out,
    )


def evaluate_3d_physics_qss(
    points_3d,
    *,
    trn_source=None,
    surface_up_xyz: np.ndarray | None = None,
    normals_3d: np.ndarray | None = None,
    ensemble: Sequence[tuple[float, VD.CarAeroChassisProfile]] | None = None,
    peloton: Mapping[str, Sequence[VD.CarAeroChassisProfile]] | None = None,
    wing_setup: VD.WingSetup | str | Sequence[float] | float | None = 'medium',
    barometric_pressure: float = 1.0,
    fuel_kg: float = 40.0,
    xmode_source=None,
    maintrack_spline_pts: np.ndarray | None = None,
    _grid_out: dict | None = None,
    _clocks_out: list | None = None,
) -> dict:
    """Independent 3D QSS evaluation across F1 2025, F1 2026, and F2 2025 with true 3D banking.

    The optional destinations receive this solution's exact grid and per-car
    clocks for interval timing. Neither is serialized in the report.
    """
    from . import ocp as OCP

    ens = list(ensemble) if ensemble is not None else OCP.default_representative_ensemble(peloton)
    grid = build_qss_grid_with_banking(points_3d, trn_source=trn_source, surface_up_xyz=surface_up_xyz, normals_3d=normals_3d)

    per_pkg: dict[str, list[tuple[float, float]]] = {}
    weighted = 0.0
    primary_sol: VD.SpeedSolution3D | None = None
    primary_mass = 840.0
    wing_by_package = {prof.package: VD.ai_wing_setup(prof.package, wing_setup) for _, prof in ens}
    if _clocks_out is not None:
        _clocks_out.clear()

    for w_c, prof in ens:
        sol = VD.solve_qss_3d(
            grid, prof, wing_by_package[prof.package],
            xmode_map=xmode_source,
            fuel_kg=fuel_kg,
            barometric_pressure=barometric_pressure,
            maintrack_spline_pts=maintrack_spline_pts,
        )
        if _clocks_out is not None:
            _clocks_out.append((float(w_c), sol))
        weighted += float(w_c) * sol.lap_time_s
        per_pkg.setdefault(prof.package, []).append((float(w_c), sol.lap_time_s))
        if primary_sol is None and 'f1_2025' in prof.package:
            primary_sol = sol
            wing = wing_by_package[prof.package]
            primary_mass = prof.base_mass_kg + float(fuel_kg)
    w_sum = sum(float(w_c) for w_c, _ in ens)
    if w_sum > 0.0:
        weighted /= w_sum
    if primary_sol is None:
        _, prof0 = ens[0]
        wing = wing_by_package[prof0.package]
        primary_sol = VD.solve_qss_3d(
            grid, prof0, wing,
            xmode_map=xmode_source,
            fuel_kg=fuel_kg,
            barometric_pressure=barometric_pressure,
            maintrack_spline_pts=maintrack_spline_pts,
        )
        primary_mass = prof0.base_mass_kg + float(fuel_kg)

    # Speed-band time breakdown (<150, 150-250, >=250 km/h) on primary F1 2025 car
    v = primary_sol.speed_mps
    # Include the last station-to-finish interval, which can be shorter
    # than 5 m. Use the same clock as the reported class and lap times.
    v_mid = np.maximum(0.5 * (v + np.roll(v, -1)), 0.5)
    dt = np.diff(np.r_[primary_sol.elapsed_time_s, primary_sol.lap_time_s])
    v_kph = v_mid * 3.6
    t_slow = float(np.sum(dt[v_kph < 150.0]))
    t_med = float(np.sum(dt[(v_kph >= 150.0) & (v_kph < 250.0)]))
    t_fast = float(np.sum(dt[v_kph >= 250.0]))

    # Compute aerodynamic-removed apparent gravity g_z/g along track (crest lift-off check)
    kap_v = np.asarray(grid['kappa_v'], dtype=float)
    kap_h = np.asarray(grid['kappa_h'], dtype=float)
    theta = np.asarray(grid['grade_rad'], dtype=float)
    phi_in = np.asarray(grid['banking_in_rad'], dtype=float)
    gz_arr = GRAVITY * np.cos(theta) * np.cos(phi_in) + (v ** 2) * (kap_v + kap_h * np.sin(phi_in))
    min_gz_g = float(np.min(gz_arr) / GRAVITY)
    min_fz_g = float(np.min(primary_sol.normal_load_n) / (primary_mass * GRAVITY))

    if _grid_out is not None:
        _grid_out.clear()
        _grid_out.update(grid)
    return dict(
        model_context=dict(
            banking=VD.surface_grid_summary(grid),
            vehicles=[dict(package=prof.package, car=prof.car, weight=float(weight), vtf_source=prof.vtf_source,
                           ers_mode_id=VD._resolve_ers_mode_id(prof.ers_modes, None, default_hotlap=False),
                           tyre_physics_group=prof.tyre_physics_group) for weight, prof in ens],
            wing_setup=(wing.preset_name if isinstance(wing_setup, str) or wing_setup is None
                        else [float(wing.front_wing), float(wing.rear_wing)]),
            ai_wings={pkg: [ws.front_wing, ws.rear_wing] for pkg, ws in wing_by_package.items()},
            front_wing=float(wing.front_wing), rear_wing=float(wing.rear_wing),
            fuel_kg=float(fuel_kg), barometric_pressure=float(barometric_pressure), grip_scale=1.0,
            surface_state=None, tyre_compound=None, ers_mode='vehicle_default', initial_ers_energy_j=None,
        ),
        class_lap_times_s={pkg: round(float(np.average([lap for _, lap in rows], weights=[w for w, _ in rows])), 4)
                           for pkg, rows in per_pkg.items() if sum(w for w, _ in rows) > 0},
        weighted_lap_s=round(float(weighted), 4),
        primary_lap_s=round(float(primary_sol.lap_time_s), 4),
        vmax_kph=round(float(primary_sol.vmax_mps * 3.6), 1),
        vmin_kph=round(float(primary_sol.vmin_mps * 3.6), 1),
        min_gz_g=round(min_gz_g, 3),
        min_fz_g=round(min_fz_g, 3),
        speed_band_times_s=dict(
            slow_lt150_s=round(t_slow, 3),
            med_150_250_s=round(t_med, 3),
            fast_ge250_s=round(t_fast, 3),
        ),
        _primary_solution=primary_sol,
    )


def evaluate_line_quality(
    points_3d: np.ndarray,
    *,
    ref_points_3d: np.ndarray | None = None,
    ref_normals_3d: np.ndarray | None = None,
    surface_up_xyz: np.ndarray | None = None,
    white_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    racing_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    track_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    runoff_lim_lr: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    protected_mask: np.ndarray | None = None,
    trn_source=None,
    native_curve=None,
    ensemble: Sequence[tuple[float, VD.CarAeroChassisProfile]] | None = None,
    peloton: Mapping[str, Sequence[VD.CarAeroChassisProfile]] | None = None,
    wing_setup: str = 'medium',
    barometric_pressure: float = 1.0,
    fuel_kg: float = 40.0,
    baseline_points_3d: np.ndarray | None = None,
    min_curv_points_3d: np.ndarray | None = None,
    car_half_width_m: float = 1.00,
    max_kerb_encroach_m: float = 0.40,
    native_signed: bool = False,
    racing_line_known: np.ndarray | None = None,
    xmode_source=None,
    maintrack_spline_pts: np.ndarray | None = None,
) -> dict:
    """Compute complete JSON-serializable motorsport quality report for the native curve."""
    pts = _clean_closed_xyz(points_3d)
    bg = evaluate_buildgraph_audit(pts, protected_mask=protected_mask)

    # Prefer geometric white-line centerline for straight/corner road segmentation whenever available
    straight_ref = ref_points_3d
    if ref_points_3d is not None and ref_normals_3d is not None and white_lim_lr is not None:
        ref_arr = _clean_closed_xyz(ref_points_3d)
        nrm_arr = np.asarray(ref_normals_3d, dtype=float)
        parsed_w = normalize_lr_lanes(white_lim_lr, len(ref_arr), native_signed=native_signed)
        if parsed_w is not None and len(nrm_arr) == len(ref_arr):
            w_l, w_r = parsed_w
            mid_off = 0.5 * (w_l + w_r)
            mid_off = np.where(np.isfinite(mid_off) & (w_l <= w_r), mid_off, 0.0)
            straight_ref = ref_arr + mid_off[:, None] * nrm_arr

    straights = evaluate_straight_discipline(pts, ref_points_3d=straight_ref)

    qss_raw = evaluate_3d_physics_qss(
        native_curve if native_curve is not None else pts,
        trn_source=trn_source,
        surface_up_xyz=surface_up_xyz,
        normals_3d=ref_normals_3d,
        ensemble=ensemble,
        peloton=peloton,
        wing_setup=wing_setup,
        barometric_pressure=barometric_pressure,
        fuel_kg=fuel_kg,
        xmode_source=xmode_source,
        maintrack_spline_pts=maintrack_spline_pts,
    )
    primary_sol = qss_raw.pop('_primary_solution')
    qss_raw['model_context']['racing_line_complete'] = racing_line_known is None or bool(np.all(racing_line_known))

    # Gate-level interior straight mask (eroded away from corner exit/turn-in kerbs)
    gate_straight_mask = None
    if straight_ref is not None:
        ref_clean = _clean_closed_xyz(straight_ref)
        nodes_ref = NR.route_node_radii(ref_clean, closed=True)
        r_ref = np.abs(NR.gate_clamped_radii(nodes_ref['end_parameter_bc'], closed=True))
        raw_str = r_ref >= 499.0
        # Erode by ~35 m from corner boundaries so corner exit/entry kerbs aren't counted as straightaways
        med_ds = float(np.median(nodes_ref['segment_lengths'])) if len(nodes_ref['segment_lengths']) else 10.0
        erode_k = max(1, int(round(35.0 / max(med_ds, 1.0))))
        eroded = raw_str.copy()
        for sh in range(1, erode_k + 1):
            eroded &= np.roll(raw_str, sh) & np.roll(raw_str, -sh)
        gate_straight_mask = eroded

    has_frame = ref_points_3d is not None and ref_normals_3d is not None
    corridor = evaluate_corridor_safety(
        pts, ref_points_3d if has_frame else pts, ref_normals_3d if has_frame else np.zeros_like(pts),
        white_lim_lr=white_lim_lr, racing_lim_lr=racing_lim_lr,
        track_lim_lr=track_lim_lr, runoff_lim_lr=runoff_lim_lr, trn_source=trn_source,
        car_half_width_m=car_half_width_m, max_kerb_encroach_m=max_kerb_encroach_m,
        straight_mask=gate_straight_mask, native_signed=native_signed, racing_line_known=racing_line_known,
    )

    corners = evaluate_corners_and_apexes(
        pts,
        ref_points_3d=ref_points_3d,
        ref_normals_3d=ref_normals_3d,
        white_lim_lr=white_lim_lr,
        racing_lim_lr=racing_lim_lr,
        speed_sol=primary_sol,
        native_signed=native_signed,
    )

    comparisons = {}
    if baseline_points_3d is not None:
        q_base = evaluate_3d_physics_qss(
            baseline_points_3d,
            trn_source=trn_source,
            surface_up_xyz=(surface_up_xyz if baseline_points_3d is pts else None),
            normals_3d=ref_normals_3d,
            ensemble=ensemble,
            peloton=peloton,
            wing_setup=wing_setup,
            barometric_pressure=barometric_pressure,
            fuel_kg=fuel_kg,
            xmode_source=xmode_source,
            maintrack_spline_pts=maintrack_spline_pts,
        )
        q_base.pop('_primary_solution', None)
        comparisons['vs_baseline'] = dict(
            weighted_delta_s=round(qss_raw['weighted_lap_s'] - q_base['weighted_lap_s'], 4),
            primary_delta_s=round(qss_raw['primary_lap_s'] - q_base['primary_lap_s'], 4),
            class_deltas_s={
                k: round(qss_raw['class_lap_times_s'][k] - q_base['class_lap_times_s'][k], 4)
                for k in qss_raw['class_lap_times_s']
                if k in q_base['class_lap_times_s']
            },
        )
    if min_curv_points_3d is not None:
        q_mc = evaluate_3d_physics_qss(
            min_curv_points_3d,
            trn_source=trn_source,
            surface_up_xyz=(surface_up_xyz if min_curv_points_3d is pts else None),
            normals_3d=ref_normals_3d,
            ensemble=ensemble,
            peloton=peloton,
            wing_setup=wing_setup,
            barometric_pressure=barometric_pressure,
            fuel_kg=fuel_kg,
            xmode_source=xmode_source,
            maintrack_spline_pts=maintrack_spline_pts,
        )
        q_mc.pop('_primary_solution', None)
        comparisons['vs_min_curvature'] = dict(
            weighted_delta_s=round(qss_raw['weighted_lap_s'] - q_mc['weighted_lap_s'], 4),
            primary_delta_s=round(qss_raw['primary_lap_s'] - q_mc['primary_lap_s'], 4),
            class_deltas_s={
                k: round(qss_raw['class_lap_times_s'][k] - q_mc['class_lap_times_s'][k], 4)
                for k in qss_raw['class_lap_times_s']
                if k in q_mc['class_lap_times_s']
            },
        )

    pass_gates = dict(
        corridor_safety=corridor['passed'],
        straight_discipline=bool(straights['passed']),
        buildgraph_smooth=bool(bg['bgj190_p50_pct'] < 18.0 and bg['bgj190_p95_pct'] < 45.0 and bg['straight_alt_rate'] < 0.65),
        crest_no_liftoff=bool(qss_raw['min_fz_g'] >= 0.14),
        beats_min_curvature=(
            bool(comparisons['vs_min_curvature']['weighted_delta_s'] < 0.0)
            if 'vs_min_curvature' in comparisons
            else None
        ),
    )

    return dict(
        buildgraph=bg,
        straights=straights,
        corridor=corridor,
        corners=corners,
        qss_3d=qss_raw,
        comparisons=comparisons,
        pass_gates=pass_gates,
    )


def read_aispline_corridor_geometry(root: ET.Element) -> dict:
    """Read signed waypoint offsets of the main route in link order."""
    routes = root.find('routes')
    main = next(r for r in routes if r.get('type') == 'track')
    links = {int(e.get('id')): e for e in root.find('links')}
    ids = [int(links[i].get('to_gate'))
           for i in range(int(main.get('from_link')), int(main.get('to_link')) + 1)]
    gates = {int(g.get('id')): g for g in root.find('gates')}
    ordered = [gates[i] for i in ids]
    points = np.array([[float(g.find('position').get(c)) for c in 'xyz'] for g in ordered])
    normals = np.array([[float(g.find('normal').get(c)) for c in 'xyz'] for g in ordered])
    waypoints = [{wp.get('type'): float(wp.get('length', 'nan')) for wp in g.findall('waypoints/*')}
                 for g in ordered]
    racing_line = np.array([wp.get('racing_line', np.nan) for wp in waypoints])
    # Keep a geometric placeholder for shape diagnostics. It cannot certify any missing gate or TRN.
    offset = np.where(np.isfinite(racing_line), racing_line, 0.)
    geometry = dict(ids=ids, points=points, normals=normals, racing_line=racing_line,
                    racing_points=points + normals * offset[:, None])
    for name in ('white_line', 'racing_limit', 'track_limit', 'run_off', 'wall'):
        left, right = 'left_' + name, 'right_' + name
        geometry[name] = (
            np.array([(wp.get(left, np.nan), wp.get(right, np.nan)) for wp in waypoints])
            if any(left in wp or right in wp for wp in waypoints) else None)
    return geometry


def evaluate_aispline_corridor(
    root: ET.Element, *, trn_source=None, car_half_width_m: float = 1.0,
    max_kerb_encroach_m: float = 0.40, trn_step_m: float = 1.5,
) -> dict:
    """Audit the exported racing line without running the QSS analysis."""
    g = read_aispline_corridor_geometry(root)
    return evaluate_corridor_safety(
        g['racing_points'], g['points'], g['normals'], white_lim_lr=g['white_line'],
        racing_lim_lr=g['racing_limit'], track_lim_lr=g['track_limit'], runoff_lim_lr=g['run_off'],
        trn_source=trn_source, car_half_width_m=car_half_width_m,
        max_kerb_encroach_m=max_kerb_encroach_m, trn_step_m=trn_step_m, native_signed=True,
        racing_line_known=np.isfinite(g['racing_line']),
    )


def evaluate_aispline_xml(
    root: ET.Element,
    *,
    trn_source=None,
    ensemble: Sequence[tuple[float, VD.CarAeroChassisProfile]] | None = None,
    peloton: Mapping[str, Sequence[VD.CarAeroChassisProfile]] | None = None,
    wing_setup: str = 'medium',
    barometric_pressure: float = 1.0,
    fuel_kg: float = 40.0,
    xmode_source=None,
    maintrack_spline_pts: np.ndarray | None = None,
) -> dict:
    """Parse an F1 25 `.aispline` XML root and compute full motorsport + engine-invariant audit."""
    from . import ocp as OCP

    g = read_aispline_corridor_geometry(root)
    nrm = g['normals']
    rl_vals = g['racing_line']
    report = evaluate_line_quality(
        g['racing_points'],
        ref_points_3d=g['points'],
        ref_normals_3d=nrm,
        native_curve=root,
        white_lim_lr=g['white_line'],
        racing_lim_lr=g['racing_limit'],
        track_lim_lr=g['track_limit'],
        runoff_lim_lr=g['run_off'],
        protected_mask=OCP.protected_fork_join_mask(root, g['ids'], stencil_radius=1),
        trn_source=trn_source,
        ensemble=ensemble,
        peloton=peloton,
        wing_setup=wing_setup,
        barometric_pressure=barometric_pressure,
        fuel_kg=fuel_kg,
        native_signed=True,
        racing_line_known=np.isfinite(rl_vals),
        xmode_source=xmode_source,
        maintrack_spline_pts=maintrack_spline_pts,
    )

    # Engine marker channel counts
    marker_counts = dict(
        corner_start=len(list(root.iter('corner_start_line'))),
        corner_end=len(list(root.iter('corner_end_line'))),
        brake_line=len(list(root.iter('brake_line'))),
        retire_line=len(list(root.iter('retire_line'))),
        racing_line_missing_gates=int(np.count_nonzero(~np.isfinite(rl_vals))),
        racing_line_max_abs_m=(round(float(np.max(np.abs(rl_vals[np.isfinite(rl_vals)]))), 6)
                               if np.isfinite(rl_vals).any() else None),
        normal_norm_err_max=round(float(np.max(np.abs(np.linalg.norm(nrm, axis=1) - 1.0))), 6),
    )
    report['xml_invariants'] = marker_counts
    return report
