"""Periodic racing-line optimization with direct Radau collocation and a two-step fallback."""
from __future__ import annotations

import dataclasses
import math
import time
from typing import Mapping, Sequence, Protocol

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags

from .qss import GRAVITY, FZ_REF_N, ROLLING_RESISTANCE_COEFF


class _DarbouxRibbon3D(Protocol):
    L_ref: float
    s_fine: np.ndarray

    def eval_frame(self, s_query): ...
    def dynamics_frame(self, s_query, right_limit, left_limit): ...
    def eval_corridor_flu(self, s_query): ...


FOLD_EPS = 0.20
RADAU_SPEED_SCALE = 50.
RADAU_INITIAL_TOL = 1.e-6


@dataclasses.dataclass
class _OcpVehicleModel:
    mass_kg: float
    qa_cl: float          # Downforce factor: F_down = qa_cl * v^2 [N / (m/s)^2]
    qd_cd: float          # Drag factor: F_drag = qd_cd * v^2 [N / (m/s)^2]
    mu_lat0: float
    mu_drv0: float
    mu_brk_eff: float     # eta_brake * mu_brk0
    k_load: float
    wheelbase_k: float
    eta_trans: float
    a_brk_mech_max: float
    p_poly_coeffs: np.ndarray  # smooth polynomial coeffs for P(v) in W over normalized u=(v-55)/45
    p_lut: np.ndarray
    delta_mu_kerb: float = 0.015
    sigma_kerb_ref: float = 0.75
    c_rr: float = ROLLING_RESISTANCE_COEFF
    v_min: float = 6.0
    v_max: float = 108.0
    power_steps_per_mps: int = 1
    limiter_speeds_mps: tuple[float, float] | None = None
    # Virtual endpoint and ICE-only correction for the cell that straddles the cut.
    cut_node: int = -1
    cut_slope: float | None = None
    cut_right_w: float = 0.
    cut_ice_w: float = 0.
    has_ers: bool = True

    def mesh_power_w(self, speed: float) -> float:
        """Use the sampled drive grid for the mesh guess and convex fallback."""
        at = speed * self.power_steps_per_mps
        i = min(max(int(at), 0), len(self.p_lut)-2)
        frac = min(max(at-i, 0.), 1.)
        total = self.p_lut[i]*(1.-frac) + self.p_lut[i+1]*frac
        if self.limiter_speeds_mps and self.cut_node >= 0:
            end = self.limiter_speeds_mps[1]
            # Test speed before indexing. A value one ULP below the
            # limit can round to the next integer when converted to a LUT index.
            if self.cut_slope is None and speed < end:
                if at > self.cut_node:
                    total += self.cut_right_w*(at-self.cut_node)
            elif i == self.cut_node:
                if speed >= end:
                    total -= self.cut_ice_w*(1.-frac)
                else:
                    total -= self.cut_ice_w*frac*self.cut_slope
        return float(total)


def _find_periodic_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return list of (start_idx, length) runs of True on a periodic 1D boolean mask."""
    m = np.asarray(mask, dtype=bool)
    n = len(m)
    if n == 0 or not np.any(m):
        return []
    if np.all(m):
        return [(0, n)]
    # Start right after a False so no run wraps awkwardly at index 0
    first_false = int(np.flatnonzero(~m)[0])
    shifted = np.roll(m, -first_false)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if shifted[i]:
            j = i
            while j < n and shifted[j]:
                j += 1
            runs.append(((i + first_false) % n, j - i))
            i = j
        else:
            i += 1


    return runs


def _build_adaptive_mesh(
    ribbon: _DarbouxRibbon3D,
    prot_mask: np.ndarray,
    *,
    target_intervals: int | None = None,
) -> tuple[np.ndarray, dict[int, tuple[float, float | None]]]:
    """Construct curvature- and crest-adaptive periodic mesh with exact nodes at pinned pit gates.

    Returns (s_nodes, pin_map) where s_nodes has shape (N,) strictly increasing in [0, L_ref),
    and pin_map maps mesh index k -> (n_pin_flu, chi_pin_or_None).
    """
    L = ribbon.L_ref
    if target_intervals is None:
        # Target ~240..380 intervals with smooth 6:1 density grading (~5 m corners, ~18-22 m straights,
        # adj_ratio <= 1.2 -> ZERO sawtooth interval jumps!)
        n_target = int(np.clip(round(L / 13.0), 230, 380))
    else:
        n_target = int(np.clip(target_intervals, 80, 480))

    # Curvature + vertical crest density function (high density in corners/chicanes & crests)
    oz_abs = np.abs(ribbon.Omega_z)
    oy_abs = np.abs(ribbon.Omega_y)
    rad = max(2, int(round(22.0 / max(L / len(oz_abs), 0.5))))
    g = np.arange(-rad, rad + 1, dtype=float)
    ker = np.exp(-0.5 * (g / max(rad * 0.45, 1.0)) ** 2)
    ker /= float(np.sum(ker))
    oz_sm = np.convolve(np.pad(oz_abs, rad, mode='wrap'), ker, mode='valid')
    oy_sm = np.convolve(np.pad(oy_abs, rad, mode='wrap'), ker, mode='valid')

    # Floor of 2.0 caps straight-to-corner step ratio smoothly without discontinuous bisection sawtooths
    density = 2.0 + 130.0 * np.minimum(oz_sm, 0.08) + 55.0 * np.minimum(oy_sm, 0.03)
    cum = np.r_[0.0, np.cumsum(0.5 * (density + np.roll(density, -1)) * (L / len(density)))]
    cum /= float(cum[-1])
    u_targets = np.linspace(0.0, 1.0, n_target, endpoint=False)
    s_nodes = np.interp(u_targets, cum, np.r_[ribbon.s_fine, L])

    # Insert exact stations for pinned gates (merging any adaptive node within min_sep to avoid slivers)
    pin_entries: list[tuple[float, float, float | None]] = []
    if np.any(prot_mask):
        n_g = len(prot_mask)
        for gi in np.flatnonzero(prot_mask):
            s_p = float(ribbon.gate_s[gi]) % L
            n_p = float(ribbon.gate_n_flu[gi])
            # Pin heading chi ONLY when an adjacent gate is also pinned (prevents over-constraining single gate)
            adj_pinned = bool(prot_mask[(gi - 1) % n_g] or prot_mask[(gi + 1) % n_g])
            chi_p = float(ribbon.gate_chi[gi]) if adj_pinned else None
            pin_entries.append((s_p, n_p, chi_p))

    if not pin_entries:
        return np.sort(s_nodes), {}

    # Remove adaptive nodes too close (< 1.8 m periodic) to any pinned station
    min_sep = 1.8
    keep = np.ones(len(s_nodes), dtype=bool)
    for s_p, _, _ in pin_entries:
        d_per = np.abs((s_nodes - s_p + 0.5 * L) % L - 0.5 * L)
        keep &= d_per >= min_sep
    # Deduplicate pinned stations closer than 0.5 m
    pin_entries.sort(key=lambda t: t[0])
    merged_pins: list[tuple[float, float, float | None]] = []
    for sp, np_v, cp_v in pin_entries:
        if merged_pins and abs(sp - merged_pins[-1][0]) < 0.5:
            continue
        merged_pins.append((sp, np_v, cp_v))

    all_s = np.concatenate([s_nodes[keep], np.array([p[0] for p in merged_pins], dtype=float)])
    all_s = np.sort(all_s)
    pin_map: dict[int, tuple[float, float | None]] = {}
    for sp, np_v, cp_v in merged_pins:
        k = int(np.argmin(np.abs((all_s - sp + 0.5 * L) % L - 0.5 * L)))
        pin_map[k] = (np_v, cp_v)
    return all_s, pin_map


# ---------------------------------------------------------------------------
# Stage 1: Convex Corridor-Feasible Min-Curvature + Geodesic QP & 3D QSS
# ---------------------------------------------------------------------------
def _mesh_diff_operators(s_nodes: np.ndarray, L_ref: float) -> tuple[np.ndarray, csr_matrix, csr_matrix, np.ndarray]:
    """Return (h_k, D1, D2, w_trap) on non-uniform periodic spatial mesh."""
    n = len(s_nodes)
    h = np.diff(np.r_[s_nodes, s_nodes[0] + L_ref])
    h = np.maximum(h, 0.25)
    h_prev = np.roll(h, 1)
    w_trap = 0.5 * (h + h_prev)

    idx = np.arange(n)
    # Forward first difference D1: (n[k+1] - n[k]) / h[k]
    D1 = csr_matrix(
        (
            np.column_stack([-1.0 / h, 1.0 / h]).ravel(),
            (np.repeat(idx, 2), np.column_stack([idx, (idx + 1) % n]).ravel()),
        ),
        shape=(n, n),
    )
    # Non-uniform centered second derivative D2
    c_prev = 2.0 / (h_prev * (h_prev + h))
    c_curr = -2.0 / (h_prev * h)
    c_next = 2.0 / (h * (h_prev + h))
    D2 = csr_matrix(
        (
            np.column_stack([c_prev, c_curr, c_next]).ravel(),
            (np.repeat(idx, 3), np.column_stack([(idx - 1) % n, idx, (idx + 1) % n]).ravel()),
        ),
        shape=(n, n),
    )
    return h, D1, D2, w_trap


def _solve_convex_path_qp(
    s_nodes: np.ndarray,
    L_ref: float,
    r_xyz: np.ndarray,
    e_n_xyz: np.ndarray,
    n_lo: np.ndarray,
    n_hi: np.ndarray,
    *,
    w_curv: np.ndarray | None = None,
    w_len: np.ndarray | None = None,
    w_d3: float = 0.25,
    w_prox: float = 0.0,
    n_prox: np.ndarray | None = None,
    n_init: np.ndarray | None = None,
    w_anchor: np.ndarray | None = None,
    n_anchor: np.ndarray | None = None,
    maxiter: int = 450,
) -> np.ndarray:
    """Solve strictly convex Cartesian Heilmeier (2020) minimum-curvature + geodesic QP via L-BFGS-B.

    Minimizes int [ w_curv * ||P''(s)||_XZ^2 + w_len * ||P'(s)||_XZ^2 + w_d3 * (n'''(s))^2 ] ds
    for P(s) = r(s) + n(s) * e_n(s) subject to exact corridor box bounds & equality pins.
    Unlike curvilinear (oz + n'' + oz^2 n)^2, Cartesian curvature energy properly clips the inside
    apex on both 90-deg and 180-deg hairpins while remaining strictly convex in n.
    """
    n = len(s_nodes)
    h, D1, D2, w_trap = _mesh_diff_operators(s_nodes, L_ref)
    rx = np.asarray(r_xyz[:, 0], dtype=float)
    rz = np.asarray(r_xyz[:, 2], dtype=float)
    ex = np.asarray(e_n_xyz[:, 0], dtype=float)
    ez = np.asarray(e_n_xyz[:, 2], dtype=float)

    wc = np.ones(n, dtype=float) if w_curv is None else np.asarray(w_curv, dtype=float)
    wl = np.full(n, 2e-5, dtype=float) if w_len is None else np.asarray(w_len, dtype=float)

    D2x = (D2 @ diags(ex)).tocsr()
    D2z = (D2 @ diags(ez)).tocsr()
    bx = D2 @ rx
    bz = D2 @ rz

    D1x = (D1 @ diags(ex)).tocsr()
    D1z = (D1 @ diags(ez)).tocsr()
    dx = D1 @ rx
    dz = D1 @ rz

    W_c = diags(w_trap * wc)
    W_l = diags(h * wl)
    H = (
        D2x.T @ W_c @ D2x + D2z.T @ W_c @ D2z
        + D1x.T @ W_l @ D1x + D1z.T @ W_l @ D1z
    ).tocsc()
    g = (
        D2x.T @ (w_trap * wc * bx) + D2z.T @ (w_trap * wc * bz)
        + D1x.T @ (h * wl * dx) + D1z.T @ (h * wl * dz)
    )

    if w_d3 > 0.0:
        D3 = (D1 @ D2).tocsr()
        H = H + (float(w_d3) * (D3.T @ diags(h) @ D3)).tocsc()
    if w_prox > 0.0 and n_prox is not None:
        H = H + diags(float(w_prox) * w_trap)
        g = g - float(w_prox) * w_trap * np.asarray(n_prox, dtype=float)
    if w_anchor is not None and n_anchor is not None:
        wa = np.asarray(w_anchor, dtype=float)
        if np.any(wa > 0.0):
            H = H + diags(wa * w_trap)
            g = g - (wa * w_trap) * np.asarray(n_anchor, dtype=float)

    H = (H + diags(np.full(n, 1e-9))).tocsr()
    h_scale = max(float(np.mean(H.diagonal())), 1e-6)
    H_s = H * (1.0 / h_scale)
    g_s = g * (1.0 / h_scale)

    x0 = np.clip(0.5 * (n_lo + n_hi) if n_init is None else np.asarray(n_init, dtype=float), n_lo, n_hi)
    bounds = list(zip(n_lo.tolist(), n_hi.tolist()))

    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        Hx = H_s @ x
        val = 0.5 * float(np.dot(x, Hx)) + float(np.dot(g_s, x))
        grad = Hx + g_s
        return val, grad

    res = minimize(fg, x0, method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': maxiter, 'ftol': 1e-13, 'gtol': 1e-8})
    return np.clip(res.x, n_lo, n_hi)


def _straight_core_profile(
    ribbon: _DarbouxRibbon3D,
    s_nodes: np.ndarray,
    pin_map: Mapping[int, tuple[float, float | None]] | None = None,
    *,
    margin_m: float = 22.0,
    min_len_m: float = 80.0,
    pin_margin_m: float = 30.0,
) -> tuple[np.ndarray, list[list[int]]]:
    """Detect genuine straightaway interiors on the ribbon for geodesic discipline.

    Returns ``(w_str_node, runs)`` where ``w_str_node`` is a smooth ``[0, 1]`` straight
    weight on ``s_nodes`` (cosine-tapered at corner transitions) and ``runs`` are
    node-index sequences on straightaway cores (leaving ``pin_margin_m`` free around
    pinned pit fork/join nodes so the spline flows smoothly through fixed pins).
    """
    L = float(ribbon.L_ref)
    n_fine = len(ribbon.s_fine)
    if n_fine < 16 or L < min_len_m:
        return np.zeros(len(s_nodes), dtype=float), []
    ds_r = L / n_fine
    oz_abs = np.abs(ribbon.Omega_z)
    oz_sm = uniform_filter1d(oz_abs, size=max(3, int(round(12.0 / ds_r))), mode='wrap')
    oz_env = maximum_filter1d(oz_sm, size=1 + 2 * max(1, int(round(margin_m / ds_r))), mode='wrap')
    is_str_fine = np.zeros(n_fine, dtype=bool)
    w_str_fine = np.zeros(n_fine, dtype=float)
    for start, count in _find_periodic_runs(oz_env < 0.0012):
        if count * ds_r < min_len_m or count == n_fine:
            continue
        fine = np.arange(start, start + count) % n_fine
        xy = ribbon.r_fine[fine][:, [0, 2]]
        chord = xy[-1] - xy[0]
        clen = float(np.linalg.norm(chord))
        if clen < 50.0:
            continue
        offset = xy - xy[0]
        lateral = offset[:, 0] * chord[1] - offset[:, 1] * chord[0]
        # Skip gently curving arcs whose own reference centerline bows > 1.0 m from a straight chord
        if float(np.max(np.abs(lateral))) <= 1.0 * clen:
            is_str_fine[fine] = True
            ramp = min(count // 3, max(1, int(round(18.0 / ds_r))))
            w_run = np.ones(count, dtype=float)
            if ramp > 1:
                t = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ramp)))
                w_run[:ramp] = t
                w_run[-ramp:] = t[::-1]
            w_str_fine[fine] = np.maximum(w_str_fine[fine], w_run)

    w_node = np.interp(s_nodes, ribbon.s_fine, w_str_fine, period=L)
    core_node = np.interp(s_nodes, ribbon.s_fine, is_str_fine.astype(float), period=L) > 0.5
    if pin_map:
        for k_pin in pin_map:
            d_pin = np.abs((s_nodes - s_nodes[k_pin] + 0.5 * L) % L - 0.5 * L)
            core_node &= d_pin > float(pin_margin_m)
    N = len(s_nodes)
    runs: list[list[int]] = []
    for st, cnt in _find_periodic_runs(core_node):
        if cnt >= 4:
            runs.append([(st + j) % N for j in range(cnt)])
    return w_node, runs


def _straight_geodesic_targets(
    n_vec: np.ndarray,
    s_nodes: np.ndarray,
    L_ref: float,
    r_xyz: np.ndarray,
    e_n_xyz: np.ndarray,
    n_lo: np.ndarray,
    n_hi: np.ndarray,
    runs: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact corridor-feasible XZ straight-chord targets on straightaway cores.

    Each straight run solves a tiny 2-variable convex feasibility QP for the closest
    corridor-feasible straight line connecting the corner-exit and corner-entry endpoints,
    automatically pulling slightly inward from noisy gate-width dents so the straightaway
    maintains zero spurious curvature (R >= 500 m) while keeping endpoints free for C^2
    corner transitions.
    """
    N = len(s_nodes)
    tgt_n = np.asarray(n_vec, dtype=float).copy()
    tgt_w = np.zeros(N, dtype=float)
    if not runs:
        return tgt_n, tgt_w
    r_xz = np.asarray(r_xyz[:, [0, 2]], dtype=float)
    en_xz = np.asarray(e_n_xyz[:, [0, 2]], dtype=float)
    for seq in runs:
        idx = np.asarray(seq, dtype=int)
        if len(idx) < 4:
            continue
        p0, p1 = r_xz[idx[0]], r_xz[idx[-1]]
        ch = p1 - p0
        ch_len = float(np.linalg.norm(ch))
        if ch_len < 40.0:
            continue
        u_ch = ch / ch_len
        n_ch = np.array([-u_ch[1], u_ch[0]])
        if float(np.dot(n_ch, en_xz[idx[0]])) < 0.0:
            n_ch = -n_ch
        t_k = np.clip(((r_xz[idx] - p0) @ u_ch) / ch_len, 0.0, 1.0)
        y_ref = (r_xz[idx] - p0) @ n_ch
        en_proj = en_xz[idx] @ n_ch
        if np.any(np.abs(en_proj) < 0.5):
            continue
        y_lo = np.minimum(y_ref + n_lo[idx] * en_proj, y_ref + n_hi[idx] * en_proj)
        y_hi = np.maximum(y_ref + n_lo[idx] * en_proj, y_ref + n_hi[idx] * en_proj)
        y_cur = y_ref + tgt_n[idx] * en_proj
        y_a0, y_b0 = float(y_cur[0]), float(y_cur[-1])

        def _obj(ab: np.ndarray, a0: float = y_a0, b0: float = y_b0) -> float:
            da, db = float(ab[0]) - a0, float(ab[1]) - b0
            return da * da + db * db

        def _jac(ab: np.ndarray, a0: float = y_a0, b0: float = y_b0) -> np.ndarray:
            return np.array([2.0 * (float(ab[0]) - a0), 2.0 * (float(ab[1]) - b0)], dtype=float)

        cons = [
            {'type': 'ineq', 'fun': lambda ab, t=t_k, lo=y_lo: (1.0 - t) * ab[0] + t * ab[1] - lo,
             'jac': lambda ab, t=t_k: np.c_[1.0 - t, t]},
            {'type': 'ineq', 'fun': lambda ab, t=t_k, hi=y_hi: hi - ((1.0 - t) * ab[0] + t * ab[1]),
             'jac': lambda ab, t=t_k: np.c_[-(1.0 - t), -t]},
        ]
        res = minimize(
            _obj, np.array([y_a0, y_b0], dtype=float), jac=_jac, method='SLSQP', constraints=cons,
            bounds=[(float(y_lo[0]), float(y_hi[0])), (float(y_lo[-1]), float(y_hi[-1]))],
            options={'ftol': 1e-12, 'maxiter': 100},
        )
        if res.success and np.all(np.isfinite(res.x)):
            y_line = (1.0 - t_k) * float(res.x[0]) + t_k * float(res.x[1])
            if np.all(y_line >= y_lo - 1e-5) and np.all(y_line <= y_hi + 1e-5):
                n_line = np.clip((y_line - y_ref) / en_proj, n_lo[idx], n_hi[idx])
                w_seg = np.ones(len(idx), dtype=float)
                w_seg[0] = 0.0
                w_seg[-1] = 0.0
                if len(idx) >= 6:
                    w_seg[1] = 0.40
                    w_seg[-2] = 0.40
                tgt_n[idx] = n_line
                tgt_w[idx] = np.maximum(tgt_w[idx], w_seg)
    return tgt_n, tgt_w


def _path_kinematics_from_n(
    n_vec: np.ndarray,
    s_nodes: np.ndarray,
    L_ref: float,
    Omega_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact consistent (chi, kappa, u_kappa) from spatial lateral profile n(s)."""
    cs_n = CubicSpline(np.r_[s_nodes, s_nodes[0] + L_ref], np.r_[n_vec, n_vec[0]], bc_type='periodic')
    dn = cs_n(s_nodes, 1)
    sf_g = np.maximum(1.0 - n_vec * Omega_z, FOLD_EPS)
    chi = np.clip(np.arctan2(dn, sf_g), -0.43, 0.43)
    cs_chi = CubicSpline(np.r_[s_nodes, s_nodes[0] + L_ref], np.r_[chi, chi[0]], bc_type='periodic')
    dchi = cs_chi(s_nodes, 1)
    kappa = (dchi + Omega_z) * np.cos(chi) / sf_g
    cs_k = CubicSpline(np.r_[s_nodes, s_nodes[0] + L_ref], np.r_[kappa, kappa[0]], bc_type='periodic')
    u_kappa = np.clip(cs_k(s_nodes, 1), -0.025, 0.025)
    return chi, kappa, u_kappa


def _section_roll(frame, lateral, clip, array):
    """Interpolate neighboring measured rolls on both numeric and symbolic paths."""
    stations, values = frame['bank_sections']
    angle = array(values[0])
    for i in range(len(values)-1):
        mix = clip((lateral-array(stations[i])) / array(stations[i+1]-stations[i]))
        angle += mix * array(values[i+1]-values[i])
    return angle


def _solve_3d_qss_on_mesh(
    s_nodes: np.ndarray,
    L_ref: float,
    frame: dict[str, np.ndarray],
    n_vec: np.ndarray,
    chi_vec: np.ndarray,
    kappa_vec: np.ndarray,
    veh: _OcpVehicleModel,
    *,
    sigma_tot: np.ndarray | None = None,
    p_d: float = 2.0,
    p_b: float = 2.0,
    qa_cl_vec: np.ndarray | None = None,
    qd_cd_vec: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Exact periodic 2-pass 3D forward-backward QSS integration on the Darboux collocation mesh.

    Uses the EXACT same 3D Darboux normal load, lateral acceleration, load-sensitive tire,
    powertrain, and asymmetric braking physics as Stage 2A/2B CasADi OCP!
    """
    m_n = len(s_nodes)
    h = np.diff(np.r_[s_nodes, s_nodes[0] + L_ref])
    oz = frame['Omega_z']
    oy = frame['Omega_y']
    ox = frame['Omega_x']
    gt = frame['g_t']
    gn = frame['g_n']
    gm = frame['g_m']

    m = veh.mass_kg
    qa_cl = np.full(m_n, veh.qa_cl, dtype=float) if qa_cl_vec is None else np.asarray(qa_cl_vec, dtype=float)
    qd_cd = np.full(m_n, veh.qd_cd, dtype=float) if qd_cd_vec is None else np.asarray(qd_cd_vec, dtype=float)
    mu_y0 = veh.mu_lat0
    mu_d0 = veh.mu_drv0
    mu_b0 = veh.mu_brk_eff
    k_load = veh.k_load
    k_wb = veh.wheelbase_k
    eta_tr = veh.eta_trans
    a_brk_mech = veh.a_brk_mech_max
    c_rr = veh.c_rr
    power_w = veh.mesh_power_w

    sig = np.zeros(m_n, dtype=float) if sigma_tot is None else np.asarray(sigma_tot, dtype=float)
    eta_k = np.clip(1.0 - veh.delta_mu_kerb * (sig / veh.sigma_kerb_ref), 0.70, 1.0)

    cos_c = np.cos(chi_vec)
    sin_c = np.sin(chi_vec)
    sf_geom = np.maximum(1.0 - n_vec * oz, FOLD_EPS)
    # Path arc length per reference ds: d_path / ds = (1 - n*Omega_z) / cos(chi)
    ds_path = h * (sf_geom / np.maximum(cos_c, 0.5))

    # Normal curvature along vehicle heading u_v = cos(chi) e_t + sin(chi) e_n:
    # g_tilde_z(v) = -g_m - v^2 * vert_coef, where vert_coef = cos(chi)/(1-n*oz) * (oy*cos(chi) - ox*sin(chi))
    vert_coef = (cos_c / sf_geom) * (oy * cos_c - ox * sin_c)
    gz0 = -gm  # > 0
    g_lat_bias = gt * sin_c - gn * cos_c
    g_lon_bias = gt * cos_c + gn * sin_c
    wb = 1.0 / (1.0 + k_wb * np.abs(kappa_vec))
    if 'bank_sections' in frame:
        # Rotate the apparent (lateral, normal) accelerations from the
        # reference ribbon into the local contact plane under this candidate.
        roll = _section_roll(frame, n_vec, lambda x: np.clip(x, 0., 1.), np.copy)
        roll = np.arctan2(np.sin(roll)*cos_c, np.cos(roll))
        co, si = np.cos(roll), np.sin(roll)
        kappa_vec, vert_coef = kappa_vec*co+vert_coef*si, vert_coef*co-kappa_vec*si
        g_lat_bias, gz0 = g_lat_bias*co-gz0*si, gz0*co+g_lat_bias*si

    # 1. Crest no-liftoff ceiling matching QSS: F_z = m*(gz0 - v^2*vert_coef) + qa_cl*v^2 >= 0.16*m*g
    v_cap = np.full(m_n, veh.v_max, dtype=float)
    net_unload = vert_coef - (qa_cl / m)
    crest_m = net_unload > 1e-6
    if np.any(crest_m):
        v_crest = np.sqrt(np.maximum(gz0[crest_m] - 0.16 * GRAVITY, 0.25) / net_unload[crest_m])
        v_cap[crest_m] = np.minimum(v_cap[crest_m], v_crest)

    # 2. 3D lateral cornering speed ceiling (5 fixed-point iterations)
    v_lat = np.minimum(np.full(m_n, 45.0), v_cap)
    for _ in range(6):
        gz_v = np.maximum(gz0 - (v_lat ** 2) * vert_coef, 0.15 * GRAVITY)
        fz_v = m * gz_v + qa_cl * (v_lat ** 2)
        lf_v = (fz_v / FZ_REF_N) ** (-k_load)
        ay_max = eta_k * mu_y0 * wb * lf_v * fz_v / m
        # |v^2 * kappa + g_lat_bias| <= ay_max
        # Solving for v^2 > 0 in the turn direction:
        # If kappa > 0: v^2 <= (ay_max - g_lat_bias) / kappa; if kappa < 0: v^2 <= (ay_max + g_lat_bias) / (-kappa)
        abs_k = np.abs(kappa_vec)
        sgn_k = np.where(kappa_vec >= 0.0, 1.0, -1.0)
        turn = abs_k > 1e-5
        if np.any(turn):
            ay_avail = np.maximum(ay_max[turn] - sgn_k[turn] * g_lat_bias[turn], 0.25 * GRAVITY)
            v_next = np.sqrt(ay_avail / abs_k[turn])
            v_lat[turn] = np.minimum(v_next, v_cap[turn])
        v_lat[~turn] = v_cap[~turn]
    v = np.clip(v_lat, veh.v_min, v_cap)

    # 3. Periodic 3-pass backward braking + forward acceleration
    for _ in range(3):
        # Backward braking pass
        for k in range(m_n - 1, -1, -1):
            kn = (k + 1) % m_n
            vn = v[kn]
            gz = max(0.15 * GRAVITY, gz0[kn] - vn * vn * vert_coef[kn])
            fz = m * gz + qa_cl[kn] * vn * vn
            lf = (fz / FZ_REF_N) ** (-k_load)
            ay_m = max(eta_k[kn] * mu_y0 * wb[kn] * lf * fz / m, 1.0)
            ay_req = abs(vn * vn * kappa_vec[kn] + g_lat_bias[kn])
            uy = min(ay_req / ay_m, 0.985)
            ell_b = (max(1.0 - uy ** p_b, 0.0)) ** (1.0 / p_b)
            a_brk_t = min(eta_k[kn] * mu_b0 * lf * fz / m * ell_b, a_brk_mech)
            a_drag = (qd_cd[kn] * vn * vn) / m + c_rr * gz
            a_tot_dec = max(a_brk_t + a_drag - g_lon_bias[kn], 0.15)
            vc = math.sqrt(vn * vn + 2.0 * ds_path[k] * a_tot_dec)
            if vc < v[k]:
                v[k] = vc

        # Forward acceleration pass
        for k in range(m_n):
            kn = (k + 1) % m_n
            vp = v[k]
            gz = max(0.15 * GRAVITY, gz0[k] - vp * vp * vert_coef[k])
            fz = m * gz + qa_cl[k] * vp * vp
            lf = (fz / FZ_REF_N) ** (-k_load)
            ay_m = max(eta_k[k] * mu_y0 * wb[k] * lf * fz / m, 1.0)
            ay_req = abs(vp * vp * kappa_vec[k] + g_lat_bias[k])
            uy = min(ay_req / ay_m, 0.985)
            ell_d = (max(1.0 - uy ** p_d, 0.0)) ** (1.0 / p_d)
            a_drv_tire = eta_k[k] * mu_d0 * lf * fz / m * ell_d
            a_drv_pow = eta_tr * power_w(vp) / (m * max(vp, 12.0))
            a_drv = min(a_drv_tire, a_drv_pow)
            a_drag = (qd_cd[k] * vp * vp) / m + c_rr * gz
            a_net = a_drv - a_drag + g_lon_bias[k]
            vc = math.sqrt(max(vp * vp + 2.0 * ds_path[k] * a_net, veh.v_min ** 2))
            if vc < v[kn]:
                v[kn] = vc

    # Extract smooth initial controls a_drv, a_brk matching v'
    vn_arr = np.roll(v, -1)
    v_mid = 0.5 * (v + vn_arr)
    dv_ds = (vn_arr - v) / h
    sf_t = sf_geom / np.maximum(v_mid * cos_c, 1.0)
    gz_m = np.maximum(gz0 - (v_mid ** 2) * vert_coef, 0.15 * GRAVITY)
    a_net_req = dv_ds / sf_t
    a_tire_req = a_net_req + (qd_cd * v_mid * v_mid) / m + c_rr * gz_m - g_lon_bias
    a_drv_init = np.clip(np.maximum(a_tire_req, 0.0), 0.0, 22.0)
    a_brk_init = np.clip(np.maximum(-a_tire_req, 0.0), 0.0, a_brk_mech)
    lap_t = float(np.sum(2.0 * ds_path / np.maximum(v + vn_arr, 1.0)))

    return dict(
        v=v,
        a_drv=a_drv_init,
        a_brk=a_brk_init,
        lap_time_s=lap_t,
        gz=gz_m,
    )


# ---------------------------------------------------------------------------
# Stage 2A & 2B: CasADi + IPOPT Direct Orthogonal Collocation (Radau IIA d=2)
# ---------------------------------------------------------------------------
def _eval_poly_sx(coeffs: np.ndarray, u):
    val = float(coeffs[0])
    for c in coeffs[1:]:
        val = val * u + float(c)
    return val


def _instant_cut_bound(veh, node, mid, aero_node, aero_mid):
    """Bound a closed Radau lap only when no force can sustain the cut speed.

    The normal-load constraint implies gz >= .15*g - qa*v²/m. Gravity
    tangent to the path is bounded by hypot(gt, gn) for every heading.
    If drag still dominates and grows with speed, the unpowered branch
    cannot be entered from below on this mesh. Keep the final VTF sweeps
    independent: in particular, a coast can overshoot on a discrete step.
    """
    limits = veh.limiter_speeds_mps
    if not limits or limits[0] != limits[1] or veh.has_ers:
        return None
    cut = limits[1]
    if (not np.isfinite([cut, veh.mass_kg, veh.c_rr, veh.v_min, veh.v_max]).all()
            or veh.mass_kg <= 0. or veh.c_rr < 0. or not veh.v_min < cut <= veh.v_max):
        return None
    tail = veh.p_lut[math.ceil(cut*veh.power_steps_per_mps):]
    if not len(tail) or np.any(tail != 0.):
        return None
    for frame, aero in ((node, aero_node), (mid, aero_mid)):
        qa, qd = (veh.qa_cl, veh.qd_cd) if aero is None else aero
        drag = np.asarray(qd) - veh.c_rr*np.asarray(qa)
        margin = drag*(cut*cut/veh.mass_kg) + veh.c_rr*.15*GRAVITY - np.hypot(frame['g_t'], frame['g_n'])
        if not margin.size or not np.all(np.isfinite(margin) & (drag > 0.) & (margin > 0.)):
            return None
    # Stay on the powered side even at the 2A scaled primal tolerance
    # (speed scale 50 m/s and tolerance 1e-6).
    upper = cut - 2.*RADAU_SPEED_SCALE*RADAU_INITIAL_TOL
    return upper if upper > veh.v_min else None


def _radau_power_model(veh, node, mid, aero_node, aero_mid):
    limits = veh.limiter_speeds_mps
    if not limits or limits[0] != limits[1] or veh.v_max < limits[1]:
        return veh
    bound = _instant_cut_bound(veh, node, mid, aero_node, aero_mid)
    if bound is None:
        # Prefer the VTF mesh fallback over a fictitious throttle taper
        # on a downhill section or through an independent electric drive.
        raise ValueError('No continuous Radau envelope for this instantaneous ICE cut')
    return dataclasses.replace(veh, v_max=bound)


def _radau_vehicle_problem(
    ribbon: _DarbouxRibbon3D,
    s_nodes: np.ndarray,
    pin_map: dict[int, tuple[float, float | None]],
    n_init: np.ndarray,
    veh: _OcpVehicleModel,
    *,
    sections,
    aero_node: tuple[np.ndarray, np.ndarray] | None = None,
    aero_mid: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Two-stage CasADi + IPOPT 3D clothoid direct collocation (Radau IIA d=2, primal+dual homotopy)."""
    import casadi as ca

    N = len(s_nodes)
    L = ribbon.L_ref
    h = np.diff(np.r_[s_nodes, s_nodes[0] + L])
    s_mid = (s_nodes + (1.0 / 3.0) * h) % L  # Radau IIA d=2 interior point tau_1 = 1/3
    s_end = np.roll(s_nodes, -1)             # tau_2 = 1.0 (exact next node!)

    # Evaluate smooth Darboux ribbon & raw corridor bounds at node k (tau=0/1) and interior tau=1/3
    node_bounds, fr_node, mid_bounds, fr_mid = sections
    veh = _radau_power_model(veh, fr_node, fr_mid, aero_node, aero_mid)
    nhR_n, naR_n, naL_n, nhL_n = (np.copy(bound) for bound in node_bounds)
    nhR_m, naR_m, naL_m, nhL_m = (np.copy(bound) for bound in mid_bounds)

    # Precompute constant spatial straight-zone indicator w_str(s) in [0, 1] strictly on genuine straights
    # (|Omega_z| < 0.0011, smoothed over 20 m so 110-160 m medium straights like Sokol [3324] & Autopolis [2432]
    # are covered while corners/chicanes stay w_str ~ 0 -> zero fast-corner slowdown & zero turn-in flicks!).
    ds_r = L / max(len(ribbon.Omega_z), 1)
    rad_s = max(2, int(round(20.0 / max(ds_r, 0.5))))
    g_s = np.arange(-rad_s, rad_s + 1, dtype=float)
    ker_s = np.exp(-0.5 * (g_s / max(rad_s * 0.45, 1.0)) ** 2)
    ker_s /= float(np.sum(ker_s))
    oz_env_fine = np.convolve(np.pad(np.abs(ribbon.Omega_z), rad_s, mode='wrap'), ker_s, mode='valid')
    w_str_fine = np.exp(-((oz_env_fine / 0.0012) ** 2))
    w_str_node = np.interp(np.mod(s_nodes, L), ribbon.s_fine, w_str_fine, period=L)
    w_str_mid = np.interp(np.mod(s_mid, L), ribbon.s_fine, w_str_fine, period=L)
    # Un-eroded straight braking-approach mask (|Omega_z| < 0.0032): keeps threshold braking straight
    # right up to geometric turn-in without affecting trail-braking inside corners (|Omega_z| > 0.006)!
    rad_b = max(1, int(round(6.0 / max(ds_r, 0.5))))
    g_b = np.arange(-rad_b, rad_b + 1, dtype=float)
    ker_b = np.exp(-0.5 * (g_b / max(rad_b * 0.5, 1.0)) ** 2)
    ker_b /= float(np.sum(ker_b))
    oz_brk_fine = np.convolve(np.pad(np.abs(ribbon.Omega_z), rad_b, mode='wrap'), ker_b, mode='valid')
    w_brk_fine = np.exp(-((oz_brk_fine / 0.0032) ** 2))
    w_brk_node = np.interp(np.mod(s_nodes, L), ribbon.s_fine, w_brk_fine, period=L)
    w_brk_mid = np.interp(np.mod(s_mid, L), ribbon.s_fine, w_brk_fine, period=L)

    # Apply exact position pin equality bounds at pinned mesh nodes.
    # Leave heading chi free so consecutive pinned gates (or noisy baseline tangents) NEVER over-constrain
    # the collocation ODE; if a pinned gate sits outside the asphalt corridor (e.g., legacy baseline 0.85 m
    # from edge), smoothly flare the local +-25 m corridor envelope so the pin is always smoothly reachable!
    pinned_bounds: list[tuple[int, float]] = []
    for k_pin, (n_p, _) in pin_map.items():
        # Clamp pin inside fold-over safety only
        oz_p = float(fr_node['Omega_z'][k_pin])
        if oz_p > 1e-6:
            n_p = min(n_p, (1.0 - FOLD_EPS) / oz_p)
        elif oz_p < -1e-6:
            n_p = max(n_p, (1.0 - FOLD_EPS) / oz_p)
        s_p = float(s_nodes[k_pin])
        d_node = np.abs((s_nodes - s_p + 0.5 * L) % L - 0.5 * L)
        d_mid = np.abs((s_mid - s_p + 0.5 * L) % L - 0.5 * L)
        w_n = np.clip(1.0 - d_node / 28.0, 0.0, 1.0)
        w_m = np.clip(1.0 - d_mid / 28.0, 0.0, 1.0)
        # Flare corridor outward only where needed to include n_p smoothly
        exc_hi_n = max(0.0, n_p - nhL_n[k_pin])
        exc_lo_n = max(0.0, nhR_n[k_pin] - n_p)
        if exc_hi_n > 0.0:
            nhL_n = np.maximum(nhL_n, nhL_n + (exc_hi_n + 0.05) * w_n)
            naL_n = np.maximum(naL_n, naL_n + (exc_hi_n + 0.05) * w_n)
            nhL_m = np.maximum(nhL_m, nhL_m + (exc_hi_n + 0.05) * w_m)
            naL_m = np.maximum(naL_m, naL_m + (exc_hi_n + 0.05) * w_m)
        if exc_lo_n > 0.0:
            nhR_n = np.minimum(nhR_n, nhR_n - (exc_lo_n + 0.05) * w_n)
            naR_n = np.minimum(naR_n, naR_n - (exc_lo_n + 0.05) * w_n)
            nhR_m = np.minimum(nhR_m, nhR_m - (exc_lo_n + 0.05) * w_m)
            naR_m = np.minimum(naR_m, naR_m - (exc_lo_n + 0.05) * w_m)
        # Also flare interior midpoints touching k_pin slightly to include n_p
        for km in (k_pin, (k_pin - 1) % N):
            nhR_m[km] = min(nhR_m[km], n_p - 0.08)
            nhL_m[km] = max(nhL_m[km], n_p + 0.08)
            naR_m[km] = min(naR_m[km], n_p - 0.08)
            naL_m[km] = max(naL_m[km], n_p + 0.08)
        pinned_bounds.append((k_pin, n_p))

    # Re-apply fold-over safety clamp on flared bounds, THEN lock every pinned gate identically
    for arr_L, arr_R, oz_v in ((nhL_n, nhR_n, fr_node['Omega_z']), (nhL_m, nhR_m, fr_mid['Omega_z'])):
        lp = (1.0 - FOLD_EPS) / np.maximum(oz_v, 1e-9)
        ln = (1.0 - FOLD_EPS) / np.minimum(oz_v, -1e-9)
        arr_L[:] = np.where(oz_v > 1e-6, np.minimum(arr_L, lp), arr_L)
        arr_R[:] = np.where(oz_v < -1e-6, np.maximum(arr_R, ln), arr_R)
    for k_pin, n_p in pinned_bounds:
        nhR_n[k_pin] = n_p
        nhL_n[k_pin] = n_p
        naR_n[k_pin] = n_p
        naL_n[k_pin] = n_p
    naL_n = np.clip(naL_n, nhR_n, nhL_n)
    naR_n = np.clip(naR_n, nhR_n, nhL_n)
    naL_m = np.clip(naL_m, nhR_m, nhL_m)
    naR_m = np.clip(naR_m, nhR_m, nhL_m)

    # Stage 1b warmstart on exact mesh
    n0 = np.clip(n_init, nhR_n, nhL_n)
    chi0, kap0, uk0 = _path_kinematics_from_n(n0, s_nodes, L, fr_node['Omega_z'])
    qss0 = _solve_3d_qss_on_mesh(
        s_nodes, L, fr_node, n0, chi0, kap0, veh, p_d=2.0, p_b=2.0,
        qa_cl_vec=aero_node[0] if aero_node is not None else None,
        qd_cd_vec=aero_node[1] if aero_node is not None else None,
    )
    v0 = np.clip(qss0['v'], veh.v_min, veh.v_max)
    ad0 = qss0['a_drv']
    ab0 = qss0['a_brk']

    # Interior warmstart at tau=1/3 via periodic CubicSpline interpolation
    s_ext = np.r_[s_nodes, s_nodes[0] + L]
    n0_m = np.clip(CubicSpline(s_ext, np.r_[n0, n0[0]], bc_type='periodic')(s_mid), nhR_m, nhL_m)
    chi0_m = np.clip(CubicSpline(s_ext, np.r_[chi0, chi0[0]], bc_type='periodic')(s_mid), -0.43, 0.43)
    v0_m = np.clip(CubicSpline(s_ext, np.r_[v0, v0[0]], bc_type='periodic')(s_mid), veh.v_min, veh.v_max)
    kap0_m = CubicSpline(s_ext, np.r_[kap0, kap0[0]], bc_type='periodic')(s_mid)

    # Kerb slack initial guesses
    sigL0 = np.clip(np.maximum(0.0, n0 - naL_n), 0.0, np.maximum(0.0, nhL_n - naL_n))
    sigR0 = np.clip(np.maximum(0.0, naR_n - n0), 0.0, np.maximum(0.0, naR_n - nhR_n))

    # O(1) variable & objective scaling (#107 Sec. 2.7)
    S_n = 5.0
    S_chi = 0.25
    S_v = RADAU_SPEED_SCALE
    S_k = 0.02
    S_uk = 0.002
    S_ad = 15.0
    S_ab = 40.0
    S_sig = 0.5
    S_J = max(L / 50.0, 1.0)

    # Safe steering-rate bound (relaxed gracefully if extreme tight hairpin geometry requires it)
    kdot_req = float(np.percentile(np.abs(v0 * uk0), 99.5))
    kdot_max = max(0.32, min(0.85, kdot_req * 1.85))
    kap_max = max(0.16, float(np.max(np.abs(kap0))) * 1.8)
    uk_max = max(0.040, float(np.max(np.abs(uk0))) * 2.5)

    # Keep one MX operation per vector instead of expanding thousands of
    # scalar SX nodes per vehicle before IPOPT forms its derivatives.
    # Nodes k = 0..N-1:
    n_s = ca.MX.sym('n', N)
    chi_s = ca.MX.sym('chi', N)
    v_s = ca.MX.sym('v', N)
    k_s = ca.MX.sym('k', N)
    # Interior tau=1/3 collocation states:
    nm_s = ca.MX.sym('nm', N)
    chim_s = ca.MX.sym('chim', N)
    vm_s = ca.MX.sym('vm', N)
    km_s = ca.MX.sym('km', N)
    # Controls at nodes k (piecewise-linear across interval -> C^0 smooth, no ringing):
    uk_s = ca.MX.sym('uk', N)
    ad_s = ca.MX.sym('ad', N)
    ab_s = ca.MX.sym('ab', N)
    sigL_s = ca.MX.sym('sigL', N)
    sigR_s = ca.MX.sym('sigR', N)

    # Physical values
    n_p = n_s * S_n
    chi_p = chi_s * S_chi
    v_p = v_s * S_v
    k_p = k_s * S_k
    nm_p = nm_s * S_n
    chim_p = chim_s * S_chi
    vm_p = vm_s * S_v
    km_p = km_s * S_k
    uk_p = uk_s * S_uk
    ad_p = ad_s * S_ad
    ab_p = ab_s * S_ab
    sigL_p = sigL_s * S_sig
    sigR_p = sigR_s * S_sig

    # Periodic shifted indices (k+1) % N
    idx_p1 = [(k + 1) % N for k in range(N)]
    n_n = n_p[idx_p1]
    chi_n = chi_p[idx_p1]
    v_n = v_p[idx_p1]
    k_n = k_p[idx_p1]
    uk_n = uk_p[idx_p1]
    ad_n = ad_p[idx_p1]
    ab_n = ab_p[idx_p1]
    sigL_n = sigL_p[idx_p1]
    sigR_n = sigR_p[idx_p1]

    # Exact piecewise-constant clothoid control uk_k on interval [s_k, s_{k+1}] (eliminates the Radau d=2
    # piecewise-linear intra-interval sawtooth nullspace mode -> guarantees kappa(s) is strictly linear per
    # interval with zero hidden km bulges!), while ad, ab, sigL, sigR remain piecewise-linear C^0.
    idx_m1 = [(k - 1) % N for k in range(N)]
    uk_m = uk_p           # tau_1 = 1/3 of interval k uses uk_k
    uk_end_of_prev = uk_p[idx_m1]  # tau_2 = 1.0 of interval k-1 (node k) uses uk_{k-1}!
    ad_m = (2.0 / 3.0) * ad_p + (1.0 / 3.0) * ad_n
    ab_m = (2.0 / 3.0) * ab_p + (1.0 / 3.0) * ab_n
    sigL_m = (2.0 / 3.0) * sigL_p + (1.0 / 3.0) * sigL_n
    sigR_m = (2.0 / 3.0) * sigR_p + (1.0 / 3.0) * sigR_n

    # Both homotopy stages share the same graph and exact derivatives.
    p_sym = ca.MX.sym('params', 10)
    p_d_sym = p_sym[0]
    p_b_sym = p_sym[1]
    w_kap_sym = p_sym[2]
    w_uk_sym = p_sym[3]
    w_kdot_sym = p_sym[4]
    w_db_sym = p_sym[5]
    w_da_sym = p_sym[6]
    w_k1_sym = p_sym[7]
    w_k2_sym = p_sym[8]
    delta_mu_k_sym = p_sym[9]

    m_veh = veh.mass_kg
    qa_cl = veh.qa_cl
    qd_cd = veh.qd_cd
    mu_y0 = veh.mu_lat0
    mu_d0 = veh.mu_drv0
    mu_b0 = veh.mu_brk_eff
    k_load = veh.k_load
    k_wb = veh.wheelbase_k
    eta_tr = veh.eta_trans
    c_rr = veh.c_rr
    sig_ref = veh.sigma_kerb_ref
    eps_a2 = 0.05 ** 2
    fz_floor = 0.10 * m_veh * GRAVITY
    fz_eps = 0.04 * m_veh * GRAVITY

    def _eval_dynamics_and_limits(nv, chiv, vv, kv, ukv, adv, abv, sLv, sRv, fr_dict, w_str_arr, w_brk_arr, qa_arr=None, qd_arr=None):
        oz = ca.DM(fr_dict['Omega_z'])
        oy = ca.DM(fr_dict['Omega_y'])
        ox = ca.DM(fr_dict['Omega_x'])
        gt = ca.DM(fr_dict['g_t'])
        gn = ca.DM(fr_dict['g_n'])
        gm = ca.DM(fr_dict['g_m'])
        w_str = ca.DM(w_str_arr)
        w_brk = ca.DM(w_brk_arr)
        qa_eff = ca.DM(qa_arr) if qa_arr is not None else qa_cl
        qd_eff = ca.DM(qd_arr) if qd_arr is not None else qd_cd

        cos_c = ca.cos(chiv)
        sin_c = ca.sin(chiv)
        tan_c = sin_c / cos_c
        sf_g = 1.0 - nv * oz
        Sf = sf_g / (vv * cos_c)  # dt / ds

        # 3D apparent normal load & lateral accel (exact coordinate-free FLU Darboux!)
        gz_tilde = -gm - (vv * vv * cos_c / sf_g) * (oy * cos_c - ox * sin_c)
        ay_tilde = vv * vv * kv + gt * sin_c - gn * cos_c
        if 'bank_sections' in fr_dict:
            # C^inf smooth ramp in [0, 1] avoids piecewise-linear knot kinks that stall exact-Hessian IPOPT
            _clip01 = lambda x: 0.5 * (ca.sqrt(x * x + 0.04 * 0.04) - ca.sqrt((x - 1.0) * (x - 1.0) + 0.04 * 0.04) + 1.0)
            roll = _section_roll(fr_dict, nv, _clip01, ca.DM)
            roll = ca.atan2(ca.sin(roll)*cos_c, ca.cos(roll))
            co, si = ca.cos(roll), ca.sin(roll)
            ay_tilde, gz_tilde = ay_tilde*co-gz_tilde*si, gz_tilde*co+ay_tilde*si

        # C^inf positive normal load guard (prevents NaN on negative line-search trials)
        fz_raw = m_veh * gz_tilde + qa_eff * vv * vv
        fz = 0.5 * (fz_raw + fz_floor + ca.sqrt((fz_raw - fz_floor) ** 2 + fz_eps ** 2))
        lf = ca.power(fz / FZ_REF_N, -k_load)
        wb = 1.0 / (1.0 + k_wb * ca.sqrt(kv * kv + 1e-6))

        eta_k = 1.0 - delta_mu_k_sym * ((sLv + sRv) / sig_ref)
        ay_max = eta_k * mu_y0 * wb * lf * fz / m_veh
        ad_max = eta_k * mu_d0 * lf * fz / m_veh
        ab_max = eta_k * mu_b0 * lf * fz / m_veh

        # Spatial ODE right-hand sides
        dn_ds = sf_g * tan_c
        dchi_ds = (sf_g / cos_c) * kv - oz
        dk_ds = ukv
        a_drag = (qd_eff * vv * vv) / m_veh + c_rr * gz_tilde
        dv_ds = Sf * (adv - abv - a_drag + gt * cos_c + gn * sin_c)

        # C^inf friction superellipses
        ud2 = (adv * adv + eps_a2) / (ad_max * ad_max)
        ub2 = (abv * abv + eps_a2) / (ab_max * ab_max)
        uy2 = (ay_tilde * ay_tilde + eps_a2) / (ay_max * ay_max)
        gg_drv = ca.power(ud2, 0.5 * p_d_sym) + ca.power(uy2, 0.5 * p_d_sym)
        gg_brk = ca.power(ub2, 0.5 * p_b_sym) + ca.power(uy2, 0.5 * p_b_sym)

        # Smooth C^inf VTF powertrain limit: a_drv * v / (eta_tr * P(v) / m) <= 1
        u_v = (vv - 55.0) / 45.0
        p_raw = _eval_poly_sx(veh.p_poly_coeffs, u_v)
        p_w = 0.5 * (p_raw + 150000.0 + ca.sqrt((p_raw - 150000.0) ** 2 + 1000.0 ** 2))
        pow_ratio = (adv * vv * m_veh) / (eta_tr * p_w)
        if veh.limiter_speeds_mps and veh.limiter_speeds_mps[0] < veh.limiter_speeds_mps[1]:
            onset, end = veh.limiter_speeds_mps
            # pow_ratio <= throttle, keeping the denominator finite at full cut.
            u_lim = (vv - onset) / (end - onset)
            cut = 0.5 * (ca.sqrt(u_lim * u_lim + 0.02 * 0.02) - ca.sqrt((u_lim - 1.0) * (u_lim - 1.0) + 0.02 * 0.02) + 1.0)
            pow_ratio += cut

        # Normalized steering rate & total-normal-load crest lift-off ratio (matching QSS!)
        kdot_ratio = (vv * ukv) / kdot_max
        fz_g_ratio = fz_raw / (m_veh * GRAVITY)

        # Running stage cost integrand (seconds per meter):
        # Uniform convex curvature, clothoid steering-rate, and true physical lateral-jerk
        # j_y = d(a_y)/dt = v^3 * u_kappa regularization:
        #   - At 90 km/h hairpins: v^6 is 1340x smaller -> zero slowdown, full Type 1 late apexes!
        #   - At 300 km/h straights/approaches: crushes unphysical 25 g/s Scandinavian flicks (R=100 m)
        #     while vanishing at every corner apex (u_kappa == 0 -> zero fast-corner speed drag!).
        jy = (vv * vv * vv) * ukv
        stage_cost = (
            Sf
            + w_kap_sym * (kv * kv)
            + w_uk_sym * (ukv * ukv)
            + w_kdot_sym * ((vv * ukv) ** 2)
            + 1.65e-9 * (jy * jy)
            + w_db_sym * (adv * abv)
            + (w_k1_sym + 3.0e-3 * w_str + 2.5e-3 * w_brk * (abv / 35.0)) * (sLv + sRv)
            + w_k2_sym * (sLv * sLv + sRv * sRv)
        )
        return (dn_ds, dchi_ds, dv_ds, dk_ds), (gg_drv, gg_brk, pow_ratio, kdot_ratio, fz_g_ratio), stage_cost

    # Evaluate at node k (which is tau_2 = 1.0 of interval k-1, using uk_{k-1}!) and interior tau_1 = 1/3 of interval k
    f_node, lim_node, L_node = _eval_dynamics_and_limits(
        n_p, chi_p, v_p, k_p, uk_end_of_prev, ad_p, ab_p, sigL_p, sigR_p, fr_node, w_str_node, w_brk_node,
        aero_node[0] if aero_node is not None else None,
        aero_node[1] if aero_node is not None else None,
    )
    f_mid, lim_mid, L_mid = _eval_dynamics_and_limits(
        nm_p, chim_p, vm_p, km_p, uk_m, ad_m, ab_m, sigL_m, sigR_m, fr_mid, w_str_mid, w_brk_mid,
        aero_mid[0] if aero_mid is not None else None,
        aero_mid[1] if aero_mid is not None else None,
    )

    h_dm = ca.DM(h)
    # Radau IIA d=2 exact differentiation matrix on [0, 1] with nodes (0, 1/3, 1):
    #   tau_1 = 1/3: -2*x_k + 1.5*x_m + 0.5*x_{k+1} = h_k * f(x_m, u_m)
    #   tau_2 = 1.0: +2*x_k - 4.5*x_m + 2.5*x_{k+1} = h_k * f(x_{k+1}, u_{k+1})
    g_eq = []
    for x0_v, xm_v, xn_v, fm_v, fn_v, sc in (
        (n_p, nm_p, n_n, f_mid[0], f_node[0][idx_p1], S_n),
        (chi_p, chim_p, chi_n, f_mid[1], f_node[1][idx_p1], S_chi),
        (v_p, vm_p, v_n, f_mid[2], f_node[2][idx_p1], S_v),
        (k_p, km_p, k_n, f_mid[3], f_node[3][idx_p1], S_k),
    ):
        res1 = (-2.0 * x0_v + 1.5 * xm_v + 0.5 * xn_v - h_dm * fm_v) / sc
        res2 = (2.0 * x0_v - 4.5 * xm_v + 2.5 * xn_v - h_dm * fn_v) / sc
        g_eq.append(res1)
        g_eq.append(res2)

    # Inequality constraints: path limits at BOTH node k and interior tau=1/3, plus two-zone corridor slacks
    g_ineq = []
    lbg_ineq = []
    ubg_ineq = []

    def _add_ineq(expr, lo_v, hi_v):
        g_ineq.append(expr)
        lbg_ineq.append(np.full(N, lo_v, dtype=float) if np.isscalar(lo_v) else np.asarray(lo_v, dtype=float))
        ubg_ineq.append(np.full(N, hi_v, dtype=float) if np.isscalar(hi_v) else np.asarray(hi_v, dtype=float))

    delta_eps = 2e-3
    for lims in (lim_node, lim_mid):
        gg_drv, gg_brk, pow_ratio, kdot_ratio, gz_ratio = lims
        _add_ineq(gg_drv, -ca.inf, 1.0 + delta_eps)
        _add_ineq(gg_brk, -ca.inf, 1.0 + delta_eps)
        _add_ineq(pow_ratio, -ca.inf, 1.0)
        _add_ineq(kdot_ratio, -1.0, 1.0)
        _add_ineq(gz_ratio, 0.15, ca.inf)

    # Linear two-zone kerb slack coupling at nodes & interior points
    _add_ineq((n_p - sigL_p - ca.DM(naL_n)) / S_n, -ca.inf, 0.0)
    _add_ineq((-n_p - sigR_p + ca.DM(naR_n)) / S_n, -ca.inf, 0.0)
    _add_ineq((nm_p - sigL_m - ca.DM(naL_m)) / S_n, -ca.inf, 0.0)
    _add_ineq((-nm_p - sigR_m + ca.DM(naR_m)) / S_n, -ca.inf, 0.0)

    # The corridor polylines have their vertices at the native gates, and only gate
    # positions are exported. Mesh points alone miss a notch between them by up to
    # 0.65 m, and the later projection then bends a finished line.
    gate_rows = _gate_hermite_rows(ribbon, s_nodes, pinned_bounds) if ribbon.reference_is_input else None
    if gate_rows is not None:
        left, right, weights, gate_lo, gate_hi = gate_rows
        slope = f_node[0]
        n_gate = (ca.DM(weights[0]) * n_p[left] + ca.DM(weights[1]) * slope[left]
                  + ca.DM(weights[2]) * n_p[right] + ca.DM(weights[3]) * slope[right])
        g_ineq.append(n_gate / S_n)
        lbg_ineq.append(gate_lo / S_n)
        ubg_ineq.append(gate_hi / S_n)

    # Radau IIA d=2 quadrature objective: integral = sum_k h_k * (0.75 * L_mid[k] + 0.25 * L_node[k+1])
    J_int = ca.sum1(h_dm * (0.75 * L_mid + 0.25 * L_node[idx_p1]))
    J_da = w_da_sym * ca.sum1(((ad_n - ad_p) ** 2 + (ab_n - ab_p) ** 2) / h_dm)
    J_duk = 1.5 * ca.sum1(((uk_n - uk_p) ** 2) / h_dm)
    obj = (J_int + J_da + J_duk) / S_J

    # Assemble NLP vectors
    for start, length, room, _ in ribbon.straight_spans:
        along = np.mod(s_nodes - start, L)
        inside = np.flatnonzero(along <= length)
        inside = inside[np.argsort(along[inside])]
        if len(inside) < 3:
            continue
        first, middle, last = int(inside[0]), inside[1:-1].tolist(), int(inside[-1])
        share = ca.DM((along[middle] - along[first]) / (along[last] - along[first]))
        g_ineq.append((n_p[middle] - (1. - share) * n_p[first] - share * n_p[last]) / S_n)
        lbg_ineq.append(np.full(len(middle), -room / S_n))
        ubg_ineq.append(np.full(len(middle), room / S_n))

    x_vec = ca.vertcat(n_s, chi_s, v_s, k_s, nm_s, chim_s, vm_s, km_s, uk_s, ad_s, ab_s, sigL_s, sigR_s)
    g_vec = ca.vertcat(*g_eq, *g_ineq)

    # Box bounds (scaled) — heading chi stays free at pinned gates (consecutive n pins fix slope cleanly!)
    chi_lo = np.full(N, -0.48)
    chi_hi = np.full(N, +0.48)

    sigL_ub = np.maximum(0.0, nhL_n - naL_n)
    sigR_ub = np.maximum(0.0, naR_n - nhR_n)

    lbx = np.concatenate([
        nhR_n / S_n,
        chi_lo / S_chi,
        np.full(N, veh.v_min / S_v),
        np.full(N, -kap_max / S_k),
        nhR_m / S_n,
        np.full(N, -0.45 / S_chi),
        np.full(N, veh.v_min / S_v),
        np.full(N, -kap_max / S_k),
        np.full(N, -uk_max / S_uk),
        np.zeros(N),
        np.zeros(N),
        np.zeros(N),
        np.zeros(N),
    ])
    ubx = np.concatenate([
        nhL_n / S_n,
        chi_hi / S_chi,
        np.full(N, veh.v_max / S_v),
        np.full(N, +kap_max / S_k),
        nhL_m / S_n,
        np.full(N, +0.45 / S_chi),
        np.full(N, veh.v_max / S_v),
        np.full(N, +kap_max / S_k),
        np.full(N, +uk_max / S_uk),
        np.full(N, 28.0 / S_ad),
        np.full(N, veh.a_brk_mech_max / S_ab),
        sigL_ub / S_sig,
        sigR_ub / S_sig,
    ])
    for start, length, _, clean in ribbon.straight_spans:
        if not clean:
            continue
        for block, stations, turn in ((3, s_nodes, fr_node['Omega_z']), (7, s_mid, fr_mid['Omega_z'])):
            inside = np.flatnonzero(np.mod(stations - start, L) <= length)
            bend = np.maximum(1. / 500., 1.1 * np.abs(turn[inside])) / S_k
            lbx[block * N + inside], ubx[block * N + inside] = -bend, bend
    # A true straight has a feasible geodesic through its interior. In that region
    # small, alternating steering inputs buy negligible time for the ensemble but
    # create visible native BuildGraph inflections. Leave approaches and pins free.
    bend_envelope = maximum_filter1d(oz_env_fine, size=1 + 2 * int(25.0 / ds_r), mode='wrap')
    # A very large-radius corner can also satisfy the local curvature cutoff.
    # Verify the full periodic run lies within 0.30 m of one horizontal chord.
    for start, count in _find_periodic_runs(bend_envelope < 0.001):
        fine = np.arange(start, start + count) % len(bend_envelope)
        xy = ribbon.r_fine[fine][:, [0, 2]]
        chord = xy[-1] - xy[0]
        offset = xy - xy[0]
        lateral = offset[:, 0] * chord[1] - offset[:, 1] * chord[0]
        if count == len(bend_envelope) or np.max(np.abs(lateral)) > 0.30 * np.linalg.norm(chord):
            bend_envelope[fine] = 0.001
    for block, stations in ((3, s_nodes), (7, s_mid)):
        core = (np.interp(stations, ribbon.s_fine, bend_envelope, period=L) < 0.001)
        for pinned, _ in pinned_bounds:
            core &= np.abs((stations - s_nodes[pinned] + 0.5 * L) % L - 0.5 * L) > 45.0
        indices = block * N + np.flatnonzero(core)
        lbx[indices] = -1.e-6 / S_k
        ubx[indices] = 1.e-6 / S_k
    x0 = np.clip(
        np.concatenate([
            n0 / S_n, chi0 / S_chi, v0 / S_v, kap0 / S_k,
            n0_m / S_n, chi0_m / S_chi, v0_m / S_v, kap0_m / S_k,
            uk0 / S_uk, ad0 / S_ad, ab0 / S_ab, sigL0 / S_sig, sigR0 / S_sig,
        ]),
        lbx,
        ubx,
    )

    n_eq = 8 * N
    lbg = np.concatenate([np.zeros(n_eq), *lbg_ineq])
    ubg = np.concatenate([np.zeros(n_eq), *ubg_ineq])

    def _unpack(xv: np.ndarray) -> dict[str, np.ndarray]:
        return dict(
            n=xv[0:N] * S_n,
            chi=xv[N:2 * N] * S_chi,
            v=xv[2 * N:3 * N] * S_v,
            kappa=xv[3 * N:4 * N] * S_k,
            n_mid=xv[4 * N:5 * N] * S_n,
            chi_mid=xv[5 * N:6 * N] * S_chi,
            v_mid=xv[6 * N:7 * N] * S_v,
            kappa_mid=xv[7 * N:8 * N] * S_k,
            u_kappa=xv[8 * N:9 * N] * S_uk,
            a_drv=xv[9 * N:10 * N] * S_ad,
            a_brk=xv[10 * N:11 * N] * S_ab,
            sigL=xv[11 * N:12 * N] * S_sig,
            sigR=xv[12 * N:13 * N] * S_sig,
        )

    return dict(x=x_vec, p=p_sym, f=obj, g=g_vec,
                lbx=lbx, ubx=ubx, x0=x0, lbg=lbg, ubg=ubg, unpack=_unpack)


def _gate_hermite_rows(ribbon, s_nodes, pinned_bounds, *, margin=.03):
    """Cubic Hermite rows giving the lateral offset at each native gate, with its hard limits.

    The margin covers the difference between ribbon and gate normals. Clipping a
    finished line by 2-4 cm at one gate changes a fast bend's curvature by 10 %.
    """
    L, nodes = float(ribbon.L_ref), np.asarray(s_nodes, float)
    gates = np.mod(np.asarray(ribbon.gate_s, float), L)
    right_limit, _, _, left_limit = ribbon.eval_corridor_flu(gates)
    left = np.searchsorted(nodes, gates, side='right') - 1  # -1 wraps to the closing interval
    right = (left + 1) % len(nodes)
    left %= len(nodes)
    h = np.mod(nodes[right] - nodes[left], L)
    u = np.mod(gates - nodes[left], L) / np.maximum(h, 1e-9)
    # A gate on a mesh point already has its box bound. Pins own their two intervals.
    room = np.minimum(margin, .25 * np.maximum(left_limit - right_limit, 0.))
    free = (u * h > .25) & ((1. - u) * h > .25) & (left_limit - right_limit > .05)
    pinned = [int(node) for node, _ in pinned_bounds]
    free &= ~np.isin(left, pinned) & ~np.isin(right, pinned)
    if not free.any():
        return None
    u, h = u[free], h[free]
    weights = (1. + 2. * u) * (1. - u)**2, h * u * (1. - u)**2, u * u * (3. - 2. * u), h * u * u * (u - 1.)
    return (left[free].tolist(), right[free].tolist(), weights,
            right_limit[free] + room[free], left_limit[free] - room[free])


def _joint_radau_problem(problems, count):
    """Share lateral path, heading, curvature, steering and kerb slack across all cars.

    Each additional car owns its speed at both collocation points and its drive/brake
    controls. Keep the longitudinal ODE and grip/power/load limits for every car.
    Geometry equations and corridor constraints apply once to the shared path.
    """
    import casadi as ca
    first = problems[0][1]
    variables = [first['x']]
    constraints = [first['g']]
    bounds = {k: [first[k]] for k in ('lbx', 'ubx', 'x0', 'lbg', 'ubg')}
    objective = problems[0][0] * first['f']
    independent = (2, 6, 9, 10)  # v, v_mid, a_drive, a_brake in the 13-block transcription
    indices = np.concatenate([np.arange(i*count, (i+1)*count) for i in independent])
    limits = np.r_[4*count:6*count, 8*count:18*count]  # 2 speed equations and 10 car limits
    for i, (weight, problem) in enumerate(problems[1:], 1):
        car_state = ca.MX.sym(f'car_{i}', len(indices))
        variables.append(car_state)
        blocks = ca.vertsplit(first['x'], count)
        for block, symbol in zip(independent, ca.vertsplit(car_state, count)):
            blocks[block] = symbol
        old = ca.vertcat(problem['x'], problem['p'])
        new = ca.vertcat(*blocks, first['p'])
        constraints.append(ca.substitute(problem['g'][limits.tolist()], old, new))
        objective += weight * ca.substitute(problem['f'], old, new)
        for key in ('lbx', 'ubx', 'x0'):
            bounds[key].append(problem[key][indices])
        for key in ('lbg', 'ubg'):
            bounds[key].append(problem[key][limits])
    nlp = dict(x=ca.vertcat(*variables), p=first['p'], f=objective, g=ca.vertcat(*constraints))
    return nlp, {key: np.concatenate(parts) for key, parts in bounds.items()}


def _solve_casadi_radau_ocp(ribbon, s_nodes, pin_map, n_init, veh, *, max_cpu_time_s=None,
                            aero_node=None, aero_mid=None, model_terms=None):
    import casadi as ca
    # Ordinary runs have fixed iteration limits. A requested time budget
    # remains a shared deadline for both homotopy stages.
    deadline = None
    if max_cpu_time_s is not None:
        if not math.isfinite(max_cpu_time_s) or max_cpu_time_s <= 0:
            raise ValueError('IPOPT time budget must be positive and finite')
        deadline = time.monotonic() + max_cpu_time_s
    N = len(s_nodes)
    terms = model_terms or [(1., veh, aero_node, aero_mid)]
    h = np.diff(np.r_[s_nodes, s_nodes[0] + ribbon.L_ref])

    def section(stations):
        bounds = ribbon.eval_corridor_flu(stations)
        return bounds, ribbon.dynamics_frame(stations, bounds[0], bounds[-1])

    sections = (*section(s_nodes), *section((s_nodes + h / 3.) % ribbon.L_ref))
    problems = [(weight, _radau_vehicle_problem(ribbon, s_nodes, pin_map, n_init, vehicle,
                                                sections=sections, aero_node=node, aero_mid=mid))
                for weight, vehicle, node, mid in terms]
    nlp, bounds = _joint_radau_problem(problems, N)
    _unpack = problems[0][1]['unpack']
    x0, lbx, ubx = bounds['x0'], bounds['lbx'], bounds['ubx']
    lbg, ubg = bounds['lbg'], bounds['ubg']

    # --- Stage 2A: Smooth elliptic OCP (p_d = p_b = 2.0) ---
    opts_2a = {
        'print_time': 0,
        'ipopt.print_level': 0,
        'ipopt.sb': 'yes',
        'ipopt.hessian_approximation': 'exact',
        'ipopt.mu_strategy': 'adaptive',
        'ipopt.max_iter': 240,
        'ipopt.tol': RADAU_INITIAL_TOL,
        'ipopt.acceptable_tol': 5e-5,
        'ipopt.acceptable_iter': 6,
        'ipopt.nlp_scaling_method': 'gradient-based',
    }
    if deadline is not None:
        opts_2a['ipopt.max_cpu_time'] = max(.001, min(max_cpu_time_s * .62, deadline - time.monotonic()))
    solver_2a = ca.nlpsol('ocp_2a', 'ipopt', nlp, opts_2a)
    p_2a = np.array([
        2.0,     # p_d
        2.0,     # p_b
        6.5e-2,  # w_kappa (uniform convex straight geodesic, zero d/dv drag & zero cliff flicks!)
        3.0,     # w_ukappa
        3.0e-3,  # w_kdot
        2.0e-5,  # w_db
        2.0e-6,  # w_da
        1.2e-3,  # w_k1
        2.5e-3,  # w_k2
        veh.delta_mu_kerb,
    ], dtype=float)

    res_2a = solver_2a(x0=x0, p=p_2a, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    st_2a = solver_2a.stats()
    status_2a = str(st_2a.get('return_status', 'unknown'))
    it_2a = int(st_2a.get('iter_count', 0))
    ok_2a = status_2a in ('Solve_Succeeded', 'Solved_To_Acceptable_Level')
    x_2a = res_2a['x'].full().ravel()

    if not ok_2a or not np.all(np.isfinite(x_2a)):
        return dict(
            converged=False,
            solver_tier='casadi_failed',
            ipopt_status=status_2a,
            stage_statuses={'stage2a': status_2a},
            iterations=it_2a,
            sol=None,
        )

    # --- Stage 2B: Production superellipse OCP (p_d=1.65, p_b=1.85) with primal+dual warm-start ---
    # Tight tol=1e-8 & compl_inf_tol=1e-8 drives IPOPT barrier mu -> ~1e-10 so analytic-center pull
    # NEVER drifts straightaways away from the edge!
    t_2b_budget = None if deadline is None else deadline - time.monotonic()
    if t_2b_budget is not None and t_2b_budget <= .001:
        return dict(converged=True, solver_tier='casadi_stage2a',
                    ipopt_status=f'2A {status_2a}, 2B budget exhausted',
                    stage_statuses={'stage2a': status_2a, 'stage2b': 'budget_exhausted'},
                    iterations=it_2a, sol=_unpack(x_2a))
    opts_2b = {
        'print_time': 0,
        'ipopt.print_level': 0,
        'ipopt.sb': 'yes',
        'ipopt.hessian_approximation': 'exact',
        'ipopt.mu_strategy': 'adaptive',
        'ipopt.warm_start_init_point': 'yes',
        'ipopt.warm_start_bound_push': 1e-8,
        'ipopt.warm_start_slack_bound_push': 1e-8,
        'ipopt.warm_start_mult_bound_push': 1e-8,
        'ipopt.bound_relax_factor': 1e-8,
        'ipopt.mu_init': 1e-5,
        'ipopt.max_iter': 200,
        'ipopt.tol': 1e-8,
        'ipopt.compl_inf_tol': 1e-8,
        'ipopt.acceptable_tol': 1e-6,
        'ipopt.acceptable_iter': 6,
        'ipopt.nlp_scaling_method': 'gradient-based',
    }
    if t_2b_budget is not None:
        opts_2b['ipopt.max_cpu_time'] = t_2b_budget
    p_2b = np.array([
        1.65,    # p_d (RWD combined-slip superellipse)
        1.85,    # p_b (4-wheel aero trail-braking superellipse)
        1.35e-1, # w_kappa (uniform convex geodesic + medium/high-speed lateral-jerk -> L_d ~ 65 m!)
        2.0,     # w_ukappa
        5.8e-3,  # w_kdot (suppresses 150-240 km/h medium-straight waves where v^6 tapers off!)
        1.0e-5,  # w_db
        1.0e-6,  # w_da
        5.0e-4,  # linear kerb cost in addition to the loss of tyre grip
        1.2e-3,  # quadratic kerb cost inside the measured hard bound
        veh.delta_mu_kerb,
    ], dtype=float)

    try:
        # Same variables, constraints and homotopy parameters. Only values
        # and solver tolerances change. Derivatives are local to this lap.
        for option, name in (('grad_f', 'nlp_grad_f'), ('jac_g', 'nlp_jac_g'), ('hess_lag', 'nlp_hess_l')):
            if solver_2a.has_function(name):
                opts_2b[option] = solver_2a.get_function(name)
        solver_2b = ca.nlpsol('ocp_2b', 'ipopt', nlp, opts_2b)
        res_2b = solver_2b(
            x0=x_2a,
            lam_x0=res_2a['lam_x'],
            lam_g0=res_2a['lam_g'],
            p=p_2b,
            lbx=lbx,
            ubx=ubx,
            lbg=lbg,
            ubg=ubg,
        )
        st_2b = solver_2b.stats()
        status_2b = str(st_2b.get('return_status', 'unknown'))
        it_2b = int(st_2b.get('iter_count', 0))
        ok_2b = status_2b in ('Solve_Succeeded', 'Solved_To_Acceptable_Level')
        x_2b = res_2b['x'].full().ravel()
    except Exception as exc:
        ok_2b = False
        status_2b = f'stage2b_error: {exc}'
        it_2b = 0
        x_2b = None

    if ok_2b and x_2b is not None and np.all(np.isfinite(x_2b)):
        return dict(
            converged=True,
            solver_tier='casadi_stage2b',
            ipopt_status=status_2b,
            stage_statuses={'stage2a': status_2a, 'stage2b': status_2b},
            iterations=it_2a + it_2b,
            sol=_unpack(x_2b),
        )

    return dict(
        converged=True,
        solver_tier='casadi_stage2a',
        ipopt_status=f'2A {status_2a}, 2B {status_2b}',
        stage_statuses={'stage2a': status_2a, 'stage2b': status_2b},
        iterations=it_2a + it_2b,
        sol=_unpack(x_2a),
    )


# ---------------------------------------------------------------------------
# Guarded Deterministic Fallback: Kapania-Subosits-Gerdes (2016) 3D 2-Step
# ---------------------------------------------------------------------------
def _solve_fallback_2step_3d(
    ribbon: _DarbouxRibbon3D,
    s_nodes: np.ndarray,
    pin_map: dict[int, tuple[float, float | None]],
    n_init: np.ndarray,
    veh: _OcpVehicleModel,
    *,
    n_outer_iters: int = 7,
    model_terms=None,
) -> dict:
    """Deterministic 3D Sequential Two-Step Convex Optimizer (Kapania-Subosits-Gerdes 2016).

    Alternates exact 3D periodic forward-backward QSS velocity profiling with exit-priority,
    crest-aware, banking-aware convex QP path updates inside the exact two-zone corridor.
    """
    N = len(s_nodes)
    L = ribbon.L_ref
    nhR, naR, naL, nhL = ribbon.eval_corridor_flu(s_nodes)
    fr = ribbon.dynamics_frame(s_nodes, nhR, nhL)
    for k_pin, (n_p, _) in pin_map.items():
        np_c = float(np.clip(n_p, nhR[k_pin], nhL[k_pin]))
        nhR[k_pin] = nhL[k_pin] = naR[k_pin] = naL[k_pin] = np_c

    # Use mild kerb allowance in corners only (keep straights strictly on asphalt!)
    in_corner = np.abs(fr['Omega_z']) > 2.5e-3
    n_lo = np.where(in_corner, nhR, naR)
    n_hi = np.where(in_corner, nhL, naL)
    for k_pin, (n_p, _) in pin_map.items():
        np_c = float(np.clip(n_p, nhR[k_pin], nhL[k_pin]))
        n_lo[k_pin] = n_hi[k_pin] = np_c

    n_cur = np.clip(n_init.copy(), n_lo, n_hi)
    w_str, str_runs = _straight_core_profile(ribbon, s_nodes, pin_map)
    if str_runs:
        tn0, tw0 = _straight_geodesic_targets(n_cur, s_nodes, L, fr['r'], fr['e_n'], n_lo, n_hi, str_runs)
        if np.any(tw0 > 0.0):
            n_cur = _solve_convex_path_qp(
                s_nodes, L, fr['r'], fr['e_n'], n_lo, n_hi,
                w_curv=1.0 + 4.0 * w_str, w_len=2e-5 + 0.02 * w_str, w_d3=0.15,
                n_init=n_cur, w_anchor=0.03 * tw0, n_anchor=tn0,
            )
    chi_cur, kap_cur, uk_cur = _path_kinematics_from_n(n_cur, s_nodes, L, fr['Omega_z'])
    sig_cur = np.maximum(0.0, n_cur - naL) + np.maximum(0.0, naR - n_cur)
    terms = model_terms or [(1., veh, None, None)]

    def profiles(n, chi, curvature, slack):
        return [_solve_3d_qss_on_mesh(s_nodes, L, fr, n, chi, curvature, vehicle,
                                      sigma_tot=slack, p_d=1.7, p_b=1.85,
                                      qa_cl_vec=node[0] if node is not None else None,
                                      qd_cd_vec=node[1] if node is not None else None)
                for _, vehicle, node, _ in terms]

    def lap(profiles):
        return sum(weight * q['lap_time_s'] for (weight, *_), q in zip(terms, profiles))

    qss_cur = profiles(n_cur, chi_cur, kap_cur, sig_cur)
    best_t = lap(qss_cur)
    best_n = n_cur.copy()
    best_qss = qss_cur
    best_kin = (chi_cur, kap_cur, uk_cur)

    for it in range(max(1, int(n_outer_iters))):
        w_curv = np.zeros(N)
        w_len = np.zeros(N)
        for (weight, vehicle, node, _), qss in zip(terms, qss_cur):
            v, gz = qss['v'], qss['gz']
            crest = np.clip((GRAVITY / np.maximum(gz, 0.20 * GRAVITY)) ** 2, 0.4, 8.0)
            exit_boost = np.where(qss['a_drv'] > 1.5, 2.5, np.where(qss['a_brk'] > 4.0, 0.55, 1.0))
            qa = vehicle.qa_cl if node is None else node[0]
            fz = vehicle.mass_kg * gz + qa * v * v
            ay = vehicle.mu_lat0 * ((fz / FZ_REF_N) ** (-vehicle.k_load)) * fz / vehicle.mass_kg
            lateral = np.clip(np.abs(v * v * kap_cur) / np.maximum(ay, 1.0), 0.0, 1.0)
            # Keep true straights geodesic (preventing elastic-beam overshoot between same-side corners)
            # while leaving corners and turn-in/exit transitions 100% free.
            str_eff = w_str * (1.0 - np.clip((lateral - 0.25) / 0.25, 0.0, 1.0))
            w_curv += weight * (crest * exit_boost * (0.20 + 6.0 * lateral ** 2) + 8.0 * str_eff)
            w_len += weight * (np.where(lateral < 0.45, 2.0e-4, 4.0e-6) + 0.04 * str_eff)

        n_prop = _solve_convex_path_qp(
            s_nodes, L, fr['r'], fr['e_n'], n_lo, n_hi,
            w_curv=w_curv, w_len=w_len, w_d3=0.15,
            w_prox=1e-6 * (it + 1), n_prox=n_cur, n_init=n_cur,
        )
        if str_runs:
            tn, tw = _straight_geodesic_targets(n_prop, s_nodes, L, fr['r'], fr['e_n'], n_lo, n_hi, str_runs)
            if np.any(tw > 0.0):
                n_prop = _solve_convex_path_qp(
                    s_nodes, L, fr['r'], fr['e_n'], n_lo, n_hi,
                    w_curv=w_curv, w_len=w_len, w_d3=0.15,
                    w_prox=1e-6 * (it + 1), n_prox=n_cur, n_init=n_prop,
                    w_anchor=0.05 * tw, n_anchor=tn,
                )

        # Backtracking line search strictly accepting genuine 3D QSS lap-time gains
        improved = False
        for step in (0.65, 0.35, 0.18):
            n_try = np.clip((1.0 - step) * n_cur + step * n_prop, n_lo, n_hi)
            chi_t, kap_t, uk_t = _path_kinematics_from_n(n_try, s_nodes, L, fr['Omega_z'])
            sig_t = np.maximum(0.0, n_try - naL) + np.maximum(0.0, naR - n_try)
            qss_t = profiles(n_try, chi_t, kap_t, sig_t)
            score = lap(qss_t)
            if score < best_t - 1e-4:
                best_t = score
                best_n = n_try.copy()
                best_qss = qss_t
                best_kin = (chi_t, kap_t, uk_t)
                n_cur, chi_cur, kap_cur, uk_cur, qss_cur = n_try, chi_t, kap_t, uk_t, qss_t
                improved = True
                break
        if not improved:
            break

    h = np.diff(np.r_[s_nodes, s_nodes[0] + L])
    s_mid = (s_nodes + (1.0 / 3.0) * h) % L
    s_ext = np.r_[s_nodes, s_nodes[0] + L]
    n_mid = CubicSpline(s_ext, np.r_[best_n, best_n[0]], bc_type='periodic')(s_mid)
    sigL = np.maximum(0.0, best_n - naL)
    sigR = np.maximum(0.0, naR - best_n)

    return dict(
        converged=True,
        solver_tier='fallback_2step_3d',
        ipopt_status='fallback_2step_3d_converged',
        iterations=it + 1,
        sol=dict(
            n=best_n,
            n_mid=n_mid,
            chi=best_kin[0],
            v=best_qss[0]['v'],
            kappa=best_kin[1],
            u_kappa=best_kin[2],
            sigL=sigL,
            sigR=sigR,
        ),
    )


# ---------------------------------------------------------------------------
# Continuous Collocation Polynomial Evaluation -> Discrete Gates
# ---------------------------------------------------------------------------
def _eval_radau_poly_dense(
    s_nodes: np.ndarray,
    L_ref: float,
    x_node: np.ndarray,
    x_mid: np.ndarray,
    *,
    step_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact piecewise-quadratic Radau IIA d=2 collocation polynomial densely on [0, L_ref)."""
    N = len(s_nodes)
    h = np.diff(np.r_[s_nodes, s_nodes[0] + L_ref])
    s_list = []
    v_list = []
    for k in range(N):
        kn = (k + 1) % N
        sub = max(3, int(math.ceil(float(h[k]) / float(step_m))))
        tau = np.linspace(0.0, 1.0, sub, endpoint=False)
        # Lagrange basis on (0, 1/3, 1)
        l0 = (1.0 - 3.0 * tau) * (1.0 - tau)
        l1 = 4.5 * tau * (1.0 - tau)
        l2 = 0.5 * tau * (3.0 * tau - 1.0)
        vals = l0 * float(x_node[k]) + l1 * float(x_mid[k]) + l2 * float(x_node[kn])
        s_list.append((float(s_nodes[k]) + tau * float(h[k])) % L_ref)
        v_list.append(vals)
    return np.concatenate(s_list), np.concatenate(v_list)
