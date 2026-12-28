"""Three-dimensional quasi-steady speed solver. SI units, explicit vehicle and power policy."""
from __future__ import annotations

import dataclasses
import math
import numpy as np

from .contracts import SpeedGrid, VehicleLaw, aero_controls, station_values


GRAVITY = 9.80665
STEP_M = 5.0
FZ_REF_N = 800.0 * GRAVITY
MIN_FZ_GRAVITY_FRAC = 0.15
ROLLING_RESISTANCE_COEFF = 0.012
WHEEL_RADIUS_M = 0.360
SPEED_LUT_MAX_MPS = 140
DRIVE_STEPS_PER_MPS = 10


def _accepted_harvest(spent, wanted, capacity, harvest_limit):
    """Start full. Clip charge room per interval, then enforce the remaining lap allowance."""
    room = np.cumsum(spent - wanted, axis=-1)
    # Reflect the cumulative balance at each bound. Each pair fixes at least the
    # next complete discharge/recharge cycle. Most lap traces need just one pair.
    for _ in range(room.shape[-1] + 1):
        room -= np.minimum.accumulate(np.minimum(room, 0.), axis=-1)
        room -= np.maximum.accumulate(np.maximum(room - capacity, 0.), axis=-1)
        if np.min(room) >= -1e-6:
            break
    else:
        raise ValueError('Non-finite or inconsistent ERS charge trace')
    before = np.roll(room, 1, axis=-1)
    before[..., 0] = 0.
    accepted = np.minimum(wanted, np.maximum(before, 0.))
    remaining = harvest_limit - (np.cumsum(accepted, axis=-1) - accepted)
    return np.minimum(accepted, np.maximum(remaining, 0.))


@dataclasses.dataclass
class SpeedSolution3D:
    stations_m: np.ndarray
    speed_mps: np.ndarray
    elapsed_time_s: np.ndarray
    lap_time_s: float
    vmax_mps: float
    vmin_mps: float
    normal_load_n: np.ndarray
    longitudinal_accel_mps2: np.ndarray
    lateral_accel_mps2: np.ndarray
    cl_profile: np.ndarray
    cd_profile: np.ndarray
    wing_open_front: np.ndarray
    wing_open_rear: np.ndarray
    cycle_residual_mps: float
    derate_harvest_w: np.ndarray | None = None


def qss_crest_speed(cos_att, normal_curvature, lift_per_mass):
    """Keep the *unclamped* normal force above the QSS floor on crests.

    Fz/m = g cos(grade) cos(bank) + v² (kn + q CL/m). The floor is a
    fraction of mg, independent of attitude. Positive kn loads the tyres.
    """
    unload = -(normal_curvature + lift_per_mass)
    margin = GRAVITY * (cos_att - MIN_FZ_GRAVITY_FRAC)
    if np.isscalar(unload):
        return (min(SPEED_LUT_MAX_MPS, math.sqrt(max(margin, 0.) / unload))
                if unload > 0. else float(SPEED_LUT_MAX_MPS))
    limit = np.full(unload.shape, float(SPEED_LUT_MAX_MPS))
    active = unload * SPEED_LUT_MAX_MPS**2 > np.maximum(margin, 0.)
    if active.any():
        limit[active] = np.sqrt(np.maximum(np.broadcast_to(margin, unload.shape)[active], 0.)
                                / unload[active])
    return limit


def qss_apex_speeds(car, mass, grip, kh, kn, cos_att, bank_support, wb, lift):
    """Shared single/batch QSS limit. Last axis is station, lift is q CL.

    The batch passes mass and grip as columns. The single-car solver may
    additionally supply a grip value per station for local surface effects.
    """
    limit = qss_crest_speed(cos_att, kn, lift / mass)
    mask = kh > 1e-5
    if not mask.any():
        return limit
    kh_c, kn_c = kh[mask], kn[mask]
    vertical = GRAVITY * cos_att[mask]
    lateral = mass * GRAVITY * bank_support[mask]
    aero = lift[..., mask]
    ceiling = limit[..., mask]
    v = np.minimum(42., ceiling)
    floor = MIN_FZ_GRAVITY_FRAC * mass * GRAVITY
    grip_c = grip[mask] if np.ndim(grip) == 1 else grip
    mu = car.mu_lat0 * wb[mask]
    for _ in range(5):
        v2 = v * v
        fz = np.maximum(floor, mass * (vertical + v2 * kn_c) + aero * v2)
        friction = mu * ((fz * (1. / FZ_REF_N)) ** (-car.k_load)) * grip_c
        rhs = np.maximum(friction * fz + lateral, 0.20 * mass * GRAVITY)
        v = np.minimum(np.sqrt(rhs / (mass * kh_c)), ceiling)
    limit[..., mask] = v
    return limit


def solve_grid(grid, car_profile: VehicleLaw, *, wing_setup, grip_scale, m, engine_efficiency,
               ers_mode, eb, barometric_pressure, closed, v_entry, v_exit,
               speed_cap_mps, local_grip_scale, ers_power_fraction, periodic_flying_lap,
               phi_in=None, drag_coefficient, activation, power_policy, drive_lut, split_supported,
               lateral_model=None):
    """Solve an already sampled arc with explicit aerodynamic and energy policies."""
    if isinstance(grid, SpeedGrid):
        if phi_in is not None:
            raise ValueError("Supply the inward bank only once")
        sampled = grid
    else:
        sampled = SpeedGrid.from_samples(grid, phi_in)
    stations, total_len, kap_h, kap_v, theta, phi_in = sampled.arrays()
    if any(not math.isfinite(x) or x <= 0. for x in (m, grip_scale, barometric_pressure, engine_efficiency, eb)):
        raise ValueError("Mass, grip, pressure and efficiencies must be positive finite values")
    if not closed and any(x is not None and (not math.isfinite(x) or x < 0.) for x in (v_entry, v_exit)):
        raise ValueError("Entry and exit speeds must be finite and nonnegative")
    n = len(stations)
    # Optional paired sensitivity only. Keep the nominal clock and the
    # scalar path unchanged for all callers without measured edge use.
    nodes = None
    if local_grip_scale is not None:
        nodes = np.asarray(local_grip_scale, float)
        if nodes.shape != (n,) or not np.isfinite(nodes).all() or np.any((nodes <= 0.) | (nodes > 1.)):
            raise ValueError('Expected one finite grip factor in (0, 1] per QSS station')
        nodes = nodes * grip_scale
    scale_l = [grip_scale]*n if nodes is None else nodes.tolist()

    u_fw, u_rw = aero_controls(activation, n)
    cl0_val, cd0_val = car_profile.aero_coefficients(wing_setup, front_open=0.0, rear_open=0.0)
    cl0_s, cd0_s = float(cl0_val), float(cd0_val)
    cl_arr, cd_arr = car_profile.aero_coefficients(wing_setup, front_open=u_fw, rear_open=u_rw)
    cl_arr = np.broadcast_to(np.asarray(cl_arr, dtype=float), (n,)).copy()
    cd_arr = np.broadcast_to(np.asarray(cd_arr, dtype=float), (n,)).copy()

    bp = float(barometric_pressure)
    q_aero = car_profile.q_aero * bp
    q_drag = drag_coefficient * bp
    mu_lat0 = car_profile.mu_lat0
    mu_drv0 = car_profile.mu_drv0
    mu_brk0 = car_profile.mu_brk0
    k_load = car_profile.k_load
    eta_tr = car_profile.eta_trans
    k_wb = car_profile.wheelbase_k
    fz_min = MIN_FZ_GRAVITY_FRAC * m * GRAVITY

    cos_att = np.cos(theta) * np.cos(phi_in)
    bank_support = np.cos(theta) * np.sin(phi_in)
    normal_curvature = kap_v + kap_h * np.sin(phi_in)
    # Keep horizontal kinematics, normal load, and wheelbase correction separate
    # from the optional projection of the lateral component of tyre demand.
    force_k = kap_h
    if lateral_model is not None:
        force_k = np.asarray(lateral_model.curvature(kap_h, phi_in), dtype=float)
        if force_k.shape != (n,) or not np.isfinite(force_k).all() or (force_k < 0.).any():
            raise ValueError("Invalid lateral force curvature")
    wb = 1.0 / (1.0 + k_wb * kap_h)
    v_ap = qss_apex_speeds(car_profile, m, grip_scale if nodes is None else nodes,
                           force_k, normal_curvature, cos_att, bank_support, wb, q_aero * cl_arr)

    if lateral_model is not None:
        v_ap = lateral_model.limit_apex(
            v_ap, normal_static=m * GRAVITY * cos_att, normal_gain=m * normal_curvature + q_aero * cl_arr,
            lateral_static=m * GRAVITY * bank_support, lateral_gain=m * force_k,
            friction=mu_lat0 * wb * (grip_scale if nodes is None else nodes), exponent=k_load,
            reference_load=FZ_REF_N, minimum_load=fz_min, weight=m * GRAVITY)

    if speed_cap_mps is not None:
        ceiling = station_values(speed_cap_mps, n, "speed limit in m/s", scalar=True)
        if (ceiling < 0.).any():
            raise ValueError("Speed limits must be nonnegative")
        v_ap = np.minimum(v_ap, ceiling)
    if not closed:
        if v_entry is not None:
            v_ap[0] = min(float(v_ap[0]), float(v_entry))
        if v_exit is not None:
            v_ap[-1] = min(float(v_ap[-1]), float(v_exit))

    # 3. Fast scalar-list cyclic backward/forward passes on 5.0 m steps (< 1.5 ms for 1000 nodes)
    if not 0.0 <= ers_power_fraction <= 1.0:
        raise ValueError('ERS power fraction outside [0, 1]')
    if car_profile.deploy_limit_j == 0.:
        ers_power_fraction = 0.
    def table(mode, *, partial=False):
        power = np.asarray(drive_lut(engine_efficiency=engine_efficiency, ers_mode=mode, partial_aero=partial))
        # A vehicle may retain samples above the ceiling for a cut-off interpolation cell.
        if (power.ndim != 1 or len(power) <= SPEED_LUT_MAX_MPS * DRIVE_STEPS_PER_MPS
                or power.dtype.kind not in 'iuf' or not np.isfinite(power).all()):
            raise ValueError("Expected finite mechanical power in W across the drive grid")
        return power

    ice = None

    def combustion():
        nonlocal ice
        if ice is None:
            ice = table(0)
        return ice

    def power_lut(partial=False):
        power = table(ers_mode, partial=partial)
        if ers_power_fraction != 1.0:
            base = combustion()
            if base.shape != power.shape:
                raise ValueError("Power modes must use the same drive grid")
            power = base + (power - base) * ers_power_fraction
        return power.tolist()
    p_lut = power_lut()
    split_aero = bool(split_supported and np.any((u_fw > 0.5) & (u_rw < 0.5)))
    p_lut_partial = (
        power_lut(partial=True)
        if split_aero
        else p_lut
    )
    if len(p_lut_partial) != len(p_lut):
        raise ValueError("Power modes must use the same drive grid")
    partial_mask_l = ((u_fw > 0.5) & (u_rw < 0.5)).tolist() if split_aero else None
    max_lut_idx = len(p_lut) - 2
    cut_node, full_cut, cut_slope, hard_right = car_profile.ice_cut_cell()
    if cut_node >= 0:
        cut_power = float(combustion()[cut_node])
        hard_right *= engine_efficiency
    f_brk_cap = car_profile.max_mechanical_brake_force_n() * (eb / max(car_profile.eta_brake, 1e-6))

    # Keep the sweeps on Python floats. The grid and force coefficients do not
    # depend on the speed iterate. Form them once in the original product order.
    v = v_ap.tolist()
    ds_seg = np.diff(stations)
    ds_l = ds_seg.tolist()
    ds_l.append(total_len - float(stations[-1]))
    g_ca = (GRAVITY * cos_att).tolist()
    g_sth = (GRAVITY * np.sin(theta)).tolist()
    mg_cs = (m * GRAVITY * bank_support).tolist()
    kv_eff = normal_curvature.tolist()
    kh_l = force_k.tolist()
    q_cl = (q_aero * cl_arr).tolist()
    q_cd = (q_drag * cd_arr).tolist()
    q_cl0, q_cd0 = q_aero * cl0_s, q_drag * cd0_s
    mu_lat = (mu_lat0 * wb).tolist()
    mu_brk = eb * mu_brk0

    inv_fz_ref = 1.0 / FZ_REF_N
    neg_k = -k_load
    rr_c = ROLLING_RESISTANCE_COEFF
    n_passes = (48 if periodic_flying_lap else 3) if closed else 1
    # Apply the same duplicate-station tolerance on the closing and interior
    # intervals. A short tail of the 5 m grid still permits braking and drive.
    step_tol = 0.0 if periodic_flying_lap else 1e-6
    residual = 0.0
    prev_v0 = v[0]
    sqrt = math.sqrt

    mode, params, energy_limits = power_policy
    if params is not None and not callable(energy_limits):
        raise ValueError("Power policy parameters require a limit function")
    timed_cap = None
    replay_at = 2 if closed else 1
    if params is not None:
        # Settle the speed across the seam before estimating elapsed time. Replay
        # the forward sweep with the resulting station limits, also on an open path.
        n_passes += 1
    for p_iter in range(n_passes):
        if p_iter == replay_at and params is not None:
            speed = np.asarray(v)
            if np.any(speed >= params[0]):
                partial = partial_mask_l if split_aero else False
                fz = np.maximum(fz_min, m * (g_ca + speed**2 * kv_eff) + q_cl * speed**2)
                drag = q_cd * speed**2 + rr_c * fz + m * np.asarray(g_sth)
                ds = np.asarray(ds_l)
                if not closed:
                    ds[-1] = 0.
                cap = energy_limits(car_profile, speed, ds, mode, partial, closed, m, engine_efficiency,
                                      drag, ers_power_fraction)
                timed_cap = np.where(speed >= params[0], cap, np.inf).tolist()
                ice_lut = combustion().tolist()
                if len(ice_lut) != len(p_lut):
                    raise ValueError("Power modes must use the same drive grid")
            elif not closed:
                break
        if periodic_flying_lap:
            previous = np.asarray(v)
        stop_on_stable = p_iter > 0 and not periodic_flying_lap and not (p_iter == replay_at and timed_cap is not None)
        # Backward braking pass. Flaps close on braking. Include the wrap
        # segment only on subsequent passes and never stop at the seam.
        last = n if closed and p_iter > 0 else n - 1
        for j in range(last - 1, -1, -1):
            i = j + 1 if j + 1 < n else 0
            vn = v[i]
            ds = ds_l[j]
            # Braking acceleration has a positive floor. An equal or lower
            # upstream limit already satisfies this constraint for any ds.
            if v[j] <= vn:
                if stop_on_stable and i:
                    break
                continue
            if ds <= step_tol:
                v[j] = vn
                continue
            v2 = vn * vn
            fz = m * (g_ca[i] + v2 * kv_eff[i]) + q_cl0 * vn * vn
            if not fz > fz_min:
                fz = fz_min
            lf = ((fz * inv_fz_ref) ** neg_k) * scale_l[i]
            f_lat_max = mu_lat[i] * lf * fz
            f_lat_req = m * vn * vn * kh_l[i] - mg_cs[i]
            u_lat = (f_lat_req if f_lat_req > 0.0 else 0.0) / (1.0 if f_lat_max < 1.0 else f_lat_max)
            if u_lat > 0.96:
                u_lat = 0.96
            el2 = 1.0 - u_lat * u_lat
            el = sqrt(0.06 if el2 < 0.06 else el2)
            f_drag = q_cd0 * vn * vn + rr_c * fz
            f_brk = mu_brk * lf * fz * el
            if f_brk_cap < f_brk:
                f_brk = f_brk_cap
            a_b = (f_brk + f_drag) / m + g_sth[i]
            vc = sqrt(v2 + 2.0 * ds * (0.25 if a_b < 0.25 else a_b))
            if vc < v[j]:
                v[j] = vc
            elif stop_on_stable and i:
                break

        # Forward acceleration pass. A stable interior point terminates the
        # propagation, but the original algorithm still updates the wrap.
        i = 0
        while i < (n if closed else n - 1):
            j = i + 1 if i + 1 < n else 0
            vp = v[i]
            ds = ds_l[i]
            if ds <= step_tol:
                vc = vp
            else:
                v2 = vp * vp
                fz = m * (g_ca[i] + v2 * kv_eff[i]) + q_cl[i] * vp * vp
                if not fz > fz_min:
                    fz = fz_min
                lf = ((fz * inv_fz_ref) ** neg_k) * scale_l[i]
                f_lat_max = mu_lat[i] * lf * fz
                f_lat_req = m * vp * vp * kh_l[i] - mg_cs[i]
                u_lat = (f_lat_req if f_lat_req > 0.0 else 0.0) / (1.0 if f_lat_max < 1.0 else f_lat_max)
                if u_lat > 0.96:
                    u_lat = 0.96
                el2 = 1.0 - u_lat * u_lat
                el = sqrt(0.06 if el2 < 0.06 else el2)
                lookup_speed = vp * DRIVE_STEPS_PER_MPS
                iv = int(lookup_speed)
                if iv > max_lut_idx:
                    iv = max_lut_idx
                elif iv < 0:
                    iv = 0
                fv = lookup_speed - iv
                if fv > 1.0:
                    fv = 1.0
                elif fv <= 0.0:
                    fv = 0.0
                pl_cur = p_lut_partial if (partial_mask_l is not None and partial_mask_l[i]) else p_lut
                p_tot = pl_cur[iv] * (1.0 - fv) + pl_cur[iv + 1] * fv
                if timed_cap is not None and vp >= params[0]:
                    p_ice = ice_lut[iv] * (1.0 - fv) + ice_lut[iv + 1] * fv
                    p_tot = min(p_tot, p_ice + timed_cap[i])
                # The last powered LUT cell may straddle full cut. Remove only
                # its interpolated ICE remainder, preserving signed MGU-K power.
                if cut_node >= 0 and cut_slope is None and vp < full_cut:
                    if lookup_speed > cut_node:
                        p_tot += hard_right * (lookup_speed - cut_node)
                elif iv == cut_node:
                    if vp >= full_cut:
                        p_tot -= cut_power * (1.0 - fv)
                    elif cut_slope is not None:
                        p_tot -= cut_power * fv * cut_slope
                f_tr = eta_tr * p_tot / (12.0 if vp < 12.0 else vp)
                f_grip = mu_drv0 * lf * fz * el
                if f_grip < f_tr:
                    f_tr = f_grip
                f_drag = q_cd[i] * vp * vp + rr_c * fz
                a_d = (f_tr - f_drag) / m - g_sth[i]
                v2_next = v2 + 2.0 * ds * a_d
                vc = sqrt(4.0 if v2_next < 4.0 else v2_next)
            if vc < v[j]:
                v[j] = vc
            elif stop_on_stable and j:
                i = n - 1
                continue
            i += 1

        if closed:
            residual = abs(v[0] - prev_v0)
            if periodic_flying_lap:
                residual = float(np.max(np.abs(previous - v)))
            prev_v0 = v[0]
            if p_iter >= (replay_at if params is not None else 1) and residual < 1e-5:
                break

    v_arr = np.asarray(v, dtype=float)
    v_mid = np.maximum(0.5 * (v_arr[:-1] + v_arr[1:]), 0.5)
    dt_seg = ds_seg / v_mid
    t_cum = np.r_[0.0, np.cumsum(dt_seg)]
    rem = total_len - float(stations[-1])
    # elapsed_time_s stops at the last station. Integrate every positive
    # return distance once, even when the solver merged two near-equal speeds.
    if closed and rem > 0.:
        lap_time = float(t_cum[-1] + rem / max(0.5 * (v_arr[-1] + v_arr[0]), 0.5))
    else:
        lap_time = float(t_cum[-1])

    ax_out = (v_arr[1:] ** 2 - v_arr[:-1] ** 2) / np.maximum(2.0 * ds_seg, 1e-6)
    ay_out = v_arr * v_arr * kap_h
    if closed and rem > step_tol:
        ax_last = (v_arr[0] ** 2 - v_arr[-1] ** 2) / max(2.0 * rem, 1e-6)
        ax_node = np.r_[ax_out, ax_last]
    else:
        ax_node = np.r_[ax_out, ax_out[-1]] if len(ax_out) else np.zeros_like(v_arr)
    not_braking = (ax_node >= -1.0).astype(float)
    u_fw_eff = u_fw * not_braking
    u_rw_eff = u_rw * not_braking
    cl_eff, cd_eff = car_profile.aero_coefficients(wing_setup, front_open=u_fw_eff, rear_open=u_rw_eff)
    cl_eff = np.broadcast_to(np.asarray(cl_eff, dtype=float), (n,)).copy()
    cd_eff = np.broadcast_to(np.asarray(cd_eff, dtype=float), (n,)).copy()
    fz_out = np.maximum(
        fz_min,
        m * (GRAVITY * cos_att + v_arr * v_arr * normal_curvature) + q_aero * cl_eff * v_arr * v_arr,
    )

    return SpeedSolution3D(
        stations_m=stations,
        speed_mps=v_arr,
        elapsed_time_s=t_cum,
        lap_time_s=lap_time,
        vmax_mps=float(np.max(v_arr)),
        vmin_mps=float(np.min(v_arr)),
        normal_load_n=fz_out,
        longitudinal_accel_mps2=ax_out,
        lateral_accel_mps2=ay_out,
        cl_profile=cl_eff,
        cd_profile=cd_eff,
        wing_open_front=u_fw_eff,
        wing_open_rear=u_rw_eff,
        cycle_residual_mps=float(residual),
        derate_harvest_w=(np.where((v_arr >= params[0]) & (ax_node >= -1.),
                                   np.maximum(-np.asarray(timed_cap), 0.), 0.)
                          if timed_cap is not None else None),
    )
