"""Quasi-static ride estimates for the actual mass and compound rows in TTWD.

The projection from VP lookups to the physical racing line is shared with the
VP writer. Results live in the strategy report, outside the serialized PKG.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .brake_setup import brake_torques, resolve_brakes
from .suspension import ride_equilibrium, tyre_rates
from .suspension_axis import AxisModel, resolve_axis
from .suspension_rest import static_rest
from .suspension_setup import resolve_setup
from .tyre_capacity import signed_excess, summary as tyre_capacity_summary
from .wheel_loads import roll_stiffness


def _heading_rate(grid, edges):
    """Signed heading change per 3D metre, averaged over each timing interval.

    QSS blends a local maximum into unsigned curvature for the speed
    envelope. That peak has no definite side in an S bend. Use the actual
    tangent headings, unwrapped through the timing seam, for wheel forces.
    """
    if "heading_rad" in grid:
        phase = np.interp(edges, grid["heading_stations_m"], grid["heading_rad"])
        return np.diff(phase) / np.diff(edges)
    t = grid["tangent_xyz"]
    if np.any(np.hypot(t[:, 0], t[:, 2]) < 1.0e-8):
        raise ValueError("Undefined heading on the running surface")
    psi = np.arctan2(t[:, 2], t[:, 0])
    headings = np.unwrap(np.r_[psi, psi[0]])
    phase = np.interp(edges, np.r_[grid["stations_m"], grid["length_m"]], headings)
    return np.diff(phase) / np.diff(edges)


def _road_basis(grade, crossfall, heading_rate, vertical_curvature):
    """Gravity projections and signed curvatures in the local road frame."""
    c = np.cos(grade)
    beta = np.arctan2(np.sin(crossfall) * c, np.cos(crossfall))
    cb, sb = np.cos(beta), np.sin(beta)
    right = heading_rate * c
    return c * cb, c * sb, vertical_curvature * cb - right * sb, right * cb + vertical_curvature * sb


def _road_forces(v, grade, crossfall, heading_rate, vertical_curvature):
    """Resolve specific force normal to the road and towards the right.

    Crossfall is measured in a vertical section perpendicular to the XZ
    heading. Convert it to rotation about the sloped forward direction.
    Rotate the entire demand, including gravity and crest acceleration.
    """
    from .strategy import G

    gn, gr, kn, kr = _road_basis(grade, crossfall, heading_rate, vertical_curvature)
    return G * gn + v * v * kn, G * gr + v * v * kr


def _plank_axles(car, setup, cf, cr):
    """Heights of the unrolled body reference and the PLNK lower-face offset."""

    def height(axis, radius, compression):
        a = setup[axis]
        return radius - a.get("local_y_m", 0.0) - a["ride_height_offset_m"] - compression

    p = setup["plank"]
    return (
        height("front", car.wheel_radius_front_m, cf),
        height("rear", car.wheel_radius_rear_m, cr),
        p["offset_y_m"] - car.wheel_geometry["com_y_m"] - p["extent_y_m"],
    )


def plank_clearance(car, setup, compression_m, roll_rad, *, normal_curvature=0.0):
    """Signed gap in m to the lower face of the unexpanded VTF plank.

    Small-angle body pose relative to the axle chord. Positive normal
    curvature is a hollow. A crest can put the closest point between
    the ends. This local estimate applies no force or collision margin.
    """
    g, p = car.wheel_geometry, setup["plank"]
    front, rear = g["front_z_m"], g["rear_z_m"]
    z = p["offset_z_m"] - g["com_z_m"]
    low, high = z - p["extent_z_m"], z + p["extent_z_m"]
    travel = np.asarray(compression_m)
    if travel.shape[:1] != (2,):
        raise ValueError("Expected front and rear body displacement")
    fields = travel[0], travel[1], np.asarray(roll_rad), np.asarray(normal_curvature)
    if any(v.dtype.kind not in "iuf" or not v.size or not np.isfinite(v).all() for v in fields):
        raise ValueError("Invalid plank clearance inputs")
    cf, cr, roll, k = np.broadcast_arrays(*fields)
    hf, hr, base = _plank_axles(car, setup, cf, cr)
    slope = (hf - hr) / g["wheelbase_m"]
    bottom = base - roll * p["offset_x_m"] - np.abs(roll) * p["extent_x_m"]

    def gap(at):
        return hr + bottom + (at - rear) * (slope + 0.5 * k * (front - at))

    ends = np.minimum(gap(low), gap(high))
    mid = 0.5 * (front + rear)
    vertex = mid + np.divide(slope, k, out=np.zeros_like(slope), where=k < 0.0)
    return np.where((k < 0.0) & (vertex > low) & (vertex < high), gap(np.clip(vertex, low, high)), ends)


def _trace_edges(projection):
    """Uniform physical distances up to the last recorded Main lookup."""
    from .strategy import N_SAMPLES

    return np.linspace(0.0, projection[-1], N_SAMPLES)


def _half_edges(projection):
    """Split each *physical* Main interval. Never extend across the omitted seam."""
    p = np.asarray(projection, dtype=float)
    if p.ndim != 1 or len(p) < 2 or p[0] != 0.0 or not np.isfinite(p).all():
        raise ValueError("Invalid VP projection for tyre loads")
    edges = np.empty(2 * len(p) - 1)
    edges[::2] = p
    edges[1::2] = 0.5 * (p[:-1] + p[1:])
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("Non-increasing VP projection in refined tyre loads")
    return edges


def trace_steering(kin, road, car, *, edges=None):
    """Approximate the common front angle from yaw per metre, without slip.

    Use the direction of travel, independent of crossfall or tyre forces.
    This bicycle angle does not reconstruct the controller's steering input.
    """
    projection = road["vp_projection_m"][len(kin["vp_times_s"])]
    rate = _heading_rate(road["ride_grid"], _trace_edges(projection) if edges is None else edges)
    return np.arctan(car.wheel_geometry["wheelbase_m"] * rate)


def road_inputs(kin, road, car, wet, xmode_source, maintrack_spline_pts):
    """Sample motion at physical arc midpoints, preserving the original VP trace."""
    return _motion(kin, road, car, wet, xmode_source, maintrack_spline_pts)[0]


def _speed_trace(distance, t, at, length, edges, mids):
    """Interpolate velocity and propagate any changed VP samples to the output grid."""
    from .strategy import G

    dt = np.diff(t)
    short = dt < 1.0e-4
    speed = np.diff(distance) / np.maximum(dt, 1.0e-4)
    seam = np.zeros(len(speed), dtype=bool)
    if len(speed) >= 4:
        # Ignore a discontinuity at the timing seam when forming the smoothed trace.
        diff = (speed[[1, -1]] ** 2 - speed[[0, -2]] ** 2) / (2.0 * np.diff(at)[[0, -1]])
        seam[[0, -1]] = (diff < -6.5 * G) | (diff > 4.0 * G)
        if seam.any():
            speed[seam] = np.interp(at[seam], at[1:-1], speed[1:-1], period=length)
    clipped = (speed < 5.0) | (speed > 115.0)

    def interpolate(values):
        smooth = gaussian_filter1d(values, 1.5, mode="wrap")
        return (np.interp(mids, at, smooth, period=length), np.interp(edges, at, smooth, period=length))

    v, va = interpolate(np.clip(speed, 5.0, 115.0))
    changed = short | seam | clipped
    affected = np.zeros(len(mids), dtype=bool)
    if changed.any():
        # Speed uses the midpoint, acceleration and wing activation use both
        # edges. Every weight in these two interpolation steps is nonnegative.
        mid, edge = interpolate(changed.astype(float))
        affected = (mid > 0.0) | (edge[:-1] > 0.0) | (edge[1:] > 0.0)
    quality = dict(
        short_vp_intervals=int(short.sum()),
        seam_vp_intervals=int(seam.sum()),
        clipped_vp_intervals=int(clipped.sum()),
        adjusted_vp_intervals=int(changed.sum()),
        adjusted_speed_samples=int(affected.sum()),
    )
    return v, va, affected, quality


def _motion(kin, road, car, wet, xmode_source, maintrack_spline_pts, *, edges=None):
    """Return solver inputs, road-normal curvature and diagnostic coverage."""
    from .strategy import G, _vp_wing_activation, _time_axis

    t = _time_axis(kin["vp_times_s"])
    grid = road["ride_grid"]
    distance = road["vp_projection_m"][len(t)]
    length = grid["length_m"]
    if np.any(np.diff(distance) <= 0.0) or not np.isfinite(distance).all():
        raise ValueError("Non-increasing VP projection in suspension trace")
    # VP has a fixed lookup spacing, but the physical distance travelled in
    # each timing interval varies with the offset between gates and line.
    if edges is None:
        edges = _trace_edges(distance)
    mids = 0.5 * (edges[1:] + edges[:-1])
    at = 0.5 * (distance[1:] + distance[:-1])
    v, va, affected, quality = _speed_trace(distance, t, at, length, edges, mids)
    acc = np.diff(0.5 * va**2) / np.diff(edges)

    def sample(field):
        return np.interp(mids, grid["stations_m"], grid[field], period=length)

    k = sample("kappa_h")
    grade = sample("grade_rad")
    # Interpolate signed crossfall before projecting onto the corner. An
    # inward-only angle would lose the effect of crossfall on a straight.
    if "qss_banking_rad" in grid or grid.get("bank_source") == "ribbon":
        name = "qss_banking_rad" if "qss_banking_rad" in grid else "banking_rad"
        signed = np.where(grid["bank_valid"], grid[name], 0.0)
        cross = np.interp(mids, grid["stations_m"], signed, period=length)
    else:
        cross = -np.sign(sample("kappa_h_signed")) * sample("banking_in_rad")
    gn, gr, kn, kr = _road_basis(grade, cross, _heading_rate(grid, edges), sample("kappa_v"))
    normal, lateral = G * gn + v * v * kn, G * gr + v * v * kr
    motion = dict(
        mids=mids,
        length_m=length,
        k=k,
        acc=acc,
        grade=np.sin(grade),
        vp_tyre=kin["vp_tyre"],
        vp_group=kin["vp_group"],
    )
    front, rear, _ = _vp_wing_activation(motion, car, wet, xmode_source, maintrack_spline_pts)
    # The TTWD calibration window is not a contact limit. Supply the entire
    # demand to the wheel solver, including high-load banked turns and dips.
    ax = acc + G * motion["grade"]
    longitudinal = (ax < -6.5 * G) | (ax > 4.0 * G)
    transverse = np.abs(lateral) > 6.0 * G
    warned = affected | longitudinal | transverse
    peak = int(np.argmax(np.abs(lateral)))
    quality.update(
        outside_longitudinal_samples=int(longitudinal.sum()),
        outside_lateral_samples=int(transverse.sum()),
        warning_samples=int(warned.sum()),
        longitudinal_range_g=[float(ax.min() / G), float(ax.max() / G)],
        peak_lateral_g=float(abs(lateral[peak]) / G),
        peak_lateral_sample=peak,
    )
    trace = dict(
        speed_mps=v, ax_mps2=ax, ay_mps2=lateral, normal_extra_mps2=normal - G, front_open=front, rear_open=rear
    )
    return trace, kn, (warned, quality)


def _aero_change(car, wing, setup, trace, heights, limited):
    """Compare equal-distance force averages at identical speeds and wing openings.

    The reference holds both setup heights fixed. Air density cancels in
    each ratio, but v² must stay inside the sums. Preserve the signed raw
    heights for rake and show the sensitivity to excluding flagged points.
    """
    fixed = [setup[a]["ride_height_m"] for a in ("front", "rear")]
    args = wing, trace["front_open"], trace["rear_open"]
    f0, r0, d0 = car.axle_aero_coefficients(*args, ride_heights_m=fixed)
    f, r, d = car.axle_aero_coefficients(*args, ride_heights_m=heights)
    _, uf, ur = car.ride_coordinates(heights)
    weight = trace["speed_mps"] ** 2

    def relative(actual, reference, w):
        baseline = float(np.sum(w * reference))
        if baseline <= 0.0:
            return None
        return round(100.0 * float(np.sum(w * (actual - reference))) / baseline, 5)

    return dict(
        lookup_min_samples=[int(np.count_nonzero(u == 0.0)) for u in (uf, ur)],
        lookup_max_samples=[int(np.count_nonzero(u == 1.0)) for u in (uf, ur)],
        front_pct=relative(f, f0, weight),
        rear_pct=relative(r, r0, weight),
        downforce_pct=relative(f + r, f0 + r0, weight),
        drag_pct=relative(d, d0, weight),
        in_range_downforce_pct=relative(f + r, f0 + r0, weight * ~limited),
        in_range_drag_pct=relative(d, d0, weight * ~limited),
    )


def _plank_summary(car, setup, state, row, curvature, plate, flags, shifted):
    """Report separation estimates independently of aero limits and TRN checks."""
    if "plank" not in setup:
        return {}
    from .plank_surface import ZERO_M

    loads = state.wheels_n[:, row]
    contacts = (loads > 1.0e-8).sum(axis=0)
    valid = contacts >= 3
    result = dict(unsupported_samples=int((~valid).sum()))
    travel = state.balance.compression_m[:, row]
    args = car, setup, travel, state.roll_rad[row]
    gap = plank_clearance(*args, normal_curvature=curvature)
    if plate is not None:
        hf, hr, base = _plank_axles(car, setup, *travel)
        result["trn"] = plate.summary(
            hf + base, hr + base, state.roll_rad[row], contacts == 4, gap, warned=flags
        )
        if shifted is not None:
            w = state.balance
            valid_tyre = ~w.tyre_limited[:, :, row] & (w.tyre_compression_m[:, :, row] >= 0.0)
            eligible = (contacts == 4) & valid_tyre.all(axis=(0, 1))
            result["trn"]["contact_rays"] = plate.compare(
                shifted, hf + base, hr + base, state.roll_rad[row], eligible
            )
    if not valid.any():
        return result
    flat = plank_clearance(*args)
    zero = state.floor_limited[:, row].any(axis=0)
    i = int(np.argmin(np.where(valid, gap, np.inf)))
    result.update(
        min_mm=round(1000.0 * float(gap[i]), 4),
        min_sample=i,
        median_mm=round(1000.0 * float(np.median(gap[valid])), 4),
        nonpositive_samples=int(np.sum(valid & (gap <= ZERO_M))),
        flat_nonpositive_samples=int(np.sum(valid & (flat <= ZERO_M))),
        aero_zero_only_samples=int(np.sum(valid & zero & (gap > ZERO_M))),
        plank_only_samples=int(np.sum(valid & ~zero & (gap <= ZERO_M))),
    )
    return result


def _summary(state, setup, trace, row, car, wing, curvature, coverage, *, plate=None, shifted=None):
    """Use only the requested trace for physics, retain batch-wide solver tolerances."""
    w = state.balance
    stop = np.array([setup[a]["bump_stop_height_m"] for a in ("front", "rear")])
    gap = stop[:, None, None] - w.travel_m[:, :, row]
    opened = np.maximum(trace["front_open"], trace["rear_open"])
    floor = state.floor_limited[:, row]
    travel = w.travel_limited[:, :, row].any(axis=1)
    tyres = w.tyre_limited[:, :, row].any(axis=1)
    preload = w.stop_gap[:, :, row].any(axis=1)
    flags = (floor | travel | tyres | preload).any(axis=0) | w.roll_limited[row]
    warned, quality = coverage
    combined = flags | warned
    loads = state.wheels_n[:, row]
    heights = state.heights_m[:, row]
    arm, pitch = state.arm_m[row], state.pitch_arm_m[row]
    compression = w.tyre_compression_m[:, :, row].max(axis=-1).ravel()
    peak_index = w.tyre_compression_m[:, :, row].reshape(4, -1).argmax(axis=1)
    return dict(
        samples=int(state.drag_n[row].size),
        wing_open_samples=int(np.count_nonzero(opened)),
        unsupported_samples=int(np.count_nonzero(loads.sum(axis=0) == 0.0)),
        plank=_plank_summary(car, setup, state, row, curvature, plate, combined, shifted),
        motion=quality,
        warning_samples=int(combined.sum()),
        aero_vs_setup=_aero_change(car, wing, setup, trace, state.aero_heights_m[:, row], combined),
        height_min_mm=(1000.0 * heights.min(axis=1)).round(4).tolist(),
        aero_height_min_mm=(1000.0 * state.aero_heights_m[:, row].min(axis=1)).round(4).tolist(),
        height_median_mm=(1000.0 * np.median(heights, axis=1)).round(4).tolist(),
        peak_wheel_load_n=loads.max(axis=1).round(2).tolist(),
        peak_tyre_compression_mm=(1000.0 * compression).round(4).tolist(),
        peak_tyre_compression_sample=peak_index.tolist(),
        peak_roll_mrad=round(1000.0 * float(np.abs(state.roll_rad[row]).max()), 4),
        arm_range_m=[float(arm.min()), float(arm.max())],
        pitch_arm_range_m=[float(pitch.min()), float(pitch.max())],
        min_stop_clearance_mm=(1000.0 * gap.min(axis=(1, 2))).round(4).tolist(),
        stop_samples=(gap < 0.0).any(axis=1).sum(axis=1).tolist(),
        preload_gap_samples=preload.sum(axis=1).tolist(),
        peak_preload_reaction_n=w.preload_reaction_n[:, :, row].max(axis=(1, 2)).round(3).tolist(),
        floor_limited_samples=floor.sum(axis=1).tolist(),
        travel_limit_samples=travel.sum(axis=1).tolist(),
        tyre_limit_samples=tyres.sum(axis=1).tolist(),
        roll_limit_samples=int(w.roll_limited[row].sum()),
        limited_samples=int(flags.sum()),
        saturated_samples=int(np.count_nonzero(state.lateral_fraction[row] < 1.0)),
        min_lateral_fraction=float(np.min(state.lateral_fraction[row])),
        solver_rows=len(state.drag_n),
        iterations=state.iterations,
        residual_m=state.residual_m,
        force_residual_n=w.residual_n,
        hub_residual_n=state.hub_residual_n,
    )


def _locate_sections(support, projection, times, speed, warning, *, edges=None):
    """Relate sampled peaks to the racing line and to the actual Main time axis.

    Only measure from first to last centre. A single sample has no measured
    span. Do not count cell widths or interpolate shortfall between samples.
    """
    if edges is None:
        edges = _trace_edges(projection)
    for key in ("assigned_section", "unavoidable_section"):
        section = support.get(key)
        if not section:
            continue
        start, peak, end = (section[k + "_sample"] for k in ("first", "peak", "last"))
        idx = np.array([start, peak, end])
        first, at, last = 0.5 * (edges[idx] + edges[idx + 1])
        t0, t1 = np.interp([first, last], projection, times)
        section.update(
            first_m=float(first),
            peak_m=float(at),
            last_m=float(last),
            step_m=float(edges[peak + 1] - edges[peak]),
            speed_kmh=float(speed[peak] * 3.6),
            span_m=float(last - first),
            span_s=float(t1 - t0),
            motion_warning_samples=int(warning[start : end + 1].sum()),
        )


def _alignment(axis, rest, car):
    """Zero-steer geometry at the loaded reference, independent of the VP trace."""
    if not axis:
        return {}
    t = rest["loaded_travel_m"]
    model = AxisModel(axis, t, [car.wheel_radius_front_m, car.wheel_radius_rear_m])
    dx, dz, _ = model.slopes(np.broadcast_to(np.array(t)[:, None], (2, 2)))
    return dict(
        camber_rad=[axis[a]["camber_rad"] for a in ("front", "rear")],
        toe_rad=[axis[a]["toe_rad"] for a in ("front", "rear")],
        dx_dy_left=dx[:, 0].tolist(),
        dz_dy=dz[:, 0].tolist(),
    )


def _solve_batch(rows, road, car, wing, bp, setup, axis, brakes, ref, *, edges=None):
    shape = (len(rows), len(rows[0][1]["speed_mps"]))
    motion = {k: np.stack([np.broadcast_to(tr[k], shape[1:]) for _, tr, _, _ in rows]) for k in rows[0][1]}
    masses = np.array([p["mass_kg"] for _, _, p, _ in rows])[:, None]
    model = None
    steering = {}
    if axis:
        angle = trace_steering(rows[0][0], road, car, edges=edges)
        model = AxisModel(
            axis,
            ref["rest"]["loaded_travel_m"],
            [car.wheel_radius_front_m, car.wheel_radius_rear_m],
            steer_rad=np.broadcast_to(angle, shape),
        )
        steering = dict(peak_steer_rad=float(np.abs(angle).max()))
        # A separate very_high steering upgrade can raise this limit.
        if axis.get("steering"):
            lock = axis["steering"]["max_lock_rad"]
            steering["above_base_lock_samples"] = int(np.count_nonzero(np.abs(angle) > lock))
    state = ride_equilibrium(
        car,
        wing,
        setup,
        ref["tyre_npm"],
        mass_kg=masses,
        air_density_ratio=bp,
        rest_lengths_m=ref["rest"]["rest_lengths_m"],
        brakes=brakes,
        axis=model,
        **motion,
    )
    return state, model, steering


def _mass_offset(car, mass):
    """Report virtual mass outside the VTF fuel window, separately from VP lookup.

    TTWD can round the base or full-tank value by several fp32 units. One
    gram is a reporting tolerance only. The solver always uses the input mass.
    """
    base = car.base_mass_kg
    offset = mass - min(max(mass, base), base + car.fuel_capacity_kg)
    return float(offset) if abs(offset) > 0.001 else 0.0


def _refined_loads(
    rows,
    primary,
    ref,
    capacity,
    track_widths,
    by_name,
    road,
    car,
    wing,
    bp,
    setup,
    axis,
    brakes,
    xmode_source,
    maintrack_spline_pts,
):
    """Repeat the wheel solve between VP lookups, independently of the 499 centres.

    Rebuild motion, wing state and steering on the new intervals. The
    original VP time trace, smoothing and mass anchors stay fixed. No plank
    queries or force interpolation. A separate solve also preserves the
    convergence history of the primary batch.
    """
    from .strategy import G

    width = len(rows[0][0]["vp_times_s"])
    projection = road["vp_projection_m"][width]
    edges = _half_edges(projection)
    primary_edges = _trace_edges(projection)
    fine = []
    for kin, _, profile, _ in rows:
        trace, _, warnings = _motion(
            kin, road, car, profile["wet"], xmode_source, maintrack_spline_pts, edges=edges
        )
        fine.append((kin, trace, profile, warnings))
    state, _, _ = _solve_batch(fine, road, car, wing, bp, setup, axis, brakes, ref, edges=edges)
    for i, (kin, trace, profile, (warning, _)) in enumerate(fine):
        conditions = {name: by_name[name] for name in profile["compounds"]}
        data = tyre_capacity_summary(state.wheels_n[:, i], capacity, track_widths, conditions)
        data.update(samples=len(edges) - 1, outside_fuel_range_kg=_mass_offset(car, profile["mass_kg"]))
        _locate_sections(data, projection, kin["vp_times_s"], trace["speed_mps"], warning, edges=edges)
        for key in ("assigned_section", "unavoidable_section"):
            section = data.get(key)
            if not section:
                continue
            idx = section["peak_sample"]
            # The two grids are not nested. Compare the same wheel or
            # inequality at the centre of the physical interval containing
            # the peak, even if a different condition leads there.
            j = int(np.searchsorted(primary_edges, section["peak_m"], side="right")) - 1
            j = min(max(j, 0), len(primary_edges) - 2)
            margin = signed_excess(primary[:, i, j], capacity, track_widths, section["constraint"])
            section.update(
                peak_motion_warning=bool(warning[idx]),
                peak_ax_g=float(trace["ax_mps2"][idx] / G),
                peak_ay_g=float(trace["ay_mps2"][idx] / G),
                primary_sample=j,
                primary_m=float(0.5 * (primary_edges[j] + primary_edges[j + 1])),
                primary_signed_excess_n=margin,
                primary_same_constraint=margin > 0.0,
            )
        profile["tyre_capacity_vp"] = data


def ride_report(
    road,
    traces,
    labels,
    car,
    wing,
    bp,
    database,
    compounds,
    conditions,
    xmode_source=None,
    maintrack_spline_pts=None,
    *,
    refine_tyre_loads=False,
):
    """Combine compounds only when all four rates and reset references agree."""
    shared = conditions.get("shared_dry")
    by_name = dict(conditions.get("compounds", {}))
    if shared:
        # Names here are slots in the TTWD template, not physical grades.
        for label in ("Harder", "Medium", "Softer"):
            by_name.setdefault(label, shared)
    if (
        not by_name
        or not road.get("ride_grid")
        or not road.get("vp_projection_m")
        or not getattr(car, "suspension", None)
        or not car.wheel_geometry
        or not car.ride_aero
        or not car.ride_height_lift_splines
    ):
        return {}
    setup = resolve_setup(database, car.package, wing, car.suspension, diagnostic=True)
    if not setup or int(setup["handling_version"][8:]) < 2024:
        return {}
    brakes = resolve_brakes(database, car.package, wing, getattr(car, "brake_setup", None))
    axis = resolve_axis(database, car.package, wing, getattr(car, "suspension_axis", None))
    response = {}
    if brakes:
        response = dict(
            udp_bias_pct=brakes["udp_bias_pct"],
            udp_pressure_pct=brakes["udp_pressure_pct"],
            full_nm=brakes["full_nm"],
            half_nm=brake_torques(brakes, 0.5).tolist(),
            migration_nm=brakes["migration_nm"],
        )
    profiles = []
    references = {}
    batches = {}
    curvatures = {}
    for key, relatives in labels.items():
        wet, mass = key
        groups = {}
        for label in relatives:
            condition = by_name.get(label)
            rates = tyre_rates(condition)
            if rates is None:
                continue
            table = (
                condition["front"] if condition is shared else compounds[condition["front"]["compound"][-4:]]
            )
            ref = tuple(table["pressure"]["SpringConstant" + i] for i in ("Min", "Max"))
            rate_key = (ref, tuple(rates.ravel()))
            if rate_key not in references:
                rest = static_rest(car, setup, table)
                references[rate_key] = dict(
                    index=len(references),
                    rest=rest,
                    alignment=_alignment(axis, rest, car),
                    roll=roll_stiffness(car.wheel_geometry, setup, rates),
                    tyre_npm=rates.tolist(),
                )
            groups.setdefault(rate_key, []).append(label)
        if not groups:
            continue
        kin = traces[key]
        width = len(kin["vp_times_s"])
        trace, curvatures[width], coverage = _motion(kin, road, car, wet, xmode_source, maintrack_spline_pts)
        for rate_key, names in groups.items():
            ref = references[rate_key]
            profile = dict(
                mass_kg=mass,
                wet=bool(wet),
                compounds=names,
                reference=ref["index"],
                vp_mass_kg=kin["used_mass_kg"],
                vp_tyre=kin["vp_tyre"],
                vp_group=kin["vp_group"],
                vp_mass_delta_kg=kin["used_mass_kg"] - mass,
                vp_mass_clamped=bool(np.float32(kin["used_mass_kg"]) != np.float32(mass)),
                vp_tyre_fallback=kin["vp_tyre"] != int(wet),
            )
            if shared and any(by_name[n] is shared for n in names):
                profile["shared_dry"] = True
            profiles.append(profile)
            batches.setdefault((width, rate_key), []).append((kin, trace, profile, coverage))
    if not profiles:
        return {}
    axles = ("front", "rear")
    limits = [setup[a].get("tyre_max_compression_m") for a in axles]
    track_widths = [car.wheel_geometry[a + "_track_m"] for a in axles]
    # Each row keeps its own motion, normal load and aero state. Only the
    # suspension constants, steering grid and convergence check are shared.
    for (width, rate_key), rows in batches.items():
        ref = references[rate_key]
        capacity = [
            None if limit is None else k * limit for pair, limit in zip(ref["tyre_npm"], limits) for k in pair
        ]
        state, model, steering = _solve_batch(rows, road, car, wing, bp, setup, axis, brakes, ref)
        shape = state.wheels_n.shape[1:]
        plate = None
        offsets = None
        if road.get("plank_surface") is not None and "plank" in setup:
            from .plank_surface import Footprint

            spec = Footprint.from_car(car, setup["plank"])
            finish = road["vp_projection_m"][width][-1]
            plate = road["plank_surface"].get(spec, finish, shape[1])
            if model is not None:
                dx, dz = model.contact_offsets(state.balance.travel_m)
                offsets = np.stack((dx, dz), axis=-1).reshape(4, *shape, 2).transpose(1, 2, 0, 3)
        for i, (kin, trace, profile, coverage) in enumerate(rows):
            moved = road["plank_surface"].shifted(spec, finish, offsets[i]) if offsets is not None else None
            profile.update(
                steering,
                **_summary(
                    state, setup, trace, i, car, wing, curvatures[width], coverage, plate=plate, shifted=moved
                ),
            )
            # Damping does not enter the static solve. Preserve distinct
            # damper rates among compounds sharing this solution.
            rows_by_compound = {name: by_name[name] for name in profile["compounds"]}
            support = tyre_capacity_summary(state.wheels_n[:, i], capacity, track_widths, rows_by_compound)
            if support is not None:
                if "assigned_section" in support:
                    _locate_sections(
                        support,
                        road["vp_projection_m"][width],
                        kin["vp_times_s"],
                        trace["speed_mps"],
                        coverage[0],
                    )
                profile["tyre_capacity"] = support
        if refine_tyre_loads and all(limit is not None for limit in capacity):
            _refined_loads(
                rows,
                state.wheels_n,
                ref,
                capacity,
                track_widths,
                by_name,
                road,
                car,
                wing,
                bp,
                setup,
                axis,
                brakes,
                xmode_source,
                maintrack_spline_pts,
            )

    from .dynamics import surface_grid_summary

    grid = road["ride_grid"]
    result = dict(
        model="quasi_static_four_wheels/1",
        ai_preset=setup["ai_preset"],
        base_mass_kg=car.base_mass_kg,
        surface=surface_grid_summary(grid),
        bank_source=grid["bank_source"],
        bank_stations=len(grid["bank_valid"]),
        missing_bank_stations=int(np.count_nonzero(~grid["bank_valid"])),
        brakes=response,
        steering="bicycle" if axis else None,
        lateral_projection=bool(axis),
        steering_limits_rad=axis.get("steering", {}) if axis else {},
        longitudinal_projection=False,
        plank_geometry=setup.get("plank"),
        tyre_max_compression_mm=[round(1000.0 * x, 4) if x is not None else None for x in limits],
        setup_height_mm=[round(1000.0 * setup[a]["ride_height_m"], 4) for a in ("front", "rear")],
        setup_udp=[setup[a]["udp"] for a in ("front", "rear")],
        references=list(references.values()),
        profiles=profiles,
    )
    if "rear_height_clamp" in setup:
        result["rear_height_clamp"] = setup["rear_height_clamp"]
    return result
