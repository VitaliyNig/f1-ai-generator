"""Generate race strategy on the physical line using native VP lookup rows."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ers_boost as Boost
from . import ers_recovery as ER
from . import strategy_data as tables
from . import tyre_conditions, side_markers, vp_times as VPT
from .wheel_loads import normal_loads


N_SAMPLES = 500
G = 9.80665
RHO_SEA_LEVEL = 1.225

# Calibrated physical powertrain & aero-drag parameters per vehicle package family:
# - `cda_m2`: effective straight-line/cornering average Cd*A (m^2)
# - `crr`: rolling resistance coefficient
# - `bsfc_kg_per_mj`: effective wheel-work to fuel mass conversion (kg / MJ) including ICE thermal efficiency & MGU-K share
# - `idle_kg_s`: overrun / base pumping fuel flow (kg/s)
# - `max_flow_kg_s`: official `Car_FuelTank_StepBurn` peak flow headroom (kg/s) without artificial pre-clipping
# - `target_kg_per_km`: nominal reference intensity (kg/km) at standard duty cycle (used only as physical sanity anchor)
FUEL_PHYSICS = {
    "f1_2025_vehicle_package": dict(
        cda_m2=1.08,
        crr=0.016,
        bsfc_kg_per_mj=0.1040,
        idle_kg_s=0.0044,
        max_flow_kg_s=0.0350,
        wet_factor=0.965,
        mix_factors=(1.000, 1.0005, 0.9995),
        db_burn_kg_km=0.3335,
    ),
    "f1_2025_world_vehicle_package": dict(
        cda_m2=1.09,
        crr=0.016,
        bsfc_kg_per_mj=0.1052,
        idle_kg_s=0.0044,
        max_flow_kg_s=0.0350,
        wet_factor=0.965,
        mix_factors=(1.000, 1.0005, 0.9995),
        db_burn_kg_km=0.3335,
    ),
    "f1_2026_vehicle_package": dict(
        cda_m2=0.84,
        crr=0.015,
        bsfc_kg_per_mj=0.0885,
        idle_kg_s=0.0018,
        max_flow_kg_s=0.0250,
        wet_factor=0.985,
        mix_factors=(1.000, 1.0002, 0.9996),
        db_burn_kg_km=0.2441,
    ),
    "f2_2024_vehicle_package": dict(
        cda_m2=1.18,
        crr=0.017,
        bsfc_kg_per_mj=0.1520,
        idle_kg_s=0.0046,
        max_flow_kg_s=0.0440,
        wet_factor=0.955,
        mix_factors=(1.000, 1.0024, 1.0033),
        db_burn_kg_km=0.4569,
    ),
    "f2_2025_vehicle_package": dict(
        cda_m2=1.18,
        crr=0.017,
        bsfc_kg_per_mj=0.1520,
        idle_kg_s=0.0046,
        max_flow_kg_s=0.0440,
        wet_factor=0.955,
        mix_factors=(1.000, 1.0024, 1.0033),
        db_burn_kg_km=0.4569,
    ),
    "f2_2026_vehicle_package": dict(
        cda_m2=1.18,
        crr=0.017,
        bsfc_kg_per_mj=0.1525,
        idle_kg_s=0.0046,
        max_flow_kg_s=0.0440,
        wet_factor=0.955,
        mix_factors=(1.000, 1.0024, 1.0033),
        db_burn_kg_km=0.4585,
    ),
}

# Fallback for an unknown package or a missing physical allocation.
TYRE_COMPOUND_MULT = {
    "Softer": 1.38,
    "Medium": 1.00,
    "Harder": 0.74,
    "Intermediate": 1.12,
    "Wet": 0.95,
}

# Effective wear per metre per unit of tyre demand. Native TTWD fits, not
# raw VCMPD WearRate values.
# Order: dry reference (C3 / F2_Soft), intermediate, wet.
_WEAR_RATES = {
    "f1_2025": (1.27e-6, 0.86e-6, 1.01e-6),
    "f1_2026": (1.45e-6, 0.91e-6, 0.73e-6),
    "f2": (1.42e-6, None, 0.81e-6),
}
_F1_COMPOUNDS = ("C1", "C2", "C3", "C4", "C5", "C6")
_F2_COMPOUNDS = ("F2_Hard", "F2_Medium", "F2_Soft", "F2_SuperSoft")


def _wear_parameters(package, relative, allocation):
    family = package.removesuffix("_vehicle_package")
    if family in ("f2_2024", "f2_2025", "f2_2026"):
        family = "f2"
    if family not in _WEAR_RATES:
        return None
    dry, inter, wet = _WEAR_RATES[family]
    if relative == "Wet":
        return wet, (0.0 if family == "f2" else 0.04)
    if relative == "Intermediate":
        return (inter, 0.03) if inter else None
    compounds = _F2_COMPOUNDS if family == "f2" else _F1_COMPOUNDS
    name = allocation.get("value")
    if name not in compounds or relative not in ("Softer", "Medium", "Harder"):
        return None
    steps = compounds.index(name) - 2
    rate = dry * (1.38**steps if steps >= 0 else 0.74**-steps)
    return rate, (-0.12 if family == "f2" else 0.04)


ALL_STRATEGY_DATASETS = (
    "f1_2025",
    "sprint_f1_2025",
    "f1_2026",
    "sprint_f1_2026",
    "f2_2024",
    "f2_2025",
    "f2_2025_sprint",
    "f2_2026",
    "f2_2026_sprint",
)


def _pkg_params(package: str) -> dict:
    if package in FUEL_PHYSICS:
        return FUEL_PHYSICS[package]
    if package.startswith("f2_"):
        return FUEL_PHYSICS["f2_2025_vehicle_package"]
    if "2026" in package:
        return FUEL_PHYSICS["f1_2026_vehicle_package"]
    return FUEL_PHYSICS["f1_2025_vehicle_package"]


def _fmt_fp32(values: np.ndarray) -> list[str]:
    arr = np.asarray(values, dtype=np.float32)
    return [f"fp32 {float(v):.9g}" for v in arr]


def _turn_sign(points):
    """Keep the original curvature magnitude. Recover only the side of each turn."""
    k = gaussian_filter1d(tables.curvature(points), 2.0, mode="wrap")
    return np.sign(k[:-1] + k[1:])


def road_from_aispline(aispline_xml_or_root, *, trn_source=None) -> dict:
    """Extract 5 m resampled 3D grade and unsigned horizontal curvature `k` along `main` racing line."""
    from . import dynamics as VD

    root = aispline_xml_or_root
    # Same two native axes as ai_multiclass_brakes_vp.vp_main_stations.
    # The offset polyline used for grade below is not a third VP domain.
    center_pts, center_length = VPT.resample(VPT.racing_line(root), True)
    centers = len(center_pts)
    grid = VD.sample_track_grid_5m(root, trn_source=trn_source, with_heading=True)
    physical = len(grid["stations_m"])
    # Main omits the span after the last centre lookup. When the alternate
    # width is requested its last lookup is rescaled to the finish instead.
    if "gate_stations_m" in grid:
        from .synthesis import vp_main_stations

        projection = {n: vp_main_stations(root, grid, n) for n in {centers, physical}}
        tail = float(grid["length_m"] - projection[centers][-1])
    else:
        projection = {}
        tail = float(center_length - (centers - 1) * VPT.STEP)
    axes = dict(
        vp_main_counts=(centers, physical), vp_main_tail_m=tail, ride_grid=grid, vp_projection_m=projection
    )
    # Only the VP controller needs the radius interpolation and its
    # private tangent axis. The ride model uses the public heading arrays.
    grid.pop("_vp_heading", None)
    grid.pop("_vp_radius", None)
    terrain = grid.pop("_trn_source", None)
    curve = grid.pop("_ride_curve", None)
    if terrain is not None and curve is not None:
        from .plank_surface import sampler

        surface = sampler(terrain, grid, curve)
        if surface is not None:
            axes["plank_surface"] = surface
    gates = {int(g.get("id")): g for g in root.find("gates").findall("gate")}
    links = {int(l.get("id")): l for l in root.find("links").findall("link")}
    main = next(r for r in root.find("routes").findall("route") if r.get("type") == "track")
    ids = [
        int(links[i].get("to_gate")) for i in range(int(main.get("from_link")), int(main.get("to_link")) + 1)
    ]
    rl_pts = []
    for gid in ids:
        g = gates[gid]
        pos = np.array([float(g.find("position").get(c)) for c in "xyz"], dtype=float)
        nrm = np.array([float(g.find("normal").get(c)) for c in "xyz"], dtype=float)
        wps = g.find("waypoints")
        off = 0.0
        if wps is not None:
            rl = next((w for w in wps if w.get("type") == "racing_line"), None)
            if rl is not None:
                off = float(rl.get("length", "0"))
        rl_pts.append(pos + nrm * off)
    points, length = VPT.resample(np.asarray(rl_pts, dtype=float), True)
    n = len(points) - 1
    ds = np.full(n, VPT.STEP, dtype=float)
    ds[-1] = max(length - (n - 1) * VPT.STEP, 1e-3)
    height = gaussian_filter1d(0.5 * (points[:-1, 1] + points[1:, 1]), 1.5, mode="wrap")
    slope = np.clip((np.roll(height, -1) - height) / ds, -0.45, 0.45)
    k = tables.kappa(points, True)
    return dict(
        grade=slope, k=0.5 * (k[:-1] + k[1:]), turn_sign=_turn_sign(points), length_m=float(length), **axes
    )


def _side_markers(aispline_xml_or_root):
    root = (
        ET.parse(aispline_xml_or_root).getroot()
        if isinstance(aispline_xml_or_root, (str, Path))
        else aispline_xml_or_root
    )
    return side_markers.compile_channels(root, *side_markers.graph(root))


def count_ch0_corners(aispline_xml_or_root) -> int:
    """Number of distinct addressable Main markers. Not an upper bound on corner_id."""
    return len(_side_markers(aispline_xml_or_root).main_ids)


def _reference_times(vp_entries, mass_kg: float, *, tyre_cat: int = 0):
    """Select dry (`tyre_cat=0`) or wet (`tyre_cat=1`) reference VP trace interpolated across mass."""
    if tyre_cat <= 0:
        return tables.select_times(vp_entries, mass_kg)
    selected = [
        (h, t) for h, t in vp_entries if h[0] == 1 and h[4] == 0 and h[3] == 0 and abs(h[2] - 1.0) < 1e-6
    ]
    if not selected:
        return tables.select_times(vp_entries, mass_kg)
    max_eff = max(h[1] for h, _ in selected)
    by_eff = [(h, t) for h, t in selected if abs(h[1] - max_eff) < 1e-6]
    max_grip = max(h[6] for h, _ in by_eff)
    anchors = {h[5]: (h, t) for h, t in by_eff if abs(h[6] - max_grip) < 1e-6}
    if not anchors:
        return tables.select_times(vp_entries, mass_kg)
    masses = np.array(sorted(anchors))
    clamped = float(np.clip(mass_kg, masses[0], masses[-1]))
    lo = masses[masses <= clamped][-1]
    hi = masses[masses >= clamped][0]
    h0, t0 = anchors[lo]
    h1, t1 = anchors[hi]
    weight = 0.0 if hi == lo else (clamped - lo) / (hi - lo)
    t = t0 * (1.0 - weight) + t1 * weight
    return t, dict(requested_mass=mass_kg, used_mass=clamped, headers=[h0, h1], weight=float(weight))


def _select_times_for_tyre(vp_entries, mass_kg: float, *, tyre_cat: int = 0, vp_group: int = 0):
    """Keep the reference trace's efficiency, difficulty, grip and both mass anchors.

    A sparse VP group can be used only when both of the corresponding rows
    exist. Never interpolate between groups or borrow a higher engine setting.
    """
    times, selection = _reference_times(vp_entries, mass_kg, tyre_cat=tyre_cat)
    if vp_group:
        wanted = [(tyre_cat, *h[1:4], vp_group, *h[5:]) for h in selection["headers"]]
        anchors = {tuple(h): t for h, t in vp_entries if h[0] == tyre_cat and h[4] == vp_group}
        if all(h in anchors for h in wanted):
            weight = selection["weight"]
            lo, hi = (anchors[h] for h in wanted)
            times = lo * (1.0 - weight) + hi * weight
            selection = dict(selection, headers=wanted)
    return times, selection


def _time_axis(times):
    """Reject broken Main intervals before a smoothing window can hide them."""
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0.0):
        raise ValueError("VP Main times must be finite and strictly increasing")
    return t


def _kinematics_500(vp_entries, road: dict, mass_kg: float, *, tyre_cat: int = 0, vp_group: int = 0):
    """Sample 500-point lap kinematics `(s_edges, dt, v_mid, acc_mid, grade_mid, k_mid)` from `VPTimes`."""
    if "vp_main_counts" in road:
        centers, physical = road["vp_main_counts"]
        widths = {len(t) for _, t in vp_entries}
        if len(widths) != 1 or not widths.issubset({centers, physical}):
            raise ValueError(
                f"Incompatible VP Main width for strategy: {sorted(widths)}. "
                f"Expected one 5 m grid of {centers} gate-centre or {physical} QSS samples. "
                "Regenerate VP times for the target AISpline before computing strategy."
            )
    times, selection = _select_times_for_tyre(vp_entries, mass_kg, tyre_cat=tyre_cat, vp_group=vp_group)
    t = _time_axis(times)
    s = np.arange(len(t), dtype=float) * 5.0
    edges = np.linspace(0.0, s[-1], N_SAMPLES)
    mids = 0.5 * (edges[:-1] + edges[1:])
    ds = np.diff(edges)
    te = np.interp(edges, s, t)
    dt = np.maximum(np.diff(te), 1e-4)
    if "vp_main_counts" in road:
        tail = road.get("vp_main_tail_m", 0.0) if len(t) == centers else 0.0
    else:
        gap = float(road.get("length_m", s[-1])) - s[-1]
        tail = gap if 0.0 <= gap <= VPT.STEP else 0.0
    period = s[-1] + tail
    at = 0.5 * (s[:-1] + s[1:])
    raw = VPT.STEP / np.maximum(np.diff(t), 1e-4)
    if len(raw) >= 4:
        # A timing seam can produce a single extreme edge speed. Use the
        # same broad acceleration envelope as tyre wear. Check each edge
        # against its own interior neighbour before touching either sample.
        edge_acc = (raw[[1, -1]] ** 2 - raw[[0, -2]] ** 2) / (2.0 * VPT.STEP)
        bad = (edge_acc < -6.5 * G) | (edge_acc > 4.0 * G)
        if np.any(bad):
            ids = np.array([0, -1])[bad]
            raw[ids] = np.interp(at[ids], at[1:-1], raw[1:-1], period=period)
    v_seg = gaussian_filter1d(raw, 1.5, mode="wrap")
    # Include the missing span only for interpolation across the seam.
    # The recorded time, 5 m lookup spacing and 499 integration steps stay
    # intact. Integrating m*a*v*dt recovers the endpoint kinetic energy.
    v_edges = np.clip(np.interp(edges, at, v_seg, period=period), 5.0, 115.0)
    v_mid = np.clip(np.interp(mids, at, v_seg, period=period), 5.0, 115.0)
    acc_mid = np.diff(0.5 * v_edges**2) / (v_mid * dt)
    frac = mids / max(s[-1], 1.0)
    u_road = (np.arange(len(road["grade"]), dtype=float) + 0.5) / len(road["grade"])
    grade_mid = np.interp(frac, u_road, road["grade"])
    u_k = (np.arange(len(road["k"]), dtype=float) + 0.5) / len(road["k"])
    k_mid = np.maximum(0.0, np.interp(frac, u_k, road["k"]))
    turn = np.sign(np.interp(frac, u_k, road["turn_sign"])) if "turn_sign" in road else None
    return dict(
        edges=edges,
        mids=mids,
        ds=ds,
        dt=dt,
        v=v_mid,
        v_edges=v_edges,
        acc=acc_mid,
        grade=grade_mid,
        k=k_mid,
        turn_sign=turn,
        vp_times_s=t,
        length_m=float(s[-1]),
        lap_time_s=float(t[-1]),
        used_mass_kg=float(selection["used_mass"]),
        vp_tyre=int(selection["headers"][0][0]),
        vp_group=int(selection["headers"][0][4]),
        engine_efficiency=float(selection["headers"][0][1]),
    )


# Empirical share of positive wheel work attributed to the ICE before
# drivetrain losses and the per-gear power ceiling. This is not a VTF field.
# Fixed fallbacks for profiles without a VTF ceiling (revision 36).
_F1_2025_ICE_SHARE = 0.82
_F1_2026_ICE_SHARE = 0.73


def _fuel_work_share(package, kin, power_w, ceiling_w, fallback, mass=730.0):
    """Estimate the ICE fraction at medium wings and unit density (VP balance study)."""
    if package not in ("f1_2025_vehicle_package", "f1_2026_vehicle_package"):
        return fallback
    dt = kin["dt"]
    work_per_m = float(np.dot(power_w, dt)) / kin["length_m"]
    slow = float(np.dot(np.clip((50.0 - kin["v"]) / 10.0, 0.0, 1.0), dt) / dt.sum())
    # The native fuel mass coordinate, including light rows clamped by VP.
    mass_delta = float(np.clip(mass - 730.0, -200.0, 200.0))
    if package == "f1_2025_vehicle_package":
        # Smooth the VTF crossing to avoid a whole interval switching sides
        # on a small change in acceleration. Cut-off intervals have no ICE.
        band = np.maximum(0.03 * ceiling_w, 1.0)
        load = np.clip(0.5 + (power_w - ceiling_w) / (2 * band), 0.0, 1.0)
        duty = float(np.dot(np.where(ceiling_w > 0.0, load, 0.0), dt) / dt.sum())
        # A long slow sector reduces the time available for high power.
        # Normalize to the reference 22% slow fraction, with bounded gain.
        duty *= 0.78 / max(0.5, 1.0 - slow)
        sustained = np.clip((duty - 0.25) / 0.15, 0.0, 1.0)
        share = (
            0.815
            - 0.063 * sustained
            - 0.000048 * (work_per_m - 6600.0)
            - 0.084 * (slow - 0.22)
            + 0.000075 * mass_delta
        )
        return float(np.clip(share, 0.67, 0.86))
    # In 2026 demand above the ICE ceiling is less discriminating. Include
    # time in slow sections, tapering the weight between 40 and 50 m/s.
    share = (
        0.715
        - 0.000088 * (work_per_m - 6000.0)
        - 0.015 * (kin["vp_tyre"] == 1)
        - 0.18 * (slow - 0.22)
        + 0.00010 * mass_delta
    )
    return float(np.clip(share, 0.58, 0.82))


def _vp_wing_activation(kin, prof, t_cat, xmode_source, maintrack_spline_pts):
    """Effective wing fractions and drag multiplier for one sampled VP trace."""
    from . import synthesis as MBV
    from . import dynamics as VD

    front = rear = 0.0
    drs = MBV.vp_drs_mode(prof, kin.get("vp_tyre", t_cat), kin["vp_group"]) != "closed"
    if not t_cat and (prof.supports_xmode or drs):
        source = xmode_source
        if source is None:
            source = (0.35 if drs else 1.0) * (kin["k"] < 1.0 / 450.0)
        front, rear = VD.build_aero_activation_map(
            kin["mids"],
            kin["length_m"],
            prof,
            xmode_map=source,
            kappa_h=kin["k"],
            maintrack_spline_pts=maintrack_spline_pts,
        )
        active = kin["acc"] + G * kin["grade"] > -0.8
        front, rear = front * active, rear * active
    return MBV.vp_aero_response(prof, t_cat, kin["vp_group"], front, rear)


def _vp_drag_force(kin, prof, t_cat, downforce_level, barometric_pressure, xmode_source, maintrack_spline_pts):
    """Drag in N for the selected VP group and tyre, including wing activation."""
    from . import synthesis as MBV

    aero_bp = MBV.vp_pressure(prof, barometric_pressure)
    front, rear, drag_factor = _vp_wing_activation(kin, prof, t_cat, xmode_source, maintrack_spline_pts)
    _, cd = prof.aero_coefficients(downforce_level, front_open=front, rear_open=rear)
    return (prof.q_drag * aero_bp * drag_factor) * np.asarray(cd) * kin["v"] ** 2


def _fuel_wheel_demand(
    kin, prof, mass, tyre, power, ceiling, non_aero, drag, bp, xmode_source, maintrack_spline_pts, fallback
):
    """Return reference share and positive wheel watts attributable to the ICE.

    Varying wing or pressure must not reclassify the lap's power duty. Use
    identical VP kinematics and wing activation for the reference and actual
    loads. Split the drag change into setup and air-density contributions.
    """
    from . import synthesis as MBV

    reference = _vp_drag_force(kin, prof, tyre, "medium", 1.0, xmode_source, maintrack_spline_pts)
    nominal = (non_aero + reference) * kin["v"]
    share = _fuel_work_share(prof.package, kin, np.maximum(nominal, 0.0), ceiling, fallback, mass)
    sea = drag / MBV.vp_pressure(prof, bp)
    # Empirical fractions of each change carried by the combustion engine.
    delta = (0.75 * (sea - reference) + 0.25 * (drag - sea)) * kin["v"]
    return share, np.minimum(power, share * np.maximum(nominal + delta, 0.0))


def synthesize_fuel_burn_granular(
    template_doc: dict,
    vp_entries: list,
    road: dict,
    *,
    track_code: str,
    car: str,
    package: str,
    barometric_pressure: float = 1.0,
    downforce_level: str = "medium",
    centreline_length_m: float | None = None,
    car_profile=None,
    game_dir: Path | str | None = None,
    xmode_source=None,
    maintrack_spline_pts=None,
    preserve_metadata: bool = True,
) -> tuple[dict, dict]:
    """Synthesize `FuelBurnGran` (`.fuel_burn_granular`) directly from 3D QSS + VTF `Car_FuelTank_StepBurn`."""
    params = _pkg_params(package)
    bp = float(np.clip(barometric_pressure, 0.5, 1.2))
    rho = RHO_SEA_LEVEL * bp
    prof = car_profile
    if prof is None:
        raise ValueError("An explicit VTF profile is required for strategy")
    out = copy.deepcopy(template_doc)
    root_key = next(iter(out.keys()))
    body = out[root_key]
    if not preserve_metadata:
        body["track"] = f"stri {track_code}"
        body["car"] = f"stri {car}"

    # Estimate wheel work using the same effective aerodynamic response as VP
    # Main. Preserve physical pressure for the non-VTF fallback and fuel model.
    use_vp_aero = prof is not None and hasattr(prof, "aero_coefficients")
    is_f2 = package.startswith("f2_")
    is_2026 = "2026" in package and not is_f2
    # Positive tractive work includes acceleration paid for by recovered energy.
    # A net-neutral battery over a lap still reduces the ICE work on acceleration.
    if package == "f1_2025_vehicle_package":
        ice_share = _F1_2025_ICE_SHARE
    elif package == "f1_2026_vehicle_package":
        ice_share = _F1_2026_ICE_SHARE
    else:
        ice_share = 1.00 if is_f2 else (0.78 if is_2026 else 0.98)
    eta_crank = 0.78 if is_f2 else 0.80

    kin_cache: dict[tuple[int, float], dict] = {}
    raw_rows: list[tuple[dict, np.ndarray]] = []
    for row in body["fuel_mix_list"]:
        compound = int(tables.number(row["compound"]))
        mix = int(tables.number(row["fuel_mix_type"]))
        mass = float(tables.number(row["mass_modifier"]))
        t_cat = 1 if compound > 0 else 0
        m_key = (t_cat, round(mass, 3))
        if m_key not in kin_cache:
            kin_cache[m_key] = _kinematics_500(vp_entries, road, mass, tyre_cat=t_cat)
        kin = kin_cache[m_key]

        v = kin["v"]
        dt = kin["dt"]
        effort = kin["acc"] + G * kin["grade"]
        if use_vp_aero:
            if "aero_drag_n" not in kin:
                kin["aero_drag_n"] = _vp_drag_force(
                    kin, prof, t_cat, downforce_level, bp, xmode_source, maintrack_spline_pts
                )
            f_aero = kin["aero_drag_n"]
        else:
            f_aero = 0.5 * rho * params["cda_m2"] * (v**2)
        f_roll = mass * G * params["crr"] * np.sqrt(np.maximum(1.0 - kin["grade"] ** 2, 0.5))
        # Cornering tyre lateral-slip induced drag (`F_y * sin(alpha_slip)`)
        f_scrub = mass * np.minimum((v**2) * kin["k"], 5.5 * G) * 0.055
        f_iner = mass * effort
        f_wheel = f_iner + f_aero + f_roll + f_scrub

        # Positive tractive mechanical power (W)
        p_pos_w = np.maximum(0.0, f_wheel * v)
        # Overrun fuel cut during heavy braking (`effort < -2.5 m/s^2`)
        throttle_gate = np.clip((effort + 3.5) / 3.0, 0.50, 1.0)
        idle_flow = params["idle_kg_s"] * throttle_gate
        if prof is not None and hasattr(prof, "fuel_flow_rate_kg_s"):
            # The fuel table has no ERS mode axis. Limit ICE work by the same
            # shaft power as the selected VP row, including throttle cut.
            if prof.limiter_rotation_rate is not None:
                if "ice_ceiling" not in kin:
                    kin["ice_ceiling"] = prof.ice_power_w(v, engine_efficiency=kin["engine_efficiency"])
                    if use_vp_aero and package in ("f1_2025_vehicle_package", "f1_2026_vehicle_package"):
                        kin["work_share"], kin["ice_wheel_demand"] = _fuel_wheel_demand(
                            kin,
                            prof,
                            mass,
                            t_cat,
                            p_pos_w,
                            kin["ice_ceiling"],
                            f_iner + f_roll + f_scrub,
                            f_aero,
                            bp,
                            xmode_source,
                            maintrack_spline_pts,
                            ice_share,
                        )
                ceiling = kin["ice_ceiling"]
            else:
                ceiling = prof.peak_ice_power_w * 1.10
            wheel_ice = kin["ice_wheel_demand"] if "ice_wheel_demand" in kin else p_pos_w * ice_share
            p_ice_w = np.minimum(wheel_ice / eta_crank, ceiling)
            burn_tractive = prof.fuel_flow_rate_kg_s(v, p_ice_w, fuel_mix="Standard")
            flow_kg_s = np.where(p_pos_w > 1e3, np.maximum(burn_tractive, idle_flow), idle_flow)
        else:
            flow_kg_s = idle_flow + params["bsfc_kg_per_mj"] * (p_pos_w * 1e-6)
        flow_kg_s = np.clip(flow_kg_s, 0.0004, params["max_flow_kg_s"])

        comp_mult = params["wet_factor"] if compound > 0 else 1.0
        mix_factors = params["mix_factors"]
        mix_mult = mix_factors[mix] if 0 <= mix < len(mix_factors) else 1.0
        dm = flow_kg_s * dt * comp_mult * mix_mult
        raw_rows.append((row, dm))

    # Keep physical sensitivity across mass, bp, downForceLevel, compound, and mix intact;
    # apply at most a single wide emergency track-level scale if the median row falls far outside FIA sanity bounds.
    ref_kin = kin_cache.get(
        (0, round(float(tables.number(body["fuel_mix_list"][0]["mass_modifier"])), 3))
    ) or next(iter(kin_cache.values()))
    km = max(float(centreline_length_m or 0.0), ref_kin["length_m"], 100.0) * 1e-3
    raw_totals = [float(np.sum(dm)) for _, dm in raw_rows]
    med_raw = float(np.median(raw_totals)) if raw_totals else 0.0
    nom_kg_km = params["db_burn_kg_km"] * (0.985 if package.startswith("f1_") else 1.038)
    lo_kg_km, hi_kg_km = nom_kg_km * 0.75, nom_kg_km * 1.25
    med_kg_km = med_raw / km if km > 0 else nom_kg_km
    uniform_scale = 1.0
    if med_raw > 0.0 and med_kg_km < lo_kg_km:
        uniform_scale = (lo_kg_km * km) / med_raw
    elif med_raw > 0.0 and med_kg_km > hi_kg_km:
        uniform_scale = (hi_kg_km * km) / med_raw

    row_totals = []
    for row, dm in raw_rows:
        dm_scaled = np.maximum(dm * uniform_scale, 0.0)
        cumulative = np.r_[0.0, np.cumsum(dm_scaled)]
        row["fuel_burn_samples"] = _fmt_fp32(cumulative)
        row_totals.append(float(cumulative[-1]))

    tables.validate(out, "fuel")
    if preserve_metadata:
        tables.contract(template_doc, out, "fuel")
    length_m = ref_kin["length_m"] if ref_kin else 5000.0
    lap_time_s = ref_kin["lap_time_s"] if ref_kin else 90.0
    median_kg = float(np.median(row_totals)) if row_totals else 0.0
    return out, dict(
        package=package,
        car=car,
        downforce_level=downforce_level,
        vtf_bsfc_used=bool(prof is not None and hasattr(prof, "fuel_flow_rate_kg_s")),
        ice_work_shares=[
            dict(tyre=t, mass_kg=m, share=round(k["work_share"], 6))
            for (t, m), k in kin_cache.items()
            if "work_share" in k
        ],
        uniform_track_scale=round(uniform_scale, 5),
        rows=len(row_totals),
        median_lap_fuel_kg=round(median_kg, 5),
        kg_per_km=round(median_kg / max(length_m * 1e-3, 0.1), 5),
        covered_length_m=round(length_m, 2),
        lap_time_s=round(lap_time_s, 4),
    )


def _ers_wheel_demand(
    kin, prof, t_cat, mass, downforce_level, barometric_pressure, xmode_source, maintrack_spline_pts
):
    """Estimate wheel demand from VP, including the work of holding speed."""
    if prof is None or not prof.has_ers or not hasattr(prof, "aero_coefficients"):
        return None
    drag = _vp_drag_force(
        kin, prof, t_cat, downforce_level, barometric_pressure, xmode_source, maintrack_spline_pts
    )
    roll = _pkg_params(prof.package)["crr"] * G
    force = mass * (kin["acc"] + G * kin["grade"] + roll) + drag
    wheel_w = force * kin["v"]
    # Duty factors, not additional electrical power. The VTF request and
    # both lap budgets still constrain the signed shaft power after fitting.
    traction = np.clip(wheel_w / max(prof.peak_ice_power_w, 1.0), 0.0, 1.0)
    braking = np.clip(-force / (mass * G), 0.0, 1.0)
    # TEUG integrates source-side joules. Recover the electrical equivalent of
    # positive shaft demand only for an explicitly loss-adjusted profile.
    drive_limit = np.maximum(wheel_w, 0.0) / max(prof.eta_trans, 1e-6)
    drive_limit /= prof.traction_ers_factor
    regen_limit = np.maximum(-wheel_w, 0.0) * prof.eta_trans
    return traction, braking, drive_limit, regen_limit


def _hotlap_2026_target_j(mass, base_mass, compound, speed_mps):
    """Empirical energy target for the ERS row, before VTF and budget limits.

    The light ERS anchor can lie outside the VP mass range. Preserve the ERS
    coordinate here. Bound the extension on either side of the VTF base mass.
    """
    delta_kg = min(110.0, max(-200.0, mass - base_mass))
    if compound == 0:
        return min(2_950_000.0, 2_800_000.0 + 3000.0 * delta_kg)
    pace = min(10.0, max(-10.0, speed_mps - 62.0))
    # A full endpoint correction overstates deployment earlier in the wet
    # lap. Blend the estimate with the original 0.64 MJ wet target.
    wet = (900_000.0 if compound == 1 else 650_000.0) + 3000.0 * delta_kg + 80_000.0 * pace
    return 0.5 * (640_000.0 + wet)


def _balance_ers_work(
    curve, dt, p_k, p_h, drive_cap, brake_cap, *, deploy_limit, harvest_limit, window, brake_first
):
    """Spend and recover equal additional battery work in adjacent phases.

    The endpoint fit can cancel much of the available braking recovery. Pair
    each braking phase with only one traction phase. Do not cross the timing
    line or rely on clipped samples to supply energy. All units are J and W.
    """
    available = min(
        deploy_limit - np.dot(np.maximum(p_k, 0.0), dt), harvest_limit - np.dot(np.maximum(-p_k, 0.0), dt)
    )
    if available <= 0.0:
        return p_k
    free = np.abs(np.diff(curve) - (p_k + p_h) * dt) < 1e-4
    drive = np.where(free & (p_k >= 0.0), np.maximum(drive_cap - p_k, 0.0) * dt, 0.0)
    brake = np.where(free & (p_k <= 0.0), np.maximum(brake_cap + p_k, 0.0) * dt, 0.0)
    if not np.any(drive) or not np.any(brake):
        return p_k

    first = brake_cap > 0.0 if brake_first else brake_cap <= 0.0
    starts = np.r_[0, np.flatnonzero(~first[:-1] & first[1:]) + 1]
    ids = np.cumsum(np.r_[False, ~first[:-1] & first[1:]])
    give = np.add.reduceat(drive, starts)
    take = np.add.reduceat(brake, starts)
    matched = np.minimum(give, take)
    if not np.any(matched):
        return p_k
    change = drive * (matched / np.maximum(give, 1e-12))[ids] - brake * (matched / np.maximum(take, 1e-12))[ids]
    # One scale per pair. Respect the storage window at every intermediate
    # sample, including the samples between the two available power peaks.
    prefix = np.cumsum(change)
    room = np.where(prefix > 0.0, window[1] - curve[1:], curve[1:] - window[0])
    scale = np.ones_like(prefix)
    active = np.abs(prefix) > 1e-6
    scale[active] = np.where(free[active], room[active] / np.abs(prefix[active]), 0.0)
    factor = np.minimum(1.0, np.minimum.reduceat(scale, starts))
    used = float(np.dot(factor, matched))
    if used <= 0.0:
        return p_k
    change *= factor[ids] * min(1.0, available / used)
    return p_k + change / dt


def synthesize_ers_use_granular(
    template_doc: dict,
    vp_entries: list,
    road: dict,
    *,
    track_code: str,
    car: str,
    package: str,
    car_profile=None,
    game_dir: Path | str | None = None,
    track_ers=None,
    xmode_source=None,
    maintrack_spline_pts=None,
    downforce_level: str = "medium",
    barometric_pressure: float = 1.0,
    preserve_metadata: bool = True,
) -> tuple[dict, dict]:
    """Synthesize `ERSUseGran` (`.ers_use_granular`) signed net battery energy (`J`) from 3D QSS + VTF ERS limits.

    Verified native convention (`bahrain` 2025/2026):
      - `+dE` (`+W`) = battery energy deployed / used; `-dE` (`-W`) = energy harvested / recharged.
      - Native VTF `ers_mode_type` IDs: `0=None`, `1=Medium`, `2=Overtake`, `3=Hotlap`.
    """
    out = copy.deepcopy(template_doc)
    root_key = next(iter(out.keys()))
    body = out[root_key]
    if not preserve_metadata:
        body["track"] = f"stri {track_code}"
        body["car"] = f"stri {car}"

    is_2026 = "2026" in package
    prof = car_profile
    if prof is None:
        raise ValueError("An explicit VTF profile is required for strategy")
    if prof is not None:
        from . import dynamics as VD

        prof = prof.for_track(track_code, track_ers)
    ers_c = (prof.ers_common if prof is not None and getattr(prof, "ers_common", None) else {}) or {}

    # Battery window in Joules (verified official bounds: -3.60 MJ harvest .. +3.00 MJ deploy)
    e_min_j, e_max_j = -3_600_000.0, 3_000_000.0
    max_deploy_w = float(ers_c.get("MaxDeployPower", 350_000.0 if is_2026 else 126_300.0))
    max_derate_w = abs(float(ers_c.get("MaxDeratePower", -250_000.0 if is_2026 else -max_deploy_w)))
    deploy_limit_j = float(ers_c.get("DeployLimitMGUK", 13_000_000.0 if is_2026 else 4_000_000.0))
    # A mode ID alone does not identify a qualifying session.
    harvest_limit_j = (
        ER.harvest_limit_j(prof) if "HarvestLimitMGUK" in ers_c else 8_500_000.0 if is_2026 else 2_000_000.0
    )
    mguk_eff = float(ers_c.get("EnergyHarvestEfficencyMGUK", 1.0 if is_2026 else 0.95))
    mguh_eff = float(ers_c.get("EnergyHarvestEfficencyMGUH", 0.0 if is_2026 else 0.95))
    exh_coeff = float(ers_c.get("ExhaustPowerCoefficient", 0.0 if is_2026 else 16.8))
    max_harvest_w = (
        min(max_derate_w, max_deploy_w * max(mguk_eff, 0.85)) if is_2026 else max_deploy_w * max(mguk_eff, 0.85)
    )
    # 2025 recovers continuous MGU-H exhaust power on full throttle; 2026 has MGU-H = 0
    mguh_full_throttle_w = (
        min(110_000.0, exh_coeff * 1200.0 * 3.8 * mguh_eff) if (not is_2026 and mguh_eff > 0.0) else 0.0
    )

    derate_med_v = 75.0 if is_2026 else 85.0
    derate_ov_v = 100.0 if is_2026 else 85.0
    if prof is not None:
        if prof.ers_modes.get(1, {}).get("derate_start_speed"):
            derate_med_v = float(prof.ers_modes[1]["derate_start_speed"])
        if prof.ers_modes.get(2, {}).get("derate_start_speed"):
            derate_ov_v = float(prof.ers_modes[2]["derate_start_speed"])

    # Mode nominal deploy ratios from VTF (2026: Medium=0.5714, Overtake=1.0, Hotlap=0.8571)
    def _mode_peak_w(mode_idx: int, default_w: float) -> float:
        if prof is None or mode_idx not in prof.ers_modes:
            return default_w
        mrow = prof.ers_modes[mode_idx]
        ngp = mrow.get("nominal_gear_power_w")
        if ngp:
            vals = [float(val) for val in ngp if float(val) > 0.0]
            if vals:
                return max(vals)
        return float(mrow.get("max_power_w", default_w))

    med_default_w = 200_000.0 if is_2026 else 0.70 * max_deploy_w
    hot_default_w = 300_000.0 if is_2026 else 0.96 * max_deploy_w
    med_frac = _mode_peak_w(1, med_default_w) / max(max_deploy_w, 1.0)
    hot_frac = _mode_peak_w(3, hot_default_w) / max(max_deploy_w, 1.0)

    # Empirical correspondence used when synthesizing F1 VP. These are native
    # PKG/VTF mode IDs. None and 2025 Overtake have no distinct VP family.
    calibrated_f1 = package in ("f1_2025_vehicle_package", "f1_2026_vehicle_package")
    vp_groups = {1: 0, 3: 1} if calibrated_f1 else {}
    if package == "f1_2026_vehicle_package":
        vp_groups[2] = 2
    vp_usage = {}
    kin_cache: dict[tuple[int, float, int], dict] = {}
    occurrence_seen: dict[tuple[int, int, float], int] = {}
    endpoints_mj = []

    for row in body["ers_mode_list"]:
        compound = int(tables.number(row["compound"]))
        mode = int(tables.number(row["ers_mode_type"]))
        if mode not in (0, 1, 2, 3):
            raise ValueError(f"Unsupported native ERS mode {mode}")
        mass = float(tables.number(row["mass_modifier"]))
        t_cat = 1 if compound > 0 else 0
        group = vp_groups.get(mode)
        m_key = (t_cat, round(mass, 3), group or 0)
        occ_key = (mode, compound, m_key[1])
        occ = occurrence_seen.get(occ_key, 0)
        occurrence_seen[occ_key] = occ + 1

        if m_key not in kin_cache:
            kin_cache[m_key] = _kinematics_500(vp_entries, road, mass, tyre_cat=t_cat, vp_group=group or 0)
        kin = kin_cache[m_key]
        usage = vp_usage.setdefault(
            str(mode), dict(requested_group=group, used_groups={}, tyre_fallback=0, mass_clamped=0)
        )
        used = str(kin["vp_group"])
        usage["used_groups"][used] = usage["used_groups"].get(used, 0) + 1
        usage["tyre_fallback"] += int(kin["vp_tyre"] != t_cat)
        usage["mass_clamped"] += int(abs(kin["used_mass_kg"] - mass) > 1e-4)
        v = kin["v"]
        dt = kin["dt"]
        effort = kin["acc"] + G * kin["grade"]

        # Instantaneous signed battery power (+W = deploy from ES, -W = harvest into ES).
        # Separate MGU-K (subject to HarvestLimitMGUK) from uncapped 2025 MGU-H exhaust recovery.
        traction = np.clip((effort + 0.5) / 6.5, 0.0, 1.0) * np.clip((v - 28.0) / 42.0, 0.0, 1.0)
        braking = np.clip((-effort - 1.5) / 14.0, 0.0, 1.0)
        mguh_harv = mguh_full_throttle_w * traction

        demand = None
        # A separate HotLap evaluation showed a consistent gain only for
        # 2025. None and Medium keep their original recovery policy.
        if (mode == 2 and calibrated_f1) or (mode == 3 and package == "f1_2025_vehicle_package"):
            if "wheel_demand" not in kin:
                kin["wheel_demand"] = _ers_wheel_demand(
                    kin,
                    prof,
                    t_cat,
                    mass,
                    downforce_level,
                    barometric_pressure,
                    xmode_source,
                    maintrack_spline_pts,
                )
            demand = kin["wheel_demand"]
            if demand is not None:
                traction, braking, drive_limit, regen_limit = demand

        if mode == 0:
            p_mguh_w = -0.85 * mguh_harv
            target_j = -3_600_000.0
            mode_deploy_cap = 0.0
        elif mode == 1:
            p_mguh_w = -0.65 * mguh_harv
            if compound > 0:
                target_j = -1_340_000.0 if is_2026 else -530_000.0
            else:
                target_j = -387_000.0 if is_2026 else -43_000.0
            mode_deploy_cap = max_deploy_w * med_frac
        elif mode == 2:
            p_mguh_w = -0.35 * mguh_harv
            target_j = 3_000_000.0
            mode_deploy_cap = max_deploy_w
        else:
            p_mguh_w = -0.45 * mguh_harv
            if (
                package == "f1_2026_vehicle_package"
                and prof is not None
                and getattr(prof, "base_mass_kg", 0.0) > 0
                and compound in (0, 1, 2)
            ):
                target_j = _hotlap_2026_target_j(
                    mass, prof.base_mass_kg, compound, kin["length_m"] / float(dt.sum())
                )
            elif compound > 0:
                target_j = 640_000.0
            else:
                target_j = 2_078_000.0 if is_2026 else 1_229_000.0
            mode_deploy_cap = max_deploy_w * hot_frac

        # Match the VP envelope before and after the endpoint fit. These
        # are gross K limits; the signed net trace also includes MGU-H.
        braking_share = (0.95, 0.88, 0.72, 0.82)[mode]
        if mode and prof is not None and prof.has_ers:
            if "partial" not in kin:
                partial = False
                if prof.supports_xmode and xmode_source is not None and not t_cat:
                    fw, rw = VD.build_aero_activation_map(
                        kin["mids"],
                        kin["length_m"],
                        prof,
                        xmode_map=xmode_source,
                        kappa_h=kin["k"],
                        maintrack_spline_pts=maintrack_spline_pts,
                    )
                    partial = (fw > 0.5) & (rw < 0.5)
                kin["partial"] = partial
            request = VD.ers_source_request(prof, v, dt, mode, partial_xmode=kin["partial"])
            upper_w = np.where(traction > 0.0, np.maximum(request, 0.0), 0.0)
            p_mguk_w = np.where(request < 0.0, request, request * traction)
        else:
            # Mode 0 has no deploy. Keep the empirical recovery estimate here
            # and the legacy deploy approximation for profiles without ERS data.
            threshold = derate_ov_v if mode == 2 else derate_med_v
            clip = np.clip((v - threshold) / 18.0, 0.0, 1.0)
            taper = (0.0, 0.55, 0.20, 0.45)[mode]
            recovery = (0.45, 0.25, 0.0, 0.15)[mode]
            upper_w = mode_deploy_cap
            p_mguk_w = mode_deploy_cap * traction * (1.0 - taper * clip) - max_harvest_w * recovery * clip
        p_mguk_w -= max_harvest_w * braking_share * braking
        if compound > 0:
            # Wet/Intermediate: lower traction deploy duty, stronger regen share
            p_mguk_w = np.where(p_mguk_w > 0.0, p_mguk_w * 0.80, p_mguk_w * 1.05)
            p_mguh_w = p_mguh_w * 1.05
        if occ > 0:
            # Preserve distinct trace for the 4th mass occurrence block
            p_mguk_w = p_mguk_w - 0.035 * max_harvest_w * (braking - 0.15 * traction)

        lower_w = -max_harvest_w
        if demand is not None:
            upper_w = np.minimum(upper_w, drive_limit)
            lower_w = -np.minimum(max_harvest_w * braking, regen_limit)
        early_deploy = demand is not None and mode == 2
        if early_deploy:
            # Overtake tends to spend earlier. Use cumulative positive work
            # rather than distance, so a long braking zone adds no demand.
            # The taper is empirical and bounded for small custom budgets.
            work = np.maximum(p_mguk_w, 0.0) * dt
            progress = (np.cumsum(work) - 0.5 * work) / max(float(work.sum()), 1.0)
            rate = min(2.0, (e_max_j - e_min_j) / max(deploy_limit_j, 1.0))
            taper = np.exp(-rate * progress)
            p_mguk_w = np.where(p_mguk_w > 0.0, p_mguk_w * taper, p_mguk_w)

        def _integrate(p_k):
            p_adj = p_k + p_mguh_w
            e = np.zeros(N_SAMPLES, dtype=float)
            for idx_step in range(N_SAMPLES - 1):
                nxt = e[idx_step] + p_adj[idx_step] * dt[idx_step]
                e[idx_step + 1] = min(e_max_j, max(e_min_j, nxt))
            return e

        def _simulate_ers_bias(bias_w: float):
            bias = bias_w
            if early_deploy:
                bias = bias_w * taper if bias_w > 0.0 else bias_w / taper
            p_k = np.clip(p_mguk_w + bias, lower_w, upper_w)
            pos_k = float(np.sum(np.maximum(p_k, 0.0) * dt))
            neg_k = float(np.sum(np.maximum(-p_k, 0.0) * dt))
            if pos_k > deploy_limit_j >= 0.0:
                p_k = np.where(p_k > 0.0, p_k * (deploy_limit_j / pos_k), p_k)
            if neg_k > harvest_limit_j >= 0.0:
                p_k = np.where(p_k < 0.0, p_k * (harvest_limit_j / neg_k), p_k)
            return _integrate(p_k), p_k

        raw_target_j = float(
            np.clip(target_j - (45_000.0 if (occ > 0 and mode != 0) else 0.0), e_min_j, e_max_j)
        )
        lo_b = -max_harvest_w * 1.25
        hi_b = max(mode_deploy_cap, max_harvest_w) * 1.25
        if early_deploy:
            hi_b /= taper[-1]
        e_lo = float(_simulate_ers_bias(lo_b)[0][-1])
        e_hi = float(_simulate_ers_bias(hi_b)[0][-1])
        target_j = float(np.clip(raw_target_j, min(e_lo, e_hi), max(e_lo, e_hi)))

        best_curve = None
        for _ in range(32):
            mid_b = 0.5 * (lo_b + hi_b)
            e, fitted_power = _simulate_ers_bias(mid_b)
            best_curve = e
            if e[-1] < target_j:
                lo_b = mid_b
            else:
                hi_b = mid_b

        # Only the two measured native mode families use local energy exchange.
        # Overtake spends first, HotLap recovers under braking for the exit.
        if (
            calibrated_f1
            and prof is not None
            and prof.has_ers
            and ((mode == 2 and not is_2026) or (mode == 3 and is_2026))
        ):
            if "wheel_demand" not in kin:
                kin["wheel_demand"] = _ers_wheel_demand(
                    kin,
                    prof,
                    t_cat,
                    mass,
                    downforce_level,
                    barometric_pressure,
                    xmode_source,
                    maintrack_spline_pts,
                )
            if kin["wheel_demand"] is not None:
                _, brake, drive_cap, brake_cap = kin["wheel_demand"]
                adjusted = _balance_ers_work(
                    best_curve,
                    dt,
                    fitted_power,
                    p_mguh_w,
                    np.minimum(drive_cap, np.maximum(request, 0.0)),
                    np.minimum(brake_cap * mguk_eff, max_harvest_w * brake),
                    deploy_limit=deploy_limit_j,
                    harvest_limit=harvest_limit_j,
                    window=(e_min_j, e_max_j),
                    brake_first=is_2026,
                )
                if adjusted is not fitted_power:
                    replay = _integrate(adjusted)
                    if abs(replay[-1] - best_curve[-1]) < 1e-4:
                        best_curve = replay
        best_curve[0] = 0.0
        row["ers_use_samples"] = _fmt_fp32(best_curve)
        endpoints_mj.append(float(best_curve[-1]) * 1e-6)

    tables.validate(out, "ers")
    if preserve_metadata:
        tables.contract(template_doc, out, "ers")
    return out, dict(
        package=package,
        car=car,
        rows=len(endpoints_mj),
        vp_kinematics_by_native_mode=vp_usage,
        harvest_limits=ER.harvest_limits(prof),
        min_end_mj=round(float(min(endpoints_mj)), 4) if endpoints_mj else 0.0,
        max_end_mj=round(float(max(endpoints_mj)), 4) if endpoints_mj else 0.0,
    )


def synthesize_ers_boost_data(
    template_doc: dict,
    vp_entries: list,
    fuel_doc: dict,
    aispline_xml_or_root,
    *,
    track_code: str,
    car: str,
    package: str,
    _markers=None,
) -> tuple[dict, dict]:
    """Bind neutral ERSB pairs to final live Main markers, excluding overwritten IDs."""
    out = copy.deepcopy(template_doc)
    root_key = next(iter(out.keys()))
    body = out[root_key]

    fuel_rows = next(iter(fuel_doc.values()))["fuel_mix_list"]
    base_fuel = float(np.median([tables.values(r["fuel_burn_samples"])[-1] for r in fuel_rows]))
    masses = sorted({h[5] for h, _ in vp_entries})
    mid_mass = masses[len(masses) // 2] if masses else 850.0
    times, _ = tables.select_times(vp_entries, mid_mass)
    lap_time_s = float(times[-1])

    old_base_fuel = float(str(body.get("baseFuelUsage", "stri 1.5")).split()[-1])
    fuel_ratio = base_fuel / max(old_base_fuel, 0.1)
    markers = _side_markers(aispline_xml_or_root) if _markers is None else _markers

    body["track"] = f"stri {track_code}"
    body["car"] = f"stri {car}"
    body["baseLapTime"] = f"stri {lap_time_s:.6f}"
    body["baseFuelUsage"] = f"stri {base_fuel:.6f}"
    base_ers = -0.360000 if "2026" in package else 0.060000
    body["baseERS"] = f"stri {base_ers:.6f}"

    neutral = Boost.disable_coast(body, markers.main_ids)
    for entry in body["ers_boost_list"]:
        old_fu = tables.number(entry["fuelUsage"])
        entry["fuelUsage"] = _fmt_fp32(np.array([old_fu * fuel_ratio]))[0]

    return out, dict(
        package=package,
        car=car,
        track=track_code,
        base_lap_time_s=round(lap_time_s, 4),
        base_fuel_kg=round(base_fuel, 5),
        ch0_corners=len(markers.main_ids),
        ch0_resolved=markers.resolved,
        ch0_problem=markers.problem,
        coast_pairs=sum(len(e["corner_id"]) for e in body["ers_boost_list"]),
        max_coast_m=Boost.max_distance(body),
        **neutral,
    )


def _tyre_progress_shape(kin, car, wing, bp, mass, wet, ay_g, effort_g):
    """Normalized cumulative demand only. The calibrated lap increment stays independent."""
    from . import dynamics as VD

    geometry = getattr(car, "wheel_geometry", None)
    if not geometry or kin.get("turn_sign") is None:
        return None
    cf, cr, cd = car.axle_aero_coefficients(wing)
    q = bp * kin["v"] ** 2
    down_f = q * car.q_aero * cf
    down_r = q * car.q_aero * cr
    load = 1.0 + (down_f + down_r) / (mass * G)
    ax = effort_g + q * car.q_drag * cd / (mass * G) + VD.ROLLING_RESISTANCE_COEFF * load
    if wet:
        # Sum wheel demands proportional to Fz_i / sum(Fz). The shares
        # cancel exactly. Selecting a single wheel worsened F2 wear.
        cumulative = np.cumsum(np.hypot(ax, ay_g) * kin["ds"])
    else:
        wheels = normal_loads(car, mass, ax * G, ay_g * kin["turn_sign"] * G, down_f, down_r)
        front = (-geometry["com_z_m"] - geometry["rear_z_m"]) / geometry["wheelbase_m"]
        torque = car.brake_front_nm + car.brake_rear_nm
        bias = car.brake_front_nm / torque if torque > 0 else front
        braking = np.minimum(ax, 0.0) ** 2
        drive = np.maximum(ax, 0.0) ** 2

        # Rear drive. Share each axle's demand by its current wheel reactions.
        # An unloaded axle must not create spurious work from rounding noise.
        def split(pair, demand):
            return pair * demand / np.maximum(0.05 * mass * G, pair.sum(axis=0))

        work = np.vstack(
            (
                split(wheels[:2], front * ay_g**2 + bias * braking),
                split(wheels[2:], (1.0 - front) * ay_g**2 + (1.0 - bias) * braking + drive),
            )
        )
        # Follow the highest accumulated exposure, not a sum of alternating peaks.
        cumulative = np.cumsum(work / load * kin["ds"], axis=1).max(axis=0)
    if not np.isfinite(cumulative).all():
        raise ValueError("Nonfinite tyre demand")
    if cumulative[-1] <= 0.0:
        return None
    return np.r_[0.0, cumulative / cumulative[-1]]


def synthesize_tyre_wear(
    template_doc: dict,
    vp_entries: list,
    road: dict,
    *,
    track_code: str,
    car: str,
    package: str,
    barometric_pressure: float = 1.0,
    downforce_level: str = "medium",
    car_profile=None,
    game_dir: Path | str | None = None,
    preserve_metadata: bool = True,
    allocations: dict | None = None,
    compounds=None,
    database=None,
    xmode_source=None,
    maintrack_spline_pts=None,
    include_suspension=True,
    refine_tyre_loads=False,
) -> tuple[dict, dict]:
    """Estimate TyreWearData from local loads, assigned compounds and starting wear."""
    out = copy.deepcopy(template_doc)
    body = out["TTWD"]
    if not preserve_metadata:
        body["track"] = f"stri {track_code}"
        body["car"] = f"stri {car}"

    bp = float(np.clip(barometric_pressure, 0.5, 1.2))
    is_f2 = package.startswith("f2_")
    ref_mass = 795.0 if is_f2 else 820.0
    base_scale = 0.00058 if is_f2 else 0.00068
    prof = car_profile
    if prof is None:
        raise ValueError("An explicit VTF profile is required for strategy")
    q_cl = None
    if prof is not None:
        try:
            cl_val, _ = prof.aero_coefficients(downforce_level, front_open=0.0, rear_open=0.0)
            q_cl = float(prof.q_aero) * float(cl_val)
        except Exception:
            q_cl = None

    kin_cache: dict[tuple[int, float], dict] = {}
    fresh_medium_wear = None
    updated_groups = 0
    wear_model = {}
    trace_compounds = {}

    for tyre in body["tyre_list"]:
        rel_comp = str(tyre["compound"]).split(" ", 1)[-1]
        allocation = (allocations or {}).get(rel_comp, {})
        params = _wear_parameters(package, rel_comp, allocation)
        wear_model[rel_comp] = dict(
            allocation=allocation,
            model="load" if params else "legacy",
            rate_per_m=params[0] if params else None,
            progress="lap_demand",
        )
        t_cat = 1 if rel_comp in ("Intermediate", "Wet") else 0
        for mass_row in tyre["mass_list"]:
            mass = float(tables.number(mass_row["mass"]))
            # Distinct fp32 TTWD masses can coincide when rounded to grams.
            m_key = (t_cat, mass)
            trace_compounds.setdefault(m_key, []).append(rel_comp)
            if m_key not in kin_cache:
                kin_cache[m_key] = _kinematics_500(vp_entries, road, mass, tyre_cat=t_cat)
            kin = kin_cache[m_key]

            v = kin["v"]
            ds = kin["ds"]
            ay_g = np.clip((v * v * kin["k"]) / G, 0.0, 6.0)
            effort_g = np.clip((kin["acc"] + G * kin["grade"]) / G, -6.5, 4.0)
            brk_g = np.maximum(-effort_g, 0.0)
            drv_g = np.maximum(effort_g, 0.0)
            # Aero vertical load factor scales high-speed lateral frictional energy using VTF CL(downForceLevel)
            if q_cl is not None:
                fz_factor = 1.0 + (q_cl * bp * (v**2)) / max(mass * G, 1.0)
            else:
                fz_factor = 1.0 + (0.25 if is_f2 else 0.42) * bp * ((v / 70.0) ** 2)

            if params:
                # Lateral demand already includes v². Multiplying it by the
                # aero load again overstated wear in high-speed corners.
                rate, age_slope = params
                demand = 0.15 * np.sqrt(fz_factor) + ay_g + 2.0 * brk_g + 0.25 * drv_g
                dw_ds = demand * rate * (mass / ref_mass)
            else:
                age_slope = 0.14
                comp_mult = TYRE_COMPOUND_MULT.get(rel_comp, 1.0)
                dw_ds = (
                    (
                        0.28
                        + 1.35 * (ay_g**1.45) * np.sqrt(fz_factor)
                        + 0.36 * (brk_g**1.25)
                        + 0.30 * (drv_g**1.25)
                    )
                    * (base_scale * 1e-3)
                    * comp_mult
                    * ((max(mass, 500.0) / ref_mass) ** 0.75)
                )

            base_inc = np.r_[0.0, np.cumsum(np.maximum(dw_ds * ds, 1e-9))]
            if params and q_cl is not None:
                if "wear_shape" not in kin:
                    kin["wear_shape"] = _tyre_progress_shape(
                        kin, prof, downforce_level, bp, mass, t_cat, ay_g, effort_g
                    )
                if kin["wear_shape"] is not None:
                    distributed = kin["wear_shape"] * base_inc[-1]
                    base_inc = 0.5 * (base_inc + distributed) if t_cat else distributed
                    wear_model[rel_comp]["progress"] = "resultant_force_blend" if t_cat else "four_wheels"

            for diff_row in mass_row["difficulty_list_"]:
                diff_val = float(tables.number(diff_row["difficulty"]))
                diff_mult = float(np.clip(0.85 + 0.15 * diff_val, 0.75, 1.15))
                wear_rows = diff_row["startingWears_list"]
                wears = [float(tables.number(w["wear"])) for w in wear_rows]
                increments = []
                for start_w, w_row in zip(wears, wear_rows):
                    if start_w >= 1.0 - 1e-6:
                        w_row["samples_progress"] = ["fp32 0"]
                        w_row["samples_endingWear"] = ["fp32 1"]
                        increments.append(0.0)
                        continue
                    # Incremental wear declines with age for dry F2 in EA's tables.
                    age_mult = 1.0 + age_slope * start_w
                    inc = base_inc * diff_mult * age_mult
                    max_allowed = min(0.085, 0.992 * (1.0 - start_w))
                    if inc[-1] > max_allowed:
                        inc = inc * (max_allowed / inc[-1])
                    elif inc[-1] < 0.0025:
                        inc = inc * (0.0025 / max(inc[-1], 1e-9))
                    p, y = tables.samples(inc, start_w)
                    w_row["samples_progress"] = _fmt_fp32(p)
                    w_row["samples_endingWear"] = _fmt_fp32(y)
                    actual_inc = float(tables.values(w_row["samples_endingWear"])[-1] - start_w)
                    increments.append(max(actual_inc, 1e-5))
                    if rel_comp == "Medium" and abs(start_w) < 1e-6 and fresh_medium_wear is None:
                        fresh_medium_wear = actual_inc

                life = tables.starting_progress(wears, increments)
                for w_row, prog in zip(wear_rows, life):
                    w_row["startingProgress"] = f"fp32 {float(np.float32(prog)):.9g}"
                updated_groups += 1

    tables.validate(out, "tyres")
    if preserve_metadata:
        tables.contract(template_doc, out, "tyres")
    conditions = tyre_conditions.condition_report(compounds, database, prof, downforce_level, allocations)
    suspension = {}
    if include_suspension:
        from .suspension_report import ride_report

        suspension = ride_report(
            road,
            kin_cache,
            trace_compounds,
            prof,
            downforce_level,
            bp,
            database,
            compounds,
            conditions,
            xmode_source,
            maintrack_spline_pts,
            refine_tyre_loads=refine_tyre_loads,
        )
    return out, dict(
        package=package,
        car=car,
        life_groups=updated_groups,
        wear_model=wear_model,
        tyre_conditions=conditions,
        suspension=suspension,
        fresh_medium_lap_wear=round(float(fresh_medium_wear or 0.0), 5),
    )


def _ceil_01(val: float) -> str:
    v = math.ceil(float(val) * 100.0 - 1e-9) / 100.0
    return f"{v:.2f}"


def _race_fuel_fields(
    prefix: str,
    race_laps: int,
    burn_per_lap: float,
    *,
    is_f2: bool,
    is_sprint: bool,
    race_idx: int,
    is_2026: bool = False,
    tank_cap_kg: float | None = None,
) -> dict[str, dict]:
    """Build exact typed `RaceFuelSettings_{i}` fields from physical `burn_per_lap` and `race_laps`."""
    cap = float(tank_cap_kg) if tank_cap_kg is not None else (125.0 if is_f2 else 110.0)
    reserve = 1.091 if is_f2 else (1.124 if (is_sprint and race_idx == 0) else 1.076)
    if is_sprint and not is_f2 and is_2026:
        reserve = 1.147 if race_idx == 0 else 1.081
    p100 = min(cap, max(race_laps, 1) * burn_per_lap * reserve)
    p50 = min(cap, max(math.ceil(0.50 * race_laps), 1) * burn_per_lap * (reserve + 0.025))
    p35 = min(cap, max(math.ceil(0.35 * race_laps), 1) * burn_per_lap * (reserve + 0.035))
    p25 = min(cap, max(math.ceil(0.25 * race_laps), 1) * burn_per_lap * (reserve + 0.055))

    meta_val = f"Race{race_idx + 1}" if (is_f2 or is_sprint) else "Race1"
    out = {
        f"{prefix}_metadata_": dict(tag=2, value=meta_val),
        f"{prefix}percent_100": dict(tag=1, value=_ceil_01(p100)),
        f"{prefix}percent_50": dict(tag=1, value=_ceil_01(p50)),
        f"{prefix}percent_35": dict(tag=1, value=_ceil_01(p35)),
        f"{prefix}percent_25": dict(tag=1, value=_ceil_01(p25)),
    }
    for fixed_n in (1, 2, 3, 5, 9, 10, 15, 20):
        eff_n = min(fixed_n, max(race_laps, 1)) if is_sprint and race_idx == 0 else fixed_n
        fixed_fuel = min(cap, max(3.0, eff_n * burn_per_lap * 1.12 + 1.15))
        if not is_f2:
            fixed_fuel = min(fixed_fuel, p100)
        out[f"{prefix}laps_{fixed_n}"] = dict(tag=1, value=_ceil_01(fixed_fuel))
    return out


def synthesize_fuel_database_ops(
    manifest: dict,
    *,
    ai_kg_per_km: dict[str, float] | None = None,
    barometric_pressure: float | None = None,
    datasets: tuple[str, ...] = ALL_STRATEGY_DATASETS,
    database=None,
) -> tuple[list[dict], list[dict], dict]:
    """Synthesize zero-donor `fuel_database.ops.json` operations across F1 2025, F1 2026 & F2 datasets."""
    updated_manifest = copy.deepcopy(manifest)
    act = updated_manifest.setdefault("activation", {})
    track = updated_manifest["track_code"]
    overrides = act.setdefault("track_overrides", [])
    lengths = [float(o["value"]) for o in overrides if o.get("path") == "length_metres"]
    if not lengths:
        raise ValueError("Manifest requires explicit activation.track_overrides length_metres")
    length_m = lengths[-1]
    if not math.isfinite(length_m) or length_m <= 0.0:
        raise ValueError("Fuel database requires a finite positive length_metres")
    length_km = length_m * 1e-3

    if barometric_pressure is not None:
        bp_val = float(barometric_pressure)
        if not (0.5 <= bp_val <= 1.2):
            raise ValueError(f"Invalid barometricReferencePressure: {bp_val}")
        overrides[:] = [o for o in overrides if o.get("path") != "barometricReferencePressure"]
        overrides.append(dict(path="barometricReferencePressure", value=f"{bp_val:.3f}"))

    ai_rates = ai_kg_per_km or {}
    # Blend physical car AI consumption rate with official series fuel-system calibration
    rate_f1_25 = float(np.clip(ai_rates.get("f1_2025_vehicle_package", 0.3230) * 1.032, 0.3080, 0.3580))
    rate_f1_26 = float(np.clip(ai_rates.get("f1_2026_vehicle_package", 0.2393) * 1.020, 0.2260, 0.2620))
    rate_f2_25 = float(np.clip(ai_rates.get("f2_2025_vehicle_package", 0.4744) * 0.963, 0.4220, 0.4920))
    rate_f2_26 = float(np.clip(ai_rates.get("f2_2026_vehicle_package", 0.4744) * 0.966, 0.4240, 0.4940))
    rate_f2_24 = rate_f2_25
    f2_24_source = "2025 fallback: no 2024 profile"
    if "f2_2024" in datasets and "f2_2024_vehicle_package" in ai_rates:
        rate_f2_24 = float(np.clip(ai_rates["f2_2024_vehicle_package"] * 0.963, 0.4220, 0.4920))
        f2_24_source = "2024 profile"
        # EGO clones each inherited field at its actual GVDB owner. Some
        # donors give 2024 and 2025 the same parent slot for fuel values.
        donor = act.get("copy_from_track") or act.get("copy_slot")
        siblings = [name for name in ("f2_2025", "f2_2025_sprint") if name in datasets]
        if database is not None and donor and siblings and rate_f2_24 != rate_f2_25:
            fields = ["TrackGeneralData_0.fuel_burn_per_lap"]
            fields.extend("TrackFuelSettings_0.Qualifying." + key for key in ("full", "short", "one_shot"))
            for i in (0, 1):
                fields.extend(
                    k
                    for k in _race_fuel_fields(
                        f"TrackFuelSettings_0.RaceFuelSettings_{i}.",
                        1,
                        1.0,
                        is_f2=True,
                        is_sprint=False,
                        race_idx=i,
                    )
                    if not k.endswith("_metadata_")
                )
            for field in fields:
                row = database.resolve("f2_2024", donor, field)
                if row and any(
                    (database.resolve(ds, donor, field) or {}).get("dataset") == row["dataset"]
                    for ds in siblings
                ):
                    rate_f2_24 = rate_f2_25
                    f2_24_source = f"2025 fallback: shared {row['dataset']} field {field}"
                    break

    f1_gp_laps = tables.strict_laps(length_m, 305_000)
    f1_sp_laps = tables.strict_laps(length_m, 100_000)
    f2_sp_laps = tables.strict_laps(length_m, 120_000)
    f2_ft_laps = tables.strict_laps(length_m, 170_000)

    operations: list[dict] = []
    reports: list[dict] = []

    for ds in datasets:
        is_f2 = ds.startswith("f2")
        is_2026 = "2026" in ds
        is_sprint = "sprint" in ds

        if is_f2:
            laps = [f2_sp_laps, f2_ft_laps, 0]
            kg_km = rate_f2_24 if ds == "f2_2024" else rate_f2_26 if is_2026 else rate_f2_25
            n_races = 2
            race_slot_laps = [f2_sp_laps, f2_ft_laps]
        else:
            laps = [f1_sp_laps, f1_gp_laps, f1_gp_laps] if is_sprint else [f1_gp_laps, f1_gp_laps, f1_gp_laps]
            kg_km = rate_f1_26 if is_2026 else rate_f1_25
            n_races = 2 if is_sprint else 1
            race_slot_laps = [f1_sp_laps, f1_gp_laps] if is_sprint else [f1_gp_laps]

        burn_per_lap = round(kg_km * length_km, 4)
        quali_fuel = _ceil_01(max(3.5, 3.55 * burn_per_lap))

        payload: dict[str, dict] = {
            "_TrackGeneralData_instancecount_": dict(tag=0, value="1"),
            "_TrackFuelSettings_instancecount_": dict(tag=0, value="1"),
            "TrackGeneralData_0._metadata_": dict(tag=2, value="TrackGeneralData"),
            "TrackGeneralData_0.fuel_burn_per_lap": dict(tag=1, value=f"{burn_per_lap:.4f}"),
            "TrackGeneralData_0.number_of_laps": dict(tag=7, value=",".join(map(str, laps))),
            "TrackGeneralData_0.practiceCrowdPercentage": dict(tag=1, value="0.600000"),
            "TrackGeneralData_0.qualifyingCrowdPercentage": dict(tag=1, value="0.800000"),
            "TrackGeneralData_0.raceCrowdPercentage": dict(tag=1, value="1.0"),
            "TrackGeneralData_0.trophyType": dict(tag=2, value="trophy_closed_a"),
            "TrackGeneralData_0.use_split_qualifying": dict(tag=5, value="False"),
            "TrackGeneralData_0.weekend_day": dict(tag=0, value="12"),
            "TrackGeneralData_0.weekend_month": dict(tag=0, value="4"),
            "TrackGeneralData_0.weekend_year": dict(tag=0, value="2026" if is_2026 else "2025"),
            "TrackFuelSettings_0._metadata_": dict(tag=2, value="TrackFuelSettings"),
            "TrackFuelSettings_0._RaceFuelSettings_instancecount_": dict(tag=0, value=str(n_races)),
            "TrackFuelSettings_0.Qualifying.full": dict(tag=1, value=quali_fuel),
            "TrackFuelSettings_0.Qualifying.short": dict(tag=1, value=quali_fuel),
            "TrackFuelSettings_0.Qualifying.one_shot": dict(tag=1, value=quali_fuel),
        }
        for r_idx, r_laps in enumerate(race_slot_laps):
            prefix = f"TrackFuelSettings_0.RaceFuelSettings_{r_idx}."
            r_fields = _race_fuel_fields(
                prefix, r_laps, burn_per_lap, is_f2=is_f2, is_sprint=is_sprint, race_idx=r_idx, is_2026=is_2026
            )
            if is_2026 and not is_f2 and not is_sprint:
                r_fields[f"{prefix}_metadata_"] = dict(tag=2, value="RaceFuelSettings")
            payload.update(r_fields)

        selector = f"track_data.game_setup.TrackDataSet[_metadata_={ds}].TrackData[_metadata_={track}]"
        for suffix, witness in sorted(payload.items()):
            operations.append(
                dict(
                    op="set",
                    select=selector,
                    field=suffix,
                    value=witness["value"],
                    create=True,
                    type=witness["tag"],
                )
            )
        reports.append(
            dict(
                dataset=ds,
                laps=laps,
                km=[round(n * length_km, 2) for n in laps],
                per_lap=burn_per_lap,
                kg_per_km=round(kg_km, 4),
                start_fuel_slot0_kg=float(
                    payload["TrackFuelSettings_0.RaceFuelSettings_0.percent_100"]["value"]
                ),
                method="zero-donor-3d-qss-strategy/1",
            )
        )

        if ds == "f2_2024":
            reports[-1]["fuel_rate_source"] = f2_24_source

    track_burn_per_lap = round(rate_f1_25 * length_km, 4)
    operations.append(
        dict(
            op="set",
            select=f"tracks.Track[_metadata_={track}]",
            field="fuel_burn_per_lap",
            value=f"{track_burn_per_lap:.4f}",
        )
    )
    overrides[:] = [o for o in overrides if o.get("path") != "fuel_burn_per_lap"]
    overrides.append(dict(path="fuel_burn_per_lap", value=f"{track_burn_per_lap:.4f}"))

    return operations, reports, updated_manifest
