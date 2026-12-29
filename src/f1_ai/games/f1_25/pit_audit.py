"""Sample a complete native pit axis against the package TS and TRN resources."""

from dataclasses import asdict
import time

import numpy as np

from . import AUXILIARY, CLASSES, dynamics, handling, layout_guards, native, terrain
from .analysis import route_view
from .clearance import CLEARANCE, Surface
from .formats import parse_bxml
from .pit_sampling import TRACKING_TIERS, STEP_M, PitSafety, footprint, pit_axis
from .pit_vehicle import PLANNING_RADIUS_MARGIN, steering_geometry, steering_view, wheel_geometry
from .space_coverage import NativeTrackSpace
from ...swofty import inspect


def backend():
    try:
        import embreex
        from embreex import mesh_construction, rtcore_scene
    except (ImportError, OSError) as exc:
        raise ValueError(
            "PIT support requires the embreex backend. Install f1-ai-generator[pit] or use the Windows preview."
        ) from exc
    if not hasattr(mesh_construction, "TriangleMesh") or not hasattr(rtcore_scene, "EmbreeScene"):
        raise ValueError("Unsupported embreex backend")
    return embreex.__version__


def _surface(raw):
    faces = []
    codes = []
    remaining = terrain.MAX_TRIANGLES
    for name, start, size in terrain.entries(raw):
        if not name.startswith("qt_"):
            continue
        tri, table, keys = terrain._tile(memoryview(raw)[start : start + size], remaining)
        remaining -= len(tri)
        faces.append(tri)
        codes.append(np.asarray(table)[keys])
    return Surface.from_triangles(np.concatenate(faces), np.concatenate(codes), pit=True)


def _resource(package, kind):
    rows = [r for r in package.records.values() if r["type"] == kind]
    if len(rows) != 1 or not rows[0]["data"]:
        raise ValueError(f"Provide exactly one {kind} resource for PIT clearance")
    return rows[0]["data"][0]


def _fleet(package, game, steering, sources):
    selected = [
        native.identity(rid, "VPTimes", package.manifest["track_code"])
        for rid, row in package.records.items()
        if row["type"] == "VPTimes"
    ]
    if not 1 <= len(selected) <= 100 or len(set(selected)) != len(selected):
        raise ValueError("Expected distinct VPTimes vehicle identities for the PIT check")
    groups = {key.split("/")[0] for key in selected}
    if not groups <= {name + "_vehicle_package" for name in (*CLASSES, *AUXILIARY)}:
        raise ValueError("Unsupported PIT vehicle class")
    fleet = {}
    asset = dynamics.game_asset_root(game)
    for group in sorted(groups):
        for team, rid, raw in handling(asset, group):
            key = group + "/" + team
            if key not in selected:
                continue
            digest = native.digest(raw)
            if sources is not None and sources.get(key) != digest:
                raise ValueError("PIT witness differs from the native solve VTF")
            root = steering_view(parse_bxml(raw), steering)
            fleet[key] = dict(vtf_sha256=digest, wheels=wheel_geometry(root), **steering_geometry(root))
    if set(fleet) != set(selected):
        raise ValueError("Missing installed VTF for a PIT vehicle")
    return {key: fleet[key] for key in sorted(fleet)}


def _mask(mask, segments, interior):
    present = np.unique(segments[mask])
    groups = np.split(present, np.flatnonzero(np.diff(present) > 1) + 1)
    return dict(
        count=int(mask.sum()),
        central=int(mask[interior].sum()),
        hash=native.digest(mask[interior].tobytes()),
        groups=[[int(g[0]), int(g[-1])] for g in groups if len(g)],
    )


def _classify(p, axis, safety, failed, pit, covered, bodies, tyres, walls, floor):
    """Explain a strict finding without changing its mask or any fit constraint."""
    # TS uses discrete probes. Attribute only an observed TS failure at a
    # station, never extrapolate from a different footprint or a different pose.
    wide = np.zeros(len(p), bool)
    inner = wide.copy()
    ix = np.flatnonzero(~covered)
    if len(ix):
        for reserve, mask in ((True, wide), (False, inner)):
            probes = footprint(p[ix], axis[ix], reserve=reserve)
            mask[ix] = ~safety.coverage(probes.reshape(-1, 3)).reshape(len(ix), -1).all(1)
    centred = ~pit | ~bodies | ~tyres | wide
    causes = dict(pit_centre=~pit, floor=floor, wall=walls, wheel=~tyres, trackspace=wide & inner)
    nominal = np.logical_or.reduce(list(causes.values()))
    groups = dict(on_line=failed & nominal, reserve_only=failed & centred & ~nominal,
                  tracking_only=failed & ~centred)
    return groups, causes


def _counts(groups, rows=slice(None)):
    return {key: int(mask[rows].sum()) for key, mask in groups.items()}


def _diagnosis(summary, curvature, authored, required):
    """Distinguish model limits from planning margins. Never certify dynamic contact."""
    steering = ("model" if curvature > 1. / authored else
                "reserve" if curvature > 1. / required else "clear")
    counts = summary["breakdown"]
    review = counts["on_line"] > 0 or steering == "model"
    clear = summary["axis_passed"] and steering == "clear"
    priority = "review" if review else "clear" if clear else "margin"
    return dict(schema="pit-findings/1", priority=priority, steering=steering,
                on_line_causes=summary["on_line_causes"], **counts)


def measure(plan, gate_count, safety, progress=None):
    """Report union, isolated zero pose, finite samples and first failure per pose."""
    p, t, seg = plan["points"], plan["tangent"], plan["segment"]
    interior = (seg >= 4) & (seg < gate_count - 5)
    reasons = {} if "phase" in plan else None
    physical, detail = safety.body(p, t, progress=progress, failures=reasons)
    if progress:
        progress(0, 0, "Checking TS bands and the zero-offset pose")
    covered = safety.trackspace(p, t)
    pit = safety.pit_coverage(p)
    failed = ~physical | ~covered | ~pit
    # Match the separate stationary reference: test every tyre here even
    # when the body has already failed. Never add these to the pose counts.
    axis = t.copy()
    axis[:, 1] = 0.0
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    core_hits = np.zeros(len(p), bool)
    centred = {}
    bodies, _ = safety.surface.body(p, axis, allow_wing_overhang=True, failures=centred,
                                    core_hits=core_hits if reasons is not None else None)
    centre_not_paved = np.zeros(len(p), bool)
    tyres, stats = safety.surface.wheel_support(p, axis, safety.profiles, policy=safety.policy,
                                                centre_not_paved=centre_not_paved)
    stations = np.c_[p[interior], axis[interior], seg[interior]].astype("<f8", copy=False)
    detail["scope"] = "whole_axis"
    summary = dict(
        samples=len(p),
        segments=gate_count - 3,
        interior_samples=int(interior.sum()),
        interior_station_sha256=native.digest(stations.tobytes()),
        axis_passed=not bool(failed.any()),
        physical_bad=int((~physical).sum()),
        trackspace_bad=int((~covered).sum()),
        pit_centre_bad=int((~pit).sum()),
        body=detail,
        axis_faults=_mask(failed, seg, interior),
        zero_pose=dict(body=_mask(~bodies, seg, interior), wheel=_mask(~tyres, seg, interior)),
    )
    if "phase" in plan:
        groups, causes = _classify(p, axis, safety, failed, pit, covered, bodies, tyres, core_hits, centred["floor"])
        # A paved centre cannot certify a contact patch, a step, or a gap at
        # the edge of a tyre. Never use this comparison as an admission test.
        other = np.logical_or.reduce([mask for key, mask in causes.items() if key != "wheel"])
        causes["projection_only"] = ~tyres & ~centre_not_paved & ~other
        summary["on_line_causes"] = _counts(causes, groups["on_line"])
        summary["breakdown"] = _counts(groups)
        stats["on_line_indices"] = np.flatnonzero(groups["on_line"]).tolist()
        sections = summary["sections"] = []
        # A cubic may contain two isolated issues with a clean interval
        # between them. Keep segment groups in the legacy mask only.
        indices = np.flatnonzero(failed)
        for rows in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if not len(rows):
                continue
            sections.append(dict(segments=[int(seg[rows[0]]), int(seg[rows[-1]])], count=len(rows),
                                 breakdown=_counts(groups, rows),
                                 on_line_causes=_counts(causes, rows[groups["on_line"][rows]]),
                                 first_sample=int(rows[0]), last_sample=int(rows[-1]),
                                 physical=int((~physical[rows]).sum()),
                                 causes={key: int(mask[rows].sum()) for key, mask in reasons.items()},
                                 trackspace=int((~covered[rows]).sum()),
                                 pit_centre=int((~pit[rows]).sum())))
    return summary, failed, stats


def _locations(root, ts, plan, axis, maximum, radius_ok):
    """Approximate signage in metres on pit_1. It never substitutes for the full check."""
    from .pit_stations import mapping

    rows = axis.get("sections", [])
    where = dict(sections=rows, coordinate="gate_phase")
    if not radius_ok:
        phase = maximum["segment"] + maximum["parameter"]
        where["tightest"] = dict(segment=maximum["segment"], parameter=maximum["parameter"],
                                  sample=int(np.argmin(abs(plan["phase"]-phase))))
    if not rows and radius_ok:
        return where
    try:
        stations = mapping(root, ts)["stations_m"]
    except ValueError:
        return where

    def distance(u):
        return float(np.interp(u, np.arange(len(stations)), stations))

    where["coordinate"] = "approximate_pit_1_m"
    where["length_m"] = stations[-1]
    where["sections"] = [dict(row, start_m=distance(plan["phase"][row["first_sample"]]),
                              end_m=distance(plan["phase"][row["last_sample"]])) for row in rows]
    if not radius_ok:
        where["tightest"]["at_m"] = distance(maximum["segment"] + maximum["parameter"])
    return where


def _compare(raw, ids, plan, failures, safety, target, progress):
    """Compare changed connector cubics while retaining the complete original grid."""
    from .pit_sampling import pit_layout

    original = parse_bxml(raw)
    _, before = pit_layout(original)
    if before == ids:
        return None
    if before[1:-1] != ids[1:-1]:
        raise ValueError("PIT comparison requires unchanged interior controls")
    if progress:
        progress(0, 0, "Comparing the original PIT junctions")
    _, old, maximum = pit_axis(original)
    changed = [segment for segment, k in ((1, 0), (len(ids) - 3, -1)) if before[k] != ids[k]]
    previous = np.isin(old["segment"], changed)
    candidate = np.isin(plan["segment"], changed)
    for key in ("points", "tangent", "segment"):
        if not np.array_equal(old[key][~previous], plan[key][~candidate]):
            raise ValueError("PIT repair affected samples outside the junctions")
    local = {key: old[key][previous] for key in ("points", "tangent", "segment")}
    _, bad, _ = measure(local, len(ids), safety)
    changes = []
    for segment in changed:
        a = local["segment"] == segment
        b = plan["segment"] == segment
        changes.append(
            dict(
                segment=segment,
                original_samples=int(a.sum()),
                candidate_samples=int(b.sum()),
                original_bad=int(bad[a].sum()),
                candidate_bad=int(failures[b].sum()),
            )
        )
    # Only the replaced end controls differ. The exact same poses on all
    # untouched cubics share the candidate verdict.
    return dict(
        original_entry=before[0],
        original_exit=before[-1],
        original_max_curvature=maximum,
        original_steering_passed=maximum["curvature"] <= 1.0 / target,
        unchanged_samples=int((~candidate).sum()),
        unchanged_bad=int(failures[~candidate].sum()),
        original_bad=int(bad.sum() + failures[~candidate].sum()),
        junctions=changes,
    )


def assess(
    package, game, *, steering="DONOR", tier="street_narrow", policy="PAVED", sources=None, progress=None, plot=None,
    fit=False, cap=60.0
):
    """Physical checks. A requested fit updates only the working copy after admission."""
    start = time.perf_counter()
    engine = backend()
    if progress:
        progress(0, 0, "Reading PIT volumes, collision and VTF witnesses")
    if steering not in ("DONOR", "VERY_HIGH") or policy not in ("PAVED", "ONE_WHEEL"):
        raise ValueError("Invalid PIT steering or shoulder policy")
    options = {row["name"]: row for row in TRACKING_TIERS}
    if tier not in options:
        raise ValueError("Unknown tracking tier")
    tracking = options[tier]
    data = {name: _resource(package, name) for name in ("AISplineData", "TS", "TRN~")}
    space = NativeTrackSpace(parse_bxml(data["TS"]))
    if not any(row[0] == "pit" for row in space.rows):
        raise ValueError("Expected PIT volumes in TS")
    ids, plan, maximum = pit_axis(package.roots["AISplineData"])
    fleet = _fleet(package, game, steering, sources)
    surface = _surface(data["TRN~"])
    safety = PitSafety(
        surface,
        list(fleet.values()),
        space.covered,
        policy,
        lambda p: space.covered(p, "pit"),
        tracking_position_m=tracking["total_lateral_m"],
        tracking_yaw_deg=tracking["total_yaw_deg"],
    )
    ready = time.perf_counter()
    result, faults, stats = measure(plan, len(ids), safety, progress)
    peak = max(row["min_radius_m"] for row in fleet.values())
    target = peak * PLANNING_RADIUS_MARGIN + tracking["halfwidth_m"]
    radius_ok = maximum["curvature"] <= 1.0 / target
    passed = result["axis_passed"] and radius_ok
    comparison = _compare(data["AISplineData"], ids, plan, faults, safety, target, progress)
    if plot is not None:
        plot["pit_points_m"] = plan["points"].tolist()
        plot["pit_faults"] = np.flatnonzero(faults).tolist()
        plot["pit_on_line"] = stats["on_line_indices"]
    checks = dict(
        schema="pit-corridor/1",
        status="Passed" if passed else "Rejected",
        settings=dict(
            tier=dict(tracking),
            steering=steering,
            shoulder=policy,
            step_m=STEP_M,
            body_reserve_m=CLEARANCE,
            pavement="pit-pavement/1",
            banking="pit-bank/1",
            poses=9,
            embreex=engine,
        ),
        checks=dict(axis=result["axis_passed"], steering=radius_ok),
        source_sha256={k: native.digest(v) for k, v in data.items()},
        first_pit_gate=ids[1],
        fork_gate=ids[0],
        exit_gate=ids[-1],
        vehicles=len(fleet),
        geometry_profiles=stats["geometry_profiles"],
        witnesses={k: v["vtf_sha256"] for k, v in fleet.items()},
        model_positions=sum(v["model_positions"] for v in fleet.values()),
        curvature=dict(
            maximum=maximum,
            minimum_radius_m=1.0 / maximum["curvature"] if maximum["curvature"] > 0 else None,
            authored_radius_m=peak,
            margin=PLANNING_RADIUS_MARGIN,
            required_radius_m=target,
        ),
        surface=dict(
            wall_faces=len(surface.wall_triangles),
            ground_faces=len(surface.ground_triangles),
            connected_paving_faces=int(surface.pit_paved.sum()),
            volume_bands=len(space.rows),
        ),
        centred_paving_samples=stats["connected_paving_samples"],
        centred_banked_grids=stats["banked_wheel_grids"],
        diagnosis=_diagnosis(result, maximum["curvature"], peak, target),
        axis={k: v for k, v in result.items() if k not in ("sections", "breakdown", "on_line_causes")},
        locations=_locations(package.roots["AISplineData"], package.roots["TrackSpace"],
                             plan, result, maximum, radius_ok),
        junction_comparison=comparison,
        timing_s=dict(inputs=ready - start, sampling=time.perf_counter() - ready),
        scope="Sampled static PIT axis and authored tyre projections. Vehicle model positions, continuous contact, traffic and game behavior are unverified.",
    )
    if fit:
        from .pit_fit import propose

        repair, outcome = propose(package, plan, faults, safety, target, checks, cap=cap, progress=progress)
        # The comparison concerns junction relinking before any independent gate fitting.
        checks = dict(checks, correction=repair)
        if outcome is not None:
            saved, _, plan, faults, maximum, result, stats = outcome
            package.roots["AISplineData"] = saved
            radius_ok = maximum["curvature"] <= 1./target
            checks.update(
                status="Passed" if result["axis_passed"] and radius_ok else "Rejected",
                checks=dict(axis=result["axis_passed"], steering=radius_ok),
                curvature=dict(checks["curvature"], maximum=maximum,
                               minimum_radius_m=1./maximum["curvature"] if maximum["curvature"] > 0 else None),
                centred_paving_samples=stats["connected_paving_samples"],
                centred_banked_grids=stats["banked_wheel_grids"],
                diagnosis=_diagnosis(result, maximum["curvature"], peak, target),
                axis={k: v for k, v in result.items() if k not in ("sections", "breakdown", "on_line_causes")}, junction_comparison=None,
                locations=_locations(saved, package.roots["TrackSpace"], plan, result, maximum, radius_ok),
                timing_s=dict(inputs=ready-start, sampling=time.perf_counter()-ready),
            )
            if plot is not None:
                plot.update(pit_points_m=plan["points"].tolist(), pit_faults=np.flatnonzero(faults).tolist(),
                            pit_on_line=stats["on_line_indices"])
    if progress:
        progress(9, 9, "PIT clearance checked")
    return checks


def message(checks):
    if checks["status"] == "Inconclusive":
        return checks["reason"]
    axis = checks["axis"]
    if info := checks.get("diagnosis"):
        steering = {"clear": "Turn radius meets the planning target.", "model": "Below the model radius.",
                    "reserve": "Turn radius meets the model minimum but lacks planning margin."}
        return (f"PIT clearance review. {info['on_line']} on line, {info['reserve_only']} reserve only, "
                f"{info['tracking_only']} drift or yaw only. " + steering[info["steering"]])
    return (
        f"PIT clearance {checks['status']}. {axis['axis_faults']['count']} / {axis['samples']} failing stations, "
        f"{axis['axis_faults']['central']} interior. Walls {axis['body']['wall_bad']}, "
        f"wheels {axis['body']['wheel_bad']}, TS {axis['trackspace_bad']}, pit centre {axis['pit_centre_bad']}. "
        f"Steering radius {'passed' if checks['checks']['steering'] else 'failed'}."
    )


def check_export(job, game, *, required, progress=None, fit=False):
    """Record a separate physical verdict before a ZIP is opened for writing."""
    from importlib.util import find_spec

    plot = {} if job.plot_data else None
    reason = None
    if job.package.inventory.get("TS", 0) == 0:
        reason = "PIT clearance unavailable. Provide TS volume data in addition to the TrackSpace splines."
    elif find_spec("embreex") is None:
        reason = "PIT clearance unavailable. Install f1-ai-generator[pit] or use the Windows preview."
    if reason:
        checks = dict(schema="pit-corridor/1", status="Inconclusive", reason=reason)
    else:
        checks = assess(job.package, game, sources=job.sources, progress=progress, plot=plot, fit=fit,
                        cap=job.report["layout"]["pit_speed_check_kph"] if fit else 60.)
        if fit:
            from .pit_fit import tie_to_job

            repair = checks.pop("correction")
            job.report["pit_correction"] = repair
            job.settings["pit_fit"] = repair["schema"]
            job.report["timing_s"]["pit_fit"] = repair["elapsed_s"]
            if repair["accepted"]:
                tie_to_job(job, repair)
    job.report["pit_clearance"] = checks
    job.settings["require_pit_clearance"] = required
    job.settings["pit_check"] = checks.get("settings", checks["status"])
    if checks["status"] != "Passed":
        job.report["warnings"].insert(0, message(checks))
    comparison = job.report.get("pit_correction", {}).get("baseline", checks).get("junction_comparison")
    if comparison and (
        (comparison["original_steering_passed"] and not checks["checks"]["steering"])
        or any(row["original_bad"] == 0 and row["candidate_bad"] for row in comparison["junctions"])
    ):
        reason = "PIT repair lost a passing junction or steering check. Review pit-audit --repair-pit."
    elif required and checks["status"] != "Passed":
        reason = "Package blocked by --require-pit-clearance. No archive was created."
    else:
        if plot:
            job.report["pit_plot"] = plot
        return True
    job.report.update(status="Rejected", export_supported=False, export_blocked=reason)
    job.report["warnings"].insert(0, reason)
    if plot:
        job.report["plot"] = dict(route_view(job.package.roots["AISplineData"]), **plot)
    return False


def audit(
    target,
    path,
    game,
    *,
    repair_pit=False,
    fit_pit=False,
    tier="street_narrow",
    steering="DONOR",
    policy="PAVED",
    progress=None,
    plot_data=False,
):
    """Inspect an existing path or the connector proposal without writing a package."""
    started = time.perf_counter()
    build = target.detect(game)
    backend()
    build.require("pit_clearance")
    package = inspect(path, include=lambda rid, kind, track: kind in ("TRN~", "VPTimes", "TS"), operations=True)
    if fit_pit and (steering != "DONOR" or tier != "street_narrow" or policy != "PAVED"):
        raise ValueError("Pit fitting requires the standard export policy: street_narrow, DONOR, PAVED")
    layout = layout_guards.validate(package, repair=True) if (repair_pit or fit_pit) else None
    plot = route_view(package.roots["AISplineData"]) if plot_data else None
    checks = assess(package, game, steering=steering, tier=tier, policy=policy, progress=progress,
                    plot=plot, fit=fit_pit)
    warnings = [checks["scope"]]
    if checks["status"] != "Passed":
        warnings.insert(0, message(checks))
    if steering == "VERY_HIGH":
        warnings.append("Conditional steering-only view. No track preset or vehicle upgrade was applied.")
    if layout:
        warnings.append("In-memory connector and marker proposal only. The original package is unchanged.")
    report = dict(
        package.summary(),
        build=asdict(build),
        status=checks["status"],
        warnings=warnings,
        pit_clearance=checks,
        settings=dict(checks["settings"], repair_pit=repair_pit or fit_pit),
        timing_s=dict(total=time.perf_counter() - started),
    )
    report["cache_key"] = build.cache_key(
        dict(package=package.input_sha256, **checks["witnesses"]), report["settings"]
    )
    if fit_pit:
        report["pit_correction"] = checks.pop("correction")
        report["settings"]["fit_pit"] = True
        report["cache_key"] = build.cache_key(dict(package=package.input_sha256, **checks["witnesses"]), report["settings"])
        if report["pit_correction"]["accepted"]:
            updated = layout_guards.validate(package)
            updated["changes"] = layout["changes"] + [dict(resource="AISplineData", operation="pit_fit",
                                                        gates=len(report["pit_correction"]["proof"]["gates"]))]
            layout = updated
    if layout:
        report["layout"] = layout
    if plot is not None:
        report["plot"] = plot
    return report
