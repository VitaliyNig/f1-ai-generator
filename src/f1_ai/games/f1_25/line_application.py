"""Admit a measured, serialized native line only for an explicitly requested fresh copy."""

from __future__ import annotations

import hashlib
import math
import time
import xml.etree.ElementTree as ET

import numpy as np

from . import (
    bxml,
    formats,
    gate_transfer,
    layout_guards,
    line_metrics,
    native_ai_curve,
    native_pace,
    ocp,
    trajectory,
)
from .line_guard import _guard_shifted_gate_planes


def _derivatives(line, *, closed=True):
    """Three quadratic Bernstein controls per 3D BuildGraph derivative."""
    c = native_ai_curve.coefficients(np.vstack([line[-1:], line, line[:2]]) if closed else line)
    d0 = 0.5 * c[:, 1]
    return np.stack((d0, d0 + 0.5 * c[:, 2], d0 + c[:, 2] + 1.5 * c[:, 3]), axis=1)


def _bisect(derivatives):
    a, b, c = derivatives.transpose(1, 0, 2)
    left, right = 0.5 * (a + b), 0.5 * (b + c)
    mid = 0.5 * (left + right)
    return np.concatenate([np.stack((a, left, mid), axis=1), np.stack((mid, right, c), axis=1)])


def forward_bound(before, after, *, closed=True):
    """Conservative local progress along the input, in 3D and on the ground plane.

    At equal native phase, derivatives lie in the convex hull of each interval's
    controls. Each dot product is bounded below by the least pairwise product.
    A positive lower bound also excludes a stationary source tangent.
    """
    if np.shape(before) != np.shape(after):
        raise ValueError("Mismatched native trajectory shapes")
    a, b = _derivatives(before, closed=closed), _derivatives(after, closed=closed)
    bound = math.inf
    for depth in range(9):
        ratio = np.full(len(a), math.inf)
        for axes in (slice(None), slice(None, None, 2)):
            base = a[:, :, axes]
            scale = np.max(np.sum(base * base, axis=2), axis=1)
            dots = np.einsum("nij,nkj->nik", base, b[:, :, axes])
            if not np.isfinite(dots).all() or not np.isfinite(scale).all() or np.any(scale <= 1e-14):
                raise ValueError("Invalid native derivative")
            ratio = np.minimum(ratio, np.min(dots, axis=(1, 2)) / scale)
        ambiguous = ratio < ocp.FOLD_EPS
        if not np.all(ambiguous):
            bound = min(bound, float(np.min(ratio[~ambiguous])))
        if not np.any(ambiguous):
            return bound
        if depth == 8 or np.count_nonzero(ambiguous) > 16384:
            raise ValueError("Cannot verify continuous forward progress of the transferred line")
        a, b = _bisect(a[ambiguous]), _bisect(b[ambiguous])


def geometry_stamp(root):
    """The only geometry allowed after coverage corrections and vehicle synthesis."""
    digest = hashlib.sha256()
    for key in ("routes", "links", "gates"):
        digest.update(ET.tostring(root.find(key), encoding="utf-8"))
    return digest.hexdigest()


def verify_payload(edits, proof):
    entries = [item for item in edits.values() if item.kind == "AISplineData"]
    if len(entries) != 1:
        raise ValueError("Expected one changed racing line")
    item = entries[0]
    root = formats.parse_bxml(item.updated[0])
    if geometry_stamp(root) != proof["geometry_sha256"] or item.updated != bxml.checked_fragments(
        root, item.original
    ):
        raise ValueError("The final package changed the verified OCP geometry")
    return [hashlib.sha256(part).hexdigest() for part in item.updated]


_BG = ("bgj190_p50_pct", "bgj190_p95_pct", "straight_alt_rate")
_STRAIGHT = {"kappa_p50": 0.00015, "kappa_p95": 0.00085, "chord_max_m": 1.0, "sign_flips_per_100m": 0.35}


def _quality(root, locked):
    g = line_metrics.read_aispline_corridor_geometry(root)
    line = g["racing_points"]
    centre = g["points"] + g["normals"] * g["white_line"].mean(axis=1, keepdims=True)
    bg = line_metrics.evaluate_buildgraph_audit(line, protected_mask=locked)
    return dict(buildgraph=bg, straights=line_metrics.evaluate_straight_discipline(line, ref_points_3d=centre))


def _shape_failures(before, after):
    failed = []
    if not all(
        math.isfinite(q["buildgraph"][k]) for q in (before, after) for k in _BG
    ) or not gate_transfer._passes_buildgraph(before["buildgraph"], after["buildgraph"]):
        failed.append("buildgraph")
    for key, limit in _STRAIGHT.items():
        prior, current = (q["straights"][key] for q in (before, after))
        if not math.isfinite(prior) or not math.isfinite(current) or current > max(limit, prior):
            failed.append(key)
    return failed


def _summary(quality):
    return dict(
        buildgraph={k: quality["buildgraph"][k] for k in _BG},
        straights={k: quality["straights"][k] for k in _STRAIGHT},
        checks={k: v for k, v in quality["pass_gates"].items() if k != "beats_min_curvature"},
    )


def _held_straight(quality, line):
    """Retain the worst bowed straight, including wrapped intervals, if its behavior is at risk."""
    rows = quality["straights"]["segments"]
    if not rows:
        return None
    worst = max(rows, key=lambda row: row["chord_max_m"])
    curve = line_metrics.sample_buildgraph_uniform(line)
    return (
        np.mod(curve["gate_stations_m"] - worst["s_start_m"], curve["total_length_m"]) <= worst["trimmed_length_m"]
    )


def _smooth(points, axis, x, locked, damp):
    """Regularised least squares on signed knot jumps, limited to already moved gates."""
    from scipy.sparse.linalg import lsmr

    probe = {}
    line_metrics.evaluate_buildgraph_audit(points, protected_mask=locked, probes=probe)
    ids = np.flatnonzero(probe["active"])
    free = (np.abs(x) >= 0.001) & ~locked
    if not len(ids) or not np.any(free):
        return None
    jac, value = native_pace._jump_jacobian(points, axis, ids)
    # J is in percentage points per metre. Only reduce the tail above the
    # established 35% knot-jump warning. No changes to the audit population.
    target = np.clip(value, -35.0, 35.0) - value
    step, reason, *_ = lsmr(jac[:, free], target, damp=damp, atol=1e-10, btol=1e-10)
    if reason not in (1, 2, 4, 5) or not np.isfinite(step).all():
        return None
    delta = x.copy()
    delta[free] += np.clip(step, -0.10, 0.10)
    return delta


def _variants(study, solution, original, baseline, attempts):
    """A transfer must pass the existing strict shape checks even after a local adjustment."""
    yield "native", solution
    flags = _shape_failures(baseline, _quality(solution, study.locked))
    if not flags and attempts[-1]["reason"] not in ("forward_progress", "quality"):
        return
    sampler = study.model["trn_sampler"]
    normals, line = original["normals"], original["racing_points"]
    axis = normals / np.linalg.norm(normals[:, ::2], axis=1)[:, None]
    floor, _, ok = sampler.query(line[:, ::2], ref_y=line[:, 1])
    eligible = ok & np.isfinite(floor) & ~study.locked
    initial = gate_transfer.measured_offsets(original, line_metrics.read_aispline_corridor_geometry(solution))

    def measure(x):
        if x is None:
            return None
        x[abs(x) < 0.001] = 0.0
        if not np.any(x):
            return None
        points, valid, _ = native_pace.measure_section(line, axis, x, sampler, floor, eligible, surface_3d=True)
        if not valid[x != 0].all():
            return None
        n = gate_transfer.compute_shifted_normals(original, x, points, sampler)
        doc, _ = gate_transfer.section_document(study.root, original, x, points, normals=n)
        return doc

    protect = _held_straight(baseline, line) if set(flags) & _STRAIGHT.keys() else None
    for ramp in (6, 4, 8, 12) if protect is not None else (0,):
        x = initial.copy()
        doc = solution
        if ramp:
            x *= native_pace._pin_ramp(study.locked | protect, ramp_gates=ramp)
            doc = measure(x)
            if doc is None:
                attempts.append(dict(mode=f"retain-{ramp}", reason="surface"))
                continue
            yield f"retain-{ramp}", doc
        if "buildgraph" not in _shape_failures(baseline, _quality(doc, study.locked)):
            continue
        points = line_metrics.read_aispline_corridor_geometry(doc)["racing_points"]
        for damp in (400.0, 200.0, 800.0):
            name = f"retain-{ramp}-smooth-{int(damp)}"
            revised = measure(_smooth(points, axis, x, study.locked, damp))
            if revised is not None:
                yield name, revised
            else:
                attempts.append(dict(mode=name, reason="no_measured_correction"))

    # Independent edit groups are separated by a complete unchanged cubic.
    # Try keeping each whole section stationary, with a bounded line search
    # on the rest. No isolated toggles inside a four-gate support.
    clean = initial.copy()
    clean[np.abs(clean) < 0.001] = 0.0
    groups = gate_transfer._motion_components(clean)
    if len(groups) > 1:
        for indices in sorted(groups, key=lambda group: -float(np.linalg.norm(clean[group])))[:8]:
            for factor in (1.0, 0.75, 0.5):
                x = clean * factor
                x[indices] = 0.0
                revised = measure(x)
                if revised is not None:
                    yield f"restore-section-{indices[0]}-scale-{factor:g}", revised


def _admit(study, original, root, attempt):
    proof, line, readback = trajectory._readback(study, root)
    if not proof["gates_shifted"]:
        attempt.update(reason="no_shift")
        return None
    try:
        bound = forward_bound(study.line, line)
    except ValueError as exc:
        attempt.update(reason="forward_progress", detail=str(exc))
        return None
    saved = line_metrics.read_aispline_corridor_geometry(readback)
    shift = gate_transfer.measured_offsets(original, saved)
    model = {
        k: study.model[k]
        for k in (
            "trn_source",
            "ensemble",
            "peloton",
            "wing_setup",
            "barometric_pressure",
            "fuel_kg",
            "xmode_source",
            "maintrack_spline_pts",
        )
    }
    evaluated = {}
    winner, _, _, checks = gate_transfer.select(
        study.root,
        readback,
        shift,
        shift,
        {},
        guard=_guard_shifted_gate_planes,
        sampler=study.model["trn_sampler"],
        protected=study.locked,
        need=1.0,
        model=model,
        optimize_pace=True,
        verify_pace=True,
        finalists=[("readback", readback)],
        evaluated=evaluated,
    )
    attempt.update(reason=checks["reason"], forward_lower_bound=bound)
    if checks["reason"] != "accepted" or winner is not readback:
        return None
    required = ("phase", "native_controller", "nyquist_cubic", "straight_discipline", "race_roster")
    if (
        not checks.get("support", {}).get("checked_probes")
        or not all(checks.get(k, {}).get("passed") for k in required)
        or not math.isfinite(checks["conservative_delta_s"])
        or checks["conservative_delta_s"] >= 0
    ):
        attempt.update(reason="incomplete_verification")
        return None
    before, after = evaluated["baseline"], evaluated["selected"]
    regressions = _shape_failures(before, after)
    for k in ("corridor_safety", "straight_discipline", "buildgraph_smooth", "crest_no_liftoff"):
        if (before["pass_gates"][k] or k == "crest_no_liftoff") and not after["pass_gates"][k]:
            regressions.append(k)
    if regressions:
        attempt.update(reason="quality", failures=regressions)
        return None
    contact = _contact(study, readback, saved)
    del checks["attempts"]
    laps = dict(
        before_s=before["qss_3d"]["weighted_lap_s"],
        after_s=after["qss_3d"]["weighted_lap_s"],
        before_by_class_s=before["qss_3d"]["class_lap_times_s"],
        after_by_class_s=after["qss_3d"]["class_lap_times_s"],
    )
    laps["delta_s"] = laps["after_s"] - laps["before_s"]
    if not math.isfinite(laps["delta_s"]) or laps["delta_s"] >= 0:
        attempt.update(reason="not_faster")
        return None
    evidence = dict(
        geometry_sha256=geometry_stamp(readback),
        gate_validation=proof,
        forward_lower_bound=bound,
        before=_summary(before),
        after=_summary(after),
        contact=contact,
        laps=laps,
        verification=checks,
        protected_gate_ids=study.report["protected_gate_ids"],
        original_m=study.line,
        candidate_m=line,
        offsets_m=shift,
        gate_ids=original["ids"],
    )
    return readback, evidence


def _contact(study, readback, saved):
    """Count actual warnings after transfer, without reusing any input sample."""
    from . import pace_guard

    def gates(root):
        return {int(g.get("id")): ET.tostring(g) for g in root.find("gates")}

    old, new = gates(study.root), gates(readback)
    ids = np.asarray(saved["ids"])
    moved = np.array([old[k] != new[k] for k in ids])
    if np.any(moved & study.locked):
        raise ValueError("A protected pit gate was edited")
    changed = moved | np.roll(moved, 1) | np.roll(moved, -1) | np.roll(moved, -2)
    masks, audits, valid = pace_guard._probe(saved, study.model["trn_source"], 1.0, ocp.DEFAULT_MAX_KERB_ENCROACH_M)
    if (
        not valid
        or len(audits) != 4
        or any(a.get("trn_checked_samples", 0) <= 0 for a in audits)
        or not {"unsupported", "raised", "missing", "gates", "planning"} <= masks.keys()
        or any(mask.shape != moved.shape or mask.dtype != np.bool_ for mask in masks.values())
    ):
        raise ValueError("Unverified surface after native transfer")
    inherited = {}
    for key, mask in masks.items():
        if np.any(mask & (moved if key == "gates" else changed)):
            raise ValueError("Unverified contact on a modified native segment")
        inherited[key] = ids[mask].tolist()
    return dict(
        changed_segments=int(changed.sum()),
        passed=True,
        all_supported=not any(inherited.values()),
        unchanged_findings=inherited,
        probes=sum(a["trn_checked_samples"] for a in audits),
    )


class Rejected(ValueError):
    """A completed solver run without a safe, repeatable native improvement."""

    def __init__(self, report, reason):
        super().__init__(reason)
        self.report = trajectory._values(dict(report, status="Rejected", reason=reason))


def optimize(package, game, target, build, layout, *, progress=None):
    """Select a checked line before constructing any physics grid or strategy job."""
    start = time.perf_counter()
    build.require("trajectory")
    if not ocp.has_casadi():
        raise ValueError(
            "The guided run requires CasADi and IPOPT. Use the complete Windows preview or install the solver."
        )
    if progress:
        progress(0, 0, "Preparing measured OCP")
    study = trajectory._bind(package, game, target, build, backend="casadi")
    if not study.report["coverage"] or not all(row["stock_complete"] for row in study.report["coverage"].values()):
        raise ValueError("Full OCP application requires the complete native racing roster")
    if progress:
        progress(0, 0, "Optimizing racing line and transferring gates")
    solution, result = ocp.solve_and_shift_aispline(study.root, optimize_pace=True, **study.model)
    transfer = result.metrics["transfer"]
    fold = result.metrics.get("gate_shift", {}).get("solver_min_fold_factor", result.min_fold_factor)
    attempts = []
    report = dict(
        schema="measured-application/1",
        settings=study.report["settings"],
        inputs=study.report["source_hashes"],
        solver=dict(
            backend=result.backend_used,
            tier=result.solver_tier,
            status=result.solver_status,
            converged=result.converged,
            warmstart_fallback=result.fell_back_to_warmstart,
            iterations=result.iterations,
            minimum_fold_factor=fold,
        ),
        proposal=dict(
            method=transfer["method"],
            reason=transfer["reason"],
            gates=transfer["applied_gates"],
            checks=result.metrics["pass_gates"],
            min_curvature_s=result.lap_time_min_curv_qss_s,
        ),
        applied=False,
        attempts=attempts,
    )
    if (
        result.backend_used != "casadi"
        or not result.converged
        or result.fell_back_to_warmstart
        or fold is None
        or not math.isfinite(fold)
        or fold < ocp.FOLD_EPS
    ):
        raise Rejected(report, "OCP did not converge with a verified fold margin")
    if transfer["reason"] != "accepted" or not transfer["applied_gates"]:
        raise Rejected(report, "Native OCP transfer refused: " + transfer["reason"])
    baseline = _quality(study.root, study.locked)
    original = line_metrics.read_aispline_corridor_geometry(study.root)
    for name, candidate in _variants(study, solution, original, baseline, attempts):
        if progress:
            progress(0, 0, "Verifying transferred line")
        attempt = dict(mode=name)
        attempts.append(attempt)
        flags = _shape_failures(baseline, _quality(candidate, study.locked))
        if flags:
            attempt.update(reason="shape", failures=flags)
            continue
        admission = _admit(study, original, candidate, attempt)
        if admission is None:
            continue
        root, evidence = admission
        package.roots["AISplineData"] = root
        layout_guards.validate(package)
        layout["changes"].append(
            dict(resource="AISplineData", operation="ocp", gates=evidence["gate_validation"]["gates_shifted"])
        )
        return trajectory._values(
            dict(report, **evidence, status="Verified", selected=name, elapsed_s=time.perf_counter() - start)
        )
    raise Rejected(report, "No verified OCP improvement. Last check: " + attempts[-1]["reason"])
