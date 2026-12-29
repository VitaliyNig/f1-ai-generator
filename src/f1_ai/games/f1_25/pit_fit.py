"""Admit a bounded pit correction only after a new measurement of the saved lane.

Each accepted stencil must be entirely clear and steering-feasible. Inherited
violations elsewhere stay in the absolute audit. No track-specific parameters.
"""

import time

import numpy as np

from . import native_ai_curve as curve
from . import pit_sampling, pit_search, pit_transfer


def _sharp(points, target, maximum):
    if maximum["curvature"] <= 1./target:
        return set()
    return {i for i, block in enumerate(curve.coefficients(points), 1)
            if curve.coefficient_max_curvature(block[None])["curvature"] > 1./target}


def _local_check(saved, data, plan, segments, safety, target):
    """Use at least the input sampling density and both sides of every affected knot."""
    ids, lanes = pit_sampling.lane_points(saved)
    if ids != data.ids:
        raise ValueError("Pit order changed after fitting")
    mask = np.isin(np.arange(1, len(ids)-2), segments)
    line = lanes["racing_line"]
    peak = curve.coefficient_max_curvature(curve.coefficients(line)[mask])
    if peak["curvature"] > 1./target:
        raise ValueError("A changed pit cubic still fails the steering bound")
    counts = np.maximum(plan["counts"], pit_sampling.sampling_counts(lanes))
    if counts.sum() > pit_sampling.MAX_SAMPLES:
        raise ValueError("Combined pit readback grid exceeds budget")
    proposal = curve.sample(line, counts=counts, segments=mask)
    p, t = proposal["points"], proposal["tangent"]
    body, _ = safety.body(p, t)
    bad = ~body | ~safety.trackspace(p, t) | ~safety.pit_coverage(p)
    return proposal, bad


def _propose(package, data, plan, safety, target, cap, offsets, active, cuts, record, progress):
    """Use a failed remeasurement to constrain a subsequent proposal, never as approval."""
    trials = record["trials"] = []
    relevant = pit_search.influence(len(data.ids), active.tolist())
    selected = [s for s in cuts if s.segment in relevant]
    for _ in range(4):
        if progress:
            progress(0, 0, "Checking PIT correction")
        update = pit_search.solve(data.points, data.right, data.lower, data.upper, active, target, selected,
                                  junctions=data.junctions)
        if update is None or not np.any(update):
            trials.append(dict(reason="no_feasible_fit"))
            return None
        moved = np.flatnonzero(update).tolist()
        proposal = offsets.copy()
        proposal[active] = update[active]
        root, _, _ = pit_transfer.readback(package, data, proposal, safety.surface, cap=cap)
        segments = sorted(pit_search.influence(len(data.ids), moved))
        check, faults = _local_check(root, data, plan, segments, safety, target)
        trials.append(dict(samples=len(faults), failing=int(faults.sum())))
        if not faults.any():
            return proposal
        extra, blocked = pit_search.sections(check, faults, safety, axes=data.right, limit=48)
        if blocked or not extra:
            trials[-1]["blocked"] = sorted(blocked)
            break
        selected.extend(extra)
    return None


def _candidates(data, plan, faults, maximum, safety, target, report):
    sharp = _sharp(data.points, target, maximum)
    bad = {int(i) for i in plan["segment"][faults]}
    required = bad | sharp
    cuts, frozen = pit_search.sections(plan, faults, safety, axes=data.right)
    report.update(sharp_segments=sorted(sharp), failed_segments=sorted(bad),
                  measured_sections=len(cuts), no_pass_band=sorted(frozen))
    for wanted, active in pit_search.windows(len(data.ids), required, frozen, cuts):
        yield wanted, active, cuts
        # A bend with a steering-only defect can have a safe independent
        # correction even when another defect in the same window is immovable.
        isolated = (wanted & sharp)-bad
        if isolated and isolated != wanted:
            yield from ((part, local, cuts) for part, local in
                        pit_search.windows(len(data.ids), isolated, required-isolated, cuts))


def _confirm(source, candidate, scope, old_bad, new_bad):
    held = ~np.isin(source["segment"], scope)
    kept = ~np.isin(candidate["segment"], scope)
    if any(not np.array_equal(source[k][held], candidate[k][kept]) for k in ("segment", "points", "tangent")):
        raise ValueError("Pit fit changed an unverified interval")
    if not np.array_equal(old_bad[held], new_bad[kept]) or np.any(new_bad[~kept]):
        raise ValueError("Pit readback lost a passing physical check")
    return dict(unchanged_samples=int(held.sum()), original_affected_bad=int(old_bad[~held].sum()),
                verified_samples=int((~kept).sum()), remaining_affected_bad=0)


def propose(package, plan, faults, safety, target, baseline, *, cap, progress):
    """Return a separate fitted root and its verdict, or retain the measured input."""
    from .pit_audit import measure

    started = time.perf_counter()
    report = dict(schema="pit-correction/1", status="Unchanged", accepted=False, attempts=[],
                  search_limit_m=pit_search.MAX_SHIFT, baseline=baseline)
    if baseline["status"] == "Passed":
        report.update(status="AlreadyClear", elapsed_s=0.)
        return report, None
    if progress:
        progress(0, 0, "Searching PIT cross sections")
    maximum = baseline["curvature"]["maximum"]
    try:
        data = pit_transfer.controls(package.roots["AISplineData"])
        offsets = np.zeros(len(data.ids))
        repaired = set()
        for wanted, active, cuts in _candidates(data, plan, faults, maximum, safety, target, report):
            if wanted <= repaired:
                continue
            row = dict(requested_segments=sorted(wanted), accepted=False)
            report["attempts"].append(row)
            try:
                trial = _propose(package, data, plan, safety, target, cap, offsets, active, cuts, row, progress)
            except ValueError as exc:
                row["reason"] = str(exc)
                continue
            if trial is None:
                continue
            offsets = trial
            repaired.update(wanted)
            row["accepted"] = True
        if not np.any(offsets):
            report["elapsed_s"] = time.perf_counter()-started
            return report, None
        if progress:
            progress(0, 0, "Verifying PIT on the complete native axis")
        saved, proof, layout = pit_transfer.readback(package, data, offsets, safety.surface, cap=cap)
        scope = proof["segments"]
        _, revised, peak = pit_sampling.pit_axis(saved)
        corrected = pit_transfer.controls(saved)
        old_radius = pit_transfer.end_radii(data.points, data.junctions)
        new_radius = pit_transfer.end_radii(corrected.points, corrected.junctions)
        if np.any(new_radius < np.minimum(old_radius, target)-1.e-6):
            raise ValueError("Pit fit lost steering feasibility on a main connection")
        proof.update(link_radii_before_m=old_radius.tolist(), link_radii_after_m=new_radius.tolist())
        actual = curve.coefficients(pit_sampling.lane_points(saved)[1]["racing_line"])
        mask = np.isin(np.arange(1, len(data.ids)-2), scope)
        if curve.coefficient_max_curvature(actual[mask])["curvature"] > 1./target:
            raise ValueError("Final pit fit exceeds the steering bound")
        if np.any(plan["counts"][mask] > revised["counts"][mask]):
            _, bad = _local_check(saved, data, plan, scope, safety, target)
            if bad.any():
                raise ValueError("Original pit density reveals residual clearance failures")
        measured, remaining, stats = measure(revised, len(data.ids), safety, progress)
        proof.update(_confirm(plan, revised, scope, faults, remaining))
        if not proof["original_affected_bad"] and not set(scope).intersection(report["sharp_segments"]):
            raise ValueError("Pit fit did not resolve any measured defect")
        absolute = bool(measured["axis_passed"] and peak["curvature"] <= 1./target)
        report.update(status="Corrected" if absolute else "Partial", accepted=True, proof=proof,
                      elapsed_s=time.perf_counter()-started)
        return report, (saved, layout, revised, remaining, peak, measured, stats)
    except ValueError as exc:
        report.update(reason=str(exc), elapsed_s=time.perf_counter()-started)
        return report, None


def tie_to_job(job, repair):
    """Update all consumers of the native gates while retaining the two verified clock grids."""
    from . import line_application, native

    root = job.package.roots["AISplineData"]
    proof = repair["proof"]
    old, grid = job.original_main
    prior = pit_transfer.overlay(old, root, proof["gates"])
    layout = native.layout(job.package)
    if not np.array_equal(layout[2], job.geometry[2]) or layout[3] != job.geometry[3]:
        raise ValueError("Pit fitting changed the TrackSpace clock or limiter")
    job.original_main = prior, grid
    job.geometry = layout
    if job.strategy is not None:
        job.strategy = native.Strategy(job)
    line = job.report["trajectory"]
    line["ocp_geometry_sha256"] = line["geometry_sha256"]
    line["geometry_sha256"] = line_application.geometry_stamp(root)
    job.settings["optimized_line"] = line["geometry_sha256"]
    job.report["layout"]["changes"].append(
        dict(resource="AISplineData", operation="pit_fit", gates=len(proof["gates"]))
    )
