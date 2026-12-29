"""Read-only installed reference experiment, RFC 0003. Never publishes game data."""

from __future__ import annotations

from dataclasses import asdict
from collections import Counter
import statistics
import time
from types import SimpleNamespace


from ...experiments.measure import environment, peak_bytes
from ...experiments.metrics import transfer
from ...jobs import Cancelled
from . import CLASSES, conditions, formats, native, strategy_job, vp_times
from . import reference_inputs as inputs, reference_metrics as metrics

PROTOCOL = "cbf342d6f9fbb9fa80f2b7b6d4129f053be5319a"
SCHEMA = "installed-references/1"


def selection(tracks, all_tracks):
    if all_tracks and tracks:
        raise ValueError("Choose either specific tracks or all tracks")
    codes = inputs.TRACKS if all_tracks else tuple(tracks or inputs.DEFAULT_TRACKS)
    if len(codes) != len(set(codes)) or not set(codes) <= set(inputs.TRACKS):
        raise ValueError("Use distinct registered track codes")
    return codes


def _vehicle(layout, car, records, strategy, key, repeats, plot_data):
    start = time.perf_counter()
    cc = layout.conditions
    cap, options, note = cc.for_vehicle(records, car)
    source = vp_times.decode(records["VPTimes"]["data"][0])
    outputs, report = native._solve_vehicle(
        records,
        car,
        layout.geometry,
        cc.grids,
        cap=cap,
        wing=cc.wing,
        pressure=cc.pressure,
        options=options,
        added_ids=frozenset(),
        installed_reference=True,
    )
    generated = vp_times.decode(outputs["vp_times"])
    deployed = report["deploy"] or {}
    alignment = report["input_alignment"]
    reasons = []
    if alignment["missing_markers"] or alignment["unaddressed_markers"]:
        reasons.append("Brake markers differ from the installed layout")
    if not alignment["main_matches"]:
        reasons.append("Incompatible main VP axis. Reconstruction only")
    if deployed.get("remaining_final", 0) or deployed.get("remaining_physical", 0):
        reasons.append("Generated deployment above budget")
    if car.has_ers and not {"remaining_final", "remaining_physical", "budget_j"} <= deployed.keys():
        reasons.append("Missing deployment evidence")
    row = dict(
        inputs=report["source"],
        outputs=report["artifacts"],
        pit_limit_mps=cap,
        controllers=note,
        base_mass_kg=car.base_mass_kg,
        vtf_sha256=car.vtf_binary_sha256,
        rows=report["rows_per_block"],
        states=report["physics_states"],
        brake_markers=report["brake_markers"],
        generated_limiter=dict(max_mps=report["max_limited_mps"], intervals=report["limiter_intervals"]),
        input_alignment=alignment,
        deploy={
            k: deployed[k]
            for k in (
                "budget_j",
                "basis",
                "anchors",
                "remaining_final",
                "remaining_physical",
                "peak_final_j",
                "peak_physical_j",
                "required_exceeding",
                "required_physical",
                "unmet_peak_j",
                "unmet_segments",
            )
            if k in deployed
        },
        generated_samples=report["samples"],
    )
    if alignment["main_matches"]:
        row["installed_limiter"] = metrics.installed_limiter(source, layout, cap)
        row["clocks"] = metrics.clocks(source, generated)
        row["brakes"] = metrics.brakes(
            formats.parse_bxml(records["AIBrakeSettings"]["data"][0]),
            formats.parse_bxml(outputs["brakelinesettings"]),
        )
        row["anchors"] = metrics.anchors(layout, car, source, generated, repeats, plot_data=plot_data)
    records, endpoint = metrics.diagnostic_strategy_inputs(records, car.car)
    if endpoint:
        alignment["wear_endpoints"] = endpoint
        reasons.append("Duplicate installed wear endpoints")
    strategy.job.inputs[key] = records
    try:
        blobs, checks = strategy.solve(key, outputs["vp_times"])
        row["strategy"] = (
            metrics.strategy(records, car.car, blobs, checks)
            if alignment["main_matches"]
            else dict(sha256={k: native.digest(v) for k, v in blobs.items()})
        )
    finally:
        del strategy.job.inputs[key]
    if "boost" in row["strategy"] and not row["strategy"]["boost"]["ch0_resolved"]:
        reasons.append("Unresolved boost markers")
    row["elapsed_s"] = time.perf_counter() - start
    return dict(
        **row,
        reasons=reasons,
        status="Failed" if reasons else "Passed" if layout.report["panel"] == "measured" else "Inconclusive",
    )


def _failure(exc):
    return dict(status="Failed", error_type=type(exc).__name__, reason=str(exc)[:240])


def _circuit(layout, root, code, cars, repeats, include_partial, progress, done, total, plot_data=False):
    if layout.report["panel"] == "partial" and not include_partial:
        return dict(
            **layout.report,
            status="Inconclusive",
            reason="Incomplete classified TRN coverage",
            results={key: dict(status="Not Tested") for key in cars},
        )
    job = SimpleNamespace(
        package=layout.package, geometry=layout.geometry, conditions=layout.conditions, inputs={}, cars=cars
    )
    strategy = strategy_job.Strategy(job)
    results = {}
    for i, (key, car) in enumerate(cars.items()):
        if progress:
            progress(done + i, total, code + " / " + key)
        try:
            records = inputs.vehicle_inputs(root, code, key)
            results[key] = _vehicle(layout, car, records, strategy, key, repeats, plot_data)
        except Cancelled:
            raise
        except (ValueError, TypeError, KeyError, OSError, ArithmeticError, RuntimeError, IndexError) as error:
            results[key] = _failure(error)
    states = {r["status"] for r in results.values()}
    return dict(
        **layout.report,
        results=results,
        status="Failed" if "Failed" in states else "Passed" if states == {"Passed"} else "Inconclusive",
    )


def _cells(circuits, panel):
    for code, track in circuits.items():
        for key, row in track["results"].items():
            section = "rejected" if row["status"] == "Failed" else track.get("panel")
            if "anchors" not in row or section != panel:
                continue
            category = key.split("/")[0].removesuffix("_vehicle_package")
            for condition, anchor in row["anchors"]["conditions"].items():
                for model, item in anchor["models"].items():
                    yield dict(
                        track=code,
                        family=code.removesuffix("_reverse"),
                        category=category,
                        condition=condition,
                        team=key.split("/")[1],
                        model=model,
                        error=item["speed_mps"],
                    )


def _summary(cells):
    result = {}
    for category, condition, model in sorted({(x["category"], x["condition"], x["model"]) for x in cells}):
        rows = [x for x in cells if (x["category"], x["condition"], x["model"]) == (category, condition, model)]
        worst = max(rows, key=lambda x: x["error"]["rmse"])
        result["/".join((category, condition, model))] = dict(
            count=len(rows),
            mean_mae_mps=statistics.mean(r["error"]["mae"] for r in rows),
            mean_rmse_mps=statistics.mean(r["error"]["rmse"] for r in rows),
            worst_rmse_mps=worst["error"]["rmse"],
            worst_case=worst["track"] + "/" + worst["team"],
        )
    return result


def summarize(circuits):
    counts = Counter(r["status"] for t in circuits.values() for r in t["results"].values())
    status = (
        "Failed" if counts["Failed"] else "Passed" if counts["Passed"] == sum(counts.values()) else "Inconclusive"
    )
    measured = list(_cells(circuits, "measured"))
    partial = list(_cells(circuits, "partial"))
    folds = transfer(measured)
    return dict(
        status=status,
        checks=dict(counts),
        planned=sum(counts.values()),
        measured=_summary(measured),
        partial=_summary(partial),
        rejected=_summary(list(_cells(circuits, "rejected"))),
        folds=folds,
        transfer_complete=status == "Passed"
        and bool(folds)
        and all(f["same_class"] and f["other_classes"] for f in folds),
        promotion="Inconclusive",
        driving="Not Tested",
    )


def reference(
    adapter,
    game,
    *,
    tracks=None,
    all_tracks=False,
    all_teams=False,
    repeats=3,
    include_partial=False,
    plot_data=False,
    progress=None,
):
    if type(repeats) is not int or not 3 <= repeats <= 20:
        raise ValueError("Use 3 to 20 QSS repeats")
    codes = selection(tracks, all_tracks)
    build = adapter.detect(game)
    build.require("native_reference")
    root, db, signature = conditions.track_database(game)
    fleet = adapter.fleet(game, CLASSES)
    cars = inputs.cohort(fleet, all_teams)
    groups = sorted(fleet)
    circuits = {}
    total = len(cars) * len(codes)
    command = ["f1-ai", "native-reference", "--game", "<local>", "--repeats", str(repeats)]
    if all_teams:
        command.append("--all-teams")
    if include_partial:
        command.append("--include-partial")
    if plot_data:
        command.append("--plot-data")
    for code in codes:
        command.extend(["--track", code])
    for i, code in enumerate(codes):
        done = i * len(cars)
        if progress:
            progress(done, total, code + " / layout")
        try:
            layout = inputs.load_layout(root, db, signature, code, groups)
            circuits[code] = _circuit(
                layout, root, code, cars, repeats, include_partial, progress, done, total, plot_data
            )
        except Cancelled:
            raise
        except (ValueError, TypeError, KeyError, OSError, ArithmeticError, RuntimeError, IndexError) as error:
            circuits[code] = dict(**_failure(error), results={k: _failure(error) for k in cars})
    if progress:
        progress(total, total, "Summarizing reference comparisons")
    return dict(
        schema=SCHEMA,
        protocol=PROTOCOL,
        build=asdict(build),
        database_sha256=signature,
        compounds=inputs.compound_digests(root, groups),
        environment=environment(),
        qss_repeats=repeats,
        command=command,
        seed=None,
        models=metrics.LAWS,
        circuits=circuits,
        peak_bytes=peak_bytes(),
        **summarize(circuits),
    )
