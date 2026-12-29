"""F1 25 application operations. Keep package IO and UI code out of the embedded worker."""

from dataclasses import asdict
from functools import partial
import hashlib
import json
import math
import re
import time

from . import CLASSES, F125
from .reference_tracks import TRACKS


QUALIFYING_CLASSES = (*CLASSES, "f2_2024", "f2_2026")
DESCRIPTION = dict(
    game=F125.game,
    adapter=F125.version,
    title="F1 25",
    status="experimental",
    classes=CLASSES,
    project_format=F125.project_format,
    reference_layouts=TRACKS,
    recorded_telemetry=("aligned-si/1", "ai-5m-median/1", "qualifying-paired/1"),
    qualifying_classes=QUALIFYING_CLASSES,
    wing_options=("very_low", "low", "medium", "high", "very_high"),
    requires={
        "profiles": ("profiles",),
        "generate": ("native_brakes", "native_vp"),
        "trajectory": ("trajectory",),
        "strategy": ("native_brakes", "native_vp", "measured", "strategy"),
        "export": ("export", "native_brakes", "native_vp", "measured", "strategy"),
        "apply": ("trajectory", "export", "native_brakes", "native_vp", "measured", "strategy"),
        "native-reference": ("native_reference",),
        "pit-audit": ("pit_clearance",),
    },
)


def resolve(game, name):
    """Only registered operations can cross the adapter boundary."""
    if name in ("auto_game", "discover", "probe"):
        from .installation import discover, probe, unique

        if name == "auto_game":
            return lambda: unique(discover(game))

        return partial(discover if name == "discover" else probe, game)
    if name == "detect":
        return game.detect
    if name in ("inspect", "validate", "optimize", "profiles"):
        return partial(_package, game, name)
    if name == "pit-audit":
        from .pit_audit import audit

        return partial(audit, game)
    if name == "native-reference":
        from .reference import reference

        return partial(reference, game)
    if name == "trajectory":
        from .trajectory import trajectory

        return trajectory
    if name in ("export", "apply"):
        from ...swofty_export import export

        if name == "apply":
            return _apply_all
        return export
    if name in ("generate", "strategy"):
        from .native import generate

        return _strategy if name == "strategy" else generate
    if name == "qualifying":
        return partial(_qualifying, game)
    if name == "ai_cohort":
        from .line_telemetry import compare_samples

        return compare_samples
    raise ValueError(f"Unsupported operation {name} for {game.game}")


def _apply_all(path, game, destination, *, progress=None, plot_data=False, require_pit_clearance=False,
               expected_source=None, keep_pit_line=False, keep_guidance=False):
    """The guided action always requires an accepted trajectory and the complete measured fleet."""
    from ...swofty_export import export

    return export(
        path,
        game,
        destination,
        optimize_line=True,
        fit_pit=not keep_pit_line,
        driver_guidance=not keep_guidance,
        expected_source=expected_source,
        repair_pit=True,
        repair_zones=True,
        align_controllers=True,
        progress=progress,
        plot_data=plot_data,
        require_pit_clearance=require_pit_clearance,
    )


def _strategy(path, game, *, mode="measured", strategy=True, **options):
    from .native import generate

    if not strategy or mode != "measured":
        raise ValueError("Strategy requires measured mode")
    return generate(path, game, strategy=True, mode=mode, **options)


def _package(game, op, package_path, *, directory=None, classes=None, plot_data=False, progress=None, **options):
    from ...swofty import inspect
    from ...jobs import checkpoint
    from .analysis import candidate, main_grid, profiles, route_view

    start = time.perf_counter()
    if progress:
        progress(0, 0, "Checking package contents")
    package = inspect(package_path)
    result = package.summary()
    result["timing_s"] = dict(inspect=time.perf_counter() - start)
    if op == "inspect":
        if plot_data and "AISplineData" in package.roots:
            try:
                result["plot"] = route_view(package.roots["AISplineData"])
            except (KeyError, AttributeError, IndexError, TypeError, ValueError):
                result["warnings"] = ["Cannot plot this route. Run validate for the first geometry error."]
        return result
    if op == "validate":
        checkpoint(progress, "layout", report=result)
        grid = main_grid(package)
        if plot_data:
            result["plot"] = route_view(package.roots["AISplineData"], grid)
        result.update(
            length_m=grid["length_m"],
            status="Passed" if not result["missing"] else "Failed",
            scope="ZIP metadata, ERP index, selected BXML checksums, resource presence and main route only",
        )
        return result
    if op == "optimize":
        checkpoint(progress, "ocp")
        result.update(candidate(package))
        return result
    if op != "profiles":
        raise ValueError(f"Unknown package action {op}")
    checkpoint(progress, "game", report=result)
    build = game.detect(directory)
    build.require("profiles")
    start = time.perf_counter()
    if progress:
        progress(0, 0, "Reading vehicle data")
    fleet = game.fleet(directory, classes or build.classes)
    result["timing_s"]["vehicles"] = time.perf_counter() - start
    start = time.perf_counter()
    result.update(profiles(package, fleet, progress=progress, **options))
    result["timing_s"]["solve"] = time.perf_counter() - start
    result["build"] = asdict(build)
    result["cache_key"] = build.cache_key(
        {"package": result["package_sha256"], **{k: row["vtf_sha256"] for k, row in result["profiles"].items()}},
        result["settings"],
    )
    return result


def _qualifying(
    game,
    *,
    baseline_run,
    candidate_run,
    track,
    category,
    length_m,
    predicted_gain=None,
    finish_plane=None,
    segments=None,
    progress=None,
):
    """Use only the explicit paths supplied by the caller. Never follow capture paths from a report."""
    from . import pace_evidence

    if category not in QUALIFYING_CLASSES:
        raise ValueError("Unsupported qualifying class")

    if not re.fullmatch(r"[a-z0-9_]{1,72}", track) or not 1 <= length_m <= 50_000:
        raise ValueError("Provide a native track code and length in metres")
    before, after = baseline_run, candidate_run
    if not 1 <= len(before) <= 8 or not 1 <= len(after) <= 8:
        raise ValueError("Use one to eight sessions per side")
    if predicted_gain is not None and not math.isfinite(predicted_gain):
        raise ValueError("Expected finite predicted gain")
    contexts = {}
    files = {}

    def metadata(path):
        with path.open("rb") as stream:
            raw = stream.read((8 << 20) + 1)
        if len(raw) > 8 << 20:
            raise ValueError("Telemetry metadata exceeds 8 MiB")
        inputs = json.loads(
            raw,
            object_pairs_hook=pace_evidence._unique,
            parse_constant=pace_evidence._number,
            parse_float=pace_evidence._number,
        )
        if not isinstance(inputs, dict):
            raise ValueError("Expected telemetry metadata object")
        return inputs, hashlib.sha256(raw).hexdigest()

    for side, pairs in (("before", before), ("after", after)):
        records = []
        for src, context in pairs:
            if src.resolve().suffix.lower() not in (".gz", ".jsonl") or not src.is_file():
                raise ValueError("Select an explicit packets.bin.gz or capture.jsonl file")
            doc, digest = metadata(context)
            if not doc.get("session_uid"):
                raise ValueError("Declare the recorded session_uid explicitly")
            records.append(doc)
            files.setdefault(side, []).append(digest)
        contexts[side] = records
    options = {}
    for key, path in (("finish_plane", finish_plane), ("segments", segments)):
        if path is not None:
            options[key], files[key] = metadata(path)

    if progress:
        progress(0, 0, "Verifying input declarations")
    comparison = pace_evidence.compare(
        [p[0] for p in before],
        [p[0] for p in after],
        track=track,
        package=category + "_vehicle_package",
        native_length=length_m,
        predicted_gain_s=predicted_gain,
        before_context=contexts["before"],
        after_context=contexts["after"],
        progress=progress,
        **options,
    )
    status = comparison["status"]
    outcome = {
        "insufficient_data": "Failed",
        "inconclusive": "Inconclusive",
        "slower": "Failed",
        "faster": "Review",
    }[status]
    return dict(
        status=outcome,
        game=game.game,
        adapter=game.version,
        track=track,
        evidence=comparison,
        method="qualifying-paired/1",
        metadata_sha256=files,
        applied=False,
        settings=dict(category=category, length_m=length_m, predicted_gain_s=predicted_gain),
        scope="Recorded offline qualifying only. UDP does not authenticate installed content. "
        "Results describe the declared comparison and cannot accept a model or candidate.",
    )
