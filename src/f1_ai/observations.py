"""Offline observations. No fitted value is written back to a solver or package."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

import numpy as np


def _profile(report, car):
    try:
        stations = np.asarray(report["stations_m"], float)
        speed = np.asarray(report["profiles"][car]["speed_mps"], float)
        length = float(report["length_m"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Select one available vehicle from a speed profile report") from exc
    if (
        not 1 <= length <= 50_000
        or stations.ndim != 1
        or len(stations) < 2
        or speed.shape != stations.shape
        or not np.isfinite(stations).all()
        or not np.isfinite(speed).all()
        or np.any(speed < 0.0)
        or np.any(speed > 65535.0 / 3.6)
        or stations[0] != 0.0
        or np.any(np.diff(stations) <= 0.0)
        or stations[-1] > length
    ):
        raise ValueError(
            "Expected speeds in the unsigned 16-bit km/h range and an increasing profile axis from zero"
        )
    if stations[-1] == length:
        if speed[-1] != speed[0]:
            raise ValueError("Inconsistent duplicated finish speed")
        stations, speed = stations[:-1], speed[:-1]
    if len(stations) < 2:
        raise ValueError("Provide two distinct stations before the finish line")
    return stations, speed, length


def _metrics(residual):
    values = np.asarray(residual, float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite residuals")
    return dict(
        samples=len(values),
        mae_mps=float(abs(values).mean()),
        rmse_mps=float(np.sqrt(np.mean(values**2))),
        max_error_mps=float(abs(values).max()),
        bias_mps=float(values.mean()),
    )


def aligned(csv_path, report, car):
    """Match one independently aligned lap. Distances and speeds are in SI units."""
    stations, speed, length = _profile(report, car)
    with Path(csv_path).open("rb") as stream:
        raw = stream.read((16 << 20) + 1)
    if len(raw) > 16 << 20:
        raise ValueError("Telemetry larger than 16 MiB")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or ()
    if len(fields) != len(set(fields)) or not {"distance_m", "speed_mps"} <= set(fields):
        raise ValueError("Expected unique distance_m and speed_mps columns")
    pairs = []
    for row in reader:
        if None in row or len(pairs) >= 500_000:
            raise ValueError("Too many telemetry samples or extra CSV columns")
        pairs.append((float(row["distance_m"]), float(row["speed_mps"])))
    rows = np.asarray(pairs)
    if (
        len(rows) < 2
        or not np.isfinite(rows).all()
        or (rows < 0.0).any()
        or (rows[:, 1] > 65535.0 / 3.6).any()
        or (np.diff(rows[:, 0]) <= 0.0).any()
        or rows[-1, 0] > length
    ):
        raise ValueError("Provide one increasing lap in SI units inside the modeled distance")
    s, observed = rows.T
    predicted = np.interp(s, np.r_[stations, length], np.r_[speed, speed[0]])
    # Keep every sample in the metrics. Limit only the optional graph payload.
    show = np.unique(np.linspace(0, len(s) - 1, min(len(s), 10_000), dtype=int))
    return dict(
        **_metrics(predicted - observed),
        status="Inconclusive",
        applied=False,
        method="aligned-si/1",
        sign="model_minus_observed",
        input_sha256=hashlib.sha256(raw).hexdigest(),
        samples_m=s[show].tolist(),
        measured_mps=observed[show].tolist(),
        predicted_mps=predicted[show].tolist(),
        graph_decimated=len(show) < len(s),
        scope="Caller-aligned distances. Session, vehicle and conditions need independent review.",
    )


def capture_comparison(live, validation, report, car, *, calibrate=False, progress=None):
    """Compare AI cohort medians on measured bins. Never label them a team's observed performance."""
    from .games.f1_25.line_telemetry import compare_samples

    reference = _profile(report, car)
    package, slash, team = car.partition("/")
    if report.get("game") != "f1_25" or not slash or not team:
        raise ValueError("Select one F1 25 VTF profile for the comparison")
    if calibrate and not validation:
        raise ValueError("Calibration requires a separate validation session")
    traces = {}
    observed = compare_samples(
        live, *reference, validation=validation, package=package, traces=traces, progress=progress
    )

    def summarize(group):
        return dict(
            sessions=len(group["sessions"]),
            clean_laps=group["clean_laps"],
            observed_bins=group["observed_bins"],
            total_bins=group["total_bins"],
            mae_kmh=group["mae_kmh"],
            rms_kmh=group["rms_kmh"],
            bias_kmh=group["bias_kmh"],
        )

    def errors(kind):
        return np.asarray(traces[kind]["residual_kmh"]) / 3.6

    summary = dict(
        **_metrics(errors("train")),
        status="Inconclusive",
        applied=False,
        method="ai-5m-median/1",
        sign="observed_minus_model",
        train=summarize(observed),
        traces=traces,
        training_sha256=[observed["inputs"][str(Path(p).resolve())] for p in live],
        validation_sha256=[observed["inputs"][str(Path(p).resolve())] for p in validation],
        scope="Recorded AI cohort against one VTF profile by lap fraction. No inferred team, "
        "track identity, identical setup or local trajectory. Each lap has one vote per observed bin.",
    )
    if validation:
        summary["validation"] = summarize(observed["validation"])
    if calibrate:
        # A constant offset is the L1 minimizer on training residuals. Estimate once.
        offset = float(np.median(errors("train")))
        holdout = errors("validation")
        reference_speeds = reference[1]
        feasible = bool(np.min(reference_speeds + offset) >= 0.0)
        summary["calibration"] = dict(
            model="constant-speed-residual/1",
            evidence="Diagnostic Only",
            applied=False,
            offset_mps=offset,
            fitted_on="training_only",
            feasible=feasible,
            validation_before=_metrics(holdout),
            validation_after=_metrics(holdout - offset) if feasible else None,
            scope="Out-of-session error only. No causal inference or automatic adjustment.",
        )
    return summary


def telemetry(args, report, progress=None):
    if args.format == "aligned":
        if args.additional or args.validation or args.calibrate:
            raise ValueError("Multiple recordings and calibration require --format ai")
        data = aligned(args.csv, report, args.car)
    else:
        data = capture_comparison(
            [args.csv, *args.additional],
            args.validation,
            report,
            args.car,
            calibrate=args.calibrate,
            progress=progress,
        )
    data["reference"] = dict(
        vehicle=args.car,
        length_m=float(report["length_m"]),
        profile_sha256=hashlib.sha256(
            json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
    )
    return data


def qualifying(args, progress=None):
    """Use only the explicit paths supplied by the caller. Never follow capture paths from a report."""
    from .games.f1_25 import pace_evidence, F125

    if not re.fullmatch(r"[a-z0-9_]{1,72}", args.track) or not 1 <= args.length_m <= 50_000:
        raise ValueError("Provide a native track code and length in metres")
    before, after = args.baseline_run, args.candidate_run
    if len(before) > 8 or len(after) > 8:
        raise ValueError("Use one to eight sessions per side")
    if args.predicted_gain is not None and not math.isfinite(args.predicted_gain):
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
    for key in ("finish_plane", "segments"):
        path = getattr(args, key)
        if path is not None:
            options[key], files[key] = metadata(path)

    if progress:
        progress(0, 0, "Verifying input declarations")
    comparison = pace_evidence.compare(
        [p[0] for p in before],
        [p[0] for p in after],
        track=args.track,
        package=args.category + "_vehicle_package",
        native_length=args.length_m,
        predicted_gain_s=args.predicted_gain,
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
        game=F125.game,
        adapter=F125.version,
        track=args.track,
        evidence=comparison,
        method="qualifying-paired/1",
        metadata_sha256=files,
        applied=False,
        settings=dict(category=args.category, length_m=args.length_m, predicted_gain_s=args.predicted_gain),
        scope="Recorded offline qualifying only. UDP does not authenticate installed content. "
        "Results describe the declared comparison and cannot accept a model or candidate.",
    )
