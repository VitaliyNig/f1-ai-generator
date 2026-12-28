"""Offline observations. No fitted value is written back to a solver or package."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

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
    from .catalog import operation

    compare_samples = operation(report.get("game"), "ai_cohort")

    reference = _profile(report, car)
    package, slash, team = car.partition("/")
    if not package or not slash or not team:
        raise ValueError("Select one vehicle profile for the comparison")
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
