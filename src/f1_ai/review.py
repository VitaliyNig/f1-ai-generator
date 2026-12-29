"""Read the documented report schema for the desktop. No model is run here."""

from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Chart:
    title: str
    x_label: str
    unit: str
    x: list
    series: dict
    subtitle: str = ""
    bands: tuple = ()
    markers: tuple = ()

    def __post_init__(self):
        if not self.x or any(len(y) != len(self.x) for y in self.series.values()):
            raise ValueError(f"{self.title} has incompatible axes")


def vehicle_rows(data):
    if data.get("schema") == "installed-references/1":
        return {
            code + " / " + key.replace("_vehicle_package", ""): row
            for code, t in data["circuits"].items()
            for key, row in t["results"].items()
        }
    return data.get("profiles") or data.get("vehicles") or {}


def _reference_graphs(row):
    charts = []
    for condition, anchor in row.get("anchors", {}).get("conditions", {}).items():
        trace = anchor.get("trace")
        if not trace:
            continue
        x = trace["stations_m"]
        values = trace["errors_mps"]
        baseline = values["reference/1"]
        charts.append(
            Chart(
                "Speed gap / " + condition,
                "Distance in m",
                "m/s",
                x,
                {"VP": values["production"], "QSS": baseline, "Bounded": values["bounded/1"]},
                "Generated minus installed. Each point averages up to ten intervals.",
            )
        )
        changes = {
            name: [a - b for a, b in zip(values[key], baseline, strict=True)]
            for name, key in (("Projected", "projected/1"), ("Bounded", "bounded/1"))
        }
        charts.append(
            Chart(
                "Law effect / " + condition,
                "Distance in m",
                "m/s",
                x,
                changes,
                "Change from reference QSS on the same road, car and compound.",
            )
        )
    return charts


def _reference_checks(data):
    yield ("Info", "Scope", "Local table comparison only. Live driving remains untested.")
    if not data["transfer_complete"]:
        yield ("Review", "Transfer", "Incomplete cross-validation. No offset has been applied.")
    for code, track in data["circuits"].items():
        if track.get("panel") == "partial":
            gaps = sum(len(g["missing_indices"]) for g in track["surface"].values())
            yield ("Review", code, f"{gaps} missing 3D surface observations. Separate partial panel.")
        if track.get("reason"):
            yield (track["status"], code, track["reason"])
        for key, row in track["results"].items():
            if row["status"] == "Not Tested":
                continue
            car = key.replace("_vehicle_package", "")
            notes = list(row.get("reasons", []))
            if row.get("reason"):
                notes.append(row["reason"])
            if "anchors" in row:
                params = row["anchors"]["conditions"]
                for label in ("slicks", "wets"):
                    pilot = params[label]["models"]["production"]
                    notes.append(f"{label} MAE {pilot['speed_mps']['mae']:.3f} m/s")
            yield (row["status"], code, car + "    /    " + "    /    ".join(notes))
            if "clocks" in row:
                pit = row["clocks"]["pit_1"]
                if pit["installed_samples"] != pit["generated_samples"]:
                    yield (
                        "Info",
                        code,
                        f"{car} pit samples {pit['installed_samples']} → {pit['generated_samples']}. Compared shared prefix.",
                    )
                source = row["installed_limiter"]
                if source["exceedances"] or not source["covers_limiter"]:
                    yield (
                        "Review",
                        code,
                        f"{car} original table   /   {source['exceedances']} intervals above the assumed cap"
                        + ("   /   partial zone" if not source["covers_limiter"] else ""),
                    )


def charts(data, car):
    row = vehicle_rows(data).get(car, {})
    if data.get("schema") == "installed-references/1":
        return _reference_graphs(row)
    result = []
    markers = tuple(
        m["station_m"] for m in data.get("plot", data).get("brake_points", []) if m.get("station_m") is not None
    )
    if row.get("speed_mps"):
        result.append(
            Chart(
                "Main speed",
                "Distance in m",
                "m/s",
                data["stations_m"],
                {"QSS": row["speed_mps"]},
                "Shading marks acceleration below −1 m/s². Ticks show native brake references.",
                tuple((b["start_m"], b["end_m"]) for b in row["braking"]),
                markers,
            )
        )
        if row.get("load_n"):
            result.append(Chart("Normal load", "Distance in m", "N", data["stations_m"], {"Load": row["load_n"]}))
        if row.get("pit"):
            pit = row["pit"]
            result.append(
                Chart(
                    "Pit speed",
                    "Pit distance in m",
                    "m/s",
                    pit["stations_m"],
                    {"QSS": pit["speed_mps"]},
                    "Shading marks the supplied limiter interval.",
                    (pit["limiter_m"],),
                )
            )
    view = row.get("clock_view")
    if view:
        state = "Dry" if view["selection"] == "dry_lower_median_mass" else "First available state"
        for key, title in (("main", "Main speed"), ("pit_1", "Pit speed")):
            item = view[key]
            note = f"{state}   /   VP row {view['index']}   /   {view['mass_kg']:.1f} kg   /   Δ {item['delta_s']:+.3f} s"
            spans = (data["plot"]["limiter_m"],) if key == "pit_1" else ()
            if "before_stations_m" in item:
                result.append(
                    Chart(
                        title + " (input)",
                        "Original distance in m",
                        "m/s",
                        item["before_stations_m"],
                        {"Input": item["before_mps"]},
                        note,
                    )
                )
            result.append(
                Chart(
                    title,
                    "Distance in m",
                    "m/s",
                    item["stations_m"],
                    (
                        {"Generated": item["after_mps"]}
                        if "before_stations_m" in item
                        else {"Generated": item["after_mps"], "Input": item["before_mps"]}
                    ),
                    note,
                    spans,
                    markers if key == "main" else (),
                )
            )
    for key, values in row.get("strategy", {}).get("curves", {}).items():
        y = values["values"]
        title = {"tyres": "Tyre wear", "fuel": "Fuel burn", "ers": "ERS use"}[key]
        x = values.get("progress", list(range(len(y))))
        result.append(
            Chart(
                title,
                "Progress" if "progress" in values else "Sample index",
                values["units"],
                x,
                {title: y},
                f"Native row {values['row']}   /   One stored mode and state",
            )
        )
    for name, title, unit in (
        ("speed_mps", "Solver speed", "m/s"),
        ("offsets_m", "Lateral offset", "m"),
        ("curvature_inv_m", "Curvature", "1/m"),
    ):
        values = data.get(name)
        if values:
            result.append(
                Chart(
                    title,
                    "Gate index",
                    unit,
                    list(range(len(values))),
                    {title: values},
                    "Solver line before any partial transfer. This is a model estimate.",
                )
            )
    if data.get("samples_m") and data.get("measured_mps") and data.get("predicted_mps"):
        result.append(
            Chart(
                "Telemetry",
                "Distance in m",
                "m/s",
                data["samples_m"],
                {"Measured": data["measured_mps"], "Predicted": data["predicted_mps"]},
            )
        )
    for kind, trace in data.get("traces", {}).items():
        series = {"Observed − model": trace["residual_kmh"]}
        fit = data.get("calibration", {})
        if kind == "validation" and fit.get("feasible"):
            series["After offset"] = [v - 3.6 * fit["offset_mps"] for v in trace["residual_kmh"]]
        result.append(
            Chart(
                "Training error" if kind == "train" else "Validation error",
                "Bin start in m",
                "km/h",
                trace["bin_start_m"],
                series,
                "One median per observed 5 m bin. Positive values mean faster recorded AI.",
            )
        )
    return result


def map_data(data):
    route = data.get("plot", data)
    if data.get("trajectory", {}).get("applied"):
        line = data["trajectory"]
        return line["original_m"], line["candidate_m"], route.get("pit_points_m") or (), route.get("brake_points") or ()
    points = data.get("original_m") or route.get("points_m") or ()
    return points, data.get("candidate_m") or (), route.get("pit_points_m") or (), route.get("brake_points") or ()


def build_info(data):
    game = data.get("build")
    if isinstance(game, str):
        return data
    return game if isinstance(game, dict) else {}


def indicators(data, car):
    """Four short dashboard values with scope-specific labels."""
    row = vehicle_rows(data).get(car, {})
    seconds = lambda n: f"{n:.3f} s"
    if data.get("schema") == "installed-references/1":
        if "anchors" in row:
            pairs = row["anchors"]["conditions"]
            return [
                ("Row status", row["status"]),
                ("VP states", str(row["rows"])),
                *[
                    (label + " MAE", f"{pairs[key]['models']['production']['speed_mps']['mae']:.2f} m/s")
                    for label, key in (("Slicks", "slicks"), ("Wets", "wets"))
                ],
            ]
        return [
            ("Selection", row.get("status", "No row")),
            ("All pairs", str(data["planned"])),
            ("Failed", str(data["checks"].get("Failed", 0))),
            ("Untested", str(data["checks"].get("Not Tested", 0))),
        ]
    if "profiles" in data and row:
        return [
            ("Lap estimate", seconds(row["lap_s"])),
            ("Peak", f"{max(row['speed_mps']) * 3.6:.1f} km/h"),
            ("Length", f"{data['length_m']:.0f} m"),
            ("Decelerations", str(len(row["braking"]))),
        ]
    if row:
        return [
            ("Median lap", seconds(row["lap_s"]) if "lap_s" in row else "Brake only"),
            ("Median pit", seconds(row["pit_s"]) if "pit_s" in row else "—"),
            ("References", str(row["brake_markers"])),
            ("Vehicle files", str(len(row["artifacts"]))),
        ]
    if "laps" in data:
        lap = data["laps"]
        return [
            ("Input", seconds(lap["before_s"])),
            ("Candidate", seconds(lap["after_s"])),
            ("Model delta", f"{lap['delta_s']:+.3f} s"),
            ("Decision", data["status"]),
        ]
    if "cases" in data:
        rows = list(data["cases"].values())
        if data.get("schema") == "physics-comparison/1":
            return [
                ("Cases", str(len(rows))),
                *[
                    (name, str(sum(r["status"] == name for r in rows)))
                    for name in ("Passed", "Failed", "Inconclusive")
                ],
            ]
        if data.get("schema") == "physics-experiment/1":
            return [
                ("Cases", str(len(rows))),
                ("Numerical pass", str(sum(r["status"] == "Passed" for r in rows))),
                ("Physical review", str(sum(r["physical_status"] == "Inconclusive" for r in rows))),
                ("Force excess", str(sum(r["metrics"]["lateral_excess_count"] > 0 for r in rows))),
            ]
        return [
            ("Cases", str(len(rows))),
            ("Passed", str(sum(r["status"] == "Passed" for r in rows))),
            ("Inconclusive", str(sum(r.get("physical_status") == "Inconclusive" for r in rows))),
            ("Runtime", seconds(data["elapsed_s"])),
        ]
    if data.get("operation") == "detect" and "capabilities" in data:
        return [
            ("Version", data["version"]),
            ("Adapter", data["adapter"]),
            ("Classes", str(len(data["classes"]))),
            ("Capabilities", str(len(data["capabilities"]))),
        ]
    if "rmse_mps" in data:
        return [
            ("Observations", str(data["samples"])),
            ("RMSE", f"{data['rmse_mps']:.3f} m/s"),
            ("Mean error", f"{data['mae_mps']:.3f} m/s"),
            ("Peak error", f"{data['max_error_mps']:.3f} m/s"),
        ]
    if "package_sha256" in data:
        plot = data.get("plot", {})
        return [
            ("Track", data["track"]),
            ("Resources", str(sum(data.get("resources", {}).values()))),
            ("Missing", str(len(data.get("missing", [])))),
            ("Length", f"{data['length_m']:.0f} m")
            if "length_m" in data
            else ("References", str(len(plot.get("brake_points", ())))),
        ]
    return [
        ("Status", data.get("status", "Complete")),
        ("Operation", data.get("operation", "—")),
        ("Warnings", str(len(data.get("warnings", [])))),
        ("Elapsed", seconds(data.get("elapsed_s", 0))),
    ]


def _pit_rows(report):
    if report["status"] == "Inconclusive":
        yield ("Review", "Pit clearance", report["reason"])
        return
    axis = report["axis"]
    body = axis["body"]
    tier = report["settings"]["tier"]
    faults = axis["axis_faults"]
    yield (
        report["status"],
        "Pit clearance",
        f"{faults['count']} / {axis['samples']} flagged in the full check, {faults['central']} interior",
    )
    yield (
        "Info",
        "Assumptions",
        f"{report['vehicles']} vehicles, {report['settings']['steering']}, {report['settings']['shoulder']}, "
        f"{tier['total_lateral_m']:.2f} m, {tier['total_yaw_deg']:.0f} deg",
    )
    for title, count in (
        ("Wall", body["wall_bad"]),
        ("Floor", body["floor_bad"]),
        ("Wheel support", body["wheel_bad"]),
        ("TS footprint", axis["trackspace_bad"]),
        ("Pit centre", axis["pit_centre_bad"]),
    ):
        yield ("Rejected" if count else "Passed", title, f"{count} failing stations")
    radius = report["curvature"]
    actual = radius["minimum_radius_m"]
    value = f"{actual:.3f} m" if actual is not None else "Straight"
    yield (
        "Passed" if report["checks"]["steering"] else "Rejected",
        "Steering",
        f"{value}   /   Planning target {radius['required_radius_m']:.3f} m",
    )
    for name in ("wheel", "body"):
        count = axis["zero_pose"][name]["central"]
        yield (
            "Rejected" if count else "Passed",
            "Zero offset",
            f"{count} interior {name} failures with no drift or yaw",
        )
    previous = report.get("junction_comparison")
    if previous:
        yield (
            "Info",
            "Junction update",
            f"{previous['original_bad']} to {faults['count']} failing stations on separately sampled grids",
        )
    for start, end in faults["groups"]:
        yield ("Review", "Pit segment", str(start) if start == end else f"{start} to {end}")


def review_rows(data):
    """Include every explicit warning, even if an operation or benchmark passed."""
    if data.get("error"):
        yield ("Failed", data.get("error_type", "Processing"), data["error"])
    if "pit_clearance" in data:
        yield from _pit_rows(data["pit_clearance"])
    for message in data.get("warnings", []):
        yield ("Review", "Notice", message)
    if "scope" in data:
        yield ("Info", "Scope", data["scope"])
    for name in ("train", "validation"):
        row = data.get(name)
        if isinstance(row, dict) and "mae_kmh" in row:
            yield (
                "Info",
                "Training" if name == "train" else "Validation",
                f"{row['sessions']} sessions, {row['clean_laps']} laps, "
                f"{row['observed_bins']}/{row['total_bins']} bins   /   MAE {row['mae_kmh']:.3f} km/h",
            )
    if isinstance(data.get("calibration"), dict) and "validation_before" in data["calibration"]:
        fit = data["calibration"]
        yield ("Info", "Training offset", f"{fit['offset_mps']:+.3f} m/s   /   Diagnostic only, never applied")
        if fit["feasible"]:
            for key, label in (("mae_mps", "MAE"), ("rmse_mps", "RMSE")):
                before = fit["validation_before"][key]
                after = fit["validation_after"][key]
                yield (
                    "Review" if after > before else "Info",
                    "Validation " + label,
                    f"{before:.3f} → {after:.3f} m/s   /   Δ {after - before:+.3f} m/s",
                )
        else:
            yield ("Rejected", "Offset", "Offset would imply negative speed on the selected profile.")
    for resource in data.get("missing", []):
        yield ("Missing", "Resource", resource)
    if data.get("schema") == "installed-references/1":
        yield from _reference_checks(data)
        return
    for check, value in data.get("checks", {}).items():
        state = "Passed" if value is True else ("Failed" if value is False else "Unknown")
        yield (state, "Physics" if data.get("operation") == "experiment" else "Trajectory", check.replace("_", " "))
    if "solver" in data:
        solver = data["solver"]
        yield (
            "Passed" if solver["converged"] else "Review",
            solver["backend"],
            f"{solver['iterations']} iterations   /   {solver['status']}",
        )
    if "export" in data:
        info = data["export"]
        yield (
            "Passed",
            "Verification" if info["verification_only"] else "New package",
            f"{info['changed_resources']} changed resources, {info['unchanged_fragments']} untouched fragments",
        )
        yield ("Info", "SHA-256", info["sha256"])
    if data.get("schema") == "physics-experiment/1":
        yield ("Info", "Force model", data["model"]["id"] + "   /   " + data["model"]["evidence"])
        yield ("Review", "Resolution", f"5 m vs 2.5 m   /   MAE {data['resolution']['mae_mps']:.5g} m/s")
    for case, values in data.get("cases", {}).items():
        if data.get("schema") == "physics-comparison/1":
            desc = f"Time difference {values['delta_s']:+.9g} s"
            if values["reasons"]:
                desc += "   /   " + ", ".join(reason.replace("_", " ") for reason in values["reasons"])
            yield (values["status"], case, desc)
            for key, label in (
                ("physical_error_mps", "Absolute speed error"),
                ("lateral_demand_excess_n", "Excess force"),
            ):
                metric = values["metrics"].get(key)
                if metric and (metric["delta"] or values["physical_status"] == "Inconclusive"):
                    yield (
                        metric["status"],
                        case,
                        f"{label} {metric['before']:.6g} to {metric['after']:.6g} {metric['unit']}",
                    )
            continue
        if data.get("schema") == "physics-experiment/1":
            m = values["metrics"]
            yield (
                values["status"],
                case,
                f"{m['lap_s']:.5f} s   /   {m['stations']} stations   /   residual {m['residual_mps']:.3g} m/s",
            )
            if values["physical_status"] == "Inconclusive":
                yield (
                    "Review",
                    case,
                    f"Independent speed error {values['analytical']['physical_error_mps']:.6g} m/s",
                )
            if m["lateral_excess_count"]:
                yield (
                    "Review",
                    case,
                    f"Demand exceeds available lateral force by up to {m['lateral_demand_excess_n']:.6g} N",
                )
            continue
        if "delta_s" in values:
            desc = f"Time difference {values['delta_s']:+.9g} s"
        else:
            desc = f"{values['lap_s']:.5f} s   /   residual {values['residual_mps']:.3g} m/s"
        yield (values["status"], case, desc)
        if values.get("physical_status") == "Inconclusive":
            error = values.get("physical_error_mps")
            if error is None:
                error = values["metrics"]["physical_error_mps"]["after"]
            yield ("Review", case, f"Independent physical check differs by {error:.5g} m/s")
    build = build_info(data)
    if build:
        yield ("Info", "Game", f"{build['game']} {build['version']}   /   adapter {build['adapter']}")
        yield ("Info", "Capabilities", ", ".join(build["capabilities"]))
        yield ("Info", "Vehicle classes", ", ".join(build["classes"]) or "None detected")
    for group, count in sorted(data.get("resources", {}).items()):
        yield ("Info", "Resources", f"{group}    {count}")
    for stage, seconds in data.get("timing_s", {}).items():
        yield ("Info", stage.replace("_", " "), f"{seconds:.3f} s")


def details(data, car):
    """Bound the screen preview. The full local report remains available via Save."""
    from .cli import summary

    view = summary(data)
    row = vehicle_rows(data).get(car)
    if row:
        view["selection"] = {
            key: value
            for key, value in row.items()
            if key not in ("clock_view", "speed_mps", "load_n", "strategy", "pit", "vp_turns", "contact_turns")
        }
        if "anchors" in row:
            view["selection"]["anchors"] = dict(
                axis=row["anchors"]["axis"],
                conditions={
                    name: {k: v for k, v in anchor.items() if k != "trace"}
                    for name, anchor in row["anchors"]["conditions"].items()
                },
            )
        if "strategy" in row:
            view["selection"]["strategy"] = {k: v for k, v in row["strategy"].items() if k != "curves"}
        if row.get("clock_view"):
            view["selection"]["vp_state"] = {
                k: v for k, v in row["clock_view"].items() if k not in ("main", "pit_1")
            }
    text = json.dumps(view, indent=2, ensure_ascii=False)
    return (
        text
        if len(text) <= 64_000
        else text[:64_000] + "\n\nPreview truncated. Save the full local JSON to inspect all fields."
    )
