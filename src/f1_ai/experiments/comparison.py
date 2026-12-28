"""Protocol checks and per-case deltas. Treat input reports as untrusted data."""

from __future__ import annotations

from dataclasses import asdict
import math
import re

from .fixtures import RECIPES
from .measure import EPS, PROTOCOL, SCHEMA, SEAM, _digest, acceptance, timing
from ..core.models import lateral_law
from ..core.qss import GRAVITY, MIN_FZ_GRAVITY_FRAC

COMPARISON = "physics-comparison/1"
CASE_CHECKS = frozenset(
    "finite increasing positive normal_load time_balance horizontal_acceleration "
    "speed_cap entry exit seam recurrence corridor repeatable input_preserved".split()
)
DIRECTIONS = frozenset(
    "increased_mass_lowers_exit_speed drag_lowers_exit_speed reduced_power_lowers_exit_speed "
    "lower_grip_reduces_limit edge_disturbance_reduces_speed bank_direction".split()
)
UNITS = {
    "length_m": "m",
    "stations": "count",
    "lap_s": "s",
    "vmin_mps": "m/s",
    "vmax_mps": "m/s",
    "min_load_n": "N",
    "max_load_n": "N",
    "load_margin_n": "N",
    "load_roundoff_n": "N",
    "time_error_s": "s",
    "time_roundoff_s": "s",
    "residual_mps": "m/s",
    "cap_excess_mps": "m/s",
    "peak_deceleration_mps2": "m/s^2",
    "peak_lateral_mps2": "m/s^2",
    "braking_distance_m": "m",
    "lateral_demand_excess_n": "N",
    "lateral_excess_count": "count",
}


def _require(test, reason):
    if not test:
        raise ValueError(f"Incompatible physics evidence ({reason})")


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _checks(values, needed):
    _require(set(values) == needed and all(type(v) is bool for v in values.values()), "missing checks")
    return all(values.values())


def _validate(data):
    _require(
        data["schema"] == SCHEMA and data["protocol"] == PROTOCOL and data["acceptance"] == acceptance(), "protocol"
    )
    _require(all(data[k] is None for k in ("game", "adapter", "build", "seed")), "synthetic scope")
    law = lateral_law(data["model"]["id"])
    _require(_digest(data["model"]) == _digest(law.describe()), "model contract")
    cases = data["cases"]
    _require(set(cases) == set(RECIPES), "scenario inventory")
    repeats = data["repeats"]
    _require(type(repeats) is int and 3 <= repeats <= 20, "repeat count")
    _require(
        data["inputs_sha256"] == _digest({k: [v["recipe"], v["input_sha256"]] for k, v in cases.items()}),
        "input digest",
    )
    _require(
        data["command"] == ["f1-ai", "experiment", "--model", law.key, "--repeats", str(repeats)],
        "command differs from model or repeat count",
    )
    _require(
        data["resolution"]["status"] == "Inconclusive"
        and all(_number(data["resolution"][k]) for k in ("mae_mps", "peak_mps", "coarse_minus_fine_s")),
        "resolution check",
    )
    ok = _checks(data["checks"], DIRECTIONS)
    for name, row in cases.items():
        recipe = RECIPES[name]
        _require(_digest(row["recipe"]) == _digest(asdict(recipe)), name + " inputs")
        _require(
            all(
                isinstance(row[k], str) and re.fullmatch("[a-f0-9]{64}", row[k])
                for k in ("input_sha256", "output_sha256")
            ),
            name + " hashes",
        )
        values = row["timing"]["samples_s"]
        _require(
            len(values) == repeats
            and all(_number(v) and v >= 0 for v in values)
            and timing(values) == row["timing"],
            name + " timing",
        )
        m = row["metrics"]
        _require(m.keys() == UNITS.keys() and all(_number(v) for v in m.values()), name + " metrics")
        _require(
            m["stations"] == recipe.intervals + int(not recipe.closed)
            and m["length_m"] > 0
            and m["lap_s"] > 0
            and m["vmax_mps"] >= m["vmin_mps"] > 0
            and m["min_load_n"] > 0
            and m["load_roundoff_n"] > 0
            and m["time_roundoff_s"] > 0
            and 0 <= m["lateral_excess_count"] <= m["stations"],
            name + " units",
        )
        load_bound = 64 * EPS * max(m["max_load_n"], recipe.mass_kg * GRAVITY)
        _require(
            m["max_load_n"] >= m["min_load_n"]
            and m["load_roundoff_n"] == load_bound
            and m["load_margin_n"] == m["min_load_n"] - recipe.mass_kg * GRAVITY * MIN_FZ_GRAVITY_FRAC
            and m["lateral_demand_excess_n"] >= 0
            and (m["lateral_excess_count"] > 0) == (m["lateral_demand_excess_n"] > load_bound),
            name + " normal and lateral force checks",
        )
        if recipe.family == "circle":
            # The independent force balance on a circle can be checked without storing arrays.
            angle = recipe.bank_rad
            speed = m["vmax_mps"]
            physical = math.sqrt(
                recipe.radius_m
                * GRAVITY
                * (recipe.grip * math.cos(angle) + math.sin(angle))
                / (math.cos(angle) - recipe.grip * math.sin(angle))
            )
            normal = recipe.mass_kg * (GRAVITY * math.cos(angle) + speed**2 / recipe.radius_m * math.sin(angle))
            demand = recipe.mass_kg * (speed**2 * math.cos(angle) / recipe.radius_m - GRAVITY * math.sin(angle))
            peak = max(0.0, abs(demand) - recipe.grip * normal)
            _require(
                m["vmin_mps"] == speed
                and abs(normal - m["min_load_n"]) <= load_bound
                and abs(normal - m["max_load_n"]) <= load_bound
                and abs(peak - m["lateral_demand_excess_n"]) <= load_bound
                and abs(row["analytical"]["physical_error_mps"] - abs(speed - physical)) <= 64 * EPS * physical,
                name + " independent circle check",
            )
        expected_roundoff = 64 * EPS * recipe.intervals * (m["lap_s"] + m["time_error_s"])
        _require(
            0 <= m["time_error_s"]
            and 0 < m["time_roundoff_s"] <= expected_roundoff * (1.0 + 8 * EPS)
            and 0 <= m["cap_excess_mps"]
            and m["residual_mps"] >= 0,
            name + " bounds",
        )
        flags = row["checks"]
        passed = _checks(flags, CASE_CHECKS)
        _require(
            flags["speed_cap"] == (m["cap_excess_mps"] == 0.0)
            and flags["seam"] == (not recipe.closed or m["residual_mps"] < SEAM)
            and flags["time_balance"] == (m["time_error_s"] <= m["time_roundoff_s"]),
            name + " invariant results",
        )
        if recipe.family == "corridor":
            _require(
                row["geometry"]["violations"] >= 0 and flags["corridor"] == (row["geometry"]["violations"] == 0),
                "corridor",
            )
        else:
            _require(row["geometry"] is None, "unexpected geometry")
        exact = row["analytical"]
        if recipe.family in ("circle", "acceleration", "braking"):
            _require(
                all(
                    _number(exact[k]) and exact[k] >= 0
                    for k in ("error_mps", "tolerance_mps", "physical_error_mps")
                ),
                name + " analytical values",
            )
            tol = exact["tolerance_mps"]
            _require(
                0
                < tol
                <= 64
                * EPS
                * max(m["vmax_mps"] + exact["error_mps"], m["vmax_mps"] + exact["physical_error_mps"])
                * (1 if recipe.family == "circle" else recipe.intervals)
                * (1.0 + 8 * EPS),
                name + " roundoff",
            )
            _require(
                exact["numerical"] == ("Passed" if exact["error_mps"] <= tol else "Failed")
                and exact["physical"] == ("Passed" if exact["physical_error_mps"] <= tol else "Inconclusive"),
                name + " analytical results",
            )
        else:
            _require(exact == dict(physical="Not Applicable", numerical="Not Applicable"), name + " scope")
        _require(
            row["physical_status"] == exact["physical"]
            and flags["recurrence"] == (exact["numerical"] != "Failed")
            and row["status"] == ("Passed" if passed else "Failed"),
            name + " verdict",
        )
        ok = ok and passed
    _require(data["status"] == ("Passed" if ok else "Failed"), "verdict")
    return law.key


def change(a, b, unit, *, tolerance=None, direction="descriptive"):
    delta = b - a
    status = "Inconclusive"
    if tolerance is not None:
        if direction == "unchanged":
            status = "Passed" if abs(delta) <= tolerance else "Failed"
        elif direction == "lower":
            status = "Failed" if delta > tolerance else "Passed" if delta < -tolerance else "Inconclusive"
    relative = None if a == 0 else delta / abs(a)
    return dict(
        before=a,
        after=b,
        delta=delta,
        absolute=abs(delta),
        relative=relative,
        unit=unit,
        threshold=tolerance,
        direction=direction,
        status=status,
    )


def _source(record):
    keys = ("revision", "generator", "core", "api")
    return dict(model=record["model"]["id"], **{k: record.get(k) for k in keys})


def compare(before, after):
    try:
        earlier = _validate(before)
        later = _validate(after)
        for key in ("api", "inputs_sha256", "repeats"):
            _require(before[key] == after[key], key)
        env1, env2 = before["environment"], after["environment"]
        for key in ("python", "implementation", "numpy", "scipy", "system", "machine", "thread_limits"):
            _require(env1[key] == env2[key], key)
        return _compare(before, after, earlier == later)
    except (KeyError, AttributeError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Malformed physics comparison input") from exc


def _compare(before, after, same):
    results = {}
    failures = []
    if not all(before["checks"].values()) or not all(after["checks"].values()):
        failures.append("directional checks")
    if before["resolution"] != after["resolution"]:
        failures.append("zero-bank resolution control")
    for name, recipe in RECIPES.items():
        a, b = before["cases"][name], after["cases"][name]
        _require(a["input_sha256"] == b["input_sha256"], name + " input")
        exact = same or recipe.bank_rad == 0.0
        reasons = []
        if a["status"] != "Passed" or b["status"] != "Passed":
            reasons.append("numerical check failed")
        if exact and any(
            a[key] != b[key] for key in ("output_sha256", "geometry", "analytical", "metrics", "checks")
        ):
            reasons.append("numerical output changed")
        metrics = {}
        for metric, unit in UNITS.items():
            limit = 0.0 if exact else None
            direction = "unchanged" if exact else "descriptive"
            if not exact and metric in ("stations", "length_m", "cap_excess_mps"):
                limit = 0.0
                direction = "unchanged"
            if not exact and metric == "lateral_demand_excess_n":
                limit = a["metrics"]["load_roundoff_n"] + b["metrics"]["load_roundoff_n"]
                direction = "lower"
            delta = change(a["metrics"][metric], b["metrics"][metric], unit, tolerance=limit, direction=direction)
            if delta["status"] == "Failed":
                reasons.append(metric)
            metrics[metric] = delta
        if "physical_error_mps" in a["analytical"]:
            tolerance = a["analytical"]["tolerance_mps"] + b["analytical"]["tolerance_mps"]
            err = change(
                a["analytical"]["physical_error_mps"],
                b["analytical"]["physical_error_mps"],
                "m/s",
                tolerance=0.0 if exact else tolerance,
                direction="unchanged" if exact else "lower",
            )
            metrics["physical_error_mps"] = err
            if err["status"] == "Failed":
                reasons.append("independent force balance")
        performance = change(a["timing"]["median_s"], b["timing"]["median_s"], "s")
        performance["spreads_s"] = [a["timing"]["spread_s"], b["timing"]["spread_s"]]
        performance["hardware_match"] = before["environment"] == after["environment"]
        if reasons:
            failures.append(name)
        results[name] = dict(
            metrics=metrics,
            timing=performance,
            exact_required=exact,
            output_equal=a["output_sha256"] == b["output_sha256"],
            reasons=reasons,
            delta_s=metrics["lap_s"]["delta"],
            physical_status=b["physical_status"],
            status="Failed" if reasons else "Passed" if exact else "Inconclusive",
        )
    return dict(
        schema=COMPARISON,
        protocol=PROTOCOL,
        reference=_source(before),
        candidate=_source(after),
        game=None,
        build=None,
        inputs_sha256=before["inputs_sha256"],
        cases=results,
        regressions=failures,
        scope="Numerical equivalence and directional controls. Runtime, physical accuracy and promotion are independent.",
        status="Failed" if failures else "Passed" if same else "Inconclusive",
    )
