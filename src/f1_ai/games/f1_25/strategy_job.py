"""Bind per-car native strategy payloads to the freshly serialized VP clocks."""

import math

import numpy as np

from . import ers_boost, gamedb_read, pkg, strategy, strategy_data, tyre_conditions, vp_times
from .ers_binding import for_manifest

TYPES = {
    "FuelBurnGran": ("fuel_burn_granular", "TFBG", "fuel"),
    "ERSUseGran": ("ers_use_granular", "TEUG", "ers"),
    "ERSBoost": ("ers_boost_data", "ERSB", "boost"),
    "TyreWearData": ("tyre_wear", "TTWD", "tyres"),
}


def _document(record, kind, team):
    (raw,) = record["data"]
    doc = pkg.read_bytes(raw)
    root = doc.get(TYPES[kind][1])
    if not root or root.get("PkgObjectVersion") != 1:
        raise ValueError(f"Unknown strategy data type for {team} {kind}")
    if root.get("car") != "stri " + team:
        raise ValueError(f"Strategy resource belongs to another team: {team} {kind}")
    if kind != "ERSBoost":
        strategy_data.validate(doc, TYPES[kind][2])
    return doc


def checked_bytes(doc, kind, before, markers):
    encoded = pkg.encode(doc)
    readback = pkg.read_bytes(encoded)
    if strategy_data.numeric(readback) != strategy_data.numeric(doc):
        raise ValueError(f"Strategy round trip failed for {kind}")
    label = TYPES[kind][2]
    if label == "boost":
        ers_boost.validate(readback["ERSB"], markers.main_ids)
    else:
        strategy_data.validate(readback, label)
        strategy_data.contract(before, readback, label)
    return encoded


def curves(docs):
    """Provide one identified row per graph. Do not mix masses or modes."""
    result = {}
    for kind, body, rows, key, factor, units in (
        ("FuelBurnGran", "TFBG", "fuel_mix_list", "fuel_burn_samples", 1.0, "kg"),
        ("ERSUseGran", "TEUG", "ers_mode_list", "ers_use_samples", 1e-6, "MJ"),
    ):
        if kind in docs:
            choices = docs[kind][body][rows]
            index = max(range(len(choices)), key=lambda i: np.ptp(strategy_data.values(choices[i][key])))
            row = choices[index]
            result[TYPES[kind][2]] = dict(
                row=index, units=units, values=(strategy_data.values(row[key]) * factor).tolist()
            )
    if "TyreWearData" in docs:
        row = docs["TyreWearData"]["TTWD"]["tyre_list"][0]["mass_list"][0]["difficulty_list_"][0]
        wear = row["startingWears_list"][0]
        result["tyres"] = dict(
            row=[0, 0, 0, 0],
            units="%",
            progress=strategy_data.values(wear["samples_progress"]).tolist(),
            values=(strategy_data.values(wear["samples_endingWear"]) * 100.0).tolist(),
        )
    return result


def main_clocks(raw):
    """Promote serialized VP times before interpolation of off-grid masses.

    The stored times are float32. Mixing two rows at disk precision changes
    subsequent differentiation and the resulting native ERS energy samples.
    """
    return [(header, clock.astype(np.float64)) for header, clock in vp_times.decode(raw)[0][2]]


class Strategy:
    def __init__(self, job):
        self.job = job
        self.manifest = job.package.manifest
        self.code = self.manifest["track_code"]
        self.surface = strategy.road_from_aispline(job.geometry[0], trn_source=job.conditions.terrain)
        self.markers = strategy._side_markers(job.geometry[0])
        self.allocations = {}
        self.compounds = {}
        self.database = job.conditions.planned
        self.rates = {}
        overrides = self.manifest["activation"].get("track_overrides", [])
        lengths = [float(o["value"]) for o in overrides if o["path"] == "length_metres"]
        if len(set(lengths)) > 1 or any(not math.isfinite(x) or x <= 0.0 for x in lengths):
            raise ValueError("Invalid centreline length override")
        self.length = lengths[-1] if lengths else None

    def _tyres(self, car):
        group = car.package
        if group in self.compounds:
            return
        if group.removesuffix("_vehicle_package") in self.database.datasets():
            labels = ("Medium", "Harder") if group.startswith("f2_") else ("Softer", "Medium", "Harder")
            self.allocations[group] = {
                rel: gamedb_read.tyre_allocation(self.database, self.manifest, group, rel, required=False)
                for rel in labels
            }
        self.compounds[group] = tyre_conditions.load_compounds(car.asset_root, group)
        if not self.compounds[group] and group not in tyre_conditions.SPECIAL_PACKAGES:
            raise ValueError(f"Missing native tyre compounds for {group}")

    def solve(self, key, raw_vp):
        job = self.job
        inputs, car = job.inputs[key], job.cars[key]
        group = car.package
        expected = set(TYPES) if group.startswith("f1_") else {"FuelBurnGran", "TyreWearData"}
        if inputs.keys() & TYPES.keys() != expected:
            raise ValueError(f"Missing or incomplete strategy templates for {key}")
        templates = {k: _document(inputs[k], k, car.car) for k in sorted(expected)}
        vp_entries = main_clocks(raw_vp)
        identity = dict(track_code=self.code, car=car.car, package=group)
        shared = dict(
            **identity,
            barometric_pressure=job.conditions.pressure,
            downforce_level=job.conditions.wing,
            car_profile=car,
            game_dir=car.asset_root,
            **job.conditions.controls,
        )
        out, report = {}, {}
        out["FuelBurnGran"], report["fuel"] = strategy.synthesize_fuel_burn_granular(
            templates["FuelBurnGran"], vp_entries, self.surface, centreline_length_m=self.length, **shared
        )
        if "ERSUseGran" in expected:
            out["ERSUseGran"], report["ers"] = strategy.synthesize_ers_use_granular(
                templates["ERSUseGran"],
                vp_entries,
                self.surface,
                track_ers=for_manifest(self.manifest),
                **shared,
            )
            out["ERSBoost"], report["boost"] = strategy.synthesize_ers_boost_data(
                templates["ERSBoost"],
                vp_entries,
                out["FuelBurnGran"],
                job.geometry[0],
                _markers=self.markers,
                **identity,
            )
        self._tyres(car)
        out["TyreWearData"], report["tyres"] = strategy.synthesize_tyre_wear(
            templates["TyreWearData"],
            vp_entries,
            self.surface,
            allocations=self.allocations.get(group),
            compounds=self.compounds[group],
            database=self.database,
            include_suspension=True,
            **shared,
        )
        fuel = report["fuel"]
        rate = (
            fuel["median_lap_fuel_kg"] / (self.length * 0.001) if self.length is not None else fuel["kg_per_km"]
        )
        fuel.update(database_length_m=self.length, database_kg_per_km=rate)
        blobs = {TYPES[k][0]: checked_bytes(doc, k, templates[k], self.markers) for k, doc in out.items()}
        report["curves"] = curves(out)
        self.rates.setdefault(group, {})[key] = rate
        return blobs, report

    def fuel_plan(self):
        rates = {k: float(np.median(list(v.values()))) for k, v in self.rates.items()}
        result = dict(kg_per_km=rates, database_generated=False)
        required = {
            f"{name}_vehicle_package" for name in ("f1_2025", "f1_2026", "f2_2024", "f2_2025", "f2_2026")
        }
        expected = {key for key, records in self.job.inputs.items() if "VPTimes" in records}
        solved = {key for group in self.rates.values() for key in group}
        if (
            not required <= rates.keys()
            or self.length is None
            or expected != solved
            or not self.job.settings.get("complete_roster")
        ):
            result["reason"] = "Fleet fuel settings need the full vehicle roster and centreline length."
            return result
        operations, rows, manifest = strategy.synthesize_fuel_database_ops(
            self.manifest, ai_kg_per_km=rates, database=self.job.conditions.database
        )
        result.update(
            database_generated=True,
            operations=operations,
            datasets=rows,
            track_overrides=manifest["activation"]["track_overrides"],
        )
        return result
