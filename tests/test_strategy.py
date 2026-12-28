"""Portable contracts for measured strategy. All inputs are invented."""

from copy import deepcopy
from hashlib import sha256
import struct
from types import SimpleNamespace
import unittest

import numpy as np

from f1_ai.games.f1_25 import ers_boost, pkg, strategy, strategy_data as rows, strategy_job as jobs


SAMPLE = {
    "TEST": {
        "PkgObjectVersion": 1,
        "car": "stri abc",
        "foo": "fp32 1.25",
        "bar": "si32 33",
        "other": "stri abc",
        "seq": ["fp32 1.25", "fp32 -3.2"],
        "nest": {"PkgObjectVersion": 1, "foo": "stri xyz"},
    }
}


class NativeTables(unittest.TestCase):
    def test_dictionary_reference_bytes_and_independent_roundtrip(self):
        blob = pkg.encode(SAMPLE)
        # Independent native writer, same synthetic ordered tree.
        self.assertEqual(
            sha256(blob).hexdigest(), "7d7a570aaf8ebebc3151bfdbe6c85f3e91129bea9ad70616b3540c71117cc217"
        )
        parsed = pkg.read_bytes(blob)
        self.assertEqual(rows.numeric(parsed), rows.numeric(SAMPLE))
        self.assertEqual(pkg.encode(parsed), blob)

    def test_invalid_references_fields_and_scalars(self):
        raw = pkg.encode(SAMPLE)
        for offset, word in (
            (8, 0xFFFFFFFF),
            (12, 0),
            (20, 200_000),
            (24, 0x71000000),
            (28, 0x80000010),
            (32, 0),
            (36, struct.unpack_from("<I", raw, 24)[0]),
        ):
            invalid = bytearray(raw)
            struct.pack_into("<I", invalid, offset, word)
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                pkg.read_bytes(invalid)
        for value in ("fp32 nan", "fp32 1e99", "si32 2147483648", "stri x\0y", "stri " + "a" * 128, "raw", 12):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pkg.encode({"TEST": {"PkgObjectVersion": 1, "x": value}})
        loop = {"PkgObjectVersion": 1}
        loop["child"] = [loop]
        with self.assertRaises(ValueError):
            pkg.encode({"TEST": loop})

    def test_vp_interpolation_promotes_serialized_clocks_before_arithmetic(self):
        rows_in = [
            ((0, mass, 1.0, 0, 0, 0.0, 1.0), [0.0, stamp]) for mass, stamp in ((0.0, 80.0), (1.0, 80.000008))
        ]
        data = jobs.vp_times.encode([(3, 5, rows_in)] * 2)
        (_, lo), (_, hi) = jobs.main_clocks(data)
        self.assertEqual(lo.dtype, np.dtype("float64"))
        middle = ((lo + hi) / 2)[1]
        self.assertTrue(lo[1] < middle < hi[1])

    def test_consumption_sample_count_monotonicity_identity_and_metadata(self):
        series = {
            "PkgObjectVersion": 1,
            "number_of_samples": "si32 500",
            "fuel_burn_samples": [f"fp32 {v}" for v in rows.GRID],
        }
        doc = {"TFBG": {"PkgObjectVersion": 1, "car": "stri sample", "fuel_mix_list": [series]}}
        original = deepcopy(doc)
        artifact = jobs.checked_bytes(doc, "FuelBurnGran", original, None)
        with self.assertRaises(ValueError):
            jobs._document({"data": [artifact]}, "FuelBurnGran", "different")
        self.assertEqual(
            jobs._document({"data": [artifact]}, "FuelBurnGran", "sample"), pkg.read_bytes(artifact)
        )
        with self.assertRaises(ValueError):
            rows.contract(doc, {"TFBG": dict(doc["TFBG"], car="stri other")}, "fuel")
        series["fuel_burn_samples"][47] = "fp32 0"
        with self.assertRaises(ValueError):
            rows.validate(doc, "fuel")
        del series["fuel_burn_samples"][47]
        with self.assertRaises(ValueError):
            rows.validate(doc, "fuel")

    def test_exhausted_tyre_keeps_first_hit_and_final_station(self):
        progress, wear = rows.samples(0.4 * rows.GRID, 0.9)
        np.testing.assert_allclose(progress[-2:], [0.25, 1.0])
        np.testing.assert_allclose(wear[-2:], [1.0, 1.0])
        self.assertTrue(np.all(np.diff(progress) > 0))
        self.assertEqual(rows.samples(0.4 * rows.GRID, 1.0)[0].tolist(), [0.0])
        with self.assertRaises(ValueError):
            rows.samples(np.zeros(500), 0.0)

    def test_ers_never_inherits_donor_coast_or_orphan_corner(self):
        entry = dict(
            coastDist="fp32 14",
            corner_id=["si32 13", "si32 14"],
            coast_dist=["fp32 17", "fp32 15"],
            selection="si32 3",
        )
        body = dict(ers_boost_list=[entry])
        with self.assertRaises(ValueError):
            ers_boost.validate(body, [2])
        result = ers_boost.disable_coast(body, [2])
        self.assertEqual(result["max_donor_coast_m"], 17)
        self.assertEqual(entry["selection"], "si32 3")
        self.assertEqual(entry["corner_id"], ["si32 2"])
        self.assertEqual([ers_boost.coast_distance(entry, index) for index in (2, 14)], [0.0, 0.0])

    def test_fleet_plan_requires_complete_results_and_uses_strict_distances(self):
        state = jobs.Strategy.__new__(jobs.Strategy)
        state.job = SimpleNamespace(
            settings={"complete_roster": True},
            inputs={"car": {"VPTimes": {}}},
            conditions=SimpleNamespace(database=None),
        )
        state.rates = {
            k + "_vehicle_package": {"other": value}
            for k, value in {
                "f1_2025": 0.325,
                "f1_2026": 0.24,
                "f2_2024": 0.44,
                "f2_2025": 0.46,
                "f2_2026": 0.46,
            }.items()
        }
        state.length = 5000.0
        self.assertFalse(state.fuel_plan()["database_generated"])
        manifest = {
            "track_code": "unit",
            "activation": {"track_overrides": [{"path": "length_metres", "value": "5000"}]},
        }
        ops, reports, updated = strategy.synthesize_fuel_database_ops(manifest)
        self.assertEqual(len(manifest["activation"]["track_overrides"]), 1)
        self.assertEqual(updated["activation"]["track_overrides"][-1]["path"], "fuel_burn_per_lap")
        self.assertTrue(all(op["op"] == "set" and "[_metadata_=unit]" in op["select"] for op in ops))
        self.assertEqual(reports[0]["laps"][0], 62)
        self.assertEqual(rows.strict_laps("5000.01", "305000"), 61)
        for bad in (False, 0.0, -1.0, "NaN"):
            with self.assertRaises(ValueError):
                rows.strict_laps(bad, 305000.0)
