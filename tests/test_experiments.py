"""Protocol controls independent of local content or solver plugins."""

import copy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from f1_ai.benchmarks import compare
from f1_ai.cli import parser, summary
from f1_ai.core.models import LATERAL_IDS, lateral_law
from f1_ai.experiments.fixtures import build, RECIPES
from f1_ai.experiments.measure import experiment
from f1_ai.games.f1_25.analysis import profiles
from f1_ai.review import indicators, review_rows


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = json.loads(json.dumps(experiment(), allow_nan=False))
        cls.projected = experiment("projected/1")

    def test_registered_comparison_cannot_trade_force_for_speed(self):
        result = compare(self.base, self.projected)
        self.assertEqual(result["status"], "Failed")
        self.assertEqual(set(result["regressions"]), {"bank", "bank-holdout"})
        for name, row in result["cases"].items():
            with self.subTest(case=name):
                self.assertEqual(row["output_equal"], RECIPES[name].bank_rad == 0.0)
                if not row["output_equal"]:
                    self.assertLess(row["metrics"]["physical_error_mps"]["delta"], 0.0)
                    self.assertEqual(row["physical_status"], "Inconclusive")
                if name in result["regressions"]:
                    self.assertIn("lateral_demand_excess_n", row["reasons"])
                self.assertEqual(row["timing"]["status"], "Inconclusive")
        self.assertIn("bank", summary(result)["cases"])
        self.assertEqual(dict(indicators(result, None))["Failed"], "2")
        checks = list(review_rows(result))
        self.assertTrue(any("Excess force" in msg and state == "Failed" for state, _, msg in checks))
        self.assertTrue(any("force" in msg for _, _, msg in review_rows(self.projected)))

    def test_one_sided_force_bound_preserves_feasible_cases(self):
        bounded = experiment("bounded/1")
        self.assertEqual(bounded["status"], "Passed")
        delta = compare(self.projected, bounded)
        self.assertEqual(delta["regressions"], [])
        self.assertEqual(delta["status"], "Inconclusive")
        for name, row in bounded["cases"].items():
            self.assertEqual(row["metrics"]["lateral_excess_count"], 0)
            changed = name in ("bank", "bank-holdout")
            self.assertEqual(delta["cases"][name]["output_equal"], not changed, name)
            if changed:
                self.assertEqual(row["physical_status"], "Passed")
                self.assertLess(row["metrics"]["vmax_mps"], self.projected["cases"][name]["metrics"]["vmax_mps"])

    def test_bounded_load_sensitivity_and_infeasible_crest(self):
        law = lateral_law("bounded/1")
        parameters = dict(
            normal_static=8000.0,
            normal_gain=np.array([1.0, -0.7, 0.0]),
            lateral_static=100.0,
            lateral_gain=8.0,
            friction=np.array([1.2, 0.9, 0.7]),
            exponent=0.2,
            reference_load=8000.0,
            minimum_load=1200.0,
            weight=8000.0,
        )
        cap = np.array([60.0, 60.0, 20.0])
        result = law.limit_apex(cap, **parameters)
        self.assertTrue(np.all(result <= cap))
        self.assertEqual(result[-1], 20.0)
        # Separately solve the scalar balance by Brent interpolation.
        from scipy.optimize import brentq

        for i in range(2):

            def force(v):
                load = 8000.0 + parameters["normal_gain"][i] * v * v
                return parameters["friction"][i] * load**0.8 * 8000.0**0.2 - abs(8.0 * v * v - 100.0)

            self.assertAlmostEqual(result[i], brentq(force, 0.0, 60.0), places=10)
        for kwargs in (
            dict(exponent=-0.1),
            dict(exponent=1.1),
            dict(lateral_static=10001.0),
            dict(normal_gain=-2.0),
            dict(friction=np.nan),
        ):
            with self.assertRaises(ValueError):
                law.limit_apex(cap, **dict(parameters, **kwargs))

    def test_reference_repeatability_and_force_limits(self):
        self.assertEqual(compare(self.base, experiment())["status"], "Passed")
        self.assertEqual(self.base["status"], "Passed")
        self.assertTrue(all(self.base["checks"].values()))
        self.assertGreater(self.base["resolution"]["mae_mps"], 0.0)
        self.assertEqual(self.base["resolution"]["status"], "Inconclusive")
        for key in ("acceleration", "braking", "level", "reduced-grip"):
            self.assertEqual(self.base["cases"][key]["physical_status"], "Passed")
        self.assertEqual(self.base["cases"]["narrow"]["geometry"]["violations"], 0)
        self.assertEqual(self.base["cases"]["pit"]["metrics"]["cap_excess_mps"], 0.0)
        self.assertEqual(self.base["cases"]["short-seam"]["metrics"]["stations"], 201)
        clone = copy.deepcopy(self.base)
        clone["cases"]["pit"]["output_sha256"] = "0" * 64
        self.assertEqual(compare(self.base, clone)["regressions"], ["pit"])

    def test_untrusted_or_mismatched_reports_fail_closed(self):
        for key, mutate in (
            ("weakened gate", lambda d: d["acceptance"].update(seam_mps=1.0)),
            ("model", lambda d: d["model"].update(id="other/1")),
            ("environment", lambda d: d["environment"].update(numpy="missing")),
            ("coverage", lambda d: d["cases"].pop("pit")),
            ("checks", lambda d: d["cases"]["bank"]["checks"].pop("normal_load")),
            ("timings", lambda d: d["cases"]["bank"]["timing"]["samples_s"].clear()),
            ("invented threshold", lambda d: d["cases"]["bank"]["metrics"].update(load_roundoff_n=1.0e7)),
            (
                "force",
                lambda d: d["cases"]["bank"]["metrics"].update(lateral_demand_excess_n=0.0, lateral_excess_count=0),
            ),
            ("nonfinite", lambda d: d["cases"]["bank"]["metrics"].update(lap_s=float("nan"))),
        ):
            with self.subTest(key=key):
                record = copy.deepcopy(self.projected)
                mutate(record)
                with self.assertRaises(ValueError):
                    compare(self.base, record)

    def test_model_selection_is_local_and_never_part_of_export(self):
        self.assertEqual(len(LATERAL_IDS), len(set(LATERAL_IDS)))
        self.assertEqual(lateral_law().key, "reference/1")
        scene = build(RECIPES["bank"])
        for bad in ([1.0], np.full(len(scene.bank), -1.0), scene.bank * np.nan):
            with self.assertRaisesRegex(ValueError, "force curvature"):
                scene.solve(SimpleNamespace(curvature=lambda *args: bad))
        for law in (None, lateral_law("reference/1")):
            np.testing.assert_array_equal(scene.solve(law).speed_mps, scene.solve(lateral_law()).speed_mps)
        with self.assertRaises(ValueError):
            experiment("unknown")
        with self.assertRaises(ValueError):
            experiment(repeats=1)
        for kwargs in (dict(qualifying=True), dict(pit_speeds=(20.0, 30.0, 30.0))):
            with self.assertRaisesRegex(ValueError, "main speed profiles"):
                profiles(None, {}, model="projected/1", **kwargs)
        opts = parser().parse_args(["export", "in.zip", "--game", "local", "--verify-only"])
        self.assertFalse(hasattr(opts, "model"))
        self.assertEqual(lateral_law().key, "reference/1")
