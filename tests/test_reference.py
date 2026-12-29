"""Protocol controls with invented clocks, no installation required."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from f1_ai.experiments import metrics
from f1_ai.games.f1_25 import reference as run, reference_inputs as ri, reference_metrics as rm
from f1_ai.jobs import Cancelled


class AlignedMeasurements(unittest.TestCase):
    def test_constant_speed_error_sign_units_and_sectors(self):
        stations = np.arange(0.0, 51.0, 5.0)
        r = metrics.motion(
            stations,
            stations / 10.0,
            stations / 20.0,
            np.full(len(stations), -0.1),
            sectors=[13.0, 32.0],
            corners=[(10.0, 20.0), (46.0, 50.0), (44.0, 2.0)],
        )
        self.assertAlmostEqual(r["speed_mps"]["rmse"], 10.0)
        self.assertAlmostEqual(r["end_delta_s"], -2.5)
        np.testing.assert_allclose(r["sector_delta_s"], [-0.65, -0.95, -0.9])
        self.assertAlmostEqual(r["longitudinal_mps2"]["mae"], 0.0)
        self.assertAlmostEqual(r["lateral_mps2"]["bias"], -30.0)
        self.assertEqual(r["corners"]["outside"], 2)
        self.assertEqual(r["corners"]["apex_mps"]["mae"], 10.0)
        self.assertEqual(r["braking"]["paired"], 0)

    def test_only_the_observed_apex_is_the_reference(self):
        corners = metrics._corners(np.arange(5.0), (np.array([4, 3, 2, 3, 4]), np.array([4, 2, 5, 4, 4])), [(0, 4)])
        self.assertEqual(corners["apex_mps"]["bias"], 3.0)
        with self.assertRaises(ValueError):
            metrics.errors([1], [1, 1])
        with self.assertRaises(ValueError):
            metrics.clock_error([[0, 1]], [[0, 0]], 5.0)
        with self.assertRaises(ValueError):
            metrics.motion([0, 5, 10], [0, 1, 2], [0, 1, 2], [0, math.nan, 0])

    def test_brake_windows_do_not_bridge_or_reuse_matched_events(self):
        self.assertEqual(
            metrics.episodes([1, 3, 5, 7, 9], np.array([-2.0, -1.0, -3.0, -4.0])),
            [(1.0, 3.0, 2.0), (5.0, 9.0, 4.0)],
        )
        r = metrics.brake_error([(0, 3, 3), (4, 10, 5)], [(0, 9, 7), (15, 19, 3)])
        self.assertEqual([r[k] for k in ("paired", "missed", "extra")], [1, 1, 1])
        self.assertEqual(r["peak_deceleration_mps2"]["bias"], 2.0)
        self.assertEqual(r["start_m"]["bias"], -4.0)
        self.assertEqual(r["length_m"]["bias"], 3.0)

    def test_offset_never_uses_same_venue_or_its_reverse(self):
        data = [
            dict(category=k, family=f, model="q", condition="dry", error=metrics.residuals([v]))
            for k, f, v in (
                ("x", "a", 4.0),
                ("x", "a", 8.0),
                ("x", "b", 1.0),
                ("x", "c", 3.0),
                ("y", "a", 300.0),
                ("y", "b", 5.0),
                ("y", "c", 7.0),
            )
        ]
        a = next(x for x in metrics.transfer(data) if x["category"] == "x" and x["family"] == "a")
        self.assertEqual(a["same_class"]["offset_mps"], 2.0)
        self.assertEqual(a["other_classes"]["offset_mps"], 6.0)
        self.assertEqual(a["same_class"]["train_families"], 2)
        self.assertAlmostEqual(a["same_class"]["rmse_mps"], math.sqrt(20.0))
        self.assertAlmostEqual(a["other_classes"]["rmse_mps"], 2.0)

    def test_prefix_restriction_requires_an_identical_main_axis_and_headers(self):
        def vp(m=4, p=3):
            return [
                (
                    3,
                    17,
                    [
                        ((tyre, 1.0, 1.0, 0, 0, 800.0, grip), np.arange(n, dtype="<f4"))
                        for tyre, grip in ((0, 1.0), (1, float(np.float32(0.6))))
                    ],
                )
                for n in (m, p)
            ]

        row = rm.clocks(vp(), vp(p=4))
        self.assertEqual(row["pit_1"]["compared_samples"], 3)
        self.assertEqual(row["pit_1"]["wets"]["speed_mps"]["mae"], 0.0)
        with self.assertRaises(ValueError):
            rm.clocks(vp(), vp(m=5))
        with self.assertRaises(ValueError):
            rm.choose_row(vp()[0][2], 1, 0.5, 800)
        self.assertEqual(rm.choose_row(vp()[0][2], 1, 0.6, 800), 1)
        changed = vp()
        changed[1][2].reverse()
        with self.assertRaises(ValueError):
            rm.clocks(vp(), changed)

    def test_only_exact_repeated_wear_endpoints_are_collapsed(self):
        def doc(progress, wear):
            row = dict(
                samples_progress=["fp32 " + str(x) for x in progress],
                samples_endingWear=["fp32 " + str(x) for x in wear],
                wear="fp32 0",
                startingProgress="fp32 0",
            )
            return dict(
                TTWD=dict(tyre_list=[dict(mass_list=[dict(difficulty_list_=[dict(startingWears_list=[row])])])])
            )

        d = doc([0, 0.5, 1, 1], [0, 0.1, 0.2, 0.2])
        with self.assertRaises(ValueError):
            rm.strategy_data.validate(d, "tyres")
        self.assertEqual(rm._unique_endpoints(d), [0])
        self.assertEqual(rm._unique_endpoints(d), [])
        for x, y in (
            ([0, 0.5, 1, 1], [0, 0.1, 0.2, 0.3]),
            ([0, 0.5, 0.5, 1], [0, 0.1, 0.1, 0.2]),
            ([0, 1], [0, 0.2, 0.2]),
            ([0, 0.5, 1, 1], [0, 0.3, 0.2, 0.2]),
        ):
            with self.assertRaises(ValueError):
                rm._unique_endpoints(doc(x, y))

    def test_sector_projection_uses_closed_knot_axis_and_elevation(self):
        tm = ET.Element("TM")
        for i, (a, b) in enumerate(((0, 0.25), (0.25, 0.625), (0.625, 1)), 1):
            ET.SubElement(tm, "MarkupElement", Name=f"sector{i}", Start=str(a), End=str(b), SplineName="maintrack")
        p = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 10], [0, 0, 10]], float)
        grid = dict(points_xyz=p, stations_m=np.arange(4) * 10.0, length_m=40.0)
        for knots in (p, np.vstack((p, p[0]))):
            cuts, err = ri.sector_markers(tm, knots, grid)
            np.testing.assert_allclose(cuts, [10.0, 25.0])
            np.testing.assert_allclose(err, [0.0, 0.0])
        tm[1].set("Start", ".24")
        with self.assertRaises(ValueError):
            ri.sector_markers(tm, p, grid)

    def test_partial_surfaces_missing_cells_and_cancellation_remain_visible(self):
        with self.assertRaises(ValueError):
            run.selection(["../unknown"], False)
        with self.assertRaises(ValueError):
            run.selection(["monza", "monza"], False)
        layout = SimpleNamespace(report=dict(panel="partial"))
        skipped = run._circuit(layout, None, "monza", {"car": object()}, 3, False, None, 0, 1)
        report = run.summarize({"monza": skipped})
        self.assertEqual(report["checks"], {"Not Tested": 1})
        self.assertFalse(report["transfer_complete"])
        self.assertEqual(report["status"], "Inconclusive")
        layout.package = layout.geometry = layout.conditions = None
        with patch.object(run.strategy_job, "Strategy"), patch.object(ri, "vehicle_inputs", side_effect=Cancelled):
            with self.assertRaises(Cancelled):
                run._circuit(layout, None, "monza", {"car": object()}, 3, True, None, 0, 1)
        with (
            patch.object(run.strategy_job, "Strategy"),
            patch.object(ri, "vehicle_inputs", side_effect=ValueError("test")),
        ):
            failed = run._circuit(layout, None, "monza", {"car": object()}, 3, True, None, 0, 1)
            self.assertEqual(run.summarize({"monza": failed})["status"], "Failed")
