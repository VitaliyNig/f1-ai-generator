"""Only admit complete, verifiable native pit stencils on synthetic roads."""

from copy import deepcopy
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from f1_ai.games.f1_25 import bxml, pit_audit, pit_fit, pit_search, pit_transfer
from f1_ai.games.f1_25.pit_sampling import pit_axis, PitSafety
from f1_ai.games.f1_25.pit_vehicle import wheel_geometry
from f1_ai.games.f1_25.space_coverage import NativeTrackSpace
from f1_ai.swofty import Package
from test_pit_clearance import Flat, route, vehicle, volumes


def example():
    root = route()
    for gate in root.find("gates"):
        gate.find("normal").set("x", "-1")
    root.find("gates")[12].find("position").set("z", "-3")
    ts = ET.Element("Space")
    path = ET.SubElement(ts, "TrackSpaceSpline", name="pit_1")
    for i in range(11):
        ET.SubElement(path, "Knot", position=f"0,0,{3*i}")
    data = bxml.encode(root, little=True), bxml.tsmd(root)
    return Package({}, dict(AISplineData=root, TrackSpace=ts), {}, "", {0: dict(type="AISplineData", data=data)})


def attempt(road, coverage=None, target=15.4):
    package = example()
    root = package.roots["AISplineData"]
    original = ET.tostring(root)
    space = NativeTrackSpace(volumes())
    safety = PitSafety(road, [dict(wheels=wheel_geometry(vehicle()))], space.covered, "PAVED",
                       coverage or (lambda p: space.covered(p, "pit"))).with_tracking(.25, 4.)
    ids, plan, maximum = pit_axis(root)
    axis, bad, _ = pit_audit.measure(plan, len(ids), safety)
    baseline = dict(status="Passed" if axis["axis_passed"] else "Rejected",
                    axis=axis, curvature=dict(maximum=maximum))
    # The tiny example has no garage boxes, pit limiters or race markers.
    with patch.object(pit_transfer.layout_guards, "validate", return_value={"verified": True}):
        report, result = pit_fit.propose(package, plan, bad, safety, target, baseline, cap=60, progress=None)
    if original != ET.tostring(root):
        raise AssertionError("In-place change to the input")
    return report, result


def short_rail(z=15.05):
    return Flat([[[1.49, .1, z], [1.49, .1, z + .01], [1.49, .2, z]]])


class FittedPit(unittest.TestCase):
    def test_paved_detour_with_native_roundtrip_and_station_checks(self):
        report, result = attempt(short_rail())
        self.assertEqual(report["status"], "Corrected", report)
        saved, layout, _, bad, maximum, axis, _ = result
        proof = report["proof"]
        self.assertTrue(layout["verified"] and proof["readback"])
        self.assertFalse(bad.any())
        self.assertTrue(axis["axis_passed"])
        self.assertLessEqual(maximum["curvature"], 1. / 15.4)
        self.assertGreater(proof["original_affected_bad"], 0)
        self.assertLess(proof["max_boundary_drift_xz_m"], 1.e-6)
        self.assertTrue(0 < proof["max_shift_m"] <= 1.5)
        self.assertTrue(set(proof["gates"]) <= set(range(1, 10)))
        self.assertGreaterEqual(min(proof["link_radii_after_m"]), 15.4)
        combined = pit_transfer.overlay(example().roots["AISplineData"], saved, proof["gates"])
        self.assertEqual(ET.tostring(combined), ET.tostring(saved))

    def test_frozen_cubic_stays_rejected_after_independent_correction(self):
        report, result = attempt(short_rail(12.), lambda p: p[:, 2] < 26.99)
        self.assertEqual(report["status"], "Partial", report)
        self.assertIn(8, report["no_pass_band"])
        self.assertNotIn(8, report["proof"]["segments"])
        self.assertEqual(report["proof"]["remaining_affected_bad"], 0)
        self.assertEqual(result[-2]["axis_faults"]["count"], 1)
        self.assertFalse(result[-2]["axis_passed"])
        location = pit_audit._locations(result[0], example().roots["TrackSpace"], result[2],
                                        result[-2], result[4], True)
        self.assertEqual(location["coordinate"], "approximate_pit_1_m")
        self.assertAlmostEqual(location["sections"][0]["start_m"], 27.)
        self.assertEqual(location["sections"][0]["pit_centre"], 1)

    def test_already_clear_and_impossible_leave_source_intact(self):
        clear, result = attempt(Flat())
        self.assertIsNone(result)
        self.assertEqual(clear["status"], "AlreadyClear")
        blocked, result = attempt(Flat(), lambda p: p[:, 2] < 21.)
        self.assertIsNone(result)
        self.assertEqual(blocked["status"], "Unchanged")
        self.assertEqual(blocked["no_pass_band"], [6, 7, 8])
        self.assertFalse(blocked["accepted"])

    def test_boundary_and_same_deck_guards(self):
        pkg = example()
        source = pkg.roots["AISplineData"]
        data = pit_transfer.controls(source)
        shifts = np.zeros(11)
        for k, dx in ((0, .1), (10, .1), (5, .99), (5, np.nan)):
            shifts.fill(0.)
            shifts[k] = dx
            with self.assertRaisesRegex(ValueError, "measured gate"):
                pit_transfer.readback(pkg, data, shifts, Flat(), cap=60.)
        shifts[5] = .15
        with patch.object(pit_transfer.layout_guards, "validate"):
            saved, _, _ = pit_transfer.readback(pkg, data, shifts, Flat(), cap=60.)
        saved.find("gates")[2].set("unrelated", "value")
        with self.assertRaisesRegex(ValueError, "Protected"):
            pit_transfer._verify(source, saved, [5], data.points[[5]] + .15*data.right[[5]], data.right[[5]])
        pkg.records[0]["data"] = (pkg.records[0]["data"][0], b"wrong")
        with self.assertRaisesRegex(ValueError, "TSMD"):
            pit_transfer.readback(pkg, data, shifts, Flat(), cap=60.)

    def test_slope_preserves_clearance_and_rejects_vertical_discontinuities(self):
        class Incline(Flat):
            slope = .05

            def _ground_hit_raw(self, points):
                height, codes, ok, missing = super()._ground_hit_raw(points)
                height[:] = np.asarray(points)[:, 0] * self.slope
                return height, codes, ok, missing

        road = Incline()
        origin = np.array([[0., .03, 1.]])
        right = np.array([[1., 0., 0.]])
        point, normal = pit_transfer._project(road, origin, origin + right, right)
        np.testing.assert_allclose(point[0], [1., .08, 1.])
        self.assertAlmostEqual(normal[0, 1] / normal[0, 0], road.slope)
        road.slope = .22
        with self.assertRaisesRegex(ValueError, "cross slope"):
            pit_transfer._project(road, origin, origin + right, right)
        road.slope = .9
        with self.assertRaisesRegex(ValueError, "same-deck"):
            pit_transfer._project(road, origin, origin + right, right)

    def test_stencil_closure_budget_and_final_readback_tamper(self):
        zero = np.zeros(3)
        cuts = [pit_search.Section(4, 0., zero, zero, .1, .3)]
        self.assertEqual(list(pit_search.windows(15, {4}, {3}, cuts)), [])
        self.assertEqual(list(pit_search.windows(120, range(1, 106), set())), [])
        self.assertEqual(pit_search._bands(np.arange(3), np.array([True, False, True])), [])
        _, plan, _ = pit_axis(route())
        good = np.zeros(len(plan["points"]), bool)
        with self.assertRaisesRegex(ValueError, "probes"):
            pit_search.sections(plan, ~good, None, limit=1)
        other = deepcopy(plan)
        other["points"][0, 0] += .0001
        with self.assertRaisesRegex(ValueError, "unverified"):
            pit_fit._confirm(plan, other, [4], good, good)
        with self.assertRaisesRegex(ValueError, "passing"):
            pit_fit._confirm(plan, plan, [4], good, plan["segment"] == 4)
