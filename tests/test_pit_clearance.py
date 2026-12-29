"""Static PIT oracles use generated geometry only, including a sub-grid rail."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from f1_ai.games.f1_25 import pit_audit as audit
from f1_ai.games.f1_25.clearance import Surface
from f1_ai.games.f1_25.pit_sampling import PitSafety, pit_axis, sampling_counts
from f1_ai.games.f1_25.pit_vehicle import steering_geometry, steering_view, wheel_geometry
from f1_ai.games.f1_25.space_coverage import NativeTrackSpace
from f1_ai.games.f1_25.space_lines import WAYPOINTS


def vehicle():
    root = ET.Element("Vehicle")
    steering = ET.SubElement(root, "Steering")
    ET.SubElement(steering, "MaxSteeringLock", value="0.3")
    ET.SubElement(steering, "AckermannSteering", value="-0.02")
    upgrade = ET.SubElement(root, "Upgrade", name="very_high")
    ET.SubElement(ET.SubElement(upgrade, "Steering"), "MaxSteeringLock", value="0.5")
    suspension = ET.SubElement(root, "SuspensionSystem")
    tyre = ET.SubElement(suspension, "Tyre", name="example")
    ET.SubElement(tyre, "TyreWidth", value="0.32")
    ET.SubElement(tyre, "TyreRadius", value="0.34")
    for z in ("1.72", "-1.72"):
        axle = ET.SubElement(suspension, "Suspension")
        for key, value in dict(
            LocalRestPositionX="0.76", LocalRestPositionZ=z, Toe="0", TyreType="example", UseModelPositions="false"
        ).items():
            ET.SubElement(axle, key, value=value)
    return root


def volumes():
    root = ET.Element("VolumeData")
    for name, height in (("pit", 0), ("main", 8)):
        group = ET.SubElement(root, "VolumeList", type=name)
        edges = ET.SubElement(ET.SubElement(group, "Volume"), "Gates")
        for z in (-100, 100):
            ET.SubElement(
                edges, "Gate", **{f"point{i + 1}": f"{x},{height},{z}" for i, x in enumerate((-5, -1, 1, 5))}
            )
    return root


def route():
    root = ET.Element("RouteData")
    gates, links, routes = [ET.SubElement(root, k) for k in ("gates", "links", "routes")]
    for i in range(13):
        g = ET.SubElement(gates, "gate", id=str(i))
        ET.SubElement(g, "position", x="0", y="0", z=str(3 * i))
        ET.SubElement(g, "normal", x="1", y="0", z="0")
        rows = ET.SubElement(g, "waypoints", num_waypoints="7")
        for k, value in enumerate((-1, 1, -2, 2, 0, -1.7, 1.7)):
            ET.SubElement(rows, "waypoint", id=str(k), type=WAYPOINTS[k], length=str(value))
    for kind, sequence in (("track", [0, 10, 11, 12, 0]), ("pit", list(range(11)))):
        start = len(links)
        for a, b in zip(sequence, sequence[1:]):
            ET.SubElement(links, "link", id=str(len(links)), from_gate=str(a), to_gate=str(b))
        ET.SubElement(routes, "route", type=kind, from_link=str(start), to_link=str(len(links) - 1))
    return root


class Flat(Surface):
    """Analytical horizontal plane. Use the actual wall, wheel and envelope checks."""

    def __init__(self, triangles=()):
        self.ground_codes = np.array(["SDT+"])
        self.ground_triangles = np.zeros((1, 3, 3))
        self.wall_triangles = np.asarray(triangles, dtype=np.float32).reshape(-1, 3, 3)

    def _ground_hit_raw(self, points):
        n = np.asarray(points).reshape(-1, 3).shape[0]
        return np.zeros(n), np.full(n, "SDT+", object), np.ones(n, bool), np.zeros(n, bool)


def run_axis(road):
    space = NativeTrackSpace(volumes())
    ids, plan, maximum = pit_axis(route())
    safety = PitSafety(
        road, [dict(wheels=wheel_geometry(vehicle()))], space.covered, "PAVED", lambda p: space.covered(p, "pit")
    ).with_tracking(0.25, 4)
    return audit.measure(plan, len(ids), safety)


class StaticPit(unittest.TestCase):
    def test_tyre_projection_and_steering_are_distinct_bounds(self):
        car = vehicle()
        high = steering_view(car, "VERY_HIGH")
        front = wheel_geometry(high)[0]
        self.assertAlmostEqual(front["half_length"], np.hypot(0.16, 0.34))
        self.assertGreater(front["half_width"], wheel_geometry(car)[0]["half_width"])
        self.assertAlmostEqual(steering_geometry(car)["min_radius_m"], 3.44 / np.tan(0.28) + 0.76)
        self.assertLess(steering_geometry(high)["min_radius_m"], steering_geometry(car)["min_radius_m"])
        self.assertEqual(car.find("Steering/MaxSteeringLock").get("value"), "0.3")
        ET.SubElement(car.find("Upgrade"), "Body")
        with self.assertRaisesRegex(ValueError, "upgrade"):
            steering_view(car, "VERY_HIGH")

    def test_three_bands_deck_selection_and_float32_boundary(self):
        space = NativeTrackSpace(volumes())
        eps = space.epsilon
        xyz = [[0, 0, 1], [0, 8, 1], [5 + eps, 3, 0], [5 + 2 * eps, 3, 0], [0, -2, 1], [0, 5, 0]]
        masks = space.coverage_masks(xyz, (None, "main", "pit"))
        np.testing.assert_array_equal(masks["pit"], [True, False, True, False, True, False])
        np.testing.assert_array_equal(masks["main"], [False, True, False, False, False, False])
        np.testing.assert_array_equal(masks[None], masks["pit"] | masks["main"])
        repeated = np.tile(xyz, (850, 1))
        np.testing.assert_array_equal(space.covered(repeated, "pit"), np.tile(masks["pit"], 850))
        root = volumes()
        root.find(".//Gate").set("point1", "0,0,nan")
        with self.assertRaises(ValueError):
            NativeTrackSpace(root)

    def test_one_sided_stations_and_budget(self):
        root = route()
        ids, plan, maximum = pit_axis(root)
        self.assertEqual(ids, list(range(11)))
        self.assertEqual(maximum["curvature"], 0.0)
        # A 3 m chord has exactly representable 1 m Bezier spans.
        self.assertEqual(len(plan["points"]), 8 * 16)
        np.testing.assert_array_equal(plan["points"][15], plan["points"][16])
        root.find("links")[5].set("from_gate", "8")
        with self.assertRaisesRegex(ValueError, "Disconnected"):
            pit_axis(root)
        with self.assertRaisesRegex(ValueError, "budget"):
            sampling_counts(dict(line=np.array([[0, 0, 0], [0, 0, 1], [0, 0, 20000], [0, 0, 20001]])))

    def test_on_line_reserve_and_pose_only_are_disjoint_at_each_sample(self):
        for x, at_centre in ((.9, "on_line"), (1.2, "reserve_only"), (1.49, "tracking_only")):
            rail = [[x, .1, 18.05], [x, .1, 18.06], [x, .2, 18.05]]
            result, bad, stats = run_axis(Flat([rail]))
            groups = result["breakdown"]
            self.assertEqual(sum(groups.values()), int(bad.sum()))
            self.assertGreater(groups[at_centre], 0)
            self.assertEqual(len(stats["on_line_indices"]), groups["on_line"])
            self.assertEqual(result["on_line_causes"]["wall"], groups["on_line"])
            self.assertEqual(bool(groups["on_line"]), x == .9)
            self.assertEqual(result["zero_pose"]["body"]["count"], groups["on_line"] + groups["reserve_only"])
            for name in groups:
                self.assertEqual(sum(row["breakdown"][name] for row in result["sections"]), groups[name])
            self.assertFalse(result["axis_passed"])

    def test_trackspace_margin_uses_its_own_centred_probes(self):
        ids, plan, _ = pit_axis(route())
        for width, group in ((1.20, "reserve_only"), (.95, "on_line"), (1.4, "tracking_only")):
            safety = PitSafety(Flat(), [dict(wheels=wheel_geometry(vehicle()))],
                               lambda xyz: abs(xyz[:, 0]) < width, "PAVED",
                               lambda xyz: np.ones(len(xyz), bool)).with_tracking(.25, 4)
            result, bad, _ = audit.measure(plan, len(ids), safety)
            self.assertTrue(bad.all())
            self.assertEqual(result["breakdown"][group], len(bad))

    def test_separate_locations_do_not_cover_clean_samples_in_one_cubic(self):
        ids, plan, _ = pit_axis(route())
        def centre(xyz):
            return ~((abs(xyz[:, 2] - 13.) < .01) | (abs(xyz[:, 2] - 14.) < .01))

        safety = PitSafety(Flat(), [dict(wheels=wheel_geometry(vehicle()))],
                           lambda xyz: np.ones(len(xyz), bool), "PAVED", centre)
        result, bad, _ = audit.measure(plan, len(ids), safety)
        self.assertEqual(len(result["axis_faults"]["groups"]), 1)
        self.assertEqual(len(result["sections"]), 2)
        self.assertEqual(result["on_line_causes"]["pit_centre"], 2)
        for row in result["sections"]:
            self.assertEqual(row["first_sample"], row["last_sample"])
            self.assertTrue(bad[row["first_sample"]])

    def test_projection_only_is_identified_without_accepting_the_road(self):
        class NarrowRoad(Flat):
            def _ground_hit_raw(self, points):
                y, code, valid, missing = super()._ground_hit_raw(points)
                code[abs(np.asarray(points).reshape(-1, 3)[:, 0]) > .87] = "GRS+"
                return y, code, valid, missing

        result, bad, _ = run_axis(NarrowRoad())
        self.assertTrue(bad.all())
        self.assertEqual(result["on_line_causes"]["projection_only"], len(bad))
        self.assertEqual(result["breakdown"]["on_line"], len(bad))
        self.assertFalse(result["axis_passed"])

    def test_radius_distinguishes_vehicle_minimum_and_margin_at_both_boundaries(self):
        result, _, _ = run_axis(Flat())
        cases = [(1/10. - .001, "reserve"), (1/10., "reserve"), (1/10. + .001, "model"),
                 (1/12., "clear"), (0., "clear")]
        for curve, expected in cases:
            finding = audit._diagnosis(result, curve, 10., 12.)
            self.assertEqual(finding["steering"], expected)
            self.assertEqual(finding["priority"], {"reserve": "margin", "model": "review", "clear": "clear"}[expected])

    def test_paved_line_and_subgrid_wall_in_tracking_envelope(self):
        result, bad, stats = run_axis(Flat())
        self.assertTrue(result["axis_passed"])
        self.assertFalse(bad.any())
        self.assertEqual(stats["geometry_profiles"], 1)
        self.assertEqual(result["body"]["tracking_pose_checks"], 9 * result["samples"])
        rail = [[1.49, 0.1, 18.05], [1.49, 0.1, 18.06], [1.49, 0.2, 18.05]]
        result, bad, _ = run_axis(Flat([rail]))
        self.assertGreater(result["body"]["wall_bad"], 0)
        self.assertEqual(result["body"]["wall_bad"], int(bad.sum()))
        self.assertEqual(sum(r["causes"]["wall"] for r in result["sections"]), int(bad.sum()))
        self.assertGreater(result["axis_faults"]["central"], 0)
        self.assertEqual(result["zero_pose"]["body"]["count"], 0)
        self.assertFalse(result["axis_passed"])

    def test_unresolved_tyre_contact_is_localised_and_distinct_from_a_barrier(self):
        class Gap(Flat):
            def _ground_hit_raw(self, points):
                y, c, v, missing = super()._ground_hit_raw(points)
                x, _, z = np.asarray(points).reshape(-1, 3).T
                missing[:] = (abs(x - .81) < .02) & (abs(z - 14.) < .45)
                v[missing] = False
                c[missing] = ""
                return y, c, v, missing

        result, bad, _ = run_axis(Gap())
        causes = [part["causes"] for part in result["sections"]]
        self.assertTrue(bad.any())
        self.assertGreater(sum(c["unresolved"] for c in causes), 0)
        self.assertEqual(sum(c["unresolved"] for c in causes), result["body"]["wheel_bad"])
        self.assertEqual(sum(c["wall"] for c in causes), 0)

    def test_typed_surface_and_a_bounded_missing_only_seam(self):
        class Ground(Flat):
            def _ground_hit_raw(self, p):
                p = np.asarray(p).reshape(-1, 3)
                y, c, v, m = super()._ground_hit_raw(p)
                m[:] = np.hypot(p[:, 0], p[:, 2]) < 0.001
                v[m] = False
                c[m] = ""
                c[p[:, 0] > 0.25] = "GRS+"
                return y, c, v, m

        road = Ground()
        y, c, v, detail = road.ground_hit([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], return_details=True)
        self.assertEqual(detail["inferred_hard_seam_samples"], 1)
        self.assertEqual(c.tolist(), ["SDT+", "GRS+"])
        self.assertTrue(v.all())
        result, _, _ = run_axis(road)
        self.assertEqual(result["body"]["wheel_bad"], result["samples"])
        self.assertEqual(result["body"]["wall_bad"], 0)
        self.assertEqual(result["zero_pose"]["wheel"]["count"], result["samples"])

    def test_upper_surface_and_vertical_obstacle_ownership(self):
        # The SIGN tile is not a wall. A vertical collision rail is.
        top = [[0, 0, 0], [0, 0, 2], [2, 0, 0]]
        side = [[0, 0, 0], [0, 1, 0], [0, 0, 2]]
        road = Surface.from_triangles([top, side, side], ["CON+", "WALL", "SIGN"])
        self.assertEqual(road.ground_codes.tolist(), ["CON+"])
        self.assertEqual(len(road.wall_triangles), 1)
        with self.assertRaisesRegex(ValueError, "upward"):
            Surface.from_triangles([side], ["WALL"])

    def test_export_physical_refusal_precedes_writing(self):
        job = SimpleNamespace(
            report={"warnings": []}, settings={}, plot_data=False, package=SimpleNamespace(inventory={})
        )
        self.assertFalse(audit.check_export(job, None, required=True))
        self.assertFalse(job.report["export_supported"])
        self.assertEqual(job.report["status"], "Rejected")
        self.assertEqual(job.report["pit_clearance"]["status"], "Inconclusive")
        with (
            patch("f1_ai.swofty_export.native.prepare", return_value=job),
            patch("f1_ai.swofty_export._write") as writer,
        ):
            from f1_ai.swofty_export import export

            result = export(__file__, None, None, require_pit_clearance=True)
        self.assertEqual(result["status"], "Rejected")
        writer.assert_not_called()
        self.assertNotIn("export", result)

    def test_keeping_authored_gates_retains_diagnostic_map_with_native_sampling(self):
        job = SimpleNamespace(report={"warnings": []}, settings={}, plot_data=True, sources={},
                              package=SimpleNamespace(inventory={"TS": 1}))

        def inspect(*args, plot, fit, **kwargs):
            self.assertFalse(fit)
            plot.update(pit_faults=[1], pit_points_m=[[0., 0., 0.], [0., 0., .2]])
            return dict(status="Rejected", checks={"steering": True},
                        axis=dict(samples=2, axis_faults=dict(count=1, central=0),
                                  body=dict(wall_bad=1, wheel_bad=0), trackspace_bad=0, pit_centre_bad=0))

        with patch("importlib.util.find_spec", return_value=True), patch.object(audit, "assess", inspect):
            self.assertTrue(audit.check_export(job, None, required=False, fit=False))
        self.assertNotIn("pit_correction", job.report)
        self.assertEqual(job.report["pit_plot"]["pit_faults"], [1])
        self.assertEqual(job.report["pit_plot"]["pit_points_m"][1][2], .2)

    def test_new_junction_deficit_blocks_even_an_advisory_export(self):
        job = SimpleNamespace(
            report={"warnings": []},
            settings={},
            plot_data=False,
            sources={},
            package=SimpleNamespace(inventory={"TS": 1}),
        )
        checks = dict(
            status="Rejected",
            checks={"steering": True},
            axis=dict(
                samples=1,
                axis_faults=dict(count=1, central=0),
                body=dict(wall_bad=1, wheel_bad=0),
                trackspace_bad=0,
                pit_centre_bad=0,
            ),
            junction_comparison=dict(
                original_steering_passed=True, junctions=[dict(original_bad=0, candidate_bad=1)]
            ),
        )
        with (
            patch("importlib.util.find_spec", return_value=True),
            patch.object(audit, "assess", return_value=checks),
        ):
            self.assertFalse(audit.check_export(job, None, required=False))
        self.assertIn("lost a passing", job.report["export_blocked"])
