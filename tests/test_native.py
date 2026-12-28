"""Small invented track, native binary boundaries and serialized physical invariants."""
from pathlib import Path
import math
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from f1_ai.files import output_tree
from f1_ai.games.f1_25 import analysis, bxml, native, synthesis, vp_times as vp
from f1_ai.games.f1_25.formats import parse_bxml
from f1_ai.swofty import Package


def ellipse():
    root = ET.Element("track")
    gates = ET.SubElement(root, "gates")
    links = ET.SubElement(root, "links")
    count = 80
    for i in range(count):
        u = 2*math.pi*i/count
        gate = ET.SubElement(gates, "gate", id=str(i))
        ET.SubElement(gate, "position", x=str(140*math.cos(u)), z=str(48*math.sin(u)), y=str(2*math.sin(u)))
        ET.SubElement(gate, "normal", x=str(math.cos(u)), z=str(math.sin(u)), y="0")
        waypoints = ET.SubElement(gate, "waypoints")
        for t, w in (("racing_line", 0), ("left_racing_limit", -5), ("right_racing_limit", 5)):
            ET.SubElement(waypoints, "waypoint", type=t, length=str(w))
        ET.SubElement(links, "link", id=str(i), from_gate=str((i-1) % count), to_gate=str(i))
    routes = ET.SubElement(root, "routes")
    ET.SubElement(routes, "route", type="track", from_link="0", to_link=str(count-1))
    for channel, markers in (("corner_start_line", [(0, 72), (1, 32)]),
                             ("corner_end_line", [(0, 8), (1, 48)]),
                             ("brake_line", [(0, 0), (1, 40), (910, 22)])):
        node = ET.SubElement(root, channel+"s")
        for key, gate in markers:
            ET.SubElement(node, channel, id=str(key), gate_id=str(gate))
    track = ET.Element("TrackSpace")
    path = ET.SubElement(track, "TrackSpaceSpline", name="pit_1")
    for x in (-103, -90, 60, 104):
        ET.SubElement(path, "Knot", position=f"{x},2,52")
    tm = ET.Element("TM")
    ET.SubElement(tm, "MarkupElement", Name="pit_limiter_on", SplineName="pit_1", Start=".3", End=".71")
    return Package({}, {"AISplineData": root, "TrackSpace": track, "TM": tm}, {}, "synthetic")


def headers(widths=(5, 3)):
    return [(3, 73, [((tyre, 1., 1., 0, 0, 830., grip), np.arange(width, dtype="<f4"))
                     for tyre, grip in ((0, 1.), (1, .7))]) for width in widths]


def compute(*, short_pit=False, installed=False, short_main=False, extra_brake=False):
    geometry = native.layout(ellipse())
    ais, lines, points, limiter = geometry
    grids = synthesis.vp_route_grids(ais, points)
    car = synthesis._synthetic_vtf_profile("f1_2026_vehicle_package", "example")
    schema = synthesis._build_default_brake_schema(car.package, lines, 20.)
    if extra_brake:
        import copy
        for label in ("slicks", "wets"):
            tyre = schema.find("brake_line_tyre_sets_" + label)
            marker = copy.deepcopy(tyre[0])
            marker.set("id", "919")
            tyre.append(marker)
    records = {"AIBrakeSettings": {"data": [bxml.encode(schema, little=True), bxml.tsmd(schema)]},
               "VPTimes": {"data": [vp.encode(headers([len(grid["stations_m"]) for grid in grids]))]}}
    if short_main:
        blocks = vp.decode(records["VPTimes"]["data"][0])
        blocks[0][2][:] = [(h, t[:-4]) for h, t in blocks[0][2]]
        records["VPTimes"]["data"][0] = vp.encode(blocks)
    if short_pit:
        blocks = vp.decode(records["VPTimes"]["data"][0])
        blocks[1][2][:] = [(h, t[:-1]) for h, t in blocks[1][2]]
        records["VPTimes"]["data"][0] = vp.encode(blocks)
    if installed:
        return native._solve_vehicle(records, car, geometry, grids, cap=20., wing="medium", pressure=1.,
                                     options=None, added_ids=frozenset(), installed_reference=True)
    return native.synthesize(records, car, geometry, grids, cap=20., wing="medium", pressure=1.)


class NativeTests(unittest.TestCase):
    def test_connector_keeps_named_limiter_and_reports_unknown_when_absent(self):
        from f1_ai.games.f1_25 import connectors, layout_guards

        pkg = ellipse()
        tm = pkg.roots["TM"]
        ts = pkg.roots["TrackSpace"]
        fork = np.array([-110., 2., 52.])
        first = np.array([[-103., 2., 52.]])
        before = ET.tostring(tm)
        # 7 m chord plus 0.9 of the first 13 m knot interval. Low approach
        # speed avoids subtracting a braking distance from this control.
        margin = connectors._braking_margin_before_limiter(fork, first, ts, tm, 10.)
        self.assertAlmostEqual(margin, 18.7)
        pkg.manifest.update(activation={}, track_code="synthetic")
        native.layout(pkg)
        for repair in (False, True):
            with self.assertRaisesRegex(ValueError, "pit_lim_on"):
                layout_guards.validate(pkg, repair=repair)
        self.assertEqual(ET.tostring(tm), before)
        tm.clear()
        self.assertIsNone(connectors._braking_margin_before_limiter(fork, first, ts, tm, 10.))
        with self.assertRaisesRegex(ValueError, "pit_limiter_on"):
            native.layout(pkg)

    def test_explicit_types_take_priority_for_geometry_but_conflicts_block_output(self):
        from f1_ai.games.f1_25 import connectors, layout_guards

        pkg = ellipse()
        tm = pkg.roots["TM"]
        marker = ET.SubElement(tm, "MarkupElement", Name="legacy", SplineName="pit_1", Start=".5", End=".8")
        attr = ET.SubElement(ET.SubElement(marker, "Attributes"), "Attribute", Type="PIT_LIM_ON")
        fork = np.array([-110., 2., 52.])
        first = np.array([[-103., 2., 52.]])
        margin = connectors._braking_margin_before_limiter(fork, first, pkg.roots["TrackSpace"], tm, 10.)
        self.assertAlmostEqual(margin, 7. + 13. + 75.)
        with self.assertRaisesRegex(ValueError, "limiter"):
            native.layout(pkg)
        with self.assertRaisesRegex(ValueError, "pit_lim_on"):
            layout_guards._find_limiter_element(tm)
        tm.remove(tm[0])
        marker.set("Name", "pit_limiter_on")
        with self.assertRaisesRegex(ValueError, "pit_lim_on"):
            layout_guards._find_limiter_element(tm)
        attr.set("Type", "pit_lim_on")
        self.assertIs(layout_guards._find_limiter_element(tm), marker)
        native.layout(pkg)
        for key in ("pit_1", "maintrack"):
            extra = ET.SubElement(tm, "MarkupElement", Name="extra", SplineName=key, Start=".1", End=".3")
            ET.SubElement(extra, "Attribute", Type="pit_lim_on")
            with self.assertRaisesRegex(ValueError, "pit_lim_on"):
                layout_guards._find_limiter_element(tm)
            with self.assertRaisesRegex(ValueError, "limiter"):
                native.layout(pkg)
            tm.remove(extra)

    def test_short_installed_clock_cannot_change_package_pit_width(self):
        with self.assertRaisesRegex(ValueError, "(?i)pit|width|samples"):
            compute(short_pit=True)
        measured, report = compute(short_pit=True, installed=True)
        self.assertEqual(measured, compute()[0])
        self.assertGreater(report["limiter_intervals"], 0)

    def test_reference_diagnostics_cannot_weaken_user_package_validation(self):
        for option in ("short_main", "extra_brake"):
            with self.subTest(option=option):
                with self.assertRaises(ValueError):
                    compute(**{option: True})
        _, report = compute(installed=True, short_main=True, extra_brake=True)
        status = report["input_alignment"]
        self.assertFalse(status["main_matches"])
        self.assertEqual(status["unaddressed_markers"], [919])
        self.assertEqual(status["observed_widths"][0] + 4, report["samples"][0])

    def test_graph_uses_same_dry_state_and_exact_independent_axes(self):
        before, after = headers(), headers()
        for block in (0, 1):
            hd, clock = before[block][2][0]
            for mass in (980., 770., 820.):
                key = (*hd[:5], mass, hd[6])
                before[block][2].append((key, clock))
                after[block][2].append((key, clock * 2.))
        axes = ([0., 4., 7., 13., 15.], [0., 5., 10.])
        chart = analysis.clock_view(before, after, axes)
        self.assertEqual((chart["index"], chart["mass_kg"]), (4, 820.))
        self.assertEqual(chart["main"]["before_mps"], [4., 3., 6., 2.])
        self.assertEqual(chart["main"]["after_mps"], [2., 1.5, 3., 1.])
        self.assertEqual(chart["pit_1"]["after_mps"], [2.5, 2.5])
        self.assertEqual(chart["pit_1"]["stations_m"], [2.5, 7.5])
        self.assertEqual(chart["pit_1"]["delta_s"], 2.)
        after[1][2].reverse()
        with self.assertRaises(ValueError):
            analysis.clock_view(before, after, axes)

    def test_marker_plot_keeps_pit_only_gates_off_main_axis(self):
        package = ellipse()
        root = package.roots["AISplineData"]
        grid = analysis.main_grid(package)
        ET.SubElement(root.find("brake_lines"), "brake_line", id="911", gate_id="9000")
        markers = analysis.route_view(root, grid)["brake_points"]
        self.assertEqual([x["id"] for x in markers], [0, 1, 910, 911])
        self.assertEqual(markers[1]["station_m"], grid["gate_stations_m"][40])
        self.assertIsNone(markers[-1]["station_m"])
        self.assertIsNone(markers[-1]["position_m"])

    def test_synthesis_preserves_roster_and_measured_pit_axis(self):
        files, row = compute()
        self.assertEqual(row["samples"], [126, 42])
        self.assertEqual(row["rows_per_block"], 2)
        self.assertEqual(row["limiter_intervals"], 32)
        self.assertEqual(row["change_count"], 2)
        self.assertAlmostEqual(row["max_limited_mps"], 20., places=3)
        self.assertTrue(10 < row["lap_s"] < 25)
        blocks = vp.decode(files["vp_times"])
        self.assertFalse(np.array_equal(blocks[0][2][0][1], blocks[0][2][1][1]))
        self.assertEqual(native.roster(blocks), native.roster(vp.decode(vp.encode(headers((126, 42))))))
        root = parse_bxml(files["brakelinesettings"])
        self.assertEqual(bxml.tsmd(root), files["brakelinesettings.tsmd"])
        self.assertEqual(ET.tostring(root), files["brakelinesettings.xml"])
        native.check_brakes(root, {0, 1, 910}, 20.)
        with self.assertRaises(ValueError):
            native.check_brakes(root, {0, 1, 910}, 19.)

    def test_marker_channels_are_not_implicitly_repaired(self):
        for case in ("duplicate", "missing", "wrong gate"):
            p = ellipse()
            lines = p.roots["AISplineData"].find("brake_lines")
            if case == "duplicate":
                lines[0].set("id", "1")
            if case == "missing":
                lines.remove(lines[-1])
            if case == "wrong gate":
                lines[1].set("gate_id", "108")
            with self.subTest(case=case), self.assertRaises(ValueError):
                native.layout(p)

    def test_three_classes_needed_for_shared_zones(self):
        points = vp.racing_line(ellipse().roots["AISplineData"])
        with self.assertRaisesRegex(ValueError, "three vehicle classes"):
            synthesis.synthesize_multiclass_corners_and_brakes(points, 10, 63)
        fleet = {key: synthesis._synthetic_vtf_profile(key) for key in synthesis.VEHICLE_PACKAGES}
        result = synthesis.synthesize_multiclass_corners_and_brakes(points, 10, 63, class_profiles=fleet)
        self.assertEqual(len(result["class_envelopes"]), 6)
        self.assertTrue(result["track_lines"])
        self.assertFalse({10, 63}.intersection(result["track_lines"]))

    def test_vp_binary_layout_and_corruption(self):
        raw = vp.encode(headers())
        self.assertEqual(raw[:12], struct.pack("<3I", 3, 73, 2))
        self.assertEqual(raw, vp.encode(vp.decode(raw)))
        for broken in (raw[1:], raw[:-1], raw+b"\0", raw[:8]+b"\xff"*4+raw[12:],
                       raw[:44]+struct.pack("<f", float("nan"))+raw[48:]):
            with self.assertRaises(ValueError):
                vp.decode(broken)
        blocks = headers()
        blocks[1][2].reverse()
        with self.assertRaisesRegex(ValueError, "keys"):
            vp.decode(vp.encode(blocks))

    def test_pit_cap_covers_both_ends_of_partial_intervals(self):
        intervals, vertices, _ = vp.pit_cap_grid(20., 5, (.21, .71))
        np.testing.assert_array_equal(intervals, [True, True, True, False])
        np.testing.assert_array_equal(vertices, [True, True, True, True, False])
        valid = np.array([[0., .25, .50, .75, .81]])
        vp.check_pit_intervals(valid, intervals, 20.)
        for i in [1, 3]:
            bad = valid.copy()
            bad[0, i] -= .001
            with self.assertRaisesRegex(ValueError, "exceeds"):
                vp.check_pit_intervals(bad, intervals, 20.)

    def test_bxml_order_endianness_and_template_metadata(self):
        root = ET.fromstring('<track><gate id="9" z="7" a="3"/></track>')
        for little in (False, True):
            raw = bxml.encode(root, little=little)
            self.assertEqual(ET.tostring(parse_bxml(raw)), ET.tostring(root))
            blob = (raw, bxml.tsmd(root))
            self.assertEqual(bxml.checked_fragments(root, blob), blob)
            with self.assertRaisesRegex(ValueError, "TSMD"):
                bxml.checked_fragments(root, (raw, bytes(120)))
            with self.assertRaises(ValueError):
                bxml.checked_fragments(root, blob+(b"extra",))
        root.text = "ignored?"
        with self.assertRaises(ValueError):
            bxml.encode(root, little=True)

    def test_results_published_only_after_success(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/"result"
            with self.assertRaisesRegex(ValueError, "cancel"):
                with output_tree(dest) as staging:
                    (staging/"out").write_bytes(b"partial")
                    raise ValueError("cancel")
            self.assertFalse(list(Path(folder).iterdir()))
            with output_tree(dest) as staging:
                (staging/"out").write_bytes(b"done")
            with self.assertRaises(FileExistsError), output_tree(dest):
                self.fail("overwrites an existing folder")
            self.assertEqual((dest/"out").read_bytes(), b"done")

    def test_native_vehicle_names_must_belong_to_track(self):
        prefix = "eaid://environment_package/tracks/test/ai/"
        with self.assertRaises(ValueError):
            native.identity(prefix+"team/../../file", "VPTimes", "test")
        with self.assertRaises(ValueError):
            native.identity(prefix+"class/team/team.vp_times", "VPTimes", "second")
        with self.assertRaises(ValueError):
            native.identity(prefix+"class/team/alien.vp_times", "VPTimes", "test")
