"""Synthetic nonuniform knots, start seam and a preserved forced gear."""

import unittest
import xml.etree.ElementTree as ET

import numpy as np

from f1_ai.games.f1_25 import bxml, guidance, guidance_plan as plan, layout_guards as layout, vp_times
from test_native import ellipse


def course():
    package = ellipse()
    root = package.roots["AISplineData"]
    for i, x in enumerate((-90, 60), 80):
        row = ET.SubElement(root.find("gates"), "gate", id=str(i))
        ET.SubElement(row, "position", x=str(x), y="2", z="52")
    for a, b in ((27, 80), (80, 81), (81, 10)):
        links = root.find("links")
        ET.SubElement(links, "link", id=str(len(links)), from_gate=str(a), to_gate=str(b))
    ET.SubElement(root.find("routes"), "route", type="pit", from_link="80", to_link="82")
    root.find("brake_lines")[2].set("gate_id", "80")
    ts = package.roots["TrackSpace"]
    spline = ET.SubElement(ts, "TrackSpaceSpline", name="maintrack")
    line = vp_times.racing_line(root)
    for p in line:
        ET.SubElement(spline, "Knot", position=",".join(map(str, p)))
    tm = package.roots["TM"]
    group = ET.SubElement(tm, "MarkupList")
    group.append(tm[0])
    tm.remove(tm[0])
    group.append(guidance._new("pit", "pit_1", .04, .94))
    group.append(guidance._new("custom", "maintrack", .97, .04, dict(gear="3", modifier="1.00")))
    group.append(guidance._new("old", "maintrack", .2, .5))
    package.records["example"] = dict(type="TM", id="example",
                                      data=(bxml.encode(tm, little=False), bxml.tsmd(tm)))
    n = len(vp_times.resample(line, True)[0])-1
    v = 150.-60.*np.cos(4.*np.pi*np.arange(n)/n)
    return package, [(v, 3), (v+12., 1)]


class GuidanceTests(unittest.TestCase):
    def test_yield_repair_is_nested_and_keeps_60_m_across_the_start_line(self):
        pkg, _ = course()
        tm, ts = pkg.roots["TM"], pkg.roots["TrackSpace"]
        axis = plan.KnotAxis.read(ts, "maintrack")
        layout._add_yield(tm, ts, axis.points[0])
        parts = bxml.checked_fragments(tm, pkg.records["example"]["data"])
        saved = guidance.parse_bxml(parts[0])
        self.assertEqual(parts[1], bxml.tsmd(saved))
        self.assertIsNone(layout._legacy_yield(saved))
        self.assertNotIn(("maintrack", "pit_ai_yield"), layout._zones(saved))
        item = saved.find("MarkupList/MarkupElement[@Name='ai_override_pityield']")
        self.assertEqual(set(item.attrib), {"Start", "End", "Name", "SplineName"})
        self.assertAlmostEqual(axis.distance(float(item.get("Start"))), axis.length-60.)
        self.assertAlmostEqual(axis.distance(float(item.get("End"))), 60.)
        saved.find("MarkupList").remove(item)
        saved.append(item)
        self.assertIn(("maintrack", "pit_ai_yield"), layout._zones(saved))
        with self.assertRaisesRegex(ValueError, "outside"):
            layout._legacy_yield(saved)
        item.set("Colour", "1.000, 0.500, 0.000, 1.000")
        self.assertIs(layout._legacy_yield(saved), item)
        item[0][0][0].set("custom", "1")
        with self.assertRaisesRegex(ValueError, "outside"):
            layout._legacy_yield(saved)

    def test_roundtrip_preserves_author_fields_and_is_byte_stable(self):
        pkg, profiles = course()
        old = ET.tostring(pkg.roots["TM"])
        saved, item, parts, report = guidance.generate(pkg, profiles)
        self.assertEqual(ET.tostring(pkg.roots["TM"]), old)
        self.assertEqual(parts[1], bxml.tsmd(saved))
        self.assertEqual(report["after"], dict(main_drl=3, pit_drl=1, gear=2, automatic=1, forced=1))
        self.assertEqual(report["pit_interval"], (.04, .94))
        overlay = plan.overlay(pkg.roots["AISplineData"], pkg.roots["TrackSpace"], report)
        self.assertEqual(len(overlay["prompts"]), 2)
        self.assertEqual(len(overlay["lines_m"]), 3)
        np.testing.assert_allclose(overlay["lines_m"][0][0], overlay["lines_m"][-1][-1])
        self.assertTrue(all(np.isfinite(row["position_m"]).all() for row in overlay["prompts"]))
        self.assertEqual(report["main_intervals"][0][0], 0.)
        self.assertEqual(report["main_intervals"][-1][1], 1.)
        wrap, other = report["gears"]
        self.assertGreater(wrap["start"], wrap["stop"])
        self.assertEqual((wrap["gear"], wrap["modifier"]), ("3", "1.00"))
        self.assertEqual((other["gear"], other["modifier"]), ("", "0.9"))
        self.assertEqual(ET.tostring(saved[0][0]), ET.tostring(pkg.roots["TM"][0][0]))
        item["data"] = parts
        pkg.roots["TM"] = saved
        _, _, second, rerun = guidance.generate(pkg, profiles)
        self.assertEqual(parts, second)
        self.assertFalse(rerun["changed"])

    def test_dry_profile_has_one_vote_per_car_and_ties_to_the_final_grid(self):
        speed, count = plan.dry_profile([((0,), np.arange(6)*.1), ((1,), np.arange(6)*.3)])
        np.testing.assert_allclose(speed, 180.)
        self.assertEqual(count, 1)
        with self.assertRaisesRegex(ValueError, "dry VP"):
            plan.dry_profile([((1,), np.arange(5))])
        pkg, rows = course()
        with self.assertRaisesRegex(ValueError, "final main"):
            guidance.generate(pkg, [(rows[0][0][1:], 1)])
        calm = [(np.full_like(rows[0][0], 100.), 1)]
        _, _, _, report = guidance.generate(pkg, calm)
        self.assertEqual(next(row["modifier"] for row in report["gears"] if not row["gear"]), "1.0")

    def test_ambiguous_override_mixed_element_and_unknown_metadata_are_refused(self):
        for reason in ("bind", "Mixed", "TSMD", "reuse"):
            pkg, rows = course()
            group = pkg.roots["TM"][0]
            if reason == "bind":
                group[2].set("End", ".65")
            elif reason == "Mixed":
                ET.SubElement(group[2][0], "Attribute", Type="other")
            elif reason == "reuse":
                group[0].set("Name", "gear_0")
                group[0].set("SplineName", "maintrack")
            else:
                item = pkg.records["example"]
                item["data"] = (item["data"][0], b"unrecognized")
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                guidance.generate(pkg, rows)

    def test_missing_pit_markup_uses_knot_coordinates_and_layer_check_is_independent(self):
        pkg, rows = course()
        group = pkg.roots["TM"][0]
        group.remove(group[1])
        pkg.records.update(
            world=dict(type="World", id="a_common.wep", data=[b"!pkgWRLD dynamic_racing_line"]),
            layer=dict(type="WOInstances", id="a-dynamic_racing_line.layer", data=[b"!pkgINST dynamic_racing_line$DRL"])
        )
        saved, _, _, report = guidance.generate(pkg, rows)
        self.assertFalse(report["pit_preserved"])
        self.assertTrue(report["layer"]["present"])
        np.testing.assert_allclose(report["pit_interval"], (1./3, 2./3))
        self.assertEqual(len(guidance._inspect(saved)["pit"]), 1)
        pkg.records.pop("world")
        self.assertFalse(guidance._layer(pkg.records.values())["present"])

    def test_seam_gaps_nested_spans_and_ambiguous_projections(self):
        self.assertEqual(plan._merge([(900., 1020.), (990., 1000.), (40., 100.)], 1000.),
                         [[0., 100.], [900., 1000.]])
        with self.assertRaisesRegex(ValueError, "entire lap"):
            plan._merge([(0., 600.), (500., 1000.)], 1000.)
        pkg, _ = course()
        axis = plan.KnotAxis.read(pkg.roots["TrackSpace"], "maintrack")
        np.testing.assert_allclose(axis.knot(axis.distance(.977)), .977)
        with self.assertRaisesRegex(ValueError, "ordered"):
            axis.project_lap(axis.points[:-1][::-1])
        with self.assertRaisesRegex(ValueError, "unique"):
            axis.project_lap(axis.points[:-1]+np.array([0., 200., 0.]))
