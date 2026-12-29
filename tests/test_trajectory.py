"""Only synthetic gates and diagnostic profiles. No game or host files."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import xml.etree.ElementTree as ET
from f1_ai.games.f1_25 import ocp, trajectory


def course(n=48):
    root = ET.Element("AISplineData")
    routes, links, gates = [ET.SubElement(root, k) for k in ("routes", "links", "gates")]
    ET.SubElement(routes, "route", type="track", from_link="0", to_link=str(n - 1))
    ET.SubElement(routes, "route", type="pit", from_link=str(n), to_link=str(n + 1))
    for i, t in enumerate(np.linspace(0, 2 * np.pi, n, endpoint=False)):
        ET.SubElement(links, "link", id=str(i), from_gate=str((i - 1) % n), to_gate=str(i))
        gate = ET.SubElement(gates, "gate", id=str(i))
        v = np.array([np.cos(t), 0.0, np.sin(t)])
        p = np.array([94 * v[0], 1.6 * np.cos(2 * t), 72 * v[2]])
        for key, a in (("normal", v), ("position", p)):
            ET.SubElement(gate, key, **dict(zip("xyz", map(str, a))))
        marks = ET.SubElement(gate, "waypoints")
        for marker, width in [("racing_limit", 5.0), ("track_limit", 6.0), ("white_line", 5.5), ("run_off", 7.0)]:
            for side, factor in [("left", -1), ("right", 1)]:
                ET.SubElement(marks, "waypoint", type=side + "_" + marker, length=str(factor * width))
        ET.SubElement(marks, "waypoint", type="racing_line", length="0.1")
    ET.SubElement(gates, "gate", id=str(n))
    ET.SubElement(links, "link", id=str(n), from_gate="0", to_gate=str(n))
    ET.SubElement(links, "link", id=str(n + 1), from_gate=str(n), to_gate="4")
    return root


def study():
    root = course()
    line, normals, lanes, locked, _ = trajectory._frame(root)
    return trajectory.Study(
        {"coverage": {}, "settings": {"backend": "fallback"}},
        root,
        line,
        normals,
        lanes,
        locked,
        {"backend": "fallback", "target_mesh_intervals": 64},
    )


class MeasuredTrajectoryTests(unittest.TestCase):
    def test_windows_solver_requires_the_local_plugin_and_preserves_unicode(self):
        from pathlib import Path
        import tempfile
        from f1_ai.core import solver_runtime

        self.addCleanup(solver_runtime._windows_plugin.cache_clear)
        with tempfile.TemporaryDirectory() as work, patch("ctypes.CDLL") as load:
            folder = Path(work).resolve() / "Track test \u0421 \u6771"
            folder.mkdir()
            with self.assertRaises(OSError):
                solver_runtime._windows_plugin(folder)
            load.assert_not_called()
            plugin = folder / "libcasadi_nlpsol_ipopt.dll"
            plugin.touch()
            handle = solver_runtime._windows_plugin(folder)
            self.assertIs(handle, solver_runtime._windows_plugin(folder))
            load.assert_called_once_with(str(plugin), winmode=0x900)

    def test_missing_nonlinear_solver_is_not_an_available_backend(self):
        import sys
        from types import SimpleNamespace
        module = SimpleNamespace(__version__="stub", has_nlpsol=lambda _: False)
        with patch.dict(sys.modules, casadi=module):
            self.assertFalse(ocp.has_casadi())

    def test_locked_fork_neighbors_and_input_lane_rebasing(self):
        item = study()
        np.testing.assert_array_equal(np.flatnonzero(item.locked), [0, 4, 5, 47])
        self.assertAlmostEqual(item.line[0, 0], 94.1)
        np.testing.assert_allclose(item.lanes["track_limit"][0], [-6.1, 5.9])
        self.assertEqual(item.root.find("gates")[0].find("position").get("x"), "94.0")

    def test_incomplete_or_ambiguous_corridor_is_refused(self):
        for fault in ("unbounded_pit", "broken_join", "duplicate", "missing", "reversed", "nan"):
            root = course()
            marks = root.find("gates")[0].find("waypoints")
            if fault == "duplicate":
                marks.append(marks[0])
            elif fault == "missing":
                marks.remove(marks[4])
            elif fault == "nan":
                marks[7].set("length", "nan")
            elif fault == "reversed":
                marks[4].set("length", "20")
            elif fault == "broken_join":
                root.find("links")[-1].set("to_gate", "48")
            else:
                root.find("routes")[1].set("to_link", "1000000000")
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                trajectory._frame(root)

    def test_invalid_budget_and_mesh_rejected_before_io(self):
        for kw in [
            dict(mesh=31),
            dict(mesh=1501),
            dict(mesh=40.5),
            dict(fuel_kg=float("nan")),
            dict(max_cpu_time_s=0.0),
            dict(max_cpu_time_s=float("inf")),
            dict(backend="guess"),
        ]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                trajectory.prepare(None, None, **kw)

    def test_fallback_is_deterministic_and_an_unmeasured_lap_never_qualifies(self):
        item = study()
        saved = ET.tostring(item.root)
        with patch.object(ocp, "_solve_casadi_radau_ocp", side_effect=AssertionError):
            result = item.solve()
            again = item.solve()
        np.testing.assert_array_equal(result.points_3d, again.points_3d)
        self.assertTrue(result.converged)
        self.assertEqual(result.backend_used, "fallback_2step_3d")
        np.testing.assert_array_equal(result.alpha_m[item.locked], np.zeros(4))
        self.assertEqual(ET.tostring(item.root), saved)
        row = trajectory.review(item, result)
        self.assertFalse(row["applied"])
        self.assertFalse(row["checks"]["corridor_safety"])
        self.assertEqual(row["status"], "Rejected")
        json.dumps(row, allow_nan=False)
        result.alpha_m[0] = 0.01
        with self.assertRaisesRegex(ValueError, "protected"):
            trajectory.review(item, result)

    def test_junction_errors_distinguish_missing_gates_and_nonfinite_coordinates(self):
        from f1_ai.games.f1_25 import connectors, pit_stations

        row = dict(main_ids=[0, 1, 2], pit_interior=[3, 4], P3={0: [float("nan"), 0.0, 0.0]})
        with patch.object(connectors, "_route_data", return_value=row):
            with self.assertRaises(connectors.InsufficientGates):
                connectors.inspect_connectors(None)
            row["pit_interior"].append(5)
            with self.assertRaises(connectors.InvalidGateCoordinates):
                connectors.inspect_connectors(None)
        self.assertEqual(pit_stations.validate_tolerance("0"), 0.0)
        for invalid in (None, float("nan"), float("inf"), -0.01):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "tolerance"):
                pit_stations.mapping(None, None, tolerance_m=invalid)

    def test_nonfinite_evidence_is_never_serialized(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            trajectory._values({"metric": [np.float64(float("nan"))]})

    def test_native_gate_readback_preserves_every_measured_strip(self):
        import copy
        from f1_ai.games.f1_25 import bxml

        item = study()
        item.report["gate_ids"] = list(range(48))
        item.template = (bxml.encode(item.root, little=True), bxml.tsmd(item.root))
        validation, line = trajectory._check_transfer(item, item.root)
        self.assertTrue(validation["readback"])
        self.assertEqual(validation["protected_count"], 4)
        self.assertEqual(validation["gates_shifted"], 0)
        np.testing.assert_array_equal(line, item.line)
        damaged = copy.deepcopy(item.root)
        damaged.find("gates")[2].find("waypoints")[4].set("length", "-8")
        with self.assertRaisesRegex(ValueError, "boundary moved"):
            trajectory._check_transfer(item, damaged)
        damaged = copy.deepcopy(item.root)
        damaged.find("gates")[2].find("position").set("y", "8")
        with self.assertRaisesRegex(ValueError, "boundary moved|vertical shift"):
            trajectory._check_transfer(item, damaged)

    def test_probe_reuse_requires_the_same_static_query(self):
        from f1_ai.games.f1_25 import terrain

        class Static(terrain.TrnRoadSource):
            supports_unique_hit = True

        class Unverified(terrain.TrnRoadSource):
            pass

        class Dynamic(Static):
            supports_unique_hit = True

            def query_surface(self, *args, **kw):
                return super().query_surface(*args, **kw)

        data = (np.zeros((1, 3, 3)), np.zeros((1, 3)), np.ones(1, dtype=np.uint8))
        for kind in (terrain.TrnRoadSource, Static):
            road = kind(*data)
            self.assertTrue(terrain.has_native_query(road))
            with patch.object(road, "query_surface"):
                self.assertFalse(terrain.has_native_query(road))
        for kind in (Unverified, Dynamic):
            self.assertFalse(terrain.has_native_query(kind(*data)))
