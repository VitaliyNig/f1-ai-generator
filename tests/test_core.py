import math
import subprocess
import sys
import unittest

import numpy as np

from f1_ai.api import adapter, Circuit, optimize
from f1_ai.core.qss import qss_apex_speeds, qss_crest_speed, GRAVITY


class CoreTest(unittest.TestCase):
    def test_constant_radius(self):
        class Car:
            mu_lat0, k_load = 1., 0.
        z, o = np.zeros(20), np.ones(20)
        v = qss_apex_speeds(Car(), 700, 1., o/100, z, o, z, o, z)
        np.testing.assert_allclose(v, math.sqrt(100*GRAVITY), rtol=1e-14)
        self.assertAlmostEqual(qss_crest_speed(1., -.01, 0.), math.sqrt(.85*GRAVITY*100))

    def test_corridor(self):
        angle = np.arange(60)*math.tau/60
        n = np.c_[np.cos(angle), np.zeros_like(angle), np.sin(angle)]
        width = np.ones(60)
        width[0] = 0.
        path = optimize(Circuit(n*50, n, width, width))
        self.assertLessEqual(np.max(abs(np.linalg.norm(path, axis=1)-50)), 1.00000000001)
        np.testing.assert_equal(path[0], n[0]*50)

    def test_core_does_not_load_games(self):
        subprocess.run([sys.executable, "-c", """
import sys
from f1_ai.core import optimization, qss
from f1_ai.cli import parser, execute
report = execute(parser().parse_args(["benchmark"]))
assert report["game"] is None and report["status"] == "Passed"
assert qss.qss_crest_speed(1., 0., 0.) > 0
assert not any(k.startswith(('f1_ai.games', 'bpy', 'editor')) for k in sys.modules)
"""], check=True)

    def test_grid_conventions_and_units(self):
        from dataclasses import replace
        from f1_ai.core.contracts import SpeedGrid, aero_controls

        s = np.array([0., 4., 4., 8.])
        z = np.zeros_like(s)
        grid = SpeedGrid(s, 8., z, z, z, z)
        np.testing.assert_array_equal(grid.arrays()[0], s)
        for changes in (dict(stations_m=[0., 4., 3., 8.]), dict(stations_m=[1., 4., 6., 8.]),
                        dict(stations_m=[0., 4., np.nan, 8.]), dict(length_m=7.9), dict(length_m=math.inf),
                        dict(grade_rad=[0., 2., 0., 0.]), dict(bank_in_rad=-5.), dict(vertical_per_m=[0.]),
                        dict(horizontal_per_m=z - 0.01)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(grid, **changes).arrays()
        for bad in ([0., 0.], 1.01, np.nan, -0.01):
            with self.subTest(activation=bad), self.assertRaises(ValueError):
                aero_controls((z, bad), len(z))
        self.assertTrue(all(u.shape == s.shape for u in aero_controls((0., 1.), len(s))))

    def test_power_grid_preserves_extra_cut_samples_and_rejects_missing_power(self):
        from unittest.mock import patch
        from f1_ai.benchmarks import ReferenceVehicle, simulate

        car = ReferenceVehicle()
        baseline = simulate(88., vehicle=car)
        with patch.object(ReferenceVehicle, "drive", return_value=np.full(1411, 200000.)):
            extended = simulate(88., vehicle=car)
        np.testing.assert_array_equal(extended.speed_mps, baseline.speed_mps)
        for power in (np.zeros(1400), np.full(1401, np.nan), np.ones((1401, 1))):
            with self.subTest(shape=power.shape), patch.object(ReferenceVehicle, "drive", return_value=power):
                with self.assertRaisesRegex(ValueError, "drive grid"):
                    simulate(88., vehicle=car)

    def test_build(self):
        with self.assertRaises(ValueError):
            adapter("unknown")
        with self.assertRaises(ValueError):
            adapter("f1_25", api=0)
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/"F1_25.exe").write_bytes(b"unknown")
            build = adapter("f1_25").detect(root)
            self.assertEqual(build.capabilities, ("inspect",))
            with self.assertRaises(ValueError):
                build.require("export")
            from dataclasses import replace
            self.assertEqual(build.project_format, "Swofty/1")
            first = build.cache_key({}, {})
            for field in ("version", "adapter", "resource_format", "calibration", "model",
                          "championship", "telemetry", "project_format", "game"):
                with self.subTest(field=field):
                    self.assertNotEqual(first, replace(build, **{field: "changed"}).cache_key({}, {}))
            self.assertNotEqual(first, build.cache_key({"profile": "updated"}, {}))
            self.assertNotEqual(first, build.cache_key({}, {"model": "changed"}))
            (Path(root)/"F1_25.exe").write_bytes(b"different")
            self.assertNotEqual(first, adapter("f1_25").detect(root).cache_key({}, {}))
