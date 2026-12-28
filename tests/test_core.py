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
