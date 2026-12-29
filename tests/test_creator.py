from pathlib import Path
import tempfile
import unittest
import json
from zipfile import ZipFile

import numpy as np

from f1_ai.core.qss import GRAVITY

# The creator sources are deliberately outside the full game wheel.
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    from creator.profile_run import analyse, example, run
    from tools.build_creator import FILES, review
finally:
    sys.path.pop(0)


class CreatorTest(unittest.TestCase):
    def test_radius_and_closing_interval(self):
        for direction in [-1, 1]:
            angle = direction * np.arange(400) * 2*np.pi / 400
            raw = b"x,y,z\n" + b"".join(f"{100*np.cos(t)},0,{100*np.sin(t)}\n".encode() for t in angle)
            r, data = analyse(raw, 0.8)
            self.assertAlmostEqual(r["length_m"], 200*np.pi, delta=0.01)
            self.assertAlmostEqual(r["lap_s"], 200*np.pi/np.sqrt(0.8*GRAVITY*100), delta=0.001)
            self.assertLess(data[-1, 5], r["lap_s"])
            self.assertEqual(r["deceleration_zones"], 0)

    def test_export_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/"Пример 1.csv", Path(tmp)/"Профиль 1.zip"
            raw = example()
            src.write_bytes(raw + raw.splitlines()[1] + b"\n")
            r, data = run(src, dst)
            self.assertEqual(len(data), 600)
            self.assertEqual(r["deceleration_zones"], 4)
            self.assertAlmostEqual(r["lap_s"], 36.05437657, places=5)
            self.assertTrue(r["warnings"])
            self.assertGreater(analyse(raw, 0.6)[0]["lap_s"], r["lap_s"])
            with ZipFile(dst) as z:
                self.assertEqual(z.namelist(), ["profile.csv", "report.json"])
                self.assertEqual(json.loads(z.read("report.json")), r)
                self.assertEqual(len(z.read("profile.csv").splitlines()), 601)
            before = dst.read_bytes()
            with self.assertRaises(FileExistsError):
                run(src, dst)
            self.assertEqual(dst.read_bytes(), before)
            self.assertEqual(src.read_bytes(), raw + raw.splitlines()[1] + b"\n")

    def test_bad_geometry(self):
        rows = example().splitlines(keepends=True)
        for raw in [b"", b"x,y,z\n", b"a,b,c\n", b"".join(rows[:-50]),
                    b"".join([*rows[:5], rows[4], *rows[5:]]),
                    b"".join([*rows[:5], b"NaN,0,0\n", *rows[5:]])]:
            with self.assertRaises(ValueError):
                analyse(raw)
        with self.assertRaises(ValueError):
            analyse(example(), float("nan"))

    def test_archive_boundary(self):
        files = {path: (ROOT / source).read_bytes() for path, source in FILES.items()}
        files["Example.csv"] = example()
        review(files)
        for key, body in [("runtime.dll", b""), ("app/adapter.py", b""),
                          ("app/start.py", b"C:\\Users\\somebody"), ("app/start.py", b"from .f1_25 import x"),
                          ("LICENSE.txt", b"")]:
            with self.assertRaises(ValueError):
                review({**files, key: body})
