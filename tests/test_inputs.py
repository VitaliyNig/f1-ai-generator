import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
import zlib

from f1_ai.benchmarks import benchmark, compare, telemetry
from f1_ai.cli import diagnostic
from f1_ai.games.f1_25.formats import parse_bxml, read_erp_selected
from f1_ai.swofty import inspect


def bxml(element, little=True):
    endian = "<" if little else ">"

    def record(kind, data=b"", count=0):
        return struct.pack(endian+"hBBh", 4+len(data), kind, 0, count) + data

    def encode(e):
        fields = [e.tag] + [v for pair in e.attrib.items() for v in pair]
        return (record(0, b"".join(v.encode()+b"\0" for v in fields), len(e.attrib))
                + b"".join(encode(c) for c in e) + record(5))

    return bytes([little])+b"BXML"+encode(element)+record(6)*2


def erp(raw):
    name = b"example\0"
    packed = zlib.compress(raw)
    idx = (struct.pack("<IIIH", 1, 0, 0, len(name))+name+
           struct.pack("<16sIB4sQQIBQ", b"AISplineData", 0, 1, b"data", 0, len(raw), 0, 1, len(packed))+
           hashlib.md5(raw).digest())
    return struct.pack("<4sI24xQ8x", b"ERPK", 3, 48+len(idx))+idx+packed


class InputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.xml = ET.fromstring('<root><point x="2" y="3" z="4"/></root>')

    def test_roundtrip(self):
        for little in (True, False):
            raw = bxml(self.xml, little)
            record, = read_erp_selected(io.BytesIO(erp(raw)), lambda *args: True).values()
            self.assertEqual(bxml(parse_bxml(record["data"][0]), little), raw)
            with self.assertRaises(ValueError):
                parse_bxml(raw[:-1])
            with self.assertRaises(ValueError):
                read_erp_selected(io.BytesIO(erp(raw)[:-1]), lambda *args: True)

    def test_resource_limits(self):
        raw = bytearray(erp(bxml(self.xml)))
        struct.pack_into("<Q", raw, 32, 1 << 40)
        with self.assertRaisesRegex(ValueError, "index"):
            read_erp_selected(io.BytesIO(raw), lambda *args: True)

    def package(self, extra=None, game="f1_25"):
        path = self.root/"example.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("swofty.json", json.dumps(dict(schema_version=1, category="tracks", compat=dict(game=game))))
            z.writestr("manifest.json", '{"track_code":"example","erp":"test.erp"}')
            z.writestr("test.erp", erp(bxml(self.xml)))
            if extra:
                z.writestr("a|b" if extra == "a\\b" else extra, b"data")
        # The Windows ZIP writer normalizes backslashes. Supply the actual wire bytes.
        if extra == "a\\b":
            path.write_bytes(path.read_bytes().replace(b"a|b", b"a\\b"))
        return path

    def test_import_only(self):
        src = self.package()
        raw = src.read_bytes()
        info = inspect(src).summary()
        self.assertIn("TRN~", info["missing"])
        self.assertFalse(info["export_supported"])
        self.assertEqual(src.read_bytes(), raw)

    def test_reject(self):
        for name in ("../escape", "/absolute", "a\\b", "c:/a", "MANIFEST.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                inspect(self.package(name))
        with self.assertRaises(ValueError):
            inspect(self.package(game="other"))

    def test_privacy_and_no_overwrite(self):
        path = self.root/"diagnostic.zip"
        diagnostic(path, dict(api=1, error="secret", password="secret", track="secret"))
        with zipfile.ZipFile(path) as z:
            self.assertEqual(json.loads(z.read("diagnostic.json")), {"api": 1})
        with self.assertRaises(FileExistsError):
            diagnostic(path, {})

    def test_telemetry(self):
        path = self.root/"sample.csv"
        path.write_text("distance_m,speed_mps\n0,4\n5,5\n10,6\n", encoding="utf-8")
        report = dict(stations_m=[0, 10], length_m=20, profiles=dict(car=dict(speed_mps=[4, 6])))
        self.assertEqual(telemetry(path, report, "car")["rmse_mps"], 0.)
        path.write_text("distance_m,speed_mps\n5,5\n5,6\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            telemetry(path, report, "car")

    def test_regression(self):
        before, after = benchmark(), benchmark()
        self.assertEqual(compare(before, after)["status"], "Passed")
        from f1_ai.review import review_rows
        self.assertIn("Review", [x[0] for x in review_rows(compare(before, after))])
        after["cases"]["fast"]["lap_s"] += .001
        self.assertEqual(compare(before, after)["status"], "Failed")
        del after["cases"]["bank"]
        with self.assertRaises(ValueError):
            compare(before, after)
