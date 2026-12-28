"""Cross-session calibration, explicit exclusions and packed packet replay."""

import base64
from contextlib import redirect_stdout, redirect_stderr
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

import numpy as np

from f1_ai.cli import main
from f1_ai.desktop import command
from f1_ai.games.f1_25 import pace_evidence, telemetry_layout
from f1_ai.observations import capture_comparison
from f1_ai.review import charts, review_rows

CAR = "f1_2026_vehicle_package/test"


class Local(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def cli(self, options, expected=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(list(map(str, options)))
        self.assertEqual(code, expected, stderr.getvalue())
        return json.loads((stderr if code == 2 else stdout).getvalue())


class Cohort(Local):
    def setUp(self):
        super().setUp()
        self.speed = [165 + 70 * math.sin(2 * math.pi * i / 400) for i in range(400)]
        self.report = dict(
            game="f1_25",
            length_m=2000,
            stations_m=list(range(0, 2000, 5)),
            profiles={CAR: dict(speed_mps=[v / 3.6 for v in self.speed])},
        )
        self.path = self.root / "reference.json"
        self.path.write_text(json.dumps(self.report))

    def capture(self, name, uid, shift, formula=13, omitted=()):
        path = self.root / (name + ".csv")
        with path.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(
                "role quality formula track_length_m session_uid car_index epoch lap distance_m speed_kmh".split()
            )
            for lap in (1, 2):
                for i, v in enumerate(self.speed):
                    if i not in omitted:
                        out.writerow(
                            ["ai", "candidate_for_review", formula, 2000, uid, 1, 0, lap, 5 * i, v + shift]
                        )
        return path

    def test_training_is_fixed_even_when_validation_regresses(self):
        train = self.capture("train", 1, 3)
        validation = self.capture("other", 2, -4)
        args = command(
            "telemetry",
            dict(
                csv=str(train),
                report=str(self.path),
                format="ai",
                car=CAR,
                validation=str(validation),
                calibrate=True,
            ),
        )
        result = self.cli([*args, "--diagnostics", self.root / "compact.zip"])
        self.assertEqual(result["status"], "Inconclusive")
        fit = result["calibration"]
        self.assertAlmostEqual(fit["offset_mps"], 3 / 3.6)
        self.assertAlmostEqual(fit["validation_before"]["mae_mps"], 4 / 3.6)
        self.assertAlmostEqual(fit["validation_after"]["mae_mps"], 7 / 3.6)
        self.assertEqual(result["train"]["clean_laps"], 2)
        self.assertFalse(result["applied"] or fit["applied"])
        self.assertEqual(len(charts(result, None)), 2)
        self.assertIn("Validation MAE", [label for state, label, _ in review_rows(result) if state == "Review"])
        with zipfile.ZipFile(self.root / "compact.zip") as archive:
            for name in archive.namelist():
                body = archive.read(name)
                for private in (
                    CAR.encode(),
                    str(train).encode(),
                    b"train.csv",
                    b"residual_kmh",
                    result["training_sha256"][0].encode(),
                ):
                    self.assertNotIn(private, body)
        other = self.capture("improves", 3, 3, omitted={11})
        data = capture_comparison([train], [other], self.report, CAR, calibrate=True)
        self.assertAlmostEqual(data["calibration"]["validation_after"]["rmse_mps"], 0)
        self.assertNotIn(55.0, data["traces"]["validation"]["bin_start_m"])
        self.assertEqual(data["calibration"]["offset_mps"], fit["offset_mps"])
        self.assertEqual(json.loads(self.path.read_text()), self.report)

    def test_duplicate_sessions_nonfinite_data_and_sparse_coverage(self):
        first = self.capture("base", 1, 0)
        for other, error in (
            (first, "SHA-256"),
            (self.capture("overlap", "0x1", 1), "session_uid"),
            (self.capture("mixed", 3, 0, formula=2), "formula"),
            (self.capture("sparse", 2, 4, omitted=range(42, 65)), "95 percent"),
            (self.capture("nan", 2, math.nan), "Invalid speed"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                capture_comparison([first], [other], self.report, CAR)
        with self.assertRaisesRegex(ValueError, "separate"):
            capture_comparison([first], [], self.report, CAR, calibrate=True)
        for content in ('{"game":1,"game":2}', '{"length_m":1e9999}'):
            self.path.write_text(content)
            self.cli(["telemetry", first, self.path, "--car", CAR], 2)

    def test_infeasible_offset_has_no_validation_score(self):
        a, b = self.capture("fit", 1, -30), self.capture("validation", 2, -30)
        self.report["profiles"][CAR]["speed_mps"][0] = 0
        fit = capture_comparison([a], [b], self.report, CAR, calibrate=True)["calibration"]
        self.assertFalse(fit["feasible"])
        self.assertIsNone(fit["validation_after"])


# Independent little-endian fixture. No imports from the decoder for offsets or sizes.
def lap_packets(uid, duration, year, formula, problem=""):
    modern = year == 2026
    slots = 24 if modern else 22
    count = 6
    total = round(duration * 20)
    clock = round(duration * 1000)
    radius = 400 / (math.pi * 2)
    for i in range(-3, total + 4):
        elapsed = (i - 0.5) / 20
        distance = elapsed * 400 / duration
        t, frame = 100 + elapsed, 100 + i

        def packet(pid, size, *, final=False):
            data = bytearray(size)
            f = 0 if final else frame
            struct.pack_into("<HBBBBBQfIIBB", data, 0, year, 25, 1, 27, 1, pid, uid, t, f, f, slots - 1, 255)
            return data

        if i % 4 == 0 or i in (-3, total + 3):
            session = packet(1, 926 if modern else 753)
            struct.pack_into("<HBBB", session, 33, 400, 8, 18, formula)
            struct.pack_into("<H", session, 40, 1080)
            session[47], session[669], session[708] = 2, 110, 1
            struct.pack_into("<ff", session, 745, 120.0, 240.0)
            yield session
            drivers = packet(4, 1470 if modern else 1284)
            drivers[29] = count
            for car in range(count):
                pos = 30 + car * (60 if modern else 57)
                drivers[pos] = 1
                drivers[pos + 1] = car + 1
                drivers[pos + (5 if modern else 3)] = car
                drivers[pos + (8 if modern else 5)] = car + 1
            yield drivers
            setup = packet(5, 29 + 50 * slots + 4)
            if problem == "setup":
                for car in range(count):
                    struct.pack_into("<f", setup, 29 + 50 * car + 46, 3.0)
            yield setup
            yield packet(10, 29 + 46 * slots)
        laps = packet(2, 31 + 57 * slots)
        motion = packet(0, 1325 if modern else 1349)
        controls = packet(6, 1448 if modern else 1352)
        status = packet(7, 1445 if modern else 1239)
        for car in range(count):
            offset = 29 + car * 57
            struct.pack_into(
                "<II", laps, offset, clock if i > total else 0, round((elapsed % duration) * 1000) if i > 0 else 0
            )
            struct.pack_into("<f", laps, offset + 20, distance if i <= total else distance - 400)
            laps[offset + 33] = 1 if i <= total else 2
            laps[offset + 44], laps[offset + 45] = 3 if i <= 0 else 1, 2
            alpha = distance / radius
            # Distinct centres 1.8 m apart. Coincident records are not evidence of contact.
            lane = radius + 1.8 * (car - 2.5)
            struct.pack_into(
                "<fff",
                motion,
                29 + car * (54 if modern else 60),
                lane * math.sin(alpha),
                0.0,
                lane * math.cos(alpha),
            )
            struct.pack_into("<H", controls, 29 + car * (59 if modern else 60), 180)
            offset = 29 + car * (59 if modern else 55)
            struct.pack_into("<f", status, offset + 5, 2.0)
            status[offset + 25] = 18
        yield bytes(laps)
        if i == 40:
            if problem == "duplicate":
                laps[29 + 37] = 1
                yield laps
            if problem in ("flashback", "contact"):
                event = packet(3, 45)
                event[29:35] = b"FLBK\x00\x00" if problem == "flashback" else b"COLL\x00\x01"
                yield event
        yield motion
        yield controls
        yield status
    event = packet(3, 45, final=True)
    event[29:33] = b"SEND"
    yield event
    for car in range(count):
        history = packet(11, 1460, final=True)
        history[29:31] = bytes([car, 1])
        struct.pack_into(
            "<IHBHBHBB", history, 36, clock, 2500, 0, 2500, 0, clock - 5000, 0, 14 if problem == "invalid" else 15
        )
        yield history
    result = packet(8, 30 + 46 * slots, final=True)
    result[29] = count
    for car in range(count):
        result[36 + 46 * car] = 2
    yield result


class Qualifying(Local):
    def test_packed_records_survive_structured_copy_without_padding_loss(self):
        random = np.random.default_rng(42)
        for year in (2025, 2026):
            for packet in telemetry_layout.PACKETS.values():
                with self.subTest(year=year, packet=packet):
                    layout = telemetry_layout.dtype(year, packet)
                    raw = random.bytes(layout.itemsize * 2)
                    copy = np.frombuffer(raw, dtype=layout).copy()
                    self.assertEqual(copy.tobytes(), raw)
                    # Changing a known field must leave every other byte intact.
                    copy[0]["header"]["frameIdentifier"] = 1234567
                    self.assertEqual(copy.tobytes(), raw[:19] + struct.pack("<I", 1234567) + raw[23:])

    def make(self, year=2026, category="f1_2026", formula=13, problem="", jsonl=False):
        rows = ((1, 8.0), (2, 7.6), (3, 8.1))
        packets = [
            p for uid, time in rows for p in lap_packets(uid, time, year, formula, problem if uid == 2 else "")
        ]
        if jsonl:
            data = [
                dict(
                    schema="ai-udp-capture/1",
                    kind="meta",
                    layout_sha256=sorted(telemetry_layout.FIELD_MAP_HASHES)[0],
                )
            ]
            data.extend(
                dict(kind="packet", elapsed_s=i * 0.01, base64=base64.b64encode(p).decode())
                for i, p in enumerate(packets)
            )
            raw = "\n".join(map(json.dumps, data)).encode()
        else:
            raw = gzip.compress(
                b"F1QUDP01"
                + b"".join(struct.pack("<dHH", i * 0.01, 20778, len(p)) + p for i, p in enumerate(packets)),
                compresslevel=1,
            )
        path = self.root / ("test.jsonl" if jsonl else "packets.bin.gz")
        path.write_bytes(raw)
        args = [
            "qualifying",
            "--class",
            category,
            "--track",
            "circuit",
            "--length-m",
            "400",
            "--predicted-gain",
            "0.9",
        ]
        for uid in (1, 3, 2):
            alt = uid == 2
            meta = self.root / f"{uid}.json"
            meta.write_text(
                json.dumps(
                    dict(
                        session_uid=str(uid),
                        package=category + "_vehicle_package",
                        track_code="circuit",
                        track_id=18,
                        capture_sha256=hashlib.sha256(raw).hexdigest(),
                        baseline_zip_sha256=("a" if alt else "b") * 64,
                        baseline_erp_sha256=("c" if alt else "d") * 64,
                        line_sha256=("e" if alt else "f") * 64,
                    )
                )
            )
            args.extend(["--candidate-run" if alt else "--baseline-run", path, meta])
        return args

    def test_packed_years_formulas_contacts_and_jsonl(self):
        for year, category, code in ((2025, "f1_2025", 0), (2026, "f2_2025", 2), (2026, "f1_2026", 13)):
            with self.subTest(category=category):
                args = self.make(year, category, code, "contact", jsonl=code == 2)
                data = self.cli(args)
                self.assertEqual(data["status"], "Review")
                e = data["evidence"]
                self.assertEqual(e["status"], "faster", e["reasons"])
                self.assertEqual((e["paired_drivers"], e["before"]["clean_laps"]), (6, 12))
                self.assertEqual(e["repeat_spread_s"], 0.1)
                self.assertAlmostEqual(e["gain_s"], 0.45)
                self.assertFalse(e["installed_content_verified"] or data["applied"])
                self.assertEqual(e["traffic"]["after"]["contacts"], 1)
                self.assertNotIn("before", self.cli([*args, "--human"])["evidence"])

    def test_rejects_rewinds_final_invalidation_and_changed_setup(self):
        for problem in ("flashback", "invalid", "setup", "duplicate"):
            with self.subTest(problem=problem):
                report = self.cli(self.make(problem=problem), 1)
                self.assertEqual(report["evidence"]["status"], "insufficient_data")
                self.assertIsNone(report["evidence"]["gain_s"])

    def test_wrong_hash_invalid_header_duplicate_metadata_and_no_clobber(self):
        args = self.make()
        context = args[-1]
        capture = args[-2]
        original = context.read_bytes()
        self.cli([*args, "--out", context], 2)
        self.assertEqual(context.read_bytes(), original)
        capture.write_bytes(gzip.compress(b"invalid"))
        self.assertIn("missing_or_wrong_capture_hash", self.cli(args, 1)["evidence"]["reasons"])
        for idx in (1, 2, 3):
            path = self.root / f"{idx}.json"
            fields = json.loads(path.read_text())
            fields["capture_sha256"] = hashlib.sha256(capture.read_bytes()).hexdigest()
            path.write_text(json.dumps(fields))
        self.assertIn("unsupported_archive", self.cli(args, 1)["evidence"]["reasons"])
        context.write_text('{"session_uid":"1","session_uid":"2"}')
        self.assertIn("duplicate_key", self.cli(args, 2)["error"])
        with self.assertRaisesRegex(ValueError, "capture_budget_exceeded"):
            capture.write_bytes(gzip.compress(b"F1QUDP01" + struct.pack("<dHH", 0.0, 20778, 32) + bytes(32)))
            pace_evidence._read(capture, [dict(session_uid=1)], budget=[20, 2])
