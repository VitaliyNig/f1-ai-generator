"""Synthetic archives only. No native game or editor is required."""

import copy
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile
import zlib
from compression import zstd

from f1_ai import swofty_export as archive
from f1_ai.games.f1_25 import ers_plan, fuel_merge, strategy
from f1_ai.games.f1_25 import erp_writer as writer
from f1_ai.games.f1_25.formats import _decompress_fragment, read_erp_selected


def fixture(*, swofty=False):
    """Two untouched resources around one edited, multi-fragment resource."""
    assets = [
        ("a", "Texture", [(0, b"raw preview bytes")]),
        ("track", "TM", [(17, b"first" * 30), (1, b"second"), (0, b"third")]),
        ("z", "Geometry", [(17, b"mesh" * 100)]),
    ]
    idx = bytearray(struct.pack("<II", 3, 5))
    data = bytearray()
    for key, tag, parts in assets:
        name = key.encode() + b"\0"
        row = bytearray(struct.pack("<H", len(name)) + name + struct.pack("<16sIB", tag.encode(), 1, len(parts)))
        for compression, raw in parts:
            if swofty and compression in (0, 1):
                compression = 0x91
            blob = {1: zlib.compress, 17: zstd.compress, 0: bytes, 0x91: bytes}[compression](raw)
            row.extend(struct.pack("<4sQQIBQ", b"temp", len(data), len(raw), 16, compression, len(blob)))
            data.extend(blob)
        row.extend(hashlib.md5(b"".join(raw for _, raw in parts)).digest())
        idx.extend(struct.pack("<I", len(row)) + row)
    return struct.pack("<4sI5Q", b"ERPK", 3, 0, 48, len(idx), 48 + len(idx), 0) + idx + data


def changes():
    return {
        "track": writer.Replacement(
            "TM", (b"first" * 30, b"second", b"third"), (b"new data" * 140, b"another value", b"third")
        )
    }


def make_archive(path):
    header = dict(
        schema_version=1,
        category="tracks",
        compat=dict(game="f1_25"),
        kind=["database", "erp"],
        operations=dict(assets=["add.json"], database=[]),
    )
    m = dict(
        track_code="unit",
        erp="test.erp",
        activation=dict(track_overrides=[dict(path="length_metres", value="5000")]),
    )
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(m))
        z.writestr("swofty.json", json.dumps(header))
        z.writestr("add.json", json.dumps(dict(ops=[dict(op="track.add", source=".")])))
        z.writestr("test.erp", fixture())
        z.writestr("extra/private.bin", bytes(range(256)))
    return m, header


class StreamExport(unittest.TestCase):
    def test_packed_neighbors_and_untouched_secondary_fragment_survive(self):
        original = fixture()
        result = io.BytesIO()
        writer.write(io.BytesIO(original), result, changes())
        data = result.getvalue()
        report = writer.verify(io.BytesIO(original), io.BytesIO(data), changes())
        self.assertEqual(report, dict(resources=3, changed_resources=1, unchanged_fragments=3, changed_fragments=2))
        source = read_erp_selected(io.BytesIO(original), lambda *_: True)
        result = read_erp_selected(io.BytesIO(data), lambda *_: True)
        self.assertEqual(source["a"], result["a"])
        self.assertEqual(source["z"], result["z"])
        self.assertEqual(tuple(result["track"]["data"]), changes()["track"].updated)
        for pos in (-1, 0, 48 + 8 + 4 + 2 + 2 + 16, data.index(b"raw preview bytes")):
            damaged = bytearray(data)
            damaged[pos] ^= 1
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                writer.verify(io.BytesIO(original), io.BytesIO(damaged), changes())

    def test_swofty_codecs_versions_and_temporary_sections(self):
        raw = fixture(swofty=True)
        result = io.BytesIO()
        stats = writer.track_policy(io.BytesIO(raw))
        self.assertEqual(stats["codecs"], {"stored": 3, "zstd": 2})
        self.assertEqual(stats["max_temp_bytes"], 400)
        # A stored fragment may legitimately start with the zstd magic.
        marker = b"\x28\xb5\x2f\xfd" + b"stored"
        with self.assertRaisesRegex(ValueError, "Zstandard frame"):
            _decompress_fragment(b"raw", 3, 0x11)
        with self.assertRaisesRegex(ValueError, "Invalid stored"):
            _decompress_fragment(marker, len(marker) + 1, 0x91)
        before = changes()["track"]
        change = {"track": writer.Replacement("TM", before.original, (before.updated[0], marker, b"third"))}
        writer.write(io.BytesIO(raw), result, change)
        result.seek(0)
        checked = writer.track_policy(result)
        self.assertEqual(checked["codecs"], stats["codecs"])
        self.assertEqual(checked["max_temp_bytes"], len(before.updated[0]) + len(marker) + 5)
        result.seek(0)
        writer.verify(io.BytesIO(raw), result, change)
        with self.assertRaisesRegex(ValueError, "Swofty-compatible"):
            writer.track_policy(io.BytesIO(fixture()))
        broken = bytearray(raw)
        struct.pack_into("<I", broken, raw.index(b"TM" + b"\x00" * 14) + 16, 2)
        with self.assertRaisesRegex(ValueError, "resource version"):
            writer.track_policy(io.BytesIO(broken))
        second = raw.index(b"temp", raw.index(b"temp") + 4)
        for size, text in ((writer.TEMP_LIMIT, "250 MiB"), (writer.TEMP_BUDGET, "200 MiB")):
            broken = bytearray(raw)
            struct.pack_into("<Q", broken, second + 12, size)
            with self.assertRaisesRegex(ValueError, text):
                writer.track_policy(io.BytesIO(broken))

    def test_rejects_bad_offsets_ownership_and_layout(self):
        raw = fixture()
        malformed = bytearray(raw)
        malformed[raw.index(b"temp") + 4] = 1
        for suspect in [raw[:-1], raw + b"tail", malformed]:
            with self.assertRaises(ValueError):
                writer.write(io.BytesIO(suspect), io.BytesIO(), changes())
        c = changes()["track"]
        with self.assertRaises(ValueError):
            writer.Replacement("TM", c.original, c.updated[:1])
        for plan in [
            {"track": writer.Replacement("Wrong", c.original, c.updated)},
            {"missing": c},
            {"track": writer.Replacement("TM", c.updated, c.original)},
        ]:
            with self.assertRaises(ValueError):
                writer.write(io.BytesIO(raw), io.BytesIO(), plan)

    def test_full_archive_is_verified_before_publication(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "in.zip"
            final = Path(work) / "out.zip"
            m, header = make_archive(path)
            before = path.read_bytes()
            plan = dict(database_generated=True, operations=strategy.synthesize_fuel_database_ops(m)[0])
            updated, _ = fuel_merge.merge(m, header, {}, plan)
            with zipfile.ZipFile(path) as source, archive._new_output(final) as tmp:
                signatures = archive._write(source, tmp, "test.erp", changes(), updated)
                self.assertFalse(final.exists())
                result = archive._verify(source, tmp, "test.erp", changes(), updated, signatures)
                with archive._Preview() as preview:
                    signed = archive._write(source, preview, "test.erp", changes(), updated)
                    self.assertEqual(preview.getvalue(), tmp.read_bytes())
                    self.assertEqual(
                        archive._verify(source, preview, "test.erp", changes(), updated, signed), result
                    )
                    preview.limit = preview.seek(0, 2)
                    with self.assertRaises(ValueError):
                        preview.write(b"more")
                signatures["extra/private.bin"] = b"corrupt"
                with self.assertRaises(ValueError):
                    archive._verify(source, tmp, "test.erp", changes(), updated, signatures)
            self.assertEqual(hashlib.sha256(final.read_bytes()).hexdigest(), result["sha256"])
            self.assertEqual(path.read_bytes(), before)
            with zipfile.ZipFile(final) as z:
                self.assertEqual(z.read("extra/private.bin"), bytes(range(256)))
                self.assertEqual(json.loads(z.read("swofty.json"))["operations"]["database"], [fuel_merge.DOCUMENT])

    def test_conflict_or_failure_never_publishes_partial_data(self):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "out.zip"
            with self.assertRaises(ValueError):
                with archive._new_output(output) as temp:
                    temp.write_bytes(b"unfinished")
                    raise ValueError("aborted")
            self.assertEqual(list(Path(work).iterdir()), [])
            with self.assertRaises(FileExistsError):
                with archive._new_output(output) as temp:
                    temp.write_bytes(b"mine")
                    output.write_bytes(b"existing")
            self.assertEqual(output.read_bytes(), b"existing")
            with self.assertRaises(FileExistsError):
                archive.export(output, Path(work), output)
            self.assertEqual(list(Path(work).iterdir()), [output])


class Metadata(unittest.TestCase):
    def test_targeted_fuel_merge_preserves_race_calendar_and_garages(self):
        path = "TrackGeneralData_0.fuel_burn_per_lap"
        m = dict(
            track_code="unit",
            activation=dict(
                track_overrides=[dict(path="length_metres", value="5000")],
                overrides=[dict(path=path, value="9.9", datasets=["f1_2026", "future"])],
            ),
        )
        plan = dict(database_generated=True, operations=strategy.synthesize_fuel_database_ops(m)[0])
        op = next(r for r in plan["operations"] if r["field"] == path and "f1_2026" in r["select"])
        name = fuel_merge.DOCUMENT
        desc = dict(operations=dict(database=[name]))
        garage = dict(op="set", select="garage", field="garage_order_reversed", value="True")
        calendar = dict(op, field="TrackGeneralData_0.weekend_year", value="2032", type=0)
        doc = dict(schema_version=1, strict=True, ops=[garage, calendar, dict(op, value="9.9")])
        for version in (True, 1.0, "1"):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "schema"):
                fuel_merge.merge(m, desc, {name: dict(doc, schema_version=version)}, plan)
        original = copy.deepcopy(doc)
        result, _ = fuel_merge.merge(m, desc, {name: doc}, plan)
        self.assertEqual(doc, original)
        self.assertEqual(result[name]["ops"][:3], [garage, calendar, op])
        self.assertEqual(
            result["manifest.json"]["activation"]["overrides"],
            [
                dict(path=path, value=op["value"], datasets=["f1_2026"]),
                dict(path=path, value="9.9", datasets=["future"]),
            ],
        )
        self.assertFalse(any("CrowdPercentage" in row["field"] for row in result[name]["ops"]))
        again, _ = fuel_merge.merge(result["manifest.json"], desc, {name: result[name]}, plan)
        self.assertEqual(again, {})
        with self.assertRaises(ValueError):
            fuel_merge.merge(m, desc, {name: doc, "other": dict(ops=[op])}, plan)

    def test_track_ers_range_and_cyclic_separation(self):
        base = dict(longest_fast_m=0, fast_fraction=0.2, length=5000, last_brake=0.98, last_apex=0.01)
        refs = [
            (
                str(i),
                dict(base, longest_fast_m=i * 100),
                dict(
                    HarvestLimitMGUK=6e6 + i * 1e5,
                    HarvestLimitQualifyingMGUK=6e6 + i * 1e5,
                    MediumDeployFactor=0.75,
                ),
            )
            for i in range(4)
        ]
        values, _ = ers_plan.generate(base, refs)
        ers_plan.validate(values, 5000, refs)
        self.assertEqual(values["HarvestLimitMGUK"], 6100000.0)
        for invalid in [
            dict(values, OverrideActivationLapProgress=0.98),
            dict(values, MediumDeployFactor=0.9),
            dict(values, OverrideDetectionLapProgress=-1),
            dict(values, HarvestLimitMGUK=float("nan")),
        ]:
            with self.assertRaises(ValueError):
                ers_plan.validate(invalid, 5000, refs)


class Boundaries(unittest.TestCase):
    def test_import_never_combines_games_or_ambiguous_documents(self):
        def replace(path, values):
            result = io.BytesIO()
            with zipfile.ZipFile(path) as source, zipfile.ZipFile(result, "w") as target:
                for name in source.namelist():
                    raw = values[name] if name in values else source.read(name)
                    target.writestr(name, raw if isinstance(raw, bytes) else json.dumps(raw))
            result.seek(0)
            return zipfile.ZipFile(result)

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "in.zip"
            manifest, header = make_archive(path)
            add = dict(op="track.add", source=".")
            for field, value in [
                ("swofty.json", dict(header, compat={"game": "unknown"})),
                ("swofty.json", dict(header, compat=None)),
                ("swofty.json", dict(header, schema_version=True)),
                ("swofty.json", dict(header, schema_version=1.0)),
                ("swofty.json", dict(header, operations=dict(assets=["add.json"], database=["add.json"]))),
                ("swofty.json", dict(header, operations=dict(assets=["add.json"], database=["missing.json"]))),
                ("swofty.json", dict(header, operations=dict(assets=["add.json", "add.json"]))),
                ("add.json", dict(ops=[add, add])),
                ("add.json", dict(ops=[dict(add, source="other")])),
                ("add.json", dict(ops=[add, dict(op="other")])),
                ("add.json", b'{"ops":[],"ops":[]}'),
                ("add.json", b'{"ops":[],"value":1e500}'),
            ]:
                with self.subTest(field=field, value=value), replace(path, {field: value}) as source:
                    with self.assertRaises(ValueError):
                        archive._metadata(source, manifest)

    def test_windows_aliases_and_file_directory_conflicts(self):
        for names in [
            ("root", "root/child"),
            ("r/x", "R/"),
            ("ROOT/x", "root"),
            ("root/", "ROOT"),
            ("x", "X"),
            ("CON.txt",),
            ("../escape",),
            ("folder./sub",),
            ("a:b",),
            ("l" * 256,),
            ("/".join(["a"] * 66),),
        ]:
            obj = io.BytesIO()
            with zipfile.ZipFile(obj, "w") as z:
                for name in ("manifest.json", "swofty.json", *names):
                    z.writestr(name, b"")
            obj.seek(0)
            with self.subTest(names=names), zipfile.ZipFile(obj) as archive_:
                if names == ("r/x", "R/"):
                    # An explicit parent directory may follow its child.
                    archive._members(archive_)
                else:
                    with self.assertRaises(ValueError):
                        archive._members(archive_)

    def test_new_markers_require_precise_source_and_output_identities(self):
        from f1_ai.games.f1_25 import native

        expected = {0, 1, 908, 909, 910}
        self.assertEqual(native._source_ids(expected, {908, 909}), {0, 1, 910})
        for illegal in [{910}, {907}, {0}, {-1}]:
            with self.subTest(markers=illegal), self.assertRaises(ValueError):
                native._source_ids(expected, illegal)

    def test_distance_review_compares_race_slots_and_preserves_input(self):
        from types import SimpleNamespace

        m = dict(track_code="test", activation=dict(copy_from_track="stock"))
        field = "TrackGeneralData_0.number_of_laps"
        plan = dict(
            operations=[
                dict(
                    field=field,
                    value="20,68,68" if ds.startswith(("f1_", "sprint_f1_")) else "18,30,0",
                    select=fuel_merge._selector("test", ds),
                )
                for ds in fuel_merge.ALL_STRATEGY_DATASETS
            ]
        )
        before = copy.deepcopy(plan)
        db = SimpleNamespace(
            resolve=lambda ds, donor, key: {
                "value": "20,53,53" if ds.startswith(("f1_", "sprint_f1_")) else "12,30,0"
            }
        )
        result = fuel_merge.donor_distance(m, db, plan)
        self.assertFalse(result["wear_scale_recalibrated"])
        self.assertEqual(plan, before)
        self.assertEqual(
            [r["review"] for r in result["datasets"]],
            [ds.startswith(("f1_", "sprint_f1_")) for ds in fuel_merge.ALL_STRATEGY_DATASETS],
        )

    def test_adjacent_corner_bounds_move_together_and_preserve_links(self):
        from f1_ai.games.f1_25 import zones
        import xml.etree.ElementTree as ET

        tree = ET.fromstring(
            '<track><corner_end_lines><line id="2" gate_id="9"/></corner_end_lines>'
            '<corner_start_lines><line id="3" gate_id="10"/></corner_start_lines></track>'
        )
        seq = list(range(50))
        moves = list(zones._candidates(tree, seq, {x: x for x in seq}, 9))
        self.assertEqual([delta for delta, _ in moves], [1, 1, 2, 2])
        for _, changes in moves:
            result, details = zones._move(tree, changes)
            end, start = (int(group[0].get("gate_id")) for group in result)
            self.assertEqual(start - end, 1)
            self.assertEqual([c["marker"] for c in details], [2, 3])
        self.assertEqual(tree[0][0].get("gate_id"), "9")
        tree[0][0].set("pair_id", "17")
        with self.assertRaises(ValueError):
            zones._move(tree, moves[0][1])

    def test_pit_markers_cannot_overwrite_existing_gates(self):
        from f1_ai.games.f1_25 import zones
        import xml.etree.ElementTree as ET

        root = ET.fromstring(
            '<track><brake_lines num_brake_lines="1"><brake_line id="910" gate_id="50"/></brake_lines></track>'
        )
        for bid, gate in ((910, 49), (909, 50)):
            with self.assertRaises(ValueError):
                zones._append_line(root, "brake_line", bid, gate)
        zones._append_line(root, "brake_line", 909, 49)
        self.assertEqual(root[0].get("num_brake_lines"), "2")
        self.assertEqual([n.get("id") for n in root[0]], ["910", "909"])
        root[0].set("num_brake_lines", "15")
        with self.assertRaises(ValueError):
            zones._append_line(root, "brake_line", 908, 48)
