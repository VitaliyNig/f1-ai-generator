"""Synthetic vertical-deck, tile safety and category binding tests."""
import struct
import unittest
from types import SimpleNamespace

import numpy as np

from f1_ai.games.f1_25 import conditions, pit_limits, terrain
from f1_ai.games.f1_25.track_surface_grid import KIND_ROAD


def tiny_trn():
    tile = bytearray(148)
    struct.pack_into("<HH", tile, 0, 4, 2)
    struct.pack_into("<3i", tile, 28, 1, 3, 1)
    struct.pack_into("<I4xI4xI4xI", tile, 40, 96, 144, 144, 148)
    tile[80:84] = b"SDT+"
    for i, xyz in enumerate(((0., 0., 0.), (4., .4, 0.), (0., 0., 4.))):
        struct.pack_into("<3f", tile, 96+i*16, *xyz)
    tile[144:] = bytes((0, 0, 1, 2))
    table = struct.pack("<4s7I8I16s", b"JPAK", 0, 1, 16, 0, 64, 0, 0, 64, len(tile),
                        80, len(tile), 0, 0, 0, 0, b"qt_1.vcqtc")
    return bytearray(table+tile)


class TerrainTests(unittest.TestCase):
    def test_native_inclined_triangle(self):
        floor = terrain.TrnRoadSource.from_trn_bytes(tiny_trn())
        y, up, kind, hit = floor.query_surface([[1., 1.], [3., 3.]])
        self.assertAlmostEqual(y[0], .1)
        self.assertTrue(np.isnan(y[1]))
        self.assertGreater(up[0, 1], .99)
        self.assertLess(up[0, 0], 0.)
        np.testing.assert_array_equal(hit, [True, False])
        self.assertEqual(kind[0], KIND_ROAD)
        self.assertEqual(floor.face_count, 1)

    def test_bad_indices_overlaps_and_cost_bound(self):
        for pos, value in ((8, 1501), (32, 0), (40, 32), (44, 90), (80+28, 2_000_000),
                           (80+36, 9), (80+56, 20), (80+144, 0xff)):
            blob = tiny_trn()
            struct.pack_into("<I", blob, pos, value)
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                terrain.TrnRoadSource.from_trn_bytes(blob)
        blob = tiny_trn()
        blob[160:164] = b"GRS+"
        with self.assertRaisesRegex(ValueError, "classified road"):
            terrain.TrnRoadSource.from_trn_bytes(blob)

    def test_reference_height_selects_bridge_deck(self):
        a = np.array([[0., 0., 0.], [6., 0., 0.], [0., 0., 6.]])
        floor = terrain.TrnRoadSource(np.array([a, a+[0., 6., 0.]]),
                                      np.array([[0., 1., 0.]]*2), np.array([1, 1]))
        unique = np.empty(2, bool)
        heights, _, _, _ = floor.query_surface([[1., 1.]]*2, ref_y=[.2, 5.9], unique_hit=unique)
        np.testing.assert_array_equal(heights, [0., 6.])
        self.assertFalse(unique.any())

    def test_typed_source_and_sprint_conflicts(self):
        authority = pit_limits._authority("f2_2025", [dict(cap_kph=60)], "synthetic")
        self.assertEqual(pit_limits.effective_mps(authority, 20.), np.float32(60/3.6))
        with self.assertRaises(ValueError):
            pit_limits._authority("f2_2025", [dict(cap_kph=60), dict(cap_kph=80)], "synthetic")
        special = pit_limits.pit_cap_authority(None, {}, [], "f1_2025_world_vehicle_package",
                                                database_sha256="synthetic")
        self.assertEqual(pit_limits.effective_mps(special, 20.), 20.)

    def test_scope_and_precedence_of_track_settings(self):
        activation = dict(track_overrides=[dict(path="downForceLevel", value="high")])
        package = SimpleNamespace(manifest=dict(track_code="test", activation=activation),
                                  operations=[])
        op = dict(select="tracks.Track[_metadata_=other]", field="downForceLevel",
                  value="medium", op="set")
        package.operations.append(op)
        self.assertEqual(conditions._track_setting(package, None, "downForceLevel")[0], "high")
        op["select"] = "tracks.Track[_metadata_=test]"
        self.assertEqual(conditions._track_setting(package, None, "downForceLevel")[0], "medium")
        package.operations.append(op.copy())
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            conditions._track_setting(package, None, "downForceLevel")
