"""Synthetic local Steam libraries. No real registry, hashes or installations."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from f1_ai.games.f1_25 import CLASSES, F125, sha, installation as search


class FindGameTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.steam = self.root / "Steam"
        (self.steam / "steamapps").mkdir(parents=True)
        self.vdf = self.steam / "steamapps/libraryfolders.vdf"

    def game(self, root, name="F1 25", *, valid=True):
        folder = root / "steamapps/common" / name
        folder.mkdir(parents=True)
        binary = folder / "F1_25.exe"
        binary.write_bytes(b"synthetic" if valid else b"unknown")
        if valid:
            check = patch("f1_ai.games.f1_25.STEAM_127", sha(binary))
            check.start()
            self.addCleanup(check.stop)
        db = folder / "game_package/gamedatabases/gamedatabases.2025.bin"
        db.parent.mkdir(parents=True)
        db.touch()
        for key in CLASSES:
            (folder / "2025_asset_groups" / (key + "_vehicle_package") / "teams").mkdir(parents=True)
        return folder

    def locate(self, *extra):
        return search.discover(F125(), sources=[(self.steam, False), *extra])

    def test_external_library_utf8_manifest_and_duplicate_registry_paths(self):
        disk = self.root / "Игры 2"
        folder = self.game(disk, "Race 25")
        vdf_path = os.fspath(disk).replace("\\", "\\\\")
        self.vdf.write_text(
            f'"libraryfolders"\n{{\n"1"\n{{\n"path"  "{vdf_path}"\n}}\n"2" "{vdf_path}"\n}}',
            encoding="utf-8-sig",
        )
        manifest = disk / f"steamapps/appmanifest_{search.STEAM_APP}.acf"
        manifest.write_text(f'"appid" "{search.STEAM_APP}"\n"installdir" "Race 25"', encoding="utf-8")
        with patch.object(F125, "detect", wraps=F125().detect) as detect:
            rows = self.locate((folder, True), (self.steam, False))
        self.assertEqual(detect.call_count, 1)
        self.assertEqual(search.unique(rows).root, folder)
        self.assertEqual(search.probe(F125(), folder / "F1_25.exe").root, folder)
        self.assertEqual(search.probe(F125(), folder / "2025_asset_groups").root, folder)

    def test_incomplete_or_wrong_build_does_not_hide_a_supported_copy(self):
        other = self.game(self.root, valid=False)
        single = self.game(self.steam)
        rows = self.locate((other, True))
        self.assertEqual([x.compatible for x in rows], [True, False])
        self.assertEqual(search.unique(rows).root, single)
        (single / "game_package/gamedatabases/gamedatabases.2025.bin").unlink()
        with self.assertRaisesRegex(ValueError, "No compatible"):
            search.unique(self.locate((other, True)))

    def test_legacy_library_demands_explicit_choice_if_two_builds_are_compatible(self):
        self.game(self.steam)
        other = self.root / "Library"
        self.game(other)
        self.vdf.write_text(f'"1" "{other.as_posix()}"', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Multiple compatible"):
            search.unique(self.locate())

    def test_damaged_and_escaping_records_cannot_redirect_automatic_probes(self):
        self.game(self.root)
        self.vdf.write_text('"path" "//remote/share"\n"path" "../"\n"3" "bad\\path"', encoding="utf-8")
        manifest = self.steam / f"steamapps/appmanifest_{search.STEAM_APP}.acf"
        manifest.write_text(f'"installdir" "{self.root.as_posix()}/steamapps/common/F1 25"', encoding="utf-8")
        self.assertFalse(self.locate())
        self.vdf.write_bytes(b"\xff\x01")
        self.assertFalse(self.locate())
        primary = self.game(self.steam)
        self.assertEqual(search.unique(self.locate()).root, primary)
        with self.assertRaises(FileNotFoundError):
            search.probe(F125(), self.root)
