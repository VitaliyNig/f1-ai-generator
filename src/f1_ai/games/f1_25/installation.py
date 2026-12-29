"""Locate and verify local F1 25 installations. No launches, writes or drive walks."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re

from ...api import GameBuild

STEAM_APP = "3059520"
_PAIR = re.compile(r'^\s*"([^"]+)"\s+"((?:[^"\\]|\\.)*)"\s*(?://.*)?$')


def _pairs(path):
    # Read individual Valve KeyValues pairs. Never evaluate includes or escape
    # sequences such as \t in an old, singly escaped drive path.
    try:
        with path.open("rb") as stream:
            data = stream.read((1 << 20) + 1)
        if len(data) > 1 << 20:
            return
        text = data.decode("utf-8-sig")
    except (OSError, UnicodeError, ValueError):
        return
    for line in text.splitlines():
        if len(line) <= 8192 and (pair := _PAIR.fullmatch(line)):
            yield pair[1].casefold(), pair[2].replace("\\\\", "\\")


def _windows_sources():
    import winreg

    # Installation records can be present without an active Steam client.
    locations = (
        (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath", False),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Valve\Steam", "InstallPath", False),
        (
            winreg.HKEY_LOCAL_MACHINE,
            rf"Software\Microsoft\Windows\CurrentVersion\Uninstall\Steam App {STEAM_APP}",
            "InstallLocation",
            True,
        ),
    )
    for hive, key, field, direct in locations:
        for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                with winreg.OpenKey(hive, key, 0, winreg.KEY_READ | view) as handle:
                    value, kind = winreg.QueryValueEx(handle, field)
                if kind in (winreg.REG_SZ, winreg.REG_EXPAND_SZ):
                    yield Path(os.path.expandvars(value)), direct
            except OSError:
                continue
    for key in ("ProgramFiles(x86)", "ProgramFiles"):
        if os.environ.get(key):
            yield Path(os.environ[key]) / "Steam", False


def _sources():
    if os.name == "nt":
        yield from _windows_sources()
    else:
        for path in (".local/share/Steam", ".steam/steam", "Library/Application Support/Steam"):
            yield Path.home() / path, False


def _local(path):
    if not path.is_absolute() or "\0" in str(path) or ".." in path.parts or str(path).startswith(("\\\\", "//")):
        return False
    if os.name == "nt":
        import ctypes

        if len(path.drive) != 2 or ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) not in (2, 3, 6):
            return False
    return True


def _libraries(steam):
    yield steam
    for directory in ("steamapps", "config"):
        for key, value in _pairs(steam / directory / "libraryfolders.vdf"):
            if key == "path" or key.isdecimal():
                path = Path(value)
                if _local(path):
                    yield path


def _candidates(library):
    apps = library / "steamapps"
    values = dict(_pairs(apps / f"appmanifest_{STEAM_APP}.acf"))
    name = values.get("installdir", "")
    if (
        values.get("appid", STEAM_APP) == STEAM_APP
        and name
        and name not in (".", "..")
        and not any(c in name for c in "/\\:\0")
    ):
        yield apps / "common" / name
    # Some offline copies have no manifest. The same full digest is mandatory.
    yield apps / "common" / "F1 25"


@dataclass(frozen=True)
class Installation:
    root: Path
    build: GameBuild

    @property
    def compatible(self):
        return all(key in self.build.capabilities for key in ("export", "trajectory"))


def probe(game, path):
    root = Path(path).expanduser().resolve(strict=True)
    if root.name.casefold() in ("f1_25.exe", "2025_asset_groups"):
        root = root.parent
    if not (root / "F1_25.exe").is_file():
        raise FileNotFoundError("Select the directory containing F1_25.exe")
    return Installation(root, game.detect(root))


def discover(game, *, sources=None):
    """Return inspected copies, including incompatible ones for actionable feedback."""
    sources = _sources() if sources is None else sources
    results = []
    visited = set()
    seen = set()
    for path, direct in sources:
        if not _local(path):
            continue
        for library in (path,) if direct else _libraries(path):
            if (library, direct) in visited:
                continue
            visited.add((library, direct))
            if len(visited) > 256:
                raise ValueError("Too many Steam library records. Choose the installation manually.")
            for folder in (library,) if direct else _candidates(library):
                try:
                    if not (folder / "F1_25.exe").is_file():
                        continue
                    root = folder.resolve(strict=True)
                    if root not in seen and _local(root):
                        seen.add(root)
                        results.append(probe(game, root))
                except (OSError, ValueError, RuntimeError):
                    continue
    return tuple(results)


def unique(results):
    found = [row for row in results if row.compatible]
    if len(found) > 1:
        raise ValueError("Multiple compatible installations. Select one with --game.")
    if not found:
        raise ValueError("No compatible F1 25 installation found. Use --game to select Steam 1.27.")
    return found[0]
