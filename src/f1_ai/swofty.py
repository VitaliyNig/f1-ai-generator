"""Read local Swofty track ZIPs. No package member is ever extracted or executed."""
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import stat
import ntpath
import struct
import zipfile

from .games.f1_25.formats import parse_bxml, read_erp_selected


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _number(text):
    import math
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Nonfinite metadata value")
    return value


def _json(z, name):
    if z.getinfo(name).file_size > 2 << 20:
        raise ValueError("Oversized metadata")
    obj = json.loads(z.read(name).decode("utf-8-sig"), object_pairs_hook=_unique,
                     parse_float=_number, parse_constant=_number)
    if not isinstance(obj, dict):
        raise ValueError("Expected object metadata")
    return obj


def _check_archive(stream):
    # Bound central directory allocation before constructing ZipFile, including ZIP64.
    stream.seek(0, 2)
    length = stream.tell()
    if not 22 <= length <= 16 << 30:
        raise ValueError("ZIP size outside limits")
    stream.seek(-22, 2)
    end = stream.read(22)
    if end[:4] != b"PK\x05\x06" or end[20:] != b"\0\0":
        raise ValueError("Expected a single ZIP without comments or trailing data")
    count, size = struct.unpack_from("<HI", end, 10)
    if length >= 98:
        stream.seek(-42, 2)
        if stream.read(4) == b"PK\x06\x07":
            stream.seek(-98, 2)
            record = stream.read(56)
            if record[:4] != b"PK\x06\x06":
                raise ValueError("Invalid ZIP64 footer")
            count, size = struct.unpack_from("<QQ", record, 32)
    if count > 4096 or size > 4 << 20:
        raise ValueError("ZIP directory exceeds limits")
    stream.seek(0)


def _members(z):
    if len(z.infolist()) > 4096:
        raise ValueError("Too many ZIP members")
    seen, files, parents = set(), set(), set()
    total = 0
    for entry in z.infolist():
        name = entry.orig_filename
        parts = name.removesuffix("/").split("/")
        if len(name) > 1024 or len(parts) > 64 or any(len(p) > 255 for p in parts):
            raise ValueError("ZIP member path exceeds limits")
        key = "/".join(parts).casefold()
        ancestors = {"/".join(parts[:i]).casefold() for i in range(1,len(parts))}
        if ("\\" in name or ":" in name or "\x00" in name
                or any(not part or part in (".", "..") or ntpath.isreserved(part) for part in parts)
                or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1
                or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or key in seen or files & ancestors or (key in parents and not entry.is_dir())
                or (entry.is_dir() and entry.file_size != 0)):
            raise ValueError("Unsafe, duplicate or unsupported ZIP member")
        total += entry.file_size
        if entry.file_size > 12 << 30 or total > 20 << 30 or entry.file_size > 500*max(entry.compress_size, 1):
            raise ValueError("ZIP expansion limit exceeded")
        seen.add(key)
        parents.update(ancestors)
        if not entry.is_dir():
            files.add(key)
    if not {"manifest.json", "swofty.json"} <= set(z.namelist()):
        raise ValueError("Expected manifest.json and swofty.json")


def documents(archive, actions, kind):
    names = actions.get(kind, [])
    if (not isinstance(names, list) or len(names) > 64
            or any(not isinstance(n, str) or not n.endswith(".json") or n not in archive.namelist()
                   or n in {"manifest.json", "swofty.json"} for n in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"Invalid {kind} operation inventory")
    if sum(archive.getinfo(name).file_size for name in names) > 16 << 20:
        raise ValueError(f"{kind} documents exceed the metadata budget")
    count = 0
    for name in names:
        doc = _json(archive, name)
        rows = doc.get("ops")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"Invalid {kind} operations")
        count += len(rows)
        if count > 100_000:
            raise ValueError(f"{kind} operation limit exceeded")
        yield name, doc


@dataclass
class Package:
    manifest: dict
    roots: dict
    inventory: dict
    input_sha256: str
    records: dict = field(default_factory=dict, repr=False)

    operations: tuple = field(default_factory=tuple, repr=False)

    def summary(self):
        missing = [k for k in ("AISplineData", "TrackSpace", "TM", "TRN~") if not self.inventory.get(k)]
        return dict(track=self.manifest["track_code"], game="f1_25", package_sha256=self.input_sha256,
                    resources=self.inventory, missing=missing, export_supported=False)


def track_header(archive):
    header = _json(archive, "swofty.json")
    version = header.get("schema_version")
    compat = header.get("compat")
    if (type(version) is not int or version != 1 or header.get("category") != "tracks"
            or not isinstance(compat, dict) or compat.get("game") != "f1_25"):
        raise ValueError("Expected Swofty schema 1 track for f1_25")
    return header


def inspect(path, *, include=None, operations=False):
    with Path(path).open("rb") as stream:
        _check_archive(stream)
        with zipfile.ZipFile(stream) as z:
            _members(z)
            s = track_header(z)
            m = _json(z, "manifest.json")
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", m.get("track_code", "")):
                raise ValueError("Invalid track code")
            name = m.get("erp", "")
            if not name.lower().endswith(".erp") or name not in z.namelist():
                raise ValueError("Missing declared track ERP")
            inventory = Counter()
            edits = []
            if operations:
                for _, document in documents(z, s.get("operations", {}), "database"):
                    edits.extend(document["ops"])

            layout = ("AISplineData", "TrackSpace", "TM")

            def select(rid, kind):
                if not re.fullmatch("[A-Za-z0-9_~+ -]{1,16}", kind):
                    raise ValueError("Invalid ERP type")
                inventory[kind] += 1
                return kind in layout or (include is not None and include(rid, kind, m["track_code"]))

            with z.open(name) as member:
                data = read_erp_selected(member, select)
            if any(inventory[k] > 1 for k in ("AISplineData", "TrackSpace", "TM")):
                raise ValueError("Multiple layouts require an explicit route binding")
            roots = {item["type"]: parse_bxml(item["data"][0]) for item in data.values() if item["type"] in layout}
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return Package(m, roots, dict(inventory), digest, data if include is not None else {}, tuple(edits))
