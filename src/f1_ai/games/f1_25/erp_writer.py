"""Streaming ERP v3 replacement with a second, independent readback pass."""

from dataclasses import dataclass
import hashlib
import struct
import zlib
from compression import zstd

from .formats import directory, records, _decompress_fragment


@dataclass(frozen=True)
class Replacement:
    kind: str
    original: tuple[bytes, ...]
    updated: tuple[bytes, ...]

    def __post_init__(self):
        if not self.original or len(self.original) != len(self.updated):
            raise ValueError("ERP replacement must preserve fragment count")
        if not all(isinstance(part, bytes) and 0 < len(part) <= 128 << 20 for part in self.original + self.updated):
            raise ValueError("Invalid replacement fragment")
        if self.original == self.updated:
            raise ValueError("Omit unchanged ERP resources")


def _checksum(parts):
    # The ERP directory stores MD5 over the uncompressed fragments, in order.
    result = hashlib.md5(usedforsecurity=False)
    for part in parts:
        result.update(part)
    return result.digest()


def _pack(raw, compression):
    if compression == 17:
        return zstd.compress(raw, level=6)
    if compression == 1:
        return zlib.compress(raw)
    if compression == 0:
        return raw
    raise ValueError("Unsupported compression for an edited resource")


def _header(source):
    head, idx = directory(source)
    if struct.unpack_from("<5Q", head, 8) != (0, 48, len(idx), 48 + len(idx), 0):
        raise ValueError("Unsupported ERP export header")
    return head, idx


def _read(stream, n):
    chunk = stream.read(n)
    if len(chunk) != n:
        raise ValueError("Truncated ERP body")
    return chunk


def _payload(stream, fragment, expected):
    size, packed = fragment["size"], fragment["packed"]
    if size != len(expected) or packed > 128 << 20:
        raise ValueError("Unexpected ERP payload size")
    raw = _read(stream, packed)
    if _decompress_fragment(raw, size, fragment["comp"]) != expected:
        raise ValueError("ERP payload differs from the checked calculation")


def _unmodified(source, length, *, output=None, candidate=None):
    while length:
        chunk = _read(source, min(length, 1 << 20))
        if candidate is None:
            output.write(chunk)
        elif _read(candidate, len(chunk)) != chunk:
            raise ValueError("Untouched ERP bytes changed")
        length -= len(chunk)


def _check_record(row, change, parts):
    if row["type"] != change.kind or len(row["fragments"]) != len(parts) or row["md5"] != _checksum(parts).hex():
        raise ValueError("ERP identity, fragment count or checksum mismatch")


def write(source, output, changes):
    """Preserve the complete index, modifying only offsets, sizes and checksums."""
    head, idx = _header(source)
    edited = bytearray(idx)
    cursor = 0
    packed_parts = {}
    seen = set()
    budget = 384 << 20
    for row in records(idx, editing=True):
        rid = row["id"]
        change = changes.get(rid)
        if change:
            _check_record(row, change, change.original)
            pos = row["checksum_at"]
            edited[pos : pos + 16] = _checksum(change.updated)
            seen.add(rid)
        for frag in row["fragments"]:
            pos = frag["pos"]
            struct.pack_into("<Q", edited, pos + 4, cursor)
            i = frag["index"]
            if change and change.updated[i] != change.original[i]:
                new = change.updated[i]
                payload = _pack(new, frag["comp"])
                budget -= max(len(payload), len(new))
                if budget < 0:
                    raise ValueError("ERP replacement budget exceeded")
                struct.pack_into("<Q", edited, pos + 12, len(new))
                struct.pack_into("<Q", edited, pos + 25, len(payload))
                packed_parts[pos] = payload
                cursor += len(payload)
            else:
                cursor += frag["packed"]
    if seen != changes.keys():
        raise ValueError("Replacement references a missing ERP resource")
    output.write(head)
    output.write(edited)
    pending = 0
    for row in records(idx, editing=True):
        for frag in row["fragments"]:
            if frag["pos"] not in packed_parts:
                pending += frag["packed"]
                continue
            _unmodified(source, pending, output=output)
            pending = 0
            _payload(source, frag, changes[row["id"]].original[frag["index"]])
            output.write(packed_parts.pop(frag["pos"]))
    _unmodified(source, pending, output=output)
    if source.read(1) or packed_parts:
        raise ValueError("Unexpected ERP trailing bytes or unconsumed edit")


def verify(source, candidate, changes):
    """Compare every packed, untouched fragment and every decoded edit.

    Reconstruct the permitted directory differences from the two input
    streams. This check is independent of the writer and its compression.
    """
    header, before = _header(source)
    other, after = _header(candidate)
    if header != other:
        raise ValueError("ERP header changed")
    restored = bytearray(after)
    seen = set()
    count = matched = replaced = pending = 0
    for old, new in zip(records(before, editing=True), records(after, editing=True), strict=True):
        count += 1
        rid = old["id"]
        if rid != new["id"] or old["type"] != new["type"]:
            raise ValueError("ERP identity or order changed")
        change = changes.get(rid)
        if change:
            _check_record(old, change, change.original)
            _check_record(new, change, change.updated)
            seen.add(rid)
            pos = old["checksum_at"]
            restored[pos : pos + 16] = before[pos : pos + 16]
        for a, b in zip(old["fragments"], new["fragments"], strict=True):
            i, p = a["index"], a["pos"]
            if b["pos"] != p or b["comp"] != a["comp"]:
                raise ValueError("ERP compression or layout changed")
            restored[p + 4 : p + 12] = before[p + 4 : p + 12]
            if change and change.original[i] != change.updated[i]:
                restored[p + 12 : p + 20] = before[p + 12 : p + 20]
                restored[p + 25 : p + 33] = before[p + 25 : p + 33]
                _unmodified(source, pending, candidate=candidate)
                pending = 0
                _payload(source, a, change.original[i])
                _payload(candidate, b, change.updated[i])
                replaced += 1
            else:
                if a["packed"] != b["packed"]:
                    raise ValueError("Untouched ERP size changed")
                pending += a["packed"]
                matched += 1
    _unmodified(source, pending, candidate=candidate)
    if restored != before or seen != changes.keys() or source.read(1) or candidate.read(1):
        raise ValueError("Unexpected ERP metadata or trailing payloads")
    return dict(
        resources=count, changed_resources=len(seen), unchanged_fragments=matched, changed_fragments=replaced
    )
