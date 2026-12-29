"""F1 25 !pkg codec for controller and strategy tables. No object instantiation or imports."""
from pathlib import Path
import math
import struct


def read(path):
    return read_bytes(Path(path).read_bytes())


def read_bytes(data):
    """Expand only the observed scalar, string, list and map subset."""
    if len(data) < 16 or len(data) > 24 << 20 or data[:4] != b"!pkg":
        raise ValueError("Invalid PKG file or size")

    def extent(offset, span):
        if offset < 0 or span > len(data)-offset:
            raise ValueError("PKG reference outside file")

    def u(offset):
        extent(offset, 4)
        return struct.unpack_from("<I", data, offset)[0]

    root = u(8) & 0x7fffffff
    constants = u(12) & 0x7fffffff
    if data[constants:constants+4] != b"!vca" or not 1 <= u(constants+4) <= 128:
        raise ValueError("Unexpected PKG constant directory")
    pools = []
    for i in range(u(constants+4)):
        at = u(constants+8+4*i) & 0x7fffffff
        if data[at:at+4] == b"!sbi":
            count = u(at+4)
            extent(at+8, count)
            pools.append(("string", at+8, count))
        else:
            if data[at:at+4] != b"!vbi":
                raise ValueError("Unknown PKG pool marker")
            kind = data[at+4:at+8].decode("ascii")
            count = u(at+8)
            if kind not in ("fp32", "si32") or u(at+12) != 4:
                raise ValueError("Unsupported PKG scalar type")
            extent(at+16, 4*count)
            pools.append((kind, at+16, count))

    active = set()
    budget = 1_000_000

    def resolve(ref):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise ValueError("PKG expansion limit exceeded")
        if ref & 0x80000000:
            return node(ref & 0x7fffffff)
        pool, index = ref >> 24, ref & 0xffffff
        if pool >= len(pools):
            raise ValueError("Missing PKG pool")
        kind, at, count = pools[pool]
        if index >= count:
            raise ValueError("PKG scalar outside pool")
        if kind == "string":
            at += index
            length = data[at]
            if length >= 128 or index+2+length > count or data[at+1+length] != 0:
                raise ValueError("Invalid PKG string")
            return "stri " + data[at+1:at+1+length].decode("utf-8")
        value = struct.unpack_from("<f" if kind == "fp32" else "<i", data, at+index*4)[0]
        if not math.isfinite(value):
            raise ValueError("Nonfinite PKG constant")
        return kind + " " + (format(value, ".9g") if kind == "fp32" else str(value))

    def node(at):
        if at in active or len(active) >= 48:
            raise ValueError("Cyclic or too deeply nested PKG")
        active.add(at)
        marker = data[at:at+4]
        count = u(at+4)
        if marker == b"!idi":
            version, count = count >> 24, count & 0xffffff
            extent(at+8, 12*count)
            result = {"PkgObjectVersion": version}
            for i in range(count):
                pos = at+8+12*i
                key = resolve(u(pos))
                if not isinstance(key, str) or not key.startswith("stri "):
                    raise ValueError("Non-string PKG key")
                if not key[5:] or "\0" in key or _name_id(key[5:]) != u(pos+8):
                    raise ValueError("Invalid PKG field name or ID")
                if key[5:] in result:
                    raise ValueError("Duplicate PKG key")
                result[key[5:]] = resolve(u(pos+4))
        elif marker == b"!ili":
            extent(at+8, 4*count)
            result = [resolve(u(at+8+4*i)) for i in range(count)]
        else:
            raise ValueError("Unsupported PKG object")
        active.remove(at)
        return result

    tag = data[4:8].decode("ascii")
    body = node(root)
    if not tag.isprintable() or not isinstance(body, dict):
        raise ValueError("Invalid PKG root")
    return {tag: body}


def _name_id(name):
    """FNV-1a field ID for the native ASCII dictionary entries."""
    value = 2166136261
    for byte in name.encode("ascii"):
        value = ((value ^ byte) * 16777619) & 0xffffffff
    return value


def encode(document):
    """Write observed v1 dictionaries, lists and typed constant pools.

    Tables are staged before serialization. Each node owns a contiguous array
    of references. Child nodes follow in field order. Float equality and index
    allocation use the on-disk precision.
    """
    if not isinstance(document, dict) or len(document) != 1:
        raise ValueError("Expected one PKG document")
    tag, root = next(iter(document.items()))
    if len(tag) != 4 or not tag.isascii() or not tag.isprintable() or not isinstance(root, dict):
        raise ValueError("Invalid PKG document tag or root")
    output = bytearray(b"!pkg"+tag.encode("ascii")+bytes(8))
    pools = {}
    seen = set()
    budget = 1_000_000

    def scalar(kind, text):
        if kind == "stri":
            data = text.encode("utf-8")
            if len(data) >= 128 or b"\0" in data:
                raise ValueError("Invalid PKG string")
            value = bytes([len(data)]) + data + bytes(1)
            key = text
        elif kind == "fp32":
            try:
                value = struct.pack("<f", float(text))
            except OverflowError as exc:
                raise ValueError("Unrepresentable PKG float") from exc
            key, = struct.unpack("<f", value)
            if not math.isfinite(key):
                raise ValueError("Nonfinite PKG constant")
        elif kind == "si32":
            key = int(text)
            if not -(1 << 31) <= key < (1 << 31):
                raise ValueError("PKG integer overflow")
            value = struct.pack("<i", key)
        else:
            raise ValueError("Unsupported PKG scalar kind")
        if kind not in pools:
            pools[kind] = len(pools), {}, bytearray()
        pool, offsets, payload = pools[kind]
        if key not in offsets:
            index = len(payload) if kind == "stri" else len(offsets)
            if index >= 1 << 24:
                raise ValueError("Oversized PKG pool")
            offsets[key] = index
            payload.extend(value)
        return (pool << 24) | offsets[key]

    def store(value, depth):
        nonlocal budget
        budget -= 1
        if budget < 0 or depth > 48:
            raise ValueError("PKG object budget exceeded")
        if isinstance(value, str):
            if value[4:5] != " ":
                raise ValueError("Untyped PKG scalar")
            return scalar(value[:4], value[5:])
        at = len(output)
        if id(value) in seen:
            raise ValueError("Cyclic PKG")
        seen.add(id(value))
        if isinstance(value, list):
            count = len(value)
            if count > budget:
                raise ValueError("Oversized PKG list")
            output.extend(struct.pack("<4sI", b"!ili", count))
            output.extend(bytes(4*count))
            for i, item in enumerate(value):
                pointer = store(item, depth+1)
                struct.pack_into("<I", output, at+8+4*i, pointer)
        elif isinstance(value, dict):
            if type(value.get("PkgObjectVersion")) is not int or value.get("PkgObjectVersion") != 1 or len(value) > budget+1:
                raise ValueError("Expected a v1 PKG dictionary")
            count = len(value)-1
            output.extend(struct.pack("<4sI", b"!idi", (1 << 24) | count))
            output.extend(bytes(12*count))
            pos = at+8
            for field, item in value.items():
                if field == "PkgObjectVersion":
                    continue
                if not isinstance(field, str) or not field or not field.isascii():
                    raise ValueError("Invalid PKG field name")
                key = scalar("stri", field)
                pointer = store(item, depth+1)
                struct.pack_into("<3I", output, pos, key, pointer, _name_id(field))
                pos += 12
        else:
            raise ValueError("Unknown PKG value")
        seen.remove(id(value))
        return at | 0x80000000

    root_ref = store(root, 0)
    directory = len(output)
    if not pools:
        raise ValueError("Empty PKG")
    struct.pack_into("<II", output, 8, root_ref, directory | 0x80000000)
    output.extend(struct.pack("<4sI", b"!vca", len(pools)))
    output.extend(bytes(4*len(pools)))
    for kind, (index, offsets, data) in pools.items():
        struct.pack_into("<I", output, directory+8+4*index, len(output) | 0x80000000)
        if kind == "stri":
            output.extend(struct.pack("<4sI", b"!sbi", len(data)))
        else:
            output.extend(struct.pack("<4s4sII", b"!vbi", kind.encode("ascii"), len(offsets), 4))
        output.extend(data)
        output.extend(bytes(-len(output) % 4))
    if len(output) > 24 << 20:
        raise ValueError("Oversized PKG output")
    return bytes(output)
