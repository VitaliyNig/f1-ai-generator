"""F1 25 !pkg reader for controller tables. No object instantiation or imports."""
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

    return {data[4:8].decode("ascii"): node(root)}
