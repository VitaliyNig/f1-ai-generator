"""F1 25 attribute-only BXML records and their TSMD size statistics."""
import re
import struct
import xml.etree.ElementTree as ET

from .formats import parse_bxml


_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9._-]*")


def _name(value):
    if not _NAME.fullmatch(value):
        raise ValueError("Invalid attribute or tag name")
    return value.encode("ascii") + b"\0"


def encode(root, *, little):
    """Emit the native no-text subset. Preserve attribute order and byte order."""
    order = "<" if little else ">"
    result = bytearray(bytes([int(little)]) + b"BXML")
    nodes = 0

    def record(kind, payload=b"", count=0):
        if len(payload) + 4 > 32767 or count > 32767:
            raise ValueError("Oversized BXML record")
        result.extend(struct.pack(order+"hBBh", len(payload)+4, kind, 0, count))
        result.extend(payload)

    def visit(element, depth):
        nonlocal nodes
        nodes += 1
        if depth > 128 or nodes > 240000 or len(result) > 32 << 20:
            raise ValueError("Oversized BXML document")
        if element.text or element.tail:
            raise ValueError("Expected attribute-only BXML")
        payload = bytearray(_name(element.tag))
        for key, value in element.attrib.items():
            if any(ord(c) < 32 or ord(c) > 126 for c in value):
                raise ValueError("Expected printable ASCII native attributes")
            payload.extend(_name(key))
            payload.extend(value.encode("ascii") + b"\0")
        record(0, payload, len(element.attrib))
        for child in element:
            visit(child, depth + 1)
        record(5)

    visit(root, 1)
    record(6)
    record(6)
    return bytes(result)


def tsmd(root):
    """Statistics for the ASCII subset, in little endian even for big-endian BXML."""
    elements = attributes = name_bytes = value_bytes = tag_bytes = 0
    tags, names, values = set(), set(), set()
    for element in root.iter():
        elements += 1
        tag_bytes += len(element.tag)
        tags.add(element.tag)
        for key, value in element.attrib.items():
            attributes += 1
            name_bytes += len(key)
            value_bytes += len(value)
            names.add(key)
            values.add(value)

    def size(strings):
        return sum(map(len, strings))

    all_strings = tags | names | values
    words = (1, attributes, name_bytes, attributes, value_bytes, elements, tag_bytes,
             0, 0, attributes + elements, name_bytes + tag_bytes, attributes, value_bytes,
             2*attributes + elements, name_bytes + tag_bytes + value_bytes,
             len(names), size(names), len(values), size(values), len(tags), size(tags), 0, 0,
             len(tags) + len(names), size(tags) + size(names), len(values), size(values),
             len(all_strings), size(all_strings))
    return b"TSMD" + struct.pack("<29I", *words)


def checked_fragments(root, template):
    """Keep the original fragment family. Refuse to discard unknown metadata."""
    if len(template) not in (1, 2):
        raise ValueError("Unknown BXML fragment layout")
    old = parse_bxml(template[0])
    little = bool(template[0][0])
    if encode(old, little=little) != template[0]:
        raise ValueError("Source BXML cannot be represented losslessly")
    if len(template) == 2 and tsmd(old) != template[1]:
        raise ValueError("Unrecognized source TSMD")
    raw = encode(root, little=little)
    decoded = parse_bxml(raw)
    if ET.tostring(decoded) != ET.tostring(root):
        raise ValueError("Output BXML round trip failed")
    return (raw,) if len(template) == 1 else (raw, tsmd(decoded))
