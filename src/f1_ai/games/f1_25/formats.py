"""ERP v3 and BXML reader for a local F1 25 installation."""
import hashlib
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import zlib
from compression import zstd

ZSTD_MAGIC = b'\x28\xb5\x2f\xfd'


def _decompress_zstd(payload):
    decoder = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 27})
    raw = decoder.decompress(payload, max_length=(128 << 20) + 1)
    if not decoder.eof or decoder.unused_data or len(raw) > (128 << 20):
        raise ValueError('Invalid or oversized Zstandard frame')
    return raw


def parse_xml(data: bytes):
    if data[:5] in (b'\x00BXML', b'\x01BXML'):
        return parse_bxml(data)
    if len(data) > 16 << 20 or b'<!' in data.replace(b'<!--', b''):
        raise ValueError("Unsupported XML declaration or input size")
    return ET.fromstring(data.decode("utf-8-sig"))


def parse_bxml(data: bytes) -> ET.Element:
    """Decode Codemasters BXML into an ElementTree root."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("Expected binary XML bytes")
    raw = bytes(data)
    if raw[:5] not in (b'\x00BXML', b'\x01BXML'):
        raise ValueError('Expected native BXML')
    endian = '<' if raw[0] else '>'
    offset = 5
    stack: list[ET.Element] = []
    root: ET.Element | None = None
    endings = 0

    def read_str(end: int) -> str:
        nonlocal offset
        pos = raw.find(b'\0', offset, end)
        if pos < 0:
            raise ValueError("Unterminated BXML string")
        s = raw[offset:pos].decode('utf-8')
        offset = pos + 1
        return s

    nodes = 0
    while offset < len(raw):
        nodes += 1
        if len(stack)>128 or nodes > 500_000:
            raise ValueError("BXML limits exceeded")
        start = offset
        if len(raw) - offset < 6:
            raise ValueError("Truncated BXML node")
        length, kind, pad, count = struct.unpack_from(endian + 'hBBh', raw, offset)
        offset += 6
        end = start + 2 + length
        if length < 4 or end > len(raw) or pad != 0 or count < 0:
            raise ValueError("Invalid BXML node bounds")
        if kind == 0:
            if endings:
                raise ValueError("BXML data after end")
            tag = read_str(end)
            attrib = {}
            for _ in range(count):
                k = read_str(end)
                v = read_str(end)
                if k in attrib:
                    raise ValueError("Duplicate attribute")
                attrib[k] = v
            elem = ET.Element(tag, attrib)
            if stack:
                stack[-1].append(elem)
            else:
                if root is not None:
                    raise ValueError("Multiple BXML roots")
                root = elem
            stack.append(elem)
        elif kind == 1:
            if not stack or count:
                raise ValueError("Invalid BXML text node")
            text = read_str(end)
            stack[-1].text = (stack[-1].text or '') + text
        elif kind == 5:
            if not stack or count or length != 4:
                raise ValueError("Unbalanced BXML close")
            stack.pop()
        elif kind == 6:
            if stack or root is None or count or length != 4 or endings >= 2:
                raise ValueError("Invalid BXML end marker")
            endings += 1
        else:
            raise ValueError("Unknown BXML node")
        if offset != end:
            raise ValueError("Trailing BXML node bytes")
    if stack or root is None or endings != 2:
        raise ValueError("Incomplete BXML tree")
    return root


def _decompress_fragment(payload: bytes, uncompressed_size: int, comp: int) -> bytes:
    if comp == 0x91:
        if len(payload) != uncompressed_size:
            raise ValueError("Invalid stored fragment size")
        return payload
    if comp == 0x11 and payload[:4] != ZSTD_MAGIC:
        raise ValueError("Missing Zstandard frame for 0x11 fragment")
    if len(payload) == uncompressed_size and payload[:4] != ZSTD_MAGIC and comp != 1:
        return payload
    if payload[:4] == ZSTD_MAGIC or comp in (2, 3, 18):
        out = _decompress_zstd(payload)
        if len(out) != uncompressed_size:
            raise ValueError("Zstd fragment length mismatch")
        return out
    if comp in (1, 16):
        # erptool create may end a type-1 fragment with Z_SYNC_FLUSH
        # rather than Z_FINISH. Such a resource still has a mandatory size
        # per fragment and an MD5 over all uncompressed fragments below.
        decoder = zlib.decompressobj()
        try:
            out = decoder.decompress(payload, uncompressed_size+1)
            if (not decoder.eof and comp == 1 and payload.endswith(b'\x00\x00\xff\xff')
                    and not decoder.unconsumed_tail and len(out) == uncompressed_size):
                # Verify that the deflate stream is exactly at a byte-aligned
                # block boundary. The empty final block must emit no bytes.
                end = b'\x03\x00' + struct.pack('>I', zlib.adler32(out))
                if decoder.decompress(end, 1):
                    raise ValueError("Trailing deflate data")
        except (zlib.error, OverflowError) as exc:
            raise ValueError("Invalid deflate fragment") from exc
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Truncated or concatenated deflate fragment")
        if len(out) != uncompressed_size:
            raise ValueError("Deflate fragment length mismatch")
        return out
    raise ValueError("Unsupported ERP compression")


def directory(source):
    """Read the fixed header and bounded, variable-length ERP directory."""
    head = source.read(0x30)
    if len(head) != 0x30 or head[:4] != b'ERPK':
        raise ValueError("Invalid ERP magic")
    version, = struct.unpack_from('<I', head, 4)
    if version != 3:
        raise ValueError("Expected ERP v3")
    data_off, = struct.unpack_from('<Q', head, 0x20)
    idx_len = data_off - 0x30
    if not 8 <= idx_len <= 64 << 20:
        raise ValueError("ERP index outside limits")
    idx = source.read(idx_len)
    if len(idx) != idx_len:
        raise ValueError("Truncated ERP index")
    return head, idx


def records(idx, *, editing=False):
    """Yield one entry at a time. Retain offsets for in-place directory fixups."""
    count, fragments = struct.unpack_from("<II", idx)
    if count > 300_000 or (editing and fragments > 500_000):
        raise ValueError("Too many ERP entries")
    names = set()
    pos = 8
    seen = 0
    cursor = 0
    for _ in range(count):
        if pos+6 > len(idx):
            raise ValueError("Missing ERP entry")
        size, nl = struct.unpack_from("<IH", idx, pos)
        end = pos+4+size
        pos += 6
        if not nl or pos+nl+21 > len(idx):
            raise ValueError("Truncated ERP name")
        name = idx[pos:pos+nl]
        rid = name.rstrip(b"\0").decode("utf-8")
        pos += nl
        tag = idx[pos:pos+16]
        kind = tag.split(b"\0", 1)[0].decode("ascii")
        version, = struct.unpack_from("<I", idx, pos+16)
        pos += 20
        n = idx[pos]
        pos += 1
        if not kind or not rid or "\0" in rid or rid in names:
            raise ValueError("Duplicate or invalid ERP identity")
        names.add(rid)
        if pos+33*n+16 > len(idx):
            raise ValueError("Truncated ERP fragment directory")
        if editing and (end != pos+33*n+16 or name != rid.encode("utf-8")+b"\0" or not n
                        or tag != kind.encode("ascii").ljust(16, b"\0")):
            raise ValueError("Unsupported ERP entry layout for export")
        frags = []
        for fi in range(n):
            fname, off, raw_size, flags, comp, packed = struct.unpack_from("<4sQQIBQ", idx, pos)
            if editing and (off != cursor or not packed):
                raise ValueError("Expected contiguous ERP payloads in directory order")
            frags.append(dict(index=fi, name=fname.rstrip(b"\0").decode("ascii"),
                              offset=off, size=raw_size, flags=flags, comp=comp, packed=packed, pos=pos))
            cursor += packed
            seen += 1
            pos += 33
        yield dict(id=rid, type=kind, version=version, md5=idx[pos:pos+16].hex(), fragments=frags, checksum_at=pos)
        pos += 16
    if pos != len(idx) or (editing and seen != fragments):
        raise ValueError("ERP index size or fragment count mismatch")


def read_erp_selected(source, predicate) -> dict[str, dict]:
    """Stream selected ERP v3 resources without unpacking unrelated geometry/textures."""
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as stream:
            return read_erp_selected(stream, predicate)
    head, idx = directory(source)
    data_off = len(head)+len(idx)
    budget = 256 << 20
    wanted = []
    for item in records(idx):
        if predicate(item["id"], item["type"]):
            frags = item["fragments"]
            budget -= sum(max(f["size"], f["packed"]) for f in frags)
            if budget < 0 or not frags or any(max(f["size"], f["packed"]) > 128 << 20 for f in frags):
                raise ValueError("ERP resource budget exceeded or empty resource")
            wanted.append(item)
    if not wanted:
        return {}

    requests = sorted(
        (frag['offset'], rid_idx, frag['index'], frag)
        for rid_idx, item in enumerate(wanted)
        for frag in item['fragments']
    )
    buffers: dict[tuple[int, int], bytes] = {}
    cursor = data_off
    seekable = getattr(source, 'seekable', lambda: False)()
    for off, rid_idx, fi, frag in requests:
        target = data_off + off
        if seekable:
            source.seek(target)
        else:
            skip = target - cursor
            if skip < 0:
                raise ValueError("Unordered offsets on sequential ERP stream")
            while skip > 0:
                chunk = source.read(min(skip, 1 << 20))
                if not chunk:
                    raise ValueError("Unexpected end of ERP stream")
                skip -= len(chunk)
        raw = source.read(frag['packed'])
        if len(raw) != frag['packed']:
            raise ValueError("Truncated ERP fragment")
        cursor = target + frag['packed']
        buffers[(rid_idx, fi)] = _decompress_fragment(raw, frag['size'], frag['comp'])

    out = {}
    for rid_idx, item in enumerate(wanted):
        parts = [buffers[(rid_idx, f['index'])] for f in item['fragments']]
        actual_md5 = hashlib.md5(b''.join(parts)).hexdigest()
        if actual_md5 != item['md5']:
            raise ValueError("ERP resource checksum mismatch")
        out[item['id']] = dict(id=item['id'], type=item['type'], md5=actual_md5, data=parts)
    return out
