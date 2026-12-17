"""Container readers that keep going where strict parsers give up.

A scanner that uses a stricter archive parser than the loader has a blind
spot: the scanner raises, the loader loads. The ZIP reader here follows what
lenient readers do. It trusts the central directory, ignores CRC values,
ignores the name stored in the local header and ignores flag bits it does not
need. It only ever reads and inflates bytes.
"""

from __future__ import annotations

import bz2
import lzma
import struct
import zlib
from dataclasses import dataclass
from typing import Final

from .opcodes import Buffer

_EOCD: Final = b"PK\x05\x06"
_EOCD64: Final = b"PK\x06\x06"
_EOCD64_LOCATOR: Final = b"PK\x06\x07"
_CENTRAL: Final = b"PK\x01\x02"
_LOCAL: Final = b"PK\x03\x04"
_MAX_ENTRIES: Final = 100_000


class ContainerError(Exception):
    """The container cannot be read by this analyzer."""


class TooLarge(ContainerError):
    """Decompressed data exceeds the configured limit."""


@dataclass(frozen=True, slots=True)
class ZipEntry:
    name: str
    method: int
    compressed_size: int
    size: int
    header_offset: int
    flags: int


def _decode_name(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def zip_entries(buf: Buffer) -> list[ZipEntry]:
    """List the central directory of a ZIP archive."""
    size = len(buf)
    eocd = buf.rfind(_EOCD, max(0, size - 65_557))
    if eocd < 0 or eocd + 22 > size:
        raise ContainerError("no end-of-central-directory record")
    _, _, _, _, total, cd_size, cd_offset, _ = struct.unpack("<4sHHHHIIH", buf[eocd : eocd + 22])
    if total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        loc = eocd - 20
        if loc < 0 or buf[loc : loc + 4] != _EOCD64_LOCATOR:
            raise ContainerError("ZIP64 locator missing")
        (z64,) = struct.unpack("<Q", buf[loc + 8 : loc + 16])
        if z64 + 56 > size or buf[z64 : z64 + 4] != _EOCD64:
            raise ContainerError("ZIP64 end-of-central-directory record missing")
        total, cd_size, cd_offset = struct.unpack("<QQQ", buf[z64 + 32 : z64 + 56])
    elif buf[cd_offset : cd_offset + 4] != _CENTRAL and total:
        # Data was prepended to the archive: locate the directory from its end.
        shifted = eocd - cd_size
        if shifted >= 0 and buf[shifted : shifted + 4] == _CENTRAL:
            cd_offset = shifted
    if total > _MAX_ENTRIES:
        raise ContainerError(f"archive declares {total} entries")

    entries: list[ZipEntry] = []
    pos = cd_offset
    for _ in range(total):
        if pos + 46 > size or buf[pos : pos + 4] != _CENTRAL:
            raise ContainerError("corrupt central directory")
        (
            _sig,
            _made,
            _need,
            flags,
            method,
            _time,
            _date,
            _crc,
            csize,
            usize,
            nlen,
            elen,
            clen,
            _disk,
            _iattr,
            _eattr,
            offset,
        ) = struct.unpack("<4sHHHHHHIIIHHHHHII", buf[pos : pos + 46])
        name = _decode_name(buf[pos + 46 : pos + 46 + nlen])
        extra = buf[pos + 46 + nlen : pos + 46 + nlen + elen]
        if 0xFFFFFFFF in (csize, usize, offset):
            ep = 0
            while ep + 4 <= len(extra):
                tag, length = struct.unpack("<HH", extra[ep : ep + 4])
                if tag == 1:
                    body = extra[ep + 4 : ep + 4 + length]
                    bp = 0
                    values: list[int] = []
                    for current in (usize, csize, offset):
                        if current == 0xFFFFFFFF and bp + 8 <= len(body):
                            values.append(struct.unpack("<Q", body[bp : bp + 8])[0])
                            bp += 8
                        else:
                            values.append(current)
                    usize, csize, offset = values
                    break
                ep += 4 + length
        entries.append(ZipEntry(name, method, csize, usize, offset, flags))
        pos += 46 + nlen + elen + clen
    return entries


def zip_read(buf: Buffer, entry: ZipEntry, limit: int) -> bytes:
    """Return the content of one archive member without verifying its CRC."""
    pos = entry.header_offset
    if pos + 30 > len(buf) or buf[pos : pos + 4] != _LOCAL:
        raise ContainerError(f"no local header for {entry.name!r}")
    nlen, elen = struct.unpack("<HH", buf[pos + 26 : pos + 30])
    start = pos + 30 + nlen + elen
    end = start + entry.compressed_size
    if end > len(buf):
        raise ContainerError(f"member {entry.name!r} extends past the end of the archive")
    if entry.method == 0:
        if entry.compressed_size > limit:
            raise TooLarge(f"member {entry.name!r} is larger than the {limit} byte limit")
        return buf[start:end]
    if entry.method == 8:
        inflater = zlib.decompressobj(-15)
        try:
            data = inflater.decompress(buf[start:end], limit + 1)
        except zlib.error as exc:
            raise ContainerError(f"member {entry.name!r} cannot be inflated: {exc}") from None
        if len(data) > limit:
            raise TooLarge(f"member {entry.name!r} inflates past the {limit} byte limit")
        return data
    raise ContainerError(
        f"member {entry.name!r} uses unsupported compression method {entry.method}"
    )


def sniff_compression(buf: Buffer) -> str | None:
    """Identify a whole-file compression wrapper from its magic bytes."""
    head = bytes(buf[:6])
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if head[:3] == b"BZh":
        return "bz2"
    if head[:6] == b"\xfd7zXZ\x00":
        return "xz"
    if head[:3] == b"\x5d\x00\x00":
        return "lzma"
    if len(head) >= 2 and head[0] == 0x78 and ((head[0] << 8) | head[1]) % 31 == 0:
        return "zlib"
    return None


def decompress(buf: Buffer, kind: str, limit: int) -> bytes:
    """Decompress a whole-file wrapper, refusing to produce more than ``limit`` bytes."""
    raw = bytes(buf)
    try:
        if kind == "zlib":
            data = zlib.decompressobj().decompress(raw, limit + 1)
        elif kind == "gzip":
            data = zlib.decompressobj(31).decompress(raw, limit + 1)
        elif kind == "bz2":
            data = bz2.BZ2Decompressor().decompress(raw, limit + 1)
        else:
            data = lzma.LZMADecompressor().decompress(raw, limit + 1)
    except (zlib.error, OSError, lzma.LZMAError, EOFError, ValueError) as exc:
        raise ContainerError(f"{kind} stream cannot be decompressed: {exc}") from None
    if len(data) > limit:
        raise TooLarge(f"{kind} stream decompresses past the {limit} byte limit")
    return data
