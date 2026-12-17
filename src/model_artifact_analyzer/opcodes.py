"""Pickle opcode decoder.

This is a from-scratch decoder written against the behaviour of CPython's
unpickler (``Modules/_pickle.c`` and ``Lib/pickle.py``), not against
``pickletools``. ``pickletools`` is stricter than the real unpickler in several
places, and every such difference is a place where a scanner built on it stops
reading while a loader keeps executing.

Nothing here touches the ``pickle`` module. Decoding an opcode only ever reads
bytes and builds ``int``, ``float``, ``str`` and ``bytes`` values.
"""

from __future__ import annotations

import codecs
import mmap
import struct
import warnings
from dataclasses import dataclass
from typing import Final, Union

Buffer = Union[bytes, mmap.mmap]

#: Binary payloads above this size are not copied out of the buffer.
BLOB_THRESHOLD: Final = 1 << 20
#: Longest text line accepted for an opcode argument that names something.
MAX_NAME_LINE: Final = 1 << 16


# Codecs are imported lazily by the interpreter on first use. Resolving them
# here means that analysing a file never triggers an import of any kind, which
# is what lets the test suite assert exactly that with an audit hook.
for _codec in ("utf-8", "latin-1", "ascii", "raw-unicode-escape"):
    codecs.lookup(_codec)


class DecodeError(Exception):
    """The stream cannot be decoded any further at ``pos``."""

    def __init__(self, pos: int, reason: str) -> None:
        super().__init__(f"{reason} at offset {pos}")
        self.pos = pos
        self.reason = reason


@dataclass(frozen=True, slots=True)
class BlobArg:
    """Placeholder for a large binary argument that was skipped, not copied."""

    size: int
    kind: str


Arg = Union[None, bool, int, float, str, bytes, bytearray, tuple[str, str], BlobArg]


@dataclass(frozen=True, slots=True)
class Op:
    name: str
    arg: Arg
    pos: int
    end: int


# Argument kinds.
_NONE: Final = 0
_LINE_INT: Final = 1
_LINE_LONG: Final = 2
_LINE_FLOAT: Final = 3
_LINE_STRING: Final = 4
_LINE_UNICODE: Final = 5
_LINE_RAW: Final = 6
_TWO_LINES: Final = 7
_INT4: Final = 8
_UINT1: Final = 9
_UINT2: Final = 10
_UINT4: Final = 11
_UINT8: Final = 12
_FLOAT8: Final = 13
_LONG1: Final = 14
_LONG4: Final = 15
_BYTES1: Final = 16
_BYTES4: Final = 17
_BYTES8: Final = 18
_STRING1: Final = 19
_STRING4: Final = 20
_UNICODE1: Final = 21
_UNICODE4: Final = 22
_UNICODE8: Final = 23
_BYTEARRAY8: Final = 24
_LINE_DECIMAL: Final = 25

OPCODES: Final[dict[int, tuple[str, int]]] = {
    0x28: ("MARK", _NONE),
    0x2E: ("STOP", _NONE),
    0x30: ("POP", _NONE),
    0x31: ("POP_MARK", _NONE),
    0x32: ("DUP", _NONE),
    0x46: ("FLOAT", _LINE_FLOAT),
    0x49: ("INT", _LINE_INT),
    0x4A: ("BININT", _INT4),
    0x4B: ("BININT1", _UINT1),
    0x4C: ("LONG", _LINE_LONG),
    0x4D: ("BININT2", _UINT2),
    0x4E: ("NONE", _NONE),
    0x50: ("PERSID", _LINE_RAW),
    0x51: ("BINPERSID", _NONE),
    0x52: ("REDUCE", _NONE),
    0x53: ("STRING", _LINE_STRING),
    0x54: ("BINSTRING", _STRING4),
    0x55: ("SHORT_BINSTRING", _STRING1),
    0x56: ("UNICODE", _LINE_UNICODE),
    0x58: ("BINUNICODE", _UNICODE4),
    0x61: ("APPEND", _NONE),
    0x62: ("BUILD", _NONE),
    0x63: ("GLOBAL", _TWO_LINES),
    0x64: ("DICT", _NONE),
    0x7D: ("EMPTY_DICT", _NONE),
    0x65: ("APPENDS", _NONE),
    0x67: ("GET", _LINE_DECIMAL),
    0x68: ("BINGET", _UINT1),
    0x69: ("INST", _TWO_LINES),
    0x6A: ("LONG_BINGET", _UINT4),
    0x6C: ("LIST", _NONE),
    0x5D: ("EMPTY_LIST", _NONE),
    0x6F: ("OBJ", _NONE),
    0x70: ("PUT", _LINE_DECIMAL),
    0x71: ("BINPUT", _UINT1),
    0x72: ("LONG_BINPUT", _UINT4),
    0x73: ("SETITEM", _NONE),
    0x74: ("TUPLE", _NONE),
    0x29: ("EMPTY_TUPLE", _NONE),
    0x75: ("SETITEMS", _NONE),
    0x47: ("BINFLOAT", _FLOAT8),
    # Protocol 2
    0x80: ("PROTO", _UINT1),
    0x81: ("NEWOBJ", _NONE),
    0x82: ("EXT1", _UINT1),
    0x83: ("EXT2", _UINT2),
    0x84: ("EXT4", _INT4),
    0x85: ("TUPLE1", _NONE),
    0x86: ("TUPLE2", _NONE),
    0x87: ("TUPLE3", _NONE),
    0x88: ("NEWTRUE", _NONE),
    0x89: ("NEWFALSE", _NONE),
    0x8A: ("LONG1", _LONG1),
    0x8B: ("LONG4", _LONG4),
    # Protocol 3
    0x42: ("BINBYTES", _BYTES4),
    0x43: ("SHORT_BINBYTES", _BYTES1),
    # Protocol 4
    0x8C: ("SHORT_BINUNICODE", _UNICODE1),
    0x8D: ("BINUNICODE8", _UNICODE8),
    0x8E: ("BINBYTES8", _BYTES8),
    0x8F: ("EMPTY_SET", _NONE),
    0x90: ("ADDITEMS", _NONE),
    0x91: ("FROZENSET", _NONE),
    0x92: ("NEWOBJ_EX", _NONE),
    0x93: ("STACK_GLOBAL", _NONE),
    0x94: ("MEMOIZE", _NONE),
    0x95: ("FRAME", _UINT8),
    # Protocol 5
    0x96: ("BYTEARRAY8", _BYTEARRAY8),
    0x97: ("NEXT_BUFFER", _NONE),
    0x98: ("READONLY_BUFFER", _NONE),
}

_SIZED: Final[dict[int, int]] = {
    _BYTES1: 1,
    _BYTES4: 4,
    _BYTES8: 8,
    _STRING1: 1,
    _STRING4: 4,
    _UNICODE1: 1,
    _UNICODE4: 4,
    _UNICODE8: 8,
    _BYTEARRAY8: 8,
}


def _take(buf: Buffer, pos: int, n: int, start: int) -> bytes:
    end = pos + n
    if n < 0 or end > len(buf):
        raise DecodeError(start, "truncated stream")
    return buf[pos:end]


def _line(buf: Buffer, pos: int, start: int) -> tuple[bytes, int]:
    nl = buf.find(b"\n", pos)
    if nl < 0:
        raise DecodeError(start, "truncated stream (unterminated text argument)")
    return buf[pos:nl], nl + 1


def _text_int(line: bytes, start: int) -> int:
    try:
        return int(line.decode("ascii"), 0)
    except (ValueError, UnicodeDecodeError):
        raise DecodeError(start, "invalid integer literal") from None


def read_op(buf: Buffer, pos: int) -> Op:
    """Decode the opcode at ``pos``. Raises :class:`DecodeError` when a loader would."""
    if pos >= len(buf):
        raise DecodeError(pos, "truncated stream (no STOP opcode)")
    code = buf[pos]
    entry = OPCODES.get(code)
    if entry is None:
        raise DecodeError(pos, f"invalid opcode 0x{code:02x}")
    name, kind = entry
    p = pos + 1
    arg: Arg = None

    if kind == _NONE:
        return Op(name, None, pos, p)

    if kind == _UINT1:
        arg = _take(buf, p, 1, pos)[0]
        p += 1
    elif kind == _UINT2:
        arg = struct.unpack("<H", _take(buf, p, 2, pos))[0]
        p += 2
    elif kind == _INT4:
        arg = struct.unpack("<i", _take(buf, p, 4, pos))[0]
        p += 4
    elif kind == _UINT4:
        arg = struct.unpack("<I", _take(buf, p, 4, pos))[0]
        p += 4
    elif kind == _UINT8:
        arg = struct.unpack("<Q", _take(buf, p, 8, pos))[0]
        p += 8
    elif kind == _FLOAT8:
        arg = struct.unpack(">d", _take(buf, p, 8, pos))[0]
        p += 8
    elif kind in (_LONG1, _LONG4):
        if kind == _LONG1:
            n = _take(buf, p, 1, pos)[0]
            p += 1
        else:
            n = struct.unpack("<i", _take(buf, p, 4, pos))[0]
            p += 4
            if n < 0:
                raise DecodeError(pos, "LONG4 with negative length")
        if p + n > len(buf):
            raise DecodeError(pos, "truncated stream")
        if n > BLOB_THRESHOLD:
            arg = BlobArg(n, "int")
        else:
            arg = int.from_bytes(buf[p : p + n], "little", signed=True)
        p += n
    elif kind in _SIZED:
        width = _SIZED[kind]
        raw_n = _take(buf, p, width, pos)
        p += width
        if kind == _STRING4:
            n = struct.unpack("<i", raw_n)[0]
            if n < 0:
                raise DecodeError(pos, "BINSTRING with negative length")
        else:
            n = int.from_bytes(raw_n, "little")
        if p + n > len(buf):
            raise DecodeError(pos, "truncated stream")
        if n > BLOB_THRESHOLD:
            arg = BlobArg(n, "bytes" if kind in (_BYTES1, _BYTES4, _BYTES8) else "data")
        else:
            data = buf[p : p + n]
            if kind in (_UNICODE1, _UNICODE4, _UNICODE8):
                try:
                    arg = data.decode("utf-8", "surrogatepass")
                except UnicodeDecodeError:
                    raise DecodeError(pos, "invalid UTF-8 in string argument") from None
            elif kind in (_STRING1, _STRING4):
                # Python 2 str. Loaders decode it with a caller-chosen encoding;
                # latin-1 keeps every byte visible without failing.
                arg = data.decode("latin-1")
            elif kind == _BYTEARRAY8:
                arg = bytearray(data)
            else:
                arg = data
        p += n
    elif kind == _TWO_LINES:
        first, p = _line(buf, p, pos)
        second, p = _line(buf, p, pos)
        if len(first) > MAX_NAME_LINE or len(second) > MAX_NAME_LINE:
            raise DecodeError(pos, "implausibly long global name")
        try:
            arg = (first.decode("utf-8"), second.decode("utf-8"))
        except UnicodeDecodeError:
            raise DecodeError(pos, "global name is not valid UTF-8") from None
    else:
        line, p = _line(buf, p, pos)
        if kind == _LINE_INT:
            if line == b"00":
                arg = False
            elif line == b"01":
                arg = True
            else:
                arg = _text_int(line, pos)
        elif kind == _LINE_LONG:
            arg = _text_int(line[:-1] if line.endswith(b"L") else line, pos)
        elif kind == _LINE_DECIMAL:
            try:
                arg = int(line)
            except ValueError:
                raise DecodeError(pos, "invalid memo index") from None
        elif kind == _LINE_FLOAT:
            try:
                arg = float(line)
            except ValueError:
                raise DecodeError(pos, "invalid float literal") from None
        elif kind == _LINE_STRING:
            if len(line) < 2 or line[:1] != line[-1:] or line[:1] not in (b"'", b'"'):
                raise DecodeError(pos, "STRING argument is not quoted")
            if len(line) > BLOB_THRESHOLD:
                arg = BlobArg(len(line), "data")
            else:
                try:
                    with warnings.catch_warnings():
                        # Unknown escapes are kept verbatim, as the unpickler does.
                        warnings.simplefilter("ignore")
                        arg = codecs.escape_decode(line[1:-1])[0].decode("latin-1")
                except ValueError:
                    raise DecodeError(pos, "invalid escape in STRING argument") from None
        elif kind == _LINE_UNICODE:
            if len(line) > BLOB_THRESHOLD:
                arg = BlobArg(len(line), "data")
            else:
                try:
                    arg = line.decode("raw-unicode-escape")
                except UnicodeDecodeError:
                    raise DecodeError(pos, "invalid escape in UNICODE argument") from None
        else:  # _LINE_RAW (PERSID)
            if len(line) > MAX_NAME_LINE:
                raise DecodeError(pos, "implausibly long persistent id")
            arg = line.decode("latin-1")

    return Op(name, arg, pos, p)
