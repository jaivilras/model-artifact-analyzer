"""Tiny pickle assembler used to hand-build samples opcode by opcode.

The standard pickler only ever emits one shape of stream. Evasion samples need
shapes it never produces, so they are assembled directly from opcodes.
"""

from __future__ import annotations

import struct

MARK = b"("
STOP = b"."
POP = b"0"
DUP = b"2"
REDUCE = b"R"
BUILD = b"b"
OBJ = b"o"
NEWOBJ = b"\x81"
TUPLE = b"t"
EMPTY_TUPLE = b")"
TUPLE1 = b"\x85"
TUPLE2 = b"\x86"
EMPTY_DICT = b"}"
EMPTY_LIST = b"]"
APPEND = b"a"
SETITEM = b"s"
NONE = b"N"
STACK_GLOBAL = b"\x93"
MEMOIZE = b"\x94"


def proto(version: int) -> bytes:
    return b"\x80" + bytes([version])


def glob(module: str, name: str) -> bytes:
    """GLOBAL: text opcode available in every protocol."""
    return b"c" + module.encode() + b"\n" + name.encode() + b"\n"


def inst(module: str, name: str) -> bytes:
    return b"i" + module.encode() + b"\n" + name.encode() + b"\n"


def uni(text: str) -> bytes:
    """BINUNICODE."""
    raw = text.encode("utf-8")
    return b"X" + struct.pack("<I", len(raw)) + raw


def short_uni(text: str) -> bytes:
    """SHORT_BINUNICODE (protocol 4)."""
    raw = text.encode("utf-8")
    return b"\x8c" + bytes([len(raw)]) + raw


def text_str(text: str) -> bytes:
    """STRING (protocol 0). ``text`` must not contain quotes or backslashes."""
    assert "'" not in text and "\\" not in text
    return b"S'" + text.encode("ascii") + b"'\n"


def raw_str(escaped: str) -> bytes:
    """STRING with a caller-supplied, already escaped body."""
    return b"S'" + escaped.encode("ascii") + b"'\n"


def raw_unicode(escaped: str) -> bytes:
    """UNICODE (protocol 0) with a raw-unicode-escape body."""
    return b"V" + escaped.encode("ascii") + b"\n"


def binbytes(data: bytes) -> bytes:
    return b"B" + struct.pack("<I", len(data)) + data


def binint(value: int) -> bytes:
    return b"J" + struct.pack("<i", value)


def binput(index: int) -> bytes:
    return b"q" + bytes([index])


def binget(index: int) -> bytes:
    return b"h" + bytes([index])


def frame(length: int) -> bytes:
    return b"\x95" + struct.pack("<Q", length)


def stack_global(module: str, name: str) -> bytes:
    return short_uni(module) + short_uni(name) + STACK_GLOBAL


def tup(*items: bytes) -> bytes:
    return MARK + b"".join(items) + TUPLE


def lst(*items: bytes) -> bytes:
    return MARK + b"".join(items) + b"l"


def call(func: bytes, *args: bytes) -> bytes:
    """Push ``func``, push an argument tuple, REDUCE."""
    return func + tup(*args) + REDUCE
