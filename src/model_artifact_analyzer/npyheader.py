"""Reader for the ``.npy`` header.

The header is a Python dict literal. NumPy parses it with ``ast.literal_eval``;
this module uses a small recursive-descent parser instead, so that analysing a
file never reaches the Python compiler.
"""

from __future__ import annotations

import re
import struct
from typing import Final, Union

from .opcodes import Buffer

Literal = Union[None, bool, int, str, tuple["Literal", ...], list["Literal"], dict[str, "Literal"]]

_MAX_HEADER: Final = 1 << 16
_MAX_DEPTH: Final = 32
_NUMERIC: Final = re.compile(r"^[<>|=]?(?:[biufc]\d{1,2}|[SUVa]\d+|[mM]8(?:\[[^\]]{0,16}\])?|\?)$")


class HeaderError(Exception):
    pass


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def _skip(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def _peek(self) -> str:
        self._skip()
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def _expect(self, char: str) -> None:
        if self._peek() != char:
            raise HeaderError(f"expected {char!r} at column {self.pos}")
        self.pos += 1

    def parse(self) -> Literal:
        value = self._value(0)
        if self._peek():
            raise HeaderError("trailing text after the header literal")
        return value

    def _value(self, depth: int) -> Literal:
        if depth > _MAX_DEPTH:
            raise HeaderError("header nested too deeply")
        char = self._peek()
        if char in ("'", '"'):
            return self._string()
        if char == "{":
            return self._dict(depth)
        if char == "(":
            return tuple(self._items(")", depth))
        if char == "[":
            return self._items("]", depth)
        match = re.compile(r"True|False|None|-?\d+").match(self.text, self.pos)
        if match is None:
            raise HeaderError(f"unsupported literal at column {self.pos}")
        self.pos = match.end()
        word = match.group()
        if word == "True":
            return True
        if word == "False":
            return False
        if word == "None":
            return None
        return int(word)

    def _string(self) -> str:
        quote = self.text[self.pos]
        end = self.text.find(quote, self.pos + 1)
        if end < 0:
            raise HeaderError("unterminated string")
        body = self.text[self.pos + 1 : end]
        if "\\" in body:
            raise HeaderError("escape sequences are not supported")
        self.pos = end + 1
        return body

    def _items(self, close: str, depth: int) -> list[Literal]:
        self.pos += 1
        items: list[Literal] = []
        while self._peek() != close:
            items.append(self._value(depth + 1))
            if self._peek() == ",":
                self.pos += 1
            elif self._peek() != close:
                raise HeaderError(f"expected ',' or {close!r} at column {self.pos}")
        self.pos += 1
        return items

    def _dict(self, depth: int) -> dict[str, Literal]:
        self.pos += 1
        out: dict[str, Literal] = {}
        while self._peek() != "}":
            if self._peek() not in ("'", '"'):
                raise HeaderError("dictionary key is not a string")
            key = self._string()
            self._expect(":")
            out[key] = self._value(depth + 1)
            if self._peek() == ",":
                self.pos += 1
            elif self._peek() != "}":
                raise HeaderError(f"expected ',' or '}}' at column {self.pos}")
        self.pos += 1
        return out


def parse_header(buf: Buffer) -> tuple[Literal, int]:
    """Return the ``descr`` entry and the offset of the data section."""
    if len(buf) < 10:
        raise HeaderError("file too short")
    major = buf[6]
    if major == 1:
        (length,) = struct.unpack("<H", buf[8:10])
        start = 10
    elif major in (2, 3):
        if len(buf) < 12:
            raise HeaderError("file too short")
        (length,) = struct.unpack("<I", buf[8:12])
        start = 12
    else:
        raise HeaderError(f"unknown format version {major}")
    if length > _MAX_HEADER:
        raise HeaderError(f"header of {length} bytes exceeds the {_MAX_HEADER} byte limit")
    if start + length > len(buf):
        raise HeaderError("header extends past the end of the file")
    raw = bytes(buf[start : start + length])
    try:
        text = raw.decode("utf-8" if major == 3 else "latin-1")
    except UnicodeDecodeError:
        raise HeaderError("header is not valid text") from None
    literal = _Parser(text).parse()
    if not isinstance(literal, dict) or "descr" not in literal:
        raise HeaderError("header has no 'descr' entry")
    return literal["descr"], start + length


def describes_objects(descr: Literal, depth: int = 0) -> bool:
    """True unless ``descr`` is provably a plain numeric, string or void dtype.

    Anything unrecognised counts as an object dtype: NumPy accepts many
    spellings (``'O'``, ``'|O8'``, ``'object'``), and it unpickles the data
    section whenever the resulting dtype holds objects.
    """
    if depth > _MAX_DEPTH:
        return True
    if isinstance(descr, str):
        return _NUMERIC.match(descr) is None
    if isinstance(descr, tuple):
        # (base dtype, shape)
        return not descr or describes_objects(descr[0], depth + 1)
    if isinstance(descr, list):
        for item in descr:
            # (name, dtype) or (name, dtype, shape)
            if not isinstance(item, tuple) or len(item) < 2:
                return True
            if describes_objects(item[1], depth + 1):
                return True
        return False
    return True
