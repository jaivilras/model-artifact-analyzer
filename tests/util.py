"""Shared helpers for the test suite. Standard library only."""

from __future__ import annotations

import struct
from collections.abc import Callable

from evaluation.corpus import asm as a
from evaluation.corpus.sample import SHELL
from model_artifact_analyzer import Analyzer, Report
from model_artifact_analyzer.values import Blob, Const, Global, Instance, Map, Seq, Value

_BUILTIN_CALLS: dict[str, Callable[..., object]] = {
    "builtins.bytes": bytes,
    "builtins.bytearray": bytearray,
    "builtins.set": set,
    "builtins.frozenset": frozenset,
}

PAYLOAD_CALL = a.call(a.glob("os", "system"), a.uni(SHELL))
PAYLOAD = a.proto(2) + PAYLOAD_CALL + a.STOP


def analyze(data: bytes, **kwargs: object) -> Report:
    return Analyzer(**kwargs).analyze_bytes(data, "sample")  # type: ignore[arg-type]


def rules(report: Report) -> set[str]:
    return {f.rule for f in report.findings}


def concretize(value: Value | None) -> object:
    """Turn a fully concrete abstract value back into the Python object it denotes."""
    if isinstance(value, Const):
        return value.value
    if isinstance(value, Seq):
        items = [concretize(item) for item in value.items]
        if value.kind == "list":
            return items
        if value.kind == "tuple":
            return tuple(items)
        if value.kind == "set":
            return set(items)
        return frozenset(items)
    if isinstance(value, Map):
        return {concretize(k): concretize(v) for k, v in value.items}
    if isinstance(value, Instance) and isinstance(value.callee, Global):
        # Below protocol 4 some builtin containers are pickled as constructor calls.
        build = _BUILTIN_CALLS[value.callee.path]
        assert isinstance(value.args, Seq)
        return build(*(concretize(item) for item in value.args.items))
    assert not isinstance(value, Blob)
    raise AssertionError(f"not concrete: {value!r}")


def npy(descr: str, data: bytes, shape: str = "(1,)") -> bytes:
    header = f"{{'descr': {descr}, 'fortran_order': False, 'shape': {shape}, }}"
    header = header + " " * (63 - (10 + len(header)) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin-1") + data
