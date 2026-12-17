"""Format detection and the per-format analysis drivers.

Detection is by content, never by file name. Loaders dispatch on magic bytes
(``torch.load`` and ``numpy.load`` both fall back to plain unpickling when the
magic is absent), so a pickle renamed to ``.npy`` or ``.pt`` is analysed as the
pickle it is.
"""

from __future__ import annotations

import mmap
import os
import re
from dataclasses import dataclass
from typing import Final

from .containers import (
    ContainerError,
    TooLarge,
    decompress,
    sniff_compression,
    zip_entries,
    zip_read,
)
from .findings import Collector, Finding, Report, Severity, verdict_for
from .interp import DEFAULT_MAX_OPS, Interpreter
from .npyheader import HeaderError, describes_objects, parse_header
from .opcodes import Buffer
from .policy import Policy
from .values import Const, Instance, Map, Seq, Value

TORCH_LEGACY_MAGIC: Final = 0x1950A86A20F9469CFC6C
NPY_MAGIC: Final = b"\x93NUMPY"
JOBLIB_WRAPPER: Final = "joblib.numpy_pickle.NumpyArrayWrapper"

_PICKLE_SUFFIXES: Final = (
    ".pkl",
    ".pickle",
    ".pck",
    ".pk",
    ".p",
    ".npy",
    ".npz",
    ".joblib",
    ".pt",
    ".pth",
    ".bin",
    ".ckpt",
    ".zip",
)
_TORCH_STORAGE: Final = re.compile(r"(^|/)data/\d+$")
_DTYPE_STR: Final = re.compile(r"^[<>|=]?([A-Za-z])(\d+)$")

#: Extensions a recursive directory scan picks up in addition to magic bytes.
ARTIFACT_SUFFIXES: Final = (*_PICKLE_SUFFIXES, ".dat", ".model", ".sav", ".gz", ".z", ".bz2", ".xz")


@dataclass(frozen=True, slots=True)
class Limits:
    max_ops: int = DEFAULT_MAX_OPS
    max_decompressed: int = 1 << 30
    max_depth: int = 4
    max_streams: int = 64


class _Run:
    """State of one artifact analysis."""

    def __init__(self) -> None:
        self.collectors: list[Collector] = []

    def collector(self, location: str) -> Collector:
        col = Collector(location)
        self.collectors.append(col)
        return col


def _lookup(state: Value, key: str) -> Value | None:
    if isinstance(state, Map):
        for k, v in state.items:
            if isinstance(k, Const) and k.value == key:
                return v
    return None


def _array_layout(state: Value) -> tuple[int, int, bool, int | None] | None:
    """Element count, item size, object flag and alignment of a joblib array."""
    shape = _lookup(state, "shape")
    dtype = _lookup(state, "dtype")
    if not (isinstance(shape, Seq) and isinstance(dtype, Instance)):
        return None
    count = 1
    for dim in shape.items:
        if not (isinstance(dim, Const) and isinstance(dim.value, int) and dim.value >= 0):
            return None
        count *= dim.value
    if dtype.cls != "numpy.dtype" or not isinstance(dtype.args, Seq) or not dtype.args.items:
        return None
    first = dtype.args.items[0]
    if not (isinstance(first, Const) and isinstance(first.value, str)):
        return None
    match = _DTYPE_STR.match(first.value)
    if match is None:
        return None
    kind, width = match.group(1), int(match.group(2))
    if kind not in "biufcmMOSUV?":
        return None
    itemsize = width * 4 if kind == "U" else width
    has_object = kind == "O"
    if kind == "V":
        # Structured dtype: the reference-count flag lives in the pickled state.
        flags = None
        if isinstance(dtype.state, Seq) and len(dtype.state.items) >= 8:
            candidate = dtype.state.items[7]
            if isinstance(candidate, Const) and isinstance(candidate.value, int):
                flags = candidate.value
        if flags is None:
            return None
        has_object = bool(flags & 0x01)
    alignment: int | None = None
    align = _lookup(state, "numpy_array_alignment_bytes")
    if align is not None:
        if not isinstance(align, Const):
            return None
        if align.value is not None:
            if not isinstance(align.value, int) or not 0 < align.value < 256:
                return None
            alignment = align.value
    return count, itemsize, has_object, alignment


class Analyzer:
    """Static analyzer for model artifacts. Never imports or deserializes them."""

    def __init__(self, policy: Policy | None = None, limits: Limits | None = None) -> None:
        self.policy = policy or Policy()
        self.limits = limits or Limits()

    # ----------------------------------------------------------- public API

    def analyze_path(self, path: str | os.PathLike[str], display: str | None = None) -> Report:
        shown = display if display is not None else os.fspath(path)
        with open(path, "rb") as handle:
            if os.fstat(handle.fileno()).st_size == 0:
                return self.analyze_bytes(b"", shown)
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
                return self.analyze_bytes(view, shown)

    def analyze_bytes(self, data: Buffer, name: str = "<bytes>") -> Report:
        run = _Run()
        fmt = self._analyze(run, data, "", 0)
        findings: list[Finding] = []
        notes: list[str] = []
        allowed: dict[str, int] = {}
        streams = opcodes = 0
        for col in run.collectors:
            findings.extend(col.findings)
            for note in col.notes:
                text = f"{col.location}: {note}" if col.location else note
                if text not in notes:
                    notes.append(text)
            for callee, count in col.allowed_calls.items():
                allowed[callee] = allowed.get(callee, 0) + count
            streams += col.streams
            opcodes += col.opcodes
        findings.sort(key=lambda f: -f.severity)
        return Report(name, fmt, verdict_for(findings), findings, notes, allowed, streams, opcodes)

    # ------------------------------------------------------------- dispatch

    def _analyze(self, run: _Run, buf: Buffer, location: str, depth: int) -> str:
        if depth > self.limits.max_depth:
            run.collector(location).add(
                "limit-exceeded",
                Severity.SUSPICIOUS,
                f"nesting deeper than {self.limits.max_depth} levels was not analysed",
            )
            return "nested"
        head = bytes(buf[:8])
        if head[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
            return self._zip(run, buf, location, depth)
        if head[:6] == NPY_MAGIC:
            return self._npy(run, buf, location, depth)
        if head[:6] == b"7z\xbc\xaf\x27\x1c":
            return self._unsupported(run, location, "7z archive", "7z")
        if head[:2] == b"ZF":
            return self._unsupported(run, location, "legacy joblib zfile", "joblib-zfile")
        if len(buf) > 262 and bytes(buf[257:262]) == b"ustar":
            return self._unsupported(run, location, "tar archive", "tar")
        wrapper = sniff_compression(buf)
        if wrapper is not None:
            col = run.collector(location)
            try:
                inner = decompress(buf, wrapper, self.limits.max_decompressed)
            except TooLarge as exc:
                col.add("limit-exceeded", Severity.SUSPICIOUS, f"{exc}; content not analysed")
                return wrapper
            except ContainerError as exc:
                if wrapper != "bz2" and wrapper != "lzma":
                    col.add("malformed-container", Severity.SUSPICIOUS, str(exc))
                    return wrapper
                # "BZh" and "]\x00\x00" are also valid pickle prefixes.
            else:
                sub = f"{location}!{wrapper}" if location else f"!{wrapper}"
                return f"{wrapper}+{self._analyze(run, inner, sub, depth + 1)}"
        return self._pickle(run, buf, location, 0, depth)

    def _unsupported(self, run: _Run, location: str, what: str, fmt: str) -> str:
        run.collector(location).add(
            "unsupported-format",
            Severity.SUSPICIOUS,
            f"{what}: this analyzer does not unpack it, so its content was not analysed",
        )
        return fmt

    # --------------------------------------------------------------- pickle

    def _pickle(self, run: _Run, buf: Buffer, location: str, start: int, depth: int) -> str:
        col = run.collector(location)
        seen_joblib = False
        budget = [self.limits.max_ops]

        def nested(data: bytes, why: str) -> bool:
            sub = f"{location}!{why}" if location else f"!{why}"
            self._analyze(run, data, sub, depth + 1)
            return True

        def interpret(
            at: int, sink: Collector, level: int
        ) -> tuple[bool, int, Value | None, str | None]:
            def on_build(inst: Instance, state: Value, end: int) -> int | None:
                nonlocal seen_joblib
                if inst.cls != JOBLIB_WRAPPER:
                    return None
                seen_joblib = True
                layout = _array_layout(state)
                if layout is None:
                    sink.add(
                        "unresolved-layout",
                        Severity.SUSPICIOUS,
                        "cannot determine the size of the joblib array stored inline after "
                        f"offset {end}; the rest of the file was not analysed",
                        offset=end,
                    )
                    return len(buf)
                count, itemsize, has_object, alignment = layout
                if has_object:
                    if level >= self.limits.max_depth:
                        sink.add(
                            "limit-exceeded",
                            Severity.SUSPICIOUS,
                            "object arrays nested too deeply; the rest of the file was not analysed",
                            offset=end,
                        )
                        return len(buf)
                    done, after, _, err = interpret(end, sink, level + 1)
                    if not done:
                        sink.add(
                            "malformed-stream",
                            Severity.SUSPICIOUS,
                            f"pickle of the object array embedded at offset {end} cannot be "
                            f"decoded past offset {after}: {err}",
                            offset=after,
                        )
                        return len(buf)
                    return after
                pos = end
                if alignment is not None:
                    if pos >= len(buf):
                        return len(buf)
                    pos += 1 + buf[pos]
                return pos + count * itemsize

            machine = Interpreter(
                buf,
                self.policy,
                sink,
                start=at,
                max_ops=max(budget[0], 0),
                on_build=on_build,
                nested=nested,
            )
            res = machine.run()
            budget[0] -= res.ops
            return res.complete, res.end, res.result, res.error

        complete, end, result, error = interpret(start, col, 0)
        if not complete:
            col.add(
                "malformed-stream",
                Severity.SUSPICIOUS,
                f"stream cannot be decoded past offset {end}: {error}. Anything reported before "
                "that offset would already have run in a loader",
                offset=end,
            )
            return "joblib" if seen_joblib else "pickle"

        if isinstance(result, Const) and result.value == TORCH_LEGACY_MAGIC:
            names = ("protocol version", "system info", "object graph", "storage keys")
            for label in names:
                complete, end, _, error = interpret(end, col, 0)
                if not complete:
                    col.add(
                        "malformed-stream",
                        Severity.SUSPICIOUS,
                        f"legacy PyTorch file: the {label} pickle cannot be decoded past offset "
                        f"{end}: {error}",
                        offset=end,
                    )
                    break
            else:
                if end < len(buf):
                    col.note(f"{len(buf) - end} bytes of raw tensor storage follow the pickles")
            return "pytorch-legacy"

        extra = 0
        while end < len(buf) and extra < self.limits.max_streams:
            trial = Collector(
                f"{location}#stream{extra + 2}" if location else f"#stream{extra + 2}"
            )
            done, after, _, _ = interpret(end, trial, 0)
            if trial.findings and (done or after > end):
                run.collectors.append(trial)
            if not done:
                col.note(
                    f"{len(buf) - end} bytes after the last complete pickle are not a pickle "
                    "stream; a single load call does not read them"
                )
                break
            col.streams += trial.streams
            col.opcodes += trial.opcodes
            extra += 1
            end = after
        if extra:
            col.note(f"{extra} additional pickle stream(s) follow the first one and were analysed")
        return "joblib" if seen_joblib else "pickle"

    # ---------------------------------------------------------------- numpy

    def _npy(self, run: _Run, buf: Buffer, location: str, depth: int) -> str:
        col = run.collector(location)
        try:
            descr, offset = parse_header(buf)
        except HeaderError as exc:
            col.add("malformed-container", Severity.SUSPICIOUS, f"NumPy header: {exc}")
            return "numpy-npy"
        if not describes_objects(descr):
            col.note("numeric array: raw data only, no pickle inside")
            return "numpy-npy"
        col.note("object array: the data section is a pickle")
        self._pickle(run, buf, location, offset, depth)
        return "numpy-npy-object"

    # ------------------------------------------------------------------ zip

    def _zip(self, run: _Run, buf: Buffer, location: str, depth: int) -> str:
        col = run.collector(location)
        try:
            entries = zip_entries(buf)
        except ContainerError as exc:
            col.add("malformed-container", Severity.SUSPICIOUS, f"ZIP archive: {exc}")
            return "zip"
        names = [e.name for e in entries]
        is_torch = any(n == "data.pkl" or n.endswith("/data.pkl") for n in names)
        analysed: list[str] = []
        skipped = 0
        for entry in entries:
            name = entry.name
            if name.endswith("/"):
                continue
            if is_torch and _TORCH_STORAGE.search(name):
                skipped += 1
                continue
            lowered = name.lower()
            wanted = lowered.endswith(_PICKLE_SUFFIXES)
            if not wanted and entry.size > (1 << 26):
                skipped += 1
                continue
            try:
                data = zip_read(buf, entry, self.limits.max_decompressed)
            except TooLarge as exc:
                col.add("limit-exceeded", Severity.SUSPICIOUS, f"{exc}; content not analysed")
                continue
            except ContainerError as exc:
                col.add("malformed-container", Severity.SUSPICIOUS, f"ZIP archive: {exc}")
                continue
            if not wanted:
                wanted = (
                    data[:4] == b"PK\x03\x04"
                    or data[:6] == NPY_MAGIC
                    or (len(data) > 2 and data[0] == 0x80 and data[1] <= 5 and data[-1:] == b".")
                )
            if not wanted:
                skipped += 1
                if lowered.endswith(".py") and "code/" in lowered:
                    col.note(
                        "archive carries TorchScript source (code/*.py); TorchScript programs "
                        "are outside the scope of this analysis"
                    )
                continue
            sub = f"{location}:{name}" if location else name
            analysed.append(self._analyze(run, data, sub, depth + 1))
        if skipped:
            col.note(f"{skipped} member(s) hold raw data or metadata and were not parsed")
        if not analysed:
            col.note("archive contains no pickle-based member")
        if is_torch:
            return "pytorch-zip"
        if analysed and all(fmt.startswith("numpy-npy") for fmt in analysed):
            return "numpy-npz"
        return "zip"
