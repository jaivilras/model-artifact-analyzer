"""Container formats: where the pickle is, and what is not a pickle."""

from __future__ import annotations

import bz2
import gzip
import io
import lzma
import struct
import zipfile
import zlib

import pytest

from evaluation.corpus import asm as a
from evaluation.corpus.sample import SHELL
from model_artifact_analyzer import Analyzer, Limits, Verdict
from model_artifact_analyzer.analyzer import TORCH_LEGACY_MAGIC
from tests.util import PAYLOAD, PAYLOAD_CALL, analyze, npy, rules

BENIGN = b"\x80\x04]\x94(K\x01K\x02e."


def _zip(members: dict[str, bytes], compression: int = zipfile.ZIP_STORED) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return out.getvalue()


def _torch_zip(pkl: bytes, **kwargs: int) -> bytes:
    return _zip(
        {"archive/data.pkl": pkl, "archive/data/0": PAYLOAD * 3, "archive/version": b"3\n"},
        **kwargs,
    )


# ------------------------------------------------------------------- zip


def test_pytorch_archive_is_located_and_reported() -> None:
    report = analyze(_torch_zip(PAYLOAD))
    assert (report.format, report.verdict) == ("pytorch-zip", Verdict.UNSAFE)
    assert report.findings[0].location == "archive/data.pkl"


def test_tensor_storage_is_not_parsed_as_pickle() -> None:
    """data/0 holds bytes that happen to be a malicious pickle: torch never unpickles it."""
    report = analyze(_torch_zip(BENIGN))
    assert report.verdict is Verdict.SAFE
    assert any("raw data or metadata" in note for note in report.notes)


def test_deflated_members_are_inflated() -> None:
    assert analyze(_torch_zip(PAYLOAD, compression=zipfile.ZIP_DEFLATED)).verdict is Verdict.UNSAFE


def _zero_crc(data: bytes) -> bytes:
    buf = bytearray(data)
    for magic, offset, step in ((b"PK\x03\x04", 14, 30), (b"PK\x01\x02", 16, 46)):
        pos = buf.find(magic)
        while pos >= 0:
            struct.pack_into("<I", buf, pos + offset, 0)
            pos = buf.find(magic, pos + step)
    return bytes(buf)


def test_zeroed_crc_does_not_hide_the_payload() -> None:
    tampered = _zero_crc(_torch_zip(PAYLOAD))
    with pytest.raises(zipfile.BadZipFile), zipfile.ZipFile(io.BytesIO(tampered)) as strict:
        strict.read("archive/data.pkl")
    assert analyze(tampered).verdict is Verdict.UNSAFE


def test_local_header_name_mismatch_does_not_hide_the_payload() -> None:
    tampered = bytearray(_torch_zip(PAYLOAD))
    pos = tampered.find(b"archive/data.pkl")
    tampered[pos : pos + 16] = b"archive/data.bin"
    with pytest.raises(zipfile.BadZipFile), zipfile.ZipFile(io.BytesIO(bytes(tampered))) as strict:
        strict.read("archive/data.pkl")
    report = analyze(bytes(tampered))
    assert report.verdict is Verdict.UNSAFE and report.findings[0].location == "archive/data.pkl"


def test_encrypted_flag_bit_does_not_hide_the_payload() -> None:
    tampered = bytearray(_torch_zip(PAYLOAD))
    pos = tampered.find(b"PK\x03\x04")
    while pos >= 0:
        tampered[pos + 6] |= 0x01
        pos = tampered.find(b"PK\x03\x04", pos + 30)
    assert analyze(bytes(tampered)).verdict is Verdict.UNSAFE


def test_pickle_member_without_a_pickle_extension_is_sniffed() -> None:
    report = analyze(_zip({"model/weights.dat": PAYLOAD}))
    assert report.verdict is Verdict.UNSAFE and report.findings[0].location == "model/weights.dat"


def test_nested_archive_is_followed() -> None:
    report = analyze(_zip({"inner.zip": _torch_zip(PAYLOAD)}))
    assert report.verdict is Verdict.UNSAFE
    assert report.findings[0].location == "inner.zip:archive/data.pkl"


def test_nesting_depth_is_bounded() -> None:
    data = PAYLOAD
    for _ in range(8):
        data = _zip({"inner.zip": data})
    report = analyze(data)
    assert report.verdict is Verdict.SUSPICIOUS and rules(report) == {"limit-exceeded"}


def test_corrupt_central_directory_fails_closed() -> None:
    data = _torch_zip(BENIGN)
    cut = data[: data.rfind(b"PK\x05\x06")]
    report = analyze(cut)
    assert (report.verdict, rules(report)) == (Verdict.SUSPICIOUS, {"malformed-container"})


def test_unsupported_compression_method_fails_closed() -> None:
    data = bytearray(_torch_zip(BENIGN))
    pos = data.find(b"PK\x01\x02")
    struct.pack_into("<H", data, pos + 10, 14)  # LZMA
    report = analyze(bytes(data))
    assert report.verdict is Verdict.SUSPICIOUS and "malformed-container" in rules(report)


# ----------------------------------------------------------------- numpy


@pytest.mark.parametrize(
    "descr", ["'<f8'", "'|b1'", "'<U12'", "'|S4'", "[('a', '<i4'), ('b', '<f8', (2,))]"]
)
def test_numeric_npy_is_data_only_even_if_it_looks_like_a_pickle(descr: str) -> None:
    report = analyze(npy(descr, PAYLOAD))
    assert (report.format, report.verdict) == ("numpy-npy", Verdict.SAFE)


@pytest.mark.parametrize(
    "descr", ["'|O'", "'O'", "'object'", "'O8'", "[('a', '<i4'), ('b', '|O')]"]
)
def test_object_npy_is_unpickled_by_numpy_so_it_is_analysed(descr: str) -> None:
    report = analyze(npy(descr, PAYLOAD))
    assert (report.format, report.verdict) == ("numpy-npy-object", Verdict.UNSAFE)


def test_unparseable_npy_header_fails_closed() -> None:
    report = analyze(npy("__import__('os')", b""))
    assert (report.verdict, rules(report)) == (Verdict.SUSPICIOUS, {"malformed-container"})


def test_npz_reports_the_member() -> None:
    report = analyze(
        _zip({"weights.npy": npy("'<f8'", b"\0" * 8), "meta.npy": npy("'|O'", PAYLOAD)})
    )
    assert (report.format, report.verdict) == ("numpy-npz", Verdict.UNSAFE)
    assert report.findings[0].location == "meta.npy"


# ----------------------------------------------------------- compression


@pytest.mark.parametrize(
    ("name", "wrap"),
    [
        ("zlib", zlib.compress),
        ("gzip", gzip.compress),
        ("bz2", bz2.compress),
        ("xz", lzma.compress),
        ("lzma", lambda d: lzma.compress(d, format=lzma.FORMAT_ALONE)),
    ],
)
def test_compression_wrappers_are_removed(name: str, wrap: object) -> None:
    report = analyze(wrap(PAYLOAD))  # type: ignore[operator]
    assert report.format == f"{name}+pickle" and report.verdict is Verdict.UNSAFE
    assert report.findings[0].location == f"!{name}"


def test_decompression_bomb_is_refused() -> None:
    bomb = zlib.compress(b"\x80\x04" + b"N0" * 4_000_000 + b"N.")
    report = Analyzer(limits=Limits(max_decompressed=1 << 20)).analyze_bytes(bomb)
    assert (report.verdict, rules(report)) == (Verdict.SUSPICIOUS, {"limit-exceeded"})


@pytest.mark.parametrize("magic", [b"7z\xbc\xaf\x27\x1c" + b"\0" * 32, b"ZF0x100" + b"\0" * 32])
def test_formats_that_are_not_unpacked_fail_closed(magic: bytes) -> None:
    report = analyze(magic)
    assert (report.verdict, rules(report)) == (Verdict.SUSPICIOUS, {"unsupported-format"})


# -------------------------------------------------------- legacy pytorch


def _legacy(main: bytes) -> bytes:
    magic = a.proto(2) + b"\x8a\x0a" + TORCH_LEGACY_MAGIC.to_bytes(10, "little") + a.STOP
    version = a.proto(2) + b"M\xe9\x03" + a.STOP
    sysinfo = a.proto(2) + a.EMPTY_DICT + a.STOP
    keys = a.proto(2) + a.EMPTY_LIST + a.STOP
    return magic + version + sysinfo + main + keys + b"\x00" * 64


def test_legacy_pytorch_file_is_recognised() -> None:
    report = analyze(_legacy(BENIGN))
    assert (report.format, report.verdict, report.streams) == ("pytorch-legacy", Verdict.SAFE, 5)
    assert any("raw tensor storage" in note for note in report.notes)


def test_legacy_pytorch_payload_is_found_in_the_object_graph() -> None:
    assert analyze(_legacy(PAYLOAD)).verdict is Verdict.UNSAFE


# ----------------------------------------------------------------- joblib


def _joblib_array(
    dtype: str, shape: tuple[int, ...], inline: bytes, align: int | None = 16
) -> bytes:
    """A NumpyArrayWrapper followed by inline array bytes, as joblib writes it."""
    wrapper = a.glob("joblib.numpy_pickle", "NumpyArrayWrapper") + a.EMPTY_TUPLE + a.NEWOBJ
    dtype_obj = a.call(a.glob("numpy", "dtype"), a.uni(dtype), b"\x89", b"\x88")
    state = (
        a.EMPTY_DICT
        + a.MARK
        + a.uni("shape")
        + a.tup(*(a.binint(n) for n in shape))
        + a.uni("dtype")
        + dtype_obj
        + a.uni("numpy_array_alignment_bytes")
        + (a.NONE if align is None else a.binint(align))
        + b"u"
    )
    head = a.proto(2) + a.EMPTY_DICT + a.uni("w") + wrapper + state + a.BUILD
    if dtype.startswith("O"):
        body = inline
    else:
        body = b"" if align is None else b"\x03\xff\xff\xff"
        body += inline
    return head + body + a.SETITEM + a.STOP


def test_inline_joblib_array_bytes_are_skipped_not_interpreted() -> None:
    raw = (PAYLOAD + b"\0" * 64)[:64]  # eight float64 values that spell a payload
    for align in (16, None):
        report = analyze(_joblib_array("f8", (2, 4), raw, align))
        assert (report.format, report.verdict) == ("joblib", Verdict.SAFE)


def test_joblib_object_array_embeds_a_second_pickle_that_is_analysed() -> None:
    report = analyze(_joblib_array("O8", (1,), PAYLOAD))
    assert (report.format, report.verdict) == ("joblib", Verdict.UNSAFE)
    assert report.streams == 2


def test_joblib_array_of_unknown_size_fails_closed() -> None:
    report = analyze(_joblib_array("weird", (2, 4), b"\0" * 64))
    assert report.verdict is Verdict.SUSPICIOUS and "unresolved-layout" in rules(report)


def test_payload_placed_after_a_joblib_array_is_reached() -> None:
    data = _joblib_array("f8", (1,), b"\0" * 8)
    hostile = data[:-1] + a.POP + PAYLOAD_CALL + a.STOP
    report = analyze(hostile)
    assert report.verdict is Verdict.UNSAFE and SHELL in (report.findings[0].args or "")


# ------------------------------------------------------ nested artifacts


def test_bytes_handed_to_torch_load_from_bytes_are_analysed_as_an_artifact() -> None:
    helper = a.glob("torch.storage", "_load_from_bytes")
    clean = a.proto(2) + a.call(helper, a.binbytes(_torch_zip(BENIGN))) + a.STOP
    hostile = a.proto(2) + a.call(helper, a.binbytes(_torch_zip(PAYLOAD))) + a.STOP
    assert analyze(clean).verdict is Verdict.SAFE
    report = analyze(hostile)
    assert report.verdict is Verdict.UNSAFE
    assert report.findings[0].location.endswith(":archive/data.pkl")


def test_load_from_bytes_with_unrecoverable_bytes_fails_closed() -> None:
    helper = a.glob("torch.storage", "_load_from_bytes")
    computed = a.call(a.glob("builtins", "bytes"), a.binint(4))
    report = analyze(a.proto(2) + a.call(helper, computed) + a.STOP)
    assert (report.verdict, rules(report)) == (Verdict.SUSPICIOUS, {"unresolved-nested"})
