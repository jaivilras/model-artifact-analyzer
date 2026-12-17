"""Properties that must hold for any input, however hostile."""

from __future__ import annotations

import pickle

from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.corpus import asm as a
from evaluation.corpus.handcrafted import handcrafted
from model_artifact_analyzer import Analyzer, Limits, Report, Verdict
from model_artifact_analyzer.opcodes import OPCODES
from tests.util import PAYLOAD_CALL, analyze, rules

SEEDS = [s.data for s in handcrafted()] + [
    pickle.dumps({"a": [1, 2.5, None, ("x", b"y")], "b": {1, 2}}, protocol=p) for p in range(6)
]
_opcode_bytes = st.sampled_from(sorted(OPCODES)).map(lambda code: bytes([code]))
_soup = st.lists(
    st.one_of(_opcode_bytes, _opcode_bytes, st.binary(max_size=6), st.just(b"os\nsystem\n")),
    max_size=60,
).map(b"".join)
_plain = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.text(max_size=8), st.binary(max_size=8)),
    lambda inner: st.one_of(
        st.lists(inner, max_size=4), st.dictionaries(st.text(max_size=4), inner)
    ),
    max_leaves=12,
)


def _check(report: Report) -> None:
    assert isinstance(report.verdict, Verdict)
    assert isinstance(report.to_dict()["findings"], list)
    if report.verdict is Verdict.SAFE:
        assert all(f.severity == 0 for f in report.findings)


@given(st.binary(max_size=400))
@settings(max_examples=600, deadline=None)
def test_arbitrary_bytes_never_crash(data: bytes) -> None:
    _check(analyze(data))


@given(_soup)
@settings(max_examples=1500, deadline=None)
def test_arbitrary_opcode_sequences_never_crash(data: bytes) -> None:
    _check(analyze(data))


@given(st.sampled_from(SEEDS), st.data())
@settings(max_examples=800, deadline=None)
def test_mutated_pickles_never_crash(seed: bytes, draw: st.DataObject) -> None:
    buf = bytearray(seed)
    for _ in range(draw.draw(st.integers(1, 6))):
        action = draw.draw(st.sampled_from(["flip", "cut", "insert", "dup"]))
        pos = draw.draw(st.integers(0, max(len(buf) - 1, 0)))
        if action == "flip" and buf:
            buf[pos] = draw.draw(st.integers(0, 255))
        elif action == "cut":
            del buf[pos:]
        elif action == "insert":
            buf[pos:pos] = draw.draw(st.binary(max_size=8))
        else:
            buf[pos:pos] = buf[pos : pos + 12]
    _check(analyze(bytes(buf)))


@given(
    st.sampled_from(
        [b"PK\x03\x04", b"\x93NUMPY\x01\x00", b"\x1f\x8b", b"BZh", b"x\x9c", b"\xfd7zXZ\x00"]
    ),
    st.binary(max_size=300),
)
@settings(max_examples=600, deadline=None)
def test_container_magic_followed_by_noise_never_crashes(magic: bytes, noise: bytes) -> None:
    report = analyze(magic + noise)
    _check(report)


@given(st.binary(max_size=200))
@settings(max_examples=400, deadline=None)
def test_nothing_after_a_payload_can_make_it_safe(suffix: bytes) -> None:
    """A loader has already run the call by the time it reads what follows."""
    report = analyze(a.proto(2) + PAYLOAD_CALL + suffix)
    assert report.verdict is Verdict.UNSAFE


@given(_plain, st.integers(0, 5))
@settings(max_examples=300, deadline=None)
def test_no_benign_prefix_can_hide_a_payload(obj: object, protocol: int) -> None:
    prefix = pickle.dumps(obj, protocol=protocol)[:-1]  # drop STOP, keep the value on the stack
    report = analyze(prefix + a.POP + PAYLOAD_CALL + a.STOP)
    assert report.verdict is Verdict.UNSAFE


@given(_plain, st.integers(0, 5))
@settings(max_examples=300, deadline=None)
def test_plain_data_is_never_flagged(obj: object, protocol: int) -> None:
    report = analyze(pickle.dumps(obj, protocol=protocol))
    assert report.verdict is Verdict.SAFE and not report.findings


def test_deep_nesting_does_not_exhaust_the_stack() -> None:
    depth = 200_000
    report = analyze(a.proto(2) + a.EMPTY_LIST * depth + a.APPEND * (depth - 1) + a.STOP)
    assert report.verdict is Verdict.SAFE


def test_exponential_sharing_is_handled_in_linear_time() -> None:
    # Each level holds the previous one twice: 2**60 leaves if it were ever expanded.
    body = a.EMPTY_LIST
    for _ in range(60):
        body += a.DUP + a.TUPLE2
    report = analyze(a.proto(2) + body + PAYLOAD_CALL + a.TUPLE2 + a.STOP)
    assert report.verdict is Verdict.UNSAFE
    assert len(report.findings[0].message) < 600


def test_opcode_budget_stops_endless_streams() -> None:
    data = a.proto(2) + a.NONE + (a.DUP + a.POP) * 50_000 + a.STOP
    report = Analyzer(limits=Limits(max_ops=10_000)).analyze_bytes(data)
    assert report.verdict is Verdict.SUSPICIOUS and rules(report) == {"malformed-stream"}
    assert "budget" in report.findings[0].message
