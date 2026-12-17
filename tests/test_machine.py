"""The decoder and the stack machine agree with CPython on well-formed pickles."""

from __future__ import annotations

import pickle
import pickletools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from model_artifact_analyzer.findings import Collector
from model_artifact_analyzer.interp import Interpreter
from model_artifact_analyzer.opcodes import DecodeError, read_op
from model_artifact_analyzer.policy import Policy
from model_artifact_analyzer.values import Seq
from tests.util import concretize

_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.integers(min_value=-(2**200), max_value=2**200),
    st.floats(allow_nan=False),
    st.text(),
    st.binary(),
)
_hashable = st.one_of(_scalars, st.tuples(_scalars, _scalars), st.frozensets(_scalars, max_size=4))
_objects = st.recursive(
    st.one_of(_scalars, st.binary().map(bytearray), st.sets(_scalars, max_size=4), _hashable),
    lambda inner: st.one_of(
        st.lists(inner, max_size=5),
        st.lists(inner, max_size=4).map(tuple),
        st.dictionaries(_hashable, inner, max_size=5),
    ),
    max_leaves=25,
)
_protocols = st.integers(min_value=0, max_value=pickle.HIGHEST_PROTOCOL)


def _run(data: bytes) -> tuple[Interpreter, object]:
    machine = Interpreter(data, Policy(), Collector())
    result = machine.run()
    assert result.complete, result.error
    assert result.end == len(data)
    return machine, concretize(result.result)


@given(_objects, _protocols)
@settings(max_examples=300, deadline=None)
def test_decoder_matches_pickletools(obj: object, protocol: int) -> None:
    data = pickle.dumps(obj, protocol=protocol)
    pos = 0
    for info, arg, offset in pickletools.genops(data):
        op = read_op(data, pos)
        assert (op.name, op.pos) == (info.name, offset)
        if info.name == "GLOBAL":
            assert " ".join(op.arg) == arg  # type: ignore[arg-type]
        elif info.name in ("STRING", "BINSTRING", "SHORT_BINSTRING"):
            assert isinstance(op.arg, str)
        elif arg is not None:
            assert op.arg == arg
        pos = op.end
    assert pos == len(data)


@given(_objects, _protocols)
@settings(max_examples=300, deadline=None)
def test_abstract_result_equals_the_pickled_object(obj: object, protocol: int) -> None:
    """Stack, mark and memo handling reproduce what a loader would build."""
    machine, rebuilt = _run(pickle.dumps(obj, protocol=protocol))
    assert rebuilt == obj
    assert type(rebuilt) is type(obj)
    assert not machine.out.findings


def test_shared_references_stay_shared() -> None:
    inner = [1, 2]
    _, rebuilt = _run(pickle.dumps([inner, inner, {"k": inner}], protocol=4))
    assert rebuilt == [[1, 2], [1, 2], {"k": [1, 2]}]


def test_self_referential_structure_terminates() -> None:
    loop: list[object] = []
    loop.append(loop)
    machine = Interpreter(pickle.dumps(loop), Policy(), Collector())
    result = machine.run()
    assert result.complete
    assert isinstance(result.result, Seq)
    assert result.result.items[0] is result.result


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"", "truncated"),
        (b"\xff", "invalid opcode"),
        (b"X\x05\x00\x00\x00ab", "truncated"),
        (b"S'unterminated\n", "not quoted"),
        (b"Sabc\n", "not quoted"),
        (b"I12x\n", "invalid integer"),
        (b"cos\nsystem", "truncated"),
        (b"\x8b\xff\xff\xff\xff", "negative length"),
        (b"T\xff\xff\xff\xff", "negative length"),
    ],
)
def test_decoder_rejects_what_a_loader_rejects(data: bytes, reason: str) -> None:
    with pytest.raises(DecodeError, match=reason):
        read_op(data, 0)


@pytest.mark.parametrize(
    "data", [b"I01\n.", b"I00\n.", b"L12L\n.", b"L12\n.", b"F1.5\n.", b"I0x1f\n."]
)
def test_text_numbers_decode_like_the_unpickler(data: bytes) -> None:
    _, rebuilt = _run(data)
    assert rebuilt == pickle.loads(data)
    assert type(rebuilt) is type(pickle.loads(data))


def test_string_opcode_escapes_are_decoded() -> None:
    assert read_op(b"S'\\x6f\\x73'\n", 0).arg == "os"
    assert read_op(b"V\\u006fs\n", 0).arg == "os"
