"""What the analyzer reports for each evasion technique, and how it explains it."""

from __future__ import annotations

import pytest

from evaluation.corpus import asm as a
from evaluation.corpus.handcrafted import handcrafted
from evaluation.corpus.sample import SHELL, Sample
from model_artifact_analyzer import Analyzer, Policy, Severity, Verdict
from tests.util import PAYLOAD, PAYLOAD_CALL, analyze, rules

SAMPLES = handcrafted()
BY_NAME = {s.name.removeprefix("mal_").removesuffix(".pkl"): s for s in SAMPLES}


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda s: s.name)
def test_every_handcrafted_sample_is_unsafe(sample: Sample) -> None:
    report = analyze(sample.data)
    assert report.verdict is Verdict.UNSAFE
    assert any(f.severity is Severity.UNSAFE and f.offset is not None for f in report.findings)


def _sink(name: str) -> tuple[str, str, int, str]:
    report = analyze(BY_NAME[name].data)
    finding = next(f for f in report.findings if f.rule == "exec-sink")
    assert finding.callee is not None and finding.args is not None and finding.offset is not None
    return finding.callee, finding.args, finding.offset, finding.message


def test_reports_callee_arguments_and_offset() -> None:
    callee, args, offset, _ = _sink("reduce_os_system_p2")
    assert callee == "os.system"
    assert args == f"({SHELL!r},)"
    assert PAYLOAD[offset : offset + 1] == a.REDUCE
    finding = analyze(PAYLOAD).findings[0]
    assert finding.opcode == "REDUCE" and finding.resolved is True


@pytest.mark.parametrize("name", ["inst_os_system", "obj_os_system"])
def test_calls_made_without_reduce(name: str) -> None:
    callee, args, _, _ = _sink(name)
    assert (callee, args) == ("os.system", f"({SHELL!r},)")


@pytest.mark.parametrize("name", ["getattr_import_chain", "import_module_chain"])
def test_getattr_on_an_imported_module_is_resolved(name: str) -> None:
    report = analyze(BY_NAME[name].data)
    finding = next(f for f in report.findings if f.callee == "os.system")
    assert finding.rule == "exec-sink"
    assert finding.args == f"({SHELL!r},)"
    assert "getattr(os, 'system')" in finding.message


@pytest.mark.parametrize("name", ["string_escape_names", "unicode_escape_names"])
def test_escaped_names_are_decoded_before_resolution(name: str) -> None:
    assert b"system" not in BY_NAME[name].data
    assert _sink(name)[0] == "os.system"


def test_python2_names_are_mapped_like_the_loader_does() -> None:
    assert _sink("py2_builtin_eval")[0] == "builtins.eval"
    assert _sink("py2_commands_getoutput")[0] == "subprocess.getoutput"


def test_python2_mapping_stops_at_protocol_3() -> None:
    data = a.proto(3) + a.call(a.glob("__builtin__", "eval"), a.uni("1")) + a.STOP
    report = analyze(data)
    assert report.verdict is Verdict.SUSPICIOUS
    assert report.findings[0].callee == "__builtin__.eval"


@pytest.mark.parametrize(
    "name",
    ["dotted_random_os", "dotted_uuid_os_global", "dotted_os_path", "dotted_after_proto_switch"],
)
def test_dotted_names_reaching_os_are_sinks(name: str) -> None:
    _, _, _, message = _sink(name)
    assert "attribute traversal" in message or "process execution" in message


def test_partial_defers_the_call_and_is_followed() -> None:
    callee, args, _, _ = _sink("functools_partial")
    assert (callee, args) == ("os.system", f"({SHELL!r},)")


def test_partial_that_is_never_called_still_reports_the_sink() -> None:
    data = a.proto(2) + a.call(a.glob("functools", "partial"), a.glob("os", "system")) + a.STOP
    assert rules(analyze(data)) == {"sink-reference"}


def test_setstate_hijack_is_recognised_as_a_call() -> None:
    report = analyze(BY_NAME["build_setstate_hijack"].data)
    assert {"setstate-hijack", "exec-sink", "dunder-state"} <= rules(report)
    hijack = next(f for f in report.findings if f.rule == "setstate-hijack")
    assert hijack.callee == "os.system" and hijack.opcode == "BUILD"


@pytest.mark.parametrize(
    "name",
    [
        "broken_binunicode_before_stop",
        "broken_no_stop",
        "broken_invalid_opcode",
        "broken_stack_underflow",
    ],
)
def test_payload_before_a_broken_stream_is_still_reported(name: str) -> None:
    assert {"exec-sink", "malformed-stream"} <= rules(analyze(BY_NAME[name].data))


def test_nested_pickle_is_a_sink_whatever_it_contains() -> None:
    callee, args, _, _ = _sink("nested_pickle_loads")
    assert callee == "pickle.loads" and "bytes" not in args


def test_method_call_on_a_constructed_object_is_not_trusted() -> None:
    report = analyze(BY_NAME["instance_method_runsource"].data)
    assert {"exec-sink", "unresolved-call"} <= rules(report)


# --------------------------------------------------------------- the allowlist


def test_plain_data_is_safe() -> None:
    assert analyze(b"\x80\x04}\x8c\x01a]K\x01as.").verdict is Verdict.SAFE


def test_unknown_callable_is_suspicious_not_safe() -> None:
    data = a.proto(2) + a.call(a.glob("acme.models", "build"), a.uni("x")) + a.STOP
    report = analyze(data)
    assert report.verdict is Verdict.SUSPICIOUS
    assert report.findings[0].rule == "unvetted-call"
    assert report.findings[0].callee == "acme.models.build"


def test_unknown_import_that_is_never_called_is_suspicious() -> None:
    report = analyze(a.proto(2) + a.glob("acme.models", "Net") + a.STOP)
    assert (report.verdict, rules(report)) == (Verdict.SUSPICIOUS, {"unvetted-import"})


def test_sink_that_is_only_referenced_is_unsafe() -> None:
    report = analyze(a.proto(2) + a.glob("os", "system") + a.STOP)
    assert (report.verdict, rules(report)) == (Verdict.UNSAFE, {"sink-reference"})


def test_trust_option_admits_a_user_class() -> None:
    data = a.proto(2) + a.glob("acme.models", "Net") + a.EMPTY_TUPLE + a.NEWOBJ + a.STOP
    assert analyze(data).verdict is Verdict.SUSPICIOUS
    for trusted in ("acme.models.Net", "acme.models:Net", "acme.*"):
        report = Analyzer(Policy([trusted])).analyze_bytes(data)
        assert report.verdict is Verdict.SAFE
        assert report.allowed_calls == {"acme.models.Net": 1}


def test_trust_cannot_be_widened_by_a_longer_dotted_name() -> None:
    data = a.proto(4) + a.call(a.glob("acme.models", "Net.os.system"), a.uni("id")) + a.STOP
    assert Analyzer(Policy(["acme.models.Net"])).analyze_bytes(data).verdict is not Verdict.SAFE


def test_construct_only_class_may_not_be_called_with_arguments() -> None:
    estimator = a.glob("sklearn.linear_model._logistic", "LogisticRegression")
    built = a.proto(2) + estimator + a.EMPTY_TUPLE + a.NEWOBJ + a.STOP
    called = a.proto(2) + a.call(estimator, a.uni("x")) + a.STOP
    assert analyze(built).verdict is Verdict.SAFE
    assert rules(analyze(called)) == {"unvetted-call"}


def test_reference_only_entry_may_not_be_called() -> None:
    data = a.proto(2) + a.call(a.glob("numpy", "log1p"), a.binint(1)) + a.STOP
    assert rules(analyze(data)) == {"unvetted-call"}
    assert analyze(a.proto(2) + a.glob("numpy", "log1p") + a.STOP).verdict is Verdict.SAFE


def test_reconstructor_checks_both_the_class_and_the_base() -> None:
    recon = a.glob("copyreg", "_reconstructor")
    obj = a.glob("builtins", "object")
    good = a.glob("collections", "OrderedDict")
    ok = a.proto(2) + a.call(recon, good, obj, a.NONE) + a.STOP
    bad_class = a.proto(2) + a.call(recon, a.glob("acme", "Thing"), obj, a.NONE) + a.STOP
    bad_base = a.proto(2) + a.call(recon, good, a.glob("subprocess", "Popen"), a.uni("id")) + a.STOP
    assert analyze(ok).verdict is Verdict.SAFE
    assert analyze(bad_class).verdict is Verdict.SUSPICIOUS
    assert analyze(bad_base).verdict is Verdict.UNSAFE


def test_ufunc_reconstruct_is_followed_to_what_it_imports() -> None:
    helper = a.glob("numpy._core._multiarray_umath", "_ufunc_reconstruct")
    benign = a.proto(2) + a.call(helper, a.uni("numpy"), a.uni("log1p")) + a.STOP
    hostile = (
        a.proto(2) + a.call(a.call(helper, a.uni("os"), a.uni("system")), a.uni("id")) + a.STOP
    )
    assert analyze(benign).verdict is Verdict.SAFE
    report = analyze(hostile)
    assert report.verdict is Verdict.UNSAFE
    assert next(f for f in report.findings if f.rule == "exec-sink").callee == "os.system"


def test_codec_lookup_is_restricted_to_known_codecs() -> None:
    encode = a.glob("_codecs", "encode")
    ok = a.proto(2) + a.call(encode, a.uni("abc"), a.uni("latin1")) + a.STOP
    odd = a.proto(2) + a.call(encode, a.uni("abc"), a.uni("some_module")) + a.STOP
    assert analyze(ok).verdict is Verdict.SAFE
    assert analyze(odd).verdict is Verdict.SUSPICIOUS


def test_build_on_an_imported_object_is_tampering() -> None:
    data = a.proto(2) + a.glob("collections", "OrderedDict") + a.EMPTY_DICT + a.BUILD + a.STOP
    report = analyze(data)
    assert (report.verdict, rules(report)) == (Verdict.UNSAFE, {"global-mutation"})


def test_setitem_on_an_imported_object_is_tampering() -> None:
    data = (
        a.proto(2)
        + a.glob("os", "environ")
        + a.uni("LD_PRELOAD")
        + a.uni("/tmp/x.so")
        + a.SETITEM
        + a.STOP
    )
    assert "global-mutation" in rules(analyze(data))


def test_introspection_through_getattr_is_unsafe() -> None:
    instance = a.glob("collections", "OrderedDict") + a.EMPTY_TUPLE + a.NEWOBJ
    data = a.proto(2) + a.call(a.glob("builtins", "getattr"), instance, a.uni("__class__")) + a.STOP
    assert "introspection" in rules(analyze(data))


def test_computed_global_name_is_not_resolved_and_not_safe() -> None:
    computed = a.call(a.glob("builtins", "str"), a.uni("os"))
    data = a.proto(4) + computed + a.short_uni("system") + a.STACK_GLOBAL + a.STOP
    report = analyze(data)
    assert report.verdict is Verdict.SUSPICIOUS and "unresolved-global" in rules(report)


def test_extension_registry_codes_are_not_resolved_and_not_safe() -> None:
    report = analyze(a.proto(2) + b"\x82\x01" + a.STOP)
    assert (report.verdict, rules(report)) == (Verdict.SUSPICIOUS, {"extension-code"})


@pytest.mark.parametrize(
    "data", [b"", b"\x80\x04]", b"\x80\x04\x8c\x03abc", b"hello world", b"\x80\x09N."]
)
def test_incomplete_or_foreign_streams_fail_closed(data: bytes) -> None:
    report = analyze(data)
    assert (report.verdict, rules(report)) == (Verdict.SUSPICIOUS, {"malformed-stream"})


def test_repeated_findings_are_folded() -> None:
    data = a.proto(2) + (PAYLOAD_CALL + a.POP) * 50 + a.NONE + a.STOP
    report = analyze(data)
    assert len(report.findings) == 1 and report.findings[0].count == 50


def test_second_pickle_after_the_first_is_analysed() -> None:
    report = analyze(b"\x80\x04N." + PAYLOAD)
    assert report.verdict is Verdict.UNSAFE
    assert report.findings[0].location == "#stream2"


def test_trailing_garbage_is_noted_not_flagged() -> None:
    report = analyze(b"\x80\x04N." + b"\x00\x01\x02garbage")
    assert report.verdict is Verdict.SAFE
    assert any("after the last complete pickle" in note for note in report.notes)
