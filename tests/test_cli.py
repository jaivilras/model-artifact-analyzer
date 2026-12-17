"""Command line behaviour: output, exit codes, directory walking."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

from evaluation.corpus import asm as a
from model_artifact_analyzer.cli import main
from tests.util import PAYLOAD

SAFE = pickle.dumps({"weights": [1.0, 2.0]}, protocol=4)
UNKNOWN = a.proto(2) + a.glob("acme.models", "Net") + a.EMPTY_TUPLE + a.NEWOBJ + a.STOP


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "safe.pkl").write_bytes(SAFE)
    (tmp_path / "evil.pkl").write_bytes(PAYLOAD)
    (tmp_path / "custom.pkl").write_bytes(UNKNOWN)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("argv", "code"),
    [
        (["scan", "safe.pkl"], 0),
        (["scan", "evil.pkl"], 1),
        (["scan", "custom.pkl"], 2),
        (["scan", "safe.pkl", "custom.pkl", "evil.pkl"], 1),
        (["scan", "custom.pkl", "--fail-on", "unsafe"], 0),
        (["scan", "evil.pkl", "--fail-on", "unsafe"], 1),
        (["scan", "custom.pkl", "--trust", "acme.models.Net"], 0),
        (["scan", "missing.pkl"], 3),
        (["scan", "safe.pkl", "missing.pkl"], 3),
    ],
)
def test_exit_codes(files: Path, argv: list[str], code: int) -> None:
    assert main(argv) == code


@pytest.mark.parametrize("argv", [[], ["scan"], ["scan", "x", "--fail-on", "never"], ["bogus"]])
def test_usage_errors_exit_64(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(argv)
    assert raised.value.code == 64
    assert "usage" in capsys.readouterr().err


def test_text_report_names_the_call(files: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["scan", "evil.pkl", "safe.pkl"])
    out = capsys.readouterr().out
    assert "UNSAFE     evil.pkl  [pickle]" in out
    assert "loading would call os.system('echo x > maa_canary.txt',)" in out
    assert "offset" in out and "REDUCE" in out
    assert "SAFE       safe.pkl" in out
    assert "2 scanned: 1 safe, 0 suspicious, 1 unsafe" in out
    assert "\x1b[" not in out


def test_json_report(files: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["scan", "--json", "evil.pkl", "custom.pkl", "safe.pkl"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"] == {
        "scanned": 3,
        "safe": 1,
        "suspicious": 1,
        "unsafe": 1,
        "errors": 0,
    }
    assert set(payload["allowlist_generated_from"]) == {"scikit-learn", "torch"}
    evil = payload["reports"][0]
    assert evil["verdict"] == "unsafe" and evil["format"] == "pickle"
    finding = evil["findings"][0]
    assert finding["rule"] == "exec-sink" and finding["callee"] == "os.system"
    assert finding["opcode"] == "REDUCE" and isinstance(finding["offset"], int)
    assert finding["resolved"] is True and finding["severity"] == "unsafe"


def test_directory_scan_selects_artifacts_by_extension_or_magic(
    files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    nested = files / "repo" / "sub"
    nested.mkdir(parents=True)
    (files / "repo" / "README.md").write_text("docs", encoding="utf-8")
    (files / "repo" / "config.json").write_text("{}", encoding="utf-8")
    (nested / "weights").write_bytes(PAYLOAD)  # no extension: found by magic
    (nested / "ok.joblib").write_bytes(SAFE)
    assert main(["scan", "repo", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert [r["path"] for r in payload["reports"]] == ["repo/sub/ok.joblib", "repo/sub/weights"]


def test_explicit_file_is_always_analysed(files: Path) -> None:
    (files / "notes.txt").write_text("not a pickle", encoding="utf-8")
    assert main(["scan", "notes.txt"]) == 2


def test_directory_without_artifacts_is_an_error(files: Path, tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    assert main(["scan", "empty"]) == 3


def test_show_allowed_and_trust_file(files: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (files / "trust.txt").write_text("# project classes\nacme.models.*\n", encoding="utf-8")
    assert main(["scan", "custom.pkl", "--trust-file", "trust.txt", "--show-allowed"]) == 0
    assert "1 x acme.models.Net" in capsys.readouterr().out
