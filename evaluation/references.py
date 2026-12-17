"""Adapters for the scanners the analyzer is compared against.

Each tool is called through its public Python API with default settings, on
exactly the files the analyzer sees. All three are static scanners: none of
them loads the artifact.

Outcomes are normalised to four values:

    flagged   the tool reported the file as dangerous
    clean     the tool analysed the file and reported nothing
    error     the tool failed on the file (its CLI exits non-zero without a verdict)
    skipped   the tool declined to scan the file (unsupported format or extension)
"""

from __future__ import annotations

import contextlib
import io
import logging
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

Outcome = tuple[str, str]


def _quiet(func: Callable[[Path], Outcome]) -> Callable[[Path], Outcome]:
    def wrapper(path: Path) -> Outcome:
        sink = io.StringIO()
        previous = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                return func(path)
        except BaseException as exc:
            return "error", f"{type(exc).__name__}: {str(exc)[:120]}"
        finally:
            logging.disable(previous)

    return wrapper


@_quiet
def run_picklescan(path: Path) -> Outcome:
    from picklescan.scanner import scan_file_path

    result = scan_file_path(str(path))
    if result.infected_files > 0 or result.issues_count > 0:
        names = sorted(
            {f"{g.module}.{g.name}" for g in result.globals if g.safety.name == "Dangerous"}
        )
        return "flagged", ", ".join(names)[:160]
    if result.scan_err:
        return "error", "scan error"
    if result.scanned_files == 0:
        return "skipped", "no file scanned"
    return "clean", ""


def _fickling_scan(path: Path) -> tuple[Any, list[str]] | None:
    """Scan with the entry point fickling documents for each kind of file.

    PyTorch archives go through ``PyTorchModelWrapper`` (which reads data.pkl
    with torch's own archive reader), other ZIP archives through
    ``scan_zip_archive`` and everything else through ``scan_file``. All three
    are static. Returns None when fickling finds nothing it can scan.
    """
    import fickling
    from fickling.analysis import check_safety

    with path.open("rb") as handle:
        is_zip = handle.read(4) == b"PK\x03\x04"
    if is_zip:
        try:
            from fickling.pytorch import PyTorchModelWrapper

            pickled = PyTorchModelWrapper(path).pickled
        except Exception:
            pickled = None
        if pickled is not None:
            return check_safety(pickled).severity, []
        members = fickling.scan_zip_archive(str(path), graceful=True)
        if not members:
            return None
        worst = max((m.severity for m in members.values()), key=lambda sev: sev.value)
        return worst, [e for m in members.values() for e in m.errors]
    result = fickling.scan_file(str(path), graceful=True)
    return result.severity, list(result.errors)


@_quiet
def run_fickling(path: Path) -> Outcome:
    """fickling with its own default: anything above LIKELY_SAFE is unsafe.

    This is the threshold of ``fickling --check-safety`` and ``fickling.load``.
    A file fickling cannot parse is rated SUSPICIOUS by fickling itself.
    """
    from fickling.analysis import Severity

    scanned = _fickling_scan(path)
    if scanned is None:
        return "skipped", "no member fickling scans"
    severity, errors = scanned
    note = " (parse error)" if errors else ""
    if severity > Severity.LIKELY_SAFE:
        return "flagged", severity.name + note
    if errors:
        return "error", str(errors[0])[:160]
    return "clean", ""


@_quiet
def run_fickling_overt(path: Path) -> Outcome:
    """fickling counted only when it rates a file LIKELY_OVERTLY_MALICIOUS or worse.

    Not a fickling mode: a sensitivity analysis on the same scan, shown because
    the default threshold flags almost every real model.
    """
    from fickling.analysis import Severity

    scanned = _fickling_scan(path)
    if scanned is None:
        return "skipped", "no member fickling scans"
    severity, errors = scanned
    if severity >= Severity.LIKELY_OVERTLY_MALICIOUS:
        return "flagged", severity.name
    if errors:
        return "error", str(errors[0])[:160]
    return "clean", severity.name


@_quiet
def run_modelscan(path: Path) -> Outcome:
    from modelscan.modelscan import ModelScan

    result = ModelScan().scan(path)
    issues = result.get("issues", [])
    if issues:
        names = sorted({f"{i.get('module')}.{i.get('operator')}" for i in issues})
        return "flagged", ", ".join(names)[:160]
    if result.get("errors"):
        return "error", str(result["errors"][0])[:160]
    summary = result.get("summary", {})
    if summary.get("scanned", {}).get("total_scanned", 0) == 0:
        return "skipped", "not scanned"
    return "clean", ""


TOOLS: dict[str, tuple[str, Callable[[Path], Outcome]]] = {
    "picklescan": ("picklescan", run_picklescan),
    "fickling": ("fickling", run_fickling),
    "fickling-overt": ("fickling", run_fickling_overt),
    "modelscan": ("modelscan", run_modelscan),
}


def installed_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    """Run one reference tool over a corpus directory and print its outcomes as JSON.

    Lets a single tool be re-measured in a different environment:

        python -m evaluation.references modelscan evaluation/_corpus
    """
    import json
    import sys

    args = sys.argv[1:] if argv is None else argv
    tool, root = args[0], Path(args[1])
    distribution, runner = TOOLS[tool]
    outcomes = {
        path.relative_to(root).as_posix(): list(runner(path))
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    json.dump(
        {"tool": tool, "version": installed_version(distribution), "outcomes": outcomes},
        sys.stdout,
        indent=1,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
