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


@_quiet
def run_fickling(path: Path) -> Outcome:
    """fickling with its own default: anything above LIKELY_SAFE is unsafe.

    This is the threshold of ``fickling --check-safety`` and ``fickling.load``.
    A file fickling cannot parse is rated SUSPICIOUS by fickling itself.
    """
    import fickling

    result = fickling.scan_file(str(path), graceful=True)
    note = " (parse error)" if result.errors else ""
    if not result.is_safe:
        return "flagged", result.severity.name + note
    if result.errors:
        return "error", str(result.errors[0])[:160]
    return "clean", ""


@_quiet
def run_fickling_overt(path: Path) -> Outcome:
    """fickling counted only when it rates a file LIKELY_OVERTLY_MALICIOUS or worse.

    Not a fickling mode: a sensitivity analysis on the same scan, shown because
    the default threshold flags almost every real model.
    """
    import fickling
    from fickling.analysis import Severity

    result = fickling.scan_file(str(path), graceful=True)
    if result.severity >= Severity.LIKELY_OVERTLY_MALICIOUS:
        return "flagged", result.severity.name
    if result.errors:
        return "error", str(result.errors[0])[:160]
    return "clean", result.severity.name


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
