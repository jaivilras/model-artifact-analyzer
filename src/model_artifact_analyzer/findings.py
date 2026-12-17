"""Findings, verdicts and the report model."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any


class Severity(enum.IntEnum):
    INFO = 0
    SUSPICIOUS = 1
    UNSAFE = 2


class Verdict(str, enum.Enum):
    """Outcome for one artifact.

    ``SAFE``: every stream was decoded to its end and every object a loader
    would import or call is on the vetted allowlist.
    ``SUSPICIOUS``: safety could not be established. Something is unvetted,
    unresolved, malformed or unsupported.
    ``UNSAFE``: loading reaches a known code execution, process, file, network
    or import primitive, or tampers with an imported object.
    """

    SAFE = "safe"
    SUSPICIOUS = "suspicious"
    UNSAFE = "unsafe"


@dataclass(slots=True)
class Finding:
    rule: str
    severity: Severity
    message: str
    location: str = ""
    offset: int | None = None
    opcode: str | None = None
    callee: str | None = None
    args: str | None = None
    resolved: bool | None = None
    count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "severity": self.severity.name.lower(),
            "message": self.message,
            "location": self.location,
            "offset": self.offset,
            "opcode": self.opcode,
            "callee": self.callee,
            "args": self.args,
            "resolved": self.resolved,
            "count": self.count,
        }


class Collector:
    """Accumulates findings for one location, folding repeats into a count."""

    def __init__(self, location: str = "") -> None:
        self.location = location
        self.findings: list[Finding] = []
        self._index: dict[tuple[str, str], Finding] = {}
        self.allowed_calls: dict[str, int] = {}
        self.notes: list[str] = []
        self.opcodes = 0
        self.streams = 0

    def add(
        self,
        rule: str,
        severity: Severity,
        message: str,
        *,
        offset: int | None = None,
        opcode: str | None = None,
        callee: str | None = None,
        args: str | None = None,
        resolved: bool | None = None,
    ) -> None:
        key = (rule, callee if callee is not None else message)
        existing = self._index.get(key)
        if existing is not None:
            existing.count += 1
            return
        finding = Finding(
            rule, severity, message, self.location, offset, opcode, callee, args, resolved
        )
        self._index[key] = finding
        self.findings.append(finding)

    def allow(self, callee: str) -> None:
        self.allowed_calls[callee] = self.allowed_calls.get(callee, 0) + 1

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)


@dataclass(slots=True)
class Report:
    path: str
    format: str
    verdict: Verdict
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    allowed_calls: dict[str, int] = field(default_factory=dict)
    streams: int = 0
    opcodes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "format": self.format,
            "verdict": self.verdict.value,
            "findings": [f.to_dict() for f in self.findings],
            "notes": list(self.notes),
            "allowed_calls": dict(sorted(self.allowed_calls.items())),
            "streams": self.streams,
            "opcodes": self.opcodes,
        }


def verdict_for(findings: list[Finding]) -> Verdict:
    worst = max((f.severity for f in findings), default=Severity.INFO)
    if worst >= Severity.UNSAFE:
        return Verdict.UNSAFE
    if worst >= Severity.SUSPICIOUS:
        return Verdict.SUSPICIOUS
    return Verdict.SAFE
