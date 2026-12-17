"""Command line interface.

Exit codes, chosen so that a CI step can gate on them:

    0   every artifact is safe
    1   at least one artifact is unsafe
    2   no artifact is unsafe, at least one is suspicious (safety not established)
    3   an input could not be read
    64  usage error
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NoReturn

from . import __version__
from .analyzer import ARTIFACT_SUFFIXES, Analyzer, Limits
from .findings import Report, Severity, Verdict
from .policy import Policy, inventory_versions

EXIT_SAFE = 0
EXIT_UNSAFE = 1
EXIT_SUSPICIOUS = 2
EXIT_IO = 3
EXIT_USAGE = 64

_MAGICS = (b"PK\x03\x04", b"\x93NUMPY", b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
_COLORS = {Verdict.SAFE: "32", Verdict.SUSPICIOUS: "33", Verdict.UNSAFE: "31"}
_SEVERITY_COLORS = {Severity.INFO: "36", Severity.SUSPICIOUS: "33", Severity.UNSAFE: "31"}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _build_parser() -> _Parser:
    parser = _Parser(
        prog="maa",
        description="Decide whether loading a model artifact would execute code, "
        "without loading it.",
    )
    parser.add_argument("--version", action="version", version=f"maa {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    scan = sub.add_parser("scan", help="analyse files or directories")
    scan.add_argument("paths", nargs="+", metavar="PATH")
    scan.add_argument("--json", action="store_true", help="write a JSON report to stdout")
    scan.add_argument(
        "--fail-on",
        choices=("suspicious", "unsafe"),
        default="suspicious",
        help="lowest verdict that makes the exit code non-zero (default: suspicious)",
    )
    scan.add_argument(
        "--trust",
        action="append",
        default=[],
        metavar="NAME",
        help="also allow this importable name, e.g. mypkg.models.Net or mypkg.*; repeatable",
    )
    scan.add_argument(
        "--trust-file", metavar="FILE", help="file with one trusted name per line (# comments)"
    )
    scan.add_argument(
        "--show-allowed", action="store_true", help="list the allowlisted calls that were accepted"
    )
    scan.add_argument("--no-color", action="store_true", help="disable ANSI colours")
    scan.add_argument(
        "--max-ops",
        type=int,
        default=Limits().max_ops,
        metavar="N",
        help="opcode budget per file (default: %(default)s)",
    )
    return parser


def _looks_like_artifact(path: Path) -> bool:
    if path.suffix.lower() in ARTIFACT_SUFFIXES:
        return True
    try:
        with path.open("rb") as handle:
            head = handle.read(8)
    except OSError:
        return False
    return head.startswith(_MAGICS)


def _expand(paths: Sequence[str]) -> Iterator[tuple[Path, str]]:
    """Yield (file, display name). Directories are walked; explicit files always analysed."""
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for root, dirs, files in os.walk(path):
                dirs.sort()
                for name in sorted(files):
                    candidate = Path(root) / name
                    if _looks_like_artifact(candidate):
                        yield candidate, candidate.as_posix()
        else:
            yield path, path.as_posix()


def _paint(text: str, code: str, color: bool) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if color else text


def format_report(report: Report, *, color: bool = False, show_allowed: bool = False) -> str:
    label = _paint(f"{report.verdict.value.upper():<10}", _COLORS[report.verdict], color)
    lines = [f"{label} {report.path}  [{report.format}]"]
    for finding in report.findings:
        tag = _paint(finding.severity.name.lower(), _SEVERITY_COLORS[finding.severity], color)
        where = []
        if finding.location:
            where.append(finding.location)
        if finding.offset is not None:
            where.append(f"offset {finding.offset}")
        if finding.opcode:
            where.append(finding.opcode)
        repeat = f" (x{finding.count})" if finding.count > 1 else ""
        lines.append(
            f"  {tag} {finding.rule}{repeat}" + (f"  @ {', '.join(where)}" if where else "")
        )
        lines.append(f"      {finding.message}")
        if finding.resolved is False:
            lines.append("      arguments were only partly resolved")
    for note in report.notes:
        lines.append(f"  note: {note}")
    if show_allowed and report.allowed_calls:
        lines.append("  allowlisted calls:")
        for callee, count in sorted(report.allowed_calls.items()):
            lines.append(f"      {count:>6} x {callee}")
    return "\n".join(lines)


def _read_trust(args: argparse.Namespace) -> list[str]:
    trusted = list(args.trust)
    if args.trust_file:
        trusted.extend(Path(args.trust_file).read_text(encoding="utf-8").splitlines())
    return trusted


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        policy = Policy(_read_trust(args))
    except OSError as exc:
        print(f"maa: cannot read trust file: {exc.strerror}", file=sys.stderr)
        return EXIT_IO
    analyzer = Analyzer(policy, Limits(max_ops=args.max_ops))
    color = (
        not args.no_color
        and not args.json
        and "NO_COLOR" not in os.environ
        and (sys.stdout.isatty() or bool(os.environ.get("FORCE_COLOR")))
    )

    reports: list[Report] = []
    errors: list[dict[str, str]] = []
    for path, shown in _expand(args.paths):
        try:
            reports.append(analyzer.analyze_path(path, shown))
        except OSError as exc:
            errors.append({"path": shown, "error": exc.strerror or type(exc).__name__})

    counts = {verdict: sum(r.verdict is verdict for r in reports) for verdict in Verdict}
    if args.json:
        payload = {
            "tool": {"name": "model-artifact-analyzer", "version": __version__},
            "allowlist_generated_from": inventory_versions(),
            "summary": {
                "scanned": len(reports),
                **{verdict.value: count for verdict, count in counts.items()},
                "errors": len(errors),
            },
            "reports": [r.to_dict() for r in reports],
            "errors": errors,
        }
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        for report in reports:
            print(format_report(report, color=color, show_allowed=args.show_allowed))
        for error in errors:
            print(f"ERROR      {error['path']}: {error['error']}", file=sys.stderr)
        print(
            f"\n{len(reports)} scanned: {counts[Verdict.SAFE]} safe, "
            f"{counts[Verdict.SUSPICIOUS]} suspicious, {counts[Verdict.UNSAFE]} unsafe"
            + (f", {len(errors)} unreadable" if errors else "")
        )

    if counts[Verdict.UNSAFE]:
        return EXIT_UNSAFE
    if counts[Verdict.SUSPICIOUS] and args.fail_on == "suspicious":
        return EXIT_SUSPICIOUS
    if errors or not reports:
        if not reports and not errors:
            print("maa: no artifacts found", file=sys.stderr)
        return EXIT_IO
    return EXIT_SAFE
