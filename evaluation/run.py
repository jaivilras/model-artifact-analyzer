"""Run the whole evaluation: build corpus, establish ground truth, compare tools.

    python -m evaluation.run            # print the summary
    python -m evaluation.run --write    # also refresh evaluation/results/
    python -m evaluation.run --check    # fail if the analyzer or the labels drifted

The label of a sample is what the oracle observes when a real loader opens it,
not what the corpus builder intended. The run aborts if the two disagree.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from model_artifact_analyzer import Analyzer, __version__

from .corpus.build import write_corpus
from .oracle import observe_all
from .references import TOOLS, installed_version

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TOOL_ORDER = ["maa", "picklescan", "fickling", "fickling-overt", "modelscan"]
GROUPS = [
    ("malicious", "Malicious"),
    ("benign-core", "Benign, core"),
    ("benign-hard", "Benign, hard"),
    ("benign-holdout", "Benign, hold-out"),
]


def _group(row: dict[str, Any]) -> str:
    if row["label"] == "malicious":
        return "malicious"
    if row["split"] == "holdout":
        return "benign-holdout"
    return "benign-hard" if row["family"] == "benign-hard" else "benign-core"


def evaluate(corpus_dir: Path, with_references: bool = True) -> dict[str, Any]:
    manifest = write_corpus(corpus_dir)
    paths = [corpus_dir / m["path"] for m in manifest]

    started = time.perf_counter()
    observations = observe_all(
        [(p, m["loader"], m["intent"] == "malicious") for p, m in zip(paths, manifest, strict=True)]
    )
    oracle_seconds = time.perf_counter() - started

    rows: list[dict[str, Any]] = []
    disagreements: list[str] = []
    for meta, obs in zip(manifest, observations, strict=True):
        label = "malicious" if obs.fired else "benign"
        if label != meta["intent"]:
            disagreements.append(f"{meta['path']}: built as {meta['intent']}, oracle saw {label}")
        elif label == "benign" and obs.outcome != "loaded":
            disagreements.append(f"{meta['path']}: benign sample did not load ({obs.outcome})")
        rows.append(
            {
                "sample": meta["path"],
                "label": label,
                "split": meta["split"],
                "family": meta["family"],
                "loader": meta["loader"],
                "technique": meta["technique"],
                "source": meta["source"],
                "oracle": obs.outcome,
                "tools": {},
            }
        )
    if disagreements:
        raise SystemExit("corpus and oracle disagree:\n  " + "\n  ".join(disagreements))

    timings: dict[str, float] = {"oracle": round(oracle_seconds, 1)}
    analyzer = Analyzer()
    started = time.perf_counter()
    for row, path in zip(rows, paths, strict=True):
        report = analyzer.analyze_path(path, row["sample"])
        rules = sorted({f.rule for f in report.findings if f.severity > 0})
        row["maa_verdict"] = report.verdict.value
        row["tools"]["maa"] = {
            "outcome": "clean" if report.verdict.value == "safe" else "flagged",
            "detail": f"{report.verdict.value}: {', '.join(rules)}" if rules else "",
        }
    timings["maa"] = round(time.perf_counter() - started, 2)

    versions: dict[str, str] = {"model-artifact-analyzer": __version__}
    if with_references:
        with tempfile.TemporaryDirectory(prefix="maa_refs_") as scratch:
            for tool, (distribution, runner) in TOOLS.items():
                version = installed_version(distribution)
                if version is None:
                    raise SystemExit(f"{distribution} is not installed; see requirements-eval.txt")
                versions[distribution] = version
                started = time.perf_counter()
                for row, path in zip(rows, paths, strict=True):
                    outcome, detail = runner(path)
                    row["tools"][tool] = {"outcome": outcome, "detail": detail}
                timings[tool] = round(time.perf_counter() - started, 2)
            if any(Path(scratch).iterdir()):
                raise SystemExit("a reference scanner left files behind")
    for distribution in ("torch", "numpy", "scipy", "scikit-learn", "joblib"):
        versions[distribution] = installed_version(distribution) or "missing"

    tools = [t for t in TOOL_ORDER if t in rows[0]["tools"]]
    summary: dict[str, Any] = {}
    for key, _ in GROUPS:
        members = [r for r in rows if _group(r) == key]
        block: dict[str, Any] = {"n": len(members)}
        for tool in tools:
            counts = {"flagged": 0, "clean": 0, "error": 0, "skipped": 0}
            for row in members:
                counts[row["tools"][tool]["outcome"]] += 1
            block[tool] = counts
        block["maa_verdicts"] = {
            verdict: sum(r["maa_verdict"] == verdict for r in members)
            for verdict in ("unsafe", "suspicious", "safe")
        }
        summary[key] = block

    families: dict[str, dict[str, int]] = {}
    for row in rows:
        if row["label"] != "malicious":
            continue
        fam = families.setdefault(row["family"], {"n": 0, **dict.fromkeys(tools, 0)})
        fam["n"] += 1
        for tool in tools:
            fam[tool] += row["tools"][tool]["outcome"] == "flagged"

    return {
        "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        "command": "python -m evaluation.run --write",
        "environment": {
            "os": platform.system(),
            "python": platform.python_version(),
            "versions": versions,
        },
        "timings_seconds": timings,
        "tools": tools,
        "summary": summary,
        "families": dict(sorted(families.items())),
        "samples": rows,
    }


# ----------------------------------------------------------------- reporting


def _pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.1f}%)" if whole else "0/0"


def render_markdown(result: dict[str, Any]) -> str:
    tools: list[str] = result["tools"]
    summary = result["summary"]
    env = result["environment"]
    lines = [
        "# Evaluation results",
        "",
        "Generated by `python -m evaluation.run --write`. Do not edit by hand.",
        "",
        f"- Date: {result['date']}",
        f"- Platform: {env['os']}, Python {env['python']}",
        "- Versions: " + ", ".join(f"{k} {v}" for k, v in env["versions"].items()),
        f"- Corpus: {len(result['samples'])} files, "
        + ", ".join(f"{summary[k]['n']} {label.lower()}" for k, label in GROUPS),
        "- Wall time in seconds: "
        + ", ".join(f"{k} {v}" for k, v in result["timings_seconds"].items()),
        "",
        "Labels come from loading every file in an isolated child process and checking for",
        "the marker file. `flagged` means the tool reported the file as dangerous. For `maa`",
        "that is any verdict other than `safe`.",
        "",
        "## Detection on malicious samples",
        "",
        "| Tool | Flagged | Failed with an error | Skipped as unsupported | Reported clean |",
        "|---|---|---|---|---|",
    ]
    mal = summary["malicious"]
    for tool in tools:
        c = mal[tool]
        lines.append(
            f"| {tool} | {_pct(c['flagged'], mal['n'])} | {c['error']} | {c['skipped']} | {c['clean']} |"
        )
    v = mal["maa_verdicts"]
    lines += [
        "",
        f"`maa` verdicts on the {mal['n']} malicious samples: {v['unsafe']} unsafe, "
        f"{v['suspicious']} suspicious, {v['safe']} safe.",
        "",
        "## False positives on benign samples",
        "",
        "| Tool | " + " | ".join(label for key, label in GROUPS[1:]) + " |",
        "|---|" + "---|" * (len(GROUPS) - 1),
    ]
    for tool in tools:
        cells = []
        for key, _ in GROUPS[1:]:
            c = summary[key][tool]
            extra = []
            if c["error"]:
                extra.append(f"{c['error']} errors")
            if c["skipped"]:
                extra.append(f"{c['skipped']} skipped")
            suffix = f"; {', '.join(extra)}" if extra else ""
            cells.append(f"{_pct(c['flagged'], summary[key]['n'])}{suffix}")
        lines.append(f"| {tool} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Detection by technique family",
        "",
        "| Family | Samples | " + " | ".join(tools) + " |",
        "|---|---|" + "---|" * len(tools),
    ]
    for family, counts in result["families"].items():
        lines.append(
            f"| {family} | {counts['n']} | " + " | ".join(str(counts[t]) for t in tools) + " |"
        )

    lines += ["", "## Malicious samples not flagged", ""]
    for tool in tools:
        missed = [
            r
            for r in result["samples"]
            if r["label"] == "malicious" and r["tools"][tool]["outcome"] != "flagged"
        ]
        lines.append(f"### {tool}: {len(missed)}")
        lines.append("")
        for row in missed:
            t = row["tools"][tool]
            detail = f" ({t['detail']})" if t["detail"] else ""
            lines.append(f"- `{row['sample']}`: {t['outcome']}{detail}. {row['technique']}")
        if missed:
            lines.append("")

    lines += ["## Benign samples flagged", ""]
    for tool in tools:
        flagged = [
            r
            for r in result["samples"]
            if r["label"] == "benign" and r["tools"][tool]["outcome"] == "flagged"
        ]
        lines.append(f"### {tool}: {len(flagged)}")
        lines.append("")
        for row in flagged:
            detail = row["tools"][tool]["detail"]
            lines.append(f"- `{row['sample']}`: {detail}. {row['technique']}")
        if flagged:
            lines.append("")

    def outcome_cells(row: dict[str, Any]) -> str:
        return " | ".join(
            row["maa_verdict"] if tool == "maa" else row["tools"][tool]["outcome"] for tool in tools
        )

    lines += [
        "## Every malicious sample",
        "",
        "Source keys are resolved in [docs/EVASIONS.md](../../docs/EVASIONS.md).",
        "",
        "| Sample | Technique | Source | " + " | ".join(tools) + " |",
        "|---|---|---|" + "---|" * len(tools),
    ]
    for row in result["samples"]:
        if row["label"] == "malicious":
            name = row["sample"].split("/", 1)[1]
            lines.append(
                f"| `{name}` | {row['technique']} | {row['source']} | {outcome_cells(row)} |"
            )
    lines += [
        "",
        "## Every benign sample",
        "",
        "| Sample | Content | " + " | ".join(tools) + " |",
        "|---|---|" + "---|" * len(tools),
    ]
    for row in result["samples"]:
        if row["label"] == "benign":
            lines.append(f"| `{row['sample']}` | {row['technique']} | {outcome_cells(row)} |")
    return "\n".join(lines) + "\n"


def expected_from(result: dict[str, Any]) -> dict[str, list[str]]:
    return {r["sample"]: [r["label"], r["maa_verdict"]] for r in result["samples"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="refresh evaluation/results/")
    parser.add_argument("--check", action="store_true", help="compare with expected.json")
    parser.add_argument("--skip-references", action="store_true", help="only run maa")
    parser.add_argument("--corpus-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.corpus_dir is not None:
        result = evaluate(args.corpus_dir, not args.skip_references)
    else:
        with tempfile.TemporaryDirectory(prefix="maa_corpus_") as tmp:
            result = evaluate(Path(tmp), not args.skip_references)

    markdown = render_markdown(result)
    print(markdown.split("## Detection by technique family")[0].rstrip())

    status = 0
    if args.check:
        expected = json.loads((RESULTS_DIR / "expected.json").read_text(encoding="utf-8"))
        actual = expected_from(result)
        drift = [
            f"{name}: expected {expected.get(name)}, got {actual.get(name)}"
            for name in sorted(set(expected) | set(actual))
            if expected.get(name) != actual.get(name)
        ]
        if drift:
            print("\nDRIFT against evaluation/results/expected.json:", file=sys.stderr)
            for line in drift:
                print(f"  {line}", file=sys.stderr)
            status = 1
        else:
            print(f"\ncheck passed: {len(actual)} labels and maa verdicts match expected.json")
    if args.write:
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "results.json").write_text(
            json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        (RESULTS_DIR / "RESULTS.md").write_text(markdown, encoding="utf-8", newline="\n")
        (RESULTS_DIR / "expected.json").write_text(
            json.dumps(expected_from(result), indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"\nwrote {RESULTS_DIR.name}/results.json, RESULTS.md and expected.json")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
