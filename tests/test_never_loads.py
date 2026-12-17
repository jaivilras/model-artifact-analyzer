"""The central property: analysing an artifact never loads it.

Three independent checks:

1. the package source does not import or call anything that deserializes,
   imports by name, or evaluates code;
2. in a clean interpreter with an audit hook installed, analysing every
   malicious sample raises none of the events a loader raises;
3. analysing every malicious sample leaves no marker file behind.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import model_artifact_analyzer
from evaluation.corpus.handcrafted import handcrafted
from evaluation.corpus.sample import CANARY
from model_artifact_analyzer import Analyzer, Verdict

PACKAGE = Path(model_artifact_analyzer.__file__).parent
REPO = Path(__file__).resolve().parents[1]

ALLOWED_IMPORTS = {
    "__future__",
    "_compat_pickle",  # two dictionaries of Python 2 names, no code
    "argparse",
    "bz2",
    "codecs",
    "collections",
    "dataclasses",
    "enum",
    "functools",
    "importlib",  # importlib.resources only, to read the bundled inventory
    "json",
    "lzma",
    "mmap",
    "os",
    "pathlib",
    "re",
    "struct",
    "sys",
    "typing",
    "warnings",
    "zlib",
}
FORBIDDEN_NAMES = {"eval", "exec", "compile", "__import__"}
FORBIDDEN_ATTRS = {"import_module", "__import__", "loads", "load", "literal_eval"}


def _sources() -> list[Path]:
    files = sorted(PACKAGE.glob("*.py"))
    assert len(files) >= 10
    return files


@pytest.mark.parametrize("path", _sources(), ids=lambda p: p.name)
def test_source_has_no_loading_or_evaluation_primitive(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            roots = set() if node.level else {(node.module or "").split(".")[0]}
            if node.module == "importlib":
                assert {alias.name for alias in node.names} == {"resources"}
        else:
            roots = set()
        assert roots <= ALLOWED_IMPORTS, f"{path.name} imports {roots - ALLOWED_IMPORTS}"
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in FORBIDDEN_NAMES, f"{path.name} calls {func.id}"
            elif isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_ATTRS:
                # json.loads on the bundled inventory, and nothing else.
                assert (path.name, func.attr) == ("policy.py", "loads"), (
                    f"{path.name} calls {func.attr}"
                )


_AUDIT_SCRIPT = r"""
import json, sys
from evaluation.corpus.handcrafted import handcrafted
from model_artifact_analyzer import Analyzer
from tests import test_formats as containers

analyzer = Analyzer()
hostile = [s.data for s in handcrafted()]
hostile += [
    containers._torch_zip(containers.PAYLOAD),
    containers._legacy(containers.PAYLOAD),
    containers._joblib_array("O8", (1,), containers.PAYLOAD),
    containers.npy("'|O'", containers.PAYLOAD),
    __import__("gzip").compress(containers.PAYLOAD),
    __import__("lzma").compress(containers.PAYLOAD),
    __import__("bz2").compress(containers.PAYLOAD),
]
# Warm up on benign input of every format so lazy imports are out of the way.
for warm in (b"\x80\x02cacme\nThing\n.", containers._torch_zip(containers.BENIGN), containers.npy("'<f8'", b"")):
    analyzer.analyze_bytes(warm)
before = set(sys.modules)

LOADER_EVENTS = (
    "pickle.find_class", "import", "exec", "compile", "marshal.loads", "os.system",
    "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "subprocess.Popen", "ctypes.dlopen",
    "socket.connect", "open", "os.remove", "os.rename", "os.mkdir", "shutil.copyfile",
)
seen = []
armed = True
def hook(event, args):
    if armed and event.startswith(LOADER_EVENTS):
        seen.append([event, repr(args)[:120]])
sys.addaudithook(hook)

verdicts = [analyzer.analyze_bytes(data).verdict.value for data in hostile]
armed = False
print(json.dumps({
    "events": seen,
    "verdicts": sorted(set(verdicts)),
    "count": len(hostile),
    "new_modules": sorted(set(sys.modules) - before),
}))
"""


def test_no_loader_event_is_raised_while_analysing_hostile_input() -> None:
    done = subprocess.run(
        [sys.executable, "-c", _AUDIT_SCRIPT],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    observed = json.loads(done.stdout.strip().splitlines()[-1])
    assert observed["count"] >= 50
    assert observed["verdicts"] == ["unsafe"]
    assert observed["events"] == []
    assert observed["new_modules"] == []


def test_analysis_leaves_no_marker_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    analyzer = Analyzer()
    for sample in handcrafted():
        target = tmp_path / sample.name
        target.write_bytes(sample.data)
        assert analyzer.analyze_path(target).verdict is Verdict.UNSAFE
    assert not (tmp_path / CANARY).exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(s.name for s in handcrafted())


def test_gadget_modules_named_by_samples_are_not_imported() -> None:
    probe = (
        "import sys\n"
        "from evaluation.corpus.handcrafted import handcrafted\n"
        "from model_artifact_analyzer import Analyzer\n"
        "a = Analyzer()\n"
        "[a.analyze_bytes(s.data) for s in handcrafted()]\n"
        "print(sorted(m for m in ('pip','timeit','cProfile','profile','trace','bdb','pydoc',"
        "'runpy','code','uuid','commands','pickle','_pickle') if m in sys.modules))\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / "src")]))
    done = subprocess.run(
        [sys.executable, "-S", "-c", probe],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
