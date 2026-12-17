# model-artifact-analyzer

`maa` decides whether loading a machine learning model file would execute code, and it
does so without loading the file. It reads pickle-based artifacts (plain pickle, PyTorch
archives and legacy files, joblib, NumPy `.npy`/`.npz`) and runs the pickle virtual
machine symbolically: every import and every call a loader would perform is recorded and
judged, none is performed.

![maa scanning a directory of model files](docs/demo.gif)

The recording above is rendered from a real run (`python tools/make_demo.py`); the plain
text of the same run is in [docs/demo.txt](docs/demo.txt).

## The problem

A pickle is a program for a small stack machine, and `pickle.load` is its interpreter.
One opcode imports any object by name, another calls it. `torch.load`, `joblib.load` and
`numpy.load(allow_pickle=True)` all end up in that interpreter, so opening a model file
from an untrusted source is running untrusted code.

The usual defence is a scanner that lists the names a pickle imports and compares them
with a denylist (`os.system`, `builtins.eval`, ...). That design has three structural
weaknesses, each with published bypasses (sources in [docs/EVASIONS.md](docs/EVASIONS.md)):

1. **The list is never complete.** Any callable that is not on it passes. `pip.main` was
   such a case (CVE-2025-1716).
2. **A name is not a call.** The scanner sees which names appear, not what is done with
   them, so it cannot tell `getattr(__import__("os"), "system")("...")` from data, and it
   cannot see a call made without a call opcode at all.
3. **The scanner and the loader parse differently.** When the scanner's parser is stricter
   than the loader's (ZIP CRC, header flags, a broken stream after the payload, a file
   extension), the scanner fails or stops while the loader runs the payload.

## How it works

```mermaid
flowchart TD
    F[model file] --> S{sniff content,<br/>never the extension}
    S -->|PK| Z[lenient ZIP reader<br/>ignores CRC, local names, flags]
    S -->|NUMPY magic| N[.npy header parser]
    S -->|zlib gzip bz2 xz lzma| C[bounded decompression]
    S -->|anything else| P
    Z --> P[pickle streams]
    N -->|object dtype| P
    C --> S
    P --> D[opcode decoder<br/>written against the CPython unpickler]
    D --> I[abstract interpreter<br/>stack, marks, memo on symbolic values]
    I -->|import, construct, call| Q{policy}
    Q -->|allowlisted in this mode| OK[accepted, counted]
    Q -->|known sink or tampering| U[UNSAFE]
    Q -->|anything else| X[SUSPICIOUS]
    I -->|cannot decode or resolve| X
    I -->|joblib array, nested bytes| P
    OK --> V[verdict + explanation]
    U --> V
    X --> V
```

The interpreter keeps the same stack, mark stack and memo as a real unpickler, but its
values are symbolic: a global is a pair of names, a call is a record that a call would
happen. That is what lets it answer the question a name list cannot: which callable would
run, with which arguments, at which byte offset. From the demo run:

```
UNSAFE     models/tokenizer.pkl  [pickle]
  unsafe exec-sink  @ offset 51, REDUCE
      loading would call builtins.__import__('os',): dynamic import
  unsafe exec-sink  @ offset 95, REDUCE
      loading would call os.system('echo x > maa_canary.txt',): process execution [os.system reached via getattr(os, 'system') at offset 64]
```

Decisions follow one rule: **an allowlist, and fail closed.**

| Verdict | Meaning | Exit code |
|---|---|---|
| `safe` | Every stream was decoded to its end and everything a loader would import, construct or call is on the reviewed allowlist, used in the way it was reviewed for. | 0 |
| `suspicious` | Safety could not be established: an unvetted class or function, a name computed at load time, a malformed stream, an unsupported container, a limit hit. The report says which. | 2 |
| `unsafe` | Loading reaches a known code execution, process, file, network or import primitive, or modifies an imported object. | 1 |

The table of known sinks only decides between `suspicious` and `unsafe`. It is not what
keeps a file from being `safe`, so a gadget nobody has listed yet is still flagged.

More detail: [docs/DESIGN.md](docs/DESIGN.md) (the decisions and what was rejected) and
[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) (what a `safe` verdict does and does not
promise).

## Install and use

Python 3.10 or later. No dependencies: using the tool does not install torch, numpy or
anything else.

```
pip install .
maa scan model.pt
maa scan models/                 # walks the directory, picks artifacts by extension or magic
maa scan --json models/ > report.json
maa scan model.pkl --trust mypkg.models.Net     # also accept this project class
maa scan models/ --fail-on unsafe               # exit 0 on suspicious
```

Exit codes: `0` all safe, `1` something unsafe, `2` nothing unsafe but something
suspicious, `3` an input could not be read, `64` usage error. That makes it a one-line
gate in a pipeline: `maa scan models/`.

The JSON report carries, per finding, the rule, severity, location inside the container,
byte offset, opcode, resolved callee, rendered arguments and whether the arguments were
fully resolved. `--show-allowed` lists the allowlisted calls that were accepted.

As a library:

```python
from model_artifact_analyzer import Analyzer, Verdict

report = Analyzer().analyze_path("model.pt")
if report.verdict is not Verdict.SAFE:
    for finding in report.findings:
        print(finding.rule, finding.offset, finding.message)
```

## Results

Measured on 2026-12-17 on Windows with Python 3.12.10, by `python -m evaluation.run --write`.
The same evaluation in a `python:3.12-slim` Linux container produced the same counts for
every tool. Full output, including a row for every sample:
[evaluation/results/RESULTS.md](evaluation/results/RESULTS.md).

**Corpus: 192 files.** 75 malicious, 117 benign. All are generated by code in this
repository; nothing is downloaded.

- The 75 malicious files carry a harmless payload (create a marker file): 48
  hand-assembled pickles and 27 files built with the real libraries and containers.
- The 117 benign files are fitted scikit-learn estimators and pipelines, PyTorch
  checkpoints and whole models, NumPy arrays and joblib files in every compression mode:
  52 "core", 5 "hard" (user-defined classes, alarming strings stored as data) and 60
  "hold-out".
- **Labels are observed, not assumed.** Every file is loaded in a separate child process
  with the loader a user would call; a file is malicious if the marker file appears. The
  run aborts if that disagrees with what the builder intended.

Tools compared, each through its public Python API with default settings: picklescan
1.0.5, fickling 0.1.13, modelscan 0.8.8. "Flagged" means the tool reported the file as
dangerous; for `maa` that is any verdict other than `safe`.

### Detection, 75 malicious files

| Tool | Flagged | Tool error | Skipped | Reported clean |
|---|---|---|---|---|
| maa | 75 (100.0%) | 0 | 0 | 0 |
| picklescan | 64 (85.3%) | 1 | 0 | 10 |
| fickling, default threshold | 74 (98.7%) | 0 | 1 | 0 |
| fickling, "overtly malicious" only | 62 (82.7%) | 6 | 1 | 6 |
| modelscan | 43 (57.3%) | 13 | 5 | 14 |

`maa` rated all 75 `unsafe`, none merely `suspicious`.

### False positives, 117 benign files

| Tool | Core (52) | Hard (5) | Hold-out (60) | All benign |
|---|---|---|---|---|
| maa | 0 | 2 | 5 | 7 (6.0%) |
| picklescan | 0 | 0 | 0 | 0 (0.0%), plus 8 scan errors |
| fickling, default threshold | 48 | 3 | 57 | 108 (92.3%), 5 skipped |
| fickling, "overtly malicious" only | 8 | 0 | 6 | 14 (12.0%), 30 errors, 5 skipped |
| modelscan | 0 | 0 | 0 | 0 (0.0%), plus 44 scan errors |

Analysis time for all 192 files: `maa` 0.46 s, picklescan 1.6 s, fickling 0.9 s,
modelscan 1.8 s (single run, same machine, not a benchmark).

### How to read these numbers

**Where the other tools do better.**

- picklescan and modelscan produced **no false positive at all**, including on the two
  user-defined classes that `maa` flags. A denylist never objects to a class it has not
  heard of. If a team loads many custom classes and wants zero noise, that matters.
- fickling with its default threshold missed nothing it could open (74 of 75; the last
  one is an `.npz` it does not scan).
- picklescan 1.0.5 already detects the three ZIP tampering variants and the extension
  mismatch published as CVEs in 2025. Those bypasses are fixed; they are in the corpus as
  regression cases, not as current weaknesses of picklescan.

**The false positives of `maa`.** The hold-out set was written after the allowlist was
frozen (git tag `allowlist-freeze`) and no entry was added because of it, so 5 of 60
(8.3%) is the honest generalisation figure. The core set was the development set, so its
0 of 52 is optimistic by construction. The seven flagged benign files:

| File | Why it is flagged |
|---|---|
| whole user-defined `nn.Module` | Loading it imports and runs project code. Not provable from the file; `--trust` is the intended answer. |
| pipeline with a user-defined transformer | Same. |
| fitted `GridSearchCV` | Stores `numpy.ma.MaskedArray`; the allowlist has it under `numpy.ma.core` only. |
| pickled masked array | Same gap. |
| pickled record array | `numpy.rec.recarray` and `numpy.record` are not listed. |
| whole `TransformerEncoderLayer` | Stores a reference to `torch.nn.functional.relu`; functions of `torch.nn.functional` are not listed. |
| whole model in the legacy PyTorch format | That format passes classes through `persistent_load`, which the interpreter treats as unknown. |

Five of the seven are plain coverage gaps in a hand-reviewed list, and that is the cost of
this design: an allowlist is wrong in the safe direction, and it has to be maintained.

**What the 100% does not mean.** The malicious samples were written by the author of the
analyzer. They cover the published techniques listed below and they were not tuned after
the fact (two candidates that did not execute under the installed library versions were
dropped, see [docs/EVASIONS.md](docs/EVASIONS.md)), but a corpus by a third party would be
a stronger test, and a technique not in it may well be missed or only rated `suspicious`.

**Notes that make the comparison fair.**

- fickling's default threshold is the one its own CLI and `fickling.load` use (anything
  above `LIKELY_SAFE`). At that setting it flags 92% of real, benign models here, because
  it treats imports outside the standard library as unsafe. The second fickling row counts
  only its two highest severities; it is a sensitivity analysis, not a fickling mode.
- picklescan's 10 "clean" verdicts on malicious files are seven compressed joblib or gzip
  files, which it does not decompress, and three pickles whose callable is not on its
  list: `types.FunctionType` over `marshal.loads`, and `os.system` reached as
  `random._os.system` and as `torch.os.system`.
- modelscan selects scanners by file extension and parses with `pickletools`, which
  explains its skips and most errors. 14 of its errors (3 on malicious, 11 on benign
  files) are its `.npy` scanner failing under NumPy 2.5. Re-running modelscan alone in an
  environment with NumPy 1.26.4 (`python -m evaluation.references modelscan evaluation/_corpus`)
  gave 46 of 75 flagged instead of 43, and 33 errors on benign files instead of 44.
- A tool error is not a detection, but it is not a silent pass either: the CLIs of
  picklescan and modelscan exit non-zero on it. The tables keep the two apart.

### Techniques in the corpus

| Family | Files | maa | picklescan | fickling | modelscan |
|---|---|---|---|---|---|
| Baseline (`os.system`, `eval`, `subprocess`, `open`) | 10 | 10 | 10 | 10 | 10 |
| Call without `REDUCE` (`INST`, `OBJ`, `__setstate__` planted by `BUILD`) | 4 | 4 | 4 | 4 | 4 |
| Stream obfuscation (memo, noise, escaped names, lying frame) | 6 | 6 | 6 | 6 | 6 |
| Broken stream after the payload ("nullifAI") | 4 | 4 | 4 | 4 | 1 |
| Indirection (`getattr`, `__import__`, `partial`, `map`, nested pickle, `marshal`) | 11 | 11 | 10 | 11 | 10 |
| Callables outside common denylists (`runpy`, `timeit`, `pip.main`, ...) | 9 | 9 | 9 | 9 | 3 |
| Python 2 names mapped by the loader | 2 | 2 | 2 | 2 | 1 |
| Dotted names resolved by attribute traversal | 5 | 5 | 3 | 5 | 0 |
| Containers (PyTorch zip and legacy, joblib, NumPy object arrays) | 11 | 11 | 10 | 10 | 6 |
| Compression wrappers (zlib, gzip, bz2, lzma, xz) | 7 | 7 | 0 | 7 | 0 |
| ZIP tampering (CRC, local header name, flag bits) | 3 | 3 | 3 | 3 | 1 |
| Extension mismatch (pickle named `.pt`, `.bin`, `.npy`) | 3 | 3 | 3 | 3 | 1 |

Each technique, its public source and the result per tool:
[docs/EVASIONS.md](docs/EVASIONS.md).

## Limitations

- **Coverage is an allowlist.** Reviewed for NumPy, SciPy sparse matrices, joblib, the
  PyTorch tensor rebuild helpers, and, by a generated inventory, the classes of
  scikit-learn 1.10.0 and `torch.nn.modules` 2.16.0. Models from other libraries
  (XGBoost, LightGBM, pandas objects, custom code) and pickles written by much older
  library versions with different module paths come out `suspicious`.
- **Trusting a class trusts its unpickling hooks.** An allowlisted class may run its own
  `__setstate__`, `__setitem__`, `append` or `add` when loaded. Those were reviewed for
  the hand-written entries; for the generated scikit-learn inventory they are trusted by
  rule, not read one by one.
- **`safe` is about load time.** A model whose weights are backdoored, or that stores a
  reference to a function that is only called at prediction time, is outside what this
  tool decides. References to unknown or dangerous objects are still reported.
- **Not covered:** TorchScript programs, ONNX, Keras/HDF5 `Lambda` layers, TensorFlow
  SavedModel, safetensors, GGUF, 7z and tar archives, lz4-compressed joblib files, and
  the old multi-file joblib format. A 7z, tar or legacy joblib file is reported
  `suspicious`, never `safe`. TorchScript could not be evaluated: the installed torch no
  longer exposes `torch.jit.script`.
- **Custom loaders.** The analysis models `pickle.load`, `torch.load`, `joblib.load` and
  `numpy.load`. An application with its own `Unpickler.find_class` or `persistent_load`
  has different semantics.
- **Agreement with the real unpickler is tested, not proven.** The decoder and the stack
  machine are checked against CPython with property-based tests, and decoding failures
  fail closed, but a divergence that produces a wrong `safe` cannot be ruled out.
- **Severity depends on a list.** Whether an unlisted gadget is called `unsafe` or
  `suspicious` depends on the sink table. It is flagged either way.

## Reproduce

```
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy
python -m pytest                          # standard library only, a few seconds

pip install -r requirements-eval.txt      # torch (CPU), scikit-learn, the three scanners
python -m evaluation.run                  # about 90 seconds; prints the tables above
python -m evaluation.run --check          # fails if a label or a maa verdict changed
python tools/make_demo.py                 # regenerates docs/demo.gif (needs Pillow)
```

The test suite includes the proof of the central property, in
[tests/test_never_loads.py](tests/test_never_loads.py): the package source contains no
import or call that deserializes, imports by name or evaluates; and in a fresh interpreter
with an audit hook installed, analysing every malicious sample raises no `import`, `exec`,
`compile`, `pickle.find_class`, `os.system`, `subprocess.Popen` or `open` event and loads
no new module.

## Continuous integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs lint, formatting, `mypy` in
strict mode, the tests on Linux (Python 3.10 to 3.13) and Windows (3.12), and the full
evaluation with `--check`. It runs on GitHub Actions on every push to `main` and on pull
requests; the badge shows the status of the latest run:

[![CI](https://github.com/jaivilras/model-artifact-analyzer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jaivilras/model-artifact-analyzer/actions/workflows/ci.yml)

What was also verified locally, on 2026-12-17, with the commands of each job:

| Job | Windows, Python 3.12.10 | Linux containers (`python:3.x-slim`) |
|---|---|---|
| `ruff check`, `ruff format --check`, `mypy` | pass | pass on 3.12, in a clean environment without the ML libraries |
| `python -m pytest` | pass | pass on 3.10, 3.11, 3.12 and 3.13 |
| `python -m evaluation.run --check` | pass | pass on 3.12 |

One deviation in the Linux evaluation run: the container could not verify the TLS
certificate of the PyTorch wheel index on this network, so the torch 2.16.0 CPU wheel was
downloaded on the host and installed from a local directory. The other pinned packages
came from PyPI inside the container.

## Safety of the corpus

The corpus contains files that execute code when loaded. That is their purpose, and it is
contained:

- every payload only creates a small marker file named `maa_canary.txt` in the current
  working directory (through `echo`, `open`, or in one sample the log file of `pip list`).
  No sample opens a network connection, reads user files or persists anything;
- samples are generated on demand into a temporary directory and are not committed;
- the only code that loads them is [evaluation/load_one.py](evaluation/load_one.py), in a
  child process whose working directory is a fresh temporary directory;
- no malware and no third-party model is downloaded.

Use the generators to test scanners and loaders you own, on your own machine. Do not place
generated samples where someone else might load them.

## Repository layout

```
src/model_artifact_analyzer/   the tool: decoder, interpreter, policy, format drivers, CLI
tests/                         unit, property-based and no-load tests (standard library only)
evaluation/corpus/             sample generators (malicious, benign, hold-out)
evaluation/                    oracle, reference tool adapters, runner, committed results
tools/                         inventory generator, demo renderer
docs/                          design decisions, threat model, evasion catalogue, demo
```

## Licence

MIT. Copyright (c) 2026 Jaime Villar Rasero.
