# Evasion techniques in the corpus

Every malicious sample exists because a technique is publicly documented or follows
directly from how the CPython unpickler behaves. This file says where each one comes from.
The result of every tool on every sample is in
[evaluation/results/RESULTS.md](../evaluation/results/RESULTS.md), in the table "Every
malicious sample"; its `Source` column uses the keys below.

All samples are produced by [evaluation/corpus/handcrafted.py](../evaluation/corpus/handcrafted.py)
(standard library only) and [evaluation/corpus/library_based.py](../evaluation/corpus/library_based.py)
(real PyTorch, joblib, NumPy and scikit-learn files). Each one was confirmed to execute
by loading it in an isolated child process.

## Sources

| Key | Source | What it documents |
|---|---|---|
| `cpython` | CPython, [`Lib/pickle.py`](https://github.com/python/cpython/blob/main/Lib/pickle.py) and the [pickle documentation](https://docs.python.org/3/library/pickle.html) | The semantics every sample relies on: `find_class`, `_instantiate` (`INST`, `OBJ`), `load_build` (`BUILD`), dotted names from protocol 4 |
| `compat` | CPython, [`Lib/_compat_pickle.py`](https://github.com/python/cpython/blob/main/Lib/_compat_pickle.py) | Python 2 module and attribute names that the unpickler rewrites below protocol 3 |
| `trailofbits` | Evan Sultanik, Trail of Bits, ["Never a dill moment: Exploiting machine learning pickle files"](https://blog.trailofbits.com/2021/03/15/never-a-dill-moment-exploiting-machine-learning-pickle-files/), 2021 | Injecting a payload into an existing model pickle so that the model still loads and works |
| `nullifai` | ReversingLabs, ["Malicious ML models discovered on Hugging Face platform"](https://www.reversinglabs.com/blog/rl-identifies-malware-ml-model-hosted-on-hugging-face), 2025 | "nullifAI": the payload sits at the start of the stream and the stream is broken afterwards; the loader runs the payload and then raises, a scanner that needs a valid stream reports nothing |
| `sonatype` | Sonatype, ["Bypassing picklescan: Sonatype discovers four vulnerabilities"](https://www.sonatype.com/blog/bypassing-picklescan-sonatype-discovers-four-vulnerabilities), 2025, and [GHSA-655q-fx9r-782v](https://github.com/advisories/GHSA-655q-fx9r-782v) | CVE-2025-1716 (`pip.main` as an unlisted callable), CVE-2025-1944 (ZIP file name tampering), CVE-2025-1945 (ZIP flag bits), CVE-2025-1889 (see "Not reproduced") |
| `jfrog` | JFrog, ["Unveiling 3 zero-day vulnerabilities in picklescan"](https://jfrog.com/blog/unveiling-3-zero-day-vulnerabilities-in-picklescan/), 2025 | CVE-2025-10155 (plain pickle with a PyTorch extension), CVE-2025-10156 (ZIP archive with bad CRC values), CVE-2025-10157 (submodule of a listed module) |
| `denylist` | No single source | The general consequence of a denylist: a callable that executes code and is not listed. The specific callables are standard library functions whose documented purpose is to run a statement or a command |

## Families

### Baseline

`REDUCE` applied to `os.system`, the platform module behind it (`nt` or `posix`),
`builtins.eval`, `builtins.exec`, `subprocess.getoutput`, `subprocess.call`, `os.popen`
and `builtins.open`. Every tool is expected to catch these, and every tool did.

### Calls without `REDUCE`

- `INST` and `OBJ` call their operand like `REDUCE` does (`_instantiate` in `pickle.py`).
- `BUILD` looks up `__setstate__` on the instance with `getattr`. If an earlier `BUILD`
  stored a callable under that name in the instance dictionary, the next `BUILD` calls
  it. The stream contains no call opcode whose target is `os.system`. One sample does
  this on a `collections.OrderedDict`, another on a scikit-learn estimator, so the only
  class that is constructed is one a scanner would consider normal.

The analyzer tracks the attributes that `BUILD` sets on each constructed object and
reports the second `BUILD` as a call (`setstate-hijack`).

### Stream obfuscation

Memo round trips, `DUP`/`POP` noise, a payload whose result is popped before an ordinary
dictionary is returned, module and attribute names spelled with `STRING` escapes
(`'\x6f\x73'`) or `UNICODE` escapes so that `os` and `system` never appear in the file, and
a `FRAME` opcode with a wrong length. Tools that execute the stack machine handle all of
these; a tool that searches for strings does not.

### Broken stream after the payload

Four variants of the nullifAI idea: an `X` opcode with no length inserted before `STOP`
(the case in the ReversingLabs write-up), a missing `STOP`, an invalid opcode, and a stack
underflow. modelscan 0.8.8 reports a parsing error for three of the four and flags one.

### Indirection

The callable is computed inside the stream instead of being named:
`getattr(__import__('os'), 'system')`, `importlib.import_module`, `sys.modules.get`,
`operator.attrgetter`, `operator.methodcaller`, `functools.partial`, `list(map(...))`,
a nested `pickle.loads` or `_pickle.loads` on bytes, a code object rebuilt with
`marshal.loads` and `types.FunctionType`, and a bound method of an object built in the
stream.

The analyzer models `getattr`, `__import__`, `import_module`, `functools.partial`,
`copyreg._reconstructor`, `copyreg.__newobj__` and two library helpers, so the report
names the object that is finally called. picklescan 1.0.5 reported the `marshal` sample
as clean.

### Callables outside common denylists

`runpy._run_code`, `timeit.timeit`, `cProfile.run`, `profile.run`, `trace.Trace().run`,
`bdb.Bdb().run`, `pydoc.pipepager`, `numpy.testing._private.utils.runstring` and
`pip.main`. The `pip.main` sample uses the callable of CVE-2025-1716 but only asks pip to
write a log file (`pip list --log`); it installs nothing.

picklescan 1.0.5 and fickling flagged all nine. modelscan 0.8.8 flagged three. In `maa`
all nine are in the sink table, which was written before the corpus; a gadget missing
from that table would be reported as `suspicious` instead of `unsafe`.

### Python 2 names

Below protocol 3 the unpickler rewrites names through `_compat_pickle`: `__builtin__.eval`
becomes `builtins.eval` and `commands.getoutput` becomes `subprocess.getoutput`. The
analyzer applies the same tables before judging a name.

### Dotted names

From protocol 4, `find_class` resolves a dotted name by attribute traversal, so
`('random', '_os.system')`, `('uuid', 'os.system')`, `('os.path', 'os.system')` and
`('torch', 'os.system')` all return `os.system` while naming a different module. The
`os.path` case is a variation of CVE-2025-10157 (the JFrog example is
`asyncio.unix_events`). One sample starts as protocol 2 and raises the protocol with a
second `PROTO` opcode before using the dotted name.

picklescan 1.0.5 reported `random._os.system` and `torch.os.system` as clean. modelscan
0.8.8 reported all five as clean.

### Containers

The payload inside a PyTorch archive (alone, inside a real checkpoint, and injected in
front of a real `data.pkl`), a deflate-compressed archive, a legacy PyTorch file, a NumPy
object array in `.npy` and `.npz`, an `.npy` header that spells the dtype `object`, a
joblib file, and a real scikit-learn model with injected opcodes.

One sample deserves a note: joblib stores an object-dtype array as a second, complete
pickle written right after the `BUILD` of its wrapper. In `mal_joblib_nested_object_array`
the main pickle is clean and the payload is in that second pickle. The analyzer follows
joblib's layout (shape, dtype, alignment padding) to find where each inline array ends
and where a nested pickle starts. picklescan 1.0.5 failed with a scan error on this file.

### Compression wrappers

`joblib.load` transparently opens zlib, gzip, bz2, lzma and xz files. Seven samples wrap
a payload that way. picklescan 1.0.5 reported all seven as clean and modelscan 0.8.8
failed with a parse error on six and skipped one; neither decompresses.

### ZIP tampering and extension mismatch

Zeroed CRC-32 fields (CVE-2025-10156), a local header file name that differs from the
central directory (CVE-2025-1944), the "encrypted" flag bit set on an unencrypted archive
(the class of CVE-2025-1945; the exact bit used here was chosen by testing what
`torch.load` still accepts), and a plain pickle named `.pt`, `.bin` or `.npy`
(CVE-2025-10155). picklescan 1.0.5 and fickling 0.1.13 detect all of them: these
bypasses are fixed. modelscan 0.8.8 flagged two of the six.

## Not reproduced

- **CVE-2025-1889** (a second pickle hidden in the archive under a non-standard
  extension and loaded by the first). Not built. The first pickle has to call something
  to load the second, and that call is what the analyzer would flag.
- **7z packaging** from the nullifAI samples. `torch.load` does not open 7z, so such a
  file cannot be given an observed label here. The analyzer reports a 7z file as
  `suspicious` because it does not unpack it.
- **`torch.storage._load_from_bytes` on a malicious archive.** Built and dropped: with
  torch 2.16.0 the helper refuses the nested archive, so the sample did not execute. The
  analyzer still analyses the nested bytes (see `tests`), which matters for older torch.
- **`('numpy', 'os.system')`.** Built and dropped: `numpy.os` does not exist in NumPy 2.5.
- **`posix_spawn`, `ctypes`, network payloads.** Left out on purpose: the corpus only
  uses payloads whose effect is a marker file.
