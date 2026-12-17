# Threat model

## What is protected

A machine (developer laptop, CI runner, training or inference host) that is about to open
a model artifact with `pickle.load`, `torch.load`, `joblib.load` or
`numpy.load(allow_pickle=True)`.

## Attacker

Controls the bytes of the artifact completely: a model downloaded from a hub, attached to
an issue, pulled from a bucket someone else can write to, or produced by a compromised
training job. The attacker knows this tool and its allowlist, can craft streams by hand,
and wants code execution, file modification or tampering with interpreter state at load
time.

The attacker does not control the Python environment that loads the file. If they can
install packages or change the modules that allowlisted names resolve to, they do not
need a pickle.

## What the analyzer asserts

For a `safe` verdict:

1. every pickle stream a supported loader would read from this file was decoded to its
   `STOP` opcode;
2. every object those streams import is on the allowlist;
3. every construction or call they perform is of an allowlisted object, in the mode it
   was reviewed for, with any callable or name it forwards to checked in turn;
4. no opcode applies state or items to an imported object.

It follows that loading runs only the constructors, reconstructors and unpickling hooks
of the allowlisted libraries. The claim is exactly as strong as that allowlist and as the
agreement between this interpreter and the real one.

For the analyzer itself: it never deserializes, imports or evaluates anything taken from
the artifact. This is tested three ways in
[tests/test_never_loads.py](../tests/test_never_loads.py) (source inspection, audit hook
in a fresh interpreter, marker files).

## Fail-closed behaviour

| Situation | Verdict |
|---|---|
| Stream ends early, invalid opcode, stack or memo error | `suspicious` (plus whatever was found before that point) |
| Class or function not on the allowlist | `suspicious` |
| Module or attribute name computed at load time | `suspicious` |
| `copyreg` extension codes (`EXT1/2/4`) | `suspicious` |
| Call on an object the analysis cannot identify (bound method, persistent object) | `suspicious` |
| joblib array whose size cannot be derived | `suspicious` |
| 7z, tar, legacy joblib, unknown ZIP compression method | `suspicious` |
| Opcode budget, decompression limit or nesting limit exceeded | `suspicious` |
| Known sink referenced or called, `__setstate__` hijack, state applied to an import, introspection attribute read | `unsafe` |

## Out of scope

- **Behaviour after loading.** Backdoored weights, poisoned data, a model that stores a
  reference to a function and calls it at prediction time. References to non-allowlisted
  objects are reported, but the verdict is about the load.
- **Formats without a pickle.** ONNX, safetensors, GGUF, TensorFlow SavedModel, Keras and
  HDF5 (`Lambda` layers), TorchScript programs. Vulnerabilities in the parsers of those
  formats are a different class of problem.
- **Memory-safety bugs in loaders.** A crafted archive that exploits the native ZIP or
  tensor reader of a framework is not detected.
- **Custom unpicklers.** An application that overrides `find_class` or `persistent_load`
  has its own semantics. PyTorch's `persistent_load` is treated as returning opaque
  storage objects.
- **Time of check, time of use.** The file can change between the scan and the load.
  Scan the bytes you are going to load, or pin a digest.

## Residual risks, stated plainly

- **A gadget inside the allowlist.** If an allowlisted reconstructor or a `__setstate__`
  of an allowlisted class can be driven to execute code with crafted state, the analyzer
  will say `safe`. The hand-written entries were read for this; the generated
  scikit-learn and `torch.nn` entries are trusted by rule.
- **Version drift.** The allowlist names objects, not implementations. A future release
  of a library could make a listed function dangerous. The generated inventory records
  the versions it was built from, and the JSON report repeats them.
- **Interpreter divergence.** If this decoder or stack machine disagrees with CPython on
  some stream, the analysis is about a different program than the one the loader runs.
  The semantics are tested against CPython with generated data, and every decoding
  failure fails closed, but this is testing, not proof.
- **Denial of service.** Work is bounded by explicit limits. A hostile file can make the
  tool spend its opcode budget and return `suspicious`; it should not make it hang or
  exhaust memory, and property-based tests exercise arbitrary and mutated input for
  crashes.
- **Loader differences across versions.** One documented case in this repository:
  `torch.storage._load_from_bytes` refuses a nested malicious archive in torch 2.16 and
  loaded it in older releases. The analyzer takes the reading that reports more.

## Recommended use

Treat `maa` as a gate, not as permission. Prefer formats that cannot carry code
(safetensors for weights). Where a pickle has to be loaded, scan the exact bytes, keep the
default `--fail-on suspicious`, add `--trust` entries only for classes whose source you
control, and load with the narrowest loader available (`torch.load(weights_only=True)`).
