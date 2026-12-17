# Design decisions

Short notes on the choices that shape the tool, and on what was considered and rejected.

## 1. Interpret the stream, do not list its names

A pickle is a program. Listing the names it imports answers "which objects are
mentioned"; the security question is "which objects are called, with what". The two
differ in both directions:

- a call can happen with no call opcode aimed at the dangerous name (`getattr` chains,
  `functools.partial`, a `__setstate__` planted by `BUILD`);
- a dangerous-looking string can be plain data (a dataset of shell commands, a pickle
  stored as bytes).

So the core is an abstract interpreter ([interp.py](../src/model_artifact_analyzer/interp.py)).
It runs the same stack, mark stack and memo as the unpickler over symbolic values
([values.py](../src/model_artifact_analyzer/values.py)). `GLOBAL` pushes a name, `REDUCE`
pushes "the result of calling X with these arguments" and records the call. Because the
values flow through the stack and the memo like real ones, obfuscation by reordering,
duplication or memo round trips costs nothing to see through.

The abstraction is deliberately coarse. There are no loops or branches in pickle, so one
linear pass is exact for the stack discipline; the only approximation is at calls, whose
results are opaque unless the callee is modelled (decision 4).

## 2. Own opcode decoder, written against the unpickler

`pickletools.genops` is the obvious parser and the wrong one: it is stricter than
`_pickle.c`, and every place where it raises while the loader continues is a place where
a scanner goes blind after the payload has run. The decoder
([opcodes.py](../src/model_artifact_analyzer/opcodes.py)) follows what the loader accepts,
and the interpreter keeps every finding made before the point where a stream breaks.

A property-based test checks the decoder against `pickletools` on well-formed pickles
(same opcodes, same offsets, same arguments), and another checks that the abstract result
of interpreting `pickle.dumps(x)` equals `x` for generated data at every protocol.

## 3. Allowlist with three permissions, fail closed

A denylist has to enumerate what is dangerous and is wrong, silently, when it misses
something. An allowlist has to enumerate what is fine and is wrong, loudly, when it
misses something. For a gate in front of `torch.load` the second failure mode is the
acceptable one.

"On the allowlist" is not one bit. Three permissions exist
([policy.py](../src/model_artifact_analyzer/policy.py)):

- `REF`: the object may be imported and stored (`numpy.float64`, `numpy.log1p`);
- `NEW`: the class may be instantiated without running `__init__` (`NEWOBJ`,
  `copyreg._reconstructor`);
- `CALL`: the object may be called with arguments (`REDUCE`, `OBJ`, `INST`).

A pure-Python scikit-learn estimator is `NEW` only: a loader builds it with
`object.__new__` and then calls its `__setstate__`. Calling the class with attacker-chosen
arguments is a different operation and is not accepted. The same split is why
`numpy.memmap` (whose constructor creates files) can never ride in on "numpy is trusted".

The sink table exists only to choose between `suspicious` and `unsafe` and to word the
message. Removing it would not turn any verdict into `safe`.

## 4. Model the helpers that take a callable or a name

Some functions that must be allowed do nothing but forward to something else:
`getattr`, `copyreg._reconstructor`, `copyreg.__newobj__`, `functools.partial`,
NumPy's `_ufunc_reconstruct(module, name)`, PyTorch's `_rebuild_from_type_v2(func, ...)`
and `torch.storage._load_from_bytes(bytes)`. Allowing them as black boxes would make each
one a universal bypass. Each has a small model that reproduces its effect on symbolic
values, so the object finally imported, constructed or called goes through the policy
like any other. The nested bytes of `_load_from_bytes` are analysed recursively as an
artifact.

This is also where the explanations come from: the report can say `os.system` was
"reached via `getattr(os, 'system')` at offset 64" because the model produced that value.

## 5. Generated inventory for scikit-learn and `torch.nn`

Nobody can hand-review two thousand estimator and layer classes. The inventory
([tools/build_inventory.py](../tools/build_inventory.py)) is derived from the installed
libraries by rule: pure-Python classes whose `__new__` is a builtin get `NEW`; types in
compiled modules get `NEW` and `CALL` because their `__reduce__` calls the type; generated
unpickle helpers get `CALL`; other functions get `REF` only. It is generated from the
libraries, never from sample files, and the JSON it produces is shipped and versioned.

The cost is stated in the README: the unpickling hooks of those classes are trusted by
rule. The alternative, a namespace wildcard such as "anything under `sklearn.`", was
rejected because it would also admit every function in the package.

## 6. Detect formats by content, read containers leniently

`torch.load` and `numpy.load` dispatch on magic bytes and fall back to unpickling, so the
analyzer never looks at the extension when a file is given explicitly. The ZIP reader
([containers.py](../src/model_artifact_analyzer/containers.py)) trusts the central
directory and ignores CRC values, local header names and flag bits, because that is what
the lenient reader on the loading side does. A scanner must be at least as tolerant as
the loader it protects; where it cannot be (7z, tar, unknown compression) it says
`suspicious`.

joblib needs the interpreter and the format driver to cooperate: array bytes are written
inline in the pickle stream after a `BUILD`, and an object array is a second pickle in
the same place. The driver reads shape, dtype and alignment from the symbolic state to
skip exactly the right number of bytes, and fails closed when it cannot.

## 7. No dependencies, bounded work

The tool imports only the standard library. It would be absurd for a scanner to require
the 200 MB framework whose loader it is guarding, and every dependency is attack surface
in a tool that parses hostile input. Even the `.npy` header is parsed by a small
recursive-descent parser instead of `ast.literal_eval`, so that analysis never reaches
the compiler; that is what lets a test assert, with an audit hook, that no `compile`
event occurs.

Hostile input is bounded: an opcode budget, a decompression limit, a nesting limit, an
entry limit for archives, depth-limited rendering of values (shared structure is never
expanded), and large binary arguments are never copied out of the file. Hitting a limit
yields `suspicious`.

## 8. Three verdicts, not two

`suspicious` and `unsafe` both fail a pipeline by default. They are kept apart because
they call for different reactions: `unsafe` means do not load this; `suspicious` means the
tool cannot vouch for it, and the usual resolution is to look at the one class named in
the finding and pass `--trust` for it. Folding them together would make every custom
model look like an attack.

## Rejected

- **Load in a sandbox and watch.** Dynamic analysis sees one execution path on one
  platform, needs the libraries installed, and makes the scanner itself the thing that
  runs the payload. It is how the evaluation establishes ground truth, where the payloads
  are known to be harmless; it is not how an untrusted file should be judged.
- **Reuse `pickle.Unpickler` with a restricted `find_class`.** Tempting and unsafe as an
  analysis technique: it still constructs real objects and runs real `__setstate__`
  methods of whatever is allowed.
- **Classifier over opcode statistics.** No explanation, no guarantee, and an attacker
  controls every feature.
- **Rewriting or "disarming" the artifact.** Out of scope. The right fix for an untrusted
  pickle is a format without code, such as safetensors.
