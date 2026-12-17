"""Decision policy: what a loader may import, construct and call.

The policy is an allowlist. An object that is not listed is never treated as
safe, whatever it is called. The separate table of known sinks only decides how
loudly a non-allowlisted object is reported (``unsafe`` instead of
``suspicious``); it is not what stands between an artifact and a ``safe``
verdict, so a gadget missing from it is still flagged.

Three permissions exist, because "this name may appear" and "this name may be
called" are different claims:

``REF``   the object may be imported and stored.
``NEW``   the class may be instantiated without running ``__init__``
          (``NEWOBJ``, ``NEWOBJ_EX``, ``copyreg._reconstructor``).
``CALL``  the object may be called with arguments (``REDUCE``, ``OBJ``,
          ``INST``).
"""

from __future__ import annotations

import enum
import json
from collections.abc import Iterable
from functools import lru_cache
from importlib import resources
from typing import Final


class Mode(enum.Flag):
    NONE = 0
    REF = enum.auto()
    NEW = enum.auto()
    CALL = enum.auto()


_R: Final = Mode.REF
_N: Final = Mode.REF | Mode.NEW
_C: Final = Mode.REF | Mode.CALL
_NC: Final = Mode.REF | Mode.NEW | Mode.CALL

# ---------------------------------------------------------------------------
# Hand-reviewed allowlist. Each entry was added after reading what the object
# does when a loader invokes it in the permitted way. Functions that take a
# callable or a module name and act on it are not here: they are modelled in
# ``interp.py`` so that the object they reach is checked in turn.
# ---------------------------------------------------------------------------

_BUILTIN_TYPES: Final = (
    "object",
    "int",
    "float",
    "bool",
    "complex",
    "str",
    "bytes",
    "bytearray",
    "list",
    "tuple",
    "dict",
    "set",
    "frozenset",
    "slice",
    "range",
)

_NUMPY_SCALARS: Final = (
    "bool",
    "bool_",
    "int8",
    "int16",
    "int32",
    "int64",
    "intc",
    "intp",
    "longlong",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "uintc",
    "uintp",
    "ulonglong",
    "float16",
    "float32",
    "float64",
    "longdouble",
    "complex64",
    "complex128",
    "clongdouble",
    "str_",
    "bytes_",
    "void",
    "object_",
    "datetime64",
    "timedelta64",
    "generic",
    "number",
    "integer",
    "floating",
)

# Element-wise maths functions. A model may hold a reference to one (for
# example ``FunctionTransformer(np.log1p)``); none of them is ever called by a
# loader, and none does anything but arithmetic when it is called later.
_NUMPY_UFUNCS: Final = (
    "abs",
    "absolute",
    "add",
    "arccos",
    "arcsin",
    "arctan",
    "arctan2",
    "cbrt",
    "ceil",
    "clip",
    "cos",
    "cosh",
    "divide",
    "exp",
    "exp2",
    "expm1",
    "floor",
    "log",
    "log10",
    "log1p",
    "log2",
    "maximum",
    "mean",
    "minimum",
    "multiply",
    "negative",
    "power",
    "reciprocal",
    "rint",
    "sign",
    "sin",
    "sinh",
    "sqrt",
    "square",
    "subtract",
    "sum",
    "tan",
    "tanh",
    "true_divide",
    "trunc",
)

_NUMPY_BIT_GENERATORS: Final = {
    "_mt19937": "MT19937",
    "_pcg64": "PCG64",
    "_philox": "Philox",
    "_sfc64": "SFC64",
}

_TORCH_STORAGES: Final = (
    "FloatStorage",
    "DoubleStorage",
    "HalfStorage",
    "BFloat16Storage",
    "LongStorage",
    "IntStorage",
    "ShortStorage",
    "CharStorage",
    "ByteStorage",
    "BoolStorage",
    "ComplexFloatStorage",
    "ComplexDoubleStorage",
    "QInt8Storage",
    "QUInt8Storage",
    "QInt32Storage",
)

_TORCH_DTYPES: Final = (
    "float16",
    "float32",
    "float64",
    "bfloat16",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "bool",
    "complex64",
    "complex128",
)

_SCIPY_SPARSE: Final = ("bsr", "coo", "csc", "csr", "dia", "dok", "lil")


def _build_static() -> dict[str, Mode]:
    table: dict[str, Mode] = {}
    for name in _BUILTIN_TYPES:
        table[f"builtins.{name}"] = _NC
    table.update(
        {
            "collections.OrderedDict": _NC,
            "collections.defaultdict": _NC,
            "collections.deque": _NC,
            "collections.Counter": _NC,
            "datetime.datetime": _NC,
            "datetime.date": _NC,
            "datetime.time": _NC,
            "datetime.timedelta": _NC,
            "datetime.timezone": _NC,
            "decimal.Decimal": _NC,
            "fractions.Fraction": _NC,
            "uuid.UUID": _N,
            # Modelled in the interpreter; listed so that the call itself is
            # accepted and the object it reaches is checked instead.
            "copyreg._reconstructor": _C,
            "copyreg.__newobj__": _C,
            "copyreg.__newobj_ex__": _C,
            "functools.partial": _NC,
            "builtins.getattr": _C,
            "_codecs.encode": _C,
        }
    )
    for core in ("numpy.core", "numpy._core"):
        table[f"{core}.multiarray._reconstruct"] = _C
        table[f"{core}.multiarray.scalar"] = _C
        table[f"{core}._multiarray_umath._reconstruct"] = _C
        table[f"{core}._multiarray_umath.scalar"] = _C
        table[f"{core}._multiarray_umath._ufunc_reconstruct"] = _C
        table[f"{core}.numeric._frombuffer"] = _C
    table["numpy.ndarray"] = _NC
    table["numpy.dtype"] = _NC
    table["numpy.matrix"] = _N
    table["numpy.ma.core.MaskedArray"] = _N
    table["numpy.ma.core._mareconstruct"] = _C
    for name in _NUMPY_SCALARS:
        table[f"numpy.{name}"] = _R
    for name in _NUMPY_UFUNCS:
        table[f"numpy.{name}"] = _R
    for name in ("Float64DType", "Int64DType", "ObjectDType", "StrDType", "BoolDType"):
        table[f"numpy.dtypes.{name}"] = _NC
    for mod, cls in _NUMPY_BIT_GENERATORS.items():
        table[f"numpy.random.{mod}.{cls}"] = _NC
    table.update(
        {
            "numpy.random._pickle.__randomstate_ctor": _C,
            "numpy.random._pickle.__generator_ctor": _C,
            "numpy.random._pickle.__bit_generator_ctor": _C,
            "numpy.random.mtrand.RandomState": _NC,
            "numpy.random._generator.Generator": _NC,
            "numpy.random.bit_generator.SeedSequence": _NC,
            "numpy.random.bit_generator.__pyx_unpickle_SeedSequence": _C,
            "joblib.numpy_pickle.NumpyArrayWrapper": _N,
        }
    )
    for fmt in _SCIPY_SPARSE:
        for suffix in ("matrix", "array"):
            table[f"scipy.sparse._{fmt}.{fmt}_{suffix}"] = _N
            table[f"scipy.sparse.{fmt}.{fmt}_{suffix}"] = _N
    for name in _TORCH_STORAGES:
        table[f"torch.{name}"] = _R
    for name in _TORCH_DTYPES:
        table[f"torch.{name}"] = _R
    table.update(
        {
            "torch._utils._rebuild_tensor": _C,
            "torch._utils._rebuild_tensor_v2": _C,
            "torch._utils._rebuild_parameter": _C,
            "torch._utils._rebuild_parameter_with_state": _C,
            "torch._utils._rebuild_qtensor": _C,
            "torch._utils._rebuild_sparse_tensor": _C,
            "torch._utils._rebuild_device_tensor_from_numpy": _C,
            "torch._tensor._rebuild_from_type_v2": _C,
            "torch.storage._load_from_bytes": _C,
            "torch.storage.TypedStorage": _R,
            "torch.storage.UntypedStorage": _R,
            "torch.Tensor": _R,
            "torch.nn.parameter.Parameter": _R,
            "torch.nn.parameter.Buffer": _R,
            "torch.Size": _NC,
            "torch.device": _NC,
            "torch.serialization._get_layout": _C,
        }
    )
    return table


STATIC_ALLOWLIST: Final[dict[str, Mode]] = _build_static()

_INVENTORY_MODES: Final[dict[str, Mode]] = {
    "p": _N,  # pure-Python class with an inert __new__: construct, never __init__
    "e": _NC,  # extension type: its __reduce__ calls the type
    "n": _NC,  # enum or namedtuple
    "f": _R,  # function: may be stored, not called
    "u": _C,  # generated unpickle helper (Cython __pyx_unpickle_*, newObj)
}


@lru_cache(maxsize=1)
def _inventory() -> dict[str, Mode]:
    text = resources.files(__package__).joinpath("data/library_inventory.json").read_text("utf-8")
    raw = json.loads(text)
    return {path: _INVENTORY_MODES[kind] for path, kind in raw["entries"].items()}


@lru_cache(maxsize=1)
def inventory_versions() -> dict[str, str]:
    text = resources.files(__package__).joinpath("data/library_inventory.json").read_text("utf-8")
    versions: dict[str, str] = json.loads(text)["generated_from"]
    return versions


# ---------------------------------------------------------------------------
# Known sinks. Only used to raise severity and to word the finding.
# ---------------------------------------------------------------------------

SINK_MODULES: Final[dict[str, str]] = {
    **dict.fromkeys(
        (
            "os",
            "posix",
            "nt",
            "subprocess",
            "pty",
            "commands",
            "popen2",
            "_posixsubprocess",
            "_winapi",
            "multiprocessing",
        ),
        "process execution",
    ),
    **dict.fromkeys(
        (
            "runpy",
            "code",
            "codeop",
            "pdb",
            "bdb",
            "timeit",
            "cProfile",
            "profile",
            "trace",
            "doctest",
            "pydoc",
            "types",
            "marshal",
            "idlelib",
            "lib2to3",
            "ast",
        ),
        "code evaluation",
    ),
    **dict.fromkeys(("importlib", "imp", "zipimport", "pkgutil", "sys"), "dynamic import"),
    **dict.fromkeys(
        ("pickle", "_pickle", "cPickle", "dill", "cloudpickle", "shelve"),
        "nested deserialization",
    ),
    **dict.fromkeys(
        ("shutil", "io", "_io", "pathlib", "tempfile", "fileinput", "zipfile", "tarfile"),
        "file system access",
    ),
    **dict.fromkeys(
        (
            "socket",
            "ssl",
            "http",
            "urllib",
            "urllib2",
            "ftplib",
            "smtplib",
            "telnetlib",
            "xmlrpc",
            "requests",
            "httpx",
            "aiohttp",
            "webbrowser",
            "asyncio",
        ),
        "network access",
    ),
    **dict.fromkeys(("ctypes", "_ctypes", "cffi"), "native code"),
    **dict.fromkeys(("operator", "_operator"), "generic call gadget"),
    **dict.fromkeys(
        ("pip", "setuptools", "distutils", "ensurepip", "venv"), "package installation"
    ),
    "torch.hub": "remote code loading",
    "numpy.distutils": "process execution",
    "numpy.f2py": "code evaluation",
}

SINK_OBJECTS: Final[dict[str, str]] = {
    **dict.fromkeys(
        (
            "builtins.eval",
            "builtins.exec",
            "builtins.compile",
            "builtins.execfile",
            "builtins.breakpoint",
        ),
        "code evaluation",
    ),
    **dict.fromkeys(("builtins.__import__", "builtins.reload"), "dynamic import"),
    **dict.fromkeys(("builtins.open", "builtins.file"), "file system access"),
    **dict.fromkeys(
        (
            "builtins.setattr",
            "builtins.delattr",
            "builtins.globals",
            "builtins.locals",
            "builtins.vars",
            "builtins.input",
            "builtins.raw_input",
        ),
        "interpreter state access",
    ),
    **dict.fromkeys(
        (
            "builtins.map",
            "builtins.filter",
            "builtins.apply",
            "builtins.reduce",
            "functools.reduce",
            "itertools.starmap",
        ),
        "generic call gadget",
    ),
    **dict.fromkeys(
        (
            "torch.load",
            "torch.serialization.load",
            "torch.jit.load",
            "numpy.load",
            "numpy.lib.npyio.load",
            "numpy.lib._npyio_impl.load",
            "joblib.load",
            "joblib.numpy_pickle.load",
            "pandas.read_pickle",
        ),
        "nested deserialization",
    ),
    "numpy.testing._private.utils.runstring": "code evaluation",
}

# Module names that are treated as a sink when reached through attribute
# traversal from an unrelated module, for example ``uuid.os.system``.
_TRAVERSAL_SINKS: Final = frozenset(
    {
        "os",
        "posix",
        "nt",
        "subprocess",
        "sys",
        "builtins",
        "__builtins__",
        "importlib",
        "pickle",
        "_pickle",
        "marshal",
        "ctypes",
        "socket",
        "shutil",
        "runpy",
        "pty",
    }
)

# Attributes that walk from a harmless object to interpreter internals.
INTROSPECTION_ATTRS: Final = frozenset(
    {
        "__globals__",
        "__builtins__",
        "__subclasses__",
        "__class__",
        "__base__",
        "__bases__",
        "__mro__",
        "__dict__",
        "__getattribute__",
        "__import__",
        "__code__",
        "__closure__",
        "__func__",
        "__self__",
        "__loader__",
        "__spec__",
        "__init__",
        "__call__",
        "__reduce__",
        "__reduce_ex__",
    }
)


def sink_category(path: str) -> str | None:
    """Return why ``path`` is a known sink, or None."""
    if path in SINK_OBJECTS:
        return SINK_OBJECTS[path]
    parts = path.split(".")
    for end in range(len(parts), 0, -1):
        category = SINK_MODULES.get(".".join(parts[:end]))
        if category is not None:
            return category
    for index in range(1, len(parts)):
        part = parts[index]
        if part in INTROSPECTION_ATTRS:
            return "interpreter introspection"
        # Modules are often imported under a private alias (``import os as _os``).
        module = part if part in _TRAVERSAL_SINKS else part.lstrip("_")
        if module in _TRAVERSAL_SINKS and index < len(parts) - 1:
            alias = ".".join([module, *parts[index + 1 :]])
            inner = SINK_OBJECTS.get(alias) or SINK_MODULES.get(module)
            if inner is not None:
                return f"{inner} (reaches {alias} by attribute traversal)"
    return None


class Policy:
    """Allowlist lookup with optional user-trusted additions."""

    def __init__(self, trusted: Iterable[str] = ()) -> None:
        self._extra: dict[str, Mode] = {}
        self._extra_prefixes: list[str] = []
        for entry in trusted:
            entry = entry.strip().replace(":", ".")
            if not entry or entry.startswith("#"):
                continue
            if entry.endswith(".*"):
                self._extra_prefixes.append(entry[:-1])
            else:
                self._extra[entry] = _NC

    def mode(self, path: str) -> Mode:
        found = STATIC_ALLOWLIST.get(path)
        if found is not None:
            return found
        found = _inventory().get(path)
        if found is not None:
            return found
        found = self._extra.get(path)
        if found is not None:
            return found
        if any(path.startswith(prefix) for prefix in self._extra_prefixes):
            # A trusted prefix must not become a bridge to a sink, as in
            # ``trusted_pkg.utils.os.system``.
            return Mode.NONE if sink_category(path) is not None else _NC
        return Mode.NONE
