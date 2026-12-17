"""Generate the library inventory shipped with the analyzer.

The hand-written allowlist cannot enumerate every estimator class of
scikit-learn or every layer of ``torch.nn``. This script derives those entries
from the installed libraries by rule, not from any sample file:

``p``  pure-Python class whose ``__new__`` is a builtin (``object.__new__`` or
       that of a builtin base). A loader may construct it without ``__init__``.
``e``  class defined in a compiled extension module. Its ``__reduce__`` calls
       the type, so a loader may call it.
``n``  enum or namedtuple.
``u``  generated unpickle helper (Cython ``__pyx_unpickle_*``, ``newObj``).
``f``  any other function. It may be stored in a model, never called.

Development-time only. It imports the libraries, which the analyzer never does.

    python tools/build_inventory.py
"""

from __future__ import annotations

import enum
import importlib
import json
import pkgutil
import sys
import types
import warnings
from pathlib import Path

OUTPUT = (
    Path(__file__).resolve().parents[1] / "src/model_artifact_analyzer/data/library_inventory.json"
)
SKIP = (".tests", ".conftest", "sklearn.externals", "._build_utils", ".setup")
COMPILED = (".pyd", ".so")


def classify(obj: object, module: types.ModuleType) -> str | None:
    compiled = str(getattr(module, "__file__", "")).endswith(COMPILED)
    if isinstance(obj, type):
        if issubclass(obj, enum.Enum) or (issubclass(obj, tuple) and hasattr(obj, "_fields")):
            return "n"
        if compiled:
            return "e"
        if isinstance(obj.__new__, types.BuiltinFunctionType):
            return "p"
        return "f"
    if callable(obj) and hasattr(obj, "__qualname__"):
        name = getattr(obj, "__name__", "")
        if compiled and (name.startswith("__pyx_unpickle") or name == "newObj"):
            return "u"
        return "f"
    return None


def walk(package: str, classes_only: bool) -> dict[str, str]:
    entries: dict[str, str] = {}
    root = importlib.import_module(package)
    names = [package]
    if hasattr(root, "__path__"):
        names += [m.name for m in pkgutil.walk_packages(root.__path__, package + ".")]
    for name in sorted(names):
        if any(part in name for part in SKIP):
            continue
        try:
            module = importlib.import_module(name)
        except Exception:
            continue
        for attr, obj in sorted(vars(module).items(), key=lambda kv: kv[0]):
            if getattr(obj, "__module__", None) != name:
                continue
            if getattr(obj, "__qualname__", None) != attr:
                continue
            kind = classify(obj, module)
            if kind is None or (classes_only and kind != "p"):
                continue
            entries[f"{name}.{attr}"] = kind
    return entries


def main() -> int:
    warnings.simplefilter("ignore")
    import sklearn
    import torch

    entries = walk("sklearn", classes_only=False)
    entries.update(walk("torch.nn.modules", classes_only=True))
    payload = {
        "generated_from": {
            "scikit-learn": sklearn.__version__,
            "torch": torch.__version__.split("+")[0],
        },
        "entries": dict(sorted(entries.items())),
    }
    OUTPUT.write_text(
        json.dumps(payload, indent=0, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    counts: dict[str, int] = {}
    for kind in entries.values():
        counts[kind] = counts.get(kind, 0) + 1
    print(
        f"{len(entries)} entries {dict(sorted(counts.items()))} -> {OUTPUT.name}", file=sys.stderr
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
