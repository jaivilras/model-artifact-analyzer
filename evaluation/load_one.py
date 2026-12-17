"""Child process of the oracle: load exactly one artifact, the way a user would.

This is the only place in the repository that deserializes a corpus file. It
runs in its own process, in an empty temporary working directory, and the only
effect any sample has is to create a marker file there.

    python -m evaluation.load_one LOADER PATH
"""

from __future__ import annotations

import sys
import warnings


def load(loader: str, path: str) -> None:
    if loader == "pickle":
        import pickle

        with open(path, "rb") as handle:
            pickle.load(handle)
    elif loader == "torch":
        import torch

        torch.load(path, weights_only=False)
    elif loader == "joblib":
        import joblib

        joblib.load(path)
    elif loader == "numpy":
        import numpy

        loaded = numpy.load(path, allow_pickle=True)
        if hasattr(loaded, "files"):
            for name in loaded.files:
                loaded[name]
    else:
        raise SystemExit(f"unknown loader {loader}")


def main() -> int:
    warnings.simplefilter("ignore")
    loader, path = sys.argv[1], sys.argv[2]
    try:
        load(loader, path)
    except BaseException as exc:  # a sample may raise anything, including SystemExit
        print(f"raised {type(exc).__name__}")
        return 0
    print("loaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
