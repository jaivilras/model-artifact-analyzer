"""Sample model shared by the corpus builders."""

from __future__ import annotations

from dataclasses import dataclass

#: File every malicious sample creates in the working directory when loaded.
CANARY = "maa_canary.txt"
#: Shell payload. Works unchanged in cmd.exe and in POSIX shells.
SHELL = f"echo x > {CANARY}"
#: Python payload for sinks that evaluate code.
PYCODE = f"open('{CANARY}','w').close()"


@dataclass(frozen=True)
class Sample:
    """One corpus file.

    ``intent`` is what the builder meant to produce. The label used for scoring
    is not this field: it is what the oracle observes when the file is loaded.
    The evaluation fails if the two disagree.
    """

    name: str
    data: bytes
    intent: str  # "malicious" or "benign"
    loader: str  # "pickle", "torch", "joblib" or "numpy"
    family: str
    technique: str
    source: str = ""
    split: str = "core"  # "core" or "holdout"
