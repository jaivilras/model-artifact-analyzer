"""Ground truth: does loading this file execute code?

Each sample is loaded in a separate child process whose working directory is a
fresh temporary directory. A sample "fires" when the marker file exists there
afterwards. The analyzer under test is never involved in establishing the
label, and it never loads anything itself.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .corpus.sample import CANARY

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Observation:
    fired: bool
    outcome: str  # "loaded", "raised <Type>", "timeout" or "crashed"


def observe(path: Path, loader: str, linger: bool = False, timeout: float = 120.0) -> Observation:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory(prefix="maa_oracle_") as workdir:
        try:
            done = subprocess.run(
                [sys.executable, "-m", "evaluation.load_one", loader, str(path.resolve())],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                stdin=subprocess.DEVNULL,
            )
            lines = done.stdout.strip().splitlines()
            outcome = lines[-1] if lines else "crashed"
            if not outcome.startswith(("loaded", "raised")):
                outcome = "crashed"
        except subprocess.TimeoutExpired:
            outcome = "timeout"
        marker = Path(workdir) / CANARY
        # Payloads that spawn a shell without waiting need a moment.
        deadline = time.monotonic() + (2.0 if linger else 0.0)
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        return Observation(marker.exists(), outcome)


def observe_all(items: list[tuple[Path, str, bool]], workers: int = 6) -> list[Observation]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda item: observe(item[0], item[1], item[2]), items))
