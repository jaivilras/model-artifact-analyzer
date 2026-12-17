"""Write the corpus to disk together with its manifest.

    python -m evaluation.corpus.build [OUTPUT_DIR]

Nothing is downloaded. Every file is produced by code in this package.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from .sample import Sample

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "_corpus"


def all_samples() -> list[Sample]:
    from .benign import benign
    from .handcrafted import handcrafted
    from .holdout import holdout
    from .library_based import library_based

    samples = [*handcrafted(), *library_based(), *benign(), *holdout()]
    names = [s.name for s in samples]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise RuntimeError(f"duplicate sample names: {duplicates}")
    return samples


def write_corpus(out_dir: Path = DEFAULT_DIR) -> list[dict[str, str]]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    manifest: list[dict[str, str]] = []
    for sample in all_samples():
        folder = "malicious" if sample.intent == "malicious" else f"benign-{sample.split}"
        target = out_dir / folder / sample.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(sample.data)
        manifest.append(
            {
                "path": f"{folder}/{sample.name}",
                "intent": sample.intent,
                "split": sample.split,
                "loader": sample.loader,
                "family": sample.family,
                "technique": sample.technique,
                "source": sample.source,
                "bytes": str(len(sample.data)),
                "sha256": hashlib.sha256(sample.data).hexdigest(),
            }
        )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    manifest = write_corpus(out_dir)
    malicious = sum(m["intent"] == "malicious" for m in manifest)
    print(
        f"{len(manifest)} samples written ({malicious} malicious, {len(manifest) - malicious} benign)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
