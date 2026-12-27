"""Filesystem IPC for isolated evaluation workers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def compute_verifier_revision() -> str:
    """Hash the KernelBench verifier sources in a fixed order on both IPC peers."""
    adapters = Path(__file__).resolve().parents[1] / "adapters"
    digest = hashlib.sha256()
    for name in ("kernelbench_policy.py", "kernelbench_checks.py", "kernelbench_eval.py"):
        digest.update((adapters / name).read_bytes())
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    """Publish a complete JSON file with an atomic rename in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False)
    try:
        with temp:
            json.dump(data, temp, allow_nan=False)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
