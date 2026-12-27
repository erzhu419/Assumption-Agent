"""Filesystem IPC for isolated evaluation workers."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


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
