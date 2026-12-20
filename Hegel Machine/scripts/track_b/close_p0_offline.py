"""Publish the deterministic P0 closure and a separate inactive ledger, offline."""

from __future__ import annotations

import json

from hegel_machine.track_b.p0_closure import (
    PILOT_DIR, build_inactive_p1_ledger, build_p0_closure, validate_inactive_p1_ledger,
)


def publish_closure(pilot_dir=PILOT_DIR, *, archive_dir=None, c3_v5_archive_dir=None):
    """Only create missing records. Refuse conflicts, even on an offline replay."""
    closure = build_p0_closure(pilot_dir, archive_dir=archive_dir, c3_v5_archive_dir=c3_v5_archive_dir)
    ledger = build_inactive_p1_ledger()
    validate_inactive_p1_ledger(ledger)
    directory = pilot_dir / "closures"
    if directory.is_symlink():
        raise ValueError("Unsafe closure directory")
    directory.mkdir(exist_ok=True)
    records = {directory / f"{record['version']}.json":
               (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
               for record in (closure, ledger)}
    for path, data in records.items():
        if path.is_symlink() or path.exists() and path.read_bytes() != data:
            raise ValueError(f"Refusing to replace {path.name}")
    for path, data in records.items():
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
    return closure


if __name__ == "__main__":
    result = publish_closure()
    print(f"P0 frozen. Archive verification {result['archive_verification_status']} "
          f"({result['verified_file_count']}/68). P1 inactive.")
