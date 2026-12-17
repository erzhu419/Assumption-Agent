"""Phase 1 v2 external replication registry. Importing it performs no data I/O."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import MappingProxyType


class ExternalSealError(RuntimeError):
    """A development access or archive integrity check failed closed."""


_ROOT = Path(__file__).resolve().parents[4]
if _ROOT.parent.name == ".worktrees":
    _ROOT = _ROOT.parent.parent
_CAMBRIDGE_DIR = _ROOT / "data" / "hegel_dq" / "cambridge_eis"

# Digests of the original, unopened archives. Never repin them on a cache miss.
CAMBRIDGE_SHA256 = MappingProxyType(
    {
        "EIS_data.zip": "b9d0b000bd9a90b1e18a1ce1f5763babbd54f2668c9cd902b505bbe46dfda751",
        "Capacity_data.zip": "1b43100ff5695338a103c9c96c0798f71eade889a20a0eb27cd35afe876a942d",
    }
)
CAUSAL_CHAMBER = ("lt_test_v1", "lt_walks_v1", "wt_intake_impulse_v1", "wt_changepoints_v1")
PYBAMM_EXTERNAL = ("Chen2020", "Marquis2019")


def assert_dev_only_access(dataset_id: str, mode: str = "dev") -> None:
    """Allow only exact development identifiers. No mode unlocks external data."""
    if mode != "dev" or dataset_id not in ("pybamm_v2_dev", "OKane2022"):
        raise ExternalSealError(f"Dataset {dataset_id!r} unavailable in mode {mode!r}")


def external_seal_manifest() -> dict:
    """Check both raw byte streams. Planned sources remain identifiers only."""
    verified = {}
    for name, expected in CAMBRIDGE_SHA256.items():
        path = _CAMBRIDGE_DIR / name
        if path.is_symlink() or not path.is_file():
            raise ExternalSealError(f"Expected a regular archive file at {path}")
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
        except OSError as exc:
            raise ExternalSealError(f"Cannot verify {name}") from exc
        if digest.hexdigest() != expected:
            raise ExternalSealError(f"Archive SHA-256 mismatch for {name}")
        verified[name] = digest.hexdigest()
    return {
        "sealed": True,
        "cambridge_eis": verified,
        "causal_chamber": list(CAUSAL_CHAMBER),
        "pybamm_external": list(PYBAMM_EXTERNAL),
    }


def write_external_seal_manifest(path: str | Path) -> dict:
    """Verify the pins before creating a new manifest. Never overwrite a seal."""
    manifest = external_seal_manifest()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return manifest
