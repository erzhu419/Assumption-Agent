"""Read-only native attestation for incremental-overlay-v3 decisions.

The PERF-01 diagnostic also identifies Python runs. At a v3 decision boundary
only a loaded C99 implementation with an intact build receipt is admissible.
"""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import PurePosixPath

from . import _native_kernel
from .canonical import canonical_digest
from .ipc_protocol import make_packet_digest

_UNPINNED = object()


def get_native_backend_seal():
    """Check the current dispatch, loaded binary, build receipt and source bytes."""
    if (os.environ.get("HC_LATTICE_BACKEND") != "c99_lattice_v1"
            or os.environ.get("HC_REQUIRE_NATIVE_BACKEND") != "1"):
        raise ValueError("v3 requires an active C99 native backend with mandatory strict dispatch")
    try:
        seal = _native_kernel.get_native_backend_seal(verify_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("v3 native backend unavailable or stale") from exc
    if (not isinstance(seal, dict) or seal.get("backend_id") != "c99_lattice_v1"
            or seal.get("fallback_policy") != "strict_fail_closed"
            or seal.get("fallback_allowed", False) is not False):
        raise ValueError("v3 requires an active C99 native backend")
    return seal


def _runtime_sources_v3(repo_root):
    """Bind the online loop for v3 only, preserving historical policy seals."""
    from .overlay_screen import _project, source_hashes_at

    loop = "scripts/hegel_contingency/run_v4_online_hegel_loop.py"
    return {**source_hashes_at(repo_root, None), loop: sha256((_project(repo_root) / loop).read_bytes()).hexdigest()}


def compute_runtime_dependency_digest_v3(repo_root, *, expected_native_backend=_UNPINNED):
    """Bind the runner, policy sources and native implementation in one digest.

    Omit the keyword only to create a pin. Validation compares the entire
    registered seal, including the compiler, flags, ABI and fallback policy.
    """
    seal = get_native_backend_seal()
    if expected_native_backend is not _UNPINNED and expected_native_backend != seal:
        raise ValueError("v3 native backend seal mismatch")
    sources = _runtime_sources_v3(repo_root)
    # Reconcile the package being sealed with the loader's source receipt.
    # _native_kernel._source_hash covers the C99 translation unit and headers.
    native = {path.name: sources[key] for key in sources
              if (path := PurePosixPath(key)).parent == PurePosixPath("native")
              and (path.name == "lattice_kernel.c" or path.suffix == ".h")}
    if "_native_kernel.py" not in sources or "lattice_kernel.c" not in native:
        raise ValueError("missing v3 native backend sources")
    digest = native["lattice_kernel.c"] if len(native) == 1 else canonical_digest(native)
    if digest != seal["native_source_sha256"]:
        raise ValueError("v3 native backend source mismatch")
    return make_packet_digest(dict(sources=sources, native_backend=seal))
