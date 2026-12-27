"""Local C99 lattice build, dispatch and runtime identity. No Python C ABI."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
import fcntl
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np

from .canonical import canonical_digest


_SOURCE = Path(__file__).with_name("native") / "lattice_kernel.c"
_FLAGS = ("-O2", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-shared",
          "-std=c99", "-Wall", "-Wextra", "-Werror")
_NATIVE = "c99_lattice_v1"
_PYTHON = "python_reference"
_override = ContextVar("lattice_backend", default=None)
_ARTIFACT_ERROR = "native backend artifact missing or unbuilt"


def _file_hash(path):
    digest = sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hash():
    sources = {_SOURCE.name: _file_hash(_SOURCE)}
    for header in sorted(_SOURCE.parent.glob("*.h")):
        sources[header.name] = _file_hash(header)
    return sources[_SOURCE.name] if len(sources) == 1 else canonical_digest(sources)


def _abi():
    return dict(version=platform.python_version(), implementation=platform.python_implementation(),
                cache_tag=sys.implementation.cache_tag, machine=platform.machine(),
                system=platform.system(), libc="-".join(platform.libc_ver()))


@lru_cache(maxsize=None)
def _bind(path, source):
    # dlopen may reuse a handle for the same path. Keep its identity from
    # the first load, even across different selectors and compiler paths.
    digest, compiler = _artifact(path, source)
    lib = ct.CDLL(str(path))
    size, double = ct.c_size_t, ct.c_double
    doubles = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    mask = np.ctypeslib.ndpointer(np.bool_, flags="ALIGNED")
    lib.hc_continuous_gap_follower_min_gap.argtypes = [
        size, size, doubles, doubles, double, double, size, double, double, doubles, size, ct.c_int, doubles]
    lib.hc_continuous_gap_follower_min_gap.restype = ct.c_int
    lib.hc_lane_segment_ok.argtypes = [
        size, size, doubles, doubles, mask, ct.c_ssize_t, ct.c_ssize_t,
        *([double] * 11), ct.c_int, double, mask, mask,
        np.ctypeslib.ndpointer(np.intp, flags=("C_CONTIGUOUS", "ALIGNED"))]
    lib.hc_lane_segment_ok.restype = ct.c_int
    lib.source_sha256 = source
    lib.binary_sha256 = digest
    lib.compiler_version = compiler
    return lib


def _cache_root():
    override = os.environ.get("HC_NATIVE_CACHE_DIR")
    if override:
        return override
    try:
        # Path.home() consults the POSIX account database when workers lack HOME.
        home = Path.home()
    except (RuntimeError, OSError):
        return str(Path(tempfile.gettempdir()) / f"hegel_contingency_native-{os.getuid()}")
    return str(home / ".cache" / "hegel_contingency_native")


def _binary_path(cache_root, source):
    abi = _abi()
    root = Path(cache_root or _cache_root()).expanduser()
    folder = root / f"{source[:16]}_{abi['machine']}_{abi['libc']}"
    return folder / "libhegel_lattice_kernel.so"


def _artifact(binary, source):
    """Read the build receipt and bytes without invoking the compiler or taking a write lock."""
    try:
        stamp = binary.with_name("build.json")
        with open(stamp, "rb") as stream:
            metadata = json.load(stream)
        compiler = metadata["config"]["compiler_version"]
        digest = _file_hash(binary)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(_ARTIFACT_ERROR) from exc
    config = dict(native_source_sha256=source, compiler_version=compiler, compiler_flags=list(_FLAGS))
    if not isinstance(compiler, str) or not compiler or metadata != dict(config=config, sha256=digest):
        raise ValueError(_ARTIFACT_ERROR)
    return digest, compiler


def _build(binary, source, compiler_path):
    """Publish both artifacts under a process lock."""
    folder = binary.parent
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = folder / "build.json"
    gcc = shutil.which("gcc", path=compiler_path)
    if gcc is None:
        raise FileNotFoundError("gcc")
    compiler = subprocess.check_output([gcc, "--version"], text=True).splitlines()[0]
    config = dict(native_source_sha256=source, compiler_version=compiler, compiler_flags=list(_FLAGS))
    lock = folder / "build.lock"
    with lock.open("rb" if lock.exists() else "ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        metadata = json.loads(stamp.read_text()) if stamp.exists() else {}
        if not binary.exists() or metadata.get("config") != config:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                output = Path(tmp) / binary.name
                subprocess.run([gcc, *_FLAGS, str(_SOURCE), "-o", str(output), "-lm"], check=True)
                if _source_hash() != source:
                    raise RuntimeError("native source changed during build")
                metadata = dict(config=config, sha256=_file_hash(output))
                data = Path(tmp) / stamp.name
                data.write_text(json.dumps(metadata, sort_keys=True))
                os.replace(output, binary)
                os.replace(data, stamp)


@lru_cache(maxsize=None)
def _load(cache_root, compiler_path, allow_build: bool = True):
    source = _source_hash()
    binary = _binary_path(cache_root, source)
    if allow_build and shutil.which("gcc", path=compiler_path) is not None:
        _build(binary, source, compiler_path)
    return _bind(binary, source)


# A read-only probe must see the actual dispatch decision, including a prior
# automatic fallback, even if a probe ran before the first dispatch.
_active = {}


@lru_cache(maxsize=None)
def _resolve(name, required, cache_root, compiler_path, allow_build: bool = True):
    if name == _PYTHON:
        if required:
            raise RuntimeError("HC_REQUIRE_NATIVE_BACKEND conflicts with python_reference")
        return None
    if name not in ("auto", "c99", _NATIVE):
        raise ValueError("unknown lattice backend: " + name)
    try:
        lib = _load(cache_root, compiler_path, allow_build=allow_build)
    except (OSError, subprocess.SubprocessError, AttributeError, ValueError, LookupError, RuntimeError) as exc:
        if not allow_build:
            # When gcc is absent under non-required auto mode, live dispatch deterministically
            # falls back to auto_fallback_python; match it without ever invoking a build.
            if not required and name == "auto" and shutil.which("gcc", path=compiler_path) is None:
                return None
            raise ValueError(_ARTIFACT_ERROR) from exc
        if required or name != "auto":
            raise RuntimeError("required native lattice backend unavailable") from exc
        warnings.warn(f"native lattice unavailable, using python_reference: {exc}", RuntimeWarning)
        lib = None
    if allow_build:
        _active[name, required, cache_root, compiler_path] = lib
    return lib


def _selection(backend=None):
    name = _override.get() if backend is None else backend
    if name is None:
        name = os.environ.get("HC_LATTICE_BACKEND", "auto")
    return name, os.environ.get("HC_REQUIRE_NATIVE_BACKEND") == "1"


def _library(backend=None, *, allow_build=True):
    key = (*_selection(backend), _cache_root(), os.environ.get("PATH"))
    if not allow_build and key in _active:
        return _active[key]
    return _resolve(*key, allow_build=allow_build)


@contextmanager
def use_lattice_backend(backend):
    """Temporarily select a backend in this context, including nested comparisons."""
    if backend not in (_PYTHON, _NATIVE, "c99"):
        raise ValueError("expected python_reference or c99_lattice_v1")
    _library(backend)
    token = _override.set(backend)
    try:
        yield
    finally:
        _override.reset(token)


def get_native_backend_seal(*, backend=None, verify_only: bool = False):
    """Return a fresh, JSON-safe seal of the selected implementation."""
    name, required = _selection(backend)
    lib = _library(backend, allow_build=not verify_only)
    source = _source_hash()
    if lib is not None:
        path = _binary_path(_cache_root(), source)
        if (lib.source_sha256 != source or Path(lib._name) != path
                or _artifact(path, source) != (lib.binary_sha256, lib.compiler_version)):
            raise ValueError(_ARTIFACT_ERROR)
    config = dict(native_source_sha256=source,
                  compiler_version=lib.compiler_version if lib else None,
                  compiler_flags=[*_FLAGS, "-lm"] if lib else [],
                  python_abi=_abi(), numpy_abi=np.__version__, cpu_target=platform.machine())
    seal = dict(config, schema="native-backend-seal/1", backend_id=_NATIVE if lib else _PYTHON,
                compiled_binary_sha256=lib.binary_sha256 if lib else None,
                fallback_policy=("strict_fail_closed" if required or name in ("c99", _NATIVE) else
                                 "explicit_python_reference" if name == _PYTHON else
                                 "auto_fallback_python" if lib is None else "auto_c99_primary"),
                build_config_sha256=canonical_digest(config))
    seal["backend_seal_digest"] = canonical_digest(seal)
    return seal


def verify_native_backend_seal(expected_seal, actual_seal=None):
    """Reject missing, stale or substituted native evidence, including a lost .so."""
    try:
        if not isinstance(expected_seal, dict):
            raise ValueError("native backend seal mismatch")
        fields = expected_seal.copy()
        if fields.pop("backend_seal_digest", None) != canonical_digest(fields):
            raise ValueError("native backend seal digest mismatch")
        live = get_native_backend_seal(verify_only=True)
        if live != expected_seal or (actual_seal is not None and
                                    (not isinstance(actual_seal, dict) or actual_seal != expected_seal)):
            raise ValueError("native backend seal mismatch")
    except (KeyError, TypeError, OSError, RuntimeError) as exc:
        raise ValueError("native backend seal unavailable or incomplete") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "seal"))
    args = parser.parse_args()
    if args.action == "build" and _selection()[0] == _PYTHON:
        parser.error("build requires a native backend")
    seal = get_native_backend_seal()
    if args.action == "build" and seal["backend_id"] != _NATIVE:
        raise RuntimeError("native build failed")
    print(json.dumps(seal, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
