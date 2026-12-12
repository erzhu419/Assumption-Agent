"""Offline candidate verification for Linux x86-64 and the B2 Lean 4.15 build."""

from hashlib import sha256
from pathlib import Path

_TOOLCHAIN = Path.home() / ".elan/toolchains/leanprover--lean4---v4.15.0"
_PACKAGES = ("batteries", "Qq", "aesop", "proofwidgets", "importGraph",
             "LeanSearchClient", "plausible", "mathlib")
_LOADER = "/lib64/ld-linux-x86-64.so.2"
_GLIBC = ("libpthread.so.0", "libdl.so.2", "libm.so.6", "libc.so.6", "librt.so.1")
_LEAN = "/lean/bin/lean"
_BWRAP = "/usr/bin/bwrap"


def runtime_digests() -> dict[str, str]:
    """Bind the executables actually used for verification to the run protocol."""
    return {"bwrap": sha256(Path(_BWRAP).read_bytes()).hexdigest(),
            "lean": sha256((_TOOLCHAIN / "bin/lean").read_bytes()).hexdigest()}


def command(path: Path, lean_env: Path) -> tuple[list[str], str, dict[str, str]]:
    """Run with stdin=DEVNULL, captured output, close_fds=True and the verifier timeout.

    The verifier owns the freshly created input. The pinned local toolchain and
    staged build artifacts are trusted. No project or Lake commands run here.
    """
    path = Path(path)
    if (not path.is_relative_to("/tmp") or path.suffix != ".lean"
            or path.resolve(strict=True) != path or not path.is_file()
            or path.stat().st_nlink != 1):
        raise ValueError("expected a single regular Lean input under /tmp")

    args = [_BWRAP, "--unshare-all", "--die-with-parent", "--new-session",
            "--cap-drop", "ALL", "--clearenv", "--hostname", "lean",
            "--setenv", "LANG", "C.UTF-8", "--setenv", "PATH", "/lean/bin",
            "--setenv", "LEAN_PATH", ":".join("/deps/" + pkg for pkg in _PACKAGES),
            "--dev-bind", "/dev/urandom", "/dev/urandom",
            "--ro-bind", _LOADER, _LOADER,
            "--ro-bind", str(_TOOLCHAIN / "bin/lean"), _LEAN,
            "--ro-bind", str(_TOOLCHAIN / "lib/lean"), "/lean/lib/lean",
            # bwrap reaper is PID 1. Lean (PID 2) and the loader resolve
            # their own executable via these two links without a procfs mount.
            "--symlink", _LEAN, "/proc/2/exe", "--symlink", "2", "/proc/self"]
    for soname in _GLIBC:
        library = "/lib/x86_64-linux-gnu/" + soname
        args.extend(["--ro-bind", library, library])
    packages = Path(lean_env).resolve(strict=True) / ".lake/packages"
    for pkg in _PACKAGES:
        lib = packages / pkg / ".lake/build/lib"
        if lib.resolve(strict=True) != lib or not lib.is_dir():
            raise ValueError("expected a local compiled library for " + pkg)
        args.extend(["--ro-bind", str(lib), "/deps/" + pkg])
    args.extend(["--ro-bind", str(path), str(path), "--remount-ro", "/",
                 "--chdir", "/", "--", _LEAN, "-j2", str(path)])
    return args, "/", {}
