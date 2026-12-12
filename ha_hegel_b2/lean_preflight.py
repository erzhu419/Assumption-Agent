"""Offline Lean checks for B2 paired runs, independent of benchmark rows."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from .lean_verifier import LEAN_ENV, LeanVerifyResult, verify_proof

_TOOLCHAIN = "leanprover/lean4:v4.15.0"
_MATHLIB = "9837ca9d65d9de6fad1ef4381750ca688774e608"
_MANIFEST = "93264ec89184627fe84fe051fc38f2ecf043feed64851b9bba715caf6213680e"
_LAKEFILE = "bb6c5966ef8d9d0c5b2ed277cb7a6e04d5ef801c14ad09e79b395ffcfcbe9b70"
_IMPORT_FAILURE = re.compile(
    r"unknown (?:module|package)|object file|compiled module|invalid import|"
    r"failed to (?:read|load) (?:file|module|object|compiled)|failed to import|"
    r"cannot find (?:module|package)|invalid header", re.I
)
_CRASH = re.compile(
    r"^(?:PANIC at |Stack overflow detected|Segmentation fault|Killed$|"
    r"uncaught exception:|libc\+\+abi:|.*: error while loading shared libraries:)", re.M
)


def ensure_verification(result: LeanVerifyResult) -> None:
    """Stop on transport/runtime errors, preserving tactic failures and timeouts."""
    if not result.proved and _CRASH.search(result.raw_output):
        raise RuntimeError("Lean process failure: " + result.raw_output[:400])
    for error in result.errors:
        message = error["message"]
        if error.get("line") is None:
            # Local body validation and wall-clock expiration produce our own
            # unlocated messages. Lake errors also lack locations but have an
            # 'error:' prefix in raw_output, even when classified as syntax.
            if error["category"] == "syntax" and result.raw_output == message:
                continue
            if (result.timed_out and error["category"] == "timeout" and
                    result.raw_output.startswith(message)):
                continue
            raise RuntimeError("Lean runtime failure: " + message[:400])
        if _IMPORT_FAILURE.match(message):
            raise RuntimeError("Lean import failure: " + message[:400])
    # The verifier also rejects sorry warnings without a separate error record.
    if (not result.proved and not result.errors and not result.timed_out
            and "warning:" not in result.raw_output and not result.raw_output.endswith("… [clipped]")):
        raise RuntimeError("No Lean proof verdict or diagnostic")


def _read(*command: str, cwd: Path | None = None) -> str:
    env = dict(os.environ, GIT_ALLOW_PROTOCOL="", GIT_OPTIONAL_LOCKS="0")
    env["PATH"] = str(Path.home() / ".elan/bin") + os.pathsep + env.get("PATH", "")
    return subprocess.run(command, cwd=cwd or LEAN_ENV, env=env, capture_output=True, text=True,
                          check=True, timeout=15).stdout.strip()


def _check_environment() -> dict:
    if (LEAN_ENV / "lean-toolchain").read_text().strip() != _TOOLCHAIN:
        raise RuntimeError("Lean toolchain pin changed")
    raw = (LEAN_ENV / "lake-manifest.json").read_bytes()
    if sha256(raw).hexdigest() != _MANIFEST:
        raise RuntimeError("Lean dependency manifest changed")
    if sha256((LEAN_ENV / "lakefile.toml").read_bytes()).hexdigest() != _LAKEFILE:
        raise RuntimeError("Lean Lake configuration changed")

    # Do not start a proxy or Lake with an absent toolchain or dependencies.
    state = json.loads(_read("elan", "dump-state", "--no-net"))["toolchains"]
    if (state["resolved_active"]["live"].get("Ok") != _TOOLCHAIN or
            _TOOLCHAIN not in {item["resolved_name"] for item in state["installed"]}):
        raise RuntimeError("Pinned Lean toolchain must be installed and active locally")
    packages = LEAN_ENV / ".lake/packages"
    for entry in json.loads(raw)["packages"]:
        path = packages / entry["name"]
        if ((entry["name"] == "mathlib" and entry["rev"] != _MATHLIB) or
                not (path / ".git").exists() or
                _read("git", "rev-parse", "HEAD", cwd=path) != entry["rev"] or
                _read("git", "remote", "get-url", "origin", cwd=path) != entry["url"]):
            raise RuntimeError("Lean dependency unavailable or changed: " + entry["name"])
    mathlib = packages / "mathlib"
    if (_read("git", "status", "--porcelain", "--untracked-files=no", cwd=mathlib) or
            not (mathlib / ".lake/build/lib/Mathlib.olean").is_file()):
        raise RuntimeError("Pinned Mathlib checkout or build unavailable")
    version = _read("lake", "env", "lean", "--version")
    if not version.startswith("Lean (version 4.15.0,"):
        raise RuntimeError("Unexpected Lean runtime: " + version)
    return dict(toolchain=_TOOLCHAIN, lean_version=version, mathlib_rev=_MATHLIB,
                manifest_sha256=_MANIFEST, lakefile_sha256=_LAKEFILE)


def preflight() -> dict:
    """Return stable evidence only after both checks through the live proof path."""
    try:
        evidence = _check_environment()
        statement = "theorem b2_preflight : (1 + 1 : ℕ) = 2 := by sorry"
        good = verify_proof("import Mathlib", statement, "norm_num")
        ensure_verification(good)
        if not good.proved or good.errors or good.timed_out:
            raise RuntimeError("Lean failed the Mathlib norm_num canary")
        bad = verify_proof("import Mathlib", statement, "exact b2_preflight_missing")
        ensure_verification(bad)
        if (bad.proved or bad.timed_out or len(bad.errors) != 1 or
                bad.errors[0]["category"] != "unknown_ident" or
                (bad.errors[0]["line"], bad.errors[0]["col"]) != (4, 8) or
                bad.errors[0]["message"] != "unknown identifier 'b2_preflight_missing'"):
            raise RuntimeError("Lean failed the missing identifier diagnostic canary")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        raise RuntimeError(f"Lean preflight failed: {exc}") from exc
    return dict(evidence, canaries=dict(norm_num=good.proved, missing=bad.errors[0]))
