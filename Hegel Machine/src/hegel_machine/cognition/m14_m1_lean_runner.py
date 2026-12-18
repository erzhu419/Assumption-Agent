"""Offline M1 declaration checks, dependency extraction and isolated Lake builds."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import select
import shutil
import signal
import subprocess
import tempfile
from time import perf_counter

from . import m14_lean_kernel as kernel
from .m14_contracts import CertifiedArtifact, DeclKind, DependencyMetadata, LiveDispatchDisabledError
from .m14_journal import dispatch_snapshot


_IDENTITY = ("target_digest", "checked_term_digest", "body_digest", "decl_kind")
_TARGET = "BPRR_TARGET_JSON: "
_REPLAY = "BPRR_REPLAY_JSON: "
_HARNESS = re.compile(
    r"\b(?:M14Goal|M14Certificate|M14Claim|M14Tagged|M14Prefix|M14Conclusion|BprrV2)\b"
)


def assert_zero_live_dispatch() -> None:
    if (os.environ.get("M14_ALLOW_LIVE_LLM", "0") != "0"
            or dispatch_snapshot()["experimental_dispatches"]):
        raise LiveDispatchDisabledError("M1 requires M14_ALLOW_LIVE_LLM=0 and zero live dispatches")


def _wait4(process: subprocess.Popen, timeout: float):
    """Reap only this session's child, including on timeout, before Popen.wait()."""
    fd = os.pidfd_open(process.pid)
    try:
        timed_out = not select.select([fd], [], [], max(0., timeout))[0]
        if timed_out:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        return timed_out, usage
    finally:
        os.close(fd)


@dataclass(frozen=True)
class _MeasuredResult(kernel._Result):
    cpu_sec: float
    peak_rss_kb: int


def _run_measured(source: str, timeout: float) -> _MeasuredResult:
    """Mirror M0's pinned, read-only stdin sandbox, retaining wait4 accounting.

    The frozen kernel's communicate() reaps its own child and loses rusage.
    Compile the trusted helper through M0 before measuring each Lean invocation.
    """
    root = kernel.LEAN_ENV
    helper = kernel._compile_helper(root, sha256(kernel._HELPER.read_bytes()).hexdigest())
    kernel._pins(root)
    lean = "/lean/bin/lean"
    loader = "/lib64/ld-linux-x86-64.so.2"
    # With its default PID-namespace reaper, bwrap 0.6.1 can exit before
    # collecting the reaper's rusage. Keep the isolated namespace but put Lean
    # at PID 1 so wait4 includes it. Match the synthetic proc symlinks below.
    command = [
        str(kernel._BWRAP), "--unshare-all", "--as-pid-1", "--die-with-parent", "--new-session",
        "--cap-drop", "ALL", "--clearenv", "--hostname", "lean",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "PATH", "/lean/bin",
        "--setenv", "M14_ALLOW_LIVE_LLM", "0",
        "--setenv", "LEAN_PATH", ":".join(["/helper", *("/deps/" + p for p in kernel._PACKAGES)]),
        "--dev-bind", "/dev/urandom", "/dev/urandom", "--ro-bind", loader, loader,
        "--ro-bind", str(kernel._TOOLCHAIN / "bin/lean"), lean,
        "--ro-bind", str(kernel._TOOLCHAIN / "lib/lean"), "/lean/lib/lean",
        "--symlink", lean, "/proc/1/exe", "--symlink", "1", "/proc/self",
    ]
    for name in ("libpthread.so.0", "libdl.so.2", "libm.so.6", "libc.so.6", "librt.so.1"):
        lib = "/lib/x86_64-linux-gnu/" + name
        command.extend(["--ro-bind", lib, lib])
    for pkg in kernel._PACKAGES:
        path = root / ".lake/packages" / pkg / ".lake/build/lib"
        if path.resolve(strict=True) != path or not path.is_dir():
            raise RuntimeError(f"Invalid library path for {pkg}")
        command.extend(["--ro-bind", str(path), "/deps/" + pkg])
    command.extend(["--ro-bind", str(helper), "/helper", "--remount-ro", "/", "--chdir", "/",
                    "--", lean, "-j2", "-t0", "--stdin"])
    # Separate anonymous files avoid pipe backpressure while waiting, and keep
    # authenticated stderr distinct from ordinary diagnostics on stdout.
    with (tempfile.TemporaryFile(dir="/tmp") as program,
          tempfile.TemporaryFile(dir="/tmp") as out,
          tempfile.TemporaryFile(dir="/tmp") as err):
        program.write(source.encode("utf-8"))
        program.seek(0)
        with subprocess.Popen(command, cwd="/", env={}, start_new_session=True,
                              stdin=program, stdout=out, stderr=err) as process:
            timed_out, usage = _wait4(process, timeout)
        out.seek(0)
        err.seek(0)
        return _MeasuredResult(process.returncode, out.read().decode("utf-8", errors="replace"),
                               err.read().decode("utf-8", errors="replace"), timed_out,
                               usage.ru_utime + usage.ru_stime, usage.ru_maxrss)


def _receipts(result: kernel._Result, nonce: str) -> tuple[dict, dict]:
    """Only the ordered target / stored / source triple on stderr can certify.

    Feed each pair to M0's authenticated decoder. This keeps the target digest,
    axiom policy, local identities and stored Expr encoding identical to M0.
    """
    lines = [line for line in result.stderr.splitlines() if line.lstrip().startswith("BPRR_")]
    if (re.search(r"\bsorry\b", result.stdout + "\n" + result.stderr)
            or len(lines) != 3 or not lines[0].startswith(_TARGET)
            or not all(line.startswith(_REPLAY) for line in lines[1:])):
        return kernel._rejected("invalid_replay"), {}
    target, replay, source = lines

    def decode(line: str) -> dict:
        pair = replace(result, stderr=target + "\n" + line + "\n")
        try:
            receipt = kernel._receipt(pair, nonce)
        except (KeyError, TypeError, AttributeError, ValueError):
            return kernel._rejected("invalid_replay")
        if receipt["ok"] and (type(receipt["replayed"]) is not int
                              or not all(field in receipt for field in _IDENTITY)):
            return kernel._rejected("invalid_replay")
        return receipt

    return decode(replay), decode(source)


def verify_decl_k_combined(
    header: str,
    prelude: str,
    source: str,
    decl_name: str,
    target: str,
    stored: str,
    *,
    predecessors: tuple[str, ...] = (),
    decl_kind: DeclKind | None = None,
    timeout: float = 35.0,
) -> dict:
    """Check one stored term and its authorized declaration in one clean Lean world."""
    assert_zero_live_dispatch()
    start = perf_counter()
    env_digest = kernel._environment_digest(header, prelude)
    replay: dict = {}
    checked: dict = {}
    cpu_sec, peak_rss_kb = 0., 0

    def finish(status: dict) -> dict:
        return dict(ok=status["ok"], timed_out=status["timed_out"], reason=status["reason"],
                    diagnostic=status.get("diagnostic", ""), replay=replay, source=checked,
                    env_digest=env_digest, wall_sec=perf_counter() - start,
                    cpu_sec=cpu_sec, peak_rss_kb=peak_rss_kb)

    if _HARNESS.search(source):
        return finish(kernel._rejected(
            "invalid_source", "Forbidden harness identifier in declaration source"))
    nonce = secrets.token_hex(16)
    try:
        # Match the trusted-cut restrictions of check_source_declaration before
        # enabling source-edge collection. No candidate command can use the harness.
        kernel._world(header, prelude + "\n" + source, record_source=True)
        name = kernel._name(decl_name)
        if stored.startswith("m14-expr-v1:"):
            _, tag, payload = stored.split(":", 2)
            embedded = DeclKind(tag)
            if decl_kind is not None and decl_kind != embedded:
                return finish(kernel._rejected("decl_kind_mismatch"))
            decl_kind = embedded
            term = json.dumps(payload, ensure_ascii=False)
        else:
            kernel._validate_body(stored, stored=True)
            term = f"({stored})"
        parents = ", ".join(kernel._name(n) for n in predecessors)
        kind = DeclKind(decl_kind).value if decl_kind is not None else "inferKind"
        program = kernel._world(header, prelude, extraction=True) + f'#bprrNonce "{nonce}"\n'
        program += kernel._expected("M14Goal", target)
        program += f"#bprrReplayStoredTerm M14Goal [{parents}] {kind} {term}\n"
        program += f"{source}\n#bprrCheckPos M14Goal {name}\n"
    except ValueError as exc:
        return finish(kernel._rejected("invalid_source", str(exc)))

    result = _run_measured(program, timeout)
    cpu_sec, peak_rss_kb = result.cpu_sec, result.peak_rss_kb
    if not result.ok or "maximum number of heartbeats" in result.stdout:
        return finish(kernel._receipt(result, nonce))
    replay, checked = _receipts(result, nonce)
    for row in (replay, checked):
        if not row["ok"]:
            return finish(row)
        if decl_kind is not None and row["decl_kind"] != decl_kind:
            return finish(kernel._rejected("decl_kind_mismatch"))
    # A copied or reordered receipt cannot stand in for a source declaration.
    if (checked["replayed"] <= replay["replayed"] or checked["predecessors"]
            or replay["predecessors"].keys() != {n.removeprefix("_root_.") for n in predecessors}):
        return finish(kernel._rejected("invalid_replay"))
    if any(replay[field] != checked[field] for field in _IDENTITY):
        return finish(kernel._rejected("source_mismatch"))
    return finish(replay)


def build_certified_artifact(
    world_id: str, decl_name: str, version: str, combined_result: dict,
) -> CertifiedArtifact:
    """Construct the same K record as FormalBlanket and the cold oracle."""
    if not combined_result["ok"]:
        raise ValueError("A rejected declaration has no K artifact")
    row = combined_result["replay"]
    return CertifiedArtifact(
        world_id, decl_name, version, row["decl_kind"], row["target_digest"],
        row["level_params"], row["level_scope"], row["dependencies"],
        "m14-lean4.15-standard-axioms", row["checked_term_digest"], row["body_digest"],
        combined_result["env_digest"], row["axioms"],
    )


_IMPORT = re.compile(r"import\s+Mathlib(?:\.[A-Za-z0-9_']+)*")
_ENV_EFFECT = re.compile(
    r"\b(?:syntax|macro\w*|elab\w*|notation|infix\w*|prefix|postfix|attribute|instance|"
    r"initialize|set_option|open|scoped|export|coercion)\b|@\[|#"
)


def is_pure_mathlib_import_header(header: str) -> bool:
    return all(_IMPORT.fullmatch(line) for line in header.splitlines() if line.strip())


def has_env_effect_syntax(text: str) -> bool:
    return bool(_ENV_EFFECT.search(text))


def _m1_policy(
    meta: DependencyMetadata, header: str, source: str, header_changed: bool,
) -> DependencyMetadata:
    fallback = bool(
        header_changed or not is_pure_mathlib_import_header(header)
        or has_env_effect_syntax(header + "\n" + source) or meta.header_decls
        or meta.is_unsafe or meta.is_partial or meta.has_sorry
        or meta.decl_kind in {DeclKind.OTHER, DeclKind.OPAQUE, DeclKind.AXIOM}
        or not kernel._ALLOWED_AXIOMS.issuperset(meta.axioms)
    )
    return replace(meta, conservative_fallback_required=fallback)


def extract_m1_metadata(
    header: str, source_decls: str, decl_name: str, *,
    header_changed: bool = False, timeout: float = 35.0,
) -> DependencyMetadata:
    assert_zero_live_dispatch()
    meta = kernel.extract_declaration_deps(header, source_decls, decl_name, timeout=timeout)
    return _m1_policy(meta, header, source_decls, header_changed)


def _metadata_row(header: str, source: str, row: dict) -> DependencyMetadata:
    """Decode the frozen #bprrDeps schema against the entire authorized source."""
    def names(key: str) -> tuple[str, ...]:
        return tuple(sorted(row[key]))

    return DependencyMetadata(
        row["decl_name"], DeclKind(row["decl_kind"]), row["is_prop"], tuple(row["level_params"]),
        names("type_edges"), names("value_edges"), names("axioms"), row["has_sorry"],
        row["is_unsafe"], row["is_partial"], row["is_simp"], row["is_rfl_theorem"],
        row["is_instance"], row["instance_priority"], row["reducibility"],
        kernel._digest(row["type_repr"]), kernel._digest(row["body_repr"]),
        kernel._environment_digest(header, source, row["env_repr"]), names("external_deps"),
        conservative_fallback_required=True, raw_value_edges=names("raw_value_edges"),
        header_decls=names("header_decls"), header_deps=names("header_deps"),
        source_edges=names("source_edges"), indirect_deps=names("indirect_deps"),
    )


def extract_m1_metadata_batch(
    header: str, prelude_and_decls: str, decl_names: tuple[str, ...], *,
    header_changed: bool = False, timeout: float = 60.0,
) -> dict[str, DependencyMetadata]:
    assert_zero_live_dispatch()
    if not decl_names:
        return {}
    if len(set(decl_names)) != len(decl_names):
        raise ValueError("Duplicate declaration in dependency batch")
    program = kernel._world(header, prelude_and_decls, extraction=True)
    program += "".join(f"#bprrDeps {kernel._name(n)}\n" for n in decl_names)
    result = _run_measured(program, timeout)
    if result.timed_out:
        raise TimeoutError("Lean dependency extraction timed out")
    prefix = "BPRR_DEPS_JSON: "
    rows = [kernel._line(line, prefix) for line in result.stdout.splitlines()
            if line.startswith(prefix)]
    if (not result.ok or len(rows) != len(decl_names)
            or any(not isinstance(row, dict) or row.get("decl_name") != name
                   for row, name in zip(rows, decl_names))):
        raise RuntimeError("No unambiguous declaration metadata\n" + result.diagnostic)
    return {
        name: _m1_policy(_metadata_row(header, prelude_and_decls, row),
                         header, prelude_and_decls, header_changed)
        for name, row in zip(decl_names, rows)
    }


def _init_project(root: Path, lean_env: Path, project_name: str, modules: list[str]) -> None:
    (root / ".lake/packages").mkdir(parents=True)
    (root / "lean-toolchain").write_text(kernel.LEAN_TOOLCHAIN + "\n", encoding="utf-8")
    shutil.copyfile(lean_env / "lake-manifest.json", root / "lake-manifest.json")
    # Each supplied module is a library root, including disconnected components.
    # An extra synthetic umbrella module would bias the measured build counts.
    (root / "lakefile.toml").write_text(
        f'name = "m1_{project_name}"\n\n'
        '[[require]]\nname = "mathlib"\nscope = "leanprover-community"\nrev = "v4.15.0"\n\n'
        f'[[lean_lib]]\nname = "{project_name}"\nroots = {json.dumps(modules, ensure_ascii=False)}\n',
        encoding="utf-8",
    )


def _write_modules(root: Path, modules: dict[str, str], previous: dict[str, str]) -> None:
    for name, source in modules.items():
        if source != previous.get(name):
            path = root.joinpath(*name.split(".")).with_suffix(".lean")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(source, encoding="utf-8")


def _build(root: Path, lean_env: Path, project_name: str, timeout: float) -> dict:
    bindir = kernel._TOOLCHAIN / "bin"
    command = [
        str(kernel._BWRAP), "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/tmp", "--bind", str(root), str(root),
        "--ro-bind", str(lean_env / ".lake/packages"), str(root / ".lake/packages"),
        "--unshare-net", "--die-with-parent", "--chdir", str(root),
        "--", str(bindir / "lake"), "build", project_name,
    ]
    env = dict(M14_ALLOW_LIVE_LLM="0", LANG="C.UTF-8", HOME="/tmp",
               PATH=f"{bindir}:/usr/bin:/bin", GIT_ALLOW_PROTOCOL="file", GIT_OPTIONAL_LOCKS="0")

    def outputs() -> dict[Path, int]:
        return {p: p.stat().st_mtime_ns for p in (root / ".lake/build/lib").rglob("*.olean")}

    before = outputs()
    # wait4 provides per-build CPU and peak RSS, unaffected by earlier Lean jobs
    # or concurrent subprocesses. A file drains both streams while waiting.
    with tempfile.TemporaryFile(dir="/tmp") as log:
        start = perf_counter()
        with subprocess.Popen(
            command, cwd="/", env=env, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT,
        ) as process:
            timed_out, usage = _wait4(process, timeout)
        wall_sec = perf_counter() - start
        log.seek(0)
        summary = log.read().decode("utf-8", errors="replace")[-4000:]
    return dict(
        returncode=process.returncode, ok=process.returncode == 0 and not timed_out,
        timed_out=timed_out, wall_sec=wall_sec, cpu_sec=usage.ru_utime + usage.ru_stime,
        peak_rss_kb=usage.ru_maxrss, stdout_summary=summary,
        built_modules_count=sum(before.get(p) != stamp for p, stamp in outputs().items()),
    )


def run_lake_b_service(
    project_name: str, epoch_modules: list[dict[str, str]], *,
    lean_env: Path | None = None, timeout: float = 180.0,
) -> dict:
    """Build a fixed module DAG cold at both endpoints and incrementally throughout.

    Each epoch supplies the complete layout keyed by Lean module name. The
    epoch-zero warm measurement is a no-op. Interior epochs have cold=None.
    """
    assert_zero_live_dispatch()
    kernel._name(project_name)
    if not epoch_modules or not epoch_modules[0] or timeout <= 0:
        raise ValueError("Expected nonempty module layouts and positive timeout")
    modules = sorted(kernel._name(n) for n in epoch_modules[0])
    if any(sorted(layout) != modules for layout in epoch_modules):
        raise ValueError("M1 epochs must share the registered module set")
    lean_env = (lean_env or kernel.LEAN_ENV).resolve(strict=True)
    kernel.host_preflight(lean_env)
    epochs = []
    with tempfile.TemporaryDirectory(prefix="m14_lake_", dir="/tmp") as temp:
        root = Path(temp) / "incremental"
        _init_project(root, lean_env, project_name, modules)
        previous: dict[str, str] = {}
        for index, layout in enumerate(epoch_modules):
            _write_modules(root, layout, previous)
            previous = layout
            cold = _build(root, lean_env, project_name, timeout) if index == 0 else None
            warm = _build(root, lean_env, project_name, timeout)
            if index and index == len(epoch_modules) - 1:
                fresh = Path(temp) / "cold_final"
                _init_project(fresh, lean_env, project_name, modules)
                _write_modules(fresh, layout, {})
                cold = _build(fresh, lean_env, project_name, timeout)
            ok = warm["ok"] and (cold is None or cold["ok"])
            epochs.append(dict(epoch_index=index, cold=cold, warm=warm, ok=ok))
    return dict(ok=all(epoch["ok"] for epoch in epochs), epochs=epochs)
