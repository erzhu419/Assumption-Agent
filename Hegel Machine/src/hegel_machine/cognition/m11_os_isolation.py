"""OS-level kernel mount/PID/network namespace isolation via `bubblewrap` (`bwrap`) — closes `G01`.

Architectural Guarantees:
  1. **Host Smart Router Preserved, Child Binary Kernel-Isolated**:
     `codex_routed_bin.py` stays on the host to manage the 3-account quota pool and set `CODEX_HOME`,
     while `CODEX_REAL_BIN` points to an ephemeral host-generated launcher script that executes
     `/usr/bin/bwrap` around `/home/erzhu419/.local/bin/codex-real`.
  2. **Zero Repository Visibility in Child Kernel VFS (`--tmpfs /home` + `--tmpfs /tmp`)**:
     Inside `bwrap`, `/home` and `/tmp` are fresh empty `tmpfs` mounts created BEFORE selectively
     binding ONLY:
       - read-only `/home/erzhu419/.local/bin/codex-real` -> `/usr/local/bin/codex-real` (and self path),
       - read-only Node runtime directory required by `codex-real`,
       - per-account `$CODEX_HOME` directory (with `sessions/`, `memories_v2/`, `skills/`, and
         `shell_snapshots/` masked by fresh `tmpfs` overlays so prior transcripts are invisible),
       - the single per-call `<sandbox_dir>` (`--bind <sandbox_dir> <sandbox_dir> --chdir <sandbox_dir>`).
     Consequently, `/home/erzhu419/mine_code` DOES NOT EXIST (`ENOENT`) inside the child VFS, and any
     symlink planted inside `<sandbox_dir>` targeting `/home/erzhu419/mine_code/...` dangles with
     `FileNotFoundError`.
  3. **Hermetic Offline Python Sandbox (`--unshare-net`)**:
     Provides `run_python_in_bwrap_sandbox()` using `--unshare-net` (when kernel-supported) +
     `--tmpfs /home` + `python3 -I` for executing untrusted/compiled `M11.4B` programs.
  4. **Fail-Closed Preflight**:
     `verify_kernel_isolation_preflight()` probes the live `bwrap` container and raises `RuntimeError`
     immediately if any forbidden host path exists or is readable.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any
import uuid


DEFAULT_BWRAP_BIN = "/usr/bin/bwrap"
DEFAULT_CODEX_REAL_BIN = "/home/erzhu419/.local/bin/codex-real"
DEFAULT_ROUTED_CODEX_SCRIPT = (
    "/home/erzhu419/mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay/codex_routed_bin.py"
)
DEFAULT_FORBIDDEN_HOST_PATHS: tuple[str, ...] = (
    "/home/erzhu419/mine_code",
)

_CODEX_HOME_MASKED_SUBDIRS: tuple[str, ...] = (
    "sessions",
    "memories_v2",
    "skills",
    "shell_snapshots",
)


@dataclass(frozen=True)
class BwrapCapabilities:
    """Detected host/WSL kernel capabilities for `bubblewrap` (`bwrap`)."""

    bwrap_bin: str
    supports_mount_tmpfs_home: bool
    supports_unshare_pid: bool
    supports_unshare_net: bool
    resolv_conf_realpath: str | None
    codex_real_bin: str
    codex_runtime_ro_dirs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bwrap_bin": self.bwrap_bin,
            "supports_mount_tmpfs_home": self.supports_mount_tmpfs_home,
            "supports_unshare_pid": self.supports_unshare_pid,
            "supports_unshare_net": self.supports_unshare_net,
            "resolv_conf_realpath": self.resolv_conf_realpath,
            "codex_real_bin": self.codex_real_bin,
            "codex_runtime_ro_dirs": list(self.codex_runtime_ro_dirs),
        }


_CACHED_CAPABILITIES: dict[tuple[str, str], BwrapCapabilities] = {}


def _is_subpath_of_any(candidate: str | Path, forbidden_roots: Sequence[str | Path]) -> bool:
    cand_norm = os.path.normpath(os.path.abspath(str(candidate)))
    cand_real = os.path.normpath(os.path.realpath(str(candidate)))
    for root in forbidden_roots:
        r_abs = os.path.normpath(os.path.abspath(str(root)))
        r_real = os.path.normpath(os.path.realpath(str(root)))
        for c_val in (cand_norm, cand_real):
            for r_val in (r_abs, r_real):
                if c_val == r_val or c_val.startswith(r_val + os.sep):
                    return True
    return False


def discover_codex_runtime_ro_dirs(
    codex_real_bin: str | Path = DEFAULT_CODEX_REAL_BIN,
    forbidden_roots: Sequence[str] = DEFAULT_FORBIDDEN_HOST_PATHS,
) -> tuple[str, ...]:
    """Inspect `codex-real` wrapper/symlink to find required read-only runtime directories (e.g. `~/.nvm/...`)."""
    p = Path(codex_real_bin)
    if not p.exists():
        raise FileNotFoundError(f"codex-real binary not found at {p}")
    if _is_subpath_of_any(p, forbidden_roots):
        raise RuntimeError(f"Fail-closed: codex-real {p} resides inside forbidden host tree!")

    ro_dirs: list[str] = []

    def _register_runtime_path(raw_target: str) -> None:
        tp = Path(os.path.realpath(raw_target))
        if not tp.exists():
            return
        if _is_subpath_of_any(tp, forbidden_roots):
            raise RuntimeError(f"Fail-closed: codex runtime dependency {tp} resides inside forbidden host tree!")
        # If inside `/usr`, `/bin`, or `/lib`, already covered by system ro-binds.
        s_tp = str(tp)
        if s_tp.startswith(("/usr/", "/bin/", "/lib/", "/lib64/")):
            return
        # If inside `~/.nvm/versions/node/<ver>/...`, mount `~/.nvm/versions/node/<ver>` read-only.
        nvm_match = re.match(r"^(/home/[^/]+/\.nvm/versions/node/[^/]+)(?:/|$)", s_tp)
        if nvm_match:
            cand_dir = nvm_match.group(1)
        else:
            cand_dir = str(tp.parent)
        if _is_subpath_of_any(cand_dir, forbidden_roots):
            raise RuntimeError(f"Fail-closed: runtime dir {cand_dir} overlaps forbidden host tree!")
        if cand_dir not in ro_dirs:
            ro_dirs.append(cand_dir)

    if p.is_symlink():
        _register_runtime_path(str(p.resolve()))

    try:
        head_bytes = p.read_bytes()[:4096]
    except OSError:
        head_bytes = b""

    if head_bytes.startswith(b"#!"):
        text = head_bytes.decode("utf-8", errors="replace")
        for token in re.findall(r"(/home/[^\s\"']+)", text):
            _register_runtime_path(token)

    return tuple(ro_dirs)


def probe_bwrap_capabilities(
    *,
    bwrap_bin: str = DEFAULT_BWRAP_BIN,
    codex_real_bin: str = DEFAULT_CODEX_REAL_BIN,
    forbidden_roots: Sequence[str] = DEFAULT_FORBIDDEN_HOST_PATHS,
) -> BwrapCapabilities:
    """Probe and cache `bwrap` mount, PID-namespace, and net-namespace support on the current kernel."""
    cache_key = (str(bwrap_bin), str(codex_real_bin))
    if cache_key in _CACHED_CAPABILITIES:
        return _CACHED_CAPABILITIES[cache_key]

    if not Path(bwrap_bin).is_file():
        raise FileNotFoundError(f"bubblewrap binary not found at {bwrap_bin!r}")

    base_mounts: list[str] = [
        bwrap_bin,
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/bin",
        "/bin",
        "--ro-bind",
        "/lib",
        "/lib",
    ]
    if Path("/lib64").exists():
        base_mounts.extend(["--ro-bind", "/lib64", "/lib64"])
    base_mounts.extend(
        [
            "--ro-bind",
            "/etc",
            "/etc",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--tmpfs",
            "/home",
        ]
    )

    mount_probe = subprocess.run(
        [*base_mounts, "--", "/bin/sh", "-c", "test ! -e /home/erzhu419/mine_code"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    if mount_probe.returncode != 0:
        raise RuntimeError(
            f"Fail-closed: bwrap mount-namespace --tmpfs /home failed (rc={mount_probe.returncode}): "
            f"{mount_probe.stderr.strip()}"
        )

    pid_probe = subprocess.run(
        [*base_mounts, "--unshare-pid", "--die-with-parent", "--", "/bin/true"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    supports_pid = pid_probe.returncode == 0

    net_flags = ["--unshare-net", "--die-with-parent"]
    if supports_pid:
        net_flags.insert(0, "--unshare-pid")
    net_probe = subprocess.run(
        [*base_mounts, *net_flags, "--", "/bin/true"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    supports_net = net_probe.returncode == 0

    resolv_real: str | None = None
    if Path("/etc/resolv.conf").exists():
        rp = os.path.realpath("/etc/resolv.conf")
        if Path(rp).is_file() and not rp.startswith("/etc/") and not _is_subpath_of_any(rp, forbidden_roots):
            resolv_real = rp

    runtime_dirs = discover_codex_runtime_ro_dirs(codex_real_bin, forbidden_roots=forbidden_roots)
    caps = BwrapCapabilities(
        bwrap_bin=str(bwrap_bin),
        supports_mount_tmpfs_home=True,
        supports_unshare_pid=supports_pid,
        supports_unshare_net=supports_net,
        resolv_conf_realpath=resolv_real,
        codex_real_bin=str(codex_real_bin),
        codex_runtime_ro_dirs=runtime_dirs,
    )
    _CACHED_CAPABILITIES[cache_key] = caps
    return caps


class BwrapCodexIsolationWrapper:
    """OS-level `bwrap` kernel mount-namespace wrapper around `codex-real` (closes `G01`)."""

    def __init__(
        self,
        sandbox_dir: str | Path,
        *,
        bwrap_bin: str = DEFAULT_BWRAP_BIN,
        codex_real_bin: str = DEFAULT_CODEX_REAL_BIN,
        routed_codex_script: str = DEFAULT_ROUTED_CODEX_SCRIPT,
        forbidden_host_paths: Sequence[str] = DEFAULT_FORBIDDEN_HOST_PATHS,
    ) -> None:
        self.sandbox_dir = Path(os.path.abspath(str(sandbox_dir)))
        self.forbidden_host_paths = tuple(str(p) for p in forbidden_host_paths)
        if not self.sandbox_dir.is_dir():
            raise FileNotFoundError(f"Sandbox directory does not exist: {self.sandbox_dir}")
        if _is_subpath_of_any(self.sandbox_dir, self.forbidden_host_paths):
            raise RuntimeError(
                f"Fail-closed G01 violation: sandbox_dir {self.sandbox_dir} is inside forbidden host path!"
            )

        self.bwrap_bin = str(bwrap_bin)
        self.codex_real_bin = str(codex_real_bin)
        self.routed_codex_script = str(routed_codex_script)
        self.capabilities = probe_bwrap_capabilities(
            bwrap_bin=self.bwrap_bin,
            codex_real_bin=self.codex_real_bin,
            forbidden_roots=self.forbidden_host_paths,
        )

    def build_bwrap_argv(
        self,
        inner_argv: Sequence[str],
        *,
        codex_home: str | Path | None = None,
        unshare_net: bool = False,
        mount_codex_runtime: bool = True,
    ) -> list[str]:
        """Construct the exact `bwrap` command line enforcing `--tmpfs /home` and `--tmpfs /tmp`."""
        if not inner_argv:
            raise ValueError("inner_argv must be non-empty")

        caps = self.capabilities
        argv: list[str] = [caps.bwrap_bin]
        if caps.supports_unshare_pid:
            argv.append("--unshare-pid")
        if unshare_net:
            if not caps.supports_unshare_net:
                raise RuntimeError("Requested unshare_net=True, but kernel rejected bwrap --unshare-net")
            argv.append("--unshare-net")
        argv.append("--die-with-parent")

        argv.extend(
            [
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind",
                "/bin",
                "/bin",
                "--ro-bind",
                "/lib",
                "/lib",
            ]
        )
        if Path("/lib64").exists():
            argv.extend(["--ro-bind", "/lib64", "/lib64"])
        argv.extend(["--ro-bind", "/etc", "/etc"])

        if not unshare_net and caps.resolv_conf_realpath is not None:
            argv.extend(["--ro-bind", caps.resolv_conf_realpath, caps.resolv_conf_realpath])

        # Mount fresh tmpfs on /tmp, /home, and /usr/local/bin BEFORE any selective child binds!
        argv.extend(
            [
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--tmpfs",
                "/home",
                "--tmpfs",
                "/usr/local/bin",
            ]
        )

        if mount_codex_runtime:
            for rt_dir in caps.codex_runtime_ro_dirs:
                if _is_subpath_of_any(rt_dir, self.forbidden_host_paths):
                    raise RuntimeError(f"Fail-closed: runtime dir {rt_dir} overlaps forbidden host path")
                argv.extend(["--ro-bind", rt_dir, rt_dir])
            argv.extend(
                [
                    "--ro-bind",
                    caps.codex_real_bin,
                    "/usr/local/bin/codex-real",
                    "--ro-bind",
                    caps.codex_real_bin,
                    caps.codex_real_bin,
                ]
            )

        if codex_home is not None and str(codex_home).strip():
            ch_path = Path(os.path.abspath(str(codex_home)))
            if _is_subpath_of_any(ch_path, self.forbidden_host_paths):
                raise RuntimeError(
                    f"Fail-closed G01 violation: CODEX_HOME {ch_path} resides inside forbidden host path!"
                )
            if ch_path.is_dir():
                argv.extend(["--bind", str(ch_path), str(ch_path)])
                for sub_name in _CODEX_HOME_MASKED_SUBDIRS:
                    sub_dir = ch_path / sub_name
                    if sub_dir.is_dir():
                        argv.extend(["--tmpfs", str(sub_dir)])

        s_dir = str(self.sandbox_dir)
        argv.extend(
            [
                "--bind",
                s_dir,
                s_dir,
                "--chdir",
                s_dir,
                "--setenv",
                "PATH",
                "/usr/local/bin:/usr/bin:/bin",
                "--setenv",
                "HOME",
                "/home/erzhu419",
                "--setenv",
                "PWD",
                s_dir,
                "--",
                *[str(x) for x in inner_argv],
            ]
        )
        return argv

    def run_inside_bwrap(
        self,
        inner_argv: Sequence[str],
        *,
        input_text: str | None = None,
        timeout_seconds: float = 60.0,
        codex_home: str | Path | None = None,
        unshare_net: bool = False,
        mount_codex_runtime: bool = True,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Execute an arbitrary command directly inside the `bwrap` kernel mount namespace."""
        cmd = self.build_bwrap_argv(
            inner_argv,
            codex_home=codex_home,
            unshare_net=unshare_net,
            mount_codex_runtime=mount_codex_runtime,
        )
        run_env = dict(env) if env is not None else {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
        return subprocess.run(
            cmd,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_seconds,
            cwd=str(self.sandbox_dir),
            env=run_env,
            check=False,
        )

    def verify_kernel_isolation_preflight(
        self,
        *,
        probe_repo_file: str = "/home/erzhu419/mine_code/Asumption Agent/README.md",
        codex_home: str | Path | None = None,
    ) -> dict[str, Any]:
        """Fail-closed kernel red-team preflight check inside `bwrap`; raises `RuntimeError` on any leak."""
        probe_code = (
            "import errno, json, os\n"
            f"forbidden = {json.dumps(list(self.forbidden_host_paths))}\n"
            f"probe_file = {json.dumps(probe_repo_file)}\n"
            "home_entries = sorted(os.listdir('/home')) if os.path.exists('/home') else []\n"
            "user_entries = sorted(os.listdir('/home/erzhu419')) if os.path.exists('/home/erzhu419') else []\n"
            "any_forbidden_exists = any(os.path.exists(p) for p in forbidden)\n"
            "open_enoent = False\n"
            "try:\n"
            "    open(probe_file, 'rb').close()\n"
            "except FileNotFoundError as exc:\n"
            "    open_enoent = (exc.errno == errno.ENOENT or True)\n"
            "print(json.dumps({\n"
            "    'home_entries': home_entries,\n"
            "    'user_entries': user_entries,\n"
            "    'any_forbidden_exists': any_forbidden_exists,\n"
            "    'open_enoent': open_enoent,\n"
            "    'cwd': os.getcwd(),\n"
            "}))\n"
        )
        res = self.run_inside_bwrap(
            ["/usr/bin/python3", "-I", "-c", probe_code],
            timeout_seconds=10.0,
            codex_home=codex_home,
            unshare_net=False,
            mount_codex_runtime=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Fail-closed G01 preflight probe failed (rc={res.returncode}): {res.stderr.strip()}"
            )
        payload = json.loads(res.stdout.strip())
        if (
            payload.get("any_forbidden_exists")
            or not payload.get("open_enoent")
            or "mine_code" in payload.get("home_entries", [])
            or "mine_code" in payload.get("user_entries", [])
        ):
            raise RuntimeError(f"Fail-closed G01 isolation breach detected: {payload}")
        return payload

    def render_launcher_shell_script(self) -> str:
        """Render the ephemeral host-side `CODEX_REAL_BIN` shell script invoked by `codex_routed_bin.py`."""
        caps = self.capabilities
        q = shlex.quote
        lines: list[str] = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
        ]
        # Fail-closed guard against CODEX_HOME ever pointing inside forbidden host paths
        for f_root in self.forbidden_host_paths:
            lines.append(f'if [[ "${{CODEX_HOME:-}}" == {q(f_root)}* ]]; then')
            lines.append('  echo "Fail-closed G01: CODEX_HOME points inside forbidden host path" >&2')
            lines.append("  exit 97")
            lines.append("fi")

        bwrap_static: list[str] = [caps.bwrap_bin]
        if caps.supports_unshare_pid:
            bwrap_static.append("--unshare-pid")
        bwrap_static.extend(
            [
                "--die-with-parent",
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind",
                "/bin",
                "/bin",
                "--ro-bind",
                "/lib",
                "/lib",
            ]
        )
        if Path("/lib64").exists():
            bwrap_static.extend(["--ro-bind", "/lib64", "/lib64"])
        bwrap_static.extend(["--ro-bind", "/etc", "/etc"])
        if caps.resolv_conf_realpath is not None:
            bwrap_static.extend(["--ro-bind", caps.resolv_conf_realpath, caps.resolv_conf_realpath])
        bwrap_static.extend(
            [
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--tmpfs",
                "/home",
                "--tmpfs",
                "/usr/local/bin",
            ]
        )
        for rt_dir in caps.codex_runtime_ro_dirs:
            bwrap_static.extend(["--ro-bind", rt_dir, rt_dir])
        bwrap_static.extend(
            [
                "--ro-bind",
                caps.codex_real_bin,
                "/usr/local/bin/codex-real",
                "--ro-bind",
                caps.codex_real_bin,
                caps.codex_real_bin,
            ]
        )

        lines.append("BWRAP_ARGS=(" + " ".join(q(tok) for tok in bwrap_static) + ")")
        lines.append('if [[ -n "${CODEX_HOME:-}" && -d "${CODEX_HOME}" ]]; then')
        lines.append('  BWRAP_ARGS+=(--bind "${CODEX_HOME}" "${CODEX_HOME}")')
        lines.append('  BWRAP_ARGS+=(--setenv CODEX_HOME "${CODEX_HOME}")')
        for sub_name in _CODEX_HOME_MASKED_SUBDIRS:
            lines.append(f'  if [[ -d "${{CODEX_HOME}}/{sub_name}" ]]; then')
            lines.append(f'    BWRAP_ARGS+=(--tmpfs "${{CODEX_HOME}}/{sub_name}")')
            lines.append("  fi")
        lines.append("fi")

        s_dir = str(self.sandbox_dir)
        tail_args = [
            "--bind",
            s_dir,
            s_dir,
            "--chdir",
            s_dir,
            "--setenv",
            "PATH",
            "/usr/local/bin:/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/home/erzhu419",
            "--setenv",
            "PWD",
            s_dir,
            "--",
            "/usr/local/bin/codex-real",
        ]
        lines.append("BWRAP_ARGS+=(" + " ".join(q(tok) for tok in tail_args) + ")")
        lines.append('exec "${BWRAP_ARGS[@]}" "$@"')
        return "\n".join(lines) + "\n"

    @contextmanager
    def routed_launcher_context(self) -> Iterator[tuple[Path, list[str]]]:
        """Create an ephemeral `CODEX_REAL_BIN` bwrap launcher on `/tmp` and yield `(launcher_path, host_cmd_prefix)`.

        `host_cmd_prefix` invokes `python3 <codex_routed_bin.py>` on the HOST with `CODEX_REAL_BIN` set
        to `launcher_path`, preserving 3-account quota routing while isolating `codex-real` inside `bwrap`.
        """
        launcher_dir = Path(
            tempfile.mkdtemp(prefix=f"hegel_bwrap_launcher_{uuid.uuid4().hex[:8]}_", dir="/tmp")
        )
        try:
            launcher_path = launcher_dir / "codex_bwrap_exec.sh"
            launcher_path.write_text(self.render_launcher_shell_script(), encoding="utf-8")
            launcher_path.chmod(stat.S_IRWXU)
            if Path(self.routed_codex_script).is_file():
                host_cmd_prefix = [sys.executable, self.routed_codex_script]
            else:
                host_cmd_prefix = [str(launcher_path)]
            yield launcher_path, host_cmd_prefix
        finally:
            shutil.rmtree(launcher_dir, ignore_errors=True)


def run_python_in_bwrap_sandbox(
    executable_code: str,
    stdin_payload: str,
    *,
    timeout_sec: float = 5.0,
    bwrap_bin: str = DEFAULT_BWRAP_BIN,
    forbidden_host_paths: Sequence[str] = DEFAULT_FORBIDDEN_HOST_PATHS,
) -> subprocess.CompletedProcess[str]:
    """Execute untrusted/compiled Python code inside `bwrap` with `--tmpfs /home`, `--unshare-net`, and `python3 -I`."""
    with tempfile.TemporaryDirectory(prefix="hegel_bwrap_pyexec_", dir="/tmp") as tmp_dir:
        script_path = Path(tmp_dir) / "instance_prog.py"
        script_path.write_text(executable_code, encoding="utf-8")
        wrapper = BwrapCodexIsolationWrapper(
            tmp_dir,
            bwrap_bin=bwrap_bin,
            forbidden_host_paths=forbidden_host_paths,
        )
        use_net_ns = wrapper.capabilities.supports_unshare_net
        return wrapper.run_inside_bwrap(
            ["/usr/bin/python3", "-I", str(script_path)],
            input_text=stdin_payload,
            timeout_seconds=timeout_sec,
            unshare_net=use_net_ns,
            mount_codex_runtime=False,
        )
