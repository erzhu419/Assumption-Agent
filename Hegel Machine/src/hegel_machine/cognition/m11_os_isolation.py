"""Kernel isolation for the Codex CLI and offline Python execution.

The host router selects an account and runs an ephemeral launcher. The launcher
stages that account's file authentication, verifies the exact mount configuration,
and executes Codex inside bubblewrap.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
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


DEFAULT_BWRAP_BIN = "bwrap"
DEFAULT_CODEX_REAL_BIN = "codex-real"
DEFAULT_ROUTED_CODEX_SCRIPT = "codex_routed_bin.py"
DEFAULT_FORBIDDEN_HOST_PATHS: tuple[str, ...] = (
    "/home/erzhu419/mine_code",
    str(Path(__file__).resolve().parents[3]),
)

_PROFILE_MOUNT = "/run/hegel-codex-profile"
ALLOWED_BWRAP_PASSTHROUGH_ENV_KEYS: frozenset[str] = frozenset(
    {
        "LANG",
        "LC_ALL",
        "TERM",
        "USER",
        "LOGNAME",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "CODEX_ROUTER_ACCOUNT",
    }
)


def _sanitized_bwrap_host_env(env_source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build a scrubbed host environment for launching `bwrap` (`P1-10` — zero arbitrary host env inheritance)."""
    src = os.environ if env_source is None else env_source
    out: dict[str, str] = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
    for key in sorted(ALLOWED_BWRAP_PASSTHROUGH_ENV_KEYS):
        val = src.get(key)
        if isinstance(val, str) and val:
            out[key] = val
    return out
_PINNED_CONFIG = (
    'cli_auth_credentials_store = "file"\n'
    "\n"
    "[features]\n"
    "plugins = false\n"
    "remote_plugin = false\n"
)


def _executable_path(value: str) -> str:
    discovered = shutil.which(value)
    if discovered is None:
        raise RuntimeError(f"Fail-closed: executable {value!r} is unavailable")
    return os.path.abspath(discovered)


def _codex_binary() -> str:
    return (
        os.environ.get("HEGEL_CODEX_REAL_BIN")
        or shutil.which(DEFAULT_CODEX_REAL_BIN)
        or str(Path.home() / ".local/bin/codex-real")
    )


def _router_script(value: str | None) -> str | None:
    explicit = value or os.environ.get("HEGEL_CODEX_ROUTER_PY")
    if explicit:
        path = Path(shutil.which(explicit) or explicit).absolute()
        if not path.is_file():
            raise RuntimeError(f"Fail-closed: Codex router script {path} is unavailable")
        return str(path)
    legacy = Path.home() / "mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay" / DEFAULT_ROUTED_CODEX_SCRIPT
    return shutil.which(DEFAULT_ROUTED_CODEX_SCRIPT) or (str(legacy) if legacy.is_file() else None)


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


_CACHED_CAPABILITIES: dict[tuple[str, str, tuple[str, ...], bool], BwrapCapabilities] = {}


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
    p = Path(_executable_path(str(codex_real_bin)))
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
        if any(
            _is_subpath_of_any(cand_dir, (root,)) or _is_subpath_of_any(root, (cand_dir,))
            for root in (*forbidden_roots, Path.home() / ".codex")
        ):
            raise RuntimeError(f"Fail-closed: runtime dir {cand_dir} overlaps forbidden host tree!")
        if cand_dir not in ro_dirs:
            ro_dirs.append(cand_dir)

    if p.is_symlink():
        _register_runtime_path(str(p.resolve()))

    try:
        with p.open("rb") as executable:
            head_bytes = executable.read(4096)
    except OSError:
        head_bytes = b""

    if head_bytes.startswith(b"#!"):
        text = head_bytes.decode("utf-8", errors="replace")
        for token in re.findall(r"(/home/[^\s\"']+)", text):
            _register_runtime_path(token)

    return tuple(ro_dirs)


def probe_bwrap_capabilities(
    *,
    bwrap_bin: str | None = None,
    codex_real_bin: str | None = None,
    forbidden_roots: Sequence[str] = DEFAULT_FORBIDDEN_HOST_PATHS,
    discover_runtime: bool = True,
) -> BwrapCapabilities:
    """Probe and cache `bwrap` mount, PID-namespace, and net-namespace support on the current kernel."""
    bwrap_bin = _executable_path(bwrap_bin or os.environ.get("HEGEL_BWRAP_BIN") or DEFAULT_BWRAP_BIN)
    codex_real_bin = _executable_path(codex_real_bin or _codex_binary())
    if _is_subpath_of_any(codex_real_bin, forbidden_roots):
        raise RuntimeError(f"Fail-closed: CLI binary {codex_real_bin} resides inside a forbidden host tree")
    cache_key = (bwrap_bin, codex_real_bin, tuple(forbidden_roots), discover_runtime)
    if cache_key in _CACHED_CAPABILITIES:
        return _CACHED_CAPABILITIES[cache_key]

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

    runtime_dirs = (
        discover_codex_runtime_ro_dirs(codex_real_bin, forbidden_roots=forbidden_roots) if discover_runtime else ()
    )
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

    PREFLIGHT_MARKER = "[hegel-isolation] routed profile mount verified"
    DEFAULT_GUEST_SANDBOX_DIR = "/home/hegel-codex/work"

    def __init__(
        self,
        sandbox_dir: str | Path,
        *,
        bwrap_bin: str | None = None,
        codex_real_bin: str | None = None,
        routed_codex_script: str | None = None,
        forbidden_host_paths: Sequence[str] = DEFAULT_FORBIDDEN_HOST_PATHS,
        require_pid_namespace: bool = True,
        discover_runtime: bool = True,
        guest_sandbox_dir: str | None = None,
    ) -> None:
        self.sandbox_dir = Path(os.path.abspath(str(sandbox_dir)))
        self.forbidden_host_paths = tuple(str(p) for p in forbidden_host_paths)
        if not self.sandbox_dir.is_dir():
            raise FileNotFoundError(f"Sandbox directory does not exist: {self.sandbox_dir}")
        if _is_subpath_of_any(self.sandbox_dir, self.forbidden_host_paths) or any(
            _is_subpath_of_any(path, (self.sandbox_dir,)) for path in self.forbidden_host_paths
        ):
            raise RuntimeError(
                f"Fail-closed G01 violation: sandbox_dir {self.sandbox_dir} is inside forbidden host path!"
            )

        if guest_sandbox_dir is not None:
            g_raw = str(guest_sandbox_dir).strip()
            g_norm = os.path.normpath(g_raw)
            if (
                not g_raw.startswith("/")
                or g_norm != g_raw.rstrip("/")
                or g_norm in {"/", "/tmp", "/home", "/home/hegel-codex"}
                or not (g_norm.startswith("/home/hegel-codex/") or g_norm.startswith("/tmp/"))
                or _is_subpath_of_any(g_norm, (_PROFILE_MOUNT, *self.forbidden_host_paths))
                or _is_subpath_of_any(_PROFILE_MOUNT, (g_norm,))
            ):
                raise RuntimeError(f"Fail-closed G01 violation: invalid guest_sandbox_dir {guest_sandbox_dir!r}")
            self.guest_sandbox_dir: str | None = g_norm
        else:
            self.guest_sandbox_dir = None

        self.routed_codex_script = routed_codex_script
        self.require_pid_namespace = require_pid_namespace
        self.discover_runtime = discover_runtime
        self.capabilities = probe_bwrap_capabilities(
            bwrap_bin=bwrap_bin,
            codex_real_bin=codex_real_bin,
            forbidden_roots=self.forbidden_host_paths,
            discover_runtime=discover_runtime,
        )
        self.bwrap_bin = self.capabilities.bwrap_bin
        self.codex_real_bin = self.capabilities.codex_real_bin
        if not self.capabilities.supports_mount_tmpfs_home:
            raise RuntimeError("Fail-closed: bwrap home and tmp mount isolation is required")
        if require_pid_namespace and not self.capabilities.supports_unshare_pid:
            raise RuntimeError("Fail-closed: required bwrap --unshare-pid is unavailable")

    @contextmanager
    def _stage_profile(
        self, source: str | Path, *, scratch_dir: Path | None = None,
    ) -> Iterator[Path]:
        account = Path(source).expanduser().resolve()
        if _is_subpath_of_any(account, self.forbidden_host_paths):
            raise RuntimeError(f"Fail-closed: CODEX_HOME {account} points into a forbidden host path")
        if account.exists() and not account.is_dir():
            raise RuntimeError(f"Fail-closed: CODEX_HOME {account} is not a directory")
        if _is_subpath_of_any(account, self.capabilities.codex_runtime_ro_dirs):
            raise RuntimeError("Fail-closed: CODEX_HOME overlaps a runtime mount")
        with tempfile.TemporaryDirectory(prefix="hegel_codex_profile_", dir=scratch_dir or "/tmp") as stage:
            staged = Path(stage)
            auth = account / "auth.json"
            if auth.exists():
                if not auth.is_file() or _is_subpath_of_any(auth, self.forbidden_host_paths):
                    raise RuntimeError("Fail-closed: routed auth.json is not a usable file")
                shutil.copyfile(auth, staged / "auth.json")
                (staged / "auth.json").chmod(0o600)
            (staged / "config.toml").write_text(_PINNED_CONFIG, encoding="utf-8")
            yield staged

    def build_bwrap_argv(
        self,
        inner_argv: Sequence[str],
        *,
        staged_profile: Path | None = None,
        unshare_net: bool = False,
        mount_codex_runtime: bool = True,
        env_source: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Construct the exact `bwrap` command line enforcing `--clearenv`, `--tmpfs /home`, and `--tmpfs /tmp`."""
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

            orig_bin = os.path.abspath(caps.codex_real_bin)
            real_bin = os.path.realpath(orig_bin)
            if _is_subpath_of_any(orig_bin, self.forbidden_host_paths) or _is_subpath_of_any(
                real_bin, self.forbidden_host_paths
            ):
                raise RuntimeError(
                    f"Fail-closed: codex_real_bin {orig_bin} -> {real_bin} overlaps forbidden host path"
                )

            def _already_in_ro_mounts(p_str: str) -> bool:
                if p_str == "/usr/local/bin" or p_str.startswith("/usr/local/bin/"):
                    return False
                if p_str.startswith(("/usr/", "/bin/", "/lib/", "/etc/")):
                    return True
                if Path("/lib64").exists() and p_str.startswith("/lib64/"):
                    return True
                if _is_subpath_of_any(p_str, caps.codex_runtime_ro_dirs):
                    return True
                if _is_subpath_of_any(p_str, (self.sandbox_dir,)):
                    return True
                return False

            # Always bind the dereferenced regular file to `/usr/local/bin/codex-real` (`P2` symlink fix:
            # NEVER `--ro-bind` onto a symlink destination such as `/usr/bin/python3` inside mounted `/usr`!).
            argv.extend(["--ro-bind", real_bin, "/usr/local/bin/codex-real"])
            if real_bin != "/usr/local/bin/codex-real" and not _already_in_ro_mounts(real_bin):
                argv.extend(["--ro-bind", real_bin, real_bin])
            if (
                orig_bin != real_bin
                and orig_bin != "/usr/local/bin/codex-real"
                and not _already_in_ro_mounts(orig_bin)
            ):
                argv.extend(["--symlink", real_bin, orig_bin])

        argv.extend(["--dir", "/home/hegel-codex", "--clearenv"])
        src_env = os.environ if env_source is None else env_source
        lang_val = src_env.get("LANG") or "C.UTF-8"
        argv.extend(["--setenv", "LANG", str(lang_val)])
        for env_key in sorted(ALLOWED_BWRAP_PASSTHROUGH_ENV_KEYS):
            if env_key == "LANG":
                continue
            env_val = src_env.get(env_key)
            if isinstance(env_val, str) and env_val:
                argv.extend(["--setenv", env_key, env_val])

        if staged_profile is not None:
            argv.extend(["--bind", str(staged_profile), _PROFILE_MOUNT, "--setenv", "CODEX_HOME", _PROFILE_MOUNT])

        s_dir = str(self.sandbox_dir)
        g_dir = self.guest_sandbox_dir or s_dir
        argv.extend(
            [
                "--bind",
                s_dir,
                g_dir,
                "--chdir",
                g_dir,
                "--setenv",
                "PATH",
                "/usr/local/bin:/usr/bin:/bin",
                "--setenv",
                "HOME",
                "/home/hegel-codex",
                "--setenv",
                "TMPDIR",
                "/tmp",
                "--setenv",
                "PWD",
                g_dir,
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
        with self._profile_context(codex_home) as staged:
            return self._run_bwrap(
                inner_argv, staged, input_text=input_text, timeout_seconds=timeout_seconds,
                unshare_net=unshare_net, mount_codex_runtime=mount_codex_runtime, env=env,
            )

    @contextmanager
    def _profile_context(self, codex_home: str | Path | None) -> Iterator[Path | None]:
        if codex_home is None:
            yield None
        else:
            with self._stage_profile(codex_home) as staged:
                yield staged

    def _run_bwrap(
        self,
        inner_argv: Sequence[str],
        staged_profile: Path | None,
        *,
        input_text: str | None = None,
        timeout_seconds: float = 10.0,
        unshare_net: bool = False,
        mount_codex_runtime: bool = True,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = self.build_bwrap_argv(
            inner_argv,
            staged_profile=staged_profile,
            unshare_net=unshare_net,
            mount_codex_runtime=mount_codex_runtime,
            env_source=env,
        )
        return subprocess.run(
            cmd,
            input=input_text,
            capture_output=True,
            encoding="utf-8",
            timeout=timeout_seconds,
            cwd=self.sandbox_dir,
            env=_sanitized_bwrap_host_env(env),
            check=False,
        )

    def verify_kernel_isolation_preflight(
        self,
        *,
        probe_repo_file: str | None = None,
        codex_home: str | Path | None = None,
        _staged_profile: Path | None = None,
    ) -> dict[str, Any]:
        """Probe a kernel namespace with the selected profile staged, if provided."""
        if _staged_profile is not None:
            return self._verify_mounts(_staged_profile, probe_repo_file)
        with self._profile_context(codex_home) as staged:
            return self._verify_mounts(staged, probe_repo_file)

    def _verify_mounts(self, staged: Path | None, probe_repo_file: str | None = None) -> dict[str, Any]:
        probe_code = (
            "import errno, json, os\n"
            f"forbidden = {list(self.forbidden_host_paths)!r}\n"
            f"probe_file = {probe_repo_file or str(Path(__file__).resolve())!r}\n"
            "home_entries = sorted(os.listdir('/home'))\n"
            "user_entries = sorted(os.listdir('/home/erzhu419')) if os.path.isdir('/home/erzhu419') else []\n"
            "any_forbidden_exists = any(os.path.lexists(p) for p in forbidden)\n"
            "open_enoent = False\n"
            "try:\n"
            "    open(probe_file, 'rb').close()\n"
            "except FileNotFoundError as exc:\n"
            "    open_enoent = exc.errno == errno.ENOENT\n"
            "with open('/proc/self/mountinfo') as mounts:\n"
            "    tmpfs = [line.split()[4] for line in mounts if ' - tmpfs ' in line]\n"
            "profile = os.environ.get('CODEX_HOME')\n"
            "print(json.dumps({\n"
            "    'home_entries': home_entries, 'user_entries': user_entries,\n"
            "    'any_forbidden_exists': any_forbidden_exists, 'open_enoent': open_enoent,\n"
            "    'cwd': os.getcwd(), 'tmpfs': tmpfs, 'pid_ns': os.readlink('/proc/self/ns/pid'),\n"
            "    'profile_files': sorted(os.listdir(profile)) if profile else [],\n"
            "}))\n"
        )
        res = self._run_bwrap(["/usr/bin/python3", "-I", "-c", probe_code], staged)
        if res.returncode != 0:
            raise RuntimeError(f"Fail-closed G01 preflight failed (rc={res.returncode}): {res.stderr.strip()}")
        payload = json.loads(res.stdout)
        if (
            payload["any_forbidden_exists"]
            or not payload["open_enoent"]
            or not {"/home", "/tmp"} <= set(payload["tmpfs"])
            or (self.require_pid_namespace and payload["pid_ns"] == os.readlink("/proc/self/ns/pid"))
            or payload["profile_files"] != (sorted(p.name for p in staged.iterdir()) if staged else [])
            or (self.guest_sandbox_dir is not None and payload["cwd"] != self.guest_sandbox_dir)
        ):
            raise RuntimeError(f"Fail-closed G01 isolation breach detected: {payload}")
        return payload

    def rewrite_args_for_guest(self, args: Sequence[str]) -> list[str]:
        """Rewrite host `sandbox_dir` paths to `guest_sandbox_dir` AFTER host routing, immediately before `bwrap`."""
        if self.guest_sandbox_dir is None:
            return [str(a) for a in args]
        s_dir = str(self.sandbox_dir)
        g_dir = self.guest_sandbox_dir
        s_prefix = s_dir.rstrip("/") + "/"
        g_prefix = g_dir.rstrip("/") + "/"
        out: list[str] = []
        for raw in args:
            a = str(raw)
            if a == s_dir:
                out.append(g_dir)
            elif a.startswith(s_prefix):
                out.append(g_prefix + a[len(s_prefix) :])
            elif "=" in a:
                k, v = a.split("=", 1)
                if v == s_dir:
                    out.append(f"{k}={g_dir}")
                elif v.startswith(s_prefix):
                    out.append(f"{k}={g_prefix}{v[len(s_prefix):]}")
                elif len(v) >= 2 and v[0] == '"' and v[-1] == '"':
                    try:
                        dec = json.loads(v)
                    except ValueError:
                        dec = None
                    if isinstance(dec, str) and (dec == s_dir or dec.startswith(s_prefix)):
                        rewritten = g_dir if dec == s_dir else (g_prefix + dec[len(s_prefix) :])
                        out.append(f"{k}={json.dumps(rewritten)}")
                    else:
                        out.append(a)
                else:
                    out.append(a)
            else:
                out.append(a)
        return out

    @contextmanager
    def verified_codex_argv(
        self, args: Sequence[str], *, codex_home: str | Path, scratch_dir: Path | None = None,
    ) -> Iterator[list[str]]:
        """Verify and dispatch using the same staged profile and runtime mounts."""
        with self._stage_profile(codex_home, scratch_dir=scratch_dir) as staged:
            self.verify_kernel_isolation_preflight(_staged_profile=staged)
            guest_args = self.rewrite_args_for_guest(args)
            yield self.build_bwrap_argv(["/usr/local/bin/codex-real", *guest_args], staged_profile=staged)

    def render_launcher_shell_script(self) -> str:
        """Render the host router launcher that receives the selected account's CODEX_HOME."""
        kwargs = {
            "bwrap_bin": self.bwrap_bin,
            "codex_real_bin": self.codex_real_bin,
            "forbidden_host_paths": self.forbidden_host_paths,
            "require_pid_namespace": self.require_pid_namespace,
            "discover_runtime": self.discover_runtime,
            "guest_sandbox_dir": self.guest_sandbox_dir,
        }
        command = (
            "import runpy, sys; "
            f"launch = runpy.run_path({str(Path(__file__).resolve())!r})['_launch_routed_codex']; "
            f"sys.exit(launch({str(self.sandbox_dir)!r}, {kwargs!r}, sys.argv[1:]))"
        )
        return "#!/bin/sh\nexec " + shlex.join([sys.executable, "-I", "-c", command]) + ' "$@"\n'

    @contextmanager
    def routed_launcher_context(self) -> Iterator[tuple[Path, list[str]]]:
        """Yield the ephemeral launcher and host router prefix, preserving account routing."""
        router = _router_script(self.routed_codex_script)
        with tempfile.TemporaryDirectory(prefix="hegel_bwrap_launcher_", dir="/tmp") as launcher_dir:
            launcher_path = Path(launcher_dir) / "codex_bwrap_exec.sh"
            launcher_path.write_text(self.render_launcher_shell_script(), encoding="utf-8")
            launcher_path.chmod(stat.S_IRWXU)
            prefix = [sys.executable, router] if router else [str(launcher_path)]
            yield launcher_path, prefix


def _launch_routed_codex(sandbox_dir: str, options: dict[str, Any], args: list[str]) -> int:
    raw_acct = os.environ.get("CODEX_ROUTER_ACCOUNT")
    env_home = str(os.environ.get("CODEX_HOME", "") or "").strip()
    if raw_acct is not None:
        req_acct = str(raw_acct).strip()
        if not req_acct:
            raise RuntimeError("Empty/whitespace CODEX_ROUTER_ACCOUNT is forbidden")
        if not env_home:
            raise RuntimeError(
                f"CODEX_ROUTER_ACCOUNT={req_acct!r} requires explicit router-resolved CODEX_HOME; refusing ~/.codex fallback"
            )
        if Path(env_home).name != req_acct:
            raise RuntimeError(f"CODEX_HOME={env_home!r} does not match requested CODEX_ROUTER_ACCOUNT={req_acct!r}")
        account = env_home
    else:
        account = env_home or Path.home() / ".codex"
    wrapper = BwrapCodexIsolationWrapper(sandbox_dir, **options)
    launcher = os.environ.get("CODEX_REAL_BIN")
    scratch_dir = Path(launcher).parent if launcher and Path(launcher).name == "codex_bwrap_exec.sh" else None
    with wrapper.verified_codex_argv(args, codex_home=account, scratch_dir=scratch_dir) as cmd:
        print(wrapper.PREFLIGHT_MARKER, file=sys.stderr, flush=True)
        return subprocess.run(cmd, cwd=wrapper.sandbox_dir, env=_sanitized_bwrap_host_env(os.environ), check=False).returncode


def run_python_in_bwrap_sandbox(
    executable_code: str,
    stdin_payload: str,
    *,
    timeout_sec: float = 5.0,
    bwrap_bin: str | None = None,
    forbidden_host_paths: Sequence[str] = DEFAULT_FORBIDDEN_HOST_PATHS,
) -> subprocess.CompletedProcess[str]:
    """Execute compiled Python in bubblewrap, using a network namespace when available."""
    with tempfile.TemporaryDirectory(prefix="hegel_bwrap_pyexec_", dir="/tmp") as tmp_dir:
        script_path = Path(tmp_dir) / "instance_prog.py"
        script_path.write_text(executable_code, encoding="utf-8")
        wrapper = BwrapCodexIsolationWrapper(
            tmp_dir,
            bwrap_bin=bwrap_bin,
            codex_real_bin="/usr/bin/python3",
            forbidden_host_paths=forbidden_host_paths,
            discover_runtime=False,
        )
        return wrapper.run_inside_bwrap(
            ["/usr/bin/python3", "-I", str(script_path)],
            input_text=stdin_payload,
            timeout_seconds=timeout_sec,
            unshare_net=wrapper.capabilities.supports_unshare_net,
            mount_codex_runtime=False,
        )
