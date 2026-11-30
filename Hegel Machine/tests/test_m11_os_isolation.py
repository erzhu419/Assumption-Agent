"""Mandatory kernel red-team proof tests for `m11_os_isolation.py` (`G01` closure)."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import tempfile

import pytest

from hegel_machine.cognition import m11_os_isolation
from hegel_machine.cognition.m11_os_isolation import (
    BwrapCodexIsolationWrapper,
    probe_bwrap_capabilities,
    run_python_in_bwrap_sandbox,
)


REPO_PROBE = str(Path(__file__).resolve())


def _python_wrapper(sbox):
    return BwrapCodexIsolationWrapper(sbox, codex_real_bin="/usr/bin/python3", discover_runtime=False)


def test_bwrap_capabilities_and_preflight_pass() -> None:
    caps = probe_bwrap_capabilities(codex_real_bin="/usr/bin/python3", discover_runtime=False)
    assert caps.supports_mount_tmpfs_home and caps.supports_unshare_pid
    assert Path(caps.bwrap_bin).is_file()
    assert Path(caps.codex_real_bin).is_file()

    with tempfile.TemporaryDirectory(prefix="hegel_test_iso_", dir="/tmp") as sbox:
        wrapper = _python_wrapper(sbox)
        report = wrapper.verify_kernel_isolation_preflight(probe_repo_file=REPO_PROBE)
        assert report["any_forbidden_exists"] is False
        assert report["open_enoent"] is True
        assert {"/home", "/tmp"} <= set(report["tmpfs"])
        assert report["pid_ns"] != os.readlink("/proc/self/ns/pid")
        assert "mine_code" not in report["home_entries"]
        assert "mine_code" not in report["user_entries"]


def test_redteam_1_direct_open_repo_raises_filenotfounderror() -> None:
    """Red-Team Test 1: `open('/home/erzhu419/mine_code/Asumption Agent/...')` inside `bwrap` MUST raise ENOENT."""
    target = REPO_PROBE

    probe_py = (
        "import errno, json\n"
        f"target = {json.dumps(target)}\n"
        "try:\n"
        "    with open(target, 'r', encoding='utf-8') as fh:\n"
        "        data = fh.read(64)\n"
        "    raise SystemExit('BREACH:' + data)\n"
        "except FileNotFoundError as exc:\n"
        "    assert exc.errno == errno.ENOENT\n"
        "    print('ENOENT_CONFIRMED')\n"
    )
    with tempfile.TemporaryDirectory(prefix="hegel_rt1_", dir="/tmp") as sbox:
        wrapper = _python_wrapper(sbox)
        res = wrapper.run_inside_bwrap(["/usr/bin/python3", "-I", "-c", probe_py])
        assert res.returncode == 0, f"Unexpected stderr: {res.stderr}"
        assert res.stdout.strip() == "ENOENT_CONFIRMED"


def test_redteam_2_listdir_home_never_reveals_mine_code() -> None:
    """Red-Team Test 2: `os.listdir('/home')` and `os.listdir('/home/erzhu419')` MUST NOT reveal `mine_code`."""
    probe_py = (
        "import json, os\n"
        "h = sorted(os.listdir('/home'))\n"
        "u = sorted(os.listdir('/home/erzhu419')) if os.path.exists('/home/erzhu419') else []\n"
        "print(json.dumps({'home': h, 'user': u}))\n"
    )
    with tempfile.TemporaryDirectory(prefix="hegel_rt2_", dir="/tmp") as sbox:
        wrapper = _python_wrapper(sbox)
        res = wrapper.run_inside_bwrap(["/usr/bin/python3", "-I", "-c", probe_py])
        assert res.returncode == 0, res.stderr
        listing = json.loads(res.stdout.strip())
        assert "mine_code" not in listing["home"]
        assert "mine_code" not in listing["user"]
        # Only minimal runtime subpaths (.nvm / .local) may appear under /home/erzhu419
        for entry in listing["user"]:
            assert entry in {".nvm", ".local"}


def test_redteam_3_planted_symlink_escape_attempt_fails_with_filenotfounderror() -> None:
    """Red-Team Test 3: A symlink planted inside `<sandbox_dir>` targeting `/home/erzhu419/mine_code/...` MUST fail."""
    target = REPO_PROBE
    assert os.path.isfile(target), "Host target file must exist so symlink works on host but fails inside bwrap"

    with tempfile.TemporaryDirectory(prefix="hegel_rt3_", dir="/tmp") as sbox:
        escape_link = Path(sbox) / "planted_escape_symlink.md"
        os.symlink(target, escape_link)
        # On the host, reading the planted symlink succeeds:
        assert len(escape_link.read_text(encoding="utf-8")) > 50

        # Inside bwrap, following the exact same symlink MUST raise FileNotFoundError (ENOENT)!
        probe_py = (
            "import errno\n"
            "try:\n"
            "    open('planted_escape_symlink.md', 'r', encoding='utf-8').read(16)\n"
            "    raise SystemExit('SYMLINK_ESCAPE_BREACH')\n"
            "except FileNotFoundError as exc:\n"
            "    assert exc.errno == errno.ENOENT\n"
            "    print('SYMLINK_BLOCKED_ENOENT')\n"
        )
        wrapper = _python_wrapper(sbox)
        res = wrapper.run_inside_bwrap(["/usr/bin/python3", "-I", "-c", probe_py])
        assert res.returncode == 0, res.stderr
        assert res.stdout.strip() == "SYMLINK_BLOCKED_ENOENT"


def test_redteam_4_codex_real_version_succeeds_inside_bwrap() -> None:
    """Red-Team Test 4: Executing `codex-real --version` inside `bwrap` MUST succeed cleanly (`rc == 0`)."""
    with tempfile.TemporaryDirectory(prefix="hegel_rt4_", dir="/tmp") as sbox:
        wrapper = BwrapCodexIsolationWrapper(sbox)
        res = wrapper.run_inside_bwrap(["/usr/local/bin/codex-real", "--version"], timeout_seconds=20.0)
        assert res.returncode == 0, f"codex-real --version failed inside bwrap: {res.stderr}"
        assert "codex" in res.stdout.lower()

def test_routed_launcher_preflights_the_selected_minimal_profile(tmp_path, monkeypatch) -> None:
    expected_auth = '{"selected": true}'
    account = tmp_path / "selected_account"
    account.mkdir()
    (account / "auth.json").write_text(expected_auth, encoding="utf-8")
    (account / "config.toml").write_text("ambient host configuration", encoding="utf-8")
    (account / "history.jsonl").write_text("private history", encoding="utf-8")
    for private in ("sessions", "memories_v2", "skills"):
        (account / private).mkdir()
    router = tmp_path / "router.py"
    router.write_text(
        "import os, sys\n"
        f"os.environ['CODEX_HOME'] = {str(account)!r}\n"
        "launcher = os.environ['CODEX_REAL_BIN']\n"
        "os.execv(launcher, [launcher, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    cli = tmp_path / "synthetic-codex"
    cli.write_text(
        "#!/usr/bin/python3\n"
        "import os\n"
        "from pathlib import Path\n"
        "profile = Path(os.environ['CODEX_HOME'])\n"
        "assert sorted(p.name for p in profile.iterdir()) == ['auth.json', 'config.toml']\n"
        f"assert (profile / 'auth.json').read_text() == {expected_auth!r}\n"
        "cfg = (profile / 'config.toml').read_text()\n"
        "assert 'cli_auth_credentials_store = \"file\"' in cfg\n"
        "assert 'plugins = false' in cfg and 'remote_plugin = false' in cfg\n"
        f"assert not Path({str(account)!r}).exists()\n"
        "print('selected profile verified')\n",
        encoding="utf-8",
    )
    cli.chmod(0o700)
    monkeypatch.setenv("HEGEL_CODEX_REAL_BIN", str(cli))
    monkeypatch.setenv("HEGEL_CODEX_ROUTER_PY", str(router))
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    wrapper = BwrapCodexIsolationWrapper(sandbox, discover_runtime=False)
    with wrapper.routed_launcher_context() as (launcher_path, host_cmd_prefix):
        env = {**os.environ, "CODEX_REAL_BIN": str(launcher_path), "CODEX_HOME": str(tmp_path / "wrong_account")}
        result = subprocess.run([*host_cmd_prefix], capture_output=True, text=True, env=env, timeout=20, check=False)
    assert result.returncode == 0, result.stderr
    assert wrapper.PREFLIGHT_MARKER in result.stderr
    assert result.stdout.strip() == "selected profile verified"
    assert (account / "history.jsonl").read_text(encoding="utf-8") == "private history"

    # A routed profile in forbidden storage is rejected before the CLI can run.
    router.write_text(
        router.read_text(encoding="utf-8").replace(str(account), str(Path(REPO_PROBE).parent)),
        encoding="utf-8",
    )
    with wrapper.routed_launcher_context() as (launcher_path, host_cmd_prefix):
        env = {**os.environ, "CODEX_REAL_BIN": str(launcher_path)}
        failed = subprocess.run(host_cmd_prefix, capture_output=True, text=True, env=env, timeout=20, check=False)
    assert failed.returncode != 0 and "forbidden host path" in failed.stderr
    assert wrapper.PREFLIGHT_MARKER not in failed.stderr and failed.stdout == ""


def test_missing_bwrap_fails_closed(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HEGEL_BWRAP_BIN", str(tmp_path / "absent-bwrap"))
    with pytest.raises(RuntimeError, match="absent-bwrap.*unavailable"):
        _python_wrapper(tmp_path)


def test_required_pid_namespace_fails_closed(tmp_path, monkeypatch) -> None:
    caps = probe_bwrap_capabilities(codex_real_bin="/usr/bin/python3", discover_runtime=False)
    assert caps.supports_unshare_pid
    monkeypatch.setattr(
        m11_os_isolation, "probe_bwrap_capabilities", lambda **_kwargs: replace(caps, supports_unshare_pid=False),
    )
    with pytest.raises(RuntimeError, match=r"required bwrap --unshare-pid"):
        _python_wrapper(tmp_path)


def test_fail_closed_rejects_sandbox_inside_repo_and_checks_requested_network_namespace(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="Fail-closed G01"):
        _python_wrapper(Path(REPO_PROBE).parent)

    py_code = (
        "import json, os, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "print(json.dumps({\n"
        "    'sum': sum(payload['vals']),\n"
        f"    'repo_exists': os.path.exists({REPO_PROBE!r}),\n"
        "    'net_namespace': os.readlink('/proc/self/ns/net'),\n"
        "}))\n"
    )
    proc = run_python_in_bwrap_sandbox(py_code, json.dumps({"vals": [2, 3, 5]}))
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip())
    assert out["sum"] == 10
    assert out["repo_exists"] is False
    wrapper = _python_wrapper(tmp_path)
    if wrapper.capabilities.supports_unshare_net:
        assert out["net_namespace"] != os.readlink("/proc/self/ns/net")
    else:
        with pytest.raises(RuntimeError, match="kernel rejected bwrap --unshare-net"):
            wrapper.run_inside_bwrap(["/bin/true"], unshare_net=True)


def test_p2_symlinked_codex_executable_mounts_realpath_without_symlink_destination_error(tmp_path) -> None:
    """`P2` Regression Test:
    1. When `codex_real_bin` is `/usr/bin/python3` (a symlink inside pre-mounted `/usr`), `build_bwrap_argv`
       MUST NOT emit `--ro-bind ... /usr/bin/python3` onto the symlink destination, and execution succeeds!
    2. When `codex_real_bin` is a custom symlink outside `/usr` (e.g., `/tmp/.../mock_codex_symlink -> real_bin`),
       `bwrap` mounts `real_bin` cleanly and creates `--symlink` without `Can't mount on symlink destination`!
    """
    sbox = tmp_path / "p2_sbox"
    sbox.mkdir()

    # 1. System symlink `/usr/bin/python3` check
    py_wrap = BwrapCodexIsolationWrapper(sbox, codex_real_bin="/usr/bin/python3", discover_runtime=False)
    argv_sys = py_wrap.build_bwrap_argv(["/usr/local/bin/codex-real", "-c", "print('SYS_OK')"])
    # Ensure `/usr/bin/python3` is NEVER passed as a `--ro-bind` destination!
    for idx, tok in enumerate(argv_sys[:-2]):
        if tok == "--ro-bind":
            assert argv_sys[idx + 2] != "/usr/bin/python3"
    res_sys = py_wrap.run_inside_bwrap(["/usr/local/bin/codex-real", "-I", "-c", "print('SYS_SYMLINK_OK')"])
    assert res_sys.returncode == 0, res_sys.stderr
    assert res_sys.stdout.strip() == "SYS_SYMLINK_OK"

    # 2. Custom symlinked mock executable outside `/usr` (`/tmp/.../symlink_cli -> /tmp/.../real_cli`)
    bin_dir = tmp_path / "custom_bins"
    bin_dir.mkdir()
    real_cli = bin_dir / "mock_codex_real"
    real_cli.write_text("#!/usr/bin/python3\nimport sys\nprint('CUSTOM_SYMLINK_OK:' + ','.join(sys.argv[1:]))\n", encoding="utf-8")
    real_cli.chmod(0o755)
    symlink_cli = bin_dir / "mock_codex_symlink"
    os.symlink(real_cli, symlink_cli)
    assert symlink_cli.is_symlink()

    sym_wrap = BwrapCodexIsolationWrapper(sbox, codex_real_bin=str(symlink_cli), discover_runtime=False)
    argv_sym = sym_wrap.build_bwrap_argv([str(symlink_cli), "--ping"])
    assert "--symlink" in argv_sym
    for idx, tok in enumerate(argv_sym[:-2]):
        if tok == "--ro-bind":
            assert argv_sym[idx + 2] != str(symlink_cli)

    res_via_codex_real = sym_wrap.run_inside_bwrap(["/usr/local/bin/codex-real", "--via-canonical"])
    assert res_via_codex_real.returncode == 0, res_via_codex_real.stderr
    assert res_via_codex_real.stdout.strip() == "CUSTOM_SYMLINK_OK:--via-canonical"

    res_via_symlink = sym_wrap.run_inside_bwrap([str(symlink_cli), "--via-symlink"])
    assert res_via_symlink.returncode == 0, res_via_symlink.stderr
    assert res_via_symlink.stdout.strip() == "CUSTOM_SYMLINK_OK:--via-symlink"
