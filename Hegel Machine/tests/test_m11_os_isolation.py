"""Mandatory kernel red-team proof tests for `m11_os_isolation.py` (`G01` closure)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile

import pytest

from hegel_machine.cognition.m11_os_isolation import (
    BwrapCodexIsolationWrapper,
    probe_bwrap_capabilities,
    run_python_in_bwrap_sandbox,
)


REPO_WORKTREE_PROBE = (
    "/home/erzhu419/mine_code/Asumption Agent/.worktrees/m11-global-dialectical-theory/workflow/ROADMAP.md"
)
MAIN_REPO_PROBE = (
    "/home/erzhu419/mine_code/Asumption Agent/Hegel Machine/src/hegel_machine/cognition/m11_contracts.py"
)


def test_bwrap_capabilities_and_preflight_pass() -> None:
    caps = probe_bwrap_capabilities()
    assert caps.supports_mount_tmpfs_home is True
    assert Path(caps.bwrap_bin).is_file()
    assert Path(caps.codex_real_bin).is_file()

    with tempfile.TemporaryDirectory(prefix="hegel_test_iso_", dir="/tmp") as sbox:
        wrapper = BwrapCodexIsolationWrapper(sbox)
        report = wrapper.verify_kernel_isolation_preflight(probe_repo_file=REPO_WORKTREE_PROBE)
        assert report["any_forbidden_exists"] is False
        assert report["open_enoent"] is True
        assert "mine_code" not in report["home_entries"]
        assert "mine_code" not in report["user_entries"]


def test_redteam_1_direct_open_repo_raises_filenotfounderror() -> None:
    """Red-Team Test 1: `open('/home/erzhu419/mine_code/Asumption Agent/...')` inside `bwrap` MUST raise ENOENT."""
    assert os.path.exists(REPO_WORKTREE_PROBE) or os.path.exists(MAIN_REPO_PROBE)
    target = REPO_WORKTREE_PROBE if os.path.exists(REPO_WORKTREE_PROBE) else MAIN_REPO_PROBE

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
        wrapper = BwrapCodexIsolationWrapper(sbox)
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
        wrapper = BwrapCodexIsolationWrapper(sbox)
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
    target = REPO_WORKTREE_PROBE if os.path.exists(REPO_WORKTREE_PROBE) else MAIN_REPO_PROBE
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
        wrapper = BwrapCodexIsolationWrapper(sbox)
        res = wrapper.run_inside_bwrap(["/usr/bin/python3", "-I", "-c", probe_py])
        assert res.returncode == 0, res.stderr
        assert res.stdout.strip() == "SYMLINK_BLOCKED_ENOENT"


def test_redteam_4_codex_real_version_succeeds_inside_bwrap_and_launcher() -> None:
    """Red-Team Test 4: Executing `codex-real --version` inside `bwrap` MUST succeed cleanly (`rc == 0`)."""
    with tempfile.TemporaryDirectory(prefix="hegel_rt4_", dir="/tmp") as sbox:
        wrapper = BwrapCodexIsolationWrapper(sbox)
        res = wrapper.run_inside_bwrap(["/usr/local/bin/codex-real", "--version"], timeout_seconds=20.0)
        assert res.returncode == 0, f"codex-real --version failed inside bwrap: {res.stderr}"
        assert "codex" in res.stdout.lower()

        # Also verify the generated host launcher script (`CODEX_REAL_BIN` replacement) + CODEX_HOME masking!
        fake_codex_home = Path(tempfile.mkdtemp(prefix="hegel_fake_codex_home_", dir="/tmp"))
        try:
            (fake_codex_home / "auth.json").write_text('{"stub": true}\n', encoding="utf-8")
            sessions_dir = fake_codex_home / "sessions"
            sessions_dir.mkdir()
            (sessions_dir / "prior_host_session.jsonl").write_text("SECRET_PRIOR_SESSION\n", encoding="utf-8")

            with wrapper.routed_launcher_context() as (launcher_path, host_cmd_prefix):
                env = os.environ.copy()
                env["CODEX_REAL_BIN"] = str(launcher_path)
                env["CODEX_HOME"] = str(fake_codex_home)
                ver_proc = subprocess.run(
                    [*host_cmd_prefix, "--version"],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=20.0,
                    check=False,
                )
                assert ver_proc.returncode == 0, ver_proc.stderr
                assert "codex" in ver_proc.stdout.lower()

            # Verify sessions/ directory inside CODEX_HOME is masked empty inside bwrap while auth.json remains readable
            mask_probe = (
                "import json, os\n"
                f"ch = {json.dumps(str(fake_codex_home))}\n"
                "print(json.dumps({\n"
                "    'auth_exists': os.path.isfile(os.path.join(ch, 'auth.json')),\n"
                "    'sessions_files': os.listdir(os.path.join(ch, 'sessions')),\n"
                "}))\n"
            )
            m_res = wrapper.run_inside_bwrap(
                ["/usr/bin/python3", "-I", "-c", mask_probe],
                codex_home=fake_codex_home,
            )
            assert m_res.returncode == 0, m_res.stderr
            m_data = json.loads(m_res.stdout.strip())
            assert m_data["auth_exists"] is True
            assert m_data["sessions_files"] == []
        finally:
            import shutil

            shutil.rmtree(fake_codex_home, ignore_errors=True)


def test_fail_closed_rejects_sandbox_inside_repo_and_hermetic_python_unshare_net() -> None:
    """Wrapper MUST fail closed if sandbox_dir is inside `/home/erzhu419/mine_code`, and `--unshare-net` blocks sockets."""
    repo_dir = Path("/home/erzhu419/mine_code/Asumption Agent")
    if repo_dir.exists():
        with pytest.raises(RuntimeError, match="Fail-closed G01"):
            BwrapCodexIsolationWrapper(repo_dir)

    py_code = (
        "import json, os, socket, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "net_blocked = False\n"
        "try:\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "    s.settimeout(0.5)\n"
        "    s.connect(('1.1.1.1', 53))\n"
        "except OSError:\n"
        "    net_blocked = True\n"
        "print(json.dumps({\n"
        "    'sum': sum(payload['vals']),\n"
        "    'repo_exists': os.path.exists('/home/erzhu419/mine_code'),\n"
        "    'net_blocked': net_blocked,\n"
        "}))\n"
    )
    proc = run_python_in_bwrap_sandbox(py_code, json.dumps({"vals": [2, 3, 5]}))
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip())
    assert out["sum"] == 10
    assert out["repo_exists"] is False
    assert out["net_blocked"] is True
