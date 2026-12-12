"""Offline contract test for the installed B2 single-profile launcher."""
from hashlib import sha256
import importlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from unittest.mock import patch

import pytest
from ha_hegel_b2 import cli_client as cc, runtime_static as rt

ROOT = Path.home()/"mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay"
HASHES = {"codex_routed_bin": rt.PINS["router"], "codex_account_router": rt.PINS["account_router"],
          "codex_quota": rt.PINS["quota"]}


def forbidden(*args, **kwargs):
    pytest.fail("No subprocess, account probe, credit redemption or network is permitted")


@pytest.fixture
def router(tmp_path, monkeypatch):
    if not ROOT.is_dir():
        pytest.skip("Installed B2 router required")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(ROOT))
    for name, pin in HASHES.items():
        assert sha256((ROOT/(name+".py")).read_bytes()).hexdigest() == pin
    with patch.dict(os.environ, {"HOME":str(tmp_path), "CODEX_ACCOUNTS_ROOT":str(tmp_path/"pool"),
                                 "CODEX_ROUTER_ACCOUNT":"solo", "CODEX_ROUTER_BACKUP_AUTO_REDEEM":"0"},
                    clear=True), patch.dict(sys.modules):
        route = importlib.import_module("codex_routed_bin")
        for name in HASHES:
            assert Path(sys.modules[name].__file__).resolve() == (ROOT/(name+".py")).resolve()
        account = route.router
        assert account.get_accounts_root() == tmp_path/"pool"
        monkeypatch.setattr(account, "resolve_real_codex_bin", lambda: "fixture")
        monkeypatch.setattr(account, "_app_server_rpc", forbidden)
        monkeypatch.setattr(account, "_execute_redeem_tx_unlocked", forbidden)
        def fake_profiles(root, **kw):
            assert root == tmp_path/"pool"
            snaps = [account.AccountSnapshot(name, str(home), name+"@example.invalid", "pro", name,
                                            True, 1, 300, 2147483647, 1, 10080, 2147483647)
                     for name, home in account.discover_accounts(root)]
            return snaps, {s.alias:0 for s in snaps}
        monkeypatch.setattr(account, "_probe_all_with_generations", fake_profiles)
        yield route


@pytest.mark.parametrize("scenario", ["normal", "pre_quota", "post_quota", "failed", "none", "positive"])
def test_one_profile_contract(router, tmp_path, monkeypatch, scenario):
    # The extra dummy in the positive control is never available to B2.
    for profile in ([] if scenario == "none" else
                    ["solo","extra"] if scenario == "positive" else ["solo"]):
        home = tmp_path/profile
        home.mkdir()
        (home/"auth.json").write_text("{}")
        pool = tmp_path/"pool"
        pool.mkdir(exist_ok=True)
        (pool/profile).symlink_to(home, target_is_directory=True)
    attempts = []
    msg = dict(type="item.completed", item=dict(type="agent_message", text="proof"))
    usage = dict.fromkeys(cc.USAGE_KEYS, 1)
    def simulate(cmd, *, env, input_bytes, attempt, **kwargs):
        assert cmd[0] == "fixture" and input_bytes == b"synthetic"
        assert "features.plugins=false" in cmd and "features.remote_plugin=false" in cmd
        attempts.append(Path(env["CODEX_HOME"]).name)
        def emit(value):
            attempt.observe(False, (json.dumps(value)+"\n").encode())
        emit(dict(type="turn.started"))
        if scenario == "normal" or len(attempts) == 2:
            emit(msg)
            emit(dict(type="turn.completed", usage=usage))
            return 0, None
        if scenario == "post_quota":
            emit(msg)
        error = "temporary" if scenario == "failed" else "usage_limit_reached"
        emit(dict(type="turn.failed", error=dict(code=error)))
        return 1, None
    monkeypatch.setattr(router, "_run_once", simulate)
    args = ["exec", "--strict-config", "--model", cc.MODEL, *cc._config_args(tmp_path, "medium", {}),
            "--sandbox", "read-only", "--ephemeral", "--ignore-user-config", "--ignore-rules",
            "--skip-git-repo-check", "--output-last-message", str(tmp_path/"last"), "--json", "-"]
    stdin = io.TextIOWrapper(io.BytesIO(b"synthetic"))
    out, err = [io.TextIOWrapper(io.BytesIO(), write_through=True) for _ in range(2)]
    with patch.multiple(sys, stdin=stdin, stdout=out, stderr=err):
        rc = router.main(args)
    stderr = err.buffer.getvalue().decode()
    stdout = out.buffer.getvalue().decode()
    assert "BACKUP_AUTO_REDEEM" not in stderr
    if scenario == "none":
        assert rc and not attempts
        return
    expected = ["solo","extra"] if scenario == "positive" else ["solo"]
    assert attempts == expected, stderr
    assert cc._ROUTE.findall(stderr) == expected
    if scenario in ("normal","positive"):
        assert rc == 0 and cc.parse_cli_jsonl(stdout) == ("proof",usage)
    else:
        assert rc and "turn.failed" in stdout


@pytest.mark.parametrize("key", ["router", "account_router", "quota"])
def test_reject_unpinned_dependency(key, tmp_path):
    source = tmp_path/"changed.py"
    source.write_text("# unrelated version")
    with pytest.raises(ValueError, match="mismatch: "+key):
        rt._check_file(source, key)
