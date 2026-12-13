"""One isolated Astra turn using the BPRR host distribution.

Reuse the frozen tool-free catalog, configuration and JSONL parser. Distribution
validation and the routed process environment belong to this campaign.
"""

from contextlib import suppress
from hashlib import sha256
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
import threading
from time import monotonic

from .. import cli_client as cli, runtime_static as runtime
from ..cli_client import ACCOUNT, LLMResponse, USAGE_KEYS, parse_cli_jsonl

AB_MODEL = "gpt-6.3-astra"
AB_EFFORT = "ultra"
TIMEOUT = 3600
ROUTE = dict(CODEX_ROUTER_ACCOUNT=ACCOUNT, CODEX_ROUTER_BACKUP_AUTO_REDEEM="0",
             CODEX_ROUTER_JOB_SIZE="heavy")

# Reviewed 0.177.3 distribution. Pin the layout manifest as well as both npm
# manifests, so their version, platform, dependency and entrypoint are fixed.
PINS = {
    "cli": "99202670099aab8856cd804db74b5398c44965763b3b36d368fe9a9f61d0d7fe",
    "real": "64e1e7e25161621c1730e0905117791f27b00094e9d5eacbd5f9a3124ccf986c",
    "router": "b66147b286929e54070c4443f4599f4135a7964fd49e815f3771ccd7c206268e",
    "account_router": "0a2b3f91e2283d8773b484dafdba8c0cb1c943b0e1b52488e229196100bebb53",
    "quota": "76eb75f7494330d2d3772d0bfb554afeda0714c8fe5dace5e18057bd22ef267b",
    "node": "e5207b0c9f178fe6b5caf8f5bab550b9f589a3f8e0e802165340e8bbf7f90927",
    "entry": "f9b71b1aa583ce0044f5b064997068db96696706e1922eff0dd071e25d9e6004",
    "npm": "83a738b190b2ed688bcceafb558106a599bb13e41551231a7511bd13cf78d321",
    "linux_npm": "1fc1fc4f71cf9b713b10ea1262ebfb749a412b274e6217bfed9fb4cda50ef33b",
    "layout": "71688db92f477540c739bac65395f261b5965e42b8abf51be9f835663ba181da",
    "elf": "09896056e5ecc23fa753f5bc300cdde6bf0226f5d09aa2fe9f3e7271bfc72d5e",
}


def check_binding(model: str, effort: str) -> None:
    if (model, effort) != (AB_MODEL, AB_EFFORT):
        raise ValueError("Unregistered BPRR model and effort combination")


def _static_gate() -> None:
    """Verify the entire local launch chain before any CLI subprocess."""
    relay = cli._HOST_HOME / "mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay"
    node = cli._HOST_HOME / ".nvm/versions/node/v22.17.1"
    package = node / "lib/node_modules/@openai/codex"
    linux = package / "node_modules/@openai/codex-linux-x64"
    layout = linux / "vendor" / runtime.TARGET
    files = dict(cli=cli._CLI, real=cli._REAL, router=relay / "codex_routed_bin.py",
                 account_router=relay / "codex_account_router.py", quota=relay / "codex_quota.py",
                 node=node / "bin/node", entry=package / "bin/codex.js", npm=package / "package.json",
                 linux_npm=linux / "package.json", layout=layout / "codex-package.json",
                 elf=layout / "bin/codex")
    for key, path in files.items():
        digest = sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != PINS[key]:
            raise ValueError(f"BPRR static runtime mismatch: {key}")
    for key in ("cli", "real", "node", "elf"):
        if not os.access(files[key], os.X_OK):
            raise ValueError(f"BPRR non-executable runtime component: {key}")
    # The wrappers use absolute paths. Check that these are the files just hashed.
    wrapper = cli._CLI.read_text()
    if (f'export CODEX_REAL_BIN="{cli._REAL}"' not in wrapper or
            f'exec python3 "{files["router"]}" "$@"' not in wrapper or
            f'exec {files["node"]} {files["entry"]} "$@"' not in cli._REAL.read_text()):
        raise ValueError("BPRR launcher path mismatch")
    runtime._embedded_model(files["elf"], AB_MODEL)


def validate_cli_pin(effort: str = AB_EFFORT, *, model: str = AB_MODEL) -> dict:
    """Offline preflight only. No account discovery or inference."""
    check_binding(model, effort)
    _static_gate()
    cli._checked_catalog.cache_clear()
    catalog = cli._checked_catalog(effort, model)
    return dict(version=f"codex-cli {runtime.VERSION}", model=model, effort=effort, account=ACCOUNT,
                distribution=dict(PINS), bundled_model_sha256=runtime.AB_MODEL_SHA,
                catalog_tool_overrides=cli._catalog_overrides(catalog["models"][0]),
                request_max_retries=0, stream_max_retries=0, supports_websockets=False)


def _stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.communicate(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # The launcher can exit while a descendant still belongs to its group.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


def live_response(prompt: str, *, model: str = AB_MODEL, effort: str = AB_EFFORT,
                  timeout: float = TIMEOUT) -> LLMResponse:
    check_binding(model, effort)
    if timeout != TIMEOUT:
        raise ValueError("BPRR requires a 3600-second timeout")
    _static_gate()
    catalog = cli._checked_catalog(effort, model)
    if cli._ACCOUNT_HOME.is_symlink() or not (cli._ACCOUNT_HOME / "auth.json").is_file():
        raise RuntimeError(f"Pinned Codex account {ACCOUNT} is unavailable")

    with TemporaryDirectory(prefix="ha-hegel-bprr-turn-") as directory:
        root = Path(directory)
        work, pool = root / "work", root / "accounts"
        work.mkdir()
        pool.mkdir()
        (pool / ACCOUNT).symlink_to(cli._ACCOUNT_HOME, target_is_directory=True)
        env = {key: os.environ[key] for key in cli._PROXY_KEYS if key in os.environ}
        env.update(ROUTE, HOME=str(cli._HOST_HOME), PATH=cli._PATH, LANG="C.UTF-8",
                   CODEX_ACCOUNTS_ROOT=str(pool), CODEX_ROUTER_TERM_GRACE_SEC="0.2")
        last = work / "last-message.txt"
        command = [str(cli._CLI), "exec", "--strict-config", "--model", model,
                   *cli._config_args(root, effort, catalog), "--sandbox", "read-only",
                   "--ephemeral", "--ignore-user-config", "--ignore-rules",
                   "--skip-git-repo-check", "--output-last-message", str(last), "--json", "-"]
        start = monotonic()
        main_thread = threading.current_thread() is threading.main_thread()
        prev_sigterm = None
        if main_thread:
            def _on_sigterm(signum, _frame):
                raise SystemExit(128 + signum)
            prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        try:
            with subprocess.Popen(command, cwd=work, env=env, start_new_session=True, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8") as process:
                try:
                    stdout, stderr = process.communicate(prompt, timeout=timeout)
                except BaseException as exc:
                    _stop_group(process)
                    if isinstance(exc, subprocess.TimeoutExpired):
                        raise TimeoutError("Codex CLI turn timed out") from None
                    raise
        finally:
            if main_thread and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        elapsed = monotonic() - start
        if process.returncode:
            if not cli._ROUTE.search(stderr) and "sufficient free headroom" in stderr:
                raise RuntimeError("Router declined for insufficient free headroom")
            raise RuntimeError(f"Routed Codex CLI exited with status {process.returncode}")
        if cli._ROUTE.findall(stderr) != [ACCOUNT]:
            raise RuntimeError(f"Codex CLI did not confirm routing to {ACCOUNT}")
        message, usage = parse_cli_jsonl(stdout, last.read_bytes().decode("utf-8"))
    return LLMResponse(message, usage, elapsed)
