"""One stateless, tool-disabled turn through the routed Codex CLI."""

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from .runtime_static import AB_EFFORT, AB_MODEL, MODEL, VERSION, inspect_runtime

ACCOUNT = "zl701465"
USAGE_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
_VERSION = f"codex-cli {VERSION}"
_HOST_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)
_CLI = _HOST_HOME / ".local/bin/codex"
_REAL = _CLI.with_name("codex-real")
_ACCOUNT_HOME = _HOST_HOME / ".codex-accounts" / ACCOUNT
_PATH = f"{_CLI.parent}:/usr/local/bin:/usr/bin:/bin"
_ROUTE = re.compile(r"\[codex-router\]\s+routed to\s+(\S+)\s*\(")
_PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
               "http_proxy", "https_proxy", "all_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR")

# Override bundled code mode as well as disabling individual tools and transports.
_TOOL_CAPABILITIES = dict(tool_mode="direct", shell_type="disabled", apply_patch_tool_type=None,
                          experimental_supported_tools=[], supports_search_tool=False,
                          multi_agent_version="disabled", node_repl_disabled=True,
                          prefer_websockets=False, supports_parallel_tool_calls=False)
_DISABLED_FEATURES = """
shell_tool unified_exec apps browser_use image_generation computer_use hooks multi_agent
multi_agent_v2 goals memories sleep_tool code_mode code_mode_only code_mode_host view_image
unbounded_connection_retries tool_suggest workspace_dependencies deferred_executor
send_message_to_user_async request_permissions_tool token_budget current_time_reminder
multi_env_copy_file artifact standalone_web_search plugins remote_plugin
""".split()
CLI_OVERRIDES = (
    'model_provider="openai_no_retry"',
    'model_providers.openai_no_retry={name="OpenAI",requires_openai_auth=true,wire_api="responses",'
    'request_max_retries=0,stream_max_retries=0,supports_websockets=false}',
    *(f"features.{feature}=false" for feature in _DISABLED_FEATURES),
    'tools.update_plan.enabled=false', 'tools.experimental_request_user_input.enabled=false',
    'mcp_servers={}', 'web_search="disabled"', 'approval_policy="never"',
)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    usage: dict[str, int]
    elapsed_sec: float


def parse_cli_jsonl(stdout: str, last_message: str | None = None) -> tuple[str, dict[str, int]]:
    """Read the final agent message and usage from one completed turn."""
    messages = []
    usage = None
    for line in stdout.split("\n"):
        if not line.strip():
            continue
        event = json.loads(line)
        if not isinstance(event, dict) or not isinstance(kind := event.get("type"), str):
            raise ValueError("Malformed Codex event")
        if kind == "turn.completed":
            if usage is not None or not isinstance(usage := event.get("usage"), dict):
                raise ValueError("Multiple or malformed Codex turn receipts")
        elif kind.startswith("item."):
            item = event["item"]
            if item["type"] not in {"agent_message", "reasoning"}:
                raise ValueError("Unexpected tool or error item in Codex turn")
            if kind == "item.completed" and item["type"] == "agent_message":
                messages.append(item["text"])
        elif kind in {"error", "turn.failed"}:
            raise ValueError("Codex turn failed")
    if not isinstance(usage, dict) or any(
        type(usage.get(key)) is not int or usage[key] < 0 for key in USAGE_KEYS
    ):
        raise ValueError("Missing or invalid Codex turn usage")
    if not messages or not isinstance(messages[-1], str):
        raise ValueError("Missing final Codex message")
    final = messages[-1]
    if last_message is not None and last_message not in (final, final + "\n"):
        raise ValueError("Codex last-message file differs from the final JSONL message")
    return final, {key: usage[key] for key in USAGE_KEYS}


def _offline(directory: Path, *args: str, binary: Path = _REAL) -> str:
    codex_state = directory / "codex-state"
    codex_state.mkdir(exist_ok=True)
    return subprocess.run(
        [binary, *args], cwd=directory, input="", capture_output=True, text=True,
        env={"PATH": _PATH, "LANG": "C.UTF-8", "CODEX_HOME": str(codex_state)},
        timeout=20, check=True,
    ).stdout


def _config_args(directory: Path, effort: str, catalog: dict) -> list[str]:
    catalog_path = directory / "model-catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    return [flag for setting in (f'model_reasoning_effort="{effort}"', *CLI_OVERRIDES,
                                 f"model_catalog_json={json.dumps(str(catalog_path))}")
            for flag in ("-c", setting)]


def _catalog_overrides(entry):
    # Some internal ELF fields are absent from the CLI's serialized model schema.
    # Only request those two fields if advertised. Compare the full result exactly.
    optional = {"prefer_websockets", "supports_parallel_tool_calls"}
    return {key: value for key, value in _TOOL_CAPABILITIES.items()
            if key not in optional or key in entry}


def _check_binding(model: str, effort: str) -> None:
    if model == AB_MODEL and effort == AB_EFFORT:
        return
    if model == MODEL and effort in {"low", "medium"}:
        return
    raise ValueError("Unregistered model and effort combination")


@lru_cache(maxsize=1)
def _checked_catalog(effort: str, model: str = MODEL) -> dict:
    """Build and verify the effective tool-free catalog in a fresh offline home."""
    _check_binding(model, effort)
    with TemporaryDirectory(prefix="ha-hegel-b2-pin-") as directory:
        root = Path(directory)
        for binary in (_REAL, _CLI):
            if _offline(root, "--version", binary=binary).strip() != _VERSION:
                raise RuntimeError(f"HA-Hegel requires {_VERSION} on both CLI paths")
        models = json.loads(_offline(root, "debug", "models", "--bundled"))["models"]
        matches = [entry for entry in models if entry["slug"] == model]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one bundled entry for {model}")
        bundled = matches[0]
        if effort not in {v["effort"] for v in bundled["supported_reasoning_levels"]}:
            raise RuntimeError(f"Bundled model lacks {effort} effort")
        catalog = {"models": [bundled | _catalog_overrides(bundled)]}
        args = _config_args(root, effort, catalog)
        startup = json.loads(_offline(root, "--strict-config", *args, "app-server", "--print-startup-config"))
        if startup.get("appServerVersion") != VERSION:
            raise RuntimeError("Codex app server version mismatch")
        effective = json.loads(_offline(root, *args, "debug", "models"))
        if effective.get("models") != catalog["models"]:
            raise RuntimeError("Codex CLI did not select the tool-disabled model catalog")
    return catalog


def _static_gate(model: str = MODEL) -> dict:
    evidence = inspect_runtime() if model == MODEL else inspect_runtime(model)
    support_key = "medium_supported" if model == MODEL else "ultra_supported"
    if (evidence["version"] != VERSION or evidence["model"] != model
            or evidence[support_key] is not True):
        raise RuntimeError("CLI package does not match the study pin")
    return evidence


def validate_cli_pin(effort: str = "medium", *, model: str = MODEL) -> dict:
    """Run both static distribution checks and offline CLI checks before each study."""
    _check_binding(model, effort)
    _checked_catalog.cache_clear()
    static = _static_gate(model)
    catalog = _checked_catalog(effort, model)
    return dict(version=_VERSION, model=model, effort=effort, account=ACCOUNT,
                distribution=static["digests"], bundled_model_sha256=static["model_sha256"],
                catalog_tool_overrides=_catalog_overrides(catalog["models"][0]), request_max_retries=0,
                stream_max_retries=0, supports_websockets=False)


def live_response(prompt: str, *, model: str = MODEL, effort: str = "medium",
                  timeout: float = 300) -> LLMResponse:
    assert model != "gpt-6.2-astra", "gpt-6.2-astra is prohibited"
    _check_binding(model, effort)
    if timeout <= 0:
        raise ValueError("Codex timeout must be positive")
    # Reject package drift between turns and require a successful offline check
    # even if this client is called directly outside the study runner.
    _static_gate(model)
    catalog = _checked_catalog(effort, model)
    if _ACCOUNT_HOME.is_symlink() or not (_ACCOUNT_HOME / "auth.json").is_file():
        raise RuntimeError(f"Pinned Codex account {ACCOUNT} is unavailable")

    with TemporaryDirectory(prefix="ha-hegel-b2-turn-") as directory:
        root = Path(directory)
        work, pool = root / "work", root / "accounts"
        work.mkdir()
        pool.mkdir()
        # A singleton pool restricts identity without bypassing strict quota admission.
        (pool / ACCOUNT).symlink_to(_ACCOUNT_HOME, target_is_directory=True)
        env = {key: os.environ[key] for key in _PROXY_KEYS if key in os.environ}
        env.update(HOME=str(_HOST_HOME), PATH=_PATH, LANG="C.UTF-8", CODEX_ACCOUNTS_ROOT=str(pool),
                   CODEX_ROUTER_BACKUP_AUTO_REDEEM="0",
                   CODEX_ROUTER_TERM_GRACE_SEC="0.2")
        if model == AB_MODEL:
            # Otherwise the router classifies every ephemeral invocation as micro.
            env["CODEX_ROUTER_JOB_SIZE"] = "heavy"
        last = work / "last-message.txt"
        command = [str(_CLI), "exec", "--strict-config", "--model", model, *_config_args(root, effort, catalog),
                   "--sandbox", "read-only", "--ephemeral", "--ignore-user-config", "--ignore-rules",
                   "--skip-git-repo-check", "--output-last-message", str(last), "--json", "-"]
        start = monotonic()
        with subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8") as process:
            try:
                stdout, stderr = process.communicate(prompt, timeout=timeout)
            except subprocess.TimeoutExpired:
                process.terminate()  # The router forwards termination to codex-real.
                try:
                    process.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise TimeoutError("Codex CLI turn timed out") from None
        elapsed = monotonic() - start
        if process.returncode:
            if not _ROUTE.search(stderr) and "sufficient free headroom" in stderr:
                raise RuntimeError("Router declined for insufficient free headroom")
            raise RuntimeError(f"Routed Codex CLI exited with status {process.returncode}")
        if _ROUTE.findall(stderr) != [ACCOUNT]:
            raise RuntimeError(f"Codex CLI did not confirm routing to {ACCOUNT}")
        message, usage = parse_cli_jsonl(stdout, last.read_bytes().decode("utf-8"))
    return LLMResponse(message, usage, elapsed)
