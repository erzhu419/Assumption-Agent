"""Continue the 66 untouched Stage A cells after unanswered calls 53 and 130.

The two earlier journals stay read-only. Call 129 is a committed fragment,
never a completed trajectory. The new chain starts at count 130 and its own
protocol digest. Only a journaled response or a classified transport loss
can close a debit. Any other interrupted request requires reconciliation.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
import re
import signal
import subprocess
from tempfile import TemporaryDirectory
import threading
from time import monotonic

from .. import checkpoint as cp
from . import client, continue_a as cont1, metrics, panels, runner

PARENT_DIR = cont1.PARENT_DIR
CONT1_DIR = cont1.CONT_DIR
CONT2_DIR = runner._LIVE_ROOT / "stage_a_proofnet32_cont2"
CONT1_REGISTRY_PATH = cont1.CONT_REGISTRY_PATH
CONT2_REGISTRY_PATH = runner._LIVE_ACCOUNT_DIR / "live_cont2_registry.json"
CONT1_SNAPSHOT_SHA256 = "1ee7b75465351283880dcb4e09729a45d90605732fa8b68d102dc530fb268e6b"
CONT1_PROTOCOL_SHA256 = "0db300ee8f42f412d6345e7cb787505f48f331e3b58b6def896d5d40faf9a352"
CONT1_CURSOR_SHA256 = "f23bb230e4d73db1dc198bacfd9791fbf59c52b06775b8945d85e4579316eb5f"
CARRIED_COMMITTED = 128
CARRIED_DISPATCHED = 130
CONT1_NEW_DISPATCHED = 77
CONT1_NEW_COMMITTED = 76
STAGE_A_TOTAL_BUDGET = 512
MAX_NEW_CALLS = STAGE_A_TOTAL_BUDGET - CARRIED_DISPATCHED
QUARANTINED_CONT1_JOB = ("016-01.json", "exercise_2_24", "01")
MAX_CONSECUTIVE_TRANSPORT_FAULTS = 2
MAX_NEW_QUARANTINED_CELLS = 3

# Only continuation 2 uses the operator's a4ac569 router and account selection.
CONT2_PINS = dict(client.PINS,
                  router="9867f922273e658863904e0e5753de0b5837178d419063c92dacb2b0037bd88b",
                  account_router="fe29e424b9dfb9eb775e49403bff582e153aa197c8bf81960941ab7fe89d368d")
CONT2_ROUTE = dict(CODEX_ROUTER_BACKUP_AUTO_REDEEM="0", CODEX_ROUTER_JOB_SIZE="heavy")
ROUTING_POLICY = "operator_router"
_VALID_ACCOUNT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_TRANSIENT = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:http(?:/\d(?:\.\d)?)?\s+|status(?:[\s_-]*code)?[\s:=]+)(?:502|503|504)(?!\s*ms\b)|"
    r"bad gateway|service unavailable|gateway timeout|internal server error|"
    r"stream disconnected|connection reset|econnreset|broken pipe|"
    r"unexpected eof|eof occurred|tls handshake|connection closed before"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)
_FATAL = re.compile(
    r"(?<![a-z0-9])(?:401|403|429|unauthorized|unauthenticated|forbidden|"
    r"too[\s_-]*many[\s_-]*requests|usage[\s_-]*limit(?:_reached)?|"
    r"rate[\s_-]*limit(?:_exceeded)?|quota|insufficient|headroom|exhausted|credits|billing|"
    r"invalid[\s_-]*api[\s_-]*key|invalid[\s_-]*grant|refresh[\s_-]*token(?:[\s_-]*\w+)?|"
    r"(?:access|id|invalid|expired)[\s_-]*token|token[\s_-]*expired|revoked|"
    r"sign[\s_-]*in|log[\s_-]*in|re[\s_-]*auth\w*|session[\s_-]*expired|credentials?|"
    r"oauth|authentication|authorization|auth[\s_-]*(?:error|fail\w*|invalid|expired|required)|"
    r"account|suspended|banned|limit[\s_-]*reached)(?![a-z0-9])",
    re.IGNORECASE,
)
_TRANSIENT_PREFIX = "Transient post-route transport error (exit "
_TRANSIENT_ERR_RE = re.compile(r"^Transient post-route transport error \(exit [1-9]\d*\): \S.*$", re.S)


class ClassifiedTransientTransportError(RuntimeError):
    pass


def _static_gate() -> None:
    """Verify the entire local launch chain before any CLI subprocess."""
    cli = client.cli
    relay = cli._HOST_HOME / "mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay"
    node = cli._HOST_HOME / ".nvm/versions/node/v22.17.1"
    package = node / "lib/node_modules/@openai/codex"
    linux = package / "node_modules/@openai/codex-linux-x64"
    layout = linux / "vendor" / client.runtime.TARGET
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
        if digest.hexdigest() != CONT2_PINS[key]:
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
    client.runtime._embedded_model(files["elf"], client.AB_MODEL)


def _validate_cli_pin(effort: str = client.AB_EFFORT, *, model: str = client.AB_MODEL) -> dict:
    """Offline preflight only. No account discovery or inference."""
    client.check_binding(model, effort)
    _static_gate()
    client.cli._checked_catalog.cache_clear()
    catalog = client.cli._checked_catalog(effort, model)
    return dict(version=f"codex-cli {client.runtime.VERSION}", model=model, effort=effort,
                account=ROUTING_POLICY, distribution=dict(CONT2_PINS),
                bundled_model_sha256=client.runtime.AB_MODEL_SHA,
                catalog_tool_overrides=client.cli._catalog_overrides(catalog["models"][0]),
                request_max_retries=0, stream_max_retries=0, supports_websockets=False)


def _accounts_root():
    return client.cli._HOST_HOME / ".codex-accounts"


def _valid_account(alias):
    return isinstance(alias, str) and bool(_VALID_ACCOUNT_RE.fullmatch(alias))


def _known_accounts(accounts_root=None):
    """Snapshot configured aliases without reading credentials or selecting a route."""
    root = _accounts_root() if accounts_root is None else Path(accounts_root)
    try:
        if root.is_symlink() or not root.is_dir():
            raise RuntimeError("Codex accounts directory is unavailable or aliased")
        accounts = frozenset(
            path.name for path in root.iterdir()
            if not path.name.startswith("_") and _valid_account(path.name)
            and not path.is_symlink() and path.is_dir()
            and not (path / "auth.json").is_symlink() and (path / "auth.json").is_file()
        )
    except OSError as exc:
        raise RuntimeError("Cannot inspect configured Codex accounts") from exc
    if not accounts:
        raise RuntimeError("No configured Codex accounts")
    return accounts


def _decode_stream(data):
    if data is None:
        return ""
    return data.decode("utf-8", errors="replace") if isinstance(data, (bytes, bytearray)) else str(data)


def _tail(text):
    return " ".join(text.strip().split())[-400:]


def _extract_json_strings(obj, out):
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _extract_json_strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _extract_json_strings(v, out)


def _decoded_text(stream):
    parts = [stream, re.sub(r"\\[nrt\"]", " ", stream)]
    for line in stream.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        _extract_json_strings(parsed, parts)
    return "\n".join(parts)


def _has_fatal(stdout, stderr):
    return bool(_FATAL.search(_decoded_text(stderr)) or _FATAL.search(_decoded_text(stdout)))


def _raise_exit_error(returncode, stdout, stderr, *, allowed_accounts):
    if (not isinstance(allowed_accounts, (set, frozenset)) or not allowed_accounts
            or not all(_valid_account(alias) for alias in allowed_accounts)):
        raise ValueError("Expected a non-empty set of valid account aliases")
    # Inspect both raw and JSONL-decoded stdout/stderr for fatal markers; search
    # transient markers strictly after the complete confirmed routing line.
    stderr_tail = _tail(stderr)
    stdout_tail = _tail(stdout)
    diag = stderr_tail or stdout_tail
    route_matches = list(client.cli._ROUTE.finditer(stderr))
    if not route_matches and "sufficient free headroom" in stderr:
        raise RuntimeError(f"Router declined for insufficient free headroom: {diag}")
    if (len(route_matches) == 1 and route_matches[0].group(1) in allowed_accounts
            and not _has_fatal(stdout, stderr)):
        nl = stderr.find("\n", route_matches[0].end())
        post_route = "" if nl == -1 else stderr[nl + 1:]
        if _TRANSIENT.search(post_route) and not _FATAL.search(stderr_tail):
            raise ClassifiedTransientTransportError(f"{_TRANSIENT_PREFIX}{returncode}): {stderr_tail}")
    raise RuntimeError(f"Routed Codex CLI exited with status {returncode}: {diag}")


def _classified_live_response(prompt: str, *, model: str = client.AB_MODEL,
                              effort: str = client.AB_EFFORT,
                              timeout: float = client.TIMEOUT) -> tuple[client.LLMResponse, str]:
    """Let the host router choose a configured account and report the confirmed alias."""
    client.check_binding(model, effort)
    if timeout != client.TIMEOUT:
        raise ValueError("BPRR requires a 3600-second timeout")
    _static_gate()
    catalog = client.cli._checked_catalog(effort, model)
    allowed_accounts = _known_accounts()

    with TemporaryDirectory(prefix="ha-hegel-bprr-turn-") as directory:
        root = Path(directory)
        work = root / "work"
        work.mkdir()
        env = {key: os.environ[key] for key in client.cli._PROXY_KEYS if key in os.environ}
        env.update(CONT2_ROUTE, HOME=str(client.cli._HOST_HOME), PATH=client.cli._PATH, LANG="C.UTF-8",
                   CODEX_ROUTER_TERM_GRACE_SEC="0.2")
        last = work / "last-message.txt"
        command = [str(client.cli._CLI), "exec", "--strict-config", "--model", model,
                   *client.cli._config_args(root, effort, catalog), "--sandbox", "read-only",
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
                    client._stop_group(process)
                    if isinstance(exc, subprocess.TimeoutExpired):
                        partial_out = _decode_stream(exc.output)
                        partial_err = _decode_stream(exc.stderr)
                        partial_routes = client.cli._ROUTE.findall(partial_err)
                        if partial_routes and (len(partial_routes) != 1 or partial_routes[0] not in allowed_accounts):
                            raise RuntimeError(
                                f"Codex CLI timed out with contradictory routing: {_tail(partial_err)}"
                            ) from None
                        if _has_fatal(partial_out, partial_err):
                            diag = _tail(partial_err) or _tail(partial_out)
                            raise RuntimeError(f"Codex CLI timed out after fatal diagnostic: {diag}") from None
                        raise TimeoutError("Codex CLI turn timed out") from None
                    raise
        finally:
            if main_thread and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        elapsed = monotonic() - start
        if process.returncode:
            _raise_exit_error(process.returncode, stdout, stderr, allowed_accounts=allowed_accounts)
        routes = client.cli._ROUTE.findall(stderr)
        if len(routes) != 1 or routes[0] not in allowed_accounts:
            raise RuntimeError(f"Codex CLI did not confirm routing to a configured account: {_tail(stderr)}")
        message, usage = client.parse_cli_jsonl(stdout, last.read_bytes().decode("utf-8"))
    return client.LLMResponse(message, usage, elapsed), routes[0]


def _check_cont1_registry():
    cont1._regular(CONT1_REGISTRY_PATH)
    stored = runner._read(CONT1_REGISTRY_PATH)
    # The protocol itself is independently pinned and replayed under the same locks.
    proto = runner._read(CONT1_DIR / "protocol.json")
    expected = dict(out_dir=str(CONT1_DIR.resolve()), approved_commit=proto["approved_commit"],
                    protocol_sha256=CONT1_PROTOCOL_SHA256, status="in_progress",
                    carried_dispatched=cont1.CARRIED_DISPATCHED, max_new_calls=cont1.MAX_NEW_CALLS,
                    new_dispatched_calls=CONT1_NEW_DISPATCHED, new_committed_calls=CONT1_NEW_COMMITTED,
                    new_quarantined_calls=0, cursor_sha256=CONT1_CURSOR_SHA256)
    if cp.digest(stored) != cp.digest(expected):
        raise ValueError("First continuation registry differs from frozen progress")


def _verify_cont1(directory, rows=None):
    """Read and replay the 30 closed cells, the single fragment and its unanswered turn."""
    if not directory.is_dir() or directory.absolute() != directory.resolve():
        raise ValueError("Missing or aliased first continuation directory")
    digests = {}
    for path in directory.iterdir():
        cont1._regular(path)
        if path.name != "run.lock":
            digests[path.name] = sha256(path.read_bytes()).hexdigest()
    if len(digests) != 34 or cp.digest(digests) != CONT1_SNAPSHOT_SHA256:
        raise ValueError("Frozen first continuation snapshot changed")

    proto = runner._read(directory / "protocol.json")
    stable = {k: v for k, v in proto.items() if k not in ("index_prep_sec", "protocol_sha256")}
    if not cp.digest(stable) == proto["protocol_sha256"] == CONT1_PROTOCOL_SHA256:
        raise ValueError("Frozen first continuation protocol changed")
    metrics.duration(proto["index_prep_sec"])
    for name, expected in proto["code"].items():
        path = runner._HERE.parent / name
        cont1._regular(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen code drift: {name}")

    rows = panels.load_panel("a") if rows is None else rows
    jobs = cont1._jobs(directory, rows)
    if (proto["stage"] != "a" or proto["mode"] != "live" or proto["arms"] != list(panels.ARMS)
            or proto["turns"] != metrics.TURNS or proto["rows_sha256"] != cp.digest(rows)
            or proto["parent_protocol_sha256"] != cont1.PARENT_PROTOCOL_SHA256
            or proto["parent_snapshot_sha256"] != cont1.PARENT_SNAPSHOT_SHA256
            or proto["carried_dispatched"] != cont1.CARRIED_DISPATCHED
            or proto["carried_committed"] != cont1.CARRIED_COMMITTED
            or proto["max_new_calls"] != cont1.MAX_NEW_CALLS or proto["max_calls"] != STAGE_A_TOTAL_BUDGET
            or "bprr/continue_a.py" not in proto["code"] or len(jobs) != 128
            or [p.name for p, _, _ in jobs[62:64]] != ["016-00.json", "016-11.json"]):
        raise ValueError("Unexpected first continuation design or ancestry")

    chain = cont1._Chain(dict(count=cont1.CARRIED_DISPATCHED, sha256=CONT1_PROTOCOL_SHA256))
    records = [cont1._replay_cell(*job, proto, chain) for job in jobs[31:61]]
    path, row, arm = jobs[61]
    fragment = cont1._replay_cell(path, row, arm, proto, chain)
    attempts = fragment["attempts"]
    expected = dict(count=CARRIED_DISPATCHED - 1, sha256=CONT1_CURSOR_SHA256)
    cursor = runner._read(directory / "cursor.json")
    if (chain.quarantines or any(not metrics.finished(r["attempts"]) for r in records)
            or (path.name, row["id"], arm) != QUARANTINED_CONT1_JOB
            or "status" in fragment or "quarantine" in fragment
            or len(attempts) != 1 or metrics.finished(attempts)
            or not cp.digest(cursor) == cp.digest(chain.head) == cp.digest(expected)):
        raise ValueError("Unexpected first continuation cursor, cell or fragment")
    pending = runner._read(directory / "pending.json")
    key = runner._key(row, arm, attempts, proto, chain.head)[1]
    if key["turn"] != 2 or key["ordinal"] != CARRIED_DISPATCHED or cp.digest(pending) != cp.digest(key):
        raise ValueError("Expected exactly the unanswered dispatch at ordinal 130")
    return proto, records, fragment, pending


def _protocol(parent, mode, approved_commit):
    client.check_binding(parent["model"], parent["effort"])
    if (CARRIED_COMMITTED != cont1.CARRIED_COMMITTED + CONT1_NEW_COMMITTED
            or CARRIED_DISPATCHED != cont1.CARRIED_DISPATCHED + CONT1_NEW_DISPATCHED
            or cont1.MAX_NEW_CALLS + cont1.CARRIED_DISPATCHED != STAGE_A_TOTAL_BUDGET
            or MAX_NEW_CALLS + CARRIED_DISPATCHED != STAGE_A_TOTAL_BUDGET
            or STAGE_A_TOTAL_BUDGET != runner._LIVE_MAX_CALLS["a"]
            or 66 * metrics.TURNS > MAX_NEW_CALLS):
        raise ValueError("Stage A continuation budget mismatch")
    mismatch = "Runtime differs from the frozen Stage A protocol"
    if parent.get("route") != dict(CONT2_ROUTE, CODEX_ROUTER_ACCOUNT=client.ACCOUNT):
        raise ValueError(mismatch)
    config = dict(
        schema=1, stage="a", mode=mode, arms=list(panels.ARMS), turns=metrics.TURNS,
        model=parent["model"], effort=parent["effort"], timeout=client.TIMEOUT,
        route=CONT2_ROUTE, routing_policy=ROUTING_POLICY, panel_sha256=parent["panel_sha256"],
        rows_sha256=parent["rows_sha256"], parent_protocol_sha256=cont1.PARENT_PROTOCOL_SHA256,
        parent_snapshot_sha256=cont1.PARENT_SNAPSHOT_SHA256,
        cont1_protocol_sha256=CONT1_PROTOCOL_SHA256, cont1_snapshot_sha256=CONT1_SNAPSHOT_SHA256,
        cont1_cursor_sha256=CONT1_CURSOR_SHA256,
        code={**parent["code"], "bprr/continue_a.py": sha256(Path(cont1.__file__).read_bytes()).hexdigest(),
              "bprr/continue_a2.py": sha256(Path(__file__).read_bytes()).hexdigest()},
        carried_committed=CARRIED_COMMITTED, carried_dispatched=CARRIED_DISPATCHED,
        quarantined_parent_job=list(cont1.QUARANTINED_PARENT_JOB),
        quarantined_cont1_job=list(QUARANTINED_CONT1_JOB),
        max_calls=STAGE_A_TOTAL_BUDGET, max_new_calls=MAX_NEW_CALLS,
        max_new_quarantined_cells=MAX_NEW_QUARANTINED_CELLS,
        max_consecutive_transport_faults=MAX_CONSECUTIVE_TRANSPORT_FAULTS)
    if mode == "live":
        if (not isinstance(approved_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", approved_commit)
                or runner._git_clean_head() != approved_commit):
            raise ValueError("Live runs require the approved commit at HEAD")
        config.update(approved_commit=approved_commit, lean=cont1.lean_preflight.preflight(),
                      executables=runner.lean_box.runtime_digests(),
                      runtime=_validate_cli_pin(parent["effort"], model=parent["model"]))
        # Compare the entire runtime after applying just the three permitted changes.
        frozen = parent.get("runtime")
        if not isinstance(frozen, dict) or not isinstance(frozen.get("distribution"), dict):
            raise ValueError(mismatch)
        distribution = dict(frozen["distribution"], router=CONT2_PINS["router"],
                            account_router=CONT2_PINS["account_router"])
        expected = dict(frozen, account=ROUTING_POLICY, distribution=distribution)
        if (cp.digest(config["runtime"]) != cp.digest(expected)
                or any(cp.digest(config[key]) != cp.digest(parent.get(key))
                       for key in ("lean", "executables", "timeout"))):
            raise ValueError(mismatch)
    return dict(config, protocol_sha256=cp.digest(config))


class _Chain(cont1._Chain):
    """Keep the original chain format with this segment's offset and loss limits."""

    def check_breaker(self):
        if (self.consecutive >= MAX_CONSECUTIVE_TRANSPORT_FAULTS
                or self.quarantines > MAX_NEW_QUARANTINED_CELLS):
            raise RuntimeError("Stage A continuation halted by transport-fault circuit breaker")

    def progress(self, *, previous=False):
        # For an interrupted commit the host still anchors the preceding digest.
        head = self.previous if previous else self.head
        lost = self.quarantines - int(previous and "response" not in self.last_pending)
        return dict(cursor_sha256=head["sha256"], new_quarantined_calls=lost,
                    new_committed_calls=head["count"] - CARRIED_DISPATCHED - lost)


def _allowed_error(error):
    # Require the exact classified exit format and reject any fatal keyword.
    return isinstance(error, str) and (
        error == cont1._QUARANTINABLE_TIMEOUT
        or (bool(_TRANSIENT_ERR_RE.fullmatch(error)) and not _FATAL.search(error))
    )


def _match_turn(attempt, key):
    # JSON booleans and integral floats must not stand in for call numbers.
    if type(attempt.get("ordinal")) is not int or type(attempt.get("turn")) is not int:
        raise ValueError("Invalid Stage A call ordinal or turn")
    runner._match(attempt, key)


def _check_routed_account(attempt, mode):
    # Historical aliases need not remain configured when the journal is replayed.
    if mode == "live":
        if not _valid_account(attempt.get("routed_account")):
            raise ValueError("Missing or invalid routed_account in live attempt")
    elif "routed_account" in attempt:
        raise ValueError("Unexpected routed_account in mock attempt")


def _replay_cell(path, row, arm, config, chain):
    """Validate a trajectory or fragment without passing a writable journal to Lean."""
    record = runner._read(path)
    runner._match(record, dict(theorem_id=row["id"], arm=arm,
                               protocol_sha256=config["protocol_sha256"]))
    prior = []
    for attempt in record["attempts"]:
        if metrics.finished(prior) or "verification_in_progress" in attempt:
            raise ValueError("Unexpected or interrupted attempt")
        _match_turn(attempt, runner._key(row, arm, prior, config, chain.head)[1])
        _check_routed_account(attempt, config["mode"])
        runner._phases(config, row, arm, prior, attempt)
        prior.append(attempt)
        chain.advance(attempt)
    if record.get("status") == cont1._FAULT:
        key = runner._key(row, arm, prior, config, chain.head)[1]
        fault = record.get("quarantine", {})
        error = fault.get("error")
        if (metrics.finished(prior) or not _allowed_error(error)
                or cp.digest(fault) != cp.digest(cont1._fault(key, error))):
            raise ValueError("Invalid transport quarantine receipt")
        chain.advance(key, fault)
    elif not prior or "status" in record or "quarantine" in record:
        raise ValueError("Invalid cell receipt")
    return record


def _registration(directory, config, chain, active, fresh):
    dispatched = chain.head["count"] - CARRIED_DISPATCHED + int(active is not None)
    if not 0 <= dispatched <= MAX_NEW_CALLS:
        raise ValueError("Restored continuation exceeds the call budget")
    entry = dict(out_dir=str(directory.resolve()), approved_commit=config.get("approved_commit"),
                 protocol_sha256=config["protocol_sha256"], status="in_progress",
                 carried_dispatched=CARRIED_DISPATCHED, max_new_calls=MAX_NEW_CALLS,
                 new_dispatched_calls=dispatched, **chain.progress())
    if config["mode"] == "mock":
        return entry
    path = CONT2_REGISTRY_PATH
    if not path.exists() and not path.is_symlink():
        if dispatched:
            raise ValueError("Missing continuation registry for existing work")
        return entry
    cont1._regular(path)
    stored = runner._read(path)
    if stored.get("status") == "completed":
        raise ValueError("Stage A continuation already completed")
    if fresh:
        raise ValueError("Missing protocol for registered continuation")
    # A commit can only lag by its last turn, and never by a dispatch.
    # Compare canonical digests to distinguish e.g. True, 1 and 1.0.
    if cp.digest(stored) != cp.digest(entry):
        if (active is not None or chain.previous is None or
                cp.digest(stored) != cp.digest(dict(entry, **chain.progress(previous=True)))):
            raise ValueError("Continuation registry disagrees with restored receipts or protocol")
    return entry


def _restore_cont(directory, config, jobs):
    """Reconstruct both kinds of debits before repairing any interrupted commit."""
    protocol = directory / "protocol.json"
    cursor = directory / "cursor.json"
    pending = directory / "pending.json"
    summary = directory / "summary.json"
    if (directory / "index_prep.pending").exists():
        raise ValueError("Interrupted public index preparation. Reconcile before continuing.")
    fresh = not protocol.exists()
    found = set(directory.iterdir()) - {directory / "run.lock", protocol, cursor, pending, summary}
    index_prep_sec = 0.
    if fresh:
        if found or cursor.exists() or pending.exists() or summary.exists():
            raise ValueError("Missing protocol for continuation receipts")
    else:
        stored = runner._read(protocol)
        index_prep_sec = metrics.duration(stored.pop("index_prep_sec"))
        if cp.digest(stored) != cp.digest(config):
            raise ValueError("Continuation protocol drift")

    initial = dict(count=CARRIED_DISPATCHED, sha256=config["protocol_sha256"])
    chain = _Chain(initial)
    saved = {}
    next_key = None
    for path, row, arm in jobs:
        if path in found:
            chain.check_breaker()
            found.remove(path)
            record = _replay_cell(path, row, arm, config, chain)
            saved[path] = record
            if cont1._closed(record):
                continue
        seq = saved[path]["attempts"] if path in saved else []
        next_key = runner._key(row, arm, seq, config, chain.head)[1]
        break
    if found or (next_key is not None and summary.exists()):
        raise ValueError("Unexpected or missing continuation receipts")

    committed = runner._read(cursor) if cursor.exists() else initial
    active = runner._read(pending) if pending.exists() else None
    interrupted = active is not None and cp.digest(active) == cp.digest(chain.last_pending)
    if interrupted:
        if cp.digest(committed) not in (cp.digest(chain.previous), cp.digest(chain.head)):
            raise ValueError("Cursor mismatch at interrupted commit")
        active = None
    elif cp.digest(committed) != cp.digest(chain.head):
        raise ValueError("Missing or changed receipt at committed cursor")
    if active is not None:
        if next_key is None or "response" not in active:
            raise ValueError("Interrupted pending request. Reconcile before continuing.")
        _match_turn(active, next_key)
        _check_routed_account(active, config["mode"])
        if "verification_in_progress" in active:
            raise ValueError("Interrupted Lean phase. Reconcile before continuing.")
        metrics.validate_response(active["response"])

    entry = _registration(directory, config, chain, active, fresh)
    if fresh:
        cp.save(protocol, dict(config, index_prep_sec=index_prep_sec))
    if interrupted:
        cp.save(cursor, chain.head)
        pending.unlink()
    if config["mode"] == "live":
        cp.save(CONT2_REGISTRY_PATH, entry)
    chain.check_breaker()
    # A quarantined repair arm is permanently closed, even with zero attempts.
    remaining = [job for job in jobs if job[0] not in saved or not cont1._closed(saved[job[0]])]
    index_prep_sec = runner._prepare_index(directory, config, remaining, saved, index_prep_sec, fresh)
    return saved, active, chain, entry, index_prep_sec


def _dispatch(text, key, config, pending, entry):
    live = config["mode"] == "live"
    if live and runner._git_clean_head() != config["approved_commit"]:
        raise ValueError("Live runs require the approved commit at HEAD")
    new = entry["new_dispatched_calls"] + 1
    if (type(new) is not int or not 1 <= new <= MAX_NEW_CALLS
            or CARRIED_DISPATCHED + new > STAGE_A_TOTAL_BUDGET
            or type(key["ordinal"]) is not int or key["ordinal"] != CARRIED_DISPATCHED + new):
        raise ValueError("Invalid Stage A request ordinal or call budget exceeded")
    cp.save(pending, key)
    entry["new_dispatched_calls"] = new
    if live:
        cp.save(CONT2_REGISTRY_PATH, entry)
    try:
        if live:
            reply, routed_account = _classified_live_response(
                text, model=config["model"], effort=config["effort"], timeout=client.TIMEOUT)
        else:
            reply = runner._request(text, key["turn"], config)
    except (TimeoutError, ClassifiedTransientTransportError) as exc:
        # A scrubbed tail can expose a fatal phrase split across raw stderr lines.
        # Never advance past a quarantine that replay would reject.
        if (isinstance(exc, TimeoutError) and str(exc) != cont1._QUARANTINABLE_TIMEOUT
                or not _allowed_error(str(exc))):
            raise
        return key, cont1._fault(key, str(exc))
    active = dict(key, response=asdict(reply))
    if live:
        active["routed_account"] = routed_account
    _check_routed_account(active, config["mode"])
    cp.save(pending, active)
    return active, None


def _execute(directory, config, rows, parent_audit, cont1_audit):
    jobs = cont1._jobs(directory, rows)[62:]
    saved, active, chain, entry, prep = _restore_cont(directory, config, jobs)
    pending = directory / "pending.json"
    live = config["mode"] == "live"
    records = []
    for path, row, arm in jobs:
        record = saved.get(path, dict(theorem_id=row["id"], arm=arm, attempts=[],
                                      protocol_sha256=config["protocol_sha256"]))
        seq = record["attempts"]
        while not cont1._closed(record):
            text, key = runner._key(row, arm, seq, config, chain.head)
            fault = None
            if active is None:
                active, fault = _dispatch(text, key, config, pending, entry)
            _match_turn(active, key)
            if fault is None:
                runner._phases(config, row, arm, seq, active, pending)
                seq.append(active)
            else:
                record.update(status=cont1._FAULT, quarantine=fault)
            cp.save(path, record)
            chain.advance(active, fault)
            cp.save(directory / "cursor.json", chain.head)
            pending.unlink()
            entry.update(chain.progress())
            if live:
                cp.save(CONT2_REGISTRY_PATH, entry)
            chain.check_breaker()
            active = None
        records.append(record)

    parent, earlier, parent_pending = parent_audit
    first, continued, fragment, cont1_pending = cont1_audit
    report = summarize_continued2(
        earlier, continued, records, parent_pending=parent_pending, cont1_fragment=fragment,
        cont1_pending=cont1_pending, new_dispatched_calls=entry["new_dispatched_calls"],
        parent_index_prep_sec=parent["index_prep_sec"], cont1_index_prep_sec=first["index_prep_sec"],
        cont2_index_prep_sec=prep)
    report.update(protocol_sha256=config["protocol_sha256"], mode=config["mode"],
                  parent_protocol_sha256=cont1.PARENT_PROTOCOL_SHA256,
                  parent_snapshot_sha256=cont1.PARENT_SNAPSHOT_SHA256,
                  cont1_protocol_sha256=CONT1_PROTOCOL_SHA256, cont1_snapshot_sha256=CONT1_SNAPSHOT_SHA256)
    summary = directory / "summary.json"
    if summary.exists():
        if cp.digest(json.loads(summary.read_text())) != cp.digest(report):
            raise ValueError("Changed continuation summary")
    else:
        cp.write_json(summary, report)
    if live:
        entry["status"] = "completed"
        cp.save(CONT2_REGISTRY_PATH, entry)
    return report


def _carried_gap(source, job, expected, pending, ordinal, fragments):
    path, row, arm = job
    if (path.name, row["id"], arm) != expected or "response" in pending:
        raise ValueError("Unexpected carried gap")
    _match_turn(pending, dict(theorem_id=row["id"], arm=arm, turn=fragments + 1, ordinal=ordinal))
    return dict(source=source, file=path.name, theorem_id=row["id"], arm=arm,
                turn=pending["turn"], ordinal=ordinal, fragment_calls=fragments,
                prompt_sha256=pending["prompt_sha256"], lost_pending_calls=1)


def summarize_continued2(parent_records, cont1_records, cont2_records, *, parent_pending,
                         cont1_fragment, cont1_pending, new_dispatched_calls,
                         parent_index_prep_sec, cont1_index_prep_sec, cont2_index_prep_sec):
    """Conserve every ordinal. Only completed cells enter observed or paired scores."""
    panel = panels.load_panel("a")
    ids = [r["id"] for r in panel]
    jobs = cont1._jobs(Path("."), panel)
    if (len(ids) != 32 or len(parent_records) != 30 or len(cont1_records) != 30
            or len(cont2_records) != 66 or len(cont1_fragment["attempts"]) != 1
            or metrics.finished(cont1_fragment["attempts"])
            or "status" in cont1_fragment or "quarantine" in cont1_fragment):
        raise ValueError("Expected two frozen 30-cell prefixes, one fragment and 66 new cells")

    attempts = [a for record in cont2_records for a in record["attempts"]]
    accounts = [a["routed_account"] for a in attempts if "routed_account" in a]
    if accounts and (len(accounts) != len(attempts) or not all(_valid_account(a) for a in accounts)):
        raise ValueError("Inconsistent routed_account metadata in cont2")
    counts = Counter(accounts)

    observed, gaps = [], []
    ordinal = 0
    records = [*parent_records, None, *cont1_records, cont1_fragment, *cont2_records]
    for j, (job, record) in enumerate(zip(jobs, records, strict=True)):
        path, row, arm = job
        if j == 30:
            ordinal += 1
            if ordinal != cont1.CARRIED_DISPATCHED:
                raise ValueError("Unexpected parent gap ordinal")
            gaps.append(_carried_gap("parent", job, cont1.QUARANTINED_PARENT_JOB, parent_pending,
                                     ordinal, 0))
            continue
        runner._match(record, dict(theorem_id=row["id"], arm=arm))
        seq = record["attempts"]
        for turn, attempt in enumerate(seq, 1):
            ordinal += 1
            _match_turn(attempt, dict(turn=turn, ordinal=ordinal))
        if j == 61:
            ordinal += 1
            if ordinal != CARRIED_DISPATCHED:
                raise ValueError("Unexpected first continuation gap ordinal")
            gaps.append(_carried_gap("cont1", job, QUARANTINED_CONT1_JOB, cont1_pending, ordinal, 1))
        elif record.get("status") == cont1._FAULT:
            fault = record["quarantine"]
            ordinal += 1
            if (j < 62 or metrics.finished(seq) or fault["debited_calls"] != 1
                    or fault["turn"] != len(seq) + 1 or fault["ordinal"] != ordinal
                    or not _allowed_error(fault["error"])):
                raise ValueError("Invalid fragment in quarantine")
            gaps.append(dict(source="cont2", file=path.name, theorem_id=row["id"], arm=arm,
                             fragment_calls=len(seq), lost_pending_calls=1, **fault))
        elif "status" in record or "quarantine" in record:
            raise ValueError("Invalid Stage A cell status")
        else:
            observed.append(record)

    completed_calls = sum(len(r["attempts"]) for r in observed)
    fragments = sum(q["fragment_calls"] for q in gaps)
    lost = sum(q["lost_pending_calls"] for q in gaps)
    total = completed_calls + fragments + lost
    if (type(new_dispatched_calls) is not int or not 0 <= new_dispatched_calls <= MAX_NEW_CALLS
            or not total == ordinal == CARRIED_DISPATCHED + new_dispatched_calls <= STAGE_A_TOTAL_BUDGET
            or lost > 2 + MAX_NEW_QUARANTINED_CELLS):
        raise ValueError("Unaccounted Stage A calls or budget exceeded")
    prep = fsum(metrics.duration(s) for s in (parent_index_prep_sec, cont1_index_prep_sec,
                                               cont2_index_prep_sec))
    accounting = dict(completed_calls=completed_calls, fragment_calls=fragments,
                      lost_pending_calls=lost, total_dispatched_calls=total,
                      carried_dispatched=CARRIED_DISPATCHED, new_dispatched_calls=new_dispatched_calls,
                      cont2_routed_accounts=dict(sorted(counts.items())),
                      parent_index_prep_sec=parent_index_prep_sec, cont1_index_prep_sec=cont1_index_prep_sec,
                      cont2_index_prep_sec=cont2_index_prep_sec, total_index_prep_sec=prep,
                      uninterrupted_timing=False,
                      timing_scope="Observed active segments only. Excludes pending charges, "
                                   "setup, replay and abandoned work. Fragments excluded from scores.")

    incomplete = {q["theorem_id"] for q in gaps}
    complete = [r for r in observed if r["theorem_id"] not in incomplete]
    paired = metrics.summarize(complete, stage="a", arms=panels.ARMS, index_prep_sec=prep)
    rows = [metrics.trajectory(r) for r in observed]
    stop = [metrics.trajectory(r, stop_at_2=True) for r in observed if r["arm"] == "00"]
    by_arm = {}
    for arm in (*panels.ARMS, "Stop-at-2"):
        group = stop if arm == "Stop-at-2" else [r for r in rows if r["arm"] == arm]
        by_arm[arm] = dict(n=len(group), **metrics._with_active_total(metrics._sum(group, metrics._TOTAL)))
    return dict(stage="a", complete_problem_ids=[i for i in ids if i not in incomplete],
                incomplete_problem_ids=[i for i in ids if i in incomplete], complete_paired=paired,
                observed_all_completed_cells=by_arm, quarantined=gaps, accounting=accounting,
                sensitivity_bounds_32=cont1._sensitivity(rows, stop, gaps, ids))


def run(out_dir, *, mode="mock", approved_commit=None, parent_dir=None, cont1_dir=None):
    """Run or resume jobs[62:] in a dedicated journal under both live account locks."""
    directory = Path(out_dir)
    parent = PARENT_DIR if parent_dir is None else Path(parent_dir)
    first = CONT1_DIR if cont1_dir is None else Path(cont1_dir)
    live = mode == "live"
    if mode not in ("live", "mock"):
        raise ValueError("Unknown continuation mode")
    if live:
        for path, canonical in ((parent, PARENT_DIR), (first, CONT1_DIR), (directory, CONT2_DIR)):
            if not path.absolute() == path.resolve() == canonical.resolve() == canonical.absolute():
                raise ValueError("Expected the canonical unaliased live directories")
    protected = (parent, first, PARENT_DIR, CONT1_DIR, runner.live_stage_dir("b_diag"),
                 runner._LIVE_ACCOUNT_DIR)
    if not live:
        protected += (CONT2_DIR,)
    output = directory.resolve()
    if (directory.absolute() != output
            or any(output.is_relative_to(p.resolve()) for p in protected)):
        raise ValueError("Refusing an aliased or protected output directory")

    with ExitStack() as locks:
        if live:
            locks.enter_context(runner._live_account_lock("zl701465"))
            locks.enter_context(runner._live_account_lock(ROUTING_POLICY))
            locks.enter_context(cont1._readonly_parent_lock(parent))
            locks.enter_context(cont1._readonly_parent_lock(first))
        locks.enter_context(runner._locked(directory))
        if live:
            cont1._check_parent_registry()
            _check_cont1_registry()
        rows = panels.load_panel("a")
        parent_audit = cont1._verify_parent(parent, rows)
        cont1_audit = _verify_cont1(first, rows)
        config = _protocol(parent_audit[0], mode, approved_commit)
        return _execute(directory, config, rows, parent_audit, cont1_audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--approved-commit")
    parser.add_argument("--parent-dir", type=Path, default=PARENT_DIR)
    parser.add_argument("--cont1-dir", type=Path, default=CONT1_DIR)
    args = parser.parse_args()
    if args.mode == "live" and not args.approved_commit:
        parser.error("--approved-commit is required in live mode")
    report = run(**vars(args))
    print(json.dumps({k: v for k, v in report.items() if k != "complete_paired"}, indent=2))


if __name__ == "__main__":
    main()
