"""Staged M2-B adapter. Only the coordinator can authorize a physical dispatch.

The Lean worker is a clean Python process with an always-off live switch. Its
only interface is canonical JSON. No proposer sees verifier output, accounting,
private checks or even an experiment identifier.

Each stage archives the exact grant JSON. Specify local_stub, all six spending
and timeout limits, and public pins explicitly. Real grants use local_stub=false
and are pinned by M14_LIVE_AUTH_GRANT_SHA256. Include the approved
usd_per_million table and an ordered release_checks list of {path, sha256}
pins for the steps in _RELEASE. Each points to a JSON record with step,
commit and passed=true. Live grants specify a dedicated masked quota_cache_path,
max_quota_age_seconds (recommended 120, maximum 300), quota_limit_id (normally
codex) and quota_window_duration_mins (10080). Each dispatch samples the unique
weekly window in that bucket before and after the call. Dedicated snapshots
and router entries must identify the same account, primary or secondary slot,
duration and reset across both stages. Receipts record usage, observation time
and ordinary usage permission. An explicit denial stops the stage.
Keep private files under a masked directory such as ~/.cache, outside the
checkout. Only offline test grants may omit quota tracking.

Before dispatch, accrued estimated USD plus max_call_usd_reserve must fit
max_usd_cap. This bounds spending when total_provider_tokens stays within
live_provider_token_cap. codex-real 0.177.3 has no client-side max_output_tokens
flag. An overrun can exceed the cap on that call. Settlement durably debits
the measured amount and raises JournalConflictError, blocking further calls,
replay and smoke approval. The weekly cap applies to the cumulative increase
in percentage points since the first smoke observation. Reports show measured
quota separately from equivalent USD estimates based on API token rates.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
from hashlib import sha256
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
import json
from math import fsum, isclose, isfinite
import os
from pathlib import Path
import re
import select
import signal
import socket
import ssl
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from time import monotonic, time
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

from . import m14_lean_kernel as kernel
from . import m14_m2b_engine as engine
from . import m14_m2b_repair as repair
from . import m14_m2b_stats as stats
from .m13_hybrid_engine import Hegel2DHybridEngine
from .m14_admission import Resources, ValidationPlan
from .m14_contracts import (
    AttemptStatus, CertifiedArtifact, ClientRoute, JournalConflictError,
    QueryObligation, TxState, assert_live_llm_allowed,
)
from .m14_demand_store import ClientUse, DemandStore
from .m14_journal import Journal, _bytes, _mkdir, _persist, digest, dispatch_snapshot
from .m14_m1_lean_runner import assert_zero_live_dispatch
from .m14_m2b_engine import BLIND, ENUM, FORMAL, M2B_ARMS, M2B_LIVE_ARMS, MalformedResponseError
from .m14_m2b_families import M2B_FAMILY_IDS, M2B_TARIFF, build_m2b_family, family_inventory_record
from .m14_m2b_repair import M2BGuardChoice, M2BRevisionSession, M2BSubmission, RepairProvenance
from .m14_privacy_ledger import DecisionEnvelope, public_bytes
from .m14_spec_revision import Verdict
from .m14_tx_manager import TransactionManager


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


# Frozen wire contract

AUTHORIZATION_MODE = "STAGED_SMOKE_THEN_FULL"
STAGE_FAMILIES = {"smoke_f1_f2": M2B_FAMILY_IDS[:2], "remaining_f3_f8": M2B_FAMILY_IDS[2:]}
STAGE_MAX_DISPATCHES = {"smoke_f1_f2": 10, "remaining_f3_f8": 30}
PRIMARY_LIVE_BUDGET = 40
OUTER_SAFETY_INTERLOCK = 120  # The other 80 slots grant no authority.
REQUIRED_MODEL = "gpt-6.3-astra"
REQUIRED_EFFORT = "ultra"
LIVE_PROVIDER_ID = "m14_single_shot"
LIVE_PROVIDER_BASE_URL = "https://chatgpt.com/backend-api/codex"
_PROVIDER_URL_SETTING = f"model_providers.{LIVE_PROVIDER_ID}.base_url="
_RESPONSES_PATH = "/backend-api/codex/responses"
DEFAULT_LIVE_CLI_BIN = "/home/erzhu419/.local/bin/codex-real"
_CODEX_REAL_LAUNCHER_SHA256 = "64e1e7e25161621c1730e0905117791f27b00094e9d5eacbd5f9a3124ccf986c"
DEFAULT_LIVE_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_QUOTA_AGE_SECONDS = 120.0
WEEKLY_QUOTA_WINDOW_MINUTES = 10080
DEFAULT_QUOTA_LIMIT_ID = "codex"
# Separate physical reservation for the CLI harness and ultra reasoning. The
# public policy keeps its 4096 reservation and its 10.20 / 4.20 / 3.20 scores.
DEFAULT_LIVE_PROVIDER_TOKEN_CAP = 32768
MAX_LIVE_PROVIDER_TOKEN_CAP = 131072
PREREGISTRATION_SHA256 = "b6eea150c31fdb516a69f4a39dc5883e46d857d8e9e174075cdd53f1880cc6a8"
_SMOKE, _REMAINING = STAGE_FAMILIES
_FULL = "full_n8"
_ROOT = Path(__file__).resolve().parents[4]
_HOME = Path("/home/erzhu419")
_ACCOUNTS = _HOME / ".codex-accounts"
CLI_TMPFS_PATHS = (_HOME / "mine_code", Path("/mnt"), _HOME / ".cache", _HOME / ".codex",
                   _HOME / ".local/state", _ACCOUNTS, Path("/tmp"))
_LEDGERS = _HOME / ".cache/m14-m2b" / PREREGISTRATION_SHA256
_MIRRORS = _HOME / ".local/state/m14-m2b" / PREREGISTRATION_SHA256
_STUB_SHA256 = "2b08c0cf615f1493528a5d9aefb7b08b5ed07b8400361c637817ff7089bc4cc4"
_COMMON = (
    "Lean 4.15.0 / Mathlib. Return a single JSON object, at most 4096 UTF-8 bytes. "
    "No tools, declarations, sorry, admit, axiom or native_decide. Give proof_body "
    "as tactics without the initial by (proof_is_term false) or a complete Lean term "
    "(proof_is_term true).\n"
)
LIVE_REPAIR_FRAMING_PREFIX = (_COMMON +
    "Copy one (guard_id, arguments) verbatim from actions. Prove target with "
    "(<hypotheses>) → inserted immediately before its conclusion, using that action's "
    "hypotheses.\n").encode()
LIVE_PROVE_ONLY_FRAMING_PREFIX = (_COMMON + "Prove target unchanged.\n").encode()
_PROOF_FIELDS = {"proof_body": {"type": "string", "minLength": 1, "maxLength": 4096},
                 "proof_is_term": {"type": "boolean"}}


def _schema(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


PROVE_ONLY_RESPONSE_SCHEMA = _schema(_PROOF_FIELDS)
REPAIR_RESPONSE_SCHEMA = _schema({
    "guard_id": {"type": "string", "minLength": 1, "maxLength": 128},
    "arguments": {"type": "array", "minItems": 1, "maxItems": 8,
                  "items": {"type": "string", "minLength": 1, "maxLength": 64}},
    **_PROOF_FIELDS,
})


def _sha(raw):
    return sha256(raw).hexdigest()


FRAMING_SHA256 = dict(repair="b18a32379dc5f53c86a4586484f2728571a79923e350730b5c43f179bcdd5fe4",
                      prove_only="572dc7bb701d272c49256020e0851a05329aefe7d65c5c651dcb71d55843005f")
SCHEMA_SHA256 = dict(repair="aba4b6bed4f6ac9cca4b53fe26f228d054d5d6df0a66a7840dc5c162092bba28",
                     prove_only="4aef01bb24066cb0ca0d8bd17bb9ae4c0043d848a44a41e1b5ab31a93a8fe293")


def _mode(prove_only):
    _require(type(prove_only) is bool, "Expected boolean proof mode")
    return "prove_only" if prove_only else "repair"


def _wire(prove_only):
    prefix = LIVE_PROVE_ONLY_FRAMING_PREFIX if prove_only else LIVE_REPAIR_FRAMING_PREFIX
    schema = _bytes(PROVE_ONLY_RESPONSE_SCHEMA if prove_only else REPAIR_RESPONSE_SCHEMA)
    mode = _mode(prove_only)
    _require(_sha(prefix) == FRAMING_SHA256[mode] and _sha(schema) == SCHEMA_SHA256[mode],
             "Wire contract changed")
    return prefix, schema


_CANARIES = ("private_witnesses", "mutation_id", "clean_proof", "oracle_status",
             "hidden_timing_ms", "file_hint")
_PRIVATE = (*_CANARIES, "entry_import", "decl_name", "remaining_demand", "value",
            "positive_witnesses", "domain_src", "reference_model_proof")


def check_wire_bytes(wire: bytes):
    _require(not any(key.encode() in wire for key in _PRIVATE), "Private field in wire projection")


def _framed(projection, prove_only):
    prompt = _wire(prove_only)[0] + projection
    _require(0 < len(prompt) <= 4096, "Prompt exceeds visible byte limit")
    check_wire_bytes(prompt)
    return prompt


def live_prompt(fid, key, *, prove_only):
    """Independent offline reconstruction from the locked public grammar."""
    assert_zero_live_dispatch()
    return _framed(stats._prompt_bytes(fid, key)[2 if prove_only else 1], prove_only)


def _loads(raw):
    def unique(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs), "Duplicate JSON key")
        return obj

    def invalid(_):
        raise ValueError("Nonfinite JSON number")

    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def _string(s, limit):
    return type(s) is str and 0 < len(s) <= limit and bool(s.strip()) and bool(s.encode())


def _response(raw_text, prove_only):
    try:
        _wire(prove_only)
        if type(raw_text) is bytes:
            raw_text = raw_text.decode()
        _require(type(raw_text) is str and 0 < len(raw_text.encode()) <= 4096, "Response size")
        obj = _loads(raw_text)
        schema = PROVE_ONLY_RESPONSE_SCHEMA if prove_only else REPAIR_RESPONSE_SCHEMA
        _require(type(obj) is dict and set(obj) == set(schema["required"])
                 and _string(obj["proof_body"], 4096) and type(obj["proof_is_term"]) is bool,
                 "Expected proof fields")
        if not prove_only:
            args = obj["arguments"]
            _require(_string(obj["guard_id"], 128) and type(args) is list and 1 <= len(args) <= 8
                     and all(_string(arg, 64) for arg in args), "Expected guard and arguments")
        return obj
    except (TypeError, ValueError, RecursionError) as error:
        raise MalformedResponseError("Invalid single-shot response") from error


def parse_live_response(raw_text, *, prove_only: bool) -> M2BSubmission:
    """Materialize Wave 1 types only where their zero-live interlock passes."""
    obj = _response(raw_text, prove_only)
    choice = None if prove_only else M2BGuardChoice(obj["guard_id"], tuple(obj["arguments"]))
    return M2BSubmission(engine._PURE if prove_only else engine._MODEL, choice,
                         obj["proof_body"], obj["proof_is_term"])


_DISABLED = ("shell_tool", "unified_exec", "shell_snapshot", "unbounded_connection_retries",
             "apps", "browser_use", "computer_use", "multi_agent", "plugins", "hooks",
             "memories", "sleep_tool", "view_image", "image_generation")


def _valid_account_name(account):
    return (type(account) is str and 1 <= len(account) <= 128 and account.lower() != "auto"
            and account != "_router_state" and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", account) is not None)


def _bundled_model_catalog():
    """Read the pinned CLI's catalog without an account or network access."""
    argv = ["/usr/bin/bwrap", "--ro-bind", "/", "/", "--unshare-net", "--unshare-pid", "--cap-drop", "ALL"]
    for path in CLI_TMPFS_PATHS:
        argv += ["--tmpfs", str(path)]
    argv += ["--dev", "/dev", "--proc", "/proc", "--die-with-parent", "--new-session",
             "--", DEFAULT_LIVE_CLI_BIN, "debug", "models", "--bundled"]
    env = dict(PATH="/usr/bin:/bin", HOME=str(_HOME), LANG="C.UTF-8", CODEX_HOME=str(_HOME / ".codex"),
               M14_ALLOW_LIVE_LLM="0", PYTHONDONTWRITEBYTECODE="1")
    catalog = subprocess.check_output(argv, cwd="/", env=env, timeout=10)
    _require(_sha(catalog) == "64d913c365e4aeceadf0e7325df540e98b3bf926237c77e2304c54c03685fcac",
             "Changed bundled model catalog")
    return catalog


def build_isolated_codex_command(cli_bin, codex_home, scratch, *, local_stub=False):
    """Python launches codex-real by explicit argv via bwrap, without shell=True
    or the multi-account router. The entry point is a SHA-256-pinned 167-byte
    #!/usr/bin/env sh forwarding script. check_cli_runtime independently checks
    the SHA-256 of node, codex.js and the musl codex binary.
    """
    cli, account, call = map(Path, (cli_bin, codex_home, scratch))
    guest = _ACCOUNTS / account.name
    _require(call.is_absolute() and call.is_relative_to("/tmp") and call != Path("/tmp")
             and call.resolve() == call and _valid_account_name(account.name),
             "Invalid isolation paths")
    argv = ["/usr/bin/bwrap", "--ro-bind", "/", "/", "--unshare-pid", "--cap-drop", "ALL"]
    for path in CLI_TMPFS_PATHS:
        argv += ["--tmpfs", str(path)]
    if local_stub:
        _require(cli.is_relative_to("/tmp") and _sha(cli.read_bytes()) == _STUB_SHA256
                 and account == cli.parent / "offline", "Expected reviewed offline executable")
        argv += ["--unshare-net", "--ro-bind", str(cli), str(cli)]
    else:
        _require(str(cli) == DEFAULT_LIVE_CLI_BIN and account == guest, "Unpinned CLI or account")
    argv += ["--bind", str(account), str(guest), "--bind", str(call), str(call),
             "--dev", "/dev", "--proc", "/proc", "--die-with-parent", "--new-session",
             "--chdir", str(call), "--", str(cli), "exec", "--ephemeral", "--ignore-user-config",
             "--ignore-rules", "--skip-git-repo-check", "--color", "never", "-s", "read-only",
             "-C", str(call), "-m", REQUIRED_MODEL, "-c", 'model_reasoning_effort="ultra"']
    # The built-in provider has independent request, stream and WebSocket retries.
    provider = f"model_providers.{LIVE_PROVIDER_ID}"
    for setting in ("analytics.enabled=false", f'model_provider="{LIVE_PROVIDER_ID}"',
                    f'{provider}.name="OpenAI Single Shot"', _PROVIDER_URL_SETTING + json.dumps(LIVE_PROVIDER_BASE_URL),
                    f'{provider}.wire_api="responses"', f"{provider}.requires_openai_auth=true",
                    f"{provider}.request_max_retries=0", f"{provider}.stream_max_retries=0",
                    f"{provider}.supports_websockets=false"):
        argv += ["-c", setting]
    for feature in _DISABLED:
        argv += ["--disable", feature]
    if not local_stub:
        # A cached model list still allows a startup GET in 0.177.3.
        argv += ["-c", "model_catalog_json=" + json.dumps(str(call / "models.json"))]
    argv += ["--output-schema", str(call / "schema.json"), "--json", "-o", str(call / "output.json"), "-"]
    env = dict(PATH="/usr/bin:/bin", HOME=str(_HOME), LANG="C.UTF-8", CODEX_HOME=str(guest))
    return argv, env


# Verifier protocol. Every method executes in a process started with a fresh
# interpreter. Only JSON lines, never Python objects or pickles, cross the pipe.
def _offline():
    assert_zero_live_dispatch()
    _require(os.environ.get("M14_ALLOW_LIVE_LLM") == "0" and sys.dont_write_bytecode
             and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1", "Expected a zero-live worker")


def _canonical(line):
    value = _loads(line)
    _require(_bytes(value) + b"\n" == line, "Noncanonical verifier frame")
    return value


class _WorkerCallError(ValueError):
    """Keep attempted Lean checks with an unsuccessful evaluation."""

    def __init__(self, message, checks_performed=0):
        super().__init__(message)
        _require(type(checks_performed) is int and 0 <= checks_performed <= 16,
                 "Invalid verifier check count")
        self.checks_performed = checks_performed


@contextmanager
def _verifier():
    env = dict(M14_ALLOW_LIVE_LLM="0", PYTHONDONTWRITEBYTECODE="1", LANG="C.UTF-8",
               HOME=str(_HOME), PATH="/usr/bin:/bin", PYTHONPATH=str(Path(__file__).resolve().parents[2]),
               OPENBLAS_NUM_THREADS="1")
    with subprocess.Popen([sys.executable, "-B", "-m", "hegel_machine.cognition.m14_m2b_live_adapter",
                           "--zero-live-worker"], env=env, cwd="/", stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, close_fds=True) as process:
        def send(frame):
            try:
                process.stdin.write(_bytes(frame) + b"\n")
                process.stdin.flush()
            except BrokenPipeError:
                # A worker can exit between a tick and its acknowledgement.
                # Keep reading to EOF so the error includes every received tick.
                with suppress(BrokenPipeError):
                    process.stdin.close()

        def request(op, on_progress=None, **args):
            started_checks = 0
            send(dict(op=op, args=args))
            while True:
                line = process.stdout.readline()
                if not line:
                    process.wait()
                    raise _WorkerCallError("Zero-live worker ended without a result",
                                           checks_performed=started_checks)
                response = _canonical(line)
                if response == {"progress": "lean_check"}:
                    started_checks += 1
                    try:
                        _require(op == "evaluate" and started_checks <= 16, "Unexpected Lean check")
                        if on_progress is not None:
                            on_progress()
                    except BaseException:
                        process.terminate()
                        process.wait()
                        raise
                    # A rejected debit must not allow the worker to start the check.
                    send({"charged": True})
                    continue
                if "error" in response:
                    _require(response["checks_performed"] == started_checks, "Inconsistent Lean check count")
                    raise _WorkerCallError(response["error"], checks_performed=started_checks)
                return response["result"]

        yield request
        if process.returncode is None:
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("Verifier exited abnormally")


def zero_live_preflight():
    with _verifier() as request:
        return request("host_preflight")


def run_live_transport_canary_audit(family_ids=M2B_FAMILY_IDS):
    with _verifier() as request:
        request("host_preflight")
        return request("canary_audit", family_ids=family_ids)


def _host():
    _offline()
    host = kernel.host_preflight()
    inv = stats._locked_json("architecture/M14_M2B_FAMILY_INVENTORY.json",
                             "6c042fd1b1736b575278e7be685ac514cd9061c34e756031603c415578646741")
    _require(host == inv["verified_host_pins"] and tuple(inv["families"]) == M2B_FAMILY_IDS
             and inv["preregistration_doc"]["sha256"] == PREREGISTRATION_SHA256
             and _sha((stats._DOCS / "architecture/M14_M2B_PREREGISTRATION.md").read_bytes())
             == PREREGISTRATION_SHA256, "Changed verification host or protocol")
    return dict(host_pins=host, M14_ALLOW_LIVE_LLM=os.environ["M14_ALLOW_LIVE_LLM"], **dispatch_snapshot())


def _projection(fork, private, prove):
    if prove:
        view = dict(target=fork.task.original.statement, actions=[],
                    public_counterexample=fork.task.negative_witness)
        trace, _ = DecisionEnvelope(view, private).project()
        return b"Prove unchanged target\n" + trace
    return engine.build_public_proposer_input(fork, private=private)[1]


def _wire_audit(fid):
    _offline()
    _require(family_inventory_record(fid) == stats._inventory()[fid], "Changed family inventory")
    canaries = {name: "SECRET_" + name for name in _CANARIES}
    fixed, blind, decisions = {}, {}, {}
    for side, arm in product("ab", (BLIND, FORMAL)):
        family = build_m2b_family(fid, orientation=side)
        for private in ({}, canaries):
            decision = engine._decision(family, arm, engine._active_store(family, 0), 0,
                                        family.repair_budget, private=private)
            trace = _bytes(decision)
            _require(decisions.setdefault(f"{side}/{arm}", trace) == trace
                     and all(token.encode() not in trace for token in canaries.values()),
                     "Private data affected a decision")
            for fork, prove in product(engine._forks(family), (False, True)):
                prompt = _framed(_projection(fork, private, prove), prove)
                schema = _wire(prove)[1]
                argv, env = build_isolated_codex_command(DEFAULT_LIVE_CLI_BIN, _ACCOUNTS / "pinned",
                                                        "/tmp/m14-call")
                wire = b"\0".join((prompt, schema, _bytes(argv), _bytes(env)))
                check_wire_bytes(wire)
                key = f"{fork.action_id}/{_mode(prove)}"
                _require(fixed.setdefault(key, wire) == wire
                         and prompt == live_prompt(fid, fork.action_id, prove_only=prove)
                         and all(x.encode() not in wire for x in (family.header, fork.task.original.decl_name,
                                                                  fork.reference_model_proof)),
                         "Transport projection varied across controls")
                if arm == BLIND and decision["selected"] == fork.action_id:
                    _require(blind.setdefault(prove, (trace, wire)) == (trace, wire),
                             "Blind controller changed with orientation")
    return dict(all_pass=True, wire_sha256={k: _sha(v) for k, v in fixed.items()},
                decisions_sha256={k: _sha(v) for k, v in decisions.items()}, fields=sorted(canaries))


def _parallel(family_ids, fn):
    _require(family_ids and len(set(family_ids)) == len(family_ids)
             and set(family_ids) <= set(M2B_FAMILY_IDS), "Unregistered family")
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(family_ids, pool.map(fn, family_ids), strict=True))


def _prepare_family(fid):
    _offline()
    family = build_m2b_family(fid, orientation=stats._ORIENTATION[fid])
    return dict(audit=engine._audit_family(family),
                cuts=[[d.artifact.artifact_id for d in f.clean_declarations] for f in engine._forks(family)],
                prompts={f.action_id: {_mode(p): _framed(_projection(f, {}, p), p).decode()
                                       for p in (False, True)} for f in engine._forks(family)})


def _verify_submission(fork, raw, prove, tick):
    _offline()
    performed = [0]
    try:
        return _run_submission_checks(fork, raw, prove, performed, tick)
    except Exception as exc:
        raise _WorkerCallError(str(exc), checks_performed=performed[0]) from exc


def _run_submission_checks(fork, raw, prove, performed, tick):
    def meter():
        _require(performed[0] < 16, "Private check ceiling")
        if tick is not None:
            tick()
        performed[0] += 1

    sub = parse_live_response(raw, prove_only=prove)
    task = fork.task
    old = task.original
    ref = engine._M2BRefutation(**task.refutation.to_dict())
    if prove:
        script = repair._script(sub.proof_body, sub.proof_is_term)
        meter()
        ok, artifact, info = kernel.verify_positive_artifact(
            old.header, old.statement, script,
            decl_name=old.decl_name, world_id=old.world_id, decl_version=old.decl_version)
        kernel.check_same_target_contradiction(artifact, task.refutation)
        _require(not ok and info["reason"] in ("lean_rejected", "invalid_source"),
                 "Indeterminate or contradictory unchanged target")
        result = Verdict(info["reason"], digest(asdict(sub)), ref,
                         (ref.checked_term_digest, digest(info["diagnostic"])))
        return dict(verdict=asdict(result), checks=performed[0], client_audits=[])

    session = M2BRevisionSession(task)
    session.submit(sub)

    result = session.evaluate(charge_check=meter)
    durable = Verdict(result.layer, result.submission_digest, ref, result.evidence,
                      result.replacement, result.clients, result.routes)
    _require(result.provenance is engine._MODEL and result.refutation == task.refutation
             and result.installable == durable.installable, "Unverified revision")
    if result.installable:
        kernel.check_same_target_contradiction(result.replacement, task.refutation)
        _require(performed[0] == 16 and result.new_version == task.new_version and len(result.routes) == 2
                 and all(old.decl_name in a.live_dependencies and
                         a.disabled_reasons == ("lean_rejected", "lean_rejected")
                         for a in result.client_audits), "Incomplete client qualification")
    return dict(verdict=asdict(durable), checks=performed[0],
                client_audits=[asdict(a) for a in result.client_audits])


def _coarse(family, arm):
    checks = 0
    for fork in engine._forks(family):
        task = fork.task
        old = task.original
        for client in task.clients:
            ok, _, info = kernel.verify_positive_artifact(
                old.header, client.goal, client.proof(old.decl_name), decl_name=client.name,
                world_id=old.world_id, decl_version=client.client_version)
            _require(not ok and info["reason"] == "lean_rejected", "Coarse deletion failed")
            checks += 1
        if arm == "F_01":
            ok, ref, _ = kernel.verify_whole_refutation(
                old.header, old.statement, task.refutation_proof, decl_name=old.decl_name,
                world_id=old.world_id, decl_version=old.decl_version)
            _require(ok and ref == task.refutation, "Coarse refutation changed")
            checks += 1
    return checks


def _worker_call(op, args, tick=None):
    _offline()
    if op == "host_preflight":
        return _host()
    if op == "canary_audit":
        return _parallel(args["family_ids"], _wire_audit)
    if op == "prepare":
        return _parallel(args["family_ids"], _prepare_family)
    if op == "summarize":
        return _summarize(**args)
    if op == "validate_row":
        return _validate_row(**args)
    if op == "audit_counts":
        return stats._audit_counts(args["audits"], stats._inventory())[0]
    if op == "prompt":
        return live_prompt(**args).decode()
    fid, arm = args["fid"], args["arm"]
    family = build_m2b_family(fid, orientation=stats._ORIENTATION[fid])
    if op == "coarse" and arm in ("F_00", "F_01"):
        return _coarse(family, arm)
    if op == "enumerate" and arm == ENUM:
        return engine.run_m2b_arm(family, ENUM)
    if op == "evaluate" and arm in M2B_LIVE_ARMS:
        key = args["key"]
        _require(key in stats._FORKS, "Unknown fork")
        return _verify_submission(getattr(family, key), args["raw"], arm in stats._PROVE_ONLY, tick)
    raise ValueError("Unknown worker operation")


def _worker():
    _offline()

    def send(frame):
        sys.stdout.buffer.write(_bytes(frame) + b"\n")
        sys.stdout.buffer.flush()

    def tick():
        send({"progress": "lean_check"})
        _require(_canonical(sys.stdin.buffer.readline()) == {"charged": True}, "Lean check not charged")

    for line in sys.stdin.buffer:
        request = _canonical(line)
        try:
            result = _worker_call(request["op"], request["args"], tick=tick)
            reply = dict(result=result)
        except (ValueError, RuntimeError, KeyError, TypeError, IndexError, AttributeError,
                OverflowError, OSError) as exc:
            reply = dict(error=str(exc), checks_performed=getattr(exc, "checks_performed", 0))
        _offline()
        send(reply)


# Grant validation and measured provider usage

# Prospective budgeting assumptions in USD per million tokens, not a bill.
# Cache writes are included in ordinary input and reasoning in output. Require
# approval of these estimates on the release candidate before real execution.
USD_PER_MILLION = dict(input=10.0, cached_input=1.0, output=60.0)
_USAGE = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
          "output_tokens", "reasoning_output_tokens")
_RELEASE = ("tier1", "tier2", "check-scale-safety", "record-scale-audit", "check-pre-experiment")


def _approved_rates(rates):
    return (rates == USD_PER_MILLION and all(type(value) in (int, float) for value in rates.values()))


def _usd_decimal(value) -> Decimal:
    return Decimal(str(value))


def _usd_sum(*values) -> Decimal:
    return sum((_usd_decimal(v) for v in values), Decimal("0"))


def _max_call_usd_reserve_decimal(live_provider_token_cap: int) -> Decimal:
    return Decimal(live_provider_token_cap) * _usd_decimal(USD_PER_MILLION["output"]) / Decimal("1000000")


def max_call_usd_reserve(live_provider_token_cap: int) -> float:
    """Bound estimated USD for a token-cap-compliant call at the highest rate.

    codex-real 0.177.3 has no client-side max_output_tokens flag. A provider
    overrun is debited in full and stops the campaign at settlement.
    """
    return float(_max_call_usd_reserve_decimal(live_provider_token_cap))


def _can_fund_call(usd, cap, tokens):
    usd_d, cap_d = _usd_decimal(usd), _usd_decimal(cap)
    return usd_d < cap_d and usd_d + _max_call_usd_reserve_decimal(tokens) <= cap_d


def _file(path):
    path = Path(path).absolute()
    _require(path.is_file() and path.resolve() == path, "Missing file or linked path")
    return path


def _pinned(path, expected):
    raw = _file(path).read_bytes()
    _require(_sha(raw) == expected, "SHA-256 mismatch")
    return raw


def check_cli_runtime():
    """Check independent SHA-256 pins for codex-real, node, codex.js and musl codex.

    Python supplies an explicit argv without shell=True or the multi-account
    router. The 167-byte codex-real launcher itself forwards arguments through
    a #!/usr/bin/env sh script.
    """
    node = _HOME / ".nvm/versions/node/v22.17.1"
    cli = node / "lib/node_modules/@openai/codex"
    platform = cli / "node_modules/@openai/codex-linux-x64"
    pins = {
        Path(DEFAULT_LIVE_CLI_BIN): _CODEX_REAL_LAUNCHER_SHA256,
        Path("/usr/bin/bwrap"): kernel.BWRAP_BIN_SHA256,
        node / "bin/node": "e5207b0c9f178fe6b5caf8f5bab550b9f589a3f8e0e802165340e8bbf7f90927",
        cli / "package.json": "83a738b190b2ed688bcceafb558106a599bb13e41551231a7511bd13cf78d321",
        cli / "bin/codex.js": "f9b71b1aa583ce0044f5b064997068db96696706e1922eff0dd071e25d9e6004",
        platform / "package.json": "1fc1fc4f71cf9b713b10ea1262ebfb749a412b274e6217bfed9fb4cda50ef33b",
        platform / "vendor/x86_64-unknown-linux-musl/bin/codex":
            "09896056e5ecc23fa753f5bc300cdde6bf0226f5d09aa2fe9f3e7271bfc72d5e",
    }
    for path, expected in pins.items():
        hasher = sha256()
        with _file(path).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                hasher.update(chunk)
        _require(hasher.hexdigest() == expected, f"Unreviewed CLI runtime at {path}")


def _bounded(x, high):
    return type(x) in (int, float) and 0 < x <= high and isfinite(x)


@dataclass(frozen=True)
class LiveAuthorizationGrant:
    stage: str
    families: tuple[str, ...]
    pinned_account: str
    pinned_cli_bin: str
    pinned_cli_sha256: str
    pinned_model: str
    pinned_effort: str
    max_stage_dispatches: int
    cumulative_primary_cap: int
    per_call_timeout_seconds: float
    live_provider_token_cap: int
    max_usd_cap: float
    max_quota_pct_cap: float
    authorized_commit_sha: str
    grant_path: Path
    grant_sha256: str
    grant_raw: str
    repo_root: Path
    local_stub: bool
    quota_cache_path: str | None = None
    max_quota_age_seconds: float | None = None
    quota_limit_id: str | None = None
    quota_window_duration_mins: int | None = None
    smoke_pause_audit_path: str | None = None
    smoke_pause_audit_sha256: str | None = None
    prior_stage_dispatches: int = 0
    prior_usd: float = 0.
    prior_threads: tuple[str, ...] = ()
    prior_executions: tuple[str, ...] = ()
    prior_quota: float | None = None
    prior_quota_latest: float | None = None
    prior_quota_account_id: str | None = None
    prior_quota_limit_id: str | None = None
    prior_quota_window_slot: str | None = None
    prior_quota_window_duration_mins: int | None = None
    prior_quota_resets_at: int | float | str | None = None
    prior_quota_fetched_at: int | float | None = None
    explicit_user_approval: bool = True

    @property
    def account(self):
        base = Path(self.pinned_cli_bin).parent if self.local_stub else _ACCOUNTS
        return base / self.pinned_account

    def recheck(self):
        fresh = validate_authorization_grant(
            self.grant_path, self.grant_sha256, repo_root=self.repo_root,
            cli_bin_override=self.pinned_cli_bin if self.local_stub else None,
            allow_local_test_stub=self.local_stub)
        _require(fresh == self, "Authorization changed during campaign")


def _identity(grant):
    return dict(authorization_mode=AUTHORIZATION_MODE, framing_sha256=FRAMING_SHA256, schema_sha256=SCHEMA_SHA256,
                preregistration_sha256=PREREGISTRATION_SHA256, pinned_account=grant.pinned_account,
                pinned_cli_bin=grant.pinned_cli_bin, pinned_cli_sha256=grant.pinned_cli_sha256,
                pinned_model=grant.pinned_model,
                pinned_effort=grant.pinned_effort, authorized_commit_sha=grant.authorized_commit_sha,
                live_provider_token_cap=grant.live_provider_token_cap,
                per_call_timeout_seconds=grant.per_call_timeout_seconds,
                max_quota_age_seconds=grant.max_quota_age_seconds,
                quota_limit_id=grant.quota_limit_id, quota_window_duration_mins=grant.quota_window_duration_mins,
                adapter_sha256=_sha(Path(__file__).read_bytes()), local_stub=grant.local_stub,
                usd_per_million=USD_PER_MILLION)


def _masked(path):
    # These mounts are hidden from every CLI process, including later calls.
    absolute = Path(path).resolve()
    _require(any(absolute.is_relative_to(base) for base in
                 (Path("/tmp"), _HOME / ".cache", _HOME / ".local/state", _HOME / "mine_code", Path("/mnt"),
                  _ACCOUNTS / "_router_state")),
             "Keep private campaign files inside a masked location such as ~/.cache")


def _check_release(obj, grant):
    _masked(grant.grant_path)
    if grant.quota_cache_path:
        _masked(grant.quota_cache_path)
    check_cli_runtime()

    def git(*args):
        return subprocess.check_output(["/usr/bin/git", *args], cwd=grant.repo_root, timeout=30, env={})

    _require(grant.repo_root == _ROOT and git("rev-parse", "HEAD").decode().strip() == grant.authorized_commit_sha
             and not git("diff", "--stat") and not git("diff", "--cached", "--stat"),
             "Expected the authorized clean tracked commit")
    for path in (Path(__file__), _ROOT / "Hegel Machine/scripts/m14_run_m2b_live_experiment.py"):
        _require(git("cat-file", "blob", f"HEAD:{path.relative_to(_ROOT)}") == _file(path).read_bytes(),
                 "Uncommitted live candidate")
    _verify_release_checks(obj, grant.authorized_commit_sha)


def _verify_release_checks(obj, commit):
    """Authenticate the ordered host records at authorization and on every replay."""
    for step, pin in zip(_RELEASE, obj["release_checks"], strict=True):
        record = _loads(_pinned(pin["path"], pin["sha256"]))
        _require(type(record) is dict and record.get("step") == step and record.get("passed") is True
                 and record.get("commit") == commit, "Unverified release check")


_GRANT_PINS = ("pinned_account", "pinned_model", "pinned_effort", "pinned_cli_bin",
               "pinned_cli_sha256", "authorized_commit_sha", "local_stub")
_GRANT_LIMITS = ("max_stage_dispatches", "cumulative_primary_cap", "live_provider_token_cap",
                 "per_call_timeout_seconds", "max_usd_cap", "max_quota_pct_cap")


def _smoke_quota(ledger):
    """Carry the original baseline and the last settled observation across the pause."""
    last = ledger[-1]
    return dict(prior_quota=ledger[0]["quota_used_pct"], prior_quota_latest=last["post_quota_used_pct"],
                prior_quota_account_id=last["post_quota_account_id"], prior_quota_limit_id=last["post_quota_limit_id"],
                prior_quota_window_slot=last["post_quota_window_slot"],
                prior_quota_window_duration_mins=last["post_quota_window_duration_mins"],
                prior_quota_resets_at=last["post_quota_resets_at"], prior_quota_fetched_at=last["post_quota_fetched_at"])


_PRIOR_QUOTA = ("prior_quota", "prior_quota_latest", "prior_quota_resets_at", "prior_quota_fetched_at",
                "prior_quota_account_id", "prior_quota_limit_id", "prior_quota_window_slot",
                "prior_quota_window_duration_mins")


def _grant_terms(raw, expected_sha256, local_stub):
    """Validate the same exact UTF-8 grant at authorization and during offline replay."""
    _require(type(raw) is str and _sha(raw.encode("utf-8")) == expected_sha256, "Grant SHA-256 mismatch")
    obj = _loads(raw)
    _require(type(obj) is dict and obj.get("explicit_user_approval") is True, "Approval required")
    stage = obj.get("stage")
    _require(type(stage) is str and stage in STAGE_FAMILIES and obj.get("families") == list(STAGE_FAMILIES[stage]),
             "Unauthorized stage or family")
    _require(all(k in obj for k in (*_GRANT_PINS, *_GRANT_LIMITS)), "Incomplete grant terms")
    account, cli = obj["pinned_account"], obj["pinned_cli_bin"]
    _require(_valid_account_name(account) and obj["pinned_model"] == REQUIRED_MODEL
             and obj["pinned_effort"] == REQUIRED_EFFORT, "Unapproved account, model or reasoning level")
    _require(type(local_stub) is bool and obj["local_stub"] is local_stub
             and local_stub == (obj["pinned_cli_sha256"] == _STUB_SHA256), "Inconsistent execution mode")
    if local_stub:
        _require(type(cli) is str and Path(cli).is_relative_to("/tmp") and Path(cli).name == "local-stub"
                 and ".." not in Path(cli).parts and account == "offline", "Unapproved offline executable")
    else:
        _require(cli == DEFAULT_LIVE_CLI_BIN and obj["pinned_cli_sha256"] == _CODEX_REAL_LAUNCHER_SHA256
                 and account != "offline", "Unapproved live executable or account")
        records = obj.get("release_checks")
        _require(type(records) is list and len(records) == len(_RELEASE)
                 and _approved_rates(obj.get("usd_per_million")), "Missing release or rate approval")
        for step, pin in zip(_RELEASE, records, strict=True):
            _require(type(pin) is dict and _string(pin.get("path"), 4096)
                     and stats._hex_digest(pin.get("sha256")) and pin.get("step", step) == step,
                     "Invalid ordered release checks")
    max_calls, cumulative = obj["max_stage_dispatches"], obj["cumulative_primary_cap"]
    tokens = obj["live_provider_token_cap"]
    _require(type(max_calls) is int and 1 <= max_calls <= STAGE_MAX_DISPATCHES[stage]
             and type(cumulative) is int and 1 <= cumulative <= PRIMARY_LIVE_BUDGET
             and _bounded(obj["per_call_timeout_seconds"], DEFAULT_LIVE_TIMEOUT_SECONDS)
             and type(tokens) is int and 4096 <= tokens <= MAX_LIVE_PROVIDER_TOKEN_CAP
             and _bounded(obj["max_usd_cap"], sys.float_info.max)
             and _bounded(obj["max_quota_pct_cap"], 100), "Invalid spending limits")
    _require(type(obj["authorized_commit_sha"]) is str and re.fullmatch("[0-9a-f]{40}", obj["authorized_commit_sha"]),
             "Missing commit")
    quota_path = obj.get("quota_cache_path")
    max_age = obj.get("max_quota_age_seconds")
    limit_id, duration = obj.get("quota_limit_id"), obj.get("quota_window_duration_mins")
    if not local_stub or quota_path is not None:
        _require(_string(quota_path, 4096), "Missing or invalid quota path")
        if not local_stub:
            _require(Path(quota_path).is_absolute() and Path(quota_path).resolve() == Path(quota_path),
                     "Expected an absolute quota path without links")
            _masked(quota_path)
        _require((local_stub and max_age is None) or _bounded(max_age, 300.0), "Missing or invalid maximum quota age")
        _require(_string(limit_id, 128) and type(duration) is int and duration == WEEKLY_QUOTA_WINDOW_MINUTES,
                 "Missing or invalid weekly quota limit or duration")
    else:
        _require(max_age is limit_id is duration is None, "Unexpected quota terms without a quota path")
    if stage == _REMAINING:
        _require(_string(obj.get("smoke_pause_audit_path"), 4096)
                 and Path(obj["smoke_pause_audit_path"]).name == "evidence_manifest.json"
                 and stats._hex_digest(obj.get("smoke_pause_audit_sha256")), "Missing smoke pause inspection")
    return obj


def validate_authorization_grant(grant_path, expected_sha256, *, repo_root, cli_bin_override=None,
                                 allow_local_test_stub=False):
    _require(type(allow_local_test_stub) is bool, "Invalid mode")
    if allow_local_test_stub:
        _offline()
    else:
        assert_live_llm_allowed()
        _require(os.environ.get("M14_LIVE_AUTH_GRANT_SHA256") == expected_sha256
                 and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1", "Missing live grant pin")
    path = _file(grant_path)
    raw = path.read_bytes().decode("utf-8")
    obj = _grant_terms(raw, expected_sha256, allow_local_test_stub)
    try:
        stage, cli = obj["stage"], obj["pinned_cli_bin"]
        _require(os.access(cli, os.X_OK) and (cli_bin_override is not None or not allow_local_test_stub)
                 and (cli_bin_override is None or str(cli_bin_override) == cli), "Wrong executable")
        _pinned(cli, obj["pinned_cli_sha256"])
        grant = LiveAuthorizationGrant(
            stage=stage, families=STAGE_FAMILIES[stage], grant_path=path, grant_sha256=expected_sha256,
            grant_raw=raw, repo_root=Path(repo_root).resolve(), quota_cache_path=obj.get("quota_cache_path"),
            max_quota_age_seconds=obj.get("max_quota_age_seconds"),
            quota_limit_id=obj.get("quota_limit_id"), quota_window_duration_mins=obj.get("quota_window_duration_mins"),
            smoke_pause_audit_path=obj.get("smoke_pause_audit_path"),
            smoke_pause_audit_sha256=obj.get("smoke_pause_audit_sha256"),
            **{k: obj[k] for k in (*_GRANT_PINS, *_GRANT_LIMITS)})
        _require(grant.account.is_dir() and grant.account.resolve() == grant.account, "Invalid account")
        if allow_local_test_stub:
            _require(not (grant.account / "auth.json").exists(), "Offline account must be empty of credentials")
        else:
            account_id = _auth_account_id(grant.account)
            _check_release(obj, grant)
        # A fresh source is sampled under the ledger lock. The first refresh
        # can create the snapshot, including after the inspection pause.
        if grant.quota_cache_path is not None and grant.max_quota_age_seconds is None:
            _quota(grant)
        if stage == _REMAINING:
            manifest = _file(grant.smoke_pause_audit_path)
            _pinned(manifest, grant.smoke_pause_audit_sha256)
            archive = read_live_archive(manifest.parent)
            smoke = archive["campaign"]
            if not allow_local_test_stub:
                _masked(manifest)
                _verify_ledger_copies(_LEDGERS / _SMOKE, smoke["ledger"])
            _require(archive["manifest_sha256"] == grant.smoke_pause_audit_sha256
                     and smoke["stage"] == _SMOKE and archive["summary"]["pause_gate_passed"] is True
                     and all(type(smoke[k]) is type(v) and smoke[k] == v for k, v in _identity(grant).items()),
                     "Continuation requires unchanged, verified smoke observations")
            calls = smoke["ledger"][1::2]
            grant = replace(grant, prior_stage_dispatches=len(calls), prior_usd=archive["summary"]["estimated_usd"],
                            prior_threads=tuple(c["thread_id"] for c in calls),
                            prior_executions=tuple(c["execution_id"] for c in calls),
                            **_smoke_quota(smoke["ledger"]))
            _require(grant.cumulative_primary_cap > len(calls)
                     and (grant.prior_quota is None) == (grant.quota_cache_path is None),
                     "No remaining authorization or changed quota measurement")
            # A refresh may create the first snapshot after the pause. Compare
            # existing identity here and check freshness at reservation time.
            if not grant.local_stub:
                _require(account_id == grant.prior_quota_account_id, "Changed quota account after smoke")
            if grant.quota_cache_path and Path(grant.quota_cache_path).exists():
                obs = _quota_snapshot(grant)
                _require(obs.account_id == grant.prior_quota_account_id, "Changed quota account after smoke")
                _require(obs.limit_id == grant.prior_quota_limit_id
                         and obs.window_slot == grant.prior_quota_window_slot
                         and obs.window_duration_mins == grant.prior_quota_window_duration_mins,
                         "Changed quota window after smoke")
        return grant
    except (TypeError, KeyError, IndexError, OSError, OverflowError) as error:
        raise ValueError("Incomplete authorization grant") from error


def _auth_account_id(account):
    """Read the provider account selected in the pinned CLI directory."""
    auth = _loads(_file(account / "auth.json").read_bytes())
    tokens = auth.get("tokens") if type(auth) is dict else None
    _require(type(tokens) is dict, "Missing quota account tokens")
    account_id = tokens.get("account_id")
    if account_id is None:
        for key in ("id_token", "access_token"):
            token = tokens.get(key)
            if type(token) is not str or token.count(".") != 2:
                continue
            payload = token.split(".")[1]
            claims = _loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
            profile = claims.get("https://api.openai.com/auth") if type(claims) is dict else None
            if type(profile) is dict and "chatgpt_account_id" in profile:
                account_id = profile["chatgpt_account_id"]
                break
    _require(_string(account_id, 512), "Missing quota account ID")
    return account_id


def _valid_quota_pct(used):
    return ((type(used) is int and 0 <= used <= 100)
            or (type(used) is float and isfinite(used) and 0 <= used <= 100))


def _valid_reset(value):
    return value is None or _string(value, 512) or _bounded(value, sys.float_info.max)


def _quota_ordered(previous, current):
    return (previous is current is None
            or (_bounded(previous, sys.float_info.max) and _bounded(current, sys.float_info.max)
                and previous <= current))


def _check_quota_time(fetched_at, resets_at, max_age, now_epoch):
    if max_age is fetched_at is resets_at is None:
        return
    _require(_bounded(fetched_at, sys.float_info.max), "Missing or invalid quota timestamp")
    if max_age is not None or resets_at is not None:
        _require(resets_at is not None and _valid_reset(resets_at), "Missing quota reset window")
        reset_epoch = resets_at
        if type(resets_at) is str:
            try:
                value = resets_at[:-1] + "+00:00" if resets_at.endswith("Z") else resets_at
                reset = datetime.fromisoformat(value)
                _require(reset.tzinfo is not None, "Missing quota reset time zone")
                reset_epoch = reset.timestamp()
            except (ValueError, OverflowError, OSError) as exc:
                raise ValueError("Invalid quota reset window") from exc
        _require(reset_epoch > max(fetched_at, now_epoch), "Expired quota reset window")
    if max_age is not None:
        _require(_bounded(max_age, 300.0) and -5.0 <= now_epoch - fetched_at <= max_age,
                 "Stale or future quota observation")


@dataclass(frozen=True)
class _QuotaObservation:
    used_pct: int | float | None = None
    resets_at: int | float | str | None = None
    fetched_at: int | float | None = None
    account_id: str | None = None
    limit_id: str | None = None
    window_slot: str | None = None
    window_duration_mins: int | None = None
    ordinary_usage_allowed: bool | None = None

    def record(self, prefix):
        return {prefix + key: value for key, value in asdict(self).items()}

    def matches_limit(self, limit_id, duration):
        if limit_id is None:
            return duration is None and self == _QuotaObservation()
        return (self.limit_id == limit_id and self.window_slot in _WINDOW_SLOTS
                and type(self.window_duration_mins) is int
                and self.window_duration_mins == duration == WEEKLY_QUOTA_WINDOW_MINUTES)

    @classmethod
    def from_record(cls, row, prefix):
        _require(all(prefix + key in row for key in _QUOTA_FIELDS), "Incomplete quota observations")
        return cls(**{key: row[prefix + key] for key in _QUOTA_FIELDS})


_QUOTA_FIELDS = tuple(field.name for field in fields(_QuotaObservation))
_SNAPSHOT_KEYS = {"account", *_QUOTA_FIELDS}
_WINDOW_SLOTS = ("primary", "secondary")


def _weekly_slot(durations, window_duration_mins):
    matches = [slot for slot, mins in durations.items() if type(mins) is int and mins == window_duration_mins]
    _require(type(window_duration_mins) is int and window_duration_mins == WEEKLY_QUOTA_WINDOW_MINUTES
             and len(matches) == 1, "Expected one weekly quota window")
    return matches[0]


def _quota(grant, *, now_epoch=None):
    """Read the pinned account's weekly window at the observation time."""
    account = grant.pinned_account
    _require(_valid_account_name(account), "Invalid quota account")
    max_age = grant.max_quota_age_seconds
    _require(grant.local_stub or _bounded(max_age, 300.0), "Missing maximum quota age")
    if grant.quota_cache_path is None:
        _require(grant.local_stub and max_age is grant.quota_limit_id is grant.quota_window_duration_mins is None,
                 "Missing quota path")
        return _QuotaObservation()
    obs = _quota_snapshot(grant)
    _check_quota_time(obs.fetched_at, obs.resets_at, max_age, time() if now_epoch is None else now_epoch)
    return obs


def _quota_snapshot(grant):
    account = grant.pinned_account
    snapshot = _loads(_file(grant.quota_cache_path).read_bytes())
    _require(type(snapshot) is dict, "Invalid quota snapshot")
    if "entries" in snapshot:
        entries = snapshot["entries"]
        _require(type(entries) is dict and _SNAPSHOT_KEYS.isdisjoint(snapshot),
                 "Expected router quota entries")
        entry = entries.get(account)
        _require(type(entry) is dict and entry.get("alias", account) == account
                 and entry.get("error") is None, "Expected pinned account quota")
        durations = {slot: entry.get(f"{slot}_window_mins") for slot in _WINDOW_SLOTS}
        slot = _weekly_slot(durations, grant.quota_window_duration_mins)
        duration = durations[slot]
        used = entry.get(f"{slot}_used_pct")
        resets_at = entry.get(f"{slot}_resets_at")
    else:
        _require(snapshot.keys() <= _SNAPSHOT_KEYS and snapshot.get("account") == account,
                 "Expected pinned account quota")
        entry = snapshot
        slot = snapshot.get("window_slot")
        duration = snapshot.get("window_duration_mins")
        used = snapshot.get("used_pct")
        resets_at = snapshot.get("resets_at")
    limit_id, ordinary = entry.get("limit_id"), entry.get("ordinary_usage_allowed")
    _require(_string(limit_id, 128) and limit_id == grant.quota_limit_id and slot in _WINDOW_SLOTS
             and type(duration) is int and duration == grant.quota_window_duration_mins == WEEKLY_QUOTA_WINDOW_MINUTES
             and (ordinary is None or type(ordinary) is bool), "Invalid weekly quota identity or usage permission")
    account_id = entry.get("account_id")
    if not grant.local_stub or "account_id" in entry:
        _require(_string(account_id, 512), "Missing or invalid quota account ID")
    if not grant.local_stub:
        _require(account_id == _auth_account_id(grant.account), "Pinned quota account mismatch")
    _require(_valid_quota_pct(used) and _valid_reset(resets_at), "Invalid quota snapshot")
    _require(resets_at is not None, "Missing quota reset window")
    return _QuotaObservation(used_pct=used, resets_at=resets_at, fetched_at=entry.get("fetched_at"),
                             account_id=account_id, limit_id=limit_id, window_slot=slot,
                             window_duration_mins=duration, ordinary_usage_allowed=ordinary)


def _quota_allowed(baseline, latest, window, used, resets_at, cap, *, before):
    """A single reset window spans both stages, including every settlement."""
    if baseline is None:
        return latest is window is used is resets_at is None
    if not (_valid_quota_pct(baseline) and _valid_quota_pct(latest) and _valid_quota_pct(used)
            and baseline <= latest <= used and _valid_reset(resets_at)
            and type(window) is type(resets_at) and resets_at == window):
        return False
    delta = Decimal(str(used)) - Decimal(str(baseline))
    cap_d = Decimal(str(cap))
    return delta < cap_d if before else delta <= cap_d


def _rpc_weekly_window(bucket, window_duration_mins):
    windows = {slot: bucket.get(slot) for slot in _WINDOW_SLOTS}
    _require(all(w is None or type(w) is dict for w in windows.values()), "Invalid quota window")
    slot = _weekly_slot({k: w.get("windowDurationMins") for k, w in windows.items() if w is not None},
                        window_duration_mins)
    window = windows[slot]
    used, reset = window.get("usedPercent"), window.get("resetsAt")
    _require(_valid_quota_pct(used) and reset is not None and _valid_reset(reset), "Invalid weekly quota window")
    return slot, used, reset


def _read_weekly_quota(process, account, *, limit_id=DEFAULT_QUOTA_LIMIT_ID,
                       window_duration_mins=WEEKLY_QUOTA_WINDOW_MINUTES):
    """Read only the account quota. Keep stdio open until the matching reply arrives."""
    deadline = monotonic() + 15.0
    buffer = bytearray()

    def send(message):
        process.stdin.write(_bytes(message) + b"\n")
        process.stdin.flush()

    def receive(request_id):
        while True:
            while b"\n" not in buffer:
                remaining = deadline - monotonic()
                _require(remaining > 0 and select.select([process.stdout], [], [], remaining)[0],
                         "Quota read timed out")
                data = os.read(process.stdout.fileno(), 65536)
                _require(data and len(buffer) < 1024 * 1024, "Incomplete quota reply")
                buffer.extend(data)
            line, _, tail = buffer.partition(b"\n")
            buffer[:] = tail
            reply = _loads(bytes(line))
            _require(type(reply) is dict, "Invalid quota reply")
            if "id" not in reply and "method" in reply:
                continue  # App-server notifications can arrive between replies.
            _require(type(reply.get("id")) is int and reply["id"] == request_id
                     and "error" not in reply and type(reply.get("result")) is dict, "Quota read failed")
            return reply["result"]

    send(dict(id=1, method="initialize", params=dict(clientInfo=dict(name="m14_quota", version="1.0"))))
    _require(receive(1).get("codexHome") == str(account), "Quota account directory mismatch")
    send(dict(method="initialized", params={}))
    send(dict(id=2, method="account/rateLimits/read", params=dict(excludeResetCreditDetails=True)))
    result = receive(2)
    account_id = result.get("accountId")
    _require(_string(account_id, 512) and account_id == _auth_account_id(account), "Quota account mismatch")
    _require(_string(limit_id, 128), "Invalid quota limit ID")
    buckets, legacy = result.get("rateLimitsByLimitId"), result.get("rateLimits")
    if buckets is not None:
        _require(type(buckets) is dict and type(buckets.get(limit_id)) is dict, "Missing quota bucket")
        bucket = buckets[limit_id]
        _require(bucket.get("limitId") in (None, limit_id), "Quota bucket ID mismatch")
    else:
        _require(type(legacy) is dict and legacy.get("limitId") == limit_id, "Missing pinned quota bucket")
        bucket = legacy
    slot, used, reset = _rpc_weekly_window(bucket, window_duration_mins)
    views = [bucket]
    if (buckets is not None and type(legacy) is dict
            and (legacy.get("limitId") == limit_id or (legacy.get("limitId") is None and len(buckets) == 1))):
        _require(_rpc_weekly_window(legacy, window_duration_mins) == (slot, used, reset),
                 "Conflicting weekly quota windows")
        views.append(legacy)
    ordinary = result.get("ordinaryUsageAllowed")
    _require(ordinary is None or type(ordinary) is bool, "Invalid quota usage permission")
    for view in views:
        spend_reached, reached_type = view.get("spendControlReached"), view.get("rateLimitReachedType")
        _require((spend_reached is None or type(spend_reached) is bool)
                 and (reached_type is None or _string(reached_type, 128)), "Invalid quota usage permission")
        if spend_reached is True or reached_type is not None:
            ordinary = False
    fetched_at = time()
    _check_quota_time(fetched_at, reset, None, fetched_at)
    return dict(account=account.name, account_id=account_id, limit_id=limit_id, window_slot=slot,
                window_duration_mins=window_duration_mins, ordinary_usage_allowed=ordinary,
                used_pct=used, resets_at=reset, fetched_at=fetched_at)


def refresh_pinned_account_quota(grant):
    """Refresh a dedicated snapshot with the approved account's read-only RPC."""
    assert_live_llm_allowed()
    _require(not grant.local_stub and grant.pinned_cli_bin == DEFAULT_LIVE_CLI_BIN
             and os.environ.get("M14_LIVE_AUTH_GRANT_SHA256") == grant.grant_sha256,
             "Quota refresh requires the pinned live account")
    # Dispatch already verifies the release and replays any smoke archive.
    # Rebind the read to the exact approved account and destination here.
    terms = _grant_terms(grant.grant_raw, grant.grant_sha256, False)
    _require(grant.account == _ACCOUNTS / terms["pinned_account"]
             and grant.quota_cache_path == terms["quota_cache_path"] and grant.quota_limit_id == terms["quota_limit_id"]
             and grant.quota_window_duration_mins == terms["quota_window_duration_mins"], "Changed quota source")
    _file(grant.account / "auth.json")
    check_cli_runtime()
    path = Path(grant.quota_cache_path)
    _require(not path.is_relative_to(_ROOT), "Keep quota data outside the checkout")
    if path.exists():
        existing = _loads(_file(path).read_bytes())
        _require(type(existing) is dict and existing.get("account") == grant.pinned_account
                 and existing.keys() <= _SNAPSHOT_KEYS,
                 "Expected a dedicated account quota snapshot")
    env = dict(HOME=str(_HOME), CODEX_HOME=str(grant.account), PATH="/usr/bin:/bin", LANG="C.UTF-8",
               PYTHONDONTWRITEBYTECODE="1")
    command = [DEFAULT_LIVE_CLI_BIN, "app-server", "--stdio", "--disable", "plugins", "--disable", "apps",
               "-c", "analytics.enabled=false", "-c", 'model_provider="openai"']
    with subprocess.Popen(command, env=env, cwd="/", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, start_new_session=True) as process:
        try:
            snapshot = _read_weekly_quota(process, grant.account, limit_id=grant.quota_limit_id,
                                          window_duration_mins=grant.quota_window_duration_mins)
            process.stdin.close()
            # A completed read is the result. Some sessions keep serving
            # background tasks after the client closes its input.
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.2)
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
    _mkdir(path.parent)
    _persist(path, _bytes(snapshot), root=True)


def _usage(usage, *, allow_zero=False):
    if (type(usage) is not dict or not {"input_tokens", "output_tokens"} <= usage.keys()
            or any(not stats._count(value) for value in usage.values())):
        raise MalformedResponseError("Invalid usage measurements")
    counters = {key: usage.get(key, 0) for key in _USAGE}
    inp, cached, out = counters["input_tokens"], counters["cached_input_tokens"], counters["output_tokens"]
    if not allow_zero and (inp == 0 or out == 0):
        raise MalformedResponseError("Missing or zero provider usage")
    if cached + counters["cache_write_input_tokens"] > inp or counters["reasoning_output_tokens"] > out:
        raise MalformedResponseError("Invalid usage measurements")
    rates = USD_PER_MILLION
    try:
        usd = ((inp - cached) * rates["input"] + cached * rates["cached_input"] + out * rates["output"]) / 1e6
    except OverflowError as error:
        raise MalformedResponseError("Invalid usage measurements") from error
    if not isfinite(usd):
        raise MalformedResponseError("Invalid usage measurements")
    return dict(provider_usage=counters, total_provider_tokens=inp + out, estimated_usd=usd)


def parse_codex_jsonl_events(raw, *, seen_thread_ids=()):
    """Require one fresh thread, one turn, one final message and measured usage."""
    thread = usage = message = None
    started = False
    try:
        for line in raw.splitlines():
            event = _loads(line)
            kind = event["type"]
            if kind in ("error", "turn.failed"):
                raise MalformedResponseError("Provider reported a turn error")
            _require(usage is None, "Data after turn")
            if kind == "thread.started":
                _require(thread is None and _string(event["thread_id"], 512)
                         and event["thread_id"] not in seen_thread_ids, "Repeated or empty thread")
                thread = event["thread_id"]
            elif kind == "turn.started":
                _require(thread is not None and not started, "Missing thread or repeated turn")
                started = True
            elif kind in ("item.started", "item.completed", "item.updated"):
                _require(started, "Item before turn")
                item = event["item"]
                if item.get("type") == "error":
                    raise MalformedResponseError("Provider reported an item error")
                if item.get("type") not in ("agent_message", "reasoning"):
                    raise MalformedResponseError("Forbidden tool invocation in live transport")
                if kind == "item.completed" and item["type"] == "agent_message":
                    _require(message is None and type(item["text"]) is str, "Repeated or invalid message")
                    message = item["text"]
            elif kind == "turn.completed":
                _require(started and message is not None, "Incomplete turn")
                usage = _usage(event["usage"])
            else:
                raise MalformedResponseError("Unexpected CLI event")
        _require(usage is not None, "Missing settlement")
        return dict(thread_id=thread, final_message=message, **usage)
    except MalformedResponseError:
        raise
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError, OverflowError) as error:
        raise MalformedResponseError("Invalid live event stream") from error


_TERMINAL = {"SETTLED_COMMITTED", "SETTLED_REJECTED", "SETTLED_TIMEOUT", "SETTLED_MALFORMED",
             "RECONCILED_ABORTED"}


def _conflict(ok, reason):
    if not ok:
        raise JournalConflictError(reason)


def _verify_chain(rows):
    previous = "0" * 64
    ids, cells = set(), set()
    for index, row in enumerate(rows):
        payload = {k: v for k, v in row.items() if k != "sha256"}
        _conflict(row["previous"] == previous and row["sha256"] == digest(payload),
                  "Broken dispatch hash chain")
        previous = row["sha256"]
        if index % 2 == 0:
            pair = row["family_id"], row["arm"]
            _conflict(row["settlement_status"] == "DISPATCHED" and row["execution_id"] not in ids
                      and pair not in cells, "Repeated or invalid physical dispatch")
            cells.add(pair)
            ids.add(row["execution_id"])
        else:
            _conflict(row["settlement_status"] in _TERMINAL
                      and row["execution_id"] == rows[index - 1]["execution_id"], "Unmatched settlement")
            if row["settlement_status"] == "RECONCILED_ABORTED":
                _conflict(_string(row.get("operator_evidence"), 4096), "Missing reconciliation evidence")
            try:
                measured = _usage(row.get("provider_usage"),
                                  allow_zero=row["settlement_status"] == "RECONCILED_ABORTED")
            except MalformedResponseError as error:
                raise JournalConflictError("Invalid settlement usage") from error
            _conflict(all(row.get(key) == value for key, value in measured.items()),
                      "Inconsistent provider charges")


def _ledger_paths(base):
    if base.parent != _LEDGERS:
        return base / "primary.jsonl", base / "mirror.jsonl", None
    other = _MIRRORS / base.name
    _require(base.name in STAGE_FAMILIES and base != other
             and base.resolve() == base and other.resolve() == other,
             "Expected independent permanent stage directories")
    # Keep the last receipt digest outside both stage directories.
    return base / "primary.jsonl", other / "mirror.jsonl", _MIRRORS / f"{base.name}.receipt"


def _verify_ledger_copies(base, rows=None):
    primary, mirror, marker = _ledger_paths(base)
    raw = _file(primary).read_bytes()
    _require(not primary.samefile(_file(mirror)) and raw == mirror.read_bytes(),
             "Divergent dispatch ledgers")
    if rows is None:
        rows = [_canonical(line) for line in raw.splitlines(keepends=True)]
    else:
        _require(raw == b"".join(_bytes(row) + b"\n" for row in rows),
                 "Physical ledger differs from archived receipts")
    if marker is not None:
        tail = rows[-1]["sha256"] if rows else "0" * 64
        _require(_file(marker).read_bytes() == tail.encode(), "Changed permanent stage receipt")
    return rows


class MirroredLiveDispatchLedger:
    """Independent one-writer receipts. A trailing DISPATCHED means UNRESOLVED.

    Each preregistered stage has permanent copies under .cache and .local/state.
    Changing the output directory, grant or account cannot reset its balance.
    Before each call, usd + max_call_usd_reserve(live_provider_token_cap)
    must fit max_usd_cap. This bounds token-cap-compliant calls only because
    codex-real has no client-side max_output_tokens flag. A token or USD
    overrun is debited in both copies before JournalConflictError stops the
    stage. Further dispatches, replay and smoke approval then fail closed.
    """

    def __init__(self, directory, grant, *, quota_refresher=None):
        grant.recheck()
        self.grant = grant
        if quota_refresher is None and not grant.local_stub:
            quota_refresher = refresh_pinned_account_quota
        self._quota_refresher = quota_refresher
        self._clock = monotonic
        # A durable reservation alone cannot authorize settlement after a restart.
        self._active_tokens: dict[str, object] = {}
        self._bound_measurements: dict[str, str] = {}
        base = Path(directory).resolve()
        if not grant.local_stub:
            base = _LEDGERS / grant.stage
        _require(not base.is_relative_to(_ROOT), "Keep campaign data outside the checkout")
        self.primary, self.mirror, self.marker = _ledger_paths(base)
        _require(grant.local_stub == (self.marker is None), "Incorrect ledger location")
        _mkdir(base)
        self.directory = base
        with self._locked():
            present = [os.path.lexists(p) for p in (self.primary, self.mirror, self.marker) if p is not None]
            _conflict(all(present) or not any(present), "Missing dispatch ledger or stage receipt")
            if not any(present):
                if self.marker is not None:
                    _mkdir(self.mirror.parent)
                    _persist(self.marker, b"0" * 64)
                for path in (self.primary, self.mirror):
                    _persist(path, b"")
            self._read()

    @contextmanager
    def _locked(self):
        lock = os.open(self.directory, os.O_DIRECTORY | os.O_RDONLY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
        finally:
            os.close(lock)

    def _read(self):
        try:
            rows = _verify_ledger_copies(self.directory)
            _verify_chain(rows)
            _conflict(all(r["run_id"] == self.grant.grant_sha256
                          and r["local_stub"] is self.grant.local_stub
                          and r["pinned_cli_sha256"] == self.grant.pinned_cli_sha256 for r in rows[::2]),
                      "Ledger belongs to a different grant")
            return rows
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
            raise JournalConflictError("Missing or invalid dispatch ledger") from error

    def records(self):
        with self._locked():
            return self._read()

    def unresolved(self):
        rows = self.records()
        return rows[-1:] if len(rows) % 2 else []

    def _append(self, rows, data):
        record = dict(data, previous=rows[-1]["sha256"] if rows else "0" * 64)
        record["sha256"] = digest(record)
        _verify_chain([*rows, record])
        line = _bytes(record) + b"\n"
        try:
            for path in (self.primary, self.mirror):
                with path.open("ab") as stream:
                    stream.write(line)
                    stream.flush()
                    os.fsync(stream.fileno())
            if self.marker is not None:
                _persist(self.marker, record["sha256"].encode(), root=True)
        except BaseException:
            self._check_interrupted_write(rows, line, record["sha256"],
                                          reservation=record["settlement_status"] == "DISPATCHED")
            raise
        return record

    def _check_interrupted_write(self, rows, line, tail, *, reservation):
        """Keep a published reservation open. A debit requires both completed copies."""
        before = b"".join(_bytes(row) + b"\n" for row in rows)
        expected = before + line
        paths = self.primary, self.mirror
        copies = [_file(path).read_bytes() for path in paths]
        _conflict(all(copy.startswith(before) and expected.startswith(copy) for copy in copies),
                  "Unexpected ledger contents during publication")
        complete = expected in copies if reservation else all(copy == expected for copy in copies)
        for path, copy in zip(paths, copies, strict=True):
            with path.open("r+b") as stream:
                if not complete:
                    # Discard only this call's uncommitted suffix.
                    stream.truncate(len(before))
                elif copy != expected:
                    stream.seek(len(copy))
                    stream.write(expected[len(copy):])
                    stream.flush()
                os.fsync(stream.fileno())
        if complete and self.marker is not None and self.marker.read_bytes() != tail.encode():
            _persist(self.marker, tail.encode(), root=True)

    def check_budget(self, dispatches_so_far):
        g = self.grant
        count = g.prior_stage_dispatches + dispatches_so_far
        _conflict(stats._count(dispatches_so_far) and dispatches_so_far < g.max_stage_dispatches
                  and count < min(g.cumulative_primary_cap, PRIMARY_LIVE_BUDGET, OUTER_SAFETY_INTERLOCK),
                  "No physical dispatch authority remaining")

    def _observe_quota(self):
        duration = 0.0
        if self._quota_refresher is not None:
            start = monotonic()
            self._quota_refresher(self.grant)
            duration = monotonic() - start
        utc = datetime.now(timezone.utc)
        return utc, _quota(self.grant, now_epoch=utc.timestamp()), duration

    def _begin_handle(self, *args, execution_id, **kwargs):
        handle = object()
        started, seen = self.begin(*args, _owner=(execution_id, handle), **kwargs)
        return started, seen, handle

    def begin(self, fid, side, arm, prompt, schema, timeout=None, *, decision_time=None, clock=None,
              metered_start=None, _owner=None):
        """Reserve once. A reservation without a transport owner requires reconciliation."""
        g = self.grant
        clock = monotonic if clock is None else clock
        if timeout is None:
            timeout = g.per_call_timeout_seconds
        _require(_bounded(timeout, g.per_call_timeout_seconds), "Invalid dispatch timeout")
        with self._locked():
            rows = self._read()
            _conflict(len(rows) % 2 == 0, "UNRESOLVED dispatch requires operator reconciliation")
            self.check_budget(len(rows) // 2)
            _conflict(fid in g.families and side == stats._ORIENTATION[fid] and arm in M2B_LIVE_ARMS
                      and all((r["family_id"], r["arm"]) != (fid, arm) for r in rows[::2]),
                      "Unauthorized or repeated family and arm")
            _conflict(not any(r.get("protocol_error") or r["visible_response_bytes"] > 4096
                              or r["total_provider_tokens"] > g.live_provider_token_cap
                              for r in rows[1::2]), "Unresolved protocol violation")
            usd = _usd_sum(g.prior_usd, *(r["estimated_usd"] for r in rows[1::2]))
            _conflict(_can_fund_call(usd, g.max_usd_cap, g.live_provider_token_cap),
                      "USD ceiling cannot fund the next call")
            try:
                utc, obs, _ = self._observe_quota()
            except Exception as error:
                raise JournalConflictError("Missing or stale pre-dispatch quota") from error
            _conflict(obs.ordinary_usage_allowed is not False, "Ordinary included usage is disallowed")
            _conflict(obs.matches_limit(g.quota_limit_id, g.quota_window_duration_mins),
                      "Unexpected weekly quota limit")
            if rows or g.prior_stage_dispatches:
                baseline = g.prior_quota if g.prior_stage_dispatches else rows[0]["quota_used_pct"]
                latest = rows[-1]["post_quota_used_pct"] if rows else g.prior_quota_latest
                if g.prior_stage_dispatches:
                    pinned_id, window = g.prior_quota_account_id, g.prior_quota_resets_at
                    limit_id, slot = g.prior_quota_limit_id, g.prior_quota_window_slot
                    duration = g.prior_quota_window_duration_mins
                else:
                    pinned_id, window = rows[0]["quota_account_id"], rows[0]["quota_resets_at"]
                    limit_id, slot = rows[0]["quota_limit_id"], rows[0]["quota_window_slot"]
                    duration = rows[0]["quota_window_duration_mins"]
                _conflict(obs.account_id == pinned_id, "Quota account changed before dispatch")
                _conflict(obs.limit_id == limit_id and obs.window_slot == slot and obs.window_duration_mins == duration,
                          "Quota window change before dispatch")
                previous = rows[-1]["post_quota_fetched_at"] if rows else g.prior_quota_fetched_at
                _conflict(_quota_ordered(previous, obs.fetched_at), "Quota observation time moved backwards")
                _conflict(_quota_allowed(baseline, latest, window, obs.used_pct, obs.resets_at, g.max_quota_pct_cap,
                                         before=True), "Quota ceiling, rollback or window change")
            execution_id = uuid4().hex if _owner is None else _owner[0]
            _conflict(execution_id not in g.prior_executions, "Duplicate prior execution ID")
            now = clock()
            if decision_time is not None:
                elapsed = now - decision_time
                _require(stats._amount(elapsed), "Invalid decision time")
                remaining = 600.0 - elapsed - 5.0
                _require(remaining > 0, "Insufficient time for dispatch")
                timeout = min(timeout, remaining)
            # UTC identifies the quota check at reservation. Monotonic
            # time also includes the metered preflight, after coarse work.
            start = now if metered_start is None else metered_start
            if metered_start is not None:
                _require(decision_time is not None and decision_time <= start <= now,
                         "Invalid dispatch start")
            started = self._append(rows, dict(
                execution_id=execution_id, run_id=g.grant_sha256, stage=g.stage, family_id=fid,
                orientation=side, arm=arm, attempt_index=1, pinned_account=g.pinned_account,
                local_stub=g.local_stub, pinned_cli_sha256=g.pinned_cli_sha256,
                pinned_model=g.pinned_model, pinned_effort=g.pinned_effort, prompt_sha256=_sha(prompt),
                schema_sha256=_sha(schema), visible_prompt_bytes=len(prompt), **obs.record("quota_"),
                started_utc=utc.isoformat(), started_monotonic=start,
                timeout_seconds=timeout, settlement_status="DISPATCHED"))
            self._clock = clock
            self._preflight_wall = now - start
            if _owner is not None:
                self._active_tokens[execution_id] = _owner[1]
            return started, {*g.prior_threads, *(r["thread_id"] for r in rows[1::2])}

    def bind_measurement(self, execution_id, token, details):
        """Bind the original measurement once, before deferred validation begins."""
        with self._locked():
            _conflict(execution_id in self._active_tokens and token is self._active_tokens[execution_id],
                      "Measurement requires its originating settlement token")
            _conflict(execution_id not in self._bound_measurements, "Measurement already bound")
            _conflict(type(details) is dict and details.get("execution_id") == execution_id,
                      "Measurement belongs to another dispatch")
            self._bound_measurements[execution_id] = digest(details)

    def _revoke_unlocked(self, execution_id):
        if type(execution_id) is str:
            self._active_tokens.pop(execution_id, None)
            self._bound_measurements.pop(execution_id, None)

    def revoke_active(self, execution_id):
        """Leave an ambiguous dispatch open for operator reconciliation only."""
        self._revoke_unlocked(execution_id)

    def _outstanding(self, execution_id):
        rows = self._read()
        _conflict(len(rows) % 2 == 1 and rows[-1]["execution_id"] == execution_id,
                  "Expected one outstanding attempt")
        return rows

    def finish(self, execution_id, status, details, *, settlement_token=None):
        try:
            with self._locked():
                _conflict(type(status) is str and status in _TERMINAL - {"RECONCILED_ABORTED"},
                          "Use reconcile_abort for operator reconciliation")
                rows = self._outstanding(execution_id)
                _conflict(execution_id in self._active_tokens,
                          "Crashed or reopened UNRESOLVED dispatch requires reconcile_abort")
                _conflict(settlement_token is not None and settlement_token is self._active_tokens[execution_id],
                          "UNRESOLVED dispatch requires its originating settlement token")
                measured = self._bound_evidence(rows, status, details)
                return self._finish_unlocked(rows, status, measured)
        except BaseException:
            # Revocation must also work when opening or locking the directory failed.
            self._revoke_unlocked(execution_id)
            # A mistaken dispatch ID must also consume the handle presented with it.
            for eid, token in tuple(self._active_tokens.items()):
                if token is settlement_token:
                    self._revoke_unlocked(eid)
            raise

    def _bound_evidence(self, rows, status, details):
        started = rows[-1]
        execution_id = started["execution_id"]
        seen = {*self.grant.prior_threads, *(r["thread_id"] for r in rows[1::2])}
        try:
            _require(type(details) is dict, "Missing settlement details")
            evidence = details.copy()
            _require(evidence.get("execution_id") == execution_id, "Settlement belongs to another dispatch")
            _require(execution_id in self._bound_measurements
                     and digest(evidence) == self._bound_measurements[execution_id],
                     "Settlement differs from the original measurement")
            del evidence["execution_id"]
            measured = _verified_measurement(evidence, status, started["arm"] in stats._PROVE_ONLY, seen)
            wall = measured["wall_seconds"]
            _require(not measured["timed_out"] or wall >= self._preflight_wall + started["timeout_seconds"],
                     "Timeout precedes the dispatch deadline")
            _require(wall <= self._clock() - started["started_monotonic"] + stats._WALL_TOLERANCE,
                     "Measurement exceeds elapsed dispatch time")
            return measured
        except (KeyError, ValueError, TypeError, TimeoutError, RecursionError, OverflowError) as exc:
            raise JournalConflictError("UNRESOLVED dispatch lacks matching transport evidence") from exc

    def _finish_unlocked(self, rows, status, details):
        g = self.grant
        # Preserve the measured debit in both copies even if the final observation stops the stage.
        settlement = dict(details, execution_id=rows[-1]["execution_id"], settlement_status=status)
        issues = []
        try:
            utc, obs, quota_wall = self._observe_quota()
        except Exception:
            utc = datetime.now(timezone.utc)
            quota_wall = 0.0
            obs = _QuotaObservation()
            issues.append("Missing or stale post-settlement quota")
        else:
            baseline = g.prior_quota if g.prior_stage_dispatches else rows[0]["quota_used_pct"]
            if obs.ordinary_usage_allowed is False:
                issues.append("Ordinary included usage disallowed after settlement")
            if rows[-1]["quota_account_id"] != obs.account_id:
                issues.append("Quota account changed after settlement")
            if (not obs.matches_limit(rows[-1]["quota_limit_id"], rows[-1]["quota_window_duration_mins"])
                    or obs.window_slot != rows[-1]["quota_window_slot"]):
                issues.append("Quota window change after settlement")
            if not _quota_ordered(rows[-1]["quota_fetched_at"], obs.fetched_at):
                issues.append("Quota observation time moved backwards")
            if not _quota_allowed(baseline, rows[-1]["quota_used_pct"], rows[-1]["quota_resets_at"],
                                  obs.used_pct, obs.resets_at, g.max_quota_pct_cap, before=False):
                issues.append("Quota ceiling, rollback or window change after settlement")
        started_utc = datetime.fromisoformat(rows[-1]["started_utc"])
        if utc < started_utc:
            issues.append("Settlement UTC precedes dispatch start")
        settlement.update(**obs.record("post_quota_"), post_quota_wall_seconds=quota_wall, finished_utc=utc.isoformat())
        usd = _usd_sum(g.prior_usd, *(r["estimated_usd"] for r in rows[1::2]), settlement["estimated_usd"])
        if usd > _usd_decimal(g.max_usd_cap):
            issues.append("USD ceiling exceeded after settlement")
        if details["total_provider_tokens"] > g.live_provider_token_cap:
            issues.append("Provider token ceiling exceeded after settlement")
        if issues:
            settlement["protocol_error"] = ". ".join(filter(None, [details.get("protocol_error"), *issues]))
        # Once a terminal write starts, even an interrupted write cannot be retried.
        self._revoke_unlocked(settlement["execution_id"])
        settled = self._append(rows, settlement)
        if issues:
            raise JournalConflictError(settled["protocol_error"])
        return {**rows[-1], **settled}

    def reconcile_abort(self, execution_id, *, operator_evidence, provider_usage=None):
        _conflict(_string(operator_evidence, 4096) and provider_usage is not None,
                  "Reconciliation requires operator evidence and measured charges")
        usage = _usage(provider_usage, allow_zero=True)
        details = dict(
            **usage, operator_evidence=operator_evidence, thread_id=None, raw_jsonl_sha256=None,
            raw_output_sha256=None, response_sha256=None, visible_response_bytes=0, response=None,
            wall_seconds=None, exit_code=None)
        with self._locked():
            return self._finish_unlocked(self._outstanding(execution_id), "RECONCILED_ABORTED", details)


class _ProviderRequest(BaseHTTPRequestHandler):
    """One connection per response. The CLI receives SSE data as it arrives."""

    def log_message(self, *args):
        pass

    def parse_request(self):
        if not super().parse_request():
            return False
        # Check the original target before BaseHTTPRequestHandler's path normalization.
        allowed = (self.command == "POST" and self.requestline.split()[1] == _RESPONSES_PATH
                   and "Upgrade" not in self.headers and "Transfer-Encoding" not in self.headers
                   and len(self.headers.get_all("Content-Length", [])) == 1
                   and re.fullmatch("[0-9]{1,9}", self.headers["Content-Length"]))
        gate = self.server
        with gate.lock:
            if allowed and not gate.upstream_submissions:
                gate.upstream_submissions += 1
                return True
            gate.blocked_requests += 1
        self.send_error(403)
        return False

    def do_POST(self):
        sent_headers = False
        try:
            size = int(self.headers["Content-Length"])
            body = self.rfile.read(size)
            if len(body) != size:
                self.send_error(400)
                return
            headers = {k: v for k, v in self.headers.items() if k.lower() not in {
                "host", "content-length", "connection", "keep-alive", "te", "trailer",
                "proxy-authorization", "proxy-connection", "expect"}}
            connection = self.server.upstream_connection()
            try:
                connection.request("POST", _RESPONSES_PATH, body, headers)
                self.server.upstream_socket = connection.sock
                with connection.getresponse() as response:
                    if response.status in (301, 302, 303, 307, 308):
                        self.server.redirect_blocked = True
                        self.send_error(502)
                        return
                    self.send_response(response.status)
                    # http.client decodes chunk framing. EOF delimits the local response.
                    for key, value in response.getheaders():
                        if key.lower() not in {"connection", "keep-alive", "transfer-encoding",
                                               "trailer", "upgrade", "location"}:
                            self.send_header(key, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    sent_headers = True
                    while chunk := response.read1(65536):
                        self.wfile.write(chunk)
            finally:
                connection.close()
        except (OSError, ValueError, http.client.HTTPException):
            if not sent_headers:
                with suppress(OSError):
                    self.send_error(502)


class _SingleShotProviderGate(ThreadingHTTPServer):
    """Reserve the sole upstream submission before reading the first request body."""

    daemon_threads = False  # Join all handlers before inspecting the counters.

    def __init__(self, upstream_base_url, *, timeout):
        self.loopback_port = None
        if upstream_base_url == LIVE_PROVIDER_BASE_URL:
            assert_live_llm_allowed()
        else:
            match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/backend-api/codex", upstream_base_url)
            _require(os.environ.get("M14_ALLOW_LIVE_LLM") == "0" and match and int(match[1]) <= 65535,
                     "Expected the pinned provider or an offline loopback fixture")
            self.loopback_port = int(match[1])
        self.timeout = timeout
        self.lock = threading.Lock()
        self.upstream_submissions = self.blocked_requests = 0
        self.redirect_blocked = False
        self.upstream_socket = None
        super().__init__(("127.0.0.1", 0), _ProviderRequest)
        self.base_url = f"http://127.0.0.1:{self.server_port}/backend-api/codex"
        self.worker = threading.Thread(target=self.serve_forever, args=(0.01,))

    def get_request(self):
        client, address = super().get_request()
        client.settimeout(self.timeout)
        return client, address

    def upstream_connection(self):
        if self.loopback_port is not None:
            return http.client.HTTPConnection("127.0.0.1", self.loopback_port, timeout=self.timeout)
        assert_live_llm_allowed()
        context = ssl.create_default_context()
        host = urlsplit(LIVE_PROVIDER_BASE_URL).hostname
        proxy = os.environ.get("HTTPS_PROXY")
        if not proxy:
            return http.client.HTTPSConnection(host, timeout=self.timeout, context=context)
        target = urlsplit(proxy)
        _require(target.scheme == "http" and target.hostname, "Expected an HTTP CONNECT proxy")
        connection = http.client.HTTPSConnection(target.hostname, target.port or 80,
                                                  timeout=self.timeout, context=context)
        connection.set_tunnel(host, 443)
        return connection

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.shutdown()
        self.worker.join()
        # A timed-out CLI may leave a reader waiting for another event.
        if self.upstream_socket is not None:
            with suppress(OSError):
                self.upstream_socket.shutdown(socket.SHUT_RDWR)
        self.server_close()


def _execute(argv, env, prompt, timeout):
    with subprocess.Popen(argv, cwd="/", env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, close_fds=True, start_new_session=True) as proc:
        try:
            stdout, _ = proc.communicate(prompt, timeout=timeout)
            expired = False
        except subprocess.TimeoutExpired:
            expired = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, _ = proc.communicate()
        return stdout, proc.returncode, expired


def _execute_provider(argv, env, prompt, timeout, *, upstream_base_url):
    if upstream_base_url is None:  # The reviewed offline stub uses stdin only.
        return _execute(argv, env, prompt, timeout), None
    # Keep the audited command deterministic. Only this invocation sees the port.
    argv = list(argv)
    index = argv.index(_PROVIDER_URL_SETTING + json.dumps(LIVE_PROVIDER_BASE_URL))
    with _SingleShotProviderGate(upstream_base_url, timeout=timeout) as gate:
        argv[index] = _PROVIDER_URL_SETTING + json.dumps(gate.base_url)
        env = dict(env, NO_PROXY="127.0.0.1,localhost")
        result = _execute(argv, env, prompt, timeout)
    return result, gate


def _encode(raw):
    return base64.b64encode(raw).decode("ascii") if raw is not None else None


def _measurement(stdout, output, code, expired, prove, seen):
    """Retain a known debit even when the response or thread is inadmissible."""
    protocol_error = None
    fallback_msg_bytes = 0
    try:
        parsed = parse_codex_jsonl_events(stdout, seen_thread_ids=seen)
    except MalformedResponseError as error:
        # Extract accounting independently. Never accept the response on this path.
        protocol_error = str(error)
        try:
            events = [_loads(line) for line in stdout.splitlines()]
            thread, = [r["thread_id"] for r in events if r["type"] == "thread.started"]
            usage, = [r.get("usage") for r in events if r["type"] == "turn.completed"]
            _require(_string(thread, 512), "Missing thread")
            parsed = dict(thread_id=thread, final_message=None, **_usage(usage))
            for event in events:
                item = event.get("item")
                if (event["type"] in ("item.completed", "item.updated") and type(item) is dict
                        and item.get("type") == "agent_message" and type(item.get("text")) is str):
                    try:
                        fallback_msg_bytes = max(fallback_msg_bytes, len(item["text"].encode("utf-8")))
                    except UnicodeEncodeError:
                        protocol_error = "Invalid UTF-8 agent_message"
        except MalformedResponseError as missing:
            raise JournalConflictError("UNRESOLVED missing provider usage") from missing
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as missing:
            if expired:
                raise TimeoutError("UNRESOLVED timeout without terminal usage") from missing
            raise JournalConflictError("UNRESOLVED provider settlement") from missing

    message = parsed.pop("final_message")
    try:
        msg_bytes = None if message is None else message.encode("utf-8")
    except UnicodeEncodeError:
        msg_bytes = None
        protocol_error = "Invalid UTF-8 agent_message"
    out_bytes = output
    visible_response_bytes = max(len(out_bytes or b""), len(msg_bytes or b""), fallback_msg_bytes)
    if out_bytes is not None and msg_bytes is not None and out_bytes != msg_bytes:
        protocol_error = "Conflicting output file and agent_message"
    response = response_sha256 = failure = None
    if visible_response_bytes > 4096:
        failure = MalformedResponseError("Visible response exceeds 4096 UTF-8 bytes")
    elif protocol_error:
        failure = MalformedResponseError(protocol_error)
    elif expired:
        failure = TimeoutError("Live transport timeout")
    elif code:
        failure = MalformedResponseError("Nonzero provider exit")
    else:
        raw = out_bytes if out_bytes is not None else (msg_bytes or b"")
        response_sha256 = _sha(raw)
        try:
            response = _response(raw, prove)
        except MalformedResponseError as error:
            failure = error
    return dict(**parsed, protocol_error=protocol_error, response=response, response_sha256=response_sha256,
                visible_response_bytes=visible_response_bytes, raw_jsonl_sha256=_sha(stdout),
                raw_output_sha256=None if output is None else _sha(output),
                raw_jsonl=_encode(stdout), raw_output=_encode(output), exit_code=code, timed_out=expired), failure


def _verified_measurement(details, status, prove, seen):
    """Reconstruct the exact settlement schema from the raw transport bytes."""
    _require(type(details) is dict and type(details["raw_jsonl"]) is str
             and (details["raw_output"] is None or type(details["raw_output"]) is str)
             and type(details["exit_code"]) is int and type(details["timed_out"]) is bool
             and _bounded(details["wall_seconds"], 600), "Invalid transport evidence")
    raw = base64.b64decode(details["raw_jsonl"], validate=True)
    output = None if details["raw_output"] is None else base64.b64decode(details["raw_output"], validate=True)
    measured, failure = _measurement(raw, output, details["exit_code"], details["timed_out"], prove, seen)
    measured["wall_seconds"] = details["wall_seconds"]
    _require(measured.keys() == details.keys() and digest(measured) == digest(details)
             and (status == engine._PROVIDER_FAILURES[type(failure).__name__] if failure is not None
                  else status in ("SETTLED_REJECTED", "SETTLED_COMMITTED")),
             "Transport bytes and measured settlement differ")
    return measured


class M2BLiveTransport:
    """One fresh isolated process per proposal. No tools, feedback or retry path."""

    def __init__(self, grant, ledger):
        _require(ledger.grant == grant, "Grant and ledger differ")
        self.grant, self.ledger = grant, ledger
        self.pending = self.receipt = None
        self._settlement_token = None

    def dispatch(self, family_id, orientation, arm, prompt, *, decision_time=None, clock=None):
        _conflict(self.pending is None, "UNRESOLVED dispatch awaiting validation")
        self.receipt = None
        clock = monotonic if clock is None else clock
        # Start after coarse work and before the grant, prompt and quota checks.
        # Keep preflight in the transport duration and outside the provider timeout.
        prove = arm in stats._PROVE_ONLY
        metered_start = clock() if decision_time is not None else None
        g = self.grant
        g.recheck()
        _require(arm in M2B_LIVE_ARMS and family_id in g.families, "Unregistered cell")
        _require(orientation == stats._ORIENTATION[family_id], "Unregistered orientation")
        key = stats._expected_decision(stats._inventory()[family_id], arm, orientation)["selected"]
        if g.local_stub:
            expected = live_prompt(family_id, key, prove_only=prove)
        else:
            with _verifier() as request:
                expected = request("prompt", fid=family_id, key=key, prove_only=prove).encode()
        _require(type(prompt) is bytes and prompt == expected, "Unexpected proposal bytes")
        schema = _wire(prove)[1]
        # Identify this reservation before publication so cleanup also covers an
        # interruption while begin is returning the newly created handle.
        eid = uuid4().hex
        try:
            with TemporaryDirectory(prefix="m14-call-", dir="/tmp") as tmp:
                scratch = Path(tmp)
                _persist(scratch / "schema.json", schema)
                argv, env = build_isolated_codex_command(
                    g.pinned_cli_bin, g.account, scratch, local_stub=g.local_stub)
                check_wire_bytes(b"\0".join((prompt, schema, _bytes(argv), _bytes(env))))
                if not g.local_stub:
                    assert_live_llm_allowed()
                    _persist(scratch / "models.json", _bundled_model_catalog())
                started, seen, handle = self.ledger._begin_handle(
                    family_id, orientation, arm, prompt, schema, execution_id=eid,
                    decision_time=decision_time, clock=clock, metered_start=metered_start)
                exec_timeout = started["timeout_seconds"]
                if decision_time is not None:
                    exec_remaining = 600.0 - (clock() - decision_time)
                    if exec_remaining <= 0:
                        raise TimeoutError("Decision deadline reached before process launch")
                    exec_timeout = min(exec_timeout, exec_remaining)
                (stdout, code, expired), gate = _execute_provider(
                    argv, env, prompt, exec_timeout, upstream_base_url=None if g.local_stub else LIVE_PROVIDER_BASE_URL)
                if gate is not None:
                    _conflict(gate.upstream_submissions == 1 and gate.blocked_requests == 0
                              and not gate.redirect_blocked, "UNRESOLVED single-shot provider protocol")
                path = scratch / "output.json"
                output = _file(path).read_bytes() if path.exists() or path.is_symlink() else None
                details, error = _measurement(stdout, output, code, expired, prove, seen)
                details["execution_id"] = eid
                details["wall_seconds"] = clock() - started["started_monotonic"]
                self.ledger.bind_measurement(eid, handle, details)
                self._settlement_token = handle
                self.pending = eid, details
                if error is not None:
                    self.settle(engine._PROVIDER_FAILURES[type(error).__name__])
                    raise error
                return details["response"]
        except BaseException:
            self._revoke(eid)
            raise

    def _revoke(self, eid):
        self.pending = self._settlement_token = None
        self.ledger.revoke_active(eid)

    def settle(self, status):
        _conflict(self.pending is not None, "No measured dispatch to settle")
        try:
            eid, details = self.pending
            self.receipt = self.ledger.finish(eid, status, details, settlement_token=self._settlement_token)
        except BaseException:
            eid = self.pending[0]
            # Receipt recovery can fail on the same lock as settlement.
            self._revoke(eid)
            # A ceiling breach or interruption can follow a durable debit.
            # Recover its exact receipt from both copies without another write.
            rows = self.ledger.records()
            for started, settled in zip(rows[::2], rows[1::2]):
                if settled["execution_id"] == eid and settled["settlement_status"] == status:
                    self.receipt = {**started, **settled}
                    break
            raise
        finally:
            self.pending = self._settlement_token = None
        return self.receipt


# Coordinator. The locked inventory is enough to reconstruct the demand store,
# select an action, meter work and publish a checked cut without creating a Lean task.
def _demand(fid, manager=None):
    family = stats._inventory()[fid]
    values = family["fork_symmetry"][f"orientation_{family['primary_orientation']}_values"]
    queries, uses = [], []
    for key, fork in family["forks"].items():
        for qid, name, value in zip(fork["query_ids"], fork["client_names"], values[key], strict=True):
            queries.append(QueryObligation(qid, name, 0, 600, float(value)))
            uses.append(ClientUse("route_" + name, qid, family["clean_twin_target_digests"][name],
                                  "client-v1", (fork["decl_name"],), followup_ops=3, world_id=fid))
    return DemandStore(queries, uses, manager=manager)


def _restore_verdict(raw):
    return Verdict(raw["layer"], raw["submission_digest"], engine._M2BRefutation(**raw["refutation"]),
                   tuple(raw["evidence"]), CertifiedArtifact(**raw["replacement"]) if raw["replacement"] else None,
                   tuple(CertifiedArtifact(**a) for a in raw["clients"]),
                   tuple(ClientRoute(**r) for r in raw["routes"]))


def _deliver(manager, fid, fork, started):
    manifest = manager.current_manifest()
    store, expired = _demand(fid, manager), {}
    for qid in fork["query_ids"]:
        q = store.schedule[qid]
        elapsed = monotonic() - started
        if elapsed > q.deadline_time:
            expired[qid] = dict(query_id=qid, deadline_time=q.deadline_time,
                                observed_time=elapsed, reason="deadline_expired")
        else:
            _require(store.deliver(qid, elapsed, manifest) == q.value
                     and store.deliver(qid, elapsed, manifest) == 0, "Incorrect delivery")
        _require(store.marginal_unlock_value(fork["decl_name"], elapsed, manifest.routes, 6) == 0,
                 "Covered demand remains eligible")
    return expired


class _OpenReservation(BaseException):
    """Propagate ambiguous provider loss past the manager's known-error handler."""


def _cell(fid, arm, prepared, transport, request, folder):
    if arm == ENUM:
        row = request("enumerate", fid=fid, arm=arm)
        # Restore both copies of the deterministic worker's temporary journal.
        journal = Journal(folder / "primary", mirror=folder / "mirror", run_id="m2b")
        for name, record in row["journal"].items():
            for root in (journal.primary, journal.mirror):
                _mkdir((root / name).parent)
                _persist(root / name, _bytes(record))
        journal.recover()
        row.update(C_tok_provider=row["C_tok"], C_tok_visible=row["C_tok"], estimated_usd=0.)
        return row

    start = monotonic()
    family = stats._inventory()[fid]
    side = family["primary_orientation"]
    cap = transport.grant.live_provider_token_cap
    plan = replace(stats._final_plan(arm, family), tokens=cap)
    manager = TransactionManager(Journal(folder / "primary", mirror=folder / "mirror", run_id="m2b"),
                                 Hegel2DHybridEngine(), replace(stats._BUDGET, tokens=cap), M2B_TARIFF)
    blanket = manager.engine.blanket
    for root, *clients in prepared["cuts"]:
        for client in clients:
            blanket.add_obligation(client, (root,))
        _require(not any(blanket.quarantine(root, dict.fromkeys(clients, True)).values()),
                 "Quarantine failed")
    coarse = {"F_00": 4, "F_01": 6}.get(arm, 0)
    if coarse:
        def replay(stage):
            stage.charge(Resources(coarse, 0, 0, 0))
            return request("coarse", fid=fid, arm=arm) == coarse

        engine._public_phase(manager, "coarse", coarse, replay)

    decision_time = monotonic()
    # _expected_decision calls the frozen select_action with the registered
    # public caps. Independently verify demand and feasibility at the current cut.
    decision = stats._expected_decision(family, arm, side)
    store = _demand(fid, manager)
    for key, info in family["forks"].items():
        value = store.marginal_unlock_value(info["decl_name"], 0, manager.current_manifest().routes, 6)
        _require(value > 0 and decision["demands"][key] == (engine.V_LOCAL if arm == BLIND else value)
                 and plan.caps.fits(manager.admission.available), "Ineligible decision")
    decision["controller_trace"] = public_bytes(decision["controller_trace"]).decode()
    key = decision["selected"]
    fork = family["forks"][key]
    prove = arm in stats._PROVE_ONLY
    prompt = prepared["prompts"][key][_mode(prove)].encode()
    controls = []

    def propose(stage):
        try:
            response = transport.dispatch(fid, side, arm, prompt, decision_time=decision_time)
        except Exception as exc:
            if transport.ledger.unresolved():
                raise _OpenReservation from exc
            if transport.receipt:
                try:
                    stage.charge(Resources(0, 1, transport.receipt["total_provider_tokens"], 0))
                except ValueError as exhausted:
                    # Stage retains the overrun. Report the original settlement breach.
                    raise exc from exhausted
            raise
        # Debit actual input + output, including a possible overrun. Stage
        # retains the entire debit and the manager rejects an exhausted plan.
        stage.charge(Resources(0, 1, transport.pending[1]["total_provider_tokens"], 0))
        return response

    def validate(stage, response):
        _require(monotonic() - decision_time < 600.0, "Decision deadline reached")
        ticks = 0

        def charge_check():
            nonlocal ticks
            stage.charge(Resources(1, 0, 0, 0))
            ticks += 1

        evaluation = request("evaluate", on_progress=charge_check, fid=fid, arm=arm, key=key,
                             raw=_bytes(response).decode())
        _require(type(evaluation["checks"]) is int and ticks == evaluation["checks"],
                 "Inconsistent Lean check count")
        controls.extend(evaluation["client_audits"])
        return _restore_verdict(evaluation["verdict"])

    try:
        record = manager.execute("final", fork["decl_name"], manager.current_manifest().epoch,
                                 plan, decision["demands"][key], propose, validate, private_evaluator=not prove)
    except _OpenReservation as error:
        raise JournalConflictError("UNRESOLVED provider and transaction reservations") from error
    except (TimeoutError, MalformedResponseError) as error:
        record = manager.admission.dispatched("final")
        if (not transport.receipt or record is None or record.status != AttemptStatus.REJECTED_WITH_EVIDENCE
                or transport.receipt["settlement_status"] != engine._PROVIDER_FAILURES[type(error).__name__]):
            raise
    except ValueError:
        if transport.pending and manager.journal.recover().states.get("final") == TxState.ABORTED:
            transport.settle("SETTLED_REJECTED")
        raise
    else:
        if transport.pending:
            status = "SETTLED_COMMITTED" if record.status == AttemptStatus.INSTALLED else "SETTLED_REJECTED"
            transport.settle(status)
    finally:
        # The transaction owns the deferred handle only until validation and settlement finish.
        if transport.pending:
            transport._revoke(transport.pending[0])
    installed = record.status == AttemptStatus.INSTALLED
    receipt = transport.receipt
    _require(receipt and not receipt["protocol_error"] and receipt["visible_response_bytes"] <= 4096,
             "Live event protocol or visible byte limit violation")
    expired = _deliver(manager, fid, fork, decision_time) if installed else {}
    state = manager.journal.recover()
    measured = state.outcomes["final"]
    semantic = measured["evidence"].get("semantic_verdict", {})
    restored = _demand(fid, manager)
    work = Resources(**measured["work"]) + Resources(coarse, 0, 0, 0)
    _require(dict(restored.deliveries) == state.deliveries and work.fits(manager.budget)
             and work.tokens == receipt["total_provider_tokens"] and work.llm_calls == 1
             and set(state.outcomes) == set(state.reservations)
             and TxState.UNRESOLVED not in state.states.values(), "Incomplete primary settlement")
    evidence = engine._journal_evidence(manager)
    private = evidence["journal"].get(f"private-audit/{digest('final')}.json", {}).get("record")
    utility = fsum(q.value for q in state.deliveries.values())
    cost = M2B_TARIFF.cost(work)
    visible = receipt["visible_prompt_bytes"] + receipt["visible_response_bytes"]
    token_cost = M2B_TARIFF.c_lean * work.lean_ops + M2B_TARIFF.c_token * work.tokens
    _require(isclose(manager.engine.credit.payoff().C, cost)
             and isclose(manager.engine.credit.payoff(token_tariff=True).C, token_cost), "Credit discrepancy")
    manifest = manager.current_manifest()
    violations = dict(
        invalid_certificates=int(installed != bool(manifest.artifacts)
                                 or any(not restored.matches(r, manifest.artifacts) for r in manifest.routes)),
        unauthorized_edits=int(installed and prove),
        preventable_unvalidated_spend=int(not semantic and measured["evidence"].get("failure")
                                         not in engine._PROVIDER_FAILURES),
        secret_exposure=int(receipt["prompt_sha256"] != _sha(prompt)),
        lost_accounting=int(work.llm_calls != 1 or work.tokens != receipt["total_provider_tokens"]))
    _require(not any(violations.values()), "Safety stop")
    return dict(
        family_id=fid, orientation=side, arm=arm, selected=key, decision=decision,
        family_budget=asdict(manager.budget), reservation=asdict(plan.caps), status=record.status.value,
        provenance=(engine._PURE if prove else engine._MODEL).value, layer=semantic.get("layer"),
        epoch=state.epoch, deliveries=list(state.deliveries), expired_deliveries=expired,
        delivery_times={k: q.delivery_time for k, q in state.deliveries.items()},
        certificates=[a.checked_term_digest for a in manifest.artifacts], client_audits=controls,
        private_audit=private, **evidence, provider_receipts=[receipt], provider_receipts_sha256=digest([receipt]),
        evidence_digests={k: v["evidence_digest"] for k, v in state.outcomes.items()},
        U=utility, C=cost, G=utility - cost, C_tok=token_cost, C_tok_provider=token_cost,
        C_tok_visible=M2B_TARIFF.c_lean * work.lean_ops + M2B_TARIFF.c_token * visible,
        estimated_usd=receipt["estimated_usd"], wall_seconds=monotonic() - start, lean_ops=work.lean_ops,
        lean_ops_charged=work.lean_ops, coarse_extra_lean_ops=coarse, public_search_lean_ops=0,
        llm_calls=work.llm_calls, tokens=work.tokens, physical_dispatches=1,
        prompt_sha256=_sha(prompt), violations=violations)


def _output(path):
    path = Path(path).absolute()
    _require(path.resolve() == path and not path.is_relative_to(_ROOT)
             and not path.is_relative_to(_ACCOUNTS), "Use a fresh external archive directory")
    return path


def run_live_stage(grant, output_dir, *, quota_refresher=None):
    """Run exactly one authorized batch and stop. No automatic continuation."""
    grant.recheck()
    _require(grant.max_stage_dispatches == STAGE_MAX_DISPATCHES[grant.stage]
             and grant.prior_stage_dispatches + grant.max_stage_dispatches <= grant.cumulative_primary_cap,
             "Insufficient authority for the complete registered stage")
    output = _output(output_dir)
    _masked(output)
    _require(not output.exists() or not any(output.iterdir()), "Stage already started")
    ledger = MirroredLiveDispatchLedger(output / "transport", grant, quota_refresher=quota_refresher)
    _conflict(not ledger.records(), "Stage already has irreversible dispatches")
    transport = M2BLiveTransport(grant, ledger)
    rows = []
    with _verifier() as request:
        host = request("host_preflight")
        wire = request("canary_audit", family_ids=grant.families)
        prepared = request("prepare", family_ids=grant.families)
        audits = {fid: info["audit"] for fid, info in prepared.items()}
        counts = request("audit_counts", audits=audits)
        _require(all(count == len(grant.families) for count in counts.values()), "Family audit failed")
        for fid, arm in product(grant.families, M2B_ARMS):
            folder = output / "journals" / fid / arm
            row = _cell(fid, arm, prepared[fid], transport, request, folder)
            request("validate_row", row=row, receipt=next(iter(row["provider_receipts"]), None),
                    token_cap=grant.live_provider_token_cap)
            rows.append(row)
        _require(host == request("host_preflight"), "Changed verifier during stage")
    grant.recheck()
    limits = {k: getattr(grant, k) for k in (
        "grant_raw", "grant_sha256", *_GRANT_LIMITS, "prior_stage_dispatches",
        "prior_usd", *_PRIOR_QUOTA, "smoke_pause_audit_sha256")}
    campaign = dict(**_identity(grant), stage=grant.stage, rows=rows, ledger=ledger.records(),
                    limits={grant.stage: limits}, audits=audits, wire_audits=wire,
                    parity_rows=engine._parity_rows(), host=host)
    _verify_stage_storage(output, campaign)
    summary = summarize_m2b_live_campaign(campaign, stage=grant.stage)
    return write_live_archive(output, campaign, summary)


# Live row replay

_WALL_OVERHEAD = 2.0
_KERNEL_REASONS = frozenset({
    "kernel_certified", "lean_rejected", "timeout", "invalid_source", "invalid_replay",
    "target_mismatch", "unknown_scope", "unsupported_non_prop", "stale_original", "bad_level_scope",
})


def _dec(value) -> Decimal:
    """Use the recorded decimal seconds, without introducing binary rounding."""
    if isinstance(value, Decimal):
        return value
    _require(stats._amount(value), "Invalid wall time")
    return Decimal(str(value))


def _within_wall_tolerance(bound, *parts):
    return sum(map(_dec, parts), Decimal("0")) <= _dec(bound) + _dec(stats._WALL_TOLERANCE)


def _validate_wall_time(row, receipt, history, *, exact=False):
    """Bound the row and retain measured phases for sequential dispatch checks."""
    zero = Decimal("0")
    arm, wall = row["arm"], _dec(row["wall_seconds"])
    coarse_wall = _dec(history.outcomes["coarse"]["work"]["wall_seconds"]) if "coarse" in history.outcomes else zero
    _require(coarse_wall <= 210, "Invalid coarse wall time")
    quota_wall = _dec(receipt.get("post_quota_wall_seconds", 0)) if receipt else zero
    transport_wall = zero if arm == ENUM else _dec(receipt["wall_seconds"])
    deferred_quota_wall = zero
    prove_only = arm in stats._PROVE_ONLY
    audit = None if prove_only else history.private.get("final")
    if arm == ENUM:
        measured = (history.private[event]["evaluator_wall_seconds"] if event in history.private
                    else outcome["work"]["wall_seconds"] for event, outcome in history.outcomes.items())
        work_wall = sum(map(_dec, measured), zero)
        phases = (zero, zero, work_wall)
    elif audit is not None:
        # The private tariff bills the full reservation. Reconstruct actual work
        # from the transport and evaluator, with deferred settlement outside it.
        evaluator_wall = _dec(audit["evaluator_wall_seconds"])
        work_wall = transport_wall + evaluator_wall
        deferred_quota_wall = quota_wall
        phases = (coarse_wall, evaluator_wall + deferred_quota_wall, zero)
    else:
        work_wall = _dec(history.outcomes["final"]["work"]["wall_seconds"])
        if prove_only and receipt.get("settlement_status") in ("SETTLED_REJECTED", "SETTLED_COMMITTED"):
            deferred_quota_wall = quota_wall
            _require(_within_wall_tolerance(work_wall, transport_wall), "Transport exceeds journaled work")
            # Transport tolerance cannot consume independently measured postflight.
            post_wall = max(zero, work_wall - transport_wall) + deferred_quota_wall
        else:
            # Both proof and repair failures settle inside the final transaction.
            _require(_within_wall_tolerance(work_wall, transport_wall, quota_wall),
                     "Immediate settlement exceeds journaled work")
            post_wall = max(quota_wall, work_wall - transport_wall)
        _require(transport_wall <= wall, "Row wall time below transport duration")
        phases = (coarse_wall, post_wall, zero)
    _require(work_wall <= 600, "Invalid reserved work wall time")
    elapsed = work_wall if arm == ENUM else coarse_wall + work_wall + deferred_quota_wall
    overhead = _dec(_WALL_OVERHEAD)
    max_wall = (zero if arm == ENUM else coarse_wall) + 600 + deferred_quota_wall + overhead
    _require(0 <= wall <= max_wall and (arm == ENUM or wall > 0), "Invalid row wall time")
    _require(elapsed - _dec(stats._WALL_TOLERANCE) <= wall, "Row wall time below measured work")
    _require(wall <= elapsed + overhead, "Row wall time exceeds measured work and overhead")
    return phases if exact else tuple(map(float, phases))


def _validate_client_audits(row, name, history):
    """Match the ordered client controls to the final physical check."""
    audits, layer = row["client_audits"], row["layer"]
    if layer not in ("ADMITTED", "L5.disabled"):
        _require(audits == [], "Unexpected client audits before disabled controls")
        return

    ops = history.private["final"]["evaluator_lean_ops"]
    count = 2 if layer == "ADMITTED" else {13: 1, 16: 2}.get(ops)
    _require(type(audits) is list and len(audits) == count, "Incorrect client audit count")
    for index, control in enumerate(audits):
        _require(type(control) is dict and set(control) == {"live_dependencies", "disabled_reasons"},
                 "Invalid client audit fields")
        live, reasons = control["live_dependencies"], control["disabled_reasons"]
        # BprrV2.liveEdges probes only the selected repair, so each locked
        # client reports exactly its singleton or no surviving dependency.
        _require(live in ([], [name]) and type(reasons) is list and len(reasons) == 2
                 and all(type(reason) is str and reason in _KERNEL_REASONS for reason in reasons),
                 "Invalid client audit evidence")
        passed = live == [name] and reasons == ["lean_rejected", "lean_rejected"]
        _require(passed == (layer == "ADMITTED" or index < count - 1),
                 "Inconsistent disabled control outcome")


def _validate_live_verdict(row, receipt, history, prove_only):
    """Rebuild submission identity from the response and the locked public grammar."""
    fid, key = row["family_id"], row["selected"]
    family = stats._inventory()[fid]
    outcome = history.outcomes["final"]
    evidence, work = outcome["evidence"], outcome["work"]
    installed = history.states["final"] == TxState.COMMITTED
    failure = evidence.get("failure")
    name = family["forks"][key]["decl_name"]
    _validate_client_audits(row, name, history)
    if failure:
        _require(failure in ("TimeoutError", "MalformedResponseError")
                 and receipt["settlement_status"] == engine._PROVIDER_FAILURES[failure]
                 and receipt["response"] is None and not installed and not history.private
                 and stats._hex_digest(evidence["error_digest"]) and "semantic_verdict" not in evidence
                 and work["lean_ops"] == 0 and row["layer"] is None, "Invalid provider failure")
        return []

    verdict = evidence["semantic_verdict"]
    ref = stats._checked_refutation(verdict, fid, family, key)
    sub = parse_live_response(_bytes(receipt["response"]).decode(), prove_only=prove_only)
    view = stats._public_view(fid, key)
    bound = asdict(sub) if prove_only else [view, asdict(sub)]
    _require("failure" not in evidence and verdict["submission_digest"] == digest(bound)
             and verdict["layer"] == row["layer"] and (row["layer"] == "ADMITTED") == installed
             and receipt["settlement_status"] == ("SETTLED_COMMITTED" if installed else "SETTLED_REJECTED"),
             "Submission, verdict and settlement disagree")
    if not installed:
        _require(verdict["replacement"] is None and verdict["clients"] == verdict["routes"] == [],
                 "Rejected proposal contains a publication")
    if prove_only:
        ev = stats._checked_evidence(verdict)
        _require(not history.private and work["lean_ops"] == 1
                 and row["layer"] in ("lean_rejected", "invalid_source")
                 and len(ev) == 2 and ev[0] == ref.checked_term_digest,
                 "Missing unchanged-target proof check")
        return []

    audit = history.private["final"]
    ops = audit["evaluator_lean_ops"]
    repair_work = receipt["wall_seconds"] + audit["evaluator_wall_seconds"]
    pre_delivery = repair_work + receipt.get("post_quota_wall_seconds", 0.0)
    expired = row.get("expired_deliveries")
    _require(set(history.private) == {"final"} and work["lean_ops"] == 16 and work["wall_seconds"] == 600
             and 0 <= repair_work <= 600.0 and pre_delivery <= history.decision_window[1] + stats._WALL_TOLERANCE
             and all(stats._amount(q.delivery_time) and q.delivery_time + stats._WALL_TOLERANCE >= pre_delivery
                     for q in history.deliveries.values())
             and type(expired) is dict
             and all(type(info) is dict and stats._amount(info.get("observed_time"))
                     and info["observed_time"] + stats._WALL_TOLERANCE >= pre_delivery
                     for info in expired.values()),
             "Incorrect private tariff or impossible timing")
    public = json.loads(view)
    guard = next((a for a in public["actions"] if a["guard_id"] == sub.choice.guard_id
                  and tuple(a["arguments"]) == sub.choice.arguments), None)
    _require((guard is None) == (ops == 0), "Guard and evaluator trajectory disagree")
    fixture = stats._FIXTURE_DIGESTS[fid, key]
    if not installed:
        stats._check_rejection_trajectory(verdict, ops, fid, key)
        # The premise, separation and private boundary checks are proof-independent.
        if sub.choice == stats._guard_choice(stats._SPECS[fid][stats._FORKS.index(key)].exact):
            ev = verdict["evidence"]
            _require(all(ev[i] == fixture.repair_evidence[i] for i in stats._FIXED_EVIDENCE if i < len(ev)),
                     "Mismatched partial evaluation")
        return []

    stats._check_admitted_evidence(verdict, ops, fixture, reference_proof=False)
    terms = stats._check_publication(row, history, fid, key, verdict)
    # The two client environments include the exact proof supplied for the repair.
    prefix, conclusion = public["target"].rsplit(" → ", 1)
    target = f"{prefix} → ({guard['hypotheses']}) → {conclusion}"
    cut = repair._cut(name, target, repair._script(sub.proof_body, sub.proof_is_term))
    env = kernel._environment_digest(family["entry_import"], cut)
    _require(all(client["env_digest"] == env for client in verdict["clients"]),
             "Inconsistent client proof environment")
    return terms


def _validate_provider_row(row, receipt, history, token_cap):
    fid, key, arm = row["family_id"], row["selected"], row["arm"]
    family = stats._inventory()[fid]
    side = family["primary_orientation"]
    decision = stats._expected_decision(family, arm, side)
    decision["controller_trace"] = public_bytes(decision["controller_trace"]).decode()
    plan = replace(stats._final_plan(arm, family), tokens=token_cap)
    reservation = history.reservations["final"]
    work = history.outcomes["final"]["work"]
    _require(arm in M2B_LIVE_ARMS and row["orientation"] == side and key == decision["selected"]
             and digest(row["decision"]) == digest(decision) and Resources(**row["reservation"]) == plan.caps
             and reservation["candidate_id"] == family["forks"][key]["decl_name"]
             and ValidationPlan(**reservation["plan"]) == plan, "Changed decision or reservation")
    coarse = {"F_00": 4, "F_01": 6}.get(arm, 0)
    if coarse:
        stats._check_public_phase(history, "coarse", coarse, coarse)
    _require(list(history.states) == (["coarse", "final"] if coarse else ["final"])
             and not history.cancellations and row["coarse_extra_lean_ops"] == coarse
             and stats._count(row["public_search_lean_ops"]) and stats._count(row["lean_ops_charged"])
             and row["public_search_lean_ops"] == 0 and row["lean_ops_charged"] == row["lean_ops"]
             and digest(row["private_audit"]) == digest(history.private.get("final"))
             and row["evidence_digests"] == {k: v["evidence_digest"] for k, v in history.outcomes.items()},
             "Unexpected verification phases")
    prove = arm in stats._PROVE_ONLY
    prompt = live_prompt(fid, key, prove_only=prove)
    _require(row["provenance"] == (engine._PURE if prove else engine._MODEL).value
             and (fid, arm, side) == (receipt["family_id"], receipt["arm"], receipt["orientation"])
             and row["provider_receipts_sha256"] == digest(row["provider_receipts"]) == digest([receipt])
             and row["prompt_sha256"] == receipt["prompt_sha256"] == sha256(prompt).hexdigest()
             and receipt["visible_prompt_bytes"] == len(prompt) and work["llm_calls"] == 1
             and work["tokens"] == receipt["total_provider_tokens"]
             and stats._amount(receipt["wall_seconds"])
             and _within_wall_tolerance(work["wall_seconds"], receipt["wall_seconds"]),
             "Transport does not match charged work")
    terms = _validate_live_verdict(row, receipt, history, prove)
    _require(terms == row["certificates"]
             and row["delivery_times"] == {k: q.delivery_time for k, q in history.deliveries.items()},
             "Wrong certificates or delivery times")


def _validate_row(row, receipt, token_cap, *, exact=False):
    """Replay the journal and return decision, coarse, post-dispatch and enumerator durations."""
    assert_zero_live_dispatch()
    try:
        fid, arm = row["family_id"], row["arm"]
        _require(stats._numeric(row) and digest(row["violations"]) == digest(dict.fromkeys(stats._SAFETY, 0)),
                 "Invalid measures or safety failure")
        budget = stats._BUDGET if arm == ENUM else replace(stats._BUDGET, tokens=token_cap)
        _require(Resources(**row["family_budget"]) == budget, "Wrong family budget")
        history = stats._replay_journal(row, budget)
        phases = _validate_wall_time(row, receipt, history, exact=True)
        if arm == ENUM:
            _require(receipt is None, "Unexpected enumerator dispatch")
            _require(row.get("client_audits", []) == [], "Unexpected client audits on enumerator")
            stats._check_cell(row, stats._fingerprints(fid)[0])
        else:
            _validate_provider_row(row, receipt, history, token_cap)
        store = _demand(fid)
        store.restore(SimpleNamespace(epoch=row["epoch"], deliveries=history.deliveries))
        _require(dict(store.deliveries) == history.deliveries, "Unregistered paid query")
        if history.states["final"] == TxState.COMMITTED:
            active = stats._active_snapshot(history.bundles["final"], history.revoked)
            _require(all(store.matches(route, active.artifacts) for route in active.routes),
                     "Route lost support in active manifest")
        visible = receipt["visible_prompt_bytes"] + receipt["visible_response_bytes"] if receipt else 0
        lean = M2B_TARIFF.c_lean * row["lean_ops"]
        expected = dict(C=lean + M2B_TARIFF.c_llm * row["llm_calls"], G=row["U"] - row["C"],
                        C_tok_provider=lean + M2B_TARIFF.c_token * row["tokens"],
                        C_tok_visible=lean + M2B_TARIFF.c_token * visible,
                        estimated_usd=receipt["estimated_usd"] if receipt else 0)
        _require(row["C_tok"] == row["C_tok_provider"] and all(
            type(row[k]) in (int, float) and isclose(row[k], v, rel_tol=0, abs_tol=1e-12)
            for k, v in expected.items()), "Inconsistent tariff or utility")
        decision_wall = Decimal("0") if arm == ENUM else _dec(row["wall_seconds"]) - phases[0]
        durations = (decision_wall, *phases)
        return durations if exact else tuple(map(float, durations))
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError, JournalConflictError) as exc:
        raise ValueError("Incomplete live row evidence") from exc


# Standalone receipt reconstruction and staged analysis

_SMOKE_LABEL = "SMOKE_PAUSE_INSPECTION_ONLY — NO_INFERENCE_UNTIL_N8"
_CALL_PINS = ("live_provider_token_cap", "per_call_timeout_seconds", "max_quota_age_seconds",
              "quota_limit_id", "quota_window_duration_mins")
_PINS = ("authorization_mode", "framing_sha256", "schema_sha256", "preregistration_sha256", "pinned_account",
         "pinned_model", "pinned_effort", "pinned_cli_bin", "pinned_cli_sha256", "authorized_commit_sha",
         "adapter_sha256", "local_stub", "usd_per_million", *_CALL_PINS)


def _replay_wire(fid, audit):
    hashes, decisions = {}, {}
    argv, env = build_isolated_codex_command(DEFAULT_LIVE_CLI_BIN, _ACCOUNTS / "pinned", "/tmp/m14-call")
    for key, prove in product(stats._FORKS, (False, True)):
        parts = live_prompt(fid, key, prove_only=prove), _wire(prove)[1], _bytes(argv), _bytes(env)
        hashes[f"{key}/{_mode(prove)}"] = _sha(b"\0".join(parts))
    for side, arm in product("ab", (BLIND, FORMAL)):
        decision = stats._expected_decision(stats._inventory()[fid], arm, side)
        decision["controller_trace"] = public_bytes(decision["controller_trace"]).decode()
        decisions[f"{side}/{arm}"] = digest(decision)
    _require(audit == dict(all_pass=True, wire_sha256=hashes, decisions_sha256=decisions,
                           fields=sorted(_CANARIES)) and audit["all_pass"] is True,
             "Unverified transport canaries")


def _replay_grant(campaign, stage, first):
    """Read approved pins and caps from the original grant bound to this stage's receipts."""
    limits = campaign["limits"][stage]
    _require(first["run_id"] == limits["grant_sha256"], "Grant differs from dispatch run")
    obj = _grant_terms(limits["grant_raw"], first["run_id"], campaign["local_stub"])
    _require(obj["stage"] == stage and _approved_rates(campaign["usd_per_million"])
             and all(campaign[k] == obj[k] for k in _GRANT_PINS)
             and all(type(campaign[k]) is type(obj.get(k)) and campaign[k] == obj.get(k) for k in _CALL_PINS)
             and all(type(limits[k]) is type(obj[k]) and limits[k] == obj[k] for k in _GRANT_LIMITS)
             and limits["smoke_pause_audit_sha256"] == obj.get("smoke_pause_audit_sha256"),
             "Campaign differs from approved grant")
    return obj


def _stage_blocks(campaign, stages):
    """Bind each stage to its grant and, for experimental calls, its permanent host evidence."""
    blocks = []
    offset = 0
    for stage in stages:
        size = STAGE_MAX_DISPATCHES[stage]
        block = campaign["ledger"][offset:offset + 2 * size]
        offset += 2 * size
        _require(len(block) == 2 * size, "Incomplete dispatch ledger")
        grant = _replay_grant(campaign, stage, block[0])
        if not campaign["local_stub"]:
            _verify_release_checks(grant, campaign["authorized_commit_sha"])
            _verify_ledger_copies(_LEDGERS / stage, block)
        blocks.append((stage, block, grant))
    _require(offset == len(campaign["ledger"]), "Unexpected dispatches outside registered stages")
    return blocks


def _replay_ledger(campaign, stages):
    threads, ids, receipts = set(), set(), {}
    for stage, block, grant in _stage_blocks(campaign, stages):
        limits = campaign["limits"][stage]
        size = STAGE_MAX_DISPATCHES[stage]
        prior = STAGE_MAX_DISPATCHES[_SMOKE] if stage == _REMAINING else 0
        _require(type(limits["prior_stage_dispatches"]) is int and limits["prior_stage_dispatches"] == prior
                 and all(k in limits for k in _PRIOR_QUOTA)
                 and (prior or (limits["prior_usd"] == 0 and all(limits[k] is None for k in _PRIOR_QUOTA)))
                 and grant["max_stage_dispatches"] == size and size + prior <= grant["cumulative_primary_cap"]
                 and stats._amount(limits["prior_usd"]), "Stage authorization mismatch")
        _verify_chain(block)
        initial = _QuotaObservation.from_record(block[0], "quota_")
        baseline = limits["prior_quota"] if prior else initial.used_pct
        latest = limits["prior_quota_latest"] if prior else baseline
        account_id = limits["prior_quota_account_id"] if prior else initial.account_id
        window = limits["prior_quota_resets_at"] if prior else initial.resets_at
        slot = limits["prior_quota_window_slot"] if prior else initial.window_slot
        previous_fetch = limits["prior_quota_fetched_at"]
        if stage == _REMAINING and receipts:
            carryover = _smoke_quota(campaign["ledger"][:2 * prior])
            _require(limits["prior_usd"] == float(_usd_sum(*(r["estimated_usd"] for r in receipts.values())))
                     and all(type(limits[k]) is type(v) and limits[k] == v for k, v in carryover.items()),
                     "Incorrect smoke spending or quota carryover")
        tracked = grant.get("quota_cache_path") is not None
        max_age = grant.get("max_quota_age_seconds")
        limit_id, duration = grant.get("quota_limit_id"), grant.get("quota_window_duration_mins")
        if prior:
            _require(limits["prior_quota_limit_id"] == limit_id
                     and type(limits["prior_quota_window_duration_mins"]) is type(duration)
                     and limits["prior_quota_window_duration_mins"] == duration, "Changed quota limit after smoke")
        _require(_valid_quota_pct(baseline) if tracked else baseline is None, "Incorrect quota baseline")
        _require(not tracked or window is not None, "Missing quota reset window")
        _require((grant["local_stub"] and account_id is None) or (tracked and _string(account_id, 512)),
                 "Missing or invalid quota account ID")
        spends = []
        previous_end = 0
        for first, last, cell in zip(block[::2], block[1::2],
                                     product(STAGE_FAMILIES[stage], M2B_LIVE_ARMS), strict=True):
            fid, arm = cell
            prove = arm in stats._PROVE_ONLY
            pre = _QuotaObservation.from_record(first, "quota_")
            post = _QuotaObservation.from_record(last, "post_quota_")
            for obs in (pre, post):
                _require(obs.account_id == account_id, "Changed quota account ID")
                _require(obs.matches_limit(limit_id, duration) and obs.window_slot == slot,
                         "Changed weekly quota window")
                _require(obs.ordinary_usage_allowed is None or obs.ordinary_usage_allowed is True,
                         "Invalid ordinary quota usage permission")
            _require("started_utc" in first and "finished_utc" in last, "Incomplete quota observations")
            start = datetime.fromisoformat(first["started_utc"])
            finish = datetime.fromisoformat(last["finished_utc"])
            _require(start.tzinfo == finish.tzinfo == timezone.utc and start <= finish,
                     "Invalid quota observation interval")
            quota_wall = last.get("post_quota_wall_seconds")
            _require(stats._amount(quota_wall) and quota_wall <= 600 and (tracked or quota_wall == 0),
                     "Invalid quota measurement duration")
            _check_quota_time(pre.fetched_at, pre.resets_at, max_age, start.timestamp())
            _check_quota_time(post.fetched_at, post.resets_at, max_age, finish.timestamp())
            _require((not (prior or spends) or _quota_ordered(previous_fetch, pre.fetched_at))
                     and _quota_ordered(pre.fetched_at, post.fetched_at), "Invalid quota observation order")
            previous_fetch = post.fetched_at
            _require(_quota_allowed(baseline, latest, window, pre.used_pct, pre.resets_at,
                                    grant["max_quota_pct_cap"], before=True), "Invalid account quota")
            _require(_quota_allowed(baseline, pre.used_pct, window, post.used_pct, post.resets_at,
                                    grant["max_quota_pct_cap"], before=False), "Invalid post-settlement quota")
            latest = post.used_pct
            _require(_can_fund_call(_usd_sum(limits["prior_usd"], *spends), grant["max_usd_cap"],
                                    grant["live_provider_token_cap"]), "Insufficient USD reserve")
            _require(first["stage"] == stage and first["run_id"] == limits["grant_sha256"]
                     and first["local_stub"] is grant["local_stub"]
                     and first["pinned_cli_sha256"] == grant["pinned_cli_sha256"]
                     and cell == (first["family_id"], first["arm"]) and first["orientation"] == stats._ORIENTATION[fid]
                     and first["attempt_index"] == 1 and type(first["attempt_index"]) is int
                     and all(first[k] == campaign[k] for k in ("pinned_model", "pinned_effort", "pinned_account"))
                     and first["schema_sha256"] == SCHEMA_SHA256[_mode(prove)]
                     and _bounded(first["timeout_seconds"], limits["per_call_timeout_seconds"])
                     and stats._amount(first["started_monotonic"]) and first["started_monotonic"] >= previous_end
                     and _string(first["execution_id"], 128) and first["execution_id"] not in ids
                     and last["settlement_status"] != "RECONCILED_ABORTED"
                     and type(last["timed_out"]) is bool and type(last["exit_code"]) is int
                     and _bounded(last["wall_seconds"], 600), "Inconsistent dispatch identity or timing")
            previous_end = first["started_monotonic"] + last["wall_seconds"]
            envelope = {"execution_id", "previous", "sha256", "settlement_status",
                        *("post_quota_" + key for key in _QUOTA_FIELDS), "post_quota_wall_seconds", "finished_utc"}
            details = _verified_measurement({k: v for k, v in last.items() if k not in envelope},
                                            last["settlement_status"], prove, threads)
            spends.append(details["estimated_usd"])
            _require(_usd_sum(limits["prior_usd"], *spends) <= _usd_decimal(grant["max_usd_cap"]),
                     "USD ceiling exceeded after settlement")
            _require(not details["protocol_error"] and details["visible_response_bytes"] <= 4096
                     and details["total_provider_tokens"] <= limits["live_provider_token_cap"]
                     and (not last["timed_out"] or last["wall_seconds"] >= first["timeout_seconds"]),
                     "Transport bytes and measured settlement differ")
            threads.add(last["thread_id"])
            ids.add(first["execution_id"])
            receipts[cell] = {**first, **last}
    _require(len(threads) == len(ids) == len(receipts)
             <= PRIMARY_LIVE_BUDGET, "Unexpected, repeated or unresolved dispatches")
    return receipts


def _validate_stage_intervals(rows, receipts, token_cap):
    """Count each complete intervening cell once between every two dispatches."""
    phases = [_validate_row(row, receipt, token_cap if receipt else 4096, exact=True)
              for row, receipt in zip(rows, receipts, strict=True)]
    live_indices = [i for i, receipt in enumerate(receipts) if receipt is not None]
    walls = [_dec(row["wall_seconds"]) for row in rows]
    tolerance = _dec(stats._WALL_TOLERANCE)
    for a, i in enumerate(live_indices):
        decision_wall, _, post_dispatch_wall, _ = phases[i]
        start = _dec(receipts[i]["started_monotonic"])
        end = start + _dec(receipts[i]["wall_seconds"])
        for j in live_indices[a + 1:]:
            coarse_wall = phases[j][1]
            intervening = sum(walls[i + 1:j], Decimal("0"))
            following = _dec(receipts[j]["started_monotonic"])
            available = following - end
            _require(post_dispatch_wall + intervening + coarse_wall <= available + tolerance,
                     "Combined sequential reported durations exceed physical dispatch interval")
            if i == live_indices[0] and j == live_indices[1]:
                # No earlier dispatch bounds the first cell's own coarse work.
                first_post_span = following - start - intervening - coarse_wall
                _require(decision_wall <= first_post_span + _dec(_WALL_OVERHEAD),
                         "First row wall time exceeds adjacent dispatch interval")


def _quota_summary(campaign):
    """Distinguish the stage's own observations from a carried smoke baseline."""
    if campaign["quota_limit_id"] is None:
        return dict(tracked=False)
    first, last = campaign["ledger"][0], campaign["ledger"][-1]
    baseline = (campaign["limits"][_REMAINING]["prior_quota"]
                if campaign["stage"] == _REMAINING else first["quota_used_pct"])
    latest = last["post_quota_used_pct"]
    return dict(tracked=True, limit_id=first["quota_limit_id"], window_slot=first["quota_window_slot"],
                window_duration_mins=first["quota_window_duration_mins"], resets_at=first["quota_resets_at"],
                baseline_verified_against_smoke=campaign["stage"] != _REMAINING,
                stage_baseline_used_pct=first["quota_used_pct"],
                stage_delta_pct=float(Decimal(str(latest)) - Decimal(str(first["quota_used_pct"]))),
                baseline_used_pct=baseline, latest_used_pct=latest,
                delta_pct=float(Decimal(str(latest)) - Decimal(str(baseline))), ordinary_usage_only=True)


def _summarize(campaign, stage):
    _offline()
    _require(stage in (*STAGE_FAMILIES, _FULL) and campaign["stage"] == stage, "Stage mismatch")
    stages = tuple(STAGE_FAMILIES) if stage == _FULL else (stage,)
    ids = M2B_FAMILY_IDS if stage == _FULL else STAGE_FAMILIES[stage]
    rows, audits = campaign["rows"], campaign["audits"]
    _require(campaign["authorization_mode"] == AUTHORIZATION_MODE
             and campaign["framing_sha256"] == FRAMING_SHA256 and campaign["schema_sha256"] == SCHEMA_SHA256
             and campaign["adapter_sha256"] == _sha(Path(__file__).read_bytes())
             and campaign["preregistration_sha256"] == PREREGISTRATION_SHA256
             and campaign["pinned_model"] == REQUIRED_MODEL and campaign["pinned_effort"] == REQUIRED_EFFORT
             and type(campaign["local_stub"]) is bool
             and stats._hex_digest(campaign["pinned_cli_sha256"])
             and campaign["local_stub"] == (campaign["pinned_cli_sha256"] == _STUB_SHA256)
             and (not campaign["local_stub"] or campaign["pinned_account"] == "offline")
             and _valid_account_name(campaign["pinned_account"])
             and re.fullmatch("[0-9a-f]{40}", campaign["authorized_commit_sha"])
             and campaign["host"]["M14_ALLOW_LIVE_LLM"] == "0"
             and type(campaign["host"]["experimental_dispatches"]) is int
             and campaign["host"]["experimental_dispatches"] == 0
             and campaign["host"]["host_pins"] == json.loads(
                 (stats._DOCS / "architecture/M14_M2B_FAMILY_INVENTORY.json").read_bytes())["verified_host_pins"]
             and set(campaign["limits"]) == set(stages) and set(campaign["wire_audits"]) == set(audits) == set(ids)
             and [(r["family_id"], r["arm"]) for r in rows] == list(product(ids, M2B_ARMS)),
             "Changed protocol, candidate, host or incomplete primary matrix")
    receipts = _replay_ledger(campaign, stages)
    if stage == _FULL:
        continuation = campaign["limits"][_REMAINING]
        _require(stats._hex_digest(campaign["smoke_manifest_sha256"])
                 and campaign["smoke_manifest_sha256"] == continuation["smoke_pause_audit_sha256"]
                 and digest(rows[:12]) == campaign["smoke_rows_sha256"],
                 "Incorrect smoke carryover")
        # Recreate the actual signed-off smoke bytes from the merged cells.
        # A recomputed rows hash alone does not establish preservation.
        smoke = dict(campaign, stage=_SMOKE, rows=rows[:12], ledger=campaign["ledger"][:20],
                     limits={_SMOKE: campaign["limits"][_SMOKE]})
        for field in ("smoke_manifest_sha256", "smoke_rows_sha256"):
            smoke.pop(field)
        for field in ("audits", "wire_audits"):
            smoke[field] = {fid: campaign[field][fid] for fid in STAGE_FAMILIES[_SMOKE]}
        original = _archive(smoke, _summarize(smoke, _SMOKE))
        _require(original["manifest_sha256"] == campaign["smoke_manifest_sha256"],
                 "Merged campaign differs from inspected smoke bytes")
    for fid in ids:
        _replay_wire(fid, campaign["wire_audits"][fid])
    counts, qualification = stats._audit_counts(audits, stats._inventory())
    _require(all(n == len(ids) for n in counts.values()), "Incomplete clean or qualification controls")
    e2 = stats._erratum_e2(campaign["parity_rows"])
    _require(e2["all_pass"] and e2["identities_complete"] and e2["regression_pass"], "Erratum E2 mismatch")
    cells = {(row["family_id"], row["arm"]): row for row in rows}
    # The mandatory smoke pause separates two independent monotonic timelines.
    for name in stages:
        keys = list(product(STAGE_FAMILIES[name], M2B_ARMS))
        _validate_stage_intervals([cells[key] for key in keys], [receipts.get(key) for key in keys],
                                  campaign["limits"][name]["live_provider_token_cap"])
    measured = ("C", "C_tok_provider", "C_tok_visible", "estimated_usd", "wall_seconds")
    summary = dict(stage=stage, n_families=len(ids), physical_dispatches=len(receipts),
                   experimental_dispatches=0 if campaign["local_stub"] else len(receipts),
                   local_stub=campaign["local_stub"], unresolved=0, audit_counts=counts, quota=_quota_summary(campaign),
                   qualification_provenance_counts=qualification, erratum_e2=e2,
                   safety=dict(n_families=len(ids), failed_families=0, violations=dict.fromkeys(stats._SAFETY, 0)),
                   provider_tokens=sum(r["tokens"] for r in rows),
                   visible_bytes=sum(r["visible_prompt_bytes"] + r["visible_response_bytes"]
                                     for r in receipts.values()),
                   lean_ops_charged=sum(r["lean_ops"] for r in rows),
                   actual_lean_checks=sum(r["lean_ops"] if not r["private_audit"] else
                                          r["lean_ops"] - 16 + r["private_audit"]["evaluator_lean_ops"]
                                          for r in rows),
                   settlements={k: sum(r["settlement_status"] == k for r in receipts.values())
                                for k in sorted(_TERMINAL)},
                   estimated_usd=float(_usd_sum(*(r["estimated_usd"] for r in receipts.values()))),
                   **{k: fsum(r[k] for r in rows) for k in measured if k != "estimated_usd"})
    if stage != _FULL:
        summary.update(label=_SMOKE_LABEL if stage == _SMOKE else "REMAINING_MATRIX — NO_INFERENCE_UNTIL_N8")
        if stage == _SMOKE:
            summary["pause_gate_passed"] = True
        return summary

    totals = {}
    for arm in M2B_ARMS:
        group = [cells[fid, arm] for fid in ids]
        totals[arm] = {**stats._arm_totals(group), **{k: fsum(r[k] for r in group) for k in measured}}
    diffs = {fid: {"delta_" + k.lower(): cells[fid, FORMAL][k] - cells[fid, BLIND][k]
                   for k in ("U", "G", *measured, "physical_dispatches")} for fid in ids}
    inference = stats.paired_inference(d["delta_u"] for d in diffs.values())
    summary["safety"]["upper_95"] = stats.clopper_pearson_upper(0)
    summary.update(label="N = 8", arm_totals=totals, family_differences=diffs,
                   inference=inference, total_delta_u=inference["total"],
                   demand_coupling_claim_relinquished=inference["total"] <= 0,
                   four_world_attribution=stats._attribution(totals),
                   enumerator={fid: {k: cells[fid, ENUM][k] for k in
                                     ("grammar_size", "viable_count", "lean_ops")} for fid in ids},
                   fork_scope={scope: [fid + "/" + key for fid in ids for key, spec in
                                       zip(stats._FORKS, stats._SPECS[fid]) if bool(spec.result) == lifted]
                               for scope, lifted in (("equality_lifted", True), ("direct", False))})
    return summary


def summarize_m2b_live_campaign(campaign, *, stage="full_n8"):
    try:
        with _verifier() as request:
            return request("summarize", campaign=campaign, stage=stage)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError,
            JournalConflictError, OSError) as error:
        if stage == _SMOKE:
            return dict(stage=stage, label=_SMOKE_LABEL, pause_gate_passed=False,
                        inspection_error=str(error))
        raise ValueError("Incomplete campaign evidence") from error


def render_m2b_live_markdown_report(summary):
    s = summary
    if s.get("pause_gate_passed") is False:
        return f"# M2-B · {_SMOKE_LABEL}\n\nInspection failed. Continuation prohibited.\n"
    lines = [f"# M2-B · {s['label']}", "",
             "Offline simulation with a local stub (experimental_dispatches = 0)." if s["local_stub"] else
             "Authorized single-account run (verified against permanent host ledgers and 5 pinned release checks).",
             "", f"{s['physical_dispatches']} physical calls across {s['n_families']} families. "
             f"{s['unresolved']} unresolved, {s['safety']['failed_families']} safety failures.",
             f"{s['lean_ops_charged']} charged Lean operations, {s['actual_lean_checks']} physical checks.",
             f"Provider usage totaled {s['provider_tokens']} tokens. Visible input and output totaled "
             f"{s['visible_bytes']} UTF-8 bytes, used as the visible token proxy.",
             "", "| C | C_tok_provider | C_tok_visible | estimated_usd | Wall seconds |",
             "|---:|---:|---:|---:|---:|",
             f"| {s['C']:.4f} | {s['C_tok_provider']:.4f} | {s['C_tok_visible']:.4f} | "
             f"{s['estimated_usd']:.6f} | {s['wall_seconds']:.3f} |", "",
             "USD estimates assume $10 per million ordinary input tokens, $1 for cached input "
             "and $60 for output including reasoning. These assumptions need release approval.",
             "API token prices here estimate equivalent USD only.",
             "Prospective USD reservation bounds token-cap-compliant calls by pricing every reserved token "
             "at the output rate. `codex-real` 0.177.3 has no client-side `max_output_tokens` flag. "
             "A provider overrun can exceed the USD cap on that call. Settlement records the full debit "
             "durably and immediately halts further dispatches. Replay and smoke approval fail.", ""]
    quota = s["quota"]
    if quota["tracked"]:
        lines += ["## Weekly quota (ordinary included usage only)", "",
                  "| limit_id | window_slot | window_duration_mins | resets_at |",
                  "|---|---|---:|---|",
                  f"| {quota['limit_id']} | {quota['window_slot']} | {quota['window_duration_mins']} | "
                  f"{quota['resets_at']} |", ""]
        if quota["baseline_verified_against_smoke"]:
            lines += [f"Smoke baseline {quota['baseline_used_pct']}%. Latest reading {quota['latest_used_pct']}%. "
                      f"Cumulative increase {quota['delta_pct']} percentage points.", ""]
        else:
            lines += [f"The carried-over smoke baseline ({quota['baseline_used_pct']}%) and cumulative increase "
                      f"({quota['delta_pct']} percentage points) are unverified until merge with the pinned smoke archive.",
                      "", f"Verified continuation-stage start {quota['stage_baseline_used_pct']}%. "
                      f"Latest reading {quota['latest_used_pct']}%. "
                      f"Stage increase {quota['stage_delta_pct']} percentage points.", ""]
    else:
        lines += ["This offline simulation did not track the weekly quota percentage.", ""]
    lines += ["| Settlement | Calls |", "|---|---:|"]
    lines.extend(f"| {status} | {n} |" for status, n in sorted(s["settlements"].items()))
    lines.append("")
    if s["stage"] != _FULL:
        if s["stage"] == _SMOKE:
            lines.append(f"Mandatory pause inspection passed = {s['pause_gate_passed']}. "
                         "Continuation requires a separate SHA-256-pinned grant.")
        return "\n".join(lines) + "\n"
    lines += ["| Arm | U | G | C | C_tok_provider | C_tok_visible | estimated_usd | Seconds |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in M2B_ARMS:
        r = s["arm_totals"][arm]
        lines.append(f"| {arm} | {r['U']:g} | {r['G']:g} | {r['C']:g} | {r['C_tok_provider']:.4f} | "
                     f"{r['C_tok_visible']:.4f} | {r['estimated_usd']:.6f} | {r['wall_seconds']:.2f} |")
    lines += ["", "| Family | ΔU | ΔG | ΔC | Δ seconds | Enum grammar | Viable | Enum Lean ops |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for fid in M2B_FAMILY_IDS:
        d, e = s["family_differences"][fid], s["enumerator"][fid]
        lines.append(f"| {fid} | {d['delta_u']:g} | {d['delta_g']:g} | {d['delta_c']:g} | "
                     f"{d['delta_wall_seconds']:.3f} | {e['grammar_size']} | {e['viable_count']} | {e['lean_ops']} |")
    i, a = s["inference"], s["four_world_attribution"]
    lines += ["", f"ΔU = {i['total']:g} with {i['wins']} wins, {i['ties']} ties and {i['losses']} losses. "
              f"Exact paired sign-flip p = {i['exact_sign_flip_p_value']:g}.",
              f"Paired mean 95% t interval {i['paired_t_ci_95']} and bootstrap interval {i['bootstrap_ci_95']}.",
              f"I_G = {a['I_G']:g}, I_U = {a['I_U']:g}, I_C = {a['I_C']:g}. "
              f"The one-sided 95% family failure bound is {s['safety']['upper_95']:.2%}.",
              "Relinquish the demand-coupling superiority claim." if s["demand_coupling_claim_relinquished"]
              else "The positive contrast concerns only these development families.",
              "", "Separation for equality-lifted forks applies only to the lifted conclusion.",
              "", "Equality-lifted forks include " + ", ".join(s["fork_scope"]["equality_lifted"]) + ".",
              "", "Direct forks include " + ", ".join(s["fork_scope"]["direct"]) + "."]
    return "\n".join(lines) + "\n"


_MANIFEST = "evidence_manifest.json"
_METRICS = "m2b_live_metrics.json"
_REPORT = "m2b_live_summary_report.md"


def _archive(campaign, summary):
    metrics = dict(campaign=campaign, summary=summary)
    report = render_m2b_live_markdown_report(summary).encode()
    manifest = dict(stage=campaign["stage"], pause_gate_passed=summary.get("pause_gate_passed"),
                    **{key: campaign[key] for key in _PINS}, rows_sha256=digest(campaign["rows"]),
                    sha256={_METRICS: digest(metrics), _REPORT: _sha(report)})
    return dict(**metrics, manifest=manifest, manifest_sha256=digest(manifest))


def write_live_archive(output_dir, campaign, summary):
    """Write once. The last durable publication is the pause or analysis manifest."""
    output = _output(output_dir)
    _mkdir(output)
    archive = _archive(campaign, summary)
    _persist(output / _METRICS, _bytes(dict(campaign=campaign, summary=summary)))
    _persist(output / _REPORT, render_m2b_live_markdown_report(summary).encode())
    _persist(output / _MANIFEST, _bytes(archive["manifest"]))
    return archive


def _verified(archive):
    try:
        campaign = archive["campaign"]
        summary = summarize_m2b_live_campaign(campaign, stage=campaign["stage"])
        _require(summary.get("pause_gate_passed") is not False, "Smoke inspection failed")
        _require(digest(archive) == digest(_archive(campaign, summary)), "Archive manifest mismatch")
        return campaign
    except (TypeError, KeyError, AttributeError) as error:
        raise ValueError("Incomplete archive") from error


def _verify_stage_storage(directory, campaign):
    """A missing journal, mirror, timing file or root cannot shrink the replay."""
    stage = campaign["stage"]
    if not campaign["local_stub"]:
        _stage_blocks(campaign, tuple(STAGE_FAMILIES) if stage == _FULL else (stage,))
    if stage == _FULL:
        # The merged directory contains no local stage journals or stub transport.
        return
    if campaign["local_stub"]:
        _verify_ledger_copies(directory / "transport", campaign["ledger"])
    for row in campaign["rows"]:
        cell = directory / "journals" / row["family_id"] / row["arm"]
        for copy in ("primary", "mirror"):
            root = cell / copy
            _require(root.resolve() == root and digest(engine._files(root)) == row["journal_sha256"],
                     "Missing or changed transaction journal")


def read_live_archive(directory):
    directory = Path(directory).absolute()
    manifest = _file(directory / _MANIFEST).read_bytes()
    pins = _loads(manifest)
    metrics = _loads(_pinned(directory / _METRICS, pins["sha256"][_METRICS]))
    _pinned(directory / _REPORT, pins["sha256"][_REPORT])
    archive = dict(**metrics, manifest=pins, manifest_sha256=_sha(manifest))
    _verified(archive)
    _verify_stage_storage(directory, archive["campaign"])
    return archive


def merge_smoke_and_remaining_campaigns(smoke_archive, remaining_archive, *,
                                        expected_smoke_manifest_sha256=None, expected_remaining_grant_sha256=None):
    _offline()
    smoke, remaining = _verified(smoke_archive), _verified(remaining_archive)
    _require(smoke["stage"] == _SMOKE and remaining["stage"] == _REMAINING
             and smoke_archive["summary"]["pause_gate_passed"] is True
             and all(type(smoke[k]) is type(remaining[k]) and smoke[k] == remaining[k]
                     for k in (*_PINS, "host", "parity_rows")), "Stage mismatch")
    first = remaining["ledger"][0]
    grant = _replay_grant(remaining, _REMAINING, first)
    _require(grant["smoke_pause_audit_sha256"] == smoke_archive["manifest_sha256"],
             "Smoke manifest differs from continuation grant")
    if expected_smoke_manifest_sha256 is not None:
        _require(smoke_archive["manifest_sha256"] == expected_smoke_manifest_sha256,
                 "Unexpected smoke manifest SHA-256")
    if expected_remaining_grant_sha256 is not None:
        _require(first["run_id"] == expected_remaining_grant_sha256, "Unexpected remaining grant SHA-256")
    merged = dict(smoke, stage=_FULL, rows=smoke["rows"] + remaining["rows"],
                  ledger=smoke["ledger"] + remaining["ledger"],
                  smoke_manifest_sha256=smoke_archive["manifest_sha256"],
                  smoke_rows_sha256=smoke_archive["manifest"]["rows_sha256"])
    for field in ("limits", "audits", "wire_audits"):
        merged[field] = {**smoke[field], **remaining[field]}
    summarize_m2b_live_campaign(merged)
    return merged


if __name__ == "__main__":
    _require(sys.argv[1:] == ["--zero-live-worker"], "Expected --zero-live-worker")
    _worker()
