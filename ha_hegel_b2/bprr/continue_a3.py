"""Finish the 58 untouched Stage A cells after unanswered calls 53, 130 and 147.

All three historical journals stay read-only. The new chain starts at count
147 and its own protocol digest. Only a saved response or a classified
transport loss can close a debit. Never retry an unanswered dispatch.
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
from . import client, continue_a as cont1, continue_a2 as cont2, metrics, panels, runner
from .continue_a2 import (
    ClassifiedTransientTransportError, _allowed_error, _check_routed_account,
    _match_turn, _replay_cell, _validate_cli_pin,
)

PARENT_DIR = cont1.PARENT_DIR
CONT1_DIR = cont2.CONT1_DIR
CONT2_DIR = cont2.CONT2_DIR
CONT3_DIR = runner._LIVE_ROOT / "stage_a_proofnet32_cont3"
CONT2_REGISTRY_PATH = cont2.CONT2_REGISTRY_PATH
CONT3_REGISTRY_PATH = runner._LIVE_ACCOUNT_DIR / "live_cont3_registry.json"
CONT2_SNAPSHOT_SHA256 = "a189b1a3a5ee82ddf0670580018ff43c1066efa1e3adb22569f81b2fd7126a25"
CONT2_PROTOCOL_SHA256 = "5e0d627d41994d77509bd1c8115777855a78c5f260b345c2334b091b43f1ce64"
CONT2_CURSOR_SHA256 = "38873d962591a071ec67f754481d0c82bf20f46188d0904fd092cfa54946873d"
CONT2_NEW_DISPATCHED = 17
CONT2_NEW_COMMITTED = 16
CARRIED_COMMITTED = 144
CARRIED_DISPATCHED = 147
STAGE_A_TOTAL_BUDGET = 512
MAX_NEW_CALLS = STAGE_A_TOTAL_BUDGET - CARRIED_DISPATCHED
QUARANTINED_CONT2_JOB = ("018-10.json", "exercise_4_8b", "10")
MAX_CONSECUTIVE_TRANSPORT_FAULTS = 2
MAX_NEW_QUARANTINED_CELLS = 4

_TRANSIENT = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:http(?:/\d(?:\.\d)?)?\s+|status(?:[\s_-]*code)?[\s:=]+)(?:500|502|503|504)(?!\s*ms\b)|"
    r"server[\s_-]*error|bad gateway|service unavailable|gateway timeout|internal server error|overloaded|"
    r"stream disconnected|stream closed|response stream|connection reset|connection closed|"
    r"connection refused|econnreset|broken pipe|unexpected eof|eof occurred|tls handshake|"
    r"error sending request|error decoding response|operation timed out|request timed out|"
    r"network error|dns error|reconnecting"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)


def _stdout_events(stdout):
    """Keep unparsed lines for the fatal scan. Only JSON objects can be CLI events."""
    for line in stdout.split("\n"):
        try:
            obj = json.loads(line)
        except ValueError:
            obj = None
        yield line, obj if isinstance(obj, dict) else {}


def _jsonl_error_texts(stdout):
    texts = []
    for _, event in _stdout_events(stdout):
        if event.get("type") in ("error", "turn.failed"):
            cont2._extract_json_strings(event, texts)
    return texts


def _has_fatal(stdout, stderr):
    if cont2._FATAL.search(cont2._decoded_text(stderr)):
        return True
    for line, event in _stdout_events(stdout):
        item = event.get("item")
        if (event.get("type") in ("item.started", "item.updated", "item.completed")
                and isinstance(item, dict) and item.get("type") in ("reasoning", "agent_message")):
            continue
        if cont2._FATAL.search(cont2._decoded_text(line)):
            return True
    return False


def _diagnostic(stderr, stdout, route_matches, jsonl_errors):
    post_route = ""
    if len(route_matches) == 1:
        nl = stderr.find("\n", route_matches[0].end())
        if nl != -1:
            post_route = stderr[nl + 1:]
    err = cont2._tail(post_route if len(route_matches) == 1 else stderr)
    out = cont2._tail(" | ".join(jsonl_errors) if jsonl_errors else stdout)
    if not (err or out):
        return post_route, cont2._tail(stderr)
    # Keep both labels and both tails even when either stream alone exceeds the cap.
    space = 400 - len("stderr= ; stdout=")
    err = err[-max(space // 2, space - len(out)):]
    out = out[-(space - len(err)):]
    return post_route, f"stderr={err} ; stdout={out}"


def _raise_exit_error(returncode, stdout, stderr, *, allowed_accounts):
    if (not isinstance(allowed_accounts, (set, frozenset)) or not allowed_accounts
            or not all(cont2._valid_account(alias) for alias in allowed_accounts)):
        raise ValueError("Expected a non-empty set of valid account aliases")
    route_matches = list(client.cli._ROUTE.finditer(stderr))
    jsonl_errors = _jsonl_error_texts(stdout)
    post_route, diag = _diagnostic(stderr, stdout, route_matches, jsonl_errors)
    if not route_matches and "sufficient free headroom" in stderr:
        raise RuntimeError(f"Router declined for insufficient free headroom: {diag}")
    if (len(route_matches) == 1 and route_matches[0].group(1) in allowed_accounts
            and not _has_fatal(stdout, stderr)):
        transient_source = "\n".join(p for p in (post_route, *jsonl_errors) if p)
        if _TRANSIENT.search(transient_source) and diag and not cont2._FATAL.search(diag):
            raise ClassifiedTransientTransportError(f"{cont2._TRANSIENT_PREFIX}{returncode}): {diag}")
    raise RuntimeError(f"Routed Codex CLI exited with status {returncode}: {diag}")


def _classified_live_response(prompt: str, *, model: str = client.AB_MODEL,
                              effort: str = client.AB_EFFORT,
                              timeout: float = client.TIMEOUT) -> tuple[client.LLMResponse, str]:
    """Let the host router choose a configured account and report the confirmed alias."""
    client.check_binding(model, effort)
    if timeout != client.TIMEOUT:
        raise ValueError("BPRR requires a 3600-second timeout")
    cont2._static_gate()
    catalog = client.cli._checked_catalog(effort, model)
    allowed_accounts = cont2._known_accounts()

    with TemporaryDirectory(prefix="ha-hegel-bprr-turn-") as directory:
        root = Path(directory)
        work = root / "work"
        work.mkdir()
        env = {key: os.environ[key] for key in client.cli._PROXY_KEYS if key in os.environ}
        env.update(cont2.CONT2_ROUTE, HOME=str(client.cli._HOST_HOME), PATH=client.cli._PATH, LANG="C.UTF-8",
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
                        partial_out = cont2._decode_stream(exc.output)
                        partial_err = cont2._decode_stream(exc.stderr)
                        partial_routes = client.cli._ROUTE.findall(partial_err)
                        if partial_routes and (len(partial_routes) != 1 or partial_routes[0] not in allowed_accounts):
                            raise RuntimeError(
                                f"Codex CLI timed out with contradictory routing: {cont2._tail(partial_err)}"
                            ) from None
                        if _has_fatal(partial_out, partial_err):
                            _, diag = _diagnostic(partial_err, partial_out,
                                                  list(client.cli._ROUTE.finditer(partial_err)),
                                                  _jsonl_error_texts(partial_out))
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
            raise RuntimeError(f"Codex CLI did not confirm routing to a configured account: {cont2._tail(stderr)}")
        message, usage = client.parse_cli_jsonl(stdout, last.read_bytes().decode("utf-8"))
    return client.LLMResponse(message, usage, elapsed), routes[0]


def _check_cont2_registry():
    path = CONT2_REGISTRY_PATH
    cont1._regular(path)
    if path.absolute() != path.resolve():
        raise ValueError("Unexpected second continuation registry alias")
    stored = runner._read(path)
    proto = runner._read(CONT2_DIR / "protocol.json")
    expected = dict(out_dir=str(CONT2_DIR.resolve()), approved_commit=proto["approved_commit"],
                    protocol_sha256=CONT2_PROTOCOL_SHA256, status="in_progress",
                    carried_dispatched=cont2.CARRIED_DISPATCHED, max_new_calls=cont2.MAX_NEW_CALLS,
                    new_dispatched_calls=CONT2_NEW_DISPATCHED, new_committed_calls=CONT2_NEW_COMMITTED,
                    new_quarantined_calls=0, cursor_sha256=CONT2_CURSOR_SHA256)
    if cp.digest(stored) != cp.digest(expected):
        raise ValueError("Second continuation registry differs from frozen progress")


def _verify_cont2(directory, rows=None):
    """Replay seven complete cells and the three committed turns before dispatch 147."""
    if not directory.is_dir() or directory.absolute() != directory.resolve():
        raise ValueError("Missing or aliased second continuation directory")
    digests = {}
    for path in directory.iterdir():
        cont1._regular(path)
        if path.name != "run.lock":
            digests[path.name] = sha256(path.read_bytes()).hexdigest()
    if len(digests) != 11 or cp.digest(digests) != CONT2_SNAPSHOT_SHA256:
        raise ValueError("Frozen second continuation snapshot changed")

    proto = runner._read(directory / "protocol.json")
    stable = {k: v for k, v in proto.items() if k not in ("index_prep_sec", "protocol_sha256")}
    if not cp.digest(stable) == proto["protocol_sha256"] == CONT2_PROTOCOL_SHA256:
        raise ValueError("Frozen second continuation protocol changed")
    metrics.duration(proto["index_prep_sec"])
    for name, expected in proto["code"].items():
        path = runner._HERE.parent / name
        cont1._regular(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen code drift: {name}")

    rows = panels.load_panel("a") if rows is None else rows
    jobs = cont1._jobs(directory, rows)
    expected = dict(stage="a", mode="live", arms=list(panels.ARMS), turns=metrics.TURNS,
                    rows_sha256=cp.digest(rows), parent_protocol_sha256=cont1.PARENT_PROTOCOL_SHA256,
                    parent_snapshot_sha256=cont1.PARENT_SNAPSHOT_SHA256,
                    cont1_protocol_sha256=cont2.CONT1_PROTOCOL_SHA256,
                    cont1_snapshot_sha256=cont2.CONT1_SNAPSHOT_SHA256,
                    cont1_cursor_sha256=cont2.CONT1_CURSOR_SHA256,
                    carried_dispatched=cont2.CARRIED_DISPATCHED, carried_committed=cont2.CARRIED_COMMITTED,
                    max_new_calls=cont2.MAX_NEW_CALLS, max_calls=STAGE_A_TOTAL_BUDGET)
    if (cp.digest({k: proto.get(k) for k in expected}) != cp.digest(expected)
            or not {"bprr/continue_a.py", "bprr/continue_a2.py"} <= proto["code"].keys()
            or len(jobs) != 128 or [p.name for p, _, _ in jobs[70:72]] != ["018-11.json", "018-01.json"]):
        raise ValueError("Unexpected second continuation design or ancestry")

    chain = cont2._Chain(dict(count=cont2.CARRIED_DISPATCHED, sha256=CONT2_PROTOCOL_SHA256))
    records = [cont2._replay_cell(*job, proto, chain) for job in jobs[62:69]]
    path, row, arm = jobs[69]
    fragment = cont2._replay_cell(path, row, arm, proto, chain)
    attempts = fragment["attempts"]
    cursor = runner._read(directory / "cursor.json")
    expected_head = dict(count=CARRIED_DISPATCHED - 1, sha256=CONT2_CURSOR_SHA256)
    if (chain.quarantines or any(not metrics.finished(r["attempts"]) for r in records)
            or (path.name, row["id"], arm) != QUARANTINED_CONT2_JOB
            or "status" in fragment or "quarantine" in fragment
            or len(attempts) != 3 or metrics.finished(attempts)
            or not cp.digest(cursor) == cp.digest(chain.head) == cp.digest(expected_head)):
        raise ValueError("Unexpected second continuation cursor, cell or fragment")
    pending = runner._read(directory / "pending.json")
    key = runner._key(row, arm, attempts, proto, chain.head)[1]
    if key["turn"] != 4 or key["ordinal"] != CARRIED_DISPATCHED or cp.digest(pending) != cp.digest(key):
        raise ValueError("Expected exactly the unanswered dispatch at ordinal 147")
    return proto, records, fragment, pending


def _protocol(parent, mode, approved_commit):
    if (CARRIED_COMMITTED != cont2.CARRIED_COMMITTED + CONT2_NEW_COMMITTED
            or CARRIED_DISPATCHED != cont2.CARRIED_DISPATCHED + CONT2_NEW_DISPATCHED
            or MAX_NEW_CALLS + CARRIED_DISPATCHED != STAGE_A_TOTAL_BUDGET
            or STAGE_A_TOTAL_BUDGET != cont2.STAGE_A_TOTAL_BUDGET
            or 58 * metrics.TURNS > MAX_NEW_CALLS):
        raise ValueError("Stage A continuation budget mismatch")
    # Reuse the complete operator-router preflight and the frozen runtime comparison.
    config = cont2._protocol(parent, mode, approved_commit)
    del config["protocol_sha256"]
    config["code"]["bprr/continue_a3.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    config.update(cont2_protocol_sha256=CONT2_PROTOCOL_SHA256, cont2_snapshot_sha256=CONT2_SNAPSHOT_SHA256,
                  cont2_cursor_sha256=CONT2_CURSOR_SHA256, quarantined_cont2_job=list(QUARANTINED_CONT2_JOB),
                  carried_committed=CARRIED_COMMITTED, carried_dispatched=CARRIED_DISPATCHED,
                  max_new_calls=MAX_NEW_CALLS, max_new_quarantined_cells=MAX_NEW_QUARANTINED_CELLS,
                  max_consecutive_transport_faults=MAX_CONSECUTIVE_TRANSPORT_FAULTS)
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
    path = CONT3_REGISTRY_PATH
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
        cp.save(CONT3_REGISTRY_PATH, entry)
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
        cp.save(CONT3_REGISTRY_PATH, entry)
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


def _execute(directory, config, rows, parent_audit, cont1_audit, cont2_audit):
    jobs = cont1._jobs(directory, rows)[70:]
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
                cp.save(CONT3_REGISTRY_PATH, entry)
            chain.check_breaker()
            active = None
        records.append(record)

    parent, earlier, parent_pending = parent_audit
    first, continued, first_fragment, cont1_pending = cont1_audit
    second, continued2, second_fragment, cont2_pending = cont2_audit
    report = summarize_continued3(
        earlier, continued, continued2, records, parent_pending=parent_pending,
        cont1_fragment=first_fragment, cont1_pending=cont1_pending,
        cont2_fragment=second_fragment, cont2_pending=cont2_pending,
        new_dispatched_calls=entry["new_dispatched_calls"], mode=config["mode"],
        parent_index_prep_sec=parent["index_prep_sec"], cont1_index_prep_sec=first["index_prep_sec"],
        cont2_index_prep_sec=second["index_prep_sec"], cont3_index_prep_sec=prep)
    report.update(protocol_sha256=config["protocol_sha256"], mode=config["mode"])
    for source in ("parent", "cont1", "cont2"):
        for suffix in ("protocol_sha256", "snapshot_sha256"):
            key = f"{source}_{suffix}"
            report[key] = config[key]
    summary = directory / "summary.json"
    if summary.exists():
        if cp.digest(json.loads(summary.read_text())) != cp.digest(report):
            raise ValueError("Changed continuation summary")
    else:
        cp.write_json(summary, report)
    if live:
        entry["status"] = "completed"
        cp.save(CONT3_REGISTRY_PATH, entry)
    return report


def _routed_accounts(records, segment, mode):
    counts = Counter()
    for record in records:
        for attempt in record["attempts"]:
            try:
                _check_routed_account(attempt, mode)
            except ValueError as exc:
                raise ValueError(f"Inconsistent routed_account metadata in {segment}") from exc
            if mode == "live":
                counts[attempt["routed_account"]] += 1
    return counts


def summarize_continued3(parent_records, cont1_records, cont2_records, cont3_records, *, parent_pending,
                         cont1_fragment, cont1_pending, cont2_fragment, cont2_pending, new_dispatched_calls,
                         parent_index_prep_sec, cont1_index_prep_sec, cont2_index_prep_sec,
                         cont3_index_prep_sec, mode="live"):
    """Conserve every ordinal. Only completed cells enter observed or paired scores."""
    panel = panels.load_panel("a")
    ids = [r["id"] for r in panel]
    jobs = cont1._jobs(Path("."), panel)
    if (mode not in ("live", "mock") or len(ids) != 32 or len(parent_records) != 30
            or len(cont1_records) != 30 or len(cont2_records) != 7 or len(cont3_records) != 58):
        raise ValueError("Expected three frozen Stage A prefixes and 58 new cells")

    # Cont2 was live even for an offline simulation of cont3. There is no
    # combined account total for a mixture of live and simulated requests.
    second = _routed_accounts([*cont2_records, cont2_fragment], "cont2", "live")
    third = _routed_accounts(cont3_records, "cont3", mode)
    accounts = Counter()
    if mode == "live":
        accounts[client.ACCOUNT] = cont2.CARRIED_COMMITTED
        accounts.update(second)
        accounts.update(third)

    records = [*parent_records, None, *cont1_records, cont1_fragment,
               *cont2_records, cont2_fragment, *cont3_records]
    carried = {
        30: ("parent", cont1.QUARANTINED_PARENT_JOB, parent_pending, cont1.CARRIED_DISPATCHED, 0),
        61: ("cont1", cont2.QUARANTINED_CONT1_JOB, cont1_pending, cont2.CARRIED_DISPATCHED, 1),
        69: ("cont2", QUARANTINED_CONT2_JOB, cont2_pending, CARRIED_DISPATCHED, 3),
    }
    observed, gaps = [], []
    ordinal = 0
    for j, (job, record) in enumerate(zip(jobs, records, strict=True)):
        path, row, arm = job
        identity = dict(theorem_id=row["id"], arm=arm)
        if j == 30:
            seq = []
        else:
            runner._match(record, identity)
            seq = record["attempts"]
        for turn, attempt in enumerate(seq, 1):
            ordinal += 1
            _match_turn(attempt, dict(identity, turn=turn, ordinal=ordinal))

        if j in carried:
            source, expected, pending, lost_ordinal, fragments = carried[j]
            ordinal += 1
            if (ordinal != lost_ordinal or len(seq) != fragments
                    or record is not None and ("status" in record or "quarantine" in record)
                    or any(metrics.finished(seq[:i]) for i in range(1, len(seq) + 1))):
                raise ValueError(f"Unexpected {source} gap ordinal or fragment")
            gaps.append(cont2._carried_gap(source, job, expected, pending, ordinal, fragments))
        elif record.get("status") == cont1._FAULT:
            fault = record["quarantine"]
            ordinal += 1
            if (j < 70 or metrics.finished(seq) or not _allowed_error(fault.get("error"))
                    or type(fault.get("debited_calls")) is not int or fault["debited_calls"] != 1):
                raise ValueError("Invalid fragment in quarantine")
            _match_turn(fault, dict(turn=len(seq) + 1, ordinal=ordinal))
            gaps.append(dict(source="cont3", file=path.name, **identity,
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
            or lost > len(carried) + MAX_NEW_QUARANTINED_CELLS
            or sum(second.values()) != CONT2_NEW_COMMITTED
            or mode == "live" and sum(accounts.values()) != completed_calls + fragments):
        raise ValueError("Unaccounted Stage A calls or budget exceeded")
    prep = fsum(metrics.duration(s) for s in (parent_index_prep_sec, cont1_index_prep_sec,
                                              cont2_index_prep_sec, cont3_index_prep_sec))
    accounting = dict(completed_calls=completed_calls, fragment_calls=fragments,
                      lost_pending_calls=lost, total_dispatched_calls=total,
                      carried_dispatched=CARRIED_DISPATCHED, new_dispatched_calls=new_dispatched_calls,
                      cont2_routed_accounts=dict(sorted(second.items())),
                      cont3_routed_accounts=dict(sorted(third.items())),
                      total_routed_accounts=dict(sorted(accounts.items())),
                      parent_index_prep_sec=parent_index_prep_sec, cont1_index_prep_sec=cont1_index_prep_sec,
                      cont2_index_prep_sec=cont2_index_prep_sec, cont3_index_prep_sec=cont3_index_prep_sec,
                      total_index_prep_sec=prep, uninterrupted_timing=False,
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


def run(out_dir, *, mode="mock", approved_commit=None, parent_dir=None, cont1_dir=None, cont2_dir=None):
    """Run or resume jobs[70:] in a dedicated journal under both live account locks."""
    directory = Path(out_dir)
    parent = PARENT_DIR if parent_dir is None else Path(parent_dir)
    first = CONT1_DIR if cont1_dir is None else Path(cont1_dir)
    second = CONT2_DIR if cont2_dir is None else Path(cont2_dir)
    live = mode == "live"
    if mode not in ("live", "mock"):
        raise ValueError("Unknown continuation mode")
    if live:
        for path, canonical in ((parent, PARENT_DIR), (first, CONT1_DIR),
                                (second, CONT2_DIR), (directory, CONT3_DIR)):
            if not path.absolute() == path.resolve() == canonical.resolve() == canonical.absolute():
                raise ValueError("Expected the canonical unaliased live directories")
    protected = (parent, first, second, PARENT_DIR, CONT1_DIR, CONT2_DIR,
                 runner.live_stage_dir("b_diag"), runner._LIVE_ACCOUNT_DIR)
    if not live:
        protected += (CONT3_DIR,)
    output = directory.resolve()
    if (directory.absolute() != output
            or any(output.is_relative_to(p.resolve()) for p in protected)):
        raise ValueError("Refusing an aliased or protected output directory")

    with ExitStack() as locks:
        if live:
            locks.enter_context(runner._live_account_lock("zl701465"))
            locks.enter_context(runner._live_account_lock(cont2.ROUTING_POLICY))
            locks.enter_context(cont1._readonly_parent_lock(parent))
            locks.enter_context(cont1._readonly_parent_lock(first))
            locks.enter_context(cont1._readonly_parent_lock(second))
        locks.enter_context(runner._locked(directory))
        if live:
            cont1._check_parent_registry()
            cont2._check_cont1_registry()
            _check_cont2_registry()
        rows = panels.load_panel("a")
        parent_audit = cont1._verify_parent(parent, rows)
        cont1_audit = cont2._verify_cont1(first, rows)
        cont2_audit = _verify_cont2(second, rows)
        config = _protocol(parent_audit[0], mode, approved_commit)
        return _execute(directory, config, rows, parent_audit, cont1_audit, cont2_audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--approved-commit")
    parser.add_argument("--parent-dir", type=Path, default=PARENT_DIR)
    parser.add_argument("--cont1-dir", type=Path, default=CONT1_DIR)
    parser.add_argument("--cont2-dir", type=Path, default=CONT2_DIR)
    args = parser.parse_args()
    if args.mode == "live" and not args.approved_commit:
        parser.error("--approved-commit is required in live mode")
    report = run(**vars(args))
    print(json.dumps({k: v for k, v in report.items() if k != "complete_paired"}, indent=2))


if __name__ == "__main__":
    main()
