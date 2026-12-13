"""Finish the untouched Stage A cells after the lost dispatch at ordinal 53.

The continuation hash chain starts at its own protocol digest with count 53.
Every response and every transport quarantine advances that cumulative count.
The separate host registry counts only new calls. Committed turns include
fragments, and quarantined calls count only the unanswered turns.
"""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import fcntl
from hashlib import sha256
from itertools import product
import json
from math import fsum
import os
from pathlib import Path
import re
import stat

from .. import checkpoint as cp, lean_preflight
from . import client, metrics, panels, runner

PARENT_DIR = runner._LIVE_ROOT / "stage_a_proofnet32"
CONT_DIR = runner._LIVE_ROOT / "stage_a_proofnet32_cont1"
CONT_REGISTRY_PATH = runner._LIVE_ACCOUNT_DIR / "live_cont_registry.json"
PARENT_SNAPSHOT_SHA256 = "ff6dcbc3822b50039bba6407a4aa97e7a58846012086950ce1553cbc85672b05"
PARENT_PROTOCOL_SHA256 = "36b3fafc433a7b4c1782708908a115f378ed5007c7fc15e68c637df2f02b3705"
CARRIED_COMMITTED = 52
CARRIED_DISPATCHED = 53
STAGE_A_TOTAL_BUDGET = 512
MAX_NEW_CALLS = STAGE_A_TOTAL_BUDGET - CARRIED_DISPATCHED
QUARANTINED_PARENT_JOB = ("008-01.json", "exercise_18_4", "01")
MAX_CONSECUTIVE_TRANSPORT_FAULTS = 2
MAX_NEW_QUARANTINED_CELLS = 4

_FAULT = "quarantined_transport_fault"
_FATAL = ("insufficient free headroom", "unavailable", "did not confirm routing")


def _regular(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Missing file or unexpected alias: {path.name}")


@contextmanager
def _readonly_parent_lock(directory):
    if not directory.is_dir() or directory.absolute() != directory.resolve():
        raise ValueError("Missing or aliased parent directory")
    path = directory / "run.lock"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ValueError("Missing or aliased parent run.lock") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Unexpected parent run.lock or alias")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for entry in directory.iterdir():
            _regular(entry)
        yield
    finally:
        os.close(fd)


def _jobs(directory, rows):
    return [(directory / f"{i:03d}-{arm}.json", row, arm)
            for i, row in enumerate(rows, 1) for arm in row["order"]]


def _check_parent_registry():
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    _regular(path)
    registry = runner._read(path)
    a, b = registry.get("a"), registry.get("b_diag")
    expected = dict(out_dir=str(PARENT_DIR.resolve()), protocol_sha256=PARENT_PROTOCOL_SHA256,
                    max_calls=STAGE_A_TOTAL_BUDGET, status="in_progress",
                    dispatched_calls=CARRIED_DISPATCHED, committed_calls=CARRIED_COMMITTED)
    if (not isinstance(a, dict) or not isinstance(b, dict)
            or cp.digest({k: a.get(k) for k in expected}) != cp.digest(expected)
            or b.get("status") != "completed" or type(b.get("dispatched_calls")) is not int
            or type(b.get("committed_calls")) is not int
            or not 0 <= b["dispatched_calls"] == b["committed_calls"] <= 96):
        raise ValueError("Live registry differs from the frozen Stage A/B progress")


def _fault(key, error):
    return dict(turn=key["turn"], ordinal=key["ordinal"], prompt_sha256=key["prompt_sha256"],
                error=error[:500], debited_calls=1)


@dataclass
class _Chain:
    head: dict
    previous: dict | None = None
    last_pending: dict | None = None
    quarantines: int = 0
    consecutive: int = 0

    def advance(self, pending, fault=None):
        # A fault consumes the bare pending key. Chain its reason as well as
        # the original key, including the previous digest and prompt.
        self.previous, self.last_pending = self.head, pending
        if fault is None:
            self.head = runner._next(pending)
            self.consecutive = 0
        else:
            self.head = runner._next(dict(pending, quarantine=fault))
            self.quarantines += 1
            self.consecutive += 1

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


def _replay_cell(path, row, arm, config, chain):
    """Validate a trajectory or fragment without passing a writable journal to Lean."""
    record = runner._read(path)
    runner._match(record, dict(theorem_id=row["id"], arm=arm,
                               protocol_sha256=config["protocol_sha256"]))
    prior = []
    for attempt in record["attempts"]:
        if metrics.finished(prior) or "verification_in_progress" in attempt:
            raise ValueError("Unexpected or interrupted attempt")
        runner._match(attempt, runner._key(row, arm, prior, config, chain.head)[1])
        runner._phases(config, row, arm, prior, attempt)
        prior.append(attempt)
        chain.advance(attempt)
    if record.get("status") == _FAULT:
        key = runner._key(row, arm, prior, config, chain.head)[1]
        fault = record.get("quarantine", {})
        error = fault.get("error")
        if (metrics.finished(prior) or not isinstance(error, str)
                or any(s in error for s in _FATAL)
                or cp.digest(fault) != cp.digest(_fault(key, error))):
            raise ValueError("Invalid transport quarantine receipt")
        chain.advance(key, fault)
    elif not prior or "status" in record or "quarantine" in record:
        raise ValueError("Invalid cell receipt")
    return record


def _verify_parent(directory, rows=None):
    """Pure, read-only snapshot and receipt audit, also usable without the live locks."""
    if not directory.is_dir() or directory.absolute() != directory.resolve():
        raise ValueError("Missing or aliased parent directory")
    digests = {}
    for path in directory.iterdir():
        _regular(path)
        if path.name != "run.lock":
            digests[path.name] = sha256(path.read_bytes()).hexdigest()
    if cp.digest(digests) != PARENT_SNAPSHOT_SHA256:
        raise ValueError("Frozen Stage A snapshot changed")

    proto = runner._read(directory / "protocol.json")
    stable = {k: v for k, v in proto.items() if k not in ("index_prep_sec", "protocol_sha256")}
    if not cp.digest(stable) == proto["protocol_sha256"] == PARENT_PROTOCOL_SHA256:
        raise ValueError("Frozen Stage A protocol changed")
    metrics.duration(proto["index_prep_sec"])
    for name, expected in proto["code"].items():
        path = runner._HERE.parent / name
        _regular(path)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen code drift: {name}")

    rows = panels.load_panel("a") if rows is None else rows
    jobs = _jobs(directory, rows)
    if (proto["stage"] != "a" or proto["mode"] != "live" or proto["arms"] != list(panels.ARMS)
            or proto["turns"] != metrics.TURNS or proto["max_calls"] != STAGE_A_TOTAL_BUDGET
            or proto["rows_sha256"] != cp.digest(rows) or len(rows) != 32 or len(jobs) != 128
            or len({r["id"] for r in rows}) != 32
            or any(set(r["order"]) != set(panels.ARMS) for r in rows)
            or jobs[31][0].name != "008-10.json"):
        raise ValueError("Unexpected Stage A design or budget")
    chain = _Chain(dict(count=0, sha256=PARENT_PROTOCOL_SHA256))
    records = [_replay_cell(*job, proto, chain) for job in jobs[:30]]
    if (chain.quarantines or any(not metrics.finished(r["attempts"]) for r in records)
            or chain.head["count"] != CARRIED_COMMITTED
            or runner._read(directory / "cursor.json") != chain.head):
        raise ValueError("Unexpected parent cursor or incomplete cell")
    path, row, arm = jobs[30]
    pending = runner._read(directory / "pending.json")
    key = runner._key(row, arm, [], proto, chain.head)[1]
    if ((path.name, row["id"], arm) != QUARANTINED_PARENT_JOB or key["turn"] != 1
            or key["ordinal"] != CARRIED_DISPATCHED or cp.digest(pending) != cp.digest(key)):
        raise ValueError("Expected exactly the unanswered parent dispatch at ordinal 53")
    return proto, records, pending


def _protocol(parent, mode, approved_commit):
    client.check_binding(parent["model"], parent["effort"])
    if (MAX_NEW_CALLS + CARRIED_DISPATCHED != STAGE_A_TOTAL_BUDGET
            or STAGE_A_TOTAL_BUDGET != runner._LIVE_MAX_CALLS["a"]):
        raise ValueError("Stage A continuation budget mismatch")
    config = dict(schema=1, stage="a", mode=mode, arms=list(panels.ARMS), turns=metrics.TURNS,
                  model=parent["model"], effort=parent["effort"], timeout=client.TIMEOUT,
                  route=client.ROUTE, panel_sha256=parent["panel_sha256"],
                  rows_sha256=parent["rows_sha256"], parent_protocol_sha256=PARENT_PROTOCOL_SHA256,
                  parent_snapshot_sha256=PARENT_SNAPSHOT_SHA256,
                  code={**parent["code"], "bprr/continue_a.py": sha256(Path(__file__).read_bytes()).hexdigest()},
                  carried_committed=CARRIED_COMMITTED, carried_dispatched=CARRIED_DISPATCHED,
                  quarantined_parent_job=list(QUARANTINED_PARENT_JOB), max_new_calls=MAX_NEW_CALLS,
                  max_calls=STAGE_A_TOTAL_BUDGET, max_new_quarantined_cells=MAX_NEW_QUARANTINED_CELLS,
                  max_consecutive_transport_faults=MAX_CONSECUTIVE_TRANSPORT_FAULTS)
    if mode == "live":
        if (not isinstance(approved_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", approved_commit)
                or runner._git_clean_head() != approved_commit):
            raise ValueError("Live runs require the approved commit at HEAD")
        config.update(approved_commit=approved_commit, lean=lean_preflight.preflight(),
                      runtime=client.validate_cli_pin(parent["effort"], model=parent["model"]),
                      executables=runner.lean_box.runtime_digests())
        if any(cp.digest(config[k]) != cp.digest(parent[k])
               for k in ("lean", "runtime", "executables", "timeout", "route")):
            raise ValueError("Runtime differs from the frozen Stage A protocol")
    return dict(config, protocol_sha256=cp.digest(config))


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
    path = CONT_REGISTRY_PATH
    if not path.exists() and not path.is_symlink():
        if dispatched:
            raise ValueError("Missing continuation registry for existing work")
        return entry
    _regular(path)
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


def _closed(record):
    return record.get("status") == _FAULT or metrics.finished(record["attempts"])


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
            if _closed(record):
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
        if committed not in (chain.previous, chain.head):
            raise ValueError("Cursor mismatch at interrupted commit")
        active = None
    elif committed != chain.head:
        raise ValueError("Missing or changed receipt at committed cursor")
    if active is not None:
        if next_key is None or "response" not in active:
            raise ValueError("Interrupted pending request. Reconcile before continuing.")
        runner._match(active, next_key)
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
        cp.save(CONT_REGISTRY_PATH, entry)
    chain.check_breaker()
    # A quarantined repair arm is permanently closed, even with zero attempts.
    remaining = [job for job in jobs if job[0] not in saved or not _closed(saved[job[0]])]
    index_prep_sec = runner._prepare_index(directory, config, remaining, saved, index_prep_sec, fresh)
    return saved, active, chain, entry, index_prep_sec


def _dispatch(text, key, config, pending, entry):
    live = config["mode"] == "live"
    if live and runner._git_clean_head() != config["approved_commit"]:
        raise ValueError("Live runs require the approved commit at HEAD")
    new = entry["new_dispatched_calls"] + 1
    if (new > MAX_NEW_CALLS or CARRIED_DISPATCHED + new > STAGE_A_TOTAL_BUDGET
            or key["ordinal"] != CARRIED_DISPATCHED + new):
        raise ValueError("Invalid Stage A request ordinal or call budget exceeded")
    cp.save(pending, key)
    entry["new_dispatched_calls"] = new
    if live:
        cp.save(CONT_REGISTRY_PATH, entry)
    try:
        reply = runner._request(text, key["turn"], config)
    except (RuntimeError, TimeoutError) as exc:
        if any(s in str(exc) for s in _FATAL):
            raise
        return key, _fault(key, str(exc))
    active = dict(key, response=asdict(reply))
    cp.save(pending, active)
    return active, None


def _execute(directory, config, rows, parent, earlier, parent_pending):
    jobs = _jobs(directory, rows)[31:]
    saved, active, chain, entry, prep = _restore_cont(directory, config, jobs)
    pending = directory / "pending.json"
    live = config["mode"] == "live"
    records = []
    for path, row, arm in jobs:
        record = saved.get(path, dict(theorem_id=row["id"], arm=arm, attempts=[],
                                      protocol_sha256=config["protocol_sha256"]))
        seq = record["attempts"]
        while not _closed(record):
            text, key = runner._key(row, arm, seq, config, chain.head)
            fault = None
            if active is None:
                active, fault = _dispatch(text, key, config, pending, entry)
            runner._match(active, key)
            if fault is None:
                runner._phases(config, row, arm, seq, active, pending)
                seq.append(active)
            else:
                record.update(status=_FAULT, quarantine=fault)
            cp.save(path, record)
            chain.advance(active, fault)
            cp.save(directory / "cursor.json", chain.head)
            pending.unlink()
            entry.update(chain.progress())
            if live:
                cp.save(CONT_REGISTRY_PATH, entry)
            chain.check_breaker()
            active = None
        records.append(record)

    report = summarize_continued(earlier, records, parent_pending=parent_pending,
                                 new_dispatched_calls=entry["new_dispatched_calls"],
                                 parent_index_prep_sec=parent["index_prep_sec"], cont_index_prep_sec=prep)
    report.update(protocol_sha256=config["protocol_sha256"], mode=config["mode"],
                  parent_protocol_sha256=PARENT_PROTOCOL_SHA256,
                  parent_snapshot_sha256=PARENT_SNAPSHOT_SHA256)
    summary = directory / "summary.json"
    if summary.exists():
        if cp.digest(json.loads(summary.read_text())) != cp.digest(report):
            raise ValueError("Changed continuation summary")
    else:
        cp.write_json(summary, report)
    if live:
        entry["status"] = "completed"
        cp.save(CONT_REGISTRY_PATH, entry)
    return report


def _include(bounds, name, value):
    low, high = bounds.get(name, (value, value))
    bounds[name] = [min(low, value), max(high, value)]


def _feasible_gap_choices(gap, sibling_proved, sibling_refuted):
    arm = gap["arm"]
    if arm == "00":
        choices = [((0, 0), (0, 0))]
        if not sibling_refuted:
            choices.append(((1, 0), (0, 0)))
            if gap["fragment_calls"] < 2:
                choices.append(((1, 0), (1, 0)))
        return [(("00", o0), ("Stop-at-2", os2)) for o0, os2 in choices]
    outcomes = [(0, 0)]
    if not sibling_refuted:
        outcomes.append((1, 0))
    if arm[1] == "1" and not sibling_proved:
        outcomes.append((0, 1))
    return [((arm, o),) for o in outcomes]


def _sensitivity(rows, stop, gaps, ids):
    """Enumerate arm- and soundness-feasible endpoints only. Hypotheses never enter the cost ledger."""
    fields = ("proved", "certified_refuted")
    arms = (*panels.ARMS, "Stop-at-2")
    pairs = (("11", "10"), ("11", "00"), ("10", "00"), ("01", "00"), ("11", "Stop-at-2"))
    rates = {arm: {} for arm in arms}
    contrasts = {f"{x} vs {y}": {k: {} for k in fields} for x, y in pairs}
    outcomes = {(r["id"], r["arm"]): (r["proved"], r["certified_refuted"]) for r in (*rows, *stop)}
    proved_ids = {r["id"] for r in rows if r["proved"]}
    refuted_ids = {r["id"] for r in rows if r["certified_refuted"]}
    if proved_ids & refuted_ids:
        raise ValueError("Contradictory proved and certified_refuted verdicts on the same theorem")
    gap_choices = [
        (q["theorem_id"], _feasible_gap_choices(q, q["theorem_id"] in proved_ids,
                                                q["theorem_id"] in refuted_ids))
        for q in gaps
    ]
    scenarios = 0
    for assignment in product(*(choices for _, choices in gap_choices)):
        # Enforce theorem-level soundness jointly across multiple gaps on the same theorem.
        trial = dict(outcomes)
        consistent = True
        for (tid, _), entries in zip(gap_choices, assignment, strict=True):
            for arm, val in entries:
                trial[tid, arm] = val
        for tid in {t for t, _ in gap_choices}:
            t_proved = any(trial[tid, a][0] for a in panels.ARMS)
            t_refuted = any(trial[tid, a][1] for a in panels.ARMS)
            if t_proved and t_refuted:
                consistent = False
                break
        if not consistent:
            continue
        scenarios += 1
        for i, field in enumerate(fields):
            for arm in arms:
                count = sum(trial[t, arm][i] for t in ids)
                _include(rates[arm], field, count / len(ids))
            for x, y in pairs:
                delta = [trial[t, x][i] - trial[t, y][i] for t in ids]
                bounds = contrasts[f"{x} vs {y}"][field]
                _include(bounds, "wins", delta.count(1))
                _include(bounds, "losses", delta.count(-1))
                _include(bounds, "mean_delta", sum(delta) / len(ids))
    return dict(problems=len(ids), scenarios=scenarios, rates=rates, contrasts=contrasts)


def summarize_continued(parent_records, cont_records, *, parent_pending, new_dispatched_calls,
                        parent_index_prep_sec, cont_index_prep_sec):
    """Score verified receipts in frozen panel order. No hypotheses enter observed scores."""
    panel = panels.load_panel("a")
    ids = [r["id"] for r in panel]
    jobs = _jobs(Path("."), panel)
    if (len(parent_records) != 30 or len(cont_records) != 97 or len(ids) != 32
            or (jobs[30][0].name, parent_pending["theorem_id"], parent_pending["arm"])
            != QUARANTINED_PARENT_JOB or parent_pending["ordinal"] != CARRIED_DISPATCHED
            or parent_pending["turn"] != 1 or "response" in parent_pending):
        raise ValueError("Expected the frozen 30 completed cells, parent gap and 97 continuations")

    observed, gaps = [], []
    ordinal = 0
    records = [*parent_records, None, *cont_records]
    for j, ((path, row, arm), record) in enumerate(zip(jobs, records, strict=True)):
        if j == 30:
            ordinal += 1
            if ordinal != parent_pending["ordinal"]:
                raise ValueError("Unexpected parent gap ordinal")
            gaps.append(dict(source="parent", file=path.name, theorem_id=row["id"], arm=arm,
                             turn=1, ordinal=parent_pending["ordinal"], fragment_calls=0,
                             prompt_sha256=parent_pending["prompt_sha256"], lost_pending_calls=1))
            continue
        runner._match(record, dict(theorem_id=row["id"], arm=arm))
        for attempt in record["attempts"]:
            ordinal += 1
            if attempt["ordinal"] != ordinal:
                raise ValueError("Unexpected Stage A call ordinal")
        if record.get("status") == _FAULT:
            fault = record["quarantine"]
            ordinal += 1
            if (j < 30 or metrics.finished(record["attempts"]) or fault["debited_calls"] != 1
                    or fault["turn"] != len(record["attempts"]) + 1 or fault["ordinal"] != ordinal):
                raise ValueError("Invalid fragment in quarantine")
            gaps.append(dict(source="continuation", file=path.name, theorem_id=row["id"], arm=arm,
                             fragment_calls=len(record["attempts"]), lost_pending_calls=1, **fault))
        elif "status" in record or "quarantine" in record:
            raise ValueError("Invalid Stage A cell status")
        else:
            observed.append(record)

    completed_calls = sum(len(r["attempts"]) for r in observed)
    fragments = sum(q["fragment_calls"] for q in gaps)
    lost = sum(q["lost_pending_calls"] for q in gaps)
    total = completed_calls + fragments + lost
    if (sum(len(r["attempts"]) for r in parent_records) != CARRIED_COMMITTED
            or type(new_dispatched_calls) is not int or not 0 <= new_dispatched_calls <= MAX_NEW_CALLS
            or not total == CARRIED_DISPATCHED + new_dispatched_calls <= STAGE_A_TOTAL_BUDGET
            or lost > 1 + MAX_NEW_QUARANTINED_CELLS):
        raise ValueError("Unaccounted Stage A calls or budget exceeded")
    prep = fsum((metrics.duration(parent_index_prep_sec), metrics.duration(cont_index_prep_sec)))
    accounting = dict(completed_calls=completed_calls, fragment_calls=fragments,
                      lost_pending_calls=lost, total_dispatched_calls=total,
                      carried_dispatched=CARRIED_DISPATCHED, new_dispatched_calls=new_dispatched_calls,
                      parent_index_prep_sec=parent_index_prep_sec, cont_index_prep_sec=cont_index_prep_sec,
                      total_index_prep_sec=prep, uninterrupted_timing=False,
                      timing_scope="Observed active segments only. Excludes pending charges, "
                                   "setup, replay and abandoned work. Fragment not in complete scores.")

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
                sensitivity_bounds_32=_sensitivity(rows, stop, gaps, ids))


def run(out_dir, *, mode="mock", approved_commit=None, parent_dir=None):
    """Run or resume only jobs[31:] in a dedicated sibling journal."""
    directory = Path(out_dir)
    parent = PARENT_DIR if parent_dir is None else Path(parent_dir)
    live = mode == "live"
    if mode not in ("live", "mock"):
        raise ValueError("Unknown continuation mode")
    if live:
        for path, canonical in ((directory, CONT_DIR), (parent, PARENT_DIR)):
            if not path.absolute() == path.resolve() == canonical.resolve() == canonical.absolute():
                raise ValueError("Expected the canonical unaliased live directories")
    protected = (parent, PARENT_DIR, runner.live_stage_dir("b_diag"), runner._LIVE_ACCOUNT_DIR)
    if not live:
        protected += (CONT_DIR,)
    if (directory.absolute() != directory.resolve()
            or any(directory.resolve().is_relative_to(p.resolve()) for p in protected)):
        raise ValueError("Refusing an aliased or protected output directory")
    with runner._live_account_lock("zl701465") if live else nullcontext():
        parent_lock = _readonly_parent_lock(parent) if live else nullcontext()
        with parent_lock, runner._locked(directory):
            if live:
                _check_parent_registry()
            rows = panels.load_panel("a")
            proto, records, pending = _verify_parent(parent, rows)
            config = _protocol(proto, mode, approved_commit)
            return _execute(directory, config, rows, proto, records, pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--approved-commit")
    parser.add_argument("--parent-dir", type=Path, default=PARENT_DIR)
    args = parser.parse_args()
    if args.mode == "live" and not args.approved_commit:
        parser.error("--approved-commit is required in live mode")
    report = run(**vars(args))
    print(json.dumps({k: v for k, v in report.items() if k != "complete_paired"}, indent=2))


if __name__ == "__main__":
    main()
