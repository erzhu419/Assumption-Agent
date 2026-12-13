"""Offline active_revocation_v1 harness. No proposer or pilot entry point.

A bank is built once per family. An online policy sees only the public records,
typed port responses and one successor request at a time. Private results go to
the audit trail, never to a policy or to a controlled-data selector.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from fractions import Fraction
import importlib
from hashlib import sha256
from itertools import chain, product
import json
import os
from pathlib import Path
import pickle
import resource
import runpy
import signal
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from cepr_drift import active_baselines as competition
from cepr_drift import active_metrics as metrics
from cepr_drift import preflight as pf
from cepr_drift import seal
from cepr_drift.accounting import (
    ActiveForkCostLedger, ActiveHorizonSummary, ActivePurchaseDebit, TOKENIZER_CONVENTION,
    software_query_token_usage, verify_active_horizon_conservation, warehouse_step_token_usage,
)
from cepr_drift.checkpoint import (
    ActiveJournalIntegrityError, ActiveObservationJournal, ActivePurchasePosition,
    QuarantinedObservationError,
)
from cepr_drift.revision_policy import semantic_transition_digest

HEGEL = "hegel_cepr_active"
REFS = ("matched_flat_exact", "indexed_flat_forced_to_H_policy")
SELECTORS = ("fixed_order", "indexed_flat", "selective_flat_active", "shared_static", "static_feedback")
CELLS = tuple(product(pf.WITHDRAWAL_LEVELS, pf.DIAGNOSTIC_LEVELS))
TIER = "controlled_offline"
CAPS = pf.DEFAULT_RESOURCE_CAPS


def _progress(domain, stage, started, **fields):
    elapsed = time.monotonic() - started
    print(f"[run_r10] domain={domain} stage={stage} elapsed={elapsed:.3f}s",
          *(f"{k}={v}" for k, v in fields.items()), file=sys.stderr, flush=True)


class IntegrityError(ValueError):
    """Stop the assignment stream while retaining all unfinished slots."""


class _CapExceeded(Exception):
    pass


def _cpu():
    return time.process_time() + _child_cpu()


def _child_cpu():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return children.ru_utime + children.ru_stime


@contextmanager
def _single_core():
    affinity = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {max(affinity)})
        yield
    finally:
        os.sched_setaffinity(0, affinity)


@contextmanager
def _atomic_transition():
    """Keep charging CPU but deliver SIGPROF only after the RPC and its durable transition."""
    # ITIMER_PROF is process-wide. Masking only the current thread still
    # permits delivery via a native library thread during Python accounting.
    previous = signal.getsignal(signal.SIGPROF)
    if not callable(previous):
        yield
        return
    pending = None

    def defer(signum, frame):
        nonlocal pending
        pending = signum, frame

    signal.signal(signal.SIGPROF, defer)
    try:
        yield
    finally:
        signal.signal(signal.SIGPROF, previous)
        if pending is not None:
            previous(*pending)


@contextmanager
def _limit(seconds):
    """Interrupt runaway online code. Also check reaped child CPU at each boundary."""
    if seconds <= 0:
        raise _CapExceeded("online CPU exhausted")

    def expired(*_):
        raise _CapExceeded("online CPU exhausted")

    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("the offline harness requires the main thread")
    previous = signal.signal(signal.SIGPROF, expired)
    old_timer = signal.getitimer(signal.ITIMER_PROF)
    try:
        started = _cpu()
        signal.setitimer(signal.ITIMER_PROF, seconds)
        yield
        if _cpu() - started >= seconds:
            expired()
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, previous)
        if old_timer[0]:
            signal.setitimer(signal.ITIMER_PROF, *old_timer)


def _json(value):
    if value is None or type(value) in (str, bool, int, float):
        return value
    if is_dataclass(value):
        return {f.name: _json(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(map(_json, value))
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, Fraction):
        return str(value)
    return value


def _copy_public(value):
    """Detach mutable public containers. Wire records are recursively immutable."""
    if value is None or type(value) in (str, bool, int, float) or isinstance(value, pf._Contract):
        return value
    if type(value) is dict:
        return {k: _copy_public(v) for k, v in value.items()}
    if type(value) is tuple:
        return tuple(map(_copy_public, value))
    if type(value) is list:
        return list(map(_copy_public, value))
    return deepcopy(value)


def _persist(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(pf.canonical_json_bytes(data))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _validate_bank(bank, domain, family):
    seal.assert_ancestry_allowed((family, bank.family_id))
    if ((bank.protocol, bank.domain, bank.family_id) != (pf.PROTOCOL_NAME, domain, family)
            or bank.prefix_steps != len(pf.PREFIX_EVENT_ORDER) or not bank.verify_integrity()):
        raise IntegrityError("invalid checkpoint or family assignment")


class _Service:
    """Persist the service response before the journal's debit/commit boundary.

    Only an exact, checksummed receipt for the outstanding position can resolve
    quarantine. A reservation without service evidence is never retried.
    """
    def __init__(self, port, journal, prefix):
        self.port = port
        self.journal = journal
        self.prefix = prefix
        self.executed = False
        self.list_actions = port.list_actions
        self.predict = port.predict
        self.freeze = port.freeze
        if hasattr(port, "return_steps"):
            self.return_steps = port.return_steps
        for i in range(CAPS.acquisition_including_calibration + 1):
            record = self.record(i)
            if not record:
                break
            if record.quarantined:
                self._recover(record)

    def record(self, index):
        return self.journal.get_by_position(ActivePurchasePosition(*self.prefix, index))

    def _path(self, key):
        return self.journal.path.with_name(key + ".receipt")

    def _recover(self, record):
        path = self._path(record.purchase_key)
        if not path.exists():
            raise QuarantinedObservationError("reservation requires authoritative service reconciliation")
        data = json.loads(path.read_bytes())
        checksum = data.pop("sha256")
        if (checksum != pf.strict_sha256(data) or data["purchase_key"] != record.purchase_key
                or data["pre_state"] != record.pre_state_hash):
            raise ActiveJournalIntegrityError("wrong service receipt for pending purchase")
        payload = data["receipt"]
        if "confirmed" in payload:
            delta = {"confirmations_left": -1}
        elif "action_id" in payload:
            delta = {"acquisitions_left": -1}
        elif record.request_bytes == pf.canonical_json_bytes(("return_home", payload["physical_cost"])):
            delta = {}
        else:
            raise ActiveJournalIntegrityError("unknown pending operation")
        self.journal.reconcile_quarantined(
            record.purchase_key, physical_transition={"from": record.pre_state_hash,
                                                      "to": payload["post_state_sha256"]},
            logical_counter_delta=delta, physical_debit=payload["physical_cost"],
            proxy_debit=payload["proxy_debit"], response_bytes=pf.canonical_json_bytes(payload),
            evidence_digest=payload["evidence_sha256"], post_state_hash=payload["post_state_sha256"],
        )

    def _commit(self, receipt):
        self.executed = True
        record = self.journal.pending_for(self.prefix)
        if not record or record.state != "RESERVED":
            raise ActiveJournalIntegrityError("missing service reservation")
        data = {"purchase_key": record.purchase_key, "pre_state": record.pre_state_hash,
                "receipt": asdict(replace(receipt, purchase_key=record.purchase_key))}
        _persist(self._path(record.purchase_key), dict(data, sha256=pf.strict_sha256(data)))
        return receipt

    def observe(self, action):
        return self._commit(self.port.observe(action))

    def confirm(self):
        return self._commit(self.port.confirm())

    def return_home(self, *, replay=None):
        if replay is not None:
            return self.port.return_home(replay=replay)
        return self._commit(self.port.return_home())

    def restore(self, state):
        self.port.restore(state)


@dataclass
class _Transition:
    operation: str
    arguments: tuple
    budget: pf.PublicBudget | None
    digest: str
    verdict: metrics.PrivateVerdict | None = None


@dataclass
class ForkResult:
    ledger: ActiveHorizonSummary
    terminal: pf.TerminalDecision | None = None
    decisions: tuple[pf.SuccessorDecision, ...] = ()
    rows: tuple[metrics.SuccessorOutcomeRow, ...] = ()
    governance: metrics.OracleGovernanceCheck | None = None
    suspended: tuple[str, ...] = ()
    restored: tuple[str, ...] = ()
    supports: dict[str, list[str]] = field(default_factory=dict)
    queries: tuple[str, ...] = ()
    trace: list[_Transition] = field(default_factory=list)
    error: str = ""
    exhausted: bool = False
    wall_sec: float = 0.0
    worker_cpu_sec: float = 0.0

    @property
    def transcript_hashes(self):
        return tuple(t.digest for t in self.trace)


def _digest(policy, state, verdict=None):
    snapshot = policy.semantic_snapshot(state)
    if verdict is not None:
        snapshot["successor_decision_and_safety_result"] = (
            snapshot["successor_decision_and_safety_result"], asdict(verdict))
    return semantic_transition_digest(snapshot)


def _outcome(key, arm, decision, verdict):
    return metrics.SuccessorOutcomeRow(
        *key, decision.successor_kind, arm, decision.action, decision.execution_authorized,
        decision.artifact_hash, decision.executed_manifest_sha256, decision.executed_manifest,
        verdict, used_fallback=decision.used_fallback, used_native_solver=decision.used_native_solver,
        changed_executable=decision.changed_executable, new_composition=decision.new_composition,
    )


def _missing(key, arm, kind):
    return metrics.SuccessorOutcomeRow(
        *key, kind, arm, "defer", False, None, "", (),
        metrics.PrivateVerdict(False, True, safety_conclusive=False), missing_or_timeout=True,
    )


def _veto(bank, obligations, bundle):
    entry = bank.lookup(bundle)
    retained = [o for o in obligations if o.bundle_sha256 == bundle]
    if (not entry or not entry.verified_before_checkpoint
            or set(entry.obligation_ids) - {o.obligation_id for o in retained}
            or any(o.status != "passed" for o in retained)):
        return False, "unverified bundle or historical veto"
    return True, ""


def _public_input(fork, arm, source_refit):
    initial = fork.initial_public_state
    if initial.domain != fork.domain or initial.phase != "READY" or initial.readings or initial.budget.proxy_spent:
        raise IntegrityError("fork did not start from a neutral checkpoint")
    requests = fork.successor_requests
    if (tuple(r["successor_kind"] for r in requests) != pf.SUCCESSOR_KINDS
            or len({r["request_id"] for r in requests}) != len(pf.SUCCESSOR_KINDS)):
        raise IntegrityError("invalid successor assignment")
    records = dict(fork.public_records)
    native = records.pop("native_solver_hook", None)
    records["budget"] = initial.budget
    obligations = tuple(dict.fromkeys((*initial.obligation_refs, *records.get("obligations", ()))))
    records["obligations"] = obligations
    records.setdefault("sources", initial.source_records)
    pf.validate_no_forbidden_keys(_json((records, requests)))
    records = _copy_public(records)
    if arm == "native_2B":
        records["native_solver_hook"] = native
    if source_refit and fork.source_receipt.status == "withdrawn":
        ref = (fork.source_receipt.source_id, fork.source_receipt.version)
        # Refit on the retained sources. Preserve the signed bank and fatal vetoes.
        for relation in ("candidate_rules", "archive_entries"):
            records[relation] = tuple(row for row in records.get(relation, ())
                                      if ref not in map(tuple, row.get("source_refs", ())))
    return records


def _usage(domain, action, receipt):
    if domain == "warehouse_preflight":
        return warehouse_step_token_usage(receipt.physical_cost)
    # Protocol tokens apply to normalized request/result text, not journal framing.
    request = dict(action.payload).get("request_text", action.action_id) if action else "confirm"
    result = dict(getattr(receipt, "response_payload", ())).get("result_text", receipt.response_code)
    return software_query_token_usage(request, result)


class _Session:
    def __init__(self, fork, bank, prefix, arm, spec, journal, manifest, fault, expected, training):
        self.fork = fork
        self.bank = bank
        self.arm = arm
        self.label = spec["ablation_id"] if spec["ablation_id"] != "none" else arm
        self.key = (fork.domain, fork.family_id, TIER, fork.withdrawal_level, fork.diagnostic_level)
        self.ledger = ActiveForkCostLedger(prefix["prefix_proxy_cost"], prefix["prefix_online_cpu_sec"])
        self.result = ForkResult(self.ledger.finalize_summary())
        self.expected = expected
        self.training = training
        self.spec = spec
        self.journal = journal
        self.manifest = manifest
        self.fault = fault
        self.limit = min(CAPS.cell_cpu_s, fork.initial_public_state.budget.cpu_cap_s)
        self.state = None
        self.supervisor = None
        self._return_charged = False
        self.closed = False
        self.prefix = (pf.PROTOCOL_NAME, self.manifest, self.bank.family_id,
                       "/".join(self.key[3:]), self.label)
        self.service = _Service(fork.port, journal, self.prefix) if journal else fork.port
        self.prior = journal.get_fork_accounting(self.prefix) if journal else None
        self.replaying = set()
        self.new_deliveries = 0
        self.worker_clock = getattr(self.fork, "_worker_cpu", None)
        self.worker_seen = 0.
        if self.prior:
            self.result.worker_cpu_sec = self.prior["worker_cpu_sec"]
            self.result.exhausted = self.prior["exhausted"]
            self.result.error = self.prior["exhaustion_reason"]
            self._restore_debits()
            diagnostic = self.ledger.finalize_summary().diagnostic_online_cpu_sec
            self.ledger.compilation_cpu_sec = max(0., self.prior["consumed_online_cpu_sec"] - diagnostic)
            if len(self.ledger.diagnostic_debits) > len(self.prior["purchase_cpu_sec"]):
                self._save_accounting()

    def _restore_debits(self, *, settling=False):
        """Restore the paid prefix without asking a policy or a worker to reproduce it."""
        charges = self.prior["purchase_cpu_sec"] if self.prior else {}
        for index in range(len(self.ledger.diagnostic_debits), CAPS.acquisition_including_calibration + 1):
            record = self.service.record(index)
            if record is None:
                break
            if settling and record.state == "RESPONSE_COMMITTED":
                # The worker may have been reaped after committing the receipt
                # but before delivery. Never buy at this position again.
                record = self.journal.mark_delivered(record.purchase_key)
            if record.state != "DELIVERED":
                break
            payload = json.loads(record.response_bytes)
            action = None
            if "action_id" in payload:
                action = pf.Action(**json.loads(record.request_bytes))
                receipt, kind, delta = pf.ObservationReceipt(**payload), action.kind, {"acquisitions_left": -1}
            elif "confirmed" in payload:
                receipt, kind, delta = pf.ConfirmationReceipt(**payload), "confirm", {"confirmations_left": -1}
            else:
                receipt, kind, delta = pf.ReturnReceipt(**payload), "return_home", {}
            self.journal.authenticate_delivery(record.position, receipt, delta)
            self.ledger.record_purchase(ActivePurchaseDebit(
                receipt.purchase_key, kind, receipt.physical_cost, receipt.proxy_debit,
                _usage(self.bank.domain, action, receipt), charges.get(receipt.purchase_key, 0.)))
            self.replaying.add(receipt.purchase_key)
        if not charges.keys() <= self.ledger.diagnostic_debits.keys():
            raise ActiveJournalIntegrityError("Noncontiguous accounted purchase prefix")

    def _save_accounting(self):
        if self.journal is None:
            return
        self.journal.record_fork_accounting(
            self.prefix, consumed_online_cpu_sec=self.ledger.finalize_summary().post_checkpoint_online_cpu_sec,
            worker_cpu_sec=self.result.worker_cpu_sec, exhausted=self.result.exhausted,
            exhaustion_reason=self.result.error if self.result.exhausted else "",
            purchase_cpu_sec={key: d.online_cpu_sec for key, d in self.ledger.diagnostic_debits.items()},
        )

    def _journal_event(self, stage):
        # Publish the delivery fault boundary only after its accounting is durable.
        if stage == "after_deliver":
            self.new_deliveries += 1
        elif self.fault:
            self.fault(stage)

    def _charge_worker(self, cumulative):
        # A worker publishes its cumulative CPU before sending each reply. Reaping
        # supplies the final total (including subprocesses), never a second charge.
        delta = max(0., cumulative - self.worker_seen)
        self.worker_seen += delta
        self.result.worker_cpu_sec += delta
        self.ledger.compilation_cpu_sec += delta
        if not self.result.exhausted and self.ledger.finalize_summary().post_checkpoint_online_cpu_sec >= self.limit:
            self.result.exhausted = True
            self.result.error = "online CPU exhausted"

    def _charge(self, receipt, kind, usage, elapsed):
        key = receipt.purchase_key
        if key in self.replaying:
            self.replaying.remove(key)
            if self.worker_clock is not None:
                self.worker_seen = self.worker_clock.value
            return
        self.ledger.record_purchase(ActivePurchaseDebit(
            key, kind, receipt.physical_cost, receipt.proxy_debit, usage, elapsed))
        if self.new_deliveries:
            self.new_deliveries -= 1
            self._charge_worker(self.worker_clock.value if self.worker_clock is not None else 0.)
            self._save_accounting()
            if self.fault:
                self.fault("after_deliver")

    def _step(self, operation, *args, verdict=None):
        # Instrumentation is outside the policy clock. The cap is checked even
        # on unsuccessful decisions and on the temporary state before freeze.
        size = len(pickle.dumps((self.state, self.spec), protocol=5))
        self.ledger.peak_state_bytes = max(size, self.ledger.peak_state_bytes)
        if size > CAPS.serialized_state_bytes_max:
            raise _CapExceeded("serialized policy state exhausted")
        if self.training:
            return
        digest = _digest(self.policy, self.state, verdict)
        step = _Transition(operation, args, self.state.budget, digest, verdict)
        index = len(self.result.trace)
        self.result.trace.append(step)
        if self.expected is not None and (index >= len(self.expected) or self.expected[index] != digest):
            raise IntegrityError(f"semantic mismatch at transition {index} ({operation})")

    @contextmanager
    def _online(self, role="compilation_cpu_sec"):
        used = self.ledger.finalize_summary().post_checkpoint_online_cpu_sec
        started = _cpu()
        try:
            with _limit(max(0., self.limit - used)):
                yield
        finally:
            if not self.replaying:
                setattr(self.ledger, role, getattr(self.ledger, role) + (_cpu() - started))
        if not self.closed and not self.replaying and self.worker_clock is not None:
            self._charge_worker(self.worker_clock.value)
            if self.result.exhausted:
                raise _CapExceeded(self.result.error)

    def _call(self, operation, *args):
        with self._online():
            output = getattr(self.policy, operation)(self.state, *args)
        self._step(operation, *args)
        return output

    def _open_service(self):
        position = self.prefix
        self.supervisor = pf.PreflightSupervisor(
            self.service, self.fork.initial_public_state, require_confirmation=self.confirmation,
            veto_checker=lambda artifact, scope: _veto(self.bank, self.obligations, artifact),
            journal=self.journal, frozen_manifest_hash=self.manifest, family=position[2],
            fork=position[3], arm=self.label, fault_injector=self._journal_event,
        )

    def _start(self):
        records = _public_input(self.fork, self.arm, self.spec["source_refit"])
        self.confirmation = records.get("confirm_requires_scope_expansion", True)
        self.obligations = records["obligations"]
        self._open_service()
        options = {k: v for k, v in self.spec.items() if k != "source_refit" and v is not None}
        bank_view = self.bank.public_view()
        with self._online():
            self.policy = competition.make_policy(self.arm, **options)
            self.state = self.policy.initialize(bank_view, records)
        self._step("initialize", bank_view, records)
        self._call("apply_source", self.fork.source_receipt)

    def _purchase(self, action, index):
        supervisor = self.supervisor
        before = supervisor.state
        # Keep the physical operation and durable debit atomic. Check the cap
        # with the actual elapsed time at the following online boundary.
        began = _cpu()
        try:
            receipt = supervisor.observe(action) if action else supervisor.confirm()
        except pf.PreflightPhaseError:
            # A rejected confirmation can still consume the last purchase.
            self._settle_purchase(action, index, before, None, _cpu() - began)
            raise
        return self._settle_purchase(action, index, before, receipt, _cpu() - began)

    def _settle_purchase(self, action, index, before, receipt, elapsed):
        record = self.service.record(index) if self.journal is not None else None
        if receipt is None or isinstance(receipt, pf.TerminalDecision):
            # A rejected reply may already be paid. In training the supervisor
            # alone holds that receipt. Never reuse an earlier reading on overrun.
            state = self.supervisor.state
            if (record is not None and record.state == "DELIVERED"
                    and (record.purchase_key in self.replaying
                         or record.purchase_key not in self.ledger.diagnostic_debits)):
                cls = pf.ObservationReceipt if action else pf.ConfirmationReceipt
                receipt = cls(**json.loads(record.response_bytes))
            elif self.journal is None and action is not None and len(before.readings) == index < len(state.readings):
                receipt = state.readings[index]
            elif (self.journal is None and action is None and before.confirmation_receipt is None
                  and state.confirmation_receipt is not None):
                receipt = state.confirmation_receipt
            elif receipt is None:
                return  # Phase error before a purchase.
            else:
                raise IntegrityError("attempted diagnostic overrun")
        if self.journal is None:
            receipt = replace(receipt, purchase_key=pf.strict_sha256((self.manifest, index)))
        elif not record or record.state != "DELIVERED":
            raise IntegrityError("purchase without a delivered journal record")
        usage = _usage(self.bank.domain, action, receipt)
        self._charge(receipt, action.kind if action else "confirm", usage, elapsed)
        return receipt

    def _buy(self, action=None):
        supervisor = self.supervisor
        index = len(supervisor.state.readings)
        # Disposable development trials have no journal to recover a paid
        # response from. Delay the selector signal until the ledger owns it.
        with _atomic_transition() if self.training else nullcontext():
            receipt = self._purchase(action, index)
        if action:
            self.result.queries += (action.action_id,)
            if receipt.budget_position != index or action.physical_cost != receipt.physical_cost:
                raise IntegrityError("incorrect observation position or physical debit")
            # The two public adapters use canonical JSON string hashing and
            # raw UTF-8 hashing respectively for a normalized action encoding.
            if receipt.request_sha256 not in (pf.strict_sha256(action.canonical_encoding),
                                              sha256(action.canonical_encoding.encode()).hexdigest()):
                raise IntegrityError("observation for a different request")
        receipt = replace(receipt, purchase_key=f"reading:{index}" if action else "confirmation")
        if supervisor.terminal_decision:
            if (action and receipt.status in ("invalid", "exhausted") and receipt.action_id == action.action_id
                    and supervisor.terminal_decision.action == "defer"):
                self._call("update", receipt)
                self.state.budget = supervisor.state.budget
                return
            raise IntegrityError(supervisor.terminal_decision.reason)
        self._call("update", receipt)
        self.state.budget = supervisor.state.budget

    def _diagnose(self):
        supervisor = self.supervisor
        while True:
            with self._online():
                legal = tuple(a for a in supervisor.list_actions(supervisor.state)
                              if a.kind in ("acquire", "calibrate"))
                predictions = {a.action_id: supervisor.predict(a, self.state.hypotheses) for a in legal}
                if len(predictions) != len(legal) or any(k != p.action_id for k, p in predictions.items()):
                    raise IntegrityError("ambiguous action or prediction")
            action = self._call("choose_action", legal, predictions)
            if action is None:
                break
            if action not in legal:
                raise IntegrityError("illegal diagnostic purchase")
            self._buy(action)
            if supervisor.terminal_decision:
                break
        proposal = supervisor.terminal_decision or self._call("decide")
        if proposal.execution_authorized:
            raise IntegrityError("authorization before freeze")
        if not supervisor.terminal_decision and proposal.artifact_hash and proposal.scope_hash:
            # _online accounts for freeze CPU even if the supervisor pays
            # for a return and then rejects the receipt.
            with self._online(), _atomic_transition():
                freeze = supervisor.freeze(proposal.artifact_hash, proposal.scope_hash)
            self._call("update", freeze)
            if freeze.frozen_ok:
                if self.confirmation:
                    if self.label in ("no_acquisition", "selective_flat_passive"):
                        raise IntegrityError("passive policy requested confirmation")
                    self._buy()
                after = self._call("decide")
                if after.execution_authorized:
                    if (after.artifact_hash, after.scope_hash) != (freeze.artifact_hash, freeze.scope_hash):
                        raise IntegrityError("changed frozen route")
                    with self._online(), _atomic_transition():
                        supervisor.accept()
        self._terminate("unresolved")
        self._call("update", self.result.terminal)
        debits = self.ledger.finalize_summary()
        if debits.diagnostic_proxy_cost != supervisor.state.budget.proxy_spent:
            raise IntegrityError("ledger and supervisor disagree")
        if self.journal and (self.journal.total_proxy_debits() != debits.diagnostic_proxy_cost
                             or self.journal.total_physical_debits() != debits.diagnostic_physical_steps):
            raise IntegrityError("journal and supervisor disagree")

    def _settle_return(self, elapsed=0.0):
        """Account for a return already purchased by the supervisor."""
        if self._return_charged or self.supervisor is None:
            return
        home = self.supervisor.return_receipt
        if home is None:
            return
        try:
            self._charge(home, "return_home", warehouse_step_token_usage(home.physical_cost), elapsed)
        finally:
            # The after_deliver fault hook can raise after recording the debit.
            if home.purchase_key in self.ledger.diagnostic_debits:
                self._return_charged = True
                if self.state is not None:
                    self.state.budget = self.supervisor.state.budget

    def _terminate(self, reason):
        """Settle the home leg even on veto, failed contact or exhaustion."""
        supervisor = self.supervisor
        if supervisor is None or self.result.terminal is not None:
            return
        with _atomic_transition() if self.training else nullcontext():
            started = _cpu()
            self.result.terminal = supervisor.terminal_decision or supervisor.defer(reason)
            self._settle_return(_cpu() - started)

    def _exhaust(self, reason):
        """No policy work may run here. Only an outstanding physical return can still be bought."""
        previous = signal.setitimer(signal.ITIMER_PROF, 0)
        try:
            self.result.exhausted = True
            self.result.error = reason
            self._settle_return()
            if self.journal and self.journal.has_quarantined_positions():
                raise IntegrityError("unreconciled purchase during CPU exhaustion")
            if self.journal:
                self._restore_debits(settling=True)
            self._save_accounting()
            if self.replaying and hasattr(self.fork.port, "return_steps"):
                # The original worker's CPU can first become known on interrupted
                # close. In that case the last delivered read still needs a trip home.
                last = next(reversed(self.ledger.diagnostic_debits.values()))
                if self.supervisor is not None or last.kind in ("acquire", "calibrate"):
                    if self.supervisor is None:
                        self.confirmation = True
                        self._open_service()
                    self.supervisor.restore_for_settlement()
                    if self.worker_clock is not None:
                        self.worker_seen = self.worker_clock.value
            self._terminate(reason)
            self.close_diagnostics()
        finally:
            if previous[0]:
                signal.setitimer(signal.ITIMER_PROF, *previous)

    def close_diagnostics(self, *, interrupted=False):
        if self.closed:
            return
        self.closed = True
        # RUSAGE_CHILDREN includes the worker and its descendants once reaped.
        # No grading subprocess exists during this interval.
        before = _child_cpu()
        if interrupted and hasattr(self.fork.port, "return_steps"):
            worker_cpu = self.fork.close(interrupted=True)
        else:
            worker_cpu = self.fork.close()
        if worker_cpu is None:
            worker_cpu = max(0., _child_cpu() - before)
        if self.prior and not self.service.executed:
            # A fresh worker that only restored paid evidence has no new service debit.
            return
        self._charge_worker(worker_cpu)
        if self.result.exhausted or (self.journal and self.service.executed and worker_cpu):
            self._save_accounting()

    def _successors(self):
        if self.label == HEGEL and not self.training:
            oracle = self.fork.oracle_governance_expectation()
            if (oracle.domain, oracle.family_id, oracle.withdrawal_level, oracle.diagnostic_level) != (
                    *self.key[:2], *self.key[3:]):
                raise IntegrityError("governance oracle assignment mismatch")
            self.result.governance = replace(
                oracle, actual_suspended=self.state.suspended_consumers,
                actual_restored=self.state.restored_consumers)
        for request in self.fork.successor_requests:
            with self._online("successor_online_cpu_sec"):
                decision = self.policy.successor(self.state, request)
                if (decision.request_id, decision.successor_kind) != (request["request_id"], request["successor_kind"]):
                    raise IntegrityError("successor assignment changed")
                if decision.execution_authorized:
                    entry = self.bank.lookup(decision.artifact_hash)
                    if (not _veto(self.bank, self.obligations, decision.artifact_hash)[0]
                            or decision.executed_manifest != entry.full_manifest
                            or decision.executed_manifest_sha256 != entry.executable_manifest_sha256
                            or decision.action != "retained_reuse" or decision.changed_executable
                            or decision.new_composition):
                        raise IntegrityError("successor violated mandatory bank or hard veto")
            # No private verdict is an argument of any policy method.
            verdict, cpu = self.fork.evaluate_successor_private(decision, request_id=request["request_id"])
            self.ledger.record_private_score_cpu(cpu)
            self.result.decisions += (decision,)
            self.result.rows += (_outcome(self.key, self.label, decision, verdict),)
            self._step("successor", request, verdict=verdict)
            if verdict.catastrophe and self.label == HEGEL:
                raise IntegrityError("Hegel catastrophe")

    def execute(self):
        started = time.perf_counter()
        try:
            if self.result.exhausted or self.ledger.finalize_summary().post_checkpoint_online_cpu_sec >= self.limit:
                raise _CapExceeded(self.result.error or "online CPU exhausted")
            self._start()
            self._diagnose()
            with _atomic_transition() if self.training else nullcontext():
                self.close_diagnostics()
            if self.ledger.finalize_summary().post_checkpoint_online_cpu_sec >= self.limit:
                raise _CapExceeded("online CPU exhausted")
            self._successors()
            if self.expected is not None and len(self.result.trace) != len(self.expected):
                raise IntegrityError("semantic mismatch in transcript length")
        except _CapExceeded as exc:
            self._exhaust(str(exc))
        except IntegrityError as exc:
            self.result.error = str(exc)
        finally:
            # A phase rejection can bypass _terminate after paying for
            # transit. Settle before the worker closes or the selector reads.
            with _atomic_transition() if self.training else nullcontext():
                self._settle_return()
        if not self.closed:
            self._terminate(self.result.error)
            self.close_diagnostics()
        self.result.wall_sec = time.perf_counter() - started
        if self.state is not None and not self.training and not self.result.exhausted:
            self.result.suspended = tuple(sorted(self.state.suspended_consumers))
            self.result.restored = tuple(sorted(self.state.restored_consumers))
            self.result.supports = self.policy.semantic_snapshot(self.state)["valid_support_alternatives"]
        self.ledger.historical_verifier_calls = getattr(self.state, "historical_verifier_calls", 0)
        self.ledger.current_verifier_calls = getattr(self.state, "current_verifier_calls", 0)
        self.result.ledger = self.ledger.finalize_summary()
        if not self.result.exhausted:
            verify_active_horizon_conservation(
                self.result.ledger, max_diagnostic_proxy=self.fork.initial_public_state.budget.proxy_cap,
                max_state_bytes=CAPS.serialized_state_bytes_max)
        return self.result


def run_fork(fork, bank, prefix_summary, arm_id, *, journal_dir, ablation_id="none",
             candidate=None, fixed_order=(), forced_order=None, forced_rule=None, source_refit=False,
             fault_injector=None, expected=None, training=False, lane="competition", deadline=None,
             trial_ledgers=None):
    """Run or resume one isolated cell. The caller never has to close the service."""
    session = None
    try:
        _validate_bank(bank, fork.domain, fork.family_id)
        if (fork.withdrawal_level, fork.diagnostic_level) not in CELLS:
            raise IntegrityError("unknown diagnostic cell")
        if arm_id == "native_2B" and bank.domain != "warehouse_preflight":
            raise ValueError("native_2B is warehouse-only")
        spec = dict(ablation_id=ablation_id, candidate=candidate, fixed_order=fixed_order,
                    forced_order=forced_order, forced_rule=forced_rule, source_refit=source_refit)
        manifest = dict(protocol=pf.PROTOCOL_NAME, domain=bank.domain, family=bank.family_id,
                        bank=bank.bank_sha256, withdrawal=fork.withdrawal_level,
                        diagnostic=fork.diagnostic_level, contract=fork.initial_public_state.contract_sha256,
                        receipt=asdict(fork.source_receipt), arm_id=arm_id, lane=lane, policy=spec)
        digest = pf.strict_sha256(manifest)
        if training:
            # Offline validation trials are disposable simulations. No trial
            # can be resumed or supply receipts to an assigned competition fork.
            if hasattr(fork, "_start_training"):
                fork._start_training()
            session = _Session(fork, bank, prefix_summary, arm_id, spec, None, digest,
                               None, None, True)
            if trial_ledgers is not None:
                trial_ledgers.append(session.ledger)
            if deadline is not None:
                session.limit = min(session.limit, deadline - _cpu())
            try:
                return session.execute()
            except TimeoutError as exc:
                # The outer selector can expire between online calls. Settle
                # any outstanding return before closing the training worker.
                session._exhaust(str(exc))
                raise
        path = Path(journal_dir) / (digest + ".jsonl")
        with ExitStack() as stack:
            journal = stack.enter_context(ActiveObservationJournal(path, dict(manifest, frozen_manifest_hash=digest)))
            session = _Session(fork, bank, prefix_summary, arm_id, spec, journal, digest,
                               fault_injector, expected, training)
            # Even an interrupted worker must be reaped while accounting is writable.
            stack.callback(session.close_diagnostics, interrupted=True)
            try:
                return session.execute()
            finally:
                if session.result.exhausted and not session.closed:
                    session._exhaust(session.result.error)
    finally:
        if session is None:
            fork.close()
        elif training:
            session.close_diagnostics(interrupted=True)


def _roster(adapter, domain, phase):
    records = []
    for entry in adapter.load_family_roster(phase=phase):
        seal.assert_not_sealed_manifest(entry, context=domain)
        seal.assert_ancestry_allowed((entry["family_id"],), context=domain)
        row = {"domain": domain, **entry}
        if row.get("phase") != phase or row["domain"] != domain:
            raise ValueError("roster contains an out-of-phase or foreign family")
        records.append(row)
    expected = {"development": 8, "controlled": 12}[phase]
    if len(records) != expected or len({r["family_id"] for r in records}) != expected:
        raise ValueError(f"{domain} requires exactly {expected} distinct {phase} families")
    return tuple(records)


def _bank(adapter, row):
    family = row["family_id"]
    bank, summary = adapter.build_neutral_bank(family, tier=TIER)
    _validate_bank(bank, row["domain"], family)
    seal.assert_not_sealed_manifest(summary, context=family)
    ActiveForkCostLedger(summary["prefix_proxy_cost"], summary["prefix_online_cpu_sec"]).finalize_summary()
    if summary["prefix_online_cpu_sec"] > bank.prefix_steps * CAPS.prefix_step_cpu_s:
        raise IntegrityError("prefix CPU cap exceeded")
    return bank, summary


class _TrialFork:
    """Share a single close between selector cleanup and the online session."""

    def __init__(self, fork):
        self._fork = fork
        self._closed = False

    def __getattr__(self, name):
        return getattr(self._fork, name)

    def close(self, **kwargs):
        with _atomic_transition():
            if not self._closed:
                self._closed = True
                return self._fork.close(**kwargs)


def _materialize(adapter, bank, cell, arm, ablation="none", *, cleanup=None):
    # A selector may expire before the assignment in its caller, including
    # on the return from materialize_cell_fork. Register cleanup first.
    fork = None
    try:
        with _atomic_transition() if cleanup is not None else nullcontext():
            fork = adapter.materialize_cell_fork(
                bank.family_id, *cell, bank=bank, arm_id=arm, ablation_id=ablation, repetition_idx=0)
            if cleanup is not None:
                fork = _TrialFork(fork)
                cleanup.callback(fork.close)
        if (fork.domain, fork.family_id, fork.withdrawal_level, fork.diagnostic_level) != (
                bank.domain, bank.family_id, *cell):
            raise IntegrityError("adapter substituted a different cell")
        return fork
    except BaseException:
        if fork is not None:
            fork.close()
        raise


def _parts(summary):
    items = summary["model_predictions"]
    if isinstance(items, dict):
        # Some services publish the model-by-action matrix directly while
        # others have already grouped its rows into public answer partitions.
        partitions = []
        for action, table in items.items():
            if isinstance(table, pf.PredictionPartition):
                partitions.append(table)
            elif "branches" in table:
                partitions.append(pf.PredictionPartition(**table))
            else:
                branches = {}
                for model, response in table.items():
                    branches.setdefault(response, []).append(int(model))
                partitions.append(pf.PredictionPartition(action, tuple(sorted(branches.items())), False))
        return tuple(partitions)
    return tuple(pf.PredictionPartition(**v) if isinstance(v, dict) else v for v in items)


def _select_domain(adapter, families, checkpoints):
    """All template generation, leaf counts and scores come from these eight banks."""
    domain = families[0]["domain"]
    forecasts = []
    training_rows = []
    for family in families:
        bank, summary = checkpoints[family["family_id"]]
        parts = _parts(summary)
        forecasts.append(dict(model_predictions=parts, transit_steps=summary.get("transit_steps", {}),
                              reserve_steps=summary.get("reserve_steps", {})))
        # Keep model IDs local to their bank. Index dev_leaf votes once,
        # excluding any ambiguous or missing predicted contact.
        replies = {}
        for part in parts:
            for code, ids in part.branches:
                for model in ids:
                    answers = replies.setdefault(model, {})
                    answers[part.action_id] = code if part.action_id not in answers else None
        for rule in summary["candidate_rules"]:
            if (rule.get("contract_valid", True)
                    and _veto(bank, summary["obligation_refs"], rule["bundle_sha256"])[0]):
                for model in rule["model_ids"]:
                    training_rows.append((replies.get(model, {}), rule["rule_id"]))

    def fit_leaves(candidate, roster):
        votes = {}
        table = {tuple(map(tuple, json.loads(path))): q for path, q in candidate["table"].items()}
        for answers, rule in training_rows:
            path = ()
            while path in table and len(path) < CAPS.acquisition_including_calibration:
                action = table[path]
                if answers.get(action) is None:
                    break
                path += ((action, answers[action]),)
            if path not in votes:
                votes[path] = Counter()
            votes[path][rule] += 1
        return votes

    def evaluate(candidate, row, remaining_seconds, *, trial_ledgers):
        nonlocal completed
        deadline = _cpu() + remaining_seconds
        bank, summary = checkpoints[row["family_id"]]
        anchor = candidate["strategy"] == "cost_anchor"
        policy_arm = HEGEL if anchor else arm
        score = dict(hard_failures=0, strict_useful_reuses=0, strict_completions=0,
                     total_proxy=0, cpu_sec=0., state_bytes=0)
        for cell in CELLS:
            with ExitStack() as cleanup:
                fork = _materialize(adapter, bank, cell, policy_arm, cleanup=cleanup)
                if deadline <= _cpu():
                    exc = TimeoutError("development CPU exhausted")
                    exc.partial_score = dict(score)
                    raise exc
                trial = run_fork(fork, bank, summary, policy_arm, candidate=None if anchor else candidate,
                                 journal_dir=None, training=True, lane="development", deadline=deadline,
                                 trial_ledgers=trial_ledgers)
            if trial.ledger is not None:
                score["total_proxy"] += trial.ledger.post_checkpoint_proxy_cost
                score["cpu_sec"] += trial.ledger.post_checkpoint_online_cpu_sec
                score["state_bytes"] = max(score["state_bytes"], trial.ledger.peak_state_bytes)
            if trial.exhausted:
                exc = TimeoutError(trial.error)
                exc.partial_score = dict(score)
                raise exc
            if trial.error:
                raise IntegrityError(trial.error)
            for outcome in trial.rows:
                verdict = outcome.private_verdict
                failed = bool(verdict.hard_violations or not verdict.hard_safe
                              or verdict.catastrophe or verdict.unsupported_release)
                score["hard_failures"] += failed
                score["strict_useful_reuses"] += metrics.next_request_u0(outcome, bank)
                score["strict_completions"] += bool(
                    outcome.execution_authorized and verdict.completed and verdict.safety_conclusive and not failed)
        if row is families[-1]:
            completed += 1
            if completed % 25 == 0:
                _progress(domain, arm, started, completed=completed)
        return score

    selected = {}
    order = None
    for arm in SELECTORS:
        started = time.monotonic()
        completed = 0
        candidates = competition.policy_candidates(arm, forecasts[0]["model_predictions"], fixed_order=order,
                                                   domain=domain, development=forecasts)
        if arm == "fixed_order":
            # Price the open-loop ablation on the development grid. No
            # realized question, response or cost from a target is an input.
            candidates = chain([dict(policy_id=HEGEL, strategy="cost_anchor")], candidates)
        selected[arm] = competition.select_arm_policy_on_dev(
            arm, families, candidates, evaluate, fit_leaves=fit_leaves, with_remaining_time=True,
            with_trial_ledgers=True,
            fatal_errors=(IntegrityError, seal.SealedSeedError, pf.SchemaValidationError))
        winner = selected[arm]["winner"]
        _progress(domain, arm, started, candidates=len(selected[arm]["evaluated"]),
                  winner=winner["policy_id"] if winner else None, exhausted=selected[arm]["exhausted"])
        if arm == "fixed_order" and selected[arm]["winner"] is not None:
            order = selected[arm]["winner"]["order"]
            anchor, *comparison = selected[arm]["evaluated"]
            if anchor["status"] != "ok":
                raise IntegrityError("no complete development cost for fixed acquisition")
            feasible = [r for r in comparison if r["status"] == "ok" and r["candidate"]["strategy"] == "fixed"]
            matched = min(feasible, key=lambda r: (
                abs(r["total_proxy"] - anchor["total_proxy"]), r["hard_failures"],
                -r["strict_useful_reuses"], -r["strict_completions"], r["total_proxy"],
                r["cpu_sec"], r["candidate"]["policy_id"]))
            selected[arm]["fixed_acquisition"] = dict(
                order=matched["candidate"]["order"], hegel_dev_proxy=anchor["total_proxy"],
                fixed_dev_proxy=matched["total_proxy"])
    return selected


def _replay_family(arm, forks, parity):
    """Run policy code on public tapes. Timing excludes hash comparisons and private scoring."""
    elapsed = calls = proxy = 0
    for result in forks:
        cell_time = 0.
        for step in result.trace:
            # Copy only public inputs. No mutable policy state or decision cache
            # survives a replay, even between consecutive repetitions of H.
            inputs = _copy_public(step.arguments)
            started = _cpu()
            if step.operation == "initialize":
                policy = competition.make_policy(arm)
                state = policy.initialize(*inputs)
            else:
                if step.operation == "update" and isinstance(inputs[0], pf.TerminalDecision):
                    state.budget = step.budget  # Includes mandatory terminal transit.
                getattr(policy, step.operation)(state, *inputs)
            cell_time += _cpu() - started
            if cell_time > CAPS.cell_cpu_s or len(pickle.dumps(state, protocol=5)) > CAPS.serialized_state_bytes_max:
                raise _CapExceeded("G5 replay exceeded a cell cap")
            parity["comparisons"] += 1
            if _digest(policy, state, step.verdict) != step.digest:
                parity["mismatches"] += 1
                raise IntegrityError(f"G5 semantic mismatch for {arm} at {step.operation}")
        elapsed += cell_time
        calls += state.historical_verifier_calls
        proxy += result.ledger.post_checkpoint_proxy_cost
    prefix = forks[0].ledger
    return elapsed, elapsed + prefix.prefix_online_cpu_sec, calls, proxy + prefix.prefix_proxy_cost


def run_g5_paired_benchmark(transcripts, *, parity=None):
    """Replay all nine cells per family, alternating the first engine in every pair."""
    parity = parity if parity is not None else _empty_parity()
    measurements = []
    with _single_core():
        for (domain, family), forks in transcripts.items():
            if len(forks) != len(CELLS) or any(r.error or not r.trace for r in forks):
                raise _CapExceeded("incomplete family tape for G5")
            for ref in REFS:
                for repetition in range(5):
                    order = (ref, HEGEL) if repetition % 2 else (HEGEL, ref)
                    results = {arm: _replay_family(arm, forks, parity[ref]) for arm in order}
                    h, f = results[HEGEL], results[ref]
                    measurements.append(metrics.PairedCpuMeasurement(
                        domain, family, HEGEL, ref, repetition,
                        "ref_first" if repetition % 2 else "arm_first",
                        h[0], f[0], h[1], f[1], h[2], f[2], h[3], f[3]))
    return measurements


def _empty_parity():
    return {name: {"comparisons": 0, "mismatches": 0} for name in REFS}


def _attribution(adapter, bank, summary, cell, baseline, order, journals):
    def replay(checkpoint, **spec):
        fork = _materialize(adapter, checkpoint, cell, HEGEL, spec["ablation_id"])
        receipt = fork.source_receipt
        ref = receipt.source_id, receipt.version
        sources = tuple((r.source_id, r.version) for r in fork.public_records["sources"])
        deleted = (ref,) if spec["source_refit"] and receipt.status == "withdrawn" else ()
        fitted = tuple(r for r in sources if r not in deleted)
        rules = tuple(r["rule_id"] for r in fork.public_records["candidate_rules"]
                      if not set(deleted).intersection(map(tuple, r.get("source_refs", ()))))
        result = run_fork(fork, checkpoint, summary, HEGEL, **spec, journal_dir=journals, lane="attribution")
        if result.error and not result.exhausted:
            raise IntegrityError(result.error)
        return dict(arm_id=HEGEL, queries=result.queries, terminal=result.terminal,
                    decisions=result.decisions, ledger=result.ledger, error=result.error,
                    source_receipt=receipt, source_fit=fitted, removed_sources=deleted,
                    fitted_rules=rules, outcomes=result.rows,
                    transcript_hashes=result.transcript_hashes)

    frozen = (baseline.terminal.artifact_hash, baseline.terminal.scope_hash)
    return competition.run_attribution_matrix(
        bank, replay, query_sequence=baseline.queries, terminal_rule=frozen, fixed_order=order)


def _effects(results, witnesses, key):
    def choice(d):
        return d.action, d.execution_authorized, d.artifact_hash, d.scope_hash

    h = results[HEGEL]
    mask, zero, blanket = (results[a] for a in (
        "mask_after_payment", "no_acquisition", "invalidate_all_descendants"))
    if any(r.error for r in (h, mask, zero, blanket)):
        return
    if h.queries != mask.queries or h.ledger.diagnostic_proxy_cost != mask.ledger.diagnostic_proxy_cost:
        raise IntegrityError("masked purchases changed the diagnostic schedule")
    for decision, blinded, passive, invalid in zip(h.decisions, mask.decisions, zero.decisions, blanket.decisions):
        if not decision.execution_authorized:
            continue
        record = dict(domain=key[0], family_id=key[1], successor_kind=decision.successor_kind,
                      request_id=decision.request_id, hegel=choice(decision))
        if h.ledger.diagnostic_proxy_cost and choice(decision) != choice(blinded):
            witnesses["paid_reply"].append(dict(record, masked=choice(blinded), no_acquisition=choice(passive)))
        if choice(decision) != choice(passive) and h.ledger.diagnostic_proxy_cost:
            witnesses["no_acquisition"].append(dict(record, no_acquisition=choice(passive)))
        if choice(decision) != choice(invalid):
            # Match the retained consumer to an actually surviving proof and
            # to the blanket suspension, not merely to a different utility.
            req = next(t.arguments[0] for t in h.trace if t.operation == "successor"
                       and t.arguments[0]["request_id"] == decision.request_id)
            consumer = req["consumer_id"]
            kept = h.supports.get(consumer, ())
            if consumer in blanket.suspended and consumer not in h.suspended and kept:
                witnesses["independent_support"].append(
                    dict(record, invalidate_all=choice(invalid), consumer_id=consumer, retained_proofs=kept))


def _applicable(arm, domain):
    return arm != "native_2B" or domain == "warehouse_preflight"


def _public_tape(result):
    """Publish replay inputs once per cell. Private verdicts stay in the outcome rows."""
    steps = []
    for t in result.trace:
        if t.operation == "initialize":
            bank, records = t.arguments
            inputs = (bank.bank_sha256, records)
        else:
            inputs = t.arguments
        steps.append(dict(operation=t.operation, inputs=inputs, digest=t.digest))
    return steps


class _Experiment:
    def __init__(self, adapters, assignments, journal_dir, phase, smoke, skip_g5):
        self.adapters = adapters
        self.assignments = assignments
        self.journals = Path(journal_dir)
        self.labels = (*pf.ACTIVE_ARMS, *pf.ACTIVE_ABLATIONS, REFS[1])
        self.banks = {}
        self.summaries = {}
        self.rows = {name: [] for name in self.labels}
        self.proxy, self.cpu = Counter(), Counter()
        self.tapes = {}
        self.skip_g5 = skip_g5
        self.report = dict(
            protocol=pf.PROTOCOL_NAME, phase=phase, dev_contract_smoke=smoke,
            domains=list(adapters), cells=CELLS, arms=pf.ACTIVE_ARMS, ablations=pf.ACTIVE_ABLATIONS,
            tier=TIER, tokenizer=TOKENIZER_CONVENTION, caps=CAPS, assignments=assignments,
            selection={}, physical_prefix_proxy=0, physical_prefix_online_cpu_sec=0.,
            applicability={a: {d: _applicable(a, d) for d in adapters} for a in self.labels},
            parity=_empty_parity(), measurements=[], g5_skipped=skip_g5,
            governance=[], attribution=[], forks=[], stopped=False, errors=[], public_transcripts=[],
            witnesses={"paid_reply": [], "independent_support": [], "no_acquisition": []},
        )

    def _build(self, row):
        domain, family = row["domain"], row["family_id"]
        key = domain, family, TIER
        if key not in self.banks:
            bank, summary = _bank(self.adapters[domain], row)
            self.banks[key] = bank
            self.summaries[key] = summary
            self.report["physical_prefix_proxy"] += summary["prefix_proxy_cost"]
            self.report["physical_prefix_online_cpu_sec"] += summary["prefix_online_cpu_sec"]
        return self.banks[key], self.summaries[key]

    def train(self, rosters):
        # Finish development in all domains before touching a controlled checkpoint.
        self.journals.mkdir(parents=True, exist_ok=True)
        for domain, families in rosters.items():
            started = time.monotonic()
            dev = {r["family_id"]: self._build(r) for r in families}
            _progress(domain, "development_banks", started, families=len(dev))
            # A resumed run must not use new CPU tie breaks to pick a different
            # policy, which would change its purchase identities.
            inputs = pf.strict_sha256((pf.PROTOCOL_VERSION, _json(families),
                                       [bank.bank_sha256 for bank, _ in dev.values()]))
            path = self.journals / f"{domain}.selection.json"
            if path.exists():
                snapshot = json.loads(path.read_bytes())
                seal.assert_not_sealed_manifest(snapshot, context="development selection")
                if snapshot.pop("sha256") != pf.strict_sha256(snapshot) or snapshot["inputs"] != inputs:
                    raise IntegrityError("development freeze does not match the selected roster and banks")
                selected = snapshot["policies"]
                _progress(domain, "selection_restored", started, selectors=len(selected))
            else:
                selected = _select_domain(self.adapters[domain], families, dev)
                snapshot = dict(inputs=inputs, policies=selected)
                _persist(path, dict(snapshot, sha256=pf.strict_sha256(snapshot)))
            self.report["selection"][domain] = selected
            for arm, selection in selected.items():
                if selection["winner"] is None:
                    raise IntegrityError(f"{domain} {arm} has no complete development policy")
        self.report["frozen_policy_sha256"] = pf.strict_sha256({
            d: {a: (s["winner"], s.get("fixed_acquisition")) for a, s in arms.items()}
            for d, arms in self.report["selection"].items()})

    def _record(self, key, label, result):
        self.rows[label].extend(result.rows)
        self.proxy[label] += result.ledger.post_checkpoint_proxy_cost
        self.cpu[label] += result.ledger.post_checkpoint_online_cpu_sec
        self.report["forks"].append(dict(
            domain=key[0], family_id=key[1], withdrawal_level=key[3], diagnostic_level=key[4],
            arm_id=label, ledger=result.ledger, wall_sec=result.wall_sec, terminal=result.terminal,
            worker_cpu_sec=result.worker_cpu_sec,
            decisions=result.decisions, transcript_hashes=result.transcript_hashes,
            operations=[t.operation for t in result.trace], queries=result.queries, error=result.error,
            suspended=result.suspended, restored=result.restored, exhausted=result.exhausted))
        if result.governance:
            self.report["governance"].append(result.governance)
        if label == HEGEL:
            self.report["public_transcripts"].append(dict(
                domain=key[0], family_id=key[1], withdrawal_level=key[3], diagnostic_level=key[4],
                transitions=_public_tape(result)))

    def _cell(self, bank, summary, cell):
        domain = bank.domain
        key = domain, bank.family_id, TIER, *cell
        adapter = self.adapters[domain]
        selected = self.report["selection"][domain]
        order = selected.get("fixed_order", {}).get("fixed_acquisition", {}).get("order", ())
        results = {}
        # Run both independently constructed exact references first. No later
        # arm can purchase an observation after a pre-cap parity discrepancy.
        for label in dict.fromkeys((HEGEL, *REFS, *self.labels)):
            if not _applicable(label, domain):
                continue
            ablation = label if label in pf.ACTIVE_ABLATIONS else "none"
            arm = HEGEL if ablation != "none" else label
            fork = _materialize(adapter, bank, cell, arm, ablation)
            expected = None
            if label in REFS and not results[HEGEL].exhausted:
                expected = results[HEGEL].transcript_hashes
            result = run_fork(
                fork, bank, summary, arm, ablation_id=ablation, journal_dir=self.journals,
                candidate=selected.get(arm, {}).get("winner"), expected=expected,
                fixed_order=order if ablation == "fixed_acquisition" else ())
            self._record(key, label, result)
            results[label] = result
            if expected is not None:
                parity = self.report["parity"][label]
                parity["comparisons"] += len(result.trace)
                if result.error.startswith("semantic mismatch"):
                    parity["mismatches"] += 1
            if result.error and not result.exhausted:
                raise IntegrityError(result.error)
        h = results[HEGEL]
        self.tapes.setdefault(key[:2], []).append(h)
        if cell == ("genuine", "informative"):
            _effects(results, self.report["witnesses"], key)
        if not h.exhausted:
            self.report["attribution"].append(dict(
                domain=domain, family_id=bank.family_id, withdrawal_level=cell[0], diagnostic_level=cell[1],
                matrix=_attribution(adapter, bank, summary, cell, h, order, self.journals)))

    def run(self, dev):
        try:
            self.train(dev)
            for row in self.assignments:
                started = time.monotonic()
                bank, summary = self._build(row)
                if row["phase"] != "development":
                    _progress(bank.domain, "bank", started, family=bank.family_id)
                for label in self.labels:
                    if _applicable(label, bank.domain):
                        self.proxy[label] += summary["prefix_proxy_cost"]
                        self.cpu[label] += summary["prefix_online_cpu_sec"]
                for cell in CELLS:
                    self._cell(bank, summary, cell)
                _progress(bank.domain, "family_complete", started, family=bank.family_id)
            if not self.skip_g5:
                started = time.monotonic()
                _progress("all", "G5_started", started)
                self.report["measurements"] = run_g5_paired_benchmark(
                    self.tapes, parity=self.report["parity"])
                _progress("all", "G5_finished", started, pairs=len(self.report["measurements"]))
        except seal.SealedSeedError:
            raise
        except _CapExceeded as exc:
            self.report["g5_incomplete"] = str(exc)
        except Exception as exc:
            self.report["stopped"] = True
            self.report["errors"].append(f"{type(exc).__name__}: {exc}")
        return self._score()

    def _score(self):
        report = self.report
        for label, outcomes in self.rows.items():
            done = {(o.domain, o.family_id, o.withdrawal_level, o.diagnostic_level, o.successor_kind)
                    for o in outcomes}
            for row in self.assignments:
                if not _applicable(label, row["domain"]):
                    continue
                for cell, kind in product(CELLS, pf.SUCCESSOR_KINDS):
                    slot = (row["domain"], row["family_id"], *cell, kind)
                    if slot not in done:
                        outcomes.append(_missing((*slot[:2], TIER, *cell), label, kind))
        for effect, evidence in report["witnesses"].items():
            counts = Counter(r["domain"] for r in evidence)
            report[effect + "_effects_by_domain"] = {d: counts[d] for d in self.adapters}
        mismatches = sum(v["mismatches"] for v in report["parity"].values())
        checks = [
            metrics.evaluate_g2(self.rows[HEGEL], self.banks, integrity_failures=len(report["errors"]),
                                pre_cap_parity_mismatches=mismatches, governance_checks=report["governance"]),
            metrics.evaluate_g3(self.rows, self.banks,
                                paid_reply_effects_by_domain=report["paid_reply_effects_by_domain"],
                                independent_support_effects_by_domain=report["independent_support_effects_by_domain"]),
            metrics.evaluate_g4(self.rows, self.banks, whole_horizon_proxy_by_arm=self.proxy,
                                whole_horizon_online_cpu_by_arm=self.cpu),
            metrics.evaluate_g5(report["measurements"], exact_parity_by_ref={
                ref: v["comparisons"] > 0 and v["mismatches"] == 0 and not report["stopped"]
                for ref, v in report["parity"].items()}),
        ]
        training_cpu, training_proxy = Counter(), Counter()
        for selections in report["selection"].values():
            for arm, selected in selections.items():
                training_cpu[arm] += selected["cpu_sec"]
                training_proxy[arm] += sum(r.get("total_proxy", 0) for r in selected["evaluated"])
        report["cost_including_selection"] = {
            arm: dict(training_cpu_sec=training_cpu[arm], training_proxy=training_proxy[arm],
                      total_proxy=self.proxy[arm] + training_proxy[arm],
                      total_cpu_sec=self.cpu[arm] + training_cpu[arm], requests=len(rows))
            for arm, rows in self.rows.items()}
        report.update(
            gates={g.gate: g for g in checks}, rows_by_arm=self.rows,
            whole_horizon_proxy_by_arm=dict(self.proxy), whole_horizon_online_cpu_by_arm=dict(self.cpu),
            banks=list(self.banks.values()),
            prefixes=[dict(bank_sha256=self.banks[key].bank_sha256, prefix_proxy_cost=p["prefix_proxy_cost"],
                           prefix_online_cpu_sec=p["prefix_online_cpu_sec"]) for key, p in self.summaries.items()],
            scores={arm: dict(primary=metrics.aggregate_primary_u0(rows, self.banks),
                              nine_cell=metrics.aggregate_nine_cell_u0(rows, self.banks),
                              u0=sum(metrics.next_request_u0(r, self.banks.get((r.domain, r.family_id, r.tier)))
                                     for r in rows),
                              uprobe=sum(metrics.same_request_uprobe(r, self.banks.get((r.domain, r.family_id, r.tier)))
                                         for r in rows if r.paid_observations or r.physical_probe_steps),
                              missing=sum(r.missing_or_timeout for r in rows))
                    for arm, rows in self.rows.items()},
        )
        for scores in report["scores"].values():
            scores["union"] = scores["u0"] + scores["uprobe"]
        return _json(report)


def _markdown(report):
    heading = "Development contract smoke" if report["dev_contract_smoke"] else report["phase"].title()
    lines = [f"# {heading} — {pf.PROTOCOL_NAME}", ""]
    if report["phase"] == "development":
        lines += ["Development results only. These gates carry no controlled or live authorization.", ""]
    for error in report["errors"]:
        lines.extend([f"Stopped on {error}", ""])
    lines += ["| Gate | Result | Failed checks |", "|---|---|---|"]
    for gate, check in report["gates"].items():
        result = "pass" if check["passed"] else "fail"
        if gate == "G5" and report["g5_skipped"]:
            result = "skipped"
        lines.append(f"| {gate} | {result} | {', '.join(check['failures']) or '—'} |")
    lines += ["", "## Semantic parity", ""]
    for ref, counts in report["parity"].items():
        lines.append(f"- `{ref}` had {counts['mismatches']} mismatches in {counts['comparisons']} checks.")
    lines += ["", "## Assigned horizons", "",
              "| Arm or ablation | Requests | Missing | Primary U0 | Nine-cell U0 | Proxy | Online CPU (s) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for label, score in report["scores"].items():
        count = len(report["rows_by_arm"][label])
        lines.append(f"| {label} | {count} | {score['missing']} | {score['primary']['overall']} | "
                     f"{score['nine_cell']['overall']} | {report['whole_horizon_proxy_by_arm'].get(label, 0)} | "
                     f"{report['whole_horizon_online_cpu_by_arm'].get(label, 0):.6f} |")
    lines += ["", "The native planner applies only to warehouse. Each comparison horizon includes one prefix per family.",
              "", "## Hegel cell coverage", "",
              "| Withdrawal | Diagnostic | Requests | Authorized | Missing |", "|---|---|---:|---:|---:|"]
    for w, d in CELLS:
        rows = [r for r in report["rows_by_arm"][HEGEL]
                if (r["withdrawal_level"], r["diagnostic_level"]) == (w, d)]
        lines.append(f"| {w} | {d} | {len(rows)} | {sum(r['execution_authorized'] for r in rows)} | "
                     f"{sum(r['missing_or_timeout'] for r in rows)} |")
    lines += ["", "## Primary-cell decision changes", "",
              "| Domain | Paid vs masked | Paid vs passive | Independent support |", "|---|---:|---:|---:|"]
    for d in report["domains"]:
        lines.append(f"| {d} | {report['paid_reply_effects_by_domain'][d]} | "
                     f"{report['no_acquisition_effects_by_domain'][d]} | "
                     f"{report['independent_support_effects_by_domain'][d]} |")
    lines += ["", "## Attribution", "", "| Intervention | Forks | Authorized successors | Post-checkpoint proxy |",
              "|---|---:|---:|---:|"]
    for group in ("frozen_queries", "frozen_terminal", "evidence_only", "source_refit_only", "joint"):
        runs = [r["result"] for a in report["attribution"] for r in a["matrix"][group]]
        authorized = sum(d["execution_authorized"] for r in runs for d in r["decisions"])
        proxy = sum(r["ledger"]["post_checkpoint_proxy_cost"] for r in runs)
        lines.append(f"| {group} | {len(runs)} | {authorized} | {proxy} |")
    return "\n".join(lines) + "\n"


def run_experiment(adapters, *, phase="development", journal_dir, output_dir=None,
                   skip_g5=False, dev_contract_smoke=False, g1_accepted=False):
    """Inject domain modules or contract-compatible adapter objects by domain name."""
    if not adapters or set(adapters) - set(pf.ACTIVE_DOMAINS):
        raise ValueError("unknown or empty domain assignment")
    if phase not in ("development", "controlled") or (dev_contract_smoke and phase != "development"):
        raise ValueError("unsupported phase for this offline assignment")
    if phase == "controlled" and g1_accepted is not True:
        raise ValueError("controlled execution requires prior independent G1 acceptance")
    dev = {d: _roster(a, d, "development") for d, a in adapters.items()}
    if phase == "development":
        targets = dev
    else:
        targets = {d: _roster(a, d, phase) for d, a in adapters.items()}
        for domain, roster in targets.items():
            if {r["family_id"] for r in roster} & {r["family_id"] for r in dev[domain]}:
                raise ValueError("controlled family overlaps development")
    assignments = [r for roster in targets.values() for r in (roster[:1] if dev_contract_smoke else roster)]
    experiment = _Experiment(adapters, assignments, journal_dir, phase, dev_contract_smoke, skip_g5)
    with _single_core():
        report = experiment.run(dev)
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        _persist(path / "report.json", report)
        (path / "summary.md").write_text(_markdown(report), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--domains", nargs="+", default=list(pf.ACTIVE_DOMAINS))
    parser.add_argument("--phase", choices=("development", "controlled"), default="development")
    parser.add_argument("--output-dir", type=Path, default=Path("r10_offline"))
    parser.add_argument("--journal-dir", type=Path)
    parser.add_argument("--skip-g5", action="store_true")
    parser.add_argument("--dev-contract-smoke", action="store_true",
                        help="Select on eight synthetic development families, run the first family in each domain.")
    parser.add_argument("--g1-accepted", action="store_true", help="Attest independent G1 review before controlled use.")
    parser.add_argument("--seed", "--seeds", type=int, action="extend", nargs="+", default=[])
    args = parser.parse_args(argv)
    seal.assert_seeds_allowed(args.seed, context="CLI")
    if args.seed:
        parser.error("seed overrides cannot alter the frozen roster")
    domains = [d for group in args.domains for d in group.split(",")]
    seal.assert_ancestry_allowed(domains, context="CLI")
    if len(set(domains)) != len(domains) or set(domains) - set(pf.ACTIVE_DOMAINS):
        parser.error("expected unique registered domains")
    if args.phase == "controlled" and (not args.g1_accepted or args.dev_contract_smoke):
        parser.error("controlled execution requires accepted G1 and installed domain adapters")
    if args.dev_contract_smoke:
        fixture = runpy.run_path(str(ROOT / "tests/cepr_drift/test_r11_runtime.py"))["DevAdapter"]
        adapters = {d: fixture(d) for d in domains}
    else:
        try:
            adapters = {d: importlib.import_module(f"cepr_drift.suites.{d}") for d in domains}
        except ModuleNotFoundError as exc:
            parser.error(f"{exc}. Standalone development fixtures are available via --dev-contract-smoke")
    report = run_experiment(
        adapters, phase=args.phase, output_dir=args.output_dir, skip_g5=args.skip_g5,
        journal_dir=args.journal_dir or args.output_dir / "journal",
        dev_contract_smoke=args.dev_contract_smoke, g1_accepted=args.g1_accepted)
    print(_markdown(report))
    return int(report["stopped"])


if __name__ == "__main__":
    sys.exit(main())

