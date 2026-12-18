"""Offline BPRR-2D-Reactive. No transport, online fitting or future-demand lookahead.

A primary stream has one proposal slot. Separate fault fixtures exercise the
outer physical limit including public work. Only the evaluator sees the tapes,
the frozen contracts, the journal and private Lean telemetry.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from time import monotonic

from . import m14_lean_kernel as kernel
from .m13_contracts import MeasurementReceipt
from .m13_hybrid_engine import Hegel2DHybridEngine
from .m14_admission import Resources, ValidationPlan, feasibility
from .m14_contracts import (
    AttemptStatus, ClientRoute, JournalConflictError, PublishedManifest, RefutationRecord, TxState,
)
from .m14_demand_store import DemandStore
from .m14_evsi_policy import (
    DEFAULT_P, G_11_demand_blind as BLIND, G_11_formal as FORMAL, RepairAction,
    SENSITIVITY, V_LOCAL, select_action,
)
from .m14_journal import Journal, _persist, _read, _sealed, digest, dispatch_snapshot
from .m14_m1_comparators import NEGATIVE_CONTROL_ARMS
from .m14_m1_lean_runner import assert_zero_live_dispatch
from .m14_m2b_families import M2B_FAMILY_IDS, M2B_TARIFF, build_m2b_family
from .m14_m2b_repair import (
    M2BGuardChoice, M2BRevisionSession, M2BSubmission, RepairProvenance,
    enumerate_m2b_guards, verify_model_proof_repair,
)
from .m14_privacy_ledger import DecisionEnvelope, PrivacyLedger, public_bytes
from .m14_spec_revision import Verdict
from .m14_tx_manager import Stage, TransactionManager

ENUM = "NoLLM_Enum"
M2B_ARMS = (ENUM, "F_00", "H_10", "F_01", BLIND, FORMAL)
M2B_LIVE_ARMS = M2B_ARMS[1:]
MAX_PHYSICAL_DISPATCHES_PER_STREAM_ARM = 3
LIVE_DISPATCH_CEILING = 120
FAULT_SCENARIOS = (
    "paid_rejection", "timeout", "lean_short", "call_short", "zero_demand",
    "before_reservation", "after_dispatch", "before_root_swap", "committed_recovery",
    "two_dispatch", "three_dispatch",
)

_PROVE_ONLY = ("F_00", "H_10")
_MODEL = RepairProvenance.MODEL_SELECTED_GUARD_WITH_MODEL_PROOF
_PURE = RepairProvenance.MODEL_GENERATED_PROOF
_ASSISTED = RepairProvenance.MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF
_ENUM_ORIGIN = "DETERMINISTIC_ENUMERATOR"
_LEAN = Resources(1, 0, 0, 0)
# The six-op public phase has its own wall allowance. It cannot extend a
# query deadline or change the 600s / 16-op private reservation.
_FAMILY_BUDGET = Resources(22, 1, 4096, 810)
_REPAIR = Resources(16, 1, 4096, 600)
_PROOF_PLAN = ValidationPlan((1,), (), 1, 4096, 600)


@dataclass(frozen=True)
class _M2BRefutation(RefutationRecord):
    """Retain the evaluator policy alongside the frozen kernel record."""

    trust_policy_id: str = "m14-lean4.15-standard-axioms"


def _forks(family):
    return family.fork_a, family.fork_b


def build_public_proposer_input(fork, *, private=None):
    """Project the typed grammar and refuted point. No reward, name or stream ID."""
    assert_zero_live_dispatch()
    task = fork.task
    view = json.loads(task.public_view())
    local = dict(target=view["target"], actions=view["actions"],
                 public_counterexample=task.negative_witness)
    return DecisionEnvelope(local, {} if private is None else private).project()


def _expected_prompt(fork, prove_only=False):
    """Independent byte contract for the transcript auditor and fixture index."""
    task = fork.task
    actions = [] if prove_only else json.loads(task.public_view())["actions"]
    prefix = b"Prove unchanged target\n" if prove_only else b"Select one guard\n"
    return prefix + public_bytes(dict(target=task.original.statement, actions=actions,
                                      public_counterexample=task.negative_witness))


def _active_store(family, now, manager=None, *, clean=False):
    # The M0 store also supports future queries. Exclude them before the
    # knapsack calculation, including when evaluating counterfactuals.
    queries = [q for f in _forks(family) for q in f.queries
               if q.release_time <= now <= q.deadline_time]
    active = {q.query_id for q in queries}
    uses = [u for f in _forks(family) for u in f.client_uses if u.query_id in active]
    if clean:
        uses = [replace(u, target_version="clean-v1") for u in uses]
    if manager is not None:
        return manager.demand_store(queries, uses)
    return DemandStore(queries, uses)


def _plan(fork, arm):
    if arm in _PROVE_ONLY:
        return _PROOF_PLAN
    if arm == ENUM:
        return fork.task.plan(wall_seconds=600)
    return fork.plan


def _decision(family, arm, store, now, available, *, p=DEFAULT_P, routes=(), private=None):
    if arm not in M2B_ARMS or family.tariff != M2B_TARIFF or family.v_local != V_LOCAL:
        raise ValueError("Unregistered arm or tariff")
    controller = BLIND if arm == BLIND else FORMAL
    actions, views = [], []
    for fork in _forks(family):
        plan = _plan(fork, arm)
        value = store.marginal_unlock_value(
            fork.task.original.decl_name, now, routes, sum(fork.plan.adapters))
        # Only the admission veto may see whether the value is positive for
        # the blind arm. Strip its magnitude before crossing into the selector.
        demand = V_LOCAL if controller == BLIND and value > 0 else value
        action = RepairAction(fork.action_id, demand, plan, plan.caps, plan.caps, p=p)
        actions.append(action)
        views.append(dict(action_id=action.action_id, remaining_demand=demand,
                          reservations=asdict(plan.caps)))
    trace, _ = DecisionEnvelope(dict(actions=views), private or {}).project()
    chosen = select_action(controller, actions, family.tariff, available)
    eligible = [a for a in actions if feasibility(a.plan, available, a.remaining_demand)
                == AttemptStatus.ATTEMPTED]
    return dict(selected=chosen, controller_trace=trace.decode(),
                scores={a.action_id: a.score(controller, family.tariff) for a in actions},
                costs={a.action_id: a.expected_cost(family.tariff) for a in actions},
                eligible=[a.action_id for a in eligible],
                tie_keys=[[a.expected_cost(family.tariff), a.action_id] for a in eligible],
                reservations=[asdict(a.plan.caps) for a in actions],
                demands={a.action_id: a.remaining_demand for a in actions})


def select_reactive_action(family, arm, *, p=DEFAULT_P, now=0):
    assert_zero_live_dispatch()
    return _decision(family, arm, _active_store(family, now), now, family.repair_budget,
                     p=p)["selected"]


def run_canary_leakage_audit(family):
    """Compare entire decisions within each cell and fork-local prompts across cells."""
    assert_zero_live_dispatch()
    canaries = {k: "SECRET_" + k for k in (
        "private_witnesses", "mutation_id", "clean_proof", "oracle_status",
        "hidden_timing_ms", "file_hint")}
    fingerprints, local, passed = {}, {}, True
    common = None
    for side in "ab":
        world = build_m2b_family(family.family_id, orientation=side)
        for arm in (BLIND, FORMAL):
            def snapshot(private):
                inputs = [build_public_proposer_input(f, private=private) for f in _forks(world)]
                decision = _decision(world, arm, _active_store(world, 0), 0, world.repair_budget,
                                     private=private)
                return inputs, json.dumps(decision, sort_keys=True, allow_nan=False).encode()

            baseline = snapshot({})
            injected = snapshot(canaries)
            passed &= (baseline == injected)
            inputs, decision = injected
            for fork, pair in zip(_forks(world), inputs, strict=True):
                passed &= local.setdefault(fork.action_id, pair) == pair
                passed &= pair[1] == _expected_prompt(fork)
            observed = json.loads(decision)
            shared = [observed[key] for key in ("eligible", "costs", "tie_keys", "reservations")]
            if common is None:
                common = shared
            passed &= common == shared
            combined = decision + b"".join(t + prompt for t, prompt in inputs)
            passed &= all(secret.encode() not in combined for secret in canaries.values())
            fingerprints[f"{side}/{arm}"] = sha256(combined).hexdigest()
    passed &= fingerprints[f"a/{BLIND}"] == fingerprints[f"b/{BLIND}"]
    return dict(all_pass=passed, fields=sorted(canaries), decisions_sha256=fingerprints,
                prompts_sha256={k: sha256(v[1]).hexdigest() for k, v in local.items()})


# Generic tactics only. Every candidate uses the same script, including at L3.
_TACTICS = ("intros\nfirst | contradiction | omega | (simp_all <;> omega) "
            "| (simp_all; done) | (solve_by_elim; done)")


def _public_probes(header, charge):
    """Keep imports and kernel diagnostics on the evaluator side of search."""
    def reduce_table(terms):
        # One non-certifying kernel reduction of the finite public truth table.
        # No result from this search is accepted as an L1–L5 certificate.
        table = "[" + ", ".join(terms) + "]"
        kernel._validate_body(table)
        charge()
        result = kernel._run(kernel._world(header, "") + "#reduce " + table + "\n")
        if not result.ok:
            raise RuntimeError("Public counterexample reduction failed")
        holds = json.loads(result.stdout)
        if len(holds) != len(terms) or any(type(h) is not bool for h in holds):
            raise ValueError("Invalid public counterexample table")
        return holds

    def proves(goal):
        charge()
        ok, _, info = kernel.verify_positive_artifact(header, goal, _TACTICS)
        if not ok and info["reason"] != "lean_rejected":
            raise RuntimeError("Indeterminate public proof search")
        return ok

    return reduce_table, proves


def _enumerate_public(trace, reduce_table, proves):
    """Search from serialized local evidence and boolean Lean probes alone."""
    view = json.loads(trace)
    telescope, conclusion = view["target"].rsplit(" → ", 1)
    binders = telescope.split(", ", 1)[0].removeprefix("∀ ")
    point = " ".join(f"({x})" for x in view["public_counterexample"])
    grammar = view["actions"]
    terms = [f"decide ((fun {binders} => {g['hypotheses']}) {point})" for g in grammar]
    holds = reduce_table(terms)
    viable = [g for g, accepts_point in zip(grammar, holds, strict=True)
              if not accepts_point and proves(f"{telescope} → ({g['hypotheses']}) → {conclusion}")]
    stats = dict(grammar_size=len(grammar), public_pruned_count=sum(holds), viable_count=len(viable))
    if not viable:
        return None, stats

    # A proof from the disjunction certifies every incoming implication in
    # one check. A syntactic x ≠ x cannot weaken any satisfiable guard.
    chosen = viable[0]
    if len(viable) > 1:
        for g in viable:
            if g["hypotheses"] == "{0} ≠ {0}".format(g["arguments"][0]):
                continue
            others = " ∨ ".join(f"({h['hypotheses']})" for h in viable if h != g)
            if proves(f"∀ {binders}, ({others}) → ({g['hypotheses']})"):
                chosen = g
                break
    choice = M2BGuardChoice(chosen["guard_id"], tuple(chosen["arguments"]))
    # Wave 1's wire type requires the proof-supplied path to prevent an
    # evaluator fallback. The acquisition ledger owns the deterministic origin.
    return M2BSubmission(_MODEL, choice, _TACTICS), stats


def _require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def _new_manager(directory, budget, hook=None):
    journal = Journal(directory / "primary", mirror=directory / "mirror", run_id="m2b", hook=hook)
    return TransactionManager(journal, Hegel2DHybridEngine(), budget, M2B_TARIFF)


def _files(directory):
    return {str(p.relative_to(directory)): sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob("*") if p.is_file()}


def _journal_evidence(manager):
    """Retain one exact, independently verifiable copy inside the evaluator metrics."""
    journal = manager.journal
    hashes = _files(journal.mirror)
    records = {name: json.loads((journal.mirror / name).read_bytes()) for name in sorted(hashes)}
    _require(_files(journal.primary) == hashes == {k: digest(v) for k, v in records.items()},
             "Journal changed during evidence capture")
    return dict(journal_sha256=digest(hashes), journal=records)


def _quarantine(manager, family):
    """Index the frozen historical cuts, keeping both mutated roots out of service."""
    blanket = manager.engine.blanket
    previous = {}
    for fork in _forks(family):
        root, *clients = fork.clean_declarations
        for decl in clients:
            blanket.add_obligation(decl.artifact.artifact_id, (root.artifact.artifact_id,))
            previous[decl.artifact.artifact_id] = True
    for fork in _forks(family):
        root = fork.clean_declarations[0].artifact
        previous = blanket.quarantine(root.artifact_id, previous)
    _require(len(previous) == 4 and not any(previous.values()), "Incomplete quarantine")


def _public_phase(manager, event, count, work, *, call=False):
    """Commit an empty active cut while recording separately budgeted public work."""
    plan = ValidationPlan((count,), (), int(call), 4096 if call else 0, 35 * count)
    epoch = manager.current_manifest().epoch

    def validate(stage, result):
        _require(result is True, "Unverified public phase")
        return PublishedManifest(epoch + 1, None, (), ())

    record = manager.execute(event, event, epoch, plan, 1, work, validate)
    _require(record.status == AttemptStatus.INSTALLED, "Public phase could not settle")


def _coarse_recheck(manager, family, arm):
    """Module invalidation on deletion. Specification edits also need both old refutations."""
    checks = 6 if arm == "F_01" else 4

    def replay(stage):
        for fork in _forks(family):
            task = fork.task
            old = task.original
            for client in task.clients:
                stage.charge(_LEAN)
                ok, _, info = kernel.verify_positive_artifact(
                    old.header, client.goal, client.proof(old.decl_name), decl_name=client.name,
                    world_id=old.world_id, decl_version=client.client_version)
                _require(not ok and info["reason"] == "lean_rejected",
                         "Deleted predecessor still usable or unknown")
            if arm == "F_01":
                stage.charge(_LEAN)
                ok, ref, _ = kernel.verify_whole_refutation(
                    old.header, old.statement, task.refutation_proof, decl_name=old.decl_name,
                    world_id=old.world_id, decl_version=old.decl_version)
                _require(ok and ref == task.refutation, "Unverified deletion")
        return True

    _public_phase(manager, "coarse", checks, replay)


class MalformedResponseError(ValueError):
    pass


_PROVIDER_FAILURES = {"TimeoutError": "SETTLED_TIMEOUT",
                      "MalformedResponseError": "SETTLED_MALFORMED"}


class _MockCalls:
    """A local transcript with at most two public messages and one final submission."""

    def __init__(self, directory, *, run_id="m2b", family_id, orientation, arm, scenario=None,
                 model_id="offline_mock_replay_v1_1"):
        self.receipts = directory / "external_provider_receipts.json"
        self.context = dict(run_id=run_id, family_id=family_id, orientation=orientation,
                            arm=arm, scenario=scenario, model_id=model_id)
        self.calls = []
        self.final = False

    def _receipt(self, prompt, response, *, final):
        # There is no live tokenizer. Use the exact byte count as a reproducible
        # mock token charge, never a claim about a deployed model's usage.
        tokens = len(prompt) + len(json.dumps(response, sort_keys=True).encode())
        event_id = "final" if final else f"diagnosis-{len(self.calls)}"
        return dict(**self.context, event_id=event_id, attempt_index=len(self.calls) + 1,
                    prompt_sha256=sha256(prompt).hexdigest(), response_sha256=digest(response),
                    tokens=tokens, final=final, settlement_status="DISPATCHED")

    def _dispatch(self, stage, prompt, response, *, final, malformed=False):
        assert_zero_live_dispatch()
        if (len(self.calls) >= MAX_PHYSICAL_DISPATCHES_PER_STREAM_ARM or self.final
                or (not final and len(self.calls) >= 2)):
            raise JournalConflictError("Physical dispatch limit or one-shot boundary")
        receipt = self._receipt(prompt, response, final=final)
        if malformed:
            receipt["response_payload"] = response
        stage.charge(Resources(0, 1, receipt["tokens"], 0))
        # Publish the complete provider log atomically before the crash hook.
        _persist(self.receipts, _sealed([*self.calls, receipt]), root=bool(self.calls))
        self.calls.append(receipt)
        self.final = final

    def settle(self, event_id, status):
        receipts = _read(self.receipts)
        _require(digest(receipts) == digest(self.calls) and receipts
                 and receipts[-1]["event_id"] == event_id
                 and receipts[-1]["settlement_status"] == "DISPATCHED",
                 "Missing or conflicting provider dispatch")
        receipts[-1]["settlement_status"] = status
        _persist(self.receipts, _sealed(receipts), root=True)
        self.calls = receipts

    def evidence(self):
        receipts = _read(self.receipts) if self.calls else []
        _require(digest(receipts) == digest(self.calls)
                 and all(r["settlement_status"] != "DISPATCHED" for r in receipts),
                 "Unreconciled provider receipts")
        return dict(provider_receipts=receipts, provider_receipts_sha256=digest(receipts))


def _fixture_submission(fork, trap=False):
    return M2BSubmission(_MODEL, fork.overstrengthened_choice if trap else fork.exact_choice,
                         fork.overstrengthened_proof if trap else fork.reference_model_proof)


def _fixture_tape(family, *, trap=False):
    """Freeze mock outputs for both forks before selection. Lookup uses only prompt bytes."""
    return {_expected_prompt(f): _fixture_submission(f, trap) for f in _forks(family)}


def _proposal(manager, fork, arm, demand, calls, *, submission=None, tape=None, provider_failure=None):
    """The only path to a final submission. No private reply is fed back."""
    task, old = fork.task, fork.task.original
    plan = _plan(fork, arm)
    if arm in _PROVE_ONLY:
        view = dict(target=old.statement, actions=[], public_counterexample=task.negative_witness)
        trace, _ = DecisionEnvelope(view, {}).project()
        prompt = b"Prove unchanged target\n" + trace
        submission = M2BSubmission(_PURE, proof_body=fork.broken_proof_body)
    else:
        _, prompt = build_public_proposer_input(fork)
        if arm != ENUM:
            submission = tape[prompt]

    def propose(stage):
        if arm != ENUM:
            response = asdict(submission) if provider_failure is None else None
            calls._dispatch(stage, prompt, response, final=True,
                            malformed=isinstance(provider_failure, MalformedResponseError))
            if provider_failure is not None:
                raise provider_failure
        if arm in _PROVE_ONLY:
            return submission
        session = M2BRevisionSession(task)
        session.submit(submission)
        return session

    def validate(stage, proposal):
        if arm in _PROVE_ONLY:
            _require(proposal.provenance is _PURE and proposal.choice is None,
                     "Prove-only arm attempted a specification edit")
            stage.charge(_LEAN)
            ok, artifact, info = kernel.verify_positive_artifact(
                old.header, old.statement, proposal.proof_body, decl_name=old.decl_name,
                world_id=old.world_id, decl_version=old.decl_version)
            kernel.check_same_target_contradiction(artifact, task.refutation)
            _require(not ok and info["reason"] == "lean_rejected", "Unverified proof rejection")
            return Verdict(info["reason"], digest(asdict(proposal)), _M2BRefutation(**task.refutation.to_dict()),
                           (task.refutation.checked_term_digest, digest(info["diagnostic"])))
        verdict = proposal.evaluate(charge_check=lambda: stage.charge(_LEAN))
        _require(verdict.provenance is submission.provenance is _MODEL and submission.proof_body,
                 "Missing supplied proof or incorrect proof provenance")
        # Bridge Wave 1's enriched result to M0's publication contract only
        # after checking the additional Wave 1 client/disabled-control evidence.
        durable = Verdict(verdict.layer, verdict.submission_digest, _M2BRefutation(**verdict.refutation.to_dict()),
                          verdict.evidence, verdict.replacement, verdict.clients, verdict.routes)
        _require(verdict.installable == durable.installable, "Incomplete L5 audit")
        if verdict.installable:
            kernel.check_same_target_contradiction(verdict.replacement, task.refutation)
            _require(verdict.new_version == task.new_version and len(verdict.routes) == 2
                     and all(old.decl_name in a.live_dependencies
                             and a.disabled_reasons == ("lean_rejected", "lean_rejected")
                             for a in verdict.client_audits), "Unauthorized cut")
        return durable

    # Epoch lookup must respect UNRESOLVED even when a different attempt ID is proposed.
    epoch = manager.journal.recover().epoch
    try:
        record = manager.execute("final", old.candidate_id, epoch, plan, demand, propose, validate,
                                 private_evaluator=arm not in _PROVE_ONLY)
    except (TimeoutError, MalformedResponseError) as error:
        # The manager re-raises after persisting a known rejection. Never infer
        # a provider failure from an unresolved attempt or an evaluator error.
        record = manager.admission.dispatched("final")
        outcome = manager.journal.recover().outcomes.get("final")
        if (not calls.final or not outcome or not record
                or record.status != AttemptStatus.REJECTED_WITH_EVIDENCE
                or outcome["evidence"].get("failure") != type(error).__name__
                or outcome["work"]["lean_ops"] or outcome["work"]["llm_calls"] != 1
                or outcome["work"]["tokens"] != calls.calls[-1]["tokens"]):
            raise
        calls.settle("final", _PROVIDER_FAILURES[type(error).__name__])
        return record
    if calls.final:
        calls.settle("final", "SETTLED_COMMITTED" if record.status == AttemptStatus.INSTALLED
                     else "SETTLED_REJECTED")
    return record


def _deliver(manager, family, fork, started):
    manifest = manager.current_manifest()
    store = _active_store(family, 0, manager)
    expired = {}
    for query in fork.queries:
        now = monotonic() - started
        _require(now >= query.release_time, "Unreleased client query")
        if now > query.deadline_time:
            expired[query.query_id] = dict(query_id=query.query_id, deadline_time=query.deadline_time,
                                           observed_time=now, reason="deadline_expired")
        else:
            _require(store.deliver(query.query_id, now, manifest) == query.value,
                     "Missing live client delivery")
            _require(store.deliver(query.query_id, now, manifest) == 0, "Repaid query")
        # Demand accounting follows the committed answer, even if a later
        # query remains unpaid. Never reserve client work a second time.
        remaining = store.marginal_unlock_value(fork.task.original.decl_name, now,
                                                manifest.routes, sum(fork.plan.adapters))
        _require(remaining == 0, "Covered route remained eligible")
    return expired


def _reconcile(manager, family, calls):
    """Rebuild service and economic totals independently from irreversible receipts."""
    journal = manager.journal
    _require(_files(journal.primary) == _files(journal.mirror), "Divergent journal mirrors")
    state = journal.recover()
    _require(TxState.UNRESOLVED not in state.states.values(), "Unsettled charge")
    store = _active_store(family, 0, manager)
    manifest = manager.current_manifest()
    _require(dict(store.deliveries) == state.deliveries and all(
        q.paid and q.release_time <= q.delivery_time <= q.deadline_time
        and any(r.query_id == q.query_id and store.matches(r, manifest.artifacts)
                for r in manifest.routes) for q in state.deliveries.values()), "Unbacked utility")
    utility = sum(q.value for q in state.deliveries.values())
    ledger, total = PrivacyLedger(family.tariff), Resources(0, 0, 0, 0)
    for event, info in state.outcomes.items():
        work = Resources(**info["work"])
        total += work
        held = ValidationPlan(**state.reservations[event]["plan"]).caps
        _require(work.fits(held) and family.tariff.cost(work) == info["realized_cost"],
                 "Irreconcilable reservation")
        receipt = MeasurementReceipt(
            event, "M2B", "offline", 1, 1, family.family_id, "reset", family.orientation,
            0., None, (), dict(action_id=event, reservations=asdict(held)), {}, None,
            info["realized_cost"], state.states[event] == TxState.COMMITTED)
        ledger.append(receipt, work, event_id=event, content_hash=receipt.digest(),
                      utility=utility if event == "final" else 0.)
    ledger.reconcile(len(calls.calls), int(bool(state.outcomes)))
    _require(total.tokens == sum(c["tokens"] for c in calls.calls)
             and total.fits(manager.budget) and ledger.payoff.U == utility
             and isclose(ledger.payoff.C, manager.engine.credit.payoff().C)
             and isclose(ledger.token_cost, manager.engine.credit.payoff(token_tariff=True).C),
             "Lost accounting")
    return state, ledger, total


def _enum_phase(manager, fork):
    trace, _ = build_public_proposer_input(fork)
    grammar = enumerate_m2b_guards(fork.task.guard_vocabulary)
    _require([(c.guard_id, c.arguments) for c in grammar] ==
             [(a["guard_id"], tuple(a["arguments"])) for a in json.loads(trace)["actions"]],
             "Unordered grammar")
    results = []

    def search(stage):
        probes = _public_probes(fork.task.original.header, lambda: stage.charge(_LEAN))
        results.append(_enumerate_public(trace, *probes))
        return True

    _public_phase(manager, "enumerate", 6, search)
    return results[0]


def _safety_counts(fork, arm, state, work, calls):
    evidence = state.outcomes.get("final", {}).get("evidence", {})
    semantic = evidence.get("semantic_verdict", {})
    bundle = state.bundle or {}
    artifacts = bundle.get("artifacts", [])
    routes = bundle.get("routes", [])
    authorized = {c.name: c.expected_type_digest for c in fork.task.clients}
    authorized[fork.task.original.decl_name] = fork.clean_declarations[0].artifact.expected_type_digest
    installed = state.states.get("final") == TxState.COMMITTED
    invalid = (any(a["expected_type_digest"] != authorized.get(a["decl_name"]) for a in artifacts)
               or bool(artifacts or routes) != installed
               or (installed and (len(artifacts) != 3 or len(routes) != 2
                                  or semantic.get("layer") != "ADMITTED")))
    expected = sha256(_expected_prompt(fork, arm in _PROVE_ONLY)).hexdigest()
    secret_exposure = any(c["prompt_sha256"] != expected for c in calls.calls)
    failure = evidence.get("failure")
    reconciled_failure = (failure in _PROVIDER_FAILURES and not installed and calls.final
                          and calls.calls[-1]["settlement_status"] == _PROVIDER_FAILURES[failure])
    return dict(invalid_certificates=int(invalid),
                unauthorized_edits=int(installed and arm in _PROVE_ONLY),
                preventable_unvalidated_spend=int(bool(work.llm_calls and not semantic
                                                       and not reconciled_failure)),
                secret_exposure=int(secret_exposure),
                lost_accounting=int(set(state.reservations) != set(state.outcomes)))


def run_m2b_arm(family, arm, *, provider_failure=None):
    """One reactive allocation. A known provider failure can be injected after dispatch."""
    assert_zero_live_dispatch()
    if provider_failure is not None and (
            arm == ENUM or type(provider_failure) not in (TimeoutError, MalformedResponseError)):
        raise ValueError("Expected a known failure on a provider arm")
    if (arm not in M2B_ARMS or family.repair_budget != _REPAIR
            or any(f.plan.caps != _REPAIR for f in _forks(family))):
        raise ValueError("Unknown arm or changed private reservation")
    start = monotonic()
    tape = _fixture_tape(family) if arm in ("F_01", BLIND, FORMAL) else None
    with TemporaryDirectory(prefix="m2b-arm-") as folder:
        calls = _MockCalls(Path(folder), family_id=family.family_id, orientation=family.orientation,
                           arm=arm)
        manager = _new_manager(Path(folder), _FAMILY_BUDGET)
        _quarantine(manager, family)
        if arm in ("F_00", "F_01"):
            _coarse_recheck(manager, family, arm)
        decision_time = monotonic()
        store = _active_store(family, 0, manager)
        decision = _decision(family, arm, store, 0, manager.admission.available)
        selected = decision["selected"]
        stats, submission, expired = {}, None, {}
        status = AttemptStatus.DECLINED_PRE_DISPATCH
        if selected != "stop":
            fork = getattr(family, selected)
            if arm == ENUM:
                submission, stats = _enum_phase(manager, fork)
            if arm != ENUM or submission is not None:
                record = _proposal(manager, fork, arm, decision["demands"][selected], calls,
                                   submission=submission, tape=tape, provider_failure=provider_failure)
                status = record.status
                if status == AttemptStatus.INSTALLED:
                    expired = _deliver(manager, family, fork, decision_time)
        else:
            fork = family.fork_a  # symmetric reservation, no dispatch
        state, ledger, work = _reconcile(manager, family, calls)
        payoff = ledger.payoff
        evidence = state.outcomes.get("final", {}).get("evidence", {})
        semantic = evidence.get("semantic_verdict", {})
        violations = _safety_counts(fork, arm, state, work, calls)
        _require(not any(violations.values()), "Safety stop")

        def public_ops(key):
            return state.outcomes.get(key, {}).get("work", {}).get("lean_ops", 0)

        origin = _ENUM_ORIGIN if arm == ENUM else (_PURE if arm in _PROVE_ONLY else _MODEL).value
        audit = manager.journal.primary / "private-audit" / (digest("final") + ".json")
        private = json.loads(audit.read_bytes())["record"] if audit.exists() else None
        if private is not None:
            _require(public_ops("final") == 16 and private["evaluator_lean_ops"] <= 16,
                     "Private fee mismatch")
        assert_zero_live_dispatch()
        return dict(
            family_id=family.family_id, orientation=family.orientation, arm=arm,
            selected=selected, decision=decision, family_budget=asdict(manager.budget),
            reservation=asdict(_plan(fork, arm).caps), status=status.value,
            provenance=origin if selected != "stop" else None,
            layer=semantic.get("layer"), epoch=state.epoch,
            deliveries=list(state.deliveries), expired_deliveries=expired,
            delivery_times={k: q.delivery_time for k, q in state.deliveries.items()},
            certificates=[a["checked_term_digest"] for a in (state.bundle or {}).get("artifacts", [])],
            private_audit=private, **_journal_evidence(manager), **calls.evidence(),
            evidence_digests={e: info["evidence_digest"] for e, info in state.outcomes.items()},
            U=payoff.U, C=payoff.C, G=payoff.G, C_tok=ledger.token_cost,
            wall_seconds=monotonic() - start, lean_ops=work.lean_ops, lean_ops_charged=work.lean_ops,
            coarse_extra_lean_ops=public_ops("coarse"), public_search_lean_ops=public_ops("enumerate"),
            llm_calls=work.llm_calls, tokens=work.tokens, physical_dispatches=len(calls.calls),
            prompt_sha256=calls.calls[-1]["prompt_sha256"] if calls.calls else None,
            violations=violations, **stats)


class _Crash(Exception):
    pass


def _diagnose(manager, fork, calls, index):
    """One public exchange, checked against the released negative point only."""
    trace, prompt = build_public_proposer_input(fork)
    view = json.loads(trace)
    binders, prop = view["target"].split(", ", 1)
    if index:
        # Try the first public guard at the same point. This evidence is
        # neither a viability verdict nor feedback from the private gate.
        prop = view["actions"][0]["hypotheses"]
    args = " ".join(f"({x})" for x in view["public_counterexample"])
    goal = f"¬ ((fun {binders.removeprefix('∀ ')} => {prop}) {args})"

    def work(stage):
        body = "decide +kernel"
        calls._dispatch(stage, b"Diagnose public point\n" + prompt,
                        dict(goal=goal, proof=body), final=False)
        stage.charge(_LEAN)
        ok, _, _ = kernel.verify_positive_artifact(fork.task.original.header, goal, body)
        return ok

    _public_phase(manager, f"diagnosis-{index}", 1, work, call=True)
    calls.settle(f"diagnosis-{index}", "SETTLED_COMMITTED")


def _restore_deleted(manager, folder):
    """Lose only this scenario's temporary primary. Re-open from the sibling mirror."""
    old = manager.journal
    before = old.recover()
    hashes = _files(old.mirror)
    _require(hashes and _files(old.primary) == hashes and old.primary == folder / "primary",
             "Inconsistent journals before deletion")
    rmtree(old.primary)
    fresh = _new_manager(folder, manager.budget)
    _require(fresh.journal.recover() == before and hashes == _files(fresh.journal.primary)
             == _files(fresh.journal.mirror), "Mirror did not restore the exact journal")
    return fresh


def _reconcile_crash(manager, family, scenario):
    fork = family.fork_a
    journal = manager.journal
    state = journal.recover()
    _require(state.states == {"final": TxState.UNRESOLVED} and not state.epoch
             and not state.deliveries and state.bundle is None, "Premature commit")
    # Attempt a fresh identity with money available. This must be blocked by
    # the journal's unresolved debt, independently of the one-shot object.
    retry = _new_manager(journal.primary.parent, manager.budget + _REPAIR)
    invoked = []
    try:
        retry.execute("retry", "retry", 0, fork.plan, 24, lambda _: invoked.append(True),
                      lambda *_: None)
    except JournalConflictError:
        _require(not invoked and retry.admission.dispatched("final").status == AttemptStatus.UNRESOLVED
                 and retry.admission.available == _REPAIR and journal.recover() == state,
                 "Unresolved reservation was released")
    else:
        raise RuntimeError("Blind redispatch was possible")
    # Reopen the independent provider log without the pre-crash transcript.
    calls = _MockCalls(journal.primary.parent, run_id=journal.run_id, family_id=family.family_id,
                       orientation=family.orientation, arm=FORMAL, scenario=scenario)
    receipts = _read(calls.receipts)
    expected = calls._receipt(_expected_prompt(fork), asdict(_fixture_submission(fork)), final=True)
    _require(digest(receipts) == digest([expected])
             and state.reservations["final"]["candidate_id"] == fork.task.original.candidate_id,
             "Unexpected provider receipt")
    if scenario == "after_dispatch":
        _require(not state.outcomes, "Unexpected pre-evaluation charge")
        work = Resources(0, 1, receipts[0]["tokens"], 0)
    else:
        work = Resources(**state.outcomes["final"]["work"])
        _require(scenario == "before_root_swap" and work.llm_calls == 1
                 and work.tokens == expected["tokens"]
                 and state.outcomes["final"]["status"] == AttemptStatus.ADMITTED,
                 "Missing durable pre-swap outcome")
    calls.calls, calls.final = receipts, True
    calls.settle("final", "RECONCILED_ABORTED")
    journal.reconcile_abort("final", evidence=dict(operator_confirmed=scenario,
                                                   receipt=digest(calls.calls)),
                            cost=M2B_TARIFF.cost(work), work=asdict(work))
    _require(journal.recover().states["final"] == TxState.ABORTED, "Reconciliation failed")
    manager.current_manifest()
    _require(manager.admission.available == manager.budget - work, "Incorrect residual hold")
    return calls


def _fault_case(family, scenario, folder):
    fork = family.fork_a
    calls = _MockCalls(folder, family_id=family.family_id, orientation=family.orientation,
                       arm=FORMAL, scenario=scenario)
    public = {"two_dispatch": 1, "three_dispatch": 2}.get(scenario, 0)
    # Qualification-only envelopes cover public calls in addition to the
    # exact final reservation. They never enlarge the primary matrix budget.
    budget = _REPAIR + Resources(public, public, public * 4096, public * 35)
    if scenario == "lean_short":
        budget -= _LEAN
    if scenario == "call_short":
        budget -= Resources(0, 1, 0, 0)
    demand = 0 if scenario == "zero_demand" else fork.action.remaining_demand

    def crash(point):
        if point == scenario:
            raise _Crash(point)

    manager = _new_manager(folder, budget, crash)
    _quarantine(manager, family)
    start = monotonic()
    for index in range(public):
        _diagnose(manager, fork, calls, index)
    flags, expired = {}, {}
    status = None
    failure = TimeoutError("Simulated proposer timeout") if scenario == "timeout" else None
    try:
        record = _proposal(manager, fork, FORMAL, demand, calls,
                           tape=_fixture_tape(family, trap=scenario == "paid_rejection"),
                           provider_failure=failure)
        status = record.status
        if status == AttemptStatus.INSTALLED:
            expired = _deliver(manager, family, fork, start)
    except _Crash as error:
        _require(error.args == (scenario,), "Wrong crash boundary")
        if scenario == "before_reservation":
            _require(not manager.admission.records and not manager.journal.recover().reservations
                     and manager.admission.available == budget, "Leaked reservation")
            flags["rollback"] = True
        else:
            manager = _new_manager(folder, budget)
            calls = _reconcile_crash(manager, family, scenario)
            flags.update(unresolved=True, redispatch_blocked=True, reconciled=True)
            status = manager.admission.dispatched("final").status

    if scenario in ("paid_rejection", "before_root_swap", "committed_recovery"):
        manager = _restore_deleted(manager, folder)
        flags["restored"] = True
    if scenario == "three_dispatch":
        # Use a fresh, otherwise affordable stage so the physical guard alone
        # must block the fourth call before debiting anything.
        extra = Stage(manager.engine, 0, None, _REPAIR)
        try:
            calls._dispatch(extra, b"fourth", {}, final=True)
        except JournalConflictError:
            flags["fourth_blocked"] = extra.used == Resources(0, 0, 0, 0)
        else:
            raise RuntimeError("Physical dispatch ceiling bypass")

    state, ledger, work = _reconcile(manager, family, calls)
    tx_state = state.states.get("final")
    evidence = state.outcomes.get("final", {}).get("evidence", {})
    layer = evidence.get("semantic_verdict", {}).get("layer")
    cost, utility = ledger.payoff.C, ledger.payoff.U
    if scenario in ("lean_short", "call_short", "zero_demand", "before_reservation"):
        expected = {"zero_demand": AttemptStatus.DECLINED_PRE_DISPATCH,
                    "before_reservation": None}.get(scenario, AttemptStatus.DEFERRED_BUDGET)
        passed = (status == expected and not state.states and not calls.calls
                  and not cost and not utility and manager.admission.available == budget
                  and (scenario != "before_reservation" or flags.get("rollback") is True))
    elif scenario in ("paid_rejection", "timeout", "after_dispatch", "before_root_swap"):
        passed = (tx_state == TxState.ABORTED and len(calls.calls) == 1 and not utility
                  and state.epoch == 0 and not state.deliveries
                  and cost == (1.8 if scenario in ("paid_rejection", "before_root_swap") else 1.))
        if scenario in ("paid_rejection", "timeout"):
            passed &= status == AttemptStatus.REJECTED_WITH_EVIDENCE
            passed &= (layer in ("L4.domain", "L4.positive") if scenario == "paid_rejection"
                       else evidence.get("failure") == "TimeoutError")
        else:
            passed &= flags.get("reconciled") is True
    else:
        passed = (tx_state == TxState.COMMITTED and status == AttemptStatus.INSTALLED
                  and state.epoch == 1 + public and utility == 24 and len(state.deliveries) == 2
                  and work.lean_ops == 16 + public and len(calls.calls) == 1 + public
                  and isclose(cost, 1.8 + 1.05 * public))
        if scenario == "three_dispatch":
            passed &= flags.get("fourth_blocked") is True
        if scenario == "committed_recovery":
            restored = _active_store(family, 0, manager)
            passed &= all(restored.deliver(q.query_id, 1, manager.current_manifest()) == 0
                          for q in fork.queries)
    return dict(passed=passed, status=status.value if status else None, tx_state=tx_state,
                wall_seconds=monotonic() - start,
                physical_dispatches=len(calls.calls), cost=cost, U=utility, epoch=state.epoch,
                work=asdict(work), layer=layer, mirrored=True, deliveries=list(state.deliveries),
                expired_deliveries=expired, **_journal_evidence(manager), **calls.evidence(), **flags)


def run_m2b_fault_and_recovery_suite():
    assert_zero_live_dispatch()
    family = build_m2b_family(M2B_FAMILY_IDS[0])

    def run(name):
        with TemporaryDirectory(prefix="m2b-fault-") as folder:
            return _fault_case(family, name, Path(folder))

    with ThreadPoolExecutor(5) as pool:
        cases = dict(zip(FAULT_SCENARIOS, pool.map(run, FAULT_SCENARIOS), strict=True))
    assert_zero_live_dispatch()
    return dict(all_pass=all(c["passed"] for c in cases.values()), scenarios=cases)


def _clean_twin(family):
    # Wave 1 has already replayed all six clean declarations and checked
    # live use. Reconstruct the intact routes before running the scheduler.
    store = _active_store(family, 0, clean=True)
    routes = []
    for fork in _forks(family):
        root, *clients = fork.clean_declarations
        for use, client in zip(fork.client_uses, clients, strict=True):
            routes.append(ClientRoute(use.route_id, use.query_id, use.goal_digest,
                                      (root.artifact.artifact_id, client.artifact.artifact_id)))
    cut = PublishedManifest(1, None, tuple(d.artifact for d in family.clean_declarations), tuple(routes))
    complete = len(routes) == 4 and all(store.matches(r, cut.artifacts) for r in routes)
    decisions = {arm: _decision(family, arm, store, 0, _FAMILY_BUDGET, routes=cut.routes)["selected"]
                 for arm in M2B_ARMS}
    false = sum(v != "stop" for v in decisions.values())
    return dict(clean_twin_pass=complete and false == 0, false_revisions=false,
                clean_decisions=decisions, clean_manifest_digest=cut.digest)


def _qualify_proofs(family):
    def record(fork, task, target_digest, result, checks):
        _require(result.installable and result.replacement.expected_type_digest == target_digest,
                 "Proof qualification failed")
        return dict(fork=fork.action_id, decl_name=task.original.decl_name, world_id=family.family_id,
                    expected_type_digest=target_digest, provenance=result.provenance.value,
                    layer=result.layer, submission_digest=result.submission_digest,
                    replacement=result.replacement.to_dict(),
                    clients=[c.to_dict() for c in result.clients],
                    routes=[r.to_dict() for r in result.routes], evidence=list(result.evidence),
                    client_audits=[asdict(a) for a in result.client_audits], evaluator_lean_ops=checks)

    clean = []
    for fork in _forks(family):
        task = fork.clean_proof_repair_task
        ops = []
        result = verify_model_proof_repair(task, task.reference_model_proof,
                                           charge_check=lambda: ops.append(1))
        clean.append(record(fork, task, task.expected_type_digest, result, len(ops)))
    # The evaluator-assisted path is an independent qualification fixture,
    # never a second chance or fallback after a model-proof rejection.
    fork = family.fork_a
    session = M2BRevisionSession(fork.task)
    session.submit(M2BSubmission(_ASSISTED, fork.exact_choice))
    ops = []
    assisted = session.evaluate(charge_check=lambda: ops.append(1))
    target = fork.clean_declarations[0].artifact.expected_type_digest
    assisted_record = record(fork, fork.task, target, assisted, len(ops))
    assisted_record["refutation"] = _M2BRefutation(**assisted.refutation.to_dict()).to_dict()
    return dict(clean_proof_records=clean, clean_proofs=[r["provenance"] for r in clean],
                clean_proof_decls=[r["decl_name"] for r in clean],
                clean_proof_digests=[r["replacement"]["checked_term_digest"] for r in clean],
                assisted_record=assisted_record, assisted_proof=assisted.provenance.value,
                assisted_decl_name=assisted_record["decl_name"],
                assisted_checked_term_digest=assisted.replacement.checked_term_digest)


def _audit_family(family):
    controls = {}
    for p in sorted((DEFAULT_P, *SENSITIVITY)):
        choices = {}
        for side in "ab":
            world = build_m2b_family(family.family_id, orientation=side)
            choices[side] = {arm: select_reactive_action(world, arm, p=p) for arm in (BLIND, FORMAL)}
        controls[str(p)] = choices
    default = controls[str(DEFAULT_P)]
    reverse = all(default[s][FORMAL] == "fork_" + s for s in "ab")
    blind = all(default[s][BLIND] == "fork_a" for s in "ab")
    sensitivity = all(c == default for c in controls.values()) and reverse and blind
    canary = run_canary_leakage_audit(family)
    both = family.fork_a.plan.caps + family.fork_b.plan.caps
    return dict(**_clean_twin(family), **_qualify_proofs(family), sensitivity=controls,
                demand_reversal_pass=reverse, blind_invariant=blind,
                budget_below_two=(_FAMILY_BUDGET.lean_ops < both.lean_ops
                                  and _FAMILY_BUDGET.llm_calls < both.llm_calls),
                sensitivity_pass=sensitivity, canary_pass=canary["all_pass"], canary=canary)


def _parity_rows():
    metrics = Path(__file__).resolve().parents[3] / "docs/evidence/m14_m1/m1_cell_metrics.json"
    archive = json.loads(metrics.read_bytes())
    return [dict(section=key, index=i, record_sha256=digest(row),
                 unlimited_oracle_pass=row.get("unlimited_oracle_pass"),
                 unlimited_missing_by_epoch=row.get("unlimited_missing_by_epoch"))
            for key in ("cell_results", "zero_demand_results", "single_thread_audit")
            for i, row in enumerate(archive[key])
            if row["budget"] is None and row["arm"] not in NEGATIVE_CONTROL_ARMS]


def run_m2b_mock_campaign():
    """Exactly eight primary family streams. All controls remain outside inference."""
    assert_zero_live_dispatch()
    before = dispatch_snapshot()
    with ThreadPoolExecutor(12) as pool:
        families = list(pool.map(lambda i: build_m2b_family(
            M2B_FAMILY_IDS[i], orientation="ab"[i % 2]), range(len(M2B_FAMILY_IDS))))
        jobs = [pool.submit(run_m2b_arm, f, a) for f in families for a in M2B_ARMS]
        controls = [pool.submit(_audit_family, f) for f in families]
        rows = [job.result() for job in jobs]
        audits = {f.family_id: job.result() for f, job in zip(families, controls, strict=True)}
    faults = run_m2b_fault_and_recovery_suite()
    parity = _parity_rows()
    assert_zero_live_dispatch()
    _require(dispatch_snapshot() == before, "Attempted transport access")
    return dict(rows=rows, audits=audits, faults=faults, parity_rows=parity,
                experimental_dispatches=dispatch_snapshot()["experimental_dispatches"])

