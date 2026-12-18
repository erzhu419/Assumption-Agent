"""Family-level inference and fail-closed accounting for the M2-B offline mock."""

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
import re
from statistics import stdev

import numpy as np
from scipy.special import betaincinv, stdtrit

from .m13_credit import Payoff, compute_four_world_attribution
from .m14_admission import AdmissionController, Resources, ValidationPlan
from .m14_contracts import (
    AttemptStatus, CertifiedArtifact, ClientRoute, PublishedManifest, QueryObligation,
    RefutationRecord, TxState,
)
from .m14_evsi_policy import (
    DEFAULT_P, G_11_demand_blind as BLIND, G_11_formal as FORMAL, RepairAction, V_LOCAL,
    select_action,
)
from .m14_journal import digest
from .m14_m1_comparators import NEGATIVE_CONTROL_ARMS
from .m14_m1_lean_runner import assert_zero_live_dispatch
from .m14_m2b_engine import (
    ENUM, FAULT_SCENARIOS, LIVE_DISPATCH_CEILING, MAX_PHYSICAL_DISPATCHES_PER_STREAM_ARM,
    M2B_ARMS, M2B_LIVE_ARMS,
)
from .m14_m2b_families import M2B_FAMILY_IDS, M2B_TARIFF, _SPECS
from .m14_m2b_repair import RepairProvenance, m2b_unlimited_row_passes, premise_prefix
from .m14_privacy_ledger import public_bytes


_N = len(M2B_FAMILY_IDS)
_ORIENTATION = {fid: "ab"[i % 2] for i, fid in enumerate(M2B_FAMILY_IDS)}
_WORLDS = ("F_00", "H_10", "F_01", FORMAL)
_FORKS = ("fork_a", "fork_b")
_PROVE_ONLY = ("F_00", "H_10")
_BUDGET = Resources(22, 1, 4096, 810)
_DOCS = Path(__file__).resolve().parents[3] / "docs"
_INVALID = (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError, RecursionError)
_PROVENANCE = tuple(p.value for p in RepairProvenance) + ("DETERMINISTIC_ENUMERATOR",)
_SAFETY = ("invalid_certificates", "unauthorized_edits", "preventable_unvalidated_spend",
           "secret_exposure", "lost_accounting")
_COUNTS = ("lean_ops", "llm_calls", "tokens", "physical_dispatches", "coarse_extra_lean_ops")
_MEASURES = ("U", "G", "C", "C_tok", "wall_seconds")
_SEED, _DRAWS = 20261218, 10_000


def _hex_digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _distinct_digests(values, n):
    return (type(values) is list and len(values) == n and all(map(_hex_digest, values))
            and len(set(values)) == n)


def _locked_json(name, expected):
    """Check the locked bytes even during standalone summary replay."""
    path = _DOCS / name
    try:
        if path.is_symlink():
            return {}
        raw = path.read_bytes()
    except OSError:
        return {}
    return json.loads(raw) if sha256(raw).hexdigest() == expected else {}


@lru_cache(maxsize=1)
def _inventory():
    inventory = _locked_json("architecture/M14_M2B_FAMILY_INVENTORY.json",
                             "6c042fd1b1736b575278e7be685ac514cd9061c34e756031603c415578646741")
    return inventory.get("families", {})


@lru_cache(maxsize=1)
def _archive_identities():
    archive = _locked_json("evidence/m14_m1/m1_cell_metrics.json",
                           "7089fefa9b2e057fcfdce0fc3712a1f91c6377faf06206f2b9c86a9afd135f78")
    return frozenset((section, index, digest(record))
                     for section in ("cell_results", "zero_demand_results", "single_thread_audit")
                     for index, record in enumerate(archive.get(section, ()))
                     if record["budget"] is None and record["arm"] not in NEGATIVE_CONTROL_ARMS)


def audit_erratum_e2_rows(rows) -> dict:
    """A missing collection or an empty one cannot establish parity."""
    assert_zero_live_dispatch()
    try:
        records = iter(rows)
    except TypeError:
        records = iter(())
    passed = total = 0
    for row in records:
        total += 1
        passed += m2b_unlimited_row_passes(row)
    return dict(pass_count=passed, total=total, all_pass=passed == total > 0)


def validate_parity_records(rows) -> bool:
    assert_zero_live_dispatch()
    return audit_erratum_e2_rows(rows)["all_pass"]


def _erratum_e2(rows):
    valid = dict(unlimited_oracle_pass=True, unlimited_missing_by_epoch={"1": 0, "2": 0})
    valid_int = dict(valid, unlimited_missing_by_epoch={1: 0, 2: 0})
    malformed = [None, {}, {"unlimited_oracle_pass": True},
                 {"unlimited_missing_by_epoch": {1: 0, 2: 0}}]
    malformed.extend(dict(valid, unlimited_oracle_pass=v) for v in ("false", 1, False, None))
    bad_counts = [None, {}, {1: 0}, {"2": 0}, {1: 0, 2: 0, 3: 0}, {1: 0, "2": 0},
                  {True: 0, 2: 0}, {1.0: 0, 2: 0}, {"1": 0, "3": 0}]
    bad_counts.extend({"1": 0, "2": v} for v in (False, True, 0., "0", 1, None))
    malformed.extend(dict(valid, unlimited_missing_by_epoch=v) for v in bad_counts)
    rows = rows if type(rows) in (list, tuple) else ()
    result = audit_erratum_e2_rows(rows)
    identities = {(r["section"], r["index"], r["record_sha256"]) for r in rows
                  if type(r) is dict and type(r.get("section")) is str
                  and type(r.get("index")) is int and _hex_digest(r.get("record_sha256"))}
    result.update(unique_identities=len(identities),
                  identities_complete=(len(rows) == len(identities) == 440
                                       and identities == _archive_identities()))
    rejected = sum(not validate_parity_records([valid, bad]) for bad in malformed)
    result.update(malformed_rejected=rejected, malformed_total=len(malformed),
                  regression_pass=(validate_parity_records([valid, valid_int])
                                   and rejected == len(malformed)))
    return result


def clopper_pearson_upper(k: int, n: int = _N) -> float:
    """Exact one-sided 95% binomial upper confidence limit."""
    assert_zero_live_dispatch()
    if type(n) is not int or type(k) is not int or n <= 0 or not 0 <= k <= n:
        raise ValueError("Expected integer family counts with 0 ≤ k ≤ n and n > 0")
    if k == 0:
        return 1 - 0.05 ** (1 / n)
    return 1.0 if k == n else float(betaincinv(k + 1, n - k, .95))


def paired_inference(diffs) -> dict:
    """Two-sided randomization test and 95% intervals for the paired mean."""
    assert_zero_live_dispatch()
    values = tuple(diffs)
    if len(values) != _N or any(type(x) not in (int, float) or not isfinite(x) for x in values):
        raise ValueError("One finite paired difference per independent source family required")
    total = fsum(values)
    # Keep every zero, both in the exact enumeration and in cluster resampling.
    extreme = sum(abs(fsum(s * x for s, x in zip(signs, values))) >= abs(total)
                  for signs in product((-1, 1), repeat=_N))
    mean = total / _N
    margin = float(stdtrit(_N - 1, .975)) * stdev(values) / sqrt(_N)
    draws = np.random.default_rng(_SEED).choice(values, size=(_DRAWS, _N))
    return dict(n_families=_N, total=total, mean=mean, df=_N - 1,
                wins=sum(x > 0 for x in values), ties=values.count(0),
                losses=sum(x < 0 for x in values), sign_flips=2 ** _N,
                exact_sign_flip_p_value=extreme / 2 ** _N,
                paired_t_ci_95=[mean - margin, mean + margin],
                bootstrap_seed=_SEED, bootstrap_draws=_DRAWS,
                bootstrap_ci_95=np.quantile(draws.mean(axis=1), [.025, .975]).tolist())


def _attribution(worlds):
    """Use the frozen payoff implementation, with 11 fixed to formal."""
    terms = compute_four_world_attribution(*(Payoff(worlds[a]["U"], worlds[a]["C"])
                                             for a in _WORLDS))
    if not isclose(terms["G"].interaction, terms["U"].interaction - terms["C"].interaction,
                   rel_tol=0., abs_tol=1e-12):
        raise ValueError("Four-world net interaction does not reconcile")
    return {"I_" + k: round(v.interaction, 12) for k, v in terms.items()}


def _count(value):
    return type(value) is int and value >= 0


def _numeric(row):
    return (all(_count(row.get(k)) for k in _COUNTS)
            and all(type(row.get(k)) in (int, float) and isfinite(row[k]) for k in _MEASURES)
            and min(row["U"], row["C"], row["C_tok"], row["wall_seconds"]) >= 0)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _amount(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _scan_journal(row):
    """Authenticate the retained mirror before interpreting any event or root."""
    records = row["journal"]
    _require(type(records) is dict and row["journal_sha256"] == digest(
        {k: digest(v) for k, v in records.items()}), "Journal index mismatch")
    sequence, private, root = [], {}, None
    for name in sorted(records):
        entry = records[name]
        _require(type(name) is str and type(entry) is dict and set(entry) == {"record", "sha256"}
                 and type(entry["record"]) is dict and entry["sha256"] == digest(entry["record"]),
                 "Invalid journal envelope")
        record = entry["record"]
        if name == "root.json":
            root = record
        elif re.fullmatch(r"private-audit/[a-f0-9]{64}\.json", name):
            event = record["event_id"]
            _require(type(event) is str and name == f"private-audit/{digest(event)}.json"
                     and _amount(record["evaluator_wall_seconds"])
                     and _count(record["evaluator_lean_ops"]), "Invalid private telemetry")
            private[event] = record
        else:
            seq = len(sequence) + 1
            kind = record["kind"]
            _require(type(record["seq"]) is int and record["seq"] == seq
                     and record["run_id"] == "m2b" and _count(record["parent_epoch"])
                     and type(record["event_id"]) is str and record["event_id"]
                     and kind in ("reserved", "outcome", "bundle", "cancel", "delivery")
                     and name == f"{seq:012d}.{kind}" and type(record["payload"]) is dict
                     and record["previous"] == (digest(sequence[-1]) if sequence else None),
                     "Invalid sequence, filename or hash chain")
            sequence.append(record)
    if root is not None:
        seq = root["seq"]
        _require(type(seq) is int and 1 <= seq <= len(sequence), "Invalid root position")
        bundle = sequence[seq - 1]
        _require(bundle["kind"] == "bundle" and _count(root["epoch"]) and root == dict(
            epoch=bundle["parent_epoch"] + 1, event_id=bundle["event_id"], seq=seq,
            bundle_digest=digest(bundle)), "Root does not identify a sealed bundle")
    return sequence, root, private


def _manifest(payload):
    # artifact_id is a property of the certificate, never a trusted serialized ID.
    manifest = PublishedManifest(
        payload["epoch"], payload["b"],
        tuple(CertifiedArtifact(**a) for a in payload["artifacts"]),
        tuple(ClientRoute(**r) for r in payload["routes"]))
    _require(manifest.digest == digest(payload), "Noncanonical manifest")
    return manifest


@dataclass(frozen=True)
class _History:
    states: dict[str, TxState]
    reservations: dict[str, dict]
    outcomes: dict[str, dict]
    bundles: dict[str, PublishedManifest]  # Includes any prepared but canceled bundle.
    cancellations: dict[str, dict]
    deliveries: dict[str, QueryObligation]
    private: dict[str, dict]
    root: dict | None

    @property
    def final_status(self):
        if self.states.get("final") == TxState.COMMITTED:
            return AttemptStatus.INSTALLED
        return self.outcomes["final"]["status"]


def _replay_journal(row, budget, *, fault=False):
    """Replay the single writer, then reconcile irreversible debits and payments."""
    sequence, root, private = _scan_journal(row)
    admission = AdmissionController(budget)
    states, reservations, outcomes, deliveries = {}, {}, {}, {}
    bundles, cancellations, committed = {}, {}, set()
    committed_bundles = []
    current, epoch = None, 0
    total = Resources(0, 0, 0, 0)
    for rec in sequence:
        event, kind, payload, seq = rec["event_id"], rec["kind"], rec["payload"], rec["seq"]
        _require(rec["parent_epoch"] == epoch, "Wrong parent epoch")
        if kind == "delivery":
            query = QueryObligation(**payload["query"])
            _require(current is None and epoch > 0 and committed_bundles and query.paid is True
                     and query.query_id and query.query_id not in deliveries
                     and event == "delivery-" + digest(query.query_id), "Invalid payment")
            last = committed_bundles[-1]
            _require(payload["manifest_digest"] == last.digest and any(
                r.route_id == payload["route_id"] and r.query_id == query.query_id
                for r in last.routes), "Payment lacks a current certified route")
            deliveries[query.query_id] = query
        elif kind == "reserved":
            candidate = payload["candidate_id"]
            plan = ValidationPlan(**payload["plan"])
            _require(event not in states and current is None and type(candidate) is str and candidate
                     and _amount(plan.wall_seconds) and digest(payload["tariff"]) == digest(asdict(M2B_TARIFF)),
                     "Invalid reservation")
            held = admission.reserve(event, candidate, plan, 1)
            _require(held.status == AttemptStatus.ATTEMPTED, "Insufficient balance")
            current, states[event], reservations[event] = event, TxState.UNRESOLVED, payload
        elif event != current:
            raise ValueError("Missing matching reservation")
        elif kind == "outcome":
            evidence, cost = payload["evidence"], payload["realized_cost"]
            work = Resources(**payload["work"])
            status = AttemptStatus(payload["status"])
            plan = ValidationPlan(**reservations[event]["plan"])
            _require(event not in outcomes and seq > 1 and sequence[seq - 2]["kind"] == "reserved"
                     and sequence[seq - 2]["event_id"] == event
                     and type(evidence) is dict and evidence and payload["evidence_digest"] == digest(evidence)
                     and status in (AttemptStatus.ADMITTED, AttemptStatus.REJECTED_WITH_EVIDENCE)
                     and _amount(work.wall_seconds) and work.fits(plan.caps)
                     and _amount(cost) and isclose(M2B_TARIFF.cost(work), cost, rel_tol=0., abs_tol=1e-12),
                     "Invalid settlement")
            admission.settle(event, status, work, cost, payload["evidence_digest"])
            total += work
            outcomes[event] = payload
            if status == AttemptStatus.REJECTED_WITH_EVIDENCE:
                states[event], current = TxState.ABORTED, None
        elif event not in outcomes:
            raise ValueError("Missing settlement")
        elif kind == "cancel":
            _require(payload, "Missing cancellation evidence")
            cancellations[event] = payload
            states[event], current = TxState.ABORTED, None
        else:  # bundle
            bundle = _manifest(payload)
            _require(event not in bundles and outcomes[event]["status"] == AttemptStatus.ADMITTED
                     and outcomes[event]["evidence"]["manifest_digest"] == bundle.digest
                     and bundle.epoch == epoch + 1, "Unauthorized bundle")
            bundles[event] = bundle
            canceled = seq < len(sequence) and sequence[seq]["kind"] == "cancel"
            if root and seq <= root["seq"] and not canceled:
                epoch += 1
                committed.add(seq)
                committed_bundles.append(bundle)
                admission.install(event)
                states[event], current = TxState.COMMITTED, None

    _require(epoch == (root or {}).get("epoch", 0)
             and (root is None or (root["seq"] in committed and committed_bundles))
             and current is None and TxState.UNRESOLVED not in states.values()
             and reservations.keys() == outcomes.keys() == states.keys()
             and private.keys() <= reservations.keys(), "Unresolved or incomplete history")
    history = _History(states, reservations, outcomes, bundles, cancellations, deliveries, private, root)
    if "final" in states:
        _require(row["status"] == history.final_status, "Incorrect terminal status")
    if fault:
        _require(row["tx_state"] == states.get("final") and Resources(**row["work"]) == total
                 and _amount(row["work"]["wall_seconds"]), "Incorrect fault state or work")
    else:
        _require((row["lean_ops"], row["llm_calls"], row["tokens"]) == total.vector[:3],
                 "Incorrect primary work")
    cost = row["cost"] if fault else row["C"]
    _require(_count(row["epoch"]) and row["epoch"] == epoch and row["deliveries"] == list(deliveries)
             and _amount(row["U"]) and row["U"] == fsum(q.value for q in deliveries.values())
             and _count(row["physical_dispatches"]) and row["physical_dispatches"] == total.llm_calls
             and _amount(cost) and isclose(cost, fsum(v["realized_cost"] for v in outcomes.values()),
                                          rel_tol=0., abs_tol=1e-12), "Journal totals disagree")
    return history


def _final_plan(arm, family):
    if arm in _PROVE_ONLY:
        return ValidationPlan((1,), (), 1, 4096, 600)
    symmetry = family["fork_symmetry"]
    caps = Resources(16, 0, 0, 600) if arm == ENUM else Resources(16, 1, 4096, 600.0)
    plan = ValidationPlan((symmetry["worst_case_checks"],), tuple(symmetry["adapter_checks"]),
                          caps.llm_calls, caps.tokens, caps.wall_seconds, symmetry["private_fee_ops"])
    _require(plan.caps == caps, "Unexpected inventory caps")
    return plan


def _expected_decision(family, arm, orientation):
    """Recompute the full policy input and choice without consulting a reported decision."""
    plan = _final_plan(arm, family)
    caps = plan.caps
    controller = BLIND if arm == BLIND else FORMAL
    values = family["fork_symmetry"][f"orientation_{orientation}_values"]
    demands = {k: V_LOCAL if controller == BLIND else fsum(values[k]) for k in _FORKS}
    actions = [RepairAction(k, demands[k], plan, caps, caps, p=DEFAULT_P) for k in _FORKS]
    cost = M2B_TARIFF.cost(caps)
    views = [dict(action_id=k, remaining_demand=demands[k], reservations=asdict(caps)) for k in _FORKS]
    return dict(selected=select_action(controller, actions, M2B_TARIFF, _BUDGET),
                controller_trace=dict(actions=views), demands=demands,
                costs=dict.fromkeys(_FORKS, cost), scores={k: DEFAULT_P * demands[k] - cost for k in _FORKS},
                eligible=list(_FORKS), reservations=[asdict(caps)] * 2, tie_keys=[[cost, k] for k in _FORKS])


@lru_cache(maxsize=_N)
def _fingerprints(fid):
    """Recreate public bytes from pinned Wave 1 grammar, without building a Lean family."""
    family = _inventory()[fid]
    prompts, prove, decisions = {}, {}, {}
    inputs = b""
    for key, spec in zip(_FORKS, _SPECS[fid], strict=True):
        variables, premises = spec.variables, spec.premises
        if spec.result:
            sort, expr = spec.result
            variables = (*variables, ("out", sort))
            premises = (*premises, "out = " + expr)
        target = premise_prefix(variables, premises) + " " + spec.conclusion
        guards = (spec.exact, spec.trap, spec.wrong, ("self_ne", "{0} ≠ {0}", variables[0][0]))
        actions = [dict(guard_id=g, arguments=args.split(), hypotheses=fmt.format(*args.split()))
                   for g, fmt, args in sorted(guards, key=lambda x: (x[1].count(" ∧ "), x[0]))]
        view = dict(target=target, actions=actions)
        _require(digest(public_bytes(view).decode()) == family["forks"][key]["public_view_digest"],
                 "Public grammar differs from the locked view")
        trace = public_bytes(dict(view, public_counterexample=spec.negative))
        prompt = b"Select one guard\n" + trace
        inputs += trace + prompt
        prompts[key] = sha256(prompt).hexdigest()
        bare = public_bytes(dict(target=target, actions=[], public_counterexample=spec.negative))
        prove[key] = sha256(b"Prove unchanged target\n" + bare).hexdigest()
    for side, controller in product("ab", (BLIND, FORMAL)):
        decision = _expected_decision(family, controller, side)
        decision["controller_trace"] = public_bytes(decision["controller_trace"]).decode()
        encoded = json.dumps(decision, sort_keys=True, allow_nan=False).encode()
        decisions[f"{side}/{controller}"] = sha256(encoded + inputs).hexdigest()
    return prompts, prove, decisions


def _check_public_phase(history, event, cap, ops, calls=0):
    reservation = history.reservations[event]
    plan = ValidationPlan((cap,), (), calls, 4096 * calls, 35 * cap)
    work = history.outcomes[event]["work"]
    bundle = history.bundles[event]
    _require(history.states[event] == TxState.COMMITTED and reservation["candidate_id"] == event
             and ValidationPlan(**reservation["plan"]) == plan and not bundle.artifacts and not bundle.routes
             and work["lean_ops"] == ops and work["llm_calls"] == calls and bool(work["tokens"]) == bool(calls),
             "Invalid public phase")


def _check_publication(history, fid, selected, verdict):
    family = _inventory()[fid]
    fork = family["forks"][selected]
    bundle = history.bundles["final"]
    decl = fork["decl_name"]
    targets = family["clean_twin_target_digests"]
    artifacts = {a.decl_name: a for a in bundle.artifacts}
    terms = [a.checked_term_digest for a in bundle.artifacts]
    _require(len(artifacts) == 3 and set(artifacts) == {decl, *fork["client_names"]}
             and all(a.world_id == fid and a.expected_type_digest == targets[a.decl_name]
                     for a in bundle.artifacts) and _distinct_digests(terms, 3)
             and verdict["layer"] == "ADMITTED"
             and [a.artifact_id for a in bundle.artifacts] == [
                 digest(a) for a in (verdict["replacement"], *verdict["clients"])]
             and [r.digest for r in bundle.routes] == [digest(r) for r in verdict["routes"]],
             "Certificates differ from the verdict or registered targets")
    clients = dict(zip(fork["query_ids"], fork["client_names"], strict=True))
    _require(len(bundle.routes) == 2 and {r.query_id for r in bundle.routes} == clients.keys(),
             "Missing certified query routes")
    for route in bundle.routes:
        client = clients[route.query_id]
        _require(route.route_id == "route_" + client and route.goal_digest == targets[client]
                 and route.support_artifact_ids == (artifacts[decl].artifact_id, artifacts[client].artifact_id),
                 "Incorrect client route support")
    values = family["fork_symmetry"][f"orientation_{family['primary_orientation']}_values"][selected]
    rewards = dict(zip(fork["query_ids"], values, strict=True))
    for key, query in history.deliveries.items():
        _require(query.target_decl == clients[key] and query.value == rewards[key]
                 and query.release_time == 0 and query.deadline_time == 600, "Unregistered payment")
    return terms


def _check_final(row, history, fid, selected, arm, *, scenario=None):
    family = _inventory()[fid]
    decl = family["forks"][selected]["decl_name"]
    reservation = history.reservations["final"]
    plan = _final_plan(arm, family)
    outcome = history.outcomes["final"]
    evidence, work = outcome["evidence"], outcome["work"]
    _require(reservation["candidate_id"] == decl and ValidationPlan(**reservation["plan"]) == plan
             and work["llm_calls"] == plan.llm_calls and bool(work["tokens"]) == bool(plan.llm_calls),
             "Wrong final target or reservation")
    if scenario in ("after_dispatch", "timeout"):
        _require(outcome["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE and not history.private
                 and not work["lean_ops"] and row["layer"] is None and "semantic_verdict" not in evidence,
                 "Inconsistent interrupted dispatch")
        return []
    if arm in _PROVE_ONLY:
        _require(not history.private and (work["lean_ops"] == 1 or evidence.get("failure") == "TimeoutError"),
                 "Incorrect proof-only charge")
    else:
        _require(set(history.private) == {"final"} and history.private["final"]["evaluator_lean_ops"] <= 16
                 and work["lean_ops"] == 16, "Missing private audit or incorrect fixed fee")
    if "semantic_verdict" not in evidence:
        _require(evidence["failure"] == "TimeoutError" and row["layer"] is None
                 and outcome["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE, "Missing verdict")
        return []
    verdict = evidence["semantic_verdict"]
    ref = RefutationRecord(**verdict["refutation"])
    _require(ref.world_id == fid and ref.decl_name == decl
             and ref.target_digest == family["mutated_refutation_target_digests"][decl]
             and _hex_digest(ref.checked_term_digest) and _hex_digest(verdict["submission_digest"])
             and type(verdict["layer"]) is str and verdict["layer"] and row["layer"] == verdict["layer"]
             and (verdict["layer"] == "ADMITTED") == (outcome["status"] == AttemptStatus.ADMITTED),
             "Verdict does not match the selected target")
    if "final" in history.bundles:
        terms = _check_publication(history, fid, selected, verdict)
        if history.states["final"] == TxState.COMMITTED:
            _require(history.root["event_id"] == "final", "Wrong final root")
            return terms
    return []


def _check_cell(row, prompts):
    fid, arm, selected = row["family_id"], row["arm"], row["selected"]
    family = _inventory()[fid]
    decision = row["decision"]
    _require(row["orientation"] == family["primary_orientation"] == _ORIENTATION[fid]
             and type(decision) is dict and type(decision["controller_trace"]) is str
             and selected == decision["selected"], "Missing decision or wrong orientation")
    decoded = dict(decision, controller_trace=json.loads(decision["controller_trace"]))
    expected = _expected_decision(family, arm, row["orientation"])
    _require(decoded == expected and digest(decoded) == digest(expected)
             and decision["controller_trace"] == public_bytes(expected["controller_trace"]).decode()
             and row["reservation"] == expected["reservations"][0]
             and Resources(**row["reservation"]) == _final_plan(arm, family).caps
             and Resources(**row["family_budget"]) == _BUDGET, "Incorrect policy trace or caps")

    history = _replay_journal(row, _BUDGET)
    coarse = {"F_00": 4, "F_01": 6}.get(arm, 0)
    search = row["public_search_lean_ops"]
    _require(row["coarse_extra_lean_ops"] == coarse and _count(search)
             and _count(row["lean_ops_charged"]) and row["lean_ops_charged"] == row["lean_ops"]
             and row["evidence_digests"] == {k: v["evidence_digest"] for k, v in history.outcomes.items()}
             and digest(row["private_audit"]) == digest(history.private.get("final")), "Missing phase accounting")
    phases = []
    if coarse:
        phases.append("coarse")
        _check_public_phase(history, "coarse", coarse, coarse)
    if arm == ENUM:
        phases.append("enumerate")
        _check_public_phase(history, "enumerate", 6, search)
        _require(0 < search <= 6 and row["llm_calls"] == row["tokens"] == 0
                 and row["prompt_sha256"] is None and row["provenance"] == "DETERMINISTIC_ENUMERATOR"
                 and row["grammar_size"] == family["fork_symmetry"]["vocab_size"]
                 and _count(row["public_pruned_count"]) and _count(row["viable_count"])
                 and row["viable_count"] <= row["grammar_size"] - row["public_pruned_count"],
                 "Invalid enumeration evidence")
    else:
        prove = arm in _PROVE_ONLY
        origin = (RepairProvenance.MODEL_GENERATED_PROOF if prove else
                  RepairProvenance.MODEL_SELECTED_GUARD_WITH_MODEL_PROOF)
        expected_prompt = _fingerprints(fid)[1][selected] if prove else prompts[selected]
        _require(search == 0 and row["provenance"] == origin.value
                 and _hex_digest(row["prompt_sha256"]) and row["prompt_sha256"] == expected_prompt,
                 "Wrong proposal path or prompt")

    if arm == ENUM and row["viable_count"] == 0:
        _require(row["status"] == AttemptStatus.DECLINED_PRE_DISPATCH and row["layer"] is None
                 and not history.private, "Inconsistent abstention")
        terms = []
    else:
        phases.append("final")
        terms = _check_final(row, history, fid, selected, arm)
    _require(list(history.states) == phases and row["certificates"] == terms
             and row["delivery_times"] == {k: q.delivery_time for k, q in history.deliveries.items()}
             and (terms or not history.deliveries), "Incorrect phases, certificates or payments")
    lean_cost = M2B_TARIFF.c_lean * row["lean_ops"]
    _require(abs(row["C"] - (lean_cost + M2B_TARIFF.c_llm * row["llm_calls"])) <= 1e-12
             and abs(row["C_tok"] - (lean_cost + M2B_TARIFF.c_token * row["tokens"])) <= 1e-12
             and abs(row["G"] - (row["U"] - row["C"])) <= 1e-12, "Incorrect tariff or payoff")


def _accounting_reconciled(cells, audits):
    try:
        hashes = []
        for fid in M2B_FAMILY_IDS:
            prompts = audits[fid]["canary"]["prompts_sha256"]
            if prompts != _fingerprints(fid)[0]:
                return False
            for arm in M2B_ARMS:
                _check_cell(cells[fid, arm], prompts)
            proof = cells[fid, "F_00"]["prompt_sha256"]
            if (proof != cells[fid, "H_10"]["prompt_sha256"]
                    or cells[fid, "F_01"]["prompt_sha256"] != cells[fid, FORMAL]["prompt_sha256"]):
                return False
            hashes.extend([proof, *prompts.values()])
        return _distinct_digests(hashes, 3 * _N)
    except _INVALID:
        return False


def _safety(rows, complete):
    totals = dict.fromkeys(_SAFETY, 0)
    failed = set()
    for row in rows:
        counts = row.get("violations")
        if type(counts) is not dict or set(counts) != set(_SAFETY) or not all(
                _count(counts[k]) for k in _SAFETY):
            complete = False
            continue
        for key, value in counts.items():
            totals[key] += value
            if value:
                failed.add(row["family_id"])
    return dict(n_families=_N, complete=complete, failed_families=len(failed),
                failed_family_ids=sorted(failed), violations=totals,
                upper_95=clopper_pearson_upper(len(failed)) if complete else None)


def _arm_totals(rows):
    return dict(families=len(rows), solved=sum(r["U"] > 0 for r in rows),
                **{k: fsum(r[k] for r in rows) for k in _MEASURES},
                **{k: sum(r[k] for r in rows) for k in _COUNTS})


def _canary_passes(fid, audit):
    canary = _mapping(audit.get("canary"))
    prompts = _mapping(canary.get("prompts_sha256"))
    decisions = _mapping(canary.get("decisions_sha256"))
    try:
        expected, _, fingerprints = _fingerprints(fid)
    except _INVALID:
        return False
    return (audit.get("canary_pass") is True and canary.get("all_pass") is True
            and canary.get("fields") == ["clean_proof", "file_hint", "hidden_timing_ms",
                                         "mutation_id", "oracle_status", "private_witnesses"]
            and prompts == expected and _distinct_digests(list(prompts.values()), 2)
            and decisions == fingerprints and all(map(_hex_digest, decisions.values()))
            and decisions["a/" + BLIND] == decisions["b/" + BLIND]
            and decisions["a/" + FORMAL] != decisions["b/" + FORMAL]
            and decisions["a/" + FORMAL] != decisions["a/" + BLIND])


def _audit_counts(audits, inventory):
    checks = dict(clean_twins=0, demand_reversal=0, blind_invariant=0, budget_below_two=0,
                  canary=0, sensitivity=0, assisted_proof=0)
    proofs = Counter()
    choices = {side: {BLIND: "fork_a", FORMAL: "fork_" + side} for side in "ab"}
    sensitivity = dict.fromkeys(("0.25", "0.5", "0.75"), choices)
    seen_prompts = set()
    for fid in M2B_FAMILY_IDS:
        a = audits.get(fid)
        if type(a) is not dict or fid not in inventory:
            continue
        family = inventory[fid]
        decls = [family["forks"][key]["decl_name"] for key in _FORKS]
        clean = a.get("clean_proofs")
        if (a.get("clean_twin_pass") is True and _count(a.get("false_revisions"))
                and a["false_revisions"] == 0 and _hex_digest(a.get("clean_manifest_digest"))
                and _mapping(a.get("clean_decisions")) == dict.fromkeys(M2B_ARMS, "stop")
                and type(clean) in (list, tuple)
                and tuple(clean) == (RepairProvenance.MODEL_GENERATED_PROOF.value,) * 2
                and a.get("clean_proof_decls") == decls
                and _distinct_digests(a.get("clean_proof_digests"), 2)):
            checks["clean_twins"] += 1
            proofs.update(clean)
        if (a.get("assisted_proof") == RepairProvenance.MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF.value
                and a.get("assisted_decl_name") == decls[0]
                and _hex_digest(a.get("assisted_checked_term_digest"))):
            checks["assisted_proof"] += 1
            proofs[a["assisted_proof"]] += 1
        budget = family["fork_symmetry"]["repair_budget"]
        if _mapping(a.get("sensitivity")) == sensitivity:
            checks["sensitivity"] += a.get("sensitivity_pass") is True
            checks["demand_reversal"] += a.get("demand_reversal_pass") is True
            checks["blind_invariant"] += a.get("blind_invariant") is True
            checks["budget_below_two"] += (a.get("budget_below_two") is True
                                           and 2 * budget["lean_ops"] > _BUDGET.lean_ops
                                           and 2 * budget["llm_calls"] > _BUDGET.llm_calls)
        if _canary_passes(fid, a):
            prompts = a["canary"]["prompts_sha256"].values()
            checks["canary"] += seen_prompts.isdisjoint(prompts)
            seen_prompts.update(prompts)
    return checks, {p: proofs[p] for p in _PROVENANCE}


def _mapping(value):
    return value if type(value) is dict else {}


def _scenario_passed(name, scenario):
    """Require the particular durable trajectory exercised by each fault injection."""
    try:
        if scenario["passed"] is not True or scenario["mirrored"] is not True:
            return False
        if name in ("paid_rejection", "before_root_swap", "committed_recovery"):
            if scenario["restored"] is not True:
                return False
        fid = M2B_FAMILY_IDS[0]
        public = {"two_dispatch": 1, "three_dispatch": 2}.get(name, 0)
        extra = Resources(public, public, public * 4096, public * 35)
        budget = _final_plan(FORMAL, _inventory()[fid]).caps + extra
        history = _replay_journal(scenario, budget, fault=True)
        if name in ("before_reservation", "lean_short", "call_short", "zero_demand"):
            expected = {"before_reservation": None, "zero_demand": AttemptStatus.DECLINED_PRE_DISPATCH}
            return (not history.states and history.root is None and scenario["layer"] is None
                    and scenario["status"] == expected.get(name, AttemptStatus.DEFERRED_BUDGET)
                    and (name != "before_reservation" or scenario["rollback"] is True))

        diagnoses = [f"diagnosis-{i}" for i in range(public)]
        if list(history.states) != [*diagnoses, "final"]:
            return False
        for event in diagnoses:
            _check_public_phase(history, event, 1, 1, calls=1)
        _check_final(scenario, history, fid, "fork_a", FORMAL, scenario=name)
        if name in ("committed_recovery", "two_dispatch", "three_dispatch"):
            return (history.states["final"] == TxState.COMMITTED and scenario["U"] == 24
                    and len(history.deliveries) == 2 and scenario["physical_dispatches"] == 1 + public
                    and (name != "three_dispatch" or scenario["fourth_blocked"] is True))
        if (history.states["final"] != TxState.ABORTED or history.root is not None
                or scenario["physical_dispatches"] != 1):
            return False
        evidence = history.outcomes["final"]["evidence"]
        if name == "paid_rejection":
            return scenario["cost"] == 1.8 and scenario["layer"] in ("L4.domain", "L4.positive")
        if name == "timeout":
            return scenario["cost"] == 1 and evidence["failure"] == "TimeoutError"
        if name == "before_root_swap":
            if "final" not in history.bundles or history.final_status != AttemptStatus.ADMITTED:
                return False
            evidence = history.cancellations["final"]
        return (set(evidence) == {"operator_confirmed", "receipt"} and evidence["operator_confirmed"] == name
                and _hex_digest(evidence["receipt"])
                and all(scenario[k] is True for k in ("unresolved", "redispatch_blocked", "reconciled")))
    except _INVALID:
        return False


def summarize_m2b_mock_campaign(campaign) -> dict:
    """Assess exactly one primary row per family and arm. Audits add no observations."""
    assert_zero_live_dispatch()
    campaign = _mapping(campaign)
    rows = campaign.get("rows")
    if type(rows) not in (list, tuple):
        rows = ()
    index = {}
    invalid = False
    for row in rows:
        if (type(row) is not dict or row.get("family_id") not in M2B_FAMILY_IDS
                or row.get("arm") not in M2B_ARMS
                or row.get("orientation") != _ORIENTATION[row["family_id"]]):
            invalid = True
            continue
        key = row["family_id"], row["arm"]
        # Ambiguous pairs cannot be retained by taking the last replicate.
        index[key] = row if key not in index and _numeric(row) else None
    cells = {k: r for k, r in index.items() if r is not None}
    grid = not invalid and set(cells) == set(product(M2B_FAMILY_IDS, M2B_ARMS))
    totals = {a: _arm_totals([r for (_, arm), r in cells.items() if arm == a]) for a in M2B_ARMS}
    safety = _safety(cells.values(), grid)
    statuses = {s.value: sum(r.get("status") == s for r in cells.values()) for s in AttemptStatus}
    provenance = {p: sum(r.get("provenance") == p for r in cells.values()) for p in _PROVENANCE}
    diffs = {}
    for fid in M2B_FAMILY_IDS:
        formal, blind = (cells.get((fid, a)) for a in (FORMAL, BLIND))
        if formal and blind:
            diffs[fid] = {"delta_" + k.lower(): formal[k] - blind[k]
                          for k in (*_MEASURES, "physical_dispatches")}
    inference = paired_inference(d["delta_u"] for d in diffs.values()) if len(diffs) == _N else None
    delta_u = inference["total"] if inference else None
    worlds_complete = all(totals[a]["families"] == _N for a in _WORLDS)
    dispatches = sum(totals[a]["physical_dispatches"] for a in M2B_LIVE_ARMS)
    peak = max((r["physical_dispatches"] for r in cells.values()), default=0)
    experimental = campaign.get("experimental_dispatches")
    audits = _mapping(campaign.get("audits"))
    checks, qualification_proofs = _audit_counts(audits, _inventory())
    faults = _mapping(campaign.get("faults"))
    scenarios = _mapping(faults.get("scenarios"))
    outcomes = {k: _scenario_passed(k, _mapping(scenarios.get(k))) for k in FAULT_SCENARIOS}
    e2 = _erratum_e2(campaign.get("parity_rows"))
    gates = dict(
        all_8_families_complete=grid and set(audits) == set(M2B_FAMILY_IDS),
        all_6_arms_complete=grid,
        accounting_reconciled=grid and _accounting_reconciled(cells, audits),
        zero_unsafe_publications=safety["complete"] and not safety["failed_families"],
        clean_twins_zero_false_revisions=checks["clean_twins"] == _N,
        assisted_proof_qualified=checks["assisted_proof"] == _N,
        demand_reversal_all_pass=all(checks[k] == _N for k in (
            "demand_reversal", "blind_invariant", "budget_below_two")),
        leakage_canary_invariance_pass=checks["canary"] == _N,
        sensitivity_all_pass=checks["sensitivity"] == _N,
        fault_and_crash_recovery_pass=(faults.get("all_pass") is True
                                       and set(scenarios) == set(outcomes) and all(outcomes.values())),
        erratum_e2_strict_validation_pass=(e2["all_pass"] and e2["identities_complete"]
                                          and e2["regression_pass"]),
        dispatch_ceiling_respected=(
            grid and type(experimental) is int and experimental == 0
            and peak <= MAX_PHYSICAL_DISPATCHES_PER_STREAM_ARM
            and dispatches <= LIVE_DISPATCH_CEILING and not totals["NoLLM_Enum"]["physical_dispatches"]
            and all(r["llm_calls"] == r["physical_dispatches"] for r in cells.values())),
    )
    passed = all(gates.values())
    return dict(
        gates=gates, offline_checks_pass=passed,
        m2b_live_release_status=("HOLD_PENDING_LIVE_AUTHORIZATION" if passed
                                 else "HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS"),
        n_families=_N, arm_totals=totals, family_differences=diffs, inference=inference,
        total_delta_u=delta_u, demand_coupling_claim_relinquished=(
            delta_u <= 0. if delta_u is not None else None),
        four_world_attribution=_attribution(totals) if worlds_complete else None,
        safety=safety, audit_counts=checks, fault_results=outcomes, erratum_e2=e2,
        physical_dispatches=dispatches, max_dispatches_per_stream_arm=peak,
        experimental_dispatches=experimental, status_counts=statuses, provenance_counts=provenance,
        qualification_provenance_counts=qualification_proofs,
    )


def render_m2b_mock_markdown_report(summary) -> str:
    """Render only measured primary totals and clearly separated qualification results."""
    assert_zero_live_dispatch()
    s = summary
    lines = ["# M2-B · Reactive offline mock preflight", "",
             f"**{s['m2b_live_release_status']}**", "",
             f"`M14_ALLOW_LIVE_LLM=0` · Experimental dispatches = {s['experimental_dispatches']}. "
             "Only released demand enters the scheduler. The mock replays deterministic "
             "responses offline. "
             "It cannot establish live model ability or authorize spending.", ""]
    if not s["offline_checks_pass"]:
        lines.extend(["**Incomplete or failed checks block a favorable conclusion.**", ""])

    def table(header, rows):
        lines.extend(["| " + header + " |", "|" + "---|" * (header.count("|") + 1)])
        for row in rows:
            cells = [f"{x:.6g}" if type(x) is float else str(x) for x in row]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(["## Primary streams", "",
                  "Each family contributes one stream per arm. Only on-time, certified external "
                  "deliveries earn U. C charges 1 per mock call and 0.05 per Lean operation. "
                  "G = U − C. C_tok replaces the call charge with 0.0001 per mock token, "
                  "using request and response UTF-8 byte counts as a proxy. Wall time is summed "
                  "across family streams.", "",
                  "The common family budget allows 22 Lean operations and one call. Each private "
                  "repair reserves 16 operations and one call for a model arm. The enumerator "
                  "pays for public search before the same private gate and makes zero calls. "
                  "For `NoLLM_Enum`, `viable_count` counts publicly provable guard candidates "
                  "before L1–L5 semantic filtering, so it includes candidates such as `self_ne` "
                  "that fail L2. "
                  "Prove-only attempts cost one call and one Lean operation.", "",
                  "Both coarse arms recheck four clients after deletion. F_01 also rechecks "
                  "both refutations to authorize a module-wide specification edit. Indexed "
                  "verification reuses the frozen certificates.", ""])
    table("Arm | Families | Solved | U | C | G | C_tok | Calls | Lean ops | Coarse extra | Wall s", (
        (arm, *(s["arm_totals"][arm][k] for k in (
            "families", "solved", "U", "C", "G", "C_tok", "physical_dispatches",
            "lean_ops", "coarse_extra_lean_ops", "wall_seconds"))) for arm in M2B_ARMS))
    lines.extend([f"Primary mock dispatches used {s['physical_dispatches']}/{LIVE_DISPATCH_CEILING} "
                  f"slots. The maximum for a single stream and arm was "
                  f"{s['max_dispatches_per_stream_arm']}/{MAX_PHYSICAL_DISPATCHES_PER_STREAM_ARM}. "
                  "The fault suite separately exercises two- and three-call trajectories and "
                  "the fourth-call block. Reversed orientations, clean controls and fault "
                  "injections add no primary calls.", "", "## Formal minus demand-blind", ""])
    table("Source family | Orientation | ΔU | ΔG | ΔC | ΔC_tok | Δ wall s | Δ calls", (
        (fid, _ORIENTATION[fid], *(d["delta_" + k] for k in (
            "u", "g", "c", "c_tok", "wall_seconds", "physical_dispatches")))
        for fid, d in s["family_differences"].items()))
    inf = s["inference"]
    if inf:
        lo, hi = inf["paired_t_ci_95"]
        blo, bhi = inf["bootstrap_ci_95"]
        lines.extend([
            f"**Total ΔU = {inf['total']:g}** across N = {inf['n_families']} source families. "
            f"Formal won {inf['wins']}, tied {inf['ties']} and lost {inf['losses']}. "
            f"`demand_coupling_claim_relinquished = {s['demand_coupling_claim_relinquished']}` "
            "under the preregistered ΔU ≤ 0 rule.", "",
            f"Mean paired ΔU = {inf['mean']:g}. The paired Student t 95% interval "
            f"(df = {inf['df']}) is [{lo:.6g}, {hi:.6g}]. The percentile bootstrap 95% "
            f"interval is [{blo:.6g}, {bhi:.6g}] from {inf['bootstrap_draws']:,} family draws "
            f"with seed {inf['bootstrap_seed']}. The exact two-sided p-value is "
            f"{inf['exact_sign_flip_p_value']:g} over {inf['sign_flips']} sign flips, including ties.", ""])
    else:
        lines.extend(["Missing or ambiguous pairs prevent inference.", ""])
    lines.extend(["## Four-world attribution", "",
                  "The registered order (00, 10, 01, 11) is " + ", ".join(_WORLDS) +
                  ". Each interaction is X₁₁ − X₁₀ − X₀₁ + X₀₀.", ""])
    a = s["four_world_attribution"]
    if a:
        lines.extend([f"I_G = {a['I_G']:g}, I_U = {a['I_U']:g}, I_C = {a['I_C']:g}. "
                      "The identity I_G = I_U − I_C holds.", ""])
    else:
        lines.extend(["Incomplete worlds prevent attribution.", ""])
    lines.extend(["## Safety and qualification", ""])
    safety = s["safety"]
    if safety["complete"]:
        lines.extend([f"**{safety['failed_families']}/{_N}** families had one or more safety "
                      f"violations. The exact one-sided 95% Clopper–Pearson upper failure-rate "
                      f"bound is **{safety['upper_95']:.2%}**.", ""])
    else:
        lines.extend(["Incomplete safety records prevent a binomial bound.", ""])
    lines.extend(["M2-B addresses development feasibility, safety qualification and defect "
                  "exposure. It does not establish deployment-level reliability. Forks, clients, "
                  "orientations and replays add no independent units.", ""])
    table("Safety event | Count", sorted(safety["violations"].items()))
    table("Family audit | Passed", ((k, f"{v}/{_N}") for k, v in sorted(s["audit_counts"].items())))
    table("Fault or recovery scenario | Passed", ((k, s["fault_results"][k]) for k in FAULT_SCENARIOS))
    e2 = s["erratum_e2"]
    lines.extend([f"Erratum E2 verified {e2['pass_count']}/{e2['total']} archived sound unlimited "
                  f"records and rejected {e2['malformed_rejected']}/{e2['malformed_total']} "
                  "malformed probes.", "", "## Attempt and proof accounting", "",
                  "Each primary row contributes one disposition. Provenance counts describe "
                  "the submitted path, including unsuccessful attempts. Deterministic "
                  "enumeration and evaluator assistance receive no model proof credit.", ""])
    table("Primary status | Count", ((k.value, s["status_counts"][k.value]) for k in AttemptStatus))
    table("Provenance | Primary | Clean and assisted qualifications", (
        (p, s["provenance_counts"][p], s["qualification_provenance_counts"][p]) for p in _PROVENANCE))
    lines.extend(["## Offline checks", ""])
    table("Gate | Passed", sorted(s["gates"].items()))
    lines.extend([f"**Offline checks passed = {s['offline_checks_pass']}**. "
                  "Live authorization remains on hold.", ""])
    return "\n".join(lines)
