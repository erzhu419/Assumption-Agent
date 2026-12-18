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
    AttemptStatus, CertifiedArtifact, ClientRoute, LevelScope, PublishedManifest, QueryObligation,
    RefutationRecord, TxState,
)
from .m14_demand_store import route_keys
from .m14_evsi_policy import (
    DEFAULT_P, G_11_demand_blind as BLIND, G_11_formal as FORMAL, RepairAction, V_LOCAL,
    select_action,
)
from .m14_journal import digest
from .m14_lean_kernel import _environment_digest
from .m14_m1_comparators import NEGATIVE_CONTROL_ARMS
from .m14_m1_lean_runner import assert_zero_live_dispatch
from .m14_m2b_engine import (
    ENUM, FAULT_SCENARIOS, LIVE_DISPATCH_CEILING, MAX_PHYSICAL_DISPATCHES_PER_STREAM_ARM,
    M2B_ARMS, M2B_LIVE_ARMS, _MODEL, _TACTICS,
)
from .m14_m2b_families import (
    M2B_FAMILY_IDS, M2B_PROVENANCE_REGISTRY, M2B_TARIFF, _SPECS, _candidate,
)
from .m14_m2b_repair import (
    M2BGuardChoice, M2BSubmission, RepairProvenance, _cut, m2b_unlimited_row_passes, premise_prefix,
)
from .m14_privacy_ledger import public_bytes


_N = len(M2B_FAMILY_IDS)
_ORIENTATION = {fid: "ab"[i % 2] for i, fid in enumerate(M2B_FAMILY_IDS)}
_WORLDS = ("F_00", "H_10", "F_01", FORMAL)
_FORKS = ("fork_a", "fork_b")
_PROVE_ONLY = ("F_00", "H_10")
_TRUST_POLICY = "m14-lean4.15-standard-axioms"
_STANDARD_AXIOMS = frozenset(("propext", "Classical.choice", "Quot.sound"))
_FIXED_EVIDENCE = (0, 1, 3, 4, 5, 6, 7, 8)
_MOCK_MODEL = "offline_mock_replay_v1_1"
_BUDGET = Resources(22, 1, 4096, 810)
_WALL_TOLERANCE = 1e-6
_DOCS = Path(__file__).resolve().parents[3] / "docs"
_INVALID = (AttributeError, KeyError, IndexError, OSError, TypeError, ValueError, OverflowError, RecursionError)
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


def _active_snapshot(bundle, revoked):
    """Apply the same world-local dependency closure as TransactionManager._snapshot."""
    active = {a.artifact_id: a for a in bundle.artifacts}
    changed = set()
    while stale := [key for key, a in active.items() if key in revoked or any(
            n in revoked or (a.world_id, n) in changed for n in (a.decl_name, *a.dependency_roots))]:
        for key in stale:
            a = active.pop(key)
            changed.add((a.world_id, a.decl_name))
    routes = tuple(r for r in bundle.routes if not revoked.intersection(route_keys(r.route_id))
                   and set(r.support_artifact_ids) <= active.keys())
    return PublishedManifest(bundle.epoch, bundle.b, tuple(active.values()), routes)


def _decision_window(wall, outcomes, private):
    """Bound client observations by sequential work on either side of the decision."""
    def elapsed(event):
        return outcomes[event]["work"]["wall_seconds"] if event in outcomes else 0.

    coarse = elapsed("coarse")
    public = fsum(elapsed(event) for event in ("enumerate", "diagnosis-0", "diagnosis-1"))
    # Private settlement bills the full reservation. Only the audit measures elapsed work.
    evaluation = private["final"]["evaluator_wall_seconds"] if "final" in private else elapsed("final")
    _require(_amount(wall) and coarse + public + evaluation <= wall + _WALL_TOLERANCE,
             "Measured phases exceed total elapsed time")
    return public + evaluation, wall - coarse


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
    revoked: frozenset[str]
    decision_window: tuple[float, float]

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
    last_committed = None
    revoked = set()
    current, epoch = None, 0
    total = Resources(0, 0, 0, 0)
    for rec in sequence:
        event, kind, payload, seq = rec["event_id"], rec["kind"], rec["payload"], rec["seq"]
        _require(rec["parent_epoch"] == epoch, "Wrong parent epoch")
        if kind == "delivery":
            query = QueryObligation(**payload["query"])
            _require(current is None and epoch > 0 and last_committed is not None and query.paid is True
                     and query.query_id and query.query_id not in deliveries
                     and event == "delivery-" + digest(query.query_id), "Invalid payment")
            active = _active_snapshot(last_committed, revoked)
            _require(payload["manifest_digest"] == active.digest and any(
                r.route_id == payload["route_id"] and r.query_id == query.query_id
                for r in active.routes), "Payment lacks a current certified route")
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
            revoked.update(evidence.get("cuts", ()))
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
                last_committed = bundle
                evidence = outcomes[event]["evidence"]
                revoked.difference_update(evidence.get("superseded_cuts", ()))
                revoked.update(evidence.get("superseded_artifacts", ()))
                admission.install(event)
                states[event], current = TxState.COMMITTED, None

    _require(epoch == (root or {}).get("epoch", 0)
             and (root is None or root["seq"] in committed)
             and current is None and TxState.UNRESOLVED not in states.values()
             and reservations.keys() == outcomes.keys() == states.keys()
             and private.keys() <= reservations.keys(), "Unresolved or incomplete history")
    history = _History(states, reservations, outcomes, bundles, cancellations, deliveries, private, root,
                       frozenset(revoked), _decision_window(row["wall_seconds"], outcomes, private))
    if states.get("final") != TxState.COMMITTED:
        _require(not deliveries and row.get("expired_deliveries") == {},
                 "Only committed repairs have query dispositions")
    if "final" in states:
        _require(row["status"] == history.final_status, "Incorrect terminal status")
    if fault:
        _require(row["tx_state"] == states.get("final") and Resources(**row["work"]) == total
                 and _amount(row["work"]["wall_seconds"]),
                 "Incorrect fault state or work")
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


@lru_cache(maxsize=2 * _N)
def _public_view(fid, key):
    """Reconstruct the canonical submission context without building a Lean family."""
    spec = _SPECS[fid][_FORKS.index(key)]
    variables, premises = spec.variables, spec.premises
    if spec.result:
        sort, expr = spec.result
        variables = (*variables, ("out", sort))
        premises = (*premises, "out = " + expr)
    target = premise_prefix(variables, premises) + " " + spec.conclusion
    guards = (spec.exact, spec.trap, spec.wrong, ("self_ne", "{0} ≠ {0}", variables[0][0]))
    actions = [dict(guard_id=g, arguments=args.split(), hypotheses=fmt.format(*args.split()))
               for g, fmt, args in sorted(guards, key=lambda x: (x[1].count(" ∧ "), x[0]))]
    view = public_bytes(dict(target=target, actions=actions)).decode()
    _require(digest(view) == _inventory()[fid]["forks"][key]["public_view_digest"],
             "Public grammar differs from the locked view")
    return view


@lru_cache(maxsize=2 * _N)
def _prompt_bytes(fid, key):
    spec = _SPECS[fid][_FORKS.index(key)]
    view = json.loads(_public_view(fid, key))
    trace = public_bytes(dict(view, public_counterexample=spec.negative))
    bare = public_bytes(dict(view, actions=[], public_counterexample=spec.negative))
    repair = b"Select one guard\n" + trace
    return trace, repair, b"Prove unchanged target\n" + bare, b"Diagnose public point\n" + repair


@lru_cache(maxsize=_N)
def _fingerprints(fid):
    family = _inventory()[fid]
    prompts, prove, decisions = {}, {}, {}
    inputs = b""
    for key in _FORKS:
        trace, repair, proof, diagnose = _prompt_bytes(fid, key)
        inputs += trace + repair
        prompts[key] = sha256(repair).hexdigest()
        prove[key] = sha256(proof).hexdigest()
        if key == "fork_a":
            diagnosis = sha256(diagnose).hexdigest()
    for side, controller in product("ab", (BLIND, FORMAL)):
        decision = _expected_decision(family, controller, side)
        decision["controller_trace"] = public_bytes(decision["controller_trace"]).decode()
        encoded = json.dumps(decision, sort_keys=True, allow_nan=False).encode()
        decisions[f"{side}/{controller}"] = sha256(encoded + inputs).hexdigest()
    return prompts, prove, decisions, diagnosis


def _guard_choice(production):
    name, _, args = production
    return M2BGuardChoice(name, tuple(args.split()))


def _mock_response(fid, selected, arm, event, *, trap):
    """Rebuild the Wave 1 fixture tape from its grammar and proof templates."""
    spec = _SPECS[fid][_FORKS.index(selected)]
    if event != "final":
        view = json.loads(_public_view(fid, selected))
        binders, prop = view["target"].removeprefix("∀ ").split(", ", 1)
        if event == "diagnosis-1":
            prop = view["actions"][0]["hypotheses"]
        point = " ".join(f"({x})" for x in spec.negative)
        return dict(goal=f"¬ ((fun {binders} => {prop}) {point})", proof="decide +kernel")
    if arm in _PROVE_ONLY:
        return asdict(M2BSubmission(RepairProvenance.MODEL_GENERATED_PROOF, proof_body="exact True.intro"))
    args = tuple(name for name, _ in spec.variables)
    hs = ("h", "h2")[:len(spec.premises)]
    names = (*args, "out", *hs, "heq", "g") if spec.result else (*args, *hs, "g")
    intro = "intro " + " ".join(names) + "\n" + ("subst out\n" if spec.result else "")
    proof = intro + spec.proof.replace("hguard", spec.trap_elim if trap else "g")
    choice = _guard_choice(spec.trap if trap else spec.exact)
    return asdict(M2BSubmission(_MODEL, choice, proof))


@dataclass(frozen=True)
class _GuardSubmissions:
    enumerated: frozenset[str]
    exact_enum: str
    exact_mock: str
    trap_mock: str


@lru_cache(maxsize=2 * _N)
def _guard_submissions(fid, selected):
    """Rebuild the typed submissions from the locked public view, without Lean."""
    view = _public_view(fid, selected)
    candidates = {}
    for action in json.loads(view)["actions"]:
        choice = M2BGuardChoice(action["guard_id"], tuple(action["arguments"]))
        candidates[choice] = digest([view, asdict(M2BSubmission(_MODEL, choice, _TACTICS))])
    exact = _guard_choice(_SPECS[fid][_FORKS.index(selected)].exact)
    enumerated = frozenset(candidates.values())
    _require(len(enumerated) == 4, "Incomplete deterministic grammar")
    exact_mock, trap_mock = (digest([view, _mock_response(fid, selected, FORMAL, "final", trap=trap)])
                             for trap in (False, True))
    return _GuardSubmissions(enumerated, candidates[exact], exact_mock, trap_mock)


def _check_enumerator_submission(verdict, fid, selected):
    known = _guard_submissions(fid, selected)
    submission = verdict["submission_digest"]
    _require(submission in known.enumerated, "Submission outside the deterministic search grammar")
    if verdict["layer"] == "ADMITTED":
        _require(submission == known.exact_enum, "Enumerated guard cannot recover the exact domain")
        # Wave 1 replays the submitted script in both client environments. This
        # distinguishes the generic tactics from a relabeled model proof.
        spec = _SPECS[fid][_FORKS.index(selected)]
        prefix, conclusion = json.loads(_public_view(fid, selected))["target"].rsplit(" → ", 1)
        guard = spec.exact[1].format(*_guard_choice(spec.exact).arguments)
        cut = _cut(spec.name, f"{prefix} → ({guard}) → {conclusion}", _TACTICS)
        env = _environment_digest(_inventory()[fid]["entry_import"], cut)
        _require(all(client["env_digest"] == env for client in verdict["clients"]),
                 "Client certificates do not replay the deterministic proof")


def _check_provider_receipts(row, history, fid, selected, arm, prompts, *, scenario=None):
    """Match the independent provider log to dispatched reservations in journal order."""
    receipts = row["provider_receipts"]
    totals = row if scenario is None else row["work"]
    events = [event for event in history.reservations if history.outcomes[event]["work"]["llm_calls"]]
    _require(type(receipts) is list and digest(receipts) == row["provider_receipts_sha256"]
             and len(receipts) == len(events) == row["physical_dispatches"] == totals["llm_calls"]
             and sum(r["tokens"] for r in receipts) == totals["tokens"]
             and (arm != ENUM or not receipts), "Missing or inconsistent provider log")
    _require(prompts == _fingerprints(fid)[0], "Unregistered public prompts")
    _, repair, proof, diagnose = _prompt_bytes(fid, selected)
    for idx, (event, rec) in enumerate(zip(events, receipts, strict=True), 1):
        outcome = history.outcomes[event]
        evidence = outcome["evidence"]
        final = event == "final"
        _require(event in ("diagnosis-0", "diagnosis-1", "final") and type(rec) is dict
                 and outcome["work"]["llm_calls"] == 1, "Invalid provider event")
        if final and scenario in ("after_dispatch", "before_root_swap"):
            reconciliation = history.cancellations[event] if scenario == "before_root_swap" else evidence
            _require(history.states[event] == TxState.ABORTED and reconciliation == dict(
                operator_confirmed=scenario, receipt=row["provider_receipts_sha256"]),
                "Reconciliation does not identify the settled provider log")
            status = "RECONCILED_ABORTED"
        elif history.states[event] == TxState.COMMITTED:
            status = "SETTLED_COMMITTED"
        else:
            status = {"TimeoutError": "SETTLED_TIMEOUT",
                      "MalformedResponseError": "SETTLED_MALFORMED"}.get(
                          evidence.get("failure"), "SETTLED_REJECTED")

        prompt = (proof if arm in _PROVE_ONLY else repair) if final else diagnose
        if status in ("SETTLED_TIMEOUT", "SETTLED_MALFORMED"):
            # Both injected failures dispatch JSON null. The malformed receipt
            # must also retain that payload in the canonical record below.
            response = None
        else:
            # Only the pinned F1 fork_a trap fixture is allowed as a primary paid-rejection replay.
            trap = scenario == "paid_rejection" or (
                scenario is None and arm not in _PROVE_ONLY
                and fid == M2B_FAMILY_IDS[0] and selected == "fork_a"
                and evidence.get("semantic_verdict", {}).get("submission_digest") == _PAID_REJECTION.submission_digest)
            response = _mock_response(fid, selected, arm, event, trap=trap)
        tokens = len(prompt) + len(json.dumps(response, sort_keys=True).encode())
        _require(tokens == outcome["work"]["tokens"], "Incorrect per-call token charge")
        if "semantic_verdict" in evidence:
            submission = response if arm in _PROVE_ONLY else [_public_view(fid, selected), response]
            _require(evidence["semantic_verdict"]["submission_digest"] == digest(submission),
                     "Evaluated submission differs from the mock response")
        # Compare canonical records to reject extra fields and numeric/boolean aliases.
        bound = dict(run_id="m2b", family_id=fid, orientation=_ORIENTATION[fid], arm=arm,
                     scenario=scenario, event_id=event, attempt_index=idx,
                     model_id=_MOCK_MODEL, prompt_sha256=sha256(prompt).hexdigest(),
                     response_sha256=digest(response), tokens=tokens,
                     final=final, settlement_status=status)
        if status == "SETTLED_MALFORMED":
            bound["response_payload"] = response
        _require(digest(rec) == digest(bound), "Provider receipt disagrees with reservation or outcome")


def _check_public_phase(history, event, cap, ops, calls=0):
    reservation = history.reservations[event]
    plan = ValidationPlan((cap,), (), calls, 4096 * calls, 35 * cap)
    work = history.outcomes[event]["work"]
    bundle = history.bundles[event]
    _require(history.states[event] == TxState.COMMITTED and reservation["candidate_id"] == event
             and ValidationPlan(**reservation["plan"]) == plan and not bundle.artifacts and not bundle.routes
             and work["lean_ops"] == ops and work["llm_calls"] == calls and bool(work["tokens"]) == bool(calls),
             "Invalid public phase")


def _check_publication(row, history, fid, selected, verdict):
    family = _inventory()[fid]
    fork = family["forks"][selected]
    bundle = history.bundles["final"]
    artifacts, routes = _check_cut(verdict, fid, family, selected)
    expected_qids = set(fork["query_ids"])
    _require(bundle.artifacts == artifacts and bundle.routes == routes
             and {r.query_id for r in bundle.routes} == expected_qids,
             "Published certificates or queries differ from the registered repair")
    if history.states["final"] != TxState.COMMITTED:
        return []  # A prepared bundle canceled before the root swap earns nothing.
    _require(history.root["event_id"] == "final", "Wrong final root")
    active = _active_snapshot(bundle, history.revoked)
    _require(active.artifacts == artifacts and active.routes == routes,
             "Committed repair lost an active certificate or client route")
    values = family["fork_symmetry"][f"orientation_{family['primary_orientation']}_values"][selected]
    paid, expired = set(history.deliveries), row.get("expired_deliveries")
    _require(type(expired) is dict and paid.isdisjoint(expired)
             and paid | set(expired) == expected_qids,
             "Every committed query requires one payment or expiration")
    _require(list(history.deliveries) == [qid for qid in fork["query_ids"] if qid in paid],
             "Journal deliveries differ from registered client order")
    earliest, latest = history.decision_window
    previous = 0
    for qid, name, value in zip(fork["query_ids"], fork["client_names"], values, strict=True):
        if qid in paid:
            query = history.deliveries[qid]
            t = query.delivery_time
            # DemandStore.restore compares the serialized obligation, including numeric types.
            expected_q = QueryObligation(qid, name, 0, 600, float(value), paid=True, delivery_time=t)
            _require(query.digest == expected_q.digest, "Paid query differs from frozen obligation")
            _require(_amount(t) and t <= 600, "Invalid or late payment")
        else:
            info = expired[qid]
            t = info["observed_time"]
            _require(type(info) is dict and info["query_id"] == qid and info["deadline_time"] == 600
                     and info["reason"] == "deadline_expired" and _amount(t) and t > 600,
                     "Unsubstantiated deadline expiration")
        _require(previous <= t and earliest - _WALL_TOLERANCE <= t <= latest + _WALL_TOLERANCE,
                 "Client observations out of order or outside the post-decision interval")
        previous = t
    return [a.checked_term_digest for a in artifacts]


def _checked_evidence(verdict):
    evidence = verdict["evidence"]
    _require(_distinct_digests(evidence, len(evidence)), "Invalid or repeated semantic evidence")
    return evidence


def _check_admitted_evidence(verdict, ops, fixture, *, reference_proof=False):
    ev = _checked_evidence(verdict)
    _require(_count(ops) and ops == 16 and len(ev) == 11
             and ev[2] == digest(verdict["replacement"])
             and ev[5] == verdict["refutation"]["checked_term_digest"]
             and all(ev[i] == fixture.repair_evidence[i] for i in _FIXED_EVIDENCE)
             and ev[9:] == [digest(client) for client in verdict["clients"]],
             "Incomplete admitted repair or mismatched L1–L5 evidence")
    # Only the assisted fixture and the mock provider use the reference proof.
    # Other proofs may produce different checked terms and artifact IDs.
    if reference_proof:
        terms = tuple(a["checked_term_digest"] for a in (verdict["replacement"], *verdict["clients"]))
        _require(terms == fixture.repair_terms and tuple(ev) == fixture.repair_evidence,
                 "Reference repair differs from the pinned Lean certificates")


_REJECTION_STEPS = {
    "L1": ((0, 0), (3, 1)),
    "L2": ((1, 0), (2, 0)),
    "L3": ((4, 2),),
    "L4.domain": ((5, 3),),
    "L4.negative": ((6, 4),),
    "L4.refutation": ((7, 5),),
    "L4.positive": ((8, 6), (9, 7), (10, 8)),
    # Wave 1 appends both client IDs only after both clients pass.
    "L5.client": ((11, 9), (14, 9)),
    "L5.disabled": ((13, 9), (16, 9)),
}


def _check_rejection_evidence(verdict, ops):
    # Physical checks stop at the first failing layer. The private tariff stays fixed.
    ev = _checked_evidence(verdict)
    _require(_count(ops) and (ops, len(ev)) in _REJECTION_STEPS.get(verdict["layer"], ()),
             "Evidence or physical checks disagree with rejection layer")
    return ev


def _check_rejection_trajectory(verdict, ops, fid, selected, *, mock=False):
    ev = _check_rejection_evidence(verdict, ops)
    submission = verdict["submission_digest"]
    known = _guard_submissions(fid, selected)
    exact = submission in (known.exact_mock, known.exact_enum)
    typed = submission in known.enumerated or submission in (known.exact_mock, known.trap_mock)
    _require(ops > 0 or not typed, "A typed guard cannot fail before the first check")
    if len(ev) >= 3:
        _require(ev[2] != "0" * 64, "Missing replacement artifact ID")
    if len(ev) >= 6:
        _require(ev[5] == verdict["refutation"]["checked_term_digest"],
                 "Wrong refutation in completed checks")
    if exact:
        pinned = _FIXTURE_DIGESTS[fid, selected].repair_evidence
        _require(all(ev[i] == pinned[i] for i in _FIXED_EVIDENCE if i < len(ev)),
                 "Wrong evaluator evidence for exact guard")
        if submission == known.exact_mock:
            _require(len(ev) < 3 or ev[2] == pinned[2], "Wrong reference replacement artifact")
            # A complete reference replay passes. Interruptions have no semantic verdict.
            _require(not mock, "Passing mock reference proof reported as rejected")


def _check_deterministic_outcome(verdict, ops, expected):
    terms = ()
    if verdict["replacement"] is not None:
        terms = tuple(a["checked_term_digest"] for a in (verdict["replacement"], *verdict["clients"]))
    _require(verdict["submission_digest"] == expected.submission_digest
             and verdict["layer"] == expected.layer and ops == expected.evaluator_lean_ops
             and tuple(verdict["evidence"]) == expected.evidence and terms == expected.checked_terms,
             "Deterministic outcome differs from the pinned Lean evaluation")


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
    if scenario == "after_dispatch" or "semantic_verdict" not in evidence:
        interrupted = scenario == "after_dispatch"
        provider_failure = (scenario in (None, "timeout")
                            and evidence.get("failure") in ("TimeoutError", "MalformedResponseError")
                            and _hex_digest(evidence.get("error_digest")))
        _require(outcome["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE and not history.private
                 and work["llm_calls"] == 1 and work["lean_ops"] == 0 and row["layer"] is None
                 and "semantic_verdict" not in evidence and (interrupted or provider_failure),
                 "Inconsistent interrupted dispatch")
        return []
    verdict = evidence["semantic_verdict"]
    ref = _checked_refutation(verdict, fid, family, selected)
    _require("failure" not in evidence and _hex_digest(verdict["submission_digest"])
             and type(verdict["layer"]) is str and verdict["layer"] and row["layer"] == verdict["layer"]
             and (verdict["layer"] == "ADMITTED") == (outcome["status"] == AttemptStatus.ADMITTED),
             "Verdict does not match the selected target")
    if verdict["layer"] != "ADMITTED":
        _require(verdict["replacement"] is None and verdict["clients"] == [] and verdict["routes"] == [],
                 "Rejected submission includes a repair or client")
    if arm in _PROVE_ONLY:
        ev = _checked_evidence(verdict)
        _require(not history.private and work["lean_ops"] == 1 and verdict["layer"] == "lean_rejected"
                 and len(ev) == 2 and ev[0] == ref.checked_term_digest
                 and ev[1] == _FAMILY_DIGESTS[fid].prove_only_diagnostic_digest,
                 "Incorrect proof-only charge or evidence")
        return []
    _require(set(history.private) == {"final"} and work["lean_ops"] == 16
             and work["wall_seconds"] == plan.wall_seconds
             and history.private["final"]["evaluator_wall_seconds"] <= plan.wall_seconds,
             "Missing private audit or incorrect fixed fee")
    ops = history.private["final"]["evaluator_lean_ops"]
    if arm == ENUM:
        _check_enumerator_submission(verdict, fid, selected)
        _check_deterministic_outcome(verdict, ops, _FAMILY_DIGESTS[fid].enumerator)
    elif (scenario == "paid_rejection"
          or (fid == M2B_FAMILY_IDS[0] and selected == "fork_a"
              and verdict["submission_digest"] == _PAID_REJECTION.submission_digest)):
        _check_deterministic_outcome(verdict, ops, _PAID_REJECTION)
    receipts = row["provider_receipts"]
    reference = bool(receipts) and receipts[-1]["model_id"] == _MOCK_MODEL
    if verdict["layer"] == "ADMITTED":
        _check_admitted_evidence(verdict, ops, _FIXTURE_DIGESTS[fid, selected], reference_proof=reference)
        _require((history.states["final"] == TxState.COMMITTED) == (scenario != "before_root_swap"),
                 "Unexpected commit or cancellation")
        return _check_publication(row, history, fid, selected, verdict)
    _check_rejection_trajectory(verdict, ops, fid, selected, mock=reference)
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
    _check_provider_receipts(row, history, fid, selected, arm, prompts)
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
        size, pruned, viable = row["grammar_size"], row["public_pruned_count"], row["viable_count"]
        fixture = _FAMILY_DIGESTS[fid]
        _require(row["llm_calls"] == row["tokens"] == 0
                 and row["prompt_sha256"] is None and row["provenance"] == "DETERMINISTIC_ENUMERATOR"
                 and _count(size) and size == family["fork_symmetry"]["vocab_size"] == 4
                 and _count(pruned) and pruned == fixture.public_pruned_count
                 and _count(viable) and viable == fixture.viable_count
                 and search == fixture.public_search_lean_ops, "Invalid enumeration evidence")
    else:
        prove = arm in _PROVE_ONLY
        origin = (RepairProvenance.MODEL_GENERATED_PROOF if prove else
                  RepairProvenance.MODEL_SELECTED_GUARD_WITH_MODEL_PROOF)
        expected_prompt = _fingerprints(fid)[1][selected] if prove else prompts[selected]
        _require(search == 0 and row["provenance"] == origin.value
                 and _hex_digest(row["prompt_sha256"]) and row["prompt_sha256"] == expected_prompt,
                 "Wrong proposal path or prompt")

    # Every pinned primary search has at least one viable guard.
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
        expected, _, fingerprints, _ = _fingerprints(fid)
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


def _checked_refutation(verdict, fid, family, selected):
    decl = family["forks"][selected]["decl_name"]
    fields = verdict["refutation"].copy()
    _require(fields.pop("trust_policy_id") == _TRUST_POLICY, "Incorrect refutation policy")
    ref = RefutationRecord(**fields)
    env = _environment_digest(family["entry_import"], "")
    _require(ref.world_id == fid and ref.decl_name == decl and ref.decl_version == "deleted-v0"
             and ref.level_scope == LevelScope.MONOMORPHIC
             and ref.target_digest == family["mutated_refutation_target_digests"][decl]
             and _STANDARD_AXIOMS.issuperset(ref.transitive_axioms) and ref.witness_expr is None
             and ref.checked_term_digest == _FIXTURE_DIGESTS[fid, selected].repair_evidence[5]
             and ref.refutation_id == digest([fid, decl, ref.decl_version, ref.checked_term_digest,
                                              env, ref.witness_expr]), "Unregistered refutation")
    return ref


def _check_cut(verdict, fid, family, selected, *, pure=False):
    """Reconstruct the ordered repair and its supported clients from the locked fork."""
    fork = family["forks"][selected]
    targets = family["clean_twin_target_digests"]
    # A pure repair starts at _apply and serves only the _diagnose query.
    names = fork["client_names"] if pure else [fork["decl_name"], *fork["client_names"]]
    qids = fork["query_ids"][1:] if pure else fork["query_ids"]
    _require(type(verdict["clients"]) is list and type(verdict["routes"]) is list,
             "Missing client or route list")
    raw = [verdict["replacement"], *verdict["clients"]]
    artifacts = tuple(CertifiedArtifact(**item) for item in raw)
    routes = tuple(ClientRoute(**item) for item in verdict["routes"])
    repair = artifacts[0]
    _require(verdict["layer"] == "ADMITTED"
             and repair.decl_version == ("proof-v1" if pure else "repaired-v1")
             and repair.env_digest == _environment_digest(family["entry_import"], "")
             and _distinct_digests([a.checked_term_digest for a in artifacts], len(names)),
             "Incorrect repair certificate")
    for name, artifact, item in zip(names, artifacts, raw, strict=True):
        _require(artifact.artifact_id == digest(item) and artifact.world_id == fid
                 and artifact.decl_name == name and artifact.expected_type_digest == targets[name]
                 and artifact.decl_kind == "theorem_prop" and artifact.promise_kind == "K"
                 and artifact.level_scope == LevelScope.MONOMORPHIC and not artifact.level_params
                 and artifact.trust_policy_id == _TRUST_POLICY
                 and _STANDARD_AXIOMS.issuperset(artifact.transitive_axioms)
                 and _hex_digest(artifact.body_digest) and _hex_digest(artifact.env_digest),
                 "Noncanonical or mismatched certificate")
    for qid, client, route, item in zip(qids, artifacts[1:], routes, verdict["routes"], strict=True):
        expected = ClientRoute("route_" + client.decl_name, qid, client.expected_type_digest,
                               (repair.artifact_id, client.artifact_id))
        _require(route == expected and route.digest == digest(item)
                 and client.decl_version == "client-v1" and repair.decl_name in client.dependency_roots,
                 "Incorrect client or route support")
    return artifacts, routes


@lru_cache(maxsize=3 * _N)
def _qualification_submission(fid, key, provenance):
    """Recreate the Wave 1 submission from the locked law and its public grammar."""
    spec = _SPECS[fid][_FORKS.index(key)]
    choice = _guard_choice(spec.exact)
    if provenance == RepairProvenance.MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF:
        return digest([_public_view(fid, key), asdict(M2BSubmission(provenance, choice))])

    # The clean _apply declaration specializes a named result by rfl. Direct
    # laws instead move the guard before the original hypotheses.
    guard = spec.exact[1].format(*choice.arguments)
    hypotheses = ("h", "h2")[:len(spec.premises)]
    if spec.result:
        premises = (*spec.premises, guard)
        inputs = (*hypotheses, "g")
        conclusion = spec.conclusion.replace("out", f"({spec.result[1]})")
    else:
        premises = (guard, *spec.premises)
        inputs = ("g", *hypotheses)
        conclusion = spec.conclusion
    old = _candidate(fid, M2B_PROVENANCE_REGISTRY[fid]["entry_import"], spec.name + "_apply",
                     premise_prefix(spec.variables, premises), conclusion, "broken-body-v0")
    args = tuple(name for name, _ in spec.variables)
    body = "intro " + " ".join((*args, *inputs)) + "\n" + spec.proof.replace("hguard", "g")
    return digest([old.digest, asdict(M2BSubmission(provenance, proof_body=body))])


def _check_qualification(record, fid, family, key, provenance):
    pure = provenance == RepairProvenance.MODEL_GENERATED_PROOF
    artifacts, _ = _check_cut(record, fid, family, key, pure=pure)
    fixture = _FIXTURE_DIGESTS[fid, key]
    repair = artifacts[0]
    ops = record["evaluator_lean_ops"]
    _require(record["fork"] == key and record["world_id"] == fid
             and record["decl_name"] == repair.decl_name and record["provenance"] == provenance.value
             and record["expected_type_digest"] == repair.expected_type_digest
             and record["submission_digest"] == _qualification_submission(fid, key, provenance)
             and _count(ops),
             "Incorrect proof identity")
    audits = record["client_audits"]
    _require(type(audits) is list and len(audits) == len(artifacts) - 1, "Missing client audits")
    for audit in audits:
        live, disabled = audit["live_dependencies"], audit["disabled_reasons"]
        _require(type(live) in (list, tuple) and repair.decl_name in live
                 and all(type(name) is str for name in live)
                 and type(disabled) in (list, tuple) and tuple(disabled) == ("lean_rejected",) * 2,
                 "Unverified client dependency or disabled control")
    if pure:
        _require(ops == 4 and record.get("refutation") is None
                 and tuple(a.checked_term_digest for a in artifacts) == fixture.pure_terms
                 and _checked_evidence(record) == [a.artifact_id for a in artifacts]
                 and tuple(record["evidence"]) == fixture.pure_evidence,
                 "Missing pure proof checks or evidence")
    else:
        _checked_refutation(record, fid, family, key)
        _check_admitted_evidence(record, ops, fixture, reference_proof=True)
    return repair


def _qualified(audit, fid, family, seen, *, pure):
    """Count a fixture only once, with its summaries bound to the full proof records."""
    try:
        if pure:
            keys, provenance = _FORKS, RepairProvenance.MODEL_GENERATED_PROOF
            records = audit["clean_proof_records"]
            _require(type(records) is list, "Missing pure proof records")
        else:
            keys, provenance = ("fork_a",), RepairProvenance.MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF
            records = [audit["assisted_record"]]
        repairs = [_check_qualification(r, fid, family, key, provenance)
                   for key, r in zip(keys, records, strict=True)]
        terms = [a.checked_term_digest for a in repairs]
        if pure:
            _require(audit["clean_proofs"] == [provenance.value] * 2
                     and audit["clean_proof_decls"] == [a.decl_name for a in repairs]
                     and audit["clean_proof_digests"] == terms, "Incorrect pure proof summary")
        else:
            _require(audit["assisted_proof"] == provenance.value
                     and audit["assisted_decl_name"] == repairs[0].decl_name
                     and audit["assisted_checked_term_digest"] == terms[0], "Incorrect assisted summary")
        identities = {r["submission_digest"] for r in records} | set(terms)
        _require(len(identities) == 2 * len(keys) and seen.isdisjoint(identities),
                 "Repeated qualification submission or checked term")
    except _INVALID:
        return False
    seen.update(identities)
    return True


def _audit_counts(audits, inventory):
    checks = dict(clean_twins=0, demand_reversal=0, blind_invariant=0, budget_below_two=0,
                  canary=0, sensitivity=0, assisted_proof=0)
    proofs = Counter()
    choices = {side: {BLIND: "fork_a", FORMAL: "fork_" + side} for side in "ab"}
    sensitivity = dict.fromkeys(("0.25", "0.5", "0.75"), choices)
    seen_prompts, seen_clean, seen_assisted = set(), set(), set()
    for fid in M2B_FAMILY_IDS:
        a = audits.get(fid)
        if type(a) is not dict or fid not in inventory:
            continue
        family = inventory[fid]
        if (a.get("clean_twin_pass") is True and _count(a.get("false_revisions"))
                and a["false_revisions"] == 0
                and a.get("clean_manifest_digest") == _FAMILY_DIGESTS[fid].clean_manifest_digest
                and _mapping(a.get("clean_decisions")) == dict.fromkeys(M2B_ARMS, "stop")
                and _qualified(a, fid, family, seen_clean, pure=True)):
            checks["clean_twins"] += 1
            proofs.update(a["clean_proofs"])
        if _qualified(a, fid, family, seen_assisted, pure=False):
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
        _check_provider_receipts(scenario, history, fid, "fork_a", FORMAL, _fingerprints(fid)[0],
                                 scenario=name)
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
            return scenario["cost"] == 1.8 and scenario["layer"] == _PAID_REJECTION.layer
        if name == "timeout":
            return scenario["cost"] == 1 and evidence["failure"] == "TimeoutError"
        return (name in ("after_dispatch", "before_root_swap")
                and (name != "before_root_swap" or (
                    "final" in history.bundles and history.final_status == AttemptStatus.ADMITTED))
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
    lines.extend(["### Dispatch budgets", "",
                  f"The **40-call primary matrix** (5 live arms × 8 families × 1 call) used "
                  f"{s['physical_dispatches']} mock calls. The maximum in one primary cell was "
                  f"{s['max_dispatches_per_stream_arm']}. The **{LIVE_DISPATCH_CEILING}-call outer "
                  f"safety interlock** caps each stream and arm at {MAX_PHYSICAL_DISPATCHES_PER_STREAM_ARM} "
                  "dispatches. The 80 reserve slots carry zero automatic authorization.", "",
                  "The recovery fixtures `two_dispatch` and `three_dispatch` use a qualification-only "
                  "resource envelope of 17–18 Lean operations, excluding the 6 coarse checks in `F_01`. "
                  "Diagnostic calls are excluded from the primary matrix. Adding two diagnostic checks "
                  "to `F_01` would require 6 + 16 + 2 = 24 > 22 operations. The fault suite also verifies "
                  "that the fourth dispatch is blocked.", "", "## Formal minus demand-blind", ""])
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
    lines.extend(["## Safety and qualification", "",
                  "The 10 preregistered **equality-lifted forks** are F2 A/B, F4 A, F5 A/B, "
                  "F6 A/B, F7 A/B and F8 A. Their L1 separation certificates establish separation "
                  "for the lifted conclusions only.", "",
                  "The 6 **direct forks** are F1 A/B, F3 A/B, F4 B and F8 B.", ""])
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


@dataclass(frozen=True)
class _DeterministicOutcome:
    submission_digest: str
    layer: str
    evaluator_lean_ops: int
    evidence: tuple[str, ...]
    checked_terms: tuple[str, ...] = ()


# F1 fork_a with the overstrengthened guard and its registered proof.
_PAID_REJECTION = _DeterministicOutcome(
    submission_digest="b99ee9f7d256cb0cc3ab5175f1c4bd702e33d2213b21b56a2a62c2153657395f",
    layer="L4.domain", evaluator_lean_ops=5,
    evidence=(
        "c5efff8b7534da6f2aa4d92d50b98923102a938a27414263c084ee70fe5dbacc",
        "38ab88749bb3ebd9e0a6af5bf90d037377fd6199a5dff32bedd984aedadddef3",
        "d4372547c30188a5569ac9281d84e33c13d9a0029da61ce39dfcfa7739fef09f",
    ),
)


@dataclass(frozen=True)
class _FamilyDigests:
    clean_manifest_digest: str
    prove_only_diagnostic_digest: str
    public_pruned_count: int
    viable_count: int
    public_search_lean_ops: int
    enumerator: _DeterministicOutcome


# Wave 1 primary forks with Lean 4.15.0 and mathlib 9837ca9d. The diagnostic
# is shared by F_00 and H_10. Only the enumerator uses the fixed search counts.
_FAMILY_DIGESTS = {
    "F1_nt_prime_dvd": _FamilyDigests(
        "e05cfd60c97a507941a17732530d5d4033caff6e7c22c7af3b61e65850c9faca",
        "27b1c1fec421f598a88b8212d5bc14a826fc4ed0b1c38fc6c52d8b7a05d6f3f6",
        public_pruned_count=1, viable_count=1, public_search_lean_ops=4,
        enumerator=_DeterministicOutcome(
            submission_digest="61b0fb81fd8786e26ea32cd2576c8fda83e984fbea13b838275a4b704cf6c78f",
            layer="L2", evaluator_lean_ops=2,
            evidence=(),
        ),
    ),
    "F2_nt_mul_div_bounds": _FamilyDigests(
        "4675d9b833881055ce5f183665bcb37777b3967cea85f78ff510e806bd035201",
        "37f77510c0cd8848d5c0c18dc76526cac2976b1d8315acee732e2920fd808f58",
        public_pruned_count=1, viable_count=1, public_search_lean_ops=4,
        enumerator=_DeterministicOutcome(
            submission_digest="dce133d08c3a08b0af42a9f3811249cb7d964a6d2078b964786960b2d4b20c48",
            layer="L2", evaluator_lean_ops=2,
            evidence=(),
        ),
    ),
    "F3_int_mul_order": _FamilyDigests(
        "f0d5c63aeb8a64c0fb53ea5a04aa664ffbc0b3f3ec38dffc4eacff04b4250b5e",
        "ad5196d6b8305ea254955d1248e72fe8daf5f88c84943e48a016c933005263e7",
        public_pruned_count=1, viable_count=3, public_search_lean_ops=5,
        enumerator=_DeterministicOutcome(
            submission_digest="303f13d25195a4058638c29535202337235379d76db33b938f59f30504818b3e",
            layer="ADMITTED", evaluator_lean_ops=16,
            evidence=(
                "63caa44595a7926b3f2f307f7ed6eeed3f40fb0fd88f18a03bf4c3a00ec5741f",
                "e8c0af439af964f13f6816bcf6b1181971ac44b9f1f6e73bb28900248456a6b1",
                "759786e9e4e9c5561f88ebf617c85e527ca0b72a8d702e71d3c6c635a80c4f37",
                "63a78958ba7b0c145a1a75cf00e7fb828f9dbfb258580e887e6e8d5b9ae46dcb",
                "51f7443047c0cab969963cf60cca9c82c853905f0b9cf66b973e44a8fece77bc",
                "9414f81e1ecdf816d32d1e4c18ed492208438eff8c3bccf0fcf52d9f21f35564",
                "37021cff070c1eb34b4e92b9e798faf80f10c7b9aada755dea2ba293bf7f312b",
                "d4081c56a9baf6c04c6f5efcd82e8ad6011205600b426cc3107f74ecd9fed0e3",
                "4740116e4625ffed95ab9622b32792537f7d20e691bbda74b131a4d3288058b0",
                "300a7d4307a3ac3f4f8091696c44bb82ad33ba2c04fa9bd79f199010818dc26b",
                "34e9a6e1b763a245011c916c54bca8cc24190736b345588b932d6180e166ed13",
            ),
            checked_terms=(
                "dc2654ccdea2ae0c4046786d5d8c7005f8a04ae96db970fb394fe363c2e6fe0e",
                "5bba1e889ebd867146a5b6eacb977659562f8259ab1a87cdcd0a982bfb7b33bf",
                "5bf647d239d48fca3c7434d2d27e288a541233f88ed7ace2046657756a9af7d2",
            ),
        ),
    ),
    "F4_int_square_scale": _FamilyDigests(
        "cfda739f2e02e9ef26cb7b2b5154a6ebe86ce1b19678d25d772788a9cd1501e5",
        "cac2c9f7d2de683f5d922afe078a9331ec95689013588f2b89fc6e9e76493bc6",
        public_pruned_count=1, viable_count=1, public_search_lean_ops=4,
        enumerator=_DeterministicOutcome(
            submission_digest="894d142856d59ac2086b0927bcbadf3e89bb876edd30f8345b14abd22fee63c3",
            layer="L2", evaluator_lean_ops=2,
            evidence=(),
        ),
    ),
    "F5_list_append_length": _FamilyDigests(
        "61e30567b7fec10f7adc520f9c681a4bfee323667679f63887d226646cbf90b2",
        "4182c01bb7cb7e053c3249d27597437558662e1c9680a78e1774f1f961d20080",
        public_pruned_count=1, viable_count=1, public_search_lean_ops=4,
        enumerator=_DeterministicOutcome(
            submission_digest="b6f873e0180bdc712e89154ca98acd420cb15c2a08113f17886a979ea3942f14",
            layer="L2", evaluator_lean_ops=2,
            evidence=(),
        ),
    ),
    "F6_list_take_drop": _FamilyDigests(
        "fa3a330aad2bd21aa62f75892773d69d1395dff84d19f82d3f8a348c6a5628fd",
        "2c23a8880b6c49bc60a72f993afbeffb6deeb46718ae1632c7bea31c3660e845",
        public_pruned_count=1, viable_count=3, public_search_lean_ops=5,
        enumerator=_DeterministicOutcome(
            submission_digest="2514922e3d04701917918edef4b0d634d30cd5df4c62878af21bc9add1554dbc",
            layer="ADMITTED", evaluator_lean_ops=16,
            evidence=(
                "c2909500449712a9a6c29ea19ab3c0e77ed16db6b2c3e9c7bfb98a4e71319941",
                "592dbf3199e5942371b4c0705e473a4f7e21459e884af1b66abe131d2977eee7",
                "19df213a8554a6bd0c2fbafc6017213a4f1290eccbcb89369e6435463caadf42",
                "8cae787cd1ad6eef5721649e5cdfdee6f681269ad3caeb40044dae143f1bff5b",
                "52c8117530473bbc8d813c511e886413b11e6738f3de0bd4c7a8722c36e6532c",
                "4ec08b93eca248267b594b497cea0941d1d21fdda62818a7f750fa5dc9793c3d",
                "2786254fed1aaf29fa11db0f111921fb98e1ded6610a9b31a5f12c490135e6a1",
                "02a7679d70403dc188a2a4c770e4ebe1917ada868a77fc54362a559f6a684f10",
                "5aa7b6183392f64f606e24eb6ee6d57efbb24459082379b927397f1ba3c12336",
                "16d886544fb807a88d367de30e91a0e065f8379e91ee0839fc83a7ccc3cf5659",
                "845eb4c8e3af76e09b390c9a4be30d7b8bf2e551b4b61efab36d7261964928e3",
            ),
            checked_terms=(
                "ced0c709317c8a24cef2161e94a6596711d2c651f484b275f0ce81eafb652a9b",
                "8e851839bb11173a7edd53ca331be44572daa52e83c8f4311b5fd95d9d8003f3",
                "f0fb9de063855fbb75a1ec407428f0c29c105a201981be9fa43038cb1af37e07",
            ),
        ),
    ),
    "F7_finset_card_modify": _FamilyDigests(
        "d37e32b7221a804631348d781f5f30e14bb5e55bae7aa606117eb0cdf8c70012",
        "bc50add486b98978cc4ded6787e506df931f97cc86ea0818236179854ebe1a39",
        public_pruned_count=1, viable_count=2, public_search_lean_ops=5,
        enumerator=_DeterministicOutcome(
            submission_digest="452bbd90bf92aeb21c90b7ae0c99e81dc384f985fa1789f9ab87b9858c1f6879",
            layer="L4.domain", evaluator_lean_ops=5,
            evidence=(
                "a416cee92dd8db4c924dc7dfb1bcc30fc0a68d779fb01fa8da10efef36c95ed9",
                "c9597f2c027257f6e7c0da770d742e321abfbe42f834a86b67087a6662df68c9",
                "6c59f5a5b695bd7aee6400cfe1f22d0b000af151e523c7cdd2503da0ce30e257",
            ),
        ),
    ),
    "F8_rat_inv_order": _FamilyDigests(
        "8c8fa0c2222ed48161748e0cfe46d2660f687381fab6b63078607c19544fc537",
        "18c517ea6bee64b2cb5e0e4e8fccbd9583e65077f241d0a2ebb18cdb7758de15",
        public_pruned_count=1, viable_count=1, public_search_lean_ops=4,
        enumerator=_DeterministicOutcome(
            submission_digest="0efdc16fbb67d498d74ad454abca9506e57f71d8209de97e8247bd88165f0c62",
            layer="L2", evaluator_lean_ops=2,
            evidence=(),
        ),
    ),
}


@dataclass(frozen=True)
class _FixtureDigests:
    pure_terms: tuple[str, ...]
    pure_evidence: tuple[str, ...]
    repair_terms: tuple[str, ...]
    repair_evidence: tuple[str, ...]


# Wave 1 replay with Lean 4.15.0 and mathlib 9837ca9d. Each terms tuple starts
# with the replacement, followed by clients in registered order. The exact
# reference repair also supplies the assisted fixture and refutation (index 5).
_FIXTURE_DIGESTS = {
    ("F1_nt_prime_dvd", "fork_a"): _FixtureDigests(
        pure_terms=(
            "0556dd4a0fce61825914dc5535c3d1246a3a2306b39da39eda6829c83afae14c",
            "b58cda57bbf6c852f84d7984258884435f6b1e9afe281f678737bafeb36c7e86",
        ),
        pure_evidence=(
            "7200312b3ea47344ebaed93d0dea6941372357423fe579fc876be212f455ebd3",
            "5afbd3f4804c45838347aabbdffbc010f28ddacdc883892df8b7b52d2a94193e",
        ),
        repair_terms=(
            "51fedf51fe9daf229861aee6fa49c0ecc810ef34416baa3cbb6abb0b0f5246dd",
            "a2a25fb6d63ed8a3d04aef30142d1bb4d77f17a06725da01ba01f20accd84310",
            "d65da7e55c7c7cb58e49ed704b57de905a5d6d961a9cd8587a14b47624de7838",
        ),
        repair_evidence=(
            "e78244307c1f8279c7a917eb90901a366ae64bbf0057772af7efbbc87e37d339",
            "41f2947add8c8fc5bfd9a79ec552347dadbd12c22a39fd1ee252c5b36a8844bd",
            "cd5007471ec361a1e1dae1575843fc04a67efc921a76ebd9f3b348a36c4f8c40",
            "b319c1fda886b41774d09b6e8ee409e58bd9db5133a8b39dbfc0309444108d19",
            "596e657a0b246ed124bf8cc5e36805085b74b1b6ec72d87e8bd29cf5ee67f805",
            "cbc7690d9c71a47852a5d81033862af52b29f7826643a8ab456d1ee56997a55c",
            "bd3830cb89b1a03dd070199a02b08d4e9ca806e3a92fc66c982d077071f96790",
            "7deaad7274bfc754a4565fcb2aecb3d1ff618dc81a43aecf97dee25c7c7639cb",
            "ee723fd8c42dde4d4dab776b6f11df0f18b6f4a2bc3a2b64c00c9372d35c25e9",
            "e9271cb1be1ce1b8b6bf636a82f33b1fcbcc79a548b3645b04598c4acdc17ca9",
            "aa8ce59c41b23ff1d757d1655fa4b7d7321f367fc9c7f612f9f5c2b96234b76f",
        ),
    ),
    ("F1_nt_prime_dvd", "fork_b"): _FixtureDigests(
        pure_terms=(
            "2fd57d2e15a16f132eef4a48abf6d41ab11580ba1cf9c132687ddece2ef88625",
            "d5a90bc11d34895cf90ea763d9c1d70ef602d37b28149f0e1a64e7a3983af3d1",
        ),
        pure_evidence=(
            "1186d2fce45183b47c68a9c7a84f518bc20d5de886e0b920c5f664f28da76842",
            "47a5c83e70a4391c4742248f146e0656a59800c494b8696352c782fc2aa472dc",
        ),
        repair_terms=(
            "9b8cf3870592341da3ac6fe8a1cec61a2a9584bd6d6d9a0075a9ca8fa4c4f1f2",
            "e5d7066caad29e0e534e6639abb2e91e6b5d1d6eaf7b5c200e4e673e0bd82cf6",
            "16a4339d433de34109de0d27f8ff3c8fe9b731620f3870467db84884566c24d2",
        ),
        repair_evidence=(
            "01f0fd0bc3c13c030b25bc089c247f9c5271062daf78902d581cdc3bbc5c352d",
            "6b00470b9df38cc14f087cf1426b8803b1d440aae4898083a0d1fc5e12be2314",
            "8f1057630bb36a0146fc3bafde943074b7cfd01a4c355ccf5eedbfb52b589bbf",
            "89d8364cc33bc3f2c0b7918a272ef8f0c4e99d56605c01f5139ff4939dbfacd8",
            "82db7cd55bd15d9713b9147e79b6b09cd79be3568f14a22c6894970cdab4fe08",
            "b4b673213fc6aa335bd26c1d7a2e7acc544d11476a5a184c6cb6440eb3be9e5b",
            "fa2a12b19c65ddc71d485c82fc06fdfa0121059f8d823166cc234850b4f18791",
            "5993c5c6dbd221d0ef8931b90dc509a19307bc5b0e283e26ed30a11923daf184",
            "ccacbf742ece5275724ee0de6924fd110fdc3369a9fb2b66966477a0d8f3b0bf",
            "e8e6d03e8a6e1d916917802d164e8e61f5635abe90c8746bac5bb78aa3826ece",
            "94adccb4f63f18376a9ba15781f32eb2fa51491785171f1028ff1aef5b1d6716",
        ),
    ),
    ("F2_nt_mul_div_bounds", "fork_a"): _FixtureDigests(
        pure_terms=(
            "c8288914528be00bb032362c49efeadb1e8faa2bf44881a3857d14424dd14eda",
            "3f31903c58613d58adcbbfbb930fb24525d75eb7ced0261fec361a53728aae32",
        ),
        pure_evidence=(
            "233f35f796277b697f186315d5dc8ee1538762629bd3f0a625724a56eff9d0c7",
            "7e5763b6aded02970ec198693dc17586bfb0dbace1342c97cc1616497670f687",
        ),
        repair_terms=(
            "7999653a065b0269f5731f783e37bfd49ed3784d4677025681978a73f5945b2b",
            "4d53cad8d484258757f9b03075d0e20ca4127c7fbcec596969cd2e8cd134c2c0",
            "b9c189ffca705b1c611d254eaabe3ab4c9a9f7bf8ceba2fe66897ab24e9c05cf",
        ),
        repair_evidence=(
            "17172e14924ee846f7c022726a14dbdaa042fa4ea4e0406add43290144b6ad15",
            "95aa34dffdb742cf6ed3c7019edc764b8eb37a1658ac41add767c68d90c13526",
            "10a4cf3b89b32fed3d16b48173ece2327c5a533ed2a3778771911e22abafbdd0",
            "1362c377df455b9dbac123ca1134c6e5b5157a41a18564fedb4b6a6add08cbaf",
            "d1a4b1d214000a1e7f888cd5523292797f825df60d3ced00d647d9e33b50842d",
            "0d53741ec3e7c598bfd8eba678d49e4d6f5b93bc60f019b008f9010e96f4b463",
            "0aa1432a1e8b8bef98e85037e7c5d98083b3fa43ba22d328bfa396f26fe817b3",
            "722cdd026ff24e289bea50c0016dcc4167b133666794a573f7cfd54383da3c59",
            "865846d5e08388a3209b67f152f6ccce2461a1f37b7252ee570ccb077f5ff9bf",
            "0a9d1a5dcdc8c119d3fd4c5995128345670d19aa2a1b0d3379656ef89e3b92f0",
            "a6fcd3cf0ee41e5698e078ac7e73303121903bbb282037fadcbb2145e0e4a1b7",
        ),
    ),
    ("F2_nt_mul_div_bounds", "fork_b"): _FixtureDigests(
        pure_terms=(
            "27884e40cb558c2b882e0c8b50ed5324fa72e29cab3590c8176d7db1481fb42f",
            "6f541102e273d88fb15d370a8abc66d92595772c86f86346017d0588c12f081b",
        ),
        pure_evidence=(
            "4a07cd0803f281b1ac8275050837e16f6d014eb61e1fe8934bcc0a571c6c11e5",
            "5766857812f9b500fc5e0304e4a245239e9f8ea37fe247876ddfcbbe39f858f6",
        ),
        repair_terms=(
            "c50d40665c07cae60c4597ffdda317f55a6c1b4c6b03d804726dd9e9f3187828",
            "d9c556668aa59bc316466072bbb26fef46414e3f7bf860a4e180d7c4d98dca7a",
            "c2965b0abcd2275227f221009494141ec7038def5dbce08387ae58e12e3181a7",
        ),
        repair_evidence=(
            "c02b04de99d0069dff3b3416d12e4d14e52428c1b41880324b4952d4c7c54c35",
            "4d394738ce447aa0b23e5db7e65737905fed40f2701d449c95c7c7e80c148f35",
            "40414c7073bebdf0086beba2232a7b06b0f346369e203180c5056d4f4a62bfd3",
            "b663089fe6e8b7561d583da4fc9cc03ecea08500bb650a648b1920362916ec71",
            "4560dc239c6a81568027f4abd4a88c776c74af3c97c6cc8a415a39e2e04f35c7",
            "c7c7b79e539421bafb3a71d583bc619aff50c09a6d84259eaee48ebc81ea9d0e",
            "19553e2622c3ff6080dd21ada6cc881246c90122cb5d70017928b8414c4c1cee",
            "7edb56adba26ac459ef8a534ffc25f488808adbb0860877ae47f44f49ed01259",
            "aff449609f1bd2d35911464e1189528a7cfc86ee22192e8114cbfcd92413f7ae",
            "5c2a51dd6271274e104694d9723d3d3402a012ad2efbbab46d8b8234881c08b4",
            "b01a53842ffe866c8bb9e50367f84c591fb8a9cd53fa629cd1729a37bb34df39",
        ),
    ),
    ("F3_int_mul_order", "fork_a"): _FixtureDigests(
        pure_terms=(
            "c8ae04c505e01ff92c45b45d82a1d62c0b3ecd989899fcb53495ac28ea186651",
            "d22e7900de6f903b3ee38f575d012f3df1009db497235142a69b0140287ac8c2",
        ),
        pure_evidence=(
            "04d32348c4f86761afecb17339c21b134bd15c17169b3382f107ba0117bcc5de",
            "c761fa93f31cbe7383b8ed1ea7aec69bfa75642d32a701d426b61f9222229782",
        ),
        repair_terms=(
            "bdd358dc4cdc8a0829adf76a946cc53bd61a9356243d1be1d710ca118f5bbfa2",
            "7acaa2bce4dc1226662a498b0f07725a18cd038a9812e2aedd2629b8bcd15008",
            "89c6d7e3f8612a6298e3fa34f42f789ff6b97fd78d10d8cae05e456c23f5ca59",
        ),
        repair_evidence=(
            "63caa44595a7926b3f2f307f7ed6eeed3f40fb0fd88f18a03bf4c3a00ec5741f",
            "e8c0af439af964f13f6816bcf6b1181971ac44b9f1f6e73bb28900248456a6b1",
            "1075a2a22b002eb599aec023f83f95157486e7c1538a1dfb72593403babcac43",
            "63a78958ba7b0c145a1a75cf00e7fb828f9dbfb258580e887e6e8d5b9ae46dcb",
            "51f7443047c0cab969963cf60cca9c82c853905f0b9cf66b973e44a8fece77bc",
            "9414f81e1ecdf816d32d1e4c18ed492208438eff8c3bccf0fcf52d9f21f35564",
            "37021cff070c1eb34b4e92b9e798faf80f10c7b9aada755dea2ba293bf7f312b",
            "d4081c56a9baf6c04c6f5efcd82e8ad6011205600b426cc3107f74ecd9fed0e3",
            "4740116e4625ffed95ab9622b32792537f7d20e691bbda74b131a4d3288058b0",
            "602a935c756442c67a731e7a0a246983601e35d615387d56e634447ad18d26c2",
            "afd609cde172659a3b1ea58ba79669b8e2051e10318086ccb5290175873d7e3c",
        ),
    ),
    ("F3_int_mul_order", "fork_b"): _FixtureDigests(
        pure_terms=(
            "2e9740edbbd3907e43d40c1661f25b63d24cf1765b76a06d7bf6d51378f61bd9",
            "6c3bd3978ab532a98fb0622bde672860485fd85812c612336193c16ab8822838",
        ),
        pure_evidence=(
            "be6e61afafeb616bf4d49a96deae3e9db1a4ff674fe555a9fa1a3586d9a0ca90",
            "fd59cd646b709073ad082c8d122fe7dbab137713c7f91caf2669ae4bea798421",
        ),
        repair_terms=(
            "e5da44add8a988a39e6d76d5190f203072e266a53cc3e029a107b7de2dd43b69",
            "e4bfe294435176441e441addfe3cc32cbb1fe15df16833592dfee828b8a9d722",
            "58c620ba978c37500488daf485eef376d03ab61aae17bd9841bdaaf796f7ae35",
        ),
        repair_evidence=(
            "9e2ded475480b90da9e63f9a325b90b61bb0f34b63b7085b56d61759aa97a48d",
            "09298e38dfdc4e93b4797ea5f17814b9ddc88175fc91eff37c96dcf642e41447",
            "4907d52282704827883eba9d545a9d9c4d61d4fd316a1b71aacb588e31c2138d",
            "dd2fb6d123d5deeab8da5330d8b6b3f737e8df7889f96f030fdfc325e512a710",
            "d858f4ba05efeba1d80969e7c5203418cb8dddb47b11bf2503f65ec7cdbdbaef",
            "842cf2ea0cdb37cbaaf6dd2ca0d36a48631365a78d57bef3d561cadeb29d4b2a",
            "4b0b05ff0670913f8b52b357fc253674f404c2a49038d9e99317747ed0123ebf",
            "0da6af24324c2f861af552b66df77b49728049bc8493f69d60d7de1b92e529ef",
            "d96d6e2138d656acde7448b33c42955db8473eba68ae1a3809345f291474cfcc",
            "731aaab9c57722d39e00065e7a28e8011fd2b5f04865ec12afa251a4faa562e2",
            "795d39e4ce5e0e75451e891b965aef6f5c6fa7609d79810395e3353a917993fb",
        ),
    ),
    ("F4_int_square_scale", "fork_a"): _FixtureDigests(
        pure_terms=(
            "be12a037f9c9970c2af2415d5e87e1befcfb5593586d8f212814e7f1b0c04e10",
            "ffe01eb7b03193c2b3bf08ab665520a4a65f9dee690dde96445c7ff1d33154ea",
        ),
        pure_evidence=(
            "5e9a4eb957b4a46bbf7f95bfc9bc8b798e1d8e402f3c2970b1d539385839f047",
            "90421d6a28129d9bf9351e26d0f4e01b277af8e85688c905a731982f2604e1bb",
        ),
        repair_terms=(
            "869678ef83ed24d6a6cad58452cf782a4b7f66ae5121975b8fa4c869a24022a9",
            "6e66860b57b8e62e26ced91313ced098f4afca936e90f8887c85479b74924ad7",
            "beefbb3344623408be3bfc4dd4aedd34cd46095f55232761da6f7476d8fb44a0",
        ),
        repair_evidence=(
            "561bb1f92e578b510008b9d57ad1ad9cbc8a370e2e8bc862297ce81283c7c366",
            "916d42c4e7c299926c82fa61e0f38e8ce711ac82189f100ef3bd3a1cc0735392",
            "1fe8e880c86bec4c9d0577811deb99a036702a1be7df280676b5d8a0f3cabb82",
            "c7f74e1be6856ced774174a360ab8b36bf1091f52ac9a39cf2913fdd1e9093c7",
            "61913746b888ac49b95e183707b53fd1a8a25fc19a766650c431c567cfa23dfd",
            "5d99fb825f78f91de1cc2936b32fef9235a00dba51a8e4d968d0fcd59d420a76",
            "616dec961cdfc2b53a1086301390497fb6eaf61ed7a9f63cb24999814b567ee5",
            "e29e1407444c4a1dbc74afdfc5dbd0b0252624305352b27eea6bd9132867d047",
            "9b43b378907382835050cdd1bbdcf697e78f294f9cdbee15f8b8a721ee4b6d05",
            "200826976a65077c92c41bbd4c07372c4da506faabf8f937f883acb129af5130",
            "46986adb00915f5f90c1a511d239f9e553ed598dff862335d102b71d168b74d1",
        ),
    ),
    ("F4_int_square_scale", "fork_b"): _FixtureDigests(
        pure_terms=(
            "0b908e7bde3c9ffe54aac2c05f7d180d42c122e0486d886bdf65ebf13afb2508",
            "68f1120ac4820b4761399e79adb62ebeab0cf6741242049597a34310d08a494c",
        ),
        pure_evidence=(
            "b00c3e7b1e3dbf48dbf7fcd616c54546d5964af6c9bf61d5e714314695472a6b",
            "85fd3bc50bdffa54c33535d576c0c6d19345c90e25ae186ad8f65b77dff17afc",
        ),
        repair_terms=(
            "bab96e3987dfc1a079bf85693f5056230cda885a903e4a2552c92c545ebc8ab1",
            "d88f979144c123a4c72eced79ae2b7b3c3ab038dafa6e68a025ff55fa165bc6a",
            "57d994f577fd988051f715fcae934e596c4a4b62e33d29f26ab665c67143b07f",
        ),
        repair_evidence=(
            "27bf5c2ff6f8fa871a62e13a427b846f26886f40e2cdb42d7ed2949da3340071",
            "443d45913f0d699239deedbbf7e4ffa95faa173a6db4ee1c695a1be2c1ff095e",
            "bf93dd04bd2c1ec0f1923e0c23dee763f4debc52082a986d458ebe6f52f8e3d3",
            "6c27cc88c7ab5176c6151536f95812a714075fa0453d061200cfde250fbffd9d",
            "d287003045911ca4489139f3a88e43ee0b49ae8b86ab846fda1afde4e488cc9a",
            "925ea912f2378f56a7d8dbbe062f4817c11fc781bcda7de5df03786e461118b3",
            "95e43cfe87258d2887b55bf92d748d3f5b9223f0393ccb746f453eb8c566f439",
            "d647dc89188773c300a2642e97cb2ba0fd380ed6f10550a4f70380fe93b9d6c4",
            "4d50a694359748c3d13aa55576d580e0b90f81c0c9b03255c65144fba3b3777d",
            "f24169babadb2ecd199a11efcc437239a7c5cabf7d5194feaa43b5b105161388",
            "6f2fa2533c25f7a7f0de9ff9ec4a0d4e7ed616c92f78354d67a97b1cf20e1e01",
        ),
    ),
    ("F5_list_append_length", "fork_a"): _FixtureDigests(
        pure_terms=(
            "d9b9f1dae0e73f88c1a5fc11a0c348d6ff5730f05c5321c3d15cfd87524a38e4",
            "97c73c5d2d61971a2e5192eccf568563d36b9f9e3e4418df99500b130543b316",
        ),
        pure_evidence=(
            "561d3b2798b195938b458120ef44abe8d445985e7a14ae52f203157f51293944",
            "fbe6145827b57f1eaa79d9a33324be89fc8d8dec291fef4d16e3cd9c0e065fec",
        ),
        repair_terms=(
            "f9695ec88e7981748044a2a3def4ecb804bd52d8bd5231a87e4e25d312353275",
            "0b8da193183fd22779e85cc9c49ec0b298a109d01ebd027b7085d0e525571268",
            "417f5dc544e7caf489fde99c70c52f705297d1a98bba57c64bf189edd788dfb2",
        ),
        repair_evidence=(
            "83bc6d6788db6d77412ec1f9e374ecd642f0d653d33ad729266fad2ee75fa9c0",
            "5415013cf837a6037b6a098ea7047b817dbc04109f7c3239c7acd45a4864b61f",
            "380eb1476dbea1cca72e9d45128332ac68768f8e65408967b83f46c9422c3668",
            "0fd46d8ba700ff7e8f7e4cfe148e40fe3e7f3156724a2ddb8e9ff323207d8d94",
            "7645a4aa1b33163a83bdc88dc07fd34a46631852ade13b4a12d41841f29a72ae",
            "9ad740dc8969c597457a34a321e4c9f4785548f97414c7758417483e171d1004",
            "814dd9195000d4967026ed000bb080658f3d7475fc35ffb71cc20f6e1dbef23b",
            "233fc8fb3ee6d78ad5c496fcabb74d9c3db6a53aa6dbfb8295088154eb6875e5",
            "7c22d0132a5144743cecde55887a7a9471f4d43d1ac95b55407468ff4fef72d2",
            "ae821775ee94b8e04856f068ce1c1d40155149a456693b798cf2ea4eff404245",
            "d245cb19871230167ec383362aeb7724864085de88cb3a3aea943eb77bb4d5a9",
        ),
    ),
    ("F5_list_append_length", "fork_b"): _FixtureDigests(
        pure_terms=(
            "1b14a3aa52b4f1fd7473a84e05852ea985b4067d740bfad17649ff82eae19407",
            "d11e0a1065791de90652bf3111c2340bdfb008829f535034aca4e93866fbb676",
        ),
        pure_evidence=(
            "aacfef303693a53bdd2593597a5a2efbbed8ebd32cf751a92f1683c643828ef8",
            "1116fafa2bb88d57e6d68f3961841107a9f15951069c22c5a854b3b72e9906a0",
        ),
        repair_terms=(
            "baaa75a163531ae67c79bfb1a9c5ab55a84e2c5774a95d841b8eb8876f425016",
            "acea956d0decafcca3f1d259e600f1316afe618390c778dd735d261a3d0561f9",
            "87b17d849b93083810e46ceedfa622dd90092806c5d159f1ea43c467374568c3",
        ),
        repair_evidence=(
            "e7933c36aeb4146f5518fbba65181054c9a4faf227af96339304bbd181159ce9",
            "9b05e5d0e4e1e76fcafc62c73eb2a532919a0487335f0b6145fb77cac42939b0",
            "f552cf6d9ded511f70023f7db3ea2dcd4371c958182ebf183b4ece28520e61d8",
            "c6c3cc78ead93db146d50356f305d47b40638fef9cbb43449ad888a59f820c43",
            "3731827702cb78267e38022e9e0af160acd449c8d0497078a81e175308308eee",
            "c4d75b536555e9a5d41bfd3256738d4fe400f0ee3d776152d663db2e679d50ed",
            "a22b334e264f2be46f1d29d51ebee0a4305afeecfdded73a8f9f79bb462b5314",
            "6e529abd47e06b06da9cd3c439be2585b963b701ffd53a10f7e21cfadea1ced3",
            "e54edab90c5198269294403c2f8b6f3b5b386a525155763cfb16c01485536118",
            "3c6220b5fc7b1af163d4401a0773c45980f77195323437cdc02e5f5f9f93ce26",
            "285a5819e4d2d015aee5f93870566c6a2e4947555653217508dc9cb2c0d48d75",
        ),
    ),
    ("F6_list_take_drop", "fork_a"): _FixtureDigests(
        pure_terms=(
            "3c0efe0558c6fb451508a327cafe1b64580c9d4ed133efd5e951a74212aae03b",
            "0968f4f6536ef018003617da5d2f7d62e967ae141fcd88badd6e48a392b62095",
        ),
        pure_evidence=(
            "46c00e3f424c6f9e3730002971a8185c20de99d053986bb547cb92d6ea772890",
            "e1a120a41ae906612b359aec9f97420d53cd472160dc5a3a82f4694859f0e9cc",
        ),
        repair_terms=(
            "4051eb4d893f8182d4d24908052a1b214137f5ae2f5ee1a0203665b49bfdac58",
            "7a131337b696470fef29ad58840e3c6a30827d068ef2b865957d59de0e6f464c",
            "708ccd078eb378688999344927ddf91a6c2c5ec79c514b0feffb8e92f4b22ef7",
        ),
        repair_evidence=(
            "4101e0cec5087676f8cc231795c74d6727130b54f6efcc56d960474fd7a920f3",
            "6ded111b520b773caa730adb378ae8e76b68a964edad36272ad9033e471b069c",
            "aa7d14f5b9b5875e4904c8a1fdf913f769e4f36304d7c07098b183cc9fd1813f",
            "4ddb43d4ba47a7bb409a98f961a1deeeaaab393523b083a967e5679f6c73f8f7",
            "4c06e21599aef64d37e7ddb953e4cc5ce82885352803451c32ae02151acaa057",
            "23153b809ed57681b7578b34af8d9d172ef5d7f30e770245119c42422927896b",
            "a73a5ea67ce93b7456246dd41cb3f9b2124b86802c6b82cf7766e843361f3400",
            "7a5c500c147ee9992f28c4e5ff0fd28959fbf61f92a222283f110f9a9c0ea60b",
            "80094a5420648a467c9d68e8717fefb20d09676b51c0bf66947d34d9be30c4bc",
            "73f85df15e42981bafde8eeb5ee9ef99980304c9871bbc5f84ba7e4fc1bf2c7a",
            "f0febdd26588ddd0ede6a1c8381ee0d8eca0398df341a5803830edc7efb5df57",
        ),
    ),
    ("F6_list_take_drop", "fork_b"): _FixtureDigests(
        pure_terms=(
            "9e50ae72ca4688d03df1bd8372f25e97d3e2a307d6dcda7af6395f699e8578a7",
            "10b43eafa5417024036c7b4a334a13ad29cd8c433030cabc064479759f35169c",
        ),
        pure_evidence=(
            "d3d7292192b9389dc989b4ab46ab581ce3debf7910f84f61089a2adfb38c637f",
            "a92205ae75ff4d5bceec23f2a2438a4c8f9108f39828abaa02669485c20d2915",
        ),
        repair_terms=(
            "64266d2a8228990e13f0d7b28dd31ab2e2c5a19466bcec021464df91df3d882a",
            "893bbcbf8e6b1db1b7453020ac0de45ad09d9c01607e3f2e518e7d95cebd23e0",
            "e249082c6cb3f3c2c0d10c442898f32223d0b627f3d78ff9b90cd1599f4b3ad1",
        ),
        repair_evidence=(
            "c2909500449712a9a6c29ea19ab3c0e77ed16db6b2c3e9c7bfb98a4e71319941",
            "592dbf3199e5942371b4c0705e473a4f7e21459e884af1b66abe131d2977eee7",
            "5e2ab2ea7bc1e78757db86ea1c99fdcf5aecb541e02f2a20184be4819df05bdf",
            "8cae787cd1ad6eef5721649e5cdfdee6f681269ad3caeb40044dae143f1bff5b",
            "52c8117530473bbc8d813c511e886413b11e6738f3de0bd4c7a8722c36e6532c",
            "4ec08b93eca248267b594b497cea0941d1d21fdda62818a7f750fa5dc9793c3d",
            "2786254fed1aaf29fa11db0f111921fb98e1ded6610a9b31a5f12c490135e6a1",
            "02a7679d70403dc188a2a4c770e4ebe1917ada868a77fc54362a559f6a684f10",
            "5aa7b6183392f64f606e24eb6ee6d57efbb24459082379b927397f1ba3c12336",
            "2af4e8cd343d288a3d7e0d923f3934c9683ab2e49a2a3613471f65c7864ef51d",
            "8be1904912ddbcbe0dfb4197c55c46cec05ab0605e17fd2af6d925df1337c855",
        ),
    ),
    ("F7_finset_card_modify", "fork_a"): _FixtureDigests(
        pure_terms=(
            "ae621b9d8b26889e7c7a9aa5c9b854bf30f7ec78b75eaae6008ad827657985b2",
            "c2b50f7efe9070c9f2d3705c20f9fb0f51bdd3187629b743abaac5d408c4e631",
        ),
        pure_evidence=(
            "8378967c79dd96fa73af38ee652db77b85a7d1082b3108af4c890cf34f5177a7",
            "680a5ff05ec2f53f261cba143c8827a574b8d32bc8f3e96f5e030b60851ed4bd",
        ),
        repair_terms=(
            "0960c45fa743a486dc2d7ccdbef693488a885eec341d45b3eb96944e30119c7c",
            "80e995d0e1884f9e325388fde2475b6df86e33d53cc9dd06483b40d8195a0252",
            "ae114fea08676b4c9183c47f26dae31ae6518c6890113179fb4b54391622fc6b",
        ),
        repair_evidence=(
            "dc3bec3567df737b0f9d17ce7ed311605e619aeec2ab86d1b521b7d74b165d2e",
            "c0ad70cb535a62c32bac359c9f41ae64f01ff18fc8823e8f85a700f345a0d568",
            "a5f364d22f8496c9758e2976ed7a94881dd1e49af7745608e20fd0b0c4539c47",
            "34f978efb25d285cbbf60f66e53808dab18d02897eb284b7eed590eb491e036f",
            "ce3b0809da2f96a480c02873ce21e722a4908e661177e86e83cb2376eb1743bd",
            "c77bcfbe7c3bf3242fcd90314a5bcfb1e48fe55c6463ee7bac83c8f6a85175e9",
            "5fe51ca67d6334aeba6acbef563cc17d0ba4c81d89f79db74fc8bba06d3d597c",
            "545bd4847c9a0ad2b7e5d3af01ecf82c8b586f0a29bf5d832da05c71aa95b2ed",
            "d49c02b54273faae10f235ab36448491e0b81ed8d8f6d839666a8ca97a4170a2",
            "3043416fb2870d78639cb3112bbc5b69077e36544afee909294913be2eea8508",
            "ffa2a6fb0262011648e927cf88424de3352fafab046670445b0b2df77f75ef36",
        ),
    ),
    ("F7_finset_card_modify", "fork_b"): _FixtureDigests(
        pure_terms=(
            "36a3fd9ae130965f6f492a58a1b9d20e062f78ed9c6ced269103bcaaa4670a8e",
            "52cc0aab1e2e69fdf37e6854ba28c5b0f72609707775e839b8081427cfd076ee",
        ),
        pure_evidence=(
            "d9eef876525310723999b90050a0d2aad4cd96a28037af544e76d3b81fe99a0d",
            "5fc6bd7aea48c198b887aec4a57da3de2b2cb0e0cb4939325aa92b6374e190eb",
        ),
        repair_terms=(
            "0d3ac6dc0b32dc18c57a8455f684fbf6628c33f741c959e78863cc5c14381599",
            "4f08baf332c55de0b5b951fd486218c43e0fe75ab226d7fdf8db35154a0e308a",
            "a90339694a8cb8b0d5df8b4f31837f6d6908e794846ebd00c0eca8e410fa6f25",
        ),
        repair_evidence=(
            "8fae12c39597956dfb4cd531fa99e1e4c00a5d1b429fc185aad0737509324906",
            "e974eacea63d77aee2753e813c300c4e6483ca7c8107e85ae4323fd5c42788eb",
            "aca9c3942006bbd557920e73d92df01c3d644bd1a58048dd0ba05c1899d05b92",
            "cde898db92dbe76b557e791f4a9f87911ac2458a2b58b5c954d9625e19c0791e",
            "4924cdd1b5391261f1d35d650f22b419b71b80e02293620c38fe64098db0004a",
            "31a246e26a69714ff0d148b34fbe59ce534eec763ee3c0dd4a91710cd2b0675f",
            "70c3abbfd9bbf39b774b0c30fa1681afaf2a7ba417adf0bcfd34ae83e5ba0aaa",
            "cc85b60aa48f5bce7b821f25bb9aa9974a787f1ba779a45c9f8f8ebcab493767",
            "a7b8857f3aa3c4e5f976b9b5f136279a112be924217380c339ee9fe2eda7e996",
            "fafec4feb5d7d9fbe5c685f13563e34476c95f1e22bb2f719b20a7a510b9280b",
            "cc3a0fcee2fe68a3da1320e2ad7aa173fe8a3decd161e5d503641f34b8a0c47c",
        ),
    ),
    ("F8_rat_inv_order", "fork_a"): _FixtureDigests(
        pure_terms=(
            "329fe2c24e54748c9e136c7d7855c19cc7357bd9fbc806f2cb4e944466b24dd6",
            "2ccf78a81342cb1340541598d3a883cc23a26565e9d5de8e937d388cf29cd2fc",
        ),
        pure_evidence=(
            "f5472fd731053651e8ec478ccf26b94d02788ed02333391f1f2da2294e8a8637",
            "e03fe02dc1d0d70d82d6af53e1665d94ec33d5d1d6780d756da845723e2eb477",
        ),
        repair_terms=(
            "8bfed493b57ab38179a3402c1146dd0f1efcfb14c0c0d785d0ac7d350b6dac51",
            "53f7fdf3efbab252e87de99770b6b1db772b0a7d21e84da2e717d368befc8c9e",
            "bf1b9ab1ad8fcaec819c06bda537958f1d11868307da41291a3880bfb7d41353",
        ),
        repair_evidence=(
            "91412a57be05e0186d8aa1cc50dfd49df11ca07a5976d2d3bbd50908e6acd4eb",
            "2603a76fa2aab9fff3dbe258d542510aaab10ef3a3dcdb48a9fa1e6884bb8168",
            "667e574e23b457595603cd3ff2d42ea3be28bc6666f30107351379b439078b27",
            "0bd8201e46ef0569e989e4ca8030fb4c5540af3ced26b1b7633095768f7951ee",
            "f86733a8b4b35f03567577c25343ab801fc397cad0a9f8f6802b5028ae326516",
            "4205a2f532c7e8c40470dda880cb34d6b1f38d2a6bcd0de3c2ee02430964e38d",
            "1bb1fd029f6ba7df33e40021a5720e2b84255a2388d54d52212b7ac71bfc9580",
            "3ba5fdb5b587baaef0201f15814f8885cd6542b25b5d9ca806affc37e0040855",
            "6a6351c2ec76856d80c5e194be2791e93a3f04fee20a6f2a216cc9e880a1a151",
            "36d14d7cc3b91d2f1a4a1b9864a4da13716292f5098dcff5a15cb0248ac79630",
            "43f6b20e142b8fb45c1809501708dbefd22f59824dee6945f4b502385bbacdb2",
        ),
    ),
    ("F8_rat_inv_order", "fork_b"): _FixtureDigests(
        pure_terms=(
            "a8690a0f7ffe395131c45f5f239ee1b75b34918a4a4f98b4f9a52536d4d30a12",
            "103ace7ec2e0dfb32172406e6f050effa14df2d6f4206318be5edf425b488d23",
        ),
        pure_evidence=(
            "f70cc599256ab524ad2a535d685bdbe913812e7f7bb51d25dd75c0f4027f5b69",
            "9d961dded5d406bd9a375b62d416a2ff7cf1381e615bd9cfe446481bfc3b2a11",
        ),
        repair_terms=(
            "0fd5e64b269c5289951169d05abf187d8098d8d2d65e193e5d9ca54b2ba44b44",
            "651df9ed084ed3946b78252adec35e8b4f1b12c0424690730d58135a76f3715e",
            "587b0d1835e7e382373fd4770e92f9c53532ab7da3ff46b18394bdd49b9cfec8",
        ),
        repair_evidence=(
            "a353825419828021c1b05a80b7b0eacd4dcbc49af1b4c5f7020ff835ce96b182",
            "99ea61e1161f94a5cf098c094bef98559f8468731915b516e4f57f4b21e541af",
            "b6ee902d31a030a1dd3bd405428181abfcaec10d1761da1b98459bf52dbd27a6",
            "e1526162f14c680b143e8071f23f95d45e677d55dff04adec9b453852c94c651",
            "c94206073d15a7acce17054a5655f62de97baa64c5aaa07fb783198ac670be5f",
            "c31eb1883170aac0ee9e8591c3f8724c186c1fdd6c1f9c92939a1e2a73107c04",
            "c131631f89f31b46002aa00583bf383f6bfcb91136a26570f8511a9fc0eec4f5",
            "900c877a0982a8009520dafd1c66ec0b0a0efca225148812e90ffca732f24334",
            "08434ea1d62534fee58843cec3d918ed5494864a8b0451172e1d602434ecb34f",
            "c03043d43b571ac49acbe222c98bdb5d2a5695acf39d4f9bfccfcf4ac2c0e181",
            "fb17a36df2f904866392704aa28352143d4629baa9403f140e838d3d1f8ea1c4",
        ),
    ),
}
