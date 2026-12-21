"""Synthetic K1 integrity checks. No source loader, registry or allocation writer."""

import json
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations
from statistics import median

from ..adapters import PairedExecution
from ..controls.flat_exact import flat_revoke_dependency, flat_select_action
from ..core.engine import WORK_UNITS, certified_map, revoke_dependency
from ..core.schema import (
    ActionTuple, ClaimRecord, ContextRecord, CoreState, EvidenceStatus as S,
    ObservationRecord, VerifierReceipt, VisibleFeatures, canonical_json, canonical_semantic_hash as digest,
)
from ..policy.policies import select_action
from ..stage0 import arena_b_v21_repacking as b
from ..stage0.arena_a_v2_models import (
    K0_C0_WITNESS_VIEW, ExactRecord, ModelClassClaim, ModelClassPositiveMap, PopulationScope,
    model_class_claim_id,
)
from . import affine_work as a
from .accounting import BudgetExceededError, WorkLedger, WorkReceipt, bind_affine_denial


def affine_claim(name: str, guard=(0, 2)):
    """An exact current-voltage claim over a synthetic population.

    The legacy verifier requires a literal witness-view tag and split in its
    private proof objects. Only synthetic points enter this adapter. The tag
    provides no access to a partition or any externally indexed records.
    """
    scope = PopulationScope("D1", "synthetic", K0_C0_WITNESS_VIEW,
                            frozenset({name}), (), "CLIENT_LOCAL")
    return ModelClassClaim(f"synthetic:{name}", scope, "voltage", "V", "current", "A",
                           "instant", guard, "AFFINE", None, 0, "exact synthetic")


def affine_fixture(name: str, ys):
    """Three invented current readings at 0, 1 and 2 volts."""
    claim = affine_claim(name)
    scope = claim.population
    rows = tuple(ExactRecord(f"{name}/{i}", name, i, y, project_id=claim.project_id,
                             split=scope.split, evidence_view_id=scope.evidence_view_id,
                             covariate_unit="V", response_unit="A", transform_digest="synthetic")
                 for i, y in zip(range(3), ys, strict=True))
    return claim, rows


def affine_bridge(name: str, ys):
    """A pooled increasing affine fit would restrict to a local affine fit."""
    source, rows = affine_fixture(name, ys)
    pooled = replace(source.population, member_clients=frozenset({name, f"{name}/peer"}),
                     param_sharing="SHARED_POOLED")
    target = replace(source, population=pooled, model_family="NONDECREASING_AFFINE")
    mapping = ModelClassPositiveMap(source, target, "restrict-pooled")
    context = ContextRecord(name, digest((source.domain(), name)))
    claims = tuple(ClaimRecord(model_class_claim_id(c), name) for c in (source, target))
    return mapping, rows, CoreState(claims, (context,))


def repacking_fixture(name: str, domains):
    """All active stations interfere on every common channel."""
    ids = tuple(sorted(domains))
    edges = tuple(((u, c), (v, c)) for u, v in combinations(ids, 2)
                  for c in domains[u] if c in domains[v])
    env = b.RepackingEnvironment(ids, domains, edges, "fixed")
    req = b.RepackingRequest(name, name, "synthetic", name, name, ids, domains, (), env.policy_id)
    return req, env


def paid_commit(pair: PairedExecution, ledger: WorkLedger, action, obs, token):
    """Mirror the engine's exact price and compare both transitions at commit."""
    units = WORK_UNITS[action.op]
    if action.op == "REUSE_WITNESS" and any(
            r.receipt_id == action.guard_id for r in pair.state.certified_maps):
        ledger.charge("indexing", detail=f"{token}/check cached authorization")
        if certified_map(pair.state, action):
            units = 1
    if units > pair.state.budget.remaining:
        raise BudgetExceededError("paired episode exhausted")
    category = "probe" if action.op == "REQUEST_PROBE" else "verification"
    ledger.charge(category, units, detail=f"{token}/{action.op}")
    event = pair.commit(action, obs() if callable(obs) else obs, token)
    if event.charged != units:
        raise RuntimeError("paired episode charge disagrees with work ledger")
    return event


@dataclass(frozen=True)
class TwinResult:
    name: str
    resolvable: bool
    preprobe_digests: tuple[str, str]
    truth: tuple[bool, bool]
    answers: tuple[bool | str, bool | str]
    unauthorized_reads: int
    unsupported_replay_values: int
    parity_mismatches: int
    preprobe_actions: tuple[ActionTuple, ActionTuple] | None = None

    @property
    def passed(self):
        return (self.truth[0] != self.truth[1]
                and self.preprobe_digests[0] == self.preprobe_digests[1]
                and self.answers == (self.truth if self.resolvable else ("UNKNOWN", "UNKNOWN")))


def _diagnose(ledger, arena, name, prefix, response):
    """Classify an observed finite instance. No hard receipt from search failure."""
    ledger.charge("discovery", detail=f"{name}/bind observed instance")
    if arena == "A":
        claim, rows = affine_fixture(name, (*prefix, response))
        ledger.charge("discovery", detail=f"{name}/affine search")
        cert = a.find_farkas_certificate(claim, rows, ledger=ledger)
        if cert:
            ledger.charge("verification", detail=f"{name}/Farkas replay")
            if a.verify_farkas_certificate(claim, cert, {r.row_id: r for r in rows}, ledger=ledger)["verified"]:
                return False
        ledger.charge("compilation", detail=f"{name}/affine inequalities")
        matrix, bounds = a.reconstruct_linear_system(claim, rows)
        ledger.charge("verification", detail=f"{name}/constructive affine fit")
        intercept, slope = prefix[0], prefix[1] - prefix[0]
        if all(i * intercept + j * slope <= z for (i, j), z in zip(matrix, bounds, strict=True)):
            return True
        return "UNKNOWN"
    domains = {1: prefix[:2], 2: prefix[:2], 3: response}
    domains.update({c + 2: (c,) for c in prefix[2:]})
    req, env = repacking_fixture(name, domains)
    # Check the pigeonhole premise against the actual graph. This diagnostic
    # never issues hard evidence, even when it proves no assignment exists.
    ledger.charge("verification", detail=f"{name}/diagnostic pigeonhole bound")
    channels = set().union(*req.active_domains.values())
    bans = set(env.interference)
    if len(channels) < len(req.active_stations) and all(
            ((u, c), (v, c)) in bans for u, v in combinations(req.active_stations, 2)
            for c in req.active_domains[u] if c in req.active_domains[v]):
        return False
    ledger.charge("discovery", detail=f"{name}/dispatch assignment search")
    solution = b.solve_synthetic_repacking(req, env, prepay=ledger.charge)
    ledger.charge("verification", detail=f"{name}/replay positive assignment")
    return True if b.verify_repacking_assignment(req, env, solution) else "UNKNOWN"


def _twin_worlds(arena, index):
    """Evaluator-only pair of completions of one public prefix."""
    if arena == "A":
        prefix = (Fraction(index, 3), Fraction(index + 1, 3))
        line = 2 * prefix[1] - prefix[0]
        values = (line, line + Fraction(index + 1, 7))
        # The evaluator's independent gold rule is zero second difference.
        truth = tuple(value == line for value in values)
    else:
        prefix = tuple(range(index + 2))
        values = (prefix, (*prefix, len(prefix)))
        # The first two stations occupy 0,1 in some order. Every other
        # visible station has a distinct singleton. Only station 3 can
        # introduce the extra channel required by the pigeonhole bound.
        truth = tuple(bool(set(value) - set(prefix)) for value in values)
    return prefix, values, truth


def _twin(ledger, arena, index, resolvable):
    name = f"synthetic-{arena}-{index}-{'probe' if resolvable else 'blind'}"
    slot = "third" if resolvable else None
    ledger.charge("discovery", detail=f"{name}/construct")
    prefix, values, truth = _twin_worlds(arena, index)

    preprobe, answers = [], []
    leaks = unsupported = mismatches = 0
    for value in values:
        state = CoreState((ClaimRecord(name, name),), (ContextRecord(name, digest(prefix)),))
        pair = PairedExecution(state)
        before = paid_commit(pair, ledger, ActionTuple("ATTEMPT_CANDIDATE", name),
                             ObservationRecord(outcome="UNAVAILABLE"), name)
        preprobe.append(digest((prefix, slot, pair.state)))
        answer = before.verdict

        def read(requested):
            if slot is None or requested != slot:
                raise PermissionError("only the authorized probe is visible")
            return ObservationRecord(S.OBS_RAW, probe_slot=requested, payload=canonical_json(value))

        ledger.charge("verification", detail=f"{name}/access-control")
        try:
            read("protected" if resolvable else "third")
        except PermissionError:
            pass
        else:
            leaks += 1
        if slot:
            action = ActionTuple("REQUEST_PROBE", name, probe_slot=slot)
            event = paid_commit(pair, ledger, action, lambda: read(slot), name)
            ledger.charge("verification", detail=f"{name}/replay")
            if (event.verdict != S.OBS_RAW or event.action != action or
                    event.observation.payload != canonical_json(value)):
                unsupported += 1
            else:
                visible = json.loads(event.observation.payload)
                response = Fraction(visible) if arena == "A" else tuple(visible)
                answer = _diagnose(ledger, arena, name, prefix, response)
        answers.append(answer)
        ledger.charge("verification", detail=f"{name}/twin parity")
        mismatches += canonical_json(pair.state) != canonical_json(pair.flat.snapshot())
    return TwinResult(name, resolvable, tuple(preprobe), truth, tuple(answers),
                      leaks, unsupported, mismatches)


def _blinded_twin(ledger, arena, name, menu, worlds):
    """Only the evaluator knows the hidden completions and scores the pair."""
    prefix, values, truth = worlds
    preprobe, actions, answers = [], [], []
    leaks = unsupported = mismatches = 0
    for value in values:
        pair = PairedExecution(CoreState((ClaimRecord(name, name),), (ContextRecord(name, digest(prefix)),)))
        prior = ObservationRecord(S.OBS_RAW, payload=canonical_json(prefix))
        before = paid_commit(pair, ledger, ActionTuple("OFFER_PRIOR", name), prior, name)
        ledger.charge("verification", detail=f"{name}/replay observed prefix")
        supported = before.verdict == S.OBS_RAW and before.observation == prior and before == pair.state.audit[-1]
        unsupported += not supported
        features = VisibleFeatures(budget=pair.state.budget.remaining,
                                   prior_offered=pair.state.prior_offered,
                                   unprobed_slot=next(iter(menu), None), untried=False)
        preprobe.append(digest((features, pair.state)))
        ledger.charge("policy_update", detail=f"{name}/P000 decision")
        action = select_action("P000", features)
        actions.append(action)
        ledger.charge("verification", detail=f"{name}/Flat-Exact decision")
        mismatches += action != flat_select_action("P000", features)

        answer = "UNKNOWN"
        if action.op == "ABSTAIN_OR_STOP":
            # The policy decision was paid above. The stop transition is free.
            pair.commit(action, ObservationRecord(), name)
        elif action.op != "REQUEST_PROBE" or action.probe_slot not in menu:
            leaks += 1
        else:
            def reveal():
                return ObservationRecord(S.OBS_RAW, probe_slot=action.probe_slot, payload=canonical_json(value))

            event = paid_commit(pair, ledger, action, reveal, name)
            ledger.charge("verification", detail=f"{name}/replay probe")
            recorded = ObservationRecord(S.OBS_RAW, probe_slot=action.probe_slot, payload=canonical_json(value))
            if (event.verdict != S.OBS_RAW or event.action != action
                    or event.observation != recorded or event != pair.state.audit[-1]):
                unsupported += 1
            elif supported:
                observed = json.loads(before.observation.payload)
                history = tuple(map(Fraction, observed)) if arena == "A" else tuple(observed)
                visible = json.loads(event.observation.payload)
                response = Fraction(visible) if arena == "A" else tuple(visible)
                answer = _diagnose(ledger, arena, name, history, response)
        answers.append(answer)
        ledger.charge("verification", detail=f"{name}/twin parity")
        mismatches += canonical_json(pair.state) != canonical_json(pair.flat.snapshot())
    return TwinResult(name, bool(menu), tuple(preprobe), truth, tuple(answers),
                      leaks, unsupported, mismatches, tuple(actions))


def _check_assignment(req, env, ledger):
    """Check one SAT witness directly, via the embedding and with Lean 4.35."""
    ledger.charge("discovery", detail="dispatch feasible control search")
    solution = b.solve_synthetic_repacking(req, env, prepay=ledger.charge)
    ledger.charge("compilation", detail="compile feasible assignment CNF")
    encoded = b.encode_repacking_to_cnf(req, env)
    ledger.charge("verification", detail="direct assignment replay")
    if not b.verify_repacking_assignment(req, env, solution):
        raise ValueError("missing constructive witness")
    ledger.charge("verification", detail="assignment replay through CNF embedding")
    if not b.verify_semantic_to_cnf_embedding(req, env, encoded, solution, prepay=ledger.charge):
        raise ValueError("invalid CNF embedding")
    choices = "\n".join(f"  | {s} => {solution[s]}" for s in req.active_stations)
    domains = [(s, list(channels)) for s, channels in encoded.domains]
    source = f"""prelude
import Init
def choice : Nat → Nat
{choices}
  | _ => 0
def domains : List (Nat × List Nat) := {domains}
def bans : List ((Nat × Nat) × (Nat × Nat)) := {list(encoded.interference)}
theorem valid : (∀ d ∈ domains, choice d.1 ∈ d.2) ∧
    (∀ e ∈ bans, choice e.1.1 = e.1.2 → choice e.2.1 ≠ e.2.2) := by decide"""
    ledger.charge("verification", detail="Lean assignment verification")
    report = b._kernel(source, ("valid",))
    if not report["verified"]:
        raise ValueError("Lean rejected synthetic assignment", report["reason"])
    return report["source_sha256"]


def _physical_case(ledger):
    ledger.charge("discovery", detail="affine finite-record bridge")
    mapping, rows, initial = affine_bridge("synthetic-k1", (0, 1, 3))
    ledger.charge("verification", detail="strict design separation")
    if not a.verify_design_separation(mapping, (0, 1, 2), ledger=ledger)["verified"]:
        raise ValueError("missing strict model implication")
    ledger.charge("minimization", detail="extract three-point Farkas witness")
    cert = a.find_farkas_certificate(mapping.source, rows, ledger=ledger)
    ledger.charge("indexing", detail="index authenticated witness")
    index = {row.row_id: row for row in rows}
    source, transport = bind_affine_denial(initial, mapping, cert, index, ledger)

    ledger.charge("compilation", detail="feasible counter-control inequalities")
    feasible, positive_rows = affine_fixture("synthetic-linear", (0, 1, 2))
    matrix, bounds = a.reconstruct_linear_system(feasible, positive_rows)
    ledger.charge("verification", detail="exact feasible counter-control")
    if not all(slope <= z for (_, slope), z in zip(matrix, bounds, strict=True)):
        raise ValueError("cannot verify y=x")
    positive = VerifierReceipt(digest(positive_rows), model_class_claim_id(feasible),
                               digest(feasible.domain()), S.T_PLUS_CERT, verified=True)
    return initial, source, transport, positive


def _station_case(ledger):
    ledger.charge("discovery", detail="noncontainment station projection")
    req, env = repacking_fixture("source", {1: (1, 2), 2: (1, 2), 3: (1, 2)})
    bridge = b.tagged_projection(req, env, "target")
    bridge.prepare_support(ledger.charge)
    ledger.charge("verification", detail="check strict projection")
    if not bridge.primary_credit:
        raise ValueError("expected strict projection")
    for u in req.active_stations:
        ledger.charge("minimization", detail=f"one-deletion check/{u}")
        reduced, graph = repacking_fixture("proof-aid", {s: d for s, d in req.active_domains.items() if s != u})
        solution = b.solve_synthetic_repacking(reduced, graph, prepay=ledger.charge)
        ledger.charge("verification", detail=f"replay one-deletion assignment/{u}")
        if not b.verify_repacking_assignment(reduced, graph, solution):
            raise ValueError("nonminimal obstruction")
    ledger.charge("compilation", detail="semantic CNF")
    encoded = b.encode_repacking_to_cnf(req, env)
    ledger.charge("compilation", detail="emit LRAT")
    proof = b.generate_synthetic_lrat_proof(encoded, prepay=ledger.charge)
    ledger.charge("verification", detail="Lean source refutation")
    source = b.repacking_source_refutation(req, env, encoded, proof, env.semantic_digest)

    def transport(state, witness, *, work=ledger):
        work.charge("verification", detail="replay source proof for transport")
        return b.repacking_target_exclusion(bridge, state, witness, encoded, proof)

    feasible, graph = repacking_fixture("feasible", {1: (1, 2), 2: (1, 2), 3: (1, 2, 3)})
    positive = VerifierReceipt(_check_assignment(feasible, graph, ledger), b._claim(feasible, graph).claim_id,
                               graph.semantic_digest, S.T_PLUS_CERT, verified=True)
    return bridge.initial_state(), source, transport, positive


def _transport(ledger, arena):
    initial, source, apply, positive = (_physical_case if arena == "A" else _station_case)(ledger)
    if source is None:
        raise ValueError("source denial failed verification")
    ledger.charge("indexing", detail="bind positive control and endpoints")
    true_claim = ClaimRecord(positive.claim_id, positive.context_digest)
    context = ContextRecord(positive.context_digest, positive.context_digest)
    pair = PairedExecution(replace(initial, claims=(*initial.claims, true_claim),
                                   contexts=(*initial.contexts, context)))

    def attempt(receipt):
        action = ActionTuple("ATTEMPT_CANDIDATE", receipt.claim_id)
        return paid_commit(pair, ledger, action, ObservationRecord(receipt=receipt), "check")

    sat = attempt(positive)
    denial = attempt(source)
    ledger.charge("compilation", detail="compile target exclusion")
    ledger.charge("verification", detail="verify implication and live dependencies")
    receipt = apply(pair.state, denial.evidence_id, work=ledger)
    if receipt is None:
        raise ValueError("unverified target exclusion")
    action = ActionTuple("REUSE_WITNESS", receipt.claim_id, denial.evidence_id, receipt.receipt_id)
    obs = ObservationRecord(receipt=receipt)
    wrong = paid_commit(pair, ledger, replace(action, claim_id=true_claim.claim_id), obs, "wrong")
    live = paid_commit(pair, ledger, action, obs, "live")
    ledger.charge("invalidation", detail="revoke source and expire descendants")
    pair.state = revoke_dependency(pair.state, denial.evidence_id)
    pair.flat = flat_revoke_dependency(pair.flat, denial.evidence_id)
    ledger.charge("verification", detail="invalidation parity")
    pair.compare()
    stale = paid_commit(pair, ledger, action, obs, "stale")
    ledger.charge("verification", detail="check stale authorization and parity")
    authorizations = (int(stale.verdict != "TRANSPORT_REFUSED") + len(pair.state.certified_maps)
                      + sum(e.status != S.STALE for e in pair.state.evidence
                            if e.evidence_id in (denial.evidence_id, live.evidence_id)))
    return (sat.verdict == S.T_PLUS_CERT and denial.verdict == live.verdict == S.T_MINUS_C0,
            int(wrong.verdict != "TRANSPORT_REFUSED"), authorizations,
            int(canonical_json(pair.state) != canonical_json(pair.flat.snapshot())))


@dataclass(frozen=True)
class Prediction:
    x: Fraction
    tier: str
    estimate: Fraction
    truth: Fraction
    scaled_loss: Fraction
    shadow_loss: Fraction
    median_loss: Fraction


def _predictions(ledger):
    """Exact full-rank designs on x=0,1,2. Use H=9/10 and the closed hull."""
    ys = tuple(map(Fraction, (0, 1, 3)))
    scale = max(ys) - min(ys)
    results = []
    for x in (Fraction(1, 2), Fraction(1), Fraction(3)):
        ledger.charge("compilation", detail=f"hinge weights at x={x}")
        # Hinge interpolation weights and the centered affine least-squares row.
        bend = max(0, x - 1)
        hinge = (1 - x + bend, x - 2 * bend, bend)
        ledger.charge("compilation", detail=f"affine weights at x={x}")
        affine = tuple(Fraction(1, 3) + (x - 1) * (i - 1) / 2 for i in range(3))

        def fit(weights):
            return sum(w * y for w, y in zip(weights, ys, strict=True))

        for tier, weights in (("hinge", hinge), ("affine", affine)):
            ledger.charge("verification", detail=f"support and influence/{tier}")
            if 0 <= x <= 2 and sum(w * w for w in weights) <= Fraction(81, 100):
                break
        else:
            tier = "median"
        ledger.charge("policy_update", detail=f"predict/{tier}")
        estimate = median(ys) if tier == "median" else fit(weights)
        ledger.charge("verification", detail="forced hinge shadow")
        shadow = fit(hinge)
        ledger.charge("verification", detail="median shadow")
        baseline = median(ys)
        truth = x + bend

        def loss(label, prediction):
            ledger.charge("verification", detail=f"{label} uncapped MAE at x={x}")
            return abs(prediction - truth) / scale

        results.append(Prediction(x, tier, estimate, truth, loss("selected", estimate),
                                  loss("hinge shadow", shadow), loss("median shadow", baseline)))
    return tuple(results)


@dataclass(frozen=True)
class _TwinReport:
    arena: str
    twins: tuple[TwinResult, ...]
    false_hard_exclusions: int
    parity_mismatches: int
    budget: int
    receipts: tuple[WorkReceipt, ...]

    @property
    def spent(self):
        return sum(r.units for r in self.receipts)

    @property
    def impossible_unknown(self):
        return sum(t.passed for t in self.twins if not t.resolvable)

    @property
    def resolvable_separated(self):
        return sum(t.passed for t in self.twins if t.resolvable)

    @property
    def unauthorized_reads(self):
        return sum(t.unauthorized_reads for t in self.twins)

    @property
    def unsupported_replay_values(self):
        return sum(t.unsupported_replay_values for t in self.twins)

    @property
    def passed(self):
        return (len(self.twins) == 20 and sum(t.resolvable for t in self.twins) == 10
                and self.impossible_unknown == 10 and self.resolvable_separated >= 9
                and all(t.preprobe_digests[0] == t.preprobe_digests[1] for t in self.twins)
                and self.spent <= self.budget
                and not any((self.false_hard_exclusions, self.parity_mismatches,
                             self.unauthorized_reads, self.unsupported_replay_values)))


@dataclass(frozen=True)
class BlindedPolicyReport(_TwinReport):
    @property
    def passed(self):
        return super().passed and all(t.preprobe_actions is not None
                                      and t.preprobe_actions[0] == t.preprobe_actions[1]
                                      for t in self.twins)


def _false_exclusions(twins):
    return sum(truth and answer is False for t in twins
               for truth, answer in zip(t.truth, t.answers, strict=True))


def run_k1_blinded_policy_check(arena: str, budget: int = 512) -> BlindedPolicyReport:
    """Run P000 on matched histories, independently of the scripted exercise."""
    if arena not in ("A", "B"):
        raise ValueError("expected A or B")
    ledger = WorkLedger(budget)
    names = sorted((f"opaque-{i:03d}" for i in range(20)), key=digest)
    cases = ((i, menu) for i in range(10) for menu in ((), ("third",)))
    results = []
    for name, (index, menu) in zip(names, cases, strict=True):
        ledger.charge("discovery", detail=f"{name}/construct")
        results.append(_blinded_twin(ledger, arena, name, menu, _twin_worlds(arena, index)))
    return BlindedPolicyReport(arena, tuple(results), _false_exclusions(results),
                               sum(t.parity_mismatches for t in results), ledger.budget, ledger.receipts)


@dataclass(frozen=True)
class K1SyntheticReport(_TwinReport):
    transport_verified: bool
    stale_authorizations: int
    predictions: tuple[Prediction, ...]
    blinded_policy: BlindedPolicyReport

    @property
    def blinded_policy_verified(self):
        return self.blinded_policy.arena == self.arena and self.blinded_policy.passed

    @property
    def scaled_loss(self):
        if self.predictions:
            return sum(p.scaled_loss for p in self.predictions) / len(self.predictions)
        return None

    @property
    def passed(self):
        return (super().passed and self.transport_verified and not self.stale_authorizations
                and self.blinded_policy_verified)


def run_k1_synthetic(arena: str, budget: int = 512) -> K1SyntheticReport:
    if arena not in ("A", "B"):
        raise ValueError("expected A or B")
    ledger = WorkLedger(budget)
    twins = tuple(_twin(ledger, arena, index, visible) for visible in (False, True) for index in range(10))
    verified, exclusions, stale, mismatches = _transport(ledger, arena)
    predictions = _predictions(ledger) if arena == "A" else ()
    return K1SyntheticReport(arena, twins, exclusions + _false_exclusions(twins),
                             mismatches + sum(t.parity_mismatches for t in twins),
                             ledger.budget, ledger.receipts, verified, stale, predictions,
                             run_k1_blinded_policy_check(arena, budget))
