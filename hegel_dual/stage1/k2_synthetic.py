"""K2 on invented instrument responses and small station graphs.

Utility is negative scaled MAE in A and certified solve fraction in B. The
secondary net score prices a full work allowance at one unit of utility.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations, product

from ..adapters import PairedExecution
from ..core.schema import ActionTuple, EvidenceStatus as S, ObservationRecord, VerifierReceipt
from ..stage0 import arena_b_v21_repacking as b
from ..stage0.arena_a_v2_models import ModelClassPositiveMap
from . import affine_work as a
from .accounting import BudgetExceededError, WorkLedger, WorkReceipt
from .k1_synthetic import affine_claim, paid_commit, repacking_fixture

TRANSITION = "hegel_dual_transition"
FIXED = "fixed_old_language"
SHAM = "sham_transition"
ENLARGED = "enlarged_from_start"
K2_ARMS = (TRANSITION, FIXED, SHAM, ENLARGED)
_OBLIGATIONS = ("O1", "O2", "O3", "O4", "O5")
A_DESIGN_CAP = 7
A_SETUP_CAP = 5 + A_DESIGN_CAP
A_CLIENT_CAP = 7
B_SETUP_CAP = 50
B_CLIENT_CAP = 13
B_CLIENTS = ("east", "west", "north")
B_AUDIT_CAP = 86
# Fixed (per-client deadline, separate solver dispatch price) pairs.
_PROOF_FIRST_PRICES = ((12, 0), (12, 1), (13, 1))


def verify_hinge_transition(xs, knot, ledger=None, *, proposed=None):
    """Construct an attainable design-only response and refute every affine fit."""
    if ledger is None:
        ledger = WorkLedger(A_DESIGN_CAP)
    xs = tuple(xs)
    ledger.charge("verification", detail="affine embedding and hinge rank")
    report = a.verify_arena_a_v2_transition(xs, knot)
    separated = {"verified": False}
    if report["verified"]:
        old = affine_claim("K2/design", (min(xs), max(xs)))
        new = replace(old, model_family="PIECEWISE_HINGE", family_param=knot)
        mapping = ModelClassPositiveMap(new, old, "FAMILY_RESTRICTION")
        ledger.charge("verification", detail="strict hinge design")
        separated = a.verify_design_separation(mapping, xs, ledger=ledger)
    coefficients = report.get("attainable_coefficients", ()) if proposed is None else proposed
    points = report["points"]
    hinge = tuple(max(0, x - knot) for x in points)
    attained = tuple(sum(c * u for c, u in zip(coefficients, (1, x, h), strict=True))
                     for x, h in zip(points, hinge, strict=True))
    checks = dict(O1=report["embedding_verified"],
                  O2=separated["verified"] and report["discrepancy"] > 0,
                  O3=attained == hinge == separated.get("source_fit"),
                  O4=len(set(points)) == 3 and len(set(hinge)) >= 2,
                  O5=report["determinant"] != 0)
    return dict(report, **checks, proposed_coefficients=coefficients, verified=all(checks.values()))


def verify_conflict_transition(request, env, ledger, *, old_memory=None):
    """Charge every dispatch before the solver, including unsuccessful ones."""
    obstruction = b.find_minimal_obstruction((), request, env, prepay=ledger.charge)
    ledger.charge("verification", detail="preservation and Lean O5")
    report = b.verify_repacking_transition_o1_o5(obstruction, old_memory=old_memory, prepay=ledger.charge)
    return obstruction, report


@dataclass(frozen=True)
class ClientResult:
    client_id: str
    method: str
    utility: Fraction
    work_cap: int
    spent: int
    fresh: bool


class _WorkWindow:
    """Enforce a local deadline before each debit of the single arm ledger."""

    phase = "setup"

    def __init__(self, ledger, cap):
        if ledger.remaining < cap:
            raise BudgetExceededError(f"unfunded K2 {self.phase}")
        self.ledger = ledger
        self.cap = cap
        self.start = ledger.spent

    @property
    def spent(self):
        return self.ledger.spent - self.start

    @property
    def remaining(self):
        return self.cap - self.spent

    def charge(self, category, units=1, *, detail=None):
        if units > self.remaining:
            raise BudgetExceededError(f"K2 {self.phase} deadline")
        return self.ledger.charge(category, units, detail=detail)


class _ClientWork(_WorkWindow):
    phase = "client"

    def result(self, name, method, utility, *, fresh=False):
        return ClientResult(name, method, Fraction(utility), self.cap, self.spent, fresh)


@dataclass(frozen=True)
class K2ArmReport:
    budget: int
    spent: int
    breakdown: dict[str, int]
    receipts: tuple[WorkReceipt, ...]
    obligations: dict[str, bool]
    language_changed: bool
    clients: tuple[ClientResult, ...]
    proof_aid_count: int
    persistent_arity: int | None = None
    indexed_stations: tuple[int, ...] = ()
    evaluator_receipts: tuple[WorkReceipt, ...] = ()

    @property
    def setup_spent(self):
        return self.spent - sum(c.spent for c in self.clients)

    @property
    def setup_receipts(self):
        spent = self.setup_spent
        return tuple(r for r in self.receipts if r.cumulative <= spent)

    @property
    def evaluator_spent(self):
        return sum(r.units for r in self.evaluator_receipts)

    @property
    def verified_transition(self):
        return self.language_changed and all(self.obligations.values())

    @property
    def downstream_uses(self):
        return tuple(c.client_id for c in self.clients if c.fresh and c.method in ("hinge", "projection"))

    @property
    def utility(self):
        return sum(c.utility for c in self.clients) / len(self.clients)

    @property
    def net_utility(self):
        return self.utility - Fraction(self.spent, self.budget)


@dataclass(frozen=True)
class K2SyntheticReport:
    arena: str
    arms: dict[str, K2ArmReport]
    utility_deltas: dict[str, Fraction]
    net_deltas: dict[str, Fraction]
    passed: bool


def _report(ledger, verification, changed, clients, aids=0, **metadata):
    # Starting enlarged makes no claim of having verified a transition.
    checks = {key: verification.get(key, False) for key in _OBLIGATIONS}
    return K2ArmReport(ledger.budget, ledger.spent, ledger.breakdown, ledger.receipts,
                       checks, changed, tuple(clients), aids, **metadata)


def _physical(arm):
    ledger = WorkLedger(A_SETUP_CAP + 2 * A_CLIENT_CAP)
    setup = _WorkWindow(ledger, A_SETUP_CAP)
    knot = 2
    hinge = arm == ENLARGED
    setup.charge("compilation", detail="initial hinge" if hinge else "initial affine")
    proof = {}
    if not hinge:
        setup.charge("discovery", detail="reserved voltage grid")
        grid = (0, 1, 2, 3, 4)
        setup.charge("minimization", detail="three-point determinant support")
        support = grid[0], grid[1], grid[-1]
        # The sham claims a zero bend attains the same non-affine response.
        proposed = (0, 0, 0) if arm == SHAM else (0, 0, 1)
        proof = verify_hinge_transition(support, knot, setup, proposed=proposed)
    if arm in (TRANSITION, SHAM):
        setup.charge("compilation", detail="guarded basis update")
        hinge = proof["verified"]
    setup.charge("indexing", detail="publish basis")
    clients, designs = [], set()
    # Two independent current sensors. Fit on symmetric calibrations and
    # predict an unobserved voltage strictly inside the calibration interval.
    for name, width, bias, slope, bend, offset in (
        ("sensor-I", 2, 1, 2, 2, Fraction(3, 2)),
        ("sensor-II", 1, 3, 4, -2, Fraction(-3, 4)),
    ):
        work = _ClientWork(ledger, A_CLIENT_CAP)

        def current(x):
            return bias + slope * x + bend * max(0, x - knot)

        def calibrate(x):
            work.charge("probe", detail=f"{name} calibration at {x}")
            return current(x)

        lo, mid, hi = (calibrate(x) for x in (knot - width, knot, knot + width))
        work.charge("indexing", detail=f"{name} retrieve basis and check calibration identity")
        design = (width, offset, lo, mid, hi)
        work.charge("policy_update", detail=f"{name} exact least squares")
        if hinge:
            center = mid
            gradient = Fraction(mid - lo, width)
            change = Fraction(hi - mid, width) - gradient
        else:
            center = Fraction(lo + mid + hi, 3)
            gradient = Fraction(hi - lo, 2 * width)
            change = 0
        work.charge("policy_update", detail=f"{name} inference")
        prediction = center + gradient * offset + change * max(0, offset)
        work.charge("verification", detail=f"{name} absolute loss / 1 A")
        loss = abs(prediction - current(knot + offset))
        clients.append(work.result(name, "hinge" if hinge else "affine", -loss,
                                   fresh=design not in designs))
        designs.add(design)
    return _report(ledger, proof, hinge and arm != ENLARGED, clients)


def _target_plan(names, setup):
    """The fixed roster is the only target input available during setup."""
    setup.charge("discovery", len(names), detail="freeze external client identities")
    if any(type(name) is not str or not name for name in names):
        raise ValueError("expected external client identities")
    return tuple(names)


def _requests(source, env):
    """Release each synthetic graph and candidate map when its window opens."""
    domains = {1: (7,), 2: (8, 10), 3: (9, 10)}
    channels = {s: {c: 1 + (c - 7) % 2 for c in cs} for s, cs in domains.items()}
    edges = tuple(((s, x), (t, y)) for s, t in ((1, 2), (2, 3))
                  for x, y in product(domains[s], domains[t])
                  if channels[s][x] == channels[t][y])
    east = b.RepackingRequest("east", "east", "synthetic", "east", "east",
                              tuple(domains), domains, (), env.policy_id)
    other = b.RepackingEnvironment(tuple(domains), domains, edges, env.policy_id)
    mapping = b.RepackingProjectionMap({s: s for s in domains}, channels)
    yield b.RepackingBridge(source, east, env, other, mapping)
    for name in ("west", "north"):
        yield b.tagged_projection(source, env, name, variant=name)


def _same_application(left, right):
    forms, env = left
    variants, other = right
    if any(getattr(forms[0], field) == getattr(variants[0], field)
           for field in ("client_id", "trajectory_id", "profile_id", "request_id")):
        return True
    return any(b._isomorphic(a, env, z, other, containment=True) or
               b._isomorphic(z, other, a, env, containment=True)
               for a, z in product(forms, variants))


def _audit_targets(bridges, ledger):
    """Classify sealed applications on a separate evaluator invoice.

    Include every prior exposure, even failed or baseline-covered attempts.
    Neither the support nor the comparison result is available to a client.
    """
    seen, results = [], []
    for bridge in bridges:
        q, env = bridge.target, bridge.env_target
        bridge.prepare_support(ledger.charge)
        ledger.charge("verification", detail=f"{q.client_id} classify competing baselines and strictness")
        strict = bridge.primary_credit and not q.branch_path
        core = b._station_support(q, env, ledger.charge)
        ledger.charge("indexing", detail=f"{q.client_id} compare full and minimal supports")
        forms = b._endpoint_forms(q, env)
        if core is not q:
            forms += b._endpoint_forms(core, env)
        current = (forms, env)
        results.append((strict, strict and not any(_same_application(current, prior) for prior in seen)))
        seen.append(current)
    return tuple(results)


def _require_client(request, env, source=None, env_source=None):
    """Reject auxiliary demands before either direct search or transport."""
    if request.branch_path or request.is_proof_aid:
        raise ValueError("K2 branches and proof aids are not clients")
    if source is None or len(source.active_stations) != len(request.active_stations) + 1:
        return
    # The reserved triangle's one-deletion roster is public to the evaluator.
    # No controller needs a copy of its proof to enforce this exclusion.
    candidates = b._endpoint_forms(request, env)
    for remaining in combinations(source.active_stations, len(request.active_stations)):
        aid = b._restrict(source, remaining, env_source)
        if any(b._isomorphic(a, env_source, r, env)
               for a, r in product(b._endpoint_forms(aid, env_source), candidates)):
            raise ValueError("K2 one-deletion proof aids are not clients")


def _find_assignment(request, env, work):
    for row in product(*request.active_domains.values()):
        work.charge("verification", detail=f"{request.client_id} test assignment {row}")
        if b.verify_repacking_assignment(request, env, dict(zip(request.active_stations, row))):
            return True
    return False


def _search(request, env, work):
    """Identical bounded complete-assignment search on every memory miss."""
    _require_client(request, env)
    name = request.client_id
    try:
        if _find_assignment(request, env, work):
            return work.result(name, "assignment", 1)
        work.charge("compilation", detail=f"{name} compile exhausted request")
        cnf = b.encode_repacking_to_cnf(request, env)
        work.charge("compilation", detail=f"{name} emit LRAT")
        proof = b.generate_synthetic_lrat_proof(cnf, prepay=work.charge)
        work.charge("verification", detail=f"{name} certify exhaustion")
    except BudgetExceededError:
        return work.result(name, "timeout", 0)
    return work.result(name, "LRAT", b.verify_cnf_unsat_lean435(cnf, proof)["verified"])


@dataclass(frozen=True)
class ProofFirstClient(ClientResult):
    clauses: int
    actions: int
    native_replay: str | None
    receipts: tuple[WorkReceipt, ...]

    @property
    def propagations(self):
        return sum(r.units for r in self.receipts if r.detail.startswith("DPLL propagation"))


@dataclass(frozen=True)
class ProofFirstScenario:
    work_cap: int
    dispatch_units: int
    clients: tuple[ProofFirstClient, ...]

    @property
    def spent(self):
        return sum(c.spent for c in self.clients)

    @property
    def utility(self):
        return sum(c.utility for c in self.clients) / len(self.clients)


def _proof_first(source, env, cap, dispatch_units):
    """No memory lookup. Only an empty proof attempt triggers assignment search."""
    requests = None
    clients = []
    for name in B_CLIENTS:
        work = WorkLedger(cap)
        work.charge("discovery", detail=f"{name} release client")
        if requests is None:
            requests = iter(_requests(source, env))
        bridge = next(requests)
        q, other = bridge.target, bridge.env_target
        work.charge("verification", detail=f"{name} check client eligibility")
        if q.client_id != name or bridge.source != source or bridge.env_source != env:
            raise ValueError("unbound K2 client or source")
        _require_client(q, other, source, env)
        replay = None
        clauses = actions = 0
        try:
            if dispatch_units:
                work.charge("discovery", dispatch_units, detail=f"{name} dispatch direct solver")
            work.charge("compilation", detail=f"{name} encode CNF")
            cnf = b.encode_repacking_to_cnf(q, other)
            clauses = len(cnf.clauses)
            work.charge("compilation", detail=f"{name} emit LRAT")
            proof = b.generate_synthetic_lrat_proof(cnf, prepay=work.charge)
            actions = len(proof)
            if proof:
                work.charge("verification", detail=f"{name} verify direct LRAT in Lean")
                report = b.verify_cnf_unsat_lean435(cnf, proof)
                replay = report["reason"]
                method, solved = "LRAT", report["verified"]
            else:
                solved = _find_assignment(q, other, work)
                method = "assignment" if solved else "unknown"
        except BudgetExceededError:
            method, solved = "timeout", False
        clients.append(ProofFirstClient(name, method, Fraction(solved), cap, work.spent, False,
                                        clauses, actions, replay, work.receipts))
    return ProofFirstScenario(cap, dispatch_units, tuple(clients))


def run_k2_proof_first_sensitivity() -> tuple[ProofFirstScenario, ...]:
    """Price the same direct-first strategy on every B client, outside the primary arms."""
    source, env = repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    return tuple(_proof_first(source, env, cap, dispatch) for cap, dispatch in _PROOF_FIRST_PRICES)


@dataclass(frozen=True, slots=True)
class _SourceProof:
    cnf: b.EncodedRepackingCNF
    actions: tuple[b.LRATAction, ...]
    receipt: VerifierReceipt


def _certify_source(source, env, work, actions=None):
    """The same proof producer serves initial loading and online reconstruction."""
    work.charge("compilation", detail="encode reserved obstruction")
    cnf = b.encode_repacking_to_cnf(source, env)
    if actions is None:
        work.charge("compilation", detail="emit reserved LRAT")
        actions = b.generate_synthetic_lrat_proof(cnf, prepay=work.charge)
    work.charge("verification", detail="source LRAT receipt")
    receipt = b.repacking_source_refutation(source, env, cnf, actions, env.semantic_digest)
    if receipt is None:
        raise ValueError("unverified source obstruction")
    return _SourceProof(cnf, actions, receipt)


@dataclass(frozen=True, slots=True)
class _ProofMemory:
    """The entire persistent proof capability. Misses can buy a temporary proof."""

    arity: int
    proof: _SourceProof | None = None

    @property
    def indexed_stations(self):
        return self.proof.cnf.request.active_stations if self.proof else ()

    def __post_init__(self):
        if len(self.indexed_stations) > self.arity:
            raise ValueError("proof exceeds persistent arity")

    def lookup(self, bridge, work):
        work.charge("indexing", detail=f"{bridge.target.client_id} lookup source proof")
        if (self.proof and self.proof.cnf.request == bridge.source
                and self.proof.cnf.environment == bridge.env_source):
            return self.proof
        # Reserve canonicalization, one structural check per source station,
        # two paired publications (2 each), projection and source replay.
        # If those alone consume the window, use it for direct search.
        if work.remaining <= len(bridge.source.active_stations) + 7:
            return None
        return _certify_source(bridge.source, bridge.env_source, work)


def _prepare_memory(arm, source, env, setup):
    """Discard the transition workspace before the first client is released."""
    arity = len(source.active_stations) if arm == ENLARGED else 2
    setup.charge("compilation", detail=f"initial memory arity {arity}")
    checks, actions = {}, None
    if arm != ENLARGED:
        # The sham rejects 11 on the first two bits, losing a feasible deletion.
        old = (((1, 2), 0b0111),) if arm == SHAM else None
        core, checks = verify_conflict_transition(source, env, setup, old_memory=old)
        actions = core.actions
        if arm in (TRANSITION, SHAM):
            setup.charge("compilation", detail="guarded membership update")
            if checks["verified"]:
                arity = len(core.stations)
    proof = _certify_source(source, env, setup, actions) if len(source.active_stations) <= arity else None
    setup.charge("indexing", detail="publish expressible proof memory")
    return _ProofMemory(arity, proof), {k: checks[k] for k in _OBLIGATIONS if k in checks}


def _settle_client(bridge, memory, work, *, expected_name=None):
    """One controller and one proof path for all four arms."""
    q, env = bridge.target, bridge.env_target
    name = q.client_id
    work.charge("verification", detail=f"{name} check client eligibility and candidate map")
    _require_client(q, env, bridge.source, bridge.env_source)
    if expected_name is not None and name != expected_name:
        raise ValueError("unbound K2 client")
    if not b._local_projection(bridge.source, q, bridge.env_source, env, bridge.mapping):
        return _search(q, env, work)
    try:
        proof = memory.lookup(bridge, work)
        if proof is None:
            return _search(q, env, work)
        bridge.prepare_support(work.charge)
        pair = PairedExecution(bridge.initial_state())
        source, target = bridge.claims
        event = paid_commit(pair, work, ActionTuple("ATTEMPT_CANDIDATE", source.claim_id),
                            ObservationRecord(receipt=proof.receipt), "reserved")
        if event.verdict != S.T_MINUS_C0:
            raise ValueError("unverified source obstruction")
        work.charge("verification", detail=f"{name} Lean projection")
        work.charge("verification", detail=f"{name} replay live source denial")
        denial = b.repacking_target_exclusion(bridge, pair.state, event.evidence_id,
                                               proof.cnf, proof.actions)
        action = ActionTuple("REUSE_WITNESS", target.claim_id, event.evidence_id, bridge.bridge_id)
        result = paid_commit(pair, work, action, ObservationRecord(receipt=denial), name)
    except BudgetExceededError:
        return work.result(name, "timeout", 0)
    solved = result.verdict == S.T_MINUS_C0
    return work.result(name, "projection" if solved else "refused", solved)


def _online_repacking(arm):
    ledger = WorkLedger(B_SETUP_CAP + len(B_CLIENTS) * B_CLIENT_CAP)
    setup = _WorkWindow(ledger, B_SETUP_CAP)
    plan = _target_plan(B_CLIENTS, setup)
    source, env = repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    memory, checks = _prepare_memory(arm, source, env, setup)
    bridges, clients = [], []
    requests = None
    for name in plan:
        work = _ClientWork(ledger, B_CLIENT_CAP)
        work.charge("discovery", detail=f"{name} release client and build candidate projection")
        if requests is None:
            requests = iter(_requests(source, env))
        bridge = next(requests)
        if bridge.source != source or bridge.env_source != env:
            raise ValueError("unbound K2 source")
        clients.append(_settle_client(bridge, memory, work, expected_name=name))
        bridges.append(bridge)

    sealed = _report(ledger, checks, memory.arity > 2 and arm != ENLARGED, clients,
                     len(source.active_stations), persistent_arity=memory.arity,
                     indexed_stations=memory.indexed_stations)
    return sealed, tuple(bridges)


def _adjudicate(sealed, bridges):
    evaluator = WorkLedger(B_AUDIT_CAP)
    audit = _audit_targets(bridges, evaluator)
    scored = tuple(replace(c, fresh=fresh and c.method == "projection")
                   for c, (_, fresh) in zip(sealed.clients, audit, strict=True))
    return replace(sealed, clients=scored, evaluator_receipts=evaluator.receipts)


def _repacking(arm):
    return _adjudicate(*_online_repacking(arm))


def run_k2_synthetic(arena: str) -> K2SyntheticReport:
    if arena not in ("A", "B"):
        raise ValueError("expected A or B")
    if arena == "A":
        arms = {name: _physical(name) for name in K2_ARMS}
    else:
        sealed = {name: _online_repacking(name) for name in K2_ARMS}
        arms = {name: _adjudicate(*run) for name, run in sealed.items()}
    full = arms[TRANSITION]
    gains = {k: full.utility - v.utility for k, v in arms.items()}
    net = {k: full.net_utility - v.net_utility for k, v in arms.items()}
    if arena == "A":
        better = all(gains[k] > 0 and gains[k] >= -arms[k].utility / 20 for k in (FIXED, SHAM))
        close = gains[ENLARGED] >= arms[ENLARGED].utility / 50
    else:
        better = all(gains[k] >= Fraction(3, 100) for k in (FIXED, SHAM))
        close = gains[ENLARGED] >= -Fraction(2, 100)
    passed = (full.verified_transition and len(set(full.downstream_uses)) >= 2
              and better and close and all(net[k] > 0 for k in (FIXED, SHAM)))
    return K2SyntheticReport(arena, arms, gains, net, passed)
