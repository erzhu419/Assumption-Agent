"""K2 on invented instrument responses and small station graphs.

Utility is negative scaled MAE in A and certified solve fraction in B. The
secondary net score prices a full work allowance at one unit of utility.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations, product

from ..adapters import PairedExecution
from ..core.schema import ActionTuple, EvidenceStatus as S, ObservationRecord
from ..stage0 import arena_a_v2_models as a
from ..stage0 import arena_b_v21_repacking as b
from .accounting import BudgetExceededError, WorkLedger, WorkReceipt
from .k1_synthetic import affine_claim, paid_commit, repacking_fixture

TRANSITION = "hegel_dual_transition"
FIXED = "fixed_old_language"
SHAM = "sham_transition"
ENLARGED = "enlarged_from_start"
K2_ARMS = (TRANSITION, FIXED, SHAM, ENLARGED)
A_CLIENT_CAP = 6
B_CLIENT_CAP = 5


def verify_hinge_transition(xs, knot):
    """Construct an attainable design-only response and refute every affine fit."""
    xs = tuple(xs)
    report = a.verify_arena_a_v2_transition(xs, knot)
    separated = {"verified": False}
    if report["verified"]:
        old = affine_claim("K2/design", (min(xs), max(xs)))
        new = replace(old, model_family="PIECEWISE_HINGE", family_param=knot)
        mapping = a.ModelClassPositiveMap(new, old, "FAMILY_RESTRICTION")
        separated = a.verify_design_separation(mapping, xs)
    coefficients = report.get("attainable_coefficients", ())
    points = report["points"]
    hinge = tuple(max(0, x - knot) for x in points)
    attained = tuple(sum(c * u for c, u in zip(coefficients, (1, x, h), strict=True))
                     for x, h in zip(points, hinge, strict=True))
    checks = dict(O1=report["embedding_verified"],
                  O2=separated["verified"] and report["discrepancy"] > 0,
                  O3=attained == hinge == separated.get("source_fit"),
                  O4=len(set(points)) == 3 and len(set(hinge)) >= 2,
                  O5=report["determinant"] != 0)
    return dict(report, **checks, verified=all(checks.values()))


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


class _ClientWork:
    """Debit the arm immediately, with a fixed deadline relative to client arrival."""

    def __init__(self, ledger, cap):
        if ledger.remaining < cap:
            raise BudgetExceededError("unfunded K2 client")
        self.ledger = ledger
        self.cap = cap
        self.start = ledger.spent

    @property
    def remaining(self):
        return self.cap - (self.ledger.spent - self.start)

    def charge(self, category, units=1, *, detail=None):
        if units > self.remaining:
            raise BudgetExceededError("K2 client deadline")
        return self.ledger.charge(category, units, detail=detail)

    def result(self, name, method, utility, *, fresh=False):
        return ClientResult(name, method, Fraction(utility), self.cap,
                            self.cap - self.remaining, fresh)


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


def _report(ledger, verification, changed, clients, aids=0):
    checks = {key: verification[key] for key in ("O1", "O2", "O3", "O4", "O5")}
    return K2ArmReport(ledger.budget, ledger.spent, ledger.breakdown, ledger.receipts,
                       checks, changed, tuple(clients), aids)


def _physical(arm):
    ledger = WorkLedger(18)
    knot = 2
    hinge = arm == ENLARGED
    ledger.charge("compilation", detail="initial hinge" if hinge else "initial affine")
    ledger.charge("discovery", detail="reserved voltage grid")
    grid = (0, 1, 2, 3, 4)
    ledger.charge("minimization", detail="three-point determinant support")
    support = grid[0], grid[1], grid[-1]
    ledger.charge("verification", detail="embedding, Farkas and hinge rank")
    proof = verify_hinge_transition(support, max(grid) if arm == SHAM else knot)
    if arm in (TRANSITION, SHAM):
        ledger.charge("compilation", detail="guarded basis update")
        hinge = proof["verified"]
    ledger.charge("indexing", detail="publish basis")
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

        work.charge("probe", 3, detail=f"{name} calibration triplet")
        lo, mid, hi = (current(x) for x in (knot - width, knot, knot + width))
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
        work.charge("verification", detail=f"{name} inference and absolute error / 1 A")
        prediction = center + gradient * offset + change * max(0, offset)
        loss = abs(prediction - current(knot + offset))
        clients.append(work.result(name, "hinge" if hinge else "affine", -loss,
                                   fresh=design not in designs))
        designs.add(design)
    return _report(ledger, proof, hinge and arm != ENLARGED, clients)


def _requests(source, env):
    """Each frequency projects to a band. Commit bridges before any denial."""
    triangle = tuple(combinations(source.active_stations, 2))
    for name, domains, interference in (
        ("east", {1: (7,), 2: (8, 10), 3: (9, 10)}, ((1, 2), (2, 3))),
        ("west", {1: (7,), 2: (7, 8, 9), 3: (7, 8, 9)}, triangle),
        ("north", dict.fromkeys(source.active_stations, (7, 8)), triangle),
    ):
        channels = {s: {c: 1 + (c - 7) % 2 for c in cs} for s, cs in domains.items()}
        edges = tuple(((s, x), (t, y)) for s, t in interference
                      for x, y in product(domains[s], domains[t])
                      if channels[s][x] == channels[t][y])
        if name == "north":
            # Each directed link admits only (7,8). Every proper subset is
            # feasible, but no station can meet both incident requirements.
            edges += tuple(((u, 8), (v, 7)) for u, v in ((1, 2), (2, 3), (3, 1)))
        req = b.RepackingRequest(name, name, "synthetic", name, name,
                                 tuple(domains), domains, (), env.policy_id)
        target_env = b.RepackingEnvironment(tuple(domains), domains, edges, env.policy_id)
        mapping = b.RepackingProjectionMap({s: s for s in domains}, channels)
        yield b.classify_repacking_bridge(source, req, env, target_env, mapping)


def _same_application(left, right):
    q, core, env = left
    r, support, other = right
    if any(getattr(q, field) == getattr(r, field)
           for field in ("client_id", "trajectory_id", "profile_id", "request_id")):
        return True
    return any(b._isomorphic(a, env, z, other, containment=True) or
               b._isomorphic(z, other, a, env, containment=True)
               for a, z in ((q, r), (core, support)))


def _target_plan(bridges, ledger):
    """Freeze freshness before lookup, independent of which memory arm runs.

    Compare both containment directions after dropping riders and merging
    choices with the same forbidden neighbours. A relabelled restriction
    still embeds, even if the proposed projections differ.
    """
    seen, plan = [], []
    for bridge in bridges:
        bridge.prepare_support(ledger.charge)
        ledger.charge("verification", detail=f"{bridge.target.client_id} check strict projection")
        if not bridge.primary_credit or bridge.target.branch_path:
            plan.append((False, False))
            continue
        q, env = bridge.target, bridge.env_target
        core = b.obstruction_support(q, env, prepay=ledger.charge)
        ledger.charge("indexing", detail=f"{q.client_id} compare obstruction supports")
        current = (q, core, env)
        plan.append((True, not any(_same_application(current, prior) for prior in seen)))
        seen.append(current)
    return tuple(plan)


def _search(request, env, work):
    """Identical bounded complete-assignment search on every memory miss."""
    name = request.client_id
    for row in product(*request.active_domains.values()):
        if not work.remaining:
            return work.result(name, "timeout", 0)
        work.charge("verification", detail=f"{name} test assignment {row}")
        if b.verify_repacking_assignment(request, env, dict(zip(request.active_stations, row))):
            return work.result(name, "assignment", 1)
    try:
        work.charge("compilation", detail=f"{name} compile exhausted request")
        cnf = b.encode_repacking_to_cnf(request, env)
        work.charge("compilation", detail=f"{name} emit LRAT")
        proof = b.generate_synthetic_lrat_proof(cnf, prepay=work.charge)
        work.charge("verification", detail=f"{name} certify exhaustion")
    except BudgetExceededError:
        return work.result(name, "timeout", 0)
    return work.result(name, "LRAT", b.verify_cnf_unsat_lean435(cnf, proof)["verified"])


def _repacking(arm):
    ledger = WorkLedger(71 + 3 * B_CLIENT_CAP)
    source, env = repacking_fixture("reserved", dict.fromkeys((1, 2, 3), (1, 2)))
    arity = len(source.active_stations) if arm == ENLARGED else 2
    ledger.charge("compilation", detail=f"initial memory arity {arity}")
    ledger.charge("discovery", 3, detail="commit external requests and projections")
    bridges = tuple(_requests(source, env))
    plan = _target_plan(bridges, ledger)
    # The sham rejects 11 on the first two bits, losing a feasible deletion.
    old = (((1, 2), 0b0111),) if arm == SHAM else None
    core, proof = verify_conflict_transition(source, env, ledger, old_memory=old)
    if arm in (TRANSITION, SHAM):
        ledger.charge("compilation", detail="guarded membership update")
        if proof["verified"]:
            arity = len(core.stations)
    ledger.charge("indexing", detail="index expressible prohibition")
    prohibition = core.stations if len(core.stations) <= arity else ()
    states = tuple(bridge.initial_state() for bridge in bridges)
    first = states[0]
    pair = PairedExecution(replace(first, claims=tuple(dict.fromkeys(c for s in states for c in s.claims)),
                                   contexts=tuple(dict.fromkeys(c for s in states for c in s.contexts))))
    ledger.charge("compilation", detail="encode reserved obstruction")
    cnf = b.encode_repacking_to_cnf(source, env)
    ledger.charge("verification", detail="source LRAT receipt")
    receipt = b.repacking_source_refutation(source, env, cnf, core.actions, env.semantic_digest)
    event = paid_commit(pair, ledger, ActionTuple("ATTEMPT_CANDIDATE", first.claims[0].claim_id),
                        ObservationRecord(receipt=receipt), "reserved")
    if event.verdict != S.T_MINUS_C0:
        raise ValueError("unverified source obstruction")
    clients = []
    for bridge, (strict, fresh) in zip(bridges, plan, strict=True):
        work = _ClientWork(ledger, B_CLIENT_CAP)
        name = bridge.target.client_id
        work.charge("indexing", detail=f"{name} check bridge and lookup")
        if strict and prohibition == source.active_stations:
            work.charge("verification", detail=f"{name} Lean projection")
            work.charge("verification", detail=f"{name} replay live source denial")
            denial = b.repacking_target_exclusion(bridge, pair.state, event.evidence_id, cnf, core.actions)
            action = ActionTuple("REUSE_WITNESS", bridge.claims[1].claim_id,
                                 event.evidence_id, bridge.bridge_id)
            result = paid_commit(pair, work, action, ObservationRecord(receipt=denial), name)
            solved = result.verdict == S.T_MINUS_C0
            clients.append(work.result(name, "projection" if solved else "refused", solved, fresh=fresh))
        else:
            clients.append(_search(bridge.target, bridge.env_target, work))
    return _report(ledger, proof, arity > 2 and arm != ENLARGED, clients, len(core.deletions))


def run_k2_synthetic(arena: str) -> K2SyntheticReport:
    if arena not in ("A", "B"):
        raise ValueError("expected A or B")
    run = _physical if arena == "A" else _repacking
    arms = {name: run(name) for name in K2_ARMS}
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
