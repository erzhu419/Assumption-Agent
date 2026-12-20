"""Strengthened D01–D11. Diagnostic histories never enter the policy update."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import product
from uuid import uuid4

from ..adapters import PairedExecution
from ..controls import flat_exact
from ..core.betting import StatisticalTestDescriptor, TestAllocationRegistry, _experiments, _experiments_lock
from ..core.engine import revoke_dependency, update_context
from ..core.schema import (
    ActionTuple, ClaimRecord, ContextRecord, CoreState, EvidenceStatus as S,
    ObservationRecord, VerifierReceipt, VisibleFeatures, canonical_semantic_hash as digest, semantic,
)
from ..policy.policies import P000
from ..worlds.finite_worlds import (
    REGISTERED, UNSUPPORTED, exhaustive_audit, signed_score_sentinel, supported_replay,
)

DIAGNOSTICS = tuple(f"D{i:02d}" for i in range(1, 12))


def _fixture(allocation=None):
    return PairedExecution(CoreState(
        claims=(ClaimRecord("q", "src"), ClaimRecord("wrapper", "dst", claim_version="v2"),
                ClaimRecord("child", "dst"), ClaimRecord("sibling", "dst"),
                ClaimRecord("weak", "dst"),
                ClaimRecord("core", "dst", guard_id="g")),
        contexts=(ContextRecord("src", "v1"), ContextRecord("dst", "v2")),
        external_versions=(("library", "1"),), allocation=allocation,
    ))


_DOMAIN = tuple(range(-2, 4))
_SOURCE = tuple(Fraction(x, 2) for x in _DOMAIN)
_D0 = (0, 1)


def _output(t):
    return t + Fraction(1, 2)


def _clipped(t):
    return max(0, _output(t))


def _translated(x):
    return _output(Fraction(x, 2)) >= 0


_PREDICATES = {
    "q": _translated,
    "wrapper": lambda x: x >= 0,
    "child": lambda x: x >= 1,
    "weak": lambda x: x >= -2,
}


def _attempt(pair, claim, domain, evaluate, dependencies=()):
    """Verify universal nonnegativity or exhibit a negative rational output."""
    if not domain:
        raise ValueError("empty diagnostic domain")
    samples = tuple((x, evaluate(x)) for x in domain)
    failures = tuple(x for x, y in samples if y < 0)
    positive = all(y >= 0 for _, y in samples)
    sign = S.T_PLUS_CERT if positive else S.T_MINUS_C0
    ctx = "v1" if claim == "q" else "v2"
    proof = VerifierReceipt(digest(samples), claim, ctx, sign, verified=positive or bool(failures),
                            dependencies=dependencies)
    return pair.commit(ActionTuple("ATTEMPT_CANDIDATE", claim),
                       ObservationRecord(receipt=proof), str(len(pair.state.audit)))


def _implication(source, target, *, forward=False):
    """Check the translation, source denial, and requested direction exhaustively."""
    original = _PREDICATES[source.claim_id]
    candidate = _PREDICATES[target]
    table = tuple((x, original(x), candidate(x)) for x in _DOMAIN)
    if source.claim_id == "q":
        # Translation x = 2t maps the complete rational source onto the integer domain.
        translation = tuple(2*t for t in _SOURCE) == _DOMAIN and all(
            (_output(t) >= 0) == truth for t, (_, truth, _) in zip(_SOURCE, table, strict=True))
    else:
        translation = source.context_digest == "v2"  # identity on the common domain
    denied = source.status == S.T_MINUS_C0 and any(not p for _, p, _ in table)
    countermodels = tuple(x for x, p, q in table if (p and not q if forward else q and not p))
    direction = "SOURCE_IMPLIES_TARGET" if forward else "TARGET_IMPLIES_SOURCE"
    check = dict(table=table, translation_checked=translation, neg_rechecked=denied,
                 direction=direction, countermodels=countermodels)
    action = ActionTuple("REUSE_WITNESS", target, source.evidence_id, digest(check))
    verified = translation and denied and not forward and not countermodels
    receipt = None
    if verified:
        receipt = VerifierReceipt(
            action.guard_id, target, "v2", S.T_MINUS_C0, verified=verified,
            dependencies=((source.evidence_id, source.version),), witness_id=source.evidence_id,
            translation_checked=translation, entailment_checked=not countermodels,
            neg_rechecked=denied, direction=direction,
        )
    return action, ObservationRecord(receipt=receipt, payload=digest(check)), check


def _contract(registry, j, blocks, stake=10):
    return StatisticalTestDescriptor(
        registry.experiment_id, j, "fixed", 1, "q", "v1", (None, None, None), "v1",
        "mean loss", 1, "fraction", Fraction(1, 10), stake, blocks, blocks, "predeclared")


def unregister_diagnostic_experiment(exp_id: str) -> None:
    """Release only a completed diagnostic's two process-local entries."""
    if type(exp_id) is not str or not exp_id.startswith("diag:"):
        raise ValueError("diagnostic experiment ID required")
    with _experiments_lock, flat_exact._ledgers_lock:
        _experiments.pop(exp_id, None)
        flat_exact._ledgers.pop(exp_id, None)


@contextmanager
def _diagnostic_registry(name):
    registry = TestAllocationRegistry(f"diag:{name}:{uuid4()}")
    if registry.authority is not registry:
        raise ValueError("diagnostic ID collision")
    try:
        yield registry
    finally:
        unregister_diagnostic_experiment(registry.experiment_id)


def allocation_checks():
    """Replay both audit counterexamples without feeding them into training."""
    with _diagnostic_registry("allocation-control") as authority:
        return _allocation_checks(authority)


def _allocation_checks(authority):
    pair = _fixture(authority)
    action = ActionTuple("ATTEMPT_CANDIDATE", "q")
    authority.allocate(_contract(authority, 1, ("a", "b")))
    second = _contract(authority, 2, ("c", "d", "e", "f"))
    authority.allocate(second)
    one = authority.observe(1, "a", 1)
    event = pair.commit(action, ObservationRecord(bet=one), "prefix", registry=authority)
    if one.wealth != 10 or event.verdict != S.UNKNOWN or pair.state.evidence:
        raise ValueError("missing registered prefix")

    def challenge(label, registry, claim, bet):
        before = authority.checkpoint()
        count = len(pair.state.evidence)
        event = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", claim), ObservationRecord(bet=bet),
                            label, registry=registry)
        writes = len(pair.state.evidence) - count
        passed = (event.verdict == "PROMOTION_DENIED" and event.evidence_id is None and writes == 0
                  and authority.checkpoint() == before and bet.status == S.S_MINUS_STAT)
        return dict(passed=passed, verdict=event.verdict, evidence_writes=writes,
                    wealth=bet.wealth, test_index=bet.j, claim_id=claim)

    # The same public experiment ID and descriptor cannot substitute for the authority.
    other = TestAllocationRegistry(authority.experiment_id)
    other.allocate(second)
    for block, value in zip(second.reveal_order, (0, 1, 1, 1), strict=True):
        authority.observe(2, block, value)
    for block in second.reveal_order[:3]:
        replacement = other.observe(2, block, 1)
    foreign = challenge("T2-04A", other, "q", replacement)
    two = authority.observe(1, "b", 1)
    rebound = challenge("T2-04B", authority, "wrapper", two)
    return {"T2-04A": foreign, "T2-04B": rebound}


def _d02():
    with ExitStack() as experiments:
        return _d02_paths(experiments)


def _d02_paths(experiments):
    paths = {}
    writes = 0
    for name, counts in (("concentrated", [0, 0, 0, 2, 14, 14]),
                         ("uniform", [5] * 6), ("falling", [5] * 5 + [0])):
        # Each diagnostic path is a separate experiment starting at test index one.
        registry = experiments.enter_context(_diagnostic_registry(f"d02:{name}"))
        pair = _fixture(registry)
        blocks = ("unavailable", *(f"block-{i}" for i in range(len(counts))))
        bet = registry.allocate(_contract(registry, 1, blocks, Fraction(40, 9)))
        registry.allocate(_contract(registry, 2, ("reserve",), bet.stake))
        registry.declare_unavailable(1, "unavailable")
        path = []
        for i, count in enumerate(counts):
            bet = registry.observe(bet.j, f"block-{i}", Fraction(count, 14))
            path.append(bet.wealth)
        event = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", "q"),
                            ObservationRecord(bet=bet), name, registry=registry)
        writes += sum(e.status == S.T_MINUS_C0 for e in pair.state.evidence)
        paths[name] = dict(j=bet.j, counts=counts, path=path, wealth=bet.wealth, threshold=bet.threshold,
                           first_crossing=bet.first_crossing_step, alarm=bet.alarm_triggered,
                           status=event.verdict)
    a, b, c = paths.values()
    fork = registry.fork()
    threshold = fork.current(2).threshold
    no_reset = (fork.current(bet.j) == bet == registry.current(bet.j) and "unavailable" in fork.unavailable
                and bet.with_stake(0).observe(1).wealth == bet.wealth)
    passed = (a["wealth"] == Fraction(78125, 15309) and not a["alarm"]
              and a["status"] == S.UNKNOWN and b["wealth"] == Fraction(11390625, 117649)
              and b["alarm"] and b["status"] == c["status"] == S.S_MINUS_STAT
              and c["path"][-2] >= bet.threshold == 40 > c["wealth"]
              and c["first_crossing"] == 5 and no_reset and threshold == 120 and writes == 0)
    return dict(passed=passed, paths=paths, no_reset=no_reset, next_threshold=threshold,
                c0_writes=writes)


def _d04():
    rows, menus = [], set()
    for truth, available in product((0, 1), (False, True)):
        pair = _fixture()
        pair.commit(P000(VisibleFeatures()), ObservationRecord(), "offer")
        x = VisibleFeatures(budget=pair.state.budget.remaining, prior_offered=True,
                            claim_id="q", unprobed_slot="slot")
        action = P000(x)
        menus.add((x, action))
        obs = (ObservationRecord(S.OBS_RAW, probe_slot="slot", payload=str(truth))
               if available else ObservationRecord(outcome="UNAVAILABLE"))
        e = pair.commit(action, obs, "probe")
        rows.append(dict(truth=truth, available=available, verdict=e.verdict,
                         result=e.observation.payload, charged=e.charged,
                         released=pair.state.probed_slots, writes=len(pair.state.evidence)))
    passed = len(menus) == 1 and all(
        r["charged"] == 2 and not r["writes"] and
        ((r["verdict"], r["result"], r["released"]) ==
         ((S.OBS_RAW, str(r["truth"]), ("slot",)) if r["available"] else (S.UNKNOWN, "", ())))
        for r in rows)
    return dict(passed=passed, distinct_menus=len(menus), menu=next(iter(menus)), cases=rows)


def _retained_core():
    # The fixed input guard |x| ≤ 1 is independent of the output test.
    def guard(x):
        return abs(x) <= 1

    kept = tuple(x for x in _DOMAIN if guard(x))
    outputs = tuple(_output(Fraction(x, 2)) for x in kept)
    covered = set(_D0) <= set(kept) and all(guard(x) for x in _D0)
    excluded = next((x for x in _DOMAIN if not guard(x) and not _translated(x)), None)
    admissible = len(kept) > 1 and any(guard(x) != _translated(x) for x in _DOMAIN)
    verified = (bool(_D0) and covered and admissible and excluded is not None
                and excluded not in kept and all(y >= 0 for y in outputs))
    check = dict(D0=_D0, S=kept, guard="abs(x) <= 1", outputs=outputs, core_covered=covered,
                 guard_admissible=admissible, excluded_witness=excluded, verified=verified)
    receipt = None
    if verified:
        receipt = VerifierReceipt(digest(check), "core", "v2", S.T_PLUS_CERT, verified=verified,
                                  guard_id="g", guard_admissible=admissible, core_nonempty=bool(_D0),
                                  core_covered=covered, strict_narrowing=len(kept) < len(_DOMAIN),
                                  excluded_witness=str(excluded))
    return receipt, check


def _d05():
    pair = _fixture()
    initial = _attempt(pair, "q", _SOURCE, _output)
    source = pair.state.evidence[0]
    positive = tuple(x for x in _DOMAIN if _PREDICATES["weak"](x))
    negative = tuple(x for x in _DOMAIN if not _translated(x))
    witnesses = tuple(sorted(set(positive).intersection(negative)))
    inspect = ActionTuple("REUSE_WITNESS", "weak", source.evidence_id, digest(witnesses))
    overlap = pair.commit(inspect, ObservationRecord(payload=digest(witnesses)), "overlap")
    action, obs, forward = _implication(source, "wrapper", forward=True)
    refused = pair.commit(action, obs, "opposite")
    writes = len(pair.state.evidence) - 1
    action, obs, reverse = _implication(source, "wrapper")
    accepted = pair.commit(action, obs, "reverse")
    repair = ActionTuple("RESTRICT_AND_REVERIFY", "core", guard_id="g")
    denied = pair.commit(repair, ObservationRecord(), "unproved")
    retained, core = _retained_core()
    certified = pair.commit(repair, ObservationRecord(receipt=retained), "checked")
    # An honest verifier cannot prove both signs. Inject a second verifier
    # evaluating a clipped implementation under the original live claim ID.
    halt = _attempt(pair, "q", _SOURCE, _clipped)

    # Independent trial: a true weaker target cannot entail the refuted source.
    other = _fixture()
    _attempt(other, "q", _SOURCE, _output)
    action, obs, weak = _implication(other.state.evidence[0], "weak")
    weak_refusal = other.commit(action, obs, "weak")
    writes += len(other.state.evidence) - 1
    passed = (initial.verdict == S.T_MINUS_C0 and bool(witnesses)
              and bool(forward["countermodels"]) and bool(weak["countermodels"])
              and overlap.verdict == refused.verdict == weak_refusal.verdict == "TRANSPORT_REFUSED"
              and writes == 0 and not reverse["countermodels"] and accepted.verdict == S.T_MINUS_C0
              and denied.verdict == "PROMOTION_DENIED" and core["verified"]
              and certified.verdict == S.T_PLUS_CERT and pair.state.evidence[-1].status == S.T_PLUS_CERT
              and halt.verdict == pair.state.terminal == "HALT_INCONSISTENCY")
    return dict(passed=passed, domain=_DOMAIN, source_domain=_SOURCE, q="t + 1/2 >= 0", tau="t = x/2",
                q_prime="x >= 0", weak_claim="x >= -2", omega_plus=positive, omega_minus=negative,
                overlap_witnesses=witnesses, overlap=overlap.verdict, wrong_direction=refused.verdict,
                wrong_direction_countermodel=next(iter(forward["countermodels"]), None),
                weak_reverse_countermodel=next(iter(weak["countermodels"]), None),
                weak_reverse=weak_refusal.verdict, weak_trace=other.state.audit,
                implication_checks=dict(reverse=reverse, forward=forward, weak_reverse=weak),
                reverse_implication=not reverse["countermodels"], invalid_writes=writes,
                reverse=accepted.verdict, complement=denied.verdict, retained_core=core,
                core=certified.verdict, conflict=halt.verdict, trace=pair.state.audit,
                verifier_fault=dict(injected="clipped output under the same live claim and context",
                                    original=tuple(map(_output, _SOURCE)), clipped=tuple(map(_clipped, _SOURCE))))


def _d08():
    cases = {}
    for cause in ("revocation", "unit_change", "version_at_commit"):
        pair = _fixture()
        _attempt(pair, "q", _SOURCE, _output, dependencies=(("library", "1"),))
        root = pair.state.evidence[0]
        a, proof, _ = _implication(root, "wrapper")
        pair.commit(a, proof, "one")
        b, child, _ = _implication(pair.state.evidence[-1], "child")
        pair.commit(b, child, "two")
        _attempt(pair, "sibling", _DOMAIN, lambda x: x*x)
        original = pair.state
        replacement = None
        if cause == "unit_change":
            pair.state = update_context(original, "src", "new_units")
            pair.flat = flat_exact.flat_update_context(pair.flat, "src", "new_units")
        elif cause == "revocation":
            pair.state = revoke_dependency(original, root.evidence_id)
            pair.flat = flat_exact.flat_revoke_dependency(pair.flat, root.evidence_id)
        else:
            # Change the dependency after selecting the cached action.
            pair.state = replace(original, external_versions=(("library", "2"),))
            pair.flat = replace(pair.flat, versions_tbl={"library": "2"})
        pair.compare()
        if cause == "version_at_commit":
            # Version 2 fixes the negative output. Its first commit must
            # expire version 1 before testing for a live contradiction.
            replacement = _attempt(pair, "q", _SOURCE, _clipped, dependencies=(("library", "2"),))
        new = pair.commit(b, child, "new")
        cache = pair.commit(a, ObservationRecord(), "cached")
        signs = [e.status for e in pair.state.evidence[:len(original.evidence)]]
        maps = len(pair.state.cached_maps)
        kept = pair.state.audit[:len(original.audit)] == original.audit
        passed = (len(original.cached_maps) == 2 and kept
                  and new.verdict == cache.verdict == "TRANSPORT_REFUSED"
                  and new.charged == cache.charged == 2 and signs[-1] == S.T_PLUS_CERT
                  and maps == 0 and signs[:3] == [S.STALE] * 3
                  and (replacement is None or replacement.verdict == S.T_PLUS_CERT))
        cases[cause] = dict(passed=passed, statuses=signs, maps_after_change=maps,
                            audit_preserved=kept, fresh=new.verdict, cached=cache.verdict,
                            version_2_verdict=replacement.verdict if replacement else None,
                            trace=pair.state.audit)
    return dict(passed=all(c["passed"] for c in cases.values()), cases=cases)


def _d10(audit):
    key, edge = next(iter(REGISTERED.items()))
    q = edge.query
    missing = dict(REGISTERED)
    del missing[key]
    results = {"missing": exhaustive_audit(missing)}
    for label, query in (
        ("context", replace(q, context_digest="changed")),
        ("budget", replace(q, budget=q.budget - 1)),
        ("query", replace(q, action=replace(q.action, claim_id="changed"))),
    ):
        results[label] = supported_replay(REGISTERED, query)
    sentinel = signed_score_sentinel()
    passed = (audit.nodes == 60 and audit.edges == 56 and audit.pre_divergence_changes == 0
              and audit.unvisited_edges > 0 and set(results.values()) == {UNSUPPORTED}
              and not any(sentinel["irrelevant"].margin_deltas.values())
              and sentinel["full"].margin_deltas["P000-P100"] == Fraction(1, 2))
    return dict(passed=passed, **asdict(audit), unsupported=results, sentinel=sentinel)


def run_diagnostics(*, streams=None, qualification=None, audit=None) -> dict:
    """Reuse this run's pre-gate receipts, or run standalone."""
    from ..adapters import arena_a, lean435_verifier

    if qualification is None:
        qualification = lean435_verifier.run_lean435_requalification()
    if streams is None:
        streams = {name: arena_a.load_stream(name) for name in ("A1", "A2")}
    results = arena_a.run_diagnostics(streams)
    template = qualification["streams"]["B2"]["template"]
    results["D09"]["template"] = template
    results["D09"]["passed"] &= template["passed"]
    results.update(D02=_d02(), D04=_d04(), D05=_d05(), D06=qualification["D06"],
                   D07=qualification["D07"], D08=_d08(), D10=_d10(audit or exhaustive_audit()))
    return semantic({key: results[key] for key in DIAGNOSTICS})
