"""Gate II. Explicit-support verifier lower bounds and constructive BFS checks.

The support result is conditional on a complete tariff. An accepted refutation
must stay sound using only its cited original bans and the domain axioms.
Hence the cited sets cover X. Summing their dual inequalities counts each
nonnegative assignment weight at least once. Entry is charged exactly once.
"""
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction

from .schema import (
    CertificateVerdict as V, EvidenceLayer as L, canonical_json_bytes,
    certificate, rational, require,
)


def weighted_support_bound(domain, exclusions, costs, entry, weights, *, cited=None):
    """Check a complete finite dual and optionally a cited cover.

    Use distinct hashable, JSON-serializable assignment and ban IDs. Costs and
    weights are keyed by ban and assignment respectively. The proof_cost field
    prices entry plus cited support, exact if these are the only fees.
    """
    entry = rational(entry)
    points = sorted(domain, key=canonical_json_bytes)
    universe = set(points)
    require(len(universe) == len(points) and set(weights) == universe, "invalid dual domain")
    require(set(costs) == set(exclusions), "incomplete ban tariff")
    require(entry >= 0, "negative entry fee")
    dual = {x: rational(weights[x]) for x in points}
    require(all(v >= 0 for v in dual.values()), "negative dual weight")
    constraints = []
    sets = {}
    for ban in sorted(exclusions, key=canonical_json_bytes):
        cells = sets[ban] = set(exclusions[ban])
        require(cells <= universe, "ban outside typed domain")
        cost = rational(costs[ban])
        require(cost >= 0, "negative ban tariff")
        load = sum((dual[x] for x in cells), Fraction())
        require(load <= cost, "dual constraint exceeded")
        constraints.append(dict(ban=ban, cost=cost, load=load,
                                excluded=sorted(cells, key=canonical_json_bytes)))
    floor = entry + sum(dual.values())
    proof_cost = None
    if cited is not None:
        cited = sorted(cited, key=canonical_json_bytes)
        require(len(set(cited)) == len(cited) and set(cited) <= sets.keys(),
                "expected distinct known citations")
        require(set().union(*(sets[j] for j in cited)) == universe, "incomplete proof cover")
        proof_cost = entry + sum(rational(costs[j]) for j in cited)
        require(proof_cost >= floor, "support inequality failed")
    return dict(entry=entry, floor=floor, proof_cost=proof_cost, cited=cited,
                weights=[dict(assignment=x, weight=dual[x]) for x in points],
                constraints=constraints)


def uniform_support_bound(size, max_coverage, min_cost, entry=0):
    """Symbolic certificate conditional on the stated per-ban size and tariff bounds."""
    require(type(size) is int and type(max_coverage) is int and 0 < max_coverage <= size,
            "invalid domain or coverage")
    entry, min_cost = rational(entry), rational(min_cost)
    require(min_cost >= 0 and entry >= 0, "negative tariff")
    weight = min_cost / max_coverage
    require(max_coverage * weight <= min_cost, "uniform dual infeasible")
    return dict(size=size, max_coverage=max_coverage, min_cost=min_cost, entry=entry,
                weight=weight, support=size * weight, floor=entry + size * weight)


def support_controls():
    # Here a proof is a list of original ban IDs checked by explicit set union.
    domain = ("a", "b", "c", "d")
    bans = {"left": "ab", "right": "cd"}
    costs = {"left": 2, "right": 3}
    weights = dict(a=1, b=1, c="3/2", d="3/2")
    tight = weighted_support_bound(domain, bans, costs, 3, weights, cited=["left", "right"])
    require(tight["proof_cost"] == tight["floor"] == 8, "partition equality")

    # The triangle's fractional primal uses half of each edge. Equal primal
    # and dual values certify optimality even though no integral cover ties.
    edges = {"ab": "ab", "bc": "bc", "ac": "ac"}
    prices = {"ab": 2, "bc": 3, "ac": 4}
    overlap = weighted_support_bound("abc", edges, prices, 1,
                                     dict(a="3/2", b="1/2", c="5/2"), cited=["ab", "bc"])
    primal = {j: Fraction(1, 2) for j in edges}
    for x in "abc":
        require(sum(primal[j] for j in edges if x in edges[j]) == 1, "fractional cover")
    uniform = min(Fraction(prices[j], len(edges[j])) for j in edges)
    overlap.update(fractional_cover=primal, uniform_floor=1 + 3 * uniform,
                   fractional_cost=1 + sum(primal[j] * prices[j] for j in edges))
    require(overlap["uniform_floor"] < overlap["floor"] == overlap["fractional_cost"]
            < overlap["proof_cost"], "triangle dual and primal disagree")

    # The very same dual becomes infeasible when the hidden free ban is exposed.
    extended = {**bans, "shortcut": domain}
    tariff = {**costs, "shortcut": 0}
    try:
        weighted_support_bound(domain, extended, tariff, 3, weights)
    except ValueError as exc:
        require(str(exc) == "dual constraint exceeded", "unexpected tariff failure")
    else:
        raise ValueError("accepted an unbilled constraint")
    shortcut = weighted_support_bound(domain, extended, tariff, 3,
                                      dict.fromkeys(domain, 0), cited=["shortcut"])
    require(shortcut["proof_cost"] < tight["floor"], "counterexample failed")
    counter = dict(actual_cost=shortcut["proof_cost"], claimed_floor=tight["floor"],
                   dual_rejected=True, corrected_certificate=shortcut)
    return dict(
        support_assumptions=[
            "Each accepted proof remains sound using only its cited bans and domain axioms.",
            "Entry is paid once. Each distinct cited ban adds its listed price.",
            "The counterexample permits an additional zero-priced ban covering the domain.",
        ],
        tight_partition=tight, overlapping_cover=overlap, unbilled_counterexample=counter)


def mcfg_tariff(tables, bans_per_table=192, *, allow_algebraic_extension=False):
    """Price the archived UNSAT path, optionally extrapolating beyond 24 tables."""
    require(type(tables) is int and 1 <= tables <= 70, "expected distinct four-option scopes")
    require(type(allow_algebraic_extension) is bool, "expected a boolean extension flag")
    require(tables <= 24 or allow_algebraic_extension, "archived format permits at most 24 tables")
    require(type(bans_per_table) is int and 0 <= bans_per_table <= 4**4, "invalid ban count")
    bans = tables * bans_per_table
    clauses, literals = 56 + bans, 128 + 4 * bans
    reconstruction = 428 + 8 * tables + 14 * bans
    rup_base = 1 + clauses + literals
    entry = 2 + reconstruction + rup_base
    require(entry == 615 + 8 * tables + 19 * bans, "entry tariff")
    hint = dict(emitted_symbol=1, replay=1, lookup=1, propagation_or_conflict=1,
                literal_visits=4)
    # A forbidden tuple fixes four of eight coordinates on the typed domain.
    dual = uniform_support_bound(4**8, 4**(8 - 4), sum(hint.values()), entry)
    require(dual["support"] == 2048, "width-four hint floor")
    floor = int(dual["floor"])
    result = dict(tables=tables, bans_per_table=bans_per_table, bans=bans,
                  clauses=clauses, literals=literals,
                  reconstruction=reconstruction, rup_base=rup_base, dispatch=2, entry=entry,
                  marginal_hint=hint, dual=dual, support_floor=floor,
                  excluded_at_34000=floor > 34000, excluded_at_50000=floor > 50000,
                  entry_exceeds_50000=entry > 50000)
    if tables > 24:
        result["algebraic_extension_beyond_24_table_cap"] = True
    return result


@dataclass(frozen=True)
class Ring:
    bits: int
    initial: tuple
    bad: tuple
    transitions: tuple
    observables: tuple


def ring_automaton(bits, sat):
    """Two input bits. Every input advances one position on the same cycle."""
    require(type(bits) is int and 4 <= bits <= 8 and type(sat) is bool, "invalid ring")
    n = 1 << bits
    return Ring(bits, (0,) if sat else tuple(range(n)), (n - 1,) if sat else (),
                tuple(((s + 1) % n,) * 4 for s in range(n)), tuple(range(bits)))


def _replay_proof(root, sat, proof, bill):
    """Replay original transitions without access to BFS parents or visited sets."""
    bill["verifier_call"] += 1
    if sat:
        state = proof["initial"]
        bill["trace.replay_step"] += len(root.initial)
        require(state in root.initial, "invalid start")
        for symbol in proof["inputs"]:
            bill["trace.replay_step"] += 1
            require(type(symbol) is int and 0 <= symbol < 4, "invalid input")
            state = root.transitions[state][symbol]
        bill["trace.replay_step"] += 1
        require(state in root.bad, "trace misses bad set")
    else:
        invariant = set(proof)
        for state in root.initial:
            bill["invariant.replay_step"] += 1
            require(state in invariant, "missing initial state")
        for state in root.bad:
            bill["invariant.replay_step"] += 1
            require(state not in invariant, "unsafe invariant")
        for state in invariant:
            bill["invariant.replay_step"] += 1
            require(type(state) is int and 0 <= state < len(root.transitions), "invalid state")
            for successor in root.transitions[state]:
                bill["invariant.replay_step"] += 1
                require(successor in invariant, "invariant is not closed")


def metered_bfs(root):
    """Build the ring certificate with the Cycle 40 unit tariff for each primitive."""
    bill = Counter(dispatch=2)
    n = 1 << root.bits
    for row in root.transitions:
        require(len(row) == 4, "input alphabet")
        for successor in row:
            bill["decode.table_transition"] += 1
            require(type(successor) is int and 0 <= successor < n, "transition out of range")
    for indices, limit in ((root.initial, n), (root.bad, n), (root.observables, root.bits)):
        for index in indices:
            bill["decode.tuple_inspect"] += 1
            require(type(index) is int and 0 <= index < limit, "invalid index")
    queue = deque(root.initial)
    parent = dict.fromkeys(root.initial)
    bad = set(root.bad)
    bill["initialize.index_op"] += len(root.initial) + len(root.bad)
    while queue:
        bill["pop.index_op"] += 1
        state = queue.popleft()
        if state in bad:
            path = []
            while parent[state] is not None:
                bill["parent.index_op"] += 1
                state, symbol = parent[state]
                path.append(symbol)
            proof = dict(initial=state, inputs=path[::-1])
            bill["proof_symbol"] += 1 + len(path)
            sat = True
            break
        for symbol, successor in enumerate(root.transitions[state]):
            bill["bfs.table_transition"] += 1
            if successor not in parent:
                parent[successor] = (state, symbol)
                queue.append(successor)
    else:
        proof = sorted(parent)
        bill["proof_symbol"] += len(proof)
        sat = False
    _replay_proof(root, sat, proof, bill)
    result = dict(bits=root.bits, verdict="SAT" if sat else "UNSAT", proof=proof,
                  charges=dict(bill), units=sum(bill.values()), proof_symbols=bill["proof_symbol"])
    result.update(verify_bfs_invoice(root, result))
    return result


def verify_bfs_invoice(root, result):
    """Independently predict the proof and every primitive count from ring geometry."""
    sat = bool(root.bad)
    require(root == ring_automaton(root.bits, sat), "not a declared ring")
    require(result["bits"] == root.bits and result["verdict"] == ("SAT" if sat else "UNSAT"),
            "ring verdict")
    n = 1 << root.bits
    i, b, o = len(root.initial), len(root.bad), len(root.observables)
    expected = {"dispatch": 2, "decode.table_transition": 4*n,
                "decode.tuple_inspect": i+b+o, "initialize.index_op": i+b, "verifier_call": 1}
    params = dict(N=n, i=i, b=b, o=o)
    if sat:
        # Distance from 0 to N-1 is N-1. Ordered BFS always discovers via input 0.
        t = length = n - 1
        params.update(t=t, L=length)
        require(t <= n-b and length <= n-i and b >= 1, "shortest trace premises")
        proof = dict(initial=0, inputs=[0] * length)
        expected.update({"pop.index_op": t+1, "bfs.table_transition": 4*t,
                         "parent.index_op": length, "proof_symbol": length+1,
                         "trace.replay_step": i+length+1})
        formula = 4*n + 3*i + 2*b + o + 5*t + 3*length + 6
        bound = 12*n + o + 3
    else:
        reached = n  # Every state is initial.
        params.update(R=reached)
        require(i+b <= n and reached <= n, "invariant premises")
        proof = list(range(n))
        expected.update({"pop.index_op": reached, "bfs.table_transition": 4*reached,
                         "proof_symbol": reached, "invariant.replay_step": i+b+5*reached})
        formula = 4*n + 3*(i+b) + o + 11*reached + 3
        bound = 18*n + o + 3
    require(canonical_json_bytes(result["proof"]) == canonical_json_bytes(proof), "ring proof")
    require(canonical_json_bytes(result["charges"]) == canonical_json_bytes(expected),
            "primitive debit mismatch")
    require(type(result["units"]) is int and result["units"] == sum(expected.values())
            == formula == bound, "bare BFS tariff")
    require(type(result["proof_symbols"]) is int and result["proof_symbols"]
            == expected["proof_symbol"] == n <= 256, "proof size")
    derived = dict(parameters=params, formula_units=formula, bound=bound)
    for key, value in derived.items():
        require(result.get(key, value) == value, "altered BFS formula")
    return derived


def g0_valid_invoice():
    """Arithmetic on the published paired invoice, with acquisition inside prefix."""
    direct = dict(policy="Direct Proof-First (BFS)", solved=8, cold=3403, prefix=0, acquisition=0)
    paid = dict(policy="Aligned|Paid-Enlarged|Recursive|z1", solved=8,
                cold=2775, prefix=47251, acquisition=47241)
    cap = 800000
    for arm in (direct, paid):
        require(arm["acquisition"] <= arm["prefix"], "prefix missing acquisition")
        arm["total"] = arm["cold"] + arm["prefix"]
        arm["utility"] = Fraction(arm["solved"], 8) - Fraction(arm["total"], cap)
    delta = paid["utility"] - direct["utility"]
    require(paid["total"] == 50026 and delta == Fraction(-46623, cap), "G0 Valid invoice")
    return dict(scope="Cycle 40 M-FSM G0 Valid, exposed fixture only", revision="d0c3b34c1",
                source="Turn 21, section 3 and fsm21 paired invoice", clients=8, panel_cap=cap,
                direct=direct, paid=paid, direct_total=direct["total"], paid_total=paid["total"],
                cold_saved=direct["cold"] - paid["cold"], signed_net=delta)


def run_gate2():
    controls = support_controls()
    tariffs = [mcfg_tariff(t) for t in (9, 10, 13, 14)]
    require([(r["entry"], r["support_floor"]) for r in tariffs] ==
            [(33519, 35567), (37175, 39223), (48143, 50191), (51799, 53847)], "M-CFG totals")
    assumptions = (
        "UNSAT only, eight visible four-valued options, no pins, distinct four-ary scopes.",
        "Original-CNF positive hints, support restricted to cited bans and domain axioms.",
        "Each distinct necessary ban incurs a separate marginal debit beyond entry.",
    )
    certificates = []
    for row in tariffs:
        primary = V.IMPOSSIBLE if row["excluded_at_50000"] else V.INSUFFICIENT_EVIDENCE
        if row["entry_exceeds_50000"]:
            reason = "Mandatory entry exceeds 50000."
        elif row["excluded_at_50000"]:
            reason = "Entry fits but necessary support exceeds the remaining budget."
        else:
            reason = "A floor below 50000 cannot establish an affordable proof."
        certificates.append(certificate(
            f"mcfg_unsat_{row['tables']}x192", "II", primary, L.THEOREM_CHECKS, assumptions,
            row, [reason], {"matched_target_34000": V.IMPOSSIBLE if row["excluded_at_34000"]
                            else V.INSUFFICIENT_EVIDENCE,
                            "alternative_proof_language": V.INSUFFICIENT_EVIDENCE}))
    rings = [metered_bfs(ring_automaton(bits, sat)) for bits in range(4, 9) for sat in (False, True)]
    require([r["units"] for r in rings[-2:]] == [4619, 3083], "ring endpoints")
    invoice = g0_valid_invoice()
    certificates.append(certificate(
        "mfsm_bare_bfs", "II", V.AFFORDABLE_DIRECT_SUBSTITUTE, L.THEOREM_CHECKS,
        ["Explicit 4–8-bit rings, two input bits, bare BFS and original-root replay.",
         "50000 work units and 16384 proof symbols per client. Surrounding work excluded."],
        {"rings": rings}, ["The direct comparator already solves every ring within budget."]))
    certificates.append(certificate(
        "mfsm_g0_valid", "II", V.AFFORDABLE_DIRECT_SUBSTITUTE, L.MEASURED_PERFORMANCE,
        ["Historical invoice arithmetic only, Cycle 40 d0c3b34c1 G0 Valid."], invoice,
        ["Solve parity and negative paid-minus-direct net after prefix."]))
    return dict(**controls, mcfg=tariffs, mfsm=rings, g0_valid=invoice, certificates=certificates)
