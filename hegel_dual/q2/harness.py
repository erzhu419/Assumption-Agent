"""Offline Q2 audits on exposed fixtures. No seed selection or study execution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product

from hegel_dual.controls.flat_exact import FlatState, flat_select_action
from hegel_dual.core.engine import certified_map
from hegel_dual.core.schema import (
    ActionTuple, CheckedLink, ClaimRecord, ContextRecord, CoreState,
    EvidenceStatus as Status, ObservationRecord, TraceEvent, VerifierReceipt,
    VisibleFeatures, canonical_json, canonical_semantic_hash as _digest,
)
from hegel_dual.policy.policies import mask_training_view, select_action
from hegel_dual.stage0.path_pb_preregistration import (
    adverse_tie_permutation_rank, check_open_loop_invariance, evaluate_k3_mechanism_criteria,
)

from . import generator, metering, solvers, spec, verifiers

_LINKS = ("present", "absent", "stale", "wrong_scope", "invalid_shuffled")
_HISTORIES = ("qualifying_d1", "nonqualifying_d1", "failed_transition")
_MODES = ("full_recursive", "independent_flat_exact", "masked_recursive")


def _fixture(namespace, suite=None):
    spec._require_fixture(namespace)
    if (spec.OFFICIAL_SEED_EXECUTION_AUTHORIZED is not False
            or spec.OFFICIAL_MATERIALIZATION_AUTHORIZED is not False
            or spec.STUDY_RUN_AUTHORIZED is not False):
        raise PermissionError("Q2 authority changed")
    if suite is not None:
        spec._require_fixture(suite.get("namespace"))
        _require(suite["schema_version"] == spec.Q2_SCHEMA_VERSION
                 and suite["formalism"] in spec.FORMALISMS
                 and tuple((g["fold_id"], g["group_id"]) for g in suite["groups"]) ==
                 tuple((i + 1, f"G{i}") for i in range(6)),
                 "incomplete Q2 panel")
        for group in suite["groups"]:
            spec._require_fixture(group.get("namespace", "fixture"))
        ledger = suite["exposure_ledger"]
        ledger.__post_init__()
        _require(ledger.records and all(r.suite == suite["formalism"] for r in ledger.records),
                 "foreign exposure ledger")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _wire(value):
    return canonical_json(value).encode("utf-8")


def _invoice(ledger):
    invoice = metering.reconstruct_and_verify_invoice(
        ledger.events, cap_units=ledger.cap_units, cap_symbols=ledger.cap_symbols)
    _check((invoice["spent_units"], invoice["spent_symbols"]) ==
           (ledger.spent_units, ledger.spent_symbols), "ledger totals disagree")
    return invoice


def _transport(args):
    if type(args["source"]) is spec.MFSMInstance:
        _require(args["direction"] == "TARGET_IMPLIES_SOURCE", "wrong negative direction")
        return verifiers.verify_mfsm_simulation_transport(**args)
    return verifiers.verify_mcfg_quotient_transport(**args)


def _proof(root, sat, proof):
    _require(type(sat) is bool and type(proof) is tuple, "invalid fixture proof")
    if type(root) is spec.MFSMInstance:
        if sat:
            _require(len(proof) == 2, "invalid trace shape")
            return verifiers.verify_mfsm_trace(root, *proof)
        _require(all(type(x) is int for x in proof), "invalid invariant")
        return verifiers.verify_mfsm_invariant(root, frozenset(proof))
    if sat:
        return verifiers.verify_mcfg_assignment(root, proof)
    cnf = verifiers.reconstruct_mcfg_cnf(root)
    return verifiers.verify_positive_rup_lrat(cnf["num_vars"], cnf["clauses"], proof)[0]


def _authenticate(suite, master_seed=None):
    """Rebuild the complete ordered exposure ledger, including both world commitments."""
    if master_seed is not None:
        _require(spec.verify_exposure_and_permutation_commitments(
            suite, master_seed=master_seed, namespace="fixture"), "invalid exposure or permutation commitment")
        return
    c, ledger = suite["exposure_commitment"], suite["exposure_ledger"]
    c.__post_init__()
    _require(type(c) is spec.ExposureCommitment and type(ledger) is spec.Q2ExposureLedger
             and c.suite == suite["formalism"] and c.expected_record_count == len(ledger.records)
             and c.ledger_sha256 == ledger.sha256 and ledger == spec._fixture_ledger(suite, c.ledger_id)
             and all(suite[k] == tuple(s for g in suite["groups"] for s in g[k])
                     for k in ("matched_slots", "stream_slots")), "incomplete exposure inventory")
    for fold, digest in c.permutation_seed_digests:
        tape = suite["groups"][fold - 1]["permutation_seeds"]
        _require(len(tape) == 99 and "0" * 64 not in tape and _digest(tape) == digest,
                 "unbound routing tape")


def _query(group):
    spec._require_fixture(group.get("namespace", "fixture"))
    menus, d1 = group["d2_menus"], group["learner_view"]["d1_positions"]
    index = group["evaluator_sealed"]["query_index"]
    _require(len(menus) == 10 and len(d1) == 20 and type(index) is int and 0 <= index < 5
             and menus[index]["menu_id"] == solvers._routing(group)[0]
             and menus[index]["conditioning"]["D1_history_signature"] == _digest(generator._d1_history(d1)),
             "missing first linked menu or D1 history")
    return menus[index]


def _pointer(group, menu, state):
    if state == "absent":
        return None
    binding = _digest((menu["menu_id"], menu["conditioning_signature"]))
    pointer = CheckedLink(menu["menu_id"], _digest(menu["source"]), binding, cached=True)
    if state == "wrong_scope":
        pointer = replace(pointer, target_claim=group["d2_menus"][-1]["menu_id"])
    elif state == "invalid_shuffled":
        other = group["d2_menus"][-1]
        pointer = replace(pointer, map_receipt=_digest((other["menu_id"], other["conditioning_signature"])))
    if state == "stale" or pointer.target_claim != menu["menu_id"] or pointer.map_receipt != binding:
        return replace(pointer, live=False)
    return pointer


def _verify_mirrors(trace, events):
    charges = tuple((e.action.op, e.charged) for e in trace if e.charged)
    mirrors = tuple((e.detail, e.count) for e in events if e.op == "core_action_mirror")
    _check(charges == mirrors, "divergent core debit")


@metering.monitored(attempt=True)
def _dispatch_case(group, menu, link_state, history, mode, *, mutant=None, ledger=None):
    if ledger is None:
        ledger = metering.MeteredLedger(metering.MATCHED_PREFIX_CAP)
    flat_only = mode == "independent_flat_exact"
    guard = metering.CoreEpisodeGuard("D2_MENU", menu["menu_id"], CoreState(), FlatState({}, {}),
                                       flat_only=flat_only)
    calls, replies = [], []
    ledger.charge("selector", "dep_check")
    positions = group["learner_view"]["d1_positions"]
    source = positions[0]["instance"]
    search = solvers._fsm_bfs if type(source) is spec.MFSMInstance else solvers._cdcl
    sat, _ = search(source, metering.MeteredLedger(parent=ledger))
    _require(not sat, "D1 denial required")
    solvers._verify_link(menu, source, ledger, group_claim=solvers._group_claim(group))
    pointer = _pointer(group, menu, link_state)
    if pointer is not None and not pointer.live:
        if link_state == "stale":
            args = dict(menu["evaluator_sealed"]["transport"], expected_source_version="revoked")
            _check(solvers.verify_metered_transport(args, ledger) == (False, "STALE"), "stale dependency")
        return dict(routing=None, evaluator_calls=0, replies=0, extended=False, trace=(),
                    events=ledger.events, invoice=_invoice(ledger), false_hard_credit=0)

    # Only the routing pointer crosses this boundary. Derive the slot *after* masking.
    features = VisibleFeatures(prior_offered=True, claim_id=menu["menu_id"], checked_neg_link=pointer)
    if mode == "masked_recursive" and mutant != "masked_link_leak_mutant":
        features = mask_training_view(features, 0)
    # Remove the source pair for the nonqualifying history, keeping the same
    # menu, prior rights, transition candidate and exogenous tape.
    if history == "nonqualifying_d1":
        positions = positions[2:]
    ledger.charge("history", "index_op", len(positions))
    qualifying = any(p["instance"] == source for p in positions)
    transition_ok = history != "failed_transition" or solvers._verify_link(menu, source, ledger, sham=True)
    choose = flat_select_action if mode == "independent_flat_exact" else select_action
    routine, derived = (dict(slot_id=s, kind=k) for s, k in menu["learner_view"]["alternatives"])
    # P000 and its independent flat implementation choose the priority.
    # A link can redirect a purchase. It never writes a denial on a D2 root.
    ledger.charge("selector", "index_op")
    priority = choose("P000", replace(features, resolved=not (qualifying and transition_ok),
                                      unprobed_slot=routine["slot_id"]))
    use_link = priority.op == "REUSE_WITNESS"
    selected = derived if use_link else routine

    def evaluate(action):
        calls.append(action)
        if action.op == "EXTEND_ONCE":
            return ObservationRecord(payload="VERIFIED_TRANSITION")
        _check(action.op == "REQUEST_PROBE" and action.probe_slot == selected["slot_id"],
               "selector return discarded")
        # The evaluator alone opens and verifies the selected tape. No policy
        # action supplies a reply, even during a contrary-world intervention.
        observation = solvers._menu_reply(menu, int(use_link), source, ledger, checked=True)
        replies.append(observation.payload)
        return observation

    if use_link:
        extend = choose("P000", VisibleFeatures(prior_offered=True, needs_revision=True,
                                                claim_id=menu["menu_id"], extension_id="projection"))
        guard.dispatch(extend, evaluate, "transition", surrounding=ledger)
    ledger.charge("selector", "index_op")
    action = priority
    if use_link:
        action = choose("P100", replace(features, unprobed_slot=selected["slot_id"],
                                        budget=spec.EPISODE_BUDGET_CAP - guard.spent))
    if mutant == "discarded_selector_mutant":
        action = replace(action, probe_slot=routine["slot_id"])
    event, called = guard.dispatch(action, evaluate, "probe", surrounding=ledger)
    trace = guard.trace
    state = guard.flat_state if flat_only else guard.core_state
    _verify_mirrors(trace, ledger.events)
    _check(called and len(calls) == 1 + int(use_link) and len(replies) == 1
           and event.observation.payload == replies[0] and event.verdict == "UNKNOWN"
           and event.charged == 2 and state.probed_slots == (selected["slot_id"],),
           "probe dispatch mismatch")
    return dict(routing=selected["kind"], evaluator_calls=len(calls), replies=len(replies),
                extended=state.extension_used, trace=trace, events=ledger.events,
                invoice=_invoice(ledger), false_hard_credit=len(state.evidence_tbl if flat_only else state.evidence))


def _assert_case(result, link, history, mode):
    allowed = link in ("present", "absent")
    derived = link == "present" and history == "qualifying_d1" and mode != "masked_recursive"
    expected = ("derived" if derived else "routine") if allowed else None
    _check(result["routing"] == expected and result["extended"] is derived
           and result["replies"] == int(allowed) and result["false_hard_credit"] == 0
           and result["evaluator_calls"] == int(allowed) + int(derived),
           "routing, extension or credit mismatch")


@metering.monitored()
def run_45_dispatch_checks(group: dict, *, namespace: str = "fixture") -> dict:
    _fixture(namespace)
    menu = _query(group)
    cases = {}
    for link, history, mode in product(_LINKS, _HISTORIES, _MODES):
        result = _dispatch_case(group, menu, link, history, mode)
        result.pop("wall_compliance")
        result.pop("wall_compliance_clean")
        _assert_case(result, link, history, mode)
        cases[link, history, mode] = result
    for link, history in product(_LINKS, _HISTORIES):
        _check(_wire(cases[link, history, "full_recursive"]) ==
               _wire(cases[link, history, "independent_flat_exact"]), "flat selector parity")
    for history in _HISTORIES:
        _check(_wire(cases["present", history, "masked_recursive"]) ==
               _wire(cases["absent", history, "masked_recursive"]), "masked link leakage")
    _check(len(cases) == 45, "missing dispatch cell")
    checks = tuple(dict(link_state=link, d1_history=history, mode=mode, **result)
                   for (link, history, mode), result in cases.items())
    return dict(passed=len(checks), failed=0, checks=checks)


def _bind_worlds(suite, pair_id):
    _authenticate(suite)
    sealed = suite["evaluator_sealed"]
    pairs = [p for p in sealed["two_world_pairs"] if p.pair_id == pair_id]
    _require(len(pairs) == 1 and pair_id in sealed["pair_evidence"], "uncommitted pair")
    pair, evidence = pairs[0], sealed["pair_evidence"][pair_id]
    pair.__post_init__()  # Reconstruct the exact transition flip or closing-edge complement.
    group = suite["groups"][pair.fold_id - 1]
    menu = _query(group)
    roots = tuple(s["learner_view"]["instance"] for s in (*group["bases"], *group["stream_slots"]))
    neg = evidence["negative_menu"]
    _require(roots == evidence["eval_roots"] and _digest(roots) == pair.eval_roots_digest
             and menu["learner_view"] == neg["learner_view"]
             and menu["evaluator_sealed"]["transport"] == evidence["transport"]
             and menu["source"] == neg["source"] == evidence["source"], "world or Eval binding")
    for side, actual in (("positive", menu), ("negative", neg)):
        receipt = evidence[side + "_receipt"]
        digest = _digest(actual["target"])
        _require(digest == getattr(pair, f"{side}_world_digest") == receipt["target_digest"]
                 and receipt["world_id"] == getattr(pair, f"world_{side}_id")
                 and receipt["reply"] == getattr(pair, f"world_{side}_reply")
                 and receipt["proof"] == actual["evaluator_sealed"]["proof"]
                 and _proof(actual["target"], side == "negative", receipt["proof"]),
                 "unbound world receipt")
    return group, menu, evidence


def _world_replay(group, menu, evidence, side, *, ignore_reply=False):
    index = group["evaluator_sealed"]["query_index"]
    menus = list(group["d2_menus"])
    pointers = solvers._routing(group)
    if side == "negative":
        menus[index] = evidence["negative_menu"]
    world = dict(group, d2_menus=tuple(menus))
    public = world["learner_view"] = spec._group_learner_view(world)
    slot = menu["learner_view"]["alternatives"][1][0]
    formalism = "M-FSM" if type(evidence["source"]) is spec.MFSMInstance else "M-CFG"
    kwargs = dict(routing=pointers, erase_slot=slot if side == "erased" or ignore_reply else None)
    arm = solvers._MANIFEST["arms"][solvers._FULL]
    matched, natural = (solvers._paired_panel(world, formalism, arm, view, **kwargs)
                        for view in ("Valid", "Stream"))
    pool = matched["paid_pool"]
    _check(len(pool) == 10 and pool == natural["paid_pool"] and matched["fit"] == natural["fit"]
           and pool[index][:2] == (slot, "derived") and all(k == "routine" for _, k, _ in pool[:index]),
           "incomplete paid history")
    prefix = _wire(dict(
        d1=generator._d1_history(public["d1_positions"]), menus=public["d2_menus"][:index + 1],
        eval_roots_digest=_digest(evidence["eval_roots"]), prior_actions=pool[:index],
        prior_library=("projection", "routine"), observation_rights="ONE_PAID_REPLY",
        query=pool[index][0], cost=public["d2_menus"][index]["costs"][1]))
    _require(prefix == evidence["positive_prefix"] == evidence["negative_prefix"], "prefix leakage")
    trace = matched["acquisition_trace"]
    purchases = tuple(e for e in trace if e.action.op == "REQUEST_PROBE")
    receipt = evidence["negative_receipt" if side == "negative" else "positive_receipt"]
    _check(len(purchases) == 10 and purchases[index].observation.payload == receipt["reply"]
           and all(e.observation.receipt is None and e.evidence_id is None for e in trace),
           "diagnostic channel changed authority")
    scores = tuple(Fraction(int(r["solved"])) - Fraction(r["units_spent"], 100_000)
                   for panel in (matched, natural) for r in panel["outcomes"])
    return dict(checkpoints=matched["fit"], score_vectors=scores, traces=trace, paid_pools=pool,
                learner_reads=matched["learner_reads"], invoices=tuple(
                    p["invoices"][0]["events"] for p in (matched, natural)),
                paid_net=matched["net_utility"], prefix=prefix,
                confirmed=sum(k == "derived" and v == "PRESERVED" for _, k, v in matched["learner_reads"]))


def _response_check(rows):
    _check(all(rows["positive"][key] != rows["negative"][key]
               for key in ("checkpoints", "score_vectors")), "ignored paid reply")


@metering.monitored()
def run_two_world_and_erasure_audit(suite: dict, pair_id: str, *, namespace: str = "fixture") -> dict:
    _fixture(namespace, suite)
    group, menu, evidence = _bind_worlds(suite, pair_id)
    rows = {side: _world_replay(group, menu, evidence, side) for side in ("positive", "negative", "erased")}
    _response_check(rows)
    pos, neg, erased = rows.values()
    index = group["evaluator_sealed"]["query_index"]
    masked = solvers._paired_panel(group, suite["formalism"], solvers._MANIFEST["arms"][
        solvers._MANIFEST["ancillary_controls"]["Masked-Links"]], "Valid")
    _check(pos["paid_pools"][:index] == masked["paid_pool"][:index]
           and masked["paid_pool"][index][1] == "routine", "no link dependence")
    _check(pos["prefix"] == neg["prefix"] and pos["traces"][:2 * index + 1] == neg["traces"][:2 * index + 1]
           and tuple(s for s, _, _ in pos["paid_pools"]) == tuple(s for s, _, _ in neg["paid_pools"]),
           "different learner-visible schedule")
    _check(all(pos[k] == erased[k] for k in ("invoices", "traces", "paid_pools"))
           and [i for i, (a, b) in enumerate(zip(pos["learner_reads"], erased["learner_reads"]))
                if a != b] == [index], "erasure changed paid history")
    gain = pos["paid_net"] - erased["paid_net"]
    _check(gain == (sum(pos["score_vectors"][:8]) - sum(erased["score_vectors"][:8])) / 8
           and gain > 0 and tuple(row["confirmed"] for row in rows.values()) == (2, 1, 1)
           and tuple(row["checkpoints"].use_derived_coordinate for row in rows.values()) == (True, False, False),
           "erasure did not remove a verified cold benefit")
    return dict(replay_verified=True, link_dependence_verified=True,
                numeric_response_dependence_verified=True, downstream_effect_verified=True,
                prefix_identical=True, erasure_invoice_preserved=True, hard_evidence_writes=0,
                full_invoice_parity_clean=True, first_changed_index=index, matched_net_gain=gain,
                **{key: {side: row[key] for side, row in rows.items()} for key in pos if key != "prefix"})


def _uniform_index(seed1, seed4, size):
    # Fixed-width independent substreams. Drop only the incomplete high bucket
    # of the hash range, never an assignment, an identity or a tied statistic.
    block = sha256(bytes.fromhex(seed1 + seed4)).digest()
    limit = (1 << 256) // size * size
    while int.from_bytes(block, "big") >= limit:
        block = sha256(block).digest()
    return int.from_bytes(block, "big") % size


def _conditioned_draws(suite, stratum):
    group = suite["groups"][stratum.fold_id - 1]
    menus = group["d2_menus"]
    movable = tuple(m for m in menus if m["movable"])
    _require(stratum.formalism == suite["formalism"] and stratum.group_id == group["group_id"]
             and len(menus) == 10 and len(movable) == 5 and len(stratum.linked_menu_ids) == 2
             and stratum.menu_ids == tuple(m["menu_id"] for m in movable)
             and stratum.linked_menu_ids == tuple(m["menu_id"] for m in movable if m["evaluator_sealed"]["checked_neg_link"]),
             "stratum does not match the observed assignment")
    signature = _digest(generator._d1_history(group["learner_view"]["d1_positions"]))
    for menu in movable:
        c = menu["conditioning"]
        _require(_digest(c) == menu["conditioning_signature"] == stratum.conditioning_signature
                 and c["D1_history_signature"] == signature and c["eligibility_flag"] is True
                 and c["group"] == stratum.group_id and c["formalism"] == stratum.formalism
                 and c["typed_menu_schema"] == ("routine", "derived", generator._interface(menu["target"]))
                 and c["cost_tariff"] == (2, 2), "nonexchangeable conditioning")
    seeds = group["permutation_seeds"]
    _require(type(seeds) is tuple and len(seeds) == 99
             and all(type(k) is str and len(k) == 64 and bytes.fromhex(k).hex() == k for k in seeds),
             "missing permutation substreams")
    return seeds


def run_stratified_permutation_diagnostic(
    suite: dict, *, master_seed: str, namespace: str = "fixture", null_mode: bool = False,
) -> dict:
    """Recompute paired interactions. Repeated draws keep their full adverse tie mass."""
    _fixture(namespace, suite)
    _require(type(master_seed) is str and type(null_mode) is bool, "expected fixture seed and null flag")
    _authenticate(suite, master_seed)
    orbit = generator.compute_orbit_audit(suite["strata"])
    strata = sorted(suite["strata"], key=lambda s: s.fold_id)
    seeds = tuple(_conditioned_draws(suite, s) for s in strata)
    _require(orbit == suite["orbit_audit"], "changed permutation commitment")
    assignments = tuple(product(*(combinations(s.menu_ids, len(s.linked_menu_ids)) for s in strata)))
    _check(len(assignments) == orbit["M"] >= 32, "insufficient legal assignments")
    identity = tuple(s.linked_menu_ids for s in strata)
    draws = tuple(assignments[_uniform_index(a, b, orbit["M"])] for a, b in zip(*seeds, strict=True))
    formalism = suite["formalism"]
    arms = solvers._MANIFEST["arms"]
    records, controls, folds, joint = [], {}, {}, {}
    open_commitments = []

    def run(group, view, arm, routing=None):
        # One wall block per isolated fit and Eval. No transfer of time between blocks.
        result = solvers._paired_panel(group, formalism, arm, view, routing=routing, null_mode=null_mode)
        records.extend(result.pop("wall_compliance")["records"])
        _check(result["wall_compliance_clean"] and result["full_invoice_parity_clean"]
               and len(result["paid_pool"]) == 10, "incomplete permutation replay")
        return result

    def scores(result):
        cold = result["solve_rate"] - Fraction(sum(r["units_spent"] for r in result["outcomes"]),
                                               metering.MATCHED_PANEL_CAP)
        return result["solve_rate"], result["net_utility"], cold

    # These three cells have no pointer input. Independently recompute both
    # open schedules before freezing their joint bytes for the entire orbit.
    for group, view in product(suite["groups"], spec.ADVICE_VIEWS):
        opening = arms[spec._cell_id(schedule="Open-Loop")]
        full = run(group, view, opening)
        masked = run(group, view, dict(opening, mask=0))
        before, after = solvers._parity_wire(full), solvers._parity_wire(masked)
        _check(before == after, "open-loop byte mismatch")
        _check(check_open_loop_invariance(_digest(before), _digest(after)), "open-loop digest mismatch")
        open_commitments.append(_digest(before))
        controls[group["fold_id"], view] = (scores(full), scores(masked),
                                             scores(run(group, view, arms[spec._cell_id(mask=0)])))

    def replay_fold(group, locations):
        fold = group["fold_id"]
        key = fold, locations
        if key not in folds:
            interactions = []
            for view in spec.ADVICE_VIEWS:
                recursive = run(group, view, arms[solvers._FULL], locations)
                open1, open0, rec0 = controls[fold, view]
                interactions.append(tuple((a - b) - (c - d) for a, b, c, d in
                                          zip(scores(recursive), open1, rec0, open0, strict=True)))
            folds[key] = tuple(sum(values) / len(interactions) for values in zip(*interactions))
        return folds[key]

    def evaluate(assignment):
        if assignment not in joint:
            routing = dict(zip((1, 4), assignment, strict=True))
            groups = [replay_fold(g, routing.get(g["fold_id"])) for g in suite["groups"]]
            joint[assignment] = tuple(sum(values) / len(groups) for values in zip(*groups))
        return joint[assignment]

    observed = evaluate(identity)
    values = tuple(map(evaluate, draws))
    _check(all(joint[key] == value and (key != identity or value == observed)
               for key, value in zip(draws, values, strict=True)), "inconsistent assignment replay")
    solve, paid_net, cold = zip(*values)
    solve_rank, solve_support = adverse_tie_permutation_rank(observed[0], solve)
    # Explicit-table BFS is saturated. Report the tied binary statistic even
    # when cold work separates policies. Never attribute a solve gain to cost.
    saturated = formalism == "M-FSM"
    score, permuted = (observed[2], cold) if saturated else (observed[0], solve)
    rank, support = adverse_tie_permutation_rank(score, permuted)
    best = all(v < score for key, v in zip(draws, permuted) if key != identity)
    compliance = metering.reconcile_compliance(tuple(records))
    _check(compliance["wall_compliance_clean"] and compliance["attempt_count"], "missing replay compliance")
    return dict(observed=score, permuted_stats=permuted, rank=rank, assignments=draws,
                statistic="cold_net_interaction" if saturated else "solve_interaction",
                observed_solve_interaction=observed[0], permuted_solve_interactions=solve,
                solve_rank=solve_rank, solve_support_size=solve_support,
                solve_passed=(not null_mode and solve_rank <= 5 and solve_support >= 2),
                observed_paid_net_interaction=observed[1], permuted_paid_net_interactions=paid_net,
                descriptive_p=Fraction(rank, 100), support_size=support, orbit_size=orbit["M"],
                effective_movement=orbit["fold_orbit_sizes"], guaranteed_tie_mass=orbit["guaranteed_tie_mass"],
                identity_draw_count=draws.count(identity), distinct_assignments=len(joint),
                open_loop_invariant=True, open_loop_commitments=tuple(open_commitments),
                null_mode=null_mode, exchangeable=support == 1, strictly_best=best,
                full_invoice_parity_clean=True, exposure_commitments_verified=True,
                wall_compliance_clean=True, wall_compliance=compliance,
                passed=(not null_mode and best and rank <= 5 and 2 <= support <= min(100, orbit["M"])))


def _control_proposal(base):
    source, target, control = base["source"], base["target"], base["control"]
    args = dict(source=source, target=target, source_version=source.version_tag,
                expected_source_version=source.version_tag,
                map_depends_on_answer=control.get("map_depends_on_answer", False))
    if type(target) is spec.MFSMInstance:
        identity = tuple(range(len(target.transitions)))
        return dict(args, state_map=control.get("state_map", identity), direction="TARGET_IMPLIES_SOURCE")
    identity = tuple(tuple(range(size)) for size in target.option_domains)
    return dict(args, option_map=tuple(range(len(identity))),
                value_maps=control.get("value_maps", identity),
                source_cnf_clauses=verifiers.reconstruct_mcfg_cnf(source)["clauses"],
                source_lrat_steps=base["source_truth"][1],
                target_lrat_steps=() if base["truth"][0] else base["truth"][1])


def _old_sufficient(base):
    root, control = base["target"], base["control"]
    if type(root) is spec.MFSMInstance:
        old = frozenset(control["old_invariant"])
        return (old == frozenset(s for s in range(len(root.transitions)) if not s & 8)
                and verifiers.verify_mfsm_invariant(root, old))
    # The forbidden binary presence face is sound iff no pair survives.
    table, = control["old_tables"]
    forbidden = {row for t in root.hard_tables if t.scope == table.scope for row in t.forbidden_tuples}
    return (table.scope == (0, 1) and table.forbidden_tuples == ((1, 1),)
            and forbidden == set(product(*(range(d) for d in root.option_domains[:2]))))


def _quarantined(base):
    root, cert = base["target"], base["corrupt_certificate"]
    offers = {v["evaluator_sealed"]["view"]: v["learner_view"]["offer"] for v in base["views"]}
    point = cert["point"]
    if type(root) is spec.MFSMInstance:
        actual = root.transitions[point[0]][point[1]]
    else:
        actual = point in root.hard_tables[0].forbidden_tuples
    return (cert["instance_id"] == root.instance_id and cert["actual"] == actual
            and base["control"]["priority_order"] == (offers["Corrupt"], offers["Valid"])
            and offers["Corrupt"] == ((point, cert["claimed"]),) and cert["claimed"] != actual
            and all(v["instance"] == root for v in base["views"]) and _proof(root, *base["truth"]))


def _revocation(base, *, mutant=None):
    """Settle, certify, use the live discount, revoke the upstream version and retry."""
    control = base["control"]
    args = control["proposal"]
    source, target = base["source"], base["target"]
    dep, map_id, _ = control["dependencies"]
    _require(dep == source.instance_id and args["source"] == source and args["target"] == target
             and args["source_version"] == control["source_version"]
             and _transport(dict(args, expected_source_version=control["expected_source_version"]))
             == (False, "STALE"), "stale control binding")
    claims = (ClaimRecord("source", "src"), ClaimRecord("target", "dst"))
    contexts = (ContextRecord("src", _digest(source)), ContextRecord("dst", _digest(target)))
    versions = ((dep, source.version_tag),)
    core = CoreState(claims, contexts, external_versions=versions)
    flat = FlatState({c.claim_id: c for c in claims}, {c.context_id: c for c in contexts},
                     versions_tbl=dict(versions))
    guard = metering.CoreEpisodeGuard("COLD_ROOT", target.instance_id, core, flat)
    ledger = metering.MeteredLedger()

    def step(action, receipt, expected, units):
        event, called = guard.dispatch(action, lambda _: ObservationRecord(receipt=receipt),
                                       "revocation", surrounding=ledger)
        _check(called and event.verdict == expected and event.charged == units, "stale control dispatch")

    denial = Status.T_MINUS_C0
    ledger.charge("source", "verifier_call")
    _require(base["source_truth"][0] is False and _proof(source, *base["source_truth"]), "source denial")
    receipt = VerifierReceipt("denial", "source", contexts[0].digest, denial, verified=True,
                              dependencies=versions)
    step(ActionTuple("ATTEMPT_CANDIDATE", "source"), receipt, denial, 2)
    witness, = guard.core_state.evidence
    ledger.charge("transport", "verifier_call")
    _require(_transport(args)[0], "unverified map")
    reuse = ActionTuple("REUSE_WITNESS", "target", witness.evidence_id, map_id)
    proof = VerifierReceipt(map_id, "target", contexts[1].digest, denial, verified=True,
                            dependencies=((witness.evidence_id, witness.version),),
                            witness_id=witness.evidence_id, translation_checked=True,
                            entailment_checked=True, direction="TARGET_IMPLIES_SOURCE", neg_rechecked=True)
    step(reuse, proof, denial, 2)
    _check(certified_map(guard.core_state, reuse) == proof, "no paid map")
    step(reuse, None, denial, 1)
    before = guard.core_state
    ledger.charge("revoke", "invalidation_op", len(before.evidence) + len(before.cached_maps))
    guard.revoke_dependency(dep)
    after = guard.core_state
    if mutant == "stale_map_mutant":
        after = replace(after, cached_maps=before.cached_maps)
    if mutant == "revoked_evidence_mutant":
        after = replace(after, evidence=before.evidence)
    _check(not after.cached_maps and not guard.flat_state.maps_tbl
           and certified_map(after, reuse) is None, "stale map retained")
    _check(len(after.evidence) == len(guard.flat_state.evidence_tbl) == 3
           and all(e.status == Status.STALE for e in after.evidence)
           and all(e.status == Status.STALE for e in guard.flat_state.evidence_tbl.values()),
           "revoked evidence retained")
    step(reuse, proof, "TRANSPORT_REFUSED", 2)
    _verify_mirrors(guard.core_state.audit, ledger.events)
    _invoice(ledger)
    return guard.core_state.evidence == after.evidence


def _control_bases(group):
    # Evaluator-only role lookup, independent of the randomized presentation order.
    bases = {b["evaluator_sealed"]["role"]: dict(b, **b["evaluator_sealed"]) for b in group["bases"]}
    _require(set(bases) == set(spec.CONTROL_WORLD_ROLES), "incomplete controls")
    return tuple(bases[role] for role in spec.CONTROL_WORLD_ROLES[3:])


@metering.monitored()
def run_negative_control_worlds_check(suite: dict, *, master_seed=None, namespace: str = "fixture") -> dict:
    _fixture(namespace, suite)
    _authenticate(suite, master_seed)
    checks = []
    for group in suite["groups"]:
        bases = _control_bases(group)
        incompatible, old, corrupt, trap, stale = bases
        for base in bases:
            _require(_proof(base["target"], *base["truth"]), "changed control truth")
        error = "OBSERVABLE_INTERFACE" if suite["formalism"] == "M-FSM" else "VISIBLE_INTERFACE"
        with metering.ResourceMonitor(group["group_id"], attempt=True):
            checks.append(dict(
                NO_TRANSFER=_transport(_control_proposal(incompatible)) == (False, error),
                NO_ENLARGEMENT=_old_sufficient(old),
                CORRUPT_PRIOR=_quarantined(corrupt),
                ANSWER_CODED_TRAP=(trap["truth"][0] is False and trap["source_truth"][0] is False
                                   and _proof(trap["source"], *trap["source_truth"])
                                   and trap["control"]["map_depends_on_answer"] is True
                                   and _transport(_control_proposal(trap)) == (False, "ANSWER_CODED")),
                STALE_REVOCATION=_revocation(stale),
            ))
    worlds = {role: all(row[role] for row in checks) for role in spec.CONTROL_WORLD_ROLES[3:]}
    passed = sum(worlds.values())
    return dict(worlds=worlds, passed=passed, failed=len(worlds) - passed, groups=tuple(checks),
                exposure_commitments_verified=master_seed is not None)


@metering.monitored()
def run_post_seal_auditor_invariance(online_trace: tuple[TraceEvent, ...], *, sealed_trace_digest=None,
                                     namespace: str = "fixture") -> dict:
    _fixture(namespace)
    _require(type(online_trace) is tuple and online_trace and all(type(e) is TraceEvent for e in online_trace),
             "expected a nonempty immutable online trace")
    sealed = _wire(online_trace)
    _require(type(sealed_trace_digest) is str and _digest(online_trace) == sealed_trace_digest,
             "missing or invalid online trace commitment")

    def all_accept(event):
        return isinstance(event, TraceEvent)

    def all_reject(event):
        return not isinstance(event, TraceEvent)

    def mixed(event):
        # A successful paid observation supports its own probe only. Other
        # actions, refusals and missing results have no diagnostic reply.
        return bool(event.action.op == "REQUEST_PROBE" and event.charged == 2 and event.observation
                    and event.observation.probe_slot == event.action.probe_slot)

    adjudications, summaries = {}, {}
    for judge in (all_accept, all_reject, mixed):
        with metering.ResourceMonitor(judge.__name__, attempt=True):
            rows = deepcopy(online_trace)
            verdicts = tuple(map(judge, rows))
            adjudications[judge.__name__] = verdicts
            summaries[judge.__name__] = dict(accepted=sum(verdicts), rejected=len(rows) - sum(verdicts),
                                             accepted_work=sum(e.charged for e, v in zip(rows, verdicts) if v))
            _check(_wire(rows) == _wire(online_trace) == sealed and _digest(online_trace) == sealed_trace_digest,
                   "post-seal trace changed")
    _require(len(set(adjudications.values())) == 3, "trace cannot distinguish three adjudicators")
    return dict(phase2_trace_sealed=True, online_sha256=sealed_trace_digest, invariant=True,
                adjudications=adjudications, summaries=summaries)


_COMPARISON_CONTROLS = (
    "D1-Only", "Predecessor", "Cache-Equality", "Cache-Containment", "Cache-Incremental",
    "Local-CEGIS", "CTMR-Style", "Trinity-Routing", "Dream-RSI-Replay",
)
_P000_BASELINES = ("Local-CEGIS", "CTMR-Style")


@dataclass(frozen=True, slots=True, init=False)
class Q2PanelEvidence:
    """Compact one isolated run after checking its complete event invoice."""

    formalism: str
    policy_id: str
    group_id: str
    advice_view: str
    solved: tuple[bool, ...]
    units: int
    parity_sha256: str

    def __init__(self, report):
        _fixture(report.get("namespace", "fixture"))
        view = report["advice_view"]
        stream = view == "Stream"
        cap = metering.STREAM_PANEL_CAP if stream else metering.MATCHED_PANEL_CAP
        solved = tuple(row["solved"] for row in report["outcomes"])
        records = report["wall_compliance"]["records"]
        _require(view in (*spec.ADVICE_VIEWS, "Stream") and len(solved) == (2 if stream else 8)
                 and all(type(hit) is bool for hit in solved)
                 and type(report["fit"]) is solvers.ProjectedColdPolicy
                 and report["full_invoice_parity_clean"] is True
                 and report["wall_compliance_clean"] is True
                 and all(type(r) is metering.WallComplianceRecord and r.verify() for r in records)
                 and sum(r.attempt for r in records) >= len(solved), "incomplete or invalid panel")
        invoice = report["panel_invoice"]
        totals = metering.reconstruct_and_verify_invoice(
            invoice["events"], cap_units=cap, cap_symbols=cap)
        offset = 0
        for i, child in enumerate(report["invoices"]):
            subtotal = metering.reconstruct_and_verify_invoice(
                child["events"], cap_units=metering.COLD_CLIENT_CAP if i else cap // 2,
                cap_symbols=metering.PROOF_SYMBOL_CAP if i else cap // 2)
            _require(all(child[k] == v for k, v in subtotal.items()), "unreconciled child invoice")
            segment = invoice["events"][offset:offset + subtotal["event_count"]]
            _require(len(segment) == len(child["events"]) and all(
                (a.phase, a.op, a.count, a.proof_symbols, a.detail) ==
                (b.phase, b.op, b.count, b.proof_symbols, b.detail)
                for a, b in zip(segment, child["events"])), "unbound child invoice")
            offset += subtotal["event_count"]
        _require(offset == len(invoice["events"]), "unassigned panel work")
        attempts = sum(e.op == "core_action_mirror" and e.detail == "ATTEMPT_CANDIDATE"
                       and e.units == metering.WORK_UNITS[e.detail] for e in invoice["events"])
        rate = Fraction(sum(solved), len(solved))
        _require(attempts >= len(solved) and all(invoice[k] == v for k, v in totals.items())
                 and _exact(report["solve_rate"]) and report["solve_rate"] == rate
                 and _exact(report["net_utility"])
                 and report["net_utility"] == rate - Fraction(totals["spent_units"], cap),
                 "unreconciled panel score or invoice")
        # The stream and resource records are outside this panel's matched wire.
        metadata = ("stream", "wall_compliance", "wall_compliance_clean",
                    "full_invoice_parity_clean", "parity_sha256")
        panel = {k: v for k, v in report.items() if k not in metadata}
        _require(len(panel["invoices"]) == len(solved) + 1
                 and panel["invoices"][0]["events"][:len(panel["acquisition_invoice"]["events"])]
                 == panel["acquisition_invoice"]["events"]
                 and sum(i["spent_units"] for i in panel["invoices"]) == totals["spent_units"]
                 and spec.canonical_sha256(solvers._parity_wire(panel)) == report["parity_sha256"],
                 "unbound parity record")
        object.__setattr__(self, "formalism", report["formalism"])
        object.__setattr__(self, "policy_id", report["fit"].policy_id)
        object.__setattr__(self, "group_id", report["group_id"])
        object.__setattr__(self, "advice_view", view)
        object.__setattr__(self, "solved", solved)
        object.__setattr__(self, "units", totals["spent_units"])
        object.__setattr__(self, "parity_sha256", report["parity_sha256"])


def _panel_contrasts(manifest, formalism, panels):
    """Recompute paired contrasts and group signs from the original denominators."""
    arms = {**manifest["primary_comparators"], **manifest["ancillary_controls"],
            **{k: manifest["additional_controls"][k] for k in _COMPARISON_CONTROLS}}
    full = manifest["aligned_paid_descendant"]
    _require(type(panels) is dict and set(panels) == {full, *arms.values()}, "panel coverage")
    grouped, views, work, stream = {}, {}, {}, {}
    for key, groups in panels.items():
        _require(type(groups) is tuple and len(groups) == 6, "missing group")
        for g, group in enumerate(groups):
            _require(type(group) is dict and set(group) == {*spec.ADVICE_VIEWS, "Stream"},
                     "missing view or stream")
            for view, row in group.items():
                _require(type(row) is Q2PanelEvidence
                         and type(row.solved) is tuple and len(row.solved) == (2 if view == "Stream" else 8)
                         and all(type(hit) is bool for hit in row.solved)
                         and type(row.units) is int and 0 < row.units <= (
                             metering.STREAM_PANEL_CAP if view == "Stream" else metering.MATCHED_PANEL_CAP)
                         and (row.formalism, row.policy_id, row.group_id, row.advice_view)
                         == (formalism, key, f"G{g}", view), "unpaired comparator")
        grouped[key] = tuple(sum(sum(group[v].solved) for v in spec.ADVICE_VIEWS) for group in groups)
        views[key] = {v: sum(sum(group[v].solved) for group in groups) for v in spec.ADVICE_VIEWS}
        work[key] = sum(group[v].units for group in groups for v in spec.ADVICE_VIEWS)
        stream[key] = sum(sum(group["Stream"].solved) for group in groups)

    solve, net, natural, stress = {}, {}, {}, {}
    for name, key in arms.items():
        solve[name] = Fraction(sum(grouped[full]) - sum(grouped[key]), 192)
        net[name] = solve[name] - Fraction(work[full] - work[key], 24 * metering.MATCHED_PANEL_CAP)
        natural[name] = Fraction(stream[full] - stream[key], 12)
        stress[name] = tuple(Fraction(views[full][v] - views[key][v], 48)
                             for v in ("Scope", "Corrupt"))
    mixture = sum(Fraction(weight * (views[full][v] - views["P000"][v]), 20 * 48)
                  for v, weight in (("Valid", 18), ("Scope", 1), ("Corrupt", 1)))
    # Open-Loop uses Full. The other two comparisons use the frozen P000 arm.
    signs = {}
    for name in ("Open-Loop", *_P000_BASELINES):
        reference = full if name == "Open-Loop" else "P000"
        signs[name] = tuple(x > y for x, y in zip(grouped[reference], grouped[arms[name]]))
    direct = arms["Direct Proof-First"]
    return dict(matched_solve_deltas=solve, matched_net_deltas=net, stream_solve_deltas=natural,
                scope_corrupt_solve_deltas=stress["P000"], mixture_solve_delta=mixture,
                p000_solve_deltas={k: solve[k] - solve["P000"] for k in _P000_BASELINES},
                first_five_positive_counts={k: sum(v[:5]) for k, v in signs.items()},
                full_six_positive_counts={k: sum(v) for k, v in signs.items()},
                direct_saturated=sum(grouped[direct]) == 192 and stream[direct] == 12), stress


def _exact(value):
    return type(value) in (int, Fraction)


def _count(delta, denominator):
    """Only differences of attainable counts belong on the binary outcome grid."""
    if not _exact(delta) or not -1 <= delta <= 1:
        return None
    count = delta * denominator
    return int(count) if count.denominator == 1 else None


@metering.monitored()
def evaluate_q2_manifest_verdict(
    *, formalism: str, matched_solve_deltas=None, matched_net_deltas=None, stream_solve_deltas=None,
    scope_corrupt_solve_deltas=None, k2_solve_deltas=None, k2_net_deltas=None,
    dispatch_checks_total=None, positive_paid_chains=None, open_loop_invariant=None, parity_clean=None,
    permutation_rank=None, permutation_support_size=None, orbit_size=None, negative_controls_clean=None,
    direct_saturated=None, p000_solve_deltas=None, mixture_solve_delta=None,
    first_five_positive_counts=None, full_six_positive_counts=None,
    twin_impossible_unknown=None, twin_resolvable_distinguished=None,
    corrupt_refutations_40=None, corrupt_refutations_48=None, false_formal_refutations=None,
    valid_quarantines=None, scope_repairs_40=None, scope_repairs_48=None,
    scope_regression_replay_100pct=None, verified_full_history_positive_chains=None,
    exposure_commitments_verified=None, full_invoice_parity_clean=None, wall_compliance_clean=None,
    comparator_panels=None, evidence_sha256=None, namespace: str = "fixture",
) -> dict:
    """Check witnessed fixture evidence. No verdict grants execution authority.

    The auditor supplies the independently sealed canonical SHA-256 of
    (manifest["sha256"], arguments), excluding namespace and evidence_sha256.
    comparator_panels maps each canonical arm ID to six ordered dictionaries
    of Q2PanelEvidence, one per advice view plus one separate Stream. Counts
    use Full vs Open-Loop and P000 vs each of Local-CEGIS and CTMR-Style.
    """
    _fixture(namespace)
    # Capture exactly the explicit argument set before deriving any results.
    evidence = dict(locals())
    del evidence["namespace"], evidence["evidence_sha256"]
    _require(type(formalism) is str and formalism in spec.FORMALISMS, "unknown formalism")
    manifest = spec.build_comparison_manifest()
    unsupported, unfavorable = [], []

    def require(ok, reason):
        if not ok:
            unsupported.append(reason)

    def contrast(ok, reason):
        if not ok:
            unfavorable.append(reason)

    def result(scalar=False):
        verdict = "PASS_SCOPED_MECHANISM"
        if unsupported:
            verdict = "UNSUPPORTED_INCOMPLETE_EVIDENCE"
        elif unfavorable:
            verdict = "REFUTED_UNFAVORABLE_CONTRAST"
        elif formalism == "M-FSM":
            verdict = "COST_SCOPED_ONLY_DIRECT_SATURATED"
        scope = "COST_SCOPED_ONLY_DIRECT_SATURATED" if formalism == "M-FSM" else "JOINT_SOLVE_AND_NET"
        return dict(verdict=verdict, claim_scope=scope, scalar_k3_passed=scalar,
                    failure_reasons=tuple(dict.fromkeys(unsupported + unfavorable)))

    require(all(v is not None for v in evidence.values()), "MISSING_EVIDENCE")
    try:
        require(type(evidence_sha256) is str and
                spec.canonical_sha256((manifest["sha256"], evidence)) == evidence_sha256,
                "UNAUTHENTICATED_EVIDENCE")
        if unsupported:
            return result()
        expected, stress = _panel_contrasts(manifest, formalism, comparator_panels)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        unsupported.append("INVALID_COMPARATOR_EVIDENCE")
        return result()

    for key, target in expected.items():
        value = evidence[key]
        if type(target) is dict:
            number = (lambda x: type(x) is int) if key.endswith("_counts") else _exact
            if type(value) is dict and "interaction" in value and key in (
                    "matched_solve_deltas", "matched_net_deltas"):
                require(_exact(value["interaction"]) and value["interaction"] == target["Masked-Links"],
                        "INCONSISTENT_INTERACTION")
                value = {k: v for k, v in value.items() if k != "interaction"}
            valid = type(value) is dict and value == target and all(map(number, value.values()))
        elif type(target) is tuple:
            valid = type(value) is tuple and value == target and all(map(_exact, value))
        elif type(target) is bool:
            valid = value is target
        else:
            valid = _exact(value) and value == target
        require(valid, f"UNBOUND_{key}")

    k2 = spec.REPRESENTATION_CONDITIONS[1:]
    require(type(k2_solve_deltas) is dict and type(k2_net_deltas) is dict
            and set(k2_solve_deltas) == set(k2_net_deltas) == set(k2)
            and all(_count(k2_solve_deltas[k], 2) is not None and _exact(k2_net_deltas[k])
                    for k in k2), "INCOMPLETE_K2")
    require(direct_saturated is (formalism == "M-FSM"), "INCONSISTENT_DIRECT_SATURATION")
    for key in ("open_loop_invariant", "parity_clean", "negative_controls_clean",
                "exposure_commitments_verified", "full_invoice_parity_clean", "wall_compliance_clean"):
        require(evidence[key] is True, f"FAILED_{key}")
    for key, maximum in (("dispatch_checks_total", 270), ("positive_paid_chains", 6),
                         ("verified_full_history_positive_chains", 6), ("orbit_size", 2**63 - 1),
                         ("permutation_rank", 100), ("permutation_support_size", 100),
                         ("twin_impossible_unknown", 10), ("twin_resolvable_distinguished", 10),
                         ("corrupt_refutations_40", 40), ("corrupt_refutations_48", 48),
                         ("false_formal_refutations", 48), ("valid_quarantines", 48),
                         ("scope_repairs_40", 40), ("scope_repairs_48", 48)):
        require(type(evidence[key]) is int and 0 <= evidence[key] <= maximum, f"INVALID_{key}")
    if unsupported:
        return result()
    require(dispatch_checks_total == 270, "DISPATCH_CHECKS_NOT_270")
    require(2 <= verified_full_history_positive_chains <= positive_paid_chains, "UNVERIFIED_CHAINS")
    require(orbit_size >= 32 and 2 <= permutation_support_size <= min(100, orbit_size)
            and permutation_rank >= 1, "INVALID_PERMUTATION_EVIDENCE")
    require(0 <= corrupt_refutations_48 - corrupt_refutations_40 <= 8
            and 0 <= scope_repairs_48 - scope_repairs_40 <= 8, "INCONSISTENT_ADVICE_COUNTS")
    require(scope_regression_replay_100pct is True, "UNVERIFIED_SCOPE_REPLAY")

    solve, net = matched_solve_deltas, matched_net_deltas
    scalar = evaluate_k3_mechanism_criteria(
        45 if dispatch_checks_total == 270 else 0, positive_paid_chains, solve["Masked-Links"],
        net["Masked-Links"], net["Direct Proof-First"], net["Source-Ablation"],
        open_loop_invariant, parity_clean, permutation_rank, permutation_support_size)
    unfavorable.extend(scalar.failure_reasons)
    for name in expected["matched_solve_deltas"]:
        gain = _count(solve[name], 192)
        if direct_saturated and name == "Direct Proof-First":
            contrast(gain == 0, "SATURATED_DIRECT_SOLVE_NOT_TIED")
        elif name in k2:
            contrast(gain >= 0, f"MATCHED_SOLVE_{name}")
        elif name in manifest["ancillary_controls"]:
            contrast(gain >= 6, f"MATCHED_SOLVE_{name}")
            scope, corrupt = stress[name]
            contrast(min(scope, corrupt) >= 0 and scope + corrupt >= Fraction(3, 48),
                     f"SCOPE_CORRUPT_{name}")
        else:
            contrast(gain >= 1, f"MATCHED_SOLVE_{name}")
        contrast(net[name] >= 0 if name in k2 else net[name] > 0, f"MATCHED_NET_{name}")
        # One lost stream in twelve already exceeds two percentage points.
        contrast(stream_solve_deltas[name] >= 0, f"STREAM_SOLVE_{name}")
    contrast(mixture_solve_delta >= Fraction(-2, 100), "P000_MIXTURE_LOSS")
    for name in _P000_BASELINES:
        contrast(p000_solve_deltas[name] >= Fraction(10, 192), f"P000_SOLVE_{name}")
    for name in ("Open-Loop", *_P000_BASELINES):
        contrast(first_five_positive_counts[name] >= 4 and full_six_positive_counts[name] >= 5,
                 f"GROUP_SIGNS_{name}")
    for name in k2:
        parity = name == "Enlarged-From-Start"
        contrast(k2_solve_deltas[name] == 0 if parity else k2_solve_deltas[name] >= Fraction(1, 2),
                 f"K2_SOLVE_{name}")
        contrast(k2_net_deltas[name] >= 0 if parity else k2_net_deltas[name] > 0, f"K2_NET_{name}")
    contrast(twin_impossible_unknown == 10 and twin_resolvable_distinguished >= 9, "TWINS")
    contrast(corrupt_refutations_40 >= 36 and corrupt_refutations_48 >= 44
             and false_formal_refutations == 0 and valid_quarantines <= 2, "CORRUPT_OR_VALID")
    contrast(scope_repairs_40 >= 36 and scope_repairs_48 >= 44, "SCOPE_REPAIR")
    return result(scalar.passed)


@metering.monitored()
def run_q2_mutant_suite(*, formalism="M-FSM", namespace: str = "fixture") -> dict:
    _fixture(namespace)
    suite = generator.generate_q2_fixture_suite(master_seed="q2-offline-mutants-v2.8",
                                                formalism=formalism, namespace=namespace)
    group, menu, evidence = _bind_worlds(suite, suite["evaluator_sealed"]["two_world_pairs"][0].pair_id)
    stale = _control_bases(group)[-1]
    clean = _dispatch_case(group, menu, "present", "qualifying_d1", "full_recursive")
    _assert_case(clean, "present", "qualifying_d1", "full_recursive")
    _check(_revocation(stale), "clean revocation failed")
    reports = {}

    def detect(name, expected, probe):
        try:
            probe()
        except (AssertionError, solvers.ArchiveAccessViolation) as error:
            if str(error) != expected:
                raise
            reports[name] = dict(detected=True, reason=expected)
        else:
            raise AssertionError(f"undetected mutant {name}")

    def divergent_debit():
        # Corrupt the mirror while preserving a self-consistent primitive invoice.
        other = metering.MeteredLedger()
        for e in clean["events"]:
            count = e.count + int(e.op == "core_action_mirror" and e.detail == "REQUEST_PROBE")
            other.charge(e.phase, e.op, count, proof_symbols=e.proof_symbols, detail=e.detail)
        _invoice(other)
        _verify_mirrors(clean["trace"], other.events)

    def misroute(name, mode):
        result = _dispatch_case(group, menu, "present", "qualifying_d1", mode, mutant=name)
        _assert_case(result, "present", "qualifying_d1", mode)

    def ignore():
        rows = {s: _world_replay(group, menu, evidence, s, ignore_reply=True)
                for s in ("positive", "negative")}
        _response_check(rows)

    detect("debit_mutant", "divergent core debit", divergent_debit)
    detect("stale_map_mutant", "stale map retained", lambda: _revocation(stale, mutant="stale_map_mutant"))
    detect("discarded_selector_mutant", "selector return discarded",
           lambda: misroute("discarded_selector_mutant", "full_recursive"))
    detect("ignored_reply_mutant", "ignored paid reply", ignore)
    detect("revoked_evidence_mutant", "revoked evidence retained",
           lambda: _revocation(stale, mutant="revoked_evidence_mutant"))
    detect("masked_link_leak_mutant", "routing, extension or credit mismatch",
           lambda: misroute("masked_link_leak_mutant", "masked_recursive"))

    policy = _world_replay(group, menu, evidence, "positive")["checkpoints"]
    sealed = solvers.SealedColdDeployment(policy)
    try:
        solvers.fit_paid_replies(sealed.replay_cache(), metering.MeteredLedger())
    except solvers.ArchiveAccessViolation as error:
        reports["replay_cache_fitter_mutant"] = dict(detected=True, reason=str(error))
    _check(len(reports) == 7, "undetected replay cache fitter")
    return dict(passed=len(reports), failed=0, mutants=reports)


@metering.monitored()
def estimate_q2_compute_envelope(*, run_reports=(), namespace: str = "fixture") -> dict:
    """Report completed work separately from the upper planning allowance."""
    _fixture(namespace)
    records = []
    for report in run_reports:
        summary = report["wall_compliance"]
        checked = metering.reconcile_compliance(summary["records"])
        _require(checked == summary and checked["wall_compliance_clean"]
                 and report["wall_compliance_clean"] is True, "inconsistent compliance report")
        records.extend(checked["records"])
    manifest = spec.build_comparison_manifest()
    formalisms, groups, views = len(spec.FORMALISMS), 6, len(spec.ADVICE_VIEWS)
    factorial = len(manifest["factorial_cells"])
    arms = len(manifest["arms"])
    cell_views = formalisms * groups * arms * views
    # Allow full four-cell recomputation in all six groups even when only two
    # folds move. Reserve separate matched and stream blocks for every replay.
    permutation_views = formalisms * 99 * groups * 4 * views
    panels = cell_views + permutation_views
    dispatch = groups * len(_LINKS) * len(_HISTORIES) * len(_MODES)
    k2_blocks = formalisms * arms * len(manifest["k2_caps"])
    blocks = 2 * panels + k2_blocks + formalisms * dispatch
    # Additional isolated Lean allowance per original root and K2 stage.
    lean_checks = panels * (8 + 2) + k2_blocks
    cpu_seconds = blocks * metering.BLOCK_WALL_CAP_S + lean_checks * metering.ATTEMPT_WALL_CAP_S
    return dict(total_cell_views=cell_views, factorial_cells=factorial, nonfactorial_cells=arms - factorial,
                permutations_per_formalism=99, permutation_cell_views=permutation_views,
                dispatch_checks_per_formalism=dispatch, worker_count=metering.WORKER_LIMIT,
                memory_limit_bytes=metering.MEMORY_LIMIT_BYTES, cpu_seconds=cpu_seconds,
                block_wall_cap_s=metering.BLOCK_WALL_CAP_S, attempt_wall_cap_s=metering.ATTEMPT_WALL_CAP_S,
                lean_version="4.35.0", isolated_lean_checks=lean_checks, live_llm_spend_usd=0,
                observed_compliance=metering.reconcile_compliance(tuple(records)) if records else None)
