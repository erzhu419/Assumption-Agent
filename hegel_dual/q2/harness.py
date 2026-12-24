"""Offline Q2 audits on exposed fixtures. No seed selection or study execution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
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


def _verify_menu(menu, source):
    """Evaluator side only. Failure of a proposed map is not a counterexample."""
    args = menu["transport"]
    target = menu["target"]
    routine, derived = menu["alternatives"]
    _require(source == menu["source"] == args["source"] and target == args["target"]
             and (routine["kind"], derived["kind"]) == ("routine", "derived")
             and routine["slot_id"] != derived["slot_id"], "menu binding")
    linked, reason = _transport(args)
    _require(_proof(target, not linked, menu["proof"]), "invalid menu proof")
    if type(source) is spec.MFSMInstance:
        routine_ok = args["state_map"][target.transitions[0][1]] == source.transitions[0][1]
        contrary = reason == "STEP" and args["state_map"][target.transitions[0][0]] != (
            source.transitions[0][0])
    else:
        routine_ok = target.hard_tables[0] == source.hard_tables[0]
        contrary = reason == "LOCAL_IMPLICATION" and not verifiers.verify_mcfg_assignment(
            source, tuple(values[i] for values, i in zip(args["value_maps"], menu["proof"], strict=True)))
    reply = "PRESERVED" if linked else "COUNTEREXAMPLE"
    _require(routine_ok and routine["reply"] == "PRESERVED"
             and linked is menu["checked_neg_link"] and (linked or contrary)
             and reply == menu["reply"] == derived["reply"], "unverified menu reply")


def _query(group):
    """Check the first changed menu without passing a target or a reply to the selector."""
    spec._require_fixture(group.get("namespace", "fixture"))
    menus, d1 = group["d2_menus"], group["d1_positions"]
    index = group["query_index"]
    _require(len(menus) == 10 and len(d1) == 20 and type(index) is int and 0 <= index < 5
             and not any(m["checked_neg_link"] for m in menus[:index])
             and menus[index]["checked_neg_link"] is True, "missing first linked menu")
    source = d1[0]["instance"]
    _require(_digest(generator._d1_history(d1)) == menus[index]["conditioning"]["D1_history_signature"]
             and d1[0]["role"] == "source" and d1[0]["truth"][0] is False
             and _proof(source, *d1[0]["truth"]), "D1 source denial")
    _verify_menu(menus[index], source)
    return menus[index]


def _pointer(group, menu, state):
    """Check liveness and endpoint binding before making any acquisition features."""
    if state == "absent":
        return None
    # Expose only public identifiers. In particular no digest of a target,
    # its proof or either sealed tape is available to the policy.
    args = menu["transport"]
    binding = _digest((menu["menu_id"], menu["conditioning_signature"]))
    pointer = CheckedLink(menu["menu_id"], _digest(args["source"]), binding, cached=True)
    if state == "stale":
        args = dict(args, expected_source_version="revoked")
    elif state == "wrong_scope":
        pointer = replace(pointer, target_claim=group["d2_menus"][-1]["menu_id"])
    elif state == "invalid_shuffled":
        other = group["d2_menus"][-1]
        pointer = replace(pointer, map_receipt=_digest((other["menu_id"], other["conditioning_signature"])))
    if (not _transport(args)[0] or pointer.target_claim != menu["menu_id"]
            or pointer.map_receipt != binding):
        return replace(pointer, live=False)
    return pointer


def _verify_mirrors(trace, events):
    charges = tuple((e.action.op, e.charged) for e in trace if e.charged)
    mirrors = tuple((e.detail, e.count) for e in events if e.op == "core_action_mirror")
    _check(charges == mirrors, "divergent core debit")


def _dispatch_case(group, menu, link_state, history, mode, *, sealed_menu=None, mutant=None, ledger=None):
    if ledger is None:
        ledger = metering.MeteredLedger(metering.MATCHED_PREFIX_CAP)
    guard = metering.CoreEpisodeGuard("D2_MENU", menu["menu_id"], CoreState(), FlatState({}, {}))
    calls, replies = [], []
    ledger.charge("selector", "dep_check")
    pointer = _pointer(group, menu, link_state)
    if pointer is not None and not pointer.live:
        return dict(routing=None, evaluator_calls=0, replies=0, extended=False, trace=(),
                    events=ledger.events, invoice=_invoice(ledger), false_hard_credit=0)

    # Only the routing pointer crosses this boundary. Derive the slot *after* masking.
    features = VisibleFeatures(prior_offered=True, claim_id=menu["menu_id"], checked_neg_link=pointer)
    if mode == "masked_recursive" and mutant != "masked_link_leak_mutant":
        features = mask_training_view(features, 0)
    # Remove the source pair for the nonqualifying history, keeping the same
    # menu, prior rights, transition candidate and exogenous tape.
    positions = group["d1_positions"]
    if history == "nonqualifying_d1":
        positions = positions[2:]
    ledger.charge("history", "index_op", len(positions))
    sources = {p["instance"].instance_id for p in positions
               if p["role"] == "source" and p["truth"][0] is False}
    qualifying = menu["source"].instance_id in sources
    transition = menu["transport"]
    if history == "failed_transition":
        # Failed O3. A constant map cannot certify the proposed coordinate.
        if "state_map" in transition:
            transition = dict(transition, state_map=(0,) * len(transition["state_map"]))
        else:
            transition = dict(transition, value_maps=tuple((0,) * len(row)
                                                          for row in transition["value_maps"]))
    ledger.charge("transition", "verifier_call")
    transition_ok = _transport(transition)[0]
    choose = flat_select_action if mode == "independent_flat_exact" else select_action
    routine, derived = menu["alternatives"]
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
        tape = menu if sealed_menu is None else sealed_menu
        observation = solvers._menu_reply(tape, int(use_link))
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
                                        budget=guard.core_state.budget.remaining))
    if mutant == "discarded_selector_mutant":
        action = replace(action, probe_slot=routine["slot_id"])
    event, called = guard.dispatch(action, evaluate, "probe", surrounding=ledger)
    trace = guard.core_state.audit
    _verify_mirrors(trace, ledger.events)
    _check(called and len(calls) == 1 + int(use_link) and len(replies) == 1
           and event.observation.payload == replies[0] and event.verdict == "UNKNOWN"
           and event.charged == 2 and guard.core_state.probed_slots == (selected["slot_id"],),
           "probe dispatch mismatch")
    return dict(routing=selected["kind"], evaluator_calls=len(calls), replies=len(replies),
                extended=guard.core_state.extension_used, trace=trace, events=ledger.events,
                invoice=_invoice(ledger), false_hard_credit=len(guard.core_state.evidence))


def _assert_case(result, link, history, mode):
    allowed = link in ("present", "absent")
    derived = link == "present" and history == "qualifying_d1" and mode != "masked_recursive"
    expected = ("derived" if derived else "routine") if allowed else None
    _check(result["routing"] == expected and result["extended"] is derived
           and result["replies"] == int(allowed) and result["false_hard_credit"] == 0
           and result["evaluator_calls"] == int(allowed) + int(derived),
           "routing, extension or credit mismatch")


def run_45_dispatch_checks(group: dict, *, namespace: str = "fixture") -> dict:
    _fixture(namespace)
    menu = _query(group)
    cases = {}
    for link, history, mode in product(_LINKS, _HISTORIES, _MODES):
        result = _dispatch_case(group, menu, link, history, mode)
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


def _prefix(group, world, evidence):
    """Reconstruct the public fields for each world, including the actual chosen slot."""
    index = group["query_index"]
    menus = group["d2_menus"][:index + 1]
    offers = tuple(dict(
        menu_id=m["menu_id"],
        interface=generator._interface(world if i == index else m["target"]),
        guard=m["conditioning"]["syntactic_guard_schema"], costs=m["conditioning"]["cost_tariff"],
        alternatives=tuple((a["slot_id"], a["kind"]) for a in m["alternatives"]),
    ) for i, m in enumerate(menus))
    return _wire(dict(
        d1=generator._d1_history(group["d1_positions"]), menus=offers,
        eval_roots_digest=_digest(evidence["eval_roots"]), prior_actions=("ABSTAIN",) * index,
        exogenous_keys=tuple(map(_digest, evidence["exogenous_keys"])),
        prior_library=("routine", "projection"), observation_rights="ONE_PAID_REPLY",
        query=offers[-1]["alternatives"][1][0], cost=offers[-1]["costs"][1],
    ))


def _bind_worlds(suite, pair_id):
    pairs = [p for p in suite["two_world_pairs"] if p.pair_id == pair_id]
    _require(len(pairs) == 1 and pair_id in suite["pair_evidence"], "uncommitted pair")
    pair, evidence = pairs[0], suite["pair_evidence"][pair_id]
    pair.__post_init__()
    # Each pair and both world identities are committed in order, before
    # replay. Rewriting the pair and its receipt together must also fail.
    commitments = tuple((r.exposure_kind, r.item_id) for r in suite["exposure_ledger"].records
                        if r.exposure_kind in ("TWO_WORLD_PAIR", "WORLD_RECEIPT"))
    _require(tuple(p.fold_id for p in suite["two_world_pairs"]) == (1, 4)
             and commitments == tuple(
                 item for p in suite["two_world_pairs"] for item in (
                     ("TWO_WORLD_PAIR", p.pair_id), ("WORLD_RECEIPT", p.world_positive_id),
                     ("WORLD_RECEIPT", p.world_negative_id))), "changed world commitments")
    group = suite["groups"][pair.fold_id - 1]
    menu = _query(group)
    roots = tuple(b["target"] for b in group["bases"]) + tuple(
        s["instance"] for s in group["stream_slots"])
    pos, neg = pair.positive_instance, pair.negative_instance
    args = evidence["transport"]
    _require(pair.formalism == suite["formalism"] and pair.menu_id == menu["menu_id"]
             and args == menu["transport"] and args["target"] == pos
             and args["source"] == evidence["source"] and roots == evidence["eval_roots"]
             and len(roots) == 10 and _digest(roots) == pair.eval_roots_digest
             and len(evidence["exogenous_keys"]) == group["query_index"] + 1,
             "world, menu or Eval binding")
    prefix = evidence["positive_prefix"]
    _require(type(prefix) is bytes and type(evidence["negative_prefix"]) is bytes
             and prefix == evidence["negative_prefix"] == _prefix(group, pos, evidence)
             == _prefix(group, neg, evidence)
             and sha256(prefix).hexdigest() == pair.shared_prefix_digest, "prefix leakage")
    for side, root in (("positive", pos), ("negative", neg)):
        receipt = evidence[side + "_receipt"]
        _require(receipt["world_id"] == getattr(pair, f"world_{side}_id")
                 and receipt["menu_id"] == pair.menu_id and receipt["target_digest"] == _digest(root)
                 and receipt["reply"] == getattr(pair, f"world_{side}_reply")
                 and _proof(root, side == "negative", receipt["proof"]), "unbound world receipt")

    counterexample = evidence["negative_receipt"]["proof"]
    _require(evidence["positive_receipt"]["proof"] == menu["proof"]
             and not _proof(pos, True, counterexample), "counterexample crosses worlds")
    if type(pos) is spec.MFSMInstance:
        violated = (pair.hidden_param_id == "step[0][0]"
                    and pos.transitions[0][0] != neg.transitions[0][0]
                    and args["state_map"][neg.transitions[0][0]] != args["source"].transitions[0][0])
        expected_error = "STEP"
    else:
        image = tuple(values[i] for values, i in zip(args["value_maps"], counterexample, strict=True))
        violated = (pair.hidden_param_id == "edge-3-0.parity"
                    and neg.hard_tables[3].scope == (3, 0)
                    and neg.hard_tables[3] != pos.hard_tables[3]
                    and not verifiers.verify_mcfg_assignment(args["source"], image))
        expected_error = "LOCAL_IMPLICATION"
    negative_args = dict(args, target=neg)
    if type(neg) is spec.MCFGInstance:
        negative_args["target_lrat_steps"] = ()
    _require(violated and _transport(negative_args) == (False, expected_error),
             "unverified hidden parameter")
    # Bind the counterexample to its own instance and slot. The acquisition
    # pointer remains fixed and cannot attest the contrary target.
    routine, derived = menu["alternatives"]
    response = evidence["negative_receipt"]["reply"]
    negative_menu = dict(menu, target=neg, transport=negative_args, proof=counterexample,
                         checked_neg_link=False, reply=response,
                         alternatives=(routine, dict(derived, reply=response)))
    _verify_menu(negative_menu, evidence["source"])
    return group, menu, dict(evidence, negative_menu=negative_menu)


def _world_replay(group, menu, evidence, side, *, ignore_reply=False):
    ledger = metering.MeteredLedger(metering.MATCHED_PREFIX_CAP)
    # The pointer fixes a query only. A contrary world never inherits a hard receipt.
    receipt = evidence["negative_receipt" if side == "negative" else "positive_receipt"]
    tape = evidence["negative_menu"] if side == "negative" else menu
    result = _dispatch_case(group, menu, "present", "qualifying_d1", "full_recursive",
                            sealed_menu=tape, ledger=ledger)
    event = result["trace"][-1]
    _check(result["routing"] == "derived" and not result["false_hard_credit"]
           and event.observation.receipt is None and event.observation.payload == receipt["reply"],
           "diagnostic channel changed authority")
    value = None if side == "erased" or ignore_reply else event.observation.payload
    pool = ((event.action.probe_slot, result["routing"], value),)
    deployment = solvers.fit_paid_replies(pool, ledger)
    _invoice(ledger)
    scores = solvers.predict_cold_scores(deployment, evidence["eval_roots"])
    return deployment, scores, ledger.events, result["trace"]


def _response_check(checkpoints, scores):
    _check(checkpoints["positive"] != checkpoints["negative"]
           and scores["positive"] != scores["negative"], "ignored paid reply")


def run_two_world_and_erasure_audit(suite: dict, pair_id: str, *, namespace: str = "fixture") -> dict:
    _fixture(namespace, suite)
    group, menu, evidence = _bind_worlds(suite, pair_id)
    masked = _dispatch_case(group, menu, "present", "qualifying_d1", "masked_recursive")
    checkpoints, scores, invoices, traces = {}, {}, {}, {}
    for side in ("positive", "negative", "erased"):
        checkpoints[side], scores[side], invoices[side], traces[side] = _world_replay(
            group, menu, evidence, side)
    _response_check(checkpoints, scores)
    _check(_wire(invoices["positive"]) == _wire(invoices["erased"])
           and traces["positive"] == traces["erased"], "erasure changed paid history")
    _check(traces["positive"][:-1] == traces["negative"][:-1]
           and _wire(invoices["positive"]) == _wire(invoices["negative"])
           and traces["positive"][-1].action == traces["negative"][-1].action
           != masked["trace"][-1].action and masked["routing"] == "routine", "no link dependence")
    # The two streams have a separate denominator. Test the matched panel alone.
    benefit = sum(scores["positive"][:8]) - sum(scores["erased"][:8])
    _check(checkpoints["positive"] != checkpoints["erased"] and benefit > 0,
           "erasure did not remove a verified cold benefit")
    return dict(replay_verified=True, link_dependence_verified=True,
                numeric_response_dependence_verified=True, downstream_effect_verified=True,
                prefix_identical=True, erasure_invoice_preserved=True, hard_evidence_writes=0,
                first_changed_index=group["query_index"], checkpoints=checkpoints, score_vectors=scores,
                invoices=invoices, traces=traces, matched_net_gain=benefit / 8)


def _uniform_index(seed1, seed4, size):
    # Fixed-width independent substreams. Drop only the incomplete high bucket
    # of the hash range, never an assignment, an identity or a tied statistic.
    block = sha256(bytes.fromhex(seed1 + seed4)).digest()
    limit = (1 << 256) // size * size
    while int.from_bytes(block, "big") >= limit:
        block = sha256(block).digest()
    return int.from_bytes(block, "big") % size


def _open_loop(group):
    # No pointer assignment is an input to this schedule. One paired replay per
    # fold therefore checks the same pre-D1 commitment for every draw.
    full, masked = (_wire(solvers.run_single_cell_fixture(group, "Open-Loop", z=z)) for z in (1, 0))
    _check(full == masked, "open-loop byte mismatch")
    return check_open_loop_invariance(sha256(full).hexdigest(), sha256(masked).hexdigest())


def _conditioned_draws(suite, stratum):
    group = suite["groups"][stratum.fold_id - 1]
    menus = group["d2_menus"]
    movable = tuple(m for m in menus if m["movable"])
    _require(stratum.formalism == suite["formalism"] and stratum.group_id == group["group_id"]
             and len(menus) == 10 and len(movable) == 5 and len(stratum.linked_menu_ids) == 2
             and stratum.menu_ids == tuple(m["menu_id"] for m in movable)
             and stratum.linked_menu_ids == tuple(m["menu_id"] for m in movable if m["checked_neg_link"]),
             "stratum does not match the observed assignment")
    source = group["d1_positions"][0]["instance"]
    signature = _digest(generator._d1_history(group["d1_positions"]))
    for menu in movable:
        c = menu["conditioning"]
        _require(_digest(c) == menu["conditioning_signature"] == stratum.conditioning_signature
                 and c["D1_history_signature"] == signature and c["eligibility_flag"] is True
                 and c["group"] == stratum.group_id and c["formalism"] == stratum.formalism
                 and c["typed_menu_schema"] == ("routine", "derived", generator._interface(menu["target"]))
                 and c["cost_tariff"] == (2, 2), "nonexchangeable conditioning")
        _verify_menu(menu, source)
    seeds = group["permutation_seeds"]
    _require(type(seeds) is tuple and len(seeds) == 99
             and all(type(k) is str and len(k) == 64 and bytes.fromhex(k).hex() == k for k in seeds),
             "missing permutation substreams")
    return seeds


def run_stratified_permutation_diagnostic(
    suite: dict, evaluate_assignment_fn: Callable[[dict[int, tuple[str, ...]]], Fraction],
    *, namespace: str = "fixture",
) -> dict:
    _fixture(namespace, suite)
    orbit = generator.compute_orbit_audit(suite["strata"])
    strata = sorted(suite["strata"], key=lambda s: s.fold_id)
    seeds = tuple(_conditioned_draws(suite, s) for s in strata)
    commitments = tuple(r.item_id for r in suite["exposure_ledger"].records
                        if r.exposure_kind == "SUBSTREAM_COMMITMENT")
    _require(tuple(map(_digest, seeds)) == commitments and orbit == suite["orbit_audit"],
             "changed permutation commitment")
    assignments = tuple(product(*(combinations(s.menu_ids, len(s.linked_menu_ids)) for s in strata)))
    _check(len(assignments) == orbit["M"] >= 32, "insufficient legal assignments")
    identity = tuple(s.linked_menu_ids for s in strata)
    draws = tuple(assignments[_uniform_index(a, b, orbit["M"])] for a, b in zip(*seeds, strict=True))
    invariant = all(_open_loop(suite["groups"][s.fold_id - 1]) for s in strata)

    def evaluate(assignment):
        # Provide fresh routing pointers only, never certificates or answer labels.
        value = evaluate_assignment_fn({s.fold_id: ids for s, ids in zip(strata, assignment, strict=True)})
        _require(type(value) is Fraction, "expected an exact assignment statistic")
        return value

    observed = evaluate(identity)
    permuted = tuple(map(evaluate, draws))
    rank, support = adverse_tie_permutation_rank(observed, permuted)
    return dict(observed=observed, permuted_stats=permuted, rank=rank,
                descriptive_p=Fraction(rank, 100), support_size=support, orbit_size=orbit["M"],
                effective_movement=orbit["fold_orbit_sizes"], guaranteed_tie_mass=orbit["guaranteed_tie_mass"],
                identity_draw_count=draws.count(identity), open_loop_invariant=invariant,
                passed=invariant and 1 <= rank <= 5 and 2 <= support <= 100)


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
    offers = {v["view"]: v["offer"] for v in base["views"]}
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


def run_negative_control_worlds_check(suite: dict, *, namespace: str = "fixture") -> dict:
    _fixture(namespace, suite)
    checks = []
    for group in suite["groups"]:
        bases = group["bases"]
        _require(tuple(b["role"] for b in bases) == spec.CONTROL_WORLD_ROLES, "control panel order")
        incompatible, old, corrupt, trap, stale = bases[3:]
        for base in bases[3:]:
            _require(_proof(base["target"], *base["truth"]), "changed control truth")
        error = "OBSERVABLE_INTERFACE" if suite["formalism"] == "M-FSM" else "VISIBLE_INTERFACE"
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
    return dict(worlds=worlds, passed=passed, failed=len(worlds) - passed, groups=tuple(checks))


def run_post_seal_auditor_invariance(online_trace: tuple[TraceEvent, ...], *,
                                     namespace: str = "fixture") -> dict:
    _fixture(namespace)
    _require(type(online_trace) is tuple and all(type(e) is TraceEvent for e in online_trace),
             "expected an immutable online trace")
    sealed = _wire(online_trace)
    digest = sha256(sealed).hexdigest()
    adjudications = {}
    for policy in ("all_accept", "all_reject", "mixed"):
        # Adjudication is a separate offline vector indexed by sealed event order.
        adjudications[policy] = tuple(policy == "all_accept" or (policy == "mixed" and i % 2 == 0)
                                      for i in range(len(online_trace)))
        current = _wire(online_trace)
        _check(current == sealed and sha256(current).hexdigest() == digest, "post-seal trace changed")
    return dict(phase2_trace_sealed=True, online_sha256=digest, invariant=True,
                adjudications=adjudications)


def _exact(value):
    return type(value) in (int, Fraction)


def _count(delta, denominator):
    """Only differences of attainable counts belong on the binary outcome grid."""
    if not _exact(delta) or not -1 <= delta <= 1:
        return None
    count = delta * denominator
    return int(count) if count.denominator == 1 else None


def evaluate_q2_manifest_verdict(
    *, formalism: str, matched_solve_deltas: dict[str, Fraction], matched_net_deltas: dict[str, Fraction],
    stream_solve_deltas: dict[str, Fraction], scope_corrupt_solve_deltas: tuple[Fraction, Fraction],
    k2_solve_deltas: dict[str, Fraction], k2_net_deltas: dict[str, Fraction],
    dispatch_checks_total: int, positive_paid_chains: int, open_loop_invariant: bool, parity_clean: bool,
    permutation_rank: int, permutation_support_size: int, orbit_size: int,
    negative_controls_clean: bool, direct_saturated: bool, namespace: str = "fixture",
) -> dict:
    """Evaluate aggregate fixture contrasts only. No verdict grants execution authority.

    The two stress entries are separate per-view rates over 48 questions each.
    Open-loop invariance identifies the interaction with full minus Masked-Links.
    """
    _fixture(namespace)
    _require(type(formalism) is str and formalism in spec.FORMALISMS, "unknown formalism")
    manifest = spec.build_comparison_manifest()
    primary = tuple(manifest["primary_comparators"])
    k2 = spec.REPRESENTATION_CONDITIONS[1:]
    ancillary = tuple(name for name in manifest["ancillary_controls"] if name not in k2)
    saturated = formalism == "M-FSM"
    failures = []

    def gate(valid, reason):
        if not valid:
            failures.append(reason)

    gate(direct_saturated is saturated, "INCONSISTENT_DIRECT_SATURATION")
    gate(type(dispatch_checks_total) is int and dispatch_checks_total == 270, "DISPATCH_CHECKS_NOT_270")
    gate(type(orbit_size) is int and orbit_size >= 32, "ORBIT_BELOW_32")
    gate(negative_controls_clean is True, "NEGATIVE_CONTROL_FAILED")

    def interaction(deltas):
        masked = deltas.get("Masked-Links")
        if "interaction" in deltas:
            gate(_exact(deltas["interaction"]) and deltas["interaction"] == masked,
                 "INCONSISTENT_INTERACTION")
        return masked

    solve, net = interaction(matched_solve_deltas), interaction(matched_net_deltas)
    direct, ablated = (matched_net_deltas.get(k) for k in ("Direct Proof-First", "Source-Ablation"))
    scalar_passed = False
    if all(map(_exact, (solve, net, direct, ablated))):
        scalar = evaluate_k3_mechanism_criteria(
            45 if type(dispatch_checks_total) is int and dispatch_checks_total == 270 else 0,
            positive_paid_chains, solve, net, direct, ablated, open_loop_invariant, parity_clean,
            permutation_rank, permutation_support_size)
        scalar_passed = scalar.passed
        failures.extend(scalar.failure_reasons)
    else:
        failures.append("MISSING_OR_INEXACT_K3_CONTRAST")
    gain = _count(solve, 192)
    gate(gain is not None and gain >= 2, "INTERACTION_BELOW_2_OF_192")

    for name in (*primary, *ancillary):
        matched = _count(matched_solve_deltas.get(name), 192)
        if saturated and name == "Direct Proof-First":
            gate(matched == 0, "SATURATED_DIRECT_SOLVE_NOT_TIED")
        else:
            floor = 1 if name in primary else (10 if name == "P000" else 6)
            gate(matched is not None and matched >= floor, f"MATCHED_SOLVE_{name}")
        utility = matched_net_deltas.get(name)
        gate(_exact(utility) and utility > 0, f"MATCHED_NET_{name}")
        gate(name in stream_solve_deltas, f"MISSING_STREAM_{name}")
    for name, delta in stream_solve_deltas.items():
        count = _count(delta, 12)
        gate(count is not None and count >= 0, f"STREAM_SOLVE_{name}")

    stress = tuple(_count(x, 48) for x in scope_corrupt_solve_deltas)
    gate(len(stress) == 2 and all(x is not None and x >= 0 for x in stress)
         and sum(stress) >= 3, "SCOPE_CORRUPT_FLOOR_OR_LOSS")
    for name in k2:
        count = _count(k2_solve_deltas.get(name), 2)
        utility = k2_net_deltas.get(name)
        parity = name == "Enlarged-From-Start"
        gate(count is not None and (count == 0 if parity else count >= 1), f"K2_SOLVE_{name}")
        gate(_exact(utility) and (parity or utility > 0), f"K2_NET_{name}")

    verdict = "FAIL" if failures else "PASS"
    scope = "JOINT_SOLVE_AND_NET"
    if saturated:
        scope = "COST_SCOPED_ONLY_DIRECT_SATURATED"
        if not failures:
            verdict = "STRUCTURALLY_UNATTAINABLE_DIRECT_SATURATED"
    return dict(verdict=verdict, claim_scope=scope, failure_reasons=tuple(dict.fromkeys(failures)),
                scalar_k3_passed=scalar_passed)


def run_q2_mutant_suite(*, namespace: str = "fixture") -> dict:
    _fixture(namespace)
    suite = generator.generate_q2_fixture_suite(master_seed="q2-offline-mutants-v2.8",
                                                formalism="M-FSM", namespace=namespace)
    group, menu, evidence = _bind_worlds(suite, suite["two_world_pairs"][0].pair_id)
    stale = group["bases"][7]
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
        _response_check({k: v[0] for k, v in rows.items()}, {k: v[1] for k, v in rows.items()})

    detect("debit_mutant", "divergent core debit", divergent_debit)
    detect("stale_map_mutant", "stale map retained", lambda: _revocation(stale, mutant="stale_map_mutant"))
    detect("discarded_selector_mutant", "selector return discarded",
           lambda: misroute("discarded_selector_mutant", "full_recursive"))
    detect("ignored_reply_mutant", "ignored paid reply", ignore)
    detect("revoked_evidence_mutant", "revoked evidence retained",
           lambda: _revocation(stale, mutant="revoked_evidence_mutant"))
    detect("masked_link_leak_mutant", "routing, extension or credit mismatch",
           lambda: misroute("masked_link_leak_mutant", "masked_recursive"))

    policy, *_ = _world_replay(group, menu, evidence, "positive")
    sealed = solvers.SealedColdDeployment(policy)
    try:
        solvers.fit_paid_replies(sealed.replay_cache(), metering.MeteredLedger())
    except solvers.ArchiveAccessViolation as error:
        reports["replay_cache_fitter_mutant"] = dict(detected=True, reason=str(error))
    _check(len(reports) == 7, "undetected replay cache fitter")
    return dict(passed=len(reports), failed=0, mutants=reports)


def estimate_q2_compute_envelope(*, namespace: str = "fixture") -> dict:
    """Single-worker upper planning allowance. No clock readings enter this estimate."""
    _fixture(namespace)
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
                lean_version="4.35.0", isolated_lean_checks=lean_checks, live_llm_spend_usd=0)
