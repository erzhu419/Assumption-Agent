"""Cycle 40 offline fixtures for the paired Q2 harness and independent invoices."""

import ast
import sys
from dataclasses import FrozenInstanceError, fields, replace
from fractions import Fraction
from hashlib import sha256
from importlib.util import resolve_name
from itertools import combinations, product
from pathlib import Path
from types import MappingProxyType

import pytest

from hegel_dual.controls.flat_exact import FlatState
from hegel_dual.core.engine import certified_map
from hegel_dual.core.schema import (
    ActionTuple, BudgetRecord, ClaimRecord, ContextRecord, CoreState, EvidenceStatus,
    ObservationRecord, VerifierReceipt, canonical_json,
)
from hegel_dual.q2 import generator, harness, metering, solvers, spec, verifiers


@pytest.fixture(scope="module", params=spec.FORMALISMS)
def suite(request):
    return generator.generate_q2_fixture_suite(master_seed="track-40-3-tests", formalism=request.param)


def test_offline_imports_and_authority():
    assert spec.OFFICIAL_SEED_EXECUTION_AUTHORIZED is False
    assert spec.OFFICIAL_MATERIALIZATION_AUTHORIZED is False
    assert spec.STUDY_RUN_AUTHORIZED is False
    permitted = {
        "hegel_dual.core.engine", "hegel_dual.core.schema", "hegel_dual.controls.flat_exact",
        "hegel_dual.policy.policies", "hegel_dual.stage0.path_pb_preregistration",
        "hegel_dual.q2.spec", "hegel_dual.q2.generator", "hegel_dual.q2.verifiers",
        "hegel_dual.q2.metering", "hegel_dual.q2.solvers",
    }
    for module in (metering, solvers, harness):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                path = resolve_name("." * node.level + (node.module or ""), module.__package__)
                if path == "hegel_dual.stage0.path_pb_preregistration":
                    assert {n.name for n in node.names} <= {
                        "adverse_tie_permutation_rank", "check_open_loop_invariance",
                        "evaluate_k3_mechanism_criteria", "compute_interaction",
                        "question_net_utility", "score_equal_base_views", "k2_binary_threshold_check",
                    }
                names = ([f"{path}.{n.name}" for n in node.names]
                         if path == "hegel_dual.q2" else [path])
            elif isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            else:
                continue
            for name in names:
                if name in permitted:
                    continue
                top = name.partition(".")[0]
                assert top in sys.stdlib_module_names
                assert top not in {"urllib", "socket", "http", "ftplib", "subprocess"}


@pytest.mark.parametrize("namespace", ["official", "preview", "fixture ", "", False, None])
def test_harness_authority_precedes_input_access(namespace):
    for func, args in (
        (harness.run_45_dispatch_checks, ({},)),
        (harness.run_two_world_and_erasure_audit, ({}, "missing")),
        (harness.run_stratified_permutation_diagnostic, ({}, pytest.fail)),
        (harness.run_negative_control_worlds_check, ({},)),
        (harness.run_post_seal_auditor_invariance, ((),)),
        (harness.run_q2_mutant_suite, ()),
        (harness.estimate_q2_compute_envelope, ()),
        (solvers.run_single_cell_fixture, ({}, "P000")),
    ):
        with pytest.raises(PermissionError):
            func(*args, namespace=namespace)
    with pytest.raises(PermissionError):
        harness.evaluate_q2_manifest_verdict(**_passing_manifest(), namespace=namespace)


@pytest.mark.parametrize("flag", [
    "OFFICIAL_SEED_EXECUTION_AUTHORIZED", "OFFICIAL_MATERIALIZATION_AUTHORIZED", "STUDY_RUN_AUTHORIZED",
])
def test_changed_authority_also_blocks_fixture_harness(monkeypatch, flag):
    monkeypatch.setattr(spec, flag, True)
    with pytest.raises(PermissionError):
        harness.estimate_q2_compute_envelope()


def test_tariff_and_caps_match_the_protocol():
    assert metering.TARIFF_VERSION == "hegel_dual.q2.tariff.v2_8"
    names = (
        "table_transition tuple_inspect literal_inspect clause_propagate conflict_analyze "
        "proof_symbol map_check dep_check index_op param_op replay_step verifier_call "
        "translation_op cache_op invalidation_op fit_op core_action_mirror failure_charge"
    ).split()
    assert isinstance(metering.PRIMITIVE_TARIFF_V2_8, MappingProxyType)
    assert metering.PRIMITIVE_TARIFF_V2_8 == dict.fromkeys(names, 1)
    assert all(type(price) is int for price in metering.PRIMITIVE_TARIFF_V2_8.values())
    assert metering.MATCHED_PANEL_CAP == 800_000 == 2 * metering.MATCHED_PREFIX_CAP
    assert metering.STREAM_PANEL_CAP == 200_000 == 2 * metering.STREAM_PREFIX_CAP
    assert metering.COLD_CLIENT_CAP == 50_000 and metering.PROOF_SYMBOL_CAP == 16_384
    assert metering.K2_TOTAL_CAP == 300_000 == 3 * metering.K2_STAGE_CAP
    assert metering.WORKER_LIMIT == 1 and metering.MEMORY_LIMIT_BYTES == 1 << 30
    assert (metering.BLOCK_WALL_CAP_S, metering.ATTEMPT_WALL_CAP_S) == (60, 10)
    record = metering.WallComplianceRecord("fit", 1, 1 << 30, 60, 10, 0.1, True)
    assert canonical_json(record) == canonical_json(replace(record, observed_wall_s=0.9))
    with pytest.raises(FrozenInstanceError):
        record.compliant = False


def _reconcile(ledger):
    report = metering.reconstruct_and_verify_invoice(
        ledger.events, cap_units=ledger.cap_units, cap_symbols=ledger.cap_symbols)
    assert report["spent_units"] == ledger.spent_units == sum(e.units for e in ledger.events)
    assert report["spent_symbols"] == ledger.spent_symbols == sum(e.proof_symbols for e in ledger.events)
    assert report["event_count"] == len(ledger.events)
    assert report["tariff_version"] == metering.TARIFF_VERSION
    assert "wall" not in canonical_json(report)


def test_parent_and_child_caps_are_atomic_and_never_refund():
    grandparent = metering.MeteredLedger(cap_units=10, cap_symbols=3)
    grandparent.charge("setup", "index_op", 5)
    parent = metering.MeteredLedger(cap_units=8, cap_symbols=5, parent=grandparent)
    child = metering.MeteredLedger(cap_units=7, cap_symbols=4, parent=parent)
    assert child.effective_remaining == 5
    child.charge("test", "proof_symbol", 3, proof_symbols=3)
    ledgers = (grandparent, parent, child)
    original = [ledger.events for ledger in ledgers]
    with pytest.raises(metering.ProofSymbolCapExceededError):
        child.charge("test", "proof_symbol", 1, proof_symbols=1)
    assert child.refused_op == "proof_symbol"
    assert [ledger.events for ledger in ledgers] == original
    assert child.can_afford("core_action_mirror", 2)
    child.charge("test", "core_action_mirror", 2)
    assert child.effective_remaining == 0 and child.remaining == 2
    assert not child.can_afford("failure_charge", 1)
    with pytest.raises(metering.SurroundingBudgetExceededError):
        child.charge("test", "failure_charge")
    assert child.refused_op == "failure_charge"
    assert [ledger.spent_units for ledger in ledgers] == [10, 5, 5]
    for ledger in ledgers:
        assert ledger.spent_symbols == 3
        _reconcile(ledger)


def test_exact_attempt_limits_and_tampered_invoice():
    ledger = metering.MeteredLedger(cap_units=50_000, cap_symbols=16_384)
    first = ledger.charge("emit", "proof_symbol", 16_384, proof_symbols=16_384)
    with pytest.raises(metering.ProofSymbolCapExceededError):
        ledger.charge("emit", "proof_symbol", proof_symbols=1)
    last = ledger.charge("check", "literal_inspect", 50_000 - first.units)
    with pytest.raises(metering.SurroundingBudgetExceededError):
        ledger.charge("check", "replay_step")
    with pytest.raises(FrozenInstanceError):
        first.units = 0
    assert ledger.events == (first, last)
    _reconcile(ledger)
    for patch in (dict(seq=1), dict(seq=False), dict(op="unknown"), dict(unit_price=2),
                  dict(unit_price=True), dict(count=True), dict(count=0), dict(count=2**63),
                  dict(units=1), dict(proof_symbols=-1), dict(proof_symbols=1),
                  dict(cumulative_units=1), dict(cumulative_symbols=0)):
        with pytest.raises(ValueError):
            metering.reconstruct_and_verify_invoice(
                (replace(first, **patch), last), cap_units=50_000, cap_symbols=16_384)
    for units, symbols in ((49_999, 16_384), (50_000, 16_383)):
        with pytest.raises(ValueError):
            metering.reconstruct_and_verify_invoice(
                ledger.events, cap_units=units, cap_symbols=symbols)


def test_charges_are_bounded_native_integers():
    ledger = metering.MeteredLedger()
    with pytest.raises(ValueError):
        ledger.charge("fee", "unknown")
    for value in (True, -1, 1.0, 2**63):
        with pytest.raises(ValueError):
            ledger.charge("fee", "proof_symbol", value)
        with pytest.raises(ValueError):
            ledger.charge("fee", "proof_symbol", proof_symbols=value)
    with pytest.raises(ValueError):
        ledger.charge("fee", "index_op", 0)
    assert ledger.events == ()


def _episode(*, kind="D2_MENU", name="menu-1", tracker=None, spent=0):
    claims = {name: ClaimRecord(name, "ctx") for name in ("source", "target")}
    contexts = {"ctx": ContextRecord("ctx", "v1")}
    versions = {"upstream": "1"}
    core = CoreState(tuple(claims.values()), tuple(contexts.values()), budget=BudgetRecord(spent),
                     external_versions=tuple(versions.items()))
    flat = FlatState(claims, contexts, budgets_tbl={"episode": spent}, versions_tbl=versions)
    return metering.CoreEpisodeGuard(kind, name, core, flat, tracker)


def _parity(guard):
    assert canonical_json(guard.core_state) == canonical_json(guard.flat_state.snapshot())
    assert guard.core_state.audit == tuple(guard.flat_state.log_tbl.values())


def test_episode_init_checks_full_wire_and_kind():
    with pytest.raises(AssertionError):
        metering.CoreEpisodeGuard("D2_MENU", "bad", CoreState(prior_offered=True), FlatState({}, {}))
    with pytest.raises(ValueError):
        _episode(kind="retry")


@pytest.mark.parametrize("fault", ["event", "state"])
def test_guard_detects_independent_flat_state_or_event_divergence(monkeypatch, fault):
    original = metering.flat_step

    def faulty(*args):
        state, event = original(*args)
        if fault == "event":
            return state, replace(event, rng_token="different")
        return replace(state, prior_offered=True), event

    monkeypatch.setattr(metering, "flat_step", faulty)
    guard = _episode()
    ledger = metering.MeteredLedger()
    with pytest.raises(AssertionError):
        guard.dispatch(ActionTuple("ATTEMPT_CANDIDATE"), lambda _: ObservationRecord(),
                       "rng", surrounding=ledger)
    assert ledger.spent_units == 2


def test_both_exact_episode_caps_are_inclusive():
    guard = _episode(spent=14)
    ledger = metering.MeteredLedger(cap_units=2)
    probe = ActionTuple("REQUEST_PROBE", probe_slot="last")
    event, called = guard.dispatch(probe, lambda a: ObservationRecord(probe_slot=a.probe_slot),
                                   "rng", surrounding=ledger)
    assert called and event.charged == ledger.spent_units == 2 and event.spent == 16
    stop, _ = guard.dispatch(ActionTuple("ABSTAIN_OR_STOP"), lambda _: ObservationRecord(),
                             "stop", surrounding=ledger)
    assert stop.charged == 0 and stop.verdict == "ABSTAIN_OR_STOP" and len(ledger.events) == 1
    _parity(guard)


@pytest.mark.parametrize("spent,remaining", [(15, 2), (0, 1), (15, 1)])
def test_denial_has_zero_evaluator_calls_replies_and_new_debits(spent, remaining):
    guard = _episode(kind="COLD_ROOT", spent=spent)
    ledger = metering.MeteredLedger(cap_units=remaining + 1)
    prior = ledger.charge("setup", "param_op")
    calls = []

    def evaluate(action):
        calls.append(action)
        return ObservationRecord(payload="must never be read")

    event, called = guard.dispatch(ActionTuple("ATTEMPT_CANDIDATE", "target"), evaluate, "rng",
                                   surrounding=ledger)
    assert called is False and calls == [] and event.observation is None
    assert guard.core_state.terminal == event.verdict == "BUDGET_EXHAUSTED"
    assert event.charged == 0 and guard.core_state.budget.spent == event.spent == spent
    assert ledger.events == (prior,)
    _parity(guard)


def test_single_extension_right_across_two_predeclared_menus():
    tracker = metering.FitTransitionTracker()
    episodes = [_episode(tracker=tracker, name=f"menu-{i}") for i in (1, 2)]
    calls = []

    def evaluate(action):
        calls.append(action)
        return ObservationRecord()

    ledger = metering.MeteredLedger()
    action = ActionTuple("EXTEND_ONCE")
    first, called = episodes[0].dispatch(action, evaluate, "rng", surrounding=ledger)
    assert called and first.charged == 4 and tracker.extension_used
    second, called = episodes[1].dispatch(action, evaluate, "rng", surrounding=ledger)
    assert not called and calls == [action] and second.verdict == "ALREADY_EXTENDED"
    assert ledger.spent_units == first.charged + second.charged
    with pytest.raises(ValueError):
        _episode(tracker=tracker, name="menu-2")
    for guard in episodes:
        _parity(guard)


@pytest.mark.parametrize("invalidate", ["revoke", "context"])
def test_live_map_tariff_and_transitive_expiry(invalidate):
    guard = _episode()
    ledger = metering.MeteredLedger()
    denial = EvidenceStatus.T_MINUS_C0
    source = VerifierReceipt("proof", "source", "v1", denial, verified=True,
                             dependencies=(("upstream", "1"),))

    def step(action, receipt, price, verdict):
        obs = ObservationRecord(receipt=receipt)
        event, called = guard.dispatch(action, lambda _: obs, "rng", surrounding=ledger)
        assert called and event.observation == obs and event.verdict == verdict
        assert event.charged == price == ledger.events[-1].units
        assert ledger.events[-1].op == "core_action_mirror"
        assert event.spent == ledger.spent_units
        _parity(guard)

    step(ActionTuple("ATTEMPT_CANDIDATE", "source"), source, 2, denial)
    witness, = guard.core_state.evidence
    reuse = ActionTuple("REUSE_WITNESS", "target", witness.evidence_id, "map")
    proof = VerifierReceipt(
        "map", "target", "v1", denial, verified=True, witness_id=witness.evidence_id,
        dependencies=((witness.evidence_id, witness.version),), direction="TARGET_IMPLIES_SOURCE",
        translation_checked=True, entailment_checked=True, neg_rechecked=True)
    step(reuse, proof, 2, denial)
    assert certified_map(guard.core_state, reuse) == proof
    step(reuse, None, 1, denial)
    if invalidate == "revoke":
        guard.revoke_dependency("upstream")
    else:
        guard.update_context("ctx", "v2")
    _parity(guard)
    assert len(guard.core_state.evidence) == 3
    assert all(e.status == EvidenceStatus.STALE for e in guard.core_state.evidence)
    assert not guard.core_state.cached_maps and certified_map(guard.core_state, reuse) is None
    step(reuse, proof, 2, "TRANSPORT_REFUSED")
    _reconcile(ledger)


def test_evaluator_failure_retains_the_precharge():
    guard = _episode()
    ledger = metering.MeteredLedger()

    def fail(_):
        assert ledger.spent_units == 2
        raise RuntimeError("failed evaluator")

    with pytest.raises(RuntimeError, match="failed evaluator"):
        guard.dispatch(ActionTuple("ATTEMPT_CANDIDATE"), fail, "rng", surrounding=ledger)
    assert ledger.spent_units == guard.core_state.budget.spent == 2
    _parity(guard)
    _reconcile(ledger)


def _check_solve_invoice(result, ledger):
    _reconcile(ledger)
    assert result["units_spent"] == ledger.spent_units
    assert result["symbols_spent"] == ledger.spent_symbols
    assert sum(e.units for e in ledger.events if e.op == "core_action_mirror") == 2
    assert sum(e.units for e in ledger.events if e.op == "proof_symbol") == ledger.spent_symbols


@pytest.mark.parametrize("bits", range(4, 9))
@pytest.mark.parametrize("sat", [False, True])
def test_direct_bfs_full_closure_and_longest_shortest_violation(bits, sat):
    n = 1 << bits
    root = spec.MFSMInstance("chain", bits, 2, (0,), (n - 1,) if sat else (),
                             tuple(((i + 1) % n,) * 4 for i in range(n)), (), "v1", "cycle")
    ledger = metering.MeteredLedger()
    result = solvers.solve_mfsm_direct_bfs(root, ledger)
    _check_solve_invoice(result, ledger)
    assert result["solved"] and result["sat"] is sat
    assert result["verdict"] == ("SAT" if sat else "UNSAT")
    assert ledger.spent_units <= (3586 if sat else 4866)
    assert ledger.spent_symbols == n <= 256
    assert {"table_transition", "replay_step", "verifier_call"} <= {e.op for e in ledger.events}
    if sat:
        assert verifiers.verify_mfsm_trace(root, *result["proof"])
        assert len(result["proof"][1]) == n - 1
    else:
        assert result["proof"] == frozenset(range(n))
        assert verifiers.verify_mfsm_invariant(root, result["proof"])


def _check_rup(root, proof):
    cnf = verifiers.reconstruct_mcfg_cnf(root)
    assert verifiers.verify_positive_rup_lrat(
        cnf["num_vars"], cnf["clauses"], proof) == (True, "OK")


def test_direct_cdcl_models_root_conflicts_and_learned_clauses():
    # The third case rules out all four assignments on a binary face, without any units.
    bans = spec.MCFGHardTable("pair", (0, 1), tuple(product(range(2), repeat=2)))
    root = spec.MCFGInstance("pair", (2,) * 4, (0,) * 4, (0, 1, 2, 3), (), (bans,), "v1", "test")
    contradiction = spec.MCFGHardTable("unit", (0,), ((0,),))
    for case in (replace(root, hard_tables=(contradiction,), request_pins=((1, 0),)),
                 replace(root, hard_tables=(contradiction,), request_pins=((0, 0),)), root):
        ledger = metering.MeteredLedger()
        result = solvers.solve_mcfg_direct_cdcl(case, ledger)
        _check_solve_invoice(result, ledger)
        assert result["solved"] and result["sat"] is verifiers.mcfg_exhaustive_oracle(case)[0]
        if result["sat"]:
            assert verifiers.verify_mcfg_assignment(case, result["proof"])
        else:
            _check_rup(case, result["proof"])
            assert any(e.op == "conflict_analyze" for e in ledger.events)
    assert len(result["proof"]) > 1
    tiny = metering.MeteredLedger(cap_symbols=1)
    result = solvers.solve_mcfg_direct_cdcl(root, tiny)
    assert not result["solved"] and result["verdict"] == "BUDGET_EXHAUSTED"
    assert tiny.refused_op == "proof_symbol" and tiny.spent_units > 2
    _check_solve_invoice(result, tiny)


def test_certified_transport_and_failed_version_checks(suite):
    proposal = suite["pair_evidence"][suite["two_world_pairs"][0].pair_id]["transport"]
    ledger = metering.MeteredLedger()
    result = solvers.solve_with_certified_transport(proposal, ledger)
    _check_solve_invoice(result, ledger)
    assert result["solved"] and result["verdict"] == "UNSAT"
    assert {"map_check", "dep_check", "verifier_call", "replay_step"} <= {e.op for e in ledger.events}
    if suite["formalism"] == "M-FSM":
        assert verifiers.verify_mfsm_invariant(proposal["target"], result["proof"])
    else:
        _check_rup(proposal["target"], result["proof"])
    for patch in (dict(expected_source_version="v2"), dict(map_depends_on_answer=True)):
        ledger = metering.MeteredLedger()
        rejected = solvers.solve_with_certified_transport(dict(proposal, **patch), ledger)
        assert not rejected["solved"] and rejected["verdict"] == "TRANSPORT_REFUSED"
        assert ledger.spent_units > 2
        _check_solve_invoice(rejected, ledger)


def test_hard_cfg_direct_exhaustion_and_same_original_cnf_transport():
    hard = generator.generate_q2_fixture_suite(
        master_seed="track-40-3-tests", formalism="M-CFG")["hard_fixture"]
    root = hard["target"]
    direct = metering.MeteredLedger()
    miss = solvers.solve_mcfg_direct_cdcl(root, direct)
    assert not miss["solved"] and miss["verdict"] == "BUDGET_EXHAUSTED"
    assert direct.spent_units == 50_000 and direct.refused_op
    assert direct.spent_symbols == 230
    assert {"translation_op", "literal_inspect", "clause_propagate", "conflict_analyze"} <= {
        e.op for e in direct.events}
    _check_solve_invoice(miss, direct)
    oversized = metering.MeteredLedger(cap_units=100_000, cap_symbols=32_768)
    capped = solvers.solve_mcfg_direct_cdcl(root, oversized)
    assert capped == miss and oversized.spent_units == 50_000

    ledger = metering.MeteredLedger()
    result = solvers.solve_with_certified_transport(hard, ledger)
    assert result["solved"] and result["sat"] is False and result["verdict"] == "UNSAT"
    assert result["proof"] == hard["target_lrat_steps"]
    _check_rup(root, result["proof"])
    _check_rup(hard["source"], hard["source_lrat_steps"])
    assert ledger.spent_units < 20_000 and ledger.spent_symbols == hard["proof_symbols"] < 1_000
    _check_solve_invoice(result, ledger)
    totals = {op: sum(e.units for e in ledger.events if e.op == op)
              for op in metering.PRIMITIVE_TARIFF_V2_8}
    assert totals["tuple_inspect"] and totals["map_check"] and totals["dep_check"]
    assert totals["literal_inspect"] >= hard["indexed_proof_replay_units"] - hard["proof_symbols"]
    assert totals["translation_op"] >= sum(
        1 + len(c) for case in (hard["source"], root)
        for c in verifiers.reconstruct_mcfg_cnf(case)["clauses"])
    assert (totals["translation_op"], ledger.spent_units, ledger.spent_symbols) == (15_796, 18_869, 232)
    for bad in (dict(source_lrat_steps=()), dict(target_lrat_steps=hard["source_lrat_steps"]),
                dict(target=replace(root, hard_tables=root.hard_tables[:-1]))):
        rejected = solvers.solve_with_certified_transport(dict(hard, **bad), metering.MeteredLedger())
        assert not rejected["solved"]


def test_cold_projection_is_a_sealed_parameter_copy():
    payload = dict(policy_id="P000", prior_mode="Aligned", representation_mode="Paid-Enlarged",
                   use_derived_coordinate=True, routing_weight=Fraction(3, 4), background_version="v1")
    cold = solvers.project_cold_policy(payload)
    assert set(cold.__slots__) == {f.name for f in fields(cold)} == set(payload)
    payload["routing_weight"] = Fraction(0)
    assert cold.routing_weight == Fraction(3, 4)
    with pytest.raises(FrozenInstanceError):
        cold.use_derived_coordinate = False
    for key in ("archive", "training_archives", "client_id", "proof", "receipts", "cache",
                "replay_cache", "solver_state", "routing_weight"):
        with pytest.raises(ValueError):
            solvers.project_cold_policy({**payload, key: {"raw": "leak"}})
    deployment = solvers.SealedColdDeployment(cold)
    for access in (deployment.query_archive, deployment.replay_cache):
        with pytest.raises(solvers.ArchiveAccessViolation):
            access()


def test_all_primary_and_ancillary_controls_replay_paid_data(suite):
    group = suite["groups"][0]
    manifest = spec.build_comparison_manifest()
    labels = {**manifest["primary_comparators"], **manifest["ancillary_controls"]}
    full = solvers.run_single_cell_fixture(group, "Paid-Descendant")
    reports = {}
    for label, arm in labels.items():
        report = solvers.run_single_cell_fixture(group, label)
        assert set(manifest["arms"][arm]["expected_output_keys"]) <= set(report)
        assert type(report["solve_rate"]) is type(report["net_utility"]) is Fraction
        assert isinstance(report["deployment"], solvers.ProjectedColdPolicy)
        assert len(report["outcomes"]) == 8 and len(report["invoices"]) == 9
        for i, invoice in enumerate(report["invoices"]):
            cap = metering.COLD_CLIENT_CAP if i else metering.MATCHED_PREFIX_CAP
            totals = metering.reconstruct_and_verify_invoice(
                invoice["events"], cap_units=cap, cap_symbols=metering.PROOF_SYMBOL_CAP if i else cap)
            assert invoice == dict(totals, events=invoice["events"])
        for outcome, base in zip(report["outcomes"], group["bases"], strict=True):
            if outcome["solved"]:
                assert outcome["sat"] is base["truth"][0]
        assert report["solve_rate"] == Fraction(sum(o["solved"] for o in report["outcomes"]), 8)
        cost = sum(i["spent_units"] for i in report["invoices"])
        assert report["net_utility"] == report["solve_rate"] - Fraction(cost, metering.MATCHED_PANEL_CAP)
        reports[label] = report
    assert len(reports) == 15
    assert reports["Direct Proof-First"]["invoices"][0]["spent_units"] == 0
    ablated = reports["Source-Ablation"]
    assert ablated["queries"] != full["queries"]
    assert all(kind == "routine" for _, kind, _ in ablated["paid_pool"])
    assert ablated["deployment"].use_derived_coordinate is False
    assert reports["Withheld-Prior"]["deployment"].prior_mode == "Withheld"
    assert reports["Permuted-Prior"]["deployment"].prior_mode == "Permuted"
    for label in ("Fixed-Old", "Failed-Sham", "Enlarged-From-Start"):
        assert reports[label]["deployment"].representation_mode == label
    assert reports["Failed-Sham"]["acquisition_bill"] > reports["Fixed-Old"]["acquisition_bill"]
    assert reports["Failed-Sham"]["deployment"].use_derived_coordinate is False
    assert reports["Enlarged-From-Start"]["acquisition_bill"] < full["acquisition_bill"]
    assert canonical_json(reports["Open-Loop"]) == canonical_json(
        solvers.run_single_cell_fixture(group, "Open-Loop", z=0))
    refit = reports["Same-Pool Refit"]
    assert refit["fit_count"] == 1 and refit["paid_pool"] == full["paid_pool"]
    assert refit["acquisition_bill"] == full["acquisition_bill"]
    ordered = (*full["paid_pool"], *full["paid_pool"][:2])
    refit = solvers.run_single_cell_fixture(group, "Same-Pool Refit", paid_pool=ordered,
                                            acquisition_bill=full["acquisition_bill"] + 4)
    assert refit["fit_count"] == 1 and refit["paid_pool"] == ordered
    assert refit["acquisition_bill"] == full["acquisition_bill"] + 4
    interleaved = ordered[:2] + ordered[:2] + full["paid_pool"][2:]
    repeated = solvers.run_single_cell_fixture(group, "Same-Pool Refit", paid_pool=interleaved,
                                               acquisition_bill=refit["acquisition_bill"])
    assert repeated["paid_pool"] == interleaved and repeated["fit_count"] == 1
    assert repeated["invoices"][0]["events"] != refit["invoices"][0]["events"]
    for pool, bill in ((ordered[::-1], refit["acquisition_bill"]), (ordered, full["acquisition_bill"])):
        with pytest.raises(ValueError):
            solvers.run_single_cell_fixture(group, "Same-Pool Refit", paid_pool=pool, acquisition_bill=bill)


def test_all_270_dispatches_match_real_tapes_and_invoices(suite):
    links = ("present", "absent", "stale", "wrong_scope", "invalid_shuffled")
    histories = ("qualifying_d1", "nonqualifying_d1", "failed_transition")
    modes = ("full_recursive", "independent_flat_exact", "masked_recursive")
    total = 0
    for group in suite["groups"]:
        report = harness.run_45_dispatch_checks(group)
        assert report["passed"] == len(report["checks"]) == 45 and report["failed"] == 0
        cases = {(r["link_state"], r["d1_history"], r["mode"]): r for r in report["checks"]}
        assert set(cases) == set(product(links, histories, modes))
        total += len(cases)
        menu = group["d2_menus"][group["query_index"]]
        for (link, history, mode), case in cases.items():
            assert case["false_hard_credit"] == 0
            assert case["invoice"] == metering.reconstruct_and_verify_invoice(
                case["events"], cap_units=metering.MATCHED_PREFIX_CAP,
                cap_symbols=metering.PROOF_SYMBOL_CAP)
            assert sum(e.charged for e in case["trace"]) == sum(
                e.units for e in case["events"] if e.op == "core_action_mirror")
            if link not in ("present", "absent"):
                assert not case["extended"] and not case["trace"]
                assert case["evaluator_calls"] == case["replies"] == 0
                continue
            derived = link == "present" and history == "qualifying_d1" and mode != "masked_recursive"
            slot = menu["alternatives"][int(derived)]
            event = case["trace"][-1]
            assert case["routing"] == slot["kind"] and case["extended"] is derived
            assert event.action.op == "REQUEST_PROBE" and event.action.probe_slot == slot["slot_id"]
            assert event.observation.payload == slot["reply"] and event.charged == 2
            assert case["evaluator_calls"] == len(case["trace"]) == 1 + int(derived)
            assert case["replies"] == 1
        for link, history in product(links, histories):
            full, flat = (cases[link, history, mode] for mode in modes[:2])
            assert canonical_json(dict(full, mode="paired")) == canonical_json(dict(flat, mode="paired"))
            masked = cases[link, history, "masked_recursive"]
            if link == "present":
                absent = cases["absent", history, "masked_recursive"]
                assert canonical_json(dict(masked, link_state="absent")) == canonical_json(absent)
    assert total == 270


def test_unverified_transition_cannot_purchase_a_probe(suite, monkeypatch):
    group = suite["groups"][0]
    menus = list(group["d2_menus"])
    i = group["query_index"]
    menu = menus[i]
    # Preserve the positive reply on the tape, but invalidate the proposed map.
    transport = menu["transport"]
    if suite["formalism"] == "M-FSM":
        invalid = dict(transport, state_map=(0,) * len(transport["state_map"]))
    else:
        invalid = dict(transport, target_lrat_steps=())
    menus[i] = dict(menu, transport=invalid)

    def forbidden(*args, **kwargs):
        pytest.fail("a probe was dispatched on invalid evidence")

    monkeypatch.setattr(metering.CoreEpisodeGuard, "dispatch", forbidden)
    with pytest.raises(ValueError):
        harness.run_45_dispatch_checks(dict(group, d2_menus=tuple(menus)))


def test_contrary_worlds_and_same_world_paid_erasure(suite):
    assert tuple(p.fold_id for p in suite["two_world_pairs"]) == (1, 4)
    for pair in suite["two_world_pairs"]:
        report = harness.run_two_world_and_erasure_audit(suite, pair.pair_id)
        for flag in ("prefix_identical", "replay_verified", "link_dependence_verified",
                     "numeric_response_dependence_verified", "downstream_effect_verified",
                     "erasure_invoice_preserved"):
            assert report[flag] is True
        assert report["checkpoints"]["positive"] != report["checkpoints"]["negative"]
        assert report["hard_evidence_writes"] == 0 and report["matched_net_gain"] > 0
        for side, value in (("positive", "PRESERVED"), ("negative", "COUNTEREXAMPLE")):
            event = report["traces"][side][-1]
            assert event.observation.payload == value and event.observation.receipt is None
            assert event.evidence_id is None
        assert report["traces"]["positive"] == report["traces"]["erased"]
        scores = report["score_vectors"]
        assert scores["positive"] != scores["negative"] and scores["positive"] != scores["erased"]
        assert report["invoices"]["positive"] == report["invoices"]["erased"]


def test_world_audit_rejects_leakage_misbinding_and_forged_proofs(suite):
    pair, other = suite["two_world_pairs"]
    evidence = suite["pair_evidence"][pair.pair_id]
    positive, negative = (evidence[k + "_receipt"] for k in ("positive", "negative"))
    forged = replace(pair, world_negative_id=other.world_negative_id)
    swapped = dict(evidence, negative_receipt=dict(negative, world_id=forged.world_negative_id))
    with pytest.raises(ValueError):
        harness.run_two_world_and_erasure_audit(
            dict(suite, two_world_pairs=(forged, other),
                 pair_evidence={**suite["pair_evidence"], pair.pair_id: swapped}), pair.pair_id)
    for patch in (dict(negative_prefix=evidence["negative_prefix"] + b" "),
                  dict(positive_receipt=dict(positive, world_id=pair.world_negative_id)),
                  dict(negative_receipt=suite["pair_evidence"][other.pair_id]["negative_receipt"]),
                  dict(negative_receipt=dict(negative, target_digest=positive["target_digest"])),
                  dict(positive_receipt=dict(positive, proof=())),
                  dict(negative_receipt=dict(negative, proof=())),
                  dict(negative_receipt=dict(negative, proof=(-1,) * len(negative["proof"])
                                             if suite["formalism"] == "M-CFG" else (0, ()))),
                  dict(eval_roots=evidence["eval_roots"][::-1])):
        altered = {**suite["pair_evidence"], pair.pair_id: dict(evidence, **patch)}
        with pytest.raises(ValueError):
            harness.run_two_world_and_erasure_audit(dict(suite, pair_evidence=altered), pair.pair_id)


def test_precommitted_joint_permutations_retain_identity_repeats_and_ties(suite):
    strata = suite["strata"]
    observed = {s.fold_id: s.linked_menu_ids for s in strata}
    orbit = tuple(product(*(combinations(s.menu_ids, 2) for s in strata)))
    tapes = [suite["groups"][fold - 1]["permutation_seeds"] for fold in (1, 4)]
    # These fixture draws all fall in the complete equiprobable buckets.
    numbers = [int.from_bytes(sha256(bytes.fromhex(a + b)).digest(), "big")
               for a, b in zip(*tapes, strict=True)]
    assert len(orbit) == 100 and max(numbers) < (2**256 // 100) * 100
    expected = [dict(zip((1, 4), orbit[n % 100])) for n in numbers]
    seen = []

    def aligned(assignment):
        seen.append(assignment)
        return Fraction(sum(len(set(rows).intersection(observed[fold]))
                            for fold, rows in assignment.items()), 4)

    audit = harness.run_stratified_permutation_diagnostic(suite, aligned)
    assert seen == [observed, *expected] and len(audit["permuted_stats"]) == 99
    assert len(set(n % 100 for n in numbers)) < 99
    assert audit["orbit_size"] == 100 and audit["guaranteed_tie_mass"] == Fraction(1, 100)
    assert audit["effective_movement"] == {1: 10, 4: 10}
    assert audit["identity_draw_count"] == expected.count(observed)
    if suite["formalism"] == "M-CFG":
        assert audit["identity_draw_count"] == 2
    assert audit["observed"] == 1 and audit["rank"] == 1 + expected.count(observed) <= 5
    assert audit["support_size"] == len({audit["observed"], *audit["permuted_stats"]})
    assert audit["descriptive_p"] == Fraction(audit["rank"], 100)
    assert audit["open_loop_invariant"] and audit["passed"]

    def null(assignment):
        # Independent synthetic payoffs, fixed by menu key before any routing decisions.
        return Fraction(sum(int(key[0], 16) for ids in assignment.values() for key in ids), 60)

    unrelated = harness.run_stratified_permutation_diagnostic(suite, null)
    assert unrelated["rank"] == 1 + sum(null(draw) >= null(observed) for draw in expected) > 5
    assert unrelated["support_size"] > 1 and not unrelated["passed"]
    tied = harness.run_stratified_permutation_diagnostic(suite, lambda _: Fraction(0))
    assert tied["rank"] == 100 and tied["support_size"] == 1 and not tied["passed"]
    assert tied["open_loop_invariant"] and tied["descriptive_p"] == 1
    with pytest.raises(ValueError):
        harness.run_stratified_permutation_diagnostic(dict(suite, strata=strata[:1]), pytest.fail)
    original, *others = suite["groups"]
    changed = dict(original, permutation_seeds=original["permutation_seeds"][::-1])
    with pytest.raises(ValueError):
        harness.run_stratified_permutation_diagnostic(
            dict(suite, groups=(changed, *others)), pytest.fail)


def test_all_control_worlds(suite):
    result = harness.run_negative_control_worlds_check(suite)
    assert result["passed"] == 5 and result["failed"] == 0
    assert result["worlds"] == dict.fromkeys(spec.CONTROL_WORLD_ROLES[3:], True)
    assert result["groups"] == (result["worlds"],) * 6
    group, *others = suite["groups"]
    corrupt, trap = group["bases"][5:7]
    certificate = corrupt["corrupt_certificate"]
    for index, altered_base in (
        (5, dict(corrupt, corrupt_certificate=dict(certificate, claimed=certificate["actual"]))),
        (6, dict(trap, control=dict(trap["control"], map_depends_on_answer=False))),
    ):
        bases = list(group["bases"])
        bases[index] = altered_base
        altered = dict(suite, groups=(dict(group, bases=tuple(bases)), *others))
        audit = harness.run_negative_control_worlds_check(altered)
        assert audit["failed"] == 1 and audit["worlds"][altered_base["role"]] is False


def test_auditor_decisions_cannot_change_sealed_trace():
    guard = _episode()
    for slot in ("first", "second", "third"):
        guard.dispatch(ActionTuple("REQUEST_PROBE", probe_slot=slot),
                       lambda a: ObservationRecord(probe_slot=a.probe_slot), slot)
    trace = guard.core_state.audit
    sealed = canonical_json(trace).encode()
    report = harness.run_post_seal_auditor_invariance(trace)
    assert report["phase2_trace_sealed"] and report["invariant"]
    assert set(report["adjudications"]) == {"all_accept", "all_reject", "mixed"}
    assert report["adjudications"]["all_accept"] == (True,) * len(trace)
    assert report["adjudications"]["all_reject"] == (False,) * len(trace)
    assert set(report["adjudications"]["mixed"]) == {True, False}
    assert canonical_json(trace).encode() == sealed
    assert report["online_sha256"] == sha256(sealed).hexdigest()


def test_every_independent_mutant_is_detected():
    result = harness.run_q2_mutant_suite()
    assert result["passed"] == 7 and result["failed"] == 0
    assert set(result["mutants"]) == {
        "debit_mutant", "stale_map_mutant", "discarded_selector_mutant", "ignored_reply_mutant",
        "revoked_evidence_mutant", "masked_link_leak_mutant", "replay_cache_fitter_mutant",
    }
    assert all(m["detected"] is True for m in result["mutants"].values())


def test_deterministic_compute_envelope():
    report = harness.estimate_q2_compute_envelope()
    assert report == harness.estimate_q2_compute_envelope()
    assert report["total_cell_views"] == 2 * 6 * (48 + 25) * 4 == 3504
    assert report["worker_count"] == 1 and report["memory_limit_bytes"] <= 1 << 30
    assert report["permutations_per_formalism"] == 99
    assert report["dispatch_checks_per_formalism"] == 270
    assert report["lean_version"] == "4.35.0" and report["live_llm_spend_usd"] == 0
    assert report["isolated_lean_checks"] > 0
    assert report["cpu_seconds"] >= report["total_cell_views"] * metering.BLOCK_WALL_CAP_S


PRIMARY = tuple(spec.build_comparison_manifest()["primary_comparators"])
ANCILLARY = ("P000", "Open-Loop", "Batch", "Masked-Links", "Positive-Only")


def _passing_manifest():
    matched = dict.fromkeys(PRIMARY, Fraction(1, 192))
    matched.update(dict.fromkeys(ANCILLARY, Fraction(6, 192)))
    matched["P000"] = Fraction(10, 192)
    k2 = {"Fixed-Old": Fraction(1, 2), "Failed-Sham": Fraction(1, 2),
          "Enlarged-From-Start": Fraction(0)}
    return dict(
        formalism="M-CFG", matched_solve_deltas=matched,
        matched_net_deltas=dict.fromkeys(matched, Fraction(1, 1_000_000)),
        stream_solve_deltas=dict.fromkeys(matched, Fraction(0)),
        scope_corrupt_solve_deltas=(Fraction(1, 48), Fraction(2, 48)),
        k2_solve_deltas=k2, k2_net_deltas=k2.copy(),
        dispatch_checks_total=270, positive_paid_chains=2, open_loop_invariant=True,
        parity_clean=True, permutation_rank=5, permutation_support_size=2, orbit_size=32,
        negative_controls_clean=True, direct_saturated=False,
    )


def _expect_manifest_failure(inputs):
    result = harness.evaluate_q2_manifest_verdict(**inputs)
    assert result["verdict"] == "FAIL" and result["failure_reasons"]
    return result


def test_integer_floors_and_scalar_cannot_override_manifest():
    inputs = _passing_manifest()
    result = harness.evaluate_q2_manifest_verdict(**inputs)
    assert result["verdict"] == "PASS" and result["failure_reasons"] == ()
    assert result["scalar_k3_passed"] is True
    for count in (1, 2, 5):
        inputs["matched_solve_deltas"]["Masked-Links"] = Fraction(count, 192)
        failure = _expect_manifest_failure(inputs)
        assert failure["scalar_k3_passed"] is (count >= 2)
    for scope, corrupt in ((1, 1), (4, -1), (-1, 4)):
        inputs = _passing_manifest()
        inputs["scope_corrupt_solve_deltas"] = (Fraction(scope, 48), Fraction(corrupt, 48))
        assert _expect_manifest_failure(inputs)["scalar_k3_passed"]
    inputs = _passing_manifest()
    inputs["stream_solve_deltas"]["P000"] = Fraction(-1, 12)
    assert _expect_manifest_failure(inputs)["scalar_k3_passed"]


def test_omitted_arms_and_fractional_clients_cannot_clear_the_gate():
    for field in ("matched_solve_deltas", "matched_net_deltas", "stream_solve_deltas"):
        inputs = _passing_manifest()
        del inputs[field]["Same-Pool Refit"]
        assert _expect_manifest_failure(inputs)["scalar_k3_passed"]
    for field, arm, value in (
        ("matched_solve_deltas", "Direct Proof-First", Fraction(1, 100)),
        ("stream_solve_deltas", "P000", Fraction(1, 13)),
        ("k2_solve_deltas", "Fixed-Old", Fraction(3, 4)),
        ("matched_net_deltas", "Local-Only", True),
    ):
        inputs = _passing_manifest()
        inputs[field][arm] = value
        assert _expect_manifest_failure(inputs)["scalar_k3_passed"]


@pytest.mark.parametrize("label", (*PRIMARY, *ANCILLARY))
def test_each_matched_solve_and_net_contrast_is_required(label):
    inputs = _passing_manifest()
    inputs["matched_solve_deltas"][label] -= Fraction(1, 192)
    _expect_manifest_failure(inputs)
    inputs = _passing_manifest()
    inputs["matched_net_deltas"][label] = Fraction(0)
    _expect_manifest_failure(inputs)


def test_k2_two_binary_first_use_thresholds():
    for comparator in ("Fixed-Old", "Failed-Sham"):
        for field in ("k2_solve_deltas", "k2_net_deltas"):
            inputs = _passing_manifest()
            inputs[field][comparator] = Fraction(0)
            assert _expect_manifest_failure(inputs)["scalar_k3_passed"]
    for delta in (-1, 1):
        inputs = _passing_manifest()
        inputs["k2_solve_deltas"]["Enlarged-From-Start"] = Fraction(delta, 2)
        assert _expect_manifest_failure(inputs)["scalar_k3_passed"]


@pytest.mark.parametrize("change", [
    dict(dispatch_checks_total=269), dict(dispatch_checks_total=271), dict(positive_paid_chains=1),
    dict(open_loop_invariant=False), dict(parity_clean=False), dict(orbit_size=31),
    dict(permutation_rank=0), dict(permutation_rank=6), dict(permutation_support_size=1),
    dict(permutation_support_size=101), dict(negative_controls_clean=False),
])
def test_every_engineering_gate_blocks_a_manifest_pass(change):
    _expect_manifest_failure(dict(_passing_manifest(), **change))


def test_fsm_saturation_forbids_joint_solve_claim():
    inputs = dict(_passing_manifest(), formalism="M-FSM", direct_saturated=True)
    inputs["matched_solve_deltas"]["Direct Proof-First"] = Fraction(0)
    result = harness.evaluate_q2_manifest_verdict(**inputs)
    assert result["claim_scope"] == "COST_SCOPED_ONLY_DIRECT_SATURATED"
    assert result["verdict"] == "STRUCTURALLY_UNATTAINABLE_DIRECT_SATURATED"
    assert result["scalar_k3_passed"]
