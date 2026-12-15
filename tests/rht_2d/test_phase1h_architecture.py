"""Comparable transfers, public synthesis evidence and prospective bridge checks."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rht_2d import RHT2DEngine
from rht_2d.contracts import canonical_json
from rht_2d.economics import CostAwareController
from rht_2d.engine import _Window
from rht_2d.llm import (
    CodexCLIProposer, PromptTooLarge, ScriptedProposer, _compact_bundle, _PROMPT_BYTES, _RETRY_INSTRUCTION,
)
from rht_2d.runner import ARENAS, run_multi_seed_suite
from test_p0_clear_batch001 import Bundle, set_stream
from test_phase1e_a_proof_and_credit import _Inquiry, _hidden_sets
from test_phase1e_b_shadow_and_cost import _ProbeThenPassive, _REPEAT, _only_shadow_record, _transaction


_SEEDS = (101, 102, 103, 104)
_ORDERED, = (name for name, cls in ARENAS.items() if cls([]).semantics().ordered)


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("bounds", [
    {"min": 0, "max": 2}, [1, 2], [], [[[], 0]], [[[], 2, 1]], [[None, 0, 1]],
    [[[], 0, 1], [[], False, 2]], [[[], 0, "1"]], [[[], 0, 10**400]],
])
def test_malformed_bounds_skip_arbitration_and_preserve_normal_decisions(complete, bounds):
    features = dict(complete=complete, bounds=bounds)
    proposer = Bundle(predicate_code=f"def extract_features(p): return {features!r}")
    engine = RHT2DEngine(set_stream(1), "vertical_only", proposer)
    row = engine.run_episode("0")
    assert row["optimal"] and "pre_regret" not in row and row["rho_bound"] is None
    assert any(r["kind"] == "probe" and r["passed"] for r in row["receipts"]) == (not complete)


@pytest.mark.parametrize("complete", [False, True])
def test_nonfinite_bounds_are_ignored_before_arbitration(complete):
    proposer = Bundle(predicate_code=f"def extract_features(p): return {{'complete': {complete}}}")
    engine = RHT2DEngine(set_stream(1), "vertical_only", proposer)
    probe = engine._probe

    def check_bounds(w):
        # Nonfinite values cannot cross the sandbox's JSON boundary.
        with patch.dict(w.features, bounds=[[[], 0, float("nan")]]):
            assert not engine._interval_decision(w, w.budget)
            with patch.object(engine, "_run_experiment", return_value=(None, None)) as experiment:
                probe(w)
            assert experiment.called == (not complete)

    with patch.object(engine, "_probe", side_effect=check_bounds) as guarded:
        row = engine.run_episode("0")
    guarded.assert_called_once()
    assert row["optimal"] and "pre_regret" not in row and row["rho_bound"] is None


@pytest.mark.parametrize("complete", [False, True])
def test_valid_bounds_certify_only_complete_decisions(complete):
    proposer = Bundle(predicate_code=f"""def extract_features(p):
    actions = p["available_actions"]
    return {{"complete": {complete}, "bounds": [[actions[2:], 0, 1.5], [actions[:2], 2, 2]]}}""")
    engine = RHT2DEngine(set_stream(1), "vertical_only", proposer)
    row = engine.run_episode("0")
    assert row["optimal"] and row["pre_regret"] == 0
    assert row["rho_bound"] == (0 if complete else None)
    assert engine._cases[-1].probes.get("identified") == (row["actions"] if complete else None)
    assert any(r["kind"] == "probe" for r in row["receipts"]) == (not complete)


def test_transfer_context_precedence_and_public_scale_isolation():
    view = SimpleNamespace(available_actions=range(3), action_budget=3)
    w = SimpleNamespace(view=view, opening=True, row={"control_eligible": True},
                        semantics=SimpleNamespace(passive_coverage=lambda *_: True))
    context = RHT2DEngine._transfer_context
    assert context(w) == ("opening", 3, 3)
    w.opening = False
    assert context(w) == ("control", 3, 3)
    w.row["control_eligible"] = False
    assert context(w) == ("visible", 3, 3)
    w.semantics.passive_coverage = lambda *_: False
    small = context(w)
    assert small == ("hidden", 3, 3)
    view.available_actions = range(5)
    assert context(w) == ("hidden", 5, 3)
    view.action_budget = 5
    large = context(w)
    assert large == ("hidden", 5, 5)

    controller = CostAwareController()
    controller.record_local(context=small, utility=1, cost=0.01)
    controller.record_build("method", 1)
    for _ in range(3):
        controller.record_transfer("method", context=large, utility=1, cost=0.5)
        assert controller.diagonal_gate("method", context=large) == "allow_explore"
    assert controller.lifecycle_value("method") == -1
    # A genuine matched comparison restores the lifecycle floor across contexts.
    controller.record_transfer("method", context=small, utility=1, cost=0.01)
    assert controller.diagonal_gate("method", context=large) == "demote_expensive"


@pytest.mark.parametrize("success,cost,risk", [(False, 0.1, 0), (True, 1, 0), (True, 0.75, 0.25)])
def test_unmatched_transfer_requires_positive_payoff_and_no_local_failures(success, cost, risk):
    controller = CostAwareController()
    controller.record_transfer("method", utility=1, cost=cost, success=success)
    assert controller.diagonal_gate("method", shift_risk=risk) == "allow_explore"
    controller.record_transfer("method", utility=1, cost=cost)
    assert controller.diagonal_gate("method", shift_risk=risk) == "demote_expensive"
    for _ in range(2):
        controller.record_transfer("method", context="other", utility=1, cost=0.1)
    assert controller.diagonal_gate("method", context="other") == "allow_explore"


def test_scripted_full_preserves_default_return_and_saves_one_call_on_ordered_streams():
    def run(**kwargs):
        return run_multi_seed_suite(("full",), _SEEDS, ScriptedProposer, None, **kwargs)

    assert run()["aggregate"]["arms"]["full"]["G_tau"]["mean"] == pytest.approx(53.1025)
    result = run(arena_name=_ORDERED)
    metrics = result["aggregate"]["arms"]["full"]
    assert metrics["G_tau"]["mean"] == pytest.approx(13.385 + 0.20)
    assert metrics["llm_calls"]["mean"] == 4
    assert metrics["probe_cost"]["mean"] == pytest.approx(2.615)
    assert metrics["utility"]["mean"] == 17
    for report in result["per_seed"].values():
        gates = {r["diagonal_gate_decision"] for r in report["arms"]["full"]["episodes"]}
        assert "allow_explore" in gates and "demote_expensive" not in gates


def _covered_stream(proposer):
    """Keep one public action vocabulary with full passive coverage across drift."""
    arena = ARENAS[_ORDERED].build_standard_stream(_SEEDS[0])
    engine = RHT2DEngine(arena, "full_no_diag", proposer)
    views = arena.stream_summary().public_views
    ids = [v.episode_id for v in views if v.available_actions == views[0].available_actions
           and engine.semantics.passive_coverage(v, {})]
    return engine, (engine.run_episode(eid) for eid in ids)


@pytest.mark.parametrize("kind", ["representation_refinement", "conservative_lift"])
def test_revision_shares_only_committed_public_successes_newest_first(kind):
    proposer = _ProbeThenPassive(defer=1) if kind == "representation_refinement" else ScriptedProposer()
    engine, rows = _covered_stream(proposer)
    with patch.object(proposer, "propose_horizontal_revision", wraps=proposer.propose_horizontal_revision) as call:
        current = next(row for row in rows if row["revision"])
    assert current["revision"]["kind"] == kind
    bundle, = call.call_args.args
    history = engine._cases[:-1]
    assert bundle["prior_passed_count"] == len(history) == 2
    expected = []
    for case in reversed(history):
        public = asdict(case.view)
        expected.append(dict(
            public={k: public[k] for k in ("context", "coarse_features", "raw_passive_log", "action_budget")}
                   | {"available_actions": list(case.view.available_actions)},
            chosen_actions=list(case.production.output["chosen_actions"]), utility=case.production.utility,
        ))
    assert bundle["prior_solved_cases"] == expected
    last = history[-1]
    excluded = [replace(last, production=replace(last.production, **change))
                for change in (dict(kind="replay"), dict(passed=False))]
    projected = engine._prior_solved_cases(history + excluded)
    assert projected == expected
    for field in ("raw_passive_log", "coarse_features", "context"):
        projected[0]["public"][field].clear()
        assert getattr(last.view, field) == expected[0]["public"][field]


@pytest.mark.parametrize("wire", [False, True])
def test_compaction_skips_indivisible_oversized_records_before_other_evidence(wire):
    def size(value):
        return len((canonical_json(value) if wire else json.dumps(value)).encode())

    cases = [dict(public={"raw_passive_log": {"events": [label] * length}},
                  chosen_actions=list(range(15)), utility=1)
             for label, length in (("新", 20), ("大", 2000), ("中", 20), ("古", 20))]
    current = dict(public={"raw_passive_log": {"events": list(range(50))}},
                   programs={"solver_code": "source" * 100}, archive=[{"record": 1}],
                   features={"events": list(range(30))}, observations=[{"actions": ["測"]}],
                   prior_observations=[{"value": 2}], prior_failed_revisions=[{"error": 3}],
                   prior_passed_count=len(cases))
    bundle = dict(current, prior_solved_cases=cases)
    original = deepcopy(bundle)
    expected = dict(current, prompt_truncated=True, prior_solved_cases=[cases[0], cases[2]])
    assert _compact_bundle(bundle, size(expected), wire=wire) == expected
    assert _compact_bundle(bundle, size(current), wire=wire) == current
    assert bundle == original


@pytest.mark.parametrize("wire", [False, True])
def test_duplicate_solver_is_removed_before_executable_source_or_public_log(wire):
    source = "def solve(p, f, r): return []\n" * 100
    bundle = dict(programs={"solver_code": source}, failed_code=source,
                  public={"raw_passive_log": {"events": list(range(100))}})
    compact = _compact_bundle(bundle, 4000, wire=wire)
    assert "failed_code" not in compact
    assert compact["programs"] == bundle["programs"] and compact["public"] == bundle["public"]


def test_paid_retry_preserves_current_log_before_fitting_duplicate_evidence_and_diagnostics():
    trials = [dict(actions=["測" * 100] * 3, utility=1)] * 5
    current = dict(public={"raw_passive_log": {"events": list(range(100))}},
                   arena_contract={"ordered": True}, prior_observations=trials)
    bundle = dict(current, probe_error="retry", observations={"observations": trials},
                  features={"details": "測" * 3000}, prior_solved_cases=[{"utility": 1}])
    wire = _compact_bundle(bundle, 6500, wire=True)
    assert len(canonical_json(wire).encode()) <= 6500
    assert all(wire[k] == v for k, v in current.items())
    assert not wire.get("prior_solved_cases")


def _wire_payload(method, bundle):
    proposer = CodexCLIProposer()
    with patch.object(proposer, "_invoke", return_value=SimpleNamespace(parsed_json={})) as invoke:
        getattr(proposer, method)(bundle)
    prompt, = invoke.call_args.args
    assert len((prompt + _RETRY_INSTRUCTION).encode("utf-8")) <= 24_000
    header, payload = prompt.split("\nInput data\n", 1)
    assert "Strict sandbox Python rules" in header and "Public data contract" in header
    return json.loads(payload)


@pytest.mark.parametrize("oversized", [False, True])
def test_revision_omits_probe_and_bridge_only_for_oversized_mandatory_inputs(oversized):
    core = dict(predicate_code="p" * 3000, solver_code="s" * 3000)
    programs = dict(core, probe_code="測" * (4000 if oversized else 1000), bridge_code="b" * 2000)
    bundle = dict(public={"available_actions": ["測"]}, arena_contract={"ordered": False}, programs=programs)
    original = deepcopy(bundle)
    wire = _wire_payload("propose_horizontal_revision", bundle)
    assert bundle == original
    assert wire == (dict(original, programs=core, prompt_truncated=True) if oversized else original)


@pytest.mark.parametrize("method", ["abstract_diagonal_template", "propose_horizontal_revision"])
def test_track1_prompts_fit_optional_evidence_after_preserving_current_inputs(method):
    arena = ARENAS["hyper_proto"].build_standard_stream(101)
    public = asdict(arena.observe_public("ep_00"))
    mandatory = dict(public=public, arena_contract=arena.semantics().public_contract(),
                     programs=ScriptedProposer().invent_probe_and_predicate({}))
    assert 10_000 <= len(canonical_json(mandatory).encode()) <= 14_000
    events = [{"event_id": i, "label": "測定"} for i in range(500)]
    trials = [{"actions": ["a1", "a5"], "utility": i} for i in range(500)]
    bundle = dict(mandatory, features={"events": events}, observations={"observations": trials})
    assert len(canonical_json(bundle).encode()) > _PROMPT_BYTES

    wire = _wire_payload(method, bundle)
    assert wire["prompt_truncated"] is True
    assert {k: wire[k] for k in mandatory} == json.loads(canonical_json(mandatory))
    for retained, original in ((wire["features"]["events"], events),
                               (wire["observations"]["observations"], trials)):
        assert 0 < len(retained) < len(original)
        assert retained == original[:len(retained)]


@pytest.mark.parametrize("mode,method", [("full", "abstract_diagonal_template"),
                                        ("horizontal_only", "propose_horizontal_revision")])
def test_track1_seed_101_opening_trace_fits_with_retry(mode, method):
    arena = ARENAS["hyper_proto"].build_standard_stream(101)
    public = asdict(arena.observe_public("ep_00"))
    contract = arena.semantics().public_contract()
    # Match the escaped source lengths (without JSON quotes) from the Phase 1H
    # ep_00 receipts without depending on untracked pilot files.
    if mode == "full":
        programs = dict(predicate_code="p" * 2530, probe_code="q" * 15_104,
                        bridge_code="b" * 95, solver_code="s" * 3169)
        context = dict(observations={"resolved": True, "observations": [], "best_actions": None,
                                     "calibration": {"status": "WAITING"}}, nvoi=1.79)
    else:
        programs = dict(predicate_code="p" * 2248, solver_code="s" * 2685)
        events = public["raw_passive_log"]["partial_incidence_events"]
        context = dict(features={"complete": True, "event_actions": [e["actions"] for e in events]},
                       observations={}, failed_code=programs["solver_code"], prior_solved_cases=[])
    bundle = dict(public=public, arena_contract=contract, programs=programs, mode=mode,
                  remaining_llm_calls=5, **context)
    wire = _wire_payload(method, bundle)
    assert wire["public"] == json.loads(canonical_json(public))
    assert wire["arena_contract"] == json.loads(canonical_json(contract))
    # Only the diagonal task excludes the solver when the programs alone overflow.
    expected = {k: v for k, v in programs.items() if mode != "full" or k != "solver_code"}
    assert wire["programs"] == expected


@pytest.mark.parametrize("repair", [False, True])
def test_wire_exact_fit_keeps_mandatory_inputs_without_optional_fields(repair):
    mandatory = dict(public={"available_actions": ["測"]}, arena_contract={"ordered": True},
                     programs={"solver_code": "def solve(p, f, r): return ['測']"})
    reserved = {"prior_observations": [{"actions": ["測"], "utility": 1}]} if repair else {}
    expected = reserved | mandatory
    bundle = dict(expected, features={"details": "測" * 100})
    if repair:
        bundle["probe_error"] = "retry"
    limit = len(canonical_json(expected).encode())
    assert _compact_bundle(bundle, limit, wire=True) == expected
    with pytest.raises(PromptTooLarge):
        _compact_bundle(bundle, limit - 1, wire=True)


@pytest.mark.parametrize("mandatory", [{}, {"public": {"available_actions": ["測"]}}])
def test_wire_uses_the_exact_remaining_bytes_for_whole_optional_fields(mandatory):
    bundle = dict(mandatory, features=["測"] * 100)
    expected = dict(mandatory, prompt_truncated=True)
    limit = len(canonical_json(expected).encode())
    assert "prompt_truncated" not in _compact_bundle(bundle, limit - 1, wire=True)
    assert _compact_bundle(bundle, limit, wire=True) == expected
    expected["features"] = bundle["features"][:10]
    limit = len(canonical_json(expected).encode())
    assert _compact_bundle(bundle, limit, wire=True) == expected


def _cli_window():
    engine, _ = _covered_stream(CodexCLIProposer())
    view = engine.arena.observe_public(engine.arena.episode_ids()[0])
    row = dict(calls=[], llm_calls=0, llm_cost=0.0, receipts=[], actions=[], decision_loss=None,
               bridge_consistent=None, zero_new_evidence_revision_loops=0)
    return engine, _Window(view, asdict(view), engine._public_features(view), row, engine.semantics)


def test_oversized_revision_after_trimming_declines_before_billing():
    engine, w = _cli_window()
    programs = dict(predicate_code="p" * 9000, solver_code="s" * 9000,
                    probe_code="q" * 12_000, bridge_code="b" * 2000)
    with patch.object(engine.proposer, "_invoke") as invoke:
        with pytest.raises(PromptTooLarge):
            engine.proposer.propose_horizontal_revision(dict(programs=programs, public=w.public,
                                                             arena_contract=w.semantics.public_contract()))
        assert engine._propose(w, "propose_horizontal_revision", programs=programs) == {}
    invoke.assert_not_called()
    assert w.row["llm_calls"] == w.row["llm_cost"] == engine.proposer.call_count == 0
    assert w.row["calls"] == w.attempts == []


def test_engine_preserves_long_examples_through_wire_and_reserves_retry_bytes():
    engine, w = _cli_window()
    case = dict(public={"raw_passive_log": {"events": ["測"] * 30}}, chosen_actions=list(range(15)), utility=1)
    cases = [case] * 150
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="{}", stderr="")) as run:
        engine._propose(w, "propose_horizontal_revision", prior_solved_cases=cases, prior_passed_count=len(cases))
    prompt = run.call_args.kwargs["input"]
    assert len((prompt + _RETRY_INSTRUCTION).encode()) <= _PROMPT_BYTES
    header, data = prompt.split("\nInput data\n")
    assert "When prior_solved_cases is present" in header
    data = json.loads(data)
    assert data["prior_passed_count"] == len(cases)
    retained = data["prior_solved_cases"]
    assert 12 < len(retained) < len(cases) and retained == cases[:len(retained)]


@pytest.mark.parametrize("method", ["abstract_diagonal_template", "propose_horizontal_revision"])
@pytest.mark.parametrize("field", ["public", "programs", "arena_contract"])
def test_oversized_mandatory_input_declines_before_invocation_or_billing(field, method):
    engine, w = _cli_window()
    source = "probe_code" if method == "abstract_diagonal_template" else "solver_code"
    data = {field: {source if field == "programs" else "description": "測" * 8000}}
    with patch.object(engine.proposer, "_invoke") as invoke:
        with pytest.raises(PromptTooLarge):
            getattr(engine.proposer, method)(data)
        assert engine._propose(w, method, **data) == {}
    invoke.assert_not_called()
    assert "byte budget" in w.row["proposal_error"]
    assert w.row["llm_calls"] == w.row["llm_cost"] == engine.proposer.call_count == 0
    assert w.row["calls"] == w.attempts == []


def _coverage_stream(mode, proposer):
    arena = _hidden_sets(4)
    opening, oversized, affordable, final = arena.stream_summary(include_audit=True).audit_metadata.values()
    # Make the initial probe optimal, then repeat the same coverage loss.
    # Pad only the public IDs to preserve the inquiry key. The second loss
    # produces the audit's 23,925-byte Flat prompt before the retry reserve.
    opening.tasks[-1] = replace(opening.tasks[-1], deps=opening.tasks[0].deps)
    arena = type(arena)([opening, replace(oversized, episode_id="x" * _PROMPT_BYTES),
                         replace(affordable, episode_id="y" * 12_896), final])
    engine = RHT2DEngine(arena, mode, proposer)
    return engine, (engine.run_episode(eid) for eid in arena.episode_ids())


def _cli_reply(programs):
    return SimpleNamespace(returncode=0, stdout=json.dumps(programs), stderr="")


def test_oversize_after_invocation_bills_and_records_the_failed_repair():
    class OversizedFollowup(CodexCLIProposer):
        def invent_probe_and_predicate(self, bundle, *, single_attempt):
            super().invent_probe_and_predicate(bundle, single_attempt=single_attempt)
            bundle["public"]["episode_id"] = "x" * _PROMPT_BYTES
            return super().invent_probe_and_predicate(bundle, single_attempt=single_attempt)

    proposer = OversizedFollowup()
    engine, rows = _coverage_stream("full_no_diag", proposer)
    with patch("rht_2d.llm.subprocess") as cli:
        cli.run.side_effect = [_cli_reply(_Inquiry().programs), _cli_reply({})]
        assert next(rows)["passed"]
        before = proposer.call_count
        refused = next(rows)
        assert "byte budget" in refused["proposal_error"]
        assert refused["calls"] == [] and refused["llm_calls"] == refused["llm_cost"] == 0
        assert proposer.call_count == before
        billed = next(rows)
        assert "byte budget" in billed["proposal_error"]
        assert proposer.call_count - before == billed["llm_calls"] == billed["invent_attempts"] == 1
        assert billed["llm_cost"] == 0.20 and billed["calls"] == ["invent_probe_and_predicate"]
        assert any(key[-1] == "coverage" for key in engine._failed_inquiries)
        repair, = (stats for key, stats in engine.controller.stats.items() if key[0] == "probe_repair")
        assert repair.attempts == 1 and repair.last_failure_digest
        assert next(rows)["calls"] == []


def test_oversize_preflight_preserves_the_next_affordable_coverage_repair():
    inquiry = _Inquiry()
    for mode in ("flat_strong", "full_no_diag"):
        proposer = CodexCLIProposer()
        engine, rows = _coverage_stream(mode, proposer)
        with patch("rht_2d.llm.subprocess") as cli:
            cli.run.side_effect = [_cli_reply(inquiry.programs), _cli_reply(inquiry.invent_probe_and_predicate({}))]
            assert next(rows)["passed"]
            refused = next(rows)
            assert "byte budget" in refused["proposal_error"] and refused["decision_loss"]["coverage_loss"] == 1
            assert refused["invent_attempts"] == 0 and proposer.call_count == 1
            assert not engine._failed_inquiries
            assert all(stats.attempts == 0 and stats.last_failure_digest is None
                       for key, stats in engine.controller.stats.items() if key[0] == "probe_repair")
            repair = next(rows)
            assert repair["calls"] == ["invent_probe_and_predicate"] and proposer.call_count == 2
            prompt = cli.run.call_args.kwargs["input"]
            assert len((prompt + _RETRY_INSTRUCTION).encode()) <= _PROMPT_BYTES
            final = next(rows)
            assert final["probe_upgrade"]["promoted"] and final["passed"]
            assert final["actions"] == ["c", "d"] and final["utility"] == 2


def test_postcommit_mismatch_preserves_loss_and_shadow_until_positive_recovery():
    engine, rows = _covered_stream(_ProbeThenPassive(defer=3))
    next(row for row in rows if row["shadow_candidates_active"])
    fitted = _only_shadow_record(engine)
    with patch.object(engine.arena, "evaluate_solver_replay", wraps=engine.arena.evaluate_solver_replay) as replay:
        loss = next(rows)
        assert loss["bridge_consistent"] is False and not loss["passed"] and loss["decision_loss"]
        kinds = [r["kind"] for r in loss["receipts"]]
        assert kinds.index("production") < kinds.index("canary")
        assert loss["probe_cost"] == engine.arena.open_replica(loss["episode_id"]).spent_cost > 0
        assert loss["counterexamples"] and loss["shadow_promoted"] == loss["shadow_rejected"] == 0
        assert next(rows)["bridge_consistent"] is False
        replay.assert_not_called()
    assert _only_shadow_record(engine) == fitted
    recovered = next(rows)
    assert recovered["bridge_tested"] and recovered["bridge_consistent"] and recovered["shadow_promoted"] == 1
    assert _only_shadow_record(engine).prospective_episode_ids == {recovered["episode_id"]}
    for row in (next(rows), next(rows)):
        assert row["optimal"] and row["solver_id"] == fitted.candidate_id
        assert row["llm_calls"] == row["probe_cost"] == 0


def test_winning_prospective_case_cannot_promote_under_any_unresolved_bridge_condition():
    engine, rows = _covered_stream(_ProbeThenPassive())
    next(row for row in rows if row["shadow_candidates_active"])
    fitted = _only_shadow_record(engine)
    # Hold one committed, otherwise promotion-ready case fixed across the three guards.
    with patch.object(engine, "publish_representation") as publish:
        assert next(rows)["optimal"]
    w, candidate, case = publish.call_args.args
    key = engine._negative_bridge_key(w)
    with patch.object(engine, "_reextract", side_effect=AssertionError("premature prediction")):
        with patch.dict(w.row, bridge_consistent=False):
            engine.publish_representation(w, candidate, case)
        with patch.dict(engine._bridge_failures, {key: object()}):
            engine.publish_representation(w, candidate, case)
        engine._pending_bridge_recheck.add(key)
        engine.publish_representation(w, candidate, case)
        engine._pending_bridge_recheck.remove(key)
    assert _only_shadow_record(engine) == fitted
    engine.publish_representation(w, candidate, case)
    assert _only_shadow_record(engine).status == "promoted"


def test_pending_postcommit_recheck_blocks_promoted_passive_dispatch():
    engine, rows = _covered_stream(_ProbeThenPassive(defer=2))
    next(row for row in rows if row["shadow_promoted"])
    policy = _only_shadow_record(engine).candidate_id
    # An uncovered input sends the incumbent through its cached active bridge.
    with patch.object(type(engine.semantics), "passive_coverage", return_value=False):
        loss = next(rows)
    assert loss["bridge_negative_hit"] and not loss["decision_proof"]["bridge_tested_this_episode"]
    key, = engine._pending_bridge_recheck
    assert key not in engine._bridge_failures
    negative = next(rows)
    assert negative["bridge_tested"] and negative["bridge_consistent"] is False
    assert key in engine._bridge_failures and key in engine._pending_bridge_recheck
    recovered = next(rows)
    assert recovered["bridge_tested"] and recovered["bridge_consistent"] and recovered["solver_id"] != policy
    assert key not in engine._bridge_failures and key not in engine._pending_bridge_recheck
    resumed = next(rows)
    assert resumed["solver_id"] == policy and resumed["optimal"]
    assert resumed["probe_cost"] == resumed["llm_calls"] == 0


def test_healthy_bridge_rejects_wrong_passive_prediction():
    arena = ARENAS[_ORDERED]([_transaction(0), _transaction(1), _transaction(2, 2)])
    engine = RHT2DEngine(arena, "full_no_diag", _ProbeThenPassive(_REPEAT))
    _, fit, failure = (engine.run_episode(eid) for eid in arena.episode_ids())
    assert fit["shadow_candidates_active"] == 1
    assert failure["bridge_consistent"] is True and failure["optimal"]
    assert failure["shadow_rejected"] == 1 and not failure["shadow_promoted"]
    assert _only_shadow_record(engine).failures == 1 and not engine._passive_methods


def test_actual_passive_production_failure_with_valid_bridge_withdraws_policy():
    class Memorizer(_ProbeThenPassive):
        def propose_horizontal_revision(self, bundle):
            proposal = super().propose_horizontal_revision(bundle)
            if proposal:
                proposal["solver_code"] = f"""def solve(public, features, probes):
    examples = {bundle["prior_solved_cases"]!r}
    for example in examples:
        if example["public"]["raw_passive_log"] == public["raw_passive_log"]:
            return example["chosen_actions"]
    return examples[0]["chosen_actions"]"""
            return proposal

    arena = ARENAS[_ORDERED](_transaction(i, state) for i, state in enumerate((1, 2, 2, 2, 1)))
    engine = RHT2DEngine(arena, "full_no_diag", Memorizer(defer=1))
    rows = (engine.run_episode(eid) for eid in arena.episode_ids())
    promoted = next(row for row in rows if row["shadow_promoted"])
    assert promoted["bridge_consistent"] and engine._passive_methods
    failure = next(rows)
    assert failure["solver_id"] == _only_shadow_record(engine).candidate_id
    assert failure["evidence_source_class"] == "pure_passive" and not failure["passed"]
    assert failure["decision_loss"] and failure["counterexamples"] and not engine._passive_methods
    assert not engine._bridge_failures and not engine._pending_bridge_recheck
