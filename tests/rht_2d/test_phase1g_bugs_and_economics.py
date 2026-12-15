"""Offline Phase 1G regressions with real billing, production and replay receipts."""

from copy import deepcopy
from dataclasses import asdict, replace
from itertools import islice, permutations
import json

import pytest

from rht_2d import RHT2DEngine
from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask, TxRecoveryArena
from rht_2d.arenas.base import BudgetedReplicaBase
from rht_2d.arenas.tx_recovery import TxEpisodeSpec, TxWrite
from rht_2d.engine import MODES
from rht_2d.llm import CodexCLIProposer, ScriptedProposer, _RETRY_INSTRUCTION, _SET_GUIDANCE, _TX_GUIDANCE
from rht_2d.runner import compute_external_reference_baselines
from test_phase1e_b_shadow_and_cost import _ProbeThenPassive, _transaction


def test_scheme_2a_exact_accounts_and_positive_tx_value_of_information():
    prices = BudgetedReplicaBase
    assert (prices.RESET_COST, prices.CHANNEL_COST, prices.STEP_COST, prices.BRIDGE_COST) == (
        0.01, 0.04, 0.06, 0.09)
    arena = HyperProtoArena.build_standard_stream(101)
    replica = arena.open_replica("ep_00")
    view = arena.observe_public("ep_00")
    assert arena.check_bridge_probe("ep_00", {}).ok
    assert replica.read_channel(view.context["channel_ids"][0]).ok
    assert replica.step_batch(view.available_actions[:2]).ok
    assert replica.reset()["ok"]
    assert replica.spent_cost == 0.20

    spec = TxEpisodeSpec("tx", 0, "tx", 1, 1, probe_budget=0.19)
    assert (spec.atom_cost, spec.reset_cost) == (0.03, 0.01)
    replica = TxRecoveryArena([spec]).open_replica("tx")
    assert replica.step_batch(list("ABC")).ok and replica.reset()["ok"]
    assert replica.step_batch(list("BAC")).ok and not replica.reset()["ok"]
    assert replica.spent_cost == 0.19 and replica.remaining_budget == 0

    arena = TxRecoveryArena.build_standard_stream(101)
    baseline = compute_external_reference_baselines(arena)["random_legal"]["G_tau"]
    engine = RHT2DEngine(arena, "full")
    rows = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert baseline == pytest.approx(59 / 6)
    assert sum(row["G_tau"] for row in rows) > baseline
    assert sum(row["probe_cost"] for row in rows) < sum(row["utility"] for row in rows) - baseline
    assert all(row["llm_cost"] == 0.2 * row["llm_calls"] for row in rows)


@pytest.mark.parametrize("mode", MODES)
def test_same_public_prices_and_bounded_guidance_for_all_arms(mode):
    for arena_type, guidance in ((HyperProtoArena, _SET_GUIDANCE), (TxRecoveryArena, _TX_GUIDANCE)):
        arena = arena_type.build_standard_stream(101)
        engine = RHT2DEngine(arena, mode)
        assert engine.llm_call_cost == 0.2
        contract = engine.semantics.public_contract()
        data = dict(mode=mode, public=asdict(arena.observe_public("ep_16")), arena_contract=contract)
        prompt = CodexCLIProposer._build_prompt("Invent", data, {})
        assert guidance in prompt
        assert "keep each macro" not in prompt and "macro groups" not in prompt
        assert json.loads(prompt.split("\nInput data\n")[1])["arena_contract"]["pricing"] == contract["pricing"]
        # All arms buy one initial executable bundle. Abstraction is a
        # distinct purchase even when it happens in the opening window.
        opening = engine.run_episode("ep_00")
        assert sum(opening["calls"].count(slot) for slot in (
            "propose_hypotheses_and_inquiries", "invent_probe_and_predicate")) == 1
        assert opening["llm_cost"] == 0.2 * len(opening["calls"])
    assert "If the measured utility is positive" not in _SET_GUIDANCE
    assert "If the best utility is positive" not in _SET_GUIDANCE
    assert 'coarse_features["num_tasks"]' not in _SET_GUIDANCE
    assert "(implied by public metadata)" in _SET_GUIDANCE
    assert "Stop early ONLY" in _SET_GUIDANCE and "3–4" in _SET_GUIDANCE
    tx = " ".join(_TX_GUIDANCE.split())
    assert "If passive evidence is insufficient, test rivals first." in tx
    assert ("Expand any public macros into atoms and explore diverse, untested complete legal orders "
            "(beyond merely swapping the first two atoms), testing up to 3–4 informative distinct orders "
            "per call within probe_budget.") in tx
    assert "Call replica.reset() whenever selected_actions is nonempty." in tx
    assert "Stop immediately once result.payload.get('commit_bit') == 1 (utility > 0)" in tx
    assert "Never exhaust probe_budget by brute-forcing all permutations." in tx


def test_incomplete_transfer_verifies_visible_larger_batch():
    class Transfer(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            return dict(
                predicate_code="def extract_features(p): return dict(complete=False)",
                probe_code="""def run_probe(r, c):
    p = c["public"]
    batch = p["available_actions"][-p["action_budget"]:]
    return dict(resolved=r.step_batch(batch).ok, best_actions=batch)""",
                solver_code="""def solve(p, f, r):
    return r.get("best_actions", p["available_actions"][:p["action_budget"]])""",
                bridge_code='def check_bridge(r, c): return c["bridge_consistent"]',
            )

        def abstract_diagonal_template(self, bundle):
            return bundle["programs"]

    specs = [HyperEpisodeSpec(str(i), i, family, tuple("abcd"), len(batch), 1.0,
                              [HyperTask("t", frozenset(batch), len(batch))])
             for i, (family, batch) in enumerate([("one", "cd"), ("two", "cd"), ("two", "bcd")])]
    engine = RHT2DEngine(HyperProtoArena(specs), "full", Transfer())
    source, transfer, larger = [engine.run_episode(str(i)) for i in range(3)]
    assert source["optimal"] and transfer["diagonal_transfer"]
    assert larger["cached_transfer"] and larger["bridge_consistent"]
    assert larger["optimal"] and larger["actions"] == list("bcd")
    assert larger["evidence_source_class"] == "target_probe" and larger["probe_cost"] == 0.06
    assert larger["decision_evidence"]["seen_receipts"]


def _sets(i, winner, *, drift=True):
    edges = [winner + suffix for suffix in ("e", "f")] if drift else [winner]
    tasks = [HyperTask(str(j), frozenset(edge), 2) for j, edge in enumerate(edges)]
    return HyperEpisodeSpec(str(i), i, "surface", tuple("abcdef"), 2, 1.0, tasks)


class _WeakInquiry:
    """An incomplete incumbent measures only ab. Its repair also offers a passive solver."""

    passive_solver = "def solve(p, f, r): return f['pair']"
    compare_pairs = """def run_probe(r, c):
    x = r.step_batch(list("ab")).payload["utility"]
    r.reset()
    y = r.step_batch(list("cd")).payload["utility"]
    return dict(resolved=True, best_actions=list("ab" if x > y else "cd"))"""

    def propose_hypotheses_and_inquiries(self, bundle):
        return dict(
            predicate_code="""def extract_features(p):
    events = p["raw_passive_log"]["partial_incidence_events"]
    return dict(complete=all(len(e["actions"]) == 2 for e in events))""",
            probe_code="""def run_probe(r, c):
    return dict(resolved=r.step_batch(list("ab")).ok, best_actions=list("ab"))""",
            solver_code='def solve(p, f, r): return r.get("best_actions", list("ab"))',
            bridge_code='def check_bridge(r, c): return c["bridge_consistent"]',
        )

    def invent_probe_and_predicate(self, bundle):
        assert bundle["decision_loss"]["coverage_loss"] > 0
        return dict(
            predicate_code="""def extract_features(p):
    events = p["raw_passive_log"]["partial_incidence_events"]
    if len(events) != 2:
        return dict(complete=False)
    pair = set(events[0]["actions"]).intersection(events[1]["actions"])
    return dict(complete=True, pair=sorted(pair))""",
            solver_code=self.passive_solver,
            probe_code=self.compare_pairs,
        )

    def propose_horizontal_revision(self, bundle):
        return {}


def test_undercoverage_stages_passive_repair_preserving_source_and_probe_upgrade():
    # The source and its return share one budget. The repair has a separate binding.
    source_spec = replace(_sets(0, "ab", drift=False), probe_budget=2.0)
    arena = HyperProtoArena([source_spec, _sets(1, "cd"), _sets(2, "ab"), _sets(3, "cd"),
                             _sets(4, "ab"), replace(source_spec, episode_id="5", step_index=5)])
    engine = RHT2DEngine(arena, "full_no_diag", _WeakInquiry())
    source = engine.run_episode("0")
    law = engine.graph.nodes[source["solver_id"]]
    original = deepcopy((law.claim, law.justifications))
    failed = engine.run_episode("1")
    assert not failed["passed"] and failed["diagnoses"][0]["classification"] == "probe_undercoverage"
    assert failed["calls"] == ["invent_probe_and_predicate"] and failed["queued_probes"]
    assert failed["shadow_candidates_active"] == 1 and not failed["shadow_promoted"]
    candidate, = engine.graph.shadow_candidates.values()
    assert candidate.fitted_episode_ids == {"1"} and candidate.source_law_id == law.node_id
    assert not candidate.prospective_episode_ids and not engine._passive_methods
    assert all(engine.ledger.get(rid).passed for rid in candidate.evidence_refs)
    kinds = [r["kind"] for r in failed["receipts"]]
    assert kinds.index("production") < kinds.index("replay")
    trial, confirmation, passive, returned = [engine.run_episode(str(i)) for i in range(2, 6)]
    assert trial["probe_upgrade"]["promoted"] and not trial["shadow_promoted"]
    assert confirmation["shadow_promoted"] == 1
    assert engine.graph.shadow_candidates[candidate.candidate_id].prospective_episode_ids == {"2", "3"}
    assert passive["solver_id"] == candidate.candidate_id and passive["evidence_source_class"] == "pure_passive"
    assert returned["solver_id"] == source["solver_id"] and (law.claim, law.justifications) == original
    assert all(r["optimal"] and r["llm_calls"] == r["probe_cost"] == 0 for r in (passive, returned))
    assert not any(r["destructive_single_sample_promotion"] for r in (failed, trial, confirmation, passive, returned))


def test_undercoverage_rejects_repair_that_only_fits_the_failed_witness():
    program = _WeakInquiry()
    program.passive_solver = 'def solve(p, f, r): return list("cd")'
    engine = RHT2DEngine(HyperProtoArena([_sets(0, "ab"), _sets(1, "cd")]), "full_no_diag", program)
    assert engine.run_episode("0")["optimal"]
    failed = engine.run_episode("1")
    assert failed["shadow_rejected"] == 1 and not engine._passive_methods
    replays = [(r["episode_id"], r["passed"]) for r in failed["receipts"] if r["kind"] == "replay"]
    assert replays == [("1", True), ("0", False)]
    assert failed["queued_probes"] and not failed["shadow_promoted"]


def test_constant_passive_repair_cannot_count_a_failed_incumbent_as_a_distinct_decision():
    program = _WeakInquiry()
    program.passive_solver = 'def solve(p, f, r): return list("cd")'
    arena = HyperProtoArena([_sets(i, "cd") for i in range(4)] + [_sets(4, "ab")])
    engine = RHT2DEngine(arena, "full_no_diag", program)
    failed = engine.run_episode("0")
    assert not failed["passed"] and failed["actions"] == list("ab") and failed["conditional_selector"]
    assert failed["shadow_candidates_active"] == 1
    for eid in ("1", "2", "3"):
        row = engine.run_episode(eid)
        assert row["optimal"] and row["actions"] == list("cd") and not row["shadow_promoted"]
    candidate, = engine.graph.shadow_candidates.values()
    assert candidate.status == "shadow" and candidate.fitted_episode_ids == {"0"}
    assert candidate.prospective_episode_ids == {"1", "2", "3"}
    assert candidate.distinguishable_count == 0 and candidate.distinct_winners == {tuple("cd")}
    assert not engine._passive_methods
    changed = engine.run_episode("4")
    assert changed["optimal"] and changed["actions"] == list("ab") and changed["shadow_rejected"] == 1


def test_masked_undercoverage_cannot_fit_a_passive_policy_or_supersede_another_budget():
    masked = replace(_sets(1, "cd"), hidden_edge_mask=frozenset({"0"}))
    arena = HyperProtoArena([_sets(0, "ab", drift=False), replace(masked, probe_budget=2.0),
                             _sets(2, "ab", drift=False)])
    engine = RHT2DEngine(arena, "full_no_diag", _WeakInquiry())
    source, failed, returned = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert failed["conditional_selector"] and failed["queued_probes"]
    assert not engine.graph.shadow_candidates and not engine._passive_methods
    assert source["solver_id"] == returned["solver_id"]
    assert returned["optimal"] and returned["llm_calls"] == returned["probe_cost"] == 0


def test_learned_passive_predicate_defers_to_active_verification_within_one_scope():
    class SinglePair(_WeakInquiry):
        def propose_hypotheses_and_inquiries(self, bundle):
            return dict(super().propose_hypotheses_and_inquiries(bundle),
                        predicate_code="def extract_features(p): return dict(complete=False)",
                        probe_code=self.compare_pairs)

        def propose_horizontal_revision(self, bundle):
            return dict(predicate_code="""def extract_features(p):
    events = p["raw_passive_log"]["partial_incidence_events"]
    pair = events[0]["actions"]
    return dict(complete=len(events) == 1 and len(pair) == 2, pair=pair)""",
                        solver_code=self.passive_solver)

    arena = HyperProtoArena(_sets(i, winner, drift=i == 3)
                            for i, winner in enumerate(("ab", "cd", "ab", "cd", "cd")))
    engine = RHT2DEngine(arena, "full_no_diag", SinglePair())
    source, fit, promoted = [engine.run_episode(str(i)) for i in range(3)]
    assert not source["shadow_candidates_active"] and fit["shadow_candidates_active"] == 1
    assert promoted["shadow_promoted"] == 1
    scope = engine._representation_scope(arena.observe_public("0"))
    assert scope == engine._representation_scope(arena.observe_public("3"))
    method, law = engine._passive_methods[scope]
    assert engine.graph.shadow_candidates[law.node_id].scope_key == scope

    # R2 has the same public interface. The R1 predicate runs and declines it.
    active = engine.run_episode("3")
    check = next(r for r in active["receipts"] if r["kind"] == "predicate")
    assert check["subject_id"] == method.predicate.node_id and check["output"]["complete"] is False
    assert active["optimal"] and active["solver_id"] == source["solver_id"]
    assert active["evidence_source_class"] == "target_probe" and active["probe_cost"] == pytest.approx(0.13)
    assert active["llm_calls"] == active["shadow_rejected"] == 0
    active_digest = active["decision_evidence"]["solver_digest"]
    assert sum(key[-1] == "solver" and digest == active_digest for key, _, digest in engine._bindings) == 1
    resumed = engine.run_episode("4")
    assert resumed["optimal"] and resumed["solver_id"] == law.node_id
    assert resumed["probe_cost"] == resumed["llm_calls"] == 0


def test_refinement_waits_for_two_covered_successes_of_the_same_law_and_budget():
    specs = [_transaction(0), _transaction(1, checkpoint_erased=True),
             _transaction(2, probe_budget=4), _transaction(3, 2), _transaction(4, 2, probe_budget=4)]
    engine = RHT2DEngine(TxRecoveryArena(specs), "full_no_diag", _ProbeThenPassive())
    rows = [engine.run_episode(s.episode_id) for s in specs]
    assert all(r["optimal"] and not r["shadow_promoted"] for r in rows)
    assert [r["calls"].count("propose_horizontal_revision") for r in rows] == [0, 0, 0, 1, 1]
    assert len({r["solver_id"] for r in rows}) == 1
    candidates = {c.scope_key: c for c in engine.graph.shadow_candidates.values()}
    assert len(candidates) == 2
    for ids in ({"ep_00", "ep_03"}, {"ep_02", "ep_04"}):
        scope = engine._representation_scope(engine.arena.observe_public(min(ids)))
        assert candidates[scope].fitted_episode_ids == ids
        assert {case.episode_id for case in engine._fit_history[rows[0]["solver_id"], scope]} == ids


@pytest.mark.parametrize("mode", ["full", "flat_strong"])
@pytest.mark.parametrize("failure, misses, budget, repair_expected", [
    (failure, 1, budget, repair)
    for failure in ("unresolved", "exception", "no_evidence")
    for budget, repair in ((0.459, False), (0.460, True))
] + [
    (failure, 4, budget, False)
    for failure in ("exception", "no_evidence")
    for budget in (0.939, 0.940)
])
def test_larger_ordered_transfer_repair_uses_paid_history_and_exact_budget(
        mode, failure, misses, budget, repair_expected):
    requests = []

    class ShortTransfer(ScriptedProposer):
        @staticmethod
        def shorten(proposal):
            # Both arms reuse the same probe. The first four permutations all miss on ep_16.
            trials = "words[:1]" if misses == 1 else (
                "[[writes[i] for i in order] + [commit] for order in "
                f"{list(islice(permutations(range(4)), 4))}]")
            proposal["probe_code"] = proposal["probe_code"].replace(
                "for word in words:", f"for word in ({trials} if len(writes) >= 4 else words):"
            ).replace('"budget_exhausted": exhausted', '"budget_exhausted": True')
            if failure != "unresolved":
                result = "1 / 0" if failure == "exception" else "dict(ok=False, payload={})"
                proposal["probe_code"] = proposal["probe_code"].replace(
                    "    winner = next(", f"    if len(writes) >= 4: return {result}\n    winner = next(")
            return proposal

        def abstract_diagonal_template(self, bundle):
            return self.shorten(super().abstract_diagonal_template(bundle))

        def propose_hypotheses_and_inquiries(self, bundle):
            return self.shorten(super().propose_hypotheses_and_inquiries(bundle))

        def invent_probe_and_predicate(self, bundle):
            if bundle["public"]["action_budget"] == 5:
                requests.append(bundle)
            return super().invent_probe_and_predicate(bundle)

    specs = TxRecoveryArena.build_standard_stream(101).stream_summary(include_audit=True).audit_metadata
    arena = TxRecoveryArena([specs["ep_02"], specs["ep_15"], replace(specs["ep_16"], probe_budget=budget)])
    engine = RHT2DEngine(arena, mode, ShortTransfer())
    source, first, larger = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert source["optimal"]
    if mode == "full":
        assert first["diagonal_transfer"] and larger["cached_transfer"]
        assert all(r["invent_attempts"] <= 2 for r in (source, first, larger))
    else:
        assert larger["archive_hit"] and larger["flat_invent_attempts"] == int(repair_expected)
        assert not larger["flat_invent_cap_would_trigger"]
    assert larger["llm_calls"] == larger["invent_attempts"] == len(requests) == int(repair_expected)
    probes = [r for r in larger["receipts"] if r["kind"] == "probe"]
    assert probes[0]["passed"] == (failure != "exception") and len(probes) == 1 + int(repair_expected)
    if failure == "no_evidence":
        assert probes[0]["output"]["ok"] is False
    if not repair_expected:
        history = arena.open_replica("ep_16").inspect_state()["history"]
        paid = [entry for entry in history if entry["method"] == "step_batch"]
        assert len(paid) == len({tuple(entry["args"]) for entry in paid}) == misses
        assert all(entry["payload"]["utility"] == 0 for entry in paid)
        cost = 0.78 if misses == 4 else 0.30
        assert larger["abstained"] and larger["probe_cost"] == pytest.approx(cost)
        assert larger["G_tau"] == pytest.approx(-cost)
        return
    repair, = requests
    assert "keep each macro" not in repair["probe_error"] and "macro groups" not in repair["probe_error"]
    if failure == "unresolved":
        assert repair["probe_error"] == (
            "Transferred probe unresolved at action_budget=5. "
            "Use prior_observations to test diverse untested complete legal orders. "
            "Reset before the next buffered trial.")
    prior, = repair["prior_observations"]
    assert len(prior["actions"]) == 5 and prior["utility"] == 0
    assert repair["remaining_probe_budget"] == pytest.approx(0.16)
    assert larger["optimal"] and larger["actions"] != prior["actions"]
    assert larger["probe_cost"] == pytest.approx(0.46) and larger["G_tau"] == pytest.approx(0.34)
    prompt = CodexCLIProposer._build_prompt("Repair", {**repair, "failed_probe": "x" * 21000}, {})
    assert "keep each macro" not in prompt and "macro groups" not in prompt
    wire = json.loads(prompt.split("\nInput data\n")[1])
    assert wire["prior_observations"] == [prior] and wire["probe_error"] == repair["probe_error"]


@pytest.mark.parametrize("mode", ["full_no_diag", "full", "flat_strong"])
@pytest.mark.parametrize("budget, exhausted, repair_expected", [
    (0.409, False, False), (0.410, False, True), (0.410, True, False),
])
def test_set_retry_reserves_two_exact_trials_after_four_batches_with_cached_bridge(
        mode, budget, exhausted, repair_expected):
    requests = []

    class Search(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            return self.invent_probe_and_predicate(bundle)

        def invent_probe_and_predicate(self, bundle):
            programs = super().invent_probe_and_predicate(bundle)
            if "failed_probe" in bundle:
                requests.append(bundle)
                programs["probe_code"] = """def run_probe(r, c):
    for pair in ("bd", "cd"):
        r.reset()
        if r.step_batch(list(pair)).payload["utility"] > 0:
            return dict(resolved=True, best_actions=list(pair))
    return dict(resolved=False)"""
            else:
                programs["probe_code"] = f"""def run_probe(r, c):
    for pair in ("ab", "ac", "ad", "bc"):
        if r.inspect_state()["selected_actions"]:
            r.reset()
        if r.step_batch(list(pair)).payload["utility"] > 0:
            return dict(resolved=True, best_actions=list(pair))
    return dict(resolved=False, budget_exhausted={exhausted})"""
            return programs

    specs = [HyperEpisodeSpec(str(i), i, "surface", tuple("abcd"), 2, budget,
                              [HyperTask("edge", frozenset(pair), 2)], hidden_edge_mask=frozenset({"edge"}))
             for i, pair in enumerate(("ab", "cd"))]
    arena = HyperProtoArena(specs)
    engine = RHT2DEngine(arena, mode, Search())
    source, target = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert source["optimal"] and source["bridge_tested"]
    assert target["bridge_consistent"] and not target["bridge_tested"]
    history = arena.open_replica("1").inspect_state()["history"]
    resets = 5 if repair_expected else 3
    assert [item["method"] for item in history] == ["step_batch"] + ["reset", "step_batch"] * resets
    assert target["invent_attempts"] == len(requests) == int(repair_expected)
    if repair_expected:
        assert len(requests[0]["prior_observations"]) == 4
        assert requests[0]["remaining_probe_budget"] == 0.14
        assert target["optimal"] and target["actions"] == list("cd")
        assert arena.open_replica("1").remaining_budget == 0
        assert target["probe_cost"] == pytest.approx(0.41)
        assert target["G_tau"] == pytest.approx(0.39)
    else:
        assert target["abstained"] and target["probe_cost"] == pytest.approx(0.27)
        assert target["G_tau"] == pytest.approx(-0.27)


@pytest.mark.parametrize("failed_source, error", [
    ("failed_probe", "Please repair"), ("failed_code", "Please repair"),
    ("failed_probe", ""), ("failed_code", ""), ("failed_probe", None),
])
@pytest.mark.parametrize("token_size, retained", [(170, 4), (250, 4), (400, 3)])
def test_tx_repair_prompt_prioritizes_whole_paid_words_over_oversized_source(
        failed_source, error, token_size, retained):
    spec = TxEpisodeSpec("tx", 0, "tx", 1, 1, writes=tuple(TxWrite(x + "測" * token_size) for x in "ABDE"))
    arena = TxRecoveryArena([spec])
    view = arena.observe_public("tx")
    prior = [dict(actions=[*word, spec.commit_op], utility=0.0)
             for word in islice(permutations(spec.actions[:-1]), 4)]
    assert all(arena.semantics().validate(view, row["actions"]) is None for row in prior)
    data = dict(mode="full", public=asdict(view), arena_contract=arena.semantics().public_contract(),
                prior_observations=prior)
    if error is None:
        # failed_probe alone signals a repair, even if another field forces a final fit.
        data["features"] = {"details": "測" * 8_000}
    else:
        data["probe_error"] = error
    if error == "":
        # An unresolved opening probe has no error and also supplies a secondary evidence field.
        data["observations"] = dict(resolved=False, observations=prior)
    data[failed_source] = "x" * 21_000
    prompt = CodexCLIProposer._build_prompt("Repair", data, {})
    assert len((prompt + _RETRY_INSTRUCTION).encode("utf-8")) <= 24_000
    header, payload = prompt.split("\nInput data\n")
    # With the longer action names even the four words alone exceed the JSON allowance.
    if retained < len(prior):
        assert len((header + json.dumps(prior, ensure_ascii=False, separators=(",", ":"))).encode()) > 24_000
    wire = json.loads(payload)
    if retained == len(prior):
        assert len(wire["public"]["available_actions"]) == wire["public"]["action_budget"] == 5
        assert wire["public"] == json.loads(json.dumps(asdict(view)))
    assert wire["prior_observations"] == prior[:retained]
    assert wire.get("probe_error") == error
    assert not wire.get(failed_source)
