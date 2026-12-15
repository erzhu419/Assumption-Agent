"""Ordered evidence, equal-tool controls and independent evaluation forks."""

from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rht_2d.arenas import HyperProtoArena, OrderedTxSemantics, SetArenaSemantics, StatefulServiceArena, TxRecoveryArena
from rht_2d.arenas.tx_recovery import TxEpisodeSpec
from rht_2d.contracts import ArtifactHealthState, ProbeResult, canonical_sha256
from rht_2d.engine import CORE_MODES, MODES, RHT2DEngine
from rht_2d.fork_eval import evaluate_diagonal_snapshot_fork, evaluate_kappa_reg_fork
from rht_2d.llm import CodexCLIProposer, ScriptedProposer
from rht_2d.runner import ARENAS, _aggregate, _seed_report, run_synergy_suite


def _window():
    return SimpleNamespace(prior_observations=[], observation_receipts=[])


def test_ordered_history_including_prefixes_and_legacy_set_fallback():
    arena = TxRecoveryArena([TxEpisodeSpec("alias", 0, "family", 1, 1)])
    engine = RHT2DEngine(arena)
    replica = arena.open_replica("alias")
    assert not replica.step_batch(["C"]).ok
    assert replica.step_batch(["A"]).payload.get("utility") is None
    assert replica.step_batch(["B", "C"]).payload["commit_bit"] == 0
    assert replica.reset()["ok"]
    assert replica.step_batch(list("BAC")).payload["commit_bit"] == 1
    rows = [dict(actions=list(word), utility=123) for word in ("ABC", "BAC", "ACB", "BAC")]
    receipt = SimpleNamespace(receipt_id="test")
    w = _window()
    measured = engine._merge_observations(w, {"observations": rows}, replica, receipt)
    assert measured["observations"] == [{"actions": list("ABC"), "utility": 0},
                                        {"actions": list("BAC"), "utility": 1}]
    assert rows[0]["utility"] == 123 and w.observation_receipts == ["test"]
    assert engine._merge_observations(w, measured, replica, receipt) == measured
    assert w.observation_receipts == ["test"]

    # The review's mock uses cumulative measurements, without an args field.
    history = [dict(method="step_batch", ok=True,
                    payload=dict(selected_actions=row["actions"], utility=row["utility"]))
               for row in measured["observations"]]
    mock = SimpleNamespace(inspect_state=lambda: {"history": history})
    assert engine._merge_observations(_window(), measured, mock, receipt) == measured
    for arena_class in (HyperProtoArena, StatefulServiceArena):
        sets = RHT2DEngine(arena_class.build_standard_stream())
        assert isinstance(sets.semantics, SetArenaSemantics)
        merged = sets._merge_observations(_window(), measured, mock, receipt)
        assert merged["observations"] == [{"actions": list("ABC"), "utility": 1}]
        assert RHT2DEngine._merge_observations(_window(), measured, mock, receipt) == merged


def test_legal_decisions_and_raw_controls_use_public_semantics():
    arena = TxRecoveryArena.build_standard_stream()
    semantics = arena.semantics()
    assert isinstance(semantics, OrderedTxSemantics)
    view = arena.observe_public("ep_00")
    assert semantics.validate(view, list("ABC")) is None
    assert semantics.validate(asdict(view), list("BAC")) is None
    for word in ("ACB", "AAC", "AB", "AXC"):
        assert semantics.validate(view, list(word))
    assert semantics.passive_coverage(view, {})
    assert not semantics.passive_coverage(arena.observe_public("ep_03"), {})
    for eid, expected in (("ep_00", True), ("ep_09", False), ("ep_11", False)):
        query = semantics.bridge_query(arena.observe_public(eid))
        control = arena.check_bridge_probe(eid, query)
        assert "bridge_consistent" not in control.payload
        assert semantics.bridge_contrast(query, control) is expected
        assert control.cost == semantics.control_cost(arena.observe_public(eid))
    assert semantics.bridge_contrast({}, ProbeResult(True, 0.0, {})) is None
    assert semantics.bridge_contrast({}, ProbeResult(False, 0.0, {"bridge_consistent": True})) is None


def test_ordered_rivals_require_two_paid_commits_and_a_reset():
    first = TxEpisodeSpec("a", 0, "family", 1, 1)
    arena = TxRecoveryArena([first, replace(first, episode_id="b", step_index=1)])
    engine = RHT2DEngine(arena)
    row = engine.run_episode("a")
    rival = deepcopy(engine.graph.nodes[row["solver_id"]])
    rival.node_id, rival.claim.claim_id = "rival", "claim:rival"
    rival.claim.artifact_code = "def solve(p, f, r): return ['A', 'B', 'C']"
    rival.claim.artifact_digest = canonical_sha256(rival.claim.artifact_code)
    engine.graph.add_node(rival)
    compared = engine.run_episode("b")
    assert compared["solver_disagreement"] == 1 and compared["regret"] == 0
    assert compared["optimal"] and compared["actions"] == list("BAC")
    assert compared["decision_proof"]["replica_predicted_utility"] == 1
    assert compared["probe_cost"] == pytest.approx(6 * first.atom_cost + first.reset_cost)


@pytest.mark.parametrize("name", ["hyper_proto", "stateful_service", "tx_recovery"])
def test_six_arm_streams_billing_synergy_and_partial_comparisons(name, tmp_path):
    report = run_synergy_suite(42, ScriptedProposer, tmp_path, arena_name=name, max_arm_workers=3)
    arms, scores = report["arms"], report["synergy"]
    assert CORE_MODES == ("flat_base", "horizontal_only", "vertical_only", "full_no_diag", "full")
    assert tuple(arms) == MODES == (*CORE_MODES, "flat_strong")
    assert json.loads((tmp_path / "summary.json").read_text())["synergy"] == scores
    arena = ARENAS[name].build_standard_stream()
    for mode, stream in arms.items():
        assert len(stream["episodes"]) == 20
        for row in stream["episodes"]:
            view = arena.observe_public(row["episode_id"])
            assert not row["abstained"] and not row.get("solver_errors") and not row.get("probe_errors")
            assert arena.semantics().validate(view, row["actions"]) is None
            assert row["llm_calls"] == len(row["calls"]) <= view.task_view.llm_call_budget
            assert row["llm_cost"] == pytest.approx(0.2 * row["llm_calls"])
            assert row["probe_cost"] == pytest.approx(sum(r["cost"] for r in row["receipts"]))
            assert row["probe_cost"] <= view.probe_budget
            assert row["G_tau"] == pytest.approx(row["utility"] - row["llm_cost"] - row["probe_cost"])
            assert sum(r["kind"] == "production" for r in row["receipts"]) == 1
            if mode in ("flat_base", "horizontal_only"):
                assert row["probe_cost"] == 0
            if mode == "flat_strong":
                assert not any(row[k] for k in ("diagonal_transfer", "limiting_case", "decision_proof",
                                                "counterexamples", "diagnoses", "withdrawals", "inquiries"))
    core = _seed_report(42, {m: arms[m] for m in CORE_MODES}, None, None)["synergy"]
    for key in ("I_VH", "I_local", "I_U", "I_cost_savings", "delta_D", "delta_kappa"):
        assert scores[key] == core[key]
    flat = arms["flat_strong"]["summary"]
    for mode, key in (("full", "delta_org_full"), ("full_no_diag", "delta_org_local")):
        partial = {m: arms[m] for m in (mode, "flat_strong")}
        pair = _seed_report(42, partial, None, None)
        assert "I_VH" not in pair["synergy"]
        assert scores[key] == pair["synergy"][key] == arms[mode]["summary"]["G_tau"] - flat["G_tau"]
        stats = _aggregate(tuple(partial), {42: pair})["organization"]
        assert stats[key]["mean"] == scores[key]
    assert scores["opt_diff_local"] == arms["full_no_diag"]["summary"]["optimal_rate"] - flat["optimal_rate"]

    if name == "tx_recovery":
        rows = arms["full"]["episodes"]
        assert rows[3]["actions"] != rows[4]["actions"]
        assert rows[5]["revision"]["kind"] == "conservative_lift" and rows[5]["withdrawals"]
        assert all(r["optimal"] for r in rows[6:9])
        assert rows[9]["bridge_negative_hit"] and rows[9]["diagnoses"][0]["classification"] == "bridge_mismatch"
        assert all(r["optimal"] and r["bridge_consistent"] is False for r in rows[10:12])
        assert all(r["optimal"] and r["limiting_case"] and not r["llm_calls"] for r in rows[12:15])
        assert rows[15]["diagonal_transfer"] and all(r["optimal"] for r in rows[15:])


def test_flat_archive_retrieves_probes_replays_and_reuses_without_proof_nodes():
    arena = TxRecoveryArena.build_standard_stream()
    engine = RHT2DEngine(arena, "flat_strong")
    rows = [engine.run_episode(eid) for eid in arena.episode_ids()[:8]]
    assert len(engine.archive) == len(rows)
    assert not engine.graph.nodes and not engine.graph.bridges and not engine._methods
    assert rows[1]["archive_hit"] and rows[1]["archive_source"] == "ep_00"
    assert rows[1]["llm_calls"] == rows[1]["probe_cost"] == 0
    for i in (2, 3, 4):
        assert rows[i]["llm_calls"] == 0 and rows[i]["optimal"]
        assert engine.archive[i]["probes"]["observations"]
        assert rows[i]["probe_cost"] == arena.open_replica(rows[i]["episode_id"]).spent_cost == 0.09
    assert engine.archive[5]["repair"] and engine.archive[5]["feature_schema"]
    kinds = [r["kind"] for r in rows[5]["receipts"]]
    assert kinds.index("production") < kinds.index("replay")
    assert rows[7]["optimal"] and not rows[7]["llm_calls"]


def test_flat_invalid_order_is_quarantined_and_slot_repaired():
    class Broken(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            programs = super().propose_hypotheses_and_inquiries(bundle)
            if "solver_errors" not in bundle:
                programs["solver_code"] = "def solve(p,f,r): return ['A','C','B']"
            return programs

    engine = RHT2DEngine(TxRecoveryArena.build_standard_stream(), "flat_strong", Broken())
    first = engine.run_episode("ep_00")
    assert first["optimal"] and first["llm_calls"] == 2
    incident, = engine.health.incidents
    assert incident.error_kind == "schema_error" and incident.recovered_by == "slot_repair"
    assert engine.health.get(incident.artifact_key, incident.scope).state == ArtifactHealthState.OPEN
    assert engine.archive[0]["operational_errors"][0]["error"] == "commit_must_be_last"
    # Even if the same bad source turns up in another archive slot, no retry executes it.
    engine.archive[0]["programs"]["solver_code"] = "def solve(p,f,r): return ['A','C','B']"
    second = engine.run_episode("ep_01")
    assert second["dispatch_events"][0]["skipped"] and second["optimal"]
    assert len(engine.health.incidents) == 1
    assert not engine.graph.counterexamples


def test_flat_probe_repair_reuses_paid_word_and_honors_last_call():
    class Retry(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            programs = super().propose_hypotheses_and_inquiries(bundle)
            programs["probe_code"] = """def run_probe(replica, ctx):
    word = list(ctx['public']['available_actions'])
    replica.step_batch(word)
    return {'observations': [{'actions': word, 'utility': 99}], 'resolved': False}
"""
            return programs

        def invent_probe_and_predicate(self, bundle):
            assert bundle["prior_observations"] == [{"actions": list("ABC"), "utility": 0}]
            assert bundle["remaining_llm_calls"] == 1
            return super().invent_probe_and_predicate(bundle)

    arena = TxRecoveryArena([TxEpisodeSpec("hidden", 0, "family", 1, 1, checkpoint_erased=True)])
    view = arena.observe_public("hidden")
    limited = replace(view, task_view=replace(view.task_view, llm_call_budget=2))
    with patch.object(arena, "observe_public", return_value=limited):
        row = RHT2DEngine(arena, "flat_strong", Retry()).run_episode("hidden")
    assert row["llm_calls"] == 2 and row["optimal"]
    assert row["actions"] == list("BAC")
    assert row["probe_cost"] == pytest.approx(0.18)
    assert [r["method"] for r in arena.open_replica("hidden").history] == ["check_bridge_probe", "step_batch"]


@pytest.mark.parametrize("sigma", [-1, 1])
@pytest.mark.parametrize("erased", [False, True])
def test_frozen_kappa_paid_direction_vs_independent_erased_bit(sigma, erased):
    source = TxRecoveryArena([TxEpisodeSpec("train", 0, "family", 1, sigma)])
    before = RHT2DEngine(source, llm_call_cost=0)
    after = RHT2DEngine(source, llm_call_cost=0)
    assert after.run_episode("train")["optimal"]
    targets = TxRecoveryArena([TxEpisodeSpec(str(x), 0, "family", x, sigma,
                                            checkpoint_erased=erased, probe_budget=0.09) for x in (1, 2)])
    # Previously opened evaluators must not donate observations or depleted accounts.
    targets.open_replica("1").step_batch(list("ABC"))
    result = evaluate_kappa_reg_fork(before, after, targets, iter(targets.episode_ids()),
                                     delta=0, engine_without_asset=before)
    assert result["both_feasible"] and result["before"]["mean_cost"] == pytest.approx(0.09)
    assert result["after"]["mean_cost"] == pytest.approx(0.09 if erased else 0)
    assert result["delta_kappa_reg"] == pytest.approx(0 if erased else 0.09)
    assert result["asset_cost_saving"] == pytest.approx(result["delta_kappa_reg"])
    for key in ("before", "after", "without_asset"):
        summary = result[key]
        assert summary["optimal_rate"] == 1 and summary["error_rate"] == 0
        assert summary["kappa_feasible_at_delta"]
        a, b = summary["episodes"]
        assert a["public_episode_id"] == b["public_episode_id"] and a["actions"] != b["actions"]
        assert a["probe_cost"] == b["probe_cost"]
        if erased:
            assert all(any(r["kind"] == "probe" for r in row["receipts"]) for row in (a, b))
    assert not before.credit.settlements and len(after.credit.settlements) == 1
    assert targets.open_replica("2").spent_cost == 0


def test_kappa_infeasible_abstentions_are_errors():
    arena = TxRecoveryArena([TxEpisodeSpec("tiny", 0, "family", 1, 1, checkpoint_erased=True, probe_budget=0.06)])
    engine = RHT2DEngine(arena)
    result = evaluate_kappa_reg_fork(engine, engine, arena, ["tiny"])
    assert result["before"]["error_rate"] == 1 and result["after"]["coverage"] == 0
    assert not result["both_feasible"] and not result["after"]["kappa_feasible_at_delta"]


def test_diagonal_factorial_isolated_from_one_prefix():
    arena = TxRecoveryArena.build_standard_stream()
    engine = RHT2DEngine(arena)
    for eid in arena.episode_ids()[:15]:
        engine.run_episode(eid)
    source = (len(engine.ledger), set(engine.graph.nodes), engine.credit.settlements)
    ids = arena.episode_ids()[15:]
    report = evaluate_diagonal_snapshot_fork(engine, arena, ids)
    cells = {(c["template_visible"], c["transferred_priority"]): c for c in report["cells"]}
    assert len(report["cells"]) == 4 and set(cells) == set(product((False, True), repeat=2))
    for (visible, _), cell in cells.items():
        assert [r["episode_id"] for r in cell["episodes"]] == ids
        assert cell["transfers"] == int(visible) and cell["optimal_rate"] == 1
    assert cells[False, False]["episodes"][0]["limiting_case"]
    assert not cells[False, True]["episodes"][0]["limiting_case"]
    assert source == (len(engine.ledger), set(engine.graph.nodes), engine.credit.settlements)
    assert all(arena.open_replica(eid).spent_cost == 0 for eid in ids)


def test_live_prompts_declare_correct_prices_and_order_without_solution():
    cli = CodexCLIProposer()
    with patch("rht_2d.llm.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="{}")) as run:
        for semantics in (OrderedTxSemantics(), SetArenaSemantics()):
            cli.propose_hypotheses_and_inquiries({"mode": "flat_strong", "arena_contract": semantics.public_contract()})
    tx, sets = [call.kwargs["input"] for call in run.call_args_list]
    assert "Flat archive" in sets and "Flat archive" in tx
    assert "Different orders are different trials" in tx and "context.atom_cost" in tx
    assert "replica_commit" in tx and "production_commit" in tx
    for spoiler in ("(-1) **", "sigma", "LIFO", "Unordered actions", "0.25 per step_batch", "0.06 per step_batch"):
        assert spoiler not in tx
    assert "Unordered actions" in sets and all(price in sets for price in ("0.01", "0.04", "0.06", "0.09"))
