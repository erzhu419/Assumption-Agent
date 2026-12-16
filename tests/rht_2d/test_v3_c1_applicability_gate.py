"""Offline V3-C1 contracts. The only real streams here use development seeds."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
from fractions import Fraction
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
import pickle
import re
import sys
from uuid import UUID

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rht_2d.arenas import HyperProtoArena, ServiceFlow, ServiceIncidentSpec, StatefulServiceArena, TxRecoveryArena
from rht_2d.arenas.hyper_proto import HyperEpisodeSpec, HyperTask
from rht_2d.arenas.tx_recovery import TxEpisodeSpec
from rht_2d.applicability import (
    ApplicabilityLedger, ReuseOffer, evaluate_applicability_gate, public_structural_signature,
)
from rht_2d.contracts import ClaimKind, DecisionLoss, EvidenceStatus, PendingInquiryUpgrade, canonical_sha256
from rht_2d.engine import RHT2DEngine, _Abstain
from rht_2d.wormholes import DiagonalInquiryTemplate
from rht_2d.llm import CodexCLIProposer, LLMResponse, ScriptedProposer
from scripts import analyze_v3_c1_study as analyzer, run_v3_c1_study as driver


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    def forbid_cli(*args, **kwargs):
        pytest.fail("A real CLI attempt was requested")

    monkeypatch.setattr(CodexCLIProposer, "_attempt", forbid_cli)
    for arena in (HyperProtoArena, TxRecoveryArena):
        build = arena.build_standard_stream

        def dev_stream(seed, build=build):
            if seed not in (101, 102):
                pytest.fail("Attempt to construct a non-test seed")
            return build(seed)

        monkeypatch.setattr(arena, "build_standard_stream", staticmethod(dev_stream))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("seed", [*range(201, 209), *range(301, 309), -201, -301, 0, -1])
def test_seed_barrier_precedes_world_or_pool_construction(tmp_path, monkeypatch, seed):
    monkeypatch.setattr(driver, "_RecordingPool", lambda *_a, **_k: pytest.fail("opened account pool"))
    with pytest.raises(SystemExit):
        driver.main(["--mode", "live", f"--seeds={seed}", "--output-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_schedule_cap_and_defaults(tmp_path):
    args = ["--output-dir", str(tmp_path)]
    config = driver.parse_args(args)
    assert config.max_episodes == 320 and (config.per_account_workers, config.max_workers) == (8, 24)
    assert (config.model, config.effort) == ("gpt-6.2-sol", "low")
    for seeds in ("101,102,103,104,105", "101,101", "101,301", "101,-201"):
        with pytest.raises(SystemExit):
            driver.main([*args, "--seeds", seeds])
    assert not list(tmp_path.iterdir())


def test_selection_exact_degenerate_despite_float_differences():
    def row(probe):
        return dict(utility=1, optimal=True, probe_cost=probe, llm_calls=1, llm_cost=0.2, G_tau=1 - probe - 0.2)

    streams = {}
    for seed, baseline in ((101, 0.15), (102, 0.1 + 0.2)):
        rows = [dict(episode_id=eid, eligible=False, gate_decision=None, on_row=row(0), off_row=None)
                for eid in driver.EPISODES]
        for slot, g in ((1, 1), (2, 0)):
            rows[slot].update(eligible=True, gate_decision={"g_i": g},
                              on_row=row(baseline), off_row=row(baseline + (0.01 if g else -0.01)))
        streams[seed] = rows
    stats = analyzer.summarize_arena(streams)
    selection = stats["V_select"]
    assert stats["p_exact"] == "1/2" and selection["exact"]["mean"] == "1/2000"
    assert selection["t_test_degenerate"] and selection["sample_sd_ddof1"] == 0
    assert selection["win_tie_loss"] == {"wins": 2, "ties": 0, "losses": 0}
    assert stats["delta_G_gated"]["exact"]["mean"] == "1/2000"
    assert stats["delta_opt_gated"]["exact"]["mean"] == "0"


def test_gate_one_locked_thresholds_use_exact_signs():
    # Four synthetic observations with a small spread exercise every LOSO mean.
    values = {label: Fraction(i, 100) for i, label in enumerate("abcd", 1)}
    selection = analyzer._contrast(values)
    assert selection["exact"]["leave_one_seed_out_means"] == {
        label: str((sum(values.values()) - value) / 3) for label, value in values.items()}
    assert selection["sample_sd_ddof1"] > 0 and len(selection["ci_95_two_sided"]) == 2
    arena = dict(V_select=selection, delta_G_gated=deepcopy(selection),
                 delta_opt_gated={"exact": {"mean": "-1/40"}}, p_exact="1/2",
                 distinct_slots_g1=3, distinct_slots_g0=3)
    arenas = {name: deepcopy(arena) for name in driver.ARENAS}
    integrity = dict(complete=True, errors=[], physical_calls=1, billed_calls=1, outcome_unknown=0,
                     post_neg_io=0, blind_seeds=0)
    manifest = dict(mode="scripted", seeds=[101, 102])
    gate = analyzer.evaluate_gate_1(arenas, integrity, manifest)
    assert len(gate["criteria"]) == 6 and all(gate["criteria"].values())
    assert not gate["go"] and not gate["locked_design"]
    bad = arenas["tx_recovery"]
    bad["V_select"]["exact"]["mean"] = "0"
    bad["V_select"]["exact"]["leave_one_seed_out_means"]["a"] = "0"
    bad["delta_G_gated"]["exact"]["mean"] = "0"
    bad["delta_opt_gated"]["exact"]["mean"] = "-25000000000000001/1000000000000000000"
    integrity["post_neg_io"] = 1
    for boundary in ("1/20", "19/20"):
        bad["p_exact"] = boundary
        assert not any(analyzer.evaluate_gate_1(arenas, integrity, manifest)["criteria"].values())


def test_scripted_study_and_exact_arena_pooled_selection(tmp_path):
    args = ["--mode", "scripted", "--seeds", "101,102", "--output-dir", str(tmp_path), "--quiet"]
    run = driver.main(args)
    assert run["completed"] == 4 and run["on_episodes"] == 80 and 0 < run["off_episodes"] <= 76
    assert run["physical_calls"] == 0 < run["billed_calls"]
    summary = analyzer.main(["--input-dir", str(tmp_path)])
    assert summary["integrity"]["complete"], summary["integrity"]
    assert not summary["gate_1"]["go"]
    assert _read(tmp_path / "v3_c1_summary.json") == summary
    assert "V_select" in (tmp_path / "v3_c1_report.md").read_text(encoding="utf-8")
    for arena in driver.ARENAS:
        data = summary["arenas"][arena]
        assert [p["n"] for p in data["phases"].values()] == [10, 8, 6, 6, 10]
        streams = {}
        for seed in ("101", "102"):
            unit = tmp_path / arena / f"seed_{seed}"
            pairs = _lines(unit / "counterfactuals.jsonl")
            assert len(pairs) == 20 and [p["on_row"] for p in pairs] == _lines(unit / "trace.jsonl")
            assert not pairs[0]["eligible"] and pairs[0]["delta_G"] == 0
            streams[seed] = [p for p in pairs if p["eligible"]]
            accepted = sum(pair["gate_decision"]["g_i"] for pair in streams[seed])
            assert 0.35 <= accepted / len(streams[seed]) <= 0.85, (arena, seed, accepted)
            assert pairs[1]["gate_decision"]["allow"], (arena, seed, pairs[1]["gate_decision"])
            if arena == "tx_recovery":
                assert all(not pair["gate_decision"]["C_i"] for pair in pairs[12:15])
            else:
                # Each complete predicate was also used by a paid solve.
                for opening, active in ((0, 2), (15, 18)):
                    assets = {a["role"]: a for a in pairs[opening]["committed_assets"]}
                    assert assets["method"]["evidence_mode"] == "passive"
                    assert assets["registered_law"]["evidence_mode"] == "active"
                    assert pairs[active]["offer"]["evidence_mode"] == "active"
                    assert pairs[active]["gate_decision"]["H_pos"]
        gates = [pair["gate_decision"]["g_i"] for pairs in streams.values() for pair in pairs]
        p = Fraction(sum(gates), len(gates))
        assert data["p_exact"] == str(p)
        exact = data["V_select"]["exact"]
        for seed, other in (("101", "102"), ("102", "101")):
            expected = sum((pair["gate_decision"]["g_i"] - p) * Fraction(str(pair["delta_G"]))
                           for pair in streams[seed]) / 20
            assert exact["per_seed_diffs"][seed] == exact["leave_one_seed_out_means"][other] == str(expected)
    assert driver.main(args)["executed_episodes"] == 0
    path = tmp_path / "hyper_proto/seed_101/counterfactuals.jsonl"
    records = _lines(path)
    records[1]["delta_G"] += 1
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    assert not analyzer.analyze(tmp_path)["integrity"]["complete"]


@pytest.fixture
def mock_pool_args(tmp_path, monkeypatch):
    init = driver._RecordingPool.__init__
    attempts = []

    def initialize(self, *args, **kwargs):
        init(self, *args, **kwargs, verify_auth=False, cooldown_sec=0)

    def offline_attempt(self, command, prompt, alias):
        error = "rate limit" if not attempts else ""
        attempts.append(alias)
        bundle = None if error else ScriptedProposer().propose_hypotheses_and_inquiries({"mode": "full"})
        call = LLMResponse("", bundle, self.model, self.effort, 1, len(prompt), 0, 1,
                           not error, error, alias, sha256(prompt.encode()).hexdigest())
        self.call_ledger.append(call)
        return call, bool(error), error

    monkeypatch.setattr(driver._RecordingPool, "__init__", initialize)
    monkeypatch.setattr(CodexCLIProposer, "_attempt", offline_attempt)
    # Only the driver sees a live protocol seed. Execute the same offline
    # fixture used by the scripted tests, with no account access.
    build = HyperProtoArena.build_standard_stream

    def fixture_stream(seed):
        assert seed == 111
        return build(101)

    monkeypatch.setattr(HyperProtoArena, "build_standard_stream", staticmethod(fixture_stream))
    return ["--mode", "live", "--accounts", "a,b", "--accounts-root", str(tmp_path), "--seeds", "111",
            "--arenas", "hyper_proto", "--output-dir", str(tmp_path), "--quiet"]


def test_mock_pool_branch_accounting_and_tamper_detection(tmp_path, mock_pool_args):
    run = driver.main(mock_pool_args)
    unit = tmp_path / "hyper_proto/seed_111"
    assert run["completed"] == 1, _read(unit / "status.json")
    events = _lines(unit / "attempts.jsonl")
    calls = _read(unit / "provenance.json")["calls"]
    assert [e["phase"] for e in events] == ["started", "returned", "released"] * len(calls)
    assert len({e["attempt_id"] for e in events}) == len(calls) == run["physical_calls"] == run["billed_calls"]
    assert {e["branch"] for e in events} == {"on", "off"}
    assert driver.fold_attempt_journal(events) == calls and calls[0]["failovers"] == 1
    audit = analyzer.analyze(tmp_path)
    assert audit["integrity"]["complete"], audit["integrity"]
    assert driver.main(mock_pool_args)["executed_episodes"] == 0
    journal = unit / "attempts.jsonl"
    original = journal.read_bytes()
    events[2]["branch"] = "off"
    journal.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    assert not analyzer.analyze(tmp_path)["integrity"]["complete"]
    journal.write_bytes(original)
    assert analyzer.analyze(tmp_path)["integrity"]["complete"]
    path = tmp_path / "account_pool_stats.json"
    stats = _read(path)
    stats["a"]["calls"] += 1
    path.write_text(json.dumps(stats), encoding="utf-8")
    assert not analyzer.analyze(tmp_path)["integrity"]["complete"]
    with pytest.raises(RuntimeError, match="Pool accounting mismatch"):
        driver.main(mock_pool_args)
    assert not analyzer.analyze(tmp_path)["integrity"]["complete"]


@pytest.mark.parametrize("phase", ["started", "returned", "released"])
def test_crash_reconciliation_never_retries(tmp_path, monkeypatch, mock_pool_args, phase):
    class Interruption(BaseException):
        pass

    append = driver._append_durable

    def crash_after_fsync(path, record):
        append(path, record)
        if path.name == "attempts.jsonl" and record["phase"] == phase:
            raise Interruption

    with monkeypatch.context() as patch:
        patch.setattr(driver, "_append_durable", crash_after_fsync)
        with pytest.raises(Interruption):
            driver.main(mock_pool_args)
    unit = tmp_path / "hyper_proto/seed_111"
    events = _lines(unit / "attempts.jsonl")
    assert events[-1]["phase"] == phase and not (unit / "provenance.json").exists()
    resumed = driver.main(mock_pool_args)
    assert resumed["skipped_incomplete"] == 1 and resumed["executed_episodes"] == 0
    assert events == _lines(unit / "attempts.jsonl")
    recovered, = _read(unit / "provenance.json")["calls"]
    assert recovered["outcome_unknown"] == (phase == "started")
    stats = _read(tmp_path / "account_pool_stats.json")
    assert stats["a"]["calls"] == 1 and stats["a"]["outcome_unknown"] == int(phase == "started")
    assert not analyzer.analyze(tmp_path)["integrity"]["complete"]


def test_generic_module_has_no_schedule_or_arena_knowledge():
    source = (ROOT / "rht_2d/applicability.py").read_text(encoding="utf-8")
    for token in ("hyper_proto", "tx_recovery", "deficit_histogram", "single_action_unlocks",
                  "undo", "shared_bus", "isolated", "journal", "episode_id", "step_index",
                  "family_tag", "seed", "max_possible_utility"):
        assert token not in source.lower()
    assert not re.search(r"ep_\d+|\b\d{3}\b", source)


def _public():
    return dict(coarse_features={"hist": {2: 8}, "flags": {"b": 0, "a": 0}},
                raw_passive_log={"log": [{"tag": "a", "links": [1, 2]}]},
                available_actions=list("abcdefgh"), action_budget=2, context={"deploy_mode": "isolated"})


def _signature(view):
    return public_structural_signature(view, host_passive_coverage=True, control_eligible=False)


_OFFER = ReuseOffer("method", "test", "digest", ("group", "isolated"), "isolated", "passive")


def _gate(ledger, view, offer=_OFFER, *, admitted=True, conflict=False):
    return evaluate_applicability_gate(offer, _signature(view), ledger, admission_ok=admitted,
                                       conflict_or_refuted=conflict)


def test_success_and_compatible_evidence_are_required_for_support():
    ledger = ApplicabilityLedger()
    view = _public()
    sig = _signature(view)
    assert sig["numeric_maps"]["flags"]["keys"] == ("a", "b")
    assert sig["numeric_maps"]["flags"]["nonzero_fraction"] == Fraction(0)
    assert sig["numeric_maps"]["hist"]["support_cardinality"] == 1
    assert sig["record_lists"][0]["leaf_arities"] == (2,)
    for passed, abstained in ((False, False), (True, True)):
        ledger.record(_OFFER, sig, passed=passed, abstained=abstained)
        assert not _gate(ledger, view).H_pos
    ledger.record_success(replace(_OFFER, evidence_mode="active"), sig)
    assert not _gate(ledger, view, replace(_OFFER, evidence_mode="sealed_passive")).H_pos
    assert not _gate(ledger, view).allow
    ledger.record_success(_OFFER, sig)
    decision = _gate(ledger, view, replace(_OFFER, identity="alias", evidence_mode="sealed_passive"))
    assert decision.allow and decision.g_i == 1 and decision.A_i and decision.H_pos and not decision.reasons
    with pytest.raises(FrozenInstanceError):
        decision.allow = False
    assert not _gate(ledger, view, replace(_OFFER, impl_digest="another")).H_pos
    assert not _gate(ledger, view, replace(_OFFER, role="other")).H_pos
    assert not _gate(ledger, view, replace(_OFFER, scope=("another", "isolated"))).H_pos
    assert not _gate(ledger, view, admitted=False).A_i
    refused = _gate(ledger, view, conflict=True)
    assert refused.C_i and not refused.D_i and refused.g_i == 0
    view["context"]["deploy_mode"] = "shared_bus"
    assert not _gate(ledger, view).H_pos
    ledger.record_success(replace(_OFFER, source_deploy="shared_bus", evidence_mode="active"), _signature(view))
    assert not _gate(ledger, view, replace(_OFFER, source_deploy="shared_bus")).H_pos


@pytest.mark.parametrize("shift", ["new_key", "zero", "budget", "arity", "tag_parity", "nested"])
def test_distribution_boundaries_and_detached_history(shift):
    ledger, view = ApplicabilityLedger(), _public()
    rows = view["raw_passive_log"]["log"]
    if shift == "tag_parity":
        rows[0]["children"] = [{"tag": "leaf"}]
    ledger.record_success(_OFFER, _signature(view))
    assert _gate(ledger, view).allow
    if shift == "new_key":
        view["coarse_features"]["hist"] = {1: 8}
    elif shift == "zero":
        view["coarse_features"]["flags"]["a"] = 1
    elif shift == "budget":
        view["action_budget"] += 1
    elif shift == "arity":
        rows[0]["links"].append(3)
    elif shift == "tag_parity":
        rows.append(deepcopy(rows[0]))
    else:
        rows[:] = [{"children": rows[:]}]
        assert _signature(view)["record_lists"][0]["has_nesting"]
    decision = _gate(ledger, view)
    assert decision.D_i and decision.H_pos and not decision.allow
    clone = pickle.loads(pickle.dumps(deepcopy(ledger)))
    assert _gate(clone, view) == decision
    clone.record_success(_OFFER, _signature(view))
    assert _gate(clone, view).allow and not _gate(ledger, view).allow


def test_action_maps_ignore_symbol_permutations_but_preserve_zero_regimes():
    ledger, view = ApplicabilityLedger(), _public()
    values = view["coarse_features"]["scores"] = dict.fromkeys(view["available_actions"], 0)
    ledger.record_success(_OFFER, _signature(view))
    values["b"] = 1
    assert _gate(ledger, view).reasons == ("lost_zero_invariant:scores",)

    nonzero = ApplicabilityLedger()
    for history in (ledger, nonzero):
        history.record_success(_OFFER, _signature(view))
    values.update(b=0, g=3)
    assert _gate(nonzero, view).allow
    values["g"] = 0
    assert _gate(nonzero, view).reasons == ("lost_nonzero_invariant:scores",)
    assert _gate(ledger, view).allow
    values["h"] = 1
    assert _gate(ledger, view).allow


def test_recursive_records_ignore_block_size_depth_and_leaf_counts():
    ledger, view = ApplicabilityLedger(), _public()
    rows = view["raw_passive_log"]["log"]
    leaf = rows[0]
    rows.append({"tag": "different", "links": ("x", "y")})
    ledger.record_success(_OFFER, _signature(view))
    rows.append(leaf)
    assert _gate(ledger, view).allow

    def block(children):
        return {"tag": "container", "children": children}

    rows[:] = [block([block([leaf])])]
    signature = _signature(view)
    assert signature["record_lists"] == ({
        "path": ("log",), "leaf_arities": (2,),
        "container_tag_parity": (("container", 0),), "has_nesting": True,
    },)
    ledger.record_success(_OFFER, signature)
    rows[:] = [block([block(rows[:]), leaf, leaf, leaf])]
    assert _signature(view) == signature and _gate(ledger, view).allow
    rows.append(block([leaf]))
    assert _gate(ledger, view).reasons == ("unseen_tag_parity:('log',)",)
    rows.pop()
    leaf["links"].append(3)
    assert _gate(ledger, view).reasons == ("unseen_arity:('log',)",)


def test_action_vocabulary_growth_and_prior_nonzero_union():
    ledger, view = ApplicabilityLedger(), _public()
    ledger.record_success(_OFFER, _signature(view))
    view["available_actions"].append("i")
    assert _gate(ledger, view).allow
    view["coarse_features"]["hist"] = {1: 3}
    ledger.record_success(_OFFER, _signature(view))
    view["coarse_features"]["hist"] = {1: 1, 2: 5}
    assert _gate(ledger, view).allow
    view["coarse_features"]["hist"][3] = 1
    assert _gate(ledger, view).D_i


@pytest.mark.parametrize("arena", [TxRecoveryArena, HyperProtoArena])
def test_public_gate_is_invariant_to_shuffled_positions(arena):
    stream = arena.build_standard_stream(101)
    ledger = ApplicabilityLedger()
    prior = asdict(stream.observe_public("ep_00"))
    offer = replace(_OFFER, source_deploy=prior["context"]["deploy_mode"])
    ledger.record_success(offer, _signature(prior))
    values = set()
    for i, eid in enumerate(stream.episode_ids()):
        view = asdict(stream.observe_public(eid))
        before = _gate(ledger, view, offer)
        values.add(before.g_i)
        position = 19 - i
        view.update(episode_id=f"ep_{position:02d}", step_index=position, family_tag="changed",
                    private_oracle={"future": 1}, utility=99)
        assert _gate(ledger, view, offer) == before
    assert values == {0, 1}


def test_gate_follows_public_structure_when_executing_a_shuffled_schedule():
    original = HyperProtoArena.build_standard_stream(101)
    specs = original.stream_summary(include_audit=True).audit_metadata
    slots = original.episode_ids()
    # Move three S4 worlds before the relaxed thresholds and three S2 worlds
    # into the return slots. Both schedules keep the same IDs and step indices.
    order = slots.copy()
    order[5:8], order[12:15] = slots[12:15], slots[5:8]
    shuffled = HyperProtoArena(replace(specs[source], episode_id=slots[i], step_index=i)
                               for i, source in enumerate(order))

    def execute(arena):
        engine = RHT2DEngine(arena, mode="full", seed=101)
        return [engine.run_episode_with_counterfactual(eid, fork_off=False)
                for eid in arena.episode_ids()]

    reference, moved = execute(original), execute(shuffled)
    for src, dst, expected in ((5, 12, 0), (12, 5, 1)):
        assert moved[dst]["on_row"]["episode_id"] == slots[dst]
        assert moved[dst]["x_i"] == reference[src]["x_i"] != reference[dst]["x_i"]
        gate = moved[dst]["gate_decision"]
        assert gate == reference[src]["gate_decision"]
        assert gate["H_pos"] and gate["D_i"] == (expected == 0)
        assert gate["g_i"] == expected != reference[dst]["gate_decision"]["g_i"]


def test_v2_on_rows_are_identical_and_off_is_disposable(monkeypatch):
    # Use independent deterministic UUID streams for the two arms so every
    # receipt hash and descendant reference can be compared byte for byte.
    def reset_ids(first):
        sequence = count(first)
        for module in ("rht_2d.engine", "rht_2d.sandbox"):
            monkeypatch.setattr(module + ".uuid4", lambda: UUID(int=next(sequence)))

    def engine():
        return RHT2DEngine(HyperProtoArena.build_standard_stream(101), mode="full", seed=101)

    v2 = engine()
    reference = []
    for i, eid in enumerate(v2.arena.episode_ids()):
        reset_ids(10000 * (i + 1))
        reference.append(v2.run_episode(eid))
    # All reference rows with the same UUID stream from frozen V2 at 823a77169.
    assert sha256(json.dumps(reference, sort_keys=True, default=str).encode()).hexdigest() == (
        "f8722dcc3adb011a089c7fd4fa556587b87c0e25e28cb08fd8d63493dde09828")
    main = engine()
    seen = set()

    def enter(branch, current):
        assert current.graph.ledger is current.sandbox.ledger is current.ledger
        if branch == "on":
            assert current is main and not current._denied_offer
            return
        assert current is not main and not current.applicability_gate_v3
        assert current._denied_offer
        assert current.graph is not main.graph and current._cases is not main._cases
        assert all(c.arena is current.arena for c in current._cases)
        reset_ids(1000000 + 10000 * i)

    original = RHT2DEngine._continue_episode
    starts = []
    digests = []

    def compare_start(self, w):
        if self is main:
            snapshot, window = self._joint_copy(w)
            digests.append(snapshot._snapshot_digest(window))
        else:
            mask = self._denied_offer
            self._denied_offer = None
            digests.append(self._snapshot_digest(w))
            self._denied_offer = mask
        starts.append((w.budget, w.llm_remaining, w.prior_observations.copy(), len(self.ledger),
                       [c.production.receipt_id for c in self._cases], set(self._bridge_failures),
                       set(self._passive_methods), set(self._bridges), set(self.graph.counterexamples),
                       self.graph.proof.active_nogoods(w.features), deepcopy(self.health._health)))
        if self is not main:
            assert starts[0] == starts[1]
            if self._bridge_failures:
                seen.add("negative")
            self._original_methods["off-only"] = None
        return original(self, w)

    monkeypatch.setattr(RHT2DEngine, "_continue_episode", compare_start)
    for i, expected in enumerate(reference):
        starts.clear()
        digests.clear()
        reset_ids(10000 * (i + 1))
        result = main.run_episode_with_counterfactual(expected["episode_id"], branch_callback=enter)
        assert len(result["snapshot_digest"]) == 64
        assert digests == [result["snapshot_digest"]] * len(starts)
        assert result["on_row"] == expected
        assert "off-only" not in main._original_methods and not main._denied_offer
        if not i:
            assert not result["eligible"] and result["off_row"] is None
            continue
        assert len(starts) == 2 and result["eligible"]
        seen.add(result["offer"]["role"])
        off = result["off_row"]
        if off["diagonal_transfer"]:
            assert result["offer"]["role"] == "method"
            seen.add("alternate_diagonal")
        else:
            assert "invent_probe_and_predicate" in off["calls"]
        if result["offer"]["role"] == "method":
            assert not any(r["kind"] == "predicate" and r["subject_id"] == result["offer"]["identity"]
                           for r in off["receipts"])
        assert "applicability" not in off and "paid_winner" not in off
        if expected["episode_id"] == "ep_05":
            assert result["gate_decision"]["D_i"]
        if expected["episode_id"] == "ep_09":
            assert not result["gate_decision"]["H_pos"]
        if expected["episode_id"] == "ep_14":
            assert not result["gate_decision"]["D_i"]
    assert seen >= {"method", "negative", "diagonal", "alternate_diagonal"}


def test_gate_and_counterfactual_cannot_be_combined():
    engine = RHT2DEngine(TxRecoveryArena.build_standard_stream(101), seed=101, applicability_gate_v3=True)
    with pytest.raises(ValueError, match="V2"):
        engine.run_episode_with_counterfactual("ep_00")
    assert not engine._cases and not len(engine.ledger)


class _ControlOverride(ScriptedProposer):
    def __init__(self, measure_choice):
        self.measure_choice = measure_choice

    def invent_probe_and_predicate(self, bundle):
        return {**super().invent_probe_and_predicate(bundle),
                "probe_code": f"""def run_probe(replica, context):
    word = list(context['public']['available_actions'])
    replica.step_batch(word)
    if {self.measure_choice}:
        replica.reset()
        replica.step_batch(['B', 'A', 'C'])
    return {{'resolved': True, 'best_actions': word}}
""",
                "solver_code": """def solve(public, features, probe_results):
    if probe_results.get('control'):
        return ['B', 'A', 'C']
    return ['A', 'B', 'C']
"""}


def _paid_engine(gated=True, *, x=2, measure_choice=False):
    stream = TxRecoveryArena([TxEpisodeSpec(eid, i, "sample", x, 1, checkpoint_erased=True)
                              for i, eid in enumerate(("first", "second"))])
    return RHT2DEngine(stream, seed=101, proposer=_ControlOverride(measure_choice), applicability_gate_v3=gated)


def test_paid_target_wins_over_an_independent_control_and_freezes_new_proof():
    v2 = _paid_engine(False, measure_choice=True).run_episode("first")
    assert v2["utility"] == 0 and v2["decision_loss"]["selector_loss"] == 1
    v3 = _paid_engine(measure_choice=True).run_episode("first")
    assert v3["paid_winner"] and v3["optimal"] and v3["utility"] == 1
    assert v3["actions"] == list("ABC") and v3["decision_proof"]["replica_predicted_utility"] == 1
    assert v3["decision_evidence"]["seen_receipts"] == v3["decision_evidence"]["paid_receipts"]
    committed, = [event for event in v3["dispatch_events"] if event["committed"]]
    assert committed["source_slot"] == "paid_winner" and committed["permission"] == 2


def test_single_solver_keeps_unmeasured_choice_even_on_binary_commit():
    row = _paid_engine().run_episode("first")
    assert row["actions"] == list("BAC") and "paid_winner" not in row
    assert row["decision_proof"]["replica_predicted_utility"] is None


def _paid_window(engine, *, utility=1):
    w = engine._open_window("first")
    w.method = engine._method(w)
    engine._check_bridge(w)
    engine._probe(w)
    w.probes.update(w.control_inputs)
    assert w.probes["resolved"] and w.prior_observations == [{"actions": list("ABC"), "utility": utility}]
    return w


def _rival(engine, w, actions):
    code = f"def solve(public, features, probe_results): return {list(actions)!r}"
    solve = engine._solve(w, code, source_slot="fixture", law_id=engine._reserve_id(ClaimKind.LAW))
    law = engine._trial_law(w, code, solve)
    law.status = EvidenceStatus.SUPPORTED_IN_SCOPE
    offer = ReuseOffer("registered_law", law.node_id, law.claim.artifact_digest, w.scope, w.scope[1], "active")
    engine._applicability_ledger.record_success(offer, engine._signature(w))
    return law


@pytest.mark.parametrize("gated", [False, True])
def test_refuted_law_does_not_receive_credit_for_bounded_paid_trial(gated):
    engine = _paid_engine(gated)
    w = _paid_window(engine)
    old = _rival(engine, w, "BAC")
    old.status = EvidenceStatus.REFUTED_IN_SCOPE
    assert not engine._laws(w) and w.row["blocked"] == old.status.value
    if gated:
        law, solve = engine._choose(w, [])
        assert law is not old and law.claim.permission_tier == 2
        engine._produce(w, law, solve)
        assert w.row["optimal"] and w.row["actions"] == list("ABC")
        assert old.status == EvidenceStatus.REFUTED_IN_SCOPE and law.claim.permission_tier == 2
    else:
        with pytest.raises(_Abstain, match="No grounded law"):
            engine._choose(w, [])


@pytest.mark.parametrize("gated,certified", [(True, True), (False, True), (True, False)])
def test_rival_disagreement_requires_verified_upper_bound(gated, certified, monkeypatch):
    engine = _paid_engine(gated)
    w = _paid_window(engine)
    if not certified:
        w.probes["resolved"] = False
    rivals = [_rival(engine, w, move) for move in ("BAC", "ABC")]
    # No further observations from the comparison routine.
    calls = []
    monkeypatch.setattr(engine, "_probe", lambda *args, **kwargs: calls.append(kwargs))
    if gated and certified:
        winner, solve = engine._choose(w, rivals)
        assert winner is rivals[1] and solve.output == list("ABC")
        assert not calls and w.row["rho_bound"] == 0
    else:
        with pytest.raises(_Abstain, match="disagreement"):
            engine._choose(w, rivals)
        assert len(calls) == 1


def test_forged_best_and_unverified_bridge_cannot_authorize_a_paid_winner():
    engine = _paid_engine()
    w = _paid_window(engine)
    w.probes.update(best_actions=list("BAC"), observations=[{"actions": list("BAC"), "utility": 9}])
    assert not engine._paid_winner(w)
    w.probes["best_actions"] = list("ABC")
    w.trust = None
    assert not engine._paid_winner(w)
    w.trust = True
    w.replica_sealed = True
    assert not engine._paid_winner(w)


def test_sealed_deployment_rejects_historical_active_candidate_and_preserves_seal():
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), seed=101)
    for eid in engine.arena.episode_ids()[:9]:
        engine.run_episode(eid)
    v2 = deepcopy(engine).run_episode("ep_09")
    assert any(e["source_slot"] == "passive_candidate" and e["committed"] for e in v2["dispatch_events"])
    engine.applicability_gate_v3 = True
    row = engine.run_episode("ep_09")
    assert row["bridge_negative_hit"] and engine._bridge_failures
    trials = [a for a in row["applicability"] if a["offer"]["role"] == "passive_candidate"]
    assert trials and all(not a["H_pos"] and not a["allow"] for a in trials)
    assert "propose_horizontal_revision" in row["calls"]
    assert [e["source_slot"] for e in row["dispatch_events"] if e["committed"]] == ["fallback_trial"]
    assert not any(r["kind"] == "probe" for r in row["receipts"])
    assert not engine._denied_offer


def test_solver_mask_covers_digest_aliases_and_trial_cache():
    engine = _paid_engine(False)
    w = _paid_window(engine)
    denied = _rival(engine, w, "BAC")
    alias = _rival(engine, w, "BAC")
    engine._denied_offer = engine._offer(w, "registered_law", denied.node_id,
                                         denied.claim.artifact_digest, w.scope[1])
    engine._trial_programs[engine._trial_key(w)] = {"solver_code": denied.claim.artifact_code}
    engine._mask_aliases(w)
    before = len(w.row["dispatch_events"])
    law, _ = engine._choose(w, [denied, alias])
    assert law.node_id not in (alias.node_id, denied.node_id)
    assert "synthesis_deduplicated" not in w.row and "solver_errors" not in w.row
    assert w.row["calls"][-1] == "propose_hypotheses_and_inquiries"
    assert [e["source_slot"] for e in w.row["dispatch_events"][before:]] == ["proposed_trial"]


@pytest.mark.parametrize("gated", [True, False])
def test_empty_measurement_baseline_cannot_promote_unchanged_utility(gated, monkeypatch):
    engine = _paid_engine(gated)
    w = _paid_window(engine)
    law = _rival(engine, w, "ABC")
    solve = engine._solve(w, law.claim.artifact_code, law_id=law.node_id, source_slot="fixture")
    _, production = engine._commit(w, solve)
    w.previous_probe_code = "old"
    w.upgrade = PendingInquiryUpgrade(canonical_sha256("old"), "new", (production.receipt_id,), "test")
    promoted = []
    monkeypatch.setattr(engine, "_finish_upgrade", lambda w, promote: promoted.append(promote))
    engine._loss(w, production)
    assert promoted == [not gated]


@pytest.mark.parametrize("role", ["registered_law", "promoted_passive"])
def test_exact_early_policy_priority_and_late_historical_solver_routing(role):
    erased = role == "registered_law"
    arena = TxRecoveryArena([TxEpisodeSpec(eid, i, "sample", 2, 1, checkpoint_erased=erased)
                             for i, eid in enumerate(("first", "second"))])
    engine = RHT2DEngine(arena, seed=101)
    first = engine.run_episode("first")
    law = engine.graph.nodes[first["solver_id"]]
    method = engine._methods["sample"]
    if erased:
        # A fresh proposal must run before the surviving solver is reachable.
        method.predicate.status = EvidenceStatus.SUSPENDED
    else:
        key = engine._representation_scope(arena.observe_public("second"))
        engine._passive_methods[key] = method, law
    result = engine.run_episode_with_counterfactual("second")
    assert result["offer"]["role"] == role and result["offer"]["identity"] == law.node_id
    assert result["offer"]["evidence_mode"] == ("active" if erased else "passive")
    assert result["on_row"]["llm_calls"] == int(erased)
    off = result["off_row"]
    assert off["llm_calls"] == int(erased) + 1 and off["calls"][-1] == "propose_hypotheses_and_inquiries"
    assert not off.get("solver_errors") and off["solver_id"] != law.node_id
    assert [event["source_slot"] for event in off["dispatch_events"]] == ["proposed_trial"]


def test_predecision_pending_bridge_and_refuted_scope_are_not_positive_support():
    arena = TxRecoveryArena([TxEpisodeSpec(eid, i, "sample", 2, 1)
                             for i, eid in enumerate(("first", "second"))])
    engine = RHT2DEngine(arena, seed=101)
    first = engine.run_episode("first")
    law = engine.graph.nodes[first["solver_id"]]
    method = engine._methods["sample"]
    w = engine._open_window("second")
    key = engine._negative_bridge_key(w)
    engine._pending_bridge_recheck.add(key)
    engine._passive_methods[engine._representation_scope(w.view)] = method, law
    pending = deepcopy(engine).run_episode_with_counterfactual("second", fork_off=False)
    assert pending["offer"]["role"] == "method" and pending["gate_decision"]["C_i"]
    assert pending["off_row"] is None
    engine._pending_bridge_recheck.discard(key)
    del engine._passive_methods[engine._representation_scope(w.view)]
    law.status = EvidenceStatus.REFUTED_IN_SCOPE
    historical = engine.run_episode_with_counterfactual("second", fork_off=False)
    assert historical["gate_decision"]["C_i"] and not historical["gate_decision"]["allow"]


class _IncompletePredicate(ScriptedProposer):
    def invent_probe_and_predicate(self, bundle):
        return {**super().invent_probe_and_predicate(bundle),
                "predicate_code": "def extract_features(public): return {'complete': False}"}


class _FreshPassivePair(_IncompletePredicate):
    def propose_horizontal_revision(self, bundle):
        assert bundle["observations"] == {"bridge_consistent": False}
        return {"predicate_code": """def extract_features(public):
    return {'complete': True, 'choice': list(public['available_actions'][:public['action_budget']])}""",
                "solver_code": "def solve(public, features, probe_results): return features['choice']"}


def test_host_coverage_allows_fresh_passive_pair_without_reopening_replica():
    arena = HyperProtoArena.build_standard_stream(101)
    engine = RHT2DEngine(arena, seed=101, proposer=_FreshPassivePair(), applicability_gate_v3=True)
    row = engine.run_episode("ep_09")
    assert row["passive_pair_revision"] and not row["abstained"]
    assert [r["kind"] for r in row["receipts"]].count("predicate") == 2
    assert row["bridge_negative_hit"] and row["decision_evidence"]["paid_receipts"] == ()
    assert [event["method"] for event in arena.open_replica("ep_09").history] == ["check_bridge_probe"]


def test_analyzer_replays_on_history_and_rejects_fabricated_offers(tmp_path):
    driver.main(["--mode", "scripted", "--arenas", "hyper_proto", "--seeds", "101",
                 "--output-dir", str(tmp_path), "--quiet"])
    path = tmp_path / "hyper_proto/seed_101/counterfactuals.jsonl"
    original = _lines(path)
    assert analyzer.analyze(tmp_path)["integrity"]["complete"]
    first, second = original[:2]
    assert not first["eligible"] and first["committed_assets"] and second["gate_decision"]["allow"]

    def reject(index, message, **edits):
        rows = original.copy()
        rows[index] = dict(rows[index], **edits)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        audit = analyzer.analyze(tmp_path)["integrity"]
        assert not audit["complete"] and any(message in error for error in audit["errors"]), audit

    gate = second["gate_decision"]
    reject(1, "inconsistent gate", gate_decision=dict(gate, allow=False))
    # Both forgeries satisfy the boolean equation and still fail independent replay.
    reject(1, "gate replay", gate_decision=dict(gate, D_i=True, allow=False, g_i=0,
                                               reasons=["unseen_action_budget"]))
    reject(1, "gate replay", gate_decision=dict(gate, H_pos=False, allow=False, g_i=0,
                                               reasons=["no_compatible_success"]))
    reject(1, "gate replay", gate_decision=dict(gate, reasons=["fabricated"]))
    reject(1, "gate replay", x_i=dict(second["x_i"], action_budget=999))
    reject(1, "prior ON provenance", offer=dict(second["offer"], identity="unknown"))
    reject(1, "prior ON provenance", offer=dict(second["offer"], impl_digest=canonical_sha256("unknown")))
    # A future registration must be rejected even if its digest is already known.
    future = next(asset for row in original[2:] for asset in row["settled_assets"]
                  if asset["role"] == "method" and asset["impl_digest"] == second["offer"]["impl_digest"])
    reject(1, "prior ON provenance", offer={**second["offer"], **future})
    winners = deepcopy(first["committed_assets"])
    method = next(asset for asset in winners if asset["role"] == "method")
    reject(0, "committed asset", committed_assets=[asset for asset in winners if asset is not method])
    method["evidence_mode"] = "active"
    reject(0, "gate replay", committed_assets=winners)
    method["impl_digest"] = canonical_sha256("absent")
    reject(0, "committed asset", committed_assets=winners)
    # A fabricated registration still needs corroboration by an ON receipt,
    # even if the stream and provenance are changed together.
    bogus = dict(role="method", identity="nonexistent", impl_digest=canonical_sha256("fabricated"))
    settled = [*first["settled_assets"], bogus]
    reject(0, "settled asset lineage", settled_assets=settled)
    provenance_path = path.with_name("provenance.json")
    provenance = _read(provenance_path)
    provenance["settled_assets"][first["episode_id"]] = settled
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    reject(0, "missing ON receipt", settled_assets=settled)


def test_live_schedule_rejects_other_positive_seeds_before_pool_creation(tmp_path, monkeypatch):
    args = ["--mode", "live", "--output-dir", str(tmp_path)]
    assert driver.parse_args(args).seeds == [111, 112, 113, 114]
    assert driver.parse_args([*args, "--seeds", "111,114"]).max_episodes == 160
    monkeypatch.setattr(driver, "_RecordingPool", lambda *_a, **_k: pytest.fail("opened account pool"))
    for seeds in ("101", "110,111", "114,115", "999"):
        with pytest.raises(SystemExit):
            driver.main([*args, "--seeds", seeds])
    assert not list(tmp_path.iterdir())


def test_live_reservation_cannot_be_retried_in_another_output(tmp_path, monkeypatch, mock_pool_args):
    def interrupt(self):
        raise RuntimeError("interrupted before a physical call")

    monkeypatch.setattr(driver._Stream, "execute", interrupt)
    assert driver.main(mock_pool_args)["incomplete"] == 1
    other = tmp_path / "other"
    second = mock_pool_args.copy()
    second[second.index("--output-dir") + 1] = str(other)
    with pytest.raises(RuntimeError, match="already reserved"):
        driver.main(second)
    assert not (other / "hyper_proto").exists()
    assert driver.main(mock_pool_args)["skipped_incomplete"] == 1


def test_live_pool_reconciliation_failure_survives_resume(tmp_path, monkeypatch, mock_pool_args):
    snapshot = driver._RecordingPool.snapshot_stats

    def inconsistent(pool):
        stats = snapshot(pool)
        if stats["a"]["calls"]:
            stats["a"]["calls"] += 1
        return stats

    with monkeypatch.context() as patch:
        patch.setattr(driver._RecordingPool, "snapshot_stats", inconsistent)
        with pytest.raises(RuntimeError, match="Pool accounting mismatch"):
            driver.main(mock_pool_args)
    stats = tmp_path / "account_pool_stats.json"
    summary = tmp_path / "run_summary.json"
    errors = _read(stats)["reconciliation_errors"]
    assert errors and _read(summary)["reconciliation_errors"] == errors
    assert not analyzer.analyze(tmp_path)["integrity"]["complete"]
    with pytest.raises(RuntimeError, match="Pool accounting mismatch"):
        driver.main(mock_pool_args)
    assert _read(stats)["reconciliation_errors"] == _read(summary)["reconciliation_errors"] == errors
    assert _read(summary)["executed_episodes"] == 0
    assert not analyzer.analyze(tmp_path)["integrity"]["complete"]


def test_release_journal_follows_actual_pool_release(tmp_path, monkeypatch, mock_pool_args):
    pool = driver._RecordingPool(["a"], accounts_root=tmp_path)
    alias = pool.acquire()
    append = driver._append_durable
    journal = tmp_path / "attempts.jsonl"

    def released(path, record):
        assert record["phase"] == "released"
        stats = pool.snapshot_stats()[alias]
        assert stats["in_flight"] == 0 and stats["ok"] == 1
        append(path, record)

    monkeypatch.setattr(driver, "_append_durable", released)
    attempt = driver._proposal.set(dict(returned=True, attempt_id="receipt"))
    branch = driver._branch.set((journal, "on", "first"))
    try:
        pool.release(alias, ok=True)
    finally:
        driver._branch.reset(branch)
        driver._proposal.reset(attempt)
    assert [e["phase"] for e in _lines(journal)] == ["released"]


def test_failed_pool_release_leaves_attempt_unreleased(tmp_path, monkeypatch, mock_pool_args):
    pool = driver._RecordingPool(["a"], accounts_root=tmp_path)
    alias = pool.acquire()
    journal = tmp_path / "attempts.jsonl"

    def interrupted(self, alias, **outcome):
        raise InterruptedError("release interrupted")

    monkeypatch.setattr(driver.CodexAccountPool, "release", interrupted)
    attempt = driver._proposal.set(dict(returned=True, attempt_id="receipt"))
    branch = driver._branch.set((journal, "on", "first"))
    try:
        with pytest.raises(InterruptedError, match="release interrupted"):
            pool.release(alias, ok=True)
    finally:
        driver._branch.reset(branch)
        driver._proposal.reset(attempt)
    assert pool.snapshot_stats()[alias]["in_flight"] == 1
    assert not journal.exists()


@pytest.mark.parametrize("interrupt", [OSError, BaseException])
def test_first_off_interruption_preserves_settled_on(tmp_path, monkeypatch, mock_pool_args, interrupt):
    unit = tmp_path / "hyper_proto/seed_111"
    append = driver._append_durable

    def crash_during_off(path, record):
        append(path, record)
        if path.name == "attempts.jsonl" and record["branch"] == "off":
            raise interrupt("OFF interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(driver, "_append_durable", crash_during_off)
        if interrupt is OSError:
            assert driver.main(mock_pool_args)["incomplete"] == 1
        else:
            with pytest.raises(BaseException, match="OFF interrupted"):
                driver.main(mock_pool_args)
    rows = _lines(unit / "trace.jsonl")
    assert [row["episode_id"] for row in rows] == ["ep_00", "ep_01"]
    assert len(_lines(unit / "counterfactuals.jsonl")) == 1
    resumed = driver.main(mock_pool_args)
    assert resumed["executed_episodes"] == 0 and resumed["skipped_incomplete"] == 1
    assert resumed["episodes"] == resumed["on_episodes"] == 2 and resumed["off_episodes"] == 0
    assert resumed["billed_calls"] == sum(row["llm_calls"] for row in rows)
    assert list(_read(unit / "provenance.json")["program_digests"]["on"]) == ["ep_00", "ep_01"]


def _repeated_public_view(*, erased=False, proposer=None):
    arena = TxRecoveryArena([TxEpisodeSpec(eid, i, "sample", 2, 1, checkpoint_erased=erased)
                             for i, eid in enumerate(("first", "second"))])
    engine = RHT2DEngine(arena, seed=101, proposer=proposer)
    first = engine._open_window("first")
    row = engine._continue_episode(first)
    assert row["passed"]
    return engine, first, engine.graph.nodes[row["solver_id"]]


class _ChangedRepresentation(ScriptedProposer):
    def invent_probe_and_predicate(self, bundle):
        proposal = super().invent_probe_and_predicate(bundle)
        proposal["predicate_code"] += "\n# fresh representation"
        return proposal


@pytest.mark.parametrize("cached", [True, False])
def test_offer_cannot_depend_on_a_later_proposal_or_measurement(cached):
    engine, first, law = _repeated_public_view(erased=True)
    first.method.predicate.status = EvidenceStatus.SUSPENDED
    if not cached:
        engine._methods.clear()
        engine._parameter_methods.clear()

    def run(proposer):
        branches = []

        def enter(branch, current):
            branches.append(branch)
            current.proposer = proposer

        result = deepcopy(engine).run_episode_with_counterfactual("second", branch_callback=enter)
        assert branches == (["on", "off"] if cached else ["on"])
        return result

    same, changed = run(ScriptedProposer()), run(_ChangedRepresentation())
    assert same["on_row"]["solver_id"] == law.node_id != changed["on_row"]["solver_id"]
    for key in ("snapshot_digest", "offer", "x_i", "eligible", "gate_decision"):
        assert same[key] == changed[key]
    assert same["eligible"] is cached
    if cached:
        assert same["offer"]["role"] == "registered_law"
        # The new predicate emitted the denied solver's code in its fresh bundle.
        off = changed["off_row"]
        committed, = [event for event in off["dispatch_events"] if event["committed"]]
        assert committed["source_slot"] == "pending_method"
        assert committed["digest"] == same["offer"]["impl_digest"]
        assert off["calls"] == ["invent_probe_and_predicate"]
    else:
        assert same["off_row"] is changed["off_row"] is same["offer"] is None


@pytest.mark.parametrize("invalid", ["incomplete", "refuted", "suspended"])
def test_invalid_promoted_policy_never_takes_precedence(invalid):
    proposer = _IncompletePredicate() if invalid == "incomplete" else ScriptedProposer()
    engine, first, law = _repeated_public_view(proposer=proposer)
    if invalid == "incomplete":
        assert not first.passive_complete
    else:
        law.status = EvidenceStatus.REFUTED_IN_SCOPE if invalid == "refuted" else EvidenceStatus.SUSPENDED
    engine._passive_methods[engine._representation_scope(first.view)] = first.method, law
    result = engine.run_episode_with_counterfactual("second")
    assert result["offer"]["role"] == "method"
    assert result["offer"]["identity"] == first.method.predicate.node_id
    assert not any(r["kind"] == "predicate" and r["subject_id"] == result["offer"]["identity"]
                   for r in result["off_row"]["receipts"])
    assert result["gate_decision"]["C_i"] == (invalid != "incomplete")
    assert not any(a["role"] == "promoted_passive" for a in result["committed_assets"])


def test_failed_diagonal_gets_no_credit_for_fresh_repair():
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), seed=101)
    initial = engine.run_episode_with_counterfactual("ep_00")
    assert not initial["eligible"]
    assert {a["role"] for a in initial["committed_assets"]} == {"method", "registered_law"}
    template = next(b for b in engine.graph.bridges.values() if isinstance(b, DiagonalInquiryTemplate))
    programs = template.postcondition_contract["programs"]
    programs["predicate_code"] = "def extract_features(public): return 1 / 0"
    repaired = engine.run_episode_with_counterfactual("ep_15")
    offer = ReuseOffer(**repaired["offer"])
    assert offer.role == "diagonal" and offer.impl_digest == canonical_sha256(programs)
    failed, winner = [r for r in repaired["on_row"]["receipts"] if r["kind"] == "predicate"]
    assert not failed["passed"] and winner["passed"] and repaired["on_row"]["passed"]
    assert not engine._applicability_ledger.support(offer, repaired["x_i"])
    method, = [a for a in repaired["committed_assets"] if a["role"] == "method"]
    assert method["impl_digest"] == winner["code_digest"] != failed["code_digest"]
    assert {a["role"] for a in repaired["committed_assets"]} == {"method", "registered_law"}
    following = engine.run_episode_with_counterfactual("ep_16")
    assert following["offer"]["impl_digest"] == method["impl_digest"]
    assert following["gate_decision"]["H_pos"] and following["gate_decision"]["allow"]


@pytest.mark.parametrize("erased", [False, True])
@pytest.mark.parametrize("evicted", [False, True])
def test_suspended_incumbent_exposes_matching_historical_trial_cache_before_on(erased, evicted):
    engine, first, law = _repeated_public_view(erased=erased)
    key = engine._trial_key(first)
    engine._trial_programs[key] = first.programs.copy()
    if evicted:
        first.method.failed_probe_code = first.programs.pop("probe_code")
        first.method.probe = None
        first.method.probe_error = "Probe returned no evidence"
    first.method.predicate.status = law.status = EvidenceStatus.SUSPENDED
    result = engine.run_episode_with_counterfactual("second")
    offer = result["offer"]
    assert offer["role"] == "trial_cache" and offer["identity"] == canonical_sha256(key)
    assert offer["impl_digest"] == law.claim.artifact_digest
    assert result["eligible"] and result["on_row"]["synthesis_deduplicated"]
    assert any(a["role"] == "trial_cache" and a["identity"] == offer["identity"]
               for a in result["committed_assets"])
    assert not result["off_row"].get("synthesis_deduplicated")
    assert result["off_row"]["llm_calls"] == result["on_row"]["llm_calls"] + 1


@pytest.mark.parametrize("utility,resolved", [(0, True), (1, False)])
def test_refuted_fallback_requires_resolved_positive_target(utility, resolved):
    engine = _paid_engine(x=2 if utility else 1)
    w = _paid_window(engine, utility=utility)
    old = _rival(engine, w, "BAC")
    old.status = EvidenceStatus.REFUTED_IN_SCOPE
    w.probes["resolved"] = resolved
    with pytest.raises(_Abstain, match="No grounded law"):
        engine._choose(w, engine._laws(w))
    assert not any(event["committed"] for event in w.row["dispatch_events"])


class _PartialMeasurement(ScriptedProposer):
    def invent_probe_and_predicate(self, bundle):
        return {**super().invent_probe_and_predicate(bundle),
                "probe_code": """def run_probe(replica, context):
    actions = ["a", "b"]
    if context["rivals"]:
        replica.reset()
        actions = ["c", "d"]
    replica.step_batch(actions)
    return {"resolved": True, "best_actions": actions}""",
                "solver_code": "def solve(public, features, probe_results): return ['c', 'd']"}


def _partial_engine(surface):
    pairs = ("ab", "cd", "cd")
    if surface is StatefulServiceArena:
        flows = tuple(ServiceFlow(str(i), tuple(pair), 2, ("route",)) for i, pair in enumerate(pairs))
        spec = ServiceIncidentSpec("partial", 0, "sample", tuple("abcd"), 2, 10., flows,
                                   hidden_flow_ids=frozenset("012"))
    else:
        tasks = [HyperTask(str(i), frozenset(pair), 2) for i, pair in enumerate(pairs)]
        spec = HyperEpisodeSpec("partial", 0, "sample", tuple("abcd"), 2, 10., tasks,
                                hidden_edge_mask=frozenset("012"))
    return RHT2DEngine(surface([spec]), seed=101, proposer=_PartialMeasurement(), applicability_gate_v3=True)


@pytest.mark.parametrize("surface", [HyperProtoArena, StatefulServiceArena])
def test_partial_unit_sample_cannot_override_optimal_unmeasured_solver(surface):
    engine = _partial_engine(surface)
    row = engine.run_episode("partial")
    probes = engine._cases[-1].probes
    assert probes["resolved"] and probes["observations"] == [{"actions": ["a", "b"], "utility": 1}]
    assert row["optimal"] and row["utility"] == 2 and row["actions"] == ["c", "d"]
    assert "paid_winner" not in row


def test_zero_tolerance_service_rivals_need_a_second_measurement():
    engine = _partial_engine(StatefulServiceArena)
    w = engine._open_window("partial")
    w.method = engine._method(w)
    engine._check_bridge(w)
    engine._probe(w)
    assert w.view.task_view.tolerance == 0 and w.probes["resolved"]
    rivals = [_rival(engine, w, move) for move in ("ab", "cd")]
    winner, solve = engine._choose(w, rivals)
    assert [o["utility"] for o in w.prior_observations] == [1, 2]
    assert winner is rivals[1] and solve.output == ["c", "d"]


def test_contract_bit_cannot_certify_an_unmeasured_rival_at_positive_tolerance():
    engine = _paid_engine()
    w = _paid_window(engine)
    assert "commit_bit" in w.semantics.public_contract()["api"]["step_batch"]
    w.view = replace(w.view, task_view=replace(w.view.task_view, tolerance=0.05))
    assert engine._paid_winner(w, chosen=tuple("BAC")) is None
    assert engine._paid_winner(w, rivals=[tuple("BAC"), tuple("ABC")]) is None


def test_direct_contradiction_needs_both_paid_measurements_in_current_observations():
    engine = _paid_engine()
    w = _paid_window(engine)
    loser = {"actions": list("BAC"), "utility": 0}
    prior = engine.ledger.get(w.observation_receipts[0])
    extra = replace(prior, receipt_id="second_measurement", sha256="",
                    output={"payload": {"observations": [loser]}})
    engine.ledger.append(extra)
    w.observation_receipts.append(extra.receipt_id)
    w.prior_observations.append(loser)
    w.probes["resolved"] = False
    assert engine._paid_winner(w, chosen=tuple("BAC")) is None
    w.probes["observations"].append(loser)
    assert engine._paid_winner(w, chosen=tuple("BAC")) == tuple("ABC")
    assert engine._paid_winner(w, chosen=tuple("ABC")) is None
    w.probes["observations"] = [loser]
    assert engine._paid_winner(w, chosen=tuple("BAC")) is None


@pytest.mark.parametrize("promotion", ["improved", "cheaper"])
@pytest.mark.parametrize("baseline", ["matched", "empty", "different_source", "incomparable"])
def test_upgrade_requires_comparable_source_receipts_on_every_path(promotion, baseline, monkeypatch):
    engine = _paid_engine()
    w = _paid_window(engine)
    law = _rival(engine, w, "ABC")
    solve = engine._solve(w, law.claim.artifact_code, law_id=law.node_id, source_slot="fixture")
    _, production = engine._commit(w, solve)
    cheaper = promotion == "cheaper"
    w.previous_probe_code = "previous"
    source = canonical_sha256(w.previous_probe_code)
    old = replace(production, receipt_id="old_result", episode_id="prior", sha256="", utility=int(cheaper),
                  passed=cheaper)
    probe = replace(w.receipt, receipt_id="old_probe", episode_id="prior", sha256="",
                    cost=w.receipt.cost + 1, code_digest=source)
    # Different measured actions mean 'broader' cannot explain promotion.
    observation = dict(actions=list("ABC" if cheaper else "BAC"), utility=int(cheaper))
    measurement = replace(engine.ledger.get(w.observation_receipts[0]), receipt_id="old_measurement",
                          subject_id=probe.receipt_id, episode_id="prior", sha256="",
                          code_digest=canonical_sha256("other") if baseline == "different_source" else source,
                          output={"payload": {"observations": [] if baseline == "empty" else [observation]}})
    receipts = (old, probe, measurement)
    for receipt in receipts:
        engine.ledger.append(receipt)
    if cheaper:
        w.row["local_probe_alternative"] = w.receipt.code_digest
    w.upgrade = PendingInquiryUpgrade(source, "new", tuple(r.receipt_id for r in receipts), "test")
    promoted = []
    monkeypatch.setattr(engine, "_finish_upgrade", lambda w, promote: promoted.append(promote))
    engine._evaluate_upgrade(w, production, DecisionLoss(0, 0, 0, baseline != "incomparable", True, False))
    assert promoted == [baseline == "matched"]
