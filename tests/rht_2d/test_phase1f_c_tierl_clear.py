"""Deterministic counterexamples from the independent Stage 1F-C audit."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
from math import nextafter
import subprocess
from unittest.mock import patch

import pytest

import test_phase1e_a_proof_and_credit as A
import test_phase1e_c_audit_clear as audit
import test_phase1f_a_bridge_and_passive as a
import test_phase1f_b_cow_invent_and_mapping as b
from rht_2d import PermissionTier, RHT2DEngine
from rht_2d.arenas import HyperProtoArena, TxRecoveryArena
from rht_2d.arenas.tx_recovery import TxEpisodeSpec
from rht_2d.fork_eval import _snapshot, evaluate_diagonal_snapshot_fork
from rht_2d.llm import CodexAccountPool, CodexCLIProposer
from rht_2d.sandbox import SafeCodeSandbox


def _worlds(arena):
    return list(arena.stream_summary(include_audit=True).audit_metadata.values())


@pytest.mark.parametrize("mode", ["flat_strong", "full_no_diag", "full", "vertical_only"])
def test_tx_negative_preserves_frozen_flat_control_and_seals_replica(mode):
    arena = a.AuditedArena(TxRecoveryArena.build_standard_stream(101))
    engine = RHT2DEngine(arena, mode)
    row = engine.run_episode("ep_09")
    arena.assert_sealed(row, 0.09)
    payload = engine._cases[-1].probes
    if mode == "flat_strong":
        assert payload == dict(a.NEGATIVE, control=row["bridge_control"])
    else:
        assert payload == a.NEGATIVE


def test_structural_extension_at_fixed_budgets_is_a_local_trial(monkeypatch):
    engine = b._budget_engine(budgets=[(3, 4)] * 3)
    specs = _worlds(engine.arena)
    specs[1] = _worlds(b._budget_engine(loss=True).arena)[1]
    engine.arena = HyperProtoArena(specs)
    original = engine.arena.observe_public

    def observe(eid):
        view = original(eid)
        if eid == "1":
            return replace(view, coarse_features=dict(view.coarse_features, new=1))
        return view

    monkeypatch.setattr(engine.arena, "observe_public", observe)
    first = engine.run_episode("0")
    law = engine.graph.nodes[first["solver_id"]]
    claim, proof = deepcopy(law.claim), deepcopy(law.justifications)
    loss = engine.run_episode("1")
    assert loss["solver_id"] == first["solver_id"] and loss["decision_loss"]["coverage_loss"] > 0
    assert b._committed(loss)["permission"] == PermissionTier.BOUNDED_TRIAL
    source, target = (case.features for case in engine._cases)
    assert engine.graph.proof.is_valid(law.node_id, source, PermissionTier.LOCAL_SOLVER_GUIDANCE)
    assert not engine.graph.proof.is_valid(law.node_id, target)
    selector, = [v for v in engine._bindings.values() if v.conditional]
    assert selector.node_id != law.node_id
    assert engine.graph.proof.is_valid(selector.node_id, target)
    assert not engine.graph.proof.is_valid(selector.node_id, source)
    last = engine.run_episode("2")
    assert last["solver_id"] == law.node_id and last["optimal"] and not last["llm_calls"]
    assert b._committed(last)["permission"] == PermissionTier.LOCAL_SOLVER_GUIDANCE
    assert law.claim == claim and law.justifications == proof
    assert law.claim.statement == "Proposed law"


def test_raw_calibration_cannot_cross_probe_budget():
    engine = b._budget_engine(budgets=[(2, 4), (2, 3)])
    visible, hidden = _worlds(engine.arena)
    engine.arena = HyperProtoArena([replace(visible, hidden_edge_mask=frozenset()), hidden])
    engine.proposer.programs.update(
        predicate_code='def extract_features(p): return dict(complete=bool(p["raw_passive_log"]))',
        probe_code="""def run_probe(r, c):
    if c["features"]["complete"]:
        r.read_channel("ch_0")
        return dict(resolved=True, best_actions=list("ab"), calibration=r.step_batch(list("ab")).payload)
    return dict(resolved=True, best_actions=c["calibration"]["selected_actions"])""")
    first, later = map(engine.run_episode, "01")
    assert first["calibration"]["selected_actions"] == list("ab")
    assert not first["calibration"]["host_certified"]
    assert "selected_actions" not in (later["calibration"] or {})
    assert any("selected_actions" in error for error in later["probe_errors"])
    assert later["probe_cost"] > 0 and later["decision_evidence"]["paid_receipts"]
    assert b._committed(later)["permission"] == PermissionTier.BOUNDED_TRIAL


@pytest.mark.parametrize("mode", ["full", "full_no_diag", "flat_strong"])
def test_certified_channel_can_cross_probe_budget_without_its_raw_siblings(mode):
    probe = """def run_probe(r, c):
    z = r.read_channel("ch_0").payload["encoded_signal"]
    if c["features"]["complete"]:
        paid = r.step_batch(list("ab")).payload
        return dict(resolved=True, calibration=dict(channel="ch_0", offset=1, raw=paid))
    cal = c["calibration"]
    if "raw" in cal or c["control_observations"] or not cal["host_certified"]:
        raise ValueError("wrong calibration scope")
    if cal["channel"] != "ch_0" or cal["offset"] != 1:
        raise ValueError("missing channel mapping")
    return dict(resolved=True, decoded=list("ab" if z else "cd"))"""
    target, _ = audit._calibration_target(mode, probe, 0.08)
    assert target["cal_reused"] and target["cal_helped"]
    assert "raw" not in target["calibration"]


def test_fork_shares_only_live_scheduler_when_all_accounts_are_occupied():
    pool = CodexAccountPool(["a", "b", "c"], per_account_concurrency=8, verify_auth=False)
    cli = CodexCLIProposer(account_pool=pool)
    engine = RHT2DEngine(TxRecoveryArena.build_standard_stream(101), proposer=cli)
    leases = [pool.acquire() for _ in range(24)]
    try:
        branch = _snapshot(engine)
        assert branch.proposer.account_pool is pool
        assert branch.proposer._lock is not cli._lock
        assert branch.proposer.call_ledger is not cli.call_ledger
        for name in ("graph", "health", "credit", "ledger", "_cases", "_bindings"):
            assert getattr(branch, name) is not getattr(engine, name)
        assert branch.graph.ledger is branch.sandbox.ledger is branch.ledger
        assert all(stat["in_flight"] == 8 for stat in pool.snapshot_stats().values())
    finally:
        for alias in leases:
            pool.release(alias)
    # Identity and empty counters make this a deterministic non-blocking acquisition.
    assert all(stat["in_flight"] == 0 for stat in pool.snapshot_stats().values())
    alias = branch.proposer.account_pool.acquire()
    try:
        assert pool.snapshot_stats()[alias]["in_flight"] == 1
    finally:
        pool.release(alias)


def test_passive_ancestry_excludes_active_productions_of_the_same_code():
    specs = _worlds(TxRecoveryArena.build_standard_stream(101))
    repeated = replace(specs[10], episode_id="again", step_index=11)
    arena = TxRecoveryArena([specs[i] for i in (5, 8, 9, 10)] + [repeated])
    engine = RHT2DEngine(arena, "full_no_diag")
    _, active, _, passive, again = map(engine.run_episode, arena.episode_ids())
    receipt = again["amortization_receipt"]
    assert receipt["origin_event"] == "passive_fallback"
    assert passive["solver_id"] == again["solver_id"] != active["solver_id"]
    assert active["amortization_receipt"]["executed_digest"] == receipt["executed_digest"]
    ancestors = [r for r in map(engine.ledger.get, receipt["ancestor_receipts"]) if r.kind == "production"]
    assert [(r.episode_id, r.subject_id) for r in ancestors] == [("ep_10", passive["solver_id"])]


def test_ancestry_keeps_roots_and_recent_support_with_bounded_row_size():
    engine = b._budget_engine(budgets=[(2, 4)] * 40)
    sizes, productions = [], []
    for i, eid in enumerate(engine.arena.episode_ids(), 1):
        row = engine.run_episode(eid)
        ids = row["amortization_receipt"]["ancestor_receipts"]
        assert len(ids) <= 12 and list(ids) == sorted(set(ids), key=engine.ledger.position)
        assert a.receipts(row, "solve")[0]["receipt_id"] in ids
        if i % 10 == 0:
            # Four current receipts leave room for the root and seven recent productions.
            assert set(ids).intersection(productions) == {productions[0], *productions[-7:]}
            sizes.append(len(json.dumps(row).encode()))
        productions.append(a.receipts(row, "production")[0]["receipt_id"])
    assert max(sizes) - min(sizes) < 128


@pytest.mark.parametrize("revision", ["whitespace", "comment", "same_failure"])
def test_repeated_passive_failure_funds_only_one_revision(revision):
    class Repeat(a.Repair):
        def propose_horizontal_revision(self, bundle):
            self.requests.append(bundle)
            return {"solver_code": {
                "whitespace": bundle["failed_code"] + "\n",
                "comment": "# rewritten\n" + bundle["failed_code"],
                "same_failure": 'def solve(p, f, r): return list("dc")',
            }[revision]}

    worlds = a.conflict_stream(shifted_from=9).arena.stream_summary(include_audit=True).audit_metadata
    failures = [replace(worlds["ep_09"], episode_id=f"failure_{i}", step_index=i) for i in range(9, 29)]
    arena = a.AuditedArena(HyperProtoArena([worlds["ep_00"], *failures]))
    proposer = Repeat(a.HEDGE, None)
    engine = RHT2DEngine(arena, "full", proposer)
    assert engine.run_episode("ep_00")["passed"]
    rows = [engine.run_episode(spec.episode_id) for spec in failures]
    proposer.assert_one_public_revision()
    assert rows[0]["actions"] == ["c", "d"] and not rows[0]["passed"]
    assert rows[1]["calls"] == ["propose_horizontal_revision"]
    assert all(not row["calls"] and row["abstained"] for row in rows[2:])
    assert all(row["revision_deduplicated"] for row in rows[1:])
    assert all(row["zero_new_evidence_revision_loops"] == 0 for row in rows)
    # Only a distinct program may run, and the same failed set buys no further attempt.
    assert bool(a.receipts(rows[1], "production")) == (revision == "same_failure")
    recovery, = engine._passive_recoveries.values()
    assert recovery.repair_attempts == 1
    assert len(recovery.unresolved_signatures) == 1


@pytest.mark.parametrize("repair_slot", [False, True])
def test_malformed_cold_bundle_never_forwards_a_bridge_as_solver(repair_slot):
    requests = []

    class BadSlot(A._Inquiry):
        def propose_hypotheses_and_inquiries(self, bundle):
            if "solver_errors" in bundle:
                requests.append(bundle)
                return {"solver_code": a.HEDGE}
            return {}

        def invent_probe_and_predicate(self, bundle):
            programs = a.ScriptedProposer._programs()
            return dict(programs, solver_code=programs["bridge_code"])

        def propose_horizontal_revision(self, bundle):
            requests.append(bundle)
            if repair_slot:
                return {"solver_code": "def outer():\n    def solve(p, f, r): return []"}
            return {"solver_code": a.HEDGE}

    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(104), "full", BadSlot())
    row = engine.run_episode("ep_09")
    assert len(requests) == 1 + int(repair_slot)
    assert all(request["failed_code"] == "" for request in requests)
    bundle = requests[0]
    assert bundle["failed_code"] == bundle["programs"]["solver_code"] == ""
    assert bundle["observations"] == a.NEGATIVE
    assert row["passed"] and row["bridge_consistent"] is False


def test_cold_fork_tracks_indirect_template_consumption_by_solver():
    class Indirect(A._Inquiry):
        def abstract_diagonal_template(self, bundle):
            return dict(self.programs, template={"strategy": "cd"}, probe_code="""def run_probe(r, c):
    r.step_batch(list("ab"))
    return dict(resolved=True, memo=c["template"])""")

        def propose_hypotheses_and_inquiries(self, bundle):
            if bundle["public"]["episode_id"] == "0":
                return self.programs
            return dict(solver_code='def solve(p, f, r): return list(r["memo"].get("strategy", "ab"))')

    specs = A._hidden_sets().stream_summary(include_audit=True).audit_metadata
    arena = HyperProtoArena([replace(specs["0"], step_index=14),
                             replace(specs["1"], step_index=15, family_tag="target")])
    engine = RHT2DEngine(arena, "full", Indirect(probe=A._STRONG))
    engine.run_episode("0")
    fork = evaluate_diagonal_snapshot_fork(engine, arena, ["1"])
    assert not fork["warm_start_target_contact"] and fork["delta_metadata"] > 0
    for arm, hit, actions in [("F_10", True, "cd"), ("F_sham", False, "ab")]:
        cell = fork[arm]
        assert cell["episodes"][0]["actions"] == list(actions)
        assert cell["template_lookup_attempted"]
        assert cell["read_template_metadata"] is cell["template_value_hit"] is hit
        assert cell["template_value_miss"] is not hit


@pytest.mark.parametrize("entry", ["run_probe", "extract_features"])
def test_template_content_reads_and_exports_exclude_host_error_formatting(entry):
    sandbox = SafeCodeSandbox()
    context = {"template": {"items": [42]}}
    live = entry == "run_probe"
    args = (A._hidden_sets().open_replica("0"), context) if live else (context,)
    signature = f"def {entry}({'r, c' if live else 'c'}):"
    failed, _ = sandbox.execute(signature + " raise ValueError(c)", entry, *args)
    assert failed.error_kind == "execution_error" and "ValueError" in failed.error_detail
    assert not failed.template_accesses and not failed.template_access_summary

    code = signature + """
    t = c["template"]
    s = t["items"]
    return dict(memo=t, seq=s, a=repr(t), b=t=={"items": [42]}, c=repr(s), d=s==[42])"""
    receipt, out = sandbox.execute(code, entry, *args)
    assert receipt.passed and out["b"] and out["d"]
    summary = receipt.template_access_summary
    assert summary["operations"] == {"getitem": 1, "repr": 2, "eq": 2, "export": 2}
    assert summary["total_events"] == summary["hit_count"] == 7
    assert {tuple(e["path"]) for e in summary["export_events"]} == {(), ("items",)}
    assert all(e["kind"] == "value_hit" for e in (*receipt.template_accesses, *summary["export_events"]))
    assert sandbox.ledger.verify(receipt.receipt_id)


def test_repeated_template_reads_have_bounded_samples_and_exact_totals():
    sandbox = SafeCodeSandbox()
    replica = A._hidden_sets().open_replica("0")
    code = """def run_probe(r, c):
    t = c["template"]
    for i in range(2500):
        t.get("strategy")
    len(t)
    for i in range(100):
        t.get(str(i))
    return {}"""
    receipt, _ = sandbox.execute(code, "run_probe", replica, {"template": {"strategy": "cd"}},
                                 package_digest="a" * 64)
    assert receipt.passed
    summary = receipt.template_access_summary
    assert summary["total_events"] == 2601 and summary["truncated"]
    assert (summary["hit_count"], summary["miss_count"], summary["shape_count"]) == (2500, 100, 1)
    assert summary["operations"] == {"get": 2600, "len": 1}
    assert summary["keys_hit"] == ["strategy"] and summary["keys_missed"] == list(map(str, range(64)))
    assert len(receipt.template_accesses) + len(summary["export_events"]) <= 64
    assert len(json.dumps(asdict(receipt)).encode()) < 8000
    assert sandbox.ledger.verify(receipt.receipt_id)


@pytest.mark.parametrize("budget,price,authorized", [(0, 100, False), (0, 0.2, False), (4, 100, False), (4, 0.2, True)])
def test_malformed_invention_needs_a_fresh_engine_authorization(budget, price, authorized):
    arena = HyperProtoArena([replace(b._burst_specs()[0], probe_budget=budget)])
    cli = CodexCLIProposer(executable="mock-cli")
    engine = RHT2DEngine(arena, "full", cli, llm_call_cost=price)
    replies = [subprocess.CompletedProcess([], 0, x) for x in ("{}", "malformed", "{}")]
    with patch("subprocess.run", side_effect=replies) as run, \
            patch.object(engine, "_valuable_recovery", wraps=engine._valuable_recovery) as gate:
        row = engine.run_episode("burst_16")
    assert row["invent_attempts"] == 1 + int(authorized)
    assert cli.call_count == run.call_count == row["llm_calls"] == 2 + int(authorized)
    assert row["llm_cost"] == pytest.approx(price * run.call_count)
    assert row["receipts"] == []
    assert row["invention_validation"] == dict(call_index=1, error_kind="malformed_json")
    if authorized:
        gate.assert_called_once()
        prompt = run.call_args.kwargs["input"]
        assert "\nRetry." not in prompt
        assert "malformed JSON" in json.loads(prompt.split("Input data\n", 1)[1])["probe_error"]


@pytest.mark.parametrize("stderr", ["rate limit", "unknown option --output-schema"])
def test_invention_cap_also_covers_pool_failover_and_schema_fallback(stderr):
    pool = CodexAccountPool(["a", "b"], verify_auth=False)
    cli = CodexCLIProposer(executable="mock-cli", account_pool=pool, structured_output=True)
    failed = subprocess.CompletedProcess([], 1, stdout="", stderr=stderr)
    with patch("subprocess.run", return_value=failed) as run, pytest.raises(RuntimeError):
        cli.invent_probe_and_predicate({"mode": "full", "remaining_llm_calls": 2})
    assert run.call_count == cli.call_count == 1
    assert all(stat["in_flight"] == 0 for stat in pool.snapshot_stats().values())


@pytest.mark.parametrize("method", ["invent_probe_and_predicate", "abstract_diagonal_template",
                                    "propose_hypotheses_and_inquiries", "propose_horizontal_revision"])
def test_whole_prompt_utf8_cap_including_retry_and_contract(method):
    arena = HyperProtoArena.build_standard_stream(104)
    bundle = dict(public=asdict(arena.observe_public("ep_00")), arena_contract=arena.semantics().public_contract(),
                  remaining_llm_calls=2, mode="full")
    if method == "invent_probe_and_predicate":
        bundle["failed_probe"] = "x" * 22_000
        bundle = RHT2DEngine._bounded_proposal(bundle)
    elif method == "abstract_diagonal_template":
        bundle["programs"] = dict(probe_code="x" * 9500, predicate_code="y" * 3800, solver_code="z" * 3400)
    else:
        bundle["prior_observations"] = [dict(label="測定", utility=1.0)] * 1000
    replies = [subprocess.CompletedProcess([], 0, x) for x in ("malformed", "{}")]
    propose = getattr(CodexCLIProposer(executable="mock-cli"), method)
    with patch("subprocess.run", side_effect=replies) as run:
        if method == "invent_probe_and_predicate":
            with pytest.raises(RuntimeError, match="malformed JSON"):
                propose(bundle)
            run.assert_called_once()
        else:
            propose(bundle)
            assert run.call_count == 2
    prompts = [call.kwargs["input"] for call in run.call_args_list]
    assert all(len(prompt.encode("utf-8")) <= 24_000 for prompt in prompts)
    first = prompts[0]
    header, payload = first.split("Input data\n", 1)
    assert "Strict sandbox Python rules" in header and "Public data contract" in header
    data = json.loads(payload)
    assert data["prompt_truncated"]
    assert data["arena_contract"] == json.loads(json.dumps(bundle["arena_contract"]))
    assert data["public"] == json.loads(json.dumps(bundle["public"]))
    if "programs" in bundle:
        assert data["programs"]["probe_code"] == bundle["programs"]["probe_code"]
        assert data["programs"]["predicate_code"] == bundle["programs"]["predicate_code"]
        assert "solver_code" in bundle["programs"]
    if "prior_observations" in bundle:
        assert 0 < len(data["prior_observations"]) < len(bundle["prior_observations"])


@pytest.mark.parametrize("mode", A._ARMS)
def test_unready_calibration_and_controls_stay_in_their_public_schema_and_budget(mode, monkeypatch):
    source, extended, cheaper = _worlds(b._budget_engine(budgets=[(2, 4), (2, 4), (2, 3)]).arena)
    arena = HyperProtoArena([replace(source, hidden_edge_mask=frozenset()), extended, cheaper])
    original = arena.observe_public

    def observe(eid):
        view = original(eid)
        if eid == extended.episode_id:
            return replace(view, coarse_features=dict(view.coarse_features, new=1))
        return view

    monkeypatch.setattr(arena, "observe_public", observe)
    proposer = A._Inquiry(probe="""def run_probe(r, c):
    if c["features"]["complete"]:
        r.read_channel("ch_0")
        paid = r.step_batch(list("ab")).payload
        return dict(resolved=True, best_actions=list("ab"), calibration=dict(paid, channel="ch_0", offset=7))
    if not c["calibration"] and not c["control_observations"]:
        r.step_batch(list("ab"))
    return dict(resolved=True, best_actions=list("ab"))""")
    proposer.programs["predicate_code"] = 'def extract_features(p): return dict(complete=bool(p["raw_passive_log"]))'
    engine = RHT2DEngine(arena, mode, proposer)
    first, changed_schema, changed_budget = map(engine.run_episode, "012")
    assert first["control_acquired"] and not first["cal_certified"]
    assert first["calibration"]["selected_actions"] == list("ab")
    for target in (changed_schema, changed_budget):
        assert not target["calibration"] and target["probe_cost"] == pytest.approx(0.06)
        assert target["decision_evidence"]["paid_receipts"]


@pytest.mark.parametrize("mode", A._ARMS)
def test_cross_budget_certificate_exposes_only_the_canonical_pair_offset(mode):
    probe = """def run_probe(r, c):
    z = r.read_channel("ch_0").payload["encoded_signal"]
    if c["features"]["complete"]:
        paid = r.step_batch(list("ab")).payload
        offset = 1 if paid["utility"] else 7
        return dict(resolved=True, calibration=dict(channel="ch_0", offset=offset))
    cal = c["calibration"]
    return dict(resolved=True, decoded=list("ab" if z else "cd"), calibration=cal)"""
    target, _ = audit._calibration_target(mode, probe, 0.08)
    assert target["calibration"]["offset"] == 1
    assert target["cal_reused"] and target["cal_helped"]


@pytest.mark.parametrize("budget,attempts", [(0.08, 1), (0.12, 1), (0.1299999995, 1), (0.13, 2)])
def test_cold_second_invention_requires_both_canary_and_probe_budget(budget, attempts):
    arena = HyperProtoArena([replace(b._burst_specs()[0], probe_budget=budget)])
    cli = CodexCLIProposer(executable="mock-cli")
    replies = [subprocess.CompletedProcess([], 0, x) for x in ("{}", "malformed", "{}")]
    with patch("subprocess.run", side_effect=replies) as run:
        row = RHT2DEngine(arena, "full", cli).run_episode("burst_16")
    assert row["invent_attempts"] == row["calls"].count(b._INVENT) == attempts
    assert cli.call_count == run.call_count == 1 + attempts


def test_cold_fork_probe_exception_cannot_supply_template_metadata_to_repair():
    class Repair(A._Inquiry):
        def abstract_diagonal_template(self, bundle):
            return dict(self.programs, template={"strategy": "cd"},
                        probe_code='def run_probe(r, c): raise ValueError(c["template"])')

        def invent_probe_and_predicate(self, bundle):
            return dict(probe_code=A._STRONG if "cd" in bundle.get("probe_error", "") else A._WEAK)

    specs = _worlds(A._hidden_sets(2))
    arena = HyperProtoArena([replace(specs[0], step_index=14),
                             replace(specs[1], step_index=15, family_tag="target")])
    engine = RHT2DEngine(arena, "full", Repair(probe=A._STRONG))
    engine.run_episode("0")
    fork = evaluate_diagonal_snapshot_fork(engine, arena, ["1"])
    assert not fork["warm_start_target_contact"] and fork["delta_metadata"] == 0
    for cell in (fork["F_10"], fork["F_sham"]):
        row, = cell["episodes"]
        assert row["probe_errors"] == ["ValueError: <TemplateView>"] and row["actions"] == list("ab")
        assert not cell["template_lookup_attempted"] and not cell["read_template_metadata"]


@pytest.mark.parametrize(
    "atom_cost,budget,attempts,passed",
    [
        (0.15, 0.44, 1, False),
        (0.15, 0.4499999995, 1, False),
        (0.15, 3 * 0.15, 2, True),
        (0.15, 0.45, 2, True),
        (0.15, 0.89, 2, True),
        (0.125, nextafter(0.375, 0), 1, False),
        (0.125, 0.375, 2, True),
        (1 / 12, 0.25, 2, True),
        (1 / 15, 0.40, 1, False),
    ],
)
def test_reserve_target_tx_recovery_skips_canary_surcharge(atom_cost, budget, attempts, passed):
    spec = TxEpisodeSpec("test", 0, "synthetic", 2, 1, checkpoint_erased=True,
                         probe_budget=budget, atom_cost=atom_cost)
    arena = TxRecoveryArena([spec])
    valid_proposal = json.dumps({
        "predicate_code": "def extract_features(public): return {'complete': False}",
        "bridge_code": "def check_bridge(replica, payload): return payload['replica_commit'] == payload['production_commit']",
        "probe_code": (
            "def run_probe(replica, context):\n"
            "    word = ['A', 'B', 'C']\n"
            "    res = replica.step_batch(word)\n"
            "    return {'resolved': bool(res.ok), 'best_actions': word, "
            "'observations': [{'actions': word, 'utility': float(res.payload.get('utility', 0.0))}] if res.ok else []}\n"
        ),
        "solver_code": "def solve(p, f, r): return list(r.get('best_actions') or ['A', 'B', 'C'])",
    })
    cli = CodexCLIProposer(executable="mock-cli")
    replies = iter(["{}", "malformed", valid_proposal])
    original_run = subprocess.run

    def run_mock(command, *args, **kwargs):
        if command[0] == "mock-cli":
            return subprocess.CompletedProcess(command, 0, next(replies, "{}"))
        return original_run(command, *args, **kwargs)

    with patch("subprocess.run", side_effect=run_mock):
        row = RHT2DEngine(arena, "full", cli).run_episode("test")
    assert row["invent_attempts"] == attempts
    assert row["passed"] is passed
    assert row["bridge_tested"] is False
    assert row["probe_cost"] == pytest.approx(3 * atom_cost if passed else 0.0)


@pytest.mark.parametrize(
    "atom_cost,prefix,budget,attempts,passed",
    [
        (1 / 15, ["A"], 0.4766666666666667, 2, True),
        (1 / 18, ["A", "B"], nextafter(0.4544444444444444, 0), 1, False),
    ],
)
def test_prior_tx_spend_uses_exact_decimal_accounting(atom_cost, prefix, budget, attempts, passed):
    spec = TxEpisodeSpec("test", 0, "synthetic", 2, 1, checkpoint_erased=True,
                         probe_budget=budget, atom_cost=atom_cost)
    arena = TxRecoveryArena([spec])
    prefix_probe = json.dumps({
        "predicate_code": "def extract_features(public): return {'complete': False}",
        "bridge_code": "def check_bridge(replica, payload): return payload['replica_commit'] == payload['production_commit']",
        "probe_code": (
            f"def run_probe(replica, context):\n"
            f"    replica.step_batch({prefix!r})\n"
            f"    replica.reset()\n"
            f"    return {{'resolved': False, 'observations': []}}\n"
        ),
        "solver_code": "def solve(p, f, r): return list(r.get('best_actions') or ['A', 'B', 'C'])",
    })
    second_probe = json.dumps({
        "probe_code": (
            "def run_probe(replica, context):\n"
            "    word = ['A', 'B', 'C']\n"
            "    res = replica.step_batch(word)\n"
            "    return {'resolved': bool(res.ok), 'best_actions': word, "
            "'observations': [{'actions': word, 'utility': float(res.payload.get('utility', 0.0))}] if res.ok else []}\n"
        ),
    })
    cli = CodexCLIProposer(executable="mock-cli")
    replies = iter(["{}", prefix_probe, second_probe])
    original_run = subprocess.run

    def run_mock(command, *args, **kwargs):
        if command[0] == "mock-cli":
            return subprocess.CompletedProcess(command, 0, next(replies, "{}"))
        return original_run(command, *args, **kwargs)

    with patch("subprocess.run", side_effect=run_mock):
        row = RHT2DEngine(arena, "full", cli).run_episode("test")
    assert row["invent_attempts"] == attempts
    assert row["passed"] is passed
    assert row["bridge_tested"] is True
    assert not any(item.get("error") == "probe_budget_exceeded"
                   for item in arena.open_replica("test").inspect_state()["history"])
