"""Stage 1F-B. Exercise scoped reuse, physical billing and attribution with real receipts."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
import json
import subprocess

import pytest

import test_phase1e_a_proof_and_credit as A
import test_phase1e_b_shadow_and_cost as shadow
from rht_2d import (
    AmortizationReceipt, Artifact, ArtifactKey, EvidenceStatus, LocalBinding, PermissionTier,
    RHT2DEngine, canonical_sha256,
)
from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask, TxRecoveryArena
from rht_2d.engine import _Window
from rht_2d.fork_eval import evaluate_diagonal_snapshot_fork
from rht_2d.llm import CodexCLIProposer, ScriptedProposer
from rht_2d.sandbox import SafeCodeSandbox, TemplateSequence, TemplateView, _json_data


_INVENT = "invent_probe_and_predicate"
_UNIVERSAL = """def run_probe(r, c):
    p = c["public"]
    a = p["available_actions"][:p["action_budget"]]
    r.step_batch(a)
    return dict(resolved=True, best_actions=a)
"""


def _budget_engine(probe=_UNIVERSAL, *, budgets=((2, 4), (3, 4), (2, 4)), loss=False, upgrade=None):
    specs = []
    for i, (k, price) in enumerate(budgets):
        pairs = ("ab", "ad", "ad") if loss and k == 3 else ("ab",)
        tasks = [HyperTask(str(j), frozenset(pair), 2) for j, pair in enumerate(pairs)]
        specs.append(HyperEpisodeSpec(str(i), i, "budget", tuple("abcd"), k, price, tasks,
                                      hidden_edge_mask=frozenset(t.task_id for t in tasks)))
    return RHT2DEngine(HyperProtoArena(specs), "full_no_diag", A._Inquiry(probe=probe, upgrade=upgrade or probe))


def _bindings(engine, role, digest):
    return {params: binding for (scope, params, code), binding in engine._bindings.items()
            if scope[-1] == role and code == digest}


def _committed(row):
    selected, = [d for d in row["dispatch_events"] if d["committed"]]
    return selected


def test_universal_source_reexecutes_with_fresh_paid_evidence_and_local_authority():
    engine = _budget_engine()
    first = engine.run_episode("0")
    unseen = dict(engine._cases[0].features, action_budget=3)
    assert engine.graph.proof.is_valid("law:3", unseen, PermissionTier.BOUNDED_TRIAL)
    for key in ("law_id", "probe_id", "predicate_id"):
        node_id = first["decision_evidence"][key]
        assert not engine.graph.proof.is_valid(node_id, unseen, PermissionTier.LOCAL_SOLVER_GUIDANCE)
    rows = [first, engine.run_episode("1"), engine.run_episode("2")]
    assert [r["utility"] for r in rows] == [1, 1, 1]
    assert [r["llm_calls"] for r in rows] == [1, 0, 0]
    assert [r["resynthesis_count"] for r in rows] == [1, 0, 0]
    assert {r["solver_id"] for r in rows} == {"law:3"}
    assert [_committed(r)["permission"] for r in rows] == [2, 2, 3]
    assert [r["probe_cost"] for r in rows] == pytest.approx([0.15, 0.06, 0.06])
    assert len({r["decision_evidence"]["paid_receipts"][0] for r in rows}) == 3
    for row in rows:
        paid, = row["decision_evidence"]["seen_receipts"]
        assert engine.ledger.get(paid).episode_id == row["episode_id"]
        assert engine.arena.open_replica(row["episode_id"]).spent_cost == row["probe_cost"]
    first_production = engine._cases[0].production.receipt_id
    proofs = engine.graph.proof.grounded(engine._cases[1].features)["law:3"]
    assert proofs and all(p.permission_tier == 3 and first_production not in p.assumptions
                          and engine._cases[1].production.receipt_id in p.assumptions for p in proofs)
    a, b, c = engine.credit.settlements
    assert a.regime == c.regime != b.regime
    assert first_production not in rows[1]["amortization_receipt"]["ancestor_receipts"]
    assert first_production in rows[2]["amortization_receipt"]["ancestor_receipts"]
    assert len(engine.credit.assets) == 2
    assert {entry.build_step for entry in engine.credit.assets.values()} == {0, 1}
    for role in ("predicate", "probe", "solver"):
        candidates, = [c for s, c in engine._candidates.items() if s[-1] == role]
        artifact, = candidates.values()
        assert isinstance(artifact, Artifact) and artifact.digest == canonical_sha256(artifact.code)
        with pytest.raises(FrozenInstanceError):
            artifact.code = "changed"
        bindings = _bindings(engine, role, artifact.digest)
        assert set(bindings) == {(2, 4), (3, 4)}
        for params, binding in bindings.items():
            assert isinstance(binding, LocalBinding) and binding.parameter_scope == params
            assert binding.support_receipts and not binding.failures
            for rid in binding.support_receipts:
                view = engine.arena.observe_public(engine.ledger.get(rid).episode_id)
                assert params == (view.action_budget, view.probe_budget)


@pytest.mark.parametrize("middle", [(3, 4), (2, 2)])
def test_probe_failure_only_evicts_the_current_parameter_binding(middle):
    code = _UNIVERSAL.replace("    r.step_batch(a)", """    if p["action_budget"] == 3 or p["probe_budget"] < 3:
        return c["missing"]
    r.step_batch(a)""")
    engine = _budget_engine(code, budgets=[(2, 4), middle, (2, 4)])
    first = engine.run_episode("0")
    original = engine._methods["budget"]
    lens, bundle = original.probe, deepcopy(original.programs)
    failed = engine.run_episode("1")
    assert failed["abstained"] and failed["amortization_receipt"] is None
    assert "missing" in failed["probe_errors"][0]
    assert engine._methods["budget"] is original
    assert original.programs == bundle and original.probe is lens and not original.probe_error
    bindings = _bindings(engine, "probe", canonical_sha256(code))
    assert bindings[middle].failures and not bindings[2, 4].failures
    last = engine.run_episode("2")
    assert [row["utility"] for row in (first, failed, last)] == [1, 0, 1]
    assert last["llm_calls"] == 0 and last["solver_id"] == first["solver_id"]


def test_coverage_loss_only_demotes_local_selector_and_schedules_upgrade():
    stronger = _UNIVERSAL.replace('    return dict', '''    r.reset()
    a = list("abd")
    r.step_batch(a)
    return dict''')
    engine = _budget_engine(loss=True, budgets=[(2, 4), (3, 4), (2, 4), (3, 4)], upgrade=stronger)
    first = engine.run_episode("0")
    original = engine.graph.nodes[first["solver_id"]]
    assert original.node_id == "law:3" and original.claim.permission_tier == 3
    claim, proof = deepcopy(original.claim), deepcopy(original.justifications)
    loss = engine.run_episode("1")
    assert loss["decision_loss"]["coverage_loss"] > 0 and loss["conditional_selector"]
    assert loss["queued_probes"] == [canonical_sha256(stronger)]
    bindings = _bindings(engine, "solver", original.claim.artifact_digest)
    local = bindings[3, 4]
    assert local.conditional and local.permission_tier == PermissionTier.BOUNDED_TRIAL
    selector = engine.graph.nodes[local.node_id]
    assert selector is not original and selector.claim.statement == "conditional_selector"
    assert not engine.graph.proof.is_valid(selector.node_id, engine._cases[0].features)
    assert engine.graph.proof.is_valid(selector.node_id, engine._cases[1].features)
    assert not engine.graph.proof.is_valid(original.node_id, engine._cases[1].features)
    last = engine.run_episode("2")
    assert last["solver_id"] == original.node_id and _committed(last)["permission"] == 3
    assert original.claim == claim and original.justifications == proof
    assert last["optimal"] and not last["llm_calls"] and "probe_upgrade" not in last
    upgraded = engine.run_episode("3")
    assert upgraded["optimal"] and upgraded["probe_upgrade"]["promoted"]
    assert upgraded["solver_id"] == selector.node_id and _committed(upgraded)["permission"] == 2
    assert original.claim == claim and original.justifications == proof


@pytest.mark.parametrize("role", ["predicate", "solver"])
def test_execution_error_preserves_code_at_the_original_budget(role):
    engine = _budget_engine()
    code = ('def extract_features(p): return p["missing"] if p["action_budget"] == 3 else dict(complete=False)'
            if role == "predicate" else
            'def solve(p, f, r): return p["missing"] if p["action_budget"] == 3 else r["best_actions"]')
    engine.proposer.programs[role + "_code"] = code
    first, failed, last = [engine.run_episode(eid) for eid in engine.arena.episode_ids()]
    assert failed["abstained"] and failed[role + "_errors"]
    bindings = _bindings(engine, role, canonical_sha256(code))
    assert bindings[3, 4].failures and not bindings[2, 4].failures
    assert first["solver_id"] == last["solver_id"] and last["optimal"] and last["llm_calls"] == 0
    assert _committed(last)["permission"] == PermissionTier.LOCAL_SOLVER_GUIDANCE


def test_scientific_mismatch_suspends_only_exact_parameters():
    code = _UNIVERSAL.replace("    return dict", """    if len(a) == 3:
        r.reset()
        r.step_batch(list("abd"))
    return dict""")
    engine = _budget_engine(code, loss=True)
    first = engine.run_episode("0")
    law = engine.graph.nodes[first["solver_id"]]
    proof = deepcopy(law.justifications)
    failed = engine.run_episode("1")
    assert failed["decision_loss"]["selector_loss"] > 0 and failed["counterexamples"]
    source, target = (case.features for case in engine._cases)
    assert law.status_for(target) == EvidenceStatus.SUSPENDED
    assert law.status_for(source) == EvidenceStatus.SUPPORTED_IN_SCOPE
    assert law.status_for(dict(target, probe_budget=3)) == EvidenceStatus.SUPPORTED_IN_SCOPE
    assert engine.graph.proof.is_valid(law.node_id, source)
    assert not engine.graph.proof.is_valid(law.node_id, target)
    last = engine.run_episode("2")
    assert last["optimal"] and last["solver_id"] == first["solver_id"] and last["llm_calls"] == 0
    assert law.claim.permission_tier == 3 and law.justifications == proof


def test_passive_proof_survives_a_different_probe_budget():
    specs = HyperProtoArena.build_standard_stream(104).stream_summary(include_audit=True).audit_metadata
    specs["ep_10"] = replace(specs["ep_10"], probe_budget=3.0)
    engine = RHT2DEngine(HyperProtoArena(list(specs.values())), "full_no_diag")
    _, first, changed, last = [engine.run_episode(f"ep_{i:02d}") for i in range(8, 12)]
    assert first["solver_id"] == last["solver_id"] != changed["solver_id"]
    assert _committed(last)["source_slot"] == "fallback_law"
    assert _committed(last)["permission"] == 3 and last["llm_calls"] == 0


def _burst_specs():
    return [HyperEpisodeSpec(
        f"burst_{step}", step, "burst", tuple("abcd"), k, 4.0,
        [HyperTask("edge", frozenset("ab"), 2)], hidden_edge_mask=frozenset({"edge"}),
    ) for step, k in enumerate((2, 3, 2), start=16)]


class _BurstProposer(ScriptedProposer):
    """A healthy k=2 probe fails at k=3. Three new predicates offer quarantined probes."""

    def __init__(self):
        self.allowances = []

    @staticmethod
    def repair(i):
        return dict(predicate_code=f"def extract_features(p): return dict(complete=False, trial={i})",
                    probe_code=f"def wrong_entry_{i}(r, c): return {{}}")

    def invent_probe_and_predicate(self, bundle):
        if bundle["public"]["family_tag"] != "burst":
            return super().invent_probe_and_predicate(bundle)
        if "failed_probe" in bundle:
            if bundle["public"]["action_budget"] == 2:
                return {}
            self.allowances.append(bundle["remaining_llm_calls"])
            return self.repair(len(self.allowances)) if len(self.allowances) <= 3 else {}
        return dict(predicate_code="def extract_features(p): return dict(complete=False)",
                    probe_code="""def run_probe(r, c):
    if c["public"]["action_budget"] == 3:
        return c["unavailable"]
    r.step_batch(["a", "b"])
    return dict(resolved=True, best_actions=["a", "b"])
""", solver_code='def solve(p, f, r): return r["best_actions"]',
                    bridge_code='def check_bridge(r, p): return p["bridge_consistent"]')

    def propose_horizontal_revision(self, bundle):
        if bundle["public"]["family_tag"] == "burst":
            return {}
        return super().propose_horizontal_revision(bundle)


def _run_burst(engine):
    first = engine.run_episode("burst_16")
    public = asdict(engine.arena.observe_public("burst_17"))
    for i in range(1, 4):
        repair = engine.proposer.repair(i)
        scope = engine._observation_scope(public, "probe", canonical_sha256(repair["predicate_code"]))
        receipt = engine.sandbox.preflight_probe(repair["probe_code"], {}, episode_id="quarantined",
                                                 scope_digest=scope.digest)
        engine.health.record_failure(ArtifactKey("probe", receipt.code_digest), scope, receipt,
                                     phase="decision", source_slot="probe")
    return first, engine.run_episode("burst_17"), engine.run_episode("burst_18")


@pytest.mark.parametrize("enabled", [False, True])
def test_prequarantine_blind_probe_reentry_is_metered_across_predicates(enabled):
    proposer = _BurstProposer()
    engine = RHT2DEngine(HyperProtoArena(_burst_specs()), "full_no_diag", proposer,
                         enable_cow_budget_and_invent_cap=enabled)
    first, failed, last = _run_burst(engine)
    assert first["optimal"] and failed["abstained"]
    assert failed["calls"].count(_INVENT) == (2 if enabled else 4)
    assert proposer.allowances == ([2, 1] if enabled else [6, 5, 4, 3])
    assert all(row["llm_calls"] <= 6 for row in (first, failed, last))
    assert last["optimal"] == enabled


def test_cap_denial_leaves_the_coverage_obligation_open_next_episode():
    class Delayed(A._Inquiry):
        attempts = 0

        def propose_hypotheses_and_inquiries(self, bundle):
            return {}

        def invent_probe_and_predicate(self, bundle):
            self.attempts += 1
            code = {1: "def nope(r, c): return {}", 2: A._WEAK}.get(self.attempts, A._STRONG)
            return dict(self.programs, probe_code=code)

    engine = RHT2DEngine(A._hidden_sets(4), "full_no_diag", Delayed())
    first, second, third = [engine.run_episode(str(i)) for i in range(3)]
    assert [row["invent_attempts"] for row in (first, second, third)] == [2, 1, 0]
    assert second["queued_probes"] == [canonical_sha256(A._STRONG)]
    assert third["probe_upgrade"]["promoted"] and third["optimal"]


@pytest.mark.parametrize("mode", ("full", "full_no_diag", "vertical_only", "horizontal_only"))
def test_invent_gate_requires_new_result_unresolved_obligation_affordability_and_value(mode):
    class EmptyFirst(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            if bundle["remaining_llm_calls"] == 2:
                return {}
            return super().invent_probe_and_predicate(bundle)

    engine = RHT2DEngine(HyperProtoArena(_burst_specs()), mode, EmptyFirst())
    view = engine.arena.observe_public("burst_16")
    row = dict(calls=[], receipts=[], probe_cost=0, llm_calls=0, actions=[], decision_loss=None,
               bridge_consistent=True, zero_new_evidence_revision_loops=0, resynthesis_count=0)
    w = _Window(view, asdict(view), engine._public_features(view), row, engine.semantics)
    code = "def run_probe(r,c): return {}"
    spaced = "def run_probe(r, c):\n    return  { }\n"
    predicate = "def extract_features(p): return dict(complete=False)"
    engine._observe(w, predicate, "predicate", w.public, subject_id="predicate:1")
    assert not engine._propose(w, _INVENT, failed_probe=code) and w.invent_attempts == 1
    # Different node, source formatting and call site, identical execution.
    engine._observe(w, predicate + "\n", "predicate", w.public, subject_id="predicate:2")
    fingerprint, digest = engine._invent_fingerprint(w, {"failed_code": spaced})
    assert fingerprint in w.attempted_inquiries and digest == w.last_invent_evidence_digest
    assert not engine._propose(w, _INVENT, failed_code=spaced)
    assert not engine._propose(w, _INVENT, failed_probe=code + " or {}")
    engine._observe(w, predicate.replace("False", "True"), "predicate", w.public)
    assert not engine._propose(w, _INVENT)
    w.probes["resolved"] = True
    assert not engine._propose(w, _INVENT, failed_probe=spaced)
    w.probes["resolved"] = False
    row["probe_cost"] = view.probe_budget - 0.01
    assert not engine._propose(w, _INVENT, failed_probe=spaced)
    row["probe_cost"] = 0
    engine.controller.observe_baseline(success=None, utility=0)
    assert not engine._propose(w, _INVENT, failed_probe=spaced)
    assert row["calls"] == [_INVENT] and w.invent_attempts == 1
    engine.controller.observe_baseline(success=None, utility=1)
    assert engine._propose(w, _INVENT, failed_probe=code)
    engine._observe(w, predicate.replace("False", "None"), "predicate", w.public)
    assert not engine._propose(w, _INVENT, failed_probe=code)
    assert row["calls"] == [_INVENT] * 2 and w.invent_attempts == 2


@pytest.mark.parametrize("mode", ("full", "full_no_diag", "vertical_only", "flat_strong"))
def test_cli_malformed_invent_retry_consumes_physical_budget_and_flat_only_shadows(mode, monkeypatch):
    # A malformed attempt plus a second attempt return a complete but broken
    # bundle. Only Flat can buy the third physical invention and recover.
    proposer = CodexCLIProposer(executable="mock-cli")
    engine = RHT2DEngine(HyperProtoArena(_burst_specs()), mode, proposer)
    programs = _BurstProposer().invent_probe_and_predicate({"public": {"family_tag": "burst"}})
    broken = dict(programs, probe_code='def run_probe(r, c): return c["absent"]')
    responses = iter(["{}", "malformed", json.dumps(broken), json.dumps(programs)])
    run, budgets = subprocess.run, []

    def respond(command, **kwargs):
        if command[0] != "mock-cli":
            return run(command, **kwargs)
        data = kwargs["input"].split("Input data\n", 1)[1]
        budgets.append(json.JSONDecoder().raw_decode(data)[0]["remaining_llm_calls"])
        return subprocess.CompletedProcess(command, 0, next(responses))

    monkeypatch.setattr(subprocess, "run", respond)
    row = engine.run_episode("burst_16")
    flat = mode == "flat_strong"
    assert budgets == ([6, 5, 5, 3] if flat else [6, 2, 2])
    assert row["llm_calls"] == proposer.call_count == len(budgets) <= 6
    assert row["llm_cost"] == pytest.approx(0.2 * len(budgets))
    assert row["invent_attempts"] == row["calls"].count(_INVENT) == (3 if flat else 2)
    if flat:
        assert row["optimal"] and row["flat_invent_attempts"] == 3 and row["flat_invent_cap_would_trigger"]
        reused = engine.run_episode("burst_18")
        assert reused["optimal"] and not reused["llm_calls"]
        assert not reused["flat_invent_attempts"] and not reused["flat_invent_cap_would_trigger"]
    else:
        assert row["abstained"]


def test_template_mapping_reads_are_recursive_read_only_and_host_isolated():
    payload = {"strategy": "try", "steps": [{"name": "first"}]}
    events = []
    t = TemplateView(payload, events)
    assert isinstance(t, Mapping) and not isinstance(t, dict)
    assert t.get("strategy") == "try" and t.get("missing", "d") == "d"
    assert "strategy" in t and "absent" not in t
    assert [(e["operation"], e["key"], e["hit"]) for e in events] == [
        ("get", "strategy", True), ("get", "missing", False),
        ("contains", "strategy", True), ("contains", "absent", False),
    ]
    with pytest.raises(KeyError):
        t["miss"]
    assert events[-1]["kind"] == "value_miss"
    with pytest.raises(TypeError):
        dict.get(t, "strategy")
    with pytest.raises(TypeError):
        t["k"] = 1
    with pytest.raises(TypeError):
        del t["strategy"]
    assert len(t) == 2 and list(t) == list(payload) and repr(t) == repr(payload) and t == payload
    assert list(t.keys()) == list(payload) and list(t.items()) == list(payload.items())
    assert list(t.values()) == list(payload.values())
    assert {"iter", "len", "keys", "items", "values", "repr", "eq"} <= {
        e["operation"] for e in events if e["kind"] == "shape_access"}
    steps = t["steps"]
    assert isinstance(steps, (TemplateSequence, Sequence)) and not isinstance(steps, list)
    with pytest.raises(AttributeError):
        steps.append({})
    with pytest.raises(TypeError):
        steps[0]["name"] = "new"
    assert steps[0]["name"] == "first"
    assert events[-1]["path"] == ("steps", 0) and events[-1]["kind"] == "value_hit"
    nested = steps[:1]
    n = len(events)
    assert _json_data([t, nested]) == [payload, payload["steps"]]
    rejected = SafeCodeSandbox().preflight_probe("", {"template": t}, episode_id="invalid")
    assert rejected and not rejected.passed
    assert len(events) == n


@pytest.mark.parametrize("entry", ["run_probe", "extract_features"])
@pytest.mark.parametrize("expr,expected,keys", [
    ('c["template"]', {"steps": [1, 2]}, []),
    ('c["template"]["steps"][:1]', [1], ["steps", "slice(None, 1, None)"]),
    ('dict(steps=c["template"]["steps"][:1])', {"steps": [1]}, ["steps", "slice(None, 1, None)"]),
])
def test_template_wire_returns_have_only_model_accesses(entry, expr, expected, keys):
    sandbox = SafeCodeSandbox()
    context = {"template": {"steps": [1, 2]}}
    replica = A._hidden_sets().open_replica("0")
    args = (replica, context) if entry == "run_probe" else (context,)
    signature = "r,c" if entry == "run_probe" else "c"
    code = f'def {entry}({signature}): return {expr}'
    receipt, out = sandbox.execute(code, entry, *args, package_digest="test-package")
    assert receipt.passed and out == receipt.output == expected
    assert [e["key"] for e in receipt.template_accesses] == keys
    for event in receipt.template_accesses:
        assert event["package_digest"] == "test-package" and event["execution_receipt"] == receipt.receipt_id
        assert event["kind"] == "value_hit"
    assert sandbox.ledger.verify(receipt.receipt_id)


@pytest.mark.parametrize("key", ["strategy", "missing"])
def test_fork_a_does_not_charge_unused_lookup_to_paid_calibration(key):
    class Paid(A._Inquiry):
        def propose_hypotheses_and_inquiries(self, bundle):
            if bundle["public"]["family_tag"] == "target":
                return {"solver_code": """def solve(p,f,r):
    return list("cd") if p["raw_passive_log"] else r["best_actions"]"""}
            return super().propose_hypotheses_and_inquiries(bundle)

        def abstract_diagonal_template(self, bundle):
            # Equal values are intentional. The paid observation alone supplies choice.
            return dict(self.programs, template={"strategy": "cd"},
                        predicate_code="""def extract_features(p):
    return dict(complete=True, calibration_key=0) if p["raw_passive_log"] else dict(complete=False)""",
                        probe_code=f"""def derive_from_channel(z):
    return dict(choice="cd" if not z.payload["encoded_signal"] else "ab")

def run_probe(replica, context):
    if context["features"]["complete"]:
        unused = context["template"].get("{key}")
        z = replica.read_channel("ch_0")
        calibration = derive_from_channel(z)
        return dict(resolved=True, best_actions=list("cd"), calibration=calibration)
    a = list(context["calibration"].get("choice", "ab"))
    replica.step_batch(a)
    return dict(resolved=True, best_actions=a)""")

    specs = A._hidden_sets().stream_summary(include_audit=True).audit_metadata
    arena = HyperProtoArena([
        replace(specs["0"], step_index=14),
        replace(specs["1"], step_index=15, family_tag="target", hidden_edge_mask=frozenset()),
        replace(specs["2"], step_index=16, family_tag="target"),
    ])
    engine = RHT2DEngine(arena, "full", Paid(probe=A._STRONG))
    engine.run_episode("0")
    for warm, ids in [(False, ["1", "2"]), (True, ["2"])]:
        fork = evaluate_diagonal_snapshot_fork(engine, arena, ids)
        real, sham = fork["F_10"], fork["F_sham"]
        assert fork["warm_start_target_contact"] is warm
        assert real["G_tau"] == sham["G_tau"] and fork["delta_metadata"] == 0.0
        assert fork["delta_package"] == pytest.approx(fork["delta_structure"] + fork["delta_metadata"])
        assert real["episodes"][-1]["utility"] == sham["episodes"][-1]["utility"] == 2
        if not warm:
            for cell in (real, sham):
                hit = cell is real and key == "strategy"
                assert cell["template_lookup_attempted"] and not cell["template_shape_access"]
                assert cell["template_value_hit"] is cell["read_template_metadata"] is hit
                assert cell["template_value_miss"] is not hit
            control = engine.run_episode("1")
            assert control["control_acquired"] and control["calibration"]["choice"] == "cd"
            assert control["template_value_hit"] is (key == "strategy")
            assert control["template_value_miss"] is (key != "strategy")


def test_direct_boolean_and_null_copies_leave_identical_independent_fields_intact():
    sandbox = SafeCodeSandbox()
    context = {"template": {"flag": True, "value": None}}
    replica = A._hidden_sets().open_replica("0")
    program = """def run_probe(r, c):
    t = c["template"]
    if t["flag"] is not True or t.get("value") is not None:
        raise ValueError("changed singleton identity")
    return dict(calibration={"flag": t.get("flag"), "v": t["value"], "miss": t.get("missing", True),
                             "independent": [True, None]})
"""
    receipt, result = sandbox.execute(program, "run_probe", replica, context)
    assert receipt.passed and len(receipt.template_accesses) == 5
    params = result["calibration"]
    assert params["flag"] is True and params["v"] is None
    params.mask()
    assert params == {"miss": True, "independent": [True, None]}


def test_template_copies_mask_only_the_authored_fields_in_a_mixed_calibration():
    sandbox = SafeCodeSandbox()
    context = {"template": {"calibration": {"choice": "cd", "offset": 0}}}
    replica = A._hidden_sets().open_replica("0")
    envelope = 'def run_probe(r, c): return {"ok": True, "payload": c["template"]}'
    receipt, result = sandbox.execute(envelope, "run_probe", replica, context)
    assert receipt.passed and result["payload"] == context["template"] and not receipt.template_accesses
    program = """def run_probe(r, c):
    t = c["template"]["calibration"]
    z = r.read_channel("ch_0").payload["encoded_signal"]
    return dict(calibration=dict(offset=t["offset"], memo=dict(choice=t["choice"], signal=z), sibling="cd"))
"""
    receipt, result = sandbox.execute(program, "run_probe", replica, context)
    assert receipt.passed and len(receipt.template_accesses) == 3
    params = result["calibration"]
    assert type(params["offset"]) is int
    params.mask()
    assert params == {"memo": {"signal": 0}, "sibling": "cd"}
    assert sandbox.ledger.get(receipt.receipt_id).output["calibration"]["memo"]["choice"] == "cd"


def _check_amortization(engine, row):
    receipt = AmortizationReceipt(**row["amortization_receipt"])
    evidence = row["decision_evidence"]
    production, = [r for r in row["receipts"] if r["kind"] == "production"]
    assert receipt.episode_id == row["episode_id"]
    assert receipt.executed_digest == production["code_digest"] == evidence["solver_digest"]
    assert engine.graph.resolve(receipt.producing_claim_id) == row["solver_id"]
    assert receipt.representation_version == evidence["representation_version"]
    assert receipt.origin_step <= row["step_index"]
    assert (receipt.llm_calls, receipt.probe_cost, receipt.optimal) == (
        row["llm_calls"], row["probe_cost"], row["optimal"])
    assert receipt.ancestor_receipts and all(engine.ledger.position(rid) <= evidence["frozen_at"]
                                              for rid in receipt.ancestor_receipts)
    return receipt


def test_amortization_records_producing_law_and_cost_before_and_after_lift():
    arena = HyperProtoArena.build_standard_stream(104)
    engine = RHT2DEngine(arena)
    rows = [engine.run_episode(eid) for eid in arena.episode_ids()[:17]]
    receipts = [_check_amortization(engine, row) for row in rows]
    with pytest.raises(FrozenInstanceError):
        receipts[0].origin_step = 1
    assert receipts[0].origin_event == "original_law"
    assert rows[5]["revision"]["kind"] == "conservative_lift"
    assert receipts[5].producing_claim_id == receipts[0].producing_claim_id
    for start, end, event, step in [(6, 9, "generalization_lift", 5), (9, 12, "passive_fallback", 9),
                                    (12, 15, "limiting_case", 5), (15, 17, "diagonal_transfer", 15)]:
        assert {(r.origin_event, r.origin_step) for r in receipts[start:end]} == {(event, step)}
    assert receipts[9].executed_digest == receipts[8].executed_digest
    assert receipts[9].producing_claim_id != receipts[8].producing_claim_id
    assert receipts[15].producing_claim_id == receipts[8].producing_claim_id


def test_amortization_shadow_publication_only_credits_later_dispatches():
    arena = TxRecoveryArena([shadow._transaction(i, undos=i) for i in range(4)])
    engine = RHT2DEngine(arena, "full_no_diag", shadow._ProbeThenPassive())
    rows = [engine.run_episode(eid) for eid in arena.episode_ids()]
    first, _, promoted, reused = [_check_amortization(engine, row) for row in rows]
    assert rows[2]["shadow_promoted"] == 1
    assert promoted.origin_event == "original_law" and promoted.origin_step == 0
    assert promoted.producing_claim_id == first.producing_claim_id
    assert promoted.representation_version == 1
    assert reused.origin_event == "shadow_promoted" and reused.origin_step == 2
    assert reused.representation_version == 2 and reused.producing_claim_id != promoted.producing_claim_id
    candidate = shadow._only_shadow_record(engine)
    assert set(candidate.evidence_refs) <= set(reused.ancestor_receipts)
    assert set(candidate.evidence_refs).isdisjoint(promoted.ancestor_receipts)


def test_amortization_passive_and_flat_archive_provenance():
    engine = RHT2DEngine(TxRecoveryArena.build_standard_stream(101), "full_no_diag")
    first = _check_amortization(engine, engine.run_episode("ep_00"))
    passive = _check_amortization(engine, engine.run_episode("ep_01"))
    assert first.origin_event == "original_law" and passive.origin_event == "passive_probe"
    assert passive.origin_step == 0 and passive.probe_cost == 0
    arena = TxRecoveryArena.build_standard_stream(101)
    flat = RHT2DEngine(arena, "flat_strong")
    receipts = [_check_amortization(flat, flat.run_episode(eid)) for eid in arena.episode_ids()[:8]]
    assert receipts[0].origin_event == "flat_proposal"
    assert all(r.origin_event == "flat_archive" for r in receipts[1:])
    assert [r.origin_step for r in receipts] == [0] * 6 + [5, 5]
    assert receipts[5].executed_digest != receipts[6].executed_digest


def test_amortization_absent_for_abstention():
    class Empty(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            return {}

    arena = HyperProtoArena.build_standard_stream(101)
    base = RHT2DEngine(arena, "flat_base")
    assert _check_amortization(base, base.run_episode("ep_00")).origin_event == "flat_proposal"
    row = RHT2DEngine(arena, "flat_base", Empty()).run_episode("ep_01")
    assert row["abstained"] and row["amortization_receipt"] is None


def test_fix_ablation_separates_broken_bridge_retention_and_budget_isolation():
    worlds = HyperProtoArena.build_standard_stream(104).stream_summary(include_audit=True).audit_metadata
    cells = {}
    for retain in (False, True):
        for isolate in (False, True):
            arena = HyperProtoArena([*list(worlds.values())[:12], *_burst_specs()])
            engine = RHT2DEngine(arena, "full_no_diag", _BurstProposer(),
                                 enable_passive_retention=retain, enable_cow_budget_and_invent_cap=isolate)
            prefix = [engine.run_episode(eid) for eid in arena.episode_ids()[:12]]
            s3 = prefix[9:]
            for row in s3:
                replica = arena.open_replica(row["episode_id"])
                assert row["bridge_consistent"] is False
                assert [event["method"] for event in replica.history] == (
                    ["check_bridge_probe"] if row["bridge_tested"] else [])
            assert [row["utility"] for row in s3] == [2, 2, 2]
            assert [row["probe_cost"] for row in s3] == [0.09, 0, 0]
            first, failed, last = _run_burst(engine)
            assert first["optimal"] and failed["abstained"]
            assert all(row["llm_calls"] <= 6 for row in (*prefix, first, failed, last))
            cells[f"A{int(retain)}{int(isolate)}"] = (
                sum(r["llm_calls"] for r in s3), failed["calls"].count(_INVENT), last["utility"])
    assert cells == {"A00": (1, 4, 0), "A10": (0, 4, 0), "A01": (1, 2, 1), "A11": (0, 2, 1)}
