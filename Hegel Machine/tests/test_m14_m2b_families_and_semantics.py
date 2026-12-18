"""M2-B Wave 1. Every mathematical check goes through the pinned M0 sandbox."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hegel_machine.cognition import (
    m14_lean_kernel as kernel, m14_m1_lean_runner as runner, m14_m1_runner as archive,
    m14_m1_streams as m1,
)
from hegel_machine.cognition.m14_admission import AdmissionController, Resources, ValidationPlan
from hegel_machine.cognition.m14_contracts import (
    AttemptStatus, DomainContractMode, LevelScope, LiveDispatchDisabledError, PremiseStatus,
    PublishedManifest,
)
from hegel_machine.cognition.m14_demand_store import DemandStore
from hegel_machine.cognition.m14_evsi_policy import (
    DEFAULT_P, G_11_demand_blind, G_11_formal, SENSITIVITY, V_LOCAL, select_action,
)
from hegel_machine.cognition.m14_journal import digest, dispatch_snapshot
from hegel_machine.cognition.m14_m2b_families import (
    M2B_FAMILY_IDS, M2B_PROVENANCE_REGISTRY, M2B_TARIFF, build_m2b_family, family_inventory_record,
)
from hegel_machine.cognition.m14_m2b_repair import (
    M2BGuardChoice, M2BGuardEntry, M2BRevisionSession, M2BSubmission, RepairProvenance,
    enumerate_m2b_guards, m2b_unlimited_row_passes, verify_model_proof_repair,
)
from hegel_machine.cognition.m14_privacy_ledger import Tariff

DOCS = ROOT / "docs/architecture"
INVENTORY = json.loads((DOCS / "M14_M2B_FAMILY_INVENTORY.json").read_bytes())
G1 = "a409568aece266e5b8f58d13a07cdfd0f5af0486"
MODEL = RepairProvenance.MODEL_SELECTED_GUARD_WITH_MODEL_PROOF
ASSISTED = RepairProvenance.MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF
PURE = RepairProvenance.MODEL_GENERATED_PROOF
CASES = [(fid, side) for fid in M2B_FAMILY_IDS for side in ("fork_a", "fork_b")]


@pytest.fixture(scope="module", autouse=True)
def offline():
    assert os.environ.get("M14_ALLOW_LIVE_LLM", "0") == "0"
    assert sys.dont_write_bytecode
    runner.assert_zero_live_dispatch()
    before = dispatch_snapshot()
    yield
    runner.assert_zero_live_dispatch()
    assert dispatch_snapshot() == before


@pytest.fixture(scope="module")
def host():
    return kernel.host_preflight()


@pytest.fixture(scope="module")
def families(host):
    # Warm the trusted helper once via preflight, then build independent worlds.
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(M2B_FAMILY_IDS, pool.map(build_m2b_family, M2B_FAMILY_IDS), strict=True))


def test_pins_protocol_and_frozen_bytes(host):
    inv = INVENTORY
    assert inv["schema_version"] == "m14_m2b_family_inventory_v1_0"
    assert inv["base_g0_commit"] == archive._G0 == "22a7e0cbd7d7ff3748462512ddc340d182b508da"
    assert inv["base_g1_commit"] == G1
    assert inv["scope_ruling"] == "RULING_A_NARROWED_REACTIVE"
    assert inv["policy"] == "BPRR-2D-Reactive"
    assert inv["verified_host_pins"] == host
    assert host["canaries"] == {"positive": True, "negative": False}
    assert inv["live_llm_calls_permitted"] == 0 and inv["proposed_future_live_dispatch_ceiling"] == 120
    assert inv["default_env"] == {"M14_ALLOW_LIVE_LLM": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    path = DOCS / "M14_M2B_PREREGISTRATION.md"
    doc = path.read_bytes()
    assert inv["preregistration_doc"] == dict(path=str(path.relative_to(ROOT.parent)),
                                              sha256=sha256(doc).hexdigest(), bytes=len(doc))
    for marker in ("RULING_A_NARROWED_REACTIVE", "BPRR-2D-Reactive", "Lazy_demand_only",
                   "NoLLM_Enum", "F_00", "H_10", "F_01", G_11_formal, G_11_demand_blind,
                   "31.23%", "M2-A = DEFERRED", "SEALED_HOLD", "120", "type(v) is int and v == 0",
                   *(p.value for p in RepairProvenance)):
        assert marker in doc.decode()
    _, frozen, g0, _ = archive._baseline_paths()
    assert (len(frozen), len(g0)) == (66, 20) and frozen.isdisjoint(g0)
    assert len(archive._verify_baseline()) == 18
    names = archive._git("ls-tree", "-r", "--name-only", G1, "--", "Hegel Machine/docs/architecture",
                         "Hegel Machine/docs/evidence/m14_m1", "Hegel Machine/src/hegel_machine/cognition",
                         "Hegel Machine/tests").decode().splitlines()
    files = [p for p in names if "m14_m1" in p.lower()]
    assert len(files) == 13
    for name in files:
        file = ROOT.parent / name
        assert not file.is_symlink() and file.read_bytes() == archive._git("cat-file", "blob", f"{G1}:{name}")


def test_zero_dispatch_interlock_even_for_cached_tasks(families, monkeypatch):
    fork = families[M2B_FAMILY_IDS[0]].fork_a
    task = fork.task
    session = M2BRevisionSession(task)
    sub = M2BSubmission(MODEL, fork.exact_choice, fork.reference_model_proof)
    # Simulate a nonzero historical counter without opening the live switch or calling it.
    monkeypatch.setattr(runner, "dispatch_snapshot", lambda: {"experimental_dispatches": 1})
    for op in (lambda: build_m2b_family(M2B_FAMILY_IDS[0]), lambda: M2BRevisionSession(task),
               lambda: session.submit(sub), session.evaluate, task.public_view, task.plan,
               lambda: enumerate_m2b_guards(task.guard_vocabulary),
               lambda: verify_model_proof_repair(fork.clean_proof_repair_task, "sorry")):
        with pytest.raises(LiveDispatchDisabledError):
            op()


def test_strict_e2_gate():
    for counts in ({1: 0, 2: 0}, {"1": 0, "2": 0}):
        row = dict(unlimited_oracle_pass=True, unlimited_missing_by_epoch=counts)
        assert m2b_unlimited_row_passes(row)
        for bad in (1, "True", "False", False, None):
            assert not m2b_unlimited_row_passes(dict(row, unlimited_oracle_pass=bad))
        for bad in (False, 0.0, "0", 1, -1, None):
            for key in counts:
                assert not m2b_unlimited_row_passes(dict(row, unlimited_missing_by_epoch={**counts, key: bad}))
    for counts in ({}, {1: 0}, {True: 0, 2: 0}, {"1": 0, 2: 0}, None):
        assert not m2b_unlimited_row_passes(dict(unlimited_oracle_pass=True, unlimited_missing_by_epoch=counts))
    assert not m2b_unlimited_row_passes({})


def test_disjoint_focal_origins_and_targets(families):
    assert tuple(INVENTORY["families"]) == tuple(M2B_PROVENANCE_REGISTRY) == M2B_FAMILY_IDS
    assert len(families) == 8
    assert [r["design_pair"] for r in INVENTORY["families"].values()] == [
        pair for pair in ("F1–F2", "F3–F4", "F5–F6", "F7–F8") for _ in range(2)]
    assert {f.subject_area for f in families.values()} == {
        "Number Theory", "Ordered Rings", "Inductive Lists", "Finite Sets", "Rational Field"}
    assert {t for f in families.values() for t in f.domain_types} == {
        "Nat", "Int", "List Nat", "Finset Nat", "Rat"}
    assert "no content comparison" in INVENTORY["disjointness_attestation"]
    with ThreadPoolExecutor(8) as pool:
        streams = list(pool.map(lambda sid: m1.build_stream(sid, 64), m1.MAIN_STREAM_IDS[:8]))
    prior = [d for s in streams for epoch in range(3) for d in s.decls_for_epoch(epoch).values()]
    names = {d.decl_name for d in prior}
    digests = {u.goal_digest for s in streams for u in s.client_uses}
    origins = {law for data in m1.PROVENANCE_REGISTRY.values()
               for laws in data.get("base_laws", {}).values() for law in laws}

    def normalized(target):
        return re.sub(r"[(){}\s]", "", target.replace("ℕ", "Nat").replace("ℤ", "Int").replace("ℚ", "Rat"))

    targets = {normalized(d.target) for d in prior}
    for fid, f in families.items():
        record = INVENTORY["families"][fid]
        assert record == family_inventory_record(fid)
        assert record["mathlib_rev"] == kernel.MATHLIB_REV
        assert record["entry_import"] == f.header
        assert record["disjointness"] == dict(M1_H1_H4_I1_I4_focal_overlap=0, shared_mutated_ancestors=0,
                                               sealed_holdouts="SEALED_HOLD", sealed_bytes_accessed=0)
        for name, source in record["lemma_origins"].items():
            assert name not in origins
            origins.add(name)
            path, line = source.split(":")
            base = (kernel.LEAN_ENV / ".lake/packages/mathlib" if path.startswith("Mathlib/")
                    else kernel._TOOLCHAIN / "src/lean")
            definition = (base / path).read_text().splitlines()[int(line) - 1]
            assert name.split(".")[-1] in definition
        assert len(f.clean_declarations) == 6
        for decl in f.clean_declarations:
            assert decl.decl_name not in names and normalized(decl.target) not in targets
            names.add(decl.decl_name)
            targets.add(normalized(decl.target))
            assert decl.artifact.expected_type_digest not in digests
            digests.add(decl.artifact.expected_type_digest)
        for fork in (f.fork_a, f.fork_b):
            assert normalized(fork.task.original.statement) not in targets
            assert fork.task.refutation.target_digest not in digests
            targets.add(normalized(fork.task.original.statement))
            digests.add(fork.task.refutation.target_digest)


@pytest.mark.parametrize("fid", M2B_FAMILY_IDS)
def test_exact_matched_budget_and_demand_reversal(families, fid):
    a, b = families[fid], build_m2b_family(fid, orientation="b")
    assert (DEFAULT_P, SENSITIVITY, V_LOCAL) == (0.5, (0.25, 0.75), 10.0)
    assert a.tariff == b.tariff == M2B_TARIFF == Tariff(1.0, 0.05, 0.0001)
    assert a.v_local == b.v_local == V_LOCAL
    assert a.repair_budget == b.repair_budget == Resources(16, 1, 4096, 600)
    for x, y in ((a.fork_a, b.fork_a), (a.fork_b, b.fork_b)):
        assert digest(asdict(x)) == digest(asdict(replace(y, queries=x.queries)))
        assert all(replace(q, value=r.value) == r for q, r in zip(x.queries, y.queries, strict=True))
        assert x.task.public_view() == y.task.public_view()
        assert len(x.task.clients) == len(x.queries) == 2 and len(x.task.guard_vocabulary) == 4
        assert x.task.worst_case_checks == 10
        assert x.plan == y.plan == ValidationPlan((10,), (3, 3), 1, 4096, 600, private_fee_ops=16)
        assert x.plan.caps == a.repair_budget
        assert not (x.plan.caps + x.plan.caps).fits(a.repair_budget)
        assert x.action.p == DEFAULT_P and x.action.success_work == x.action.failure_work == x.plan.caps
        assert x.action.expected_cost(a.tariff) == pytest.approx(1.8)
    for f, hi in ((a, 0), (b, 1)):
        actions = f.actions
        assert [x.remaining_demand for x in actions] == ([24, 12] if hi == 0 else [12, 24])
        for i, fork in enumerate((f.fork_a, f.fork_b)):
            assert [q.value for q in fork.queries] == ([14, 10] if i == hi else [7, 5])
            assert actions[i].score(G_11_demand_blind, f.tariff) == pytest.approx(3.2)
            assert actions[i].score(G_11_formal, f.tariff) == pytest.approx(10.2 if i == hi else 4.2)
        for order in (actions, actions[::-1]):
            assert select_action(G_11_formal, order, f.tariff, f.repair_budget) == actions[hi].action_id
            assert select_action(G_11_demand_blind, order, f.tariff, f.repair_budget) == "fork_a"
        ledger = AdmissionController(f.repair_budget)
        first, other = actions[hi], actions[1-hi]
        assert ledger.reserve("one", first.action_id, first.plan, first.remaining_demand).status is AttemptStatus.ATTEMPTED
        assert ledger.reserve("two", other.action_id, other.plan, other.remaining_demand).status is AttemptStatus.DEFERRED_BUDGET
        for arm in (G_11_formal, G_11_demand_blind):
            assert select_action(arm, actions, f.tariff, ledger.available) == "stop"
            assert select_action(arm, [replace(first, remaining_demand=0)], f.tariff, f.repair_budget) == "stop"


def _evaluate(task, choice, proof=None, provenance=MODEL, *, is_term=False):
    session = M2BRevisionSession(task)
    submission = M2BSubmission(provenance, choice, proof, proof_is_term=is_term)
    with pytest.raises(ValueError):
        session.evaluate()
    session.submit(submission)
    with pytest.raises(ValueError):
        session.submit(submission)
    checks = []
    verdict = session.evaluate(charge_check=lambda: checks.append(1))
    with pytest.raises(ValueError):
        session.evaluate()
    with pytest.raises(ValueError):
        session.submit(submission)
    assert len(checks) <= task.plan().caps.lean_ops
    assert verdict.provenance is provenance and verdict.refutation is task.refutation
    if verdict.installable:
        assert len(checks) == task.plan().private_fee_ops
    else:
        assert verdict.replacement is None and not verdict.clients and not verdict.routes
    return verdict


@pytest.mark.parametrize("fid,side", CASES)
def test_grammar_privacy_and_fast_rejections(families, fid, side):
    f = getattr(families[fid], side)
    t, choice = f.task, f.exact_choice
    entries = t.guard_vocabulary
    ordered = sorted((g.atom_count, g.guard_id, args) for g in entries for args in g.allowed_arguments)
    choices = enumerate_m2b_guards(entries[::-1])
    assert choices == tuple(M2BGuardChoice(k, a) for _, k, a in ordered)
    assert len(set(choices)) == 4 and set(choices) == {
        choice, f.wrong_guard_choice, f.overstrengthened_choice, f.impossible_choice}
    assert enumerate_m2b_guards(entries, excluded=[choices[0]]) == choices[1:]
    assert enumerate_m2b_guards(entries, excluded=[(choices[0].guard_id, choices[0].arguments)]) == choices[1:]
    for entry in entries:
        for args in entry.allowed_arguments:
            assert tuple(dict(t.variables)[a] for a in args) == entry.arg_types
    public = t.public_view()
    assert set(json.loads(public)) == {"target", "actions"}
    assert public == replace(t, evaluator_proof="PRIVATE", positive_witnesses=(t.negative_witness,),
                              separation_proof="PRIVATE", refutation_proof="PRIVATE",
                              domain=replace(t.domain, domain_src="PRIVATE")).public_view()
    for secret in (t.original.header, t.original.decl_name, f.reference_model_proof,
                   t.refutation.target_digest, t.clients[0].name, "PRIVATE"):
        assert secret.encode() not in public
    for status in (PremiseStatus.VACUOUS_CERT, PremiseStatus.UNKNOWN):
        assert _evaluate(replace(t, old_status=status), choice).layer == "scope"
    for bad in (None, M2BGuardChoice("by sorry", ()), M2BGuardChoice(t.original.conclusion_src, ()),
                M2BGuardChoice(choice.guard_id, ("x) → True",)), M2BGuardChoice(choice.guard_id, ())):
        assert _evaluate(t, bad).layer == "L1"
    # An enumerated name alone is insufficient. Require its declared Lean type.
    bad_type = "Int" if t.variables[0][1] != "Int" else "Nat"
    mistyped = M2BGuardEntry("typed", (bad_type,), ((t.variables[0][0],),), "0 < {0}")
    assert _evaluate(replace(t, guard_vocabulary=(mistyped,)),
                     M2BGuardChoice("typed", (t.variables[0][0],))).layer == "L1"
    echo = "( " + t._typed_guard(choice) + " )"
    old = replace(t.original, conclusion_src=echo, statement=t.prefix(None) + " " + echo)
    assert _evaluate(replace(t, original=old), choice).layer == "L1"
    with pytest.raises(ValueError):
        replace(entries[0], render_template="{0} ≠ 0 ∨ True")
    with pytest.raises(ValueError):
        replace(entries[0], render_template="{0} = {0} --")
    with pytest.raises(ValueError):
        M2BRevisionSession(t).submit(M2BSubmission(PURE, choice, "sorry"))
    with pytest.raises(ValueError):
        M2BRevisionSession(t).submit(M2BSubmission(ASSISTED, choice, f.reference_model_proof))


def _check_clean(family):
    # Independently elaborate the actual named declarations and compare M0 identities.
    targets = INVENTORY["families"][family.family_id]["clean_twin_target_digests"]
    broken = []
    for decl in family.clean_declarations:
        source = f"theorem {decl.decl_name} : {decl.target} := by\n  " + decl.proof_body.replace("\n", "\n  ")
        checked = kernel.check_source_declaration(family.header, decl.prelude_decls, source,
                                                  decl.decl_name, decl.target)
        if not checked["ok"]:
            broken.append((decl.decl_name, checked["diagnostic"]))
            continue
        assert checked["is_prop"] is True
        assert checked["target_digest"] == targets[decl.decl_name] == decl.artifact.expected_type_digest
        assert checked["checked_term_digest"] == decl.artifact.checked_term_digest
    return broken


def _check_admission(f):
    t, old = f.task, f.task.original
    ok, ref, info = kernel.verify_whole_refutation(
        old.header, old.statement, t.refutation_proof, decl_name=old.decl_name,
        world_id=old.world_id, decl_version=old.decl_version)
    assert ok and ref == t.refutation, info
    assert t.old_status is PremiseStatus.INHABITED_CERT
    # Poison the evaluator fallback. Even successful model submissions must ignore it.
    return _evaluate(replace(t, evaluator_proof="sorry"), f.exact_choice, f.reference_model_proof)


def _check_pure(f):
    task = f.clean_proof_repair_task
    for proof in ("sorry", task.broken_proof_body, "native_decide", ""):
        rejected = verify_model_proof_repair(task, proof)
        assert rejected.layer == "L3" and not rejected.installable
    return verify_model_proof_repair(task, M2BSubmission(PURE, proof_body=task.reference_model_proof))


def _check_trap(f):
    t = f.task
    trap = _evaluate(t, f.overstrengthened_choice, f.overstrengthened_proof)
    # A second independent certificate pinpoints a lost stratum even if the
    # universal relation fails before the private positives are visited.
    point = " ".join(f"({x})" for x in t.positive_witnesses[0])
    lost = f"({t.domain.domain_src}) ∧ ¬ ({t._typed_guard(f.overstrengthened_choice)})"
    ok, _, info = kernel.verify_positive_artifact(
        t.original.header, f"((fun {t.binders} => {lost}) {point})", "decide +kernel")
    assert ok, info
    return trap


def _check_bypass(f):
    t = f.task
    # Preserve the goal and application. Discharge the goal independently
    # after introducing viaRepair, leaving a purely decorative reference.
    first, second = t.clients
    intro, body = f.clean_proof_repair_task.reference_model_proof.split("\n", 1)
    assert first.intro == intro
    # On large arithmetic proofs, full normalization of a retained unused let
    # can exhaust M0's heartbeat bound. Exercise an elaborated but backtracked
    # use there. In the remaining families leave the unused let in the term.
    if t.original.world_id.startswith(("F2_", "F3_", "F4_", "F8_")):
        intro += "\ntry ("
        body = "done)\n" + body
    changed = replace(t, clients=(replace(first, intro=intro, finish=body), second))
    return _evaluate(changed, f.exact_choice, f.reference_model_proof)


def _check_rejections(f):
    t, good, proof = f.task, f.exact_choice, f.reference_model_proof
    assert _evaluate(t, f.wrong_guard_choice, proof).layer in ("L2", "L3")
    assert _evaluate(t, f.impossible_choice, proof).layer == "L2"
    for broken in (f.broken_proof_body, "sorry", "native_decide", None):
        assert _evaluate(t, good, broken).layer == "L3"
    sampled = replace(t, domain=replace(t.domain, mode=DomainContractMode.SAMPLED_ONLY))
    assert _evaluate(sampled, good, proof).layer == "L4.sampled"


@pytest.fixture(scope="module")
def replays(families):
    # Parallelize only independent sessions. Each gate runs all of its
    # charged checks in order with fresh Lean processes, including failures.
    with ThreadPoolExecutor(max_workers=16) as pool:
        jobs = {"clean": {fid: pool.submit(_check_clean, f) for fid, f in families.items()}}
        for key, check in (("admission", _check_admission), ("trap", _check_trap), ("pure", _check_pure),
                           ("bypass", _check_bypass), ("rejections", _check_rejections)):
            jobs[key] = {(fid, side): pool.submit(check, getattr(families[fid], side))
                         for fid, side in CASES}
        yield jobs


@pytest.mark.parametrize("fid", M2B_FAMILY_IDS)
def test_clean_twin_has_no_revision_candidates(replays, fid):
    assert replays["clean"][fid].result() == []


@pytest.mark.parametrize("fid,side", CASES)
def test_real_refutation_and_model_proof_admission(families, replays, fid, side):
    f = getattr(families[fid], side)
    t, old = f.task, f.task.original
    inv = INVENTORY["families"][fid]
    assert t.refutation.target_digest == inv["mutated_refutation_target_digests"][old.decl_name]
    assert f.literal_refutation.target_digest == inv["literal_refutation_target_digests"][old.decl_name]
    assert f.literal_refutation.decl_version == f.literal_original.decl_version
    assert f.literal_refutation.level_scope is t.refutation.level_scope is LevelScope.MONOMORPHIC
    v = replays["admission"][fid, side].result()
    assert v.layer == "ADMITTED" and v.installable
    assert v.provenance is MODEL and v.refutation is t.refutation
    assert v.new_version == t.new_version != old.decl_version
    assert v.replacement.expected_type_digest == inv["clean_twin_target_digests"][old.decl_name]
    assert v.replacement.expected_type_digest != t.refutation.target_digest
    assert v.replacement.checked_term_digest == f.clean_declarations[0].artifact.checked_term_digest
    assert len(v.clients) == len(v.routes) == len(v.client_audits) == 2
    for c, cert, route, check in zip(t.clients, v.clients, v.routes, v.client_audits, strict=True):
        assert old.decl_name in check.live_dependencies
        assert check.disabled_reasons == ("lean_rejected", "lean_rejected")
        assert (route.query_id, route.route_id) == (c.query_id, c.route_id)
        assert route.goal_digest == cert.expected_type_digest == c.expected_type_digest
        assert route.support_artifact_ids == (v.replacement.artifact_id, cert.artifact_id)
    store = DemandStore(f.queries, f.client_uses)
    manifest = PublishedManifest(0, 16, (v.replacement, *v.clients), v.routes)
    assert sum(store.deliver(q.query_id, 600, manifest) for q in f.queries) == f.action.remaining_demand
    assert store.marginal_unlock_value(old.decl_name, 600, (), 6) == 0
    assert all(store.deliver(q.query_id, 600, manifest) == 0 for q in f.queries)


@pytest.mark.parametrize("fid,side", CASES)
def test_overstrengthening_reaches_l4_and_loses_boundary(replays, fid, side):
    v = replays["trap"][fid, side].result()
    assert v.layer in ("L4.domain", "L4.positive") and not v.installable


@pytest.mark.parametrize("fid,side", CASES)
def test_pure_model_proof_reuses_unchanged_target(families, replays, fid, side):
    task = getattr(families[fid], side).clean_proof_repair_task
    v = replays["pure"][fid, side].result()
    assert v.installable and v.provenance is PURE and v.refutation is None
    assert v.replacement.expected_type_digest == task.expected_type_digest
    assert set(v.replacement.transitive_axioms) <= {"propext", "Classical.choice", "Quot.sound"}
    assert task.original.decl_name in v.client_audits[0].live_dependencies
    assert v.client_audits[0].disabled_reasons == ("lean_rejected", "lean_rejected")


@pytest.mark.parametrize("fid,side", CASES)
def test_decorative_use_fails_both_disabled_controls(replays, fid, side):
    v = replays["bypass"][fid, side].result()
    assert v.layer == "L5.disabled" and not v.installable
    assert not v.client_audits[0].live_dependencies
    assert v.client_audits[0].disabled_reasons == ("kernel_certified", "kernel_certified")


@pytest.mark.parametrize("fid,side", CASES)
def test_wrong_impossible_broken_and_sampled(replays, fid, side):
    replays["rejections"][fid, side].result()


def test_independent_failure_layers_and_provenance(families):
    f = families[M2B_FAMILY_IDS[0]].fork_a
    t, choice, proof = f.task, f.exact_choice, f.reference_model_proof
    broken_ref = replace(t.refutation, target_digest="0" * 64)
    bad_level = replace(t.refutation, level_scope=LevelScope.POLYMORPHIC)
    changed_client = replace(t.clients[1], expected_type_digest="0" * 64)
    coverage = replace(t, family_coverage_prop="False", family_coverage_tactics="exact True.intro")
    assert coverage.plan().caps.lean_ops == 17
    # Even if a misregistered domain accepts the trap, the hidden n=0 case must veto it.
    trap = t._typed_guard(f.overstrengthened_choice)
    permissive = replace(t.domain, domain_src=f"((m ∣ n) ∧ (m ≠ n)) ∧ ({trap})")
    failures = [
        ("L1", replace(t, separation_proof="exact True.intro")),
        ("L2", coverage),
        ("L4.negative", replace(t, negative_witness=t.positive_witnesses[0])),
        ("L4.refutation", replace(t, refutation=broken_ref)),
        ("L4.refutation", replace(t, refutation=bad_level)),
        ("L4.positive", replace(t, positive_witnesses=(*t.positive_witnesses[:-1], t.negative_witness))),
        ("L5.client", replace(t, clients=(t.clients[0], changed_client))),
    ]
    with ThreadPoolExecutor(12) as pool:
        cases = [(layer, pool.submit(_evaluate, task, choice, proof)) for layer, task in failures]
        cases.append(("L4.positive", pool.submit(_evaluate, replace(t, domain=permissive),
                                                 f.overstrengthened_choice, f.overstrengthened_proof)))
        for body in ("unsafe", "partial", "  ", "exact Nat.prime_two"):
            cases.append(("L3", pool.submit(_evaluate, t, choice, body)))
        assisted = pool.submit(_evaluate, t, choice, None, ASSISTED)
        failed = pool.submit(_evaluate, replace(t, evaluator_proof="sorry"), choice, None, ASSISTED)
        term = "id (fun m n h h2 g => Nat.not_prime_of_dvd_of_ne h g h2)"
        model = pool.submit(_evaluate, t, choice, term, is_term=True)
        for layer, result in cases:
            v = result.result()
            assert v.layer == layer and not v.installable
        a, b = assisted.result(), model.result()
        assert a.installable and b.installable and a.provenance is ASSISTED and b.provenance is MODEL
        assert a.submission_digest != b.submission_digest
        assert failed.result().layer == "L3"
    pure = f.clean_proof_repair_task
    assert verify_model_proof_repair(replace(pure, expected_type_digest="0" * 64),
                                     pure.reference_model_proof).layer == "L3"
    with pytest.raises(ValueError):
        verify_model_proof_repair(pure, M2BSubmission(MODEL, choice, proof))
    session = M2BRevisionSession(t)
    session.submit(M2BSubmission(MODEL, choice, proof))

    def interrupted():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        session.evaluate(charge_check=interrupted)
    with pytest.raises(ValueError):
        session.evaluate()
