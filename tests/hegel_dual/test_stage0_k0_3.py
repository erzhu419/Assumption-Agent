"""Offline K0-3 checks. No production runner is invoked on admitted clients."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import pytest

from hegel_dual.core.betting import alpha_spend
from hegel_dual.core.schema import ContextRecord, EvidenceStatus
from hegel_dual.stage0 import CostPlan
from hegel_dual.stage0 import k0_3_census as census
from hegel_dual.stage0 import k0_3_manifest as manifest
from hegel_dual.stage0 import structural_maps as maps
from hegel_dual.stage0.k0_admission import ParsedRow, _table_hash


RECEIPTS = Path(__file__).resolve().parents[2] / "workflow/stage0_k0"
ARCHIVE = Path("raw_cache/arena_b/batteries-v4.35.0.zip")
ASSOC = ("Batteries.Data.AssocList.Basic",)
TYPE = "Batteries.AssocList Nat Nat"
EQ = f"∀ (x : {TYPE}), x.length = 3"
LE = f"∀ (x : {TYPE}), x.length ≤ 3"
LOWER = f"∀ (x : {TYPE}), 3 ≤ x.length"
EXAMPLE = maps.BatteriesPositiveMap(ASSOC, LOWER, EQ,
                                     "fun hB x => Nat.le_of_eq (Eq.symm (hB x))", "EQ_TO_LE")


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    archive = tmp_path_factory.mktemp("proper-imports") / ARCHIVE.name
    shutil.copyfile(RECEIPTS / ARCHIVE, archive)
    with maps.batteries_session(archive) as session:
        yield archive, session


@pytest.mark.parametrize(("kind", "source", "target", "proof"), [
    ("UNIV_SPECIALIZE", f"(.nil : {TYPE}).length = 3",
     EQ, "fun hB => hB Batteries.AssocList.nil"),
    ("GUARD_DROP", f"∀ (x : {TYPE}), x.length < 4 → x.length = 3", EQ,
     "fun hB x _ => hB x"),
    ("CONJ_PROJ_LEFT", EQ, f"∀ (x : {TYPE}), x.length = 3 ∧ x.length ≤ 4",
     "fun hB x => (hB x).1"),
    ("CONJ_PROJ_RIGHT", LE, f"∀ (x : {TYPE}), 0 ≤ x.length ∧ x.length ≤ 3",
     "fun hB x => And.right (hB x)"),
    ("EQ_TO_LE", LE, EQ, "fun hB x => Nat.le_of_eq (hB x)"),
    ("CONGR_ARG", f"∀ (x : {TYPE}), Nat.pred x.length = Nat.pred 3", EQ,
     "fun hB x => congrArg Nat.pred (hB x)"),
])
def test_constructive_imported_rule(kernel, kind, source, target, proof):
    archive, _ = kernel
    mapping = maps.BatteriesPositiveMap(ASSOC, source, target, proof, kind)
    assert maps._positive_batteries(proof, kind)
    assert mapping.verify(archive)
    assert not replace(mapping, target=source, source=target).verify(archive)


@pytest.mark.parametrize("proof", [
    "fun hB => hB", "fun hB x => False.elim (deny hB)", "fun hB x => absurd hB notB",
    "fun hB x => nomatch hB", "fun hB x => by contradiction", "fun hB x => by decide",
    "fun hB x => sorry", "fun hB => let t := hB; t", "fun hB x => have t := hB; t x",
    "fun hB x => (hB x) where t := hB", "fun hB x => hB (Classical.choice x)",
    "fun hB x => hB (Decidable.decide x)", "fun hB x => hB (Empty.elim x)",
    "fun hB x => hB (PEmpty.elim x)", "fun hB x => hB (match x with | _ => x)",
    "fun hB x => hB x -- comment", "fun hB x => hB /- comment -/ x",
    'fun hB x => hB "bad"', "fun hB x => hB (deny x)", "fun hB x => contra hB",
    "fun hB x => congrArg refutation (hB x)", "fun hB hB => hB hB",
    "fun hB x => hB (by cases x)", "fun hB x => hB (by induction x)",
    "fun hB x => hB (axiom x)", "fun hB x => hB (import Init)",
    "fun hB x => Nat.le_of_eq (hB x) (notB hB)",
    "fun hB congrArg => congrArg Nat.succ hB",
    "fun hB f x => hB (f x)",
])
def test_ex_falso_and_untrusted_leaves_rejected(proof):
    assert not any(maps._positive_batteries(proof, kind) for kind in maps.BATTERIES_RULES)


def test_reject_alias_direction_bad_imports_and_tampered_archive(kernel, tmp_path):
    archive, session = kernel
    alias = f"forall (q : {TYPE}),   q.length = 3"
    assert census.canonical_claim_id(EQ) == census.canonical_claim_id(alias)
    assert not replace(EXAMPLE, source=alias, proof="fun hB q => hB q", rule_kind="UNIV_SPECIALIZE").verify(archive)
    assert not replace(EXAMPLE, source="(" + EQ + ")", proof="fun hB x => hB x",
                       rule_kind="UNIV_SPECIALIZE").verify(archive)
    assert not replace(EXAMPLE, source=EQ, target=LOWER).verify(archive)
    assert not replace(EXAMPLE, rule_kind="NOT_A_RULE").verify(archive)
    assert not replace(EXAMPLE, source="False").verify(archive)
    assert not session.check(ASSOC, "True", "by sorry")
    assert not session.check(ASSOC, "True", "by exact (Submitted : True)")
    for imports in ((), ("Batteries.Data.List.Perm",), ASSOC + ("Batteries.Data.AssocList.Lemmas",),
                    ("Batteries.Data.Vector.Lemmas",), ASSOC * 2, ("Init\nimport Lean",)):
        assert not replace(EXAMPLE, imports=imports).verify(archive)
    bogus = tmp_path / "other.zip"
    bogus.write_bytes(b"unverified archive")
    with pytest.raises(ValueError):
        with maps.batteries_session(bogus):
            pytest.fail("wrong ZIP reached Lean")


def test_independent_source_and_contravariant_replay(kernel):
    archive, _ = kernel
    witness = f"fun h => (by decide : ¬ (3 ≤ (.nil : {TYPE}).length)) (h .nil)"
    assert EXAMPLE.verify(archive)
    denial = maps.batteries_source_refutation(ASSOC, LOWER, witness, "ctx", archive)
    assert denial and denial.status == EvidenceStatus.T_MINUS_C0
    state = census._state(LOWER, EQ, denial)
    eid = denial.receipt_id

    def apply(s, w=witness):
        return maps.batteries_target_exclusion(EXAMPLE, s, eid, w, archive)

    result = apply(state)
    assert result and result.claim_id == maps.claim_id(EQ)
    assert result.dependencies == ((eid, state.evidence[0].version),)
    assert result.neg_rechecked and result.translation_checked and result.entailment_checked
    assert apply(state, "fun _ => True.intro") is None
    assert apply(replace(state, revoked=(eid,))) is None
    assert apply(replace(state, contexts=(ContextRecord("panel", "other"),))) is None
    assert apply(replace(state, evidence=())) is None
    statistical = replace(state.evidence[0], status=EvidenceStatus.S_MINUS_STAT)
    assert apply(replace(state, evidence=(statistical,))) is None


@pytest.fixture(scope="module")
def statements(kernel):
    archive, session = kernel
    screening = archive.parent / manifest._B
    shutil.copyfile(RECEIPTS / manifest._B, screening)
    assert sha256(screening.read_bytes()).hexdigest() == manifest._INPUTS[manifest._B]
    details = json.loads(screening.read_bytes())["details"]
    session.prepare()
    goals = census._inspect_types(session, details)
    assert set(goals) == {(d["module"], t) for d in details for t, s in d["bundles"]
                          if s not in {"Cal", "Regression"}}
    return {g.name: g for g in goals.values()}


def _fixture_origin(theorem):
    return census._Origin(theorem.module, "D1", theorem.name, "unmodified", "fixture-" + theorem.name,
                          theorem.receipt)


@pytest.mark.parametrize(("name", "operator", "operation"), [
    ("Vector.get_reverse", "Vector.get", "Vector.reverse"),
    ("Batteries.AssocList.length_cons", "Batteries.AssocList.length", "Batteries.AssocList.cons"),
    ("RBTree.RBMap.val_toList", "RBTree.RBMap.toList", "RBTree.RBMap.toList"),
    ("Fin.coe_divNat", "Fin.val", "Fin.divNat"),
    ("List.Subperm.length_le", "List.length", "List.length"),
], ids=["Vector", "AssocList", "RBTree", "Fin", "List.Perm"])
def test_p0_02_p1_02_real_signature_subgoals_and_transition(kernel, statements, name, operator, operation):
    _, session = kernel
    goal = statements[name]
    imports = (census._PROPER[goal.module],)
    assert goal.module not in imports and imports[0] in maps.BATTERIES_IMPORTS
    origin = _fixture_origin(goal)
    candidates = list(census._subgoals(origin, goal, session))
    assert any(c.derivation_rule == "SPECIALIZE_GOAL" and operation in c.claim for c in candidates)
    for c in candidates:
        assert c.origin == origin and c.theorem_type_digest == goal.digest
        assert c.trace and session.canonical(imports, c.claim)
        assert c.key == census.canonical_claim_id(c.claim, imports)
    # Exercise the constructor and proof syntax independently of pairing.
    # These checks carry no census credit.
    specializations = [c for c in candidates if c.trace[0] == "operand"]
    assert {c.trace[1] for c in specializations} == {0, 1}
    for source in specializations:
        parent = next(c for c in candidates if c.key == source.trace[-1])
        proof = census._specialization_proof(source)
        mapping = maps.BatteriesPositiveMap(imports, source.claim, parent.claim, proof, "UNIV_SPECIALIZE")
        assert mapping.verify(session.archive)
        if source.trace[1] == 0 or operator == "Vector.get":
            assert any(maps.batteries_source_refutation(imports, source.claim, witness, "fixture", session.archive)
                       for witness in census._counterexamples(source))
    obs, checks = census._transition_b(goal, session)
    assert obs.operator == operator
    assert len(checks) == 4
    for prop, proof in checks:
        assert session.check(imports, prop, proof), (name, prop, proof)
    if operator == "Vector.get":
        assert checks[2][1].count("Array.mk") == 4
    with pytest.raises(ValueError, match="wrong client"):
        list(census._subgoals(replace(origin, challenge_receipt="altered"), goal, session))


def test_p0_02_derivations_follow_expr_and_not_namespace(kernel, statements):
    _, session = kernel
    a, b = (statements[n] for n in ("List.Subperm.length_le", "List.Perm.diff_left"))
    first, second = (list(census._subgoals(_fixture_origin(t), t, session)) for t in (a, b))
    assert a.digest != b.digest and {c.key for c in first} != {c.key for c in second}
    assert {c.derivation_rule for c in first} == {"SPECIALIZE_GOAL", "DROP_HYP", "CONJ_OR_EQ"}
    assert any(c.derivation_rule == "DROP_HYP" and "Subperm" not in c.claim and "LE.le" in c.claim
               for c in first)
    assert any("List.diff" in c.claim for c in second)
    assert any(c.trace == ("LE.le", "strengthen") for c in first)
    fake = replace(a, expr=["const", "True"])
    assert not list(census._subgoals(_fixture_origin(fake), fake, session))
    assert census._transition_b(fake, session) == (None, ())


@pytest.fixture(scope="module")
def binder_examples(kernel):
    # Compile in the Lean sandbox's private /tmp and use the real Expr
    # inspector, including the implicit element types of List.Perm.
    build = """cat > Probe.lean <<'LEAN'
theorem mixed (_zs : List Nat) (xs ys : List Bool) (h : xs.Perm ys) : xs.Perm ys := h
theorem unrelated (zs : List Nat) (xs ys : List Bool) (h : xs.Perm ys) :
    xs.Perm ys ∧ zs = zs := ⟨h, rfl⟩
theorem unused (_zs : List Nat) : True := True.intro
theorem unusedType (α : Type) (_zs : List α) : True := True.intro
theorem premise (zs : List Nat) (_h : zs.length = 3) : True := True.intro
theorem sharedType (α : Type) (zs : List α) (_h : zs.length = 3) (x : α) : x = x := rfl
theorem natural (xs ys : List Nat) (h : xs.Perm ys) : xs.Perm ys := h
LEAN
lean -j1 -o Probe.olean Probe.lean >&2
lean -j1 --stdin
"""
    names = ["mixed", "unrelated", "unused", "unusedType", "premise", "sharedType", "natural"]
    script = census._INSPECTOR + f"\n#eval inspect `Probe {json.dumps(names)}\n"
    output = maps.lean._run(("/bin/sh", "-ec", build), script, mounts=maps.lean._TOOLS, timeout=30).require()
    return {name: census._Theorem(name, "Batteries.Data.List.Perm", "fixture",
                                  sha256(typ.encode()).hexdigest(), expr)
            for _, _, _, name, typ, expr in map(json.loads, output.splitlines())}


@pytest.mark.parametrize("name", ["mixed", "unrelated"])
def test_p0_02_bool_permutation_cannot_borrow_nat_operand(kernel, binder_examples, name):
    _, session = kernel
    goal, target = binder_examples[name], binder_examples["natural"]
    sources = list(census._subgoals(_fixture_origin(goal), goal, session))
    targets = list(census._subgoals(_fixture_origin(target), target, session))
    assert any(c.trace[0] == "operand" for c in targets)
    assert not any(c.trace[0] in ("relation", "operand") for c in sources)
    assert not list(census._formal_plans(sources + targets))
    assert census._transition_b(goal, session) == (None, ())
    if name == "mixed":
        assert sources and all("Nat" not in c.claim for c in sources)


@pytest.mark.parametrize("name", ["unused", "unusedType", "premise"])
def test_p0_02_unused_binder_yields_no_subgoals_or_transitions(kernel, binder_examples, name):
    _, session = kernel
    goal = binder_examples[name]
    assert not list(census._subgoals(_fixture_origin(goal), goal, session))
    assert census._transition_b(goal, session) == (None, ())


def test_p0_02_common_type_parameter_does_not_make_an_unrelated_premise_eligible(binder_examples):
    expr = binder_examples["sharedType"].expr
    assert not list(census._relations(expr))
    assert [rule for rule, _, _ in census._rewrites(expr)] == ["SPECIALIZE_GOAL"]


@pytest.mark.parametrize(("family", "arity"), [("RBTree.RBSet", 1), ("RBTree.RBMap", 2)])
def test_p0_02_fixed_tree_order_cannot_be_replaced(family, arity):
    nat = ["const", "Nat"]
    standard = ["app", ["const", "Ord.compare"], [nat, ["const", "instOrdNat"]]]
    reverse = ["fun", "a", nat, ["fun", "b", nat, ["app", standard[1],
               [*standard[2], ["var", "b"], ["var", "a"]]], False], False]

    def observe(order):
        domain = ["app", ["const", family], [nat] * arity + [order]]
        return census._observation(domain, (2,), {})

    assert observe(standard) == observe(["var", "cmp"])
    assert observe(standard) is not None and observe(reverse) is None


def test_crossing_power_exact_minimum_and_eligible_population(scratch):
    audit = manifest.compute_statistical_power_plan(root=scratch)
    assert audit["minimum_probes"] == {"deterministic": 12, "stochastic": 25, "finite_population": 12}
    baseline, shared = audit["baseline"], audit["shared"]
    assert baseline["n"] == 7 and baseline["verdict"] == "HOLD"
    last = baseline["cases"][-1]["checks"]["deterministic"]
    assert last["threshold"] == 8400 and last["status"] == "HOLD"
    assert Fraction(last["terminal_wealth"]) == Fraction(15, 7)**7 < 8400
    assert last["power"] == "0"
    assert shared["cost_plan"] == {"budget": 51, "fixed_cost": 1, "probe_cost": 2}
    assert shared["n"] == 25 and shared["verdict"] == audit["verdict"] == "PASS"
    assert len(shared["cases"]) == 20
    for j, case in enumerate(shared["cases"], 1):
        assert case["j"] == j and case["m_j"] == 1 and case["p_j"] == "1/10"
        assert case["stake"] == "40/9" and case["threshold"] == 1 / alpha_spend(j, 1)
        assert case["status"] == "PASS" and case["cost_plan"] == shared["cost_plan"]
        for check in case["checks"].values():
            assert Fraction(check["power"]) == Fraction(check["lower_bound"]) >= Fraction(9, 10)
            assert check["percentage"] == float(100 * Fraction(check["power"]))
    assert shared["cases"][-1]["checks"]["stochastic"]["power"] == (
        "308251235567474229375251316663473/335544320000000000000000000000000")
    for design in audit["designs"]["finite_population"]["cases"]:
        eligible = set(design["raw_blocks"]) - set(design["unavailable_blocks"])
        assert len(eligible) == design["N_eligible"] == 20
        assert sorted(eligible) == sorted(design["reveal_order"]) == sorted(design["committed_losses"])
        assert Counter(design["committed_losses"].values()) == {"1": 11, "0": 9}


@pytest.mark.parametrize("budget", [16, 24, 49, 50])
def test_underpowered_plans(scratch, budget):
    audit = manifest.compute_statistical_power_plan(CostPlan(budget), root=scratch)
    assert audit["verdict"] == audit["shared"]["cases"][-1]["status"] == "HOLD"
    assert audit["shared"]["cases"][-1]["checks"]["stochastic"]["percentage"] < 90


@pytest.fixture
def scratch(tmp_path):
    for name in manifest._INPUTS:
        shutil.copyfile(RECEIPTS / name, tmp_path / name)
    (tmp_path / ARCHIVE).parent.mkdir(parents=True)
    shutil.copyfile(RECEIPTS / ARCHIVE, tmp_path / ARCHIVE)
    return tmp_path


def test_manifest_replay_and_blinding(scratch):
    frozen = manifest.freeze_panel_manifest(scratch, require_clean_git=False)
    assert frozen == manifest.verify_panel_manifest(scratch, require_clean_git=False)
    assert frozen["git_head"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=manifest._REPO, text=True).strip()
    assert len(frozen["protocol_sha256"]) == 5
    assert frozen["inputs_sha256"] == {f: sha256((scratch / f).read_bytes()).hexdigest()
                                       for f in manifest._INPUTS}
    assert frozen["enumerator_version"] == "k0-neutral-enum-v1"
    assert frozen["enumerator"] == census.enumerator_spec()
    assert frozen["power_audit"] == manifest.compute_statistical_power_plan(root=scratch)
    assert frozen["power_audit_sha256"] == sha256((scratch / manifest.POWER_FILE).read_bytes()).hexdigest()
    assert frozen["cost_plan"]["budget"] == 51 and frozen["one_shot_lock"] == manifest.LOCK_FILE
    a, b = frozen["arena_a"], frozen["arena_b"]
    assert a["total_groups"] == 388 and a["total_rows"] == 531836
    assert b["total_theorems"] == sum(len(d["challenge_receipts"]) for d in b["details"]) == 113
    assert b["archive_sha256"] == maps.BATTERIES_SHA256
    receipts = {d["module"]: dict(d["challenge_receipts"]) for d in b["details"]}
    for c in b["base_bundles"] + b["unmodified"]:
        assert c["challenge_receipt"] == receipts[c["group"]][c["client"]]
    assert all(s["exclusions"] and s["table_sha256"] and s["assets"] for s in a["sources"].values())
    for arena, groups, per_group in ((a, 8, 5), (b, 5, 8)):
        assert len(arena["folds"]) == len(arena["outer_folds"]) == groups
        base = arena["base_bundles"]
        assert len(base) == 40 and Counter(c["group"] for c in base) == dict.fromkeys(arena["selected"], per_group)
        for c in base:
            assert set(c["interventions"]) == {"Valid", "Scope", "Corrupt", "None"}
            assert len(set(c["interventions"].values())) == 4
        for key in ("unmodified", "impossible_twins", "resolvable_twins"):
            assert len(arena[key]) == 10
        clients = [*base, *arena["unmodified"], *arena["impossible_twins"],
                   *arena["resolvable_twins"], *arena["transition_clients"]]
        assert len({(c["group"], c["client"]) for c in clients}) == len(clients)
        assert all(c["split"] == "Eval" for c in arena["transition_clients"])
        assert all(c["split"] in {"D1", "D2", "Eval"} for c in clients)
    assert Counter(c["stratum"] for c in a["base_bundles"]) == {"C0": 20, "S-": 20}
    assert [c["j"] for c in a["base_bundles"] if c["stratum"] == "S-"] == list(range(1, 21))
    with pytest.raises(FileExistsError):
        manifest.freeze_panel_manifest(scratch)
    assert frozen.pop("manifest_sha256") == sha256(manifest.canonical_json(frozen)).hexdigest()
    frozen["arena_b"]["base_bundles"][0]["client"] = "unscreened"
    frozen["manifest_sha256"] = sha256(manifest.canonical_json(frozen)).hexdigest()
    (scratch / manifest.MANIFEST_FILE).write_bytes(manifest.canonical_json(frozen))
    with pytest.raises(ValueError):
        manifest.verify_panel_manifest(scratch, require_clean_git=False)


@pytest.mark.parametrize("name", [*manifest._INPUTS, str(ARCHIVE)])
def test_unverified_or_tampered_input_cannot_be_frozen(scratch, name):
    path = scratch / name
    if name.endswith("zip"):
        path.write_bytes(path.read_bytes()[:-1])
    elif name.endswith("jsonl"):
        path.write_bytes(path.read_bytes().split(b"\n", 1)[1])
    else:
        data = json.loads(path.read_bytes())
        data["verified"] = False
        path.write_bytes(manifest.canonical_json(data))
    with pytest.raises(ValueError):
        manifest.freeze_panel_manifest(scratch, require_clean_git=False)
    assert not (scratch / manifest.MANIFEST_FILE).exists()
    assert not (scratch / manifest.POWER_FILE).exists()


def test_p1_05_split_capacity_binds_every_statistical_bundle(scratch):
    arena, _ = manifest._screenings(scratch)
    manifest._assign("A", arena)
    audit = manifest.compute_statistical_power_plan(CostPlan(51), arena_a=arena)
    assigned = {b["j"]: b for b in arena["base_bundles"] if b["stratum"] == "S-"}
    seen = set()
    for case, design in zip(audit["shared"]["cases"], audit["designs"]["finite_population"]["cases"],
                            strict=True):
        bundle = assigned[case["j"]]
        assert case["bundle_id"] == design["bundle_id"] == bundle["id"]
        assert case["project_rank"] == bundle["group"]
        assert case["client_id"] == bundle["client"]
        assert case["split"] == bundle["split"]
        source = arena["sources"][bundle["group"]]
        rows = source["splits"][bundle["split"]]["rows"]
        stride = 2 if bundle["group"] in {"7", "R1"} else 1
        assert case["eligible_blocks_available"] == (rows + stride - 1) // stride
        assert case["confirmation_stream"]["table_sha256"] == source["table_sha256"]
        assert case["required_probes"] == len(set(case["block_ids"])) == 25
        assert case["schedule_feasible"] is True
        assert design["N_eligible"] == case["N_eligible"] == 20
        assert set(design["eligible_blocks"]) <= set(case["block_ids"])
        assert not seen.intersection(case["block_ids"])
        seen.update(case["block_ids"])
    assert len(seen) == 500

    # Two allocations cannot spend the same project/split confirmation stream.
    collision = dict(assigned[2], group=assigned[1]["group"], split=assigned[1]["split"],
                     client=assigned[1]["client"])
    shared = dict(arena, base_bundles=[collision if b is assigned[2] else b for b in arena["base_bundles"]])
    conflict = manifest.compute_statistical_power_plan(arena_a=shared)
    assert conflict["verdict"] == "HOLD"
    assert not any(c["schedule_feasible"] for c in conflict["shared"]["cases"][:2])

    # A shortage in a single assigned temporal split invalidates the whole plan,
    # including when unthinned rows would appear to cover the paid schedule.
    bundle = next(b for b in assigned.values() if b["group"] == "7")
    summary = arena["sources"]["7"]["splits"][bundle["split"]]
    for n in (24, 19):
        summary.update(rows=2*n, core=n, challenge=n)
        deficient = manifest.compute_statistical_power_plan(CostPlan(51), arena_a=arena)
        case = deficient["shared"]["cases"][bundle["j"] - 1]
        assert deficient["verdict"] == case["status"] == "HOLD"
        assert case["eligible_blocks_available"] == n and case["schedule_feasible"] is False
        if n < 20:
            finite = deficient["designs"]["finite_population"]["cases"][bundle["j"] - 1]
            assert finite["status"] == "HOLD" and "reveal_order" not in finite


@pytest.mark.parametrize("arena", ["A", "B"])
def test_p1_06_calibration_clients_never_assigned_to_twins_or_streams(scratch, arena):
    a, b = manifest._screenings(scratch)
    panel = a if arena == "A" else b
    splits = ({rank: detail["bundles"] for rank, detail in a["sources"].items()} if arena == "A"
              else {d["module"]: dict(d["bundles"]) for d in b["details"]})
    manifest._assign(arena, panel)
    for category in ("impossible_twins", "resolvable_twins", "unmodified"):
        assert len(panel[category]) == 10
        for c in panel[category]:
            assert splits[c["group"]][c["client"]] == c["split"]
            assert c["split"] in {"D1", "D2", "Eval"}


def test_p1_07_clean_git_required_for_implementation_protocol_tests_and_untracked_modules(scratch, monkeypatch):
    repo = scratch / "repo"
    repo.mkdir()
    monkeypatch.setattr(manifest, "_REPO", repo)

    def git(*args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=repo, check=True)

    git("init", "--quiet")
    files = ("hegel_dual/core/example.py", "hegel_dual/proof.lean", "docs/architecture/protocol.md",
             "tests/hegel_dual/test_example.py")
    for name in files:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("tracked")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "commit", "--quiet", "--no-gpg-sign", "-m", "fixture")
    assert set(manifest._git_snapshot(True)[1]) == set(files[:2])
    for name in files:
        (repo / name).write_text("modified")
        with pytest.raises(ValueError, match="^clean Git tree required$"):
            manifest.freeze_panel_manifest(scratch, require_clean_git=True)
        git("add", name)
        with pytest.raises(ValueError, match="^clean Git tree required$"):
            manifest.freeze_panel_manifest(scratch, require_clean_git=True)
        (repo / name).write_text("tracked")
        git("add", name)
    assert set(manifest._git_snapshot(True)[1]) == set(files[:2])
    (repo / "hegel_dual/core/untracked.py").write_text("untracked")
    with pytest.raises(ValueError, match="^clean Git tree required$"):
        manifest.freeze_panel_manifest(scratch, require_clean_git=True)
    assert not (scratch / manifest.MANIFEST_FILE).exists()
    assert not (scratch / manifest.POWER_FILE).exists()


def test_p1_07_and_p2_02_full_code_closure_archive_and_exposed_inventory(scratch):
    from zipfile import ZipFile

    frozen = manifest.freeze_panel_manifest(scratch, require_clean_git=False)
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "hegel_dual/"],
                                      cwd=manifest._REPO, text=True).split("\0")
    expected = {p: sha256((manifest._REPO / p).read_bytes()).hexdigest()
                for p in tracked if p.endswith((".py", ".lean"))}
    assert frozen["code_closure_sha256"] == expected
    b = frozen["arena_b"]
    with ZipFile(scratch / ARCHIVE) as archive:
        assert b["member_sha256"] == {m.filename: sha256(archive.read(m)).hexdigest()
                                      for m in archive.infolist() if not m.is_dir()}
    assert {"LICENSE", "lean-toolchain"} <= {Path(p).name for p in b["member_sha256"]}
    targets = b["exposed_m0_targets"]
    assert len(targets) == 40 and targets == sorted(manifest._exposed_m0_targets())
    assert b["exposed_m0_targets_sha256"] == sha256(manifest.canonical_json(targets)).hexdigest()


def test_authorized_inputs_and_effective_domain():
    claim = maps.ArenaAClaim("voltage", (1, 2, 3), "V", -1, 2)
    for field in ("valve", "age_days", "pump_leak", "cooler", "batch", "pctid", "month", "hour",
                  "day", "year", "catchment_area", "elev_mean", "load_lag", "ts1_mean", "accumulator"):
        assert replace(claim, input_field=field).valid()
    for field in ("current", "strength", "ts1", "s1_f1", "rms_mag", "pm2_5", "discharge_spec",
                  "load", "load_kw", "refutation", "target", "residual", "f2", "q95", "future_weather"):
        assert not replace(claim, input_field=field).valid()
    for legacy in ("floor", "cycle_index"):
        assert replace(claim, input_field=legacy).valid()
        assert legacy not in maps._INPUTS
    alias = replace(claim, domain=(4, 2, 1, 3), unit="mV", slope=-1000, intercept=2000, guard=(1, 3))
    assert census.canonical_claim_id(claim) == census.canonical_claim_id(alias)
    a = census._Origin("test", "D1", "x", "unmodified", "a")
    b = replace(a, client="y", bundle_id="b")
    source = census._Candidate(a, claim)
    p = census._Proposal(source, census._Candidate(b, alias), "SCOPE_RESTRICTION")
    other = replace(claim, domain=(1, 2, 3, 4))
    same = replace(p, target=census._Candidate(a, other))
    mixed = replace(p, target=census._Candidate(replace(b, split="Eval"), other))
    assert not list(census._commit([p, same, mixed]))


def _synthetic_clients(groups):
    def origin(g, n, split="D1"):
        return dict(group=g, client=f"Fixture.{g}_{n}", split=split,
                    stream_kind="unmodified" if split == "D1" else "reserved", id=f"{g}:{n}")

    return dict(selected=groups, base_bundles=[],
                unmodified=[origin(g, n) for g in groups for n in range(2)],
                transition_clients=[origin(g, 2, "Eval") for g in groups])


def _fake_panel(monkeypatch, root, **arenas):
    monkeypatch.setattr(census, "_ROOT", root)
    frozen = dict(protocol_version="v1.4", manifest_sha256="a"*64, power_audit={"verdict": "PASS"}, **arenas)
    monkeypatch.setattr(manifest, "verify_panel_manifest", lambda path: frozen)
    def ready(path, panel):
        inputs = census._replay_a(path, panel["arena_a"]) if panel.get("arena_a") else ()
        return nullcontext(census._Ready(inputs, None, {}))

    monkeypatch.setattr(census, "_readiness", ready)
    return frozen


def _examples():
    return [dict(source_client=f"s{i}", target_client=f"t{i}", group=f"g{i%3}",
                 source_claim_id=f"a{i}", target_claim_id=f"b{i}", map_verified=True,
                 exclusion_verified=True, proof_or_witness_digest="a"*64, rule_kind="EQ_TO_LE",
                 stream_kind="unmodified" if i < 2 else "intervened") for i in range(10)]


def test_physical_enumerator_measured_inputs_only(tmp_path, monkeypatch):
    arena = _synthetic_clients(["1", "3", "8"])
    arena["sources"] = {}
    tables = {}
    for g in arena["selected"]:
        _, column, _, (_, middle, high) = census._GRID[g]
        rows = [ParsedRow({column: f"2020-{x:02}-01" if g == "8" else x, "response": 777},
                          f"Fixture.{g}_{n}", str(n), False)
                for n in range(3) for x in (1, middle, high) if not (g == "3" and n == 0 and x == high)]
        tables[g] = {"measurements": rows}
        arena["sources"][g] = dict(assets=[], table_sha256=_table_hash(rows), rows=len(rows),
                                    bundles={row.group_id: "Eval" if row.unit_id == "2" else "D1" for row in rows})
    _fake_panel(monkeypatch, tmp_path, arena_a=arena)
    monkeypatch.setattr(census, "parse_arena_a", lambda rank, assets: tables[rank])
    monkeypatch.setattr(census, "run_arena_b_census", lambda run: (_examples(), 1))
    report = census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody")
    assert report["verdict"] == "CENSUS_PASS"
    assert report["arena_a"]["transition_candidates"] == 1
    assert report["arena_a"]["unmodified_groups"] == 3
    assert set(report["arena_a"]["per_rule_kind"]) == {"DOMAIN_INCLUSION", "SCOPE_RESTRICTION"}
    log = [json.loads(line) for line in (tmp_path / census.AUDITOR_FILE).read_bytes().splitlines()]
    physical = [r for r in log if r["arena"] == "arena_a" and r["record_type"] == "opportunity_accepted"]
    assert len({r["commitment_sha256"] for r in physical}) == 1
    assert all(r["source_client"] != r["target_client"] for r in physical)
    transitions = [r for r in log if r["arena"] == "arena_a" and r["record_type"] == "transition_candidate"]
    assert len(transitions) == len(arena["transition_clients"])
    assert all(r["embedding_verified"] and Fraction(r["witness"]["determinant"]) for r in transitions)
    for row in log:
        digest = row.pop("verification_sha256")
        assert digest == census.canonical_semantic_hash(row)
    identical_inputs = tuple(census._Projection(g, f"Fixture.{g}_2", "Eval", "reserved", (1, 2, 3))
                             for g in arena["selected"])
    assert census._transition_a(arena, identical_inputs) == 0
    tables["1"]["measurements"].pop()
    with pytest.raises(ValueError):
        census._inputs(tmp_path, "1", arena["sources"]["1"], list(census._clients(arena))[:2])


@pytest.fixture
def formal_pair(kernel, statements, tmp_path, monkeypatch):
    # A synthetic partition assembled independently of any frozen assignments.
    # There are only two search clients and two unrelated transition fixtures.
    _, session = kernel
    pair = [statements[n] for n in ("List.Subperm.perm_of_length_le", "List.Subperm.length_le")]
    reserved = [statements[n] for n in ("Vector.get_reverse", "Fin.coe_divNat")]

    def item(g, split, stream):
        return dict(group=g.module, client=g.name, id="synthetic-" + g.name, split=split,
                    challenge_receipt=g.receipt, stream_kind=stream)

    arena = dict(unmodified=[item(g, "D1", "unmodified") for g in pair], base_bundles=[],
                 transition_clients=[item(g, "Eval", "reserved") for g in reserved])
    _fake_panel(monkeypatch, tmp_path, arena_a={}, arena_b=arena)
    ready = census._Ready((), session, {(g.module, g.name): g for g in pair + reserved})
    monkeypatch.setattr(census, "_readiness", lambda *args: nullcontext(ready))
    return census._formal_inventory(arena, ready)


def test_p0_02_p1_10_contravariant_replay_on_isolated_pair(formal_pair, tmp_path, monkeypatch):
    expected = formal_pair
    refute = maps.batteries_source_refutation
    path = tmp_path / census.AUDITOR_FILE
    checked = []

    def check_commitment(source):
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        sealed = [r for r in rows if r["record_type"] == "candidate_commitment"]
        assert len(sealed) == len(expected)
        assert [(r["client_theorem"], r["derivation_rule"], r["theorem_type_digest"], r["subgoal_prop"])
                for r in sealed] == [(c.origin.client, c.derivation_rule, c.theorem_type_digest, c.claim)
                                      for c in expected]
        assert all(r["verification_sha256"] and r["canonical_claim_id"] for r in sealed)
        checked.append(source)

    def first(run):
        run.enter("arena_a")
        check_commitment(None)
        return _examples(), 1

    def witness(imports, source, proof, context, archive):
        check_commitment(source)
        return refute(imports, source, proof, context, archive)

    monkeypatch.setattr(census, "run_arena_a_census", first)
    monkeypatch.setattr(maps, "batteries_source_refutation", witness)
    report = census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody")
    assert report["verdict"] == "HOLD"
    assert 0 < report["arena_b"]["opportunities_total"] < 10
    assert report["arena_b"]["distinct_groups"] == report["arena_b"]["transition_candidates"] == 1
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    accepted = [r for r in rows if r["record_type"] == "opportunity_accepted"]
    assert len(accepted) == report["arena_b"]["opportunities_total"]
    for r in accepted:
        assert r["source_claim"] in checked and r["target_claim"] not in checked
        assert r["source_client"] != r["target_client"] and r["mapping"]["proof"] == r["proof"]
        assert r["witness"] and r["proof_or_witness_digest"] and r["verification_sha256"]
        assert r["denial"]["status"] == EvidenceStatus.T_MINUS_C0 and r["exclusion"]["neg_rechecked"]
        assert r["allowed_axioms"] == [] and r["proof"] in r["application"] and r["witness"] in r["application"]
        assert r["target_client"] == "List.Subperm.length_le" and "LE.le" in r["target_claim"]
        assert r["exclusion"]["direction"] == "TARGET_IMPLIES_SOURCE"
    transitions = [r for r in rows if r["record_type"] == "transition_candidate"]
    assert len(transitions) == 2 and all(r["verified"] and all(r["results"]) for r in transitions)
    assert all(r["checks"] and r["theorem_type_digest"] for r in transitions)


@pytest.fixture
def synced_log(tmp_path, monkeypatch):
    path = tmp_path / census.AUDITOR_FILE
    synced = []
    fsync = os.fsync

    def observe_sync(fd):
        fsync(fd)
        if path.exists() and os.path.samestat(os.fstat(fd), path.stat()):
            synced.append(path.read_bytes())

    monkeypatch.setattr(os, "fsync", observe_sync)
    return synced


def test_p1_10_invalid_map_synced_before_next_verification(tmp_path, monkeypatch, synced_log):
    _fake_panel(monkeypatch, tmp_path, arena_a={})
    a = census._Origin("3", "D1", "a", "unmodified", "1")
    b = replace(a, client="b", bundle_id="2")
    claim = maps.ArenaAClaim("age_days", (7, 28), "day", 1, 0, 28)
    source = census._Candidate(a, claim)
    target = census._Candidate(b, replace(claim, domain=(90,)))
    plan = census._Proposal(source, target, "DOMAIN_INCLUSION")
    mapping = maps.ArenaAMap(source.claim, target.claim, plan.rule)

    def first(run):
        run.enter("arena_a")
        run.verify_map(plan, "fixture", 0, mapping)
        run.verify_map(plan, "fixture", 1, mapping)
        return [], 0

    monkeypatch.setattr(census, "run_arena_a_census", first)
    census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody")
    assert len(synced_log[0].splitlines()) == 1
    row = json.loads(synced_log[0])
    assert row["record_type"] == "opportunity_rejected" and row["reason"] == "INVALID_MAP"
    assert row["order"] == 0 and len(synced_log[1].splitlines()) == 2


@pytest.mark.parametrize("arena", ["arena_a", "arena_b"])
@pytest.mark.parametrize("failure", ["exception", "missing"])
def test_p1_10_failed_exclusion_synced_before_abort(tmp_path, monkeypatch, request, synced_log, arena, failure):
    if arena == "arena_b":
        request.getfixturevalue("formal_pair")

        def first(run):
            run.enter("arena_a")
            return _examples(), 1

        monkeypatch.setattr(census, "run_arena_a_census", first)
        verifier = "batteries_target_exclusion"
    else:
        clients = _synthetic_clients(["3"])
        _fake_panel(monkeypatch, tmp_path, arena_a=clients)
        inputs = tuple(census._Projection("3", c.client, c.split, c.stream_kind, (7, 28, 90))
                       for c in census._clients(clients))
        monkeypatch.setattr(census, "_readiness", lambda *args: nullcontext(census._Ready(inputs, None, {})))
        verifier = "target_exclusion"

    attempted = []
    path = tmp_path / census.AUDITOR_FILE

    def fail(mapping, state, denial_id, witness, *args):
        attempted.append((mapping, denial_id, witness))
        if failure == "exception":
            raise RuntimeError("injected private verification failure")
        return None

    monkeypatch.setattr(maps, verifier, fail)
    result = census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody")
    assert result == {"verdict": "HOLD", "reason": "CENSUS_ABORTED"}
    assert not (tmp_path / census.REPORT_FILE).exists()
    assert path.stat().st_mode & 0o077 == 0 and synced_log[-1] == path.read_bytes()
    mapping, denial_id, witness = attempted[0]
    row = json.loads(synced_log[-1].splitlines()[-1])
    assert row["arena"] == arena and row["record_type"] == "opportunity_rejected"
    assert row["source_claim"] == census.semantic(mapping.source)
    assert row["target_claim"] == census.semantic(mapping.target)
    assert row["source_client"] != row["target_client"]
    assert row["proof"] == getattr(mapping, "proof", None)
    assert row["witness"] == census.semantic(witness) and row["denial"]["receipt_id"] == denial_id
    assert row["map_verified"] and not row["exclusion_verified"]
    assert row["reason"] == ("RuntimeError: injected private verification failure" if failure == "exception"
                             else "ValueError: missing target exclusion")
    digest = row.pop("verification_sha256")
    assert digest == census.canonical_semantic_hash(row)


def test_no_unlocked_arena_entry():
    for runner in (census.run_arena_a_census, census.run_arena_b_census):
        with pytest.raises(ValueError, match="custodian"):
            runner(None)


def test_filter_canonical_pairs_and_require_distinct_origins():
    rows = _examples()
    rows.extend([dict(rows[0], source_client="other", target_client="another", stream_kind="intervened"),
                 dict(rows[0], target_claim_id="a0"), dict(rows[1], target_client="s1", target_claim_id="c"),
                 dict(rows[2], exclusion_verified=False, target_claim_id="d"),
                 dict(rows[2], map_verified=False, target_claim_id="e")])
    assert list(census._distinct(rows)) == _examples()
    assert census._passes(census._aggregate(_examples(), 1))


@pytest.mark.parametrize("missing", [
    "opportunities_total", "distinct_groups", "unmodified_opportunities",
    "transition_candidates",
])
def test_each_minimum_is_necessary(missing):
    totals = census._aggregate(_examples(), 1)
    totals[missing] -= 1
    assert not census._passes(totals)


def test_one_shot_durable_private_and_non_overwriting(scratch, monkeypatch):
    frozen = manifest.freeze_panel_manifest(scratch, require_clean_git=False)
    verify = manifest.verify_panel_manifest
    monkeypatch.setattr(manifest, "verify_panel_manifest", lambda p: verify(p, require_clean_git=False))
    monkeypatch.setattr(census, "_readiness", lambda *args: nullcontext(census._Ready((), None, {})))
    monkeypatch.setattr(census, "_ROOT", scratch)

    def synthetic(run, name):
        run.enter(name)
        for row in _examples():
            run.write(name, "opportunity_accepted", **row)
        with run.marker_path.open() as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert json.load(lock)["manifest_sha256"] == frozen["manifest_sha256"]
        return _examples(), 1

    monkeypatch.setattr(census, "run_arena_a_census", lambda run: synthetic(run, "arena_a"))
    monkeypatch.setattr(census, "run_arena_b_census", lambda run: synthetic(run, "arena_b"))
    report = census.run_one_shot_census(scratch, custody_dir=scratch / "custody")
    assert report["verdict"] == "CENSUS_PASS"
    assert set(report) == {"arena_a", "arena_b", "verdict", "manifest_sha256", "auditor_log_sha256"}
    public = (scratch / census.REPORT_FILE).read_bytes()
    private = (scratch / census.AUDITOR_FILE).read_bytes()
    assert json.loads(public) == report and b"source_client" not in public and b"target_claim_id" not in public
    assert sha256(private).hexdigest() == report["auditor_log_sha256"]
    assert len(private.splitlines()) == 20 and b"source_client" in private
    assert (scratch / census.AUDITOR_FILE).stat().st_mode & 0o077 == 0
    assert census.run_one_shot_census(scratch, custody_dir=scratch / "custody") == {"verdict": "HOLD", "reason": "ONE_SHOT_ALREADY_EXECUTED"}
    assert (scratch / census.REPORT_FILE).read_bytes() == public
    assert (scratch / census.AUDITOR_FILE).read_bytes() == private


@pytest.mark.parametrize("first", [True, False])
def test_stop_on_either_arena_and_no_retry(tmp_path, monkeypatch, first):
    _fake_panel(monkeypatch, tmp_path)
    monkeypatch.setattr(census, "run_arena_a_census", lambda run: (_examples(), int(not first)))

    def second(run):
        assert not first
        return _examples()[:-1], 1

    monkeypatch.setattr(census, "run_arena_b_census", second)
    result = census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody")
    assert result["verdict"] == "HOLD" and "arena_a" in result
    assert ("arena_b" not in result) == first
    assert census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody")["reason"] == "ONE_SHOT_ALREADY_EXECUTED"


def test_concurrent_claim_and_interruption(tmp_path, monkeypatch):
    _fake_panel(monkeypatch, tmp_path)
    # Worker threads have no pytest runner on their stacks. Race on the
    # default custody path, redirected to this fixture's private directory.
    monkeypatch.setattr(census, "DEFAULT_CENSUS_CUSTODY_DIR", tmp_path / "custody")
    barrier = Barrier(2)
    attempts = []

    def interrupted(run):
        attempts.append(run.digest)
        raise RuntimeError("candidate details stay private")

    def compete():
        barrier.wait(timeout=10)
        return census.run_one_shot_census(tmp_path)

    monkeypatch.setattr(census, "run_arena_a_census", interrupted)
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(compete) for _ in range(2)]
        assert {f.result()["reason"] for f in jobs} == {"CENSUS_ABORTED", "ONE_SHOT_ALREADY_EXECUTED"}
    assert len(attempts) == 1
    assert census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody")["reason"] == "ONE_SHOT_ALREADY_EXECUTED"
    assert not (tmp_path / census.REPORT_FILE).exists()


@pytest.mark.parametrize("path", [manifest.LOCK_FILE, census.REPORT_FILE, census.AUDITOR_FILE])
def test_existing_empty_marker_fails_closed(tmp_path, monkeypatch, path):
    _fake_panel(monkeypatch, tmp_path)
    (tmp_path / path).touch()
    assert census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody")["reason"] == "ONE_SHOT_ALREADY_EXECUTED"


def test_power_hold_precedes_lock(tmp_path, monkeypatch):
    frozen = _fake_panel(monkeypatch, tmp_path)
    frozen["power_audit"] = {"verdict": "HOLD"}
    monkeypatch.setattr(census, "run_arena_a_census", lambda run: pytest.fail("census executed"))
    assert census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody") == {"verdict": "HOLD", "reason": "POWER_PRE_GATE"}
    assert not list(tmp_path.iterdir())


def test_tampered_power_and_alternate_lock_root_fail_closed(scratch, monkeypatch):
    manifest.freeze_panel_manifest(scratch, require_clean_git=False)
    verify = manifest.verify_panel_manifest
    monkeypatch.setattr(manifest, "verify_panel_manifest", lambda p: verify(p, require_clean_git=False))
    assert census.run_one_shot_census(scratch, custody_dir=scratch / "custody")["reason"] == "UNTRUSTED_PANEL_DIRECTORY"
    monkeypatch.setattr(census, "_ROOT", scratch)
    (scratch / manifest.POWER_FILE).write_text('{"verdict":"PASS"}')
    assert census.run_one_shot_census(scratch, custody_dir=scratch / "custody")["reason"] == "INVALID_PANEL"
    assert not (scratch / manifest.LOCK_FILE).exists()

@pytest.mark.parametrize(("rank", "column", "cells", "expected"), [
    ("1", "V", ("24.5", "12", "0.125"), (Fraction(1, 8), 12, Fraction(49, 2))),
    ("3", "Age_days", ("90", "7", "28"), (7, 28, 90)),
    ("4", "cooler", (20, 20), (20,)),
    ("5", "Batch", (4, 4), (4,)),
    ("6", "pctid", (75, 75), (75,)),
    ("7", "Month", tuple(range(1, 13)), tuple(range(1, 13))),
    ("8", "Date", tuple(f"1980-{m:02}-11" for m in range(1, 13)), tuple(range(1, 13))),
    ("R1", "Timestamp", tuple(f"2011-{m:02}-12 00:00:00" for m in range(1, 13)), tuple(range(1, 13))),
])
def test_blind_physical_projection_per_parser(tmp_path, monkeypatch, rank, column, cells, expected):
    rows = [ParsedRow({column: x, "response": i}, "group", str(i), False) for i, x in enumerate(cells)]
    origin = dict(id="bundle", group=rank, split="D1", client="group", stream_kind="unmodified")
    source = dict(assets=[], table_sha256=_table_hash(rows), rows=len(rows), bundles={"group": "D1"})
    arena = dict(selected=[rank], sources={rank: source}, unmodified=[origin],
                 base_bundles=[], transition_clients=[])
    monkeypatch.setattr(census, "parse_arena_a", lambda rank, assets: {"measurements": iter(rows)})
    projection, = census._replay_a(tmp_path, arena)
    assert projection == census._Projection(rank, "group", "D1", "unmodified", expected)
    claims = tuple(census._physical_claims(projection))
    assert claims and all(c.domain == expected for c in claims)
    if rank in ("1", "3", "4", "6"):
        base = claims[0]
        converted = next(c for c in claims if c.unit != base.unit)
        assert maps.ArenaAMap(converted, base, "DIMENSIONAL_UNIT_IDENTITY").verify()
        assert census.canonical_claim_id(converted) == census.canonical_claim_id(base)
    rows[0].fields["response"] = -999
    with pytest.raises(ValueError, match="canonical table"):
        census._replay_a(tmp_path, arena)
    source["table_sha256"] = _table_hash(rows)
    replayed, = census._replay_a(tmp_path, arena)
    assert replayed == projection and tuple(census._physical_claims(replayed)) == claims


def test_raw_integrity_and_sorted_cap_before_enumeration(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    receipt = dict(url="fixture", bytes=3, sha256=sha256(b"abc").hexdigest())
    asset = dict(path="workflow/stage0_k0/data.csv", receipt=receipt)
    client = census._Origin("3", "D1", "recipe", "unmodified", "id")
    rows = [ParsedRow({"Age_days": x}, "recipe", str(x), False, available=x != 0)
            for x in [300, *range(300, -1, -1)]]
    source = dict(assets=[asset], table_sha256=_table_hash(rows), rows=len(rows), bundles={"recipe": "D1"})
    monkeypatch.setattr(census, "parse_arena_a", lambda *args: pytest.fail("parsed unauthenticated data"))
    for invalid in (None, b"ab", b"acd"):
        if invalid:
            path.write_bytes(invalid)
        with pytest.raises(ValueError, match="raw archive"):
            census._inputs(tmp_path, "3", source, [client])
    path.write_bytes(b"abc")
    monkeypatch.setattr(census, "parse_arena_a", lambda *args: {"measurements": rows})
    assert census._inputs(tmp_path, "3", source, [client]) == {"recipe": tuple(range(1, 257))}


def test_inactive_guard_points_cannot_hide_non_inclusion():
    source = maps.ArenaAClaim("age_days", (7, 28), "day", 1, 0, 28, (28, 28))
    target = replace(source, domain=(28, 90))
    assert source.effective_domain() == target.effective_domain() == (28,)
    assert not maps.ArenaAMap(source, target, "DOMAIN_INCLUSION").verify()
    assert not maps.ArenaAMap(source, replace(target, guard=None), "SCOPE_RESTRICTION").verify()
    converted = replace(target, unit="hour", slope=24, lower=24 * 28)
    assert not maps.ArenaAMap(source, converted, "DIMENSIONAL_UNIT_IDENTITY").verify()


def test_p1_01_kernel_blocks_church_bottom_and_preserves_data_guards(kernel):
    archive, session = kernel
    imports = ("Batteries.Data.List.Basic",)
    mapping = maps.BatteriesPositiveMap(
        imports, "∀ (P : Prop), (0 = 1 → P) → P", "∀ (P : Prop), P",
        "fun hB P _ => hB P", "GUARD_DROP")
    # A genuine, well-typed term. The semantic guard must reject it even
    # when neither the spelling nor the proof spine trips a lexical filter.
    assert maps._positive_batteries(mapping.proof, mapping.rule_kind)
    assert session.check(imports, mapping.implication, mapping.proof)
    assert not mapping.verify(archive)
    for source, target, proof in (
        ("∀ (P : Prop), 0 < 2 → P", "∀ (P : Prop), P", "fun hB P _ => hB P"),
        ("∀ (x : Nat), x < 2 → False", "∀ (x : Nat), False", "fun hB x _ => hB x"),
        ("∀ (x : Nat), x < 2 → ¬ x = 0", "∀ (x : Nat), ¬ x = 0", "fun hB x _ => hB x"),
        ("∀ (x : Empty), 0 < 2 → 0 = 1", "∀ (x : Empty), 0 = 1", "fun hB x _ => hB x"),
    ):
        statement = f"({target}) → ({source})"
        assert session.check(imports, statement, proof)
        assert not session.check(imports, statement, proof, positive="GUARD_DROP")
    for guard in ("i < n", "i ≠ n", "¬ (i = n)"):
        ordinary = replace(mapping, source=f"∀ (i n : Nat), {guard} → i = n",
                           target="∀ (i n : Nat), i = n", proof="fun hB i n _ => hB i n")
        assert ordinary.verify(archive)
    polymorphic = replace(mapping, source="∀ (α : Type) (i n : α), i ≠ n → i = n",
                          target="∀ (α : Type) (i n : α), i = n", proof="fun hB a i n _ => hB a i n")
    assert polymorphic.verify(archive)
    assert replace(mapping, source="∀ (i n : Nat), @Eq Nat i n",
                   target="∀ {α : Type} (i n : α), i = n", proof="fun hB => @hB Nat",
                   rule_kind="UNIV_SPECIALIZE").verify(archive)


def test_p1_08_kernel_alpha_normalization_and_wrapper_rejection(kernel):
    archive, session = kernel
    imports = ("Batteries.Data.List.Basic",)
    target = "∀ (x y : Nat), x = y"
    key = session.canonical(imports, target)
    assert key and session.canonical(imports, "∀ (x : Nat), x.noSuchField = 3") is None
    vacuous = maps.BatteriesPositiveMap(imports, "0 = 1", "∀ (_ : Nat), 0 = 1",
                                        "fun hB => hB 0", "UNIV_SPECIALIZE")
    assert session.check(imports, vacuous.implication, vacuous.proof)
    assert not vacuous.verify(archive)
    for stmt in ("∀ (β γ : Nat), (β = γ)", "((∀ (x : Nat) (y : Nat), ((x) = ((y)))))",
                 "∀ (n m : Nat), let k := n; k = m", "∀ (n m : Nat), 0 = 0 → n = m",
                 "∀ (n m : Nat), n = n → n = m", "∀ (n m : Nat), n + 1 = m + 1",
                 "∀ (n m : Nat), Nat.succ n = Nat.succ m"):
        assert session.canonical(imports, stmt) == key
        assert census.canonical_claim_id(stmt) == census.canonical_claim_id(target)
    for src, proof, rule in (
        ("∀ (β γ : Nat), β = γ", "fun hB x y => hB x y", "UNIV_SPECIALIZE"),
        ("((" + target + "))", "fun hB x y => hB x y", "UNIV_SPECIALIZE"),
        ("∀ (n m : Nat), 0 = 0 → n = m", "fun hB n m _ => hB n m", "GUARD_DROP"),
        ("∀ (n m : Nat), n = n → n = m", "fun hB n m _ => hB n m", "GUARD_DROP"),
        ("∀ (n m : Nat), n + 1 = m + 1", "fun hB n m => congrArg Nat.succ (hB n m)", "CONGR_ARG"),
        ("∀ (n m : Nat), Nat.succ n = Nat.succ m", "fun hB n m => congrArg Nat.succ (hB n m)", "CONGR_ARG"),
    ):
        mapping = maps.BatteriesPositiveMap(imports, src, target, proof, rule)
        assert session.check(imports, mapping.implication, proof)
        assert not mapping.verify(archive)


@pytest.mark.parametrize(("rule", "source", "target", "proof", "instance"), [
    ("GUARD_DROP", "∀ (x y : Nat), (0 + x = x) → x = y", "∀ (x y : Nat), x = y",
     "fun hB x y _ => hB x y", "h 0 1 rfl"),
    ("CONGR_ARG", "∀ (n m : Nat), Nat.pred (n + 1) = Nat.pred (m + 1)",
     "∀ (n m : Nat), n + 1 = m + 1", "fun hB n m => congrArg Nat.pred (hB n m)", "h 0 1"),
    ("UNIV_SPECIALIZE", "∀ (b a : Nat), a = b + 1", "∀ (a b : Nat), a = b + 1",
     "fun hB b a => hB a b", "h 0 0"),
], ids=["redundant-zero-add", "reversible-pred", "binder-permutation"])
def test_p1_08_equivalent_pairs_have_no_target_exclusion(kernel, rule, source, target, proof, instance):
    archive, session = kernel
    imports = ("Batteries.Data.List.Basic",)
    mapping = maps.BatteriesPositiveMap(imports, source, target, proof, rule)
    assert maps._positive_batteries(proof, rule)
    assert session.check(imports, mapping.implication, proof)
    assert census.canonical_claim_id(source, imports) == census.canonical_claim_id(target, imports)
    assert not mapping.verify(archive)
    witness = f"fun h => (by decide : ¬ (0 = 1)) ({instance})"
    denial = maps.batteries_source_refutation(imports, source, witness, "fixture", archive)
    assert denial and denial.verified
    state = census._state(source, target, denial)
    assert maps.batteries_target_exclusion(mapping, state, denial.receipt_id, witness, archive) is None


@pytest.mark.parametrize("guard", ["0 + x = x", "x + 0 = x", "0 = 0", "True", "0 < 2"])
def test_p1_08_trivial_guard_rejected_even_with_specialization(kernel, guard):
    archive, session = kernel
    # Even though the second Nat argument is genuinely specialized, a
    # provable guard cannot justify classifying the proof as GUARD_DROP.
    mapping = maps.BatteriesPositiveMap(
        ASSOC, f"∀ (x : Nat), ({guard}) → x = 1", "∀ (x y : Nat), x = y",
        "fun hB x _ => hB x 1", "GUARD_DROP")
    assert session.check(ASSOC, mapping.implication, mapping.proof)
    assert not mapping.verify(archive)


def test_p1_08_reverse_proof_rejects_pred_on_positive_operands(kernel):
    archive, session = kernel
    prefix = "∀ (n m : Nat), 0 < n → 0 < m → "
    mapping = maps.BatteriesPositiveMap(
        ASSOC, prefix + "Nat.pred n = Nat.pred m", prefix + "n = m",
        "fun hB n m hn hm => congrArg Nat.pred (hB n m hn hm)", "CONGR_ARG")
    assert session.check(ASSOC, mapping.implication, mapping.proof)
    assert not mapping.verify(archive)


@pytest.mark.parametrize(("domains", "expected"), [
    (((7,), (90,)), 24),
    (((7, 28), (7, 28, 90)), 42),
    (((7, 28), (7, 28, 90), (7, 28, 365)), 66),
    (((7, 28, 90), (7, 28, 90)), 48),
], ids=["disjoint", "nested", "two-distinct-inclusions", "equal-support"])
def test_client_own_domains_and_normalized_transfers(tmp_path, monkeypatch, domains, expected):
    clients = [dict(group="3", split="D1", stream_kind="unmodified", id=f"bundle-{i}", client=str(i))
               for i in range(len(domains))]
    rows = [ParsedRow({"Age_days": x, "Compressive_Strength": "secret-response"}, str(i), str(i), x > 28)
            for i, domain in enumerate(domains) for x in domain]
    source = dict(assets=[], rows=len(rows), table_sha256=_table_hash(rows),
                  bundles={c["client"]: "D1" for c in clients})
    arena = dict(selected=["3"], sources={"3": source}, base_bundles=[], unmodified=clients,
                 transition_clients=[])
    monkeypatch.setattr(census, "parse_arena_a", lambda *args: {"measurements": rows})
    _fake_panel(monkeypatch, tmp_path, arena_a=arena)
    log = tmp_path / census.AUDITOR_FILE
    # Each client commits six thresholds in days and hours, plus six more
    # for each nonempty, strictly narrower guard on either side of day 28.
    refute = maps.source_refutation
    checked = []

    def source_only(claim, witness, context):
        if not checked:
            # The private inventory must already be visible to a separate reader.
            assert sum(json.loads(r)["record_type"] == "candidate_commitment"
                       for r in log.read_bytes().splitlines()) == expected
        checked.append(claim.domain)
        return refute(claim, witness, context)

    monkeypatch.setattr(maps, "source_refutation", source_only)
    report = census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "custody")
    assert b"secret-response" not in log.read_bytes()
    records = [json.loads(r) for r in log.read_bytes().splitlines()]
    committed = [r for r in records if r["record_type"] == "candidate_commitment"]
    accepted = [r for r in records if r["record_type"] == "opportunity_accepted"]
    rejected = [r for r in records if r["record_type"] == "opportunity_rejected"]
    assert len(committed) == expected and rejected
    assert all(r["claim"]["domain"] == list(map(str, domains[int(r["client_id"])])) for r in committed)
    assert len(accepted) == report["arena_a"]["opportunities_total"]
    assert len(accepted) == len({(r["source_claim_id"], r["target_claim_id"]) for r in accepted})
    assert all(r["source_client"] != r["target_client"] and r["denial"]["status"] == EvidenceStatus.T_MINUS_C0
               and r["exclusion"]["entailment_checked"] for r in accepted)
    if domains[0] == (7,):
        # The target satisfies age ≥ 28. Age 7 was never measured there.
        assert not accepted and not checked
    elif domains[0] == (7, 28):
        assert set(checked) == {(7, 28)}
        transfers = [r for r in accepted if r["source_claim"]["lower"] == "28"]
        assert len(transfers) == len(domains) - 1
        assert {r["target_client"] for r in transfers} == {c["client"] for c in clients[1:]}
        assert all(r["rule_kind"] == "DOMAIN_INCLUSION" and r["witness"] == "7" for r in transfers)
    else:
        assert accepted and {r["rule_kind"] for r in accepted} == {"SCOPE_RESTRICTION"}
        assert any(r["rule_kind"] == "DIMENSIONAL_UNIT_IDENTITY" and r["map_verified"]
                   and r["source_claim_id"] == r["target_claim_id"] for r in rejected)


def test_p1_09_two_natural_opportunities_in_one_group_suffice():
    records = _examples()
    records[1]["group"] = records[0]["group"]
    totals = census._aggregate(records, 1)
    assert totals["distinct_groups"] == 3 and totals["unmodified_groups"] == 1
    assert totals["unmodified_opportunities"] == 2 and census._passes(totals)
    assert "unmodified_groups" not in census.enumerator_spec()["minima"]


@pytest.mark.parametrize("failure", ["asset", "table", "archive", "qualification", "worker", "inspector", None])
def test_p1_04_readiness_before_irreversible_reservation(tmp_path, monkeypatch, failure):
    # One authenticated synthetic table. Never assign the upstream roster.
    root, custody = tmp_path, tmp_path / "custody"
    asset = root / "raw.bin"
    asset.write_bytes(b"bad" if failure == "asset" else b"raw")
    receipt = dict(url="fixture", bytes=3, sha256=sha256(b"raw").hexdigest())
    rows = [ParsedRow({"Age_days": 7}, "a", "1", False)]
    source = dict(assets=[dict(path="workflow/stage0_k0/raw.bin", receipt=receipt)],
                  bundles={"a": "D1"}, rows=1, table_sha256="bad" if failure == "table" else _table_hash(rows))
    arena = dict(selected=["3"], sources={"3": source}, unmodified=[
        dict(group="3", split="D1", stream_kind="unmodified", client="a", id="one")],
        base_bundles=[], transition_clients=[])
    formal = dict(archive="release.zip", archive_sha256=maps.BATTERIES_SHA256, details=[])
    frozen = dict(protocol_version="v1.4", manifest_sha256="b"*64, power_audit={"verdict": "PASS"},
                  arena_a=arena, arena_b=formal)
    monkeypatch.setattr(census, "_ROOT", root)
    monkeypatch.setattr(manifest, "verify_panel_manifest", lambda path: frozen)
    monkeypatch.setattr(census, "parse_arena_a", lambda *args: {"measurements": rows})
    events = []

    def step(name):
        assert not custody.exists() and not (root / census.AUDITOR_FILE).exists()
        events.append(name)

    def qualify():
        step("qualification")
        return {"passed": failure != "qualification"}

    class Workers:
        def prepare(self):
            step("worker")
            if failure == "worker":
                raise RuntimeError("worker unavailable")

    def inspect(session, details):
        step("inspector")
        if failure == "inspector":
            raise ValueError("bad challenge receipt")
        return {}

    def search(run):
        events.append("search")
        assert run.marker_path.is_file()
        assert run.ready.inputs[0].client_own_sorted_input_domain == (7,)
        return [], 0

    if failure == "archive":
        (root / formal["archive"]).write_bytes(b"bad pin")
    else:
        monkeypatch.setattr(maps, "batteries_session", lambda archive: nullcontext(Workers()))
    monkeypatch.setattr(maps.lean, "run_lean435_requalification", qualify)
    monkeypatch.setattr(census, "_inspect_types", inspect)
    monkeypatch.setattr(census, "run_arena_a_census", search)
    result = census.run_one_shot_census(root, custody_dir=custody)
    if failure:
        assert result == {"reason": "INVALID_PANEL", "verdict": "HOLD"}
        assert not custody.exists() and not (root / manifest.LOCK_FILE).exists()
        assert "search" not in events and not (root / census.AUDITOR_FILE).exists()
    else:
        assert events == ["qualification", "worker", "inspector", "search"]
        assert result["arena_a"]["opportunities_total"] == 0
        assert len(list(custody.rglob(manifest.LOCK_FILE))) == 1


def test_p1_11_persistent_custody_rejects_relocated_worktree(tmp_path, monkeypatch):
    a, b, custody = (tmp_path / name for name in ("checkout-a", "checkout-b", "private"))
    a.mkdir()
    b.mkdir()
    frozen = _fake_panel(monkeypatch, a)
    monkeypatch.setattr(census, "run_arena_a_census", lambda run: ([], 0))
    assert census.run_one_shot_census(a, custody_dir=custody)["verdict"] == "HOLD"
    marker, = custody.rglob(manifest.LOCK_FILE)
    assert marker.stat().st_mode & 0o077 == 0
    original = marker.read_bytes()
    monkeypatch.setattr(census, "_ROOT", b)
    assert census.run_one_shot_census(b, custody_dir=custody)["reason"] == "ONE_SHOT_ALREADY_EXECUTED"
    assert marker.read_bytes() == original and not list(b.iterdir())
    frozen["manifest_sha256"] = "c"*64
    assert "arena_a" in census.run_one_shot_census(b, custody_dir=custody)
    assert len(list(custody.rglob(manifest.LOCK_FILE))) == 2


def test_p1_11_custom_custody_only_under_active_pytest(tmp_path, monkeypatch):
    _fake_panel(monkeypatch, tmp_path)
    assert census.DEFAULT_CENSUS_CUSTODY_DIR == Path.home() / ".config/hegel_dual/stage0_k0_custody"
    for label in (None, "fake.py::test_x", "fake.py (call)", "fake.py::test_x (invalid)"):
        if label is None:
            monkeypatch.delenv("PYTEST_CURRENT_TEST")
        else:
            monkeypatch.setenv("PYTEST_CURRENT_TEST", label)
        with pytest.raises(ValueError, match="active pytest"):
            census.run_one_shot_census(tmp_path, custody_dir=tmp_path / "other")
    assert not list(tmp_path.iterdir())


def test_p1_11_standalone_import_and_forged_pytest_label_cannot_redirect_custody(tmp_path):
    script = """
import os, sys
from pathlib import Path
import pytest
sys.path.insert(0, sys.argv[1])
from hegel_dual.stage0 import k0_3_census as census
os.environ["PYTEST_CURRENT_TEST"] = "fake.py::test_x (call)"
census._ROOT = Path.cwd()
with pytest.raises(ValueError, match="active pytest"):
    census.run_one_shot_census(Path.cwd(), custody_dir=Path.cwd() / "other")
"""
    subprocess.run([sys.executable, "-B", "-W", "error", "-c", script, str(manifest._REPO)],
                   cwd=tmp_path, check=True)
    assert not list(tmp_path.iterdir())
