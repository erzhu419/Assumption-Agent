"""Offline K0-3 checks. No production runner is invoked on admitted clients."""

import fcntl
import json
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
    ("CONGR_ARG", f"∀ (x : {TYPE}), Nat.succ x.length = Nat.succ 3", EQ,
     "fun hB x => congrArg Nat.succ (hB x)"),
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


def test_batched_proper_imports_all_families(kernel):
    archive, session = kernel
    # Synthetic signatures and constants, never enumerated panel statements.
    for view in census._VIEWS.values():
        imports = (view.module,)
        for term in view.terms():
            assert session.check(imports, f"({term}) = ({term})", "rfl"), term
        for depth in range(view.case_depth + 1):
            assert census._constructor_case(session, view, depth), (view.carrier, depth)
        head = f"∀ (z : {view.carrier}), "
        obs = view.observation.replace("x.", "z.")
        for n in range(5, 9):
            eq, order = f"{head}{obs} = {n}", f"{head}{n} ≤ {obs}"
            mapping = replace(EXAMPLE, imports=imports, source=order, target=eq,
                              proof="fun hB z => Nat.le_of_eq (Eq.symm (hB z))")
            assert mapping.verify(archive)
            term = next(view.terms())
            witness = f"fun h => (by decide : ¬ ({n} ≤ {obs.replace('z.', term + '.')})) (h {term})"
            receipt = maps.batteries_source_refutation(imports, order, witness, "test", archive)
            assert receipt
            state = census._state(order, eq, receipt)
            assert maps.batteries_target_exclusion(mapping, state, receipt.receipt_id, witness, archive)


def test_crossing_power_exact_minimum_and_eligible_population():
    audit = manifest.compute_statistical_power_plan()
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
def test_underpowered_plans(budget):
    audit = manifest.compute_statistical_power_plan(CostPlan(budget))
    assert audit["verdict"] == audit["shared"]["cases"][-1]["status"] == "HOLD"
    assert audit["shared"]["cases"][-1]["checks"]["stochastic"]["percentage"] < 90


@pytest.fixture
def scratch(tmp_path):
    for name in manifest._INPUTS:
        shutil.copyfile(RECEIPTS / name, tmp_path / name)
    return tmp_path


def test_manifest_replay_and_blinding(scratch):
    frozen = manifest.freeze_panel_manifest(scratch)
    assert frozen == manifest.verify_panel_manifest(scratch)
    assert frozen["git_head"] == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert len(frozen["protocol_sha256"]) == 5
    assert frozen["inputs_sha256"] == {f: sha256((scratch / f).read_bytes()).hexdigest()
                                       for f in manifest._INPUTS}
    assert frozen["enumerator_version"] == "k0-neutral-enum-v1"
    assert frozen["enumerator"] == census.enumerator_spec()
    assert frozen["power_audit"] == manifest.compute_statistical_power_plan()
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
        assert all(c["split"] != "Regression" for c in clients)
    assert Counter(c["stratum"] for c in a["base_bundles"]) == {"C0": 20, "S-": 20}
    assert [c["j"] for c in a["base_bundles"] if c["stratum"] == "S-"] == list(range(1, 21))
    with pytest.raises(FileExistsError):
        manifest.freeze_panel_manifest(scratch)
    assert frozen.pop("manifest_sha256") == sha256(manifest.canonical_json(frozen)).hexdigest()
    frozen["arena_b"]["base_bundles"][0]["client"] = "unscreened"
    frozen["manifest_sha256"] = sha256(manifest.canonical_json(frozen)).hexdigest()
    (scratch / manifest.MANIFEST_FILE).write_bytes(manifest.canonical_json(frozen))
    with pytest.raises(ValueError):
        manifest.verify_panel_manifest(scratch)


@pytest.mark.parametrize("name", manifest._INPUTS)
def test_unverified_or_tampered_input_cannot_be_frozen(scratch, name):
    path = scratch / name
    if name.endswith("jsonl"):
        path.write_bytes(path.read_bytes().split(b"\n", 1)[1])
    else:
        data = json.loads(path.read_bytes())
        data["verified"] = False
        path.write_bytes(manifest.canonical_json(data))
    with pytest.raises(ValueError):
        manifest.freeze_panel_manifest(scratch)
    assert not (scratch / manifest.MANIFEST_FILE).exists()
    assert not (scratch / manifest.POWER_FILE).exists()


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
    p = census._Proposal(source, census._Candidate(b, alias), "SCOPE_RESTRICTION", ())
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
    frozen = dict(manifest_sha256="a"*64, power_audit={"verdict": "PASS"}, **arenas)
    monkeypatch.setattr(manifest, "verify_panel_manifest", lambda path: frozen)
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
        rows = [ParsedRow({column: x, "response": 777}, f"Fixture.{g}_{n}", str(n), False)
                for n in range(3) for x in (1, middle, high)]
        tables[g] = {"measurements": rows}
        arena["sources"][g] = dict(assets=[], table_sha256=_table_hash(rows), rows=len(rows),
                                    bundles={row.group_id: "Eval" if row.unit_id == "2" else "D1" for row in rows})
    _fake_panel(monkeypatch, tmp_path, arena_a=arena)
    monkeypatch.setattr(census, "parse_arena_a", lambda rank, assets: tables[rank])
    monkeypatch.setattr(census, "run_arena_b_census", lambda run: (_examples(), 1))
    report = census.run_one_shot_census(tmp_path)
    assert report["verdict"] == "CENSUS_PASS"
    assert report["arena_a"]["transition_candidates"] == 1
    assert report["arena_a"]["unmodified_groups"] == 3
    assert set(report["arena_a"]["per_rule_kind"]) == {"DOMAIN_INCLUSION", "SCOPE_RESTRICTION"}
    log = [json.loads(line) for line in (tmp_path / census.AUDITOR_FILE).read_bytes().splitlines()]
    physical = [r for r in log if r["arena"] == "arena_a"]
    assert len({r["commitment_sha256"] for r in physical}) == 1
    assert all(r["source_client"] != r["target_client"] for r in physical)
    identical_inputs = {g: {f"Fixture.{g}_2": (1, 2, 3)} for g in arena["selected"]}
    assert census._transition_a(arena, identical_inputs) == 0
    tables["1"]["measurements"].pop()
    with pytest.raises(ValueError):
        census._inputs(tmp_path, "1", arena["sources"]["1"], list(census._clients(arena))[:2])


def test_formal_enumerator_on_fictitious_clients(kernel, tmp_path, monkeypatch):
    archive, session = kernel
    arena = _synthetic_clients(["fixture1", "fixture2"])
    arena.update(archive=archive.name, archive_sha256=maps.BATTERIES_SHA256)
    # Reuse the temporary archive snapshot and workers. No upstream client IDs
    # or real candidate inventory enter this synthetic run.
    (tmp_path / archive.name).symlink_to(archive)
    monkeypatch.setattr(census, "_VIEWS", {
        "Fixture": census._View("Batteries.Data.List.Basic", "List Nat", "x.reverse.length",
                                "[]", "{i} :: {prev}")})
    _fake_panel(monkeypatch, tmp_path, arena_a={}, arena_b=arena)

    def first(run):
        run.enter("arena_a")
        return _examples(), 1

    monkeypatch.setattr(census, "run_arena_a_census", first)
    assert census._transition_b(arena, session) == 1
    report = census.run_one_shot_census(tmp_path)
    assert report["verdict"] == "HOLD"
    assert 0 < report["arena_b"]["opportunities_total"] < 10
    assert report["arena_b"]["distinct_groups"] == 1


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
    "opportunities_total", "distinct_groups", "unmodified_groups", "unmodified_opportunities",
    "transition_candidates",
])
def test_each_minimum_is_necessary(missing):
    totals = census._aggregate(_examples(), 1)
    totals[missing] -= 1
    assert not census._passes(totals)


def test_one_shot_durable_private_and_non_overwriting(scratch, monkeypatch):
    frozen = manifest.freeze_panel_manifest(scratch)
    monkeypatch.setattr(census, "_ROOT", scratch)

    def synthetic(run, name):
        run.enter(name)
        with (scratch / manifest.LOCK_FILE).open() as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert json.load(lock)["manifest_sha256"] == frozen["manifest_sha256"]
        return _examples(), 1

    monkeypatch.setattr(census, "run_arena_a_census", lambda run: synthetic(run, "arena_a"))
    monkeypatch.setattr(census, "run_arena_b_census", lambda run: synthetic(run, "arena_b"))
    report = census.run_one_shot_census(scratch)
    assert report["verdict"] == "CENSUS_PASS"
    assert set(report) == {"arena_a", "arena_b", "verdict", "manifest_sha256", "auditor_log_sha256"}
    public = (scratch / census.REPORT_FILE).read_bytes()
    private = (scratch / census.AUDITOR_FILE).read_bytes()
    assert json.loads(public) == report and b"source_client" not in public and b"target_claim_id" not in public
    assert sha256(private).hexdigest() == report["auditor_log_sha256"]
    assert len(private.splitlines()) == 20 and b"source_client" in private
    assert (scratch / census.AUDITOR_FILE).stat().st_mode & 0o077 == 0
    assert census.run_one_shot_census(scratch) == {"verdict": "HOLD", "reason": "ONE_SHOT_ALREADY_EXECUTED"}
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
    result = census.run_one_shot_census(tmp_path)
    assert result["verdict"] == "HOLD" and "arena_a" in result
    assert ("arena_b" not in result) == first
    assert census.run_one_shot_census(tmp_path)["reason"] == "ONE_SHOT_ALREADY_EXECUTED"


def test_concurrent_claim_and_interruption(tmp_path, monkeypatch):
    _fake_panel(monkeypatch, tmp_path)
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
    assert census.run_one_shot_census(tmp_path)["reason"] == "ONE_SHOT_ALREADY_EXECUTED"
    assert not (tmp_path / census.REPORT_FILE).exists()


@pytest.mark.parametrize("path", [manifest.LOCK_FILE, census.REPORT_FILE, census.AUDITOR_FILE])
def test_existing_empty_marker_fails_closed(tmp_path, monkeypatch, path):
    _fake_panel(monkeypatch, tmp_path)
    (tmp_path / path).touch()
    assert census.run_one_shot_census(tmp_path)["reason"] == "ONE_SHOT_ALREADY_EXECUTED"


def test_power_hold_precedes_lock(tmp_path, monkeypatch):
    frozen = _fake_panel(monkeypatch, tmp_path)
    frozen["power_audit"] = manifest.compute_statistical_power_plan(CostPlan(16))
    monkeypatch.setattr(census, "run_arena_a_census", lambda run: pytest.fail("census executed"))
    assert census.run_one_shot_census(tmp_path) == {"verdict": "HOLD", "reason": "POWER_PRE_GATE"}
    assert not list(tmp_path.iterdir())


def test_tampered_power_and_alternate_lock_root_fail_closed(scratch, monkeypatch):
    manifest.freeze_panel_manifest(scratch)
    assert census.run_one_shot_census(scratch)["reason"] == "UNTRUSTED_PANEL_DIRECTORY"
    monkeypatch.setattr(census, "_ROOT", scratch)
    (scratch / manifest.POWER_FILE).write_text('{"verdict":"PASS"}')
    assert census.run_one_shot_census(scratch)["reason"] == "INVALID_PANEL"
    assert not (scratch / manifest.LOCK_FILE).exists()
