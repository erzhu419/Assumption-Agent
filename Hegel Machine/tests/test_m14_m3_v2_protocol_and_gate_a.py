"""Strictly offline M3 v2 acceptance checks on synthetic inputs only."""
from collections import Counter, UserDict, deque
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import hmac
from inspect import signature
from itertools import chain, combinations, product, repeat
import json
from pathlib import Path
import subprocess

import pytest

from hegel_machine.cognition import m14_m3_sampler as sampler
from hegel_machine.cognition import m14_m3_v2_lean as lean
from hegel_machine.cognition import m14_m3_v2_solver as solver


@pytest.fixture(scope="module", autouse=True)
def offline_pins():
    lean._offline()
    solver._offline()


def _reference_vector_6_v2(visible):
    """Build the shared nodes of the fixture type in left-to-right postorder."""
    nodes = []

    def node(*fields):
        nodes.append(list(fields))
        return len(nodes) - 1

    def app(fn, arg):
        return node("app", fn, arg)

    # ∀ i : Inhabited Nat, (@default Nat _ = @default Nat _) ∧ ...
    nat_level = ["succ", 0]
    inhabited = node("const", "Inhabited", [nat_level])
    nat = node("const", "Nat", [])
    inhabited_nat = app(inhabited, nat)
    conjunction = node("const", "And", [])
    eq_nat = app(node("const", "Eq", [nat_level]), nat)
    default_nat = app(app(node("const", "Inhabited.default", [nat_level]), nat),
                      {"tag": "INST", "class_type": inhabited_nat})
    lhs = app(app(eq_nat, default_nat), default_nat)
    and_lhs = app(conjunction, lhs)

    # ∀ β : Type visible, β = β. Eq's level is one above the sort of β.
    level = ["succ", visible]
    ty = node("sort", level)
    eq_ty = app(node("const", "Eq", [["succ", level]]), ty)
    beta = node("bvar", 0)
    rhs = node("forall", "default", ty, app(app(eq_ty, beta), beta))
    root = node("forall", "default", inhabited_nat, app(and_lhs, rhs))
    assert root == 20 and len(nodes) == 21
    return {"v": "m14-norm-stmt-v2", "expr": root, "nodes": nodes}


def test_v2_hidden_levels_and_binder_identity():
    # Both hidden occurrences share r, which consumes exactly one position.
    fixtures = """
noncomputable def gateHidden.{u} (_ : Type u) : Inhabited Nat := inferInstance
theorem noGap.{v} (i : Inhabited Nat) :
    @default Nat i = @default Nat i ∧ ∀ β : Type v, β = β := ⟨rfl, fun _ => rfl⟩
theorem gap.{r,v} (i : Inhabited Nat) :
    @default Nat (gateHidden (Type r)) = @default Nat (gateHidden (Type r)) ∧
    ∀ β : Type v, β = β := ⟨rfl, fun _ => rfl⟩
theorem renamed.{w,z} (j : Inhabited Nat) :
    @default Nat (gateHidden (Type z)) = @default Nat (gateHidden (Type z)) ∧
    ∀ γ : Type w, γ = γ := ⟨rfl, fun _ => rfl⟩
theorem shared : (∀ x : Nat, x = x) ∧ (∀ x : Nat, x = x) :=
    ⟨fun _ => rfl, fun _ => rfl⟩
theorem splitNames : (∀ x : Nat, x = x) ∧ (∀ y : Nat, y = y) :=
    ⟨fun _ => rfl, fun _ => rfl⟩
theorem explicitKind (i : Inhabited Nat) : True := True.intro
theorem implicitKind {i : Inhabited Nat} : True := True.intro
theorem strictKind ⦃i : Inhabited Nat⦄ : True := True.intro
theorem instanceKind [i : Inhabited Nat] : True := True.intro
theorem scopeA (x : Nat) : (let y := x; (fun z : Nat => y = z) y) := rfl
theorem scopeB (x : Nat) : (let y := x; (fun z : Nat => z = z) y) := rfl
"""
    names = ("noGap", "gap", "renamed", "shared", "splitNames", "explicitKind",
             "implicitKind", "strictKind", "instanceKind", "scopeA", "scopeB")
    rows = lean.norm_stmts_v2("import Mathlib.Data.Nat.Defs", fixtures, names)
    assert tuple(r["name"] for r in rows) == names
    digests = {r["name"]: r["norm_stmt_sha256"] for r in rows}
    assert digests["gap"] == digests["renamed"] != digests["noGap"]
    assert digests["shared"] == digests["splitNames"]
    assert len({digests[k] for k in names[5:9]}) == 4
    assert digests["scopeA"] != digests["scopeB"]
    plain, gap = (r["norm_stmt"] for r in rows[:2])
    assert gap["v"] == "m14-norm-stmt-v2"
    assert 'gateHidden' not in json.dumps(gap)
    assert 'u_0' not in json.dumps(gap) and 'u_1' in json.dumps(gap)
    assert json.loads(json.dumps(gap).replace("u_1", "u_0")) == plain
    instances = [n[2] for n in gap["nodes"] if n[0] == "app" and isinstance(n[2], dict)]
    assert len(instances) == 1 and instances[0]["tag"] == "INST"
    assert gap["nodes"][instances[0]["class_type"]][0] == "app"
    by_name = {row["name"]: row for row in rows}
    for visible, pinned, cases in (
        ("u_1", "30d2984b1239a2ab3f5a27acb860b3d93b8c6d29d0f2e915dbef0018f91af6e3", ("gap", "renamed")),
        ("u_0", "7e0672f588baf6458a411a9f6641abc076583ccd6bd98b179ba597f05cfb147f", ("noGap",)),
    ):
        reference = _reference_vector_6_v2(visible)
        canonical = json.dumps(reference, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        digest = sha256(canonical.encode("ascii")).hexdigest()
        assert digest == pinned
        for name in cases:
            row = by_name[name]
            assert row["norm_stmt"] == reference
            assert row["norm_stmt_sha256"] == digest


def _packing_config(name, stratum="S1", tag="primary", kind="HD_HARDER"):
    return dict(stratum_id=stratum, regime_tag=tag, config_key=name, focal_key=name,
                kappa_regime=kind if tag == "primary" else None,
                decls=frozenset([name, f"client.{name}"]),
                footprint=frozenset([f"module.{name}"]),
                norm_stmts=frozenset([f"norm.{name}", f"norm.client.{name}"]),
                proof_skeletons=frozenset())


def _packing_quotas(n):
    return dict(strata=tuple(f"S{i}" for i in range(1, n + 1)), primary=2,
                min_harder=1, min_easier=1, seq_per_stratum=6, total_m2=2 * n,
                m3_counts={"3a": n - 1, "3b": 1}, m4_counts={"4a": n - 1, "4b": 1})


def _packing_pool(q, capacity=3):
    rows = []
    for i, s in enumerate(q["strata"]):
        rows += [_packing_config(s + ".H", s),
                 _packing_config(s + ".L", s, kind="HD_EASIER")]
        counts = {"1a": 1, "1b": 1 if i else 3, "2": 3 if i else capacity,
                  "3a": 1, "3b": 1, "4a": 1, "4b": 1}
        rows.extend(_packing_config(f"{s}.{tag}.{j}", s, tag)
                    for tag, count in counts.items() for j in range(count))
    return rows


def _packing_conflict(a, b):
    return solver.configs_conflict_v2(a, b, {})


def test_v2_all_role_conflict_and_descriptive_hubs():
    anc = sampler.compute_ancestors({"client.A": ["mid1", "mid2"], "mid1": ["B"],
                                     "mid2": ["B"], "hub": ["A", "C"], "C": ["shared"],
                                     "A": ["shared"]})
    a, b, c = (_packing_config(k) for k in "ABC")
    assert solver.configs_conflict_v2(a, b, anc)
    assert solver.configs_conflict_v2(b, a, anc)
    assert not solver.configs_conflict_v2(a, c, anc)
    assert solver.configs_conflict_v2(a, dict(c, decls=frozenset({"client.A"})), anc)
    assert solver.configs_conflict_v2(a, dict(c, footprint=a["footprint"]), anc)
    assert solver.configs_conflict_v2(
        a, dict(c, norm_stmts=frozenset({"norm.client.A"})), anc)
    assert solver.configs_conflict_v2(
        dict(a, proof_skeletons=frozenset({"clean"})),
        dict(c, proof_skeletons=frozenset({"clean"})), anc)
    focals = [dict(focal_key=k, fully_qualified_decl_name=k, M_src=k, stratum_id=s,
                   norm_stmt_sha256=k, proof_skeleton_sha256=None)
              for k, s in (("A", "S1"), ("C", "S2"), ("hub", "S2"))]
    assert set(sampler.build_focal_conflict_graph(focals, anc).values()) == {
        "EXC_CROSS_STRATUM_COMPONENT"}
    assert solver.diagnose_component_connectivity_descriptive(focals, anc) == {
        "component_count": 1, "component_sizes": (3,), "mixed_component_sizes": (3,)}
    assert solver.EXCLUSION_TAXONOMY_V2 == sampler.EXCLUSION_TAXONOMY + (
        "EXC_SOLVER_TIMEOUT_UNKNOWN", "EXC_PREDECESSOR_CUT_UNREPRESENTABLE")


def test_v2_exact_slot_ordinals_and_quota_vectors():
    vectors = solver.m2_count_vectors_v2()
    assert len(vectors) == 3823 and len(set(vectors)) == 3823
    assert all(sum(v) == 16 and set(v) <= {0, 1, 2, 3} for v in vectors)
    m2 = dict(zip(solver.STRATA, (0, 1, 2, 3, 2, 2, 3, 3)))
    m3 = dict(zip(solver.STRATA, ("3a", "3b") * 4))
    m4 = dict(zip(solver.STRATA, ("4a", "4b", "4a", "4c") * 2))
    slots = solver.slot_regime_requirements_v2(m2, m3, m4)
    assert len(slots) == 240
    assert Counter(k for k, _ in slots.values()) == {
        "1a": 8, "1b": 8, "2": 16, "3a": 4, "3b": 4, "4a": 4, "4b": 2, "4c": 2, "primary": 192}
    for s, k in m2.items():
        assert [slots[f"{s}:seq:{i}"] for i in range(1, 7)] == [
            ("1a", 1), *(("1b", j) for j in range(1, 4 - k)),
            *(("2", j) for j in range(1, k + 1)), (m3[s], 1), (m4[s], 1)]
    schedule = solver.seq_schedule_v2(solver.M3PRNG(bytes(32)), m2, m3, m4)
    assert schedule == solver.seq_schedule_v2(solver.M3PRNG(bytes(32)), m2, m3, m4)
    assert {r["slot_id"] for r in schedule} == {s for s in slots if ":seq:" in s}
    assert Counter(len(r["arm_order"]) for r in schedule) == {0: 2, 3: 42, 4: 4}
    assert [r["family_exec_index"] for r in schedule] == list(range(1, 49))
    for block in range(1, 7):
        assert {r["slot_id"][:2] for r in schedule if r["time_block"] == block} == set(m2)
    for r in schedule:
        assert (r["regime_tag"], r["ordinal"]) == slots[r["slot_id"]]
    with pytest.raises(ValueError):
        solver.slot_regime_requirements_v2(dict(m2, S1=4), m3, m4)
    with pytest.raises(ValueError):
        solver.slot_regime_requirements_v2(m2, dict(m3, S1="3b"), m4)
    with pytest.raises(ValueError):
        solver.slot_regime_requirements_v2(m2, m3, dict(m4, S1="4c"))
    q = dict(_packing_quotas(2), seq_per_stratum=4, total_m2=2)
    compact = solver.slot_regime_requirements_v2(
        {"S1": 1, "S2": 1}, {"S1": "3b", "S2": "3a"}, {"S1": "4b", "S2": "4a"}, q)
    assert len(compact) == 12 and compact["S1:seq:2"] == ("2", 1)


def _exhaustive_support(pool, q, conflicts=(), excluded=()):
    """Independent enumeration of whole subsets. These fixtures have disjoint names."""
    blocked = {c["config_key"] for c in excluded}
    local = []
    for s in q["strata"]:
        roster = []
        for subset in combinations([c for c in pool if c["stratum_id"] == s], 8):
            kinds = Counter(c["kappa_regime"] for c in subset)
            counts = Counter(c["regime_tag"] for c in subset)
            tags3 = [c["regime_tag"] for c in subset if c["regime_tag"].startswith("3")]
            tags4 = [c["regime_tag"] for c in subset if c["regime_tag"].startswith("4")]
            if (counts["primary"] != 2 or counts["1a"] != 1 or counts["1b"] + counts["2"] != 3
                    or kinds["HD_HARDER"] < 1 or kinds["HD_EASIER"] < 1
                    or len(tags3) != 1 or len(tags4) != 1):
                continue
            names = {c["config_key"] for c in subset}
            if names.isdisjoint(blocked):
                roster.append((counts["2"], tags3[0], tags4[0], names))
        local.append(roster)
    support = set()
    for assignment in product(*local):
        t2, t3, t4, names = zip(*assignment)
        if (sum(t2) != q["total_m2"] or Counter(t3) != q["m3_counts"]
                or Counter(t4) != q["m4_counts"]):
            continue
        selected = blocked.union(*names)
        if not any(a in selected and b in selected for a, b in conflicts):
            support.add((t2, t3, t4))
    cost = {t: sum((k - 2) ** 2 for k in t[0]) for t in support}
    best = min(cost.values(), default=None)
    return best, tuple(sorted(t for t in support if cost[t] == best))


_PACKING_SOLVERS = (solver.solve_optimal_triples_cpsat, solver.solve_optimal_triples_highs)


def _packing_maps(q, triple):
    return tuple(dict(zip(q["strata"], t, strict=True)) for t in triple)


def _fixed_roster():
    q = _packing_quotas(2)
    maps = _packing_maps(q, ((2, 2), ("3a", "3b"), ("4a", "4b")))
    slots = solver.slot_regime_requirements_v2(*maps, q)
    active = {s: _packing_config(s, s[:2], tag, "HD_EASIER" if s.endswith(":02") else "HD_HARDER")
              for s, (tag, _) in slots.items()}
    domains = {s: [cfg] for s, cfg in active.items()}
    metadata = {s: dict(gen=0, regime_tag=tag) for s, (tag, _) in slots.items()}
    return q, maps, active, domains, metadata


@pytest.mark.parametrize("same_key", [False, True])
def test_v2_active_must_match_entire_catalog_entry(same_key):
    q, maps, active, domains, _ = _fixed_roster()
    slot = "S1:seq:1"
    pool = [rows[0] for rows in domains.values()]
    assert solver.verify_completion_v2(*maps, active, (), _packing_conflict, strata_quotas=q,
                                       candidates_by_slot=domains)
    active[slot] = dict(active[slot], focal_key="invented",
                        config_key=slot if same_key else "invented")
    fixed = {slot: active[slot]}
    assert not solver.verify_completion_v2(
        *maps, active, (), _packing_conflict, strata_quotas=q, active_assignments=fixed,
        candidates_by_slot=domains)
    for method in _PACKING_SOLVERS:
        result = method(iter(pool), _packing_conflict, fixed, strata_quotas=q)
        assert result.status == "INFEASIBLE" and not result.optimal_triples
    for method in ("cpsat", "highs", "bruteforce"):
        result = solver.global_feasible_v2(
            *maps, fixed, (), tuple(active)[1:], domains, _packing_conflict,
            solver=method, strata_quotas=q)
        assert result.status == "INFEASIBLE" and not result.feasible


def test_v2_one_shot_slot_domains_survive_trials_and_verification():
    q, maps, active, domains, metadata = _fixed_roster()
    first, second, *rest = active
    domains[first].insert(0, _packing_config("dead", tag="1a") | {"footprint": active[second]["footprint"]})

    def once():
        return {s: iter(rows) for s, rows in domains.items()}

    kw = dict(solver="bruteforce", strata_quotas=q)
    assert solver.verify_completion_v2(*maps, active, (), _packing_conflict,
                                       strata_quotas=q, candidates_by_slot=once())
    assert solver.global_feasible_v2(*maps, {}, (), active, once(), _packing_conflict, **kw).witness == active
    shared = dict.fromkeys(active, iter(active.values()))
    assert solver.verify_completion_v2(*maps, active, (), _packing_conflict,
                                       strata_quotas=q, candidates_by_slot=shared)
    rng = sampler.M3PRNG(bytes(32))
    initial = {}
    assert solver.two_stage_draw_slot_v2(
        rng, "joint_draw_v2:S1", first, *maps, initial, (), active, once(),
        _packing_conflict, **kw) == active[first]
    # Non-contiguous losses must share a catalog through all look-ahead trials.
    lost = (first, rest[-1])
    for s in lost:
        cfg = active[s]
        domains[s].append(_packing_config("new." + s, s[:2], cfg["regime_tag"], cfg["kappa_regime"]))
    excluded = []
    solver.replace_disqualified_slots_v2(
        rng, *maps, active, excluded, dict.fromkeys(lost, "RES_BUILD_ENV_FAIL"),
        once(), _packing_conflict, metadata, **kw)
    assert all(active[s] == domains[s][-1] and metadata[s]["gen"] == 1 for s in lost)


@pytest.mark.parametrize("capacity,minimum,ties", [(3, 0, 9), (1, 2, 18), (0, 6, 9)])
def test_v2_dual_exact_projection_and_checked_completions(capacity, minimum, ties):
    q = _packing_quotas(3)
    pool = _packing_pool(q, capacity)
    best, support = _exhaustive_support(pool, q)
    assert best == minimum and len(support) == ties
    for method in _PACKING_SOLVERS:
        result = method(pool, _packing_conflict, strata_quotas=q, return_witnesses=True)
        assert result.status == "OPTIMAL" and result.min_imbalance == best
        assert json.dumps(result.optimal_triples, separators=(",", ":")).encode() == (
            json.dumps(support, separators=(",", ":")).encode())
        assert tuple(result.witnesses) == support
        for triple, witness in result.witnesses.items():
            maps = _packing_maps(q, triple)
            assert solver.verify_completion_v2(*maps, witness, (), _packing_conflict, strata_quotas=q)
        assert not solver.verify_completion_v2(
            *maps, dict(witness, **{"S1:seq:1": witness["S2:seq:1"]}), (),
            _packing_conflict, strata_quotas=q)
        # A committed slot can exclude tied maps, even within one stratum.
        forced = method(pool, _packing_conflict, {"S2:seq:5": witness["S2:seq:5"]}, strata_quotas=q)
        assert forced.optimal_triples == tuple(t for t in support if t[1][1] == triple[1][1])


@pytest.mark.parametrize("case", ["split", "indirect", "no_C", "permanent", "floor"])
def test_v2_projection_dependency_graph(case):
    q = _packing_quotas(2)
    pool = _packing_pool(q)
    excluded = ()
    a, b, c = "S1.H", "S2.H", "S1.L"
    pool.append(_packing_config("hub", "S2", kind="HD_TIED"))
    edges = {"hub": [a, b]}
    conflict_pairs = [("hub", a), ("hub", b)]
    if case == "indirect":
        edges.update({"client." + a: ["path"], "path": [b]})
        conflict_pairs.append((a, b))
    elif case == "no_C":
        pool.append(_packing_config("C2", kind="HD_EASIER"))
        edges.update({c: [a], "C2": [b]})
        conflict_pairs += [(c, a), ("C2", b)]
    elif case == "permanent":
        excluded = (pool[-1],)
    elif case == "floor":
        pool = [dict(x, kappa_regime="HD_TIED") if x["config_key"] == c else x for x in pool]
    anc = sampler.compute_ancestors(edges)

    def conflict(left, right):
        return solver.configs_conflict_v2(left, right, anc)

    cost, support = _exhaustive_support(pool, q, conflict_pairs, excluded)
    assert bool(support) == (case == "split")
    for method in _PACKING_SOLVERS:
        result = method(pool, conflict, disqualified_exclusions=excluded, strata_quotas=q)
        assert result.status == ("OPTIMAL" if support else "INFEASIBLE")
        assert result.exclusion_code == (None if support else "EXC_REGIME_ALLOC_UNFILLED")
        assert (result.min_imbalance, result.optimal_triples) == (cost, support)
    if not support:
        with pytest.raises(solver.ExclusionError, match="EXC_REGIME_ALLOC_UNFILLED"):
            solver.draw_joint_subtype_triple_v2(sampler.M3PRNG(bytes(32)), support)


@pytest.mark.parametrize("method", _PACKING_SOLVERS)
def test_v2_timeout_discards_partial_projection(monkeypatch, method):
    q = _packing_quotas(2)
    pool = _packing_pool(q)
    owner, key = ((solver, "_run_cp") if method is solver.solve_optimal_triples_cpsat
                  else (solver._Highs, "solve"))
    solve = getattr(owner, key)
    calls = 0

    def interrupt_second(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise solver.SolverTimeoutError()
        return solve(*args)

    monkeypatch.setattr(owner, key, interrupt_second)
    result = method(pool, _packing_conflict, strata_quotas=q, return_witnesses=True)
    assert calls == 2 and result.status == "TIMEOUT_UNKNOWN"
    assert result.min_imbalance is None and result.optimal_triples == () and result.witnesses == {}
    assert result.exclusion_code == "EXC_SOLVER_TIMEOUT_UNKNOWN"
    with pytest.raises(solver.SolverTimeoutError, match="EXC_SOLVER_TIMEOUT_UNKNOWN"):
        solver.draw_joint_subtype_triple_v2(solver.M3PRNG(bytes(32)), result)
    assert method([], _packing_conflict, timeout_sec=0, strata_quotas=q).status == "TIMEOUT_UNKNOWN"


def test_v2_joint_draw_golden_vector():
    q = _packing_quotas(2)
    best, support = _exhaustive_support(_packing_pool(q), q)
    assert best == 0 and support == tuple(product(
        [(2, 2)], [("3a", "3b"), ("3b", "3a")], [("4a", "4b"), ("4b", "4a")]))
    tag = "joint_subtype_triple_v2"
    seed = sha256(("a" * 64 + ":" + "b" * 64 + ":nist-beacon-v2:" + "0" * 128).encode()).digest()
    assert seed.hex() == "0ab38e377d3ca1ae3fe745c9f97c4afa682566731698aed22d44c9b45bff9da6"
    rng = sampler.M3PRNG(sampler.derive_master_seed("a" * 64, "b" * 64, "nist-beacon-v2", "0" * 128))
    x = int.from_bytes(hmac.new(seed, f"{tag}:0".encode(), sha256).digest()[:8], "big")
    assert x == 4826260405041576237 and x % 4 == 1 and rng.counter(tag) == 0
    drawn = solver.draw_joint_subtype_triple_v2(rng, reversed(support))
    assert drawn == support[x % 4] == ((2, 2), ("3a", "3b"), ("4b", "4a"))
    assert rng.counter(tag) == 1
    assert solver.draw_joint_subtype_triple_v2(rng, [drawn]) == drawn
    assert rng.counter(tag) == 1


@pytest.mark.parametrize("method", ["cpsat", "highs", "bruteforce"])
def test_v2_fixed_map_feasibility_and_reserves(method):
    q = _packing_quotas(2)
    maps = _packing_maps(q, ((2, 2), ("3a", "3b"), ("4b", "4a")))
    slots = solver.slot_regime_requirements_v2(*maps, q)
    domains = dict.fromkeys(slots, _packing_pool(q))
    kw = dict(solver=method, strata_quotas=q)
    result = solver.global_feasible_v2(*maps, {}, (), slots, domains, _packing_conflict, **kw)
    assert result.feasible and result.status == "FEASIBLE"
    active = result.witness
    assert solver.verify_completion_v2(*maps, active, (), _packing_conflict, strata_quotas=q)
    with pytest.raises(solver.SolverTimeoutError, match="EXC_SOLVER_TIMEOUT_UNKNOWN"):
        solver.global_feasible_v2(*maps, {}, (), slots, domains, _packing_conflict, timeout_sec=0, **kw)
    first, second = "S1:seq:3", "S2:prim:02"
    old_a, old_b = active[first], active[second]
    valid_a = _packing_config("new.a", tag="2")
    valid_b = _packing_config("new.b", "S2", kind=old_b["kappa_regime"])
    # One distractor conflicts with an already removed configuration and
    # another would leave the second replacement without any completion.
    bridge = dict(_packing_config("bridge", tag="2"), norm_stmts=old_b["norm_stmts"])
    dead_end = dict(_packing_config("dead", tag="2"), footprint=valid_b["footprint"])
    domains[first] = [old_a, valid_a, bridge, dead_end]
    domains[second] = [old_b, valid_b]
    failures = {second: "RES_CLIENT_REPLAY_FAIL", first: "RES_BUILD_ENV_FAIL"}
    metadata = {s: dict(gen=2, time_block=i) for i, s in enumerate(slots)}
    before = metadata.copy()
    excluded = []
    rng = sampler.M3PRNG(bytes(32))
    log = solver.replace_disqualified_slots_v2(
        rng, *maps, active, excluded, failures, domains, _packing_conflict, metadata, **kw)
    assert [r["slot_id"] for r in log] == [first, second]
    assert excluded == [old_a, old_b] and (active[first], active[second]) == (valid_a, valid_b)
    assert metadata == {s: dict(row, gen=3 if s in failures else 2) for s, row in before.items()}
    assert solver.verify_completion_v2(*maps, active, excluded, _packing_conflict, strata_quotas=q)
    saved = deepcopy((active, metadata))
    with pytest.raises(solver.ExclusionError, match="EXC_RESERVE_EXHAUSTED"):
        solver.replace_disqualified_slots_v2(
            rng, *maps, active, excluded, failures, domains, _packing_conflict, metadata, **kw)
    assert excluded == [old_a, old_b, valid_a, valid_b]
    assert (active, metadata) == saved
    assert not solver.global_feasible_v2(
        *maps, active, excluded, (), domains, _packing_conflict, **kw).feasible


@pytest.mark.parametrize("error", ["swapped", "metadata", "generation", "blocked", "collision"])
def test_v2_reserves_validate_entire_original_roster_before_removal(error):
    q, maps, active, domains, metadata = _fixed_roster()
    a, b = "S1:seq:5", "S2:seq:5"
    assert (active[a]["regime_tag"], active[b]["regime_tag"]) == ("3a", "3b")
    failures = dict.fromkeys((a, b), "RES_BUILD_ENV_FAIL")
    excluded = []
    if error == "swapped":
        maps = (maps[0], {"S1": "3b", "S2": "3a"}, maps[2])
        for s in failures:
            # Both swapped replacements exist. Only the original bindings disallow this draw.
            metadata[s].pop("regime_tag")
            domains[s].append(_packing_config("swap." + s, s[:2], maps[1][s[:2]]))
    elif error == "metadata":
        metadata["S1:seq:1"]["regime_tag"] = "2"
    elif error == "generation":
        metadata["S2:seq:1"]["gen"] = -1
    elif error == "blocked":
        excluded.append(active[a])
    else:
        active[a] = dict(active[a], footprint=active[b]["footprint"])
    before = deepcopy((active, metadata, excluded))
    with pytest.raises(ValueError, match="Invalid (reserve|pre-replacement|or stale pre-loss roster)"):
        solver.replace_disqualified_slots_v2(
            sampler.M3PRNG(bytes(32)), *maps, active, excluded, failures, domains,
            _packing_conflict, metadata, strata_quotas=q)
    assert (active, metadata, excluded) == before


def test_v2_reserves_reject_bounded_exclusions_before_simultaneous_losses():
    q, maps, active, domains, metadata = _fixed_roster()
    failures = dict.fromkeys(("S1:seq:1", "S2:seq:1"), "RES_BUILD_ENV_FAIL")
    for slot in failures:
        domains[slot].append(_packing_config("reserve." + slot, slot[:2], "1a"))
    excluded = deque(maxlen=1)
    rng = sampler.M3PRNG(bytes(32))
    before = deepcopy((active, metadata, excluded, domains))
    with pytest.raises(ValueError, match="disqualified_exclusions must be an unbounded list"):
        solver.replace_disqualified_slots_v2(
            rng, *maps, active, excluded, failures, domains, _packing_conflict, metadata,
            solver="bruteforce", strata_quotas=q)
    assert (active, metadata, excluded, domains) == before
    assert rng.counter("reserve_draw_v2:S1") == rng.counter("reserve_draw_v2:S2") == 0


@pytest.mark.parametrize("container", [Counter, UserDict])
@pytest.mark.parametrize("target", ["roster", "metadata"])
def test_v2_reserves_require_plain_dicts_before_recording_losses(container, target):
    q, maps, active, domains, metadata = _fixed_roster()
    slot = next(iter(active))
    domains[slot].append(_packing_config("reserve", tag="1a"))
    if target == "roster":
        active = container(active)
    else:
        metadata = container(metadata)
    before = deepcopy((active, metadata))
    prior, rng = [], sampler.M3PRNG(bytes(32))
    with pytest.raises(ValueError, match="plain dictionaries"):
        solver.replace_disqualified_slots_v2(
            rng, *maps, active, prior, {slot: "RES_BUILD_ENV_FAIL"}, domains,
            _packing_conflict, metadata, strata_quotas=q)
    assert (active, metadata) == before and not prior and not rng.counter("reserve_draw_v2:S1")


def test_v2_reserves_recheck_final_completion_before_commit(monkeypatch):
    q, maps, active, domains, metadata = _fixed_roster()
    lost = "S1:seq:1"
    excluded = []
    before = deepcopy((active, metadata))

    def invalid_draw(prng, stream, slot, m2, m3, m4, staged, *args, **kwargs):
        staged[slot] = _packing_config("outside", tag="1a")
        return staged[slot]

    monkeypatch.setattr(solver, "two_stage_draw_slot_v2", invalid_draw)
    with pytest.raises(ValueError, match="post-replacement"):
        solver.replace_disqualified_slots_v2(
            sampler.M3PRNG(bytes(32)), *maps, active, excluded, {lost: "RES_BUILD_ENV_FAIL"},
            domains, _packing_conflict, metadata, strata_quotas=q)
    assert (active, metadata) == before and excluded == [active[lost]]


def test_v2_initial_draw_rejects_holes_in_active_prefix():
    q, maps, active, domains, _ = _fixed_roster()
    first, second, *tail = active
    committed = {second: active[second]}
    with pytest.raises(ValueError, match="canonical prefix"):
        solver.two_stage_draw_slot_v2(
            sampler.M3PRNG(bytes(32)), "joint_draw_v2:S1", first, *maps, committed, (),
            [first, *tail], domains, _packing_conflict, strata_quotas=q)
    assert committed == {second: active[second]}


def test_v2_solver_budget_defaults():
    assert solver.DEFAULT_SOLVE_TIMEOUT_SEC == 30.0
    assert (solver.DEFAULT_PROJECTION_TIMEOUT_SEC == solver.DEFAULT_DRAW_TIMEOUT_SEC
            == solver.DEFAULT_REPLACEMENT_TIMEOUT_SEC == 300.0)
    for fn in (*_PACKING_SOLVERS, solver.global_feasible_v2, solver.two_stage_draw_slot_v2,
               solver.replace_disqualified_slots_v2):
        expected = 30.0 if fn is solver.global_feasible_v2 else 300.0
        assert signature(fn).parameters["timeout_sec"].default == expected


def test_v2_reserve_deadline_spans_trials_and_slots_without_partial_commit(monkeypatch):
    q, maps, active, domains, metadata = _fixed_roster()
    lost = ("S1:seq:5", "S2:seq:5")
    for s in lost:
        domains[s].append(_packing_config("new." + s, s[:2], active[s]["regime_tag"]))
    before = deepcopy((active, metadata))
    excluded, budgets = [], []
    now = [0.0]
    solve = solver.global_feasible_v2

    def delayed_solve(*args, **kw):
        budgets.append(kw["timeout_sec"])
        assert kw["_deadline_at"] == 5.0
        result = solve(*args, **kw)
        now[0] += 1.0 if len(budgets) <= 2 else 3.0
        return result

    monkeypatch.setattr(solver, "monotonic", lambda: now[0])
    monkeypatch.setattr(solver, "global_feasible_v2", delayed_solve)
    with pytest.raises(solver.SolverTimeoutError, match="EXC_SOLVER_TIMEOUT_UNKNOWN"):
        solver.replace_disqualified_slots_v2(
            sampler.M3PRNG(bytes(32)), *maps, active, excluded, dict.fromkeys(lost, "RES_BUILD_ENV_FAIL"),
            domains, _packing_conflict, metadata, timeout_sec=5.0, solver="bruteforce", strata_quotas=q)
    assert budgets == [5.0, 4.0, 3.0]
    assert (active, metadata) == before and excluded == [active[s] for s in lost]


@pytest.mark.parametrize("method", ["bruteforce", "cpsat", "highs"])
@pytest.mark.parametrize("after", [0.9, 1.1])
def test_v2_reserve_exhaustion_respects_absolute_parent_deadline(monkeypatch, method, after):
    q, maps, active, domains, metadata = _fixed_roster()
    slot = next(iter(active))
    before = deepcopy((active, metadata))
    prior = []
    ticks = chain([0., 0.], repeat(after))
    monkeypatch.setattr(solver, "monotonic", lambda: next(ticks))
    expected = ((solver.ExclusionError, "EXC_RESERVE_EXHAUSTED") if after < 1 else
                (solver.SolverTimeoutError, "EXC_SOLVER_TIMEOUT_UNKNOWN"))
    with pytest.raises(expected[0], match=expected[1]):
        solver.replace_disqualified_slots_v2(
            sampler.M3PRNG(bytes(32)), *maps, active, prior, {slot: "RES_BUILD_ENV_FAIL"},
            domains, _packing_conflict, metadata, solver=method, strata_quotas=q, timeout_sec=1.)
    assert (active, metadata) == before and prior == [active[slot]]


def test_v2_expiration_during_exhaustion_propagation(monkeypatch):
    q, maps, active, domains, metadata = _fixed_roster()
    slot = next(iter(active))
    prior, before = [], deepcopy((active, metadata))
    now = [10.]

    def exhaust(*args, **kw):
        assert kw["_deadline_at"] == 11.
        now[0] = 11.
        raise solver.ExclusionError("EXC_RESERVE_EXHAUSTED")

    monkeypatch.setattr(solver, "monotonic", lambda: now[0])
    monkeypatch.setattr(solver, "two_stage_draw_slot_v2", exhaust)
    with pytest.raises(solver.SolverTimeoutError, match="EXC_SOLVER_TIMEOUT_UNKNOWN"):
        solver.replace_disqualified_slots_v2(
            sampler.M3PRNG(bytes(32)), *maps, active, prior, {slot: "RES_BUILD_ENV_FAIL"},
            domains, _packing_conflict, metadata, strata_quotas=q, timeout_sec=1.)
    assert (active, metadata) == before and prior == [active[slot]]


def test_v2_two_stage_uniform_over_distinct_completable_keys():
    q = _packing_quotas(2)
    maps = _packing_maps(q, ((2, 2), ("3a", "3b"), ("4a", "4b")))
    slots = solver.slot_regime_requirements_v2(*maps, q)
    domains = dict.fromkeys(slots, _packing_pool(q))
    active = solver.global_feasible_v2(
        *maps, {}, (), slots, domains, _packing_conflict, strata_quotas=q).witness
    slot = "S2:prim:02"
    old = active.pop(slot)
    a = dict(old, focal_key="A", config_key="A.1")
    b = dict(old, focal_key="B", config_key="B.1")
    domains[slot] = [b, dict(a, config_key="A.2"), a, b,
                     dict(old, focal_key="C", config_key="C.1", footprint=active["S1:prim:01"]["footprint"])]
    rng = sampler.M3PRNG(bytes(32))
    stream = "joint_draw_v2:S2"
    expected = sampler.M3PRNG(bytes(32))
    keys = (["A.1", "A.2"], ["B.1"])[expected.unbiased_randbelow(stream, 2)]
    key = keys[expected.unbiased_randbelow(stream, len(keys))]
    with pytest.raises(ValueError):
        solver.two_stage_draw_slot_v2(
            rng, "reserve_draw_v2:S2", slot, *maps, active, (), [slot], domains,
            _packing_conflict, strata_quotas=q)
    selected = solver.two_stage_draw_slot_v2(
        rng, stream, slot, *maps, active, (), [slot], domains, _packing_conflict, strata_quotas=q)
    assert selected["config_key"] == key and active[slot] == selected
    assert rng.counter(stream) == expected.counter(stream)


def _nat_tuple_reference(values):
    # Encode the Nat sublanguage literally, independently of the AST and JSON encoder.
    binders = ','.join('{"ast":["nat",%d],"type":"Nat"}' % x for x in values)
    raw = '{"binders":[' + binders + '],"v":"m14-wit-tuple-v2"}'
    return sha256(raw.encode("ascii")).hexdigest()


def test_v2_golden_32768_equal_depth_witnesses():
    pool = solver.build_witness_pool_v2(["Nat"] * 5, max_tuples=1024)
    expected = sorted((_nat_tuple_reference(t), t) for t in product(range(8), repeat=5))[:256]
    actual = [(solver._tuple_hash(w), tuple(a[1] for _, a in w)) for w in pool]
    assert len(pool) == 256 and actual == expected
    assert actual[0] == ("00020694c8013d56e30491e5262d03f5323a08affb9efa4f9854320e7452f667",
                         (0, 6, 4, 6, 4))
    assert actual[-1] == ("0209c01d3d74b5f1deec84047d7f51b82069a15fa2309d2fb7fcd80dcb0e2393",
                          (7, 0, 0, 0, 4))
    for index in (0, -1):
        assert solver.canonical_tuple_sha256_v2(pool[index]) == expected[index][0]
    retained = json.dumps([d for d, _ in actual], separators=(",", ":")).encode("ascii")
    assert sha256(retained).hexdigest() == "eacfb42c430f42233a8dfd038b62af4e4d87a86ef97ad4d9c3a63b0993e32367"


def test_v2_witness_depth_zero_stops_before_deeper_products(monkeypatch):
    # The full product has 256 * 3**20 tuples, only 256 of which have depth zero.
    examined = []
    digest = solver._tuple_hash

    def checked(witness):
        assert all(solver._shape_v2(a)[1] == 0 for _, a in witness)
        examined.append(digest(witness))
        return examined[-1]

    monkeypatch.setattr(solver, "_tuple_hash", checked)
    pool = solver.build_witness_pool_v2(["Bool"] * 8 + ["List(Nat)"] * 20, max_eval_tuples=256)
    assert len(examined) == len(pool) == 256
    assert [digest(w) for w in pool] == sorted(examined)


def test_v2_witness_oversized_layer_rejected_before_hashing(monkeypatch):
    def unexpected(*args):
        pytest.fail("Oversized equal-depth layer was enumerated")

    monkeypatch.setattr(solver, "_witness_layer", unexpected)
    with pytest.raises(solver.ExclusionError, match="EXC_BUILD_TIMEOUT"):
        solver.build_witness_pool_v2(["Nat"] * 12)


def test_v2_witness_work_cap_preserves_complete_depth_layers():
    types = ["List(Nat)"] * 3
    expected = solver.build_witness_pool_v2(types)
    # Depths 0 and 1 cost 1 + 6 evaluations, even when only two tuples are retained.
    assert solver.build_witness_pool_v2(types, max_tuples=2, max_eval_tuples=7) == expected[:2]
    with pytest.raises(solver.ExclusionError, match="EXC_BUILD_TIMEOUT"):
        solver.build_witness_pool_v2(types, max_tuples=2, max_eval_tuples=6)


def test_v2_witness_layers_with_forced_nonzero_depth_match_full_sort():
    types = ["Fn(Int,Nat)", "Bool", "List(Nat)", "Fn(Nat,Nat)"]
    pools = [[(tag, atom) for atom in solver.build_atom_pool_v2(tag)] for tag in types]
    expected = sorted(product(*pools), key=lambda w: (
        sum(solver.gdepth_v2(atom) for _, atom in w), solver.canonical_tuple_sha256_v2(w)))
    assert solver.build_witness_pool_v2(types) == expected
    assert solver.build_witness_pool_v2(types, max_tuples=3) == expected[:3]


def test_v2_eight_nat_literals_and_kernel_separated_reservation():
    pool = solver.build_witness_pool_v2(["Nat"])
    assert len(pool) == 8

    def value(w):
        return w[0][1][1]

    assert list(map(value, pool)) == [3, 2, 1, 0, 5, 6, 4, 7]
    # One kernel proof authenticates all distinct pairs and the complete sign
    # partition for the synthetic guard 0 < n, with public counterexample 0.
    pairs = set(combinations(range(8), 2))
    facts = [f"({i} : Nat) ≠ {j}" for i, j in sorted(pairs)]
    facts.extend(f"0 < ({i} : Nat)" for i in range(1, 8))
    facts.append("¬ (0 < (0 : Nat))")
    solver._offline()
    ok, artifact, receipt = lean.v1.verify_m3_positive_multi(
        "import Mathlib.Data.Nat.Defs", " ∧ ".join(f"({s})" for s in facts), "decide +kernel")
    assert ok and artifact is not None and receipt["is_prop"], receipt.get("diagnostic")

    def distinct(a, b):
        return tuple(sorted((value(a), value(b)))) in pairs

    negative = solver.select_negative_witness_v2(pool, lambda w: value(w) == 0)
    assert value(negative) == 0
    positives = [w for w in pool if w != negative]
    a, b, c, d, e, *_ = positives
    primary = solver.select_primary_positive_triple_v2(positives, (a, b), (a,), distinct, x_pub=negative)
    seq = solver.select_sequential_positive_5tuple_v2(positives, (a, b), (a,), negative, distinct)
    assert primary == (b, a, c)
    assert seq == (*primary, d, e)
    assert all(distinct(x, y) for x, y in combinations((negative, *seq), 2))

    # A missing inequality for the fifth positive against the public point
    # forbids that completion, even though all six AST hashes are different.
    pairs.remove((0, value(e)))
    assert solver.select_sequential_positive_5tuple_v2(seq, (a, b), (a,), negative, distinct) is None
    assert solver.select_primary_positive_triple_v2(
        primary, (a,), (b,), lambda *_: False, x_pub=negative) is None
    with pytest.raises(TypeError):
        solver.select_primary_positive_triple_v2(primary, (a,), (b,), lambda *_: "unknown", x_pub=negative)


def test_v2_primary_requires_public_counterexample_and_certified_inequalities():
    a, b, c, public, *_ = solver.build_witness_pool_v2(["Nat"])
    select = solver.select_primary_positive_triple_v2
    args = (a, b, c), (a,), (b,)
    with pytest.raises(TypeError, match="x_pub"):
        select(*args, lambda *_: True)
    with pytest.raises(ValueError, match="Missing public counterexample"):
        select(*args, lambda *_: True, x_pub=None)
    assert select(*args, lambda *_: True, x_pub=c) is None
    assert select(*args, lambda w, x: (w, x) != (c, public), x_pub=public) is None
    assert select(*args, lambda w, x: w != x, x_pub=public) == (a, b, c)


def test_v2_literal_domains_aliases_and_depth():
    signed = (0, 1, -1, 2, -2, 3, -3, 4)
    for ty, values in (("Nat", range(8)), ("Int", signed), ("Real", signed), ("Bool", (False, True))):
        atoms = solver.build_atom_pool_v2(ty)
        assert sorted(atoms) == sorted([ty.lower(), v] for v in values)
    rationals = ((0, 1), (1, 1), (-1, 1), (2, 1), (-2, 1), (1, 2), (-1, 2), (3, 1))
    assert sorted(solver.build_atom_pool_v2("Rat")) == sorted(["rat", p, q] for p, q in rationals)
    assert solver.gdepth_v2(["rat", -1, 2]) == 0
    assert solver.gdepth_v2(["ctor1", "Synthetic.intro", ["nat", 7]]) == 1
    for ty, ast in (("Nat", ["ctor0", "Nat.zero"]), ("Int", ["tc_const", "zero"]),
                    ("Real", ["ctor1", "Synthetic.intro", ["nat", 4]]),
                    ("Nat", ["nat", 8]), ("Nat", ["nat", False]), ("Bool", ["bool", 1]),
                    ("Rat", ["rat", 2, 4]), ("Int", ["int", -4]), ("Real", ["real", 4.0]),
                    ("Fn(Int,Nat)", ["id"]), ("List(Nat)", ["list", [["bool", True]]]),
                    ("List(List(Nat))", ["list", [["list", [["nat", 1]]]]])):
        with pytest.raises(ValueError):
            solver.validate_witness_ast_v2(ty, ast)

    atoms = solver.build_atom_pool_v2("Nat")

    def expected(a):
        raw = '{"ast":["nat",%d],"type":"Nat","v":"m14-wit-v2"}' % a[1]
        return sha256(raw.encode("ascii")).hexdigest()

    assert solver.m14_witness_expr_sha256_v2("Nat", atoms[0]) == expected(atoms[0])
    assert atoms == sorted(atoms, key=expected)
    assert solver.build_atom_pool_v2(("Fn", "Nat", "Nat")) == [["id"], ["const_fn", atoms[0]]]
    assert ["set", atoms[:2]] in solver.build_atom_pool_v2("Set(Nat)")
    with pytest.raises(ValueError):
        solver.validate_witness_ast_v2("List(Nat)", ["list", atoms[:2][::-1]])
    mixed = solver.build_witness_pool_v2(["List(Int)", "Fn(Nat,Nat)"])
    keys = [(sum(solver.gdepth_v2(a) for _, a in w), solver.canonical_tuple_sha256_v2(w)) for w in mixed]
    assert keys == sorted(keys) and [d for d, _ in keys] == [0, 1, 1, 1, 2, 2]


def test_v2_generic_kernel_deduplication_before_cap_and_carrier_order():
    tag = solver.canonical_type_tag_v2(("Expr", "a" * 64))
    generic = [["ctor0", f"Synthetic.value{i}"] for i in range(24)]
    ordered = sorted(generic, key=lambda a: solver._atom_hash(tag, a))
    with pytest.raises(ValueError):
        solver.build_atom_pool_v2(tag, generic_atoms={tag: generic})

    def same(ty, a, b):
        assert ty == tag
        return a in ordered[:5] and b in ordered[:5]

    pool = solver.build_atom_pool_v2(tag, generic_atoms={tag: generic}, is_def_eq=same)
    assert pool == [ordered[0], *ordered[5:20]] and len(pool) == 16
    assert solver.select_joint_polymorphic_carriers_v2(
        2, lambda ts: ts in {("Nat", "Int"), ("Int", "Nat")}) == ("Nat", "Int")


def _frame_hash(text):
    return sha256(text.encode()).hexdigest()


def _v2_record(prefix="a", regime="primary"):
    modules = lean.v1.GATE_A_MODULES
    primary = regime == "primary"
    n = 2 if primary else 3
    focals = [["S1", modules[i], f"{prefix}F{i}", 0, _frame_hash(f"g{i}"), _frame_hash(f"w{i}")]
              for i in range(n)]

    def client(i):
        return [modules[i], f"{prefix}C{i}", _frame_hash(f"type{i}"), 20 - i]

    clients = [[client(i), client(i + 1)] for i in range(3, 3 + 2 * n, 2)]
    clean = [client(9), client(10)] if regime == "3a" else None
    downstream = [c for pair in clients for c in pair] + (clean or [])
    names = [f[2] for f in focals] + [c[1] for c in downstream]
    return dict(
        fixture_origin=solver.SYNTHETIC_ORIGIN,
        config_key=["primary" if primary else "sequential", regime, focals, clients, clean,
                    [f[4] for f in focals]],
        decls=sorted(names), footprint=sorted([f[1] for f in focals] + [c[0] for c in downstream]),
        norm_stmts={name: _frame_hash("norm" + name) for name in names},
        proof_skeletons={name: None if name.endswith("F1") else _frame_hash("sk" + name)
                         for name in names},
        cut_digests={r: {name: _frame_hash(r + name) for name in (names[n:] if r == "L" else names[:n])}
                     for r in ("P", "W", "L")},
        fan_in=[8, 4] if primary else [8, 4, 2], kappa_regime="HD_HARDER" if primary else None,
        regime_eligibility={regime: True}, residual_menu_ambiguity_after_pub_cex=[2] * n)


def _v2_frame(*records):
    return json.dumps({"records": records}, sort_keys=True, separators=(",", ":")).encode("ascii")


def _frame_edges(*records):
    edges = {}
    for row in records:
        _, regime, focals, pairs, clean, _ = row["config_key"]
        for focal, pair in zip(focals, pairs, strict=True):
            edges.setdefault(focal[2], set())
            for c in pair:
                edges.setdefault(c[1], set()).add(focal[2])
        if regime == "2":
            for c in pairs[1]:
                edges[c[1]].add(focals[0][2])
        if clean:
            edges[clean[0][1]] = set()
            edges[clean[1][1]] = {clean[0][1]}
    return edges


def _frame_maps(edges):
    return dict(direct_deps_map=edges, ancestors_map=sampler.compute_ancestors(edges))


def _validate_synthetic_frame(*records, **maps):
    return solver.validate_candidate_frame_v2(
        _v2_frame(*records), allow_synthetic_gate_a_v2=True, **(maps or _frame_maps(_frame_edges(*records))))


def test_v2_frame_origin_canonical_order_and_registry_coverage():
    first, second = _v2_record(), _v2_record("b")
    assert solver.SYNTHETIC_ORIGIN == "SYNTHETIC_GATE_A_V2_FROM_34_PUBLIC_ONLY"
    assert solver.REAL_ORIGIN == "REAL_GATE_B_V2_EXTRACTED"
    raw = _v2_frame(first, second)
    maps = _frame_maps(_frame_edges(first, second))
    with pytest.raises(ValueError, match="fixture_origin"):
        solver.validate_candidate_frame_v2(raw, **maps)
    mixed = dict(second, fixture_origin=solver.REAL_ORIGIN)
    with pytest.raises(ValueError, match="fixture_origin"):
        _validate_synthetic_frame(first, mixed)
    with pytest.raises(ValueError):
        solver.validate_candidate_frame_v2(_v2_frame(mixed), **maps)  # Excluded owners in a real frame.
    for invalid in (raw + b"\n", _v2_frame(second, first), _v2_frame(first, first),
                    _v2_frame(dict(first, private_witness=5)), _v2_frame()):
        with pytest.raises(ValueError):
            solver.validate_candidate_frame_v2(invalid, allow_synthetic_gate_a_v2=True, **maps)
    for encoded in (raw, raw.decode(), json.loads(raw)):
        a, b = solver.validate_candidate_frame_v2(encoded, allow_synthetic_gate_a_v2=True, **maps)
        assert a["fixture_origin"] == b["fixture_origin"] == solver.SYNTHETIC_ORIGIN
        assert a["decls"] == frozenset(first["decls"])
        assert a["footprint"] == frozenset(first["footprint"])
        assert a["norm_stmts"] == frozenset(first["norm_stmts"].values())
        assert a["proof_skeletons"] == frozenset(first["proof_skeletons"].values()) - {None}
    row = _v2_record(regime="3a")
    good, = _validate_synthetic_frame(row)
    assert {"aC9", "aC10"} <= good["decls"]
    for field, name in (("norm_stmts", "aC9"), ("proof_skeletons", "aC10"),
                        ("proof_skeletons", "aC3"), ("norm_stmts", "aF0")):
        bad = deepcopy(row)
        del bad[field][name]
        with pytest.raises(ValueError):
            _validate_synthetic_frame(bad)
    for field in ("decls", "footprint"):
        with pytest.raises(ValueError):
            _validate_synthetic_frame(dict(row, **{field: row[field][:-1]}))
    for role in ("P", "W", "L"):
        bad = deepcopy(row)
        bad["cut_digests"][role].popitem()
        with pytest.raises(ValueError):
            _validate_synthetic_frame(bad)
    bad = deepcopy(row)
    bad["cut_digests"]["W"] = row["cut_digests"]["P"]
    with pytest.raises(ValueError, match="cross-role"):
        _validate_synthetic_frame(bad)
    bad = deepcopy(row)
    bad["norm_stmts"]["aC3"] = row["config_key"][3][0][0][2]
    with pytest.raises(ValueError, match="expected_type_digest"):
        _validate_synthetic_frame(bad)


@pytest.mark.parametrize("decl, source", [("aF0", "aC10"), ("aC4", "aC3"), ("aC9", "aC7")])
def test_v2_frame_cross_declaration_type_substitution(decl, source):
    row = _v2_record(regime="3a")
    _, _, _, pairs, clean, _ = row["config_key"]
    expected = {c[1]: c[2] for group in (*pairs, clean) for c in group}
    row["norm_stmts"][decl] = expected[source]
    with pytest.raises(ValueError, match="expected_type_digest"):
        _validate_synthetic_frame(row)


def test_v2_frame_ranking_and_one_bundle_per_mutation():
    row = _v2_record()
    pair = row["config_key"][3][0]
    pair[0][3] = pair[1][3]
    pair.sort(key=lambda c: (c[2], c[1]))
    _validate_synthetic_frame(row)
    pair.reverse()
    with pytest.raises(ValueError, match="Unranked"):
        _validate_synthetic_frame(row)
    pair[1][2] = pair[0][2]
    pair.sort(key=lambda c: c[1])
    _validate_synthetic_frame(row)
    pair.reverse()
    with pytest.raises(ValueError, match="Unranked"):
        _validate_synthetic_frame(row)

    first = _v2_record()
    second = deepcopy(first)
    second["config_key"][2][1][3] += 1  # Distinct deletion on the other focal.
    _validate_synthetic_frame(first, second)
    for field in ("norm_stmts", "proof_skeletons"):
        bad = deepcopy(second)
        bad[field]["aC4"] = _frame_hash("changed")
        with pytest.raises(ValueError, match="fingerprint"):
            _validate_synthetic_frame(first, bad)
    second["config_key"][2][0][5] = _frame_hash("alternative witness bundle")
    with pytest.raises(ValueError, match="deterministic focal"):
        _validate_synthetic_frame(first, second)


@pytest.mark.parametrize("key", ["ancestors_map", "direct_deps_map"])
def test_v2_frame_requires_complete_strict_dependency_maps(key):
    row = _v2_record()
    maps = _frame_maps(_frame_edges(row))
    graph = maps.pop(key)
    with pytest.raises(ValueError, match=key):
        _validate_synthetic_frame(row, **maps)
    for invalid in (None, [], "missing"):
        with pytest.raises(ValueError, match=key):
            _validate_synthetic_frame(row, **maps, **{key: invalid})
    maps[key] = graph
    del graph["aF0"]
    with pytest.raises(ValueError, match="dependencies"):
        _validate_synthetic_frame(row, **maps)
    for invalid in ("aF1", b"aF1", {"aF0"}):
        graph["aF0"] = invalid
        with pytest.raises(ValueError, match="Reusable dependency collection required|self-loop"):
            _validate_synthetic_frame(row, **maps)


def test_v2_frame_graph_snapshot_and_non_role_edges():
    first = _v2_record()
    second = deepcopy(first)
    second["config_key"][2][1][3] += 1
    maps = _frame_maps(_frame_edges(first, second))
    for key, graph in maps.items():
        once = {**maps, key: {d: iter(edges) for d, edges in graph.items()}}
        with pytest.raises(ValueError, match="Reusable dependency collection required"):
            _validate_synthetic_frame(first, second, **once)
    maps["direct_deps_map"]["aF1"].add("external")
    with pytest.raises(ValueError, match="absent from ancestry"):
        _validate_synthetic_frame(first, **maps)


@pytest.mark.parametrize("regime, client, upstream", [
    ("primary", "aC3", "aF0"), ("2", "aC5", "aF0"), ("2", "aC6", "aF1"),
    ("3a", "aC10", "aC9"),
])
def test_v2_frame_requires_direct_edges_even_with_unchanged_closure(regime, client, upstream):
    row = _v2_record(regime=regime)
    edges = _frame_edges(row)
    edges[client].add("bridge")
    edges["bridge"] = {upstream}
    maps = _frame_maps(edges)
    _validate_synthetic_frame(row, **maps)
    edges[client].remove(upstream)
    assert sampler.compute_ancestors(edges) == maps["ancestors_map"]
    with pytest.raises(ValueError, match="direct focal support|clean route"):
        _validate_synthetic_frame(row, **maps)


@pytest.mark.parametrize("regime", ("primary", "2", "3a"))
def test_v2_frame_sibling_ancestry_and_clean_isolation(regime):
    row = _v2_record(regime=regime)
    edges = _frame_edges(row)
    if regime == "2":
        missing_c = deepcopy(row)
        missing_c["config_key"][2].pop()
        with pytest.raises(ValueError, match="arity"):
            _validate_synthetic_frame(missing_c, **_frame_maps(edges))
    _validate_synthetic_frame(row, **_frame_maps(edges))
    for change, error in (({"aF0": {"aF1"}}, "antichain"),
                          ({"aC3": {"aF0", "bridge"}, "bridge": {"aF1"}}, "sibling ancestry"),
                          ({"aC5": set()}, "direct focal support")):
        with pytest.raises(ValueError, match=error):
            _validate_synthetic_frame(row, **_frame_maps({**edges, **change}))
    if regime == "3a":
        for change in ({"aC10": set()}, {"aC10": {"aC9", "aF1"}}, {"aC9": {"aC3"}},
                       {"aC3": {"aF0", "bridge"}, "bridge": {"aC10"}}, {"aF0": {"aC9"}}):
            with pytest.raises(ValueError, match="clean route"):
                _validate_synthetic_frame(row, **_frame_maps({**edges, **change}))


_CUT_ORIGINALS = ("OriginalFocal", "OriginalClient", "OriginalClean")
_CUT_FORBIDDEN = {"Mathlib.Synthetic.Focal", "Mathlib.Synthetic.Client", "Mathlib.Synthetic.Clean"}
_FIELD_IMPORT = "import Mathlib.Algebra.Order.Field.Basic"
_FIELD_GOAL = "∀ {α : Type} [Field α] (_ : α), (default : Bool) = false"


def _certify_public_p(header, prelude, goal, originals=_CUT_ORIGINALS):
    digest = lean.target_digest_v2(header, prelude, goal, family_orig_names=originals)
    return lean.verify_p_cut_target_roundtrip(
        header, prelude, goal, digest, family_orig_names=originals,
        expected_env_digest=lean.m3_v2_env_digest("P", header, prelude))


def _refuted_cut(t, header, prelude, originals, world, decl, refute, *, original_guard, carrier_count,
                 forbidden=_CUT_FORBIDDEN):
    deleted = t.deleted_target
    full = f"{t.prefix}({original_guard}) → ({t.conclusion})"
    full_digest = lean.target_digest_v2(header, prelude, full, family_orig_names=originals)
    ok, ref, info = lean.kernel.verify_whole_refutation(
        header, deleted, refute, decl_name=decl, decl_version="deleted-v0", world_id=world,
        prelude_decls=prelude)
    assert ok, info
    p = lean.verify_p_cut_target_roundtrip(
        header, prelude, deleted, ref.target_digest, family_orig_names=originals,
        telescope=t, full_target_type=full, expected_full_type_digest=full_digest,
        original_guard=original_guard, deleted_hyp_index=len(t.premises),
        expected_env_digest=lean.m3_v2_env_digest("P", header, prelude))
    w = lean.verify_w_environment_isolation(
        p, carrier_count=carrier_count, family_forbidden_modules=forbidden)
    return ref, w


def _client(p, name, goal, args, finish="exact viaRepair"):
    target = lean.target_digest_v2(p.header, p.prelude_decls, goal, family_orig_names=p.originals)
    return lean.M3ClientV2(
        name, goal, target, p.prelude_decls, args, finish, header=p.header,
        expected_cut_digest=lean.m3_v2_env_digest("L", p.header, p.prelude_decls))


def test_ordered_predecessor_roundtrip_is_stronger_than_direct_imports_only():
    header = "import Mathlib.Data.Nat.Defs"
    target = "(default : Bool) = true"
    first = "noncomputable def marker : Bool := true"
    second = "noncomputable instance (priority := high) isolated : Inhabited Bool := ⟨marker⟩"
    prefix = first + "\n" + second
    direct_imports_only = lean.target_digest_v2(header, "", target, family_orig_names=_CUT_ORIGINALS)
    full = _certify_public_p(header, prefix, target)
    assert full.expected_type_digest != direct_imports_only
    for bad_cut in ("", second, second + "\n" + first, prefix.replace(":= true", ":= false")):
        with pytest.raises(ValueError, match="EXC_PREDECESSOR_CUT_UNREPRESENTABLE"):
            lean.verify_p_cut_target_roundtrip(
                header, bad_cut, target, full.expected_type_digest, family_orig_names=_CUT_ORIGINALS,
                expected_env_digest=lean.m3_v2_env_digest("P", header, bad_cut))


def test_p_roundtrip_preserves_snapshot_timeout(monkeypatch):
    timeout = TimeoutError("Lean receipt timed out")

    def expired(*args):
        raise timeout

    monkeypatch.setattr(lean, "_snapshot", expired)
    with pytest.raises(TimeoutError, match="EXC_PREDECESSOR_CUT_UNREPRESENTABLE Lean receipt timed out") as exc:
        lean.verify_p_cut_target_roundtrip(
            "", "", "True", "", family_orig_names=_CUT_ORIGINALS,
            expected_env_digest=lean.m3_v2_env_digest("P", "", ""))
    assert exc.value.__cause__ is timeout


def test_p_roundtrip_checks_expected_level_params():
    header, target = "universe u", "∀ (α : Type u), α = α"
    digest = lean.target_digest_v2(header, "", target, family_orig_names=_CUT_ORIGINALS)
    kwargs = dict(family_orig_names=_CUT_ORIGINALS, expected_env_digest=lean.m3_v2_env_digest("P", header, ""))
    cut = lean.verify_p_cut_target_roundtrip(header, "", target, digest, expected_level_params=["u"], **kwargs)
    assert cut.level_params == ("u",)
    for levels in ((), ("v",)):
        with pytest.raises(ValueError, match="EXC_PREDECESSOR_CUT_UNREPRESENTABLE level_params mismatch"):
            lean.verify_p_cut_target_roundtrip(header, "", target, digest, expected_level_params=levels, **kwargs)


def test_interleaved_premise_cannot_refer_to_an_unbound_name():
    variables = (("x", "Nat"), ("y", "Nat"))
    unbound = lean.TelescopeV2(variables, ("x = y",), "y ≠ 0", premise_positions=(1,))
    with pytest.raises(ValueError, match="unknown identifier 'y'"):
        _certify_public_p("", "", unbound.deleted_target)
    t = lean.TelescopeV2(variables, ("x = 0",), "y = 0", premise_positions=(1,))
    assert t.prefix == "∀ (x : Nat), (x = 0) → ∀ (y : Nat), "


# Noncomputable definitions avoid unsafe compiler auxiliaries in the replayed cut.
@pytest.mark.parametrize("prelude,premise,outer,binder,value,hp", [
    ("noncomputable def s : Set Nat := ∅", "x ∈ sᶜ", "x ∈ _root_.sᶜ", ("s", "Set Nat"), "Set.univ",
     "(by intro h; exact h)"),
    ("", "x = Nat.zero", "x = Nat.zero", ("zero", "Nat"), "7", "rfl"),
    ("noncomputable def x' : Nat := 0", "x = x'", "x = _root_.x'", ("x'", "Nat"), "7", "rfl"),
], ids=["postfix", "qualified", "primed"])
def test_interleaved_premise_scope_through_admission(prelude, premise, outer, binder, value, hp):
    header = "import Mathlib.Data.Finset.Basic"
    decl, world, originals = "m3_decl_P001_H", "scope", ("origH", "origL")
    t = lean.TelescopeV2(
        (("x", "Nat"), binder, ("y", "Nat")), (premise, "x = 0"),
        f"y ≠ 0 ∧ x = 0 ∧ ({outer})", premise_positions=(1, 3))
    refute = f"intro h\nexact (h 0 {hp} {value} 0 rfl).1 rfl"
    ref, w = _refuted_cut(t, header, prelude, originals, world, decl, refute, carrier_count=0,
                          original_guard=f"y ≠ 0 ∧ ({outer})")
    clients = []
    for i in (1, 2):
        goal = f"({i} : Nat) ≠ 0 ∧ (0 : Nat) = 0 ∧ ((fun x : Nat => {outer}) 0)"
        clients.append(_client(w.p, f"client_{i}", goal, (f"0 {hp} {value} {i} rfl (by decide)",)))

    # Every witness uses x = 0. Capturing the later Set.univ or 7 would make
    # the first premise false. The last coordinate proves tuple distinctness.
    distinct = "Or.inr (Or.inr (by decide))"
    task = lean.M3AdmissionV2(
        w, t, world, decl, f"y ≠ 0 ∧ ({outer})",
        f"exact ⟨0, {hp}, {value}, 1, rfl, Nat.one_ne_zero, trivial⟩",
        f"exact ⟨1, {value}, 1, Nat.one_ne_zero, fun h => Nat.one_ne_zero h.2.1⟩",
        ("0", value, "0"), tuple(("0", value, str(i)) for i in (1, 2, 3)), ref, refute, tuple(clients),
        domain_proof="intros; tauto",
        negative_proof=f"exact ⟨⟨{hp}, rfl⟩, fun h => h.1 rfl, fun h => h rfl⟩",
        positive_proofs=tuple(f"exact ⟨⟨{hp}, rfl⟩, by decide{(', ' + distinct) * i}⟩" for i in range(3)))
    kwargs = dict(family_orig_names=originals, guard="y ≠ 0",
                  proof_body="intro x hp z y hx hy\nexact ⟨hy, hx, hp⟩")
    result = lean.verify_m3_v2_16op_admission(task, **kwargs)
    assert result["ok"], (result["reason"], result["operations"][-1])
    assert result["actual_lean_checks"] == 16

    if binder[0] == "s":
        # The old hoisted domain admits this guard. At x = 0, s = univ,
        # y = 1 the true premise holds but the guard's local membership fails.
        wrong = "y ≠ 0 ∧ x ∈ sᶜ"
        h = "(x ∈ sᶜ) ∧ (x = 0)"
        hoisted = f"∀ {t.binders}, (({h}) ∧ (y ≠ 0)) ↔ (({h}) ∧ ({wrong}))"
        scoped = f"{t.prefix}((y ≠ 0) ↔ ({wrong}))"
        counterexample = (f"constructor\n· {task.domain_proof}\n· intro h\n"
                          f"  exact ((h 0 {hp} Set.univ 1 rfl).mp Nat.one_ne_zero).2 trivial")
        ok, _, info = lean.v1.verify_m3_positive_multi(
            header, f"({hoisted}) ∧ ¬ ({scoped})", counterexample,
            prelude_decls=prelude, family_orig_names=originals)
        assert ok, info
        with pytest.raises(ValueError, match="Missing authenticated mutation binding"):
            lean.verify_m3_v2_16op_admission(replace(task, original_guard=wrong), **kwargs)
        # Authenticate the alternate original independently to exercise the Op 5 check too.
        _, alternate = _refuted_cut(t, header, prelude, originals, world, decl, refute,
                                    carrier_count=0, original_guard=wrong)
        bad = lean.verify_m3_v2_16op_admission(replace(task, witness_cut=alternate, original_guard=wrong), **kwargs)
        assert not bad["ok"] and bad["reason"] == "domain_mismatch"
        assert bad["layer"] == "L4.domain" and bad["actual_lean_checks"] == 5


def test_implicit_and_interleaved_telescope_must_roundtrip():
    t = lean.TelescopeV2((("x", "Nat"), ("y", "Nat")), ("x = x", "y = y"), "x = y",
                         binder_kinds=("implicit", "strictImplicit"), premise_positions=(1, 2))
    target = "∀ {x : Nat}, (x = x) → ∀ ⦃y : Nat⦄, (y = y) → (x = y)"
    assert t.deleted_target == target
    p = _certify_public_p("", "", target)
    for altered in (replace(t, premise_positions=()), replace(t, binder_kinds=())):
        with pytest.raises(ValueError, match="expected_type_digest mismatch"):
            lean.verify_p_cut_target_roundtrip(
                "", "", altered.deleted_target, p.expected_type_digest,
                family_orig_names=p.originals, expected_env_digest=p.env_digest)


def test_interleaved_concrete_prefixes_with_universe_and_repeated_position():
    t = lean.TelescopeV2(
        (("x", "α"), ("y", "α")), ("(default : α) = default", "x = default", "x = x"),
        "y ≠ default", "{α : Type u} [Inhabited α]", binder_kinds=("implicit", "strictImplicit"),
        premise_positions=(0, 1, 1))
    p = _certify_public_p("universe u", "", t.deleted_target)
    w = lean.verify_w_environment_isolation(p, carrier_count=1, family_forbidden_modules=_CUT_FORBIDDEN)
    assert w.tier == "W0_P" and w.carriers == ("Nat",)
    extra, goal = t.concrete_premises_and(w.arguments, t.conclusion, ("0", "1"))
    receipt = lean._positive(lean._concrete_env(w), goal, "decide +kernel", 25, extra=extra)
    assert receipt["ok"], receipt


@pytest.mark.parametrize("target,error", [
    ("∀ (x : Nat), x = x → ∀ {β : Type}, True", "BPRR_M3V2_INTERLEAVED_TYPE_OR_INST_BINDER"),
    ("∀ (x : Nat), x = x → ∀ [Inhabited Nat], True", "BPRR_M3V2_INTERLEAVED_TYPE_OR_INST_BINDER"),
    ("∀ (α : Type 1), True", "BPRR_M3V2_UNSUPPORTED_SORT"),
])
def test_carrier_rejects_late_type_or_instance_and_unsupported_sort(target, error):
    p = _certify_public_p("", "", target)
    with pytest.raises(ValueError, match=error):
        lean.verify_w_environment_isolation(p, carrier_count=0, family_forbidden_modules=_CUT_FORBIDDEN)


@pytest.mark.parametrize("prelude,domain,higher", [
    ("", "id Type", "id (Type 1)"),
    ("abbrev AliasType := Type\nabbrev AliasType1 := Type 1", "AliasType", "AliasType1"),
])
def test_v2_reducible_carrier_domains(prelude, domain, higher):
    for target, code in (
        (f"∀ (n : Nat) (α : {domain}), True", "BPRR_M3V2_INTERLEAVED_TYPE_OR_INST_BINDER"),
        (f"∀ (α : {higher}), True", "BPRR_M3V2_UNSUPPORTED_SORT"),
    ):
        p = _certify_public_p("", prelude, target)
        with pytest.raises(ValueError, match=code):
            lean.verify_w_environment_isolation(p, carrier_count=0, family_forbidden_modules=_CUT_FORBIDDEN)
    p = _certify_public_p("", prelude, f"∀ (α : {domain}) (β : (fun _ : Type => Type) α) (x : β), x = x")
    w = lean.verify_w_environment_isolation(p, carrier_count=2, family_forbidden_modules=_CUT_FORBIDDEN)
    assert w.carriers == ("Nat", "Nat")


def test_w_rejects_forbidden_p_header_even_for_w0():
    p = _certify_public_p("  import Mathlib.Data.Nat.Defs", "", "True")
    # Nat.Defs imports Logic.Function.Basic, which in turn imports Logic.Basic.
    for forbidden in ("Mathlib.Data.Nat.Defs", "Mathlib.Logic.Basic"):
        with pytest.raises(ValueError, match="Forbidden module in P header"):
            lean.verify_w_environment_isolation(p, carrier_count=0, family_forbidden_modules={forbidden})


def test_role_digests_are_distinct_even_when_w0_wins():
    header = "import Mathlib.Data.Nat.Defs"
    p = _certify_public_p(header, "universe u v", (
        "∀ {α : Type u} [Inhabited α] (β : Type v) [Inhabited β] (_ : α) (_ : β), True"))
    w = lean.verify_w_environment_isolation(p, carrier_count=2, family_forbidden_modules=_CUT_FORBIDDEN)
    assert w.tier == "W0_P" and w.header == p.header
    assert w.carriers == ("Nat", "Nat")
    assert w.arguments == ("Nat", "M3Instance0", "Nat", "M3Instance1")
    assert len(w.instance_digests) == 2 and all(len(d) == 64 for d in w.instance_digests)
    assert w.probes == (("W0_P", ("Rat", "Real"), True),)
    digests = {r: lean.m3_v2_env_digest(r, header, p.prelude_decls) for r in "PWL"}
    assert len(set(digests.values())) == 3
    assert (p.env_digest, w.env_digest) == (digests["P"], digests["W"])
    different = lean.m3_v2_env_digest("P", header, p.prelude_decls, "set_option maxRecDepth 2000")
    assert different != p.env_digest
    with pytest.raises(ValueError, match="environment role"):
        lean.m3_v2_env_digest("X", header, "")
    with pytest.raises(ValueError, match="W environment mismatch"):
        lean.verify_w_environment_isolation(
            p, carrier_count=2, family_forbidden_modules=_CUT_FORBIDDEN, expected_env_digest=p.env_digest)
    with pytest.raises(ValueError, match="Unauthenticated"):
        lean.verify_w_environment_isolation(
            replace(p, env_digest=w.env_digest), carrier_count=2, family_forbidden_modules=_CUT_FORBIDDEN)
    with pytest.raises(ValueError, match="BPRR_M3V2_BAD_CARRIER_COUNT"):
        lean.verify_w_environment_isolation(p, carrier_count=1, family_forbidden_modules=_CUT_FORBIDDEN)


@pytest.mark.parametrize("source,error", [
    ("unsafe def dangerous : Unit := ()", "BPRR_UNSAFE"),
    ("partial def forever (n : Nat) : Nat := forever n", "BPRR_PARTIAL"),
    ("theorem invalid : False := by sorry", "BPRR_SORRY"),
    ("axiom foreign : False", "BPRR_FOREIGN_AXIOM"),
])
def test_whole_local_delta_checked_even_for_unused_terms(source, error):
    with pytest.raises(ValueError, match=error):
        lean.target_digest_v2("", source, "True", family_orig_names=_CUT_ORIGINALS)


def test_synthetic_scope_and_real_grant_are_disjoint():
    for mode, origin, allow in (
        (lean.SYNTHETIC_V2, lean.REAL_ORIGIN, False),
        (lean.SYNTHETIC_V2, lean.SYNTHETIC_ORIGIN, True),
        (lean.REAL_V2, lean.SYNTHETIC_ORIGIN, True),
        (lean.REAL_V2, lean.REAL_ORIGIN, False),
    ):
        with pytest.raises(ValueError, match="origin or production import grant"):
            lean.verify_p_cut_target_roundtrip(
                "", "", "True", "", family_orig_names=_CUT_ORIGINALS, expected_env_digest="",
                mode=mode, fixture_origin=origin, allow_production_imports=allow)
    for name in (*lean.NARROW_GRAMMAR_MODULES, "Mathlib", "Mathlib.Data.Real.Basic"):
        with pytest.raises(ValueError, match="public inventory"):
            lean.target_digest_v2(f"import {name}", "", "True", family_orig_names=_CUT_ORIGINALS)
    with pytest.raises(ValueError, match="BPRR_M3V2_MISSING_LOCAL"):
        lean.norm_stmts_v2("", "", ("Nat",))


def test_w_allowlist_canonical_bytes_and_tier_order(tmp_path):
    raw = lean.W_ALLOWLIST_PATH.read_bytes()
    data = lean.load_w_allowlist_v2()
    assert raw == json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    assert sha256(raw).hexdigest() == lean.W_ALLOWLIST_SHA256
    assert data["mathlib_rev"] == "9837ca9d65d9de6fad1ef4381750ca688774e608"
    assert data["schema_version"] == "m14-m3-v2-w-allowlist-v1"
    assert set(data["modules"]) == set(data["narrow_grammar_modules"]).union(
        *(t["modules"] for t in data["tiers"]))
    for row in data["modules"].values():
        assert set(row) == {"lean_sha256", "olean_sha256"} and all(len(d) == 64 for d in row.values())
    altered = tmp_path / "allowlist.json"
    altered.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        lean.load_w_allowlist_v2(altered)
    visited = []

    def synthesize(name, modules):
        visited.append((name, modules))
        return True

    assert lean.select_w_tier_v2({}, _CUT_FORBIDDEN, synthesize) == "W0_P"
    assert visited == [("W0_P", ())]
    visited.clear()

    def unavailable(name, modules):
        visited.append(name)
        return False

    assert lean.select_w_tier_v2({}, set(), unavailable) is None
    assert visited == ["W0_P", "W1_INT_BOOL", "W2_NAT_LATTICE", "W3_RAT_FIELD",
                       "W4_REAL", "W5_TOP_NORM", "W6_MEASURE"]


@pytest.mark.parametrize("suffix", [".lean", ".olean"])
def test_w_module_byte_drift_fails_before_synthesis(monkeypatch, suffix):
    read = Path.read_bytes

    def drift(path):
        data = read(path)
        if path.as_posix().endswith("Mathlib/Algebra/Order/Field/Rat" + suffix):
            return data + b"!"
        return data

    monkeypatch.setattr(Path, "read_bytes", drift)
    with pytest.raises(ValueError, match="module pin mismatch"):
        lean.select_w_tier_v2({}, set(), lambda *_: pytest.fail("Unchecked synthesis"))


def test_w_closure_checks_roots_and_transitive_sources():
    source = "Mathlib.Synthetic.Clean"
    via = {"Mathlib.Algebra.Order.Field.Rat": ("Mathlib.Synthetic.Middle",),
           "Mathlib.Synthetic.Middle": (source,)}
    for graph, forbidden in ((via, source), ({}, "Mathlib.Algebra.Order.Field.Rat"),
                             ({}, "Mathlib.Algebra.Field.Rat")):
        tried = []

        def only_w3(name, modules):
            tried.append(name)
            return name == "W3_RAT_FIELD"

        assert lean.select_w_tier_v2(graph, {forbidden}, only_w3) is None
        assert tried[0] == "W0_P" and "W3_RAT_FIELD" not in tried
    mixed = {"Mathlib.Data.Int.Order.Basic": ["Mathlib.Algebra.Order.Field.Rat"]}
    assert lean.select_w_tier_v2(
        mixed, {"Mathlib.Algebra.Field.Rat"}, lambda name, _: name == "W1_INT_BOOL") is None


def test_w_does_not_change_existing_overload():
    # The optional dictionary takes priority only when the new Field instance exists.
    prefix = "noncomputable instance (priority := high) prefer [Field Rat] : Inhabited Bool := ⟨true⟩"
    p = _certify_public_p(_FIELD_IMPORT, prefix, _FIELD_GOAL)
    with pytest.raises(ValueError, match="W expected_type_digest mismatch"):
        lean.verify_w_environment_isolation(p, carrier_count=1, family_forbidden_modules=_CUT_FORBIDDEN)


def test_w_rechecks_absence_in_actual_public_w3_process():
    # The unqualified alias becomes resolvable only after the public Rat extension.
    p = _certify_public_p(_FIELD_IMPORT, "open Rat", _FIELD_GOAL, (*_CUT_ORIGINALS, "instField"))
    with pytest.raises(ValueError, match="BPRR_M3_LEAKED_ORIGINAL instField"):
        lean.verify_w_environment_isolation(p, carrier_count=1, family_forbidden_modules=_CUT_FORBIDDEN)


def test_grammar_is_propositional_in_restricted_imports():
    result = lean.verify_guard_grammar_63_is_prop()
    assert result["ok"] and result["candidate_theorems_inspected"] == 0
    assert result["fixture_origin"] == lean.SYNTHETIC_ORIGIN
    assert len(set(result["public_modules"])) == 34
    assert tuple(lean.load_w_allowlist_v2()["narrow_grammar_modules"]) == result["narrow_modules"]
    grammar = lean.M3_GUARD_GRAMMAR_V2
    assert grammar[:47] == lean.v1.M3_GUARD_GRAMMAR_V1_TEMPLATES
    assert len(grammar) == len(result["is_prop"]) == 63
    assert result["is_prop"] == {t.template_id: True for t in grammar}


def test_stale_nonce_rejected_even_for_identical_kernel_target(monkeypatch):
    run = lean._run
    receipts = []

    def capture(source):
        receipts.append(run(source))
        return receipts[-1]

    monkeypatch.setattr(lean, "_run", capture)
    digest = lean.target_digest_v2("", "", "True", family_orig_names=_CUT_ORIGINALS)
    monkeypatch.setattr(lean, "_run", lambda _: receipts[0])
    with pytest.raises(ValueError, match="Unauthenticated Lean receipt"):
        lean.verify_p_cut_target_roundtrip(
            "", "", "True", digest, family_orig_names=_CUT_ORIGINALS,
            expected_env_digest=lean.m3_v2_env_digest("P", "", ""))


def _v2_task(extended, *, extra_prelude=""):
    # Only ULift has explicit local evidence in P. A Field instance enables
    # the first registered concrete specialization in the public W3 extension.
    header = ("import Mathlib.Algebra.Order.Field.Basic" if extended
              else "import Mathlib.Data.Nat.Defs\nuniverse u")
    prelude = ("""noncomputable instance fieldFact (α : Type) [f : Field α] :
  Fact (Nonempty (Field α) ∨ α = ULift.{0} Nat) := ⟨Or.inl ⟨f⟩⟩""" if extended else "")
    if extra_prelude:
        prelude += "\n" + extra_prelude
    parameters = ("{α : Type} [Inhabited α] [Fact (Nonempty (Field α) ∨ α = ULift.{0} Nat)]"
                  if extended else "{α : Type u} [Inhabited α]")
    t = lean.TelescopeV2((("x", "α"), ("y", "α")), ("x = y",), "y ≠ default", parameters)
    decl, world = "m3_decl_P001_H", "synthetic-world"
    originals = ("origH", "origL")
    lift = "ULift.{0} Nat" if extended else "ULift.{u} Nat"
    fact = " ⟨Or.inr rfl⟩" if extended else ""
    refute = (f"intro h\nexact @h ({lift}) ⟨ULift.up 0⟩{fact} "
              "(ULift.up 0) (ULift.up 0) rfl rfl")
    ref, w = _refuted_cut(t, header, prelude, originals, world, decl, refute,
                          original_guard="x ≠ default", carrier_count=1, forbidden=("Mathlib.Analysis.Matrix",))
    clients = []
    for i in (1, 2):
        if extended:
            goal = f"ULift.up (α := Nat) {i} ≠ (ULift.up 0 : ULift.{{0}} Nat)"
            args = (f"({lift}) ⟨ULift.up 0⟩{fact} (ULift.up {i}) (ULift.up {i}) rfl "
                    "(by intro h; exact (by decide : (" + str(i) + " : Nat) ≠ 0) (congrArg ULift.down h))")
        else:
            goal = f"({i} : Nat) ≠ default"
            args = f"Nat inferInstance {i} {i} rfl (by decide)"
        clients.append(_client(w.p, f"client_{i}", goal, (args,)))
    inhabit = ("exact ⟨Rat, M3Instance0, M3Instance1, 1, 1, rfl, by decide, trivial⟩" if extended else
               "exact ⟨ULift.{u} Nat, ⟨ULift.up 0⟩, ULift.up 1, ULift.up 1, rfl, "
               "by intro h; exact Nat.one_ne_zero (congrArg ULift.down h), trivial⟩")
    return lean.M3AdmissionV2(
        w, t, world, decl, "x ≠ default", inhabit, "exact ⟨1, 0, by decide, by decide⟩",
        ("0", "0"), (("1", "1"), ("2", "2"), ("3", "3")), ref, refute, tuple(clients),
        inhabit_in_w=extended)


def _admit_v2(task, **kw):
    names = task.witness_cut.p.originals
    proof = ("intro α inst f x y h hx" if task.inhabit_in_w else "intro α inst x y h hx")
    return lean.verify_m3_v2_16op_admission(
        task, family_orig_names=names, guard=task.original_guard,
        proof_body=proof + "\nexact fun hy => hx (h.trans hy)", **kw)


def test_v2_w_rejects_changed_guard_after_p_inhabitance():
    # The deleted target uses only the local Inhabited α. The proposed guard
    # uses Inhabited Nat too, so it checks y in P but x in W at (x, y) = (1, 0).
    task = _v2_task(True, extra_prelude=(
        "noncomputable instance (priority := high) prefer [Field Rat] : Inhabited Nat := ⟨3⟩"))
    w = task.witness_cut
    assert w.tier == "W3_RAT_FIELD"
    task = replace(
        task, inhabit_in_w=False,
        inhabit_tactics="exact ⟨ULift.{0} Nat, ⟨ULift.up 0⟩, ⟨Or.inr rfl⟩, ULift.up 1, ULift.up 1, "
                        "rfl, by intro h; exact Nat.one_ne_zero (congrArg ULift.down h), trivial⟩",
        domain_proof="intro α inst f x y\nconstructor <;> rintro ⟨rfl, h⟩ <;> exact ⟨rfl, h⟩")
    result = lean.verify_m3_v2_16op_admission(
        task, family_orig_names=w.p.originals, guard="(if (default : Nat) = 0 then y else x) ≠ default",
        proof_body="intro α inst f x y h hx\nexact hx")
    assert not result["ok"] and result["actual_lean_checks"] == 3
    assert result["lean_ops"] == 16 and result["cost"] == 1.80
    ops = result["operations"]
    assert [(o["layer"], o["role"]) for o in ops] == [
        ("L2.boundary", "P"), ("L2.inhabitance", "P"), ("L1.separation", "W")]
    assert ops[1]["receipt"]["ok"]
    assert ops[0]["receipt"]["boundary_digest"] == ops[1]["receipt"]["boundary_digest"]
    rejected = ops[2]["receipt"]
    assert rejected["reason"] == "boundary_mismatch" and rejected["boundary_is_prop"] is True
    assert rejected["boundary_level_params"] == w.p.level_params
    assert rejected["boundary_digest"] != ops[0]["receipt"]["boundary_digest"]


@pytest.fixture(scope="module", params=(False, True), ids=["P", "P-W-L"])
def v2_task(request):
    return _v2_task(request.param)


@pytest.fixture(scope="module")
def v2_control(v2_task):
    result = _admit_v2(v2_task)
    assert result["ok"], (result["reason"], result["operations"][-1])
    return result


def test_v2_admission(v2_task, v2_control):
    task, w = v2_task, v2_task.witness_cut
    result = v2_control
    assert result["lean_ops"] == result["actual_lean_checks"] == len(result["operations"]) == 16
    assert result["cost"] == 1.80
    assert result["replacement"].decl_version == "repaired-v1"
    ops = result["operations"]
    assert [o["op"] for o in ops] == list(range(1, 17))
    binding = w.p.mutation
    assert binding.full_type_digest != binding.deleted_type_digest == task.refutation.target_digest
    assert binding.full_target_type == task.telescope.prefix + "(x ≠ default) → (y ≠ default)"
    assert binding.deleted_target_type == task.telescope.deleted_target
    assert (binding.original_guard, binding.deleted_hyp_index, binding.level_params) == (
        "x ≠ default", 1, w.p.level_params)
    assert ops[3]["receipt"]["target_digest"] == ops[0]["receipt"]["conclusion_digest"] == binding.full_type_digest
    assert all(op["receipt"]["boundary_level_params"] == w.p.level_params for op in ops[:2])
    witness = "W" if task.inhabit_in_w else "P"
    assert [o["role"] for o in ops] == [
        "P", witness, witness, "P", "P", witness, "P", witness, witness, witness, *(["L"] * 6)]
    for op in ops:
        receipt = op["receipt"]
        assert receipt["absent_verified"] == w.p.originals
        if op["role"] != "L":
            assert receipt["env_digest"] == (w.env_digest if op["role"] == "W" else w.p.env_digest)
    assert ops[6]["receipt"]["refutation"].target_digest == w.p.expected_type_digest
    if task.inhabit_in_w:
        assert w.probes == (("W0_P", ("Real",), False), ("W3_RAT_FIELD", ("Real",), True))
        assert w.carriers == ("Rat",) and len(w.instance_digests) == 2
        for op in (3, 6, 8, 9, 10):
            receipt = ops[op - 1]["receipt"]
            assert receipt["boundary_is_prop"] is True
            assert receipt["boundary_digest"] == ops[0]["receipt"]["boundary_digest"]
            assert receipt["boundary_level_params"] == w.p.level_params
    else:
        assert w.tier == "W0_P" and w.carriers == ("Nat",)
        assert ops[6]["receipt"]["level_scope"] == lean.LevelScope.POLYMORPHIC
    for i in (10, 13):
        live = ops[i]["receipt"]
        assert live["bound_artifact_ids"] == {task.decl_name: result["replacement"].artifact_id}
        assert live["target_digest"] == task.clients[(i - 10) // 3].expected_type_digest
        assert live["env_digest"] not in {w.env_digest, w.p.env_digest}
        for corrupted, expected in (
            (dict(live, env_digest=w.p.env_digest), "env_digest_mismatch"),
            (dict(live, live_dependencies=()), "missing_live_dependency"),
            (dict(live, target_digest=w.p.expected_type_digest), "client_type_digest_mismatch"),
        ):
            bound, reason, _ = lean.v1.verify_m3_artifact_binding(
                corrupted, expected_client_type_digest=live["target_digest"],
                expected_live_env_digest=live["env_digest"],
                required_artifacts={task.decl_name: result["replacement"]},
                expected_world_id=task.world_id, expected_role_artifact_ids=live["bound_artifact_ids"])
            assert not bound and reason == expected
        for ctrl in ops[i+1:i+3]:
            assert ctrl["receipt"]["ok"] and ctrl["receipt"]["receipt"]["target_verified"]
            assert ctrl["receipt"]["env_digest"] == live["env_digest"]
            assert ctrl["receipt"]["receipt"]["target_digest"] == live["target_digest"]
            assert ctrl["receipt"]["expected_site_tokens"] == ("viaRepair",)


def test_v2_mutation_requires_index_guard_and_independent_full_digest(v2_task):
    t, p = v2_task.telescope, v2_task.witness_cut.p
    binding = p.mutation
    args = p.header, p.prelude_decls, t.deleted_target, p.expected_type_digest
    cut = dict(family_orig_names=p.originals, expected_env_digest=p.env_digest)
    mutation = dict(telescope=t, full_target_type=binding.full_target_type,
                    expected_full_type_digest=binding.full_type_digest,
                    deleted_hyp_index=1, original_guard="x ≠ default")
    for change, reason in (
        (dict(deleted_hyp_index=0), "BPRR_M3V2_MUTATION_MISMATCH"),
        (dict(original_guard="y ≠ default"), "BPRR_M3V2_ORIGINAL_GUARD_MISMATCH"),
        (dict(expected_full_type_digest=p.expected_type_digest), "full type mismatch"),
    ):
        with pytest.raises(ValueError, match=reason):
            lean.verify_p_cut_target_roundtrip(*args, **cut, **(mutation | change))
    # Under x = y the substituted guard is equivalent. It still lacks provenance.
    with pytest.raises(ValueError, match="Missing authenticated mutation binding"):
        _admit_v2(replace(v2_task, original_guard="y ≠ default"))
    standalone = lean.verify_p_cut_target_roundtrip(*args, **cut)
    assert standalone.mutation is None
    w = lean.verify_w_environment_isolation(
        standalone, carrier_count=1, family_forbidden_modules=v2_task.witness_cut.forbidden_modules)
    with pytest.raises(ValueError, match="Missing authenticated mutation binding"):
        _admit_v2(replace(v2_task, witness_cut=w))


def test_v2_mutation_preserves_interleaved_scope_and_rejects_dependent_or_single_hypothesis():
    t = lean.TelescopeV2((("x", "Nat"), ("y", "Nat")), ("x = y",), "True")
    full = "∀ (x : Nat), x = 0 → ∀ (y : Nat), x = y → True"
    p = _certify_public_p("", "", t.deleted_target)
    kwargs = dict(family_orig_names=p.originals, expected_env_digest=p.env_digest, telescope=t,
                  original_guard="x = 0", deleted_hyp_index=0, deleted_premise_position=1)
    for original, error in (
        ("∀ (x : Nat) (h : x = 0), h = h → True", "BPRR_M3V2_DEPENDENT_HYP_BINDER"),
        ("∀ (x : Nat), x = 0 → True", "BPRR_M3V2_HYP_LT2"),
        (full, None),
    ):
        digest = lean.target_digest_v2("", "", original, family_orig_names=p.originals)

        def check():
            return lean.verify_p_cut_target_roundtrip(
                "", "", t.deleted_target, p.expected_type_digest, full_target_type=original,
                expected_full_type_digest=digest, **kwargs)

        if error:
            with pytest.raises(ValueError, match=error):
                check()
        else:
            assert check().mutation.full_type_digest == digest


def test_v2_mutation_rejects_parameter_reclassified_as_variable():
    a, x, y = ("a", "Nat"), ("x", "Nat"), ("y", "Nat")
    cert = lean.TelescopeV2((x, y), ("a = y",), "y ≠ 0", parameters="(a : Nat)")
    split = lean.TelescopeV2((a, x, y), ("a = y",), "y ≠ 0", parameters="")
    assert cert.deleted_target == split.deleted_target
    decl, world, originals = "m3_decl_P001_H", "split", ("origH", "origL")
    guard, full = "a ≠ 0", "∀ (a x y : Nat), (a ≠ 0) → (a = y) → (y ≠ 0)"
    refute = "intro h\nexact h 0 0 0 rfl rfl"
    ok, ref, info = lean.kernel.verify_whole_refutation(
        "", cert.deleted_target, refute, decl_name=decl, decl_version="deleted-v0", world_id=world)
    assert ok, info
    p = lean.verify_p_cut_target_roundtrip(
        "", "", cert.deleted_target, ref.target_digest, family_orig_names=originals,
        expected_env_digest=lean.m3_v2_env_digest("P", "", ""), telescope=cert,
        full_target_type=full, expected_full_type_digest=lean.target_digest_v2(
            "", "", full, family_orig_names=originals), original_guard=guard, deleted_hyp_index=0)
    assert p.mutation.telescope == cert
    assert p.mutation.deleted_premise_position == 2
    assert split.reinsert(0, guard)._positions[0] == 3
    with pytest.raises(ValueError, match="Missing authenticated mutation binding"):
        split.domain_goal(guard, p.mutation)

    w = lean.verify_w_environment_isolation(p, carrier_count=0, family_forbidden_modules=_CUT_FORBIDDEN)
    clients = tuple(_client(p, f"client_{i}", f"({i} : Nat) ≠ 0", (f"{i} 0 {i} rfl (by decide)",))
                    for i in (1, 2))
    task = lean.M3AdmissionV2(
        w, split, world, decl, guard, "exact ⟨1, 0, 1, rfl, by decide, trivial⟩",
        "exact ⟨1, 0, 0, by decide, by decide⟩", ("0", "0", "0"),
        tuple((str(i), "0", str(i)) for i in (1, 2, 3)), ref, refute, clients)
    with pytest.raises(ValueError, match="Missing authenticated mutation binding"):
        lean.verify_m3_v2_16op_admission(
            task, family_orig_names=originals, guard=guard,
            proof_body="intro a x y h ha\nexact fun hy => ha (h.trans hy)",
            remaining_budget_sec=lambda: pytest.fail("Admission started with a different telescope"))


def test_v2_mutation_domain_keeps_guard_outside_a_shadowing_binder():
    t = lean.TelescopeV2((("x", "Nat"), ("n", "Nat"), ("y", "Nat")), ("x = y",), "y ≠ 0")
    prelude = "noncomputable def n : Nat := 0"
    original = "x ≠ 0 ∧ n = 0"
    full = "∀ (x : Nat), (x ≠ 0 ∧ n = 0) → ∀ (n y : Nat), (x = y) → (y ≠ 0)"
    p = _certify_public_p("", prelude, t.deleted_target)
    digest = lean.target_digest_v2("", prelude, full, family_orig_names=p.originals)
    bound = lean.verify_p_cut_target_roundtrip(
        "", prelude, t.deleted_target, p.expected_type_digest, family_orig_names=p.originals,
        expected_env_digest=p.env_digest, telescope=t, full_target_type=full,
        expected_full_type_digest=digest, original_guard=original, deleted_hyp_index=0,
        deleted_premise_position=1)
    assert bound.mutation.deleted_premise_position == 1
    correct = t.domain_goal("x ≠ 0 ∧ _root_.n = 0", bound.mutation)
    captured = t.domain_goal(original, bound.mutation)
    proof = ("constructor\n· intros; exact Iff.rfl\n· intro h\n"
             "  have hn := (h 1 2 1 rfl).mpr ⟨by decide, rfl⟩\n"
             "  exact (by decide : (2 : Nat) ≠ 0) hn.2")
    result = lean._positive(lean._proof_env(bound), f"({correct}) ∧ ¬ ({captured})", proof, 25)
    assert result["ok"], result["diagnostic"]


def test_v2_mutation_domain_guard_alias_is_capture_free():
    # Reject harness/reserved identifiers across earlier and later binders,
    # parameters, premises, and conclusions (P1-B01 defense layer 1).
    for variables in (
        (("M14OriginalGuard", "Nat"), ("x", "Nat"), ("y", "Nat"), ("z", "Nat")),
        (("x", "Nat"), ("M14OriginalGuard", "Prop"), ("y", "Nat")),
        (("x", "Nat"), ("M14OriginalGuard_0", "Nat")),
        (("x", "Nat"), ("BprrM3Foo", "Nat")),
        (("x", "Nat"), ("bprr_x", "Nat")),
        (("x", "Nat"), ("sorry", "Nat")),
    ):
        with pytest.raises(ValueError, match="Harness name|Forbidden proof token"):
            lean.TelescopeV2(variables, ("x = x",), "x = x")
    with pytest.raises(ValueError, match="Harness name|Forbidden proof token"):
        lean.TelescopeV2((("M14OriginalGuard", "Nat"), ("x", "Nat"), ("y", "Nat"), ("z", "Nat")),
                         ("Flag.on M14OriginalGuard → x < y", "z ≠ 0"), "z ≠ 0")
    with pytest.raises(ValueError, match="Harness name|Forbidden proof token"):
        lean.TelescopeV2((("x", "Nat"),), ("x = x",), "x = x", parameters="(M14OriginalGuard : Type)")

    # Capture-free fresh alias disambiguation even if an earlier or later
    # colliding identifier were present (P1-B01 defense layer 2).
    raw = object.__new__(lean.TelescopeV2)
    object.__setattr__(raw, "variables", (
        ("M14OriginalGuard", "Nat"), ("x", "Nat"), ("y", "Nat"),
        ("M14OriginalGuard_0", "Prop"), ("z", "Nat"),
    ))
    object.__setattr__(raw, "premises", ("x ≤ y", "Flag.on M14OriginalGuard → x < y", "z ≠ 0"))
    object.__setattr__(raw, "conclusion", "z ≠ 0")
    object.__setattr__(raw, "parameters", "")
    object.__setattr__(raw, "binder_kinds", ())
    object.__setattr__(raw, "premise_positions", (3, 5, 5))
    alias = raw._fresh_guard_alias("x < y")
    assert alias == "M14OriginalGuard_1"
    rendered = raw._render_prefix(guard_index=0, guard_alias=alias)
    assert "let M14OriginalGuard_1 : Prop := (x ≤ y); " in rendered
    assert "let M14OriginalGuard :" not in rendered

    # Native Lean verification of the overloaded Flag.on early-guard scope.
    prelude = (
        "class Flag (α : Sort u) where\n  on : α → Prop\n"
        "noncomputable instance : Flag Nat where\n  on _ := False\n"
        "noncomputable instance : Flag Prop where\n  on p := p"
    )
    t = lean.TelescopeV2(
        (("g", "Nat"), ("x", "Nat"), ("y", "Nat"), ("z", "Nat")),
        ("Flag.on g → x < y", "z ≠ 0"), "z ≠ 0", premise_positions=(4, 4))
    original = "x ≤ y"
    full = "∀ (g x y : Nat), (x ≤ y) → ∀ (z : Nat), (Flag.on g → x < y) → (z ≠ 0) → (z ≠ 0)"
    p = _certify_public_p("", prelude, t.deleted_target)
    digest = lean.target_digest_v2("", prelude, full, family_orig_names=p.originals)
    bound = lean.verify_p_cut_target_roundtrip(
        "", prelude, t.deleted_target, p.expected_type_digest, family_orig_names=p.originals,
        expected_env_digest=p.env_digest, telescope=t, full_target_type=full,
        expected_full_type_digest=digest, original_guard=original, deleted_hyp_index=0,
        deleted_premise_position=3)
    with pytest.raises(ValueError, match="Harness name|Forbidden proof token"):
        t.domain_goal("M14OriginalGuard", bound.mutation)
    exact_goal = t.domain_goal(original, bound.mutation)
    strict_goal = t.domain_goal("x < y", bound.mutation)
    proof = (
        "constructor\n· intros; exact Iff.rfl\n· intro h\n"
        "  have hlt := (h 0 1 1 1 (fun hf => False.elim hf) (by decide)).mpr (by decide)\n"
        "  exact (by decide : ¬ (1 < 1)) hlt"
    )
    result = lean._positive(lean._proof_env(bound), f"({exact_goal}) ∧ ¬ ({strict_goal})", proof, 25)
    assert result["ok"], result["diagnostic"]


@pytest.mark.parametrize("op", (1, 2, 3, 7))
@pytest.mark.parametrize("code,stderr,timed_out,infra", (
    (-9, "", False, True), (137, "", False, True), (1, "", False, True),
    (-1, "LLVM ERROR: out of memory", True, True), (-1, "", True, False),
))
def test_v2_process_evidence_and_rule_10(v2_task, v2_control, monkeypatch, op,
                                         code, stderr, timed_out, infra):
    from hegel_machine.cognition import m14_m3_settlement as settlement
    from test_m14_m3_settlement_and_receipts import PRIMARY_SPECS, _rejected

    # Reuse only the native receipts preceding the injected failure. Exercise
    # the actual launch and either audit (1, 2, 7) or extended W decoder (3).
    previous = iter(v2_control["operations"][:op - 1])

    def replay_before(check):
        def invoke(*args, **kw):
            prior = next(previous, None)
            return dict(prior["receipt"]) if prior else check(*args, **kw)
        return invoke

    monkeypatch.setattr(lean, "_audit", replay_before(lean._audit))
    monkeypatch.setattr(lean, "_positive", replay_before(lean._positive))
    proc = lean._RunResult(code, "", stderr, timed_out, spawned=True)
    monkeypatch.setattr(lean, "_run", lambda *a, **kw: proc)
    result = _admit_v2(v2_task)
    assert not result["ok"] and result["infra_error"] is infra
    assert result["actual_lean_checks"] == len(result["operations"]) == op
    assert result["operations"][-1]["role"] == ("W" if v2_task.inhabit_in_w and op in (2, 3) else "P")
    row = result["operations"][-1]["receipt"]
    assert (row["exit_code"], row["stdout"], row["stderr"]) == (code, "", stderr)
    assert row["spawned"] and row["process_timed_out"] is timed_out
    assert row["diagnostic"] == stderr and row["infra_error"] is infra
    assert row["reason"] == ("lean_infra_error" if infra else "timeout")
    assert (result["reason"] == "lean_infra_error") is infra
    action = _rejected(infra_error=result["infra_error"], timed_out=timed_out)
    verdict = settlement.classify_action_receipt(action, query_specs=PRIMARY_SPECS)
    rules = settlement.ReceiptRuleClass
    assert verdict["halt_study"] is infra
    if infra:
        assert verdict["rule_class"] == rules.RULE_10_RESIDUAL_FAIL_CLOSED_HALT
        assert verdict["reasons"] == ["lean_infra_error"] and verdict["scored_utility"] is None
    else:
        assert verdict["rule_class"] == rules.RULE_5_MEASURED_TIMEOUT_COMPLETED


def test_v2_process_preserves_both_streams_after_authenticated_prefix():
    prefix = lean.v1._ABSENT + json.dumps({"nonce": "test", "absent_verified": []}) + "\n"
    stdout = "<stdin>:12:3: error: unsolved goals\n" + "⊢ True\n" * 1000
    stderr = prefix + "LLVM ERROR: out of memory"
    result = lean._RunResult(1, stdout, stderr, False, True)
    row = lean._process_evidence(result, "test")
    assert row["infra_error"] and row["stderr"] == stderr and row["stdout"] == stdout
    assert row["diagnostic"] == stdout + "\nLLVM ERROR: out of memory"
    clean = replace(result, stderr=prefix)
    assert not lean._process_evidence(clean, "test")["infra_error"]
    assert lean._process_evidence(clean, "other")["infra_error"]


def test_v2_process_missing_or_partial_specialization(v2_task, monkeypatch):
    env = lean._concrete_env(v2_task.witness_cut)
    prefix = lean.v1._ABSENT + json.dumps({"nonce": "test", "absent_verified": []}) + "\n"
    stdout = "<stdin>:12:3: error: unsolved goals\n"
    for stderr in ("", prefix):
        proc = lean._RunResult(1, stdout, stderr, False, True)
        monkeypatch.setattr(lean, "_run", lambda *a: proc)
        with pytest.raises(ValueError, match="Invalid Lean receipt") as caught:
            lean._launch(env, "", "test", 1)
        assert caught.value.process["stdout"] == stdout and caught.value.process["stderr"] == stderr
        assert not caught.value.process["infra_error"]
        proc = replace(proc, timed_out=True, stderr=stderr + "LLVM ERROR: out of memory")
        assert lean._launch(env, "", "test", 1).process["infra_error"]


def test_v2_regime_2_joint_admission():
    header, world = "import Mathlib.Data.Nat.Defs", "m3_seq:S001:synthetic"
    originals = ("orig_A", "orig_B", "orig_C")
    a, b = "m3_decl_S001_A", "m3_decl_S001_B"

    def admit(decl, excluded, *, prior_artifact=None, installed_artifacts=None):
        # A excludes zero, B excludes one. Each joint client needs both conclusions.
        t = lean.TelescopeV2((("x", "Nat"), ("y", "Nat")), ("x = y",), f"y ≠ {excluded}")
        refute = f"intro h\nexact h {excluded} {excluded} rfl rfl"
        ref, w = _refuted_cut(t, header, "", originals, world, decl, refute, carrier_count=0,
                              original_guard=f"x ≠ {excluded}")
        clients = []
        for i in (1, 2):
            goal = f"({i} : Nat) ≠ 0"
            args, finish = (f"{i} {i} rfl (by decide)",), "exact viaRepair"
            if prior_artifact:
                goal += f" ∧ ({i + 1} : Nat) ≠ 1"
                args += (f"{i + 1} {i + 1} rfl (by decide)",)
                finish = "exact And.intro viaRepair_A viaRepair_B"
            clients.append(_client(w.p, f"c_{'AB' if prior_artifact else 'A'}{i}", goal, args, finish))
        task = lean.M3AdmissionV2(
            w, t, world, decl, f"x ≠ {excluded}", "exact ⟨2, 2, rfl, by decide, trivial⟩",
            f"exact ⟨2, {excluded}, by decide, by decide⟩", (str(excluded),) * 2,
            (("2", "2"), ("3", "3"), ("4", "4")), ref, refute, tuple(clients),
            prior_artifact=prior_artifact)
        result = lean.verify_m3_v2_16op_admission(
            task, family_orig_names=originals, guard=task.original_guard,
            proof_body="intro x y h hx\nexact fun hy => hx (h.trans hy)",
            installed_artifacts=installed_artifacts)
        ops = result["operations"]
        assert result["ok"], (result["reason"], ops[-1])
        assert result["lean_ops"] == result["actual_lean_checks"] == len(ops) == 16
        assert result["cost"] == 1.80
        assert [op["op"] for op in ops] == list(range(1, 17))
        controls = (["L5.disabled_B", "L5.disabled_A"] if prior_artifact else
                    ["L5.disabled_removed", "L5.disabled_stub"])
        assert [op["layer"] for op in ops] == [
            "L2.boundary", "L2.inhabitance", "L1.separation", "L3", "L4.domain", "L4.negative",
            "L4.refutation", "L4.positive_1", "L4.positive_2", "L4.positive_3",
        ] + ["L5.live", *controls] * 2
        assert [op["role"] for op in ops] == ["P"] * 10 + ["L"] * 6
        return result, clients

    res_a, _ = admit(a, 0)
    res_b, clients = admit(b, 1, prior_artifact=res_a["replacement"],
                           installed_artifacts={a: res_a["installed_repair"]})
    cut = lean.v1.M3LiveCut("", (res_a["installed_repair"], res_b["installed_repair"]))
    env_digest_l = lean.m3_v2_env_digest("L", header, cut)
    ids = {a: res_a["replacement"].artifact_id, b: res_b["replacement"].artifact_id}
    for start, client in zip((10, 13), clients, strict=True):
        live, off_b, off_a = (op["receipt"] for op in res_b["operations"][start:start + 3])
        assert live["bound_artifact_ids"] == ids
        assert live["live_dependencies"] == (a, b)
        assert live["target_digest"] == client.expected_type_digest
        assert live["env_digest"] == env_digest_l != client.expected_cut_digest
        for control, token in ((off_b, "viaRepair_B"), (off_a, "viaRepair_A")):
            failed = control["receipt"]
            assert control["ok"] and control["reason"] == "site_verified"
            assert control["expected_site_tokens"] == (token,)
            assert not failed["ok"] and failed["target_verified"]
            assert failed["target_digest"] == live["target_digest"]
            assert control["env_digest"] == failed["env_digest"] == env_digest_l


@pytest.mark.parametrize("op,reason", [(1, "invalid_boundary_or_vacuous"), (2, "unproved_inhabitance")])
def test_v2_admission_rejects_changed_boundary_level_params(v2_task, monkeypatch, op, reason):
    audit = lean._audit
    calls = []

    def change_boundary(*args, **kwargs):
        row = audit(*args, **kwargs)
        calls.append(row)
        if len(calls) == op:
            assert kwargs["boundary"] and row["boundary_level_params"] == v2_task.witness_cut.p.level_params
            row["boundary_level_params"] = ("unexpected",)
        return row

    monkeypatch.setattr(lean, "_audit", change_boundary)
    result = _admit_v2(v2_task)
    assert not result["ok"] and result["reason"] == reason
    assert len(result["operations"]) == op


def test_v2_cross_environment_and_universe_controls(v2_task):
    task, w = v2_task, v2_task.witness_cut
    with pytest.raises(ValueError, match="Unauthenticated"):
        _admit_v2(replace(task, witness_cut=replace(w, env_digest=w.p.env_digest)))
    bad_client = replace(task.clients[0], expected_cut_digest=w.p.env_digest)
    with pytest.raises(ValueError, match="L base cut"):
        _admit_v2(replace(task, clients=(bad_client, task.clients[1])))
    with pytest.raises(ValueError, match="L base cut"):
        original = replace(task.clients[0], name=w.p.originals[0])
        _admit_v2(replace(task, clients=(original, task.clients[1])))
    with pytest.raises(ValueError, match="origin"):
        _admit_v2(task, mode=lean.REAL_V2, fixture_origin=lean.REAL_ORIGIN,
                  allow_production_imports=True)
    expired = _admit_v2(task, remaining_budget_sec=lambda: 0.0)
    assert not expired["ok"] and expired["actual_lean_checks"] == 0 and expired["lean_ops"] == 16
    if not task.inhabit_in_w:
        # Lean can prove the level-zero claim. This still cannot replace the full challenge.
        refute = "intro h\nexact @h Nat inferInstance 0 0 rfl rfl"
        ok, special, info = lean.kernel.verify_whole_refutation(
            w.p.header, w.p.target_type, refute, decl_name=task.decl_name, world_id=task.world_id,
            decl_version="deleted-v0", mode=lean.LevelScope.SPECIALIZED_ZERO)
        assert ok and special.target_digest == w.p.expected_type_digest, info
        with pytest.raises(ValueError, match="Full-scope"):
            _admit_v2(replace(task, refutation=special, refutation_proof=refute))
        failed = _admit_v2(replace(task, refutation_proof=refute))
        assert not failed["ok"] and failed["operations"][-1]["op"] == 7
        assert failed["operations"][-1]["role"] == "P" and failed["reason"] == "refutation_mismatch"


def _public_guards():
    guards = ("x = default", "x ≠ default", "x = y", "x = x", "y = default",
              "default = x", "y = y", "default = y")
    return {f"choice_{i}": g for i, g in enumerate(guards, 1)}


@pytest.fixture(scope="module")
def public_task(v2_task):
    public = lean.public_carrier_v2(v2_task.witness_cut)
    assert lean.verify_public_enum_goals_v2(public, v2_task.telescope, ("0", "0"), _public_guards())
    return v2_task, public


def _public_search(public_task, **kw):
    task, public = public_task
    return lean.run_nollm_enum_v2_public_search(
        public, task.telescope, ("0", "0"), _public_guards(), (1,) * 8, **kw)


def test_v2_biconditional_conclusion_is_grouped_in_the_actual_kernel_goal(monkeypatch):
    t = lean.TelescopeV2((("x", "Nat"), ("y", "Nat")), ("x = y",), "True ↔ y = 0")
    header = "import Mathlib.Data.Nat.Defs"
    assert t.deleted_target == "∀ (x : Nat) (y : Nat), (x = y) → (True ↔ y = 0)"
    p = _certify_public_p(header, "", t.deleted_target)
    w = lean.verify_w_environment_isolation(p, carrier_count=0, family_forbidden_modules=_CUT_FORBIDDEN)
    public = lean.public_carrier_v2(w)
    args = public, t, ("1", "1"), dict(_public_guards(), choice_1="x = 0")
    assert lean.verify_public_enum_goals_v2(*args)
    grouped = "∀ (x : Nat) (y : Nat), (x = y) → (x = 0) → (True ↔ y = 0)"
    ungrouped = "∀ (x : Nat) (y : Nat), (x = y) → (x = 0) → True ↔ y = 0"
    expected = lean.target_digest_v2(header, "", grouped, family_orig_names=p.originals)
    assert expected != lean.target_digest_v2(header, "", ungrouped, family_orig_names=p.originals)
    proof = lean._positive(lean._proof_env(p), grouped,
                           "intro x y h hx\nexact iff_of_true trivial (h.symm.trans hx)", 25)
    assert proof["ok"] and proof["target_digest"] == expected
    point = ("((1 : Nat) = 1 → (1 : Nat) = 0 → (True ↔ (1 : Nat) = 0)) ∧ "
             "¬ (((1 : Nat) = 1 → (1 : Nat) = 0 → True) ↔ (1 : Nat) = 0)")
    assert lean._positive(lean._proof_env(p), point, "decide +kernel", 25)["ok"]
    probe, checks = lean._positive, []

    def capture(env, goal, *args, **kwargs):
        receipt = probe(env, goal, *args, **kwargs)
        checks.append((goal, receipt))
        return receipt

    monkeypatch.setattr(lean, "_positive", capture)
    lean.run_nollm_enum_v2_public_search(*args, (1,) * 8, remaining_budget_sec=lambda: 20 if len(checks) < 2 else 0)
    assert len(checks) == 2 and checks[1][0] == grouped
    row = checks[1][1]
    assert row["target_digest"] == row["conclusion_digest"] == expected


@pytest.mark.parametrize("changed", [False, True])
def test_v2_public_w3_guard_boundary_preflight_and_direct_search(changed):
    extra = ("noncomputable instance (priority := high) prefer [Field Rat] : Inhabited Nat := ⟨3⟩"
             if changed else "")
    task = _v2_task(True, extra_prelude=extra)
    w, t = task.witness_cut, task.telescope
    assert w.tier == "W3_RAT_FIELD"
    public = lean.public_carrier_v2(w)
    assert public.p.mutation is None
    menu = dict(_public_guards(), choice_1="(default : Nat) = 3")
    args = t, ("0", "0"), menu
    if changed:
        with pytest.raises(ValueError, match="Public W guard boundary mismatch"):
            lean.verify_public_enum_goals_v2(public, *args)
        with pytest.raises(ValueError, match="Public W guard boundary mismatch"):
            lean.run_nollm_enum_v2_public_search(lean.public_carrier_v2(w), *args, (1,) * 8)
        # The same overload shift must also be detected if only the full D uses it.
        p = w.p
        full = t.prefix + "((default : Nat) = 3) → (y ≠ default)"
        digest = lean.target_digest_v2(p.header, p.prelude_decls, full, family_orig_names=p.originals)
        bound = lean.verify_p_cut_target_roundtrip(
            p.header, p.prelude_decls, t.deleted_target, p.expected_type_digest,
            family_orig_names=p.originals, expected_env_digest=p.env_digest, telescope=t,
            full_target_type=full, expected_full_type_digest=digest, deleted_hyp_index=1,
            original_guard=menu["choice_1"])
        with pytest.raises(ValueError, match="W full target mismatch"):
            lean.verify_w_environment_isolation(bound, carrier_count=1, family_forbidden_modules=w.forbidden_modules)
    else:
        assert lean.verify_public_enum_goals_v2(public, *args)
        result = lean.run_nollm_enum_v2_public_search(lean.public_carrier_v2(w), *args, (1,) * 8)
        assert [launch["branch"] for launch in result["launches"][:2]] == ["preflight", "preflight"]
        assert result["physical_lean_launches"] <= 20
        # In P the atom is false. The CEX cannot prune it and the universal implication holds.
        assert result["probes"]["choice_1"] == "VIABLE" and result["choice_id"] is not None


def test_v2_public_preflight_without_tactics(v2_task, monkeypatch):
    public = lean.public_carrier_v2(v2_task.witness_cut)
    args = public, v2_task.telescope, ("0", "0")
    run = lean._run
    sources = []

    def capture(src, seconds):
        sources.append(src)
        return run(src, seconds)

    monkeypatch.setattr(lean, "_run", capture)
    assert lean.verify_public_enum_goals_v2(*args, _public_guards())
    assert len(sources) == 2
    for key in _public_guards():
        boundary = f"#bprrCheckBoundary M14Tagged_{key} M14Prefix_{key} M14Conclusion_{key}"
        assert all(boundary in src for src in sources)
    assert all("M3FullOriginal" not in src and "M3ReinsertedFull" not in src for src in sources)
    assert all(src.count("#bprrM3CheckIsProp") == 8 and "#bprrM3Prove" not in src
               for src in sources)
    for malformed in ("Nat", "by trivial", "unknownPublicGuard"):
        bad = dict(_public_guards(), choice_1=malformed)
        with pytest.raises(ValueError):
            lean.run_nollm_enum_v2_public_search(*args, bad, (1,) * 8)
    with pytest.raises(ValueError, match="Unauthenticated"):
        lean.run_nollm_enum_v2_public_search(
            v2_task.witness_cut, *args[1:], _public_guards(), (1,) * 8)


def test_v2_real_public_search(public_task, monkeypatch):
    task, _ = public_task
    sources = []
    run = lean._run

    def capture(src, seconds):
        sources.append(src)
        return run(src, seconds)

    monkeypatch.setattr(lean, "_run", capture)
    result = _public_search(public_task)
    assert result["choice_id"] == "choice_2"
    assert result["probes"]["choice_1"] == "PRUNED_PUBLIC_CEX"
    assert result["probes"]["choice_2"] == "VIABLE"
    assert result["physical_lean_launches"] == len(sources) == 9
    assert result["logical_public_ops_used"] == 8
    assert result["proof_body"] == lean.v1.build_t_enum_tactic(dict(task.witness_cut.p.capabilities))
    calls = result["launches"]
    assert [r["op"] for r in calls] == [1, 2, 2, 3, 4, 5, 6, 7, 8]
    assert all(0 < r["timeout_sec"] <= 10 for r in calls)
    assert calls[2]["timeout_sec"] < calls[1]["timeout_sec"]
    for src, call in zip(sources, calls, strict=True):
        assert task.inhabit_tactics not in src and task.refutation_proof not in src
        assert "InsertStoredTerm" not in src and "V2CheckTermAxioms" not in src
        assert "m3_decl_" not in src and "M14Certificate" not in src
        assert not any(d in src for d in task.witness_cut.instance_digests)
        if call["branch"] == "universal":
            assert call["role"] == "P" and "M3Instance" not in src and "M3At" not in src
            assert "import Mathlib.Algebra.Order.Field.Rat" not in src
        elif task.inhabit_in_w:
            assert call["role"] == "W_pub" and "import Mathlib.Algebra.Order.Field.Rat" in src
            assert "#bprrM3V2Carrier" in src
            assert "#bprrCheckBoundary M14Tagged M14Prefix M14Conclusion" in src
            assert "M3FullOriginal" not in src and "M3ReinsertedFull" not in src

    if task.inhabit_in_w:
        # Alter just the W_pub elaboration after preflight. The first runtime
        # boundary must still be compared with the cached P commitment.
        def drift(src, seconds):
            return run(src.replace("(x = default)", "(y = default)"), seconds)

        monkeypatch.setattr(lean, "_run", drift)
        with pytest.raises(ValueError, match="Public W guard boundary mismatch"):
            _public_search(public_task)


def test_v2_search_budgets_and_clean_failure(public_task, monkeypatch):
    now, calls = [0.0], []
    monkeypatch.setattr(lean, "monotonic", lambda: now[0])

    def fake_launch(env, goal, body, seconds, **kw):
        calls.append((env.role, goal, seconds))
        assert 0 < seconds <= 10.0
        now[0] += min(seconds, 3.0)
        if kw["extra"]:
            return dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                        proof_start_line=4, exit_code=1, diagnostic="<stdin>:4:2: error: unsolved goals\n")
        return dict(ok=True, timed_out=False, is_prop=True)

    monkeypatch.setattr(lean, "_positive", fake_launch)
    all_viable = _public_search(public_task, remaining_budget_sec=1000)
    assert all_viable["logical_public_ops_used"] == 12
    assert all_viable["physical_lean_launches"] == 20
    assert [s for _, _, s in calls[:16]] == [10.0, 7.0] * 8
    assert all(r["role"] == "P" and r["branch"] == "implication"
               for r in all_viable["launches"][16:])
    calls.clear()
    small = _public_search(public_task, remaining_budget_sec=4.5)
    assert [s for _, _, s in calls] == [4.5, 1.5]
    # The universal proof returned successfully at the exact deadline.
    assert small["logical_public_ops_used"] == 1 and small["choice_id"] == "choice_1"
    assert _public_search(public_task, remaining_budget_sec=0)["physical_lean_launches"] == 0
    for invalid in (float("inf"), lambda: float("nan")):
        with pytest.raises(ValueError, match="Invalid public action budget"):
            _public_search(public_task, remaining_budget_sec=invalid)
    with monkeypatch.context() as delayed:
        # Even with a longer action clock, setup time is part of the 120 seconds.
        setup = lean._allowlist

        def delayed_setup(path):
            now[0] += 109.0
            return setup(path)

        delayed.setattr(lean, "_allowlist", delayed_setup)
        start = now[0]
        calls.clear()
        capped = _public_search(public_task, remaining_budget_sec=999.0)
        assert capped["logical_public_ops_used"] == 2 and now[0] - start == 120.0
        assert [s for _, _, s in calls] == [10.0, 7.0, 5.0, 2.0]

    def exhaust(env, goal, body, seconds, **kw):
        now[0] += seconds
        return dict(ok=False, timed_out=True, reason="timeout")

    monkeypatch.setattr(lean, "_positive", exhaust)
    exhausted = _public_search(public_task)
    assert exhausted["physical_lean_launches"] == 8
    assert set(exhausted["probes"].values()) == {"TIMEOUT"}
    monkeypatch.setattr(lean, "_positive", lambda *a, **kw: dict(
        ok=False, timed_out=True, reason="lean_infra_error", infra_error=True))
    with pytest.raises(RuntimeError, match="infrastructure"):
        _public_search(public_task)


@pytest.mark.parametrize("setup,budget,elapsed,prune,expected", [
    (0, 10, 10, False, "VIABLE"),
    (0, 10, 10.125, False, "TIMEOUT"),
    (0, None, 10.125, False, "TIMEOUT"),
    (0, 600, 10.125, False, "TIMEOUT"),
    (110, 600, 10.125, False, "TIMEOUT"),
    (0, 10, 10.125, True, "TIMEOUT"),
], ids=["at-limit", "late-action", "late-live", "late-logical", "late-global", "late-prune"])
def test_v2_public_post_receipt_deadline(public_task, monkeypatch, setup, budget, elapsed, prune, expected):
    now = [0.0]

    def prepare(*_):
        now[0] += setup

    def probe(env, goal, body, seconds, **kw):
        if now[0] >= setup + elapsed:
            now[0] += seconds
            return dict(ok=False, timed_out=True, reason="timeout")
        if kw["extra"] and not prune:
            now[0] += 3.0
            return dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                        proof_start_line=4, exit_code=1, diagnostic="<stdin>:4:2: error: unsolved goals\n")
        now[0] += elapsed if prune else elapsed - 3.0
        return dict(ok=True, timed_out=False, is_prop=True)

    monkeypatch.setattr(lean, "_allowlist", prepare)
    monkeypatch.setattr(lean, "monotonic", lambda: now[0])
    monkeypatch.setattr(lean, "_positive", probe)
    result = _public_search(public_task, remaining_budget_sec=budget if budget is not None else lambda: 10 - now[0])
    assert result["probes"]["choice_1"] == expected
    assert result["choice_id"] == ("choice_1" if expected == "VIABLE" else None)
    assert result["enum_pub_cex_pruned_count"] == 0
    assert len([r for r in result["launches"] if r["op"] == 1]) == (1 if prune else 2)


def test_v2_public_late_implication_cannot_change_choice(public_task, monkeypatch):
    now, count = [0.0], [0]

    def probe(env, goal, body, seconds, **kw):
        count[0] += 1
        if kw["extra"]:
            return dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                        proof_start_line=4, exit_code=1, diagnostic="<stdin>:4:2: error: unsolved goals\n")
        if count[0] > 16:
            now[0] += seconds + .125
        return dict(ok=True, timed_out=False, is_prop=True)

    monkeypatch.setattr(lean, "monotonic", lambda: now[0])
    monkeypatch.setattr(lean, "_positive", probe)
    result = _public_search(public_task)
    assert result["choice_id"] == "choice_1" and result["physical_lean_launches"] == 20
    assert [r["implied"] for r in result["implication_checks"]] == [None] * 4


def test_v2_public_callable_clock_charges_setup_once(public_task, monkeypatch):
    now = [0.0]
    setup = lean._allowlist

    def delayed_setup(path):
        now[0] += 3.0
        return setup(path)

    def exhaust(env, goal, body, seconds, **kw):
        now[0] += seconds
        return dict(ok=False, timed_out=True, reason="timeout")

    monkeypatch.setattr(lean, "monotonic", lambda: now[0])
    monkeypatch.setattr(lean, "_allowlist", delayed_setup)
    monkeypatch.setattr(lean, "_positive", exhaust)
    result = _public_search(public_task, remaining_budget_sec=lambda: 5.0 - now[0])
    assert [row["timeout_sec"] for row in result["launches"]] == [2.0]
    assert result["logical_public_ops_used"] == result["physical_lean_launches"] == 1
    assert result["probes"]["choice_1"] == "TIMEOUT" and now[0] == 5.0


@pytest.mark.parametrize("phase", ["_start", "_compile"])
def test_v2_public_prelaunch_timeout_does_not_count_as_spawn(public_task, monkeypatch, phase):
    now = [0.0]
    prepare = getattr(lean, phase)

    def delayed(*args):
        now[0] += 2.0
        return prepare(*args)

    def unexpected_spawn(*args, **kwargs):
        pytest.fail("Lean launched after timeout")

    monkeypatch.setattr(lean, "monotonic", lambda: now[0])
    monkeypatch.setattr(lean, phase, delayed)
    monkeypatch.setattr(lean.kernel, "_sandbox", unexpected_spawn)
    result = _public_search(public_task, remaining_budget_sec=1.0)
    assert result["logical_public_ops_used"] == 1 and result["probes"]["choice_1"] == "TIMEOUT"
    assert result["physical_lean_launches"] == 0 and result["launches"] == []


@pytest.mark.parametrize("elapsed,message", [
    (1.0, "unknown tactic"), (1.125, "unknown tactic"), (1.125, "unknown constant 'bad'"),
    (1.125, "application type mismatch"), (1.125, "unexpected identifier"), (1.125, "BPRR_INVALID"),
])
def test_v2_public_elaboration_failure_at_deadline_is_fatal(public_task, monkeypatch, elapsed, message):
    now = [0.0]

    def unknown_tactic(env, goal, body, seconds, **kw):
        now[0] += elapsed
        return dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                    proof_start_line=4, exit_code=1, diagnostic=f"<stdin>:4:2: error: {message}\n")

    monkeypatch.setattr(lean, "monotonic", lambda: now[0])
    monkeypatch.setattr(lean, "_positive", unknown_tactic)
    with pytest.raises(ValueError, match="Public goal or tactic failed to elaborate"):
        _public_search(public_task, remaining_budget_sec=1.0)
    assert now[0] == elapsed


@pytest.mark.parametrize("key,bad", [
    ("M14_ALLOW_LIVE_LLM", "1"), ("AUTHORIZED_LIVE_DISPATCHES", "1"),
    ("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "1"), ("PYTHONDONTWRITEBYTECODE", "0"),
])
def test_v2_offline_guard(key, bad, monkeypatch):
    monkeypatch.setenv(key, bad)
    for fn in (solver.m2_count_vectors_v2, lean.load_w_allowlist_v2):
        with pytest.raises(lean.LiveDispatchDisabledError):
            fn()


_PREREGISTRATION = "docs/architecture/M14_M3_PREREGISTRATION_V2.md"
_COMPANIONS = {
    "docs/architecture/M14_M3_V2_W_ALLOWLIST.json",
    "src/hegel_machine/cognition/lean/BprrM3V2.lean",
    "src/hegel_machine/cognition/m14_m3_v2_lean.py",
    "src/hegel_machine/cognition/m14_m3_v2_solver.py",
    "tests/test_m14_m3_v2_protocol_and_gate_a.py",
}


def test_v2_preregistration_companion_pins_and_import_closures():
    root = Path(__file__).resolve().parents[1]
    doc = (root / _PREREGISTRATION).read_text(encoding="utf-8")
    for path in _COMPANIONS:
        digest = sha256((root / path).read_bytes()).hexdigest()
        assert f"`Hegel Machine/{path}`: `{digest}`" in doc
    for tier in lean.load_w_allowlist_v2()["tiers"]:
        line, = [s for s in doc.splitlines() if s.startswith(f"| `{tier['name']}` |")]
        assert f"`{tier['closure_sha256']}`" in line


def test_zero_protected_modifications_and_only_additive_v2_files():
    root = Path(__file__).resolve().parents[2]
    base = "4485e160fe7bc7f428afaeb28eeb3f728fa6dd63"
    additions = _COMPANIONS | {_PREREGISTRATION}
    diff = subprocess.check_output(
        ["git", "diff", "--name-status", "--no-renames", base], cwd=root, timeout=10, text=True)
    assert set(diff.splitlines()) == {"A\tHegel Machine/" + path for path in additions}
    assert sha256(lean.W_ALLOWLIST_PATH.read_bytes()).hexdigest() == (
        "e31f44f7b735388a8377b4423de6751f0d08a68ca63a4525a12b9f1e0e9e754e")
    assert subprocess.check_output(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=a", base], cwd=root, timeout=10) == b""


def _disjoint_primary_records():
    a, b = _v2_record("a"), _v2_record("b")
    b["kappa_regime"] = "HD_EASIER"
    modules = lean.v1.GATE_A_MODULES
    move = {module: modules[modules.index(module) + 11] for module in b["footprint"]}
    b["footprint"] = sorted(move.values())
    for focal in b["config_key"][2]:
        focal[1] = move[focal[1]]
    for pair in b["config_key"][3]:
        for client in pair:
            client[0] = move[client[0]]
    return a, b


def test_v2_bound_cross_family_ancestry_survives_graph_mutation():
    a, b = _disjoint_primary_records()
    edges = _frame_edges(a, b)
    edges["aF0"].add("bF0")
    maps = _frame_maps(edges)
    graph = {d: list(row) for d, row in maps["ancestors_map"].items()}
    left, right = _validate_synthetic_frame(a, b, direct_deps_map=edges, ancestors_map=graph)
    assert left["footprint"].isdisjoint(right["footprint"])
    assert solver.configs_conflict_v2(left, right, graph)
    for cfg in (left, right):
        assert cfg["ancestors_by_decl"].keys() == cfg["decls"]
        assert all(type(row) is frozenset for row in cfg["ancestors_by_decl"].values())
        assert type(cfg["ancestors"]) is frozenset
        assert cfg["ancestors"] == frozenset().union(*(graph[d] for d in cfg["decls"]))
        with pytest.raises(TypeError):
            cfg["ancestors_by_decl"][next(iter(cfg["decls"]))] = frozenset()
    for row in graph.values():
        row.clear()
    edges.clear()
    assert left["ancestors_by_decl"]["aF0"] == {"bF0"}
    assert solver.configs_conflict_v2(right, left)
    assert solver.configs_conflict_v2(left, right, graph)
    assert solver.configs_conflict_v2(left, right, {})
    outsider = _packing_config("outside")
    assert not solver.configs_conflict_v2(left, outsider, {})
    assert solver.configs_conflict_v2(left, outsider, {"aF0": ("outside",)})
    _assert_cross_family_infeasible(left, right)


def _assert_cross_family_infeasible(left, right):
    q, maps, active, domains, _ = _fixed_roster()
    for slot, cfg in zip(("S1:prim:01", "S1:prim:02"), (left, right), strict=True):
        active[slot], domains[slot] = cfg, [cfg]
    assert not solver.verify_completion_v2(*maps, active, (), _packing_conflict,
                                           strata_quotas=q, candidates_by_slot=domains)
    for method in ("bruteforce", "cpsat", "highs"):
        result = solver.global_feasible_v2(
            *maps, {}, (), tuple(active), domains, _packing_conflict, solver=method, strata_quotas=q)
        assert result.status == "INFEASIBLE"
    for project in _PACKING_SOLVERS:
        assert project(active.values(), _packing_conflict, strata_quotas=q).status == "INFEASIBLE"


def test_v2_mixed_paths_across_missing_direct_row():
    a, b = _disjoint_primary_records()
    edges = _frame_edges(a, b)
    edges["aC3"].add("u")
    edges.update(u={"v"}, v={"bF0"})
    maps = _frame_maps(edges)
    _assert_cross_family_infeasible(*_validate_synthetic_frame(a, b, **maps))
    del edges["u"]
    _assert_cross_family_infeasible(*_validate_synthetic_frame(a, b, **maps))
    for name in ("aC3", "u"):
        maps["ancestors_map"][name] -= {"bF0"}
    with pytest.raises(ValueError, match="Transitive dependency absent from ancestry"):
        _validate_synthetic_frame(a, b, **maps)

    row = _v2_record(regime="2")
    edges = _frame_edges(row)
    edges["aC3"].add("u")
    edges["u"] = {"aC5"}
    maps = _frame_maps(edges)
    del edges["u"]
    for name in ("aC3", "u"):
        maps["ancestors_map"][name] -= {"aF1"}
    with pytest.raises(ValueError, match="Transitive dependency absent from ancestry"):
        _validate_synthetic_frame(row, **maps)


def test_v2_mixed_cycles_and_excess_ancestry_in_complete_graph():
    for direct in ({}, {"v": {"u"}}):
        ancestors = {"u": {"v"}} if direct else {"u": {"v"}, "v": {"u"}}
        with pytest.raises(ValueError, match="Dependency cycle detected"):
            solver._check_transitivity(ancestors, direct)
    # An unreported intermediate can explain extra ancestry only in an open graph.
    ancestors = {"u": {"v", "leaf"}}
    direct = {"u": {"v"}, "leaf": set()}
    solver._check_transitivity(ancestors, direct)
    direct["v"] = set()
    with pytest.raises(ValueError, match="Ancestry disagrees with complete direct graph"):
        solver._check_transitivity(ancestors, direct)


def test_v2_all_four_node_dependency_graphs_and_omissions():
    nodes = "abcd"
    edges = [(x, y) for x in nodes for y in nodes if x != y]
    dags = cycles = omissions = 0
    for bits in product((False, True), repeat=len(edges)):
        direct = {name: set() for name in nodes}
        for (x, y), present in zip(edges, bits, strict=True):
            if present:
                direct[x].add(y)
        # Independent Warshall closure, retaining self-reachability for cycle detection.
        reach = {name: deps.copy() for name, deps in direct.items()}
        for mid in nodes:
            for deps in reach.values():
                if mid in deps:
                    deps.update(reach[mid])
        if any(name in reach[name] for name in nodes):
            with pytest.raises(ValueError, match="Dependency cycle detected"):
                solver._check_transitivity({}, direct)
            cycles += 1
            continue
        solver._check_transitivity(reach, direct)
        dags += 1
        for name, deps in reach.items():
            for dep in deps:
                with pytest.raises(ValueError, match="Transitive dependency"):
                    solver._check_transitivity({**reach, name: deps - {dep}}, direct)
                omissions += 1
    assert (dags, cycles, omissions) == (543, 3553, 2484)


def test_v2_long_chain_and_cycle_are_iterative():
    nodes = [str(i) for i in range(2501)]
    direct = {x: {y} for x, y in zip(nodes[:-1], nodes[1:], strict=True)}
    direct[nodes[-1]] = set()
    ancestors = {nodes[0]: set(nodes[1:])}
    solver._check_transitivity(ancestors, direct)
    direct[nodes[-1]].add(nodes[0])
    with pytest.raises(ValueError, match="Dependency cycle detected"):
        solver._check_transitivity(ancestors, direct)


@pytest.mark.parametrize("key", ["direct_deps_map", "ancestors_map"])
def test_v2_graph_rejects_invalid_members_even_on_non_role_rows(key):
    record = _v2_record()
    edges = _frame_edges(record)
    edges["aF0"].add("unselected")
    edges["unselected"] = {"leaf"}
    maps = _frame_maps(edges)
    row, = _validate_synthetic_frame(record, **maps)
    assert {"unselected", "leaf"} <= row["ancestors"]
    for name in ("aF0", "unselected"):
        for bad in (None, "", "  ", 0, True, [], b"leaf"):
            broken = {**maps, key: {**maps[key], name: [*maps[key][name], bad]}}
            with pytest.raises(ValueError, match="nonempty declaration name"):
                _validate_synthetic_frame(record, **broken)
    broken = {**maps, key: {**maps[key], "unselected": iter(("leaf",))}}
    with pytest.raises(ValueError, match="Reusable dependency collection required"):
        _validate_synthetic_frame(record, **broken)


def test_v2_conflict_validates_external_edges_even_when_conflict_already_known():
    a, b = _packing_config("a"), _packing_config("b")
    a["ancestors"] = frozenset({"b"})
    for bad in (iter(()), [None], [""], ["  "], [1]):
        with pytest.raises(ValueError):
            solver.configs_conflict_v2(a, b, {"client.b": bad})


def test_v2_graph_checks_transitivity_through_known_roles_and_intermediates():
    record = _v2_record(regime="2")
    edges = _frame_edges(record)
    edges["aC3"].add("aC5")
    maps = _frame_maps(edges)
    with pytest.raises(ValueError, match="sibling ancestry"):
        _validate_synthetic_frame(record, **maps)
    maps["ancestors_map"]["aC3"] -= {"aF1"}
    with pytest.raises(ValueError, match="Transitive dependency"):
        _validate_synthetic_frame(record, **maps)
    for missing in ("direct_deps_map", "ancestors_map"):
        edges = _frame_edges(record)
        edges["aC3"].add("middle")
        edges["middle"] = {"aF1"}
        maps = _frame_maps(edges)
        del maps[missing]["middle"]
        maps["ancestors_map"]["aC3"] -= {"aF1"}
        with pytest.raises(ValueError, match="Transitive dependency"):
            _validate_synthetic_frame(record, **maps)


def test_v2_graph_checks_multi_hop_direct_edges_with_missing_ancestry():
    a, b = _v2_record("a"), _v2_record("b")
    edges = _frame_edges(a, b)
    edges["aC3"].add("u")
    edges.update(u={"v"}, v={"bF0"})
    maps = _frame_maps(edges)
    del maps["ancestors_map"]["u"]
    _validate_synthetic_frame(a, b, **maps)
    maps["ancestors_map"]["aC3"] -= {"bF0"}
    with pytest.raises(ValueError, match="Transitive dependency absent from ancestry"):
        _validate_synthetic_frame(a, b, **maps)
    maps["ancestors_map"]["aC3"] |= {"bF0"}
    edges["v"].add("aC3")
    with pytest.raises(ValueError, match="Dependency cycle detected"):
        _validate_synthetic_frame(a, b, **maps)


@pytest.mark.parametrize("method", ["bruteforce", "cpsat", "highs"])
def test_v2_consecutive_reserves_revalidate_history_before_new_loss(method):
    records = []
    for i, (name, tag) in enumerate(zip("abcde", ("1a", "1a", "3b", "3b", "4b"), strict=True)):
        row = _v2_record(name, tag)
        module = lean.v1.GATE_A_MODULES[i]
        row["footprint"] = [module]
        for focal in row["config_key"][2]:
            focal[1] = module
        for pair in row["config_key"][3]:
            for client in pair:
                client[0] = module
        records.append(row)
    # Decode the same frame bytes with and without the only cross-family edge.
    stale = _validate_synthetic_frame(*records)[0]
    edges = _frame_edges(*records)
    edges["aC3"].add("dF0")
    a, b, c, d, e = _validate_synthetic_frame(*records, **_frame_maps(edges))
    assert a["config_key"] == stale["config_key"]
    assert solver.configs_conflict_v2(a, d) and not solver.configs_conflict_v2(stale, d)
    q = dict(strata=("S1",), primary=0, min_harder=0, min_easier=0, seq_per_stratum=3,
             total_m2=0, m3_counts={"3b": 1}, m4_counts={"4b": 1})
    maps = ({"S1": 0}, {"S1": "3b"}, {"S1": "4b"})
    slots = solver.slot_regime_requirements_v2(*maps, q)
    x, y, z = slots
    active, domains = {x: a, y: c, z: e}, {x: [a, b], y: [c, d], z: [e]}
    metadata = {s: dict(gen=0, regime_tag=tag, ordinal=i) for s, (tag, i) in slots.items()}
    rng, prior = sampler.M3PRNG(bytes(32)), []

    def lose(slot, **kwargs):
        return solver.replace_disqualified_slots_v2(
            rng, *maps, active, prior, {slot: "RES_BUILD_ENV_FAIL"}, domains,
            solver.configs_conflict_v2, metadata, solver=method, strata_quotas=q, **kwargs)

    def verify(**kwargs):
        return solver.verify_completion_v2(
            *maps, active, prior, solver.configs_conflict_v2, candidates_by_slot=domains,
            strata_quotas=q, **kwargs)

    lose(x)
    assert active[x] == b and metadata[x]["gen"] == 1 and prior == [a] and verify()
    before = active.copy(), deepcopy(metadata), rng.counter("reserve_draw_v2:S1")
    for bad in (stale, dict(a, ancestors_by_decl=stale["ancestors_by_decl"]),
                dict(a, norm_stmts=frozenset({"stale"}))):
        prior[:] = [bad]
        assert not verify()
        for timeout in (0, 30):
            with pytest.raises(ValueError, match="stale historical exclusion"):
                lose(y, timeout_sec=timeout)
            assert prior == [bad] and (active, metadata, rng.counter("reserve_draw_v2:S1")) == before

    # A filtered domain no longer contains the old row. Use the retained catalog.
    domains[x] = [b]
    prior[:] = [stale]
    assert not verify(authoritative_catalog=[a])
    with pytest.raises(ValueError, match="stale historical exclusion"):
        lose(y, authoritative_catalog=iter([a]))
    assert prior == [stale] and (active, metadata, rng.counter("reserve_draw_v2:S1")) == before
    prior[:] = [a]
    assert not verify(authoritative_catalog=[])
    assert verify(authoritative_catalog=[a])
    domains[x] = [a, b]
    with pytest.raises(solver.ExclusionError, match="EXC_RESERVE_EXHAUSTED"):
        lose(y)
    assert prior == [a, c] and (active, metadata, rng.counter("reserve_draw_v2:S1")) == before


@pytest.mark.parametrize("case", ["pools", "history", "authority", "stale", "missing_key", "non_row"])
def test_v2_catalog_and_history_consistency_across_solver_entrypoints(case):
    q, maps, active, domains, metadata = _fixed_roster()
    first, second, *_ = active
    original = _packing_config("old", tag="1a")
    stale = dict(original, footprint=frozenset({"different"}))
    prior, options = [original], {}
    if case != "history":
        domains[first].append(original)
    if case == "pools":
        domains[second].append(stale)
    elif case == "history":
        prior.append(stale)
    elif case == "authority":
        options["authoritative_catalog"] = [stale]
    else:
        prior[:] = [{"stale": stale, "missing_key": {}, "non_row": None}[case]]
    before = deepcopy((active, metadata, prior))
    rng = sampler.M3PRNG(bytes(32))
    assert not solver.verify_completion_v2(
        *maps, active, iter(prior), _packing_conflict, strata_quotas=q, candidates_by_slot=domains, **options)
    with pytest.raises(ValueError):
        solver.global_feasible_v2(*maps, {}, prior, tuple(active), domains, _packing_conflict,
                                  strata_quotas=q, **options)
    with pytest.raises(ValueError):
        solver.two_stage_draw_slot_v2(
            rng, "reserve_draw_v2:S1", first, *maps, {}, prior, tuple(active), domains,
            _packing_conflict, strata_quotas=q, **options)
    with pytest.raises(ValueError):
        solver.replace_disqualified_slots_v2(
            rng, *maps, active, prior, {first: "RES_BUILD_ENV_FAIL"}, domains,
            _packing_conflict, metadata, strata_quotas=q, **options)
    assert (active, metadata, prior) == before and rng.counter("reserve_draw_v2:S1") == 0
    if case != "authority":
        for project in _PACKING_SOLVERS:
            with pytest.raises(ValueError):
                project(chain.from_iterable(domains.values()), _packing_conflict,
                        disqualified_exclusions=iter(prior), strata_quotas=q)


@pytest.mark.parametrize("error", ["same_key", "other_key", "retained", "missing_catalog", "floor"])
def test_v2_stale_pre_loss_roster_rejected_before_deadline_or_exclusion(error):
    q, maps, active, domains, metadata = _fixed_roster()
    lost = "S1:seq:1"
    original = domains[lost][0]
    domains[lost].append(dict(_packing_config("replacement", tag="1a"), norm_stmts=original["norm_stmts"]))
    if error == "missing_catalog":
        del domains["S1:seq:2"]
    elif error == "floor":
        active["S2:prim:02"]["kappa_regime"] = "HD_HARDER"  # Catalog agrees, floor fails.
    else:
        stale = "S1:seq:2" if error == "retained" else lost
        active[stale] = dict(active[stale], norm_stmts=frozenset({"other-digest"}))
        if error == "other_key":
            active[stale]["config_key"] = "invented"
    excluded = []
    before = deepcopy((active, metadata, excluded))
    for timeout in (0, 30):
        with pytest.raises(ValueError, match="Invalid or stale pre-loss roster"):
            solver.replace_disqualified_slots_v2(
                sampler.M3PRNG(bytes(32)), *maps, active, excluded, {lost: "RES_BUILD_ENV_FAIL"},
                domains, _packing_conflict, metadata, strata_quotas=q, timeout_sec=timeout)
        assert (active, metadata, excluded) == before


@pytest.mark.parametrize("timeout", [0, 30])
def test_v2_reserve_records_authoritative_loss_before_draw_budget(timeout):
    q, maps, active, domains, metadata = _fixed_roster()
    lost = "S1:seq:1"
    original = domains[lost][0]
    active[lost] = dict(original)
    conflicting = dict(_packing_config("bridge", tag="1a"), norm_stmts=original["norm_stmts"])
    reserve = _packing_config("reserve", tag="1a")
    domains[lost].extend([conflicting, reserve])
    before = deepcopy((active, metadata))
    excluded = []

    def replace_slot():
        return solver.replace_disqualified_slots_v2(
            sampler.M3PRNG(bytes(32)), *maps, active, excluded, {lost: "RES_BUILD_ENV_FAIL"},
            {s: iter(rows) for s, rows in domains.items()}, _packing_conflict, metadata,
            solver="bruteforce", strata_quotas=q, timeout_sec=timeout)

    if timeout:
        replace_slot()
        assert active[lost] is reserve and metadata[lost]["gen"] == 1
        assert solver.verify_completion_v2(*maps, active, excluded, _packing_conflict,
                                           strata_quotas=q, candidates_by_slot=domains)
    else:
        with pytest.raises(solver.SolverTimeoutError):
            replace_slot()
        assert (active, metadata) == before
    assert len(excluded) == 1 and excluded[0] is original


def test_v2_draw_never_publishes_selection_after_deadline(monkeypatch):
    q, maps, roster, domains, _ = _fixed_roster()
    chosen, clock = {}, [0.0]

    class SlowSelector:
        def unbiased_randbelow(self, stream, n):
            clock[0] += 1
            return 0

    monkeypatch.setattr(solver, "monotonic", lambda: clock[0])
    with pytest.raises(solver.SolverTimeoutError):
        solver.two_stage_draw_slot_v2(
            SlowSelector(), "joint_draw_v2:S1", "S1:seq:1", *maps, chosen, (), tuple(roster),
            domains, _packing_conflict, solver="bruteforce", strata_quotas=q, timeout_sec=1)
    assert clock[0] == 2 and not chosen


def test_v2_witness_work_cap_cannot_be_relaxed(monkeypatch):
    assert solver.MAX_WITNESS_EVAL_TUPLES == 1_000_000
    assert signature(solver.build_witness_pool_v2).parameters["max_eval_tuples"].default == 1_000_000

    def unexpected(*args):
        pytest.fail("Oversized layer reached enumeration")

    monkeypatch.setattr(solver, "_witness_layer", unexpected)
    with pytest.raises(solver.ExclusionError, match="EXC_BUILD_TIMEOUT"):
        solver.build_witness_pool_v2(["Nat"] * 7, max_eval_tuples=1_000_000)
    for limit in (1_000_001, 2_097_152, 0, -1, True, 1.0, None):
        with pytest.raises(ValueError, match="max_eval_tuples exceeds frozen limit"):
            solver.build_witness_pool_v2(["Nat"] * 7, max_eval_tuples=limit)


def _assert_op1_settlement(task, monkeypatch, proc, *, infra):
    from test_m14_m3_settlement_and_receipts import Rule, _assert_rule, _rejected

    monkeypatch.setattr(lean, "_run", lambda *_: proc)
    result = _admit_v2(task)
    assert not result["ok"] and result["infra_error"] is infra
    assert len(result["operations"]) == 1 and result["actual_lean_checks"] == int(proc.spawned)
    row = result["operations"][0]["receipt"]
    assert (row["stdout"], row["stderr"], row["exit_code"]) == (proc.stdout, proc.stderr, proc.code)
    assert row["process_timed_out"] is proc.timed_out
    assert not row["ok"] and row["timed_out"] is (not infra)
    assert row["reason"] == ("lean_infra_error" if infra else "timeout")
    assert lean.v1.lean_infra_error(row) is row["infra_error"] is infra
    action = _rejected(infra_error=infra, timed_out=row["timed_out"])
    if infra:
        _assert_rule(action, Rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT, None)
    else:
        _assert_rule(action, Rule.RULE_5_MEASURED_TIMEOUT_COMPLETED, 0)


@pytest.mark.parametrize("code,timed,stdout,stderr,infra", [
    *((code, True, "", "", False) for code in (-9, -1, 137, 124)),
    *((code, True, "", "", True) for code in (-11, -6, -8, -4, -7)),
    (-11, False, "", "", True),
    (-1, True, "", "LLVM ERROR: out of memory", True),
    (1, False, "", lean.v1._ABSENT + '{"nonce":"old"}\n', True),
    (1, False, "", lean._DIGEST + "{malformed\n", True),
    (1, False, "BPRR_M3V2_TARGET_DIGEST_JSON: {}\n", "", True),
    (1, False, "", "BPRR_UNEXPECTED_JSON: {}\n", True),
])
def test_v2_op1_process_precedence(v2_task, monkeypatch, code, timed, stdout, stderr, infra):
    if code == 1:
        stdout = "<stdin>:25:3: error: tactic 'contradiction' failed\n" + stdout
    proc = lean._RunResult(code, stdout, stderr, timed, spawned=code != -1)
    _assert_op1_settlement(v2_task, monkeypatch, proc, infra=infra)


def test_v2_op1_stale_tagged_target_digest(v2_task, v2_control, monkeypatch):
    # Replay the native mathematical rejection with only M14Tagged's nonce changed.
    row = v2_control["operations"][0]["receipt"]
    assert row["reason"] == "lean_rejected" and "contradiction" in row["diagnostic"]
    tagged = next(line for line in row["stderr"].splitlines() if line.startswith(lean._DIGEST))
    payload = json.loads(tagged[len(lean._DIGEST):])
    assert payload["name"] == "M14Tagged"
    monkeypatch.setattr(lean.secrets, "token_hex", lambda _: payload["nonce"])
    stale = row["stderr"].replace(tagged, tagged.replace(payload["nonce"], "old"), 1)
    proc = lean._RunResult(1, row["stdout"], stale, False, spawned=True)
    _assert_op1_settlement(v2_task, monkeypatch, proc, infra=True)


def _public_nonclosure():
    return dict(ok=False, timed_out=False, reason="lean_rejected", target_verified=True,
                proof_start_line=4, exit_code=1, diagnostic="<stdin>:4:2: error: unsolved goals\n")


@pytest.mark.parametrize("mode", ["scalar", "signed", "clamped"])
@pytest.mark.parametrize("branch", ["public_cex", "universal", "implication"])
@pytest.mark.parametrize("elapsed", [5., 5.125])
def test_v2_action_clock_cutoff(public_task, monkeypatch, mode, branch, elapsed):
    from hegel_machine.cognition.m14_m3_runner import M3ActionClock

    now = [0.]
    clock = M3ActionClock(timer=lambda: now[0])
    clock.advance("preflight", 594.)
    budget = {"scalar": 5., "signed": lambda: 5. - now[0],
              "clamped": lambda: clock.remaining_budget_sec(600.)}[mode]

    def probe(env, goal, body, seconds, **kw):
        if kw["extra"] and branch != "public_cex":
            if branch == "universal":
                now[0] += 3.
            return _public_nonclosure()
        if branch != "implication" or not kw.get("boundary_src"):
            now[0] = elapsed
        return dict(ok=True, timed_out=False, is_prop=True)

    monkeypatch.setattr(lean, "monotonic", lambda: now[0])
    monkeypatch.setattr(lean, "_positive", probe)
    with clock.meter("transport"):
        assert clock.exact_elapsed_action_sec == 595
        result = _public_search(public_task, remaining_budget_sec=budget)
        assert clock.exact_elapsed_action_sec == 595 + elapsed
    assert result["launches"][-1]["branch"] == branch
    timely = elapsed == 5.
    if branch == "implication":
        check, = result["implication_checks"]
        assert check["implied"] is (True if timely else None)
        assert result["choice_id"] == ("choice_2" if timely else "choice_1")
    else:
        outcome = "VIABLE" if branch == "universal" else "PRUNED_PUBLIC_CEX"
        assert result["probes"]["choice_1"] == (outcome if timely else "TIMEOUT")
        assert result["choice_id"] == ("choice_1" if timely and branch == "universal" else None)
        assert result["enum_pub_cex_pruned_count"] == int(timely and branch == "public_cex")


def test_v2_action_clock_honors_live_reduction(public_task, monkeypatch):
    now, cutoff = [0.], [5.]

    def probe(env, goal, body, seconds, **kw):
        if kw["extra"]:
            now[0], cutoff[0] = 1., 2.
            return _public_nonclosure()
        now[0] = 2.125
        return dict(ok=True, timed_out=False, is_prop=True)

    monkeypatch.setattr(lean, "monotonic", lambda: now[0])
    monkeypatch.setattr(lean, "_positive", probe)
    result = _public_search(public_task, remaining_budget_sec=lambda: max(0., cutoff[0] - now[0]))
    assert [row["timeout_sec"] for row in result["launches"]] == [5., 1.]
    assert result["probes"]["choice_1"] == "TIMEOUT" and result["choice_id"] is None


@pytest.mark.parametrize("branch", ["public_cex", "universal"])
@pytest.mark.parametrize("case,via_launch", [
    ("error", False),
    *product(("heartbeat", "error_first", "heartbeat_first", "nonclosure", "before_proof",
              "mismatch", "oom"), (False, True)),
])
def test_v2_public_heartbeat_precedence(public_task, monkeypatch, branch, case, via_launch):
    positive = lean._positive
    injected = []

    def process(start):
        error = f"<stdin>:{start}:2: error: unknown identifier 'bad'\n"
        beat = (f"<stdin>:{start + 1}:2: error: (deterministic) timeout at 'whnf', "
                "maximum number of heartbeats (200000) has been reached\n")
        diagnostic = {
            "error": error, "heartbeat": beat, "error_first": error + beat,
            "heartbeat_first": beat + error,
            "nonclosure": f"<stdin>:{start}:2: error: unsolved goals\n" + beat,
            "before_proof": f"<stdin>:{start - 2}:2: error: unsolved goals\n" + beat,
            "mismatch": beat + f"<stdin>:{start}:2: error: application type mismatch\n",
            "oom": error + "LLVM ERROR: out of memory\n",
        }[case]
        injected.append(start)
        return lean._RunResult(1, diagnostic, "", False, spawned=True)

    def run(src, seconds):
        start = next(i + 1 for i, line in enumerate(src.splitlines(), 1)
                     if line.startswith("#bprrM3Prove M14Goal "))
        return process(start)

    def probe(env, goal, body, seconds, **kw):
        if not injected and bool(kw["extra"]) == (branch == "public_cex"):
            if via_launch:
                row = positive(env, goal, body, seconds, **kw)
                if row["timed_out"]:
                    assert row["proof_start_line"] == injected[0]
                return row
            return dict(lean._process_evidence(process(14), "fixture"), proof_start_line=14,
                        target_verified=True)
        if kw["extra"] or not kw.get("boundary_src"):
            return _public_nonclosure()
        return dict(ok=True, timed_out=False, is_prop=True)

    monkeypatch.setattr(lean, "_positive", probe)
    monkeypatch.setattr(lean, "_run", run)
    if case == "oom":
        with pytest.raises(RuntimeError, match="infrastructure"):
            _public_search(public_task)
    elif case in ("heartbeat", "nonclosure"):
        result = _public_search(public_task)
        assert result["probes"]["choice_1"] == "TIMEOUT" and result["choice_id"] == "choice_2"
    else:
        with pytest.raises(ValueError, match="Public goal or tactic failed to elaborate"):
            _public_search(public_task)
    assert len(injected) == 1
