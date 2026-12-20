"""Offline structural probes using only the 34 pinned development imports."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess

import pytest

from hegel_machine.cognition import m14_lean_kernel as kernel
from hegel_machine.cognition import m14_m3_gate_b_scan as scan
from hegel_machine.cognition import m14_m3_sampler as sampler
from hegel_machine.cognition.m11_contracts import canonical_json_hash
from hegel_machine.cognition.m14_m1_lean_runner import assert_zero_live_dispatch


_ROOT = Path(__file__).resolve().parents[1]
_DOCS = _ROOT / "docs/architecture"
_SRC = _ROOT / "src/hegel_machine/cognition"
_SUMMARY = _DOCS / "M14_M3_SUPPLY_SCREENING_SUMMARY.json"
_PINS = {
    _SRC / "m14_m1_streams.py": "d3755b7e639393e83ab48076a58c3282b4e12c9706c35a82564eb69396301250",
    _SRC / "m14_m2b_families.py": "2c82e897054fa3bda4691fcd9761e432b5bf37f3245ee793cbd65438cbbeaf6e",
    _DOCS / "M14_M3_EXCLUSION_INVENTORY.json":
        "67e79a77c335f221e041df65c0048947fa0151b1789d29b0e869e6e8b914115d",
    _SUMMARY: "78f84f2d3f8e3ac47b5dedd21a37a9549dbf52baaf442ee6eae38d26c8f605b6",
}


@pytest.fixture(scope="module", autouse=True)
def _offline():
    assert_zero_live_dispatch()
    kernel._pins(kernel.LEAN_ENV)
    yield
    assert_zero_live_dispatch()


@pytest.mark.parametrize("path", _PINS, ids=lambda path: path.name)
def test_pins_reject_one_byte_drift_without_writing(path, monkeypatch):
    assert sha256(path.read_bytes()).hexdigest() == _PINS[path]
    original = Path.read_bytes

    def changed(self):
        return original(self) + (b"\n" if self == path else b"")

    monkeypatch.setattr(Path, "read_bytes", changed)
    monkeypatch.setattr(scan, "_lean", lambda *args: pytest.fail("Lean ran before pin validation"))
    with pytest.raises(RuntimeError):
        scan.extract_dev_sentinels()


def _stratum_cases():
    expected = {"Mathlib": "Other", "Mathlib.CategoryTheory": "Other", "Init.Data.Nat": "Other"}
    for stratum in json.loads(_SUMMARY.read_bytes())["strata"]:
        for pattern in stratum["prefixes"]:
            module = "Mathlib." + pattern.removesuffix(".*")
            for key in (module, module + ".Basic"):
                assert key not in expected
                expected[key] = stratum["id"]
            expected[module + "Extension.Basic"] = "Other"
    return expected


# Probe the actual binder classes and kernel expressions together in one sandbox.
# The universe r occurs only in an erased instance argument before visible v.
_PROBE = r"""
open Lean Meta BprrM3Extract
set_option linter.unusedVariables false

theorem gateBase.{u,v} (α : Type u) (β : Type v) (a b : α) (c : β) :
    (a, b, c) = (a, b, c) := rfl
theorem gateLevels.{z,w} (α : Type w) (β : Type z) (a b : α) (c : β) :
    (a, b, c) = (a, b, c) := rfl
theorem gateNames.{u,v} (α : Type u) (β : Type v) (x y : α) (z : β) :
    (x, y, z) = (x, y, z) := rfl
theorem gateImplicit.{u,v} (α : Type u) (β : Type v) {a b : α} (c : β) :
    (a, b, c) = (a, b, c) := rfl
theorem gateStrict.{u,v} (α : Type u) (β : Type v) ⦃a b : α⦄ (c : β) :
    (a, b, c) = (a, b, c) := rfl
theorem gateChanged.{u,v} (α : Type u) (β : Type v) (a b : α) (c : β) :
    (b, a, c) = (b, a, c) := rfl
theorem gateScopeA.{u} (α : Type u) (x : α) :
    (let y := x; (fun z : α => y = z) y) := rfl
theorem gateScopeB.{u} (α : Type u) (x : α) :
    (let y := x; (fun z : α => z = z) y) := rfl

theorem gateHidden.{u,v} {α : Type u} (_ : Type v) (s : Subsingleton α) : Subsingleton α := s
theorem gateInstA.{u,v} (α : Type u) (s t : Subsingleton α) (x y : α) :
    @Subsingleton.elim α s x y = @Subsingleton.elim α s x y ∧
    ∀ β : Type v, β = β := ⟨rfl, fun _ => rfl⟩
theorem gateInstB.{u,r,v} (α : Type u) (s t : Subsingleton α) (x y : α) :
    @Subsingleton.elim α (gateHidden (Type r) t) x y = @Subsingleton.elim α s x y ∧
    ∀ β : Type v, β = β := ⟨rfl, fun _ => rfl⟩

theorem gateBinders.{u} (α : Type u) [Inhabited α] (p : Prop) (h : p)
    (k : h = h) {hidden : p} (q : p) : p := q

theorem gateTwice : Nat.Prime 2 ∧ Nat.Prime 2 := ⟨Nat.prime_two, Nat.prime_two⟩

set_option maxHeartbeats 0 in
run_meta do
  let env ← getEnv
  let mut rows := []
  for n in [`gateBase, `gateLevels, `gateNames, `gateImplicit, `gateStrict, `gateChanged,
            `gateScopeA, `gateScopeB, `gateInstA, `gateInstB] do
    let ci ← getConstInfo n
    rows := (toString n, ← normStmtJson ci.type) :: rows
  let marked := Expr.mdata {} (← getConstInfo `gateBase).type
  let a := mkConst ``Nat.prime_two
  let b := mkConst ``Nat.prime_three
  let tree := Expr.letE `x (.forallE `t a b .default) (.mdata {} a)
    (.lam `u b (.proj `Pair 0 a) .default) false
  let some (.thmInfo twice) := env.find? `gateTwice | throwError "missing theorem"
  let ambient := ["Eq.refl", "Prop", "Sort", "Function.comp", "id", "And.intro",
    "Or.inl", "Or.inr", "Iff.intro", "Nat.div_lt_iff_lt_mul", "List.length_append"]
  let noise := mkAppN (mkConst ``And.intro) (ambient.toArray.map fun n => mkConst n.toName)
  let bad := [`_bad, `n._hidden, `n.match_3, `n.proof_1, `n.eq_2, `n.rec, `n.recOn,
              mkPrivateName env `hidden]
  let modules : List String := __MODULES__
  IO.println (Json.mkObj [
    ("hyps", toJson (← hypotheses (← getConstInfo `gateBinders).type)),
    ("nodes", toJson (exprNodes tree)),
    ("dag", .arr (proofDag (isNonAmbient env) tree)),
    ("norms", Json.mkObj rows), ("marked", ← normStmtJson marked),
    ("clean", toJson (isCleanThmName `Nat.prime_two && !bad.any isCleanThmName)),
    ("module", toJson (isNonAmbientModule "Mathlib.Algebra" &&
      !isNonAmbientModule "Mathlib.Init.Example" && !isNonAmbientModule "Init.Basic")),
    ("ownership", toJson (isNonAmbient env `Nat.prime_two &&
      !isNonAmbient env `Nat.div_lt_iff_lt_mul && !isNonAmbient env `List.length_append)),
    ("strata", toJson (modules.map classifyStratum)),
    ("seq", toJson ([a, mkApp a a, mkApp a b, mkApp (mkApp a b) a, tree, noise, twice.value].map
      (proofSkeletonSeq env))),
    ("mono", toJson (← targetRepr (← getConstInfo `Nat.not_prime_of_dvd_of_ne))),
    ("poly", toJson (← targetRepr (← getConstInfo `mul_left_cancel)))
  ]).compress
"""


@pytest.fixture(scope="module")
def probe():
    modules = scan._preflight(kernel.LEAN_ENV)
    assert len(modules) == 34 and set(modules) == sampler.load_excluded_34_modules()
    source = scan._helper(modules) + "\n" + _PROBE.replace(
        "__MODULES__", json.dumps(list(_stratum_cases())))
    imports = {line[7:] for line in source.splitlines() if line.startswith("import Mathlib")}
    assert imports == set(modules)
    return json.loads(scan._lean(kernel.LEAN_ENV, source))


def test_helper_compiles_in_bwrap_and_signed_helpers_are_unchanged(probe):
    assert probe["clean"] and probe["module"] and probe["ownership"]
    assert sha256((_SRC / "lean/BprrV2.lean").read_bytes()).hexdigest() == (
        "d5902a556b7ef06b89c10f274f7a449117b9c44136017c42cdf633379d0f1c3c")
    assert sha256((_SRC / "lean/BprrM3.lean").read_bytes()).hexdigest() == (
        "e17ecda68269e1a41c1be629d1bf21f8602a499b183e406c1ae5df831da50623")


def test_all_disjoint_stratum_prefixes_and_boundary_modules(probe):
    expected = _stratum_cases()
    assert dict(zip(expected, probe["strata"], strict=True)) == expected


def test_universes_binders_metadata_and_positional_identity(probe):
    norms = probe["norms"]
    assert norms["gateBase"]["v"] == "m14-norm-stmt-v1"
    hashes = {n: scan._norm_hash(obj) for n, obj in norms.items()}
    assert hashes["gateBase"] == hashes["gateLevels"] == hashes["gateNames"]
    assert hashes["gateBase"] == scan._norm_hash(probe["marked"])
    assert hashes["gateScopeA"] != hashes["gateScopeB"]
    assert len({hashes["gateBase"], hashes["gateImplicit"], hashes["gateStrict"],
                hashes["gateChanged"]}) == 4
    sample = {"z": "α", "a": norms["gateBase"]}
    encoded = json.dumps(sample, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    assert scan._norm_hash(sample) == sha256(encoded.encode()).hexdigest()


def test_instance_arguments_erase_hidden_levels_and_keep_class_type(probe):
    norms = probe["norms"]
    assert scan._norm_hash(norms["gateInstA"]) == scan._norm_hash(norms["gateInstB"])

    # Follow the canonical expression graph once per occurrence.
    norm = norms["gateInstB"]
    nodes = norm["nodes"]

    def expand(ref):
        tag, *fields = nodes[ref]
        if tag == "app":
            f, a = fields
            if isinstance(a, dict):
                assert a["tag"] == "INST"
                a = {"class_type": expand(a["class_type"])}
                classes.append(a["class_type"])
            else:
                a = expand(a)
            return [tag, expand(f), a]
        if tag in ("lam", "forall"):
            k, d, b = fields
            return [tag, k, expand(d), expand(b)]
        return nodes[ref]

    classes = []
    expand(norm["expr"])
    assert len(classes) == 2
    assert classes[0] == classes[1] and "Subsingleton" in json.dumps(classes[0])
    assert "gateHidden" not in json.dumps(norms["gateInstB"])


def test_skeleton_dfs_includes_repetitions_and_skips_ambient_nodes(probe):
    a, b = "Nat.prime_two", "Nat.prime_three"
    assert probe["seq"] == [[a], [a, a], [a, b], [a, b, a], [a, b, a, b, a], [],
                            ["Nat.Prime", "Nat.Prime", a, a]]
    digest = sampler.compute_proof_skeleton_sha256
    assert digest([]) is None and digest([a]) is None
    assert digest([a, a]) == sha256(b'["Nat.prime_two","Nat.prime_two"]').hexdigest()
    assert digest([a, b, a]) != digest([a, b])
    assert scan._skeleton_hash(probe["dag"]) == digest(probe["seq"][4])


def test_large_shared_proof_preserves_every_occurrence_and_canonical_bytes():
    dag = [[], "α₁", "β", [1, 2]]
    for _ in range(18):
        dag.append([len(dag) - 1] * 2)
    assert scan._skeleton_hash(dag) == sampler.compute_proof_skeleton_sha256(
        ["α₁", "β"] * 2**18)


@pytest.mark.parametrize("key,module,name", [
    ("mono", "Mathlib.Data.Nat.Prime.Basic", "Nat.not_prime_of_dvd_of_ne"),
    ("poly", "Mathlib.Algebra.Group.Defs", "mul_left_cancel"),
])
def test_exact_v2_target_bytes_and_digest(probe, key, module, name):
    # An alias lets the V2 command read the inferred imported type directly.
    nonce = "0" * 32
    source = kernel._world(f"import {module}", "") + (
        f'#bprrNonce "{nonce}"\ndef M14Goal := @{name}\n#bprrTarget\n')
    result = kernel._run(source)
    assert result.ok, result.diagnostic
    row = kernel._authenticated(result.stderr, "BPRR_TARGET_JSON: ", nonce)
    assert row and not row["target_context"]
    assert row["target_repr"] == probe[key]
    assert kernel._target_digest(row) == canonical_json_hash(probe[key], length=64)


def test_exact_development_sentinels_and_all_overlapping_sources():
    from hegel_machine.cognition.m14_m1_streams import PROVENANCE_REGISTRY
    from hegel_machine.cognition.m14_m2b_families import M2B_PROVENANCE_REGISTRY

    ambient = {"Nat.div_lt_iff_lt_mul", "List.length_append"}
    laws1 = {name for entry in PROVENANCE_REGISTRY.values()
             for group in entry.get("base_laws", {}).values() for name in group}
    laws2 = {name for entry in M2B_PROVENANCE_REGISTRY.values()
             for name in entry["lemma_origins"]} - ambient
    sources = {
        "registry_m1_i1_i4": laws1,
        "registry_m2b_f1_f8": laws2,
        "compiled_m2b_f1_f8": laws2 | {
            "AddCancelMonoid.toIsCancelAdd", "IsCancelAdd.toIsLeftCancelAdd",
            "ne_of_gt", "lt_of_lt_of_le",
        },
        "compiled_m1_h1_h4": {
            "Algebra.Generators.aeval_val_σ", "Algebra.Generators.aeval_val_σ'",
            "Algebra.Generators.algebraMap_apply", "Ordinal.add_sub_cancel_of_le",
            "Ordinal.instAddLeftReflectLE", "Ordinal.instCharZero", "PiLp.nnnorm_eq_of_L1",
            "PiLp.nnnorm_eq_sum", "PiLp.norm_eq_of_nat", "Real.sqrt_eq_rpow",
            "WithLp.prod_dist_eq_of_L2", "WithLp.prod_norm_eq_of_L2", "add_left_cancel_iff",
            "archimedean_iff_rat_le", "archimedean_iff_rat_lt", "div_one", "le_antisymm",
            "le_of_eq", "lt_of_le_of_lt",
        },
    }
    names = sorted(set.union(*sources.values()))
    assert len(names) == 54 and ambient.isdisjoint(names)
    actual = scan.extract_dev_sentinels()
    assert actual["E_dev_decls"] == names
    assert actual["provenance"] == {
        name: sorted(tag for tag, group in sources.items() if name in group) for name in names}


def test_clean_cut_requires_direct_import_without_a_transitive_diamond():
    direct = {
        "src": set(), "independent": set(), "valid": {"src", "independent"},
        "via": {"valid"}, "diamond": {"src", "via"}, "indirect": {"via"},
    }
    transitive = scan._transitive_imports(direct)
    assert "src" in transitive["via"]
    assert scan._clean_cut("src", "src", direct, transitive)
    assert scan._clean_cut("src", "valid", direct, transitive)
    for client in ("independent", "indirect", "diamond"):
        assert not scan._clean_cut("src", client, direct, transitive)


def test_regime2_counts_ordered_pairs_and_checks_actual_exclusivity():
    shared = {"both1", "both2"}
    clients = {"A": shared | {"a1", "a2"}, "B": shared | {"b1"}}
    assert scan._regime2(clients, clients) == [("A", "B")]
    # A caller of B can be ineligible at B's cut and still use B directly.
    callers = {"A": clients["A"], "B": clients["B"] | {"a2"}}
    assert scan._regime2(clients, callers) == []
    clients["B"] = {"both1", "b1", "b2"}
    assert scan._regime2(clients, clients) == []


def test_telescope_and_ast_size_include_repeated_occurrences(probe):
    assert probe["hyps"] == dict(count=7, nondep=[4, 6], dependent=[3], numTypes=1, hasInst=True)
    assert probe["nodes"] == 10


def test_full_graph_reachability_survives_projection():
    graph = {"up": (), "middle": ("up",), "via": ("middle",), "other": (),
             "shared": ("via", "other"), "route": ("shared",)}
    selected = {"up", "via", "other", "route"}
    projected = dict(scan._projected_ancestors(graph, selected))
    assert projected == {"up": [], "via": ["up"], "other": [], "route": ["other", "up", "via"]}
    assert scan._ancestors(graph, "route") == set(graph) - {"route"}


@pytest.mark.parametrize("variable", list(scan._OFFLINE))
def test_offline_switches_fail_closed(variable, monkeypatch):
    monkeypatch.setenv(variable, "0" if variable == "PYTHONDONTWRITEBYTECODE" else "1")
    with pytest.raises(RuntimeError):
        scan.extract_dev_sentinels()


def test_private_output_cannot_target_git_or_follow_a_link_into_it(tmp_path):
    alias = tmp_path / "inside"
    alias.symlink_to(_ROOT, target_is_directory=True)
    for parent in (_ROOT, alias):
        with pytest.raises(ValueError, match="outside Git"):
            scan._private_path(parent / "phase1_scan.json")


def test_real_streaming_scan_on_the_34_public_modules_only(tmp_path):
    # Small development-only census. No production imports or candidate files.
    public = scan._preflight(kernel.LEAN_ENV)
    dev = {"E_dev_decls": ["Nat.prime_two", "Nat.prime_three"]}
    inventory, graph = scan._collect(kernel.LEAN_ENV, tmp_path, public, [], public, dev)
    summary = inventory["summary"]
    assert summary["total_mathlib_thms"] == 4692
    assert sum(r["clean_thms"] for r in summary["strata"].values()) == 4692
    focals = inventory["focals"]
    assert max(f["fan_in"] for f in focals) > 16
    banned = set(dev["E_dev_decls"]).union(*dev["ancestors"].values())
    assert banned.isdisjoint(inventory["route_declarations"])
    for f in focals:
        assert f["M_src"] in public and len(f["nondep_prop_hyp_indices"]) >= 2
        assert f["fan_in"] >= len(f["clients"]) >= 2
        assert f["type_pp"] and f["kernel_dep_depth"] > 0
        for c in f["clients"]:
            assert f["fully_qualified_decl_name"] in graph[c["fully_qualified_decl_name"]]
            assert c["same_mod_deps_count"] >= 0 and c["expr_nodes"] > 0
            assert len(c["expected_type_digest"]) == 64
    path = tmp_path / "private.json"
    scan._write_private(path, inventory, graph)
    assert path.stat().st_mode & 0o077 == 0
    saved = json.loads(path.read_bytes())
    selected = set(inventory["route_declarations"])
    assert selected == saved["ancestors_map"].keys() == saved["edges"].keys()
    for name in sorted(selected)[::23]:
        assert set(saved["edges"][name]) == selected.intersection(graph[name])
        assert set(saved["ancestors_map"][name]) == selected.intersection(scan._ancestors(graph, name))


def test_no_tracked_file_changes():
    for flags in ([], ["--cached", "--diff-filter=a"]):
        assert subprocess.check_output(
            ["git", "diff", "--name-only", *flags], cwd=_ROOT.parent) == b""
