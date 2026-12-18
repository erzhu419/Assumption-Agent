"""M1 Wave 1 regression checks against the frozen Lean kernel and cold M0 oracle."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from graphlib import TopologicalSorter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hegel_machine.cognition import m14_lean_kernel as kernel, m14_oracle as oracle
from hegel_machine.cognition import m14_m1_lean_runner as runner
from hegel_machine.cognition.m14_m1_comparators import freeze_stream_expressions
from hegel_machine.cognition.m14_contracts import (
    ClientRoute, DeclKind, LiveDispatchDisabledError, PublishedManifest, canonical_topo_order,
)
from hegel_machine.cognition.m14_demand_store import DemandStore
from hegel_machine.cognition.m14_formal_blanket import FormalBlanket, StoredCheck
from hegel_machine.cognition.m14_m1_streams import (
    MAIN_STREAM_IDS, PROVENANCE_REGISTRY, SCALES, ZERO_DEMAND_IDS, build_stream,
)

DOCS = ROOT / "docs/architecture"
INVENTORY = json.loads((DOCS / "M14_M1_BENCHMARK_INVENTORY.json").read_bytes())
STREAM_IDS = (*MAIN_STREAM_IDS, *ZERO_DEMAND_IDS)
PRIME_HEADER = "import Mathlib.Data.Nat.Prime.Basic"


def test_frozen_inventory():
    assert INVENTORY["schema_version"] == "m14_m1_benchmark_inventory_v1_2"
    assert os.environ.get("M14_ALLOW_LIVE_LLM", "0") == INVENTORY["default_env"]["M14_ALLOW_LIVE_LLM"] == "0"
    assert INVENTORY["live_llm_calls_permitted"] == 0
    doc = (DOCS / "M14_M1_PREREGISTRATION.md").read_bytes()
    assert sha256(doc).hexdigest() == INVENTORY["preregistration_doc"]["sha256"]
    assert len(doc) == INVENTORY["preregistration_doc"]["bytes"]
    assert INVENTORY["provenance_registry"] == PROVENANCE_REGISTRY
    assert set(PROVENANCE_REGISTRY) == set(MAIN_STREAM_IDS[:8])
    window = INVENTORY["mathlib_v415_commit_window"]
    census = window["census"]
    assert len(census) == window["total_v415_to_v415_commits"] == 21
    assert all(a["child_sha"] == b["parent_sha"] for a, b in zip(census, census[1:]))
    assert census[-1]["child_sha"] == kernel.MATHLIB_REV
    assert all(r["parent_toolchain"] == r["child_toolchain"] == kernel.LEAN_TOOLCHAIN for r in census)
    included = [r for r in census if r["decision"] == "INCLUDED"]
    assert len(included) == window["qualifying_commits_included"] == 4
    assert [r["pr_number"] for r in included] == [20242, 14265, 19888, 20383]
    assert all(r[key]["status"] == "PASS" for r in included
               for key in ("parent_build_verified", "child_build_verified"))
    grid = INVENTORY["grid"]
    assert [r["stream_id"] for r in included] == grid["populations"]["historical"]
    assert {x for ids in grid["populations"].values() for x in ids} == set(MAIN_STREAM_IDS)
    assert len(MAIN_STREAM_IDS) == grid["independent_source_streams"] == 12
    assert tuple(grid["separate_zero_demand_controls"]) == ZERO_DEMAND_IDS
    assert len(set(STREAM_IDS)) == 14
    assert tuple(grid["nested_active_query_scales_M"]) == SCALES == (16, 32, 64)
    assert grid["budgets_per_epoch"] == [2, 4, 8, 16, None]
    pairs = len(MAIN_STREAM_IDS) * len(SCALES)
    assert pairs * 5 == grid["total_cells_per_arm"] == 180
    assert pairs * 4 == grid["finite_budget_cells_per_arm"] == 144
    assert pairs == grid["unlimited_budget_cells_per_arm"] == 36


@pytest.mark.parametrize("header,source,target,term,kind", [
    ("", "noncomputable def probe : Nat → Nat := fun n : Nat => n + 1",
     "Nat → Nat", "fun n : Nat => n + 1", DeclKind.DEF_DATA),
    ("", "def probe : True := True.intro", "True", "True.intro", DeclKind.DEF_PROP),
    (PRIME_HEADER, "theorem probe : ∀ p : Nat, Nat.Prime p → 1 < p := "
     "fun p : Nat => fun hp : Nat.Prime p => Nat.Prime.one_lt hp",
     "∀ p : Nat, Nat.Prime p → 1 < p",
     "fun p : Nat => fun hp : Nat.Prime p => Nat.Prime.one_lt hp", DeclKind.THEOREM_PROP),
])
def test_combined_certificate_matches_both_m0_services(header, source, target, term, kind):
    checked = kernel.check_source_declaration(header, "", source, "probe", target)
    replay = kernel.replay_stored_term(header, "", target, term, decl_kind=kind)
    assert checked["ok"] and replay["ok"], (checked, replay)
    job = StoredCheck(source, target, term, "v1", header, "tests")
    blanket = FormalBlanket(DemandStore())
    metadata = runner.extract_m1_metadata(header, source, "probe")
    blanket.apply_edit({"probe": metadata}, {"probe": job})
    assert blanket.drain() == 1
    goal = oracle.OracleGoal(source, target, term, "v1", (), header, "tests")
    cold = oracle.reference_k({}, [{"probe": goal}], {})
    oracle.audit_unlimited_drain(blanket.publish(), cold)
    expected, = cold.artifacts
    for stored in (term, replay["stored_term"]):
        result = runner.verify_decl_k_combined(header, "", source, "probe", target, stored,
                                               decl_kind=kind)
        assert result["ok"] and not result["timed_out"], result
        assert result["cpu_sec"] > 0 and result["peak_rss_kb"] > 0
        assert result["wall_sec"] > 0 and result["replay"] == replay
        # Source checking replays one additional local declaration in the combined process.
        for key in ("target_digest", "checked_term_digest", "body_digest", "decl_kind",
                    "level_scope", "stored_term", "dependencies", "axioms"):
            assert result["source"][key] == checked[key]
        artifact = runner.build_certified_artifact("tests", "probe", "v1", result)
        assert artifact == expected and artifact.artifact_id == expected.artifact_id


@pytest.mark.parametrize("stored", [
    "sorry", "by trivial", "m14-expr-v1:theorem_prop:broken", "False", "probe",
    "m14-expr-v1:def_data:broken", "And.left (And.intro True.intro True.intro)",
])
def test_rejects_invalid_self_referential_or_different_proof(stored):
    result = runner.verify_decl_k_combined("", "", "theorem probe : True := True.intro",
                                           "probe", "True", stored, decl_kind=DeclKind.THEOREM_PROP)
    assert not result["ok"] and not result["timed_out"] and result["reason"]
    with pytest.raises(ValueError):
        runner.build_certified_artifact("tests", "probe", "v1", result)


def test_combined_rejects_harness_source_before_lean(monkeypatch):
    source = "theorem probe : True := (True.intro : M14Goal)"
    checked = kernel.check_source_declaration("", "", source, "probe", "True")
    assert not checked["ok"] and checked["reason"] == "lean_rejected"
    monkeypatch.setattr(runner, "_run_measured", lambda *_: pytest.fail("harness reference executed"))
    for token in ("M14Goal", "M14Certificate", "M14Claim", "M14Tagged",
                  "M14Prefix", "M14Conclusion", "BprrV2"):
        result = runner.verify_decl_k_combined(
            "", "", source.replace("M14Goal", token), "probe", "True", "True.intro")
        assert not result["ok"] and result["reason"] == "invalid_source"
        assert result["diagnostic"] == "Forbidden harness identifier in declaration source"
        assert result["cpu_sec"] == result["peak_rss_kb"] == 0


@pytest.mark.parametrize("entrypoint,args", [
    (runner.verify_decl_k_combined, ("", "", "theorem probe : True := True.intro",
                                     "probe", "True", "True.intro")),
    (runner.extract_m1_metadata, ("", "", "probe")),
    (runner.extract_m1_metadata_batch, ("", "", ())),
    (runner.run_lake_b_service, ("Probe", [])),
    (build_stream, (ZERO_DEMAND_IDS[0],)),
])
def test_standalone_entrypoints_require_offline(monkeypatch, entrypoint, args):
    monkeypatch.setenv("M14_ALLOW_LIVE_LLM", "1")
    with pytest.raises(LiveDispatchDisabledError):
        entrypoint(*args)


def test_combined_order_and_authenticated_evidence(monkeypatch):
    run = runner._run_measured
    calls = []

    def observe(src, *args, **kwargs):
        result = run(src, *args, **kwargs)
        calls.append((src, result))
        return result

    def check():
        return runner.verify_decl_k_combined(
            "", "theorem parentProof : True := True.intro", "theorem probe : True := parentProof",
            "probe", "True", "parentProof", predecessors=("parentProof",),
        )

    monkeypatch.setattr(runner, "_run_measured", observe)
    result = check()
    assert result["ok"] and result["replay"]["predecessors"].keys() == {"parentProof"}
    (src, lean), = calls
    commands = ("#bprrBeginExtract", "#bprrMarkHeader", "theorem parentProof", "#bprrNonce",
                "#bprrTarget", "#bprrReplayStoredTerm", "theorem probe", "#bprrCheckPos")
    offsets = [src.index(command) for command in commands]
    assert offsets == sorted(offsets)
    rows = [line for line in lean.stderr.splitlines() if line.startswith("BPRR_")]
    target, replay, source = rows
    nonce = json.loads(target.split(": ", 1)[1])["nonce"]
    monkeypatch.setattr(runner.secrets, "token_hex", lambda _: nonce)

    def alter(line, **kwargs):
        prefix, body = line.split(": ", 1)
        return prefix + ": " + json.dumps({**json.loads(body), **kwargs})

    for bad in (
        rows[:2], rows + [target], rows + [source], [target, replay, "BPRR_REPLAY_JSON: {"],
        [target, replay, replay], [target, source, replay],
        [alter(target, nonce="stale"), replay, source], [target, alter(replay, nonce="stale"), source],
        [target, replay, alter(source, nonce="stale")], [alter(target, target_repr="bad"), replay, source],
        [target, replay, alter(source, replayed=1)], [target, alter(replay, axioms=["foreign"]), source],
        [target, replay, alter(source, body_repr="altered")],
    ):
        tampered = replace(lean, stderr="\n".join(bad))
        monkeypatch.setattr(runner, "_run_measured", lambda *args, **kwargs: tampered)
        assert not check()["ok"]


def test_import_and_environment_classification():
    for header in ("", " \n", "import Mathlib", PRIME_HEADER + "\n\nimport Mathlib.X_2'"):
        assert runner.is_pure_mathlib_import_header(header)
    for header in ("import Lean", "import Mathlib.", "import MathlibX", "import Mathlib -- changed",
                   PRIME_HEADER + "\nopen Nat", PRIME_HEADER + "\nimport Init"):
        assert not runner.is_pure_mathlib_import_header(header)
    effects = ("syntax macro_rules elab_rules notation infix infixl infixr prefix postfix attribute "
               "instance initialize set_option open scoped export coercion @[simp] #check")
    for token in effects.split():
        assert runner.has_env_effect_syntax(token), token
    assert not runner.has_env_effect_syntax(PRIME_HEADER + "\ntheorem opening : True := True.intro")


_SIMP = "theorem probe (n : Nat) : n + 0 = n := rfl"
_OBS = ("noncomputable def obs (p : True ∧ True) : Nat := "
        "@And.rec True True (fun _ => Nat) (fun _ _ => 0) p")


@pytest.mark.parametrize("header,source,changed,fallback", [
    ("", _SIMP, False, False),
    (PRIME_HEADER, "theorem probe : True := support", False, False),
    (PRIME_HEADER, _SIMP, True, True),
    ("", "@[simp] " + _SIMP, False, True),
    ("", _SIMP + "\nattribute [simp] probe", False, True),
    ("", "instance probe : Nonempty Nat := ⟨0⟩", False, True),
    ("", "set_option pp.universes true\n" + _SIMP, False, True),
    ("", "open Nat\n" + _SIMP, False, True),
    ("def localNumber : Nat := 1", "theorem probe : localNumber = 1 := rfl", False, True),
    (_OBS, "theorem probe : obs ⟨True.intro, True.intro⟩ = 0 := rfl", False, True),
    ("", "axiom probe : True", False, True),
    ("", "opaque probe : Nat := 0", False, True),
    ("", "theorem probe : True := sorry", False, True),
])
def test_single_and_batch_metadata_are_identical(header, source, changed, fallback):
    src = "theorem support : True := True.intro\n" + source
    names = ("probe", "support")
    batch = runner.extract_m1_metadata_batch(header, src, names, header_changed=changed)
    assert batch == {n: runner.extract_m1_metadata(header, src, n, header_changed=changed) for n in names}
    assert batch["probe"].conservative_fallback_required is fallback


@pytest.fixture(scope="module")
def families():
    scales = {name: SCALES for name in MAIN_STREAM_IDS}
    scales.update(dict(zip(ZERO_DEMAND_IDS, ((0,), (16,)))))
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        jobs = {(name, m): pool.submit(build_stream, name, m)
                for m in (64, 32, 16, 0) for name in STREAM_IDS if m in scales[name]}
        return {name: tuple(jobs[name, m].result() for m in sizes)
                for name, sizes in scales.items()}


def _ancestors(graph):
    result = {}
    for node in TopologicalSorter(graph).static_order():
        result[node] = set(graph[node]).union(*(result[p] for p in graph[node]))
    return result


@pytest.mark.parametrize("name", STREAM_IDS)
def test_query_nesting_cuts_and_module_boundaries(families, name):
    family = families[name]
    for spec in family:
        assert spec.stream_id == name
        assert len(spec.queries) == spec.scale_m
        assert spec.supporting_decl_count == len(spec.base_decls) - spec.scale_m
        assert 4 <= len(spec.modules) <= 5
        assert set(spec.modules) == spec.module_imports.keys()
        modules = _ancestors(spec.module_imports)
        assert [(e.epoch_index, e.epoch_time) for e in spec.edits] == [(1, 1.0), (2, 2.0)]
        demand = DemandStore(spec.queries, spec.client_uses)
        assert {u.query_id for u in spec.client_uses} == demand.schedule.keys()
        if name.startswith("Z1"):
            assert not spec.queries and not spec.client_uses
        elif name.startswith("Z2"):
            assert len(spec.queries) == 16 and all(q.deadline_time == 0.5 for q in spec.queries)
        else:
            assert name in INVENTORY["grid"]["populations"][spec.population]
            assert len({q.target_decl for q in spec.queries}) == spec.scale_m
            assert len({q.value for q in spec.queries}) > 1
            assert {q.release_time for q in spec.queries} == {1.0, 2.0}
            assert all(q.deadline_time in (1.0, 2.0) for q in spec.queries)
        for epoch in range(3):
            decls = spec.decls_for_epoch(epoch)
            files = spec.lake_modules_for_epoch(epoch)
            assert files.keys() == modules.keys() == {d.module for d in decls.values()}
            for module, text in files.items():
                imports = {line.split()[1] for line in text.splitlines() if line.startswith("import ")}
                assert imports & modules.keys() == set(spec.module_imports[module])
            graph = {key: d.cut for key, d in decls.items()}
            assert _ancestors(graph).keys() == decls.keys()
            for key, d in decls.items():
                assert key == d.decl_name and d.source in files[d.module]
                assert all(decls[p].module in modules[d.module] | {d.module} for p in d.cut)
                assert "sorry" not in d.source and "native_decide" not in d.source
            for query in spec.queries:
                assert decls[query.target_decl].is_query_target
            for use in spec.client_uses:
                assert re.fullmatch("[a-f0-9]{64}", use.goal_digest)
                answer = demand.answer_name(use)
                if answer in decls:
                    assert decls[answer].version == use.target_version
                    assert decls[answer].world_id == use.world_id
    for small, large in zip(family, family[1:]):
        assert {q.query_id for q in small.queries} < {q.query_id for q in large.queries}
        assert set(small.queries) < set(large.queries)
        assert set(small.client_uses) <= set(large.client_uses)
        assert small.modules == large.modules and small.module_imports == large.module_imports
        for epoch in range(3):
            assert small.decls_for_epoch(epoch).items() <= large.decls_for_epoch(epoch).items()
        for a, b in zip(small.edits, large.edits):
            assert a.changes.items() <= b.changes.items()
            assert set(a.quarantined_decls) <= set(b.quarantined_decls)


def _cut(world, name):
    graph = {n: d.cut for n, d in world.items()}
    order = canonical_topo_order(_ancestors(graph)[name], graph)
    return order, "\n".join(world[n].source for n in order)


@pytest.fixture(scope="module")
def frozen_streams(families):
    with ThreadPoolExecutor(max_workers=14) as pool:
        frozen = pool.map(freeze_stream_expressions, (family[0] for family in families.values()))
        return {s.stream_id: s for s in frozen}


def _mathlib_git(*args):
    return subprocess.check_output(
        ["/usr/bin/git", "--no-optional-locks", *args], text=True,
        cwd=kernel.LEAN_ENV / ".lake/packages/mathlib",
        env={"GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"},
    )


# Modules changed between each parent and the final pin in the E0 import
# closure, in parent build order. Unchanged imports use the pinned oleans.
_PARENT_MODULES = {
    "H1": ("Algebra/Order/Ring/Abs", "Algebra/Group/Support", "Algebra/Order/Field/Basic",
           "Algebra/Order/Archimedean/Basic"),
    "H2": ("Algebra/Group/Support", "SetTheory/Ordinal/Arithmetic",
           "SetTheory/Ordinal/FixedPoint", "RingTheory/Generators"),
    "H3": ("Algebra/Group/Support", "SetTheory/Ordinal/Arithmetic"),
    "H4": ("Analysis/Normed/Lp/PiLp", "Analysis/Normed/Lp/ProdLp"),
}


@pytest.fixture(scope="module")
def parent_overlays():
    """Build each parent once. Only the compiler gets a writable /tmp directory."""
    runner.assert_zero_live_dispatch()
    kernel._pins(kernel.LEAN_ENV)
    helper = kernel._compile_helper(kernel.LEAN_ENV, sha256(kernel._HELPER.read_bytes()).hexdigest())
    libs = [f"/packages/{p}/.lake/build/lib" for p in kernel._PACKAGES]
    sandbox = [
        str(kernel._BWRAP), "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
        "--dev", "/dev", "--proc", "/proc", "--ro-bind", "/lib", "/lib",
        "--ro-bind", "/lib64", "/lib64", "--ro-bind", str(kernel._TOOLCHAIN), "/lean",
        "--ro-bind", str(kernel.LEAN_ENV / ".lake/packages"), "/packages",
        "--ro-bind", str(helper), "/helper", "--setenv", "LANG", "C.UTF-8",
        "--setenv", "M14_ALLOW_LIVE_LLM", "0", "--setenv", "LEAN_PATH", ":".join(["/helper", *libs]),
    ]
    lean = ["--remount-ro", "/", "--", "/lean/bin/lean", "-j2", "-t0"]

    def build(name):
        parent = PROVENANCE_REGISTRY[name]["level_a"]["parent_sha"]
        root = Path(temp) / name
        command = sandbox.copy()
        for module in _PARENT_MODULES[name[:2]]:
            source = Path(f"Mathlib/{module}.lean")
            out = source.with_suffix(".olean")
            (root / source).parent.mkdir(parents=True, exist_ok=True)
            (root / source).write_text(_mathlib_git("show", f"{parent}:{source}"), encoding="utf-8")
            result = subprocess.run(
                [*command, "--bind", str(root), "/build", "--chdir", "/build", *lean,
                 "-DautoImplicit=false", "-o", str(out), str(source)],
                env={}, capture_output=True, text=True, timeout=180)
            assert result.returncode == 0, (name, module, result.stdout, result.stderr)
            # Lean resolves Mathlib at a single search root. Overlay the exact
            # file so all later imports see this build and its unchanged siblings.
            command.extend(["--ro-bind", str(root / out), f"/packages/mathlib/.lake/build/lib/{out}"])
        return name, [*command, *lean, "--stdin"]

    with tempfile.TemporaryDirectory(prefix="m14_parents_", dir="/tmp") as temp:
        with ThreadPoolExecutor(max_workers=4) as pool:
            commands = dict(pool.map(build, INVENTORY["grid"]["populations"]["historical"]))
        yield commands


def _parent_expression(command, decl, prelude):
    """Elaborate fresh source with the production serializer and its authenticated target."""
    nonce = secrets.token_hex(16)
    program = kernel._world(decl.header, prelude + "\n" + decl.source, record_source=True)
    program += f'#bprrNonce "{nonce}"\n' + kernel._expected("M14Goal", decl.target)
    program += f"#bprrCheckPos M14Goal {decl.decl_name}\n"
    result = subprocess.run(command, input=program, env={}, capture_output=True, text=True, timeout=35)
    receipt = kernel._receipt(kernel._Result(result.returncode, result.stdout, result.stderr, False), nonce)
    assert receipt["ok"], (decl.decl_name, receipt)
    return receipt["stored_term"]


def test_h4_parent_overlay_detects_old_implicit_binder_order(parent_overlays):
    # A comparison that accidentally loads the final PiLp twice would pass every E0 check.
    name = "H4_pr20383_lp_norm"
    decl = build_stream(name).base_decls["h4_norm_L2"]
    old = replace(decl, source=f"theorem h4_norm_L2 : {decl.target} := fun _ x => PiLp.norm_eq_of_L2 x")
    final = kernel.check_source_declaration(old.header, "", old.source, old.decl_name, old.target)
    assert final["ok"], final
    assert _parent_expression(parent_overlays[name], old, "") != final["stored_term"]


# In addition to added declarations, exclude the specific moved, rewritten
# or newly used APIs for each migration. Anonymous instances and structure
# projections need their elaborated names checked in the frozen payload too.
_E0_EXCLUSIONS = {
    "H1": ("archimedean_iff_rat_lt", "archimedean_iff_rat_le", "exists_pow_btwn",
           "Archimedean ℚ", "instArchimedeanRat"),
    "H2": ("P.algebra", "P.algebraMap_apply", "P.algebraMap_eq", "aeval_val_eq_zero",
           "Algebra.Generators.algebra", "Algebra.Generators.algebraMap_apply",
           "Algebra.Generators.algebraMap_eq"),
    "H3": ("IsLeftCancelAdd Ordinal", "add_left_cancel_iff", "Ordinal.instIsLeftCancelAdd",
           "instIsLeftCancelAddOrdinal"),
    "H4": ("PiLp.nnnorm_eq_of_L1", "WithLp.prod_dist_eq_of_L2", "h4_L1"),
}


@pytest.mark.parametrize("name", INVENTORY["grid"]["populations"]["historical"])
def test_historical_e0_parent_purity(families, frozen_streams, parent_overlays, name):
    row = next(r for r in INVENTORY["mathlib_v415_commit_window"]["census"]
               if r.get("stream_id") == name)
    a, b = (PROVENANCE_REGISTRY[name][k] for k in ("level_a", "level_b"))
    parent, child = a["parent_sha"], a["child_sha"]
    assert (parent, child) == (row["parent_sha"], row["child_sha"])
    assert _mathlib_git("rev-parse", child + "^").strip() == parent
    assert b["mathlib_sha"] == kernel.MATHLIB_REV
    assert b["module_origins"].keys() <= set(frozen_streams[name].modules)
    assert set(b["module_origins"].values()) <= set(row["lean_files_changed"])
    diff = _mathlib_git("diff", "--no-ext-diff", "--no-textconv", "-U0",
                        parent, child, "--", "*.lean")
    assert re.findall(r"^\+\+\+ b/(.*)$", diff, re.M) == row["lean_files_changed"]
    additions = "\n".join(line[1:] for line in diff.splitlines() if line.startswith("+"))
    removals = "\n".join(line[1:] for line in diff.splitlines() if line.startswith("-"))
    decl = re.compile(r"\b(?:theorem|lemma|def|alias)\s+([\w.']+)")
    new_names = set(decl.findall(additions)) - set(decl.findall(removals))
    # Anchor the instance and field changes that do not introduce a named theorem.
    anchor = {"H1": "theorem exists_pow_btwn", "H2": "algebra : Algebra",
              "H3": "instance : IsLeftCancelAdd Ordinal", "H4": "theorem nnnorm_eq_of_L1"}
    assert anchor[name[:2]] in additions
    forbidden = new_names.union(_E0_EXCLUSIONS[name[:2]])
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, forbidden)) + r")\b")
    for spec in (*families[name], frozen_streams[name]):
        for d in spec.base_decls.values():
            for text in (d.header, d.source, d.stored):
                assert not pattern.search(text), (name, d.decl_name, pattern.findall(text))
    # Nested prefixes share identical cuts. Reuse the actual pinned E0 freeze
    # at M=16, then freeze only the remaining declarations at M=64.
    largest = families[name][-1].base_decls
    assert len(largest) == {"H1": 69, "H2": 69, "H3": 68, "H4": 77}[name[:2]]
    assert all(s.base_decls.items() <= largest.items() for s in families[name][:-1])

    def check_expression(n):
        d = largest[n]
        parents, prelude = _cut(largest, n)
        if n in frozen_streams[name].base_decls:
            pinned = frozen_streams[name].base_decls[n].stored
        else:
            result = runner.verify_decl_k_combined(
                d.header, prelude, d.source, n, d.target, d.stored,
                predecessors=parents, decl_kind=d.decl_kind_hint)
            assert result["ok"], (name, n, result["reason"])
            pinned = result["replay"]["stored_term"]
        assert pinned.startswith(f"m14-expr-v1:{d.decl_kind_hint.value}:")
        assert not pattern.search(pinned), (name, n)
        historical = _parent_expression(parent_overlays[name], d, prelude)
        assert historical.encode() == pinned.encode(), (name, n)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(check_expression, largest))
    if name.startswith("H4"):
        assert "PiLp.nnnorm_eq_of_L1" in frozen_streams[name].edits[0].changes["h4_L1"].stored
        for d in families[name][-1].base_decls.values():
            if d.decl_name.endswith("_alt"):
                assert all(t in d.source for t in ("PiLp.nnnorm_eq_sum ENNReal.one_ne_top",
                                                   "div_one", "NNReal.rpow_one", "Finset.sum_congr"))


@pytest.mark.parametrize("name", INVENTORY["grid"]["populations"]["interventional"])
def test_interventional_law_origins_and_mutations(frozen_streams, name):
    spec = frozen_streams[name]
    record = PROVENANCE_REGISTRY[name]
    rev = record["mathlib_sha"]
    assert rev == kernel.MATHLIB_REV
    entry = record["entry_module"]
    assert _mathlib_git("show", f"{rev}:{entry}")
    assert {d.header for d in spec.base_decls.values()} == {
        "import " + entry.removesuffix(".lean").replace("/", ".")}
    for local, laws in record["base_laws"].items():
        for law, location in laws.items():
            path, line = location.split(":")
            text = _mathlib_git("show", f"{rev}:{path}").splitlines()[int(line) - 1]
            symbol = re.search(r"\b(?:lemma|theorem) ([\w.']+)", text)
            assert symbol and (law == symbol[1] or law.endswith("." + symbol[1]))
            assert f'"name":"{law}"' in spec.base_decls[local].stored, (local, law)
    probes = {n for n, d in spec.base_decls.items() if d.decl_kind_hint == DeclKind.DEF_DATA}
    assert probes == set(record["def_data_probes"])
    assert {n for edit in spec.edits for n in edit.changes} == probes | set(record["proof_body_edits"])


@pytest.mark.parametrize("name", STREAM_IDS)
def test_only_explicit_replacements_are_frozen(families, frozen_streams, name):
    raw = families[name][0]
    stream = frozen_streams[name]
    for epoch in range(3):
        pool = stream.decls_for_epoch(epoch)
        base, log, _ = stream.oracle_inputs(epoch)
        world = oracle.reconstruct(base, log)
        for n, d in pool.items():
            assert d.stored.startswith(f"m14-expr-v1:{d.decl_kind_hint.value}:")
            assert world[n].term == d.stored
            original = raw.decls_for_epoch(epoch)[n]
            assert replace(d, stored=original.stored) == original
            if epoch and n not in stream.edits[epoch - 1].changes:
                assert d is stream.decls_for_epoch(epoch - 1)[n]
    if name.startswith("C4"):
        assert stream.edits[1].changes["rev_mul"] == stream.base_decls["rev_mul"]
        assert stream.edits[0].changes["rev_mul"].stored != stream.base_decls["rev_mul"].stored


def test_failed_explicit_replacement_preserves_submitted_term(families):
    spec = families[ZERO_DEMAND_IDS[0]][0]
    edit, later = spec.edits
    bad = replace(edit.changes["z_zero"], stored="True.intro")
    stream = freeze_stream_expressions(replace(
        spec, edits=(replace(edit, changes={"z_zero": bad}), later)))
    assert stream.base_decls["z_zero"].stored.startswith("m14-expr-v1:")
    assert stream.edits[0].changes["z_zero"] == bad
    base, log, _ = stream.oracle_inputs(2)
    assert oracle.reconstruct(base, log)["z_zero"].term == bad.stored
    assert not oracle.reference_k(*stream.oracle_inputs(2)).artifacts


def _verify_epoch(job):
    """Use fresh Lean processes on each side. Share neither receipts nor artifacts."""
    spec, epoch = job
    world = spec.decls_for_epoch(epoch)
    reference = oracle.reference_k(*spec.oracle_inputs(epoch))
    graph = {n: d.cut for n, d in world.items()}
    active = {}
    for name in canonical_topo_order(world, graph):
        d = world[name]
        if missing := set(d.cut) - active.keys():
            assert ((spec.stream_id.startswith("C3") and epoch == 2 and missing == {"c3_default"})
                    or (spec.stream_id.startswith("I4") and epoch > 0 and missing == {"fs_hit"}))
            continue
        parents, prelude = _cut(world, name)
        result = runner.verify_decl_k_combined(
            d.header, prelude, d.source, name, d.target, d.stored,
            predecessors=parents, decl_kind=d.decl_kind_hint,
        )
        if name == "c3_default" and epoch == 2:
            assert not result["ok"] and result["reason"] == "source_mismatch"
            assert "c3_inst_1" in result["replay"]["dependencies"]
            assert "c3_inst_0" in result["source"]["dependencies"]
            continue
        if name == "fs_hit" and epoch > 0:
            # The underscore in mem_insert_self n _ inferred the original range.
            assert d is spec.base_decls[name] and '"Finset.range"' in d.stored
            assert not result["ok"] and result["reason"] == "lean_rejected"
            assert "(kernel) declaration type mismatch" in result["diagnostic"]
            continue
        assert result["ok"], (spec.stream_id, epoch, name, result)
        assert kernel.workspace_identities_match(
            result["replay"], {p: active[p] for p in parents}, active, world, d.world_id)
        assert kernel.workspace_identities_match(result["source"], {}, active, world, d.world_id)
        active[name] = runner.build_certified_artifact(d.world_id, name, d.version, result)

    demand = DemandStore(spec.queries, spec.client_uses, current_epoch=epoch)
    routes = []
    for key, use in sorted(demand.uses.items()):
        support = {demand.answer_name(use), *use.dependencies}
        if not support <= active.keys():
            continue
        route = ClientRoute(key, use.query_id, use.goal_digest,
                            tuple(active[n].artifact_id for n in sorted(support)))
        assert demand.matches(route, active.values()), (spec.stream_id, epoch, key)
        routes.append(route)
    combined = PublishedManifest(epoch, None, tuple(active.values()), tuple(routes))
    oracle.audit_unlimited_drain(combined, reference)
    return reference


@pytest.fixture(scope="module")
def cold_epochs(frozen_streams):
    # Parallelize independent worlds only. Each oracle still checks the full authorized
    # cut serially, in clean processes, without any cross-epoch certificate reuse.
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        yield {(name, epoch): pool.submit(_verify_epoch, (stream, epoch))
               for name, stream in frozen_streams.items() for epoch in range(3)}


@pytest.mark.parametrize("name", STREAM_IDS)
def test_real_combined_and_cold_unlimited_manifest_parity(frozen_streams, cold_epochs, name):
    spec = frozen_streams[name]
    snapshots = [cold_epochs[name, epoch].result() for epoch in range(3)]
    for epoch, snapshot in enumerate(snapshots):
        assert snapshot.epoch == epoch
        rejected = set()
        if name.startswith("C3") and epoch == 2:
            rejected = {"c3_default", *(q.target_decl for i, q in enumerate(spec.queries) if i % 3 == 1)}
        if name.startswith("I4") and epoch > 0:
            rejected = {"fs_hit", *(q.target_decl for i, q in enumerate(spec.queries) if i % 3 == 0)}
        if rejected:
            assert rejected <= spec.decls_for_epoch(epoch).keys()
        expected = spec.decls_for_epoch(epoch).keys() - rejected
        assert {a.decl_name for a in snapshot.artifacts} == expected
        assert {r.query_id for r in snapshot.routes} == {
            q.query_id for q in spec.queries if q.target_decl in expected}
        demand = DemandStore(spec.queries, spec.client_uses)
        assert {r.route_id for r in snapshot.routes} == {
            u.route_id for u in spec.client_uses if demand.answer_name(u) in expected}
    if name.startswith(("H4", "I2", "C2")):
        assert len(snapshots[0].routes) > len(spec.queries)
    if name.startswith(("I2", "C2")):
        assert spec.edits[0].quarantined_decls
        assert len(snapshots[1].routes) < len(snapshots[0].routes)
    if name.startswith("C4"):
        before, changed, restored = [{a.artifact_id for a in snap.artifacts} for snap in snapshots]
        assert before != changed and restored == before


def _metadata(spec, epoch, name):
    world = spec.decls_for_epoch(epoch)
    d = world[name]
    _, cut = _cut(world, name)
    return runner.extract_m1_metadata(
        d.header, cut + "\n" + d.source, name,
        header_changed=bool(epoch and spec.edits[epoch - 1].header_changed),
    )


@pytest.mark.parametrize("name", INVENTORY["grid"]["populations"]["historical"])
def test_historical_migrations_have_the_registered_fallback(families, name):
    spec = families[name][0]
    edit, refinement = spec.edits
    expected = next(r["expected_fallback_on_e1"]
                    for r in INVENTORY["mathlib_v415_commit_window"]["census"]
                    if r.get("stream_id") == name)
    assert edit.expected_fallback is expected
    assert edit.header_changed == name.startswith("H1")
    assert not refinement.header_changed and not refinement.expected_fallback
    assert any(_metadata(spec, 1, n).conservative_fallback_required
               for n, d in edit.changes.items() if d is not None) == expected
    assert all(not _metadata(spec, 2, n).conservative_fallback_required
               for n, d in refinement.changes.items() if d is not None)
    if name.startswith("H2"):
        assert not _metadata(spec, 0, "h2_algebra").is_instance
        assert _metadata(spec, 1, "h2_algebra").is_instance
    if name.startswith("H3"):
        assert _metadata(spec, 1, "ord_cancel_inst").is_instance
    if name.startswith("H4"):
        assert not any(d.module == "PiLpL2" for d in edit.changes.values() if d)


@pytest.mark.parametrize("name", ["I1_number_theory_primes", "I4_combinatorics_finset"])
def test_same_type_data_edit_changes_the_body(families, name):
    spec = families[name][0]
    keys = [n for n, d in spec.edits[0].changes.items() if d and d.decl_kind_hint == DeclKind.DEF_DATA]
    assert keys
    for key in keys:
        old, new = (_metadata(spec, epoch, key) for epoch in (0, 1))
        assert old.type_digest == new.type_digest and old.body_digest != new.body_digest
        assert not new.conservative_fallback_required and not new.can_reuse(old)


@pytest.mark.parametrize("name", ["H2_pr14265_ring_generators", "C3_noop_del_env_andrec"])
def test_simp_rfl_flag_really_flips(families, name):
    spec = families[name][0]
    keys = [n for n, d in spec.edits[0].changes.items() if d and "@[simp]" in d.source]
    assert keys
    for key in keys:
        old, new = (_metadata(spec, epoch, key) for epoch in (0, 1))
        assert old.is_simp and old.is_rfl_theorem and new.is_simp and not new.is_rfl_theorem
        assert old.type_digest == new.type_digest and old.body_digest != new.body_digest


def test_sparse_edits_and_staggered_diamond_demand(families):
    for spec in families["C1_disjoint_sparse"]:
        assert not any(spec.module_imports.values())
        ancestors = _ancestors({n: d.cut for n, d in spec.base_decls.items()})
        changed, = spec.edits[0].changes
        impacted = {n for n, deps in ancestors.items() if n == changed or changed in deps}
        assert 5 * len(impacted) <= len(ancestors)
    for spec in families["C2_dense_diamond_demand"]:
        early = [q for q in spec.queries if q.deadline_time == 1]
        late = [q for q in spec.queries if q.release_time == 2]
        assert max(q.value for q in early) < min(q.value for q in late)
        ancestors = _ancestors({n: d.cut for n, d in spec.decls_for_epoch(1).items()})
        assert all(ancestors[q.target_decl] & spec.edits[0].changes.keys() for q in late)


def test_and_rec_same_type_breaks_the_exact_client_and_recovers(families):
    spec = families["C3_noop_del_env_andrec"][0]
    first, second = spec.edits
    assert any(d is None for d in first.changes.values())
    assert any(d == spec.base_decls[n] for n, d in first.changes.items() if d)
    assert "obs_zero" in first.quarantined_decls and second.expected_fallback
    assert "obs_zero" in spec.decls_for_epoch(2)
    old, new = (_metadata(spec, epoch, "t") for epoch in (0, 1))
    assert old.type_digest == new.type_digest and old.body_digest != new.body_digest
    client = spec.base_decls["obs_zero"]
    assert "And.rec" in spec.base_decls["obs"].source
    _, before = _cut(spec.base_decls, "obs_zero")
    _, after = _cut({**spec.decls_for_epoch(1), "obs_zero": client}, "obs_zero")
    exact = kernel.replay_stored_term("", before, client.target, client.stored)
    assert exact["ok"], exact
    stale = kernel.replay_stored_term("", after, client.target, exact["stored_term"])
    assert not stale["ok"] and "(kernel) declaration type mismatch" in stale["diagnostic"]
    stale_combined = runner.verify_decl_k_combined(
        "", after, client.source, "obs_zero", client.target, client.stored,
    )
    assert not stale_combined["ok"] and not stale_combined["timed_out"]


def test_priority_swap_changes_default_and_stale_publications_are_rejected(families, frozen_streams, cold_epochs):
    spec = frozen_streams["C3_noop_del_env_andrec"]
    original = spec.base_decls["c3_default"]
    assert original.version == "v1" and original.stored.startswith("m14-expr-v1:def_data:")
    assert '"c3_inst_1"' in original.stored and '"c3_inst_0"' not in original.stored
    assert all("c3_default" not in e.changes and "c3_default" not in e.quarantined_decls
               for e in spec.edits)
    assert spec.decls_for_epoch(2)["c3_default"] is original
    for epoch, expected in ((1, [1100, 1200]), (2, [1200, 1100])):
        assert [_metadata(spec, epoch, f"c3_inst_{i}").instance_priority for i in (0, 1)] == expected
    assert _metadata(spec, 1, "c3_default").body_digest != _metadata(spec, 2, "c3_default").body_digest
    for key in ("H2", "I1", "I4", "C3"):
        name, = (n for n in MAIN_STREAM_IDS if n.startswith(key))
        before, after = (cold_epochs[name, epoch].result() for epoch in (0, 1))
        # Model type-only reuse on an actually edited declaration. A stale
        # epoch counter or an obsolete route must not be the rejection reason.
        edited = families[name][0].edits[0].changes
        old = {a.decl_name: a for a in before.artifacts}
        stale = next(old[a.decl_name] for a in after.artifacts
                     if a.decl_name in edited and a.decl_name in old
                     and old[a.decl_name].expected_type_digest == a.expected_type_digest
                     and old[a.decl_name].body_digest != a.body_digest)
        with pytest.raises(oracle.PublicationFault, match="Stale body"):
            oracle.audit_finite_budget(PublishedManifest(1, 1, (stale,), ()), after)


@pytest.mark.parametrize("name", ["C1_disjoint_sparse", "I1_number_theory_primes", "C3_noop_del_env_andrec"])
def test_read_only_lake_cold_warm_and_final_cold(families, name):
    spec = families[name][0]
    files = [spec.lake_modules_for_epoch(i) for i in range(3)]
    result = runner.run_lake_b_service("MOne" + name[:2], files)
    assert result["ok"], result
    base, first, last = result["epochs"]
    assert [e["epoch_index"] for e in result["epochs"]] == [0, 1, 2]
    assert all(e["ok"] for e in result["epochs"])
    for metrics in (base["cold"], base["warm"], first["warm"], last["warm"], last["cold"]):
        assert metrics["returncode"] == 0 and metrics["ok"] and not metrics["timed_out"], metrics
        assert metrics["wall_sec"] > 0 and metrics["cpu_sec"] > 0 and metrics["peak_rss_kb"] > 0
        assert isinstance(metrics["stdout_summary"], str)
    assert base["warm"]["built_modules_count"] == 0
    for metrics in (base["cold"], last["cold"]):
        assert metrics["built_modules_count"] >= len(spec.modules)
    for metrics in (first["warm"], last["warm"]):
        assert 0 < metrics["built_modules_count"] <= last["cold"]["built_modules_count"]
    assert kernel.host_preflight() == INVENTORY["verified_host_pins"]
