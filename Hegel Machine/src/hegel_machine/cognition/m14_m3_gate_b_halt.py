"""Verify the M14 M3 v1.9 Gate B obstruction and freeze only its public log.

The private scan is a structural upper bound. Connectivity on that bound can
change under vertex deletion. The S4 module obstruction survives every deletion
and is the reason for the halt. No qualification, draw or evaluation is run.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, permutations, product
import json
import os
from pathlib import Path
import tempfile

from . import m14_lean_kernel as kernel, m14_m3_gate_b_scan as scan, m14_m3_sampler as sampler
from .m14_m1_lean_runner import assert_zero_live_dispatch


LEAN_ENV = kernel.LEAN_ENV
DEFAULT_PHASE1_PATH = Path.home() / ".cache/m14-m3/gate_b_private/phase1_scan.json"
_HERE = Path(__file__).resolve().parent
_DOCS = _HERE.parents[2] / "docs/architecture"
DEFAULT_EXCLUSION_LOG_PATH = _DOCS / "M14_M3_EXCLUSION_LOG.json"
PHASE1_SHA256 = "81c352292c1858038cfee24afe5fe735bd7fedb70728f99f6bc584bf015e8a8c"
_MANIFEST_SHA256 = "ccbcc64481aaa94876b63d1a63ef5a5226b61aac004cadc76fd60aeb35b51f39"
_INPUT_PINS = {
    **scan._INPUT_PINS,
    _DOCS / "M14_M3_PREREGISTRATION.md":
        "8891684474be3acc8a60025edbebf3f5c78d73a7c16741cc0d77147579a6908b",
    _HERE / "m14_m3_sampler.py": "5b5865c0e80df9154c623336dfda7799a89f13420eae59327205c929d4113780",
    _HERE / "m14_m3_gate_b_scan.py":
        "22c83d1f2b2bb9ae34fe402dc8d775e343ea11656431838df137763c09f2f822",
    _HERE / "lean/BprrM3Extract.lean":
        "679b313a698bd77d7f7e89e2a6f4a6f62ddc8a6f09e1f30e3bcad8a4961552ef",
    _HERE / "m14_lean_kernel.py":
        "3e22d46440fb3d3f0e9882c1cef174cb94c9878ad609ce13c39da6765b2e7098",
    _HERE / "m14_m1_lean_runner.py":
        "00d90d3fabaff416498eac535de79aa4cc0dfb04f159bb39bfaf925e8f37c42a",
}
_NAME = "fully_qualified_decl_name"
_TERMINAL = "EXC_REGIME_ALLOC_UNFILLED"
_CROSS = "EXC_CROSS_STRATUM_COMPONENT"
_EXCLUDED = "EXC_M1_M2B_EXCLUDED"
_BG = "IsCompactlyGenerated.BooleanGenerators."
_LIM = "Mathlib.Order.LiminfLimsup"


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _preflight(root):
    assert_zero_live_dispatch()
    for path, digest in _INPUT_PINS.items():
        _require(sha256(path.read_bytes()).hexdigest() == digest, f"Pin mismatch for {path.name}")
    # Reuse the pinned scanner's offline, binary, package and inventory checks.
    return frozenset(scan._preflight(root))


def _read_phase1(path):
    """Hash the same bytes we parse. Retain only focal targets of reachability.

    The pinned scanner writes the large ancestors_map last. Decode its lists
    one at a time to avoid retaining millions of duplicate strings. Project
    *after* transitive closure so paths via non-focals are still represented.
    """
    data = Path(path).expanduser().read_bytes()
    _require(sha256(data).hexdigest() == PHASE1_SHA256, "Pin mismatch for phase1_scan.json")
    marker = b',"ancestors_map":{'
    start = data.index(marker)
    phase = json.loads(data[:start] + b"}")
    _require(phase["schema_version"] == "m14-m3-gate-b-private-phase1-v1"
             and phase["mathlib_rev"] == kernel.MATHLIB_REV and phase["caller_cap"] is None
             and phase["pins"] == {p.name: h for p, h in scan._INPUT_PINS.items()},
             "Phase 1 metadata mismatch")
    focals = frozenset(f[_NAME] for f in phase["focals"])
    wanted = focals.union(c[_NAME] for f in phase["focals"] for c in f["clients"])
    text = data.decode("ascii")
    del data
    decode = json.JSONDecoder().raw_decode
    pos = start + len(marker)
    ancestors = {}
    while True:
        name, pos = decode(text, pos)
        values, pos = decode(text, pos + 1)
        if name in wanted:
            ancestors[name] = focals.intersection(values)
        if text[pos] == "}":
            break
        pos += 1
    _require(text[pos:] == "}}\n" and ancestors.keys() == wanted, "Missing reachability data")
    return phase, ancestors


def _sentinels(phase, excluded):
    dev = phase["dev_sentinels"]
    names = dev["E_dev_decls"]
    _require(len(names) == phase["summary"]["sentinel_count"] == 54
             and names == sorted(set(names))
             and all(sorted(dev[k]) == names for k in ("ancestors", "fingerprints", "provenance")),
             "Sentinel membership mismatch")
    rows = []
    for name in names:
        f = dev["fingerprints"][name]
        _require(f[_NAME] == name and f["M_src"] in excluded, "Sentinel identity mismatch")
        rows.append({_NAME: name, "M_src": f["M_src"], "fan_in": f["fan_in"],
                     "norm_stmt_sha256": f["norm_stmt_sha256"],
                     "proof_skeleton_sha256": f["proof_skeleton_sha256"],
                     "ancestors_count": len(dev["ancestors"][name]),
                     "provenance": dev["provenance"][name]})
    _require(sha256(_canonical(rows)).hexdigest() == _MANIFEST_SHA256, "Sentinel metadata mismatch")
    return rows


def _census(phase):
    summary = phase["summary"]
    frozen = json.loads(scan._SUMMARY.read_bytes())
    counts = {row["id"]: row["thms_total"] for row in frozen["strata"]}
    totals = {s: row["clean_thms"] for s, row in summary["strata"].items()}
    by_stratum = Counter(f["stratum_id"] for f in phase["focals"])
    total, excluded = summary["total_mathlib_thms"], summary["excluded_34_thms"]
    selected = summary["s1_s8_clean_thms"]
    rec = frozen["reconciliation"]
    _require(total == rec["total_mathlib_non_aux_theorems"] == 181650
             and excluded == rec["excluded_34_m1_m2b_module_theorems"] == 4692
             and total - excluded == rec["screened_non_excluded_theorems"]
             and selected == sum(totals.values()) == rec["selected_8_strata_theorems"] == 144278
             and totals == counts and counts["S4"] == 12733
             and set(totals) == set(by_stratum) == set(sampler.STRATA)
             and sum(by_stratum.values()) == len({f[_NAME] for f in phase["focals"]}) == 5007,
             "Census mismatch")
    excluded_counts = {}
    for s, row in summary["strata"].items():
        exc = row["exclusions"]
        excluded_counts[s] = exc[_EXCLUDED]
        _require(set(exc) == set(scan._CODES) and row["total"] == by_stratum[s]
                 and row["regime2_pairs"] == len(phase["regime2_pairs"][s])
                 and sum(exc.values()) + row["total"] == totals[s] + exc[_EXCLUDED],
                 f"Unreconciled structural exclusions in {s}")
    _require(sum(excluded_counts.values()) == excluded, "Excluded module census mismatch")
    return dict(total_mathlib_thms=total, excluded_34_thms=excluded,
                screened_non_excluded_theorems=total - excluded,
                outside_s1_s8=total - excluded - selected, s1_s8_clean_thms=selected,
                clean_by_stratum=totals, excluded_34_by_stratum=excluded_counts,
                structural_focals=len(phase["focals"]), structural_focals_by_stratum=by_stratum,
                sentinel_count=summary["sentinel_count"], caller_cap=None)


def _raw_pairs(clients, callers):
    """Independent ordered enumeration. B itself cannot be an exclusive client."""
    return sorted((a, b) for a, b in permutations(clients, 2)
                  if len(clients[a]) >= 4 and len(clients[a] & clients[b]) >= 2
                  and len(clients[a] - callers[b] - {b}) >= 2)


def _screen_pairs(pairs, clients, modules, ancestors):
    """Relax all C, client-module and component conflicts for an upper bound."""
    incomparable = [(a, b) for a, b in pairs if a not in ancestors[b] and b not in ancestors[a]]
    surviving = [(a, b) for a, b in incomparable
                 if sum(c != b and b not in ancestors[c] for c in clients[a]) >= 2]
    footprints = {frozenset((modules[a], modules[b])) for a, b in surviving}
    return incomparable, surviving, footprints


def _two_disjoint(footprints):
    return any(a.isdisjoint(b) for a, b in combinations(footprints, 2))


def _regime2_structure(phase, ancestors, excluded):
    modules = {f[_NAME]: f["M_src"] for f in phase["focals"]}
    clients, callers = {}, defaultdict(set)
    by_stratum = defaultdict(dict)
    for f in phase["focals"]:
        name = f[_NAME]
        rows = {c[_NAME] for c in f["clients"]}
        _require(len(f["nondep_prop_hyp_indices"]) >= 2 and modules[name] not in excluded
                 and f["fan_in"] >= len(rows) == len(f["clients"]) >= 2
                 and sorted(rows) == phase["regime3a_clean_clients"][name]
                 and all(name in phase["edges"][c] and name in ancestors[c] for c in rows),
                 "Focal or client role mismatch")
        clients[name] = by_stratum[f["stratum_id"]][name] = rows
    for c in set.union(*clients.values()):
        for d in phase["edges"][c]:
            if d in modules:
                callers[d].add(c)

    stats, free, global_sets = {}, {}, set()
    for s in sampler.STRATA:
        pairs = _raw_pairs(by_stratum[s], callers)
        _require(pairs == list(map(tuple, phase["regime2_pairs"][s])), f"Pair mismatch in {s}")
        inc, free[s], footprints = _screen_pairs(pairs, clients, modules, ancestors)
        global_sets.update(footprints)
        stats[s] = dict(raw_pairs=len(pairs), incomparable_pairs=len(inc),
                        transitive_b_free_pairs=len(free[s]), distinct_module_sets=len(footprints),
                        two_module_disjoint_pairs=_two_disjoint(footprints))
        if s == "S4":
            s4_sets = footprints
    _require(len(global_sets) == 77 and [s for s, row in stats.items()
             if not row["two_module_disjoint_pairs"]] == ["S4"], "Regime 2 module mismatch")
    return stats, len(global_sets), free, s4_sets


def _direct_antichain(neighbors, strata):
    """Construct a simultaneous independent set without taking undirected closure."""
    pools = {s: {n for n in neighbors if strata[n] == s} for s in sampler.STRATA}
    degree = {n: len(adj) for n, adj in neighbors.items()}
    chosen = set()
    for _ in range(80):
        for pool in pools.values():
            if not pool:
                continue
            n = min(pool, key=lambda k: (degree[k], k))
            chosen.add(n)
            for k in neighbors[n] | {n}:
                if k in pools[strata[k]]:
                    pools[strata[k]].remove(k)
                    for u in neighbors[k]:
                        degree[u] -= 1
    _require(all(chosen.isdisjoint(neighbors[n]) for n in chosen), "Direct focal conflict")
    counts = Counter(strata[n] for n in chosen)
    return {s: counts[s] for s in sampler.STRATA}


def audit_g_focal_percolation(focals, ancestors_map, regime2_pairs, *, transitive_b_free_pairs=None):
    """Analyze the structural superset. Removing vertices can split its components."""
    units = [dict(r, focal_key=r[_NAME]) for r in focals]
    strata = {r["focal_key"]: r["stratum_id"] for r in units}
    components = sampler.build_focal_conflict_graph(units, ancestors_map)
    # Stratum labels affect only the sampler's final masking of mixed components.
    roots = sampler.build_focal_conflict_graph([dict(r, stratum_id="all") for r in units],
                                               ancestors_map)
    sizes = Counter(roots.values())
    largest = min(sizes, key=lambda k: (-sizes[k], k))
    mixed = {roots[n] for n in strata if components[n] == _CROSS}
    giant = Counter(strata[n] for n in strata if roots[n] == largest)
    dropped = Counter(strata[n] for n in strata if components[n] == _CROSS)

    # Rule counts can overlap. Only the adjacency sets deduplicate the union.
    neighbors = {n: set() for n in strata}
    edges, cross = {}, {}
    for field in ("M_src", "norm_stmt_sha256", "proof_skeleton_sha256", "Anc"):
        if field == "Anc":
            pairs = ((a, b) for a in strata for b in ancestors_map.get(a, ()) if b in strata)
        else:
            groups = defaultdict(list)
            for r in units:
                if r[field] is not None:
                    groups[r[field]].append(r["focal_key"])
            pairs = (pair for group in groups.values() for pair in combinations(group, 2))
        edges[field] = cross[field] = 0
        for a, b in pairs:
            neighbors[a].add(b)
            neighbors[b].add(a)
            edges[field] += 1
            cross[field] += strata[a] != strata[b]

    post, intra = {}, {}
    for s in sampler.STRATA:
        rows = [r for r in units if r["stratum_id"] == s]
        local = Counter(sampler.build_focal_conflict_graph(rows, ancestors_map).values())
        intra[s] = dict(components=len(local), largest=max(local.values(), default=0))
        keep = {n for n in strata if strata[n] == s and components[n] != _CROSS}
        raw = [(a, b) for a, b in regime2_pairs.get(s, ()) if a in keep and b in keep]
        post[s] = dict(focals=len(keep), components=len({components[n] for n in keep}),
                       regime2_pairs=len(raw), incomparable_pairs=sum(
                           a not in ancestors_map.get(b, ()) and b not in ancestors_map.get(a, ())
                           for a, b in raw))
        if transitive_b_free_pairs is not None:
            eligible = set(map(tuple, transitive_b_free_pairs[s]))
            post[s]["transitive_b_free_pairs"] = sum(pair in eligible for pair in raw)

    return dict(
        scope="Structural superset only. Qualification can split connected components.",
        focal_count=len(units), component_count=len(sizes), edges_by_rule=edges,
        cross_stratum_edges_by_rule=cross, distinct_edges=sum(map(len, neighbors.values())) // 2,
        largest_component=dict(size=sizes[largest],
                               by_stratum={s: giant[s] for s in sampler.STRATA}),
        cross_stratum_component_sizes=sorted((sizes[c] for c in mixed), reverse=True),
        cross_stratum_drops_by_stratum={s: dropped[s] for s in sampler.STRATA},
        post_drop=post, intra_stratum_only=intra,
        direct_pairwise_antichain=dict(
            scope="Focals only, with singleton module footprints. No client or family assignment.",
            method="80 rounds in stratum order, minimum remaining degree then declaration name.",
            simultaneous_lower_bound=_direct_antichain(neighbors, strata),
        ),
    )


def _check_percolation(graph):
    def vector(section, field):
        return tuple(graph[section][s][field] for s in sampler.STRATA)

    _require(
        graph["focal_count"] == 5007 and graph["component_count"] == 167
        and graph["edges_by_rule"] == dict(M_src=24945, norm_stmt_sha256=10,
                                           proof_skeleton_sha256=26, Anc=422962)
        and graph["cross_stratum_edges_by_rule"] == dict(M_src=0, norm_stmt_sha256=0,
                                                         proof_skeleton_sha256=0, Anc=303064)
        and graph["distinct_edges"] == 443190
        and graph["cross_stratum_component_sizes"] == [4610, 41, 18]
        and graph["largest_component"]["size"] == 4610
        and tuple(graph["largest_component"]["by_stratum"].values())
        == (482, 368, 266, 330, 328, 1092, 945, 799)
        and vector("post_drop", "focals") == (120, 25, 66, 46, 15, 27, 4, 35)
        and vector("post_drop", "components") == (43, 18, 35, 15, 10, 16, 2, 25)
        and vector("post_drop", "regime2_pairs") == (6, 0, 48, 0, 1, 0, 0, 0)
        and vector("post_drop", "incomparable_pairs") == (5, 0, 14, 0, 1, 0, 0, 0)
        and vector("post_drop", "transitive_b_free_pairs") == (5, 0, 8, 0, 1, 0, 0, 0)
        and vector("intra_stratum_only", "components") == (66, 50, 52, 48, 26, 33, 6, 51)
        and vector("intra_stratum_only", "largest") == (427, 236, 213, 181, 303, 1040, 928, 725)
        and tuple(graph["direct_pairwise_antichain"]["simultaneous_lower_bound"].values())
        == (80, 80, 80, 77, 77, 80, 80, 80),
        "Structural graph mismatch",
    )


# Read only the Type and instance binders from the full kernel telescope. In a
# direct-import cut the theorem itself (and parts of its conclusion) are absent.
# Each class argument indexes a carrier or a previously synthesized instance.
_S4_PROBE = """
open Lean Meta
set_option maxHeartbeats 0
set_option synthInstance.maxHeartbeats 0
set_option Elab.async false
abbrev ConstraintRow := String × Array Nat

def gateBSignature (ci : ConstantInfo) : MetaM (Nat × Array ConstraintRow) := do
  let type := ci.instantiateTypeLevelParams (ci.levelParams.map fun _ => Level.zero)
  forallTelescope type fun xs _ => do
    let mut slots := #[]
    let mut arity := 0
    let mut classes := #[]
    for x in xs do
      let d ← x.fvarId!.getDecl
      if d.type.isType then
        unless classes.isEmpty && d.type == mkSort (.succ .zero) do
          throwError "Unexpected carrier binder"
        arity := arity + 1
        slots := slots.push x
      else if d.binderInfo == .instImplicit then
        let .const cls [.zero] := d.type.getAppFn | throwError "Unexpected class head"
        let indices ← d.type.getAppArgs.mapM fun arg => do
          let some i := slots.findIdx? (· == arg) | throwError "Unexpected class argument"
          return i
        classes := classes.push (cls.toString, indices)
        slots := slots.push x
    return (arity, classes)

def gateBProbe (name src : String) (cut : Option (Nat × Array ConstraintRow)) : MetaM Unit := do
  let env ← getEnv
  let mut imports := #[]
  let (arity, classes) ← match cut with
    | some signature => do
      if env.contains name.toName || env.header.moduleNames.contains src.toName then
        throwError "Source module in predecessor cut"
      pure signature
    | none => do
      let some idx := env.getModuleIdxFor? name.toName | throwError "Missing source"
      unless env.header.moduleNames[idx.toNat]!.toString == src do throwError "Wrong source"
      imports := (env.header.moduleData[idx.toNat]!.imports.filter (!·.runtimeOnly)).map
        (·.module.toString)
      let ci ← getConstInfo name.toName
      let .thmInfo _ := ci | throwError "Expected theorem"
      gateBSignature ci
  let carriers := ["Nat", "Int", "Rat", "Real", "Bool"]
  let missing := carriers.filter fun c => !env.contains c.toName
  let mut choices : List (Array String) := [#[]]
  for _ in [:arity] do
    choices := choices.flatMap fun xs => carriers.map fun c => xs.push c
  let mut successes := #[]
  for tuple in choices do
    if tuple.any missing.contains then continue
    let mut slots := tuple.map (fun c => mkConst c.toName)
    for (cls, indices) in classes do
      let goal := mkAppN (mkConst cls.toName [.zero]) (indices.map (slots[·]!))
      check goal
      let some inst ← synthInstance? goal | break
      check inst
      unless !inst.hasMVar && (← isDefEq (← inferType inst) goal) do
        throwError "Unresolved typeclass result"
      slots := slots.push inst
    if slots.size == arity + classes.size then successes := successes.push tuple
  IO.println (Json.arr #[toJson name, toJson imports, toJson arity, toJson classes,
    toJson missing, toJson choices.length, toJson successes]).compress
"""

_S4_EDGES = """
def gateBPath (client middle target : Name) : MetaM Unit := do
  let .thmInfo c ← getConstInfo client | throwError "Missing client"
  let .thmInfo m ← getConstInfo middle | throwError "Missing intermediary"
  let edges := c.value.getUsedConstants
  unless edges.contains middle && !edges.contains target &&
      m.value.getUsedConstants.contains target do throwError "Invalid dependency path"
  IO.println (toJson [client.toString, middle.toString, target.toString]).compress
"""


def audit_s4_lean(root, declarations, direct_imports):
    """Check all nine telescopes. Both Lean heartbeat options are unlimited at zero."""
    carriers = ["Nat", "Int", "Rat", "Real", "Bool"]
    path = [_BG + suffix for suffix in (
        "sSup_le_sSup_iff_of_atoms", "mem_of_isAtom_of_le_sSup_atoms", "atomistic")]
    modules = {"Mathlib.Order.BooleanGenerators", _LIM}
    linear = ["eventually_lt_of_limsup_lt", "eventually_lt_of_lt_liminf",
              "frequently_lt_of_liminf_lt", "frequently_lt_of_lt_limsup",
              "le_limsup_of_frequently_le", "limsup_le_iff"]
    expected_signatures = {
        **{"Filter." + n: (2, [["ConditionallyCompleteLinearOrder", [1]]]) for n in linear},
        "Filter.limsup_le_limsup": (2, [["ConditionallyCompleteLattice", [0]]]),
        _BG + "isAtom": (1, [["CompleteLattice", [0]]]),
        _BG + "atomistic": (1, [["CompleteLattice", [0]], ["IsCompactlyGenerated", [0, 1]]]),
    }
    _require(declarations.keys() == expected_signatures.keys()
             and set(declarations.values()) == modules, "Wrong S4 scope")

    def probe(imports, names, signatures=None):
        src = "".join(f"import {kernel._name(m)}\n" for m in imports) + _S4_PROBE
        if signatures is None:
            src += _S4_EDGES + "#eval gateBPath " + " ".join("`" + n for n in path) + "\n"
        for name in names:
            signature = "none"
            if signatures is not None:
                arity, classes = signatures[name]
                parts = [f'("{kernel._name(cls)}", #{args})' for cls, args in classes]
                signature = f"(some ({arity}, #[{', '.join(parts)}]))"
            src += f'#eval gateBProbe "{kernel._name(name)}" "{declarations[name]}" {signature}\n'
        result = kernel._sandbox(root, ["--stdin"], 180, source=src)
        _require(result.ok and not result.stderr, "Lean S4 audit failed or timed out")
        lines = result.stdout.strip().splitlines()
        if signatures is None:
            _require(lines and json.loads(lines.pop(0)) == path, "Wrong Lean dependency path")
        _require(len(lines) == len(names), "Missing or unexpected Lean S4 receipts")
        return map(json.loads, lines)

    rows, signatures = {}, {}
    for module in (None, *sorted(modules)):
        names = sorted(n for n in declarations if module is None or declarations[n] == module)
        imports = ["Mathlib"] if module is None else direct_imports[module]
        receipts = probe(imports, names, None if module is None else signatures)
        for name, receipt in zip(names, receipts, strict=True):
            n, parents, m, classes, missing, total, successes = receipt
            _require(n == name and (m, classes) == expected_signatures[name]
                     and total == 5**m, "Wrong Lean S4 coverage or telescope")
            if module is None:
                _require(sorted(parents) == direct_imports[declarations[name]], "Wrong imports")
                signatures[name] = m, classes
                rows[name] = {"M_src": declarations[name], "arity": m, "constraints": classes}
            expected = []
            if module is None:
                if name == _BG + "isAtom":
                    expected = [["Bool"]]
                elif name != _BG + "atomistic":
                    index = classes[0][1][0]
                    expected = [list(t) for t in product(carriers, repeat=2) if t[index] != "Rat"]
            _require(successes == expected and missing == (["Rat", "Real"] if module else []),
                     "Unexpected S4 carrier synthesis")
            rows[name]["minimal_cut" if module else "full_mathlib"] = {
                "tuples_checked": total, "unavailable_carriers": missing,
                "tuples_with_available_carriers": (len(carriers) - len(missing))**m,
                "successful_tuples": successes, "first_success": next(iter(successes), None)}
    return {"lean_toolchain": kernel.LEAN_TOOLCHAIN, "dependency_path": path,
            "direct_client_to_target": False, "sandbox": "bwrap",
            "maxHeartbeats": 0, "synthInstance.maxHeartbeats": 0, "carriers": carriers,
            "direct_imports": {m: direct_imports[m] for m in sorted(modules)},
            "declarations": rows}


_S4_CENSUS = """
import Lean
import Mathlib
open Lean Meta
set_option maxHeartbeats 0
set_option maxRecDepth 20000

def good (n : Name) : Bool :=
  let s := n.toString
  !n.isInternal && !isPrivateName n && !s.startsWith "_" &&
    !s.endsWith ".rec" && !s.endsWith ".recOn" &&
    !(["._", ".match_", ".proof_", ".eq_"].any fun k => (s.splitOn k).length != 1)

partial def countHyps (expr : Expr) : MetaM Nat := do
  let rec go (e : Expr) (n : Nat) : MetaM Nat := do
    let .forallE x t tail bi := e.consumeMData | return n
    let inc := bi.isExplicit && !tail.hasLooseBVar 0 && (← isProp t)
    withLocalDecl x bi t fun v => go (tail.instantiate1 v) (n + inc.toNat)
  go expr 0

run_meta do
  let blocked : List String := __EXCLUDED__
  let env ← getEnv
  let modules := env.header.moduleNames.map toString
  let useMods := modules.map fun s => s.startsWith "Mathlib." && !blocked.contains s
  let mut s4 : NameSet := {}
  let eligible := modules.map fun m => m.startsWith "Mathlib.Order." && !blocked.contains m
  let possible := env.header.moduleData.map fun md =>
    md.imports.any (fun i => !i.runtimeOnly && i.module.toString.startsWith "Mathlib.Order.")
  let mut count := 0
  for (n, v) in env.constants.map₁ do
    let .thmInfo t := v | continue
    let some idx := env.getModuleIdxFor? n | continue
    let i := idx.toNat
    let m := modules[i]!
    if eligible[i]! && good n then
      count := count + 1
      let k ← countHyps t.type
      if k ≥ 2 then
        s4 := s4.insert n
        IO.println (Json.arr #["focal", toJson n.toString, toJson m, toJson k]).compress
  IO.println (toJson ("count", count)).compress
  for (n, v) in env.constants.map₁ do
    let .thmInfo t := v | continue
    let some idx := env.getModuleIdxFor? n | continue
    let i := idx.toNat
    if useMods[i]! && (eligible[i]! || possible[i]!) && good n then
      let deps := t.value.getUsedConstants.filter s4.contains
      unless deps.isEmpty do
        IO.println (Json.arr #["client", toJson n.toString, toJson modules[i]!,
          toJson (deps.map toString)]).compress
"""


def _recheck_s4(phase, root, excluded):
    """Rescan the S4 telescope and every possible client module independently.

    Omit axiom and fingerprint screening here. Even this relaxation must
    reproduce every stored S4 client set. Also allow import diamonds to check
    that joint cuts could not have provided a missed pair.
    """
    source = _S4_CENSUS.replace("__EXCLUDED__", json.dumps(sorted(excluded)))
    result = kernel._sandbox(root, ["--stdin"], 240, source=source)
    _require(result.ok and not result.stderr, "S4 kernel recount failed or timed out")
    counts, modules, hypotheses, callers = [], {}, {}, defaultdict(set)
    for line in result.stdout.splitlines():
        tag, *row = json.loads(line)
        if tag == "count":
            counts.append(row[0])
            continue
        name, module, data = row
        modules[name] = module
        if tag == "focal":
            hypotheses[name] = data
        else:
            _require(tag == "client", "Unexpected S4 receipt")
            for d in data:
                callers[d].add(name)
    dev = phase["dev_sentinels"]
    banned = set(dev["E_dev_decls"]).union(*dev["ancestors"].values())
    _require(counts == [12733] and len(hypotheses) == 1822
             and len(hypotheses.keys() & banned) == 164, "Independent S4 census mismatch")
    direct = phase["direct_imports"]
    closure = scan._transitive_imports(direct)
    strict, relaxed = {}, {}
    for d in hypotheses.keys() - banned:
        src = modules[d]
        pool = {c for c in callers[d] - banned
                if src == modules[c] or src in direct[modules[c]]}
        clean = {c for c in pool if src == modules[c]
                 or all(src not in closure[m] for m in direct[modules[c]])}
        if len(pool) >= 2:
            relaxed[d] = pool
        if len(clean) >= 2:
            strict[d] = clean
    stored = {f[_NAME]: {c[_NAME] for c in f["clients"]}
              for f in phase["focals"] if f["stratum_id"] == "S4"}
    pairs = list(map(tuple, phase["regime2_pairs"]["S4"]))
    _require(len(strict) == 394 and strict == stored and len(relaxed) == 403
             and _raw_pairs(strict, callers) == pairs == _raw_pairs(relaxed, callers),
             "Unaccounted S4 focal, client or ordered pair")
    return dict(clean_thms=counts[0], multi_premise=len(hypotheses),
                sentinel_lineage_exclusions=len(hypotheses.keys() & banned),
                matching_focal_client_sets=len(strict), raw_pairs=len(pairs),
                allowing_import_diamonds=dict(focals=len(relaxed), raw_pairs=len(pairs)))


def audit_s4_regime2_monotone_impossibility(phase, ancestors_map, *, root=LEAN_ENV):
    """Certify a footprint upper bound that is invariant to component splitting."""
    excluded = _preflight(root)
    pairs = list(map(tuple, phase["regime2_pairs"]["S4"]))
    clients = {r[_NAME]: {c[_NAME] for c in r["clients"]}
               for r in phase["focals"] if r["stratum_id"] == "S4"}
    modules = {r[_NAME]: r["M_src"] for r in phase["focals"] if r["stratum_id"] == "S4"}
    inc, free, footprints = _screen_pairs(pairs, clients, modules, ancestors_map)
    a, b = _BG + "isAtom", _BG + "atomistic"
    _require((len(pairs), len(inc), len(free)) == (14, 7, 6)
             and set(inc) - set(free) == {(a, b)} and footprints == {frozenset({_LIM})},
             "S4 obstruction not established")
    scope = {n: modules[n] for pair in inc for n in pair}
    lean = audit_s4_lean(root, scope, phase["direct_imports"])
    client, mid, target = lean["dependency_path"]
    edges = phase["edges"]
    shared = clients[a] & clients[b]
    exclusive = {c for c in clients[a] if b not in edges[c]}
    independent = {c for c in exclusive if b not in ancestors_map[c]}
    _require(len(clients[a]) == 5 and len(shared) == 3 and independent == {_BG + "mono"}
             and exclusive - independent == {client} and target == b
             and mid in edges[client] and b in edges[mid] and b in ancestors_map[client],
             "BooleanGenerators exclusivity mismatch")
    return dict(
        independent_kernel_recount=_recheck_s4(phase, root, excluded),
        raw_pairs=len(pairs), incomparable_pairs=len(inc), transitive_b_free_pairs=len(free),
        remaining_modules=sorted(set().union(*footprints)),
        boolean_generators=dict(A=a, B=b, clean_a_clients=len(clients[a]),
                                shared_clients=len(shared), direct_a_only=len(exclusive),
                                transitive_b_free_a_clients=sorted(independent),
                                required_exclusive_clients=2),
        lean_kernel_audit=lean, required_slots=["S4:seq:2_1", "S4:seq:2_2"],
        footprint_disjoint_slot_upper_bound=len(footprints),
        argument=(
            "Section 6 quarantines all originals and their answer-bearing descendants together. "
            "A Step 1 exclusive A client cannot reach B through its proof dependencies. "
            "Only mono remains for BooleanGenerators. Every other incomparable pair uses "
            "Mathlib.Order.LiminfLimsup. Under section 2.3 each such footprint contains that "
            "module even before adding C or clients. Qualification can remove declarations or "
            "clients, but cannot add them or erase dependency paths in the original theorem "
            "graph. For every certified subset of the 5007 structural focals, including multiple "
            "mutations per declaration, at most one of the two mandatory S4 slots can be filled. "
            "This bound holds for every subtype pair even if focal components split."
        ),
    )


def _relaxed_domains(footprints):
    """Keep just the necessary A/B footprints of the two mandatory S4 slots.

    Every other slot gets independent slack for every allowed subtype. Primary
    slack meets both floors by construction. A feasible design would project
    to a completion here, regardless of the real clients or component labels.
    """
    options = [dict(stratum_id="S4", regime_tag="2", footprint=m)
               for m in sorted(footprints, key=lambda m: sorted(m))]
    domains = {}
    for slot in sampler.canonical_slot_order():
        s, kind, tag = slot.split(":")
        if kind == "prim":
            kappa = "HD_HARDER" if int(tag) <= 12 else "HD_EASIER"
            domains[slot] = [dict(stratum_id=s, regime_tag="primary",
                                  kappa_regime=kappa, footprint=frozenset())]
        elif s == "S4" and tag in ("2_1", "2_2"):
            domains[slot] = options
        else:
            regimes = {"3": ("3a", "3b"), "4": ("4a", "4b", "4c")}.get(tag, (tag.split("_")[0],))
            domains[slot] = [dict(stratum_id=s, regime_tag=r, footprint=frozenset())
                             for r in regimes]
    return domains


def _overlap(a, b):
    return not a["footprint"].isdisjoint(b["footprint"])


def _verify_joint(footprints):
    slots = sampler.canonical_slot_order()
    domains = _relaxed_domains(footprints)
    _require(len(slots) == 240 and footprints and not _two_disjoint(footprints),
             "S4 upper bound does not force a halt")
    checked = set()
    for m3, m4 in sampler.joint_subtype_maps():
        key = tuple(m[s] for m in (m3, m4) for s in sampler.STRATA)
        _require(key not in checked, "Duplicate joint subtype pair")
        feasible = sampler.global_feasible(m3, m4, {}, (), slots, domains, _overlap)
        _require(feasible is False, "Unexpected feasible completion")
        checked.add(key)
    _require(len(checked) == 70 * 420, "Incomplete joint subtype enumeration")
    return len(checked)


def _exclusions(phase, graph):
    """Counts are events by stage. No later certification failures are imputed."""
    taxonomy = {}
    for code in sampler.EXCLUSION_TAXONOMY:
        by_stratum = dict.fromkeys(sampler.STRATA, 0)
        global_events = 0
        if code in scan._CODES:
            stage = "phase1_structural"
            by_stratum = {s: phase["summary"]["strata"][s]["exclusions"][code]
                          for s in sampler.STRATA}
        elif code == _CROSS:
            stage = "structural_superset_only"
            by_stratum = graph["cross_stratum_drops_by_stratum"]
        elif code == _TERMINAL:
            stage = "global_halt"
            global_events = 1
        else:
            stage = "not_run"
        taxonomy[code] = dict(stage=stage, per_stratum=by_stratum, global_events=global_events,
                              total=sum(by_stratum.values()) + global_events)
    _require(len(taxonomy) == 20 and taxonomy[_CROSS]["total"] == 4669,
             "Exclusion count mismatch")
    return taxonomy


def _freeze(path, log):
    """Atomic, write-once publication. Repeated verification must be byte-identical."""
    encoded = _canonical(log)
    _require(_canonical(json.loads(encoded)) == encoded, "Noncanonical exclusion log")
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(encoded)
        tmp.flush()
        os.fsync(tmp.fileno())
        assert_zero_live_dispatch()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            _require(not path.is_symlink() and path.is_file() and path.read_bytes() == encoded,
                     "Refusing to overwrite different frozen bytes")


def verify_and_build_gate_b_halt(phase1_path=DEFAULT_PHASE1_PATH,
                                 exclusion_log_out=DEFAULT_EXCLUSION_LOG_PATH, *,
                                 root=LEAN_ENV) -> dict:
    """Fail closed on drift, ambiguous evidence, or a feasible relaxed assignment."""
    root = Path(root)
    excluded = _preflight(root)
    output = Path(exclusion_log_out).expanduser()
    _require(output.name != "M14_M3_CANDIDATE_FRAME.json" and not output.is_symlink(),
             "Invalid exclusion log destination")
    phase, ancestors = _read_phase1(phase1_path)
    census = _census(phase)
    sentinels = _sentinels(phase, excluded)
    stats, module_count, free, footprints = _regime2_structure(phase, ancestors, excluded)
    proof = audit_s4_regime2_monotone_impossibility(phase, ancestors, root=root)
    graph = audit_g_focal_percolation(phase["focals"], ancestors, phase["regime2_pairs"],
                                     transitive_b_free_pairs=free)
    _check_percolation(graph)
    checked = _verify_joint(footprints)
    log = dict(
        schema_version="m14-m3-gate-b-halt-v1", protocol_version="v1.9",
        protocol_pins={**{p.name: digest for p, digest in _INPUT_PINS.items()},
                       "phase1_scan.json": PHASE1_SHA256, "mathlib_rev": kernel.MATHLIB_REV,
                       "lean_toolchain": kernel.LEAN_TOOLCHAIN, "kernel_pins": dict(kernel._PINS)},
        gate_b_verdict="HALT_" + _TERMINAL, terminal_code=_TERMINAL,
        candidate_frame_status="NOT_FROZEN_HALTED_" + _TERMINAL,
        m_joint_size=0, m_joint_total_checked=checked, census_reconciliation=census,
        E_dev_decls=sentinels, exclusion_taxonomy=_exclusions(phase, graph),
        monotone_infeasibility_certificate=dict(
            proof_1_s4_regime2_monotone=proof, proof_2_g_focal_percolation=graph,
            per_stratum_regime2_structural_summary=stats, distinct_module_sets=module_count,
            global_feasible_check=(
                "All 240 slots, empty active and disqualified sets. Only S4 Regime 2 retains "
                "A/B module conflicts. Independent options satisfy all other quotas and floors."
            ),
        ),
        safety_and_blindness_attestation=dict(
            **{k: int(v) for k, v in scan._OFFLINE.items()}, efficacy_evaluations_performed=0,
            nollm_enum_runs=0, beacon_queries_performed=0, sealed_holdout_bytes_accessed=0,
            private_witnesses_exported=0,
        ),
    )
    _preflight(root)
    _freeze(output, log)
    return log


def main():
    log = verify_and_build_gate_b_halt()
    summary = {k: log[k] for k in ("gate_b_verdict", "m_joint_size", "m_joint_total_checked")}
    summary["exclusion_log_sha256"] = sha256(_canonical(log)).hexdigest()
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
