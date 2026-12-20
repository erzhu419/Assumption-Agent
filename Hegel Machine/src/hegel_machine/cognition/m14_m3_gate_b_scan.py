"""Private, offline Phase 1 structural inventory for M14 M3 Gate B.

Run with python -B -m hegel_machine.cognition.m14_m3_gate_b_scan.
Only aggregate counts go to stdout. This inventory predates witness,
guard-menu, replay and allocation checks and is never a candidate frame.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import tempfile
from time import perf_counter

from . import m14_lean_kernel as kernel, m14_m3_sampler as sampler
from .m14_m1_lean_runner import assert_zero_live_dispatch


LEAN_ENV = kernel.LEAN_ENV
_HERE = Path(__file__).resolve().parent
_DOCS = _HERE.parents[2] / "docs/architecture"
_PRIVATE = Path.home() / ".cache/m14-m3/gate_b_private"
_SUMMARY = _DOCS / "M14_M3_SUPPLY_SCREENING_SUMMARY.json"
_INVENTORY = _DOCS / "M14_M3_EXCLUSION_INVENTORY.json"
_EXTRACT = _HERE / "lean/BprrM3Extract.lean"
_INPUT_PINS = {
    _HERE / "m14_m1_streams.py": "d3755b7e639393e83ab48076a58c3282b4e12c9706c35a82564eb69396301250",
    _HERE / "m14_m2b_families.py": "2c82e897054fa3bda4691fcd9761e432b5bf37f3245ee793cbd65438cbbeaf6e",
    _INVENTORY: "67e79a77c335f221e041df65c0048947fa0151b1789d29b0e869e6e8b914115d",
    _SUMMARY: "78f84f2d3f8e3ac47b5dedd21a37a9549dbf52baaf442ee6eae38d26c8f605b6",
}
_OFFLINE = {
    "M14_ALLOW_LIVE_LLM": "0", "PYTHONDONTWRITEBYTECODE": "1",
    "CODEX_ROUTER_BACKUP_AUTO_REDEEM": "0", "AUTHORIZED_LIVE_DISPATCHES": "0",
}


def _preflight(root):
    assert_zero_live_dispatch()
    for key, value in _OFFLINE.items():
        if os.environ.setdefault(key, value) != value:
            raise RuntimeError(f"Offline scan requires {key}={value}")
    kernel._pins(LEAN_ENV)
    if root != LEAN_ENV:
        kernel._pins(root)
    for path, digest in _INPUT_PINS.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Gate B pin mismatch for {path.name}")
    return tuple(sorted(sampler.load_excluded_34_modules(_INVENTORY)))


def _lean(root, source):
    """Small, trusted development-only probes in the original read-only sandbox."""
    result = kernel._sandbox(root, ["--stdin"], 90, source=source)
    if not result.ok or result.stderr or "declaration uses 'sorry'" in result.stdout:
        raise RuntimeError("Development extraction failed\n" + result.diagnostic)
    return result.stdout


def _helper(imports):
    return "".join(f"import {m}\n" for m in imports) + _EXTRACT.read_text(encoding="utf-8")


def _norm_hash(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True).encode()).hexdigest()


def _skeleton_hash(dag):
    """Expand an ordered proof DAG without losing repeated visits to shared terms."""
    if not dag:
        return None
    lengths = []
    for node in dag:
        lengths.append(1 if isinstance(node, str) else sum(lengths[i] for i in node))
    if lengths[-1] <= 500_000:
        seq, stack = [], [len(dag) - 1]
        while stack:
            node = dag[stack.pop()]
            if isinstance(node, str):
                seq.append(node)
            else:
                stack.extend(reversed(node))
        return sampler.compute_proof_skeleton_sha256(seq)
    return _stream_skeleton_hash(dag)


def _stream_skeleton_hash(dag):
    """Byte-identical streaming form of the sampler for exceptionally large trees."""
    assert_zero_live_dispatch()
    # Cache only short fragments. Each encoded leaf includes its leading comma.
    cache = []
    for node in dag:
        if isinstance(node, str):
            part = b"," + json.dumps(node, ensure_ascii=True).encode()
        elif all(cache[i] is not None for i in node):
            part = b"".join(cache[i] for i in node)
        else:
            part = None
        cache.append(part if part is not None and len(part) <= 65536 else None)
    h, first, stack = sha256(b"["), True, [len(dag) - 1]
    while stack:
        i = stack.pop()
        if cache[i] is None:
            stack.extend(reversed(dag[i]))
        elif cache[i]:
            h.update(cache[i][int(first):])
            first = False
    h.update(b"]")
    return h.hexdigest()


def _historical_sources():
    """Materialize the twelve independent stream/epoch cuts without M1 query audits."""
    from types import FunctionType

    from . import m14_m1_streams as m1

    class SourceTheory(m1._Theory):
        def finish(self, first, second):
            # M1's remaining work computes query digests and payment routes.
            return m1.M1StreamSpec(self.stream_id, "historical", self.size, tuple(self.imports),
                                   self.imports, self.base, (first, second), (), ())

    # Give each pinned builder its own globals. Do not patch the M1 module,
    # cache or classes, even temporarily.
    for stream_id in m1.MAIN_STREAM_IDS[:4]:
        builder = m1._BUILDERS[stream_id]
        build = FunctionType(builder.__code__, {**builder.__globals__, "_Theory": SourceTheory})
        stream = build(stream_id, 16)
        for epoch in range(3):
            pool = stream.decls_for_epoch(epoch)
            header, = {d.header for d in pool.values()}
            order = m1.canonical_topo_order(pool, {n: d.cut for n, d in pool.items()})
            yield header, {n: pool[n].source for n in order}


def _fork_sources(spec):
    """Render both clients, clean and trap proofs, and whole-statement refutations."""
    from textwrap import indent

    from .m14_m2b_families import premise_prefix, typed_binders

    name = spec.name
    args = tuple(n for n, _ in spec.variables)
    hs = ("h", "h2")[:len(spec.premises)]
    variables, premises, conclusion = spec.variables, spec.premises, spec.conclusion
    declarations = {}

    def add(suffix, goal, body):
        n = name + suffix
        declarations[n] = f"theorem {n} : {goal} := by\n" + indent(body, "  ")

    def refute(suffix, vs, ps, result, negative):
        # The original mutated target is the full operand of Not in this type.
        target = premise_prefix(vs, ps) + " " + result
        point = " ".join(f"({x})" for x in negative)
        goal = f"((fun {typed_binders(vs)} => {result}) {point})"
        proof = (f"intro h; exact (by decide +kernel : ¬ {goal}) "
                 f"(@h {point}" + " (by decide +kernel)" * len(ps) + ")")
        add(suffix, f"¬ ({target})", proof)

    if spec.result:
        sort, expr = spec.result
        variables = (*variables, ("out", sort))
        premises = (*premises, "out = " + expr)
        conclusion = conclusion.replace("out", f"({expr})")
        refute("_literal", spec.variables, spec.premises, conclusion, spec.negative[:-1])
    refute("_deleted", variables, premises, spec.conclusion, spec.negative)

    names = (*args, "out", *hs, "heq", "g") if spec.result else (*args, *hs, "g")
    intro = "intro " + " ".join(names) + "\n" + ("subst out\n" if spec.result else "")
    for suffix, (_, fmt, params), elim in (("", spec.exact, "g"), ("_trap", spec.trap, spec.trap_elim)):
        guard = fmt.format(*params.split())
        target = premise_prefix(variables, premises, guard) + " " + spec.conclusion
        add(suffix, target, intro + spec.proof.replace("hguard", elim))

    guard = spec.exact[1].format(*spec.exact[2].split())
    if spec.result:
        via = (*args, f"({expr})", *hs, "rfl")
        first_ps, first_hs = (*spec.premises, guard), (*hs, "g")
    else:
        via = (*args, *hs)
        first_ps, first_hs = (guard, *spec.premises), ("g", *hs)
    first = premise_prefix(spec.variables, first_ps) + " " + conclusion
    second = premise_prefix(spec.variables, (*spec.premises, f"¬ ({conclusion})")) + f" ¬ ({guard})"
    intro1 = "intro " + " ".join((*args, *first_hs)) + "\n"
    intro2 = "intro " + " ".join((*args, *hs, "failC", "g")) + "\n"
    use = f"have viaRepair := @{name} {' '.join(via)} (g)\n"
    add("_apply", first, intro1 + use + "exact viaRepair")
    add("_diagnose", second, intro2 + use + "exact failC viaRepair")
    # M2-B also freezes a body-only repair of the first client and a replay
    # of the second client through this repaired law.
    add("_pure", first, intro1 + spec.proof.replace("hguard", "g"))
    via_first = f"have viaRepair := @{name}_pure {' '.join((*args, *first_hs[:-1]))} ({first_hs[-1]})\n"
    add("_via_first", second, intro2 + via_first + "exact failC viaRepair")
    return declarations


_DEV_REFS = """
open Lean
def devRefs (excluded m1 m2 decls : Array String) : CoreM Unit := do
  let env ← getEnv
  let keep := fun (c : Name) (restricted : Bool) => Id.run do
    let some (.thmInfo _) := env.find? c | return false
    let some i := env.getModuleIdxFor? c | return false
    let m := env.header.moduleNames[i.toNat]!.toString
    return m.startsWith "Mathlib." && !m.startsWith "Mathlib.Init." &&
      (!restricted || excluded.contains m)
  let registry := fun (laws : Array String) => do
    let names ← laws.mapM fun s => do return (← getConstInfo s.toName).name
    return (names.filter (keep · false)).map toString
  let mut refs : NameSet := {}
  for d in decls do
    let ci ← getConstInfo d.toName
    let some value := ci.value? | throwError "Missing development declaration body"
    if ci.type.hasSorry || value.hasSorry then throwError "Unproved development declaration"
    for c in ci.type.getUsedConstants ++ value.getUsedConstants do
      if keep c true then refs := refs.insert c
  let rows := #[← registry m1, ← registry m2, refs.toList.toArray.map toString]
  IO.println ("M14_DEV " ++ (toJson rows).compress)
"""


def extract_dev_sentinels(root=LEAN_ENV) -> dict:
    """Compile the pinned public fixtures and union only direct, kernel-owned references."""
    excluded = _preflight(root)

    from . import m14_m1_streams as m1, m14_m2b_families as m2

    laws1 = {law for row in m1.PROVENANCE_REGISTRY.values()
             for laws in row.get("base_laws", {}).values() for law in laws}
    laws2 = {law for row in m2.M2B_PROVENANCE_REGISTRY.values() for law in row["lemma_origins"]}
    headers = "\n".join("import " + m for m in sorted(excluded))
    jobs = [(headers, {}, sorted(laws1), sorted(laws2), None)]
    jobs.extend((header, pool, [], [], "compiled_m1_h1_h4") for header, pool in _historical_sources())
    families = {}
    for family_id in m2.M2B_FAMILY_IDS:
        header = m2.M2B_PROVENANCE_REGISTRY[family_id]["entry_import"]
        for spec in m2._SPECS[family_id]:
            families.setdefault(header, {}).update(_fork_sources(spec))
    jobs.extend((header, pool, [], [], "compiled_m2b_f1_f8") for header, pool in families.items())

    def compile_job(job):
        header, pool, first, second, tag = job
        args = " ".join("#" + json.dumps(arr, ensure_ascii=False)
                        for arr in (sorted(excluded), first, second, list(pool)))
        src = "\n".join(["import Lean", header, "set_option Elab.async false",
                         "set_option linter.unusedVariables false", *pool.values(), _DEV_REFS,
                         f"#eval devRefs {args}", ""])
        out = _lean(root, src)
        row, = [json.loads(s.removeprefix("M14_DEV ")) for s in out.splitlines()
                if s.startswith("M14_DEV ")]
        return zip(("registry_m1_i1_i4", "registry_m2b_f1_f8", tag), row, strict=True)

    provenance = {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        for rows in workers.map(compile_job, jobs):
            for tag, names in rows:
                for name in names:
                    provenance.setdefault(name, set()).add(tag)
    return {"E_dev_decls": sorted(provenance),
            "provenance": {n: sorted(provenance[n]) for n in sorted(provenance)}}


def _transitive_imports(direct):
    """Memoize the full closure, including paths through non-Mathlib modules."""
    closure = {}

    def visit(module):
        if module not in closure:
            imports = set(direct[module])
            for child in direct[module]:
                imports.update(visit(child))
            closure[module] = imports
        return closure[module]

    for module in direct:
        visit(module)
    return closure


def _clean_cut(src, client, direct, transitive):
    return src == client or (
        src in direct[client] and all(src not in transitive[m] for m in direct[client] if m != src)
    )


def _regime2(clients, callers):
    """Ordered structural pairs in one stratum, before a third role is chosen."""
    uses = defaultdict(set)
    for focal, eligible in clients.items():
        for c in eligible:
            uses[c].add(focal)
    pairs = []
    for a, eligible in clients.items():
        if len(eligible) < 4:
            continue
        shared = Counter(b for c in eligible for b in uses[c] if a != b)
        for b, count in shared.items():
            # A client failing B's cut might still directly use B.
            if count >= 2 and len(eligible - callers[b] - {b}) >= 2:
                pairs.append((a, b))
    return sorted(pairs)


def _compile(root, work):
    """Compile only the additive helper, with no Mathlib import or input data."""
    (work / _EXTRACT.name).write_bytes(_EXTRACT.read_bytes())
    result = kernel._sandbox(
        root, ["--root=/helper", "-o", "/helper/BprrM3Extract.olean",
               "-c", "/helper/gate.c", "/helper/BprrM3Extract.lean"],
        45, helper=work, compile_helper=True,
    )
    if not result.ok or result.stdout or result.stderr:
        raise RuntimeError("Scanner compilation failed\n" + result.diagnostic)
    subprocess.run([kernel._TOOLCHAIN / "bin/leanc", "-O3", "-shared", "-o", "gate.so", "gate.c"],
                   cwd=work, check=True, timeout=60, env={"TMPDIR": str(work)})


def _command(root, work, imports, excluded, restrict_to):
    """Mirror M1's PID-1 sandbox for wait4 accounting, with only read-only mounts."""
    driver = "import BprrM3Extract\n" + "".join(f"import {s}\n" for s in imports)
    driver += "#gateBEnvironment\ndef main : IO Unit := BprrM3Extract.scanMain "
    driver += f"#{json.dumps(excluded)} #{json.dumps(restrict_to)}\n"
    (work / "Driver.lean").write_text(driver, encoding="utf-8")
    lean = "/lean/bin/lean"
    loader = "/lib64/ld-linux-x86-64.so.2"
    cmd = [
        str(kernel._BWRAP), "--unshare-all", "--as-pid-1", "--die-with-parent", "--new-session",
        "--cap-drop", "ALL", "--clearenv", "--hostname", "lean",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "PATH", "/lean/bin",
        "--setenv", "LEAN_PATH", ":".join(["/helper", *("/deps/" + p for p in kernel._PACKAGES)]),
        "--dev-bind", "/dev/urandom", "/dev/urandom", "--ro-bind", loader, loader,
        "--ro-bind", str(kernel._TOOLCHAIN / "bin/lean"), lean,
        "--ro-bind", str(kernel._TOOLCHAIN / "lib/lean"), "/lean/lib/lean",
        "--symlink", lean, "/proc/1/exe", "--symlink", "1", "/proc/self",
    ]
    for k, v in _OFFLINE.items():
        cmd.extend(["--setenv", k, v])
    for name in ("libpthread.so.0", "libdl.so.2", "libm.so.6", "libc.so.6", "librt.so.1"):
        lib = "/lib/x86_64-linux-gnu/" + name
        cmd.extend(["--ro-bind", lib, lib])
    for pkg in kernel._PACKAGES:
        lib = root / ".lake/packages" / pkg / ".lake/build/lib"
        if lib.resolve(strict=True) != lib or not lib.is_dir():
            raise RuntimeError(f"Invalid library path for {pkg}")
        cmd.extend(["--ro-bind", str(lib), "/deps/" + pkg])
    return [*cmd, "--ro-bind", str(work), "/helper", "--remount-ro", "/", "--chdir", "/",
            "--", lean, "-j10", "-s65536", "-t0", "--load-dynlib=/helper/gate.so",
            "--run", "/helper/Driver.lean"]


def _read(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Truncated Lean scan")
    return json.loads(line)


def _batch(proc, mode, indices):
    for start in range(0, len(indices), 64):
        batch = indices[start:start+64]
        proc.stdin.write(json.dumps([mode, batch]).encode() + b"\n")
        proc.stdin.flush()
        for i in batch:
            yield i, _read(proc)


def _ancestors(edges, source):
    seen = {source}
    todo = [source]
    while todo:
        for target in edges[todo.pop()]:
            if target not in seen:
                seen.add(target)
                todo.append(target)
    seen.remove(source)
    return seen


_CODES = (
    "EXC_M1_M2B_EXCLUDED", "EXC_NONSTANDARD_AXIOM", "EXC_HYP_LT2",
    "EXC_DEPENDENT_HYP_BINDER", "EXC_EXCLUSION_BRIDGE", "EXC_NO_CLEAN_CLIENT",
)


class _Census:
    """Keep the full dependency graph independent of role eligibility."""

    def __init__(self, proc, excluded):
        n_modules, n_theorems = _read(proc)
        self.direct, self.strata = {}, {}
        for _ in range(n_modules):
            m, stratum, parents = _read(proc)
            self.direct[m] = set(parents)
            self.strata[m] = stratum
        self.module_index = {m: i for i, m in enumerate(self.direct)}
        modules = list(self.direct)
        self.names, self.module, self.hypotheses = [], {}, {}
        self.exclusions = {s: dict.fromkeys(_CODES, 0) for s in sampler.STRATA}
        self.safe, self.clean = set(), set()
        self.total = self.excluded = 0
        raw = []
        self.counts = Counter()
        for _ in range(n_theorems):
            name, i, clean, safe, hyps, edges = _read(proc)
            mod = modules[i]
            self.names.append(name)
            self.module[name] = mod
            raw.append(edges)
            if not clean:
                continue
            self.total += 1
            s = self.strata[mod]
            if mod in excluded:
                self.excluded += 1
                self.exclusions[s]["EXC_M1_M2B_EXCLUDED"] += 1
                continue
            self.clean.add(name)
            if safe:
                self.safe.add(name)
            if s == "Other":
                continue
            self.counts[s] += 1
            if not safe:
                self.exclusions[s]["EXC_NONSTANDARD_AXIOM"] += 1
            elif hyps is None:
                self.exclusions[s]["EXC_HYP_LT2"] += 1
            elif len(hyps["nondep"]) < 2:
                self.exclusions[s]["EXC_DEPENDENT_HYP_BINDER"] += 1
            else:
                self.hypotheses[name] = hyps
        self.index = {n: i for i, n in enumerate(self.names)}
        if len(self.index) != n_theorems or len(modules) != n_modules:
            raise RuntimeError("Ambiguous kernel identifier")
        self.callers, self.edges = defaultdict(set), {}
        ambient = {n for n, m in self.module.items() if m.startswith("Mathlib.Init.")}
        for u, indices in zip(self.names, raw, strict=True):
            deps = [self.names[i] for i in indices]
            if u in self.clean:
                for v in deps:
                    self.callers[v].add(u)
            self.edges[u] = () if u in ambient else tuple(v for v in deps if v not in ambient)

    def reconcile(self):
        frozen = json.loads(_SUMMARY.read_bytes())
        expected = frozen["reconciliation"]
        if (self.total != expected["total_mathlib_non_aux_theorems"]
                or self.excluded != expected["excluded_34_m1_m2b_module_theorems"]
                or len(self.clean) != expected["screened_non_excluded_theorems"]
                or sum(self.counts.values()) != expected["selected_8_strata_theorems"]
                or self.counts != {s["id"]: s["thms_total"] for s in frozen["strata"]}):
            raise RuntimeError(f"160b census mismatch: {self.total}, {self.excluded}, {self.counts}")

    def stratum(self, name):
        return self.strata[self.module[name]]

    def identity(self, name):
        return dict(fully_qualified_decl_name=name, M_src=self.module[name],
                    fan_in=len(self.callers.get(name, ())))

    def query(self, proc, mode, names):
        for i, data in _batch(proc, mode, [self.index[n] for n in sorted(names)]):
            yield self.names[i], data

    def hashes(self, proc, mode, names):
        for n, (stmt, dag) in self.query(proc, mode, names):
            if stmt is None and mode != "route":
                raise RuntimeError("Missing normalized statement")
            yield n, dict(norm_stmt_sha256=_norm_hash(stmt) if stmt is not None else None,
                          proof_skeleton_sha256=_skeleton_hash(dag))

    def cuts(self):
        transitive = _transitive_imports(self.direct)
        result = {}
        for n, users in self.callers.items():
            if n in self.safe:
                eligible = {c for c in users if c in self.safe and _clean_cut(
                    self.module[n], self.module[c], self.direct, transitive)}
                if eligible:
                    result[n] = eligible
        return result


def _screen(proc, census, dev):
    """Screen the union of roles once. Keep every intermediate in D_thm."""
    names = dev["E_dev_decls"]
    ancestors = {n: sorted(_ancestors(census.edges, n)) for n in names}
    banned = set(names).union(*ancestors.values())
    sentinels = dict(census.hashes(proc, "sentinel", names))
    statements = {row["norm_stmt_sha256"] for row in sentinels.values()}
    skeletons = {row["proof_skeleton_sha256"] for row in sentinels.values()} - {None}

    def matches(row):
        return (row["norm_stmt_sha256"] in statements
                or row["proof_skeleton_sha256"] in skeletons)

    cuts = census.cuts()
    # Screen every possible role. For the large majority that cannot match
    # any sentinel, avoid expanding their proof trees until client eligibility
    # is known. Hash *all* surviving focal proofs, even for dual-role clients.
    endpoints = set(cuts).union(census.hypotheses)
    for users in cuts.values():
        endpoints.update(users)
    for n, row in census.hashes(proc, "route", endpoints - banned):
        if matches(row):
            banned.add(n)
    for n in list(cuts):
        cuts[n].difference_update(banned)
        if n in banned or not cuts[n]:
            del cuts[n]

    survivors = {}
    for n in census.hypotheses:
        exc = census.exclusions[census.stratum(n)]
        if n in banned:
            exc["EXC_EXCLUSION_BRIDGE"] += 1
        elif len(cuts.get(n, ())) < 2:
            exc["EXC_NO_CLEAN_CLIENT"] += 1
        else:
            survivors[n] = cuts[n]
    focal_hashes = dict(census.hashes(proc, "hash", survivors))
    if any(map(matches, focal_hashes.values())):
        raise RuntimeError("Inconsistent sentinel screening")
    dev["ancestors"] = ancestors
    dev["fingerprints"] = {n: dict(census.identity(n), **row) for n, row in sentinels.items()}
    return survivors, focal_hashes, cuts


def _focals(proc, census, survivors, hashes):
    details = {}
    clients = {c for eligible in survivors.values() for c in eligible}
    for c, (target, nodes, counts) in census.query(proc, "client", clients):
        digest = kernel._target_digest({"target_repr": target, "target_context": []})
        details[c] = (dict(census.identity(c), expected_type_digest=digest, expr_nodes=nodes),
                      dict(counts))
    result = []
    for n, (depth, levels, ty, val, pp) in census.query(proc, "focal", survivors):
        src = census.module[n]
        s = census.stratum(n)
        eligible = []
        for c in survivors[n]:
            info, counts = details[c]
            other = sorted(d for d in census.edges[c] if d != n and d in survivors
                           and census.stratum(d) == s)
            eligible.append(dict(
                info, same_module=src == census.module[c], other_focal_deps=other,
                same_mod_deps_count=counts[census.module_index[src]] - 1,
            ))
        eligible.sort(key=lambda c: (-c["fan_in"], c["expected_type_digest"],
                                     c["fully_qualified_decl_name"]))
        h = census.hypotheses[n]
        result.append(dict(
            census.identity(n), **hashes[n], stratum_id=s, binder_count=h["count"],
            kernel_dep_depth=depth, level_params=levels, nondep_prop_hyp_indices=h["nondep"],
            dependent_prop_hyp_indices=h["dependent"], same_mod_type_deps=sorted(ty),
            same_mod_val_deps=sorted(val), direct_imports_of_M_src=sorted(census.direct[src]),
            num_type_vars=h["numTypes"], has_inst_binders=h["hasInst"], type_pp=pp,
            clients=eligible,
        ))
    return sorted(result, key=lambda r: (r["stratum_id"], r["M_src"], r["fully_qualified_decl_name"]))


def _inventory(census, dev, focals, survivors, cuts):
    """Keep all clean pairs so later assignments can test their own module footprint.

    The disjoint count uses the union of *all* structural focal modules. A route
    can be in the larger pool but only disjoint for some future assignments.
    """
    by_stratum = defaultdict(list)
    focal_modules = {f["M_src"] for f in focals}
    for f in focals:
        by_stratum[f["stratum_id"]].append(f)
    routes, disjoint = Counter(), Counter()
    endpoints = set(cuts)
    for u, users in cuts.items():
        s = census.stratum(u)
        routes[s] += len(users)
        endpoints.update(users)
        if census.module[u] not in focal_modules:
            disjoint[s] += sum(census.module[c] not in focal_modules for c in users)
    pairs, strata = {}, {}
    for s in sampler.STRATA:
        rows = by_stratum[s]
        units = {r["fully_qualified_decl_name"]: survivors[r["fully_qualified_decl_name"]]
                 for r in rows}
        pairs[s] = _regime2(units, census.callers)
        exclusions = census.exclusions[s]
        if (sum(exclusions.values()) - exclusions["EXC_M1_M2B_EXCLUDED"] + len(rows)
                != census.counts[s]):
            raise RuntimeError(f"Unreconciled exclusions in {s}")
        strata[s] = dict(
            clean_thms=census.counts[s], exclusions=exclusions, total=len(rows),
            zero_same_mod_deps=sum(not (f["same_mod_type_deps"] or f["same_mod_val_deps"])
                                   for f in rows),
            clean_fan_in_ge2=sum(f["fan_in"] >= 2 for f in rows),
            distinct_modules=len({f["M_src"] for f in rows}),
            regime2_pairs=len(pairs[s]), regime3a_clean_routes=disjoint[s],
            regime3a_before_module_filter=routes[s],
        )
    summary = dict(
        total_mathlib_thms=census.total, excluded_34_thms=census.excluded,
        s1_s8_clean_thms=sum(census.counts.values()), sentinel_count=len(dev["E_dev_decls"]),
        strata=strata, regime3a_other_clean_routes=disjoint["Other"],
        regime3a_other_before_module_filter=routes["Other"],
    )
    return dict(
        schema_version="m14-m3-gate-b-private-phase1-v1", mathlib_rev=kernel.MATHLIB_REV,
        pins={p.name: h for p, h in _INPUT_PINS.items()}, caller_cap=None, summary=summary,
        dev_sentinels=dev, focals=focals, regime2_pairs=pairs,
        regime3a_clean_clients={u: sorted(users) for u, users in cuts.items()},
        regime3a_disjoint_from=sorted(focal_modules),
        route_declarations={n: census.identity(n) for n in endpoints},
        direct_imports={m: sorted(imports) for m, imports in census.direct.items()},
    )


def _projected_ancestors(edges, selected):
    """Project only after following every dependency, including private intermediates.

    Retire each cached closure after its last parent. The order of a batch or
    the iteration order of Lean's constant map cannot affect the output bytes.
    """
    from graphlib import TopologicalSorter

    deps, todo = {}, list(selected)
    uses = Counter()
    while todo:
        n = todo.pop()
        if n not in deps:
            deps[n] = edges[n]
            uses.update(edges[n])
            todo.extend(edges[n])
    graph = TopologicalSorter({n: sorted(deps[n]) for n in sorted(deps)})
    cached = {}
    for n in graph.static_order():
        ancestors = set()
        for child in deps[n]:
            if child in selected:
                ancestors.add(child)
            ancestors.update(cached[child])
            uses[child] -= 1
            if not uses[child]:
                del cached[child]
        if uses[n]:
            cached[n] = ancestors
        if n in selected:
            yield n, sorted(ancestors)


def _write_private(path, inventory, edges):
    # The reachable-pair table can dwarf the rest of the inventory. Stream it
    # directly into a private atomic replacement, releasing finished closures.
    selected = inventory["route_declarations"].keys()
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                     delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write("{")
            for key, obj in sorted(inventory.items()):
                out.write(json.dumps(key) + ":")
                json.dump(obj, out, sort_keys=True, separators=(",", ":"))
                out.write(",")
            out.write('"edges":{')
            for i, n in enumerate(sorted(selected)):
                if i:
                    out.write(",")
                out.write(json.dumps(n) + ":" + json.dumps(sorted(selected & edges[n])))
            out.write('},"ancestors_map":{')
            for i, (n, ancestors) in enumerate(_projected_ancestors(edges, selected)):
                if i:
                    out.write(",")
                out.write(json.dumps(n) + ":" + json.dumps(ancestors, separators=(",", ":")))
            out.write("}}\n")
            out.flush()
            os.fsync(out.fileno())
            assert_zero_live_dispatch()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _private_path(output):
    path = Path(output).expanduser().resolve()
    if (path.is_relative_to(_HERE.parents[3])
            or any((p / ".git").exists() for p in path.parents)):
        raise ValueError("The private scan output must be outside Git worktrees")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def _collect(root, work, imports, excluded, restrict_to, dev):
    _compile(root, work)
    command = _command(root, work, imports, excluded, restrict_to)
    with tempfile.TemporaryFile(dir=work) as err, subprocess.Popen(
        command, cwd="/", env={}, start_new_session=True, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=err,
    ) as proc:
        try:
            census = _Census(proc, excluded)
            if not restrict_to:
                census.reconcile()
            survivors, hashes, cuts = _screen(proc, census, dev)
            focals = _focals(proc, census, survivors, hashes)
            proc.stdin.write(b"done\n")
            proc.stdin.flush()
            if proc.stdout.read(1) or proc.wait(timeout=30) or err.tell():
                raise RuntimeError("Lean scanner reported diagnostics")
        finally:
            if proc.poll() is None:
                proc.kill()
    return _inventory(census, dev, focals, survivors, cuts), census.edges


def scan(output=_PRIVATE / "phase1_scan.json", *, root=LEAN_ENV):
    """Write a private inventory and return aggregate statistics only."""
    started = perf_counter()
    excluded = _preflight(root)
    path = _private_path(output)
    dev = extract_dev_sentinels(root)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".gate_b_") as work:
        inventory, edges = _collect(root, Path(work), ["Mathlib"], excluded, [], dev)
    _write_private(path, inventory, edges)
    peak = max(resource.getrusage(who).ru_maxrss
               for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return dict(inventory["summary"], wall_seconds=round(perf_counter() - started, 3),
                peak_rss_kib=peak)


def main(argv=None):
    _preflight(LEAN_ENV)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_PRIVATE / "phase1_scan.json")
    args = parser.parse_args(argv)
    print(json.dumps(scan(args.output), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
