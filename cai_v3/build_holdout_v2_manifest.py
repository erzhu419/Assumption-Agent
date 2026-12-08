#!/usr/bin/env python3
"""Freeze Holdout-v2 from header eligibility, import graphs, and lookup-only Lean checks."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
if str(PACKAGE.parent) not in sys.path:
    sys.path.insert(0, str(PACKAGE.parent))

from cai_v2.build_holdout_manifest import (
    _extract_import_names, _transitive_imports_from_seeds, probe_exact_names_in_effective_header,
)
from cai_v2.lean_backend import ALLOWED_TRUST_AXIOMS, parse_file_preamble_and_theorems, select_safe_extra_imports
from cai_v2.upstream_dag import LEAN_SRC, UpstreamDAGIndex, strip_lean_comments

MANIFEST_PATH = PACKAGE / "holdout_v2_manifest.json"
AUDIT_PATH = PACKAGE / "holdout_v2_visibility_audit.json"
DEV_PATH = PACKAGE.parent / "cai_v2" / "holdout_manifest_v1.json"
DEV_SHA = "40b4f6ae9ed375995cbd17b92021acb3e323a766d1ff73232f82fd2089870d07"
ARMS = ("B0_Plus", "Flat_Strong", "Flat_BridgeAssist", "CTMR_v3", "CTMR_v3_NoMorphism", "CTMR_v3_NoMacro")
CONTRASTS = [[f"CTMR_v3_vs_{arm}", "CTMR_v3", arm] for arm in ARMS if arm != "CTMR_v3"]
ORDERINGS = ("source", "reversed", "perm1", "perm2", "perm3")
CANDIDATES = {
    "H1_Arith_DivMod_Order": (
        "Init/Data/Int/DivMod/Lemmas.lean", "Init/Data/Int/Order.lean", "Init/Data/Int/Gcd.lean", "Init/PropLemmas.lean",
        "Init/Data/Nat/Basic.lean", "Init/Data/Int/Linear.lean", "Init/SimpLemmas.lean", "Init/Data/Nat/Gcd.lean",
    ),
    "H2_Bitwise_MachineInt": (
        "Init/Data/UInt/Lemmas.lean", "Init/Data/SInt/Lemmas.lean", "Init/Data/UInt/Bitwise.lean", "Init/Data/SInt/Bitwise.lean",
        "Init/Data/BitVec/Bitblast.lean", "Init/Data/Nat/Bitwise/Lemmas.lean", "Init/Data/Int/Bitwise/Lemmas.lean", "Init/Data/BitVec/Folds.lean",
    ),
    "H3_Range_String_Specs": (
        "Init/Data/Range/Polymorphic/NatLemmas.lean", "Init/Data/Range/Polymorphic/IntLemmas.lean",
        "Init/Data/Range/Polymorphic/Lemmas.lean", "Init/Data/String/Lemmas/Splits.lean",
        "Init/Data/String/Lemmas/Pattern/TakeDrop/Basic.lean", "Init/Data/String/Basic.lean",
        "Init/Data/String/Lemmas/Order.lean", "Init/Data/String/Lemmas/IsEmpty.lean",
    ),
    "H4_Std_Maps_Sets": (
        "Std/Data/HashMap/Lemmas.lean", "Std/Data/HashSet/Lemmas.lean", "Std/Data/TreeMap/Lemmas.lean", "Std/Data/TreeSet/Lemmas.lean",
        "Std/Data/DTreeMap/Raw/Lemmas.lean", "Std/Data/HashMap/RawLemmas.lean", "Std/Data/TreeMap/Raw/Lemmas.lean", "Std/Data/TreeSet/Raw/Lemmas.lean",
    ),
    "H5_Std_Ext_Quotient_Maps": (
        "Std/Data/ExtDHashMap/Lemmas.lean", "Std/Data/ExtDTreeMap/Lemmas.lean", "Std/Data/ExtTreeMap/Lemmas.lean", "Std/Data/ExtTreeSet/Lemmas.lean",
        "Std/Data/DHashMap/RawLemmas.lean", "Std/Data/DHashMap/Internal/WF.lean", "Std/Data/DTreeMap/Internal/WF/Lemmas.lean", "Std/Do/SPred/DerivedLaws.lean",
    ),
}
# Lexical carrier overlap, extending v1's List/Array/Vector tag by Dev-v2's carrier families.
DEV_CARRIERS = (
    "List", "Array", "Vector", "Nat", "Int", "Fin", "Option", "Sum", "Bool", "BitVec",
    "UInt8", "UInt16", "UInt32", "UInt64", "USize", "Int8", "Int16", "Int32", "Int64", "ISize",
    "ByteArray", "Char", "String", "Rat", "DHashMap", "DTreeMap", "ExtHashMap", "ExtHashSet",
)
CARRIER_PATTERN = re.compile(r"\b(?:" + "|".join(DEV_CARRIERS) + r")\b")


def json_sha(doc):
    return hashlib.sha256(json.dumps(doc, indent=2, allow_nan=False).encode()).hexdigest()


def payload_sha(doc):
    """V1 digest convention. The hash field itself is omitted."""
    payload = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    return json_sha(payload)


def dev_manifest():
    doc = json.loads(DEV_PATH.read_text())
    if doc.get("manifest_sha256") != DEV_SHA or payload_sha(doc) != DEV_SHA:
        raise ValueError("Invalid frozen Dev-v2 reference manifest")
    return doc


def dev_paths(dev):
    return set(dev["excluded_dev_and_sanity_modules"]) | {m["module"] for m in dev["modules"]}


def permutations(module_name):
    seq = list(range(20))
    out = {"source": seq, "reversed": seq[::-1]}
    for key, seed in zip(ORDERINGS[2:], (101, 202, 303)):
        sha = hashlib.sha256(f"{module_name}:{seed}".encode()).digest()
        shuffled = seq.copy()
        random.Random(int.from_bytes(sha, "big")).shuffle(shuffled)
        out[key] = shuffled
    return out


def parse_candidate(rel, max_cands=200):
    """Reconstruct the candidate header without local commands belonging to omitted macros."""
    meta, rows = parse_file_preamble_and_theorems(rel, max_cands=max_cands)
    if not meta:
        return meta, []
    preamble = meta["preamble_decls"]
    i = len(preamble)
    while i and re.fullmatch(r"(?:open|set_option)\s+.*\s+in", preamble[i - 1]):
        i -= 1
    if i != len(preamble):
        source = strip_lean_comments((LEAN_SRC / rel).read_text())
        scoped_macro = r"(?m)^\s*" + r"\s+".join(map(re.escape, preamble[i:])) + r"\s+macro\s"
        if re.search(scoped_macro, source):
            del preamble[i:]
    # Some Lean sources contain quoted theorem generators. Their antiquotations
    # are not declarations. Keep concrete interfaces in original source order.
    interfaces = [{k: v for k, v in r.items() if k != "gold"} for r in rows if "$" not in r["sig"]]
    # The frozen sanitizer maps both "." and "_" to "_". Preserve the first
    # alias and rename later collisions at the declaration head only.
    aliases = set()
    for i, row in enumerate(interfaces):
        alias = row["clean_name"]
        if alias in aliases:
            prefix = "theorem " + alias
            if not row["sig"].startswith(prefix):
                raise ValueError(f"Unexpected declaration head for {row['fq_name']}")
            token = hashlib.sha256(f"{i}:{row['fq_name']}".encode()).hexdigest()
            row["clean_name"] = "_holdout_" + token
            row["sig"] = "theorem " + row["clean_name"] + row["sig"][len(prefix):]
        aliases.add(row["clean_name"])
    return meta, interfaces


def probe_names(meta, extra, names):
    # The v1 diagnostic validator pins each #check to a physical Lean line.
    flat = dict(meta)
    for key in ("imports", "preamble_decls"):
        flat[key] = [line for item in meta.get(key, []) for line in item.split("\n")]
    return probe_exact_names_in_effective_header(flat, extra, names, chunk_size=25)


def load_verified_manifest(path=MANIFEST_PATH):
    path = Path(path)
    doc = json.loads(path.read_text())
    audit = None
    if path.resolve() == MANIFEST_PATH.resolve():
        audit = json.loads(AUDIT_PATH.read_text())
        if not isinstance(audit, dict):
            raise ValueError("Malformed Holdout-v2 visibility audit")
    return validate_manifest(doc, audit)


def validate_manifest(doc, audit):
    if doc.get("manifest_sha256") != payload_sha(doc):
        raise ValueError("Holdout-v2 manifest SHA-256 mismatch")
    if audit is not None and doc["visibility_audit_sha256"] != json_sha(audit):
        raise ValueError("Holdout-v2 visibility audit SHA-256 mismatch")
    dev = dev_manifest()
    excluded = dev_paths(dev)
    modules = doc["modules"]
    if (doc["dev_v2_manifest_sha256"] != DEV_SHA or doc["excluded_dev_and_sanity_modules"] != sorted(excluded)
            or any(m["module"] in excluded for m in modules)):
        raise ValueError("Dev-v1 / Dev-v2 exclusion violation")
    if ([doc["total_families"], doc["total_modules"], doc["total_targets"]] != [5, 20, 400]
            or Counter(m["family"] for m in modules) != {f: 4 for f in CANDIDATES}
            or len({m["module"] for m in modules}) != 20 or len({m["label"] for m in modules}) != 20):
        raise ValueError("Invalid Holdout-v2 cohort shape")
    if (doc["preregistered_orderings"] != list(ORDERINGS) or doc["preregistered_arms"] != list(ARMS)
            or doc["fixed_contrast_family"] != CONTRASTS):
        raise ValueError("Invalid confirmation design")
    seen = {t["fq_name"] for m in dev["modules"] for t in m["targets"]}
    for m in modules:
        rel = m["module"]
        module_name = rel.removesuffix(".lean").replace("/", ".")
        if (rel not in CANDIDATES[m["family"]] or module_name != m["module_name"]
                or m["label"] != module_name.replace(".", "_") or m["leak_hits"] != 0
                or m["leak_checked"] < 20 or m["eligible_selected"] != 20
                or m["orderings"] != permutations(module_name)
                or [t["idx"] for t in m["targets"]] != list(range(20))):
            raise ValueError(f"Invalid module specification: {rel}")
        if m["source_sha256"] != hashlib.sha256((LEAN_SRC / rel).read_bytes()).hexdigest():
            raise ValueError(f"Frozen Lean source SHA-256 mismatch for {rel}")
        if len({t["clean_name"] for t in m["targets"]}) != 20:
            raise ValueError(f"Duplicate clean declaration names for {rel}")
        for t in m["targets"]:
            if t["fq_name"] in seen:
                raise ValueError(f"Repeated target name: {t['fq_name']}")
            seen.add(t["fq_name"])
            fields = ("in_dev_upstream_dag", "in_dev_effective_header", "never_exposed_in_dev", "touches_dev_carrier_type")
            if (any(type(t[key]) is not bool for key in fields)
                    or t["never_exposed_in_dev"] != (not (t["in_dev_upstream_dag"] or t["in_dev_effective_header"]))):
                raise ValueError(f"Invalid exposure record: {t['fq_name']}")
    return doc


def select_modules(dev):
    excluded = dev_paths(dev)
    modules, headers, skipped = [], {}, []
    for family, paths in CANDIDATES.items():
        selected = 0
        for rel in paths:
            if rel in excluded:
                raise ValueError(f"Dev module in Holdout-v2 candidate pool: {rel}")
            meta, rows = parse_candidate(rel)
            if len(rows) < 20:
                reason = f"parsed={len(rows)} < 20"
            else:
                extra, audit = select_safe_extra_imports(meta, rows[:55])
                eligible = audit["eligible_rows"]
                if len(eligible) >= 20:
                    # Positive name control in an isolated lookup environment. This
                    # import is never part of a stream header or its extra_imports.
                    owner_meta = dict(is_module=True, imports=["import " + meta["module_name"]])
                    exported = probe_names(owner_meta, [], [r["fq_name"] for r in eligible])
                    eligible = [r for r in eligible if r["fq_name"] in exported]
                reason = (f"header_ok={audit['header_ok']}, leak_hits={audit['leak_hits']}/{audit['leak_checked']}, "
                          f"eligible={len(eligible)}")
                if audit["header_ok"] and audit["leak_hits"] == 0 and len(eligible) >= 20:
                    name = meta["module_name"]
                    label = name.replace(".", "_")
                    targets = []
                    for i, row in enumerate(eligible[:20]):
                        interface = " ".join([row["fq_name"], row["sig"], *row["section_vars"]])
                        targets.append(dict(idx=i, name=row["name"], fq_name=row["fq_name"],
                                            clean_name=row["clean_name"], section_vars_count=len(row["section_vars"]),
                                            touches_dev_carrier_type=bool(CARRIER_PATTERN.search(interface))))
                    modules.append(dict(family=family, label=label, module=rel, module_name=name, extra_imports=extra,
                                        source_sha256=hashlib.sha256((LEAN_SRC / rel).read_bytes()).hexdigest(),
                                        leak_hits=0, leak_checked=audit["leak_checked"], eligible_selected=20,
                                        orderings=permutations(name), targets=targets))
                    headers[label] = (meta, extra)
                    print(f"Selected {family} {rel} ({reason})", flush=True)
                    selected += 1
                    if selected == 4:
                        break
                    continue
            skipped.append(dict(family=family, module=rel, reason=reason))
            print(f"Skipped {rel} ({reason})", flush=True)
        if selected != 4:
            raise ValueError(f"{family} supplied only {selected}/4 eligible modules")
    return modules, headers, skipped


def dev_exposure(dev, modules, names):
    headers = {}
    dev_modules = {m["module"]: m for m in dev["modules"]}
    dag_modules, dag_decls = set(), set()
    dev_target_names = {t["fq_name"] for m in dev["modules"] for t in m["targets"]}
    for rel in sorted(dev_paths(dev)):
        meta, rows = parse_file_preamble_and_theorems(rel, max_cands=70)
        if not meta:
            raise ValueError(f"Missing Dev source for {rel}")
        if rel in dev_modules:
            extra = dev_modules[rel]["extra_imports"]
        else:
            # Same Dev-v1 candidate window and effective header as the original runs.
            extra, audit = select_safe_extra_imports(meta, rows)
            if not audit["header_ok"] or audit["leak_hits"]:
                raise ValueError(f"Failed to reconstruct Dev effective header: {rel}")
            dev_target_names.update(row["fq_name"] for row in rows)
        if dev_target_names.intersection(names):
            raise ValueError(f"Dev target name repeated in Holdout-v2: {sorted(dev_target_names.intersection(names))}")
        index = UpstreamDAGIndex(rel, meta["imports"], max_depth=4, max_files=80)
        dag_modules.update(index.indexed_modules)
        dag_decls.update(e["name"] for e in index.entries)
        headers[rel] = (meta, extra)

    resolved = set()
    by_header = {}
    for rel, (meta, extra) in headers.items():
        visible = probe_names(meta, extra, names)
        resolved.update(visible)
        by_header[rel] = len(visible)
        print(f"Dev header {rel}: {len(visible)}/400 names", flush=True)
    totals = Counter()
    for m in modules:
        for t in m["targets"]:
            fq = t["fq_name"]
            t["in_dev_upstream_dag"] = fq in dag_decls or m["module_name"] in dag_modules
            t["in_dev_effective_header"] = fq in resolved
            t["never_exposed_in_dev"] = not (t["in_dev_upstream_dag"] or t["in_dev_effective_header"])
        for key, count_key in [
            ("in_dev_upstream_dag", "dev_dag_exposed_targets"), ("in_dev_effective_header", "dev_header_exposed_targets"),
            ("never_exposed_in_dev", "never_exposed_in_dev_targets"), ("touches_dev_carrier_type", "shared_dev_carrier_targets"),
        ]:
            m[count_key] = sum(t[key] for t in m["targets"])
            totals[key] += m[count_key]
    return dict(in_dev_upstream_dag_targets=totals["in_dev_upstream_dag"],
                in_dev_effective_header_targets=totals["in_dev_effective_header"],
                never_exposed_in_dev_targets=totals["never_exposed_in_dev"],
                dev_header_resolved_by_dev_module=by_header)


def visibility_audit(dev, modules, headers, skipped):
    owner = {t["fq_name"]: m["label"] for m in modules for t in m["targets"]}
    names = list(owner)
    if len(names) != 400:
        raise ValueError("Expected exactly 400 distinct Holdout-v2 target names")
    exposure = dev_exposure(dev, modules, names)
    source, effective, exact = {}, {}, {}
    own, exact_edges = {}, []
    cache = {}
    for m in modules:
        label = m["label"]
        meta, extra = headers[label]
        for matrix, imports in ((source, meta["imports"]), (effective, meta["imports"] + extra)):
            trans = _transitive_imports_from_seeds(_extract_import_names(imports), cache)
            matrix[label] = [p["module_name"] for p in modules if p != m and p["module_name"] in trans]
        visible = probe_names(meta, extra, names)
        own[label] = sorted(fq for fq in visible if owner[fq] == label)
        if own[label]:
            raise ValueError(f"Own-stream leak under {label}: {own[label]}")
        exact[label] = dict(sorted(Counter(owner[fq] for fq in visible).items()))
        for peer, n in exact[label].items():
            exact_edges.append(dict(consumer=label, visible_peer=peer, resolved_target_count=n))
        print(f"Holdout header {label}: 0/20 own leaks, {len(visible)} peer names", flush=True)
    shared = [f"{m['label']}:{t['fq_name']}" for m in modules for t in m["targets"] if t["touches_dev_carrier_type"]]
    return dict(
        schema_version=3, dev_v2_manifest_sha256=DEV_SHA, total_modules=20, total_targets=400,
        chunk_size=25, owner_import_lookup_verified_targets=sum(len(m["targets"]) for m in modules),
        header_adapter="Omit macro-local open/set_option ... in and unexpanded antiquotations. Rename colliding declaration aliases using SHA-256 of source ordinal:fq_name",
        total_own_stream_leak_hits=sum(m["leak_hits"] for m in modules),
        total_own_stream_exact_name_leaks=sum(map(len, own.values())), own_stream_exact_leaks_by_module=own,
        dev_exposure_summary=exposure,
        carrier_overlap_summary=dict(shared_dev_carrier_targets=len(shared), strict_unseen_carrier_targets=400-len(shared),
                                     shared_dev_carrier_names=shared, carrier_types=list(DEV_CARRIERS)),
        source_import_edges_count=sum(map(len, source.values())), source_import_visibility_by_module=source,
        effective_header_import_edges_count=sum(map(len, effective.values())), effective_header_visibility_by_module=effective,
        exact_name_peer_edges_count=len(exact_edges), exact_name_peer_visibility_by_module=exact, exact_name_peer_edges=exact_edges,
        skipped_candidates=skipped,
    )


def atomic_write(path, doc):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", encoding="utf-8", delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(doc, out, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    dev = dev_manifest()
    modules, headers, skipped = select_modules(dev)
    audit = visibility_audit(dev, modules, headers, skipped)
    manifest = dict(
        schema_version=3, cohort="Holdout-v2", dev_v2_manifest_sha256=DEV_SHA,
        excluded_dev_and_sanity_modules=sorted(dev_paths(dev)),
        allowed_trust_axioms=sorted(ALLOWED_TRUST_AXIOMS), principal_system="CTMR_v3",
        protocol_regime="independent_module_streams_with_complete_reset",
        preregistered_arms=list(ARMS), preregistered_orderings=list(ORDERINGS), fixed_contrast_family=CONTRASTS,
        permutation_protocol="Fisher-Yates shuffle with Python Random seeded by the big-endian SHA-256 of UTF-8 module_name:seed (101,202,303)",
        carrier_overlap_rule="Whole carrier token in qualified name, statement signature, or active section variables",
        dev_carrier_types=list(DEV_CARRIERS),
        budget=dict(profile="wall_only_5s", wall_cap_s=5.0, per_req_cap_s=5.0, max_calls=200, max_atoms=None),
        acceptance_gates=dict(cluster_bootstrap_replicates=20000, seed=20260419, simultaneous_contrasts=5,
                              system_value_min_pp_vs_each_flat=5, system_value_simul_lower_bound_exclusive=0,
                              min_joint_positive_families=4, min_family_pp=-0.5, min_control_H1_pp=-0.5,
                              min_joint_positive_lofo=5, min_joint_positive_orderings=5,
                              ablation_95pct_lower_bound_exclusive=0),
        visibility_audit_sha256=json_sha(audit), total_families=5, total_modules=20, total_targets=400, modules=modules,
    )
    manifest["manifest_sha256"] = payload_sha(manifest)
    validate_manifest(manifest, audit)
    atomic_write(AUDIT_PATH, audit)
    atomic_write(MANIFEST_PATH, manifest)
    load_verified_manifest()
    print(f"Verified {MANIFEST_PATH.name} {manifest['manifest_sha256']} (20 modules, 400 targets, 0 own leaks)", flush=True)


if __name__ == "__main__":
    main()
