#!/usr/bin/env python3
"""Zero-Prover Pre-Freeze Stage 2B Holdout Manifest & Visibility Matrix Builder (`R2-P0-02`).

Executes ZERO theorem proving! Performs ONLY fail-closed:
  1. Eligibility & combined-import leakage audit (`0` target leaks, 100% standalone elaboration
     fidelity under exact section/namespace variable scopes so ALL 5 permutations are valid!).
  2. Exact 5-Family × 4-Module × 20-Target = 400-Target cohort freeze (ZERO `List`/`Array`/`Vector`
     overlap in Family 2 & Family 4; `Init/Data/Vector/Lemmas.lean` permanently excluded!).
  3. Dev Exposure Audit: distinguishes targets never appearing in any Dev module's upstream DAG
     from targets visible as background upstream lemmas during Dev.
  4. 20×20 Cross-Module Import Visibility Matrix certifying the declared Independent-Module-Streams
     with Complete Reset evaluation regime (6 Pro Max §4.2).
  5. Frozen 5-Ordering Permutations (`source`, `reversed`, `perm_101`, `perm_202`, `perm_303`)
     over ALL 400 targets + Frozen 100-Target Track-2 Neural Panel (`5` per module by SHA-256 hash).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from cai_v2.lean_backend import (
    ALLOWED_TRUST_AXIOMS,
    parse_file_preamble_and_theorems,
    select_safe_extra_imports,
)
from cai_v2.run_dev_a9_control import DEV_MODULES
from cai_v2.upstream_dag import LEAN_SRC, UpstreamDAGIndex, _extract_clean_imports, _mod_to_path

# Pristine 5-Family Unseen Holdout Candidates (4 primary + deterministic same-family backup if <20 eligible)
FAMILY_CANDIDATES: Dict[str, List[Tuple[str, str]]] = {
    "F1_Arithmetic_Fin": [
        ("Nat_MinMax", "Init/Data/Nat/MinMax.lean"),
        ("Int_Lemmas", "Init/Data/Int/Lemmas.lean"),
        ("Fin_Lemmas", "Init/Data/Fin/Lemmas.lean"),
        ("Nat_Lemmas", "Init/Data/Nat/Lemmas.lean"),
        ("Int_DivMod", "Init/Data/Int/DivMod/Lemmas.lean"),
        ("Int_Order", "Init/Data/Int/Order.lean"),
        ("Nat_Div", "Init/Data/Nat/Div/Lemmas.lean"),
    ],
    "F2_Pure_ADT_Bool_Logic": [
        ("Option_Lemmas", "Init/Data/Option/Lemmas.lean"),
        ("Sum_Lemmas", "Init/Data/Sum/Lemmas.lean"),
        ("Bool_Basic", "Init/Data/Bool.lean"),
        ("Option_Monadic", "Init/Data/Option/Monadic.lean"),
        ("Function_Basic", "Init/Data/Function.lean"),
        ("Sat_CNF_Sat", "Std/Sat/CNF/Sat.lean"),
        ("Sat_CNF_Entails", "Std/Sat/CNF/Entails.lean"),
        ("Control_Lawful", "Init/Control/Lawful/Basic.lean"),
    ],
    "F3_BitVec_MachineInt": [
        ("BitVec_Lemmas", "Init/Data/BitVec/Lemmas.lean"),
        ("BitVec_Bootstrap", "Init/Data/BitVec/Bootstrap.lean"),
        ("UInt_IntToBV", "Init/Data/UInt/IntToBitVec.lean"),
        ("SInt_IntToBV", "Init/Data/SInt/IntToBitVec.lean"),
        ("Nat_Bitwise", "Init/Data/Nat/Bitwise/Lemmas.lean"),
        ("Int_Bitwise", "Init/Data/Int/Bitwise/Lemmas.lean"),
    ],
    "F4_Unseen_Wrapper_Carriers": [
        ("ByteArray_Lemmas", "Init/Data/ByteArray/Lemmas.lean"),
        ("Char_Lemmas", "Init/Data/Char/Lemmas.lean"),
        ("String_Lemmas", "Init/Data/String/Lemmas/Basic.lean"),
        ("Rat_Lemmas", "Init/Data/Rat/Lemmas.lean"),
        ("String_Order", "Init/Data/String/Lemmas/Order.lean"),
        ("String_IsEmpty", "Init/Data/String/Lemmas/IsEmpty.lean"),
        ("String_Splits", "Init/Data/String/Lemmas/Splits.lean"),
        ("String_PosRaw", "Init/Data/String/PosRaw.lean"),
    ],
    "F5_Std_Data_Maps_Sets": [
        ("Std_DHashMap", "Std/Data/DHashMap/Lemmas.lean"),
        ("Std_DTreeMap", "Std/Data/DTreeMap/Lemmas.lean"),
        ("Std_ExtHashMap", "Std/Data/ExtHashMap/Lemmas.lean"),
        ("Std_ExtHashSet", "Std/Data/ExtHashSet/Lemmas.lean"),
        ("Std_TreeMap", "Std/Data/TreeMap/Lemmas.lean"),
        ("Std_HashSet", "Std/Data/HashSet/Lemmas.lean"),
        ("Std_HashMap", "Std/Data/HashMap/Lemmas.lean"),
        ("Std_TreeSet", "Std/Data/TreeSet/Lemmas.lean"),
    ],
}

EXCLUDED_DEV_MODULES = {rel for _, rel in DEV_MODULES} | {"Init/Data/Vector/Lemmas.lean"}
TARGET_N_PER_MOD = 20
MODS_PER_FAMILY = 4


def _transitive_imports(mod_name: str, cache: Dict[str, Set[str]]) -> Set[str]:
    if mod_name in cache:
        return cache[mod_name]
    seen: Set[str] = set()
    stack = [mod_name]
    while stack:
        cur = stack.pop()
        p = _mod_to_path(cur)
        if not p.exists():
            continue
        for sub in _extract_clean_imports(p.read_text(encoding="utf-8", errors="ignore")):
            if sub not in seen:
                seen.add(sub)
                stack.append(sub)
    cache[mod_name] = seen
    return seen


def main() -> None:
    print("=== BUILDING FROZEN STAGE 2B HOLDOUT MANIFEST (ZERO PROVER EXECUTION!) ===", flush=True)

    # 1. Build Dev upstream exposure sets (to honestly report Dev background exposure!)
    dev_upstream_modules: Set[str] = set()
    dev_upstream_decl_names: Set[str] = set()
    for _, rel in DEV_MODULES:
        m_dev, _ = parse_file_preamble_and_theorems(rel, max_cands=5)
        ud = UpstreamDAGIndex(rel, m_dev.get("imports", []), max_depth=4, max_files=80)
        dev_upstream_modules.update(ud.indexed_modules)
        for e in ud.entries:
            dev_upstream_decl_names.add(e["name"])
    print(f"Dev upstream index surface: {len(dev_upstream_modules)} modules, {len(dev_upstream_decl_names)} decls", flush=True)

    # 2. Fail-closed eligibility & leakage audit per family (strictly same-family backups only!)
    selected_modules: List[dict] = []
    skipped_candidates: List[dict] = []

    for fam, cands in FAMILY_CANDIDATES.items():
        picked = 0
        for label, rel in cands:
            if picked >= MODS_PER_FAMILY:
                break
            assert rel not in EXCLUDED_DEV_MODULES, f"Contamination error: {rel} in Dev/Vector set!"
            meta, rows = parse_file_preamble_and_theorems(rel, max_cands=80)
            if len(rows) < TARGET_N_PER_MOD:
                skipped_candidates.append({"family": fam, "label": label, "module": rel, "reason": f"parsed_lt_{TARGET_N_PER_MOD}:{len(rows)}"})
                continue
            extra_imports, aud = select_safe_extra_imports(meta, rows[: min(len(rows), 55)])
            if not aud.get("header_ok") or aud.get("leak_hits", 1) > 0 or len(aud.get("eligible_rows", [])) < TARGET_N_PER_MOD:
                skipped_candidates.append({
                    "family": fam, "label": label, "module": rel,
                    "reason": f"header_ok={aud.get('header_ok')},leak={aud.get('leak_hits')}/{aud.get('leak_checked')},elig={len(aud.get('eligible_rows', []))}",
                })
                print(f"  [SKIP] {fam}/{label} ({rel}): {skipped_candidates[-1]['reason']}", flush=True)
                continue

            elig = aud["eligible_rows"][:TARGET_N_PER_MOD]
            mod_name = rel.removesuffix(".lean").replace("/", ".")
            # Build exact 5 orderings over indices 0..19 (source, reversed, 3 deterministic seeded permutations)
            orderings: Dict[str, List[int]] = {
                "source": list(range(TARGET_N_PER_MOD)),
                "reversed": list(reversed(range(TARGET_N_PER_MOD))),
            }
            for seed in (101, 202, 303):
                rng = random.Random(f"{mod_name}:{seed}")
                perm = list(range(TARGET_N_PER_MOD))
                rng.shuffle(perm)
                orderings[f"perm_{seed}"] = perm

            # Pre-select exact 5 targets for Track-2 neural panel via deterministic SHA-256 hash rank
            hash_ranked = sorted(
                range(TARGET_N_PER_MOD),
                key=lambda idx: hashlib.sha256(f"{rel}:{elig[idx]['fq_name']}".encode("utf-8")).hexdigest(),
            )
            neural_panel_indices = sorted(hash_ranked[:5])

            targets_meta = []
            dev_bg_exposed_cnt = 0
            for idx, r in enumerate(elig):
                in_dev_bg = (r["fq_name"] in dev_upstream_decl_names) or (mod_name in dev_upstream_modules)
                if in_dev_bg:
                    dev_bg_exposed_cnt += 1
                targets_meta.append({
                    "idx": idx,
                    "name": r["name"],
                    "fq_name": r["fq_name"],
                    "clean_name": r["clean_name"],
                    "section_vars_count": len(r.get("section_vars", [])),
                    "in_dev_upstream_background": in_dev_bg,
                    "in_track2_neural_panel": idx in neural_panel_indices,
                })

            rec = {
                "family": fam,
                "label": label,
                "module": rel,
                "module_name": mod_name,
                "extra_imports": extra_imports,
                "leak_hits": aud["leak_hits"],
                "leak_checked": aud["leak_checked"],
                "eligible_selected": len(elig),
                "dev_background_exposed_targets": dev_bg_exposed_cnt,
                "orderings": orderings,
                "track2_neural_panel_indices": neural_panel_indices,
                "targets": targets_meta,
            }
            selected_modules.append(rec)
            picked += 1
            print(
                f"  [LOCK] {fam:26s} | {label:16s} | N={len(elig)} | leak={aud['leak_hits']}/{aud['leak_checked']} "
                f"| extra={extra_imports} | dev_bg={dev_bg_exposed_cnt}/{len(elig)}",
                flush=True,
            )
        assert picked == MODS_PER_FAMILY, f"Family {fam} only picked {picked}/{MODS_PER_FAMILY} modules!"

    # 3. 20x20 Cross-Module Import Visibility Matrix
    imp_cache: Dict[str, Set[str]] = {}
    mod_names = [m["module_name"] for m in selected_modules]
    cross_edges: List[dict] = []
    vis_matrix: Dict[str, List[str]] = {}
    for m in selected_modules:
        mn = m["module_name"]
        trans = _transitive_imports(mn, imp_cache)
        imported_peers = [other for other in mod_names if other != mn and other in trans]
        vis_matrix[m["label"]] = imported_peers
        for peer in imported_peers:
            cross_edges.append({"consumer": mn, "imports_peer": peer})

    manifest = {
        "schema_version": 1,
        "protocol_regime": "independent_module_streams_with_complete_reset",
        "excluded_dev_and_sanity_modules": sorted(EXCLUDED_DEV_MODULES),
        "allowed_trust_axioms": sorted(ALLOWED_TRUST_AXIOMS),
        "principal_system": "CTMR_Flat",
        "secondary_scheduler_extension": "CTMR_Robust",
        "preregistered_arms": [
            "B0_Plus",
            "Flat_Strong",
            "Flat_BridgeAssist",
            "Core_FrozenSched",
            "CTMR_NoWormhole",
            "CTMR_NoMacro",
            "CTMR_Flat",
            "CTMR_Robust",
        ],
        "budgets": {
            "primary_wall_only_s": [1.0, 3.0, 5.0, 10.0],
            "primary_wall_only_nonbinding_max_calls": 200,
            "request_budget_curve_calls": [8, 20, 40],
            "continuity_joint_budget": {"wall_cap_s": 5.0, "max_calls": 20},
        },
        "acceptance_gates": {
            "system_value_pp_vs_strongest_flat": 5.0,
            "scheduler_value_vs_ctmr_flat": {"min_solve_pp": 2.0, "or_min_capped_time_reduction_pct": 10.0, "noninferiority_margin_pp": -2.0},
            "breadth": {"min_positive_families": 4, "min_family_floor_pp": -5.0, "min_positive_orderings": 4, "min_ordering_floor_pp": -2.0},
            "cluster_bootstrap_replicates": 20000,
        },
        "total_families": len(FAMILY_CANDIDATES),
        "total_modules": len(selected_modules),
        "total_targets": sum(m["eligible_selected"] for m in selected_modules),
        "track2_neural_panel_total": sum(len(m["track2_neural_panel_indices"]) for m in selected_modules),
        "modules": selected_modules,
    }

    vis_audit = {
        "regime": "independent_module_streams_with_complete_reset",
        "note": "Each module stream starts fresh with complete reset between modules and between order replicas. Cross-module background import edges below are disclosed transparently; global cross-module concatenated stream experiments require an import-antichain subset.",
        "total_modules": len(selected_modules),
        "total_targets": manifest["total_targets"],
        "total_leak_hits": sum(m["leak_hits"] for m in selected_modules),
        "total_dev_background_exposed_targets": sum(m["dev_background_exposed_targets"] for m in selected_modules),
        "never_in_dev_upstream_targets": manifest["total_targets"] - sum(m["dev_background_exposed_targets"] for m in selected_modules),
        "cross_module_import_edges_count": len(cross_edges),
        "cross_module_import_edges": cross_edges,
        "visibility_by_module": vis_matrix,
        "skipped_candidates": skipped_candidates,
    }

    man_path = WT / "cai_v2/holdout_manifest_v1.json"
    vis_path = WT / "cai_v2/holdout_visibility_audit.json"
    man_txt = json.dumps(manifest, indent=2)
    man_sha = hashlib.sha256(man_txt.encode("utf-8")).hexdigest()
    manifest["manifest_sha256"] = man_sha
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    vis_path.write_text(json.dumps(vis_audit, indent=2), encoding="utf-8")

    print("-" * 100, flush=True)
    print(f"FROZEN HOLDOUT MANIFEST -> {man_path} (N={manifest['total_targets']}, track2={manifest['track2_neural_panel_total']}, sha256={man_sha[:16]})", flush=True)
    print(f"VISIBILITY AUDIT        -> {vis_path} (leak={vis_audit['total_leak_hits']}, dev_bg={vis_audit['total_dev_background_exposed_targets']}/{manifest['total_targets']}, cross_edges={len(cross_edges)})", flush=True)


if __name__ == "__main__":
    main()
