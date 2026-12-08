#!/usr/bin/env python3
"""Zero-Prover Pre-Freeze Stage 2B Holdout Manifest & Three-Layer Visibility Audit Builder (`R2-P0-02` + `Codex P0-5 / P1-7`).

Executes ZERO theorem proving! Performs ONLY fail-closed:
  1. Eligibility & combined-import leakage audit (`0` own-stream target leaks, 100% standalone
     elaboration fidelity under exact section/namespace variable scopes so ALL 5 permutations are valid!).
  2. Exact 5-Family × 4-Module × 20-Target = 400-Target cohort freeze with exact module paths and
     target names strictly disjoint from Dev (`List`/`Array`) and excluded `Vector/Lemmas.lean`.
     Targets mentioning previously seen carrier names (`List`/`Array`/`Vector`, e.g., `ByteArray`/`String`
     conversion lemmas in F4) are explicitly tagged `touches_dev_carrier_type=true` for stratified reporting.
  3. Dual Dev Exposure Audit:
       - `in_dev_upstream_dag`      : visible in Dev's bounded upstream retrieval DAG
       - `in_dev_effective_header`  : resolvable under ANY of the 5 Dev modules' reconstructed effective
                                      Lean headers (`build_header(dev_meta, dev_extra_imports)`)
       - `never_exposed_in_dev`     : false for BOTH flags above!
  4. Three-Layer 20×20 Cross-Module Visibility Matrix:
       - `source_import_visibility`           : transitive source-file imports
       - `effective_header_import_visibility` : transitive source + frozen `extra_imports`
       - `exact_name_peer_visibility`         : actual Lean 4.35.0 `#check @_root_.<peer_fq_name>`
                                                resolution under each consumer's effective header!
  5. Frozen 5-Ordering Permutations (`source`, `reversed`, `perm_101`, `perm_202`, `perm_303`)
     over ALL 400 targets + Frozen 100-Target Track-2 Neural Panel (`5` per module by SHA-256 hash).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from cai_v2.lean_backend import (
    ALLOWED_TRUST_AXIOMS,
    build_header,
    parse_file_preamble_and_theorems,
    run_lean_json,
    select_safe_extra_imports,
)
from cai_v2.run_dev_a9_control import DEV_MODULES
from cai_v2.upstream_dag import UpstreamDAGIndex, _extract_clean_imports, _mod_to_path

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
DEV_CARRIER_PAT = re.compile(r"\b(List|Array|Vector)\b")


def _transitive_imports_from_seeds(seeds: Sequence[str], cache: Dict[str, Set[str]]) -> Set[str]:
    out: Set[str] = set()
    for seed in seeds:
        if seed not in cache:
            seen: Set[str] = set()
            stack = [seed]
            while stack:
                cur = stack.pop()
                p = _mod_to_path(cur)
                if not p.exists():
                    continue
                for sub in _extract_clean_imports(p.read_text(encoding="utf-8", errors="ignore")):
                    if sub not in seen:
                        seen.add(sub)
                        stack.append(sub)
            cache[seed] = seen
        out.add(seed)
        out.update(cache[seed])
    return out


def _extract_import_names(imp_lines: Sequence[str]) -> List[str]:
    # Delegate to shared `_extract_clean_imports` so `import all Init.Core` parses as `Init.Core` (`Codex P1-5`!)
    return _extract_clean_imports("\n".join(imp_lines))


def _split_lean_name_components(name: str) -> Tuple[str, ...]:
    """Split a Lean 4 hierarchical identifier into structured name components preserving `«...»` segments!

    So `Option.«forall»` -> `("Option", "forall")` == `Option.forall`, whereas
    `Toy.«a.b»` -> `("Toy", "a.b")` != `("Toy", "a", "b")` (`Toy.a.b`) (`Codex P1`!).
    """
    s = name.strip()
    if s.startswith("_root_."):
        s = s[len("_root_."):]
    parts: List[str] = []
    buf: List[str] = []
    in_g = False
    for ch in s:
        if ch == "«":
            in_g = True
        elif ch == "»":
            in_g = False
        elif ch == "." and not in_g:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return tuple(parts)


def probe_exact_names_in_effective_header(
    meta: dict,
    extra_imports: Sequence[str],
    fq_names: Sequence[str],
    timeout_s: float = 45.0,
    chunk_size: int = 25,
) -> Set[str]:
    """Exact ground-truth Lean 4.35.0 visibility check: returns the subset of `fq_names` that resolve
    cleanly via `#check @_root_.<fq_name>` under `build_header(meta, extra_imports)` (ZERO proving!).

    Chunks queries into batches of `chunk_size` (well below Lean's default error cap) and asserts
    fail-closed that EVERY queried line produced an explicit diagnostic (`information` or `error`)!
    """
    from concurrent.futures import ThreadPoolExecutor

    hdr = build_header(meta, extra_imports, max_heartbeats=400000)

    def _run_chunk(chunk: Sequence[str]) -> Set[str]:
        lines: List[str] = list(hdr) + [""]
        line_to_fq: Dict[int, str] = {}
        for fq in chunk:
            ln_no = len(lines) + 1
            lines.append(f"#check @_root_.{fq}")
            line_to_fq[ln_no] = fq
        code = "\n".join(lines) + "\n"
        rc, diags, _, _, timed_out = run_lean_json(code, timeout_s=timeout_s)
        if timed_out:
            raise RuntimeError(f"FAIL-CLOSED visibility probe timed out on {meta.get('module_name')}")
        if rc not in (0, 1) or (rc != 0 and not diags):
            raise RuntimeError(
                f"FAIL-CLOSED visibility probe abnormal exit rc={rc} (diags={len(diags)}) on {meta.get('module_name')}"
            )
        err_msgs_by_line: Dict[int, List[str]] = {}
        info_msgs_by_line: Dict[int, List[str]] = {}
        off_query_errs: List[dict] = []
        for d in diags:
            sev = d.get("severity")
            ln = d.get("line")
            if not isinstance(ln, int):
                pos = d.get("pos") or {}
                ln = pos.get("line")
            if not isinstance(ln, int):
                if sev == "error":
                    off_query_errs.append(d)
                continue
            msg = str(d.get("data", ""))
            if sev == "error":
                if ln not in line_to_fq:
                    off_query_errs.append(d)
                else:
                    err_msgs_by_line.setdefault(ln, []).append(msg)
            elif sev == "information":
                info_msgs_by_line.setdefault(ln, []).append(msg)
        if off_query_errs:
            raise RuntimeError(f"FAIL-CLOSED header/off-query error in visibility probe on {meta.get('module_name')}: {off_query_errs[:2]}")
        # Require subprocess exit code consistent with error presence (`Codex P1`!)
        if err_msgs_by_line and rc != 1:
            raise RuntimeError(f"FAIL-CLOSED visibility probe rc={rc} inconsistent with errors on {meta.get('module_name')}")
        if (not err_msgs_by_line) and rc != 0:
            raise RuntimeError(f"FAIL-CLOSED visibility probe rc={rc} with zero errors on {meta.get('module_name')}")
        resolved_c: Set[str] = set()
        for ln_no, fq in line_to_fq.items():
            infos = info_msgs_by_line.get(ln_no, [])
            errs = err_msgs_by_line.get(ln_no, [])
            if (not infos) and (not errs):
                raise RuntimeError(
                    f"FAIL-CLOSED visibility probe missing diagnostic on line {ln_no} ({fq}) for {meta.get('module_name')}!"
                )
            if infos and errs:
                raise RuntimeError(
                    f"FAIL-CLOSED ambiguous info+error on line {ln_no} ({fq}) for {meta.get('module_name')}: {errs[:1]}"
                )
            fq_parts = _split_lean_name_components(fq)
            if errs:
                for em in errs:
                    m_unk = re.search(r"unknown\s+(?:constant|identifier)\s+`([^`]+)`", em, re.I)
                    if not m_unk:
                        raise RuntimeError(
                            f"FAIL-CLOSED unexpected error on line {ln_no} ({fq}) for {meta.get('module_name')}: {em[:160]}"
                        )
                    if _split_lean_name_components(m_unk.group(1)) != fq_parts:
                        raise RuntimeError(
                            f"FAIL-CLOSED unrelated unknown identifier `{m_unk.group(1)}` on line {ln_no} for `{fq}`!"
                        )
            else:
                resolved_c.add(fq)
        return resolved_c

    chunks = [fq_names[i : i + chunk_size] for i in range(0, len(fq_names), chunk_size)]
    resolved: Set[str] = set()
    with ThreadPoolExecutor(max_workers=6) as ex:
        for sub in ex.map(_run_chunk, chunks):
            resolved.update(sub)
    return resolved


def main() -> None:
    print("=== BUILDING FROZEN STAGE 2B HOLDOUT MANIFEST (ZERO PROVER EXECUTION!) ===", flush=True)

    # 1. Build Dev upstream DAG surface AND Dev effective headers (for dual Dev exposure audit!)
    dev_upstream_modules: Set[str] = set()
    dev_upstream_decl_names: Set[str] = set()
    dev_headers: List[Tuple[str, dict, List[str]]] = []
    for d_lb, d_rel in DEV_MODULES:
        m_dev, r_dev = parse_file_preamble_and_theorems(d_rel, max_cands=70)
        d_extra, _ = select_safe_extra_imports(m_dev, r_dev)
        dev_headers.append((d_lb, m_dev, d_extra))
        ud = UpstreamDAGIndex(d_rel, m_dev.get("imports", []), max_depth=4, max_files=80)
        dev_upstream_modules.update(ud.indexed_modules)
        for e in ud.entries:
            dev_upstream_decl_names.add(e["name"])
    print(f"Dev upstream DAG surface: {len(dev_upstream_modules)} modules, {len(dev_upstream_decl_names)} decls", flush=True)

    # 2. Fail-closed eligibility & leakage audit per family (strictly same-family backups only!)
    selected_modules: List[dict] = []
    selected_metas: Dict[str, Tuple[dict, List[str]]] = {}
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
            orderings: Dict[str, List[int]] = {
                "source": list(range(TARGET_N_PER_MOD)),
                "reversed": list(reversed(range(TARGET_N_PER_MOD))),
            }
            for seed in (101, 202, 303):
                rng = random.Random(f"{mod_name}:{seed}")
                perm = list(range(TARGET_N_PER_MOD))
                rng.shuffle(perm)
                orderings[f"perm_{seed}"] = perm

            hash_ranked = sorted(
                range(TARGET_N_PER_MOD),
                key=lambda idx: hashlib.sha256(f"{rel}:{elig[idx]['fq_name']}".encode("utf-8")).hexdigest(),
            )
            neural_panel_indices = sorted(hash_ranked[:5])

            targets_meta = []
            for idx, r in enumerate(elig):
                in_dev_dag = (r["fq_name"] in dev_upstream_decl_names) or (mod_name in dev_upstream_modules)
                touches_dev_carrier = bool(DEV_CARRIER_PAT.search(r["fq_name"] + " " + r["sig"]))
                targets_meta.append({
                    "idx": idx,
                    "name": r["name"],
                    "fq_name": r["fq_name"],
                    "clean_name": r["clean_name"],
                    "section_vars_count": len(r.get("section_vars", [])),
                    "in_dev_upstream_dag": in_dev_dag,
                    "in_dev_effective_header": False,  # populated via exact Lean probe below
                    "never_exposed_in_dev": not in_dev_dag,
                    "touches_dev_carrier_type": touches_dev_carrier,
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
                "orderings": orderings,
                "track2_neural_panel_indices": neural_panel_indices,
                "targets": targets_meta,
            }
            selected_modules.append(rec)
            selected_metas[label] = (meta, extra_imports)
            picked += 1
            print(
                f"  [LOCK] {fam:26s} | {label:16s} | N={len(elig)} | leak={aud['leak_hits']}/{aud['leak_checked']} "
                f"| extra={extra_imports}",
                flush=True,
            )
        assert picked == MODS_PER_FAMILY, f"Family {fam} only picked {picked}/{MODS_PER_FAMILY} modules!"

    # 3. Exact Dev effective-header exposure probe across all 400 Holdout targets (`Codex P0-5`!)
    all_holdout_fqs = [tm["fq_name"] for m in selected_modules for tm in m["targets"]]
    dev_header_resolved_union: Set[str] = set()
    dev_header_by_mod: Dict[str, int] = {}
    for d_lb, d_meta, d_extra in dev_headers:
        res = probe_exact_names_in_effective_header(d_meta, d_extra, all_holdout_fqs)
        dev_header_resolved_union.update(res)
        dev_header_by_mod[d_lb] = len(res)
    print(f"Dev effective-header resolution: {len(dev_header_resolved_union)}/400 holdout targets ({dev_header_by_mod})", flush=True)

    for m in selected_modules:
        dag_cnt = 0
        hdr_cnt = 0
        never_cnt = 0
        shared_carr_cnt = 0
        for tm in m["targets"]:
            in_hdr = tm["fq_name"] in dev_header_resolved_union
            tm["in_dev_effective_header"] = in_hdr
            tm["never_exposed_in_dev"] = (not tm["in_dev_upstream_dag"]) and (not in_hdr)
            # Keep legacy alias populated accurately too
            tm["in_dev_upstream_background"] = tm["in_dev_upstream_dag"]
            dag_cnt += int(tm["in_dev_upstream_dag"])
            hdr_cnt += int(in_hdr)
            never_cnt += int(tm["never_exposed_in_dev"])
            shared_carr_cnt += int(tm["touches_dev_carrier_type"])
        m["dev_dag_exposed_targets"] = dag_cnt
        m["dev_header_exposed_targets"] = hdr_cnt
        m["never_exposed_in_dev_targets"] = never_cnt
        m["shared_dev_carrier_targets"] = shared_carr_cnt

    # 4. Three-Layer 20×20 Cross-Module Visibility Matrix (`Codex P0-5`!)
    imp_cache: Dict[str, Set[str]] = {}
    mod_names = [m["module_name"] for m in selected_modules]
    fq_to_owner: Dict[str, str] = {tm["fq_name"]: m["label"] for m in selected_modules for tm in m["targets"]}

    src_edges: List[dict] = []
    src_vis: Dict[str, List[str]] = {}
    eff_edges: List[dict] = []
    eff_vis: Dict[str, List[str]] = {}
    exact_edges: List[dict] = []
    exact_vis: Dict[str, Dict[str, int]] = {}
    own_stream_exact_leaks: Dict[str, List[str]] = {}

    for m in selected_modules:
        lb = m["label"]
        mn = m["module_name"]
        meta_m, extra_m = selected_metas[lb]

        # Layer A: source-only transitive imports
        src_seeds = _extract_import_names(meta_m.get("imports", []))
        src_trans = _transitive_imports_from_seeds(src_seeds, imp_cache)
        src_peers = [other for other in mod_names if other != mn and other in src_trans]
        src_vis[lb] = src_peers
        for peer in src_peers:
            src_edges.append({"consumer": mn, "imports_peer": peer})

        # Layer B: effective-header transitive imports (source + frozen `extra_imports`)
        eff_seeds = _extract_import_names(list(meta_m.get("imports", [])) + list(extra_m))
        eff_trans = _transitive_imports_from_seeds(eff_seeds, imp_cache)
        eff_peers = [other for other in mod_names if other != mn and other in eff_trans]
        eff_vis[lb] = eff_peers
        for peer in eff_peers:
            eff_edges.append({"consumer": mn, "imports_peer": peer})

        # Layer C: exact-name Lean `#check @_root_.<fq>` probe under consumer's effective header
        resolved_fqs = probe_exact_names_in_effective_header(meta_m, extra_m, all_holdout_fqs)
        own_leaks = [tm["fq_name"] for tm in m["targets"] if tm["fq_name"] in resolved_fqs]
        if own_leaks:
            raise RuntimeError(f"FAIL-CLOSED own-stream exact-name leak in {lb}: {own_leaks}")
        own_stream_exact_leaks[lb] = []

        peer_counts: Dict[str, int] = {}
        for fq in resolved_fqs:
            owner_lb = fq_to_owner[fq]
            if owner_lb != lb:
                peer_counts[owner_lb] = peer_counts.get(owner_lb, 0) + 1
        exact_vis[lb] = dict(sorted(peer_counts.items()))
        for peer_lb, cnt in sorted(peer_counts.items()):
            exact_edges.append({"consumer": lb, "visible_peer": peer_lb, "resolved_target_count": cnt})

    manifest = {
        "schema_version": 2,
        "protocol_regime": "independent_module_streams_with_complete_reset",
        "excluded_dev_and_sanity_modules": sorted(EXCLUDED_DEV_MODULES),
        "cohort_overlap_disclosure": (
            "All 20 Holdout module paths and 400 target names are strictly disjoint from Dev and excluded Vector sanity modules. "
            "Targets whose name/signature references previously seen Dev carrier types (`List`/`Array`/`Vector`, e.g., ByteArray/String "
            "conversion lemmas in F4) are tagged `touches_dev_carrier_type=true` and reported separately as `shared_dev_carrier` vs `strict_unseen_carrier`."
        ),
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
        "preregistered_orderings": ["source", "reversed", "perm_101", "perm_202", "perm_303"],
        "fixed_contrast_family": [
            ["CTMR_Flat_vs_B0_Plus", "CTMR_Flat", "B0_Plus"],
            ["CTMR_Flat_vs_Flat_Strong", "CTMR_Flat", "Flat_Strong"],
            ["CTMR_Flat_vs_Flat_BridgeAssist", "CTMR_Flat", "Flat_BridgeAssist"],
            ["CTMR_Flat_vs_Core_FrozenSched", "CTMR_Flat", "Core_FrozenSched"],
            ["CTMR_Flat_vs_CTMR_NoWormhole", "CTMR_Flat", "CTMR_NoWormhole"],
            ["CTMR_Flat_vs_CTMR_NoMacro", "CTMR_Flat", "CTMR_NoMacro"],
            ["Scheduler_CTMR_Robust_vs_CTMR_Flat", "CTMR_Robust", "CTMR_Flat"],
        ],
        "budgets": {
            "primary_profile": "wall_only_5s",
            "wall_only_profiles": ["wall_only_1s", "wall_only_3s", "wall_only_5s", "wall_only_10s"],
            "request_budget_profiles": ["req_budget_8", "req_budget_20", "req_budget_40"],
            "continuity_joint_profile": "continuity_joint_5s_20c",
        },
        "acceptance_gates": {
            "system_value_pp_vs_strongest_flat": 5.0,
            "scheduler_value_vs_ctmr_flat": {
                "min_solve_pp": 2.0,
                "or_min_capped_time_reduction_pct": 10.0,
                "noninferiority_simul_lb_pp": -2.0,
            },
            "breadth": {
                "min_positive_families": 4,
                "min_family_floor_pp": -5.0,
                "min_positive_orderings": 4,
                "min_ordering_floor_pp": -2.0,
            },
            "cluster_bootstrap_replicates": 20000,
        },
        "total_families": len(FAMILY_CANDIDATES),
        "total_modules": len(selected_modules),
        "total_targets": sum(m["eligible_selected"] for m in selected_modules),
        "track2_neural_panel_total": sum(len(m["track2_neural_panel_indices"]) for m in selected_modules),
        "modules": selected_modules,
    }

    vis_audit = {
        "schema_version": 2,
        "regime": "independent_module_streams_with_complete_reset",
        "note": (
            "Each module stream runs in a fresh, identically warmed backend with complete reset between modules, "
            "arms, and orderings. All three 20x20 cross-module visibility layers (source imports, effective header "
            "imports incl. extra_imports, and exact-name Lean #check resolution) plus dual Dev exposure (DAG vs "
            "effective header) are disclosed transparently below."
        ),
        "total_modules": len(selected_modules),
        "total_targets": manifest["total_targets"],
        "total_own_stream_leak_hits": sum(m["leak_hits"] for m in selected_modules),
        "total_own_stream_exact_name_leaks": sum(len(v) for v in own_stream_exact_leaks.values()),
        "dev_exposure_summary": {
            "in_dev_upstream_dag_targets": sum(m["dev_dag_exposed_targets"] for m in selected_modules),
            "in_dev_effective_header_targets": sum(m["dev_header_exposed_targets"] for m in selected_modules),
            "never_exposed_in_dev_targets": sum(m["never_exposed_in_dev_targets"] for m in selected_modules),
            "dev_header_resolved_by_dev_module": dev_header_by_mod,
        },
        "carrier_overlap_summary": {
            "shared_dev_carrier_targets": sum(m["shared_dev_carrier_targets"] for m in selected_modules),
            "strict_unseen_carrier_targets": manifest["total_targets"] - sum(m["shared_dev_carrier_targets"] for m in selected_modules),
            "shared_dev_carrier_names": [
                f"{m['label']}:{tm['fq_name']}"
                for m in selected_modules for tm in m["targets"]
                if tm["touches_dev_carrier_type"]
            ],
        },
        "source_import_edges_count": len(src_edges),
        "effective_header_import_edges_count": len(eff_edges),
        "exact_name_peer_edges_count": len(exact_edges),
        "source_import_visibility_by_module": src_vis,
        "effective_header_visibility_by_module": eff_vis,
        "exact_name_peer_visibility_by_module": exact_vis,
        "exact_name_peer_edges": exact_edges,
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
    print(
        f"VISIBILITY AUDIT        -> {vis_path} (own_leak=0, dev_dag={vis_audit['dev_exposure_summary']['in_dev_upstream_dag_targets']}, "
        f"dev_hdr={vis_audit['dev_exposure_summary']['in_dev_effective_header_targets']}, "
        f"never_dev={vis_audit['dev_exposure_summary']['never_exposed_in_dev_targets']}, "
        f"shared_carr={vis_audit['carrier_overlap_summary']['shared_dev_carrier_targets']}, "
        f"edges[src={len(src_edges)}, eff={len(eff_edges)}, exact={len(exact_edges)}])",
        flush=True,
    )


if __name__ == "__main__":
    main()
