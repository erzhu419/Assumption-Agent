#!/usr/bin/env python3
"""`M10.2.1` Deterministic Zero-LLM Audit Closure, Reconciled 2D Cost Ledger, & Errata Runner (`V01–V12`).

Derives ALL counts, timelines, sensitivity bounds, 2D `activity_role x outcome` ledgers,
unrounded full-precision cluster bootstrap & paired-t confidence intervals, structured `K*`
decompositions, compositional probe failure taxonomies, and historical scope disclosures
100% offline from raw sealed artifacts under:
  - `docs/evidence/m10_2_selective_bounded_dag_confirmation_20261128/`
  - `docs/evidence/m10_2_dev_selective_bounded_dag_calibration_20261128/`
  - `docs/evidence/m10_2_preregistered_analysis_protocol.json`
  - `docs/evidence/m10_1_1_audit_closure_and_contract_reverification_20261128/`
  - `docs/evidence/m10_0_reliable_modular_amortization_and_bidirectional_withdrawal_20261128/`
  - `docs/evidence/m10_0_1_audit_closure_and_probe_reverification_20261128/`

Emits 4 sealed JSON artifacts + `SHA256SUMS.txt` into:
  `docs/evidence/m10_2_1_audit_closure_and_errata_20261129/`

CRITICAL INVARIANTS:
  - ZERO paid LLM calls (`paid_llm_calls == 0`).
  - ZERO mutations to any previously sealed evidence directory or raw confirmation scores (`125 / 114 / 120`).
  - Every mathematical conservation identity and structural count is strictly asserted from raw files.
"""

from __future__ import annotations

import ast
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parents[1]

PREREG_PATH = REPO_ROOT / "docs/evidence/m10_2_preregistered_analysis_protocol.json"
M102_DEV_DIR = REPO_ROOT / "docs/evidence/m10_2_dev_selective_bounded_dag_calibration_20261128"
M102_CONF_DIR = REPO_ROOT / "docs/evidence/m10_2_selective_bounded_dag_confirmation_20261128"
M1011_DIR = REPO_ROOT / "docs/evidence/m10_1_1_audit_closure_and_contract_reverification_20261128"
M100_CONF_DIR = REPO_ROOT / "docs/evidence/m10_0_reliable_modular_amortization_and_bidirectional_withdrawal_20261128"
M1001_DIR = REPO_ROOT / "docs/evidence/m10_0_1_audit_closure_and_probe_reverification_20261128"

OUT_DIR = REPO_ROOT / "docs/evidence/m10_2_1_audit_closure_and_errata_20261129"

LOCAL_ROUTER_PATH = Path(
    "/home/erzhu419/mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay/codex_account_router.py"
)

ARMS: tuple[str, ...] = (
    "Flat_MonolithicArchive_Online",
    "Eager_BoundedDAG_Online",
    "Hegel_SelectiveBoundedDAG_Online",
)

SCOPE1_REPORTED_ROLES: tuple[str, ...] = (
    "stream_solve",
    "dag_structure_proposal",
    "dag_compile_and_node_synthesis",
    "dag_failed_search",
    "dag_merge_withdrawal_repair",
    "guard_induction",
)

PROBE_RECEIPT_INDEX_FOREST_KEY = "__m10_0_1_probe_receipt_index__"
M102_DAG_LEDGER_FOREST_KEY = "__m10_1_unknown_cut_dag_state__"


# ============================================================================
# 1. Cryptographic & Provenance Helpers
# ============================================================================


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_manifest_subset(evidence_dir: Path, rel_paths: list[str]) -> dict[str, str]:
    manifest_fp = evidence_dir / "SHA256SUMS.txt"
    expected_map: dict[str, str] = {}
    for ln in manifest_fp.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        digest, rel = s.split("  ", 1)
        expected_map[rel] = digest
    verified: dict[str, str] = {}
    for rel in rel_paths:
        if rel not in expected_map:
            raise ValueError(f"`{rel}` missing from `{manifest_fp}`")
        got = _sha256_file(evidence_dir / rel)
        if got != expected_map[rel]:
            raise ValueError(f"SHA256 mismatch on `{evidence_dir / rel}`: expected {expected_map[rel]}, got {got}")
        verified[rel] = got
    return verified


def _verify_all_manifest_entries(evidence_dir: Path) -> int:
    manifest_fp = evidence_dir / "SHA256SUMS.txt"
    lines = [ln.strip() for ln in manifest_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        exp_sha, rel = ln.split("  ", 1)
        got_sha = _sha256_file(evidence_dir / rel)
        if got_sha != exp_sha:
            raise ValueError(f"SHA256 mismatch in `{evidence_dir}` on `{rel}`: expected {exp_sha}, got {got_sha}")
    return len(lines)


def _git_source_tree_sha256_at_commit(commit_ref: str) -> dict[str, Any]:
    """Recompute `_git_and_source_tree_state` at an immutable git commit (`src`, `scripts`, `tests` order)."""
    full_sha = subprocess.run(
        ["git", "rev-parse", commit_ref],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    prefix = subprocess.run(
        ["git", "rev-parse", "--show-prefix"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    h = hashlib.sha256()
    py_count = 0
    for sub in ("src", "scripts", "tests"):
        ls_out = subprocess.run(
            ["git", "ls-tree", "-r", full_sha, "--", sub],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        items: list[tuple[str, str]] = []
        for ln in ls_out:
            meta, git_path = ln.split("\t", 1)
            rel = git_path[len(prefix) :] if prefix and git_path.startswith(prefix) else git_path
            if rel.endswith(".py"):
                items.append((rel, meta.split()[2]))
        items.sort(key=lambda x: x[0])
        if not items:
            continue
        batch = subprocess.run(
            ["git", "cat-file", "--batch"],
            cwd=REPO_ROOT,
            input="".join(f"{blob}\n" for _, blob in items).encode("utf-8"),
            capture_output=True,
            check=True,
        )
        buf = batch.stdout
        pos = 0
        for rel, _ in items:
            nl = buf.index(b"\n", pos)
            hdr = buf[pos:nl].decode("utf-8").split()
            sz = int(hdr[2])
            body = buf[nl + 1 : nl + 1 + sz]
            pos = nl + 1 + sz + 1
            h.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(body).digest())
            py_count += 1

    return {
        "short_commit": commit_ref,
        "full_commit": full_sha,
        "python_file_count": py_count,
        "source_tree_sha256": h.hexdigest(),
    }


def _git_changed_files_between(commit_a: str, commit_b: str) -> list[str]:
    prefix = subprocess.run(
        ["git", "rev-parse", "--show-prefix"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    out = subprocess.run(
        ["git", "diff", "--name-only", commit_a, commit_b, "--", "."],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    res = []
    for p in out:
        s = p.strip()
        if not s:
            continue
        res.append(s[len(prefix) :] if prefix and s.startswith(prefix) else s)
    return sorted(res)


# ============================================================================
# 2. Pure Statistical Helpers (Unrounded Full Precision)
# ============================================================================


def _exact_two_sided_sign_flip_p(diffs: list[float]) -> float:
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(arr)))
    if obs <= 1e-15:
        return 1.0
    ext = sum(
        1
        for signs in itertools.product((-1.0, 1.0), repeat=n)
        if abs(float(np.mean(arr * np.asarray(signs, dtype=float)))) >= obs - 1e-12
    )
    return float(ext) / float(1 << n)


def _unrounded_bootstrap_mean_ci(diffs: list[float], seed: int = 99099, n_boot: int = 10000) -> list[float] | None:
    if not diffs:
        return None
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _legacy_rounded_bootstrap_mean_ci(diffs: list[float], seed: int = 99099, n_boot: int = 10000) -> list[float] | None:
    raw = _unrounded_bootstrap_mean_ci(diffs, seed=seed, n_boot=n_boot)
    if raw is None:
        return None
    return [round(raw[0], 2), round(raw[1], 2)]


def _unrounded_paired_t_95ci(diffs: list[float]) -> list[float] | None:
    if len(diffs) < 2:
        return None
    arr = np.asarray(diffs, dtype=float)
    sd = float(np.std(arr, ddof=1))
    mean = float(np.mean(arr))
    if sd == 0.0:
        return [mean, mean]
    t_crit = float(scipy_stats.t.ppf(0.975, df=len(arr) - 1))
    hw = t_crit * sd / math.sqrt(len(arr))
    return [mean - hw, mean + hw]


def _step_from_short_name(short_name: str) -> int | None:
    if "_batch_" not in short_name:
        return None
    tail = short_name.rsplit("_batch_", 1)[-1]
    if "__" in tail:
        tail = tail.split("__", 1)[0]
    try:
        return int(tail)
    except ValueError:
        return None


def _proxy_v1_v2_from_tokens(prompt_tok: int, cached_tok: int, completion_tok: int) -> tuple[int, int]:
    uncached = prompt_tok - cached_tok
    if uncached < 0:
        raise ValueError(f"Negative uncached tokens: prompt={prompt_tok}, cached={cached_tok}")
    # Exact integer formulas in cost_policy.py (`score_single_call_usage`)
    # Wait: let's verify exact integer arithmetic against sealed receipts!
    v1 = uncached + (cached_tok // 4) + completion_tok
    v2 = uncached + (cached_tok // 10) + 4 * completion_tok
    return v1, v2


# ============================================================================
# 3. Deliverable JSON 01 — `V01` Fifth Probe Budget Errata & Provenance
# ============================================================================


def _audit_split_pre_llm_health_probes(split_dir: Path, world_ids: list[str], n_steps: int) -> dict[str, Any]:
    receipts = json.loads((split_dir / "all_provider_call_receipts.json").read_text(encoding="utf-8"))
    first_call_by_ep: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in receipts:
        wid = str(r.get("world_id") or "")
        arm = str(r.get("arm") or "")
        st = _step_from_short_name(str(r.get("episode_short_name") or ""))
        if st is None or st <= 0:
            continue
        key = (wid, arm, st)
        if key not in first_call_by_ep or str(r["utc_started_at"]) < str(first_call_by_ep[key]["utc_started_at"]):
            first_call_by_ep[key] = r

    by_arm: dict[str, Any] = {}
    b01_s10_timeline: dict[str, Any] | None = None

    for arm in ARMS:
        total_health_probes = 0
        health_before_first_paid_call_any = 0
        after_4_preprobes_before_first_paid_call = 0
        wide_unmatched_code_map_count = 0
        conservative_all4_traced_novel_count = 0
        conservative_novel_episodes: list[dict[str, Any]] = []
        after4_episode_list: list[dict[str, Any]] = []

        for wid in world_ids:
            pr_dir = split_dir / "continual_streams" / wid / arm / "probe_receipts"
            by_step: dict[int, list[tuple[Path, dict[str, Any]]]] = {s: [] for s in range(1, n_steps + 1)}
            for pf in sorted(pr_dir.glob("*.json")):
                obj = json.loads(pf.read_text(encoding="utf-8"))
                meta = obj.get("metadata") or {}
                if obj.get("probe_kind") == "dag_node_health_probe":
                    total_health_probes += 1
                st = meta.get("step")
                if isinstance(st, int) and 1 <= st <= n_steps:
                    by_step[st].append((pf, obj))

            for st in range(1, n_steps + 1):
                ep_probes = sorted(by_step[st], key=lambda item: (str(item[1].get("executed_utc") or ""), str(item[1].get("probe_id") or "")))
                fc = first_call_by_ep.get((wid, arm, st))
                fc_utc = str(fc["utc_started_at"]) if fc is not None else None

                counted_pre_before_call: list[tuple[Path, dict[str, Any]]] = []
                health_before_call: list[tuple[Path, dict[str, Any]]] = []
                for pf, pobj in ep_probes:
                    exec_utc = str(pobj.get("executed_utc") or "")
                    is_before = (fc_utc is None) or (exec_utc <= fc_utc)
                    if not is_before:
                        continue
                    pk = str(pobj.get("probe_kind") or "")
                    if pk.startswith("pre_llm_"):
                        counted_pre_before_call.append((pf, pobj))
                    elif pk == "dag_node_health_probe":
                        health_before_call.append((pf, pobj))

                if health_before_call:
                    health_before_first_paid_call_any += len(health_before_call)

                if len(counted_pre_before_call) == 4 and health_before_call:
                    after_4_preprobes_before_first_paid_call += 1
                    h_pf, h_obj = health_before_call[0]
                    h_rec = h_obj.get("receipt") or {}
                    h_shas = (h_rec.get("dag_runtime_trace") or {}).get("node_code_shas") or {}
                    prior_shas_list = [
                        ((p_obj.get("receipt") or {}).get("dag_runtime_trace") or {}).get("node_code_shas") or {}
                        for _, p_obj in counted_pre_before_call
                    ]
                    all_4_traced = all(bool(ps) for ps in prior_shas_list)
                    not_in_observed = bool(h_shas) and all(ps != h_shas for ps in prior_shas_list if ps)
                    strictly_novel_all4 = bool(h_shas) and all_4_traced and all(ps != h_shas for ps in prior_shas_list)

                    if not_in_observed:
                        wide_unmatched_code_map_count += 1
                    ep_entry = {
                        "world_id": wid,
                        "arm": arm,
                        "step": st,
                        "prior_4_probe_ids": [p_obj["probe_id"] for _, p_obj in counted_pre_before_call],
                        "fifth_health_probe_id": h_obj["probe_id"],
                        "fifth_health_dag_id": h_rec.get("dag_id") or (h_obj.get("metadata") or {}).get("dag_id"),
                        "fifth_health_executed_utc": h_obj["executed_utc"],
                        "fifth_health_cv_metrics": h_rec.get("cv_metrics"),
                        "fifth_health_node_code_shas": h_shas,
                        "first_paid_call_uuid": fc["call_uuid"] if fc else None,
                        "first_paid_call_utc_started_at": fc_utc,
                        "all_4_prior_traces_present": all_4_traced,
                        "strictly_novel_code_map_all4_verified": strictly_novel_all4,
                    }
                    after4_episode_list.append(ep_entry)
                    if strictly_novel_all4:
                        conservative_all4_traced_novel_count += 1
                        conservative_novel_episodes.append(ep_entry)

                    if wid == "conf_m102_b01" and arm == "Hegel_SelectiveBoundedDAG_Online" and st == 10:
                        b01_s10_timeline = {
                            "world_id": wid,
                            "arm": arm,
                            "step": st,
                            "episode_short_name": "conf_m102_b01_batch_10",
                            "pre_llm_probes_4_plus_1": [
                                {
                                    "ordinal_before_first_paid_call": idx_p + 1,
                                    "path": pf_i.relative_to(REPO_ROOT).as_posix(),
                                    "probe_id": po_i["probe_id"],
                                    "probe_kind": po_i["probe_kind"],
                                    "executed_utc": po_i["executed_utc"],
                                    "dag_id": (po_i.get("receipt") or {}).get("dag_id") or (po_i.get("metadata") or {}).get("dag_id"),
                                    "node_code_shas": (((po_i.get("receipt") or {}).get("dag_runtime_trace") or {}).get("node_code_shas") or {}),
                                    "cv_metrics": (po_i.get("receipt") or {}).get("cv_metrics"),
                                    "counted_in_pre_probes_used": po_i["probe_kind"].startswith("pre_llm_"),
                                }
                                for idx_p, (pf_i, po_i) in enumerate([*counted_pre_before_call, (h_pf, h_obj)])
                            ],
                            "first_paid_llm_call": fc,
                        }

        by_arm[arm] = {
            "total_dag_node_health_probes_in_store": total_health_probes,
            "health_probes_before_first_paid_call_any_count": health_before_first_paid_call_any,
            "episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call": after_4_preprobes_before_first_paid_call,
            "wide_unmatched_code_map_count_including_partial_prior_traces": wide_unmatched_code_map_count,
            "conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel": conservative_all4_traced_novel_count,
            "conservative_strictly_novel_episodes": conservative_novel_episodes,
            "all_after_4_preprobes_episode_summaries": [
                {
                    "world_id": e["world_id"],
                    "step": e["step"],
                    "fifth_health_probe_id": e["fifth_health_probe_id"],
                    "fifth_health_executed_utc": e["fifth_health_executed_utc"],
                    "first_paid_call_uuid": e["first_paid_call_uuid"],
                    "first_paid_call_utc_started_at": e["first_paid_call_utc_started_at"],
                    "strictly_novel_code_map_all4_verified": e["strictly_novel_code_map_all4_verified"],
                }
                for e in after4_episode_list
            ],
        }

    return {"by_arm": by_arm, "b01_s10_exemplar_timeline": b01_s10_timeline}


def build_01_v01_fifth_probe_budget_errata(
    prereg: dict[str, Any],
    dev_sum: dict[str, Any],
    conf_sum: dict[str, Any],
) -> dict[str, Any]:
    conf_wids = sorted({s["world_id"] for s in conf_sum["streams"]})
    dev_wids = sorted({s["world_id"] for s in dev_sum["streams"]})

    conf_v01 = _audit_split_pre_llm_health_probes(M102_CONF_DIR, conf_wids, int(conf_sum["primary_horizon_steps"]))
    dev_v01 = _audit_split_pre_llm_health_probes(M102_DEV_DIR, dev_wids, int(dev_sum["primary_horizon_steps"]))

    # Strict independent verification assertions (`V01`)
    e_conf = conf_v01["by_arm"]["Eager_BoundedDAG_Online"]
    h_conf = conf_v01["by_arm"]["Hegel_SelectiveBoundedDAG_Online"]
    m_conf = conf_v01["by_arm"]["Flat_MonolithicArchive_Online"]
    assert m_conf["total_dag_node_health_probes_in_store"] == 0
    assert m_conf["episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call"] == 0
    assert e_conf["total_dag_node_health_probes_in_store"] == 79
    assert h_conf["total_dag_node_health_probes_in_store"] == 63
    assert e_conf["episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call"] == 68
    assert h_conf["episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call"] == 54
    assert e_conf["wide_unmatched_code_map_count_including_partial_prior_traces"] == 33
    assert h_conf["wide_unmatched_code_map_count_including_partial_prior_traces"] == 24
    assert e_conf["conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel"] == 11
    assert h_conf["conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel"] == 2

    b01_ex = conf_v01["b01_s10_exemplar_timeline"]
    assert b01_ex is not None
    assert len(b01_ex["pre_llm_probes_4_plus_1"]) == 5
    assert b01_ex["pre_llm_probes_4_plus_1"][4]["probe_id"] == "m102p_9c338fc4bea046db"
    assert b01_ex["first_paid_llm_call"]["call_uuid"] == "dffb7d8fca274308983d54e8efdb104e"
    assert b01_ex["pre_llm_probes_4_plus_1"][4]["executed_utc"] < b01_ex["first_paid_llm_call"]["utc_started_at"]

    # Source tree hashes from immutable git commits
    tree_5001 = _git_source_tree_sha256_at_commit("5001ba914")
    tree_d8d1 = _git_source_tree_sha256_at_commit("d8d15a8ab")
    tree_7195 = _git_source_tree_sha256_at_commit("7195c936c")
    assert tree_5001["source_tree_sha256"] == "4a086673a3bbab4b85d403b24a6ec2c439a76246484743f9204f32c134e2a8a9"
    assert tree_d8d1["source_tree_sha256"] == "4a086673a3bbab4b85d403b24a6ec2c439a76246484743f9204f32c134e2a8a9"
    assert tree_7195["source_tree_sha256"] == "8bc79da8d20f96c935d73caac8530aa5aff3ccf196470269c8f9eace97d40a3d"
    assert tree_5001["source_tree_sha256"] == dev_sum["execution_provenance"]["source_tree_sha256_at_start"]
    assert tree_d8d1["source_tree_sha256"] == conf_sum["execution_provenance"]["source_tree_sha256_at_start"]

    prereg_sha = _sha256_file(PREREG_PATH)
    assert prereg_sha == "bd6cb66f0f505253de8a01b237d801745f051b8e7e0d8b6f422dbbb18289fa43"
    assert prereg_sha == conf_sum["execution_provenance"]["preregistered_protocol_sha256"]

    conf_sum_sha = _sha256_file(M102_CONF_DIR / "m10_2_selective_bounded_dag_summary.json")
    dev_sum_sha = _sha256_file(M102_DEV_DIR / "m10_2_selective_bounded_dag_summary.json")

    return {
        "schema": "hegel_m10_2_1_v01_fifth_probe_budget_errata_v1",
        "paid_llm_calls": 0,
        "usage_completeness": "partial_unknown_usage",
        "execution_completeness": "contains_infrastructure_interruptions",
        "equal_pre_llm_probe_cap_verified": False,
        "primary_quality_claim": "observed_pipeline_outcome_with_protocol_deviations",
        "reported_original_score_preserved": True,
        "disclosure_flags": {
            "usage_completeness": "partial_unknown_usage",
            "execution_completeness": "contains_infrastructure_interruptions",
            "equal_pre_llm_probe_cap_verified": False,
            "primary_quality_claim": "observed_pipeline_outcome_with_protocol_deviations",
            "reported_original_score_preserved": True,
        },
        "referenced_original_artifacts": {
            "confirmation_execution_run_id": conf_sum["execution_run_id"],
            "dev_execution_run_id": dev_sum["execution_run_id"],
            "confirmation_summary_path": "docs/evidence/m10_2_selective_bounded_dag_confirmation_20261128/m10_2_selective_bounded_dag_summary.json",
            "confirmation_summary_sha256": conf_sum_sha,
            "dev_summary_path": "docs/evidence/m10_2_dev_selective_bounded_dag_calibration_20261128/m10_2_selective_bounded_dag_summary.json",
            "dev_summary_sha256": dev_sum_sha,
            "preregistered_protocol_path": "docs/evidence/m10_2_preregistered_analysis_protocol.json",
            "preregistered_protocol_sha256": prereg_sha,
            "preregistered_max_pre_llm_probes_per_step": int(prereg["equal_resource_contracts"]["max_pre_llm_probes_per_step_all_arms"]),
        },
        "source_tree_freeze_vs_delivery_head": {
            "pre_dev_execution_freeze": tree_5001,
            "confirmation_execution_freeze": tree_d8d1,
            "post_run_delivery_anchor_head": {
                **tree_7195,
                "changed_files_since_confirmation_execution_commit": _git_changed_files_between("d8d15a8ab", "7195c936c"),
            },
            "scope_clarification": (
                "Python source tree across src/, scripts/, tests/ was byte-identical (4a086673...) throughout dev (5001ba914) "
                "and confirmation (d8d15a8ab) paid execution. Delivery commit 7195c936c subsequently updated "
                "scripts/generate_m10_2_report_from_sealed_json.py and historical_capabilities.json (yielding 8bc79da8...). "
                "External codex-router lived outside this repository hash."
            ),
        },
        "v01_mechanism_root_cause": {
            "function": "scripts/run_m10_2_selective_bounded_dag_experiment.py::_probe_existing_dag_nodes_health_in_container",
            "defect_summary": (
                "Before invoking _propose_descaffolded_dag_edit_action, the runner executed a full public 52/20 CV container "
                "gate (execute_m101_public_gate_in_container) as dag_node_health_probe, billed its wall clock to post_probes_wall_ms "
                "without incrementing pre_probes_used, and injected its cv_metrics and runtime trace into node_health_summary for the planner LLM."
            ),
            "forward_fix_in_m10_2_1": (
                "Unified pre-LLM public CV budget controller across all arms: identical candidate+input+verifier reuses cached ProbeReceiptStore "
                "entry without container re-execution; any uncached pre-LLM health CV consumes 1 of the <=4 pre-LLM slots fail-closed."
            ),
        },
        "confirmation_pre_llm_health_probe_audit": conf_v01["by_arm"],
        "confirmation_b01_hegel_s10_exemplar": b01_ex,
        "dev_pre_llm_health_probe_audit": dev_v01["by_arm"],
    }


# ============================================================================
# 4. Deliverable JSON 02 — `V02` Router Infra Interruptions & Bounds
# ============================================================================


def _audit_raw_mirror_conservation(split_dir: Path) -> dict[str, Any]:
    receipts = json.loads((split_dir / "all_provider_call_receipts.json").read_text(encoding="utf-8"))
    mirror_dir = split_dir / "provider_raw_attempts_mirror"
    mirror_files = {fp.name: fp for fp in mirror_dir.glob("*.json")}
    assert len(receipts) == len(mirror_files), f"Receipt count {len(receipts)} != mirror file count {len(mirror_files)}"

    statuses: Counter[str] = Counter()
    attempt_hist: Counter[str] = Counter()
    unknown_count = 0
    known_v1_sum = 0
    known_v2_sum = 0
    max_known_v2 = 0

    for r in receipts:
        m_name = r["mirrored_raw_filename"]
        assert m_name in mirror_files, f"Missing mirror file {m_name}"
        m_obj = json.loads(mirror_files[m_name].read_text(encoding="utf-8"))
        assert m_obj["call_uuid"] == r["call_uuid"]
        st = str(m_obj["status"])
        statuses[st] += 1
        attempt_hist[str(m_obj["attempt_count"])] += 1
        u_cnt = int(r["usage_unknown_attempt_count"])
        assert u_cnt == int(m_obj["usage_unknown_attempt_count"])
        unknown_count += u_cnt

        cu = m_obj["cumulative_usage"]
        p_tok = int(cu["prompt_tokens"])
        c_tok = int(cu["cached_tokens"])
        o_tok = int(cu["completion_tokens"])
        assert p_tok == int(r["prompt_tokens"])
        assert c_tok == int(r["cached_tokens"])
        assert o_tok == int(r["completion_tokens"])
        assert (p_tok - c_tok) == int(r["uncached_prompt_tokens"])
        assert (p_tok + o_tok) == int(r["total_tokens"])
        v1, v2 = _proxy_v1_v2_from_tokens(p_tok, c_tok, o_tok)
        assert v1 == int(r["proxy_v1_u_025c_1o"])
        assert v2 == int(r["proxy_v2_u_010c_4o"])
        known_v1_sum += v1
        known_v2_sum += v2
        if u_cnt == 0 and v2 > max_known_v2:
            max_known_v2 = v2

    return {
        "logical_calls": len(receipts),
        "unique_call_uuids": len({r["call_uuid"] for r in receipts}),
        "physical_mirror_files": len(mirror_files),
        "statuses": dict(statuses),
        "attempt_count_histogram": dict(attempt_hist),
        "unknown_attempt_count": unknown_count,
        "recomputed_proxy_v1_total": known_v1_sum,
        "recomputed_proxy_v2_total": known_v2_sum,
        "max_known_single_call_v2": max_known_v2,
    }


def _find_uuid_errors_in_provenance(conf_dir: Path, target_uuids: set[str]) -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    for dp in sorted((conf_dir / "continual_streams").rglob("01_decision_provenance_dag.json")):
        raw_txt = dp.read_text(encoding="utf-8")
        hit_uuids = [u for u in target_uuids if u in raw_txt]
        if not hit_uuids:
            continue
        obj = json.loads(raw_txt)
        rel_file = dp.relative_to(conf_dir).as_posix()

        def _walk(node: Any) -> None:
            if isinstance(node, dict):
                # Check direct call_uuid or nested provider_meta.call_uuid
                c_id = node.get("call_uuid")
                if not c_id and isinstance(node.get("provider_meta"), dict):
                    c_id = node["provider_meta"].get("call_uuid")
                if c_id in target_uuids:
                    err_str = node.get("error") or node.get("stderr") or ""
                    if not err_str and isinstance(node.get("provider_meta"), dict):
                        err_str = node["provider_meta"].get("error") or node["provider_meta"].get("stderr") or ""
                    if err_str:
                        found[str(c_id)] = {"file": rel_file, "error": str(err_str)}
                for v in node.values():
                    _walk(v)
            elif isinstance(node, list):
                for item in node:
                    _walk(item)

        _walk(obj)
    return found


def _inspect_local_codex_router() -> dict[str, Any]:
    if not LOCAL_ROUTER_PATH.is_file():
        return {
            "router_path": str(LOCAL_ROUTER_PATH),
            "exists": False,
        }
    src = LOCAL_ROUTER_PATH.read_text(encoding="utf-8")
    sha = _sha256_file(LOCAL_ROUTER_PATH)
    tree = ast.parse(src)
    defined = False
    val: Any = None
    lineno: int | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC":
                    defined = True
                    lineno = node.lineno
                    val = ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC" and node.value is not None:
                defined = True
                lineno = node.lineno
                val = ast.literal_eval(node.value)
    return {
        "router_path": str(LOCAL_ROUTER_PATH),
        "exists": True,
        "current_file_sha256": sha,
        "account_switch_quiet_window_default_sec_defined": defined,
        "account_switch_quiet_window_default_sec_value": val,
        "defined_at_line": lineno,
        "audit_scope_note": (
            "External router file resides outside the Hegel Machine git repository tree hash. "
            "Current local inspection confirms ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC = 180.0 is defined now, "
            "while historical unknown-usage records remain preserved as partial_unknown_usage rather than retroactively zeroed."
        ),
    }


def build_02_v02_router_infra_interruptions_and_bounds(
    dev_sum: dict[str, Any],
    conf_sum: dict[str, Any],
) -> dict[str, Any]:
    dev_cons = _audit_raw_mirror_conservation(M102_DEV_DIR)
    conf_cons = _audit_raw_mirror_conservation(M102_CONF_DIR)
    assert dev_cons["unknown_attempt_count"] == 0
    assert dev_cons["recomputed_proxy_v2_total"] == int(dev_sum["grand_physical_ledger"]["proxy_v2_u_010c_4o"]) == 37005845
    assert conf_cons["unknown_attempt_count"] == 14
    assert conf_cons["recomputed_proxy_v2_total"] == int(conf_sum["grand_physical_ledger"]["proxy_v2_u_010c_4o"]) == 76272930

    conf_recs = json.loads((M102_CONF_DIR / "all_provider_call_receipts.json").read_text(encoding="utf-8"))
    unk_indexed = [(idx, r) for idx, r in enumerate(conf_recs) if int(r.get("usage_unknown_attempt_count", 0)) > 0]
    assert len(unk_indexed) == 14

    unk_uuids = {r["call_uuid"] for _, r in unk_indexed}
    prov_err_map = _find_uuid_errors_in_provenance(M102_CONF_DIR, unk_uuids)

    unknown_call_records: list[dict[str, Any]] = []
    verified_nameerror_count = 0
    missing_stderr_count = 0

    for idx0, r in unk_indexed:
        cu = r["call_uuid"]
        m_obj = json.loads((M102_CONF_DIR / "provider_raw_attempts_mirror" / r["mirrored_raw_filename"]).read_text(encoding="utf-8"))
        ev = prov_err_map.get(cu)
        has_stderr = ev is not None and "stderr=" in ev["error"]
        is_nameerror = ev is not None and "ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC" in ev["error"] and "NameError" in ev["error"]
        # Note: error text says: name 'ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC' is not defined
        if ev is not None and "name 'ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC' is not defined" in ev["error"]:
            is_nameerror = True
        if is_nameerror:
            verified_nameerror_count += 1
        if not has_stderr:
            missing_stderr_count += 1
        st_num = _step_from_short_name(str(r.get("episode_short_name") or ""))
        unknown_call_records.append(
            {
                "global_receipt_index_0based": idx0,
                "global_receipt_number_1based": idx0 + 1,
                "call_uuid": cu,
                "world_id": r["world_id"],
                "arm": r["arm"],
                "episode_short_name": r["episode_short_name"],
                "step": st_num,
                "call_role": r["call_role"],
                "original_call_role": m_obj.get("original_call_role") or r.get("original_call_role"),
                "stage_subdir": r["stage_subdir"],
                "utc_started_at": r["utc_started_at"],
                "utc_ended_at": r["utc_ended_at"],
                "raw_status": m_obj["status"],
                "attempts": m_obj["attempts"],
                "stderr_preserved_in_sealed_log": has_stderr,
                "exact_account_switch_quiet_window_nameerror_verified": is_nameerror,
                "error_evidence": ev,
                "unpreserved_stderr_reason": (
                    None
                    if has_stderr
                    else "Direct planner call (`edit_plan_call_failed`, `rc=2`) recorded failed attempt in mirror without persisting stderr string in episode summary."
                ),
            }
        )

    assert verified_nameerror_count == 13, f"Expected 13 verified NameError calls, got {verified_nameerror_count}"
    assert missing_stderr_count == 1, f"Expected 1 missing stderr call, got {missing_stderr_count}"
    missing_uuids = [x["call_uuid"] for x in unknown_call_records if not x["stderr_preserved_in_sealed_log"]]
    assert missing_uuids == ["dcc91322d0494a07aabe6e1fbd0c4863"]

    # Recompute all 384 episode outcomes & call counts directly from 00_episode_summary.json + all_provider_call_receipts.json
    calls_by_ep: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for r in conf_recs:
        st_n = _step_from_short_name(str(r.get("episode_short_name") or ""))
        if st_n is not None and st_n >= 1:
            calls_by_ep.setdefault((r["world_id"], r["arm"], st_n), []).append(r)

    conf_wids = sorted({s["world_id"] for s in conf_sum["streams"]})
    n_steps = int(conf_sum["primary_horizon_steps"])
    recounted_arms: dict[str, Any] = {}
    affected_episodes: list[dict[str, Any]] = []
    stale_zero_llm_label_episodes: list[dict[str, Any]] = []

    for arm in ARMS:
        passes = 0
        solver_free_passes = 0
        all_role_zero_passes = 0
        ep_total = 0
        for wid in conf_wids:
            for st in range(1, n_steps + 1):
                ep_total += 1
                ep_dir = M102_CONF_DIR / "continual_streams" / wid / arm / f"{wid}_batch_{st:02d}__blind_campaign"
                ep_sum = json.loads((ep_dir / "00_episode_summary.json").read_text(encoding="utf-8"))
                ep_calls = calls_by_ep.get((wid, arm, st), [])
                unk_ep = sum(int(x.get("usage_unknown_attempt_count", 0)) for x in ep_calls)
                sp = bool((ep_sum.get("verifier_report") or {}).get("strict_pass"))
                turns_u = int(ep_sum.get("turns_used", 0))
                if sp:
                    passes += 1
                    if turns_u == 0:
                        solver_free_passes += 1
                    if len(ep_calls) == 0:
                        all_role_zero_passes += 1

                exec_mode = str(ep_sum.get("execution_mode") or "")
                has_cand = (ep_dir / "final_candidate_batch_solver.py").is_file() and bool(ep_sum.get("public_gate_accepted"))
                ver_wall = float(ep_sum.get("official_verifier_wall_ms", 0.0))
                ver_exec = ver_wall > 0.0
                stale_bug = (exec_mode == "zero_llm_replay" and len(ep_calls) > 0)
                if stale_bug:
                    stale_zero_llm_label_episodes.append(
                        {
                            "world_id": wid,
                            "arm": arm,
                            "step": st,
                            "recorded_execution_mode": exec_mode,
                            "actual_total_calls": len(ep_calls),
                            "unknown_calls": unk_ep,
                            "turns_used": turns_u,
                            "strict_pass": sp,
                        }
                    )
                if unk_ep > 0:
                    affected_episodes.append(
                        {
                            "world_id": wid,
                            "arm": arm,
                            "step": st,
                            "episode_short_name": f"{wid}_batch_{st:02d}",
                            "unknown_attempt_count": unk_ep,
                            "known_call_count": len(ep_calls) - unk_ep,
                            "total_call_count": len(ep_calls),
                            "turns_used": turns_u,
                            "known_scope1_v2": sum(int(x["proxy_v2_u_010c_4o"]) for x in ep_calls),
                            "public_gate_accepted": bool(ep_sum.get("public_gate_accepted")),
                            "has_final_candidate": has_cand,
                            "candidate_delivery_status": "candidate_delivered" if has_cand else "no_candidate",
                            "official_verifier_wall_ms": ver_wall,
                            "official_verifier_status": "evaluated" if ver_exec else "not_evaluated",
                            "raw_strict_pass_preserved": sp,
                            "raw_recorded_execution_mode": exec_mode,
                            "stale_zero_llm_replay_label_bug": stale_bug,
                            "errata_trajectory_classification": (
                                "infra_interrupted_edit_plan_and_fallback_retry_recovered_pass_path_altered"
                                if sp
                                else "infra_interrupted_no_candidate_not_evaluated"
                            ),
                            "unknown_call_uuids": [x["call_uuid"] for x in ep_calls if int(x.get("usage_unknown_attempt_count", 0)) > 0],
                        }
                    )
        recounted_arms[arm] = {
            "episodes": ep_total,
            "strict_passes": passes,
            "solver_free_successes": solver_free_passes,
            "all_role_call_free_successes": all_role_zero_passes,
        }

    assert recounted_arms["Flat_MonolithicArchive_Online"] == {
        "episodes": 128,
        "strict_passes": 125,
        "solver_free_successes": 43,
        "all_role_call_free_successes": 38,
    }
    assert recounted_arms["Eager_BoundedDAG_Online"] == {
        "episodes": 128,
        "strict_passes": 114,
        "solver_free_successes": 49,
        "all_role_call_free_successes": 37,
    }
    assert recounted_arms["Hegel_SelectiveBoundedDAG_Online"] == {
        "episodes": 128,
        "strict_passes": 120,
        "solver_free_successes": 46,
        "all_role_call_free_successes": 39,
    }
    assert len(affected_episodes) == 4
    assert len(stale_zero_llm_label_episodes) == 3

    # Verify exact call counts on the 4 affected episodes
    aff_by_key = {(a["world_id"], a["arm"], a["step"]): a for a in affected_episodes}
    assert aff_by_key[("conf_m102_a03", "Hegel_SelectiveBoundedDAG_Online", 14)]["total_call_count"] == 18
    assert aff_by_key[("conf_m102_a03", "Hegel_SelectiveBoundedDAG_Online", 14)]["unknown_attempt_count"] == 3
    assert aff_by_key[("conf_m102_a03", "Hegel_SelectiveBoundedDAG_Online", 15)]["total_call_count"] == 3
    assert aff_by_key[("conf_m102_a03", "Hegel_SelectiveBoundedDAG_Online", 15)]["unknown_attempt_count"] == 3
    assert aff_by_key[("conf_m102_b02", "Eager_BoundedDAG_Online", 10)]["total_call_count"] == 13
    assert aff_by_key[("conf_m102_b02", "Eager_BoundedDAG_Online", 10)]["unknown_attempt_count"] == 6
    assert aff_by_key[("conf_m102_b02", "Eager_BoundedDAG_Online", 11)]["unknown_attempt_count"] == 2
    assert aff_by_key[("conf_m102_b02", "Eager_BoundedDAG_Online", 11)]["raw_strict_pass_preserved"] is True

    unk_le_h12 = [u for u in unknown_call_records if u["step"] is not None and u["step"] <= 12]
    unk_gt_h12 = [u for u in unknown_call_records if u["step"] is not None and u["step"] > 12]
    assert len(unk_le_h12) == 8 and len(unk_gt_h12) == 6

    # Exact algebraic & empirical sensitivity bounds
    c_mono = int(conf_sum["arm_cost_ledgers"]["Flat_MonolithicArchive_Online"]["scope1_in_stream_total"]["proxy_v2_u_010c_4o"])
    c_eager = int(conf_sum["arm_cost_ledgers"]["Eager_BoundedDAG_Online"]["scope1_in_stream_total"]["proxy_v2_u_010c_4o"])
    c_hegel = int(conf_sum["arm_cost_ledgers"]["Hegel_SelectiveBoundedDAG_Online"]["scope1_in_stream_total"]["proxy_v2_u_010c_4o"])
    assert (c_mono, c_eager, c_hegel) == (23536248, 25931315, 24653331)

    delta_hm = c_hegel - c_mono
    delta_he = c_hegel - c_eager
    assert delta_hm == 1117083
    assert delta_he == -1277984

    b_wids = ["conf_m102_b01", "conf_m102_b02", "conf_m102_b03", "conf_m102_b04"]
    b_hegel = sum(int(conf_sum["arm_cost_ledgers"]["Hegel_SelectiveBoundedDAG_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"]) for w in b_wids)
    b_mono = sum(int(conf_sum["arm_cost_ledgers"]["Flat_MonolithicArchive_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"]) for w in b_wids)
    b_eager = sum(int(conf_sum["arm_cost_ledgers"]["Eager_BoundedDAG_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"]) for w in b_wids)
    assert b_hegel - b_mono == -437377
    assert b_hegel - b_eager == -1820758
    assert sum(1 for u in unknown_call_records if u["world_id"] in b_wids and u["arm"] in {"Hegel_SelectiveBoundedDAG_Online", "Flat_MonolithicArchive_Online"}) == 0

    # Empirical known single-call distribution by reported Scope-1 role (reference scenarios only)
    known_scope1 = [r for r in conf_recs if r["arm"] in ARMS and int(r.get("usage_unknown_attempt_count", 0)) == 0]
    role_dists: dict[str, dict[str, float | int]] = {}
    for role in SCOPE1_REPORTED_ROLES:
        vals = sorted(int(r["proxy_v2_u_010c_4o"]) for r in known_scope1 if r["call_role"] == role)
        arr = np.asarray(vals, dtype=float)
        role_dists[role] = {
            "known_call_count": len(vals),
            "min_v2": int(vals[0]),
            "median_v2": float(np.median(arr)),
            "p95_ceil_v2": int(math.ceil(float(np.percentile(arr, 95)))),
            "max_v2": int(vals[-1]),
        }

    hegel_unk_roles = [u["call_role"] for u in unknown_call_records if u["arm"] == "Hegel_SelectiveBoundedDAG_Online"]
    eager_unk_roles = [u["call_role"] for u in unknown_call_records if u["arm"] == "Eager_BoundedDAG_Online"]
    assert len(hegel_unk_roles) == 6 and len(eager_unk_roles) == 8

    empirical_scenarios = {}
    for sc_name, fn_h, fn_e in (
        ("observed_known_only_x_eq_0", lambda _r: 0, lambda _r: 0),
        ("empirical_role_median", lambda r: int(round(role_dists[r]["median_v2"])), lambda r: int(round(role_dists[r]["median_v2"]))),
        ("empirical_role_p95_ceil", lambda r: int(role_dists[r]["p95_ceil_v2"]), lambda r: int(role_dists[r]["p95_ceil_v2"])),
        ("empirical_role_max", lambda r: int(role_dists[r]["max_v2"]), lambda r: int(role_dists[r]["max_v2"])),
        ("empirical_global_max_116100", lambda _r: conf_cons["max_known_single_call_v2"], lambda _r: conf_cons["max_known_single_call_v2"]),
        ("adversarial_hegel_role_max_eager_zero", lambda r: int(role_dists[r]["max_v2"]), lambda _r: 0),
    ):
        xh = sum(fn_h(r) for r in hegel_unk_roles)
        xe = sum(fn_e(r) for r in eager_unk_roles)
        empirical_scenarios[sc_name] = {
            "added_x_H_v2": xh,
            "added_x_E_v2": xe,
            "pooled_H_minus_M_delta_v2": delta_hm + xh,
            "pooled_H_minus_M_pct": round(100.0 * (delta_hm + xh) / c_mono, 4),
            "pooled_H_minus_E_delta_v2": delta_he + xh - xe,
            "pooled_H_minus_E_pct": round(100.0 * (delta_he + xh - xe) / (c_eager + xe), 4),
            "stratum_B_H_minus_M_delta_v2": -437377,
            "stratum_B_H_minus_E_delta_v2": -1820758 - xe,
        }

    return {
        "schema": "hegel_m10_2_1_v02_router_infra_interruptions_and_bounds_v1",
        "paid_llm_calls": 0,
        "ledger_conservation_verified": {
            "dev": dev_cons,
            "confirmation": conf_cons,
            "combined_rd_logical_calls": dev_cons["logical_calls"] + conf_cons["logical_calls"],
            "combined_rd_known_v2": dev_cons["recomputed_proxy_v2_total"] + conf_cons["recomputed_proxy_v2_total"],
            "combined_rd_unknown_attempts": dev_cons["unknown_attempt_count"] + conf_cons["unknown_attempt_count"],
        },
        "incident_summary": {
            "total_unknown_usage_attempts": 14,
            "by_arm": {
                "Flat_MonolithicArchive_Online": 0,
                "Eager_BoundedDAG_Online": 8,
                "Hegel_SelectiveBoundedDAG_Online": 6,
            },
            "incident_utc_window_start": min(u["utc_started_at"] for u in unknown_call_records),
            "incident_utc_window_end": max(u["utc_ended_at"] for u in unknown_call_records),
            "global_receipt_indices_0based": [u["global_receipt_index_0based"] for u in unknown_call_records],
            "exact_account_switch_quiet_window_nameerror_verified_count": verified_nameerror_count,
            "unpreserved_planner_stderr_count": missing_stderr_count,
            "unpreserved_planner_stderr_call_uuid": "dcc91322d0494a07aabe6e1fbd0c4863",
            "first_contaminated_nested_checkpoint_H": min(
                int(h) for h in conf_sum["nested_checkpoints"] if any(u["step"] <= int(h) for u in unknown_call_records)
            ),
            "h12_is_clean_prefault_checkpoint": False,
            "h12_contamination_explanation": (
                "H = 12 is NOT a clean pre-fault checkpoint: 8 of the 14 unknown-usage router failures occurred on "
                "Eager_BoundedDAG_Online conf_m102_b02 steps S10 (6 calls) and S11 (2 calls), inside H <= 12."
            ),
            "unknown_attempts_at_or_before_step_12": len(unk_le_h12),
            "unknown_attempts_after_step_12": len(unk_gt_h12),
        },
        "unknown_usage_calls_detail": unknown_call_records,
        "directly_affected_episodes": affected_episodes,
        "stale_execution_mode_label_audit": {
            "bug_description": (
                "Episodes initialized execution_mode = 'zero_llm_replay' at step start and only overwrote it on candidate adoption; "
                "consequently 3 non-zero-call infra-aborted no-candidate episodes retained stale execution_mode = 'zero_llm_replay'."
            ),
            "stale_labeled_episodes": stale_zero_llm_label_episodes,
            "all_role_zero_call_pass_counts_uncontaminated": True,
            "independently_recounted_arm_outcomes": recounted_arms,
        },
        "algebraic_sensitivity_bounds": {
            "variables": "x_H >= 0 unknown v2 sum over Selective's 6 attempts (a03 S14,S15); x_E >= 0 unknown v2 sum over Eager's 8 attempts (b02 S10,S11); Mono unknown = 0.",
            "delta_C_H_minus_M_formula": "1117083 + x_H",
            "delta_C_H_minus_M_exact_lower_bound_v2": 1117083,
            "delta_C_H_minus_M_can_flip_to_cost_saving": False,
            "delta_C_H_minus_E_formula": "-1277984 + x_H - x_E",
            "delta_C_H_minus_E_sign_flip_threshold_xH_minus_xE_gt": 1277984,
            "delta_C_H_minus_E_per_hegel_call_cap_U_if_xE_eq_0": round(1277984.0 / 6.0, 6),
            "stratum_B_H_minus_M_exact_delta_v2": -437377,
            "stratum_B_H_minus_M_unknown_attempts_either_arm": 0,
            "stratum_B_H_minus_E_formula": "-1820758 - x_E",
            "billing_proof_disclaimer": (
                "Short elapsed wall time, returncode=2, and local NameError strongly indicate local pre-dispatch failure, "
                "but without sealed dispatch-boundary receipts from the external router at runtime, unknown usage is preserved as non-negative x >= 0 "
                "and max known single-call v2 (116,100) is treated strictly as an empirical sensitivity scenario rather than a formal upper bound."
            ),
            "empirical_role_distributions_known_scope1": role_dists,
            "empirical_imputation_scenarios": empirical_scenarios,
        },
        "local_codex_account_router_inspection": _inspect_local_codex_router(),
    }


# ============================================================================
# 5. Deliverable JSON 03 — `V03, V04, V06, V10, V12` Ledgers & Stats
# ============================================================================


def _compute_2d_activity_x_outcome_ledger(split_dir: Path, split_sum: dict[str, Any], is_confirmation: bool) -> dict[str, Any]:
    receipts = json.loads((split_dir / "all_provider_call_receipts.json").read_text(encoding="utf-8"))
    mirror_dir = split_dir / "provider_raw_attempts_mirror"
    wids = sorted({s["world_id"] for s in split_sum["streams"]})
    n_steps = int(split_sum["primary_horizon_steps"])

    # Load episode summaries and stream-level failed_search_events to classify episode-level outcome cleanly
    ep_info: dict[tuple[str, str, int], dict[str, Any]] = {}
    failed_ev_by_ep: dict[tuple[str, str, int], dict[str, Any]] = {}
    for s_row in split_sum["streams"]:
        w_s = str(s_row["world_id"])
        a_s = str(s_row["arm"])
        for fev in s_row.get("failed_search_events") or []:
            failed_ev_by_ep[(w_s, a_s, int(fev["step"]))] = fev
    for arm in ARMS:
        for wid in wids:
            for st in range(1, n_steps + 1):
                ep_fp = split_dir / "continual_streams" / wid / arm / f"{wid}_batch_{st:02d}__blind_campaign" / "00_episode_summary.json"
                ep_info[(wid, arm, st)] = json.loads(ep_fp.read_text(encoding="utf-8"))

    macro_by_arm: dict[str, dict[str, int]] = {
        a: {"solver_and_code_synthesis": 0, "structure_proposal": 0, "guard_induction": 0, "scope1_total": 0}
        for a in ARMS
    }
    subbucket_by_arm: dict[str, dict[str, int]] = {a: Counter() for a in ARMS}
    matrix_2d_by_arm: dict[str, dict[str, dict[str, dict[str, int]]]] = {a: {} for a in ARMS}
    cluster_macro: dict[str, dict[str, dict[str, int]]] = {
        w: {a: {"solver_and_code_synthesis": 0, "structure_proposal": 0, "guard_induction": 0, "total": 0} for a in ARMS}
        for w in wids
    }

    for r in receipts:
        arm = str(r.get("arm") or "")
        if arm not in ARMS:
            continue
        wid = str(r["world_id"])
        st = _step_from_short_name(str(r.get("episode_short_name") or ""))
        assert st is not None and 1 <= st <= n_steps
        v2 = int(r["proxy_v2_u_010c_4o"])
        unk = int(r.get("usage_unknown_attempt_count", 0))
        cr = str(r["call_role"])
        m_obj = json.loads((mirror_dir / r["mirrored_raw_filename"]).read_text(encoding="utf-8"))
        ocr = m_obj.get("original_call_role") or r.get("original_call_role")
        sd = str(r.get("stage_subdir") or "")

        # Determine true computation activity (`activity_role`) independent of post-hoc success/failure retagging
        if cr == "guard_induction":
            macro_act = "guard_induction"
            fine_act = "guard_induction"
            sub_key = "guard_induction"
        elif cr == "dag_structure_proposal" or (cr == "dag_failed_search" and ocr == "dag_structure_proposal"):
            macro_act = "structure_proposal"
            fine_act = "dag_structure_proposal"
            sub_key = "dag_failed_search::failed_proposal" if cr == "dag_failed_search" else "dag_structure_proposal::adopted_or_completed"
        elif cr == "stream_solve":
            macro_act = "solver_and_code_synthesis"
            fine_act = "monolithic_stream_solve"
            sub_key = "stream_solve"
        elif cr == "dag_compile_and_node_synthesis":
            macro_act = "solver_and_code_synthesis"
            fine_act = "dag_node_code_synthesis"
            sub_key = "dag_compile_and_node_synthesis::adopted"
        elif cr == "dag_failed_search" and ocr == "dag_compile_and_node_synthesis":
            macro_act = "solver_and_code_synthesis"
            fine_act = "dag_node_code_synthesis"
            sub_key = "dag_failed_search::failed_node_synth"
        elif cr == "dag_merge_withdrawal_repair":
            macro_act = "solver_and_code_synthesis"
            if "mono_fallback_solve" in sd:
                fine_act = "monolithic_fallback_solve"
                sub_key = "dag_merge_withdrawal_repair::mono_fallback"
            else:
                fine_act = "rewire_or_merge_node_synthesis"
                sub_key = "dag_merge_withdrawal_repair::rewire_node_synth"
        else:
            raise ValueError(f"Unrecognized role combination: cr={cr}, ocr={ocr}, sd={sd}")

        # Determine call/step `outcome` dimension
        ep = ep_info[(wid, arm, st)]
        sp = bool((ep.get("verifier_report") or {}).get("strict_pass"))
        pub_ok = bool(ep.get("public_gate_accepted"))
        f_ev = failed_ev_by_ep.get((wid, arm, st)) or {}
        f_phase = str(f_ev.get("phase") or "")
        f_errs = " | ".join(str(e) for e in (f_ev.get("errors") or []))
        if f_ev.get("error"):
            f_errs = f"{f_errs} | {f_ev['error']}" if f_errs else str(f_ev["error"])

        if unk > 0:
            outcome = "infra_interrupted_unknown_usage_attempt"
        elif cr == "dag_failed_search":
            if "probe_timeout" in f_errs or "timeout" in f_errs.lower():
                outcome = "container_timeout_or_runtime_rejected"
            elif f_phase == "edit_plan_call_failed":
                outcome = "infra_planner_call_failed"
            else:
                outcome = "public_gate_scientific_or_schema_rejected"
        elif not pub_ok:
            outcome = "episode_aborted_no_public_candidate"
        elif sp:
            outcome = "public_and_private_strict_pass"
        else:
            outcome = "public_accepted_private_oracle_rejected"

        macro_by_arm[arm][macro_act] += v2
        macro_by_arm[arm]["scope1_total"] += v2
        subbucket_by_arm[arm][sub_key] += v2
        cluster_macro[wid][arm][macro_act] += v2
        cluster_macro[wid][arm]["total"] += v2

        cell = matrix_2d_by_arm[arm].setdefault(fine_act, {}).setdefault(outcome, {"call_count": 0, "unknown_attempts": 0, "v2": 0})
        cell["call_count"] += 1
        cell["unknown_attempts"] += unk
        cell["v2"] += v2

    # Conservation check against summary ledgers
    for arm in ARMS:
        exp_tot = int(split_sum["arm_cost_ledgers"][arm]["scope1_in_stream_total"]["proxy_v2_u_010c_4o"])
        assert macro_by_arm[arm]["scope1_total"] == exp_tot
        assert (
            macro_by_arm[arm]["solver_and_code_synthesis"]
            + macro_by_arm[arm]["structure_proposal"]
            + macro_by_arm[arm]["guard_induction"]
            == exp_tot
        )

    out: dict[str, Any] = {
        "macro_activity_totals_v2": macro_by_arm,
        "retagged_subbucket_breakdown_v2": {a: dict(subbucket_by_arm[a]) for a in ARMS},
        "activity_role_x_outcome_2d_matrix": matrix_2d_by_arm,
    }

    if is_confirmation:
        m_m = macro_by_arm["Flat_MonolithicArchive_Online"]
        m_e = macro_by_arm["Eager_BoundedDAG_Online"]
        m_h = macro_by_arm["Hegel_SelectiveBoundedDAG_Online"]

        assert m_m["solver_and_code_synthesis"] == 20624120
        assert m_e["solver_and_code_synthesis"] == 21682817
        assert m_h["solver_and_code_synthesis"] == 19989164

        assert m_m["structure_proposal"] == 0
        assert m_e["structure_proposal"] == 1551704
        assert m_h["structure_proposal"] == 1418662

        assert m_m["guard_induction"] == 2912128
        assert m_e["guard_induction"] == 2696794
        assert m_h["guard_induction"] == 3245505

        sh = subbucket_by_arm["Hegel_SelectiveBoundedDAG_Online"]
        assert sh["dag_failed_search::failed_node_synth"] == 2019827
        assert sh["dag_failed_search::failed_proposal"] == 142387
        assert sh["dag_merge_withdrawal_repair::rewire_node_synth"] == 495713
        assert sh["dag_merge_withdrawal_repair::mono_fallback"] == 1905237

        diff_solve_hm = m_h["solver_and_code_synthesis"] - m_m["solver_and_code_synthesis"]
        diff_prop_hm = m_h["structure_proposal"] - m_m["structure_proposal"]
        diff_guard_hm = m_h["guard_induction"] - m_m["guard_induction"]
        diff_tot_hm = m_h["scope1_total"] - m_m["scope1_total"]
        assert (diff_solve_hm, diff_prop_hm, diff_guard_hm, diff_tot_hm) == (-634956, 1418662, 333377, 1117083)
        assert diff_solve_hm + diff_prop_hm + diff_guard_hm == diff_tot_hm

        per_cluster_hm: dict[str, Any] = {}
        for w in wids:
            ch = cluster_macro[w]["Hegel_SelectiveBoundedDAG_Online"]
            cm = cluster_macro[w]["Flat_MonolithicArchive_Online"]
            ce = cluster_macro[w]["Eager_BoundedDAG_Online"]
            ds = ch["solver_and_code_synthesis"] - cm["solver_and_code_synthesis"]
            dp = ch["structure_proposal"] - cm["structure_proposal"]
            dg = ch["guard_induction"] - cm["guard_induction"]
            dt = ch["total"] - cm["total"]
            assert ds + dp + dg == dt
            per_cluster_hm[w] = {
                "mono_all_solve_v2": cm["solver_and_code_synthesis"],
                "eager_all_solve_v2": ce["solver_and_code_synthesis"],
                "selective_all_solve_v2": ch["solver_and_code_synthesis"],
                "delta_all_solve_H_minus_M_v2": ds,
                "pct_all_solve_H_minus_M": round(100.0 * ds / max(1, cm["solver_and_code_synthesis"]), 6),
                "delta_proposal_H_minus_M_v2": dp,
                "delta_guard_H_minus_M_v2": dg,
                "delta_total_H_minus_M_v2": dt,
                "counterfactual_free_proposal_delta_v2": dt - dp,
            }

        assert per_cluster_hm["conf_m102_a03"]["delta_all_solve_H_minus_M_v2"] == 738747
        assert per_cluster_hm["conf_m102_a04"]["delta_all_solve_H_minus_M_v2"] == 227646
        assert per_cluster_hm["conf_m102_b02"]["delta_all_solve_H_minus_M_v2"] == -518540
        assert per_cluster_hm["conf_m102_b03"]["delta_all_solve_H_minus_M_v2"] == -604777

        # Count failed surgery events dynamically from stream summaries
        failed_surgery_events_by_arm: dict[str, Any] = {}
        for arm in ARMS:
            evs = []
            for s_row in split_sum["streams"]:
                if s_row["arm"] != arm:
                    continue
                for fev in s_row.get("failed_search_events") or []:
                    evs.append({"world_id": s_row["world_id"], **fev})
            failed_surgery_events_by_arm[arm] = {
                "count": len(evs),
                "infra_planner_failed_count": sum(1 for e in evs if e.get("phase") == "edit_plan_call_failed"),
                "container_timeout_count": sum(
                    1
                    for e in evs
                    if any("timeout" in str(x).lower() for x in (e.get("errors") or []))
                    or "timeout" in str(e.get("error") or "").lower()
                ),
                "scientific_or_schema_rejected_count": sum(
                    1
                    for e in evs
                    if e.get("phase") != "edit_plan_call_failed"
                    and not any("timeout" in str(x).lower() for x in (e.get("errors") or []))
                    and ("timeout" not in str(e.get("error") or "").lower())
                ),
                "events": evs,
            }
        assert failed_surgery_events_by_arm["Flat_MonolithicArchive_Online"]["count"] == 0
        assert failed_surgery_events_by_arm["Eager_BoundedDAG_Online"]["count"] == 14
        assert failed_surgery_events_by_arm["Hegel_SelectiveBoundedDAG_Online"]["count"] == 7

        out["exact_conservation_identity_H_minus_M"] = {
            "delta_all_solving_synth_fallback_v2": diff_solve_hm,
            "pct_all_solving_synth_fallback": round(100.0 * diff_solve_hm / m_m["solver_and_code_synthesis"], 6),
            "delta_all_structure_proposals_v2": diff_prop_hm,
            "delta_guard_induction_v2": diff_guard_hm,
            "delta_scope1_total_v2": diff_tot_hm,
            "identity_verified": True,
            "counterfactual_free_proposal_net_delta_v2": diff_tot_hm - diff_prop_hm,
            "counterfactual_free_proposal_net_pct": round(100.0 * (diff_tot_hm - diff_prop_hm) / m_m["scope1_total"], 6),
            "counterfactual_disclaimer": (
                "Holding all other trajectory steps fixed, setting all 1,418,662 v2 of Selective structure proposals to 0 "
                "yields only -301,579 v2 (-1.28%), refuting the prior '-24.5% pure-solve / -5.06M shell-tax' interpretation."
            ),
        }
        out["per_cluster_activity_diffs_H_minus_M"] = per_cluster_hm
        out["failed_surgery_events_breakdown"] = failed_surgery_events_by_arm

    return out


def _recompute_unrounded_inference_and_k_star(conf_sum: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    conf_recs = json.loads((M102_CONF_DIR / "all_provider_call_receipts.json").read_text(encoding="utf-8"))
    wids = sorted({s["world_id"] for s in conf_sum["streams"]})
    n_steps = int(conf_sum["primary_horizon_steps"])

    # Step-level pass booleans directly from raw 384 episode summary files
    ep_pass: dict[tuple[str, str, int], bool] = {}
    for arm in ARMS:
        for w in wids:
            for s in range(1, n_steps + 1):
                ep_fp = M102_CONF_DIR / "continual_streams" / w / arm / f"{w}_batch_{s:02d}__blind_campaign" / "00_episode_summary.json"
                ep_obj = json.loads(ep_fp.read_text(encoding="utf-8"))
                ep_pass[(w, arm, s)] = bool((ep_obj.get("verifier_report") or {}).get("strict_pass"))

    step_cost: dict[tuple[str, str, int], int] = {}
    step_unk: dict[tuple[str, str, int], int] = {}
    for r in conf_recs:
        arm = str(r.get("arm") or "")
        if arm not in ARMS:
            continue
        st = _step_from_short_name(str(r.get("episode_short_name") or ""))
        if st is None or st < 1:
            continue
        key = (str(r["world_id"]), arm, st)
        step_cost[key] = step_cost.get(key, 0) + int(r["proxy_v2_u_010c_4o"])
        step_unk[key] = step_unk.get(key, 0) + int(r.get("usage_unknown_attempt_count", 0))

    st_meta = {s["world_id"]: s for s in conf_sum["streams"] if s["arm"] == "Hegel_SelectiveBoundedDAG_Online"}
    strata_map: dict[str, list[str]] = {
        "pooled_all": wids,
        "stratum_a_seen_topology": [w for w in wids if st_meta[w]["stratum"] == "stratum_a_seen_topology"],
        "stratum_b1_unseen_static_topology": [w for w in wids if st_meta[w]["stratum"] == "stratum_b1_unseen_static_topology"],
        "stratum_b2_shift_order_and_regime_switch": [w for w in wids if st_meta[w]["stratum"] == "stratum_b2_shift_order_and_regime_switch"],
        "stratum_b_combined": [w for w in wids if st_meta[w]["stratum"].startswith("stratum_b")],
        "monolithic_control": [w for w in wids if st_meta[w]["topology_class_hidden_analytics_only"] == "monolithic_coupled"],
        "multi_node_non_monolithic": [w for w in wids if st_meta[w]["topology_class_hidden_analytics_only"] != "monolithic_coupled"],
    }

    comparisons = (
        ("Hegel_Selective_minus_Flat_Monolithic", "Hegel_SelectiveBoundedDAG_Online", "Flat_MonolithicArchive_Online"),
        ("Hegel_Selective_minus_Eager_BoundedDAG", "Hegel_SelectiveBoundedDAG_Online", "Eager_BoundedDAG_Online"),
        ("Eager_BoundedDAG_minus_Flat_Monolithic", "Eager_BoundedDAG_Online", "Flat_MonolithicArchive_Online"),
    )

    ni_flips = 0
    stratified_out: dict[str, Any] = {}
    for sk, swids in strata_map.items():
        stratified_out[sk] = {}
        for ck, arm_a, arm_b in comparisons:
            c_diffs = [
                float(sum(step_cost.get((w, arm_a, s), 0) - step_cost.get((w, arm_b, s), 0) for s in range(1, n_steps + 1)))
                for w in swids
            ]
            q_diffs = [
                float(sum(1 for s in range(1, n_steps + 1) if ep_pass[(w, arm_a, s)]) - sum(1 for s in range(1, n_steps + 1) if ep_pass[(w, arm_b, s)]))
                / float(n_steps)
                for w in swids
            ]
            q_boot_raw = _unrounded_bootstrap_mean_ci(q_diffs)
            q_boot_old = _legacy_rounded_bootstrap_mean_ci(q_diffs)
            q_t_raw = _unrounded_paired_t_95ci(q_diffs) if len(swids) >= 2 else None
            c_boot_raw = _unrounded_bootstrap_mean_ci(c_diffs)
            c_t_raw = _unrounded_paired_t_95ci(c_diffs) if len(swids) >= 2 else None
            c_p = _exact_two_sided_sign_flip_p(c_diffs)
            q_p = _exact_two_sided_sign_flip_p(q_diffs)

            orig_row = conf_sum["stratified_primary_endpoint_h16"][sk][ck]
            ni_raw = bool(len(swids) >= 2 and q_boot_raw is not None and q_boot_raw[0] >= -0.05)
            # Match original summary's exact NI rule (`n_clusters` check if any)
            orig_ni = bool(orig_row["quality_noninferiority_bootstrap_supported"])
            ni_raw_same_n_rule = bool(
                (q_boot_raw is not None and q_boot_raw[0] >= -0.05)
                if len(swids) >= 2
                else orig_ni
            )
            if len(swids) >= 2 and ni_raw_same_n_rule != orig_ni:
                ni_flips += 1

            degenerate_note = None
            if len(swids) == 2 and q_diffs[0] == 0.0 and q_diffs[1] == 0.0:
                degenerate_note = "Degenerate [0, 0] interval from n=2 clusters with zero sample pass-rate difference; does NOT prove exact population equivalence."
            elif len(swids) < 4:
                degenerate_note = f"Descriptive small-stratum (n={len(swids)}) estimate; insufficient cluster count for standalone confirmatory claims."

            a_tot_v2 = sum(step_cost.get((w, arm_a, s), 0) for w in swids for s in range(1, n_steps + 1))
            b_tot_v2 = sum(step_cost.get((w, arm_b, s), 0) for w in swids for s in range(1, n_steps + 1))
            a_passes = sum(1 for w in swids for s in range(1, n_steps + 1) if ep_pass[(w, arm_a, s)])
            b_passes = sum(1 for w in swids for s in range(1, n_steps + 1) if ep_pass[(w, arm_b, s)])

            stratified_out[sk][ck] = {
                "n_clusters": len(swids),
                "world_ids": swids,
                "arm_a_passes": a_passes,
                "arm_b_passes": b_passes,
                "total_episodes": len(swids) * n_steps,
                "pass_rate_diff_exact": float(np.mean(q_diffs)),
                "quality_cluster_diffs": q_diffs,
                "quality_sign_flip_p_exact": q_p,
                "quality_bootstrap_95ci_unrounded": q_boot_raw,
                "quality_bootstrap_95ci_legacy_rounded": q_boot_old,
                "quality_paired_t_95ci_unrounded": q_t_raw,
                "quality_ni_bootstrap_unrounded": ni_raw_same_n_rule,
                "quality_ni_paired_t_unrounded": bool(q_t_raw is not None and q_t_raw[0] >= -0.05),
                "arm_a_scope1_v2": a_tot_v2,
                "arm_b_scope1_v2": b_tot_v2,
                "total_cost_delta_v2": a_tot_v2 - b_tot_v2,
                "pct_cost_change": round(100.0 * (a_tot_v2 - b_tot_v2) / max(1, b_tot_v2), 6),
                "cluster_wins_arm_a_cheaper": sum(1 for d in c_diffs if d < 0),
                "cost_cluster_diffs": c_diffs,
                "cost_sign_flip_p_exact": c_p,
                "cost_bootstrap_95ci_unrounded": c_boot_raw,
                "cost_paired_t_95ci_unrounded": c_t_raw,
                "cost_superiority_supported": bool(c_boot_raw is not None and c_boot_raw[1] < 0.0 and c_p < 0.05),
                "small_sample_or_degeneracy_note": degenerate_note,
            }

    # Nested checkpoints H = 4, 8, 12, 16
    nested_out: dict[str, Any] = {}
    for ck, arm_a, arm_b in comparisons[:2]:
        nested_out[ck] = {}
        for h_k in (4, 8, 12, 16):
            c_diffs_h = [
                float(sum(step_cost.get((w, arm_a, s), 0) - step_cost.get((w, arm_b, s), 0) for s in range(1, h_k + 1)))
                for w in wids
            ]
            q_diffs_h = [
                float(sum(1 for s in range(1, h_k + 1) if ep_pass[(w, arm_a, s)]) - sum(1 for s in range(1, h_k + 1) if ep_pass[(w, arm_b, s)]))
                / float(h_k)
                for w in wids
            ]
            q_boot_raw = _unrounded_bootstrap_mean_ci(q_diffs_h)
            q_boot_old = _legacy_rounded_bootstrap_mean_ci(q_diffs_h)
            q_t_raw = _unrounded_paired_t_95ci(q_diffs_h)
            c_boot_raw = _unrounded_bootstrap_mean_ci(c_diffs_h)
            c_t_raw = _unrounded_paired_t_95ci(c_diffs_h)
            c_p = _exact_two_sided_sign_flip_p(c_diffs_h)

            orig_h = conf_sum["nested_horizon_curves_and_K_star"][ck]["nested_checkpoints"][f"H_{h_k:02d}"]
            ni_h_raw = bool(q_boot_raw is not None and q_boot_raw[0] >= -0.05)
            if ni_h_raw != bool(orig_h["verdicts"]["quality_noninferiority_bootstrap_supported"]):
                ni_flips += 1

            unk_a_h = sum(step_unk.get((w, arm_a, s), 0) for w in wids for s in range(1, h_k + 1))
            unk_b_h = sum(step_unk.get((w, arm_b, s), 0) for w in wids for s in range(1, h_k + 1))
            a_tot_h = sum(step_cost.get((w, arm_a, s), 0) for w in wids for s in range(1, h_k + 1))
            b_tot_h = sum(step_cost.get((w, arm_b, s), 0) for w in wids for s in range(1, h_k + 1))

            nested_out[ck][f"H_{h_k:02d}"] = {
                "horizon_H": h_k,
                "n_clusters": len(wids),
                "is_primary_endpoint": (h_k == 16),
                "is_clean_prefault_checkpoint": (unk_a_h == 0 and unk_b_h == 0),
                "unknown_attempts_up_to_H": {"arm_a": unk_a_h, "arm_b": unk_b_h},
                "arm_a_passes": sum(1 for w in wids for s in range(1, h_k + 1) if ep_pass[(w, arm_a, s)]),
                "arm_b_passes": sum(1 for w in wids for s in range(1, h_k + 1) if ep_pass[(w, arm_b, s)]),
                "total_episodes": len(wids) * h_k,
                "pass_rate_diff_exact": float(np.mean(q_diffs_h)),
                "quality_bootstrap_95ci_unrounded": q_boot_raw,
                "quality_bootstrap_95ci_legacy_rounded": q_boot_old,
                "quality_paired_t_95ci_unrounded": q_t_raw,
                "quality_ni_bootstrap_unrounded": ni_h_raw,
                "quality_ni_paired_t_unrounded": bool(q_t_raw is not None and q_t_raw[0] >= -0.05),
                "arm_a_total_v2": a_tot_h,
                "arm_b_total_v2": b_tot_h,
                "total_cost_delta_v2": a_tot_h - b_tot_h,
                "pct_cost_change": round(100.0 * (a_tot_h - b_tot_h) / max(1, b_tot_h), 6),
                "cluster_wins_arm_a_cheaper": sum(1 for d in c_diffs_h if d < 0),
                "cost_sign_flip_p_exact": c_p,
                "cost_bootstrap_95ci_unrounded": c_boot_raw,
                "cost_paired_t_95ci_unrounded": c_t_raw,
                "cost_superiority_supported": bool(c_boot_raw is not None and c_boot_raw[1] < 0.0 and c_p < 0.05),
            }

    # Exact V10 CI assertions
    assert stratified_out["pooled_all"]["Hegel_Selective_minus_Flat_Monolithic"]["quality_bootstrap_95ci_unrounded"] == [-0.109375, 0.0078125]
    assert stratified_out["pooled_all"]["Hegel_Selective_minus_Eager_BoundedDAG"]["quality_bootstrap_95ci_unrounded"] == [-0.0390625, 0.15625]
    assert stratified_out["stratum_b_combined"]["Hegel_Selective_minus_Flat_Monolithic"]["quality_bootstrap_95ci_unrounded"] == [-0.046875, 0.046875]
    assert round(stratified_out["stratum_b_combined"]["Hegel_Selective_minus_Flat_Monolithic"]["quality_paired_t_95ci_unrounded"][0] * 100.0, 4) == -8.1202
    assert stratified_out["stratum_b1_unseen_static_topology"]["Hegel_Selective_minus_Flat_Monolithic"]["quality_bootstrap_95ci_unrounded"] == [0.0, 0.0]
    assert stratified_out["stratum_a_seen_topology"]["Hegel_Selective_minus_Flat_Monolithic"]["quality_bootstrap_95ci_unrounded"] == [-0.1875, 0.0]
    assert ni_flips == 0, f"Expected 0 NI boolean flips, got {ni_flips}"

    # Structured K* decomposition (`V10`)
    k_star_structured: dict[str, Any] = {}
    for ck, arm_a, arm_b in comparisons[:2]:
        # Pooled K*
        pooled_cum_deltas = [
            sum(step_cost.get((w, arm_a, s), 0) - step_cost.get((w, arm_b, s), 0) for w in wids for s in range(1, k + 1))
            for k in range(1, n_steps + 1)
        ]
        pooled_crossover: int | None = None
        for idx_k in range(n_steps):
            if all(d < 0 for d in pooled_cum_deltas[idx_k:]):
                pooled_crossover = idx_k + 1
                break
        pooled_q_met = stratified_out["pooled_all"][ck]["quality_ni_bootstrap_unrounded"]
        unk_a_pool = sum(step_unk.get((w, arm_a, s), 0) for w in wids for s in range(1, n_steps + 1))
        unk_b_pool = sum(step_unk.get((w, arm_b, s), 0) for w in wids for s in range(1, n_steps + 1))

        per_cluster_struct: dict[str, Any] = {}
        for w in wids:
            deltas_w = [
                sum(step_cost.get((w, arm_a, s), 0) - step_cost.get((w, arm_b, s), 0) for s in range(1, k + 1))
                for k in range(1, n_steps + 1)
            ]
            c_step: int | None = None
            for idx_k in range(n_steps):
                if all(d < 0 for d in deltas_w[idx_k:]):
                    c_step = idx_k + 1
                    break
            a_pw = sum(1 for s in range(1, n_steps + 1) if ep_pass[(w, arm_a, s)])
            b_pw = sum(1 for s in range(1, n_steps + 1) if ep_pass[(w, arm_b, s)])
            q_met_w = ((a_pw - b_pw) / float(n_steps)) >= -0.05
            ua_w = sum(step_unk.get((w, arm_a, s), 0) for s in range(1, n_steps + 1))
            ub_w = sum(step_unk.get((w, arm_b, s), 0) for s in range(1, n_steps + 1))
            if ua_w == 0 and ub_w == 0:
                u_status = "complete"
                robust = True
                robust_note = "Both arms have 0 unknown-usage attempts on this cluster."
            elif ua_w == 0 and ub_w > 0:
                u_status = "partial_unknown_usage_baseline_arm_only"
                first_b_unk_step = min(s for s in range(1, n_steps + 1) if step_unk.get((w, arm_b, s), 0) > 0)
                robust = bool(c_step is not None and c_step < first_b_unk_step)
                robust_note = (
                    f"Unknown attempts occur only in baseline arm ({arm_b}) starting at S{first_b_unk_step:02d}; "
                    f"adding non-negative x_E >= 0 leaves steps 1..{first_b_unk_step - 1} unchanged and makes cumulative delta even more negative from S{first_b_unk_step:02d}..S16."
                )
            elif ua_w > 0 and ub_w == 0:
                u_status = "partial_unknown_usage_hegel_arm_only"
                robust = (not q_met_w) or (c_step is None and deltas_w[-1] > 0)
                robust_note = "Adding non-negative x_H >= 0 only increases Selective cumulative cost; not_reached remains invariant."
            else:
                u_status = "partial_unknown_usage_both_arms"
                robust = False
                robust_note = "Both arms have unknown attempts."

            orig_kw = conf_sum["nested_horizon_curves_and_K_star"][ck]["per_cluster_K_star"][w]["K_star"]
            per_cluster_struct[w] = {
                "stratum": st_meta[w]["stratum"],
                "quality_condition_met": q_met_w,
                "arm_a_passes": a_pw,
                "arm_b_passes": b_pw,
                "cost_crossover_step": c_step,
                "known_cost_crossover_step": c_step,
                "known_final_delta_v2": deltas_w[-1],
                "finite_window_reached": bool(q_met_w and c_step is not None),
                "finite_window_reached_on_known_ledger": bool(q_met_w and c_step is not None),
                "usage_completeness": u_status,
                "unknown_attempts": {"arm_a": ua_w, "arm_b": ub_w},
                "k_star_robust_to_nonnegative_unknown_cost": robust,
                "robustness_explanation": robust_note,
                "legacy_summary_K_star": orig_kw,
            }

        k_star_structured[ck] = {
            "pooled_all_n8": {
                "quality_condition_met": pooled_q_met,
                "cost_crossover_step": pooled_crossover,
                "known_cost_crossover_step": pooled_crossover,
                "known_final_delta_v2": pooled_cum_deltas[-1],
                "finite_window_reached": bool(pooled_q_met and pooled_crossover is not None),
                "finite_window_reached_on_known_ledger": bool(pooled_q_met and pooled_crossover is not None),
                "usage_completeness": "complete" if (unk_a_pool == 0 and unk_b_pool == 0) else "partial_unknown_usage",
                "unknown_attempts": {"arm_a": unk_a_pool, "arm_b": unk_b_pool},
                "legacy_summary_K_star": conf_sum["nested_horizon_curves_and_K_star"][ck]["empirical_quality_constrained_K_star"],
            },
            "per_cluster": per_cluster_struct,
        }

    assert k_star_structured["Hegel_Selective_minus_Flat_Monolithic"]["per_cluster"]["conf_m102_b02"]["known_cost_crossover_step"] == 9
    assert k_star_structured["Hegel_Selective_minus_Flat_Monolithic"]["per_cluster"]["conf_m102_b02"]["usage_completeness"] == "complete"
    assert k_star_structured["Hegel_Selective_minus_Eager_BoundedDAG"]["per_cluster"]["conf_m102_b02"]["known_cost_crossover_step"] == 5
    assert k_star_structured["Hegel_Selective_minus_Eager_BoundedDAG"]["per_cluster"]["conf_m102_b02"]["k_star_robust_to_nonnegative_unknown_cost"] is True

    return (
        {
            "bootstrap_seed": 99099,
            "bootstrap_resamples": 10000,
            "proportion_prerounding_removed": True,
            "ni_boolean_flips_vs_original_summary": ni_flips,
            "stratified_primary_endpoint_h16": stratified_out,
            "nested_horizon_checkpoints": nested_out,
        },
        k_star_structured,
    )


def _audit_v04_compositional_probe_taxonomy() -> dict[str, Any]:
    by_arm: dict[str, Any] = {}
    a03_s5_exemplars: list[dict[str, Any]] = []

    for arm in ("Eager_BoundedDAG_Online", "Hegel_SelectiveBoundedDAG_Online"):
        total = 0
        accepted = 0
        sci_num = 0
        schema_iface = 0
        dag_inv = 0
        other_fail = 0
        keyerror_train = 0

        for pf in sorted((M102_CONF_DIR / "continual_streams").glob(f"*/{arm}/probe_receipts/*.json")):
            obj = json.loads(pf.read_text(encoding="utf-8"))
            if obj.get("probe_kind") != "pre_llm_compositional_replay_probe":
                continue
            total += 1
            rec = obj.get("receipt") or {}
            errs = rec.get("errors") or []
            err_join = " | ".join(str(e) for e in errs)
            if "KeyError: 'train'" in err_join or "KeyError:'train'" in err_join:
                keyerror_train += 1
            if bool(rec.get("accepted")):
                accepted += 1
            else:
                fk = str(rec.get("failure_kind") or "")
                if fk == "scientific_or_numerical":
                    sci_num += 1
                elif fk == "schema_or_interface":
                    schema_iface += 1
                elif fk == "dag_invariant_violation":
                    dag_inv += 1
                else:
                    other_fail += 1

            meta = obj.get("metadata") or {}
            if (
                meta.get("world_id") == "conf_m102_a03"
                and arm == "Hegel_SelectiveBoundedDAG_Online"
                and meta.get("step") == 5
                and meta.get("dag_id") in {"dag_05_r00", "dag_05_r02"}
            ):
                a03_s5_exemplars.append(
                    {
                        "probe_id": obj["probe_id"],
                        "dag_id": meta.get("dag_id"),
                        "step": meta.get("step"),
                        "compiled_sha256": rec.get("compiled_sha256"),
                        "failure_kind": rec.get("failure_kind"),
                        "errors": errs,
                    }
                )

        assert total == accepted + sci_num + schema_iface + dag_inv + other_fail
        by_arm[arm] = {
            "total_compositional_probes": total,
            "accepted": accepted,
            "scientific_or_numerical_rejected": sci_num,
            "schema_or_interface_rejected": schema_iface,
            "dag_invariant_violation_rejected": dag_inv,
            "other_rejected": other_fail,
            "interface_or_invariant_combined": schema_iface + dag_inv,
            "interface_or_invariant_share_pct": round(100.0 * (schema_iface + dag_inv) / max(1, total), 2),
            "keyerror_train_count": keyerror_train,
        }

    assert by_arm["Eager_BoundedDAG_Online"]["total_compositional_probes"] == 163
    assert by_arm["Eager_BoundedDAG_Online"]["accepted"] == 13
    assert by_arm["Eager_BoundedDAG_Online"]["schema_or_interface_rejected"] == 74
    assert by_arm["Hegel_SelectiveBoundedDAG_Online"]["total_compositional_probes"] == 142
    assert by_arm["Hegel_SelectiveBoundedDAG_Online"]["accepted"] == 5
    assert by_arm["Hegel_SelectiveBoundedDAG_Online"]["schema_or_interface_rejected"] == 92
    assert by_arm["Hegel_SelectiveBoundedDAG_Online"]["dag_invariant_violation_rejected"] == 3
    assert by_arm["Hegel_SelectiveBoundedDAG_Online"]["keyerror_train_count"] == 58
    assert {e["probe_id"] for e in a03_s5_exemplars} == {"m102p_66fb6a115dbc4ef2", "m102p_1ab4c643669743f1"}

    return {
        "confirmation_by_arm": by_arm,
        "a03_s5_monolithic_splice_exemplars": sorted(a03_s5_exemplars, key=lambda x: str(x["dag_id"])),
        "scope_note": (
            "Filtering ABI-incompatible node combinations prevents wasted container probes in M10.2.1; "
            "no retrospective pass-rate or token credit is imputed onto sealed M10.2 scores."
        ),
    }


def _audit_v06_u02_historical_guard_scope() -> dict[str, Any]:
    u02_raw = json.loads((M1011_DIR / "01_u02_guard_collision_and_satisfiability_audit.json").read_text(encoding="utf-8"))
    total_snapshots = 0
    skip_satisfying_snapshots = 0
    calls_on_skip_steps = 0
    v2_on_skip_steps = 0
    step_rows: list[dict[str, Any]] = []

    for wid in sorted(u02_raw["by_world"].keys()):
        w_blob = u02_raw["by_world"][wid]
        for sr in w_blob["steps"]:
            total_snapshots += 1
            dag_cnt = int(sr["dag_count"])
            has_dist = bool(sr["has_distinguishing_negatives"])
            sat_ok = bool(sr["feasible_domain_satisfiable"])
            # Production M10.2 skip predicate (`run_m10_2_selective_bounded_dag_experiment.py` guard precheck)
            would_skip = bool(dag_cnt >= 2 and ((not has_dist) or (not sat_ok)))
            c_cnt = int(sr["historical_guard_calls"])
            c_v2 = int(sr["historical_guard_v2"])
            if would_skip:
                skip_satisfying_snapshots += 1
                calls_on_skip_steps += c_cnt
                v2_on_skip_steps += c_v2
            step_rows.append(
                {
                    "world_id": wid,
                    "step": int(sr["step"]),
                    "dag_count": dag_cnt,
                    "verified_overlap_pairs": sr["verified_overlap_pairs"],
                    "feasible_domain_satisfiable": sat_ok,
                    "has_distinguishing_negatives": has_dist,
                    "historical_guard_calls": c_cnt,
                    "historical_guard_v2": c_v2,
                    "satisfies_m10_2_production_skip_predicate_at_step_end": would_skip,
                }
            )

    assert total_snapshots == 64
    assert int(u02_raw["historical_post_overlap_unadopted_guard_calls"]) == 86
    assert int(u02_raw["historical_post_overlap_unadopted_guard_v2"]) == 1663837
    assert int(u02_raw["caught_by_zero_llm_precheck_steps"]) == 43
    assert skip_satisfying_snapshots == 10
    assert calls_on_skip_steps == 10
    assert v2_on_skip_steps == 249347

    return {
        "historical_post_overlap_unadopted_guard_calls": 86,
        "historical_post_overlap_unadopted_guard_v2": 1663837,
        "m10_1_1_broad_post_overlap_step_count": 43,
        "total_sealed_step_end_snapshots_evaluated": total_snapshots,
        "step_end_snapshots_matching_production_skip_predicate": skip_satisfying_snapshots,
        "historical_calls_on_matching_step_end_snapshots": calls_on_skip_steps,
        "historical_v2_on_matching_step_end_snapshots": v2_on_skip_steps,
        "counterfactual_savings_claimed": False,
        "scope_clarification": (
            "86 calls / 1,663,837 v2 is the historical M10.1 post-overlap unadopted guard expenditure across 43 steps. "
            "Evaluating the actual M10.2 production skip predicate (`not has_distinguishing_negatives or not satisfiable`) "
            "on the 64 sealed end-of-step checkpoints matches 10 snapshots (10 historical calls / 249,347 v2). "
            "Because step-end checkpoints differ from exact pre-invocation states, 249,347 v2 is NOT claimed as counterfactual savings. "
            "Additionally, M10.1.1's greedy 4-round cover is upgraded in M10.2.1 to exact bounded <=4-clause backtracking."
        ),
        "per_snapshot_evaluation": step_rows,
    }


def _audit_v12_u09_residual_and_diagnostics() -> dict[str, Any]:
    u09_fp = M1011_DIR / "04_u09_t05_t06_production_gate_regression.json"
    u09 = json.loads(u09_fp.read_text(encoding="utf-8"))
    res = u09["results"]

    c03_s1 = res["alpha_m100_c03_batch_01__blind_continual_campaign"]
    c03_s4 = res["alpha_m100_c03_batch_04__blind_continual_campaign"]
    c04_s5 = res["beta_m100_c04_batch_05__blind_continual_campaign"]

    assert c03_s1["production_schema_valid"] is True
    assert c03_s4["production_schema_valid"] is False and c03_s4["errors"] is None and c03_s4["raw_stdout"] is None
    assert c04_s5["production_schema_valid"] is False and c04_s5["errors"] is None and c04_s5["raw_stdout"] is None

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from hegel_machine.cognition.m10_0_reliable_modular_amortization_and_bidirectional_withdrawal_world import (
        CONFIRMATION_M100_WORLD_SPECS,
        build_m100_world_tasks,
    )

    from hegel_machine.cognition.m8_persistent_variational_planner import PersistentMechanismGraph
    from hegel_machine.cognition.m9_8_blind_mismatch_and_selective_dependency_world import (
        assemble_m98_graph_diagonal_payload,
    )

    specs = {spec.world_id: spec for spec in CONFIRMATION_M100_WORLD_SPECS}
    diagnostics = []
    for world, step, frozen_name, component in (
        ("alpha_m100_c03", 4, "_verified_upstream.py", "upstream"),
        ("beta_m100_c04", 5, "_verified_downstream.py", "downstream"),
    ):
        spec = specs[world]
        task = build_m100_world_tasks(spec)[1][step - 1]
        stream_dir = M100_CONF_DIR / "continual_streams" / world / "Hegel_SelectiveConditionExpansion_Online"
        episode_dir = stream_dir / task.task_id
        summary_path = episode_dir / "00_episode_summary.json"
        snapshot = episode_dir / "04_submitted_artifacts_snapshot"
        submitted = sorted(snapshot.glob("*.py"))
        candidate = snapshot / "batch_solver.py"
        checkpoint = stream_dir / f"graph_ckpt_after_step_{step - 1:02d}.json"
        end_checkpoint = stream_dir / f"graph_ckpt_after_step_{step:02d}.json"
        sources = [summary_path, checkpoint, end_checkpoint, *submitted]
        _verify_manifest_subset(M100_CONF_DIR, [fp.relative_to(M100_CONF_DIR).as_posix() for fp in sources])

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_files = summary["public_setup_receipt"]["files_sha256"]
        pre_trial = summary["pre_llm_trial_receipt"]
        binding_id = pre_trial[f"selected_{component}_id"]
        prefix = json.loads(checkpoint.read_text(encoding="utf-8"))
        binding = prefix["questions"]["__m9_4_mechanism_executable_bindings__"]["bindings"][binding_id]
        frozen_code = binding["canonical_algorithm_code"] or binding["parameterized_closure_code"]
        dependencies = {frozen_name: frozen_code}
        payload_name = "_upstream_param_payload.json"
        if f"/holdout_task/{payload_name}" in expected_files:
            # The synthesis step can update the calibration graph before staging the payload.
            for graph_path in (checkpoint, end_checkpoint):
                graph = PersistentMechanismGraph.load_checkpoint(graph_path)
                payload = json.dumps(assemble_m98_graph_diagonal_payload(spec.to_m98_compat_spec(), graph), sort_keys=True)
                if hashlib.sha256(payload.encode("utf-8")).hexdigest() == expected_files[f"/holdout_task/{payload_name}"]:
                    dependencies[payload_name] = payload
                    break
            else:
                raise ValueError(f"Could not reconstruct the sealed calibration payload for {task.task_id}")

        with tempfile.TemporaryDirectory(prefix="m1021_u09_") as td:
            tmp = Path(td)
            setup = tmp / "setup.py"
            setup.write_text(task.public_setup_py.replace("/holdout_task/", str(tmp) + "/"), encoding="utf-8")
            (tmp / candidate.name).write_bytes(candidate.read_bytes())
            local_env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            subprocess.run([sys.executable, "-E", str(setup)], cwd=tmp, env=local_env, check=True, capture_output=True, timeout=60)
            validator = tmp / "validate_public_schema.py"
            validator_sha = _sha256_file(validator)
            replay = "import runpy; runpy.run_path('validate_public_schema.py', run_name='__main__')"
            bare = subprocess.run([sys.executable, "-E", "-c", replay], cwd=tmp, env=local_env, capture_output=True, text=True, timeout=60)
            bare_error = bare.stderr.strip().splitlines()[-1] if bare.stderr.strip() else ""
            if bare.returncode != 1 or not bare_error.startswith("ModuleNotFoundError:"):
                raise ValueError(f"Unexpected standalone wrapper diagnostic for {task.task_id}: {bare_error}")

            for fp in submitted:
                code = fp.read_text(encoding="utf-8").replace("/holdout_task/", str(tmp) + "/")
                (tmp / fp.name).write_text(code, encoding="utf-8")
            for filename, content in dependencies.items():
                if hashlib.sha256(content.encode("utf-8")).hexdigest() != expected_files[f"/holdout_task/{filename}"]:
                    raise ValueError(f"Reconstructed {filename} differs from the sealed receipt for {task.task_id}")
                (tmp / filename).write_text(content, encoding="utf-8")
            run = subprocess.run([sys.executable, "-E", "-c", replay], cwd=tmp, env=local_env, capture_output=True, text=True, timeout=60)
            if not run.stdout.strip():
                raise ValueError(f"Validator emitted no JSON for {task.task_id}: {run.stderr}")
            report = json.loads(run.stdout.splitlines()[-1])
            if run.returncode != (0 if report["schema_valid"] else 1):
                raise ValueError(f"Validator exit code differs from its schema verdict for {task.task_id}")
            diagnostics.append({
                "short_label": f"{world}/S{step}",
                "episode": task.task_id,
                "candidate_path": candidate.relative_to(REPO_ROOT).as_posix(),
                "candidate_sha256": _sha256_file(candidate),
                "component_dependency_sha256": {name: expected_files[f"/holdout_task/{name}"] for name in dependencies},
                "validator_sha256": validator_sha,
                "original_m10_0_validator_sha256": expected_files["/holdout_task/validate_public_schema.py"],
                "standalone_wrapper_replay_error": bare_error,
                "returncode": run.returncode,
                "validator_report": report,
                "sealed_pre_llm_scientific_rejection_errors": pre_trial["probe_result"]["scientific_probe_receipt"]["errors"],
                "sealed_final_public_qualification_status": summary["public_qualification_status"],
                "sealed_final_private_instance_diagnostics": summary["verifier_report"]["verifier_metrics"]["instance_diagnostics"],
            })

    return {
        "source_artifact": "docs/evidence/m10_1_1_audit_closure_and_contract_reverification_20261128/04_u09_t05_t06_production_gate_regression.json",
        "source_sha256": _sha256_file(u09_fp),
        "production_wiring_verified": True,
        "rejection_diagnostics_source": "zero-LLM local replay of the production T05/T06 validator on the M10.0 public task, with and without the sealed candidate dependencies, plus sealed M10.0 scientific gate records",
        "rejection_diagnostics": diagnostics,
        "unresolved_public_to_private_residual_preserved": {
            "episode": "alpha_m100_c03_batch_01__blind_continual_campaign",
            "short_label": "alpha_m100_c03/S1",
            "production_schema_valid": True,
            "disclosure": "Passes public schema + T05 derivative/coupon consistency gate while still missing private extrapolation threshold; T05 is not a universal private-error eliminator.",
        },
        "missing_diagnostic_detail_in_sealed_m10_1_1_json": [
            {
                "episode": "alpha_m100_c03_batch_04__blind_continual_campaign",
                "short_label": "alpha_m100_c03/S4",
                "production_schema_valid": False,
                "errors_preserved": False,
                "raw_stdout_preserved": False,
                "errors_as_sealed": None,
                "raw_stdout_as_sealed": None,
            },
            {
                "episode": "beta_m100_c04_batch_05__blind_continual_campaign",
                "short_label": "beta_m100_c04/S5",
                "production_schema_valid": False,
                "errors_preserved": False,
                "raw_stdout_preserved": False,
                "errors_as_sealed": None,
                "raw_stdout_as_sealed": None,
            },
        ],
        "beta_kkt_uncertainty_gate_scope": {
            "nature": "empirical_risk_gate",
            "universal_statistical_coverage_guarantee": False,
            "shared_layer2_default_opt_in": "_enforce_kkt_uncertainty_budget defaults to False in shared Layer 2 and is explicitly enabled in M10.0 validate_public_schema.py.",
            "layer2_synthetic_negative_control": res["layer2_strict_beta_uncertainty_gate_rejects_tight_slack"],
        },
    }


def build_03_reconciled_ledgers_and_stats(dev_sum: dict[str, Any], conf_sum: dict[str, Any]) -> dict[str, Any]:
    conf_v03 = _compute_2d_activity_x_outcome_ledger(M102_CONF_DIR, conf_sum, is_confirmation=True)
    dev_v03 = _compute_2d_activity_x_outcome_ledger(M102_DEV_DIR, dev_sum, is_confirmation=False)
    v10_inf, v10_kstar = _recompute_unrounded_inference_and_k_star(conf_sum)
    v04_tax = _audit_v04_compositional_probe_taxonomy()
    v06_u02 = _audit_v06_u02_historical_guard_scope()
    v12_u09 = _audit_v12_u09_residual_and_diagnostics()

    return {
        "schema": "hegel_m10_2_1_reconciled_ledgers_and_stats_v1",
        "paid_llm_calls": 0,
        "v03_activity_x_outcome_ledger": {
            "confirmation": conf_v03,
            "dev_macro_activity_totals_v2": dev_v03["macro_activity_totals_v2"],
            "dev_retagged_subbucket_breakdown_v2": dev_v03["retagged_subbucket_breakdown_v2"],
        },
        "v10_unrounded_cluster_inference": v10_inf,
        "v10_structured_k_star_decomposition": v10_kstar,
        "v04_compositional_probe_failure_taxonomy": v04_tax,
        "v06_u02_historical_guard_scope": v06_u02,
        "v12_u09_residual_and_diagnostic_disclosure": v12_u09,
    }


# ============================================================================
# 6. Deliverable JSON 04 — `V08, V09, V11` Claim Boundaries & Cross-Milestone Anchors
# ============================================================================


def build_04_claim_boundaries_and_milestone_context(
    conf_sum: dict[str, Any],
    j01: dict[str, Any],
    j02: dict[str, Any],
    j03: dict[str, Any],
) -> dict[str, Any]:
    # Verify all 24 confirmation final checkpoints' external probe receipt indices & withdrawal tickets
    wids = sorted({s["world_id"] for s in conf_sum["streams"]})
    total_indexed_receipts = 0
    withdrawal_tickets_verified: list[dict[str, Any]] = []

    for w in wids:
        for arm in ARMS:
            st_dir = M102_CONF_DIR / "continual_streams" / w / arm
            ck16 = json.loads((st_dir / "graph_ckpt_after_step_16.json").read_text(encoding="utf-8"))
            idx_blob = ck16["questions"][PROBE_RECEIPT_INDEX_FOREST_KEY]
            entries = idx_blob.get("entries") or idx_blob.get("receipts") or idx_blob.get("indexed_probe_receipts") or {}
            for pid, meta_idx in entries.items():
                fp = st_dir / "probe_receipts" / f"{pid}.json"
                raw_env = json.loads(fp.read_text(encoding="utf-8"))
                exp_env_sha = meta_idx.get("envelope_sha256")
                if exp_env_sha:
                    assert raw_env["envelope_sha256"] == exp_env_sha
                total_indexed_receipts += 1

    for st in conf_sum["streams"]:
        for wd in st.get("cut_withdrawal_receipts") or []:
            withdrawal_tickets_verified.append(
                {
                    "world_id": st["world_id"],
                    "arm": st["arm"],
                    "receipt_id": wd["receipt_id"],
                    "old_dag_id": wd["old_dag_id"],
                    "new_dag_id": wd["new_dag_id"],
                    "preserved_evidence_level": wd.get("preserved_evidence_level"),
                }
            )

    assert total_indexed_receipts == 1526
    assert len(withdrawal_tickets_verified) == 2

    # Read M10.0 & M10.0.1 sealed summaries for zero-hardcode cross-milestone boundary reporting
    m100_sum = json.loads((M100_CONF_DIR / "m10_0_continual_summary.json").read_text(encoding="utf-8"))
    m1001_lift = json.loads((M1001_DIR / "03_m100_archived_solvers_lifting_coverage_inventory.json").read_text(encoding="utf-8"))

    h_m100 = m100_sum["arm_outcome_totals"]["Hegel_SelectiveConditionExpansion_Online"]
    m_m100 = m100_sum["arm_outcome_totals"]["Flat_MonolithicConditionalTable_Online"]
    p_m100 = m100_sum["arm_outcome_totals"]["Flat_PlainModuleRegistry_Online"]

    c_h_m100 = int(m100_sum["arm_cost_ledgers"]["Hegel_SelectiveConditionExpansion_Online"]["scope1_in_stream_total"]["proxy_v2_u_010c_4o"])
    c_m_m100 = int(m100_sum["arm_cost_ledgers"]["Flat_MonolithicConditionalTable_Online"]["scope1_in_stream_total"]["proxy_v2_u_010c_4o"])
    c_p_m100 = int(m100_sum["arm_cost_ledgers"]["Flat_PlainModuleRegistry_Online"]["scope1_in_stream_total"]["proxy_v2_u_010c_4o"])

    m100_wids = list(m100_sum["stage_S_summaries"].keys())
    diffs_hm_m100 = [
        float(
            int(m100_sum["arm_cost_ledgers"]["Hegel_SelectiveConditionExpansion_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"])
            - int(m100_sum["arm_cost_ledgers"]["Flat_MonolithicConditionalTable_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"])
        )
        for w in m100_wids
    ]
    diffs_hp_m100 = [
        float(
            int(m100_sum["arm_cost_ledgers"]["Hegel_SelectiveConditionExpansion_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"])
            - int(m100_sum["arm_cost_ledgers"]["Flat_PlainModuleRegistry_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"])
        )
        for w in m100_wids
    ]
    m100_pct_mono = round(100.0 * (c_h_m100 - c_m_m100) / c_m_m100, 2)
    m100_wins_mono = sum(1 for d in diffs_hm_m100 if d < 0)
    m100_p_mono = _exact_two_sided_sign_flip_p(diffs_hm_m100)
    m100_pct_plain = round(100.0 * (c_h_m100 - c_p_m100) / c_p_m100, 2)
    m100_p_plain = _exact_two_sided_sign_flip_p(diffs_hp_m100)
    s08_m100 = m100_sum["step08_routing_and_plain_dict_ablation_summary"]
    m100_pd_tot = int(s08_m100.get("total_cases") or s08_m100.get("case_count") or (len(m100_wids) * 2))
    m100_pd_match = int(s08_m100.get("plain_dict_candidate_sha_matches") or s08_m100.get("plain_dict_parity_matches") or m100_pd_tot)

    # Dynamic references from j01, j02, j03, conf_sum for claim matrix
    hm_pool = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["pooled_all"]["Hegel_Selective_minus_Flat_Monolithic"]
    he_pool = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["pooled_all"]["Hegel_Selective_minus_Eager_BoundedDAG"]
    sb_hm = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["stratum_b_combined"]["Hegel_Selective_minus_Flat_Monolithic"]
    sb1_hm = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["stratum_b1_unseen_static_topology"]["Hegel_Selective_minus_Flat_Monolithic"]
    sb2_hm = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["stratum_b2_shift_order_and_regime_switch"]["Hegel_Selective_minus_Flat_Monolithic"]
    ident = j03["v03_activity_x_outcome_ledger"]["confirmation"]["exact_conservation_identity_H_minus_M"]
    f_ev = j03["v03_activity_x_outcome_ledger"]["confirmation"]["failed_surgery_events_breakdown"]
    h_fev = int(f_ev["Hegel_SelectiveBoundedDAG_Online"]["count"])
    e_fev = int(f_ev["Eager_BoundedDAG_Online"]["count"])
    e_v01 = j01["confirmation_pre_llm_health_probe_audit"]["Eager_BoundedDAG_Online"]
    h_v01 = j01["confirmation_pre_llm_health_probe_audit"]["Hegel_SelectiveBoundedDAG_Online"]
    cap_p = int(j01["referenced_original_artifacts"]["preregistered_max_pre_llm_probes_per_step"])
    n_aff = len(j02["directly_affected_episodes"])
    h_nonclean = int(j02["incident_summary"]["first_contaminated_nested_checkpoint_H"])
    comp_passes = int(conf_sum["arm_outcome_totals"]["Hegel_SelectiveBoundedDAG_Online"]["compositional_reuse_passes"])
    u02_s = j03["v06_u02_historical_guard_scope"]
    v12_res = j03["v12_u09_residual_and_diagnostic_disclosure"]["unresolved_public_to_private_residual_preserved"]["short_label"]
    sb_boot_lo, sb_boot_hi = [x * 100.0 for x in sb_hm["quality_bootstrap_95ci_unrounded"]]
    sb_t_lo, sb_t_hi = [x * 100.0 for x in sb_hm["quality_paired_t_95ci_unrounded"]]

    return {
        "schema": "hegel_m10_2_1_claim_boundaries_and_milestone_context_v1",
        "paid_llm_calls": 0,
        "m10_2_external_witness_integrity": {
            "confirmation_streams_verified": len(wids) * len(ARMS),
            "total_indexed_external_probe_receipts_verified": total_indexed_receipts,
            "real_withdrawal_tickets_verified": len(withdrawal_tickets_verified),
            "withdrawal_tickets": withdrawal_tickets_verified,
        },
        "m10_0_prescribed_interface_reference": {
            "n_clusters": len(m100_wids),
            "episodes_per_arm": int(h_m100["episode_count"]),
            "hegel_passes": int(h_m100["strict_passes"]),
            "monolithic_passes": int(m_m100["strict_passes"]),
            "plain_modular_passes": int(p_m100["strict_passes"]),
            "hegel_scope1_v2": c_h_m100,
            "monolithic_scope1_v2": c_m_m100,
            "plain_modular_scope1_v2": c_p_m100,
            "pct_vs_monolithic": m100_pct_mono,
            "clusters_cheaper_vs_monolithic": m100_wins_mono,
            "sign_flip_p_vs_monolithic": m100_p_mono,
            "pct_vs_plain_modular": m100_pct_plain,
            "clusters_cheaper_vs_plain_modular": sum(1 for d in diffs_hp_m100 if d < 0),
            "sign_flip_p_vs_plain_modular": m100_p_plain,
            "plain_dict_parity_matches": m100_pd_match,
            "plain_dict_parity_total": m100_pd_tot,
        },
        "m10_0_1_ast_lifter_scope_reference": {
            "evaluated_archived_solvers": int(m1001_lift["audited_solver_count"]),
            "lifter_supported_count": int(m1001_lift["total_lifted_scalar_programs"]),
            "lifter_unsupported_count": int(m1001_lift["category_counts"]["lifter_unsupported"]),
        },
        "stratum_b_substructure_disclosure": {
            "stratum_b_total_clusters": sb_hm["n_clusters"],
            "stratum_b1": {
                "n_clusters": sb1_hm["n_clusters"],
                "world_ids": sb1_hm["world_ids"],
                "definition_en": "Held-out static topologies relative to the M10.2 dev calibration split (`chain_k4_deep_cascade`, `asymmetric_skip_dag_k4`).",
                "definition_zh": "相对于本次 M10.2 开发校准集的静态拓扑留出子层（`chain_k4_deep_cascade`、`asymmetric_skip_dag_k4`；注：M10.1 历史阶段曾研究过相关深链与跨层家族，此处未见指相对本轮开发流）。",
            },
            "stratum_b2": {
                "n_clusters": sb2_hm["n_clusters"],
                "world_ids": sb2_hm["world_ids"],
                "definition_en": "Shift-order and regime-switch stratum (`diamond_k4_coupled_first`, `hybrid_mono_to_split_shift`), NOT unseen static graph topologies.",
                "definition_zh": "漂移到达次序与单体↔可分机制切换子层（`diamond_k4_coupled_first`、`hybrid_mono_to_split_shift`），不能笼统称为未见复杂静态拓扑。",
            },
        },
        "supported_vs_narrowed_claims_matrix": [
            {
                "topic_id": "C1_prescribed_interface_m10_0",
                "supported_en": (
                    f"Under a prescribed 2-stage interface (`M10.0`), confirmed `{m100_pct_mono:+.2f}%` Scope-1 cost reduction vs monolithic "
                    f"(`{m100_wins_mono}/{len(m100_wids)}` clusters cheaper, `p = {m100_p_mono}`), while plain-dict substrate parity is `{m100_pd_match}/{m100_pd_tot}`."
                ),
                "narrowed_or_withdrawn_en": (
                    f"Does NOT prove arbitrary modularization or graph containers beat plain modular tables "
                    f"(`{m100_pct_plain:+.2f}%`, `p = {m100_p_plain}` vs `Flat_PlainModuleRegistry_Online` was not statistically significant)."
                ),
                "supported_zh": (
                    f"给定两阶段接口契约时（`M10.0`），相对单体条件表取得确认省算 `{m100_pct_mono:+.2f}%`（`{m100_wins_mono}/{len(m100_wids)}` 全簇更省，精确 `p = {m100_p_mono}`），"
                    f"且同特征普通字典路由一致率 `{m100_pd_match}/{m100_pd_tot}`。"
                ),
                "narrowed_or_withdrawn_zh": (
                    f"不宣称任意模块化或图容器天然优于普通模块表（`M10.0` 相对 `Flat_PlainModuleRegistry_Online` 为 `{m100_pct_plain:+.2f}%`、`p = {m100_p_plain}`，未达统计显著）。"
                ),
            },
            {
                "topic_id": "C2_descaffolding_and_ast_heuristic_v09",
                "supported_en": (
                    f"Prompts remove explicit `panel_a/b/c` splitting recipes (`a03/S3` initial request SHA verified), and `M10.2` discovers genuine "
                    f"multi-node DAGs (`K=3,4`, shared fan-out `exec_count==1`) with `{comp_passes}` solver-free compositional passes."
                ),
                "narrowed_or_withdrawn_en": (
                    "Withdrawn any claim of zero domain priors or formal AST separability proofs: public `study` dicts retain symmetric auxiliary calibration sub-tables, "
                    "investment-gate `stat_00..stat_17` groups encode domain structure, and `inspect_monolithic_code_ast_separability` is a bounded syntactic heuristic "
                    "with known dead-code/alias false positives and false negatives."
                ),
                "supported_zh": (
                    f"初始与编辑提示词已移除显式 `panel_a/b/c` 切分配方（`a03/S3` 请求哈希核验一致），并在无切分示例下发现真实多节点图（`K=3,4`、共享扇出 `exec_count==1`）与 `{comp_passes}` 次组合免求解通过。"
                ),
                "narrowed_or_withdrawn_zh": (
                    "撤回“完全无领域先验”或“AST 数学可分性证明”表述：公共 `study` 对三臂对称保留辅助校准子表，投资门特征分组含统计结构先验，`inspect_monolithic_code_ast_separability` 仅为廉价语法启发式（存在死代码/无关字典假阳性与函数别名假阴性）。"
                ),
            },
            {
                "topic_id": "C3_pooled_unknown_cut_economics_v03",
                "supported_en": (
                    f"Against an equal-info monolithic baseline that copies helper functions in-code, known pooled `M10.2` `Scope-1` cost is "
                    f"`{hm_pool['pct_cost_change']:+.2f}%` (`{hm_pool['total_cost_delta_v2']:+,} v2`, `p = {hm_pool['cost_sign_flip_p_exact']:.4f}`), "
                    f"decomposed by actual activity into `{ident['delta_all_solving_synth_fallback_v2']:+,} v2` (`{ident['pct_all_solving_synth_fallback']:+.2f}%`) "
                    f"all solving/synthesis/fallback + `{ident['delta_all_structure_proposals_v2']:,} v2` proposals + `{ident['delta_guard_induction_v2']:,} v2` guards."
                ),
                "narrowed_or_withdrawn_en": (
                    "Retired conditional pure-solve vs external-shell-tax bucketing (which excluded failed node synthesis and fallback solves); "
                    "conversely, does NOT claim no unknown-cut method could ever amortize."
                ),
                "supported_zh": (
                    f"面对可跨幕读取归档并内部复制 helper 的强单体基线，本实现总体已知 `Scope-1` 为 `{hm_pool['pct_cost_change']:+.2f}%`（`{hm_pool['total_cost_delta_v2']:+,} v2`，`p = {hm_pool['cost_sign_flip_p_exact']:.4f}`）；"
                    f"按实际活动对齐为全部求解/合成/回退 `{ident['delta_all_solving_synth_fallback_v2']:+,} v2`（`{ident['pct_all_solving_synth_fallback']:+.2f}%`）"
                    f"+ 全部结构提议 `{ident['delta_all_structure_proposals_v2']:+,} v2` + 守卫差 `{ident['delta_guard_induction_v2']:+,} v2`。"
                ),
                "narrowed_or_withdrawn_zh": (
                    "废止把失败节点合成与单体回退移出求解活动的条件分桶口径；同时不把当前管线未净胜外推为“一切未知切口图皆不可能摊销”。"
                ),
            },
            {
                "topic_id": "C4_selective_vs_eager_and_protocol_deviations_v01_v02",
                "supported_en": (
                    f"Observed `Hegel_Selective` (`{he_pool['arm_a_passes']}/{he_pool['total_episodes']}`) incurred fewer failed-surgery/fallback paths than "
                    f"`Eager_BoundedDAG` (`{he_pool['arm_b_passes']}/{he_pool['total_episodes']}`, `{h_fev}` vs `{e_fev}` failed-search events, `{he_pool['pct_cost_change']:+.2f}%` known `Scope-1`)."
                ),
                "narrowed_or_withdrawn_en": (
                    f"Withdrawn clean single-factor Equal-{cap_p}-Probe causal confirmation claim on the sealed run: `Eager` (`{e_v01['episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call']}` eps, "
                    f"`>={e_v01['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}` novel) and `Selective` (`{h_v01['episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call']}` eps, "
                    f"`>={h_v01['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}` novel) ran an uncounted extra pre-LLM health CV probe (`V01`), "
                    f"external `codex-router` `rc=2` interrupted `{n_aff}` episodes (`V02`), and `H = {h_nonclean}` is NOT pre-fault."
                ),
                "supported_zh": (
                    f"在已观测管线结果中，`Hegel_Selective`（`{he_pool['arm_a_passes']}/{he_pool['total_episodes']}`）相比 `Eager_BoundedDAG`（`{he_pool['arm_b_passes']}/{he_pool['total_episodes']}`）"
                    f"记录到的失败搜索与回退路径更少（`{h_fev}` vs `{e_fev}` 次失败图搜索事件，已知 `Scope-1` `{he_pool['pct_cost_change']:+.2f}%`）。"
                ),
                "narrowed_or_withdrawn_zh": (
                    f"撤回将该封存运行称为“无故障严格等 `{cap_p}` 探针单因子因果确证”：`Eager`（`{e_v01['episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call']}` 幕，"
                    f"确定新代码图 `>={e_v01['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`）与 `Selective`（`{h_v01['episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call']}` 幕，"
                    f"`>={h_v01['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`）存在未计入 `{cap_p}` 上限的额外调前健康 CV（`V01`），"
                    f"外部 `codex-router` 故障影响 `{n_aff}` 幕（`V02`），且 `H = {h_nonclean}` 已含故障而非干净截点。"
                ),
            },
            {
                "topic_id": "C5_stratum_b_sublayers_v10_v11",
                "supported_en": (
                    f"On held-out Stratum B (`n={sb_hm['n_clusters']}`), `Hegel_Selective` tied `Mono` `{sb_hm['arm_a_passes']}/{sb_hm['total_episodes']}` vs "
                    f"`{sb_hm['arm_b_passes']}/{sb_hm['total_episodes']}` (unrounded bootstrap 95% CI `[{sb_boot_lo:+.4f}, {sb_boot_hi:+.4f}]pp`, exact `0` unknown attempts, "
                    f"`{sb_hm['total_cost_delta_v2']:+,} v2` / `{sb_hm['pct_cost_change']:+.2f}%`, `p = {sb_hm['cost_sign_flip_p_exact']}`)."
                ),
                "narrowed_or_withdrawn_en": (
                    f"Paired-`t(df={sb_hm['n_clusters'] - 1})` 95% CI is `[{sb_t_lo:+.4f}, {sb_t_hi:+.4f}]pp`, `B1` (`n={sb1_hm['n_clusters']}`) `[0, 0]` is a degenerate "
                    f"zero-variance sample interval rather than population equivalence, and `B` splits into `B1` (`n={sb1_hm['n_clusters']}` static topologies) + `B2` (`n={sb2_hm['n_clusters']}` shift order/regime switch)."
                ),
                "supported_zh": (
                    f"在留出 B 层（`n={sb_hm['n_clusters']}`）上，`Hegel_Selective` 与强单体取得 `{sb_hm['arm_a_passes']}/{sb_hm['total_episodes']}` vs `{sb_hm['arm_b_passes']}/{sb_hm['total_episodes']}`"
                    f"（未舍入簇自举 95% CI `[{sb_boot_lo:+.4f}, {sb_boot_hi:+.4f}]pp`，两臂 `0` 未知调用，已知精确差 `{sb_hm['total_cost_delta_v2']:+,} v2` / `{sb_hm['pct_cost_change']:+.2f}%`，`p = {sb_hm['cost_sign_flip_p_exact']}`）。"
                ),
                "narrowed_or_withdrawn_zh": (
                    f"小样本配对 `t(df={sb_hm['n_clusters'] - 1})` 95% CI 为 `[{sb_t_lo:+.4f}, {sb_t_hi:+.4f}]pp`，`B1`（`n={sb1_hm['n_clusters']}`）的 `[0, 0]` 仅为零样本方差退化区间而非总体等价证明，"
                    f"且 B 层须明确区分为 `B1`（`n={sb1_hm['n_clusters']}` 静态拓扑留出）与 `B2`（`n={sb2_hm['n_clusters']}` 次序/机制切换）。"
                ),
            },
            {
                "topic_id": "C6_runtime_access_hydration_and_guards_v05_v06_v07_v08_v12",
                "supported_en": (
                    f"`{total_indexed_receipts:,}/{total_indexed_receipts:,}` external probe receipts and `{len(withdrawal_tickets_verified)}/{len(withdrawal_tickets_verified)}` "
                    "real `M10.2` withdrawal tickets (`runtime_interface_healthy`) pass FK checks; `_TrackedPayloadDict` enforces runtime edge-access tracking; "
                    "`M10.2.1` code closes `V01/V02/V04/V05/V06/V07` wiring gaps."
                ),
                "narrowed_or_withdrawn_en": (
                    f"Runtime key-read + novel-numeric checks verify edge execution/access rather than causal edge necessity (`V08`); original `M10.2` `G4` verified graph/receipt loading + routing parity "
                    f"while full online policy state (`consecutive_failed_dag_searches`, archive) was completed in `M10.2.1` (`V07`); `U02` `{u02_s['historical_post_overlap_unadopted_guard_calls']}` calls are historical "
                    f"post-overlap waste (`{u02_s['step_end_snapshots_matching_production_skip_predicate']}` step-end skip matches = `{u02_s['historical_v2_on_matching_step_end_snapshots']:,} v2`, `0` counterfactual savings claimed, `V06`); "
                    f"`T05/T06` leave `{v12_res}` and dependency-restored `alpha_m100_c03/S4` passing the public schema. Dependency-restored `beta_m100_c04/S5` is rejected by the empirical KKT uncertainty gate (`V12`)."
                ),
                "supported_zh": (
                    f"`{total_indexed_receipts:,}/{total_indexed_receipts:,}` 份外部探针回执与 `{len(withdrawal_tickets_verified)}/{len(withdrawal_tickets_verified)}` 张真实 `M10.2` 撤回票（`runtime_interface_healthy`）通过外键核验；"
                    "`_TrackedPayloadDict` 执行运行时边读取/访问检查；`M10.2.1` 代码已完成 `V01/V02/V04/V05/V06/V07` 定点接线。"
                ),
                "narrowed_or_withdrawn_zh": (
                    f"运行时键读取与新数值叶子检查定名为边执行/访问追踪而非因果贡献证明（`V08`）；原 `M10.2` `G4` 验证的是图/回执冷载入与同库路由等价，完整在线策略冷却/档案恢复在 `M10.2.1` 补齐（`V07`）；"
                    f"`U02` `{u02_s['historical_post_overlap_unadopted_guard_calls']}` 次调用为历史重叠后无采纳支出（步末匹配生产 skip 为 `{u02_s['step_end_snapshots_matching_production_skip_predicate']}` 步/"
                    f"`{u02_s['historical_v2_on_matching_step_end_snapshots']:,} v2`，不宣称反事实节省，`V06`）；`T05/T06` 后 `{v12_res}` 与恢复依赖的 `alpha_m100_c03/S4` 通过公开 schema，恢复依赖的 `beta_m100_c04/S5` 被经验 KKT 不确定性门拦截（`V12`）。"
                ),
            },
        ],
    }


def main() -> None:
    t0 = monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[M10.2.1] Verifying input sealed manifests (M10.1.1 + M10.2 summaries & receipts)...", flush=True)
    _verify_all_manifest_entries(M1011_DIR)
    _verify_manifest_subset(
        M102_DEV_DIR,
        ["m10_2_selective_bounded_dag_summary.json", "all_provider_call_receipts.json"],
    )
    _verify_manifest_subset(
        M102_CONF_DIR,
        ["m10_2_selective_bounded_dag_summary.json", "all_provider_call_receipts.json"],
    )

    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    dev_sum = json.loads((M102_DEV_DIR / "m10_2_selective_bounded_dag_summary.json").read_text(encoding="utf-8"))
    conf_sum = json.loads((M102_CONF_DIR / "m10_2_selective_bounded_dag_summary.json").read_text(encoding="utf-8"))

    print("[M10.2.1] 1/4 Building 01_v01_fifth_probe_budget_errata.json...", flush=True)
    j01 = build_01_v01_fifth_probe_budget_errata(prereg, dev_sum, conf_sum)
    f01 = OUT_DIR / "01_v01_fifth_probe_budget_errata.json"
    f01.write_text(json.dumps(j01, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[M10.2.1] 2/4 Building 02_v02_router_infra_interruptions_and_bounds.json...", flush=True)
    j02 = build_02_v02_router_infra_interruptions_and_bounds(dev_sum, conf_sum)
    f02 = OUT_DIR / "02_v02_router_infra_interruptions_and_bounds.json"
    f02.write_text(json.dumps(j02, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[M10.2.1] 3/4 Building 03_v03_v04_v06_v10_v12_reconciled_ledgers_and_stats.json...", flush=True)
    j03 = build_03_reconciled_ledgers_and_stats(dev_sum, conf_sum)
    f03 = OUT_DIR / "03_v03_v04_v06_v10_v12_reconciled_ledgers_and_stats.json"
    f03.write_text(json.dumps(j03, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[M10.2.1] 4/4 Building 04_v08_v09_v11_claim_boundaries_and_milestone_context.json...", flush=True)
    j04 = build_04_claim_boundaries_and_milestone_context(conf_sum, j01, j02, j03)
    f04 = OUT_DIR / "04_v08_v09_v11_claim_boundaries_and_milestone_context.json"
    f04.write_text(json.dumps(j04, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest_lines = []
    for fp in sorted(OUT_DIR.glob("*.json")):
        manifest_lines.append(f"{_sha256_file(fp)}  {fp.name}")
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    n_ver = _verify_all_manifest_entries(OUT_DIR)
    elapsed = monotonic() - t0
    print(f"[M10.2.1] Sealed & verified {n_ver} JSON artifacts in `{OUT_DIR.relative_to(REPO_ROOT)}` ({elapsed:.2f}s, 0 LLM calls).", flush=True)


if __name__ == "__main__":
    main()
