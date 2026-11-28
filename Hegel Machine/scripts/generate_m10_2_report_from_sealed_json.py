#!/usr/bin/env python3
"""Deterministic, Zero-Hardcoded-Derived-Constants Bilingual Report Generator for `M10.2` & `M10.2.1` (`V01–V12`).

Reads ONLY sealed SHA-256-verified JSON artifacts:
  - `docs/evidence/m10_1_1_audit_closure_and_contract_reverification_20261128/*.json`
  - `docs/evidence/m10_2_preregistered_analysis_protocol.json`
  - `docs/evidence/m10_2_dev_selective_bounded_dag_calibration_20261128/m10_2_selective_bounded_dag_summary.json`
  - `docs/evidence/m10_2_selective_bounded_dag_confirmation_20261128/m10_2_selective_bounded_dag_summary.json`
  - `docs/evidence/m10_2_1_audit_closure_and_errata_20261129/*.json`

Emits:
  - `docs/58_M10_1_1_Closure_and_M10_2_Selective_Bounded_DAG_Discovery_Report.md`
  - `docs/58_M10_1_1_Closure_and_M10_2_Selective_Bounded_DAG_Discovery_Report_ZH.md`
  - `docs/58b_M10_2_1_Audit_Closure_and_Errata.md`
  - `docs/58b_M10_2_1_Audit_Closure_and_Errata_ZH.md`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
M1011_DIR = REPO_ROOT / "docs/evidence/m10_1_1_audit_closure_and_contract_reverification_20261128"
PREREG_JSON = REPO_ROOT / "docs/evidence/m10_2_preregistered_analysis_protocol.json"
DEV_JSON = REPO_ROOT / "docs/evidence/m10_2_dev_selective_bounded_dag_calibration_20261128/m10_2_selective_bounded_dag_summary.json"
CONF_JSON = REPO_ROOT / "docs/evidence/m10_2_selective_bounded_dag_confirmation_20261128/m10_2_selective_bounded_dag_summary.json"
M1021_DIR = REPO_ROOT / "docs/evidence/m10_2_1_audit_closure_and_errata_20261129"

OUT_58_EN = REPO_ROOT / "docs/58_M10_1_1_Closure_and_M10_2_Selective_Bounded_DAG_Discovery_Report.md"
OUT_58_ZH = REPO_ROOT / "docs/58_M10_1_1_Closure_and_M10_2_Selective_Bounded_DAG_Discovery_Report_ZH.md"
OUT_58B_EN = REPO_ROOT / "docs/58b_M10_2_1_Audit_Closure_and_Errata.md"
OUT_58B_ZH = REPO_ROOT / "docs/58b_M10_2_1_Audit_Closure_and_Errata_ZH.md"

ARMS: tuple[str, ...] = (
    "Flat_MonolithicArchive_Online",
    "Eager_BoundedDAG_Online",
    "Hegel_SelectiveBoundedDAG_Online",
)


def _verify_sealed_dir(d: Path) -> int:
    manifest = d / "SHA256SUMS.txt"
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        exp_sha, rel_p = ln.split("  ", 1)
        got_sha = hashlib.sha256((d / rel_p).read_bytes()).hexdigest()
        if got_sha != exp_sha:
            raise ValueError(f"SHA256 mismatch in `{d}` on `{rel_p}`: expected {exp_sha}, got {got_sha}")
    return len(lines)


def _fmt_pp_val(prop: float) -> str:
    pct = prop * 100.0
    if abs(pct) < 1e-12:
        return "0pp"
    if abs(pct - round(pct, 5)) < 1e-9:
        s = f"{pct:+.5f}".rstrip("0").rstrip(".")
        return f"{s}pp"
    return f"{pct:+.4f}pp"


def _fmt_pp_ci(ci: list[float] | None) -> str:
    if not ci or len(ci) != 2:
        return "N/A"
    return f"[{_fmt_pp_val(float(ci[0]))}, {_fmt_pp_val(float(ci[1]))}]"


def _fmt_cost_ci(ci: list[float] | None) -> str:
    if not ci or len(ci) != 2:
        return "N/A"
    return f"[{ci[0]:+,.2f}, {ci[1]:+,.2f}]"


def _fmt_pct_ratio(num: int, den: int, decimals: int = 1) -> str:
    return f"{(100.0 * float(num) / float(max(1, den))):.{decimals}f}%"


def _provenance_banner_md(
    conf: dict[str, Any],
    j01: dict[str, Any],
    j02: dict[str, Any],
    lang: str,
) -> list[str]:
    fl = j01["disclosure_flags"]
    ref = j01["referenced_original_artifacts"]
    st = j01["source_tree_freeze_vs_delivery_head"]
    ex_pre = st["pre_dev_execution_freeze"]
    ex_conf = st["confirmation_execution_freeze"]
    hd_deliv = st["post_run_delivery_anchor_head"]
    e_v01 = j01["confirmation_pre_llm_health_probe_audit"]["Eager_BoundedDAG_Online"]
    h_v01 = j01["confirmation_pre_llm_health_probe_audit"]["Hegel_SelectiveBoundedDAG_Online"]
    inc = j02["incident_summary"]
    h_nonclean = int(inc["first_contaminated_nested_checkpoint_H"])

    if lang == "zh":
        return [
            "> **协议披露与双哈希溯源横幅（`M10.2.1` 审计校准，零付费模型调用）**",
            f"> - `usage_completeness`: **`{fl['usage_completeness']}`**（确认集 `{inc['total_unknown_usage_attempts']}` / `{conf['total_logical_calls']:,}` 次逻辑调用用量未知：`Mono={inc['by_arm']['Flat_MonolithicArchive_Online']}, Eager={inc['by_arm']['Eager_BoundedDAG_Online']}, Hegel={inc['by_arm']['Hegel_SelectiveBoundedDAG_Online']}`）",
            f"> - `execution_completeness`: **`{fl['execution_completeness']}`**（`{inc['exact_account_switch_quiet_window_nameerror_verified_count']}` 次逐 UUID 核实外部 `codex-router` `ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` `NameError` + `{inc['unpreserved_planner_stderr_count']}` 次规划调用 `{inc['unpreserved_planner_stderr_call_uuid']}` 未保全 `stderr`；波及 `{len(j02['directly_affected_episodes'])}` 幕，`H = {h_nonclean}` 并非故障前干净截点）",
            f"> - `equal_pre_llm_probe_cap_verified`: **`{str(fl['equal_pre_llm_probe_cap_verified']).lower()}`**（配置上限为 `{ref['preregistered_max_pre_llm_probes_per_step']}`，但 `Eager` `{e_v01['episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call']}` 幕、`Hegel_Selective` `{h_v01['episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call']}` 幕在 `{ref['preregistered_max_pre_llm_probes_per_step']}` 次调前探针之后、首次付费调用之前执行了额外健康完整 CV 探针；前 `{ref['preregistered_max_pre_llm_probes_per_step']}` 探针均有轨迹且代码图确定全新的保守下界为 `Eager >= {e_v01['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`、`Selective >= {h_v01['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`）",
            f"> - `primary_quality_claim`: **`{fl['primary_quality_claim']}`**",
            f"> - `reported_original_score_preserved`: **`{str(fl['reported_original_score_preserved']).lower()}`**（原确认运行 `{ref['confirmation_execution_run_id']}`、协议 SHA `{ref['preregistered_protocol_sha256']}`、原汇总 SHA `{ref['confirmation_summary_sha256']}` 及原始得分/已知账本未做任何涂改）",
            f"> - **源码树冻结区分**：付费执行期（pre-dev `{ex_pre['short_commit']}` 与确认 `{ex_conf['short_commit']}`，共 `{ex_conf['python_file_count']:,}` 个 `.py` 文件）源码树 SHA-256 均为 `{ex_conf['source_tree_sha256']}`；交付锚点提交 `{hd_deliv['short_commit']}` 因更新报告脚本等变为 `{hd_deliv['source_tree_sha256']}`（外部 `codex-router` 不在仓内源码树哈希范围）。详见配套勘误 [docs/58b_M10_2_1_Audit_Closure_and_Errata_ZH.md](58b_M10_2_1_Audit_Closure_and_Errata_ZH.md)。",
        ]
    return [
        "> **Protocol Disclosure & Dual-SHA Provenance Banner (`M10.2.1` Zero-LLM Audit Calibration)**",
        f"> - `usage_completeness`: **`{fl['usage_completeness']}`** (`{inc['total_unknown_usage_attempts']}` / `{conf['total_logical_calls']:,}` confirmation logical calls with unknown usage: `Mono={inc['by_arm']['Flat_MonolithicArchive_Online']}, Eager={inc['by_arm']['Eager_BoundedDAG_Online']}, Hegel={inc['by_arm']['Hegel_SelectiveBoundedDAG_Online']}`)",
        f"> - `execution_completeness`: **`{fl['execution_completeness']}`** (`{inc['exact_account_switch_quiet_window_nameerror_verified_count']}` UUID-matched external `codex-router` `ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` `NameError` calls + `{inc['unpreserved_planner_stderr_count']}` planner call `{inc['unpreserved_planner_stderr_call_uuid']}` without preserved `stderr`; `{len(j02['directly_affected_episodes'])}` episodes affected; `H = {h_nonclean}` is NOT a clean pre-fault checkpoint)",
        f"> - `equal_pre_llm_probe_cap_verified`: **`{str(fl['equal_pre_llm_probe_cap_verified']).lower()}`** (configured cap `{ref['preregistered_max_pre_llm_probes_per_step']}`, but `Eager` `{e_v01['episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call']}` episodes and `Hegel_Selective` `{h_v01['episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call']}` episodes executed an uncounted extra pre-LLM health CV probe after `{ref['preregistered_max_pre_llm_probes_per_step']}` counted pre-probes before the first paid LLM call; conservative novel-code-map lower bound `Eager >= {e_v01['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`, `Selective >= {h_v01['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`)",
        f"> - `primary_quality_claim`: **`{fl['primary_quality_claim']}`**",
        f"> - `reported_original_score_preserved`: **`{str(fl['reported_original_score_preserved']).lower()}`** (original `run_id = {ref['confirmation_execution_run_id']}`, protocol SHA `{ref['preregistered_protocol_sha256']}`, summary SHA `{ref['confirmation_summary_sha256']}`, and raw scores/ledgers preserved untouched)",
        f"> - **Execution Freeze vs Delivery HEAD SHA**: Paid execution commits (`{ex_pre['short_commit']}` dev & `{ex_conf['short_commit']}` confirmation, `{ex_conf['python_file_count']:,}` `.py` files) shared `source_tree_sha256 = {ex_conf['source_tree_sha256']}`; post-run delivery anchor `{hd_deliv['short_commit']}` has `source_tree_sha256 = {hd_deliv['source_tree_sha256']}` (external `codex-router` outside repo tree hash). See companion errata [docs/58b_M10_2_1_Audit_Closure_and_Errata.md](58b_M10_2_1_Audit_Closure_and_Errata.md).",
    ]


def _arm_row_md(
    summary: dict[str, Any], arm: str, pre_health_extra: int | None = None, *,
    actual_pre_probe_max: int | None = None,
) -> str:
    o = summary["arm_outcome_totals"][arm]
    l_tot = summary["arm_cost_ledgers"][arm]["scope1_in_stream_total"]
    by_r = summary["arm_cost_ledgers"][arm]["by_role"]
    pct_s = _fmt_pct_ratio(int(o["strict_passes"]), int(o["episode_count"]), 1)
    probe_s = (
        float(o["pre_llm_probe_wall_ms"]) + float(o["post_llm_probe_wall_ms"]) + float(o["official_verifier_wall_ms"])
    ) / 1000.0
    counted_max = o["max_pre_llm_probes_observed"]
    total = o["total_pre_llm_probes_used"]
    if actual_pre_probe_max is None:
        extra = f" (+{pre_health_extra} extra_health_cv)" if pre_health_extra else ""
        probe_counts = f"{counted_max} ({total}{extra})"
    else:
        extra = f"+{pre_health_extra}" if pre_health_extra else ""
        probe_counts = f"{counted_max}/{actual_pre_probe_max} ({total}{extra})"
    return (
        f"| `{arm}` | **{o['strict_passes']}/{o['episode_count']} ({pct_s})** | "
        f"{o['solver_free_successes']}/{o['episode_count']} | **{o['all_role_call_free_successes']}/{o['episode_count']}** | "
        f"{o['compositional_reuse_passes']} | {probe_counts} | "
        f"{l_tot['call_count']} | {o['total_turns_used']} | **{l_tot['proxy_v2_u_010c_4o']:,}** | "
        f"{by_r['stream_solve']['proxy_v2_u_010c_4o']:,} | {by_r['dag_structure_proposal']['proxy_v2_u_010c_4o']:,} | "
        f"{by_r['dag_compile_and_node_synthesis']['proxy_v2_u_010c_4o']:,} | {by_r['dag_failed_search']['proxy_v2_u_010c_4o']:,} | "
        f"{by_r['dag_merge_withdrawal_repair']['proxy_v2_u_010c_4o']:,} | {by_r['guard_induction']['proxy_v2_u_010c_4o']:,} | "
        f"{probe_s:,.2f}s | {o['max_active_nodes_observed']}/{o['max_depth_observed']}/{o['max_fanout_observed']} |"
    )


def _activity_cost_rows_md(j03: dict[str, Any], lang: str) -> list[str]:
    v03 = j03["v03_activity_x_outcome_ledger"]["confirmation"]
    mac = v03["macro_activity_totals_v2"]
    sub = v03["retagged_subbucket_breakdown_v2"]
    ident = v03["exact_conservation_identity_H_minus_M"]
    m_m = mac["Flat_MonolithicArchive_Online"]
    m_e = mac["Eager_BoundedDAG_Online"]
    m_h = mac["Hegel_SelectiveBoundedDAG_Online"]
    s_e = sub["Eager_BoundedDAG_Online"]
    s_h = sub["Hegel_SelectiveBoundedDAG_Online"]

    if lang == "zh":
        return [
            f"| **全部求解 / 节点合成 / 单体回退**（含失败节点合成 `{s_h.get('dag_failed_search::failed_node_synth', 0):,}`、重接边合成 `{s_h.get('dag_merge_withdrawal_repair::rewire_node_synth', 0):,}`、单体回退 `{s_h.get('dag_merge_withdrawal_repair::mono_fallback', 0):,}`） | `{m_m['solver_and_code_synthesis']:,}` | `{m_e['solver_and_code_synthesis']:,}` | **`{m_h['solver_and_code_synthesis']:,}`** | **`{ident['delta_all_solving_synth_fallback_v2']:+,}` (`{ident['pct_all_solving_synth_fallback']:+.2f}%`)** |",
            f"| **全部结构提议**（采纳/完成提议 `{s_h.get('dag_structure_proposal::adopted_or_completed', 0):,}` + 失败提议 `{s_h.get('dag_failed_search::failed_proposal', 0):,}`；`Eager` 含 `{s_e.get('dag_failed_search::failed_proposal', 0):,}` 失败提议） | `{m_m['structure_proposal']:,}` | `{m_e['structure_proposal']:,}` | **`{m_h['structure_proposal']:,}`** | **`{ident['delta_all_structure_proposals_v2']:+,}`** |",
            f"| **可行域守卫归纳（`guard_induction`）** | `{m_m['guard_induction']:,}` | `{m_e['guard_induction']:,}` | **`{m_h['guard_induction']:,}`** | **`{ident['delta_guard_induction_v2']:+,}`** |",
            f"| **已知 `Scope-1` 总计（精确守恒）** | **`{m_m['scope1_total']:,}`** | **`{m_e['scope1_total']:,}`** | **`{m_h['scope1_total']:,}`** | **`{ident['delta_scope1_total_v2']:+,}` (`{100.0 * ident['delta_scope1_total_v2'] / max(1, m_m['scope1_total']):+.2f}%`)** |",
        ]
    return [
        f"| **All solving / node synthesis / monolithic fallback** (incl. Selective failed node synth `{s_h.get('dag_failed_search::failed_node_synth', 0):,}`, rewire synth `{s_h.get('dag_merge_withdrawal_repair::rewire_node_synth', 0):,}`, mono fallback `{s_h.get('dag_merge_withdrawal_repair::mono_fallback', 0):,}`) | `{m_m['solver_and_code_synthesis']:,}` | `{m_e['solver_and_code_synthesis']:,}` | **`{m_h['solver_and_code_synthesis']:,}`** | **`{ident['delta_all_solving_synth_fallback_v2']:+,}` (`{ident['pct_all_solving_synth_fallback']:+.2f}%`)** |",
        f"| **All structural proposals** (completed `{s_h.get('dag_structure_proposal::adopted_or_completed', 0):,}` + failed `{s_h.get('dag_failed_search::failed_proposal', 0):,}`; `Eager` incl. `{s_e.get('dag_failed_search::failed_proposal', 0):,}` failed) | `{m_m['structure_proposal']:,}` | `{m_e['structure_proposal']:,}` | **`{m_h['structure_proposal']:,}`** | **`{ident['delta_all_structure_proposals_v2']:+,}`** |",
        f"| **Feasible-domain guard induction (`guard_induction`)** | `{m_m['guard_induction']:,}` | `{m_e['guard_induction']:,}` | **`{m_h['guard_induction']:,}`** | **`{ident['delta_guard_induction_v2']:+,}`** |",
        f"| **Total Known `Scope-1` (Exact Conservation)** | **`{m_m['scope1_total']:,}`** | **`{m_e['scope1_total']:,}`** | **`{m_h['scope1_total']:,}`** | **`{ident['delta_scope1_total_v2']:+,}` (`{100.0 * ident['delta_scope1_total_v2'] / max(1, m_m['scope1_total']):+.2f}%`)** |",
    ]


def _nested_horizon_unrounded_rows_md(j03: dict[str, Any], j02: dict[str, Any], comp_key: str) -> list[str]:
    nc = j03["v10_unrounded_cluster_inference"]["nested_horizon_checkpoints"][comp_key]
    rows = []
    for hk in sorted(nc.keys()):
        r = nc[hk]
        prim_tag = " **(Primary)**" if r["is_primary_endpoint"] else ""
        pair_clean_tag = "YES" if r["is_clean_prefault_checkpoint"] else f"NO (unk={r['unknown_attempts_up_to_H']['arm_a']}+{r['unknown_attempts_up_to_H']['arm_b']})"
        campaign_faults: dict[str, set[int]] = {}
        for fault in j02["unknown_usage_calls_detail"]:
            if fault["step"] <= r["horizon_H"]:
                label = f"{fault['arm'].split('_')[0]} {fault['world_id'].split('_')[-1]}"
                campaign_faults.setdefault(label, set()).add(fault["step"])
        locations = ", ".join(
            f"{label} " + "/".join(f"S{step:02d}" for step in sorted(steps))
            for label, steps in sorted(campaign_faults.items())
        )
        campaign_clean_tag = f"NO ({locations})" if locations else "YES"
        rows.append(
            f"| `H = {r['horizon_H']}`{prim_tag} | `{pair_clean_tag}` | `{campaign_clean_tag}` | `{r['arm_a_passes']}/{r['total_episodes']}` vs `{r['arm_b_passes']}/{r['total_episodes']}` | "
            f"`{_fmt_pp_ci(r['quality_bootstrap_95ci_unrounded'])}` (`t`: `{_fmt_pp_ci(r['quality_paired_t_95ci_unrounded'])}`) | "
            f"**`{r['pct_cost_change']:+.2f}%`** (`{r['total_cost_delta_v2']:+,}`) | `{r['cluster_wins_arm_a_cheaper']}/{r['n_clusters']}` | "
            f"`{r['cost_sign_flip_p_exact']:.6f}` | `{_fmt_cost_ci(r['cost_bootstrap_95ci_unrounded'])}` | "
            f"`{r['cost_superiority_supported']}` / `{r['quality_ni_bootstrap_unrounded']}` (`t`: `{r['quality_ni_paired_t_unrounded']}`) |"
        )
    return rows


def _stratified_unrounded_rows_md(j03: dict[str, Any], lang: str) -> list[str]:
    st = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]
    labels = [
        ("pooled_all", "全体汇总", "Pooled all clusters"),
        ("stratum_a_seen_topology", "A层已见拓扑族", "Stratum A seen families"),
        ("stratum_b1_unseen_static_topology", "B1层相对开发集未见静态拓扑", "Stratum B1 held-out static topology"),
        ("stratum_b2_shift_order_and_regime_switch", "B2层漂移次序/机制切换", "Stratum B2 shift order/regime switch"),
        ("stratum_b_combined", "B层合计 (B1+B2)", "Stratum B combined (B1+B2)"),
        ("monolithic_control", "不可分单体负控", "Monolithic negative control"),
        ("multi_node_non_monolithic", "多节点非单体簇", "Multi-node non-monolithic"),
    ]
    comps = [
        ("Hegel_Selective_minus_Flat_Monolithic", "Hegel − 强单体", "Hegel − Monolithic"),
        ("Hegel_Selective_minus_Eager_BoundedDAG", "Hegel − 激进建图", "Hegel − Eager DAG"),
        ("Eager_BoundedDAG_minus_Flat_Monolithic", "激进建图 − 强单体", "Eager DAG − Monolithic"),
    ]
    rows = []
    for sk, l_zh, l_en in labels:
        if sk not in st:
            continue
        for ck, c_zh, c_en in comps:
            r = st[sk][ck]
            n_c = r["n_clusters"]
            lbl = f"{l_zh} (n={n_c})" if lang == "zh" else f"{l_en} (n={n_c})"
            cl = c_zh if lang == "zh" else c_en
            deg_mark = f" *(deg n={n_c})*" if (r.get("small_sample_or_degeneracy_note") and r["quality_bootstrap_95ci_unrounded"] == [0.0, 0.0]) else ""
            rows.append(
                f"| {cl} | {lbl} | `{r['arm_a_passes']}/{r['total_episodes']}` vs `{r['arm_b_passes']}/{r['total_episodes']}` | "
                f"`{_fmt_pp_ci(r['quality_bootstrap_95ci_unrounded'])}`{deg_mark} (`t`: `{_fmt_pp_ci(r['quality_paired_t_95ci_unrounded'])}`) | "
                f"**`{r['pct_cost_change']:+.2f}%`** (`{r['total_cost_delta_v2']:+,}`) | `{r['cost_sign_flip_p_exact']:.6f}` | "
                f"`{r['cost_superiority_supported']}` / `{r['quality_ni_bootstrap_unrounded']}` (`t`: `{r['quality_ni_paired_t_unrounded']}`) |"
            )
    return rows


def _cluster_rows_md(summary: dict[str, Any], j03: dict[str, Any]) -> list[str]:
    st_by_key = {(s["world_id"], s["arm"]): s for s in summary["streams"]}
    led = summary["arm_cost_ledgers"]
    km = j03["v10_structured_k_star_decomposition"]["Hegel_Selective_minus_Flat_Monolithic"]["per_cluster"]
    ke = j03["v10_structured_k_star_decomposition"]["Hegel_Selective_minus_Eager_BoundedDAG"]["per_cluster"]
    act_hm = j03["v03_activity_x_outcome_ledger"]["confirmation"]["per_cluster_activity_diffs_H_minus_M"]
    wids = sorted({s["world_id"] for s in summary["streams"]})
    n_ep = int(summary["primary_horizon_steps"])
    rows = []
    for w in wids:
        sh = st_by_key[(w, "Hegel_SelectiveBoundedDAG_Online")]
        sm = st_by_key[(w, "Flat_MonolithicArchive_Online")]
        se = st_by_key[(w, "Eager_BoundedDAG_Online")]
        ch = int(led["Hegel_SelectiveBoundedDAG_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"])
        cm = int(led["Flat_MonolithicArchive_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"])
        ce = int(led["Eager_BoundedDAG_Online"]["by_cluster"][w]["proxy_v2_u_010c_4o"])
        pct_m = 100.0 * (ch - cm) / max(1, cm)
        pct_e = 100.0 * (ch - ce) / max(1, ce)
        ah = act_hm[w]
        rows.append(
            f"| `{w}` | `{sh['stratum']}` | `{sh['topology_class_hidden_analytics_only']}` | "
            f"{sm['strict_passes']}/{n_ep} ({cm:,}) | {se['strict_passes']}/{n_ep} ({ce:,}) | "
            f"**{sh['strict_passes']}/{n_ep} ({ch:,})** | `{pct_m:+.2f}%` | `{ah['delta_all_solve_H_minus_M_v2']:+,} ({ah['pct_all_solve_H_minus_M']:+.2f}%)` | `{pct_e:+.2f}%` | "
            f"{sh['solver_free_successes']} / **{sh['all_role_call_free_successes']}** | "
            f"K={sh['max_active_nodes_observed']},d={sh['max_depth_observed']},fo={sh['max_fanout_observed']} | "
            f"`{km[w]['legacy_summary_K_star']} ({km[w]['usage_completeness']}) / {ke[w]['legacy_summary_K_star']} (rob={ke[w]['k_star_robust_to_nonnegative_unknown_cost']})` |"
        )
    return rows


def _claims_table_md(j04: dict[str, Any], lang: str) -> list[str]:
    rows = []
    for item in j04["supported_vs_narrowed_claims_matrix"]:
        if lang == "zh":
            rows.append(f"| `{item['topic_id']}` | {item['supported_zh']} | {item['narrowed_or_withdrawn_zh']} |")
        else:
            rows.append(f"| `{item['topic_id']}` | {item['supported_en']} | {item['narrowed_or_withdrawn_en']} |")
    return rows


def _validate_confirmation_summary(conf: dict[str, Any], raw: bytes, j01: dict[str, Any]) -> None:
    expected_sha = j01["referenced_original_artifacts"]["confirmation_summary_sha256"]
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Confirmation summary SHA-256 does not match the sealed V01 reference")
    if conf != json.JSONDecoder().decode(raw.decode("utf-8")):
        raise ValueError("In-memory confirmation summary differs from the sealed JSON")


def main() -> None:
    _verify_sealed_dir(M1011_DIR)
    _verify_sealed_dir(M1021_DIR)

    prereg = json.loads(PREREG_JSON.read_text(encoding="utf-8"))
    dev = json.loads(DEV_JSON.read_text(encoding="utf-8"))
    conf_bytes = CONF_JSON.read_bytes()
    conf = json.loads(conf_bytes)

    j01 = json.loads((M1021_DIR / "01_v01_fifth_probe_budget_errata.json").read_text(encoding="utf-8"))
    j02 = json.loads((M1021_DIR / "02_v02_router_infra_interruptions_and_bounds.json").read_text(encoding="utf-8"))
    j03 = json.loads((M1021_DIR / "03_v03_v04_v06_v10_v12_reconciled_ledgers_and_stats.json").read_text(encoding="utf-8"))
    j04 = json.loads((M1021_DIR / "04_v08_v09_v11_claim_boundaries_and_milestone_context.json").read_text(encoding="utf-8"))

    _validate_confirmation_summary(conf, conf_bytes, j01)
    assert dev["total_usage_unknown_attempt_count"] == 0
    assert j01["equal_pre_llm_probe_cap_verified"] is False
    assert j01["reported_original_score_preserved"] is True
    assert j03["v10_unrounded_cluster_inference"]["ni_boolean_flips_vs_original_summary"] == 0

    n_dev_clusters = int(prereg["splits"]["dev_calibration"]["independent_clusters"])
    n_conf_clusters = int(prereg["splits"]["confirmation_unexposed"]["independent_clusters"])
    h_steps = int(conf["primary_horizon_steps"])
    cap_probes = int(prereg["equal_resource_contracts"]["max_pre_llm_probes_per_step_all_arms"])
    ni_margin_str = _fmt_pp_val(
        float(conf["nested_horizon_curves_and_K_star"]["Hegel_Selective_minus_Flat_Monolithic"]["preregistered_quality_noninferiority_margin_per_episode"])
    )
    nested_list_str = ", ".join(str(x) for x in conf["nested_checkpoints"])
    tot_unk_conf = int(j02["incident_summary"]["total_unknown_usage_attempts"])
    n_aff_eps = len(j02["directly_affected_episodes"])
    n_stale_eps = len(j02["stale_execution_mode_label_audit"]["stale_labeled_episodes"])
    ni_flips_cnt = int(j03["v10_unrounded_cluster_inference"]["ni_boolean_flips_vs_original_summary"])

    inf_pool = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["pooled_all"]
    hm_key = "Hegel_Selective_minus_Flat_Monolithic"
    hm_p = inf_pool[hm_key]
    hm_h16 = conf["nested_horizon_curves_and_K_star"][hm_key]["nested_checkpoints"][f"H_{h_steps:02d}"]
    conf_outcomes = conf["arm_outcome_totals"]
    mono_out, eager_out, selective_out = (conf_outcomes[arm] for arm in ARMS)
    mono_v2 = conf["arm_cost_ledgers"][ARMS[0]]["scope1_in_stream_total"]["proxy_v2_u_010c_4o"]
    he_p = inf_pool["Hegel_Selective_minus_Eager_BoundedDAG"]
    for pair, other_arm in ((hm_p, ARMS[0]), (he_p, ARMS[1])):
        other = conf_outcomes[other_arm]
        pair_counts = (selective_out["strict_passes"], other["strict_passes"], selective_out["episode_count"])
        if pair_counts != (pair["arm_a_passes"], pair["arm_b_passes"], pair["total_episodes"]) or (
            other["episode_count"] != selective_out["episode_count"]
        ):
            raise ValueError("Reconciled primary endpoint disagrees with the raw confirmation scores")
    sb_hm = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["stratum_b_combined"]["Hegel_Selective_minus_Flat_Monolithic"]
    sb_he = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["stratum_b_combined"]["Hegel_Selective_minus_Eager_BoundedDAG"]
    sb1_hm = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["stratum_b1_unseen_static_topology"]["Hegel_Selective_minus_Flat_Monolithic"]
    sb2_hm = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"]["stratum_b2_shift_order_and_regime_switch"]["Hegel_Selective_minus_Flat_Monolithic"]

    v03_conf = j03["v03_activity_x_outcome_ledger"]["confirmation"]
    ident = v03_conf["exact_conservation_identity_H_minus_M"]
    f_ev = v03_conf["failed_surgery_events_breakdown"]
    h_fail_ev = int(f_ev["Hegel_SelectiveBoundedDAG_Online"]["count"])
    e_fail_ev = int(f_ev["Eager_BoundedDAG_Online"]["count"])

    u02_s = j03["v06_u02_historical_guard_scope"]
    v04_c = j03["v04_compositional_probe_failure_taxonomy"]["confirmation_by_arm"]
    v12_s = j03["v12_u09_residual_and_diagnostic_disclosure"]
    m100_ref = j04["m10_0_prescribed_interface_reference"]
    wit_ref = j04["m10_2_external_witness_integrity"]
    lift_ref = j04["m10_0_1_ast_lifter_scope_reference"]
    router_info = j02["local_codex_account_router_inspection"]
    bounds = j02["algebraic_sensitivity_bounds"]

    cons = j02["ledger_conservation_verified"]
    km_pool = j03["v10_structured_k_star_decomposition"]["Hegel_Selective_minus_Flat_Monolithic"]["pooled_all_n8"]["legacy_summary_K_star"]
    ke_pool = j03["v10_structured_k_star_decomposition"]["Hegel_Selective_minus_Eager_BoundedDAG"]["pooled_all_n8"]["legacy_summary_K_star"]

    conf_h5_by_arm = {
        a: int(j01["confirmation_pre_llm_health_probe_audit"][a]["episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call"])
        for a in ARMS
    }
    e_h5 = conf_h5_by_arm["Eager_BoundedDAG_Online"]
    h_h5 = conf_h5_by_arm["Hegel_SelectiveBoundedDAG_Online"]
    audited_cap = int(j01["referenced_original_artifacts"]["preregistered_max_pre_llm_probes_per_step"])
    conf_actual_max_by_arm = {
        a: max(
            conf["arm_outcome_totals"][a]["max_pre_llm_probes_observed"],
            audited_cap + 1 if conf_h5_by_arm[a] else 0,
        )
        for a in ARMS
    }
    dev_h5_by_arm = {
        a: int(j01["dev_pre_llm_health_probe_audit"][a]["episodes_with_5th_health_cv_after_4_preprobes_before_first_paid_call"])
        for a in ARMS
    }
    h_nonclean = int(j02["incident_summary"]["first_contaminated_nested_checkpoint_H"])
    nonclean_eps_str = ", ".join(
        sorted({f"{u['arm'].split('_')[0]} {u['world_id'].split('_')[-1]}/S{u['step']:02d}" for u in j02["unknown_usage_calls_detail"] if u["step"] <= h_nonclean})
    )
    unpres_rec = next(u for u in j02["unknown_usage_calls_detail"] if not u["stderr_preserved_in_sealed_log"])
    unpres_loc = f"{unpres_rec['arm'].split('_')[0]} {unpres_rec['world_id'].split('_')[-1]}/S{unpres_rec['step']:02d}"
    unpres_rc = unpres_rec["attempts"][0]["returncode"]
    v04_ex = j03["v04_compositional_probe_failure_taxonomy"]["a03_s5_monolithic_splice_exemplars"]
    v04_ex_str = ", ".join(f"`{x['dag_id']}`" for x in v04_ex)
    alpha_s4, beta_s5 = v12_s["rejection_diagnostics"]
    v12_wrapper_errors = ", ".join(
        f"`{row['short_label']}` → `{row['standalone_wrapper_replay_error']}`"
        for row in (alpha_s4, beta_s5)
    )
    v12_beta_errors = ", ".join(f"`{err}`" for err in beta_s5["validator_report"]["errors"])
    v12_alpha_errors = ", ".join(f"`{err}`" for err in alpha_s4["sealed_pre_llm_scientific_rejection_errors"])

    gate_rows = []
    for g in conf["structural_verification_gates"]:
        note = ""
        if g["gate_id"] == "step14_cold_hydration_and_plain_dict_parity":
            note = " *(Graph/receipt load + same-library routing parity; full online policy cooldown/archive state completed in M10.2.1 V07)*"
        gate_rows.append(f"| `{g['gate_id']}` | {g['preregistered_criterion']} | {g['observed']}{note} | **`{g['status']}`** |")

    # ========================================================================
    # 1. Calibrated `docs/58_*` (ZH & EN)
    # ========================================================================

    zh_58 = "\n".join(
        [
            f"# Hegel `M10.1.1` 契约复核与 `M10.2` 去显式切分提示选择性有界计算图发现与长程（`H = {h_steps}`）评估报告（含 `M10.2.1` 审计校准）",
            "",
            *_provenance_banner_md(conf, j01, j02, "zh"),
            "",
            f"## 1. 执行摘要、二维活动成本对齐与独立统计裁决（主终点 `H = {h_steps}`）",
            "",
            f"1. **实验设计与实际边界（`U02 / U05 / U06` + `V01 / V08 / V09` 校准）**：三臂（`Flat_MonolithicArchive_Online`、`Eager_BoundedDAG_Online`、`Hegel_SelectiveBoundedDAG_Online`）移除显式 `panel_a/b/c` 提示切分配方、统一盲名 `stat_00..stat_17`（公共 `study` 对三臂对称保留辅助校准子表，投资门特征分组含统计先验，`inspect_monolithic_code_ast_separability` 为有界语法启发式）、共享 `_TrackedPayloadDict` 运行时边读取/访问追踪（非因果贡献证明）及 `0`-LLM 守卫可满足性预检（`M10.1` 历史重叠后无采纳守卫支出为 `{u02_s['historical_post_overlap_unadopted_guard_calls']}` 次 / `{u02_s['historical_post_overlap_unadopted_guard_v2']:,} v2`，`{u02_s['total_sealed_step_end_snapshots_evaluated']}` 份步末快照中 `{u02_s['step_end_snapshots_matching_production_skip_predicate']}` 份匹配生产 skip 谓词对应 `{u02_s['historical_v2_on_matching_step_end_snapshots']:,} v2`，不作反事实节省主张）。配置调前上限均为 `{cap_probes}`，但封存运行中两图臂各有 `{e_h5}` / `{h_h5}` 幕在调前额外执行了健康 CV（已在 `M10.2.1` 代码统一进共享 `{cap_probes}` 探针控制器）。",
            f"2. **主经济对比（`Hegel_Selective − Flat_Monolithic`，`n = {n_conf_clusters}, H = {h_steps}`）**：等配可跨幕复制 helper 的强单体基线取得 **`{mono_out['strict_passes']}/{selective_out['episode_count']}`（`{_fmt_pct_ratio(mono_out['strict_passes'], selective_out['episode_count'])}`）** 与 `{mono_v2:,} v2`；`Hegel_Selective` 取得 **`{selective_out['strict_passes']}/{selective_out['episode_count']}`（`{_fmt_pct_ratio(selective_out['strict_passes'], selective_out['episode_count'])}`）**（差 `{_fmt_pp_val(hm_p['pass_rate_diff_exact'])}`，未舍入簇 Bootstrap 95% CI `{_fmt_pp_ci(hm_p['quality_bootstrap_95ci_unrounded'])}`，配对 `t` 95% CI `{_fmt_pp_ci(hm_p['quality_paired_t_95ci_unrounded'])}`），已知 `Scope-1` 净变 **`{hm_p['pct_cost_change']:+.2f}%`**（`{hm_p['total_cost_delta_v2']:+,} v2`，`{hm_p['cluster_wins_arm_a_cheaper']}/{hm_p['n_clusters']}` 簇更省，精确符号翻转 `p = {hm_p['cost_sign_flip_p_exact']:.6f}`；未知用量下界 `>= +{bounds['delta_C_H_minus_M_exact_lower_bound_v2']:,} v2`）。三项主裁决为：`cost_superiority_supported = {hm_p['cost_superiority_supported']}`、`quality_noninferiority_bootstrap_supported = {hm_p['quality_ni_bootstrap_unrounded']}`、`finite_observed_break_even_reached = {hm_h16['verdicts']['finite_observed_break_even_reached']}`（`K* = {km_pool}`）。",
            f"3. **按实际计算活动对齐的成本恒等式（`V03`，废止纯求解条件分桶口径）**：全部求解/节点合成/单体回退差 **`{ident['delta_all_solving_synth_fallback_v2']:+,} v2`（`{ident['pct_all_solving_synth_fallback']:+.2f}%`）** + 全部结构提议 **`{ident['delta_all_structure_proposals_v2']:+,} v2`** + 守卫差 **`{ident['delta_guard_induction_v2']:+,} v2`** = **`{ident['delta_scope1_total_v2']:+,} v2`**（代数反事实令提议完全免费仅 `{ident['counterfactual_free_proposal_net_delta_v2']:+,} v2` / `{ident['counterfactual_free_proposal_net_pct']:+.2f}%`）。",
            f"4. **相对激进建图基线（`Hegel_Selective − Eager_BoundedDAG`）与分层结构（`B1` vs `B2`）**：已观测管线结果中 `Hegel_Selective` 通过 **`{selective_out['strict_passes']}/{selective_out['episode_count']}`（`{_fmt_pct_ratio(selective_out['strict_passes'], selective_out['episode_count'])}`）vs `{eager_out['strict_passes']}/{selective_out['episode_count']}`（`{_fmt_pct_ratio(eager_out['strict_passes'], selective_out['episode_count'])}`）**（`{_fmt_pp_val(he_p['pass_rate_diff_exact'])}`，未舍入 Bootstrap 95% CI `{_fmt_pp_ci(he_p['quality_bootstrap_95ci_unrounded'])}`，配对 `t` `{_fmt_pp_ci(he_p['quality_paired_t_95ci_unrounded'])}`），记录到的失败图搜索事件 `{h_fail_ev}` vs `{e_fail_ev}`，已知 `Scope-1` `{he_p['pct_cost_change']:+.2f}%`（`{he_p['total_cost_delta_v2']:+,} v2`，`p = {he_p['cost_sign_flip_p_exact']:.6f}`，`K* = {ke_pool}`）。在 **B 层合计（`n = {sb_hm['n_clusters']}`，`{sb_hm['total_episodes']}` 幕，含 `B1` `{sb1_hm['n_clusters']}` 个静态拓扑留出簇与 `B2` `{sb2_hm['n_clusters']}` 个次序/机制切换簇）** 上，`Hegel − Mono` 为 `{sb_hm['arm_a_passes']}/{sb_hm['total_episodes']}` vs `{sb_hm['arm_b_passes']}/{sb_hm['total_episodes']}`（未舍入 Bootstrap CI `{_fmt_pp_ci(sb_hm['quality_bootstrap_95ci_unrounded'])}` 满足 `{ni_margin_str}`，但配对 `t` 为 `{_fmt_pp_ci(sb_hm['quality_paired_t_95ci_unrounded'])}`；两臂 `{bounds['stratum_B_H_minus_M_unknown_attempts_either_arm']}` 未知调用，精确成本差 `{sb_hm['total_cost_delta_v2']:+,} v2` / `{sb_hm['pct_cost_change']:+.2f}%`，`p = {sb_hm['cost_sign_flip_p_exact']:.6f}`；`B1` 的 `{_fmt_pp_ci(sb1_hm['quality_bootstrap_95ci_unrounded'])}` 为 `n={sb1_hm['n_clusters']}` 零样本差退化区间）。",
            f"5. **全周期 `M10.2` 物理总账**：开发集（`n={n_dev_clusters}, H={h_steps}`）`{cons['dev']['logical_calls']:,}` 调用 / `{cons['dev']['recomputed_proxy_v2_total']:,} v2`（`{cons['dev']['unknown_attempt_count']}` 未知）+ 确认集 `{cons['confirmation']['logical_calls']:,}` 调用 / `{cons['confirmation']['recomputed_proxy_v2_total']:,}+x v2`（`{cons['confirmation']['unknown_attempt_count']}` 未知）= **`{cons['combined_rd_logical_calls']:,}` 次唯一调用 / `{cons['combined_rd_known_v2']:,}+x v2`**（共 `{cons['combined_rd_unknown_attempts']}` 次未知尝试）。",
            "",
            f"## 2. 确认集（`n = {n_conf_clusters}, H = {h_steps}`，`{selective_out['episode_count']}` 幕/臂）原始得分与分角色账本（原数完整保留）",
            "",
            "| 实验臂 | 私判通过 | 零求解通过 | **整幕全角色零调用** | 组合免求解通过 | 调前探针计数峰值/实际峰值（累计+额外健康CV） | 总调用数 | 求解轮数 | Scope-1 总 v2 | stream_solve | dag_prop | dag_synth | dag_failed | dag_merge | guard_ind | 容器累计秒 | 最大 K/d/fo |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *[
                _arm_row_md(conf, a, conf_h5_by_arm[a], actual_pre_probe_max=conf_actual_max_by_arm[a])
                for a in ARMS
            ],
            "",
            "## 3. 按实际计算活动对齐的二维成本分解（`V03`）",
            "",
            "| 实际计算活动类别（不受事后成功/失败重命名影响） | `Flat_Monolithic` (`v2`) | `Eager_BoundedDAG` (`v2`) | `Hegel_Selective` (`v2`) | `Hegel − Mono` 差值 |",
            "|---|---:|---:|---:|---:|",
            *_activity_cost_rows_md(j03, "zh"),
            "",
            f"## 4. 嵌套时域轨迹（`H = {nested_list_str}`；注：`H = {h_nonclean}` 已含 `{nonclean_eps_str}` 路由故障，非干净截点）",
            "",
            "### 4.1 `Hegel_SelectiveBoundedDAG_Online − Flat_MonolithicArchive_Online`",
            "",
            "| 时域截点 | 对比双臂无故障？ | 全实验无故障？ | 通过幕数 | 未舍入质量 Bootstrap 95% CI (配对 `t` 95% CI) | Scope-1 净变 (总差 v2) | 簇胜率 | 成本 `p` | 成本均值差 Bootstrap 95% CI | 成本优效 / Boot NI (`t` NI) |",
            "|---|---|---|---|---|---:|---:|---:|---|---|",
            *_nested_horizon_unrounded_rows_md(j03, j02, "Hegel_Selective_minus_Flat_Monolithic"),
            "",
            "### 4.2 `Hegel_SelectiveBoundedDAG_Online − Eager_BoundedDAG_Online`",
            "",
            "| 时域截点 | 对比双臂无故障？ | 全实验无故障？ | 通过幕数 | 未舍入质量 Bootstrap 95% CI (配对 `t` 95% CI) | Scope-1 净变 (总差 v2) | 簇胜率 | 成本 `p` | 成本均值差 Bootstrap 95% CI | 成本优效 / Boot NI (`t` NI) |",
            "|---|---|---|---|---|---:|---:|---:|---|---|",
            *_nested_horizon_unrounded_rows_md(j03, j02, "Hegel_Selective_minus_Eager_BoundedDAG"),
            "",
            f"## 5. 主终点（`H = {h_steps}`）未舍入全精度分层统计表（`V10 / V11`）",
            "",
            "| 对比 | 分层 | 通过幕数 | 未舍入质量 Bootstrap 95% CI (配对 `t` 95% CI) | 成本净变 (总差 v2) | 成本 `p` | 成本优效 / Boot NI (`t` NI) |",
            "|---|---|---|---|---:|---:|---|",
            *_stratified_unrounded_rows_md(j03, "zh"),
            "",
            "## 6. 确认集逐簇明细、全部求解活动差与结构化 `K*`",
            "",
            "| 簇 ID | 分层 | 隐藏拓扑类 | Mono 通过 (v2) | Eager 通过 (v2) | **Hegel 通过 (v2)** | H−M 总% | H−M 全求解差 (%) | H−E 总% | 零求解 / **全零调用** | 最大 K/d/fo | 结构化 `K*` (vs M / vs E) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
            *_cluster_rows_md(conf, j03),
            "",
            "## 7. 预登记结构验证门与范围校准表（`U06 / U11 / V07 / V08`）",
            "",
            "| 结构门 ID | 预登记判据 | 实测记录与范围说明 | 裁决 |",
            "|---|---|---|---|",
            *gate_rows,
            "",
            "## 8. 开发校准集（`n = " + str(n_dev_clusters) + f", H = {h_steps}`）摘要表",
            "",
            "| 实验臂 | 私判通过 | 零求解通过 | **整幕全角色零调用** | 组合免求解通过 | 计数探针峰值(累计) | 总调用数 | 求解轮数 | Scope-1 总 v2 | stream_solve | dag_prop | dag_synth | dag_failed | dag_merge | guard_ind | 容器累计秒 | 最大 K/d/fo |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *[_arm_row_md(dev, a, dev_h5_by_arm[a]) for a in ARMS],
            "",
            "## 9. 论文可支持主张 vs 收窄/撤回主张对照表（`01_Targeted_Closure_Plan_ZH.md` §4I 对齐）",
            "",
            "| 主题 ID | 证据支持的可保留主张 | 收窄或撤回的主张 |",
            "|---|---|---|",
            *_claims_table_md(j04, "zh"),
            "",
        ]
    )

    en_58 = "\n".join(
        [
            f"# Hegel `M10.1.1` Contract Review & `M10.2` De-Scaffolded Selective Bounded DAG Discovery (`H = {h_steps}`) Report (with `M10.2.1` Audit Calibration)",
            "",
            *_provenance_banner_md(conf, j01, j02, "en"),
            "",
            f"## 1. Executive Summary, Activity-Aligned Cost Identity, & Verdicts (`H = {h_steps}` Primary Endpoint)",
            "",
            f"1. **Design & Scope Calibration (`U02 / U05 / U06` + `V01 / V08 / V09`)**: All 3 arms (`Flat_MonolithicArchive_Online`, `Eager_BoundedDAG_Online`, `Hegel_SelectiveBoundedDAG_Online`) remove explicit `panel_a/b/c` splitting recipes, use role-blind `stat_00..stat_17` observables (while symmetrically retaining auxiliary public calibration sub-tables and statistical grouping priors; `inspect_monolithic_code_ast_separability` is a bounded syntactic heuristic), enforce `_TrackedPayloadDict` runtime edge-access tracking (not causal edge necessity proof), and share `0`-LLM guard pre-checks (`M10.1` had `{u02_s['historical_post_overlap_unadopted_guard_calls']}` unadopted post-overlap guard calls = `{u02_s['historical_post_overlap_unadopted_guard_v2']:,} v2`, with `{u02_s['step_end_snapshots_matching_production_skip_predicate']}/{u02_s['total_sealed_step_end_snapshots_evaluated']}` step-end snapshots matching the production skip predicate = `{u02_s['historical_v2_on_matching_step_end_snapshots']:,} v2`, no counterfactual savings claimed). Configured pre-LLM probe cap was `{cap_probes}`, with `{e_h5}` Eager and `{h_h5}` Selective episodes executing an uncounted extra pre-LLM health CV probe in the sealed run (unified into the hard `{cap_probes}`-probe budget in `M10.2.1`).",
            f"2. **Primary Economic Endpoint (`Hegel_Selective − Flat_Monolithic`, `n = {n_conf_clusters}, H = {h_steps}`)**: Steelmanned `Flat_Monolithic` achieved **`{mono_out['strict_passes']}/{selective_out['episode_count']}` (`{_fmt_pct_ratio(mono_out['strict_passes'], selective_out['episode_count'])}`)** at `{mono_v2:,} v2`; `Hegel_Selective` achieved **`{selective_out['strict_passes']}/{selective_out['episode_count']}` (`{_fmt_pct_ratio(selective_out['strict_passes'], selective_out['episode_count'])}`)** (diff `{_fmt_pp_val(hm_p['pass_rate_diff_exact'])}`, unrounded cluster Bootstrap 95% CI `{_fmt_pp_ci(hm_p['quality_bootstrap_95ci_unrounded'])}`, paired-`t` 95% CI `{_fmt_pp_ci(hm_p['quality_paired_t_95ci_unrounded'])}`), with known `Scope-1` delta **`{hm_p['pct_cost_change']:+.2f}%`** (`{hm_p['total_cost_delta_v2']:+,} v2`, `{hm_p['cluster_wins_arm_a_cheaper']}/{hm_p['n_clusters']}` clusters cheaper, exact sign-flip `p = {hm_p['cost_sign_flip_p_exact']:.6f}`, unknown-usage lower bound `>= +{bounds['delta_C_H_minus_M_exact_lower_bound_v2']:,} v2`). Pooled verdicts: `cost_superiority_supported = {hm_p['cost_superiority_supported']}`, `quality_noninferiority_bootstrap_supported = {hm_p['quality_ni_bootstrap_unrounded']}`, `finite_observed_break_even_reached = {hm_h16['verdicts']['finite_observed_break_even_reached']}` (`K* = {km_pool}`).",
            f"3. **Activity-Aligned Cost Identity (`V03`, Retiring Conditional Pure-Solve Bucketing)**: All solving / node synthesis / monolithic fallback delta **`{ident['delta_all_solving_synth_fallback_v2']:+,} v2` (`{ident['pct_all_solving_synth_fallback']:+.2f}%`)** + all structure proposals **`{ident['delta_all_structure_proposals_v2']:+,} v2`** + guard induction delta **`{ident['delta_guard_induction_v2']:+,} v2`** = **`{ident['delta_scope1_total_v2']:+,} v2`** (algebraic free-proposal counterfactual is only `{ident['counterfactual_free_proposal_net_delta_v2']:+,} v2` / `{ident['counterfactual_free_proposal_net_pct']:+.2f}%`).",
            f"4. **Comparison vs Eager DAG & Stratum `B1` vs `B2` Substructure**: Observed `Hegel_Selective` vs `Eager_BoundedDAG` passed **`{selective_out['strict_passes']}/{selective_out['episode_count']}` (`{_fmt_pct_ratio(selective_out['strict_passes'], selective_out['episode_count'])}`) vs `{eager_out['strict_passes']}/{selective_out['episode_count']}` (`{_fmt_pct_ratio(eager_out['strict_passes'], selective_out['episode_count'])}`)** (`{_fmt_pp_val(he_p['pass_rate_diff_exact'])}`, unrounded Bootstrap 95% CI `{_fmt_pp_ci(he_p['quality_bootstrap_95ci_unrounded'])}`, paired-`t` `{_fmt_pp_ci(he_p['quality_paired_t_95ci_unrounded'])}`), with `{h_fail_ev}` vs `{e_fail_ev}` failed-search events and **`{he_p['pct_cost_change']:+.2f}%`** (`{he_p['total_cost_delta_v2']:+,} v2`, `p = {he_p['cost_sign_flip_p_exact']:.6f}`, `K* = {ke_pool}`). On **Stratum B (`n = {sb_hm['n_clusters']}`: `B1` `{sb1_hm['n_clusters']}` held-out static topologies + `B2` `{sb2_hm['n_clusters']}` shift-order/regime-switch clusters)**: `Hegel − Mono` tied `{sb_hm['arm_a_passes']}/{sb_hm['total_episodes']}` vs `{sb_hm['arm_b_passes']}/{sb_hm['total_episodes']}` (unrounded Bootstrap CI `{_fmt_pp_ci(sb_hm['quality_bootstrap_95ci_unrounded'])}` vs paired-`t` `{_fmt_pp_ci(sb_hm['quality_paired_t_95ci_unrounded'])}`; exact `{bounds['stratum_B_H_minus_M_unknown_attempts_either_arm']}` unknowns, `{sb_hm['total_cost_delta_v2']:+,} v2` / `{sb_hm['pct_cost_change']:+.2f}%`, `p = {sb_hm['cost_sign_flip_p_exact']:.6f}`; `B1` `{_fmt_pp_ci(sb1_hm['quality_bootstrap_95ci_unrounded'])}` is a degenerate `n={sb1_hm['n_clusters']}` zero-variance interval).",
            f"5. **Complete `M10.2` R&D Ledger**: Dev (`n={n_dev_clusters}, H={h_steps}`) `{cons['dev']['logical_calls']:,}` calls / `{cons['dev']['recomputed_proxy_v2_total']:,} v2` (`{cons['dev']['unknown_attempt_count']}` unknown) + Confirmation `{cons['confirmation']['logical_calls']:,}` calls / `{cons['confirmation']['recomputed_proxy_v2_total']:,}+x v2` (`{cons['confirmation']['unknown_attempt_count']}` unknown) = **`{cons['combined_rd_logical_calls']:,}` calls / `{cons['combined_rd_known_v2']:,}+x v2`** (`{cons['combined_rd_unknown_attempts']}` unknown attempts).",
            "",
            f"## 2. Confirmation (`n = {n_conf_clusters}, H = {h_steps}`, `{selective_out['episode_count']}` Episodes/Arm) Raw Master Table (Scores Preserved)",
            "",
            "| Arm | Strict Pass | Solver-Free Pass | **All-Role Zero-Call Pass** | Comp. Reuse | Pre-Probes CntMax/ActMax (Tot+ExtraHealth) | Total Calls | Solver Turns | Scope-1 v2 | stream_solve | dag_prop | dag_synth | dag_failed | dag_merge | guard_ind | Container Sec | Max K/d/fo |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *[
                _arm_row_md(conf, a, conf_h5_by_arm[a], actual_pre_probe_max=conf_actual_max_by_arm[a])
                for a in ARMS
            ],
            "",
            "## 3. Activity-Aligned 2D Cost Decomposition (`V03`)",
            "",
            "| Actual Computation Activity (Invariant to Outcome Retagging) | `Flat_Monolithic` (`v2`) | `Eager_BoundedDAG` (`v2`) | `Hegel_Selective` (`v2`) | `Hegel − Mono` Delta |",
            "|---|---:|---:|---:|---:|",
            *_activity_cost_rows_md(j03, "en"),
            "",
            f"## 4. Nested Horizon Trajectory (`H = {nested_list_str}`; Note: `H = {h_nonclean}` Includes `{nonclean_eps_str}` Router Faults)",
            "",
            "### 4.1 `Hegel_SelectiveBoundedDAG_Online − Flat_MonolithicArchive_Online`",
            "",
            "| Horizon | Pair Pre-Fault Clean? | Campaign Pre-Fault Clean? | Passes | Unrounded Quality Boot 95% CI (`t` 95% CI) | Scope-1 % (Total Δv2) | Cluster Wins | Cost `p` | Cost Mean Boot 95% CI | Cost Sup / Boot NI (`t` NI) |",
            "|---|---|---|---|---|---:|---:|---:|---|---|",
            *_nested_horizon_unrounded_rows_md(j03, j02, "Hegel_Selective_minus_Flat_Monolithic"),
            "",
            "### 4.2 `Hegel_SelectiveBoundedDAG_Online − Eager_BoundedDAG_Online`",
            "",
            "| Horizon | Pair Pre-Fault Clean? | Campaign Pre-Fault Clean? | Passes | Unrounded Quality Boot 95% CI (`t` 95% CI) | Scope-1 % (Total Δv2) | Cluster Wins | Cost `p` | Cost Mean Boot 95% CI | Cost Sup / Boot NI (`t` NI) |",
            "|---|---|---|---|---|---:|---:|---:|---|---|",
            *_nested_horizon_unrounded_rows_md(j03, j02, "Hegel_Selective_minus_Eager_BoundedDAG"),
            "",
            f"## 5. Unrounded Full-Precision Stratified Primary Endpoint (`H = {h_steps}`, `V10 / V11`)",
            "",
            "| Comparison | Stratum | Passes | Unrounded Quality Boot 95% CI (`t` 95% CI) | Cost % (Total Δv2) | Cost `p` | Cost Sup / Boot NI (`t` NI) |",
            "|---|---|---|---|---:|---:|---|",
            *_stratified_unrounded_rows_md(j03, "en"),
            "",
            "## 6. Per-Cluster Confirmation Table, All-Solve Activity Diff, & Structured `K*`",
            "",
            "| World ID | Stratum | Hidden Topology | Mono Pass (v2) | Eager Pass (v2) | **Hegel Pass (v2)** | H−M % | H−M All-Solve Δ (%) | H−E % | Solver-Free / **All-Zero** | Max K/d/fo | Structured `K*` (vs M / vs E) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
            *_cluster_rows_md(conf, j03),
            "",
            "## 7. Pre-Registered Structural Verification Gates & Scope (`U06 / U11 / V07 / V08`)",
            "",
            "| Gate ID | Criterion | Observed & Scope Note | Verdict |",
            "|---|---|---|---|",
            *gate_rows,
            "",
            f"## 8. Dev Calibration (`n = {n_dev_clusters}, H = {h_steps}`) Summary",
            "",
            "| Arm | Strict Pass | Solver-Free Pass | **All-Role Zero-Call Pass** | Comp. Reuse | Max(Tot) Pre-Probes | Total Calls | Solver Turns | Scope-1 v2 | stream_solve | dag_prop | dag_synth | dag_failed | dag_merge | guard_ind | Container Sec | Max K/d/fo |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *[_arm_row_md(dev, a, dev_h5_by_arm[a]) for a in ARMS],
            "",
            "## 9. Supported Claims vs Narrowed/Withdrawn Claims (`01_Targeted_Closure_Plan_ZH.md` §4I)",
            "",
            "| Topic ID | Evidence-Supported Claim Retained | Narrowed or Withdrawn Claim |",
            "|---|---|---|",
            *_claims_table_md(j04, "en"),
            "",
        ]
    )

    # ========================================================================
    # 2. Companion Errata `docs/58b_*` (ZH & EN)
    # ========================================================================

    b01_ex = j01["confirmation_b01_hegel_s10_exemplar"]
    b01_probe_rows = [
        f"| `{p['ordinal_before_first_paid_call']}` | `{p['probe_id']}` | `{p['probe_kind']}` | `{p['executed_utc']}` | `{p['dag_id']}` | `{json.dumps(p['node_code_shas'])}` | `{json.dumps(p['cv_metrics'])}` | `{p['counted_in_pre_probes_used']}` |"
        for p in b01_ex["pre_llm_probes_4_plus_1"]
    ]

    unk_rows = []
    for u in j02["unknown_usage_calls_detail"]:
        att0 = u["attempts"][0]
        err_lbl = (
            "`NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC`"
            if u["exact_account_switch_quiet_window_nameerror_verified"]
            else "`stderr not preserved in sealed log (edit_plan_call_failed)`"
        )
        unk_rows.append(
            f"| `{u['global_receipt_number_1based']}` | `{u['call_uuid']}` | `{u['world_id']}` / `{u['arm']}` / `S{u['step']:02d}` | "
            f"`{u['call_role']}` (`orig={u['original_call_role']}`) | `{u['utc_started_at']}` | `{att0['returncode']}` / `{att0['wall_ms']}ms` | "
            f"`{u['stderr_preserved_in_sealed_log']}` | {err_lbl} |"
        )

    aff_ep_rows = [
        f"| `{a['world_id']}` | `{a['arm']}` | `S{a['step']:02d}` | `{a['unknown_attempt_count']} / {a['total_call_count']}` | `{a['turns_used']}` | "
        f"`{a['candidate_delivery_status']}` | `{a['official_verifier_status']}` | **`{a['raw_strict_pass_preserved']}`** | "
        f"`{a['raw_recorded_execution_mode']}` (`stale_bug={a['stale_zero_llm_replay_label_bug']}`) | `{a['errata_trajectory_classification']}` |"
        for a in j02["directly_affected_episodes"]
    ]

    matrix_2d_rows = []
    for arm in ARMS:
        mat = v03_conf["activity_role_x_outcome_2d_matrix"][arm]
        for act_k in sorted(mat.keys()):
            for out_k in sorted(mat[act_k].keys()):
                c = mat[act_k][out_k]
                matrix_2d_rows.append(
                    f"| `{arm}` | `{act_k}` | `{out_k}` | `{c['call_count']}` | `{c['unknown_attempts']}` | **`{c['v2']:,}`** |"
                )

    kstar_rows = []
    for ck in ("Hegel_Selective_minus_Flat_Monolithic", "Hegel_Selective_minus_Eager_BoundedDAG"):
        ks = j03["v10_structured_k_star_decomposition"][ck]
        p_ks = ks["pooled_all_n8"]
        kstar_rows.append(
            f"| `{ck}` | `pooled_all_n8` | `{p_ks['quality_condition_met']}` | `{p_ks['known_cost_crossover_step']}` | "
            f"`{p_ks['finite_window_reached_on_known_ledger']}` | `{p_ks['usage_completeness']}` | `N/A` | `{p_ks['legacy_summary_K_star']}` |"
        )
        for w, wr in ks["per_cluster"].items():
            kstar_rows.append(
                f"| `{ck}` | `{w}` | `{wr['quality_condition_met']}` (`{wr['arm_a_passes']}` vs `{wr['arm_b_passes']}`) | "
                f"`{wr['known_cost_crossover_step']}` | `{wr['finite_window_reached_on_known_ledger']}` | `{wr['usage_completeness']}` | "
                f"`{wr['k_star_robust_to_nonnegative_unknown_cost']}` | `{wr['legacy_summary_K_star']}` |"
            )

    ci_errata_rows = []
    for sk in ("pooled_all", "stratum_a_seen_topology", "stratum_b_combined", "stratum_b1_unseen_static_topology", "stratum_b2_shift_order_and_regime_switch"):
        for ck in ("Hegel_Selective_minus_Flat_Monolithic", "Hegel_Selective_minus_Eager_BoundedDAG"):
            rr = j03["v10_unrounded_cluster_inference"]["stratified_primary_endpoint_h16"][sk][ck]
            ci_errata_rows.append(
                f"| `{ck}` | `{sk} (n={rr['n_clusters']})` | `{_fmt_pp_ci(rr['quality_bootstrap_95ci_legacy_rounded'])}` | "
                f"**`{_fmt_pp_ci(rr['quality_bootstrap_95ci_unrounded'])}`** | `{_fmt_pp_ci(rr['quality_paired_t_95ci_unrounded'])}` | "
                f"`{rr['quality_ni_bootstrap_unrounded']}` (`t`: `{rr['quality_ni_paired_t_unrounded']}`) |"
            )

    zh_58b = "\n".join(
        [
            "# `M10.2.1` 零付费模型审计闭环、二维活动成本账本与协议/故障勘误报告（`V01–V12`）",
            "",
            f"> **封存证据目录**：`docs/evidence/m10_2_1_audit_closure_and_errata_20261129/`（`paid_llm_calls = {j01['paid_llm_calls']}`，全部 SHA-256 清单核验通过；`{wit_ref['confirmation_streams_verified']}` 条确认流 / `{wit_ref['total_indexed_external_probe_receipts_verified']:,}` 份外部探针回执与 `{wit_ref['real_withdrawal_tickets_verified']}` 张真实 `M10.2` 撤回票原样验证通过）。",
            "",
            *_provenance_banner_md(conf, j01, j02, "zh"),
            "",
            "## 1. `V01`（P0）— 调前额外健康完整 CV 探针勘误与 `conf_m102_b01 / Hegel / S10` 时间线",
            "",
            f"- **统计复算**：`Flat_Monolithic` 健康探针总数为 `{j01['confirmation_pre_llm_health_probe_audit']['Flat_MonolithicArchive_Online']['total_dag_node_health_probes_in_store']}`；`Eager_BoundedDAG` 共 `{j01['confirmation_pre_llm_health_probe_audit']['Eager_BoundedDAG_Online']['total_dag_node_health_probes_in_store']}` 次健康探针，其中 **`{e_h5}` 幕**发生在 `{cap_probes}` 次调前探针之后、首次付费调用之前（前 `{cap_probes}` 探针均有轨迹且代码图确定不同的保守下界 **`>= {j01['confirmation_pre_llm_health_probe_audit']['Eager_BoundedDAG_Online']['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`**，宽口径未匹配 `{j01['confirmation_pre_llm_health_probe_audit']['Eager_BoundedDAG_Online']['wide_unmatched_code_map_count_including_partial_prior_traces']}`）；`Hegel_Selective` 共 `{j01['confirmation_pre_llm_health_probe_audit']['Hegel_SelectiveBoundedDAG_Online']['total_dag_node_health_probes_in_store']}` 次健康探针，其中 **`{h_h5}` 幕**发生在 `{cap_probes}` 次调前探针之后、首次付费调用之前（保守确定新代码图下界 **`>= {j01['confirmation_pre_llm_health_probe_audit']['Hegel_SelectiveBoundedDAG_Online']['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`**，宽口径 `{j01['confirmation_pre_llm_health_probe_audit']['Hegel_SelectiveBoundedDAG_Online']['wide_unmatched_code_map_count_including_partial_prior_traces']}`）。",
            f"- **典型强例（`{b01_ex['world_id']} / {b01_ex['arm']} / S{b01_ex['step']:02d}`）**：首次付费调用 `{b01_ex['first_paid_llm_call']['call_uuid']}` 启动于 `{b01_ex['first_paid_llm_call']['utc_started_at']}`，此前已完成 `{len(b01_ex['pre_llm_probes_4_plus_1'])}` 次容器公开 CV：",
            "",
            "| 调前序号 | `probe_id` | `probe_kind` | `executed_utc` | `dag_id` | `node_code_shas` | `cv_metrics` | 计入原 `pre_probes_used`? |",
            "|---:|---|---|---|---|---|---|---|",
            *b01_probe_rows,
            "",
            f"## 2. `V02`（P0）— 全部 `{tot_unk_conf}` 次未知用量调用、受影响 `{n_aff_eps}` 幕明细与代数敏感性边界",
            "",
            f"- **严禁过度推断声明**：`{tot_unk_conf}` 次未知用量调用中，**`{j02['incident_summary']['exact_account_switch_quiet_window_nameerror_verified_count']}` 次**通过 `01_decision_provenance_dag.json` 逐 UUID 核实 `stderr` 为 `name 'ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC' is not defined`；**`{j02['incident_summary']['unpreserved_planner_stderr_count']}` 次**（`{j02['incident_summary']['unpreserved_planner_stderr_call_uuid']}`，`{unpres_loc}` `edit_plan_call_failed`，`rc={unpres_rc}`）在封存日志中未保存 `stderr` 正文，本文不宣称全部 `{tot_unk_conf}` 次均已有封存错误正文。",
            f"- **本地路由器现行检查**：`{router_info['router_path']}` 当前文件 SHA-256 为 `{router_info.get('current_file_sha256', 'N/A')}`，第 `{router_info.get('defined_at_line', 'N/A')}` 行已定义 `ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC = {router_info.get('account_switch_quiet_window_default_sec_value', 'N/A')}`（注：外部路由器在原运行期不在仓内源码树冻结哈希中，故历史 `x >= 0` 仍按未知非负用量保留）。",
            f"- **代数敏感性边界**：`Delta_C_H_M = {bounds['delta_C_H_minus_M_formula']} >= {bounds['delta_C_H_minus_M_exact_lower_bound_v2']:,} v2`（任何非负补账均不可能反转为省算）；`Delta_C_H_E = {bounds['delta_C_H_minus_E_formula']}`，仅当 `x_H - x_E > {bounds['delta_C_H_minus_E_sign_flip_threshold_xH_minus_xE_gt']:,}` 时符号翻转（若保守取 `x_E = 0` 且每次 H 未知调用存在统一上界 `U`，则 `U < {bounds['delta_C_H_minus_E_per_hegel_call_cap_U_if_xE_eq_0']:.2f} v2` 仍保持负号；最高已知单次 `{cons['confirmation']['max_known_single_call_v2']:,} v2` 仅作经验参考情景）。B 层 `H − M = {bounds['stratum_B_H_minus_M_exact_delta_v2']:,} v2` 两臂未知调用数为 `{bounds['stratum_B_H_minus_M_unknown_attempts_either_arm']}`。",
            "",
            f"### 2.1 全部 `{tot_unk_conf}` 次未知用量调用逐条清单",
            "",
            "| 全局序号 | `call_uuid` | 流 / 臂 / 步 | `call_role` (`original`) | `utc_started_at` | 退出码 / 墙钟 | 封存 `stderr`? | 核实诊断摘要 |",
            "|---:|---|---|---|---|---|---|---|",
            *unk_rows,
            "",
            f"### 2.2 直接受影响的 `{n_aff_eps}` 幕与失败幕默认 `execution_mode` 误标说明",
            "",
            f"- 全角色零调用**通过**计数（`Mono={j02['stale_execution_mode_label_audit']['independently_recounted_arm_outcomes']['Flat_MonolithicArchive_Online']['all_role_call_free_successes']}`、`Eager={j02['stale_execution_mode_label_audit']['independently_recounted_arm_outcomes']['Eager_BoundedDAG_Online']['all_role_call_free_successes']}`、`Hegel={j02['stale_execution_mode_label_audit']['independently_recounted_arm_outcomes']['Hegel_SelectiveBoundedDAG_Online']['all_role_call_free_successes']}`）按实际 UUID 独立重算，未受 `{n_stale_eps}` 幕陈旧 `zero_llm_replay` 标签污染。",
            "",
            "| 簇 ID | 实验臂 | 步 | 未知 / 总调用 | 轮数 | 候选状态 | 私判状态 | 保留原 `strict_pass` | 原记录 `execution_mode` | 勘误轨迹分类 |",
            "|---|---|---|---|---:|---|---|---|---|---|",
            *aff_ep_rows,
            "",
            "## 3. `V03`（P1）— 完整 `activity_role × outcome` 二维成本账本",
            "",
            "| 实际计算活动类别 | `Flat_Monolithic` (`v2`) | `Eager_BoundedDAG` (`v2`) | `Hegel_Selective` (`v2`) | `Hegel − Mono` 差值 |",
            "|---|---:|---:|---:|---:|",
            *_activity_cost_rows_md(j03, "zh"),
            "",
            "| 实验臂 | 细分 `activity_role` | 执行/评估 `outcome` | 逻辑调用数 | 未知尝试数 | 已知 `proxy_v2` |",
            "|---|---|---|---:|---:|---:|",
            *matrix_2d_rows,
            "",
            "## 4. `V04 / V06 / V12` — 组合探针接口分类、`U02` 历史范围与 `U09` 残差披露",
            "",
            f"- **`V04` 组合回放探针分类**：`Eager` 共 `{v04_c['Eager_BoundedDAG_Online']['total_compositional_probes']}` 次（通过 `{v04_c['Eager_BoundedDAG_Online']['accepted']}`、数值拒绝 `{v04_c['Eager_BoundedDAG_Online']['scientific_or_numerical_rejected']}`、`schema/interface` 拒绝 `{v04_c['Eager_BoundedDAG_Online']['schema_or_interface_rejected']}`、含 `{v04_c['Eager_BoundedDAG_Online']['keyerror_train_count']}` 次 `KeyError: 'train'`）；`Hegel_Selective` 共 `{v04_c['Hegel_SelectiveBoundedDAG_Online']['total_compositional_probes']}` 次（通过 `{v04_c['Hegel_SelectiveBoundedDAG_Online']['accepted']}`、数值拒绝 `{v04_c['Hegel_SelectiveBoundedDAG_Online']['scientific_or_numerical_rejected']}`、`schema/interface` 拒绝 `{v04_c['Hegel_SelectiveBoundedDAG_Online']['schema_or_interface_rejected']}`、`DAG invariant` 拒绝 `{v04_c['Hegel_SelectiveBoundedDAG_Online']['dag_invariant_violation_rejected']}`，接口/不变量合计 `{v04_c['Hegel_SelectiveBoundedDAG_Online']['interface_or_invariant_combined']}/{v04_c['Hegel_SelectiveBoundedDAG_Online']['total_compositional_probes']}` = `{v04_c['Hegel_SelectiveBoundedDAG_Online']['interface_or_invariant_share_pct']}%`，含 `{v04_c['Hegel_SelectiveBoundedDAG_Online']['keyerror_train_count']}` 次 `KeyError: 'train'`，典型实例：{v04_ex_str}）。",
            f"- **`V06 / U02` 历史守卫范围**：`M10.1` 历史重叠后无采纳守卫调用为 `{u02_s['historical_post_overlap_unadopted_guard_calls']}` 次 / `{u02_s['historical_post_overlap_unadopted_guard_v2']:,} v2`（跨 `{u02_s['m10_1_1_broad_post_overlap_step_count']}` 步）；在 `{u02_s['total_sealed_step_end_snapshots_evaluated']}` 份封存步末快照上评估实际 `M10.2` 生产 skip 谓词，命中 `{u02_s['step_end_snapshots_matching_production_skip_predicate']}` 份快照（对应 `{u02_s['historical_calls_on_matching_step_end_snapshots']}` 次历史调用 / `{u02_s['historical_v2_on_matching_step_end_snapshots']:,} v2`；步末快照非调用前状态，不宣称反事实节省）。",
            f"- **`V12 / U09` 残差与经验风险门披露**：`04_u09_t05_t06_production_gate_regression.json` 中 `{v12_s['unresolved_public_to_private_residual_preserved']['short_label']}` 仍为 `production_schema_valid = {v12_s['unresolved_public_to_private_residual_preserved']['production_schema_valid']}`（保留公开门未拦截的私有外推残差样本）；两处拒绝在该封存回归 JSON 中的 `errors` 与 `raw_stdout` 均为 `null`。本地仅复放包装器得到 {v12_wrapper_errors}；按封存 SHA 恢复依赖后，Alpha S4 通过公开 schema，其封存调前科学门拒绝原因为 {v12_alpha_errors}；Beta S5 则被 T06 拒绝（{v12_beta_errors}）；Beta KKT 扰动门属于经验风险门而非普适统计覆盖保证。另 `M10.0` 对单体省 `{m100_ref['pct_vs_monolithic']:+.2f}%`（`{m100_ref['clusters_cheaper_vs_monolithic']}/{m100_ref['n_clusters']}` 簇，`p = {m100_ref['sign_flip_p_vs_monolithic']}`），对普通模块表为 `{m100_ref['pct_vs_plain_modular']:+.2f}%`（`p = {m100_ref['sign_flip_p_vs_plain_modular']}`，未显著）；`M10.0.1` 标量 AST lifter 盘点样本范围为 `{lift_ref['lifter_unsupported_count']}/{lift_ref['evaluated_archived_solvers']}` `lifter_unsupported`。",
            "",
            f"## 5. `V10`（P2）— 旧两位比例舍入 vs 未舍入全精度区间对照与结构化 `K*`（NI 布尔翻转数 = `{ni_flips_cnt}`）",
            "",
            "| 对比 | 分层 | 原两位比例舍入 Bootstrap CI | **未舍入全精度 Bootstrap 95% CI** | 配对 `t` 95% CI | Boot NI (`t` NI) |",
            "|---|---|---|---|---|---|",
            *ci_errata_rows,
            "",
            "| 对比 | 范围 / 簇 | 质量条件满足? | 已知账本回本步 | 有限窗口回本? | 用量完整性 | 对非负未知费稳健? | 原汇总 `K*` |",
            "|---|---|---|---|---|---|---|---|",
            *kstar_rows,
            "",
            "## 6. 论文可支持主张 vs 收窄/撤回主张对照表（`01_Targeted_Closure_Plan_ZH.md` §4I）",
            "",
            "| 主题 ID | 证据支持的可保留主张 | 收窄或撤回的主张 |",
            "|---|---|---|",
            *_claims_table_md(j04, "zh"),
            "",
        ]
    )

    en_58b = "\n".join(
        [
            "# `M10.2.1` Zero-Paid-LLM Audit Closure, 2D Activity×Outcome Ledger, and Protocol/Infra Errata (`V01–V12`)",
            "",
            f"> **Sealed Errata Directory**: `docs/evidence/m10_2_1_audit_closure_and_errata_20261129/` (`paid_llm_calls = {j01['paid_llm_calls']}`, `SHA256SUMS.txt` verified; `{wit_ref['confirmation_streams_verified']}` confirmation streams / `{wit_ref['total_indexed_external_probe_receipts_verified']:,}` external probe receipts and `{wit_ref['real_withdrawal_tickets_verified']}` real `M10.2` withdrawal tickets independently verified).",
            "",
            *_provenance_banner_md(conf, j01, j02, "en"),
            "",
            "## 1. `V01` (P0) — Extra Pre-LLM Health CV Probe Errata & `conf_m102_b01 / Hegel / S10` Timeline",
            "",
            f"- **Recomputed Counts**: `Flat_Monolithic` had `{j01['confirmation_pre_llm_health_probe_audit']['Flat_MonolithicArchive_Online']['total_dag_node_health_probes_in_store']}` health probes; `Eager_BoundedDAG` had `{j01['confirmation_pre_llm_health_probe_audit']['Eager_BoundedDAG_Online']['total_dag_node_health_probes_in_store']}` total health probes, of which **`{e_h5}` episodes** occurred after `{cap_probes}` pre-probes before the episode's first paid LLM call (conservative strictly novel code-map lower bound with all `{cap_probes}` prior traces present: **`>= {j01['confirmation_pre_llm_health_probe_audit']['Eager_BoundedDAG_Online']['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`**, wide unmatched `{j01['confirmation_pre_llm_health_probe_audit']['Eager_BoundedDAG_Online']['wide_unmatched_code_map_count_including_partial_prior_traces']}`); `Hegel_Selective` had `{j01['confirmation_pre_llm_health_probe_audit']['Hegel_SelectiveBoundedDAG_Online']['total_dag_node_health_probes_in_store']}` total health probes, of which **`{h_h5}` episodes** occurred after `{cap_probes}` pre-probes before the first paid LLM call (conservative lower bound: **`>= {j01['confirmation_pre_llm_health_probe_audit']['Hegel_SelectiveBoundedDAG_Online']['conservative_lower_bound_all_4_prior_traces_present_and_strictly_novel']}`**, wide unmatched `{j01['confirmation_pre_llm_health_probe_audit']['Hegel_SelectiveBoundedDAG_Online']['wide_unmatched_code_map_count_including_partial_prior_traces']}`).",
            f"- **Exemplar (`{b01_ex['world_id']} / {b01_ex['arm']} / S{b01_ex['step']:02d}`)**: First paid LLM call `{b01_ex['first_paid_llm_call']['call_uuid']}` started at `{b01_ex['first_paid_llm_call']['utc_started_at']}`, immediately after `{len(b01_ex['pre_llm_probes_4_plus_1'])}` container CV probes:",
            "",
            "| Pre-Call # | `probe_id` | `probe_kind` | `executed_utc` | `dag_id` | `node_code_shas` | `cv_metrics` | Counted in `pre_probes_used`? |",
            "|---:|---|---|---|---|---|---|---|",
            *b01_probe_rows,
            "",
            f"## 2. `V02` (P0) — All `{tot_unk_conf}` Unknown-Usage Calls, `{n_aff_eps}` Affected Episodes, & Algebraic Sensitivity Bounds",
            "",
            f"- **Strict Provenance Distinction**: **`{j02['incident_summary']['exact_account_switch_quiet_window_nameerror_verified_count']}` calls** are exact-UUID matched in `01_decision_provenance_dag.json` to `name 'ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC' is not defined`; **`{j02['incident_summary']['unpreserved_planner_stderr_count']}` call** (`{j02['incident_summary']['unpreserved_planner_stderr_call_uuid']}`, `{unpres_loc}` `edit_plan_call_failed`, `rc={unpres_rc}`) did NOT preserve `stderr` in the sealed episode log.",
            f"- **Current Local Router Inspection**: `{router_info['router_path']}` (SHA-256 `{router_info.get('current_file_sha256', 'N/A')}`) defines `ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC = {router_info.get('account_switch_quiet_window_default_sec_value', 'N/A')}` at line `{router_info.get('defined_at_line', 'N/A')}` (external router was outside repo tree hash during the confirmation run; historical unknowns remain `x >= 0`).",
            f"- **Algebraic Sensitivity Bounds**: `Delta_C_H_M = {bounds['delta_C_H_minus_M_formula']} >= {bounds['delta_C_H_minus_M_exact_lower_bound_v2']:,} v2` (never flips sign); `Delta_C_H_E = {bounds['delta_C_H_minus_E_formula']}`, flipping sign only if `x_H - x_E > {bounds['delta_C_H_minus_E_sign_flip_threshold_xH_minus_xE_gt']:,}` (`U < {bounds['delta_C_H_minus_E_per_hegel_call_cap_U_if_xE_eq_0']:.2f} v2` per H call if `x_E = 0`; max known single-call `{cons['confirmation']['max_known_single_call_v2']:,} v2` is an empirical reference scenario only). Stratum B `H − M = {bounds['stratum_B_H_minus_M_exact_delta_v2']:,} v2` has exact `{bounds['stratum_B_H_minus_M_unknown_attempts_either_arm']}` unknown calls.",
            "",
            f"### 2.1 Complete Table of All `{tot_unk_conf}` Unknown-Usage Attempts",
            "",
            "| Global # | `call_uuid` | World / Arm / Step | `call_role` (`original`) | `utc_started_at` | `rc` / `wall_ms` | `stderr` Preserved? | Verified Error Summary |",
            "|---:|---|---|---|---|---|---|---|",
            *unk_rows,
            "",
            f"### 2.2 All `{n_aff_eps}` Directly Affected Episodes & Stale `execution_mode` Audit",
            "",
            f"- All-role zero-call **pass** counts (`Mono={j02['stale_execution_mode_label_audit']['independently_recounted_arm_outcomes']['Flat_MonolithicArchive_Online']['all_role_call_free_successes']}`, `Eager={j02['stale_execution_mode_label_audit']['independently_recounted_arm_outcomes']['Eager_BoundedDAG_Online']['all_role_call_free_successes']}`, `Hegel={j02['stale_execution_mode_label_audit']['independently_recounted_arm_outcomes']['Hegel_SelectiveBoundedDAG_Online']['all_role_call_free_successes']}`) are computed from UUID call receipts and are uncontaminated by the `{n_stale_eps}` failed episodes' stale `zero_llm_replay` default label.",
            "",
            "| World ID | Arm | Step | Unk / Total Calls | Turns | Candidate Status | Verifier Status | Raw `strict_pass` | Recorded `execution_mode` | Errata Classification |",
            "|---|---|---|---|---:|---|---|---|---|---|",
            *aff_ep_rows,
            "",
            "## 3. `V03` (P1) — Complete 2D `activity_role × outcome` Cost Ledger",
            "",
            "| Actual Computation Activity | `Flat_Monolithic` (`v2`) | `Eager_BoundedDAG` (`v2`) | `Hegel_Selective` (`v2`) | `Hegel − Mono` Delta |",
            "|---|---:|---:|---:|---:|",
            *_activity_cost_rows_md(j03, "en"),
            "",
            "| Arm | Fine `activity_role` | Call/Episode `outcome` | Logical Calls | Unknown Attempts | Known `proxy_v2` |",
            "|---|---|---|---:|---:|---:|",
            *matrix_2d_rows,
            "",
            "## 4. `V04 / V06 / V12` — Compositional Probe Taxonomy, `U02` Scope, & `U09` Residual Disclosure",
            "",
            f"- **`V04` Compositional Replay Probe Taxonomy**: `Eager` `{v04_c['Eager_BoundedDAG_Online']['total_compositional_probes']}` total (`{v04_c['Eager_BoundedDAG_Online']['accepted']}` accepted, `{v04_c['Eager_BoundedDAG_Online']['scientific_or_numerical_rejected']}` numerical, `{v04_c['Eager_BoundedDAG_Online']['schema_or_interface_rejected']}` `schema/interface`, `{v04_c['Eager_BoundedDAG_Online']['keyerror_train_count']}` `KeyError: 'train'`); `Hegel_Selective` `{v04_c['Hegel_SelectiveBoundedDAG_Online']['total_compositional_probes']}` total (`{v04_c['Hegel_SelectiveBoundedDAG_Online']['accepted']}` accepted, `{v04_c['Hegel_SelectiveBoundedDAG_Online']['scientific_or_numerical_rejected']}` numerical, `{v04_c['Hegel_SelectiveBoundedDAG_Online']['schema_or_interface_rejected']}` `schema/interface`, `{v04_c['Hegel_SelectiveBoundedDAG_Online']['dag_invariant_violation_rejected']}` `DAG invariant` = `{v04_c['Hegel_SelectiveBoundedDAG_Online']['interface_or_invariant_combined']}/{v04_c['Hegel_SelectiveBoundedDAG_Online']['total_compositional_probes']}` [`{v04_c['Hegel_SelectiveBoundedDAG_Online']['interface_or_invariant_share_pct']}%`], incl. `{v04_c['Hegel_SelectiveBoundedDAG_Online']['keyerror_train_count']}` `KeyError: 'train'`, exemplified by {v04_ex_str}).",
            f"- **`V06 / U02` Historical Guard Scope**: `{u02_s['historical_post_overlap_unadopted_guard_calls']}` historical post-overlap unadopted calls (`{u02_s['historical_post_overlap_unadopted_guard_v2']:,} v2` across `{u02_s['m10_1_1_broad_post_overlap_step_count']}` steps) vs `{u02_s['step_end_snapshots_matching_production_skip_predicate']}/{u02_s['total_sealed_step_end_snapshots_evaluated']}` sealed end-of-step snapshots (`{u02_s['historical_calls_on_matching_step_end_snapshots']}` calls / `{u02_s['historical_v2_on_matching_step_end_snapshots']:,} v2`) matching the `M10.2` production skip predicate (step-end != pre-call state; no counterfactual savings claimed).",
            f"- **`V12 / U09` Residual & Empirical Risk Gate Disclosure**: `{v12_s['unresolved_public_to_private_residual_preserved']['short_label']}` remains `production_schema_valid = {v12_s['unresolved_public_to_private_residual_preserved']['production_schema_valid']}` in `04_u09_t05_t06_production_gate_regression.json`; the two rejections have `null` values for `errors` and `raw_stdout` in the sealed regression artifact. Wrapper-only local replay produced {v12_wrapper_errors}. With the sealed dependencies restored, Alpha S4 passed the public schema. Its sealed pre-LLM scientific gate rejected the earlier candidate for {v12_alpha_errors}. Beta S5 was rejected by T06 ({v12_beta_errors}). The Beta KKT perturbation bound is an empirical risk gate. Cross-milestone context: `M10.0` achieved `{m100_ref['pct_vs_monolithic']:+.2f}%` vs monolithic (`{m100_ref['clusters_cheaper_vs_monolithic']}/{m100_ref['n_clusters']}`, `p = {m100_ref['sign_flip_p_vs_monolithic']}`) and non-significant `{m100_ref['pct_vs_plain_modular']:+.2f}%` (`p = {m100_ref['sign_flip_p_vs_plain_modular']}`) vs plain modular table; `M10.0.1` scalar AST lifter audit covered `{lift_ref['lifter_unsupported_count']}/{lift_ref['evaluated_archived_solvers']}` `lifter_unsupported` archived solvers.",
            "",
            f"## 5. `V10` (P2) — Legacy Rounded vs Unrounded Full-Precision CIs & Structured `K*` (`{ni_flips_cnt}` NI Boolean Flips)",
            "",
            "| Comparison | Stratum | Legacy 2-Decimal Rounded Boot CI | **Unrounded Full-Precision Boot 95% CI** | Paired-`t` 95% CI | Boot NI (`t` NI) |",
            "|---|---|---|---|---|---|",
            *ci_errata_rows,
            "",
            "| Comparison | Scope / Cluster | Quality Met? | Known Cost Crossover | Finite Window Reached? | Usage Completeness | Robust to `x >= 0`? | Legacy `K*` |",
            "|---|---|---|---|---|---|---|---|",
            *kstar_rows,
            "",
            "## 6. Supported Claims vs Narrowed/Withdrawn Claims (`01_Targeted_Closure_Plan_ZH.md` §4I)",
            "",
            "| Topic ID | Evidence-Supported Claim Retained | Narrowed or Withdrawn Claim |",
            "|---|---|---|",
            *_claims_table_md(j04, "en"),
            "",
        ]
    )

    _validate_confirmation_summary(conf, conf_bytes, j01)
    OUT_58_ZH.write_text(zh_58, encoding="utf-8")
    OUT_58_EN.write_text(en_58, encoding="utf-8")
    OUT_58B_ZH.write_text(zh_58b, encoding="utf-8")
    OUT_58B_EN.write_text(en_58b, encoding="utf-8")
    print(
        "Generated docs/58_M10_1_1_Closure_and_M10_2_Selective_Bounded_DAG_Discovery_Report[_ZH].md "
        "and docs/58b_M10_2_1_Audit_Closure_and_Errata[_ZH].md",
        flush=True,
    )


if __name__ == "__main__":
    main()
