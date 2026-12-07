"""Exhaustive Soundness, Strict-Grammar Coverage, Cost Symmetry, Matched B01 Control, & Clustered Bootstrap Tests for SyGuS-SLIA v2."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pytest

from hegel_machine.cognition.dir_a_continual_policy import NormalizedContinualPolicy
from hegel_machine.cognition.external_sygus_slia_p4 import (
    SLIA_BASE_FEAT_DIM,
    SLIA_PROOF_INDEX,
    SLIA_PROOF_KINDS,
    build_slia_task_summary,
    collect_slia_offline_archive,
    generate_slia_grammar_pool,
    load_canonical_sygus_slia_tasks,
    prepare_sygus_slia_corpus,
    run_p4_arm_on_split,
    screen_slia_c0,
    verify_slia_candidate,
)
from hegel_machine.cognition.external_sygus_slia_p4_v2 import (
    CONDITIONAL_TRACE_FRONTIER_SEMANTICS,
    FastSLIAC0Screener,
    P4_V2_VERIF_BUDGETS,
    P4_V2_WALL_BUDGETS_MS,
    _step1_offline_weight,
    _step1_online_weight,
    _step1_quality_target,
    collect_slia_offline_archive_v2,
    evaluate_task_eager_c0,
    evaluate_task_lazy_c0,
    family_clustered_bootstrap_diff,
    generate_slia_grammar_pool_v2,
    is_slia_grammar_admissible,
    prepare_sygus_slia_corpus_v2,
    run_p4_v2_arm_on_split,
    run_p4_v2_single_split,
)
from hegel_machine.cognition.tcal_c0_engine import build_tcal_policy


class _MockCleanRidgeTCALPolicy:
    """Lightweight deterministic linear policy matching BaseTCALPolicy interface (including `y_reg`)."""

    def __init__(self, arm: str, feat_dim: int, *, l2: float = 1e-2) -> None:
        self.arm = arm
        self.feat_dim = int(feat_dim)
        self.l2 = float(l2)
        self.XtX = np.zeros((self.feat_dim, self.feat_dim), dtype=np.float64)
        self.Xty = np.zeros(self.feat_dim, dtype=np.float64)
        self.sw = 0.0
        self.w = np.zeros(self.feat_dim, dtype=np.float64)

    def _solve(self) -> None:
        if self.sw <= 0.0:
            self.w.fill(0.0)
            return
        a = (self.XtX / self.sw) + self.l2 * np.eye(self.feat_dim, dtype=np.float64)
        b = self.Xty / self.sw
        self.w = np.linalg.solve(a, b)

    def fit_archive(
        self,
        X: np.ndarray,
        y_pass: np.ndarray,
        sample_weight: np.ndarray,
        is_refuted: np.ndarray,
        proof_kind_idx: np.ndarray,
        family_ids: Any = None,
        *,
        y_reg: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        _ = (proof_kind_idx, family_ids)
        um = ~np.asarray(is_refuted, dtype=bool)
        Xu = np.asarray(X, dtype=np.float64)[um]
        target = y_reg if (y_reg is not None and self.arm == "C0_MSE_B01") else y_pass
        yu = np.asarray(target, dtype=np.float64)[um]
        wu = np.asarray(sample_weight, dtype=np.float64)[um]
        if len(Xu) > 0:
            self.XtX = (Xu * wu[:, None]).T @ Xu
            self.Xty = Xu.T @ (wu * yu)
            self.sw = float(wu.sum())
        self._solve()
        return {
            "selected_hparams": {"l2": self.l2},
            "grad_main_on_refuted_norm": 0.0,
            "fisher_refuted_norm": 0.0,
            "n_unrefuted": int(um.sum()),
            "n_pos_unrefuted": int(np.sum(np.asarray(y_pass, dtype=np.float64)[um] > 0.5)),
            "n_refuted": int(np.sum(~um)),
        }

    def score_base(self, X_base: np.ndarray) -> np.ndarray:
        return np.asarray(X_base, dtype=np.float64) @ self.w

    def update_online_batch(
        self,
        X_obs: np.ndarray,
        y_obs: np.ndarray,
        w_obs: np.ndarray,
        is_refuted_obs: Optional[np.ndarray] = None,
        proof_kind_obs: Optional[np.ndarray] = None,
    ) -> None:
        _ = proof_kind_obs
        Xo = np.asarray(X_obs, dtype=np.float64)
        yo = np.asarray(y_obs, dtype=np.float64)
        wo = np.asarray(w_obs, dtype=np.float64)
        if is_refuted_obs is not None:
            um = ~np.asarray(is_refuted_obs, dtype=bool)
            Xo, yo, wo = Xo[um], yo[um], wo[um]
        if len(Xo) > 0:
            self.XtX += (Xo * wo[:, None]).T @ Xo
            self.Xty += Xo.T @ (wo * yo)
            self.sw += float(wo.sum())
            self._solve()


def _mock_policy_builder(
    arm: str,
    feat_dim: int,
    n_proof_kinds: int,
    *,
    seed: int = 0,
    fixed_hparams: Optional[Dict[str, Any]] = None,
) -> _MockCleanRidgeTCALPolicy:
    _ = (n_proof_kinds, seed, fixed_hparams)
    return _MockCleanRidgeTCALPolicy(arm=arm, feat_dim=feat_dim)


def test_fast_screener_parity_strict_grammar_tail_zero_peeking_and_soundness() -> None:
    """Verify P0-5 strict grammar admissibility on 100% of K=1000..4000 tail, 0 output peeking, and 0 false refutations."""
    tasks = load_canonical_sygus_slia_tasks()
    assert len(tasks) == 90
    assert len({t.family for t in tasks}) == 90

    tot_1k = 0
    tot_4k = 0
    raw_solvable_1k = 0
    strict_solvable_1k = 0
    raw_solvable_4k = 0
    strict_solvable_4k = 0

    for t in tasks:
        tsum = build_slia_task_summary(t)
        p1_orig = generate_slia_grammar_pool(t, max_cands=1000)
        p1_v2 = generate_slia_grammar_pool_v2(t, max_cands=1000)
        p4_v2 = generate_slia_grammar_pool_v2(t, max_cands=4000)

        # 1. Exact K=1000 frozen prefix parity
        assert p1_v2 == p1_orig
        assert p4_v2[: len(p1_v2)] == p1_v2

        # 2. P0-5: 100% of K=1000..4000 expansion tail MUST pass exact `.sl` grammar admissibility!
        for tail_ast in p4_v2[len(p1_v2) :]:
            assert is_slia_grammar_admissible(tail_ast, t), f"Inadmissible tail AST on {t.task_id}: {tail_ast}"

        # 3. Strict ZERO output peeking
        fake_inp = tuple(f"__FAKE_INP_{j}__" for j in range(len(t.args)))
        t_mut = replace(t, constraints=((fake_inp, "__FAKE_OUT_A__"), (fake_inp, "__FAKE_OUT_B__")))
        assert generate_slia_grammar_pool_v2(t_mut, max_cands=4000) == p4_v2

        # 4. Bit-exact FastSLIAC0Screener parity & exhaustive soundness across all ~350k pairs
        scr = FastSLIAC0Screener(tsum)
        for ast in p1_v2:
            assert scr.screen(ast) == screen_slia_c0(ast, tsum)

        tot_1k += len(p1_v2)
        tot_4k += len(p4_v2)
        r1 = s1 = r4 = s4 = False
        for idx, ast in enumerate(p4_v2):
            pk = scr.screen(ast)
            passed, _ = verify_slia_candidate(ast, t.constraints)
            if passed:
                assert pk is None, f"FALSE REFUTATION on {t.task_id} (idx={idx}): {pk} refuted {ast}"
                adm = is_slia_grammar_admissible(ast, t)
                r4 = True
                if adm:
                    s4 = True
                if idx < len(p1_v2):
                    r1 = True
                    if adm:
                        s1 = True
        raw_solvable_1k += int(r1)
        strict_solvable_1k += int(s1)
        raw_solvable_4k += int(r4)
        strict_solvable_4k += int(s4)

    assert tot_1k >= 80000
    assert tot_4k >= 300000
    assert raw_solvable_1k == 28
    assert strict_solvable_1k == 26
    assert strict_solvable_4k > strict_solvable_1k
    assert strict_solvable_4k == raw_solvable_4k >= 38


def test_lazy_vs_eager_c0_exact_sequence_parity_and_speedup_k1000_k4000() -> None:
    """Verify 100% exact evaluated-candidate sequence parity between Lazy Top-Down C0 and Eager C0 + >=5x / >=15x speedup."""
    rng = np.random.default_rng(20261207)
    w_rand = rng.normal(0.0, 0.5, size=SLIA_BASE_FEAT_DIM)

    for max_cands, min_speedup in ((1000, 5.0), (4000, 15.0)):
        corpus = prepare_sygus_slia_corpus_v2(max_cands=max_cands)
        eager_cert_ms = 0.0
        lazy_cert_ms = 0.0

        for idx_t, pt in enumerate(corpus):
            if idx_t % 3 == 0:
                sc = None
            elif idx_t % 3 == 1:
                sc = pt.base_feats @ w_rand
            else:
                sc = np.round(pt.base_feats @ w_rand, 1)

            e_res = evaluate_task_eager_c0(pt, sc, budget_per_task=12, use_fast_screener=False)
            l_res = evaluate_task_lazy_c0(
                pt, sc, budget_per_task=12, uses_hard_c0=True, collect_frontiers=False, measure_skipped_verif=False
            )

            assert l_res["evaluated_indices"] == e_res["evaluated_indices"]
            assert l_res["solved"] == e_res["solved"]
            assert l_res["io_evals"] == e_res["io_evals"]
            assert l_res["c0_calls"] <= e_res["c0_calls"]
            assert l_res["rank_ms"] > 0.0  # Live sort charged even when sc is None (P0-7)!

            eager_cert_ms += float(e_res["cert_ms"])
            lazy_cert_ms += float(l_res["cert_ms"])

        speedup = eager_cert_ms / max(1e-6, lazy_cert_ms)
        assert speedup >= min_speedup, f"Expected >= {min_speedup}x C0 screening speedup at K={max_cands}, got {speedup:.2f}x"


def test_c0_mse_b01_exact_frozen_b01_weight_and_trajectory_parity() -> None:
    """Verify P0-6: `C0_MSE_B01` with `y_reg` matches frozen `B01_NoCertNeg_WithC0` weights (< 1e-12) and full split trace."""
    c_orig = prepare_sygus_slia_corpus(max_cands=1000)
    c_v2 = prepare_sygus_slia_corpus_v2(max_cands=1000)

    rng = np.random.default_rng(100)
    perm = [int(i) for i in rng.permutation(len(c_orig))]
    half = len(c_orig) // 2
    off_orig, on_orig = [c_orig[i] for i in perm[:half]], [c_orig[i] for i in perm[half:]]
    off_v2, on_v2 = [c_v2[i] for i in perm[:half]], [c_v2[i] for i in perm[half:]]

    logs_orig, scr_orig = collect_slia_offline_archive(off_orig, budget_per_task=48, seed=13100)
    logs_u, stats_u = collect_slia_offline_archive_v2(off_v2, archive_mode="Archive-U", budget_per_task=48, seed=13100)

    # 1. Direct weight-vector parity check (< 1e-12) offline and online!
    norm_b01 = NormalizedContinualPolicy(feat_dim=SLIA_BASE_FEAT_DIM, norm_l2=1e-2, prior_w0=None)
    for tr in logs_u:
        if not tr["is_refuted"]:
            norm_b01.add(tr["base_feat"], tr["passed"], tr["obj_j"], tr["verify_calls"], is_offline=True)
    norm_b01.refit()

    tcal_c0 = build_tcal_policy("C0_MSE_B01", feat_dim=SLIA_BASE_FEAT_DIM, n_proof_kinds=len(SLIA_PROOF_KINDS), seed=100)
    X_arch = np.asarray([tr["base_feat"] for tr in logs_u], dtype=np.float64)
    y_arch = np.asarray([1.0 if tr["passed"] else 0.0 for tr in logs_u], dtype=np.float64)
    y_reg_arch = np.asarray(
        [_step1_quality_target(bool(tr["passed"]), float(tr["obj_j"]), int(tr["verify_calls"])) for tr in logs_u],
        dtype=np.float64,
    )
    w_arch = np.asarray([_step1_offline_weight(bool(tr["passed"])) for tr in logs_u], dtype=np.float64)
    ref_arch = np.asarray([bool(tr["is_refuted"]) for tr in logs_u], dtype=bool)
    pk_arch = np.asarray([int(tr["proof_kind_idx"]) for tr in logs_u], dtype=np.int64)
    tcal_c0.fit_archive(X_arch, y_arch, w_arch, ref_arch, pk_arch, y_reg=y_reg_arch)

    assert float(np.max(np.abs(tcal_c0.w_pass - norm_b01.w))) < 1e-12

    # Online batch update with two distinct passing complexities/verif_calls (Codex's exact two-positive probe!)
    x_probe = on_v2[0].base_feats[:3]
    obs_probe = [(0, True, 0.2, 2), (1, True, 1.4, 8), (2, False, 99.0, 1)]
    for idx_p, p_ok, oj, vc in obs_probe:
        norm_b01.add(x_probe[idx_p], p_ok, oj, vc, is_offline=False)
    norm_b01.refit()
    tcal_c0.update_online_batch(
        x_probe,
        np.asarray([_step1_quality_target(p_ok, oj, vc) for _, p_ok, oj, vc in obs_probe], dtype=np.float64),
        np.asarray([_step1_online_weight(p_ok) for _, p_ok, _, _ in obs_probe], dtype=np.float64),
        is_refuted_obs=np.zeros(3, dtype=bool),
        proof_kind_obs=np.full(3, -1, dtype=np.int64),
    )
    assert float(np.max(np.abs(tcal_c0.w_pass - norm_b01.w))) < 1e-12

    # 2. Full split trajectory parity against frozen B01_NoCertNeg_WithC0
    r_b01 = run_p4_arm_on_split("B01_NoCertNeg_WithC0", logs_orig, scr_orig, on_orig, budget_per_task=12)
    r_c0 = run_p4_v2_arm_on_split(
        "C0_MSE_B01", logs_u, stats_u, on_v2, budget_per_task=12, split_seed=100, archive_mode="Archive-U", pool_k=1000
    )
    assert r_c0["solved_count"] == r_b01["solved_count"]
    assert r_c0["cand_evals"] == r_b01["cand_evals"]
    assert r_c0["io_evals"] == r_b01["io_evals"]


def test_archive_u_vs_archive_c0_capped_spend_and_symmetric_cost_accounting() -> None:
    """Verify P0-7 & P1-6: symmetric B00 archive screening charge, cold cost additivity, and Archive-C0 spend reporting."""
    c_orig = prepare_sygus_slia_corpus(max_cands=1000)
    c_v2 = prepare_sygus_slia_corpus_v2(max_cands=1000)

    rng = np.random.default_rng(100)
    perm = [int(i) for i in rng.permutation(len(c_orig))]
    half = len(c_orig) // 2
    off_orig, on_orig = [c_orig[i] for i in perm[:half]], [c_orig[i] for i in perm[half:]]
    off_v2, on_v2 = [c_v2[i] for i in perm[:half]], [c_v2[i] for i in perm[half:]]

    logs_orig, scr_orig = collect_slia_offline_archive(off_orig, budget_per_task=48, seed=13100)
    logs_u, stats_u = collect_slia_offline_archive_v2(off_v2, archive_mode="Archive-U", budget_per_task=48, seed=13100)

    for ref_arm in ("NoLearn_C0_GrammarOrder", "B00_NoCertNeg_NoC0", "S_SignedPrior_plus_C0"):
        r_orig = run_p4_arm_on_split(ref_arm, logs_orig, scr_orig, on_orig, budget_per_task=12)
        r_v2 = run_p4_v2_arm_on_split(
            ref_arm, logs_u, stats_u, on_v2, budget_per_task=12, archive_mode="Archive-U", pool_k=1000
        )
        assert r_v2["solved_count"] == r_orig["solved_count"]
        assert r_v2["cand_evals"] == r_orig["cand_evals"]
        assert r_v2["io_evals"] == r_orig["io_evals"]

        # Exact 10-component cold-cost breakdown additivity (incl. feature_prep_ms & archive_collection_overhead_ms!)
        cb = r_v2["cold_cost_breakdown_ms"]
        assert abs(sum(cb.values()) - r_v2["cold_total_wall_ms"]) < 1e-6
        assert abs((r_v2["cold_total_wall_ms"] - cb["feature_prep_ms"]) - r_v2["post_feature_subtotal_ms"]) < 1e-6

        if ref_arm == "B00_NoCertNeg_NoC0":
            # P0-B: Learned arm MUST pay offline + online feature_prep_ms, archive_screen_ms, verif_ms, and overhead_ms!
            expected_feat_ms = stats_u["archive_feature_prep_ms"] + sum(pt.base_feat_prep_ms for pt in on_v2)
            assert abs(cb["feature_prep_ms"] - expected_feat_ms) < 1e-6
            assert cb["feature_prep_ms"] > 0.0
            assert cb["archive_collection_overhead_ms"] >= 0.0
            assert abs(cb["archive_screen_ms"] - stats_u["archive_screen_ms"]) < 1e-9
            assert cb["archive_verif_ms"] > 0.0
            assert abs(cb["cold_compile_ms"] - stats_u["archive_pool_compile_ms"]) < 1e-6
        elif ref_arm == "NoLearn_C0_GrammarOrder":
            # P0-B: NoLearn NEVER touches base_feats -> feature_prep_ms MUST be 0.0!
            assert cb["feature_prep_ms"] == 0.0
            assert cb["archive_screen_ms"] == 0.0
            assert cb["archive_verif_ms"] == 0.0
            assert cb["archive_collection_overhead_ms"] == 0.0
            assert cb["cold_compile_ms"] > 0.0  # Pays online DAG compile!

    logs_c0, stats_c0 = collect_slia_offline_archive_v2(
        off_v2, archive_mode="Archive-C0", budget_per_task=48, max_scan_cap=400, seed=13100
    )
    assert stats_c0["archive_concrete_verifs"] <= 48 * len(off_v2)
    assert 0.0 < stats_c0["mean_concrete_verif_calls_per_family"] <= 48.0
    assert "capped_c0_assisted_collection" in stats_c0["collection_semantics"]
    assert stats_c0["n_unrefuted_rows"] == stats_c0["archive_concrete_verifs"]
    for row in logs_c0:
        if row["is_refuted"]:
            assert row["verify_calls"] == 0 and row["passed"] is False and row["proof_kind"] in SLIA_PROOF_KINDS
        else:
            assert row["verify_calls"] >= 1 and row["proof_kind"] is None


def test_conditional_trace_frontiers_and_skipped_verif_crossover_contract() -> None:
    """Verify P0-7 & P0-8: conditional-trace frontier semantics, strict/raw decompositions, and `c_v_skipped_ms` crossover."""
    corpus = prepare_sygus_slia_corpus_v2(max_cands=400)
    test_arms = (
        "NoLearn_C0_GrammarOrder",
        "B00_NoCertNeg_NoC0",
        "S_SignedPrior_plus_C0",
        "C0_MSE_B01",
    )
    sp = run_p4_v2_single_split(
        100,
        corpus,
        archive_modes=("Archive-U", "Archive-C0"),
        regimes=("E1_FamilyDisjoint_B12", "E2_TightBudget_B6", "E3_CrossTrack_FlashFill_to_SO"),
        arms=test_arms,
        pool_k=400,
        policy_builder=_mock_policy_builder,
    )
    assert sp["soundness_conflicts"] == 0

    for am in ("Archive-U", "Archive-C0"):
        for reg, r_arms in sp["archive_modes"][am]["regimes"].items():
            for arm, st in r_arms.items():
                assert abs(st["solve_rate"] - st["raw_pool_coverage"] * st["conditional_solve_rate"]) < 1e-12
                assert st["strict_grammar_solve_rate"] is None  # Raw run never claims strict-trajectory solve rate!
                assert 0.0 <= st["first_raw_return_grammar_admissible_rate"] <= st["solve_rate"] + 1e-12

                vf = st["conditional_trace_verification_frontier"]
                wf = st["conditional_trace_wall_frontier"]
                assert vf["frontier_semantics"] == CONDITIONAL_TRACE_FRONTIER_SEMANTICS
                assert wf["frontier_semantics"] == CONDITIONAL_TRACE_FRONTIER_SEMANTICS

                prev_u = -1.0
                for b in P4_V2_VERIF_BUDGETS:
                    vb = vf["by_budget"][str(b)]
                    assert vb["decomposition_residual"] < 1e-12
                    assert vb["strict_grammar_unconditional_solve"] is None
                    assert 0.0 <= vb["first_raw_return_grammar_admissible_rate"] <= vb["unconditional_solve"] + 1e-12
                    assert vb["unconditional_solve"] >= prev_u - 1e-12
                    prev_u = vb["unconditional_solve"]

                prev_w = -1.0
                for t_ms in P4_V2_WALL_BUDGETS_MS:
                    wb = wf["by_wall_ms"][f"{t_ms:g}"]
                    assert wb["unconditional_solve"] >= prev_w - 1e-12
                    prev_w = wb["unconditional_solve"]

                if arm != "B00_NoCertNeg_NoC0":
                    assert wf["skipped_verif_count_total"] == wf["c0_refuted_total"] > 0
                    assert wf["c_v_skipped_ms"] > 0.0
                    expected_be = wf["c_p_ms"] / (wf["refutation_rate_r"] * wf["c_v_skipped_ms"])
                    assert abs(wf["break_even_ratio"] - expected_be) < 1e-3


def test_family_clustered_bootstrap_dual_estimands_and_duplicate_key_guard() -> None:
    """Verify P1-7 & P2-3: duplicate-key rejection AND exact `pooled_row_weighted` vs `equal_regime_macro` estimands."""
    # 1. P2-3: Duplicate pairing key MUST raise ValueError (Codex's exact two-row multiset counterexample!)
    dup_a = [
        {"split_seed": 0, "regime": "E1", "archive_mode": "Archive-U", "pool_k": 1000, "family_id": "f0", "solved": 1.0},
        {"split_seed": 0, "regime": "E1", "archive_mode": "Archive-U", "pool_k": 1000, "family_id": "f0", "solved": 0.0},
    ]
    dup_b = list(reversed(dup_a))
    with pytest.raises(ValueError, match="Duplicate pairing key"):
        family_clustered_bootstrap_diff(dup_a, dup_b, metric_key="solved")

    # 2. P1-7: Unequal regime sizes (E1=45, E2=45, E3=30) with regime-specific treatment effects (+0.10, +0.10, +0.40)
    rng = np.random.default_rng(42)
    rec_a, rec_b = [], []
    reg_specs = [("E1", 45, 0.10), ("E2", 45, 0.10), ("E3", 30, 0.40)]
    for reg, n_f, delta in reg_specs:
        for f in range(n_f):
            for s in range(4):
                common = {
                    "split_seed": s,
                    "regime": reg,
                    "archive_mode": "Archive-U",
                    "pool_k": 1000,
                    "family_id": f"fam_{f:03d}",
                }
                rec_a.append({**common, "solved": delta})
                rec_b.append({**common, "solved": 0.0})

    perm_b = [rec_b[int(i)] for i in rng.permutation(len(rec_b))]
    res_pool = family_clustered_bootstrap_diff(rec_a, perm_b, estimand="pooled_row_weighted", n_boot=1000, seed=11)
    res_macro = family_clustered_bootstrap_diff(rec_a, perm_b, estimand="equal_regime_macro", n_boot=1000, seed=11)

    # Pooled row-weighted mean = (45*0.10 + 45*0.10 + 30*0.40) / 120 = 21 / 120 = 0.175
    # Equal-regime macro mean  = (0.10 + 0.10 + 0.40) / 3 = 0.200
    assert abs(res_pool["mean_diff"] - 0.175) < 1e-12
    assert abs(res_macro["mean_diff"] - 0.200) < 1e-12
    assert res_pool["estimand"] == "pooled_row_weighted"
    assert res_macro["estimand"] == "equal_regime_macro"
    assert "p_two_sided" not in res_pool and "p_two_sided" not in res_macro
    assert res_macro["cluster_bootstrap_percentile_p"] is not None
    assert "inference_note" in res_macro

    # 3. P1-C: Single-family input MUST return None for CI and percentile p (never ~0.001!)
    one_fam_a = [{"split_seed": 0, "regime": "E1", "archive_mode": "Archive-U", "pool_k": 1000, "family_id": "only", "solved": 1.0}]
    one_fam_b = [{"split_seed": 0, "regime": "E1", "archive_mode": "Archive-U", "pool_k": 1000, "family_id": "only", "solved": 0.0}]
    res_1f = family_clustered_bootstrap_diff(one_fam_a, one_fam_b, estimand="pooled_row_weighted")
    assert res_1f["n_families_effective"] == 1
    assert res_1f["cluster_bootstrap_percentile_p"] is None
    assert res_1f["ci95_low"] is None and res_1f["ci95_high"] is None

    # 4. P1-C: Missing-regime bootstrap draws in equal_regime_macro are filtered (NEVER plugged with sample reg_means!)
    # Family f0 & f1 in E1 (+0.1, +0.3 -> mean +0.2); only f2 in E3 (+0.8). Any valid draw containing E3 MUST include f2!
    # When f2 is included (1 or 2 copies out of 3), E3 resampled mean is ALWAYS +0.8, and E1 resampled mean is in {0.1, 0.2, 0.3},
    # so EVERY valid draw has macro diff in {0.45, 0.50, 0.55} (whereas plugging in sample mean on f2-missing draws would create 0.50 from {f0,f0,f0} -> 0.45 etc.;
    # test extreme case: E1 has {0.0, 0.0} on f0,f1 and E3 has {1.0} on f2 -> EVERY valid draw containing both E1 & E3 has E1=0.0, E3=1.0 -> exact 0.50 with ZERO variance!)
    edge_a = [
        {"split_seed": 0, "regime": "E1", "archive_mode": "Archive-U", "pool_k": 1000, "family_id": "f0", "solved": 0.0},
        {"split_seed": 0, "regime": "E1", "archive_mode": "Archive-U", "pool_k": 1000, "family_id": "f1", "solved": 0.0},
        {"split_seed": 0, "regime": "E3", "archive_mode": "Archive-U", "pool_k": 1000, "family_id": "f2", "solved": 1.0},
    ]
    edge_b = [{**r, "solved": 0.0} for r in edge_a]
    res_edge = family_clustered_bootstrap_diff(edge_a, edge_b, estimand="equal_regime_macro", n_boot=500, seed=5)
    assert abs(res_edge["mean_diff"] - 0.5) < 1e-12
    assert res_edge["n_valid_boot_draws"] > 0
    assert abs(res_edge["ci95_low"] - 0.5) < 1e-12 and abs(res_edge["ci95_high"] - 0.5) < 1e-12


def test_exceljet1_raw_vs_strict_grammar_only_trajectory_semantics() -> None:
    """Verify P0-A on `euphony__exceljet1.sl`: raw stops honestly at rank-1 inadmissible; strict skips to rank-2 admissible."""
    corpus_4k = prepare_sygus_slia_corpus_v2(max_cands=4000)
    pt = next(x for x in corpus_4k if x.task.task_id == "euphony__exceljet1.sl")

    inadm_pass_idx = None
    adm_pass_idx = None
    for idx, ast in enumerate(pt.pool):
        passed, _ = verify_slia_candidate(ast, pt.task.constraints)
        if passed:
            if not pt.cand_grammar_admissible[idx] and inadm_pass_idx is None:
                inadm_pass_idx = idx
            elif pt.cand_grammar_admissible[idx] and adm_pass_idx is None:
                adm_pass_idx = idx
        if inadm_pass_idx is not None and adm_pass_idx is not None:
            break

    assert inadm_pass_idx is not None, "Expected an inadmissible passing prefix AST on euphony__exceljet1.sl"
    assert adm_pass_idx is not None, "Expected a strictly admissible passing AST on euphony__exceljet1.sl"

    sc = np.zeros(len(pt.pool), dtype=np.float64)
    sc[inadm_pass_idx] = 100.0
    sc[adm_pass_idx] = 50.0

    # Raw mode: stops at rank 1 (inadmissible), sets first_raw_return_grammar_admissible=False and strict_grammar_solved=None!
    r_raw = evaluate_task_lazy_c0(pt, sc, budget_per_task=4, strict_grammar_only=False)
    assert r_raw["evaluated_indices"] == [inadm_pass_idx]
    assert r_raw["solved"] is True
    assert r_raw["first_raw_return_grammar_admissible"] is False
    assert r_raw["strict_grammar_solved"] is None
    assert r_raw["first_raw_return_admissible_at_budget"]["4"] is False

    # True strict mode: skips rank 1 BEFORE verification & online obs, evaluates & solves rank 2!
    r_strict = evaluate_task_lazy_c0(pt, sc, budget_per_task=4, strict_grammar_only=True)
    assert r_strict["evaluated_indices"] == [adm_pass_idx]
    assert [x[0] for x in r_strict["online_obs"]] == [adm_pass_idx]
    assert r_strict["solved"] is True
    assert r_strict["strict_grammar_solved"] is True
    assert r_strict["strict_solved_at_budget"]["4"] is True
    assert r_strict["first_raw_return_grammar_admissible"] is True


def test_cli_output_path_guard_refuses_frozen_ledgers() -> None:
    """Verify P2-A: `validate_v2_output_path` rejects ALL tracked frozen Stage-3, P1/P2, P4, and Schur ledgers."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_external_sygus_slia_p4_v2.py"
    spec = importlib.util.spec_from_file_location("run_external_sygus_slia_p4_v2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for forbidden in (
        Path("/tmp/external_sygus_slia_p4_confirm48_s6000.json"),
        Path("/tmp/external_sygus_slia_p4_sanity4.json"),
        Path("/tmp/dpdt_v2_stage3_native_prog_confirm48_v2.json"),
        Path("/tmp/dpdt_v2_p1_p2_confirm48_s5000.json"),
        Path("/tmp/forensics_schur_p2_p4.json"),
    ):
        with pytest.raises(ValueError, match="Refusing"):
            mod.validate_v2_output_path(forbidden)

    ok_path = Path("/tmp/external_sygus_slia_p4_v2_sanity1_s100.json")
    assert mod.validate_v2_output_path(ok_path) == ok_path


def test_r4_c3b_b11_dual_inference_and_per_fit_telemetry_aggregation() -> None:
    """Verify R4-P1-01/03/04: B11_ProofZeroW0, C3b_UnTypedMatchedSubspace_C0, seed-paired + family-clustered
    dual inference, and compact per-fit activation/fallback telemetry in `_aggregate_cell`."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_external_sygus_slia_p4_v2.py"
    spec = importlib.util.spec_from_file_location("run_external_sygus_slia_p4_v2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    corpus = prepare_sygus_slia_corpus_v2(max_cands=250)
    arms = (
        "C0_MSE_B01",
        "C1_CleanLogit_C0",
        "C3b_UnTypedMatchedSubspace_C0",
        "C4b_PCST_Subspace_C0",
        "B11_ProofZeroW0",
        "S_SignedPrior_plus_C0",
    )
    splits = [
        run_p4_v2_single_split(
            sd,
            corpus,
            archive_modes=("Archive-C0",),
            regimes=("E1_FamilyDisjoint_B12", "E3_CrossTrack_FlashFill_to_SO"),
            arms=arms,
            pool_k=250,
            strict_grammar_only=True,
        )
        for sd in (7700, 7701)
    ]
    assert sum(sp["soundness_conflicts"] for sp in splits) == 0

    cell = mod._aggregate_cell(
        splits,
        corpus=corpus,
        archive_mode="Archive-C0",
        regimes=("E1_FamilyDisjoint_B12", "E3_CrossTrack_FlashFill_to_SO"),
        arms=arms,
        strict_grammar_only=True,
        n_boot=200,
    )
    assert "seed_paired_contrasts_equal_regime_macro" in cell
    for key in (
        "C4b_vs_C3b_UnTypedSubspace",
        "C4b_vs_B11_ProofZeroW0",
        "C1_CleanLogit_vs_C0_MSE_B01",
        "C1_CleanLogit_vs_B11_ProofZeroW0",
        "C1_CleanLogit_vs_S_SignedPrior",
    ):
        assert key in cell["seed_paired_contrasts_equal_regime_macro"], key
        assert key in cell["family_clustered_contrasts_equal_regime_macro"], key
        assert cell["seed_paired_contrasts_equal_regime_macro"][key]["n_splits"] == 2

    for arm in ("C3b_UnTypedMatchedSubspace_C0", "C4b_PCST_Subspace_C0"):
        am = cell["arms"][arm]
        assert len(am["split_macro_solve_rates"]) == 2
        assert am["per_fit_telemetry"] is not None and len(am["per_fit_telemetry"]) == 4
        fts = am["per_fit_telemetry_summary"]
        assert fts is not None and fts["n_fits"] == 4
        assert fts["fallback_reason_counts"] is not None
        assert fts["max_grad_main_on_refuted_norm"] == 0.0
        assert fts["max_fisher_refuted_norm"] == 0.0
        assert fts["mean_telemetry_wall_ms"] is not None and fts["mean_telemetry_wall_ms"] >= 0.0
        if fts["max_fallback_exact_parity_diff"] is not None:
            assert fts["max_fallback_exact_parity_diff"] < 1e-12

    # Edge-case validation on _seed_paired_diff and duplicate split_seed rejection in _aggregate_cell (P1-3)
    d0 = mod._seed_paired_diff([], [])
    assert d0["inference_status"] == "insufficient_n_lt_2" and d0["mean_diff"] is None and d0["ci95_low"] is None
    d1 = mod._seed_paired_diff([0.2], [0.1])
    assert d1["inference_status"] == "insufficient_n_lt_2" and d1["ci95_low"] is None and d1["p_one_sided_gt"] is None
    dc = mod._seed_paired_diff([0.2, 0.2, 0.2], [0.1, 0.1, 0.1])
    assert dc["inference_status"] == "degenerate_zero_variance_nonzero_diff" and dc["ci95_low"] is None
    dz = mod._seed_paired_diff([0.1, 0.2], [0.1, 0.2])
    assert dz["inference_status"] == "zero_diff_zero_var" and dz["ci95_low"] == 0.0
    with pytest.raises(ValueError):
        mod._seed_paired_diff([0.1, 0.2], [0.1])
    with pytest.raises(ValueError):
        mod._seed_paired_diff([0.1, float("inf")], [0.1, 0.2])
    with pytest.raises(ValueError, match="Duplicate split_seed"):
        mod._aggregate_cell(
            [splits[0], splits[0]],
            corpus=corpus,
            archive_mode="Archive-C0",
            regimes=("E1_FamilyDisjoint_B12", "E3_CrossTrack_FlashFill_to_SO"),
            arms=arms,
            strict_grammar_only=True,
            n_boot=50,
        )
