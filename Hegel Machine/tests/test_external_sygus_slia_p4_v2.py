"""Exhaustive Soundness, Lazy-vs-Eager Parity, Archive-C0, Dual Frontier & Clustered Bootstrap Tests for SyGuS-SLIA v2."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Dict, Optional

import numpy as np

from hegel_machine.cognition.external_sygus_slia_p4 import (
    SLIA_BASE_FEAT_DIM,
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
    FastSLIAC0Screener,
    P4_V2_ARMS,
    P4_V2_VERIF_BUDGETS,
    P4_V2_WALL_BUDGETS_MS,
    collect_slia_offline_archive_v2,
    evaluate_task_eager_c0,
    evaluate_task_lazy_c0,
    family_clustered_bootstrap_diff,
    generate_slia_grammar_pool_v2,
    prepare_sygus_slia_corpus_v2,
    run_p4_v2_arm_on_split,
    run_p4_v2_single_split,
)


class _MockCleanRidgeTCALPolicy:
    """Lightweight deterministic linear policy matching BaseTCALPolicy interface for standalone unit testing."""

    def __init__(self, feat_dim: int, *, l2: float = 1e-2) -> None:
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
    ) -> Dict[str, Any]:
        _ = (proof_kind_idx, family_ids)
        um = ~np.asarray(is_refuted, dtype=bool)
        Xu = np.asarray(X, dtype=np.float64)[um]
        yu = np.asarray(y_pass, dtype=np.float64)[um]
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
            "n_pos_unrefuted": int(np.sum(yu > 0.5)),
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
    _ = (arm, n_proof_kinds, seed, fixed_hparams)
    return _MockCleanRidgeTCALPolicy(feat_dim=feat_dim)


def test_fast_screener_parity_zero_peeking_and_exhaustive_soundness_k1000_k4000() -> None:
    """Verify bit-exact FastSLIAC0Screener parity, 0 output peeking, monotonic K=1000->4000 coverage, and 0 false refutations."""
    tasks = load_canonical_sygus_slia_tasks()
    assert len(tasks) == 90
    assert len({t.family for t in tasks}) == 90

    tot_1k = 0
    tot_4k = 0
    solvable_1k = 0
    solvable_4k = 0

    for t in tasks:
        tsum = build_slia_task_summary(t)
        p1_orig = generate_slia_grammar_pool(t, max_cands=1000)
        p1_v2 = generate_slia_grammar_pool_v2(t, max_cands=1000)
        p4_v2 = generate_slia_grammar_pool_v2(t, max_cands=4000)

        # 1. Exact K=1000 parity & strict prefix containment pool_1000 \subset pool_4000
        assert p1_v2 == p1_orig
        assert p4_v2[: len(p1_v2)] == p1_v2

        # 2. Strict ZERO output peeking: mutating all I/O constraints leaves K=4000 pool 100% bit-for-bit identical!
        fake_inp = tuple(f"__FAKE_INP_{j}__" for j in range(len(t.args)))
        t_mut = replace(t, constraints=((fake_inp, "__FAKE_OUT_A__"), (fake_inp, "__FAKE_OUT_B__")))
        assert generate_slia_grammar_pool_v2(t_mut, max_cands=4000) == p4_v2

        # 3. Bit-for-bit parity between FastSLIAC0Screener and frozen screen_slia_c0 across all K=1000 ASTs
        scr = FastSLIAC0Screener(tsum)
        for ast in p1_v2:
            assert scr.screen(ast) == screen_slia_c0(ast, tsum)

        # 4. Exhaustive soundness at BOTH K=1000 and K=4000 (0 false refutations across ~350,000 pairs!)
        tot_1k += len(p1_v2)
        tot_4k += len(p4_v2)
        s1 = False
        s4 = False
        for idx, ast in enumerate(p4_v2):
            pk = scr.screen(ast)
            passed, _ = verify_slia_candidate(ast, t.constraints)
            if passed:
                assert pk is None, f"FALSE REFUTATION on {t.task_id} (idx={idx}): {pk} refuted {ast}"
                s4 = True
                if idx < len(p1_v2):
                    s1 = True
        if s1:
            solvable_1k += 1
        if s4:
            solvable_4k += 1

    assert tot_1k >= 80000
    assert tot_4k >= 300000
    assert solvable_1k == 28
    assert solvable_4k > solvable_1k
    assert solvable_4k >= 38


def test_lazy_vs_eager_c0_exact_sequence_parity_and_speedup_k1000_k4000() -> None:
    """Verify 100% exact evaluated-candidate sequence parity between Lazy Top-Down C0 and Eager C0 + >=5x / >=15x speedup."""
    rng = np.random.default_rng(20261207)
    w_rand = rng.normal(0.0, 0.5, size=SLIA_BASE_FEAT_DIM)

    for max_cands, min_speedup in ((1000, 5.0), (4000, 15.0)):
        corpus = prepare_sygus_slia_corpus_v2(max_cands=max_cands)
        eager_cert_ms = 0.0
        lazy_cert_ms = 0.0

        for idx_t, pt in enumerate(corpus):
            # Test both learned floating-point scores (with deliberate quantized ties on odd tasks) and None grammar order
            if idx_t % 3 == 0:
                sc = None
            elif idx_t % 3 == 1:
                sc = pt.base_feats @ w_rand
            else:
                sc = np.round(pt.base_feats @ w_rand, 1)  # creates abundant ties to stress-test tie-breaking!

            e_res = evaluate_task_eager_c0(pt, sc, budget_per_task=12, use_fast_screener=False)
            l_res = evaluate_task_lazy_c0(pt, sc, budget_per_task=12, uses_hard_c0=True, collect_frontiers=False)

            assert l_res["evaluated_indices"] == e_res["evaluated_indices"], (
                f"Candidate sequence mismatch on K={max_cands} {pt.task.task_id}: "
                f"lazy={l_res['evaluated_indices']} vs eager={e_res['evaluated_indices']}"
            )
            assert l_res["solved"] == e_res["solved"]
            assert l_res["io_evals"] == e_res["io_evals"]
            assert l_res["c0_calls"] <= e_res["c0_calls"]

            eager_cert_ms += float(e_res["cert_ms"])
            lazy_cert_ms += float(l_res["cert_ms"])

        speedup = eager_cert_ms / max(1e-6, lazy_cert_ms)
        assert speedup >= min_speedup, f"Expected >= {min_speedup}x C0 screening speedup at K={max_cands}, got {speedup:.2f}x"


def test_archive_u_exact_frozen_p4_parity_and_archive_c0_budget_fairness() -> None:
    """Verify Archive-U reproduces frozen P4 exactly on reference arms, and Archive-C0 respects the 48-verif budget."""
    c_orig = prepare_sygus_slia_corpus(max_cands=1000)
    c_v2 = prepare_sygus_slia_corpus_v2(max_cands=1000)

    rng = np.random.default_rng(100)
    perm = [int(i) for i in rng.permutation(len(c_orig))]
    half = len(c_orig) // 2
    off_orig, on_orig = [c_orig[i] for i in perm[:half]], [c_orig[i] for i in perm[half:]]
    off_v2, on_v2 = [c_v2[i] for i in perm[:half]], [c_v2[i] for i in perm[half:]]

    logs_orig, scr_orig = collect_slia_offline_archive(off_orig, budget_per_task=48, seed=13100)
    logs_u, stats_u = collect_slia_offline_archive_v2(off_v2, archive_mode="Archive-U", budget_per_task=48, seed=13100)
    assert len(logs_u) == len(logs_orig)
    for a, b in zip(logs_u, logs_orig):
        assert a["proof_kind"] == b["proof_kind"]
        assert a["is_refuted"] == b["is_refuted"]
        assert a["passed"] == b["passed"]
        assert a["verify_calls"] == b["verify_calls"]

    # Reference arm trajectory parity with frozen P4!
    for ref_arm in ("NoLearn_C0_GrammarOrder", "B00_NoCertNeg_NoC0", "S_SignedPrior_plus_C0"):
        r_orig = run_p4_arm_on_split(ref_arm, logs_orig, scr_orig, on_orig, budget_per_task=12)
        r_v2 = run_p4_v2_arm_on_split(
            ref_arm,
            logs_u,
            stats_u,
            on_v2,
            budget_per_task=12,
            archive_mode="Archive-U",
            pool_k=1000,
            collect_frontiers=True,
        )
        assert r_v2["solved_count"] == r_orig["solved_count"]
        assert r_v2["cand_evals"] == r_orig["cand_evals"]
        assert r_v2["io_evals"] == r_orig["io_evals"]

    # Archive-C0 budget & zero-verifier-cost refutation check
    logs_c0, stats_c0 = collect_slia_offline_archive_v2(
        off_v2, archive_mode="Archive-C0", budget_per_task=48, max_scan_cap=400, seed=13100
    )
    assert stats_c0["archive_concrete_verifs"] <= 48 * len(off_v2)
    assert stats_c0["n_unrefuted_rows"] == stats_c0["archive_concrete_verifs"]
    assert stats_c0["n_unrefuted_rows"] > stats_u["n_unrefuted_rows"]
    assert stats_c0["n_refuted_rows"] > stats_u["n_refuted_rows"]
    for row in logs_c0:
        if row["is_refuted"]:
            assert row["verify_calls"] == 0
            assert row["passed"] is False
            assert row["proof_kind"] in SLIA_PROOF_KINDS
        else:
            assert row["verify_calls"] >= 1
            assert row["proof_kind"] is None


def test_dual_frontiers_decomposition_and_full_split_ledger_contract() -> None:
    """Verify 3-way PoolCoverage decomposition, monotonic Verification & Wall-Clock frontiers, and raw ledger schema."""
    corpus = prepare_sygus_slia_corpus_v2(max_cands=400)
    try:
        import hegel_machine.cognition.tcal_c0_engine as _tcal_mod

        builder = getattr(_tcal_mod, "build_tcal_policy", _mock_policy_builder)
    except Exception:
        builder = _mock_policy_builder

    test_arms = (
        "NoLearn_C0_GrammarOrder",
        "B00_NoCertNeg_NoC0",
        "S_SignedPrior_plus_C0",
        "C0_MSE_B01",
        "C1_CleanLogit_C0",
        "C4a_TCAL_Nuclear_C0",
    )
    sp = run_p4_v2_single_split(
        100,
        corpus,
        archive_modes=("Archive-U", "Archive-C0"),
        regimes=("E1_FamilyDisjoint_B12", "E2_TightBudget_B6", "E3_CrossTrack_FlashFill_to_SO"),
        arms=test_arms,
        pool_k=400,
        policy_builder=builder,
    )
    assert sp["soundness_conflicts"] == 0

    required_ledger_keys = {
        "family_id",
        "track",
        "pool_solvable",
        "solved_at_budget",
        "first_pass_eval",
        "first_pass_io_evals",
        "first_pass_wall_ms",
        "cand_evals",
        "io_evals",
        "c0_calls",
        "c0_refuted",
        "cert_ms",
        "rank_ms",
        "verif_ms",
        "total_task_ms",
    }

    for am in ("Archive-U", "Archive-C0"):
        for reg, r_arms in sp["archive_modes"][am]["regimes"].items():
            for arm, st in r_arms.items():
                # 3-way decomposition identity check on nominal solve rate
                assert abs(st["solve_rate"] - st["pool_coverage"] * st["conditional_solve_rate"]) < 1e-12

                # Additive wall-clock check
                comp_sum = (
                    st["archive_ingest_ms"]
                    + st["cert_screen_wall_ms"]
                    + st["rank_train_ms"]
                    + st["rank1_update_ms"]
                    + st["verif_ms"]
                    + st["other_overhead_ms"]
                )
                assert abs(comp_sum - st["total_wall_ms"]) <= 1.0, f"{am}/{reg}/{arm}: {comp_sum} vs {st['total_wall_ms']}"

                # Verification frontier monotonicity & exact decomposition across B in {4, 8, 12, 24}
                vf = st["verification_frontier"]["by_budget"]
                prev_u = -1.0
                for b in P4_V2_VERIF_BUDGETS:
                    vb = vf[str(b)]
                    assert vb["decomposition_residual"] < 1e-12
                    assert vb["unconditional_solve"] >= prev_u - 1e-12
                    prev_u = vb["unconditional_solve"]

                # Wall-clock frontier monotonicity across T_ms in {0.25..25.0}
                wf = st["wall_clock_frontier"]
                prev_w = -1.0
                for t_ms in P4_V2_WALL_BUDGETS_MS:
                    wb = wf["by_wall_ms"][f"{t_ms:g}"]
                    assert wb["unconditional_solve"] >= prev_w - 1e-12
                    prev_w = wb["unconditional_solve"]
                if arm != "B00_NoCertNeg_NoC0":
                    assert wf["c_p_ms"] > 0.0
                    assert 0.0 < wf["refutation_rate_r"] <= 1.0
                    assert wf["break_even_ratio"] is not None and wf["break_even_ratio"] > 0.0

                # Family ledger schema completeness
                assert len(st["family_ledger"]) == st["n_on_tasks"]
                for rec in st["family_ledger"]:
                    assert required_ledger_keys.issubset(rec.keys())
                    assert set(rec["solved_at_budget"].keys()) == {"4", "8", "12", "24"}


def test_family_clustered_bootstrap_diff_synthetic_correctness() -> None:
    """Verify family_clustered_bootstrap_diff on exact zero, positive cluster shift, intra-cluster dependence, and key pairing."""
    rng = np.random.default_rng(42)
    n_fams = 90
    reps_per_fam = 12  # perfectly correlated replicates within each family cluster!

    # 1. Zero difference check
    rec_base = []
    for f in range(n_fams):
        val = 1.0 if f < 30 else 0.0
        for s in range(reps_per_fam):
            rec_base.append({
                "split_seed": s,
                "regime": "E1_FamilyDisjoint_B12",
                "archive_mode": "Archive-U",
                "pool_k": 1000,
                "family_id": f"fam_{f:03d}",
                "solved": val,
            })
    z_res = family_clustered_bootstrap_diff(rec_base, rec_base, metric_key="solved", n_boot=2000, seed=7)
    assert z_res["mean_diff"] == 0.0
    assert z_res["ci95_low"] == 0.0 and z_res["ci95_high"] == 0.0
    assert z_res["p_two_sided"] == 1.0
    assert z_res["n_families_effective"] == 90

    # 2. Known cluster-level difference (+0.15 mean, SD=0.35 across 90 families, duplicated 12x within each family)
    fam_effects = rng.normal(loc=0.15, scale=0.35, size=n_fams)
    rec_a, rec_b = [], []
    for f in range(n_fams):
        base_b = float(f % 2)
        val_a = base_b + float(fam_effects[f])
        for s in range(reps_per_fam):
            common = {
                "split_seed": s,
                "regime": "E1_FamilyDisjoint_B12",
                "archive_mode": "Archive-U",
                "pool_k": 1000,
                "family_id": f"fam_{f:03d}",
            }
            rec_a.append({**common, "solved": val_a})
            rec_b.append({**common, "solved": base_b})

    # Permute rec_b order to verify exact key-based pairing!
    perm_b = [rec_b[int(i)] for i in rng.permutation(len(rec_b))]
    res = family_clustered_bootstrap_diff(rec_a, perm_b, metric_key="solved", n_boot=4000, seed=99)

    expected_mean = float(np.mean(fam_effects))
    analytic_cluster_se = float(np.std(fam_effects, ddof=1) / math.sqrt(n_fams))
    naive_iid_se = float(np.std(np.repeat(fam_effects, reps_per_fam), ddof=1) / math.sqrt(n_fams * reps_per_fam))

    assert abs(res["mean_diff"] - expected_mean) < 1e-12
    assert res["n_families_effective"] == 90
    assert res["ci95_low"] > 0.0
    assert res["p_two_sided"] < 0.01

    # Verify CI width matches cluster-level SE (~3.92 * cluster_se), NOT naive 12x-replicated i.i.d. SE!
    ci_width = res["ci95_high"] - res["ci95_low"]
    assert abs(ci_width - 3.92 * analytic_cluster_se) < 0.04
    assert ci_width > 2.5 * (3.92 * naive_iid_se)
