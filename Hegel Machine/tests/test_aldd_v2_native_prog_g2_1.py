"""Isolated unit & integration tests for Gate 2 G2-1 Native `internal prog` Dual-Mode Harness.

Covers ALDD-G2-1-T1 through T11.
  - T1: Hard confirmation-seed `PermissionError` seal on seeds `6000..6031`.
  - T2: Bernoulli-Laplace Newton-IRLS MAP stationarity, MacKay uncertainty shrinkage, Laplace BF.
  - T3: Exact cavity evidence exclusion for the diagonal empirical-Bayes prior.
  - T4: Exact `K2` independent replay all-candidate parity (`<= 1e-10`) + NaN corruption isolation!
  - T5: Dual-mode `Reset` vs `Continual` online memory isolation & zero safety/freshness violations.
  - T6: Full 10-arm + K2 parity integration smoke on dev seed `200` (`T1_NativeRelated`, `T4_NativeCompOOD`).
  - T7: Fail-closed inputs, formal decision predicates and individual Holm-adjusted p-values.
  - T8: Atomic queried and offline observations with clean retries.
  - T9: Frozen cohort validation, exhaustive C0 audit and cumulative Reset counters.
  - T10: Global pooling, paired catalog priorities and Reset authority isolation.
  - T11: Matched tape replay, fixed-denominator endpoints and manifest SHA-256.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from hegel_machine.cognition import aldd_v2_native_prog_g2_1 as g2
from hegel_machine.cognition.aldd_v2_kernel import EvidenceLedger, EvidenceRecord
from hegel_machine.cognition.aldd_v2_native_prog import ALL_PROG_GROUPS, PROG_STAT_GROUP_DIMS
from hegel_machine.cognition.aldd_v2_native_prog_g2_1 import (
    G2_1_PRIMARY_COMPARATORS,
    G2_1_TIMED_ARMS,
    PROG_STAT_DIM,
    NativeBernoulliALDDLearner,
    NativeK2IndependentFlatReplay,
    _cavity_prior_from_evidence_sets,
    bernoulli_laplace_predict_batch,
    evaluate_g2_1_exit_matrix,
    fit_bernoulli_laplace_posterior,
    run_g2_1_arm_stream,
    run_g2_1_study,
)
from hegel_machine.cognition.dir_a_continual_policy import (
    FamilyAdapter,
    collect_step1_offline_archive,
    verify_step1_archive_contract,
)
from hegel_machine.cognition.dpdt_v2_native_prog_stage3 import generate_stage3_native_prog_stream


def test_g2_1_t1_confirmation_seeds_hard_sealed(monkeypatch) -> None:
    """ALDD-G2-1-T1: Confirmation seeds 6000..6031 MUST raise PermissionError unless explicitly unsealed."""
    monkeypatch.setattr(g2, "generate_stage3_native_prog_stream", lambda *a, **kw: pytest.fail("world generation"))
    for s in range(6000, 6032):
        with pytest.raises(PermissionError, match="LOCKED"):
            run_g2_1_study(
                block_seeds=(s,),
                regimes=("T1_NativeRelated",),
                arms=("NoLearn_C0_RandomOrder",),
                n_off=1,
                n_on=1,
                allow_confirmation_seeds=False,
            )


@pytest.mark.parametrize("kind", ["native", "flat", "positive"])
def test_g2_1_t8_atomic_queried_and_offline_retry(kind, monkeypatch) -> None:
    """Paid observation failures must preserve every piece of state required for clean retry."""
    import pickle
    from dataclasses import replace
    from hegel_machine.cognition import aldd_v2_native_prog_g2_1 as g2

    def fresh():
        if kind == "native":
            return NativeBernoulliALDDLearner(record_events=True)
        if kind == "flat":
            return g2.FlatBernoulliBankControl("K7b")
        return g2.PositiveIntentBankControl()

    x = np.ones(PROG_STAT_DIM)
    rec = EvidenceRecord("paid", "task", "scope", "v", x, 0, 1.0)
    learner, clean = fresh(), fresh()
    before = pickle.dumps(learner)
    for bad_prob in (float("nan"), -0.1, 1.1):
        with pytest.raises(ValueError):
            learner.observe_queried(rec, {0: bad_prob})
        assert pickle.dumps(learner) == before
    with pytest.raises(ValueError):
        learner.observe_queried(replace(rec, r=1), {0: 0.5})
    assert pickle.dumps(learner) == before
    with pytest.raises(ValueError):
        learner.observe_offline_batch([rec, replace(rec, y=0.0)])
    assert pickle.dumps(learner) == before

    # A failed fit must also roll back a successfully staged online score.
    bad_post = fit_bernoulli_laplace_posterior(x[None], np.array([1.0]))
    bad_post.cov_laplace[0, 0] = float("nan")
    with monkeypatch.context() as mp:
        mp.setattr(g2, "fit_bernoulli_laplace_posterior", lambda *a, **kw: bad_post)
        with pytest.raises(ValueError):
            learner.observe_queried(rec, {0: 0.5})
        with pytest.raises(ValueError):
            learner.observe_offline_batch([rec])
    assert pickle.dumps(learner) == before

    for target in (learner, clean):
        target.observe_queried(rec, {0: 0.5})
        assert target.aggregator.current_step == 1
    if kind == "positive":
        def prediction(model):
            return model.score_candidates([g2.PROG_ACTIONS[0]], x[None])
    else:
        def prediction(model):
            return model.predict_candidates(x[None])[0]
    np.testing.assert_array_equal(prediction(learner), prediction(clean))
    after = pickle.dumps(learner)
    learner.observe_queried(rec, {0: 0.5})
    with pytest.raises(ValueError):
        learner.observe_queried(replace(rec, task_id="conflict"), {0: 0.5})
    with pytest.raises(ValueError):
        learner.observe_offline_batch([replace(rec, evidence_id="new"), replace(rec, task_id="conflict")])
    assert pickle.dumps(learner) == after


def test_g2_1_t10_m10_all_or_nothing_global_parent() -> None:
    """Matching paid labels pool across different intents; conflicting evidence stays isolated."""
    from hegel_machine.cognition import aldd_v2_native_prog_g2_1 as g2

    adapter = FamilyAdapter("prog")
    model = g2._build_arm_state("M10_Dynamic_Global", adapter=adapter)
    flat = g2._build_arm_state("K7b_FlatConceptIndexedModelBank", adapter=adapter)
    assert model.sharing_mode == "global_all_or_nothing"
    projection = g2.ProgSemanticProjection(frozenset(range(5)))
    intents = {projection.phi_static(a): a for a in g2.PROG_ACTIONS}
    actions = list(intents.values())[:4]
    x = np.zeros(PROG_STAT_DIM)
    x[0] = 1.0
    leaves = []
    for i, act in enumerate(actions):
        # Identical inputs with strongly conflicting labels on the last branch give BF > gamma.
        recs = [EvidenceRecord(f"e{i}_{j}", str(i), "scope", "v", x, 0, float(i < 3)) for j in range(24)]
        for bank in (model, flat):
            bank.observe_offline_batch(recs)
            bank.consolidate_step_knowledge([rec.evidence_id for rec in recs], act)
        leaves.append(model.sem_to_leaf[projection.phi_static(act)])
    pooled = [node for node in model.nodes.values() if node["is_lca"]]
    assert len(pooled) == 1
    lca = pooled[0]
    assert lca["sharing_mask"] == ALL_PROG_GROUPS
    assert lca["semantic_key"] == ("GLOBAL_ALL", leaves[0])
    assert lca["children_ids"] == set(leaves[:3])
    assert model.nodes[leaves[3]]["parent_ids"] == {"u0_root"}
    assert len(flat.heads) == 5
    assert model.predict_candidates(x[None])[0][0] != flat.predict_candidates(x[None])[0][0]


def test_g2_1_t11_native_and_flat_replay_the_recorded_dag_without_discovery(monkeypatch) -> None:
    from hegel_machine.cognition import aldd_v2_native_prog_g2_1 as g2

    live = NativeBernoulliALDDLearner(record_events=True)
    rng = np.random.default_rng(41)
    candidates = rng.normal(size=(5, PROG_STAT_DIM))
    project = g2.ProgSemanticProjection(frozenset(range(5))).phi_static
    first = g2.PROG_ACTIONS[0]
    signature = set(project(first))
    second = next(a for a in g2.PROG_ACTIONS if 2 <= len(signature.intersection(project(a))) < len(signature))
    recorded_predictions = {}
    for i, action in enumerate((first, second, first)):
        probs, per_expert, _ = live.predict_candidates(candidates)
        event_id = f"query_{i}"
        recorded_predictions[event_id] = (probs.copy(), i)
        rec = EvidenceRecord(event_id, "task", "scope", "v", candidates[i], 0, 1.0)
        live.observe_queried(rec, {bid: ps[i] for bid, ps in per_expert.items()})
        live.consolidate_step_knowledge([event_id], action)
    assert any(event.get("lcas") for event in live.events)
    assert live.events[-1]["kind"] == "attach_leaf_revisit"

    def unexpected_discovery(*args, **kwargs):
        pytest.fail("Pure representation replay entered structure discovery")

    monkeypatch.setattr(g2, "_laplace_group_strip_bf", unexpected_discovery)
    monkeypatch.setattr(NativeBernoulliALDDLearner, "consolidate_step_knowledge", unexpected_discovery)
    dag = NativeBernoulliALDDLearner(replay_ledger=live.ledger)
    flat = NativeK2IndependentFlatReplay(live.ledger)
    for replay in (dag, flat):
        for event in live.events:
            chosen = None
            if event["kind"] == "observe_online":
                expected, pos = recorded_predictions[event["evidence_id"]]
                preds, per_expert = replay.predict_candidates(candidates)[:2]
                np.testing.assert_allclose(preds, expected, atol=1e-10, rtol=0)
                chosen = {bid: ps[pos] for bid, ps in per_expert.items()}
            replay.apply_event(event, per_exp_prob=chosen)
        np.testing.assert_allclose(replay.predict_candidates(candidates)[0], live.predict_candidates(candidates)[0],
                                   atol=1e-10, rtol=0)
        assert replay.aggregator.current_step == live.aggregator.current_step
        assert replay.fit_count == live.fit_count
    assert dag.nodes == live.nodes
    assert dag.stale_refits == 0


def test_g2_1_t2_bernoulli_laplace_stationarity_and_mackay() -> None:
    """ALDD-G2-1-T2: Newton-IRLS MAP hits grad_inf <= 1e-7 & MacKay integration shrinks uncertain logits."""
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(30, 8))
    true_w = np.array([1.2, -0.8, 0.5, 0.0, 0.0, -0.6, 0.4, 0.2], dtype=np.float64)
    logits = X @ true_w
    y = (1.0 / (1.0 + np.exp(-logits)) > 0.5).astype(np.float64)

    post = fit_bernoulli_laplace_posterior(X, y, tau_0=1.0)
    p_map = 1.0 / (1.0 + np.exp(-np.clip(X @ post.theta_map, -35.0, 35.0)))
    grad = X.T @ (p_map - y) + 1.0 * post.theta_map
    assert float(np.max(np.abs(grad))) <= 1e-7
    assert math.isfinite(post.log_marg_lik)
    # Covariance must be SPD
    eigvals = np.linalg.eigvalsh(post.cov_laplace)
    assert float(np.min(eigvals)) > 0.0

    # MacKay probit-logistic integration must shrink probabilities closer to 0.5 than plug-in sigmoid!
    X_test = np.array([[2.0, -1.5, 1.0, 0.0, 0.0, -1.0, 0.5, 0.5]], dtype=np.float64)
    mu = float((X_test @ post.theta_map)[0])
    p_plugin = 1.0 / (1.0 + math.exp(-mu))
    p_mackay = float(bernoulli_laplace_predict_batch(post, X_test)[0])
    assert abs(p_mackay - 0.5) < abs(p_plugin - 0.5)


def test_g2_1_t3_deduplicated_cavity_prior_zero_double_counting() -> None:
    """ALDD-G2-1-T3: Cavity prior excludes E_own strictly; identical parent/own evidence yields diffuse prior."""
    ledger = EvidenceLedger()
    rng = np.random.default_rng(7)
    for i in range(6):
        x = rng.normal(0.0, 0.5, size=(PROG_STAT_DIM,))
        ledger.add(
            EvidenceRecord(
                evidence_id=f"e{i}",
                task_id="t0",
                scope_id="s0",
                contract_version="v1",
                x=x,
                r=0,
                y=float(i % 2),
                sigma2=1.0,
            )
        )
    # Case A: parent has EXACTLY own_eids -> cavity is empty -> exact diffuse (0, tau_0)!
    own = frozenset({"e0", "e1", "e2"})
    mu0, lam0 = _cavity_prior_from_evidence_sets(ledger, own, [(own, frozenset({0, 2, 3}))], ALL_PROG_GROUPS, tau_0=1.0)
    assert np.allclose(mu0, 0.0)
    assert np.allclose(lam0, 1.0)

    # Case B: parent has own | sibling -> cavity is strictly sibling {e3, e4, e5}; only shared groups inherit prior!
    sib = frozenset({"e3", "e4", "e5"})
    mu1, lam1 = _cavity_prior_from_evidence_sets(
        ledger, own, [(own | sib, frozenset({2, 3}))], ALL_PROG_GROUPS, tau_0=1.0
    )
    # Private groups (0, 1, 4, 5) must stay strictly diffuse (mu=0, lam=1.0)
    pos = 0
    for g, gd in enumerate(PROG_STAT_GROUP_DIMS):
        sl = slice(pos, pos + gd)
        pos += gd
        if g not in (2, 3):
            assert np.allclose(mu1[sl], 0.0)
            assert np.allclose(lam1[sl], 1.0)
        else:
            assert np.any(np.abs(mu1[sl]) > 0.0)


def test_g2_1_t4_k2_exact_all_candidate_parity_and_nan_isolation() -> None:
    """ALDD-G2-1-T4: K2 matches ALDD to <= 1e-10 across ALL candidates and is immune to ALDD posterior NaN corruption."""
    adapter = FamilyAdapter("prog")
    off_ws, on_ws, budget = generate_stage3_native_prog_stream(200, "T4_NativeCompOOD", n_off=2, n_on=2)
    off_logs = collect_step1_offline_archive(adapter, off_ws, budget_per_step=16, corrupt_mode="none", seed=200)
    verify_step1_archive_contract(adapter, off_logs)

    res = run_g2_1_arm_stream(
        "ALDD_DAG_LCAComputeOnly",
        "Continual",
        adapter=adapter,
        off_logs=off_logs,
        on_worlds=on_ws,
        budget_per_step=budget,
        step_perm_seed=2001,
        verify_k2_parity=True,
        audit_c0_soundness=True,
    )
    assert res["k2_max_all_cand_prob_diff"] is not None
    assert math.isfinite(res["k2_max_all_cand_prob_diff"])
    assert res["k2_max_all_cand_prob_diff"] <= 1e-10
    assert res["k2_tape_replay_ms"] is not None and res["k2_tape_replay_ms"] > 0.0
    assert res["false_prunings"] == 0
    assert res["retention_violations"] == 0
    assert res["stale_posterior_refits"] == 0

    # Anti-cheat NaN isolation test: build learner + independent K2 on same ledger & events,
    # corrupt EVERY ALDD posterior to NaN, verify K2 still outputs finite exact predictions!
    lrn = NativeBernoulliALDDLearner(lca_compute_only=True, selective_strip=True, record_events=True)
    rng = np.random.default_rng(123)
    X_probe = rng.normal(0.0, 0.4, size=(12, PROG_STAT_DIM))
    k2 = NativeK2IndependentFlatReplay(lrn.ledger, rho_root=lrn.rho_root, tau_0=lrn.tau_0)
    for ev in lrn.events:
        k2.apply_event(ev)
    for i in range(4):
        x = rng.normal(0.0, 0.5, size=(PROG_STAT_DIM,))
        probs_a, per_exp_a, _ = lrn.predict_candidates(X_probe)
        probs_k, per_exp_k = k2.predict_candidates(X_probe)
        assert float(np.max(np.abs(probs_a - probs_k))) <= 1e-12
        rec = EvidenceRecord(
            evidence_id=f"iso_{i}",
            task_id="t",
            scope_id="s",
            contract_version="v1",
            x=x,
            r=0,
            y=float(i % 2),
            sigma2=1.0,
        )
        ev_b = len(lrn.events)
        p_exp = {bid: float(arr[0]) for bid, arr in per_exp_a.items()}
        lrn.observe_queried(rec, p_exp, is_offline=False)
        for ev in lrn.events[ev_b:]:
            k2.apply_event(ev, per_exp_prob={bid: float(per_exp_k[bid][0]) for bid in per_exp_k})

    # Corrupt ALDD posteriors to NaN!
    for post in lrn.posteriors.values():
        post.theta_map[:] = np.nan
        post.cov_laplace[:] = np.nan

    # K2 must remain 100% finite and uncorrupted!
    probs_k_after, _ = k2.predict_candidates(X_probe)
    assert np.all(np.isfinite(probs_k_after))
    assert np.all((probs_k_after > 0.0) & (probs_k_after < 1.0))


def test_g2_1_t5_reset_vs_continual_isolation() -> None:
    """ALDD-G2-1-T5: Reset clears online state between worlds; Continual persists paid R=0 evidence across worlds."""
    adapter = FamilyAdapter("prog")
    off_ws, on_ws, budget = generate_stage3_native_prog_stream(200, "T1_NativeRelated", n_off=2, n_on=2)
    off_logs = collect_step1_offline_archive(adapter, off_ws, budget_per_step=16, corrupt_mode="none", seed=201)

    res_reset = run_g2_1_arm_stream(
        "ALDD_DAG_LCAComputeOnly",
        "Reset",
        adapter=adapter,
        off_logs=off_logs,
        on_worlds=on_ws,
        budget_per_step=budget,
        step_perm_seed=777,
        verify_k2_parity=True,
        audit_c0_soundness=True,
    )
    res_cont = run_g2_1_arm_stream(
        "ALDD_DAG_LCAComputeOnly",
        "Continual",
        adapter=adapter,
        off_logs=off_logs,
        on_worlds=on_ws,
        budget_per_step=budget,
        step_perm_seed=777,
        verify_k2_parity=True,
        audit_c0_soundness=True,
    )
    assert res_reset["k2_max_all_cand_prob_diff"] <= 1e-10
    assert res_cont["k2_max_all_cand_prob_diff"] <= 1e-10
    assert res_reset["false_prunings"] == 0 and res_cont["false_prunings"] == 0
    assert res_reset["retention_violations"] == 0 and res_cont["retention_violations"] == 0
    assert res_reset["stale_posterior_refits"] == 0 and res_cont["stale_posterior_refits"] == 0
    assert res_reset["n_non_reused_steps"] > 0 and res_cont["n_non_reused_steps"] > 0


@pytest.fixture(scope="module")
def all_arms_dev_study():
    return run_g2_1_study(
        block_seeds=(200,),
        regimes=("T1_NativeRelated", "T4_NativeCompOOD"),
        arms=G2_1_TIMED_ARMS,
        n_off=2,
        n_on=2,
        allow_confirmation_seeds=False,
    )


def test_g2_1_t6_all_arms_dev_smoke_and_8_component_billing(all_arms_dev_study) -> None:
    """ALDD-G2-1-T6: Full development run with eight real billing components."""
    out = all_arms_dev_study
    assert out["is_confirmation_run"] is False
    saf = out["safety_summary"]
    assert saf["false_prunings"] == 0
    assert saf["retention_violations"] == 0
    assert saf["stale_posterior_refits"] == 0
    assert math.isfinite(saf["k2_max_all_cand_prob_diff"]) and saf["k2_max_all_cand_prob_diff"] <= 1e-10

    expected_cost_keys = {
        "public_ctx_and_incumbent_eval_ms",
        "abstract_interp_and_c0_screen_ms",
        "proof_check_ms",
        "feature_extract_ms",
        "model_fit_and_score_ms",
        "structure_discover_and_maint_ms",
        "candidate_gate_verif_ms",
        "total_end_to_end_wall_ms",
    }
    for reg in ("T1_NativeRelated", "T4_NativeCompOOD"):
        for mode in ("Reset", "Continual"):
            for arm in G2_1_TIMED_ARMS:
                rec = out["per_block_results"][0]["regimes"][reg][mode][arm]
                assert set(rec["costs_ms"].keys()) == expected_cost_keys
                assert rec["costs_ms"]["total_end_to_end_wall_ms"] > 0.0
                assert 0.0 <= rec["solve_at_B"] <= 1.0


def test_g2_1_t9_rejects_invalid_cohorts_before_generation(monkeypatch) -> None:
    monkeypatch.setattr(g2, "generate_stage3_native_prog_stream", lambda *a, **kw: pytest.fail("world generation"))
    cohort = tuple(range(6000, 6032))
    for seeds in ((), (200, 200), (6000,), cohort[:-1], cohort + (200,), cohort[:-1] + (6000,)):
        with pytest.raises(ValueError):
            run_g2_1_study(block_seeds=seeds, allow_confirmation_seeds=True)
    for changed in (
        {"arms": G2_1_TIMED_ARMS[:-1]}, {"regimes": tuple(reversed(g2.G2_1_ALL_REGIMES))},
        {"n_off": 5}, {"n_on": 5}, {"n_off": 6.0},
    ):
        with pytest.raises(ValueError):
            run_g2_1_study(block_seeds=cohort, allow_confirmation_seeds=True, **changed)


def test_g2_1_t9_all_cells_have_exhaustive_deduplicated_audits(all_arms_dev_study) -> None:
    out = all_arms_dev_study
    assert out["terminal_outcome"] == "DEV_NONCONFIRMATORY_ONLY"
    assert "exit_matrix_evaluation" not in out
    assert out["dev_diagnostic_exit_preview"]["terminal_outcome"] == "INVALID_OR_INCOMPLETE_INPUT"
    assert out["safety_summary"]["unauthorized_prunings"] == out["safety_summary"]["future_leakage"] == 0
    block = out["per_block_results"][0]
    audited = 0
    for regime in block["regimes"].values():
        for mode in ("Reset", "Continual"):
            for arm in G2_1_TIMED_ARMS:
                cell = regime[mode][arm]
                assert cell["audited_prunings"] > 0
                assert cell["false_prunings"] == 0
                audited += cell["audited_prunings"]
    assert 0 < block["unique_c0_gate_audits"] < audited


def test_g2_1_t9_records_unauthorized_false_prunings_and_both_leakage_sources(monkeypatch) -> None:
    # Share a world across the offline/online boundary and repeat a batch clock.
    _, worlds, _ = generate_stage3_native_prog_stream(200, "T1_NativeRelated", n_off=1, n_on=1)
    batch = worlds[0].batches[0]
    world = replace(worlds[0], batches=[batch, batch])
    monkeypatch.setattr(g2, "generate_stage3_native_prog_stream", lambda *a, **kw: ([world], [world], 0))
    monkeypatch.setattr(g2, "collect_step1_offline_archive", lambda *a, **kw: [])
    wrong_certificate_digests = set()

    def invalid_authorization(authority, scope_id, cver, action, *, state, batch, candidate_cert_ids):
        if g2.PROG_ACTIONS.index(action) % 2:
            for cert_id in candidate_cert_ids:
                verified, _ = authority.auth_store.is_hard_refuted(
                    scope_id, cver, action.digest, state=state, batch=batch, candidate_cert_ids=(cert_id,)
                )
                if not verified:
                    wrong_certificate_digests.add(action.digest)
                    return True, cert_id  # Issued for this scope but invalid for this candidate.
        return True, None

    monkeypatch.setattr(g2.NativeProgC0AuthorityAdapter, "is_hard_refuted", invalid_authorization)
    audited_gate_calls = []
    def passing_gate(state, batch, action):
        audited_gate_calls.append(action.digest)
        return SimpleNamespace(gate_passed=True)

    # No queries can be made at budget zero. Only the exhaustive post-timing audit sees these outcomes.
    monkeypatch.setattr(g2, "prog_evaluate_gate", passing_gate)
    out = run_g2_1_study(block_seeds=(200,), regimes=("T1_NativeRelated",),
                         arms=("NoLearn_C0_RandomOrder", "NoLearn_C0_OriginalOrder"), n_off=1, n_on=1)
    block = out["per_block_results"][0]
    assert block["unique_c0_gate_audits"] == len(audited_gate_calls) == len(set(audited_gate_calls)) > 0
    assert wrong_certificate_digests
    totals = out["safety_summary"]
    assert totals["future_leakage"] == 1 + 4  # One cross-stream overlap and one clock fault in each arm/mode.
    assert totals["false_prunings"] == totals["unauthorized_prunings"] == 8 * len(audited_gate_calls)
    for mode in ("Reset", "Continual"):
        for cell in block["regimes"]["T1_NativeRelated"][mode].values():
            assert cell["false_prunings"] == cell["unauthorized_prunings"] == cell["audited_prunings"] > 0


def test_g2_1_t9_reset_stale_counts_and_t10_c0_authority_isolation(monkeypatch) -> None:
    _, worlds, _ = generate_stage3_native_prog_stream(200, "T1_NativeRelated", n_off=1, n_on=3)
    worlds = [replace(w, batches=[replace(w.batches[0], contract_version=f"world-{i}")])
              for i, w in enumerate(worlds)]
    authorities = []
    original_authority = g2.NativeProgC0AuthorityAdapter

    def fresh_authority():
        authority = original_authority()
        authorities.append(authority)
        return authority

    original_build = g2._build_arm_state
    def counted_learner(*args, **kwargs):
        learner = original_build(*args, **kwargs)
        learner.stale_refits = 2
        return learner

    monkeypatch.setattr(g2, "NativeProgC0AuthorityAdapter", fresh_authority)
    monkeypatch.setattr(g2, "_build_arm_state", counted_learner)
    result = run_g2_1_arm_stream("ALDD_DAG_LCAComputeOnly", "Reset", adapter=FamilyAdapter("prog"),
                                 on_worlds=worlds, off_logs=(), budget_per_step=0, step_perm_seed=22)
    assert result["stale_posterior_refits"] == 2 * len(worlds)
    assert len(authorities) == len(worlds)
    assert all(not a.auth_store._revoked_versions for a in authorities)
    assert all({sig[0] for sig in a._scope_contexts.values()} == {f"world-{i}"}
               for i, a in enumerate(authorities))


def test_g2_1_t10_full_catalog_priority_survives_different_eligible_sets(monkeypatch) -> None:
    _, worlds, _ = generate_stage3_native_prog_stream(200, "T1_NativeRelated", n_off=1, n_on=1)
    world = replace(worlds[0], batches=worlds[0].batches[:1])
    catalog = g2.PROG_ACTIONS
    assert len(catalog) == 384
    seed = 134
    expected = [catalog[i] for i in np.random.default_rng(seed).permutation(384)]
    subsets = (set(catalog[:7]), set(catalog[2:12]))
    monkeypatch.setattr(g2.NativeProgC0AuthorityAdapter, "is_hard_refuted", lambda *a, **kw: (False, None))
    for subset in subsets:
        selected = []
        def failing_gate(state, batch, action):
            selected.append(action)
            return SimpleNamespace(gate_passed=False, verify_calls=1)
        monkeypatch.setattr(g2, "prog_is_eligible", lambda state, batch, a: a in subset)
        monkeypatch.setattr(g2, "prog_evaluate_gate", failing_gate)
        run_g2_1_arm_stream("NoLearn_C0_RandomOrder", "Continual", adapter=FamilyAdapter("prog"),
                            on_worlds=[world], off_logs=(), budget_per_step=12, step_perm_seed=seed)
        assert selected == [a for a in expected if a in subset]


def test_g2_1_t11_matched_representation_costs_fixed_denominator_and_manifest(all_arms_dev_study) -> None:
    out = all_arms_dev_study
    manifest = Path(g2.__file__).with_name("aldd_v2_g2_1_manifest.json")
    assert out["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(TypeError):
        g2.G2_1_MANIFEST["primary_candidate"] = "TAMPERED"
    with pytest.raises(TypeError):
        g2.G2_1_MANIFEST["pre_registered_confirmatory_decision_and_exit_matrix"]["close_independent_aldd_claim"]["best_primary_solve_diff_ucb_lt"] = -0.1
    primary = "ALDD_DAG_LCAComputeOnly"
    block = out["per_block_results"][0]
    k2_ms = aldd_ms = discovery_ms = 0.0
    for reg in block["regimes"].values():
        for mode in ("Reset", "Continual"):
            for arm, cell in reg[mode].items():
                total = cell["total_exogenous_steps"]
                reused = cell["reused_steps"]
                assert total == reused + cell["n_non_reused_steps"] > 0
                assert cell["reuse_rate"] == pytest.approx(reused / total)
                assert cell["J_all"] == pytest.approx((reused + cell["n_solved_steps"]) / total)
            cell = reg[mode][primary]
            assert cell["aldd_tape_replay_ms"] > 0.0 and cell["k2_tape_replay_ms"] > 0.0
            live_ms = cell["costs_ms"]["model_fit_and_score_ms"] + cell["costs_ms"]["structure_discover_and_maint_ms"]
            assert cell["aldd_discovery_plus_fit_over_k2_replay"] == pytest.approx(live_ms / cell["k2_tape_replay_ms"])
            if mode == "Continual":
                k2_ms += cell["k2_tape_replay_ms"]
                aldd_ms += cell["aldd_tape_replay_ms"]
                discovery_ms += live_ms
    assert out["per_block_k2_rep_cost_ratio"] == pytest.approx([aldd_ms / k2_ms])
    assert out["aldd_discovery_plus_fit_over_k2_replay"] == pytest.approx([discovery_ms / k2_ms])
    for arm in G2_1_TIMED_ARMS:
        for mode in ("Reset", "Continual"):
            macro = out["summary_by_arm"][arm]["macro_" + mode.lower()]
            for field in ("reused_steps", "total_exogenous_steps", "n_solved_steps"):
                assert macro[field] == sum(reg[mode][arm][field] for reg in block["regimes"].values())
            assert macro["reuse_rate"] == pytest.approx(macro["reused_steps"] / macro["total_exogenous_steps"])
            assert macro["J_all"] == pytest.approx((macro["reused_steps"] + macro["n_solved_steps"]) / macro["total_exogenous_steps"])


def _g2_1_matrix_inputs(n=16):
    primary = "ALDD_DAG_LCAComputeOnly"
    arms = (primary, *G2_1_PRIMARY_COMPARATORS)
    return {
        "per_block_macro_cont": {a: [0.75] * n for a in arms},
        "per_block_macro_reset": {a: [0.65] * n for a in arms},
        "per_block_cost_cont": {a: [100.0] * n for a in arms},
        "per_block_t3_cont": {a: [0.70] * n for a in (*arms, "Frozen_SignedPrior_plus_C0")},
        "per_block_k2_rep_cost_ratio": [0.60] * n,
        "safety_summary": {
            "false_prunings": 0, "unauthorized_prunings": 0, "future_leakage": 0,
            "retention_violations": 0, "stale_posterior_refits": 0, "k2_max_all_cand_prob_diff": 0.0,
        },
    }


def test_g2_1_t7_safety_and_block_inputs_fail_closed() -> None:
    n = 16
    args = _g2_1_matrix_inputs(n)
    primary = "ALDD_DAG_LCAComputeOnly"

    def invalid(**changes):
        result = evaluate_g2_1_exit_matrix(**{**args, **changes})
        assert (result["terminal_outcome"], result["safety_ok"]) == ("INVALID_OR_INCOMPLETE_INPUT", True)

    for omitted in args:
        result = evaluate_g2_1_exit_matrix(**{k: v for k, v in args.items() if k != omitted})
        expected = "STOP_SAFETY_FAILURE" if omitted == "safety_summary" else "INVALID_OR_INCOMPLETE_INPUT"
        assert result["terminal_outcome"] == expected

    for key in args["safety_summary"]:
        missing = args["safety_summary"].copy()
        del missing[key]
        bad_values = [None, True, -1, 1, float("inf"), float("nan")]
        if key != "k2_max_all_cand_prob_diff":
            bad_values.append(0.0)
        else:
            bad_values.extend([
                10 ** 400,
                np.nextafter(np.longdouble(0.0), np.longdouble(-1.0)),
                np.nextafter(np.longdouble(1e-10), np.longdouble(1.0)),
            ])
        for summary in [missing, *[{**missing, key: v} for v in bad_values]]:
            result = evaluate_g2_1_exit_matrix(**{**args, "safety_summary": summary,
                                                 "per_block_k2_rep_cost_ratio": []})
            assert (result["terminal_outcome"], result["safety_ok"]) == ("STOP_SAFETY_FAILURE", False), summary

    for n_invalid in (0, 1):
        assert evaluate_g2_1_exit_matrix(**_g2_1_matrix_inputs(n_invalid))["terminal_outcome"] == "INVALID_OR_INCOMPLETE_INPUT"
    invalid(confirmatory=True)
    # Standalone confirmatory call without full frozen cohort metadata must fail closed!
    assert evaluate_g2_1_exit_matrix(**_g2_1_matrix_inputs(32), confirmatory=True)["terminal_outcome"] == "INVALID_OR_INCOMPLETE_INPUT"
    # Duplicate or wrong seeds, duplicate arms, or unregistered arms must fail closed!
    assert evaluate_g2_1_exit_matrix(
        **_g2_1_matrix_inputs(32), confirmatory=True,
        block_seeds=(6000,) * 32, regimes=g2.G2_1_ALL_REGIMES, arms=G2_1_TIMED_ARMS,
        n_off=6, n_on=6, manifest_sha256=g2.G2_1_MANIFEST_SHA256,
    )["terminal_outcome"] == "INVALID_OR_INCOMPLETE_INPUT"
    for bad_arms in (
        (*G2_1_TIMED_ARMS, G2_1_TIMED_ARMS[0]),
        (*G2_1_TIMED_ARMS, "UnregisteredArm"),
    ):
        assert evaluate_g2_1_exit_matrix(
            **_g2_1_matrix_inputs(32), confirmatory=True,
            block_seeds=tuple(range(6000, 6032)), regimes=g2.G2_1_ALL_REGIMES, arms=bad_arms,
            n_off=6, n_on=6, manifest_sha256=g2.G2_1_MANIFEST_SHA256,
        )["terminal_outcome"] == "INVALID_OR_INCOMPLETE_INPUT"
    bad_track_args = _g2_1_matrix_inputs(32)
    bad_track_args["per_block_macro_cont"]["UnregisteredArm"] = [0.75] * 32
    assert evaluate_g2_1_exit_matrix(
        **bad_track_args, confirmatory=True,
        block_seeds=tuple(range(6000, 6032)), regimes=g2.G2_1_ALL_REGIMES, arms=G2_1_TIMED_ARMS,
        n_off=6, n_on=6, manifest_sha256=g2.G2_1_MANIFEST_SHA256,
    )["terminal_outcome"] == "INVALID_OR_INCOMPLETE_INPUT"
    # Exact frozen cohort metadata succeeds!
    assert evaluate_g2_1_exit_matrix(
        **_g2_1_matrix_inputs(32), confirmatory=True,
        block_seeds=tuple(range(6000, 6032)), regimes=g2.G2_1_ALL_REGIMES, arms=G2_1_TIMED_ARMS,
        n_off=6, n_on=6, manifest_sha256=g2.G2_1_MANIFEST_SHA256,
    )["terminal_outcome"] == "CLOSE_INDEPENDENT_ALDD_CLAIM"
    for key in ("per_block_macro_cont", "per_block_macro_reset", "per_block_cost_cont", "per_block_t3_cont"):
        track = args[key]
        invalid(**{key: None})
        for arm in track:
            invalid(**{key: {a: v for a, v in track.items() if a != arm}})
        for values in ([], [0.7] * (n - 1), [float("nan")] * n, [float("inf")] * n, ["0.5"] * n):
            invalid(**{key: {**track, primary: values}})
    invalid(per_block_cost_cont={**args["per_block_cost_cont"], primary: [0.0] * n})
    for bad_k2 in (None, [], [0.5], [0.0] * n, [-0.2] * n, [float("inf")] * n, [float("nan")] * n):
        invalid(per_block_k2_rep_cost_ratio=bad_k2)


def test_g2_1_t7_exit_matrix_qualification_and_exact_close() -> None:
    n = 16
    args = _g2_1_matrix_inputs(n)
    primary = "ALDD_DAG_LCAComputeOnly"

    def outcome():
        return evaluate_g2_1_exit_matrix(**args)["terminal_outcome"]

    # Equal solves and total cost meet the formal CLOSE rule.
    assert outcome() == "CLOSE_INDEPENDENT_ALDD_CLAIM"
    args["per_block_macro_cont"][primary] = [0.80] * n
    assert outcome() == "QUALIFIED_STATISTICAL_STRUCTURE"
    args["per_block_t3_cont"]["Frozen_SignedPrior_plus_C0"] = [0.72] * n
    assert outcome() == "INCONCLUSIVE_CLOSE_FIXED_BUDGET"

    args["per_block_cost_cont"][primary] = [65.0] * n
    args["per_block_macro_cont"][primary] = [0.748] * n
    assert outcome() == "INCONCLUSIVE_CLOSE_FIXED_BUDGET"  # T3 NI blocks the computational path too.
    args["per_block_t3_cont"]["Frozen_SignedPrior_plus_C0"] = [0.70] * n
    assert outcome() == "QUALIFIED_COMPUTATIONAL_STRUCTURE"
    args["per_block_k2_rep_cost_ratio"] = [0.80] * n
    assert outcome() == "INCONCLUSIVE_CLOSE_FIXED_BUDGET"  # K2 cost alone cannot close the claim.
    args["per_block_macro_cont"][primary] = [0.72] * n
    assert outcome() == "INCONCLUSIVE_CLOSE_FIXED_BUDGET"  # Even clear inferiority needs total cost LCB >= .80.
    args["per_block_cost_cont"][primary] = [80.0] * n
    assert outcome() == "CLOSE_INDEPENDENT_ALDD_CLAIM"

    # The best mean comparator has a wide CI. A lower-mean comparator's narrow CI would close in error.
    args["per_block_macro_cont"][primary] = [0.76] * n
    best = G2_1_PRIMARY_COMPARATORS[-1]
    args["per_block_macro_cont"][best] = [0.76 - 0.10, 0.76 + 0.10] * (n // 2)
    result = evaluate_g2_1_exit_matrix(**args)
    assert result["best_primary_comp"] == best
    assert result["terminal_outcome"] == "INCONCLUSIVE_CLOSE_FIXED_BUDGET"


def test_g2_1_t7_individual_comparator_holm_adjustment() -> None:
    from scipy.stats import t

    n = 8
    args = _g2_1_matrix_inputs(n)
    raw_ps = [0.4, 0.015, 0.020, 0.010]
    se = 0.08 / math.sqrt(n - 1)
    for comp, p in zip(G2_1_PRIMARY_COMPARATORS, raw_ps):
        mean_diff = t.isf(p / 2, df=n - 1) * se
        args["per_block_macro_cont"][comp] = [0.75 - mean_diff + dev for dev in [-0.08, 0.08] * (n // 2)]
    result = evaluate_g2_1_exit_matrix(**args)
    for comp, raw, adjusted in zip(G2_1_PRIMARY_COMPARATORS, raw_ps, [0.4, 0.045, 0.045, 0.040]):
        assert result["contrasts"][comp]["continual_solve_diff"]["p_two_sided"] == pytest.approx(raw)
        assert result["contrasts"][comp]["p_holm_4"] == pytest.approx(adjusted)


def test_g2_1_t12_batch_overlap_and_malformed_safety_aggregation(monkeypatch) -> None:
    """Batch-level offline/online overlap and malformed cell safety values must fail closed."""
    from dataclasses import replace

    orig_gen = g2.generate_stage3_native_prog_stream

    def gen_with_copied_batch(seed, reg, *, n_off=6, n_on=6):
        off_ws, on_ws, budget = orig_gen(seed, reg, n_off=n_off, n_on=n_on)
        # Copy ONE offline batch into an online world while keeping whole-world digests distinct!
        leaked_batches = (off_ws[0].batches[0],) + tuple(on_ws[0].batches[1:])
        on_ws = [replace(on_ws[0], batches=leaked_batches)] + list(on_ws[1:])
        return off_ws, on_ws, budget

    with monkeypatch.context() as mp:
        mp.setattr(g2, "generate_stage3_native_prog_stream", gen_with_copied_batch)
        out = run_g2_1_study(
            block_seeds=(200,),
            regimes=("T1_NativeRelated",),
            arms=("NoLearn_C0_RandomOrder",),
            n_off=1,
            n_on=1,
        )
        assert out["safety_summary"]["future_leakage"] >= 1
        assert out["dev_diagnostic_exit_preview"]["terminal_outcome"] == "STOP_SAFETY_FAILURE"

    # Malformed cell counters (bool False, negative int -1, negative k2 diff) must fail closed!
    orig_stream = g2.run_g2_1_arm_stream

    def bad_stream(*args, **kwargs):
        res = orig_stream(*args, **kwargs)
        if kwargs.get("audit_c0_soundness"):
            res["false_prunings"] = False
            res["unauthorized_prunings"] = -1
            if res.get("k2_max_all_cand_prob_diff") is not None:
                res["k2_max_all_cand_prob_diff"] = -0.1
        return res

    with monkeypatch.context() as mp:
        mp.setattr(g2, "run_g2_1_arm_stream", bad_stream)
        out2 = run_g2_1_study(
            block_seeds=(200,),
            regimes=("T1_NativeRelated",),
            arms=("ALDD_DAG_LCAComputeOnly",),
            n_off=1,
            n_on=1,
        )
        assert out2["safety_summary"]["false_prunings"] is None
        assert out2["safety_summary"]["unauthorized_prunings"] is None
        assert out2["safety_summary"]["k2_max_all_cand_prob_diff"] is None
        assert out2["dev_diagnostic_exit_preview"]["terminal_outcome"] == "STOP_SAFETY_FAILURE"

    # Cross-block offline/online copied batch must be caught across blocks (200 offline -> 201 online).
    saved_batch = {}

    def gen_cross_block_leak(seed, reg, *, n_off=6, n_on=6):
        off_ws, on_ws, budget = orig_gen(seed, reg, n_off=n_off, n_on=n_on)
        if seed == 200:
            saved_batch["b"] = off_ws[0].batches[0]
        elif seed == 201 and "b" in saved_batch:
            leaked = (saved_batch["b"],) + tuple(on_ws[0].batches[1:])
            on_ws = [replace(on_ws[0], batches=leaked)] + list(on_ws[1:])
        return off_ws, on_ws, budget

    with monkeypatch.context() as mp:
        mp.setattr(g2, "generate_stage3_native_prog_stream", gen_cross_block_leak)
        out_cb = run_g2_1_study(
            block_seeds=(200, 201),
            regimes=("T1_NativeRelated",),
            arms=("NoLearn_C0_RandomOrder",),
            n_off=1,
            n_on=1,
        )
        assert out_cb["safety_summary"]["future_leakage"] >= 1
        assert out_cb["dev_diagnostic_exit_preview"]["terminal_outcome"] == "STOP_SAFETY_FAILURE"

    # Missing audited fields and oversized integer parity must fail closed without KeyError/OverflowError.
    def missing_and_huge_stream(*args, **kwargs):
        res = orig_stream(*args, **kwargs)
        if kwargs.get("audit_c0_soundness"):
            res.pop("false_prunings", None)
            if "k2_max_all_cand_prob_diff" in res:
                res["k2_max_all_cand_prob_diff"] = 10 ** 400
        return res

    with monkeypatch.context() as mp:
        mp.setattr(g2, "run_g2_1_arm_stream", missing_and_huge_stream)
        out3 = run_g2_1_study(
            block_seeds=(200,),
            regimes=("T1_NativeRelated",),
            arms=("ALDD_DAG_LCAComputeOnly",),
            n_off=1,
            n_on=1,
        )
        assert out3["safety_summary"]["false_prunings"] is None
        assert out3["safety_summary"]["k2_max_all_cand_prob_diff"] is None
        assert out3["dev_diagnostic_exit_preview"]["terminal_outcome"] == "STOP_SAFETY_FAILURE"

    # Extended-precision longdouble out-of-bounds Bernoulli probabilities must be rejected with zero state mutation.
    from hegel_machine.cognition.aldd_v2_kernel import EvidenceRecord
    from hegel_machine.cognition.aldd_v2_native_prog_g2_1 import (
        NativeBernoulliALDDLearner, FlatBernoulliBankControl, PositiveIntentBankControl, PROG_STAT_DIM,
    )
    for bad_p in (
        np.nextafter(np.longdouble(0.0), np.longdouble(-1.0)),
        np.nextafter(np.longdouble(1.0), np.longdouble(2.0)),
    ):
        for ctrl in (NativeBernoulliALDDLearner(), FlatBernoulliBankControl("K7b"), PositiveIntentBankControl()):
            rec_ld = EvidenceRecord("ld_bad", "t", "s", "v1", np.zeros(PROG_STAT_DIM), 0, 1.0, 1.0)
            with pytest.raises(ValueError, match="Online expert probabilities"):
                if isinstance(ctrl, PositiveIntentBankControl):
                    ctrl._ingest_paid_rows((rec_ld,), {0: bad_p}, is_offline=False)
                else:
                    ctrl.observe_queried(rec_ld, {0: bad_p}, is_offline=False)
            assert len(ctrl.ledger) == 0

    # Extended-precision longdouble parity slightly above 1e-10 must fail closed even after study aggregation.
    def tiny_over_tol_stream(*args, **kwargs):
        res = orig_stream(*args, **kwargs)
        if kwargs.get("audit_c0_soundness") and res.get("k2_max_all_cand_prob_diff") is not None:
            res["k2_max_all_cand_prob_diff"] = np.nextafter(np.longdouble(1e-10), np.longdouble(1.0))
        return res

    with monkeypatch.context() as mp:
        mp.setattr(g2, "run_g2_1_arm_stream", tiny_over_tol_stream)
        out4 = run_g2_1_study(
            block_seeds=(200,),
            regimes=("T1_NativeRelated",),
            arms=("ALDD_DAG_LCAComputeOnly",),
            n_off=1,
            n_on=1,
        )
        assert out4["safety_summary"]["k2_max_all_cand_prob_diff"] > 1e-10
        assert out4["dev_diagnostic_exit_preview"]["terminal_outcome"] == "STOP_SAFETY_FAILURE"
