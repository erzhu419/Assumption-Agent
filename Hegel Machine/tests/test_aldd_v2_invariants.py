"""Regression tests for the ALDD finite reference kernel."""

from __future__ import annotations

import hmac
import math
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal, localcontext
from types import SimpleNamespace

import numpy as np
import pytest

from hegel_machine.cognition.aldd_v2_kernel import (
    ALDDGraph,
    BirthTimeSpecialistAggregator,
    CanonicalPredicate,
    EvidenceLedger,
    EvidenceRecord,
    FeasibilityEnvelope,
    FlatDynamicScopedBank,
    MinimalLaminarCover,
    ProofCarryingAuthStore,
    ProofCertificate,
    SemanticAbstraction,
    SoundnessViolationError,
    bernoulli_log_loss,
    brier_loss,
    evaluate_canonical_predicate,
    exact_gaussian_group_bf,
    exact_predictive_group_bf,
    fit_deduplicated_gaussian_posterior,
    fit_full_joint_node_posterior,
    fit_shared_private_lca_posterior,
    gaussian_mixture_moments,
    gaussian_mixture_nll,
    gaussian_nll,
    selective_sharing_risk_decomposition,
    sequential_group_strip_bf,
)


def test_aldd_t01_compositional_abstraction_and_envelope_monotonicity() -> None:
    """ALDD-T1: phi_u = pi_{v->u} o phi_v and F_low_u <= F_low_v <= F_high_v <= F_high_u."""
    group_dims = (1, 1, 1, 1)  # e.g., (paste, white, edible, milk)
    u_paste = SemanticAbstraction(frozenset({0}), group_dims)
    v_white_paste = SemanticAbstraction(frozenset({0, 1}), group_dims)
    w_ice_cream = SemanticAbstraction(frozenset({0, 1, 2, 3}), group_dims)

    # Full 16-element binary universe
    universe = np.array(
        [[(i >> b) & 1 for b in range(4)] for i in range(16)], dtype=np.float64
    )
    # True feasibility: paste==1 and (white==1 or milk==0)
    true_feas = [int(x[0] == 1 and (x[1] == 1 or x[3] == 0)) for x in universe]

    for x in universe:
        z_w = w_ice_cream.project(x)
        z_v = v_white_paste.project(x)
        z_u = u_paste.project(x)
        # Exact compositional morphisms
        assert np.array_equal(v_white_paste.compose_from_finer(w_ice_cream, z_w), z_v)
        assert np.array_equal(u_paste.compose_from_finer(v_white_paste, z_v), z_u)
        assert np.array_equal(u_paste.compose_from_finer(w_ice_cream, z_w), z_u)

        # Concretization nesting & bidirectional feasibility envelope monotonicity
        g_w = w_ice_cream.concretization_indices(z_w, universe)
        g_v = v_white_paste.concretization_indices(z_v, universe)
        g_u = u_paste.concretization_indices(z_u, universe)
        assert g_w <= g_v <= g_u

        e_w = FeasibilityEnvelope.exact_from_concretization(g_w, true_feas)
        e_v = FeasibilityEnvelope.exact_from_concretization(g_v, true_feas)
        e_u = FeasibilityEnvelope.exact_from_concretization(g_u, true_feas)
        assert e_u.f_low <= e_v.f_low <= e_w.f_low <= e_w.f_high <= e_v.f_high <= e_u.f_high
        assert e_w.width <= e_v.width <= e_u.width


def test_aldd_t02_bidirectional_envelope_discipline() -> None:
    """ALDD-T2: Single negative sets f_low=0 ONLY (never f_high=0); positive sets f_high=1."""
    env = FeasibilityEnvelope()
    assert env.status == "UNKNOWN" and env.width == 1

    # Single negative witness CANNOT authorize hard pruning!
    env.observe_negative_witness()
    assert env.f_low == 0 and env.f_high == 1 and env.status == "UNKNOWN"
    with pytest.raises(PermissionError):
        env.certify_refuted(has_formal_proof=False)

    # Positive witness proves non-emptiness (f_high=1) while keeping f_low=0
    env.observe_positive_witness()
    assert env.f_low == 0 and env.f_high == 1 and env.status == "UNKNOWN"

    # Cannot certify REFUTED after observing a verified positive!
    with pytest.raises(SoundnessViolationError):
        env.certify_refuted(has_formal_proof=True)

    # Fresh envelope certified REFUTED with formal proof halts if positive appears!
    env2 = FeasibilityEnvelope()
    env2.certify_refuted(has_formal_proof=True)
    assert env2.status == "REFUTED" and env2.width == 0
    with pytest.raises(SoundnessViolationError):
        env2.observe_positive_witness()


def test_aldd_t03_exact_gaussian_bf_quadrature_and_pythagoras_identity() -> None:
    """ALDD-T3: Analytical log BF matches Gauss-Hermite marginal integral to <= 1e-10."""
    # 1D exact Gauss-Hermite quadrature check across multiple shift scales
    nodes, weights = np.polynomial.hermite.hermgauss(128)
    m_s = np.array([1.25])
    V_s = np.array([[0.30]])
    V_t = np.array([[0.45]])
    Q_sh = np.array([[0.05]])
    Q_lo = np.array([[2.50]])

    for z_val in (-2.0, 0.5, 1.25, 3.8):
        z_t = np.array([z_val])
        res = exact_gaussian_group_bf(m_s, V_s, z_t, V_t, Q_sh, Q_lo, gamma=0.5)

        def _marginal_pdf_quad(q_var: float) -> float:
            # Integrate N(z_t | theta_t, V_t) * N(theta_t | m_s, V_s + q_var) d theta_t
            std_prior = math.sqrt(float(V_s[0, 0]) + q_var)
            v_obs = float(V_t[0, 0])
            thetas = m_s[0] + math.sqrt(2.0) * std_prior * nodes
            lik = np.exp(-0.5 * ((z_val - thetas) ** 2) / v_obs) / math.sqrt(2.0 * math.pi * v_obs)
            return float(np.sum(weights * lik) / math.sqrt(math.pi))

        p_sh = _marginal_pdf_quad(float(Q_sh[0, 0]))
        p_lo = _marginal_pdf_quad(float(Q_lo[0, 0]))
        quad_log_bf = math.log(p_lo / p_sh)
        assert abs(res.log_bf_local_over_share - quad_log_bf) <= 1e-10

    # 3D SPD matrix consistency check + 3-valued status check
    res_same = exact_gaussian_group_bf(
        np.zeros(2), 0.1 * np.eye(2), np.array([0.05, -0.05]), 0.1 * np.eye(2),
        np.zeros((2, 2)), 4.0 * np.eye(2), gamma=1.0
    )
    assert res_same.status == "SHARED_SUPPORTED"
    res_shift = exact_gaussian_group_bf(
        np.zeros(2), 0.1 * np.eye(2), np.array([3.5, -3.0]), 0.1 * np.eye(2),
        np.zeros((2, 2)), 4.0 * np.eye(2), gamma=1.0
    )
    assert res_shift.status == "PRIVATE_SUPPORTED"

    # Exact Selective-Sharing Pythagoras Identity check (Lemma 2)
    decomp = selective_sharing_risk_decomposition(
        A_g=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        C_g=[0.05, 0.05, 0.05, 0.05, 12.0, 20.0],
    )
    assert decomp["residual"] <= 1e-12
    assert decomp["gap_lhs"] > 0.5


def test_aldd_t04_birth_time_mass_conservation_and_root_invariance() -> None:
    """ALDD-T4: Registering M=100 new nodes (standard & role-reserved) preserves sum==1.0 and Root mass."""
    agg = BirthTimeSpecialistAggregator(rho_root=0.30, root_birth_time=0)
    assert agg.prior_mass[0] == pytest.approx(0.30, abs=1e-15)
    for k in range(1, 101):
        bid = agg.register_expert(birth_time=k)
        assert bid == k
        assert agg.prior_mass[0] == pytest.approx(0.30, abs=1e-15)
        assert abs(agg.total_initial_mass_check() - 1.0) <= 1e-14

    # Role-reserved immutable slots: spawning 50 LCAs NEVER dilutes Root OR specialized leaf #1!
    agg_r = BirthTimeSpecialistAggregator(
        rho_root=0.25, root_birth_time=0, role_budgets={"leaf": 0.65, "lca": 0.20, "live": 0.15}
    )
    for k in range(1, 51):
        agg_r.register_expert(birth_time=k, role="lca")
        assert abs(agg_r.total_initial_mass_check() - 1.0) <= 1e-14
    leaf1 = agg_r.register_expert(birth_time=51, role="leaf")
    assert agg_r.prior_mass[0] == pytest.approx(0.25, abs=1e-15)
    # Leaf #1 gets full (1-0.25)*0.65/(1*2) = 0.24375 regardless of 50 prior LCA births!
    assert agg_r.prior_mass[leaf1] == pytest.approx(0.75 * 0.65 / 2.0, abs=1e-15)
    assert abs(agg_r.total_initial_mass_check() - 1.0) <= 1e-14


def test_aldd_t05_causal_prequential_specialist_regret_and_no_future_leakage() -> None:
    """ALDD-T5: Exact future-only specialist regret bound & hard birth-time causal guard."""
    rng = np.random.default_rng(42)
    agg = BirthTimeSpecialistAggregator(rho_root=0.25, root_birth_time=0)

    # Birth-time causality check: querying unborn expert must raise!
    e1 = agg.register_expert(birth_time=20)
    e2 = agg.register_expert(birth_time=50)
    with pytest.raises(ValueError):
        agg.predict({0: 0.5, e1: 0.8}, t=10)

    T = 120
    for t in range(T):
        # Shifting binary stream: regime A (t<20), B (20<=t<50), C (t>=50)
        true_p = 0.2 if t < 20 else (0.85 if t < 50 else 0.15)
        y = float(rng.random() < true_p)
        preds = {0: 0.5}
        if t >= 20:
            preds[e1] = 0.85 if t < 50 else 0.70
        if t >= 50:
            preds[e2] = 0.15
        # Verify prediction is identical regardless of future y (y not passed to predict)
        p_before, _ = agg.predict(preds, t)
        p_used, _ = agg.update(preds, y, t, loss_fn=bernoulli_log_loss, eta=1.0)
        assert p_before == p_used

    # Verify exact regret inequality for EVERY expert (Root + both dynamically born experts)
    for bid in (0, e1, e2):
        reg = agg.active_regret(bid)
        bound = agg.theoretical_regret_bound(bid, eta=1.0)
        assert reg <= bound + 1e-10

    # Also verify Brier loss with eta=0.5 (1/2-exp-concave on [0,1])
    agg_b = BirthTimeSpecialistAggregator(rho_root=0.25, root_birth_time=0)
    eb = agg_b.register_expert(birth_time=10)
    for t in range(40):
        y = float(t % 3 == 0)
        preds = {0: 0.5}
        if t >= 10:
            preds[eb] = 0.9 if (t % 3 == 0) else 0.1
        agg_b.update(preds, y, t, loss_fn=brier_loss, eta=0.5)
    for bid in (0, eb):
        assert agg_b.active_regret(bid) <= agg_b.theoretical_regret_bound(bid, eta=0.5) + 1e-10

    # Also verify exact Gaussian density mixture NLL regret with eta=1.0!
    agg_g = BirthTimeSpecialistAggregator(rho_root=0.25, root_birth_time=0)
    eg = agg_g.register_expert(birth_time=10)
    for t in range(40):
        y = float(rng.normal(2.0 if t >= 10 else 0.0, 0.5))
        gpreds = {0: (0.0, 1.0)}
        if t >= 10:
            gpreds[eg] = (2.0, 0.35)
        agg_g.update_gaussian_mixture(gpreds, y, t, eta=1.0)
    for bid in (0, eg):
        assert agg_g.active_regret(bid) <= agg_g.theoretical_regret_bound(bid, eta=1.0) + 1e-10

    # Codex P0-04 exact Gaussian underflow counterexample: N(0, 0.001) vs N(1, 0.001) on (0, 0, 3)!
    agg_uf = BirthTimeSpecialistAggregator(rho_root=0.25, root_birth_time=0)
    e_uf = agg_uf.register_expert(birth_time=0)
    for t, y_val in enumerate((0.0, 0.0, 3.0)):
        agg_uf.update_gaussian_mixture({0: (0.0, 0.001), e_uf: (1.0, 0.001)}, y_val, t, eta=1.0)
    for bid in (0, e_uf):
        assert agg_uf.active_regret(bid) <= agg_uf.theoretical_regret_bound(bid, eta=1.0) + 1e-10

    # Codex P0-04 exact Bernoulli boundary-clipping counterexample: 15 positive steps with boundary preds!
    agg_bd = BirthTimeSpecialistAggregator(rho_root=0.25, root_birth_time=0)
    e_bd = agg_bd.register_expert(birth_time=0)
    for t in range(15):
        agg_bd.update({0: 1e-15, e_bd: 1.0}, 1.0, t, loss_fn=bernoulli_log_loss, eta=1.0)
    for bid in (0, e_bd):
        assert agg_bd.active_regret(bid) <= agg_bd.theoretical_regret_bound(bid, eta=1.0) + 1e-10

    # Codex P0-05 exact mixed R=1/R=0 causal clock & stale-t query rejection!
    g_clk = ALDDGraph((2,), topology="dag", tau_0=0.5, rho_root=0.25)
    r_ref = EvidenceRecord("clk_0", "t0", "S", "v1", np.array([1.0, 0.0]), r=1, y=0.0)
    r_unr = EvidenceRecord("clk_1", "t0", "S", "v1", np.array([0.0, 1.0]), r=0, y=1.0)
    g_clk.observe_and_update_causal(r_ref, t=0, mode="prob", loss_fn=bernoulli_log_loss, eta=1.0)
    assert g_clk.aggregator.current_step == 1
    assert g_clk.aggregator.total_agg_loss == 0.0
    # Re-querying past step t=0 MUST raise ValueError!
    with pytest.raises(ValueError):
        g_clk.predict_awake_mixture(np.array([1.0, 0.0]), t=0)
    # Next unrefuted row at t=1 MUST succeed cleanly!
    g_clk.observe_and_update_causal(r_unr, t=1, mode="prob", loss_fn=bernoulli_log_loss, eta=1.0)
    assert g_clk.aggregator.current_step == 2


def test_aldd_t06_gaussian_mixture_preserves_between_component_covariance() -> None:
    """ALDD-T6: Bimodal +m / -m mixture keeps full between-component variance m^2."""
    m = 5.0
    mu1 = np.array([m, 0.0])
    mu2 = np.array([-m, 0.0])
    cov1 = 0.1 * np.eye(2)
    cov2 = 0.1 * np.eye(2)
    mu_bar, sigma_bar = gaussian_mixture_moments([0.5, 0.5], [mu1, mu2], [cov1, cov2])

    assert np.allclose(mu_bar, np.zeros(2), atol=1e-12)
    # Exact variance along dim 0 must be 0.1 + 5^2 = 25.1 (NOT 0.1!)
    assert sigma_bar[0, 0] == pytest.approx(0.1 + m * m, abs=1e-12)
    assert sigma_bar[1, 1] == pytest.approx(0.1, abs=1e-12)


def test_aldd_t07_evidence_id_deduplication_zero_double_counting() -> None:
    """ALDD-T7: Duplicate evidence_ids across parent/sibling/LCA contribute exact 0.0 extra likelihood."""
    ledger = EvidenceLedger()
    rng = np.random.default_rng(7)
    d = 4
    eids = []
    for i in range(12):
        x = rng.normal(size=d)
        y = float(x @ np.array([1.0, -0.5, 0.25, 0.0]) + 0.1 * rng.normal())
        rec = EvidenceRecord(
            evidence_id=f"ev_{i}",
            task_id="t1",
            scope_id="A",
            contract_version="v1",
            x=x,
            r=0,
            y=y,
            sigma2=0.5,
        )
        ledger.add(rec)
        # Re-adding identical record must be idempotent
        ledger.add(rec)
        eids.append(rec.evidence_id)

    prior_mu = np.zeros(d)
    prior_prec = 0.5 * np.eye(d)
    mu_once, cov_once, prec_once, _, _ = fit_deduplicated_gaussian_posterior(
        ledger, eids, prior_mu, prior_prec
    )
    # Feed duplicated IDs 5x across overlapping ancestor/sibling pools
    mu_dup, cov_dup, prec_dup, _, _ = fit_deduplicated_gaussian_posterior(
        ledger, eids * 5, prior_mu, prior_prec
    )
    assert np.max(np.abs(mu_once - mu_dup)) == 0.0
    assert np.max(np.abs(cov_once - cov_dup)) == 0.0
    assert np.max(np.abs(prec_once - prec_dup)) == 0.0

    # Also verify ALDDGraph LCA pooling does NOT double-count shared evidence_ids!
    g = ALDDGraph((1, 1, 1, 1), topology="dag", tau_0=0.5, ledger=ledger)
    nA = g.add_specialized_node(
        scope_id="A", sharing_mask=frozenset({0, 1, 2, 3}), evidence_ids=eids[:8]
    )
    lca, nB = g.lift_strip_and_split(
        source_node_id=nA.node_id,
        stripped_groups=frozenset({2, 3}),
        new_scope_id="B",
        new_evidence_ids=eids[4:12],  # overlaps on eids[4:8]!
    )
    assert lca.evidence_ids == set(eids)
    # Surviving groups {0, 1} match exact deduplicated union posterior; stripped groups {2, 3} reset to diffuse!
    assert np.allclose(lca.posterior_mu[:2], mu_once[:2], atol=1e-12)
    assert np.allclose(lca.posterior_cov[:2, :2], cov_once[:2, :2], atol=1e-12)
    assert np.allclose(lca.posterior_mu[2:], 0.0, atol=1e-12)


def test_aldd_t08_representation_parity_tree_dag_vs_flat_bank() -> None:
    """ALDD-T8: ALDDGraph (DAG & Tree) and FlatDynamicScopedBank (K2) match to <= 1e-10."""
    rng = np.random.default_rng(123)
    for topo in ("dag", "tree"):
        ledger = EvidenceLedger()
        auth = ProofCarryingAuthStore()
        graph = ALDDGraph((1, 1, 1, 1), topology=topo, tau_0=0.5, rho_root=0.25, ledger=ledger, auth_store=auth)
        bank = FlatDynamicScopedBank((1, 1, 1, 1), tau_0=0.5, rho_root=0.25, ledger=ledger, auth_store=auth)
        bank.sync_entry_from_node(graph.nodes["u0_root"])

        # Seed source archive
        src_eids = []
        for i in range(10):
            x = rng.normal(size=4)
            y = float(1.0 / (1.0 + math.exp(-(x @ np.array([1.2, 1.0, -0.8, 0.6])))) > 0.5)
            eid = ledger.add(EvidenceRecord(f"{topo}_src_{i}", "src", "A", "v1", x, 0, y))
            src_eids.append(eid)

        nA = graph.add_specialized_node(
            scope_id="A", sharing_mask=frozenset({0, 1, 2, 3}), evidence_ids=src_eids, birth_time=0
        )
        bank.sync_entry_from_node(nA)

        max_diff = 0.0
        for t in range(30):
            if t == 15:
                # Dynamic birth of LCA + sibling child at t=15 (including cross-cutting strip!)
                lca, nB = graph.lift_strip_and_split(
                    source_node_id=nA.node_id,
                    stripped_groups=frozenset({1}),
                    new_scope_id="B",
                    new_evidence_ids=[],
                    birth_time=t,
                )
                bank.sync_entry_from_node(lca)
                bank.sync_entry_from_node(nB)

            x = rng.normal(size=4)
            y = float(rng.random() < 0.5)
            rec = EvidenceRecord(f"{topo}_on_{t}", "on", "B", "v1", x, 0, y)
            p_g, _ = graph.observe_and_update_causal(rec, t, mode="prob", loss_fn=bernoulli_log_loss, eta=1.0)
            p_f, _ = bank.predict_and_update_causal(x, y, 0, t, mode="prob", loss_fn=bernoulli_log_loss, eta=1.0)
            max_diff = max(max_diff, abs(p_g - p_f))

        assert max_diff <= 1e-10

        # Verify DAG preserves non-laminar {a,c} under {a,b} -> {a,b,c} stripping b!
        if topo == "dag":
            g2 = ALDDGraph((1, 1, 1), topology="dag")
            p_ab = g2.add_specialized_node(scope_id="AB", sharing_mask=frozenset({0, 1}), parent_id="u0_root")
            u_abc = g2.add_specialized_node(scope_id="ABC", sharing_mask=frozenset({0, 1, 2}), parent_id=p_ab.node_id)
            lca_ac, _ = g2.lift_strip_and_split(
                source_node_id=u_abc.node_id, stripped_groups=frozenset({1}), new_scope_id="AC_child"
            )
            assert lca_ac.sharing_mask == frozenset({0, 2})
            # Every edge in DAG strictly satisfies parent.mask < child.mask!
            for nid, node in g2.nodes.items():
                for pid in node.parents:
                    assert g2.nodes[pid].sharing_mask < node.sharing_mask


def test_aldd_t09_proof_carrying_scope_transport_laminar_cover_and_soundness_halt() -> None:
    """ALDD-T9: Formal coverage promotion ONLY, MinimalLaminarCover O(h), SoundnessViolationError."""
    auth = ProofCarryingAuthStore()
    rule_even_fail = lambda cand: (int(cand) % 2 == 0)

    cA = ProofCertificate("c_A", "r_even", frozenset({"A"}), "v1", rule_even_fail, "proof_A")
    cC = ProofCertificate("c_C", "r_even", frozenset({"C"}), "v1", rule_even_fail, "proof_C")
    auth.register(cA)
    auth.register(cC)

    # Empirical / uncovered promotion to {A, B, C} MUST be rejected!
    with pytest.raises(PermissionError):
        auth.promote_by_coverage("c_ABC", frozenset({"A", "B", "C"}), ["c_A", "c_C"], "v1")

    # Formal coverage promotion to {A, C} succeeds (non-adjacent union!)
    cAC = auth.promote_by_coverage("c_AC", frozenset({"A", "C"}), ["c_A", "c_C"], "v1")
    assert auth.is_hard_refuted("A", "v1", 4)[0] is True
    assert auth.is_hard_refuted("C", "v1", 4)[0] is True
    assert auth.is_hard_refuted("B", "v1", 4)[0] is False  # Never leaks to B!
    assert auth.is_hard_refuted("A", "v2", 4)[0] is False  # Contract version isolation!

    # Verified positive INSIDE certified scope A triggers immediate SoundnessViolationError halt!
    with pytest.raises(SoundnessViolationError):
        auth.verify_positive_soundness("A", "v1", 4)

    # Contract version revocation invalidates certificate cleanly
    auth.revoke_contract_version("v1")
    assert auth.is_hard_refuted("A", "v1", 4)[0] is False

    # MinimalLaminarCover exactness & O(h) maintenance check on 8-leaf binary tree (height=3)
    children_map = {
        "root": ("L", "R"),
        "L": ("LL", "LR"),
        "R": ("RL", "RR"),
        "LL": ("l0", "l1"),
        "LR": ("l2", "l3"),
        "RL": ("l4", "l5"),
        "RR": ("l6", "l7"),
    }
    cover = MinimalLaminarCover("root", children_map)
    for lf in ("l0", "l1", "l2", "l3", "l4"):
        ops = cover.certify_leaf(lf)
        assert ops <= 4  # O(h) = depth 3 + 1
    m_cov = cover.minimal_cover()
    assert m_cov == frozenset({"L", "l4"})  # Unique minimum-cardinality exact cover!
    # Verify exact disjoint leaf union
    covered_leaves = set().union(*(cover.leaf_descendants(u) for u in m_cov))
    assert covered_leaves == {"l0", "l1", "l2", "l3", "l4"}

    # Revoke l2 -> L breaks into LL and l3 in O(h)
    assert cover.revoke_leaf("l2") <= 4
    assert cover.minimal_cover() == frozenset({"LL", "l3", "l4"})


def test_aldd_t10_exhaustive_zero_false_pruning_and_exact_zero_r1_nullity() -> None:
    """ALDD-T10: Exhaustive 0 false certified prunings + exact 0.0 R=1 direct grad & Fisher."""
    ledger = EvidenceLedger()
    auth = ProofCarryingAuthStore()
    # Ground-truth world: 64 candidates x in {0..63}, feasible iff (x % 4 == 1) in scope S1
    # Certified sound rule for S1: (x % 2 == 0) => infeasible
    cert = ProofCertificate("c_s1", "even_infeas", frozenset({"S1"}), "v1", lambda x: (x % 2 == 0), "smt_proof")
    auth.register(cert)

    false_prunings = 0
    for cand in range(64):
        feasible = (cand % 4 == 1)
        refuted, _ = auth.is_hard_refuted("S1", "v1", cand)
        if refuted and feasible:
            false_prunings += 1
        x_vec = np.array([1.0, float(cand % 2), float((cand // 2) % 2), float(cand / 64.0)])
        ledger.add(
            EvidenceRecord(
                evidence_id=f"c_{cand}",
                task_id="exhaustive",
                scope_id="S1",
                contract_version="v1",
                x=x_vec,
                r=1 if refuted else 0,
                y=1.0 if feasible else 0.0,
            )
        )
    assert false_prunings == 0

    # Verify exact 0.0 direct main-likelihood grad & Fisher norm on R=1 rows, and exact
    # invariance of posterior when R=1 rows are added or removed!
    all_eids = [f"c_{i}" for i in range(64)]
    unref_eids = [f"c_{i}" for i in range(64) if (i % 2 != 0)]
    mu_all, cov_all, _, g_ref, f_ref = fit_deduplicated_gaussian_posterior(
        ledger, all_eids, np.zeros(4), 0.5 * np.eye(4)
    )
    mu_u, cov_u, _, _, _ = fit_deduplicated_gaussian_posterior(
        ledger, unref_eids, np.zeros(4), 0.5 * np.eye(4)
    )
    assert g_ref == 0.0
    assert f_ref == 0.0
    assert np.max(np.abs(mu_all - mu_u)) == 0.0
    assert np.max(np.abs(cov_all - cov_u)) == 0.0


def _independent_full_joint_gaussian_oracle(
    ledger: EvidenceLedger,
    node_eids: set[str],
    node_mask: frozenset[int],
    parent_specs: list[tuple[set[str], frozenset[int]]],
    group_dims: tuple[int, ...],
    tau_0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent reference solver building ONE explicit augmented linear-Gaussian system
    over (beta_target, {beta_priv(task_k, coord)}) where EVERY evidence_id appears ONCE.
    """
    d = sum(group_dims)
    slices = []
    off = 0
    for gd in group_dims:
        slices.append(slice(off, off + gd))
        off += gd

    anc_eids = set().union(*[pe for pe, _ in parent_specs]) - node_eids if parent_specs else set()
    anc_recs = [r for r in ledger.deduplicated_records(anc_eids) if r.r == 0]
    node_recs = [r for r in ledger.deduplicated_records(node_eids) if r.r == 0]

    # Allocate augmented parameter slots: 0..d-1 are beta_target; rest are (task_id, coord) privates
    priv_index: dict[tuple[str, int], int] = {}
    rec_shared: dict[str, set[int]] = {}
    for rec in anc_recs:
        sg: set[int] = set()
        for pe, pm in parent_specs:
            if rec.evidence_id in pe:
                sg.update(pm & node_mask)
        rec_shared[rec.evidence_id] = sg
        if not sg:
            continue
        for g, sl in enumerate(slices):
            if g not in sg:
                for c in range(sl.start, sl.stop):
                    if (rec.task_id, c) not in priv_index:
                        priv_index[(rec.task_id, c)] = d + len(priv_index)

    D = d + len(priv_index)
    prec = tau_0 * np.eye(D, dtype=np.float64)
    rhs = np.zeros(D, dtype=np.float64)

    for rec in anc_recs:
        sg = rec_shared[rec.evidence_id]
        if not sg:
            continue
        z = np.zeros(D, dtype=np.float64)
        for g, sl in enumerate(slices):
            if g in sg:
                z[sl] = rec.x[sl]
            else:
                for c in range(sl.start, sl.stop):
                    z[priv_index[(rec.task_id, c)]] = rec.x[c]
        inv_s2 = 1.0 / rec.sigma2
        prec += inv_s2 * np.outer(z, z)
        rhs += inv_s2 * rec.y * z

    for rec in node_recs:
        z = np.zeros(D, dtype=np.float64)
        z[:d] = rec.x
        inv_s2 = 1.0 / rec.sigma2
        prec += inv_s2 * np.outer(z, z)
        rhs += inv_s2 * rec.y * z

    prec = 0.5 * (prec + prec.T)
    cov_full = np.linalg.solve(prec, np.eye(D, dtype=np.float64))
    mu_full = cov_full @ rhs
    return mu_full[:d], cov_full[:d, :d]


def test_aldd_t11_full_joint_oracle_cavity_bf_and_dag_guards() -> None:
    """ALDD-T11: Exact <=1e-12 parity with full-joint linear-Gaussian oracle (including GPT-6 Pro
    3D counterexample & overlapping multi-parent DAG), DAG secondary-mask guard, and BF self-consistency!
    """
    # 1) Exact GPT-6 Pro & Codex 3D cross-group covariance counterexample!
    led3 = EvidenceLedger()
    e_src = led3.add(EvidenceRecord("pro_s", "task_s", "A", "v1", np.array([1.0, 1.0, 0.0]), 0, 1.0, sigma2=1.0))
    e_tgt = led3.add(EvidenceRecord("pro_t", "task_t", "B", "v1", np.array([1.0, 0.0, 0.0]), 0, 0.0, sigma2=1.0))
    g3 = ALDDGraph((1, 1, 1), topology="dag", tau_0=1.0, ledger=led3)
    n_src = g3.add_specialized_node(scope_id="A", sharing_mask=frozenset({0, 1, 2}), evidence_ids=[e_src])
    _, n_tgt = g3.lift_strip_and_split(
        source_node_id=n_src.node_id,
        stripped_groups=frozenset({2}),
        new_scope_id="B",
        new_evidence_ids=[e_tgt],
        shared_extra_var=0.0,
    )
    mu_exact = np.array([0.2, 0.4, 0.0])
    cov_exact = np.array([[0.4, -0.2, 0.0], [-0.2, 0.6, 0.0], [0.0, 0.0, 1.0]])
    assert np.max(np.abs(n_tgt.posterior_mu - mu_exact)) <= 1e-12
    assert np.max(np.abs(n_tgt.posterior_cov - cov_exact)) <= 1e-12

    # 2) Overlapping multi-parent DAG with correlated X, shared overlap records, opposing private nuisances, and R=1 row!
    rng = np.random.default_rng(2026)
    group_dims = (2, 2, 2)
    tau_0 = 0.25
    sigma2 = 0.2
    ledger = EvidenceLedger()
    beta_a = np.array([2.0, -1.5, 3.0, 3.0, -2.5, 2.5])
    beta_b = np.array([2.0, -1.5, -3.0, -3.0, 2.5, -2.5])
    beta_c = np.array([2.0, -1.5, 0.5, -0.5, 2.5, -2.5])
    eids_a, eids_b, eids_ov, eids_c = [], [], [], []
    # Correlated design matrix across groups!
    chol = np.linalg.cholesky(0.5 * np.eye(6) + 0.5 * np.ones((6, 6)))
    for i in range(10):
        xa = chol @ rng.normal(size=6)
        eids_a.append(ledger.add(EvidenceRecord(f"t11_a_{i}", "task_A", "A", "v1", xa, 0, float(xa @ beta_a + rng.normal(0.0, 0.2)), sigma2=sigma2)))
        xb = chol @ rng.normal(size=6)
        eids_b.append(ledger.add(EvidenceRecord(f"t11_b_{i}", "task_B", "B", "v1", xb, 0, float(xb @ beta_b + rng.normal(0.0, 0.2)), sigma2=sigma2)))
    for i in range(4):
        xo = chol @ rng.normal(size=6)
        eids_ov.append(ledger.add(EvidenceRecord(f"t11_ov_{i}", "task_OV", "OV", "v1", xo, 0, float(xo @ beta_c + rng.normal(0.0, 0.2)), sigma2=sigma2)))
    for i in range(6):
        xc = chol @ rng.normal(size=6)
        eids_c.append(ledger.add(EvidenceRecord(f"t11_c_{i}", "task_C", "C", "v1", xc, 0, float(xc @ beta_c + rng.normal(0.0, 0.2)), sigma2=sigma2)))
    r1_id = ledger.add(EvidenceRecord("t11_ref", "task_A", "A", "v1", np.ones(6), 1, 999.0, sigma2=sigma2))

    # Compare fit_full_joint_node_posterior directly against independent full-joint augmented oracle!
    p1_eids = set(eids_a) | set(eids_ov) | {r1_id}
    p2_eids = set(eids_b) | set(eids_ov)
    mu_fj, cov_fj, _, g_ref, f_ref = fit_full_joint_node_posterior(
        ledger, eids_c, frozenset({0, 1, 2}),
        [(p1_eids, frozenset({0})), (p2_eids, frozenset({2}))],
        group_dims, tau_0, shared_extra_var=0.0,
    )
    mu_ref, cov_ref = _independent_full_joint_gaussian_oracle(
        ledger, set(eids_c), frozenset({0, 1, 2}),
        [(p1_eids, frozenset({0})), (p2_eids, frozenset({2}))],
        group_dims, tau_0,
    )
    assert g_ref == 0.0 and f_ref == 0.0
    assert np.max(np.abs(mu_fj - mu_ref)) <= 1e-12
    assert np.max(np.abs(cov_fj - cov_ref)) <= 1e-12

    # 3) Verify DAG multi-parent docking matches oracle AND enforces secondary-mask guard & Tree rejection!
    g_dag = ALDDGraph(group_dims, topology="dag", tau_0=tau_0, ledger=ledger)
    nA = g_dag.add_specialized_node(scope_id="A", sharing_mask=frozenset({0, 1, 2}), evidence_ids=eids_a + eids_ov)
    nB = g_dag.add_specialized_node(scope_id="B", sharing_mask=frozenset({0, 1, 2}), evidence_ids=eids_b + eids_ov)
    _, nC = g_dag.lift_strip_and_split(
        source_node_id=nA.node_id,
        stripped_groups=frozenset({1, 2}),
        new_scope_id="C",
        new_evidence_ids=eids_c,
        shared_extra_var=0.0,
        secondary_parents=[(nB.node_id, frozenset({2}))],
    )
    assert len(nC.parents) == 2
    assert np.max(np.abs(nC.posterior_mu - mu_ref)) <= 1e-12
    assert np.max(np.abs(nC.posterior_cov - cov_ref)) <= 1e-12

    # Invalid DAG secondary mask outside anchor's sharing_mask MUST raise ValueError (Codex P1-8)!
    n_sub = g_dag.add_specialized_node(scope_id="SUB", sharing_mask=frozenset({0}), parent_id="u0_root", evidence_ids=eids_a[:2])
    with pytest.raises(ValueError):
        g_dag.lift_strip_and_split(
            source_node_id=nA.node_id,
            stripped_groups=frozenset({1, 2}),
            new_scope_id="BAD",
            new_evidence_ids=eids_c[:2],
            secondary_parents=[(n_sub.node_id, frozenset({2}))],
        )

    # Strict laminar Tree MUST reject multi-parent secondary docking!
    g_tree = ALDDGraph(group_dims, topology="tree", tau_0=tau_0, ledger=ledger)
    tA = g_tree.add_specialized_node(scope_id="A", sharing_mask=frozenset({0, 1, 2}), evidence_ids=eids_a)
    tB = g_tree.add_specialized_node(scope_id="B", sharing_mask=frozenset({0, 1, 2}), evidence_ids=eids_b)
    with pytest.raises(ValueError):
        g_tree.lift_strip_and_split(
            source_node_id=tA.node_id,
            stripped_groups=frozenset({1, 2}),
            new_scope_id="C",
            new_evidence_ids=eids_c,
            secondary_parents=[(tB.node_id, frozenset({2}))],
        )

    # 4) Backward-verified sequential_group_strip_bf stopping invariant (GPT-6 Pro G=3, n=3 stress check!):
    for s_bf in range(25):
        rb = np.random.default_rng(700 + s_bf)
        mu_s = rb.normal(0.0, 2.0, size=6)
        cov_s = 0.05 * np.eye(6)
        X_bf = rb.normal(0.0, 1.0, size=(3, 6))
        y_bf = rb.normal(0.0, 3.0, size=3)
        stripped_bf, bfs_bf, _ = sequential_group_strip_bf(
            mu_s, cov_s, {0, 1, 2}, (slice(0, 2), slice(2, 4), slice(4, 6)),
            X_bf, y_bf, tau_0=0.25, sigma2=0.25, gamma=0.75,
        )
        kept_bf = {0, 1, 2} - set(stripped_bf)
        for g_k in kept_bf:
            assert bfs_bf[g_k].log_bf_local_over_share <= 0.75 + 1e-12
            assert bfs_bf[g_k].status != "PRIVATE_SUPPORTED"


def test_aldd_t12_certificate_predicate_conflict_rejection() -> None:
    """ALDD-T12: Same rule_id bound to conflicting predicates (x==0 vs x==1) MUST be rejected."""
    auth = ProofCarryingAuthStore()
    c_a = ProofCertificate("ca", "r", frozenset({"A"}), "v1", lambda x: (x == 0), "proof_a")
    c_b = ProofCertificate("cb", "r", frozenset({"B"}), "v1", lambda x: (x == 1), "proof_b")
    auth.register(c_a)
    with pytest.raises(ValueError):
        auth.register(c_b)
    # Duplicate cert_id overwrite MUST also raise ValueError!
    with pytest.raises(ValueError):
        auth.register(ProofCertificate("ca", "r", frozenset({"A"}), "v1", lambda x: (x == 0), "dup"))
    # Explicit conflicting canonical_predicate_hash MUST raise ValueError!
    c_h1 = ProofCertificate("ch1", "r2", frozenset({"A"}), "v1", lambda x: (x == 0), "p1", canonical_predicate_hash="hash_v1")
    c_h2 = ProofCertificate("ch2", "r2", frozenset({"B"}), "v1", lambda x: (x == 0), "p2", canonical_predicate_hash="hash_v2")
    auth.register(c_h1)
    with pytest.raises(ValueError):
        auth.register(c_h2)


def test_aldd_t13_transitive_certificate_dependency_revocation() -> None:
    """ALDD-T13: Revoking ANY source cert immediately invalidates promoted & nested derived certs!"""
    auth = ProofCarryingAuthStore()
    pred = lambda x: (x == 0)
    c_a = ProofCertificate("ca", "eq0", frozenset({"A"}), "v1", pred, "pA", canonical_predicate_hash="eq0_v1")
    c_b = ProofCertificate("cb", "eq0", frozenset({"B"}), "v1", pred, "pB", canonical_predicate_hash="eq0_v1")
    c_c = ProofCertificate("cc", "eq0", frozenset({"C"}), "v1", pred, "pC", canonical_predicate_hash="eq0_v1")
    for c in (c_a, c_b, c_c):
        auth.register(c)
    c_ab = auth.promote_by_coverage("cab", frozenset({"A", "B"}), ["ca", "cb"], "v1")
    c_abc = auth.promote_by_coverage("cabc", frozenset({"A", "B", "C"}), ["cab", "cc"], "v1")
    assert c_ab.dependency_cert_ids == frozenset({"ca", "cb"})
    assert c_abc.dependency_cert_ids == frozenset({"cab", "cc"})
    assert auth.is_hard_refuted("B", "v1", 0)[0] is True

    # Revoke base certificate cb -> BOTH cab and nested cabc MUST immediately lose authority!
    auth.revoke_certificate("cb")
    assert auth.is_valid_cert(c_ab, "v1") is False
    assert auth.is_valid_cert(c_abc, "v1") is False
    assert auth.is_hard_refuted("B", "v1", 0)[0] is False
    # Unrevoked independent base certificates ca and cc remain valid on A and C!
    assert auth.is_hard_refuted("A", "v1", 0)[0] is True
    assert auth.is_hard_refuted("C", "v1", 0)[0] is True


def test_aldd_t14_contract_version_and_reparenting_scope_safety() -> None:
    """ALDD-T14: Version change & structural reparenting NEVER widen authorization scope."""
    auth = ProofCarryingAuthStore()
    pred = lambda x: (x == 0)
    auth.register(ProofCertificate("ca", "eq0", frozenset({"A"}), "v1", pred, "pA", canonical_predicate_hash="eq0"))
    auth.register(ProofCertificate("cb", "eq0", frozenset({"B"}), "v1", pred, "pB", canonical_predicate_hash="eq0"))
    c_ab = auth.promote_by_coverage("cab", frozenset({"A", "B"}), ["ca", "cb"], "v1")
    assert auth.is_hard_refuted("A", "v2", 0)[0] is False
    assert auth.is_hard_refuted("C", "v1", 0)[0] is False
    auth.revoke_contract_version("v1")
    assert auth.is_valid_cert(c_ab, "v1") is False
    assert auth.is_hard_refuted("A", "v1", 0)[0] is False

    # Reparenting in ALDDGraph never widens scope_ids on registered certificates!
    g = ALDDGraph((1, 1), topology="tree", auth_store=auth)
    nA = g.add_specialized_node(scope_id="A", sharing_mask=frozenset({0, 1}))
    nA.cert_ids.add("ca")
    lca, nB = g.lift_strip_and_split(source_node_id=nA.node_id, stripped_groups=frozenset({1}), new_scope_id="B")
    assert "ca" not in lca.cert_ids
    assert "ca" not in nB.cert_ids


def test_aldd_t15_evidence_ledger_full_content_identity() -> None:
    """ALDD-T15: Duplicate evidence_id with differing sigma2 or proof_witness MUST raise ValueError."""
    ledger = EvidenceLedger()
    r1 = EvidenceRecord("e1", "t1", "A", "v1", np.array([1.0, 2.0]), 0, 1.0, sigma2=0.5, proof_witness="w1")
    ledger.add(r1)
    # Identical record is idempotent
    ledger.add(EvidenceRecord("e1", "t1", "A", "v1", np.array([1.0, 2.0]), 0, 1.0, sigma2=0.5, proof_witness="w1"))
    # Different sigma2 MUST fail!
    with pytest.raises(ValueError):
        ledger.add(EvidenceRecord("e1", "t1", "A", "v1", np.array([1.0, 2.0]), 0, 1.0, sigma2=0.25, proof_witness="w1"))
    # Different proof_witness MUST fail!
    with pytest.raises(ValueError):
        ledger.add(EvidenceRecord("e1", "t1", "A", "v1", np.array([1.0, 2.0]), 0, 1.0, sigma2=0.5, proof_witness="w2"))


def test_aldd_t16_k2_independent_flat_replay_and_nan_proof() -> None:
    """ALDD-T16: Full-trajectory K2_IndependentFlatReplay matches ALDDGraph <= 1e-12 with ZERO
    parameter/prediction sharing, verified by bidirectional NaN-corruption isolation!
    """
    from hegel_machine.cognition.aldd_v2_kill_screen import _max_parity_difference

    rng = np.random.default_rng(31415)
    group_dims = (2, 2, 2)
    tau_0 = 0.25
    sigma2 = 0.25
    ledger = EvidenceLedger()
    auth = ProofCarryingAuthStore()

    graph = ALDDGraph(group_dims, topology="dag", tau_0=tau_0, rho_root=0.25, ledger=ledger, auth_store=auth)
    k2 = FlatDynamicScopedBank(group_dims, tau_0=tau_0, rho_root=0.25, ledger=ledger, auth_store=auth)

    beta_a = np.array([1.5, -1.0, 2.0, 1.0, -1.5, 0.5])
    beta_b = np.array([1.5, -1.0, -2.0, -1.0, 1.5, -0.5])
    eids_a = [
        ledger.add(EvidenceRecord(f"k2_a_{i}", "A", "A", "v1", x := rng.normal(size=6), 0, float(x @ beta_a + rng.normal(0.0, 0.5)), sigma2=sigma2))
        for i in range(12)
    ]
    eids_b = [
        ledger.add(EvidenceRecord(f"k2_b_{i}", "B", "B", "v1", x := rng.normal(size=6), 0, float(x @ beta_b + rng.normal(0.0, 0.5)), sigma2=sigma2))
        for i in range(10)
    ]

    nA = graph.add_specialized_node(scope_id="A", sharing_mask=frozenset({0, 1, 2}), evidence_ids=eids_a, birth_time=0)
    k2.on_node_birth(
        node_id=nA.node_id, birth_id=nA.birth_id, birth_time=nA.birth_time,
        scope_id=nA.scope_id, sharing_mask=nA.sharing_mask, parent_node_ids=nA.parents,
        evidence_ids=nA.evidence_ids, is_lca=False,
    )
    lca, nB = graph.lift_strip_and_split(
        source_node_id=nA.node_id, stripped_groups=frozenset({1, 2}),
        new_scope_id="B", new_evidence_ids=eids_b[:5], birth_time=5, shared_extra_var=0.02,
    )
    k2.on_node_birth(
        node_id=lca.node_id, birth_id=lca.birth_id, birth_time=lca.birth_time,
        scope_id=lca.scope_id, sharing_mask=lca.sharing_mask, parent_node_ids=lca.parents,
        evidence_ids=lca.evidence_ids, is_lca=True,
    )
    k2.on_reparent(nA.node_id, nA.parents, shared_extra_var=0.02)
    k2.on_node_birth(
        node_id=nB.node_id, birth_id=nB.birth_id, birth_time=nB.birth_time,
        scope_id=nB.scope_id, sharing_mask=nB.sharing_mask, parent_node_ids=nB.parents,
        evidence_ids=nB.evidence_ids, is_lca=False, shared_extra_var=0.02,
    )

    # Stream online Gaussian observations + dynamic evidence attachments to nB!
    max_mean_diff = 0.0
    max_nll_diff = 0.0
    for t in range(10):
        x = rng.normal(size=6)
        y = float(x @ beta_b + rng.normal(0.0, 0.5))
        awake_nids = [nid for nid, n in graph.nodes.items() if t >= n.birth_time]
        g_gauss = {graph.nodes[nid].birth_id: graph.node_linear_predictive(nid, x, obs_sigma2=sigma2) for nid in awake_nids}
        k_gauss = {k2.node_id_to_bid[nid]: k2.node_linear_predictive(nid, x, obs_sigma2=sigma2) for nid in awake_nids}
        mg, nll_g, _ = graph.aggregator.update_gaussian_mixture(g_gauss, y, t, eta=1.0)
        mk, nll_k, _ = k2.aggregator.update_gaussian_mixture(k_gauss, y, t, eta=1.0)
        max_mean_diff = _max_parity_difference(max_mean_diff, mg, mk)
        max_nll_diff = _max_parity_difference(max_nll_diff, nll_g, nll_k)
        if t >= 5 and (t - 5) < len(eids_b[5:]):
            new_eid = eids_b[5 + (t - 5)]
            nB.evidence_ids.add(new_eid)
            graph._refit_node(nB, prior_ancestor_ids=nB.parents, shared_extra_var=0.02)
            k2.on_evidence_attach(nB.node_id, [new_eid], shared_extra_var=0.02)

    assert max_mean_diff <= 1e-12
    assert max_nll_diff <= 1e-12
    assert k2.c_fit > 0 and k2.c_pred > 0

    # Bidirectional NaN-corruption proof:
    x_probe = rng.normal(size=6)
    # 1) Corrupting ALDDGraph posteriors MUST NOT affect K2!
    mg_clean, _ = graph.node_linear_predictive(nB.node_id, x_probe, obs_sigma2=sigma2)
    nB.posterior_mu[:] = np.nan
    mk_clean, vk_clean = k2.node_linear_predictive(nB.node_id, x_probe, obs_sigma2=sigma2)
    assert math.isfinite(mk_clean) and math.isfinite(vk_clean)
    # 2) Corrupting K2's own stored posterior MUST immediately yield NaN in K2 predictions!
    k2.entries[nB.birth_id]["mu"][:] = np.nan
    mk_corrupt, _ = k2.node_linear_predictive(nB.node_id, x_probe, obs_sigma2=sigma2)
    assert math.isnan(mk_corrupt)
    with pytest.raises(FloatingPointError):
        _max_parity_difference(max_mean_diff, mg_clean, mk_corrupt)
    with pytest.raises(FloatingPointError):
        k2.node_prob_predictive(nB.node_id, x_probe)


def test_aldd_t19_predicate_defaults_and_canonical_promotion() -> None:
    def positional(k):
        return lambda x, k=k: x == k

    def keyword(k):
        return lambda x, *, k=k: x == k

    for make_rule in (positional, keyword):
        store = ProofCarryingAuthStore()
        left = ProofCertificate("left", "r", frozenset({"A"}), "v1", make_rule(0), "pA")
        right = replace(left, cert_id="right", scope_ids=frozenset({"B"}), rule_fn=make_rule(1))
        assert left._predicate_fingerprint() != right._predicate_fingerprint()
        store.register(left)
        with pytest.raises(ValueError, match="Conflicting"):
            store.register(right)
        with pytest.raises(PermissionError):
            store.promote_by_coverage("both", frozenset({"A", "B"}), ["left", "right"], "v1")
        assert store.is_hard_refuted("B", "v1", 0) == (False, None)

    store = ProofCarryingAuthStore(require_canonical_predicate=True)
    pred = CanonicalPredicate("eq", (0,))

    def forbidden(candidate):
        raise AssertionError("Canonical certificates must never run a supplied callable.")

    left = ProofCertificate("left", "r", frozenset({"A"}), "v1", forbidden, "pA", predicate=pred)
    store.register(left)
    right = replace(left, cert_id="right", scope_ids=frozenset({"B"}), predicate=CanonicalPredicate("eq", (0,)))
    store.register(right)
    derived = store.promote_by_coverage("both", frozenset({"A", "B"}), ["left", "right"], "v1")
    assert store.is_hard_refuted("B", "v1", 0, candidate_cert_ids=[derived.cert_id]) == (True, "both")
    assert store.is_hard_refuted("B", "v1", 1) == (False, None)
    with pytest.raises(ValueError, match="Conflicting"):
        store.register(replace(left, cert_id="conflict", canonical_predicate_hash="other"))
    assert CanonicalPredicate("eq", (False,)).canonical_digest() != pred.canonical_digest()

    # Exercise the c0_v1 whitelist on both outcomes, including the three public bit views.
    predicates = (("neq", (2,)), ("in_set", (frozenset({1, 3}),)), ("mod_eq", (2, 1)),
                  ("lt", (2,)), ("le", (1,)), ("gt", (0,)), ("ge", (1,)))
    for op, args in predicates:
        assert evaluate_canonical_predicate(CanonicalPredicate(op, args), 1)
    left_bit = CanonicalPredicate("bit_eq", (1, 0))
    right_bit = CanonicalPredicate("bit_neq", (1, 1))
    never = CanonicalPredicate("always_false")
    either = CanonicalPredicate("or", (right_bit, never))
    logical = CanonicalPredicate("and", (left_bit, either, CanonicalPredicate("not", (never,))))
    for candidate in ([1, 0], np.array([1, 0]), {"sym": [1, 0]}, SimpleNamespace(sym=[1, 0])):
        assert evaluate_canonical_predicate(logical, candidate)
    assert not evaluate_canonical_predicate(logical, [0, 1])
    assert evaluate_canonical_predicate(CanonicalPredicate("always_true"), None)
    unsupported = CanonicalPredicate("always_false", checker_version="unimplemented")
    short_circuit = CanonicalPredicate("or", (CanonicalPredicate("always_true"), unsupported))
    with pytest.raises(ValueError, match="Unsupported"):
        store.register(replace(left, cert_id="unsupported", predicate=short_circuit))
    with pytest.raises(ValueError, match="Unsupported"):
        evaluate_canonical_predicate(short_circuit, 0)
    with pytest.raises(ValueError, match="versions differ"):
        store.register(replace(left, cert_id="mismatch", checker_version="other"))


def test_aldd_t20_mutable_authority_rejected_and_immutable_bindings_pinned(monkeypatch) -> None:
    store = ProofCarryingAuthStore()
    mutable = [{"key": 0}]
    def from_global(x):
        return x == _aldd_t20_global[0]

    monkeypatch.setitem(globals(), "_aldd_t20_global", [0])
    rules = (lambda x: x == mutable[0]["key"],
             lambda x, ks=(mutable,): x == ks[0][0]["key"],
             lambda x, *, ks={"key": 0}: x == ks["key"],
             from_global)
    for fn in rules:
        with pytest.raises((TypeError, ValueError)):
            store.register(ProofCertificate("bad", "r", frozenset({"A"}), "v1", fn, "p"))
    mutable[0]["key"] = 1
    assert store.is_hard_refuted("A", "v1", 1) == (False, None)

    for bad in (([1],), ({"x": 1},), ({1},), ((mutable,),), (lambda: 0,), (object(),),
                (float("nan"),), (float("inf"),)):
        with pytest.raises((TypeError, ValueError)):
            CanonicalPredicate("eq", bad)
    with pytest.raises(TypeError):
        CanonicalPredicate("eq", [1])

    # Rebinding an immutable global or cell after registration cannot change the frozen rule.
    k = 0
    monkeypatch.setitem(globals(), "_aldd_t20_scalar", 1)
    legacy = lambda x: x == k + _aldd_t20_scalar
    store.register(ProofCertificate("pinned", "pin", frozenset({"A"}), "v1", legacy, "p"))
    k = 2
    monkeypatch.setitem(globals(), "_aldd_t20_scalar", 3)
    assert store.is_hard_refuted("A", "v1", 1) == (True, "pinned")
    assert store.is_hard_refuted("A", "v1", 5) == (False, None)


def test_aldd_t21_native_verifier_gates_hard_pruning_and_token_replay() -> None:
    verifier_key = "test-only verifier key"
    native = ProofCarryingAuthStore(require_canonical_predicate=True, require_verified_token=True,
                                    trusted_proof_token=verifier_key)
    pred = CanonicalPredicate("native_c0_refuted_set", ("contract", "obligation", frozenset({"bad", 1, (0,)})),
                              contract_digest="contract")
    cert = ProofCertificate("proof", "rule", frozenset({"A"}), "v1", predicate=pred, proof_provenance="C0")
    with pytest.raises(PermissionError):
        native.register(replace(cert, predicate=None, rule_fn=lambda _: True))
    with pytest.raises(PermissionError):
        native.register(cert)
    with pytest.raises(PermissionError):
        native.register(replace(cert, trusted_proof_token="self-asserted"))
    assert native.is_hard_refuted("A", "v1", "bad") == (False, None)

    token = hmac.digest(verifier_key.encode(), cert.verifier_payload(), "sha256").hex()
    signed = replace(cert, trusted_proof_token=token)
    with pytest.raises(PermissionError):
        native.register(replace(signed, scope_ids=frozenset({"A", "B"})))
    with pytest.raises(PermissionError):
        native.register(replace(signed, predicate=CanonicalPredicate("always_true")))
    native.register(signed)
    assert native.is_hard_refuted("A", "v1", {"candidate_key": "bad"}) == (True, "proof")
    for field in ("contract_digest", "obligation_digest"):
        assert native.is_hard_refuted("A", "v1", {"candidate_key": "bad", field: "other"}) == (False, None)
    assert native.is_hard_refuted("A", "v1", "good") == (False, None)
    for key in (True, 1.0, (False,)):
        assert native.is_hard_refuted("A", "v1", key) == (False, None)
    for key in (1, (0,)):
        assert native.is_hard_refuted("A", "v1", key) == (True, "proof")
    assert native.is_hard_refuted("B", "v1", "bad") == (False, None)
    derived = native.promote_by_coverage("derived", cert.scope_ids, [cert.cert_id], "v1")
    assert derived.trusted_proof_token is None
    assert native.is_hard_refuted("A", "v1", "bad", candidate_cert_ids=["derived"]) == (True, "derived")
    native.revoke_certificate("proof")
    assert native.is_hard_refuted("A", "v1", "bad") == (False, None)


def test_aldd_t22_shifted_weights_long_bernoulli_and_extreme_gaussian() -> None:
    agg = BirthTimeSpecialistAggregator()
    expert = agg.register_expert(0)
    for t in range(10_000):
        p, _ = agg.update({0: 1.0, expert: 1.0}, 0.0, t)
        assert p == 1.0 - 1e-12
        if t + 1 in (108, 10_000):
            assert abs(agg.active_regret(0)) <= 1e-9 < math.log(4)
            assert abs(agg.active_regret(expert)) <= 1e-9

    # Shifted sleeping weights stay fixed. A later birth starts at log(prior).
    asleep_weight = agg.log_weight[expert]
    agg.update({0: 0.5}, 1.0, t=10_000)
    assert agg.log_weight[expert] == asleep_weight
    later = agg.register_expert(10_001)
    assert agg.log_weight[later] == math.log(agg.prior_mass[later])

    gaussian = BirthTimeSpecialistAggregator()
    other = gaussian.register_expert(0)
    gaussian.update_gaussian_mixture({0: (1e8, 0.5), other: (-1e8, 0.5)}, 0.0, 0)
    assert gaussian.active_regret(0) == 0.0
    gaussian.update_gaussian_mixture({0: (0.0, 0.5), other: (1.0, 0.5)}, 0.0, 1)
    # Both experts have equal first-round density. On round two the normalized
    # prior odds are 2:3 and the second expert's density ratio is exp(-1).
    reference = -math.log(0.4 + 0.6 * math.exp(-1.0))
    assert abs(gaussian.active_regret(0) - reference) <= 1e-9
    assert gaussian.active_regret(0) <= math.log(4)

    # Mixed registration orders must enforce one budget and preserve birth IDs on rejection.
    fixed = BirthTimeSpecialistAggregator()
    for _ in range(63):
        fixed.register_fixed_prior_expert(0, (1.0 - fixed.rho_root) / 63)
    assert fixed.total_initial_mass_check() == pytest.approx(1.0, abs=1e-15)
    assert fixed.unallocated_mass() == 0.0
    with pytest.raises(ValueError, match="budget"):
        fixed.register_expert(0)
    assert fixed.next_birth_id == 64
    mixed = BirthTimeSpecialistAggregator()
    mixed.register_expert(0)
    with pytest.raises(ValueError, match="budget"):
        mixed.register_fixed_prior_expert(0, 0.4)
    assert mixed.next_birth_id == 2


def test_aldd_t23_square_root_marginals_reparent_and_adjacent_lca_evidence() -> None:
    ledger = EvidenceLedger()
    sigma2, tau = 1e-12, 0.3
    source = ledger.add(EvidenceRecord("ab", "a", "A", "v1", np.ones(2), 0, 1.0, sigma2))
    shared = frozenset({0})
    full = frozenset({0, 1})
    parents = [({source}, shared)]
    mu, cov, _, _, _ = fit_full_joint_node_posterior(ledger, (), full, parents, (1, 1), tau)
    # y = beta_shared + xi_private + noise, with both prior variances 1/tau.
    mean = 1.0 / (2.0 + tau * sigma2)
    variance = (1.0 + tau * sigma2) / (tau * (2.0 + tau * sigma2))
    lca_mu, lca_cov, _, _ = fit_shared_private_lca_posterior(ledger, [source], shared, (1, 1), tau)
    for m, v in ((mu, cov), (lca_mu, lca_cov)):
        np.testing.assert_allclose(m, [mean, 0.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(v, np.diag([variance, 1 / tau]), rtol=0, atol=1e-12)
    own_mu, own_cov, _, _, _ = fit_deduplicated_gaussian_posterior(
        ledger, [source], np.zeros(2), tau * np.eye(2),
    )
    np.testing.assert_allclose(own_mu, [mean, mean], rtol=0, atol=1e-12)
    np.testing.assert_allclose(own_cov, (np.eye(2) - mean * np.ones((2, 2))) / tau, rtol=0, atol=1e-12)

    difference = ledger.add(EvidenceRecord("diff", "d", "D", "v1", np.array([1., -1.]), 0, 4.0))
    proper_mu, proper_cov, _, _, _ = fit_deduplicated_gaussian_posterior(
        ledger, [difference], np.ones(2), np.ones((2, 2)),
    )
    np.testing.assert_allclose(proper_mu, [3.0, -1.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(proper_cov, 0.5 * np.eye(2), rtol=0, atol=1e-12)

    target = ledger.add(EvidenceRecord("b", "b", "B", "v1", np.array([1., 0.]), 0, 2.0, 0.4))
    mu, cov, _, _, _ = fit_full_joint_node_posterior(
        ledger, [target], full, parents, (1, 1), tau, shared_extra_var=0.3,
    )
    updated_variance = 1.0 / (1.0 / (variance + 0.3) + 1.0 / 0.4)
    updated_mean = updated_variance * (mean / (variance + 0.3) + 2.0 / 0.4)
    np.testing.assert_allclose(mu, [updated_mean, 0.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(cov, np.diag([updated_variance, 1 / tau]), rtol=0, atol=1e-12)

    graph = ALDDGraph((1, 1), tau_0=tau, ledger=ledger)
    anchor = graph.add_specialized_node(scope_id="A", sharing_mask=full, evidence_ids=[source])
    old_mean = anchor.posterior_mu.copy()
    lca, _ = graph.lift_strip_and_split(
        source_node_id=anchor.node_id, stripped_groups=frozenset({1}),
        new_scope_id="B", new_evidence_ids=[target], shared_extra_var=0.02,
    )
    assert np.max(np.abs(anchor.posterior_mu - old_mean)) > 0.1
    # Both a new and a reused LCA supply new adjacent evidence to the anchor.
    for reused in (False, True):
        if reused:
            other = ledger.add(EvidenceRecord("c", "c", "C", "v1", np.array([1., 0.]), 0, -3.0))
            old_mean = anchor.posterior_mu.copy()
            again, _ = graph.lift_strip_and_split(
                source_node_id=anchor.node_id, stripped_groups=frozenset({1}),
                new_scope_id="C", new_evidence_ids=[other], shared_extra_var=0.05,
            )
            assert again is lca and np.max(np.abs(anchor.posterior_mu - old_mean)) > 0.1
        cached_mean, cached_cov = anchor.posterior_mu.copy(), anchor.posterior_cov.copy()
        graph._refit_node(anchor)
        np.testing.assert_allclose(cached_mean, anchor.posterior_mu, rtol=0, atol=1e-12)
        np.testing.assert_allclose(cached_cov, anchor.posterior_cov, rtol=0, atol=1e-12)

    # A nested LCA sees its own full rows and its immediate non-root parent's shared rows.
    nested = graph.add_specialized_node(
        scope_id="nested", sharing_mask=full, parent_id=lca.node_id,
        evidence_ids=[target], creation_reason="lca_nested",
    )
    expected_mu, expected_cov, _, _, _ = fit_full_joint_node_posterior(
        ledger, nested.evidence_ids, full, [(lca.evidence_ids, shared)], (1, 1), tau
    )
    isolated_mu, _, _, _ = fit_shared_private_lca_posterior(ledger, [target], full, (1, 1), tau)
    assert np.max(np.abs(isolated_mu - expected_mu)) > 0.1
    for kwargs in ({}, {"prior_ancestor_id": lca.node_id}, {"prior_ancestor_ids": nested.parents}):
        graph._refit_node(nested, **kwargs)
        np.testing.assert_array_equal(nested.posterior_mu, expected_mu)
        np.testing.assert_array_equal(nested.posterior_cov, expected_cov)


def test_aldd_t24_split_is_atomic_and_node_ids_are_unique() -> None:
    graph = ALDDGraph((1, 1))
    src = graph.add_specialized_node(
        node_id="u2_lca_1g", scope_id="A", sharing_mask=frozenset({0, 1}),
    )

    def snapshot():
        return (
            {nid: (frozenset(n.parents), frozenset(n.children)) for nid, n in graph.nodes.items()},
            dict(graph.birth_to_node), graph.aggregator.next_birth_id, graph.struct_ops,
        )

    before = snapshot()
    split = dict(source_node_id=src.node_id, stripped_groups={1}, new_scope_id="B")
    with pytest.raises(ValueError, match="secondary docking"):
        graph.lift_strip_and_split(**split, secondary_parents=[(src.node_id, {2})])
    assert snapshot() == before
    with pytest.raises(KeyError):
        graph.lift_strip_and_split(**split, secondary_parents=[("missing", {0})])
    assert snapshot() == before
    with pytest.raises(ValueError):
        graph.lift_strip_and_split(**split, birth_time=-1)
    assert snapshot() == before
    with pytest.raises(ValueError):
        graph.add_specialized_node(node_id=src.node_id, scope_id="X", sharing_mask={0})
    with pytest.raises(ValueError):
        graph.add_specialized_node(parent_id=src.node_id, scope_id="X", sharing_mask={0})
    with pytest.raises(KeyError):
        graph.add_specialized_node(parent_id="missing", scope_id="X", sharing_mask={0})
    assert snapshot() == before

    lca, child = graph.lift_strip_and_split(**split)
    assert lca.node_id == "u2_lca_1g_1" and graph.nodes[src.node_id] is src
    assert lca.children == {src.node_id, child.node_id}
    for node in graph.nodes.values():
        assert node.node_id not in node.parents | node.children

    # The next LCA fits the remaining budget, but its child does not.
    budget_graph = ALDDGraph((1, 1))
    anchor = budget_graph.add_specialized_node(scope_id="A", sharing_mask={0, 1})
    budget_graph.aggregator.register_fixed_prior_expert(0, 0.30)
    with pytest.raises(ValueError, match="budget"):
        budget_graph.lift_strip_and_split(
            source_node_id=anchor.node_id, stripped_groups={1}, new_scope_id="B"
        )
    assert list(budget_graph.nodes) == ["u0_root", anchor.node_id]
    assert anchor.parents == {"u0_root"} and anchor.version == 1
    assert budget_graph.aggregator.next_birth_id == 3


def test_aldd_t25_evidence_identity_and_finite_values() -> None:
    ledger = EvidenceLedger()
    rec = EvidenceRecord("e", "task", "scope", "v1", np.ones(1), 0, 1.0, sigma2=1e-16)
    ledger.add(rec)
    with pytest.raises(ValueError):
        rec.x.setflags(write=True)
    for conflict in (replace(rec, sigma2=1e-13), replace(rec, content_digest="other")):
        with pytest.raises(ValueError, match="duplicate evidence_id"):
            ledger.add(conflict)
    with pytest.raises(ValueError, match="duplicate evidence_id"):
        ledger.add(replace(rec, sigma2=rec.sigma2 * (1 + 1e-13)))
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            replace(rec, y=value)
        with pytest.raises(ValueError):
            replace(rec, x=np.array([value]))


def test_aldd_t31_bit_exact_ledger_identity_and_signed_zero() -> None:
    ledger = EvidenceLedger()
    rec = EvidenceRecord("tiny", "task", "scope", "v1", np.array([-0.0]), 0, 1e-13, 1e-26)
    ledger.add(rec)
    scaled = replace(rec, x=np.array([1e-13]))
    assert scaled.canonical_digest != rec.canonical_digest
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        ledger.add(scaled)
    assert ledger.get("tiny") is rec
    exposed = rec.x
    exposed.shape = (1, 1)
    exposed.dtype = np.uint64
    assert rec.x.shape == (1,) and rec.x.dtype == np.float64
    assert replace(rec).canonical_digest == rec.canonical_digest

    zero = replace(rec, evidence_id="zero", y=-0.0, content_digest="caller")
    same = replace(zero, x=np.array([0.0], dtype=">f8"), y=0.0)
    assert zero.canonical_digest == same.canonical_digest
    assert not np.signbit(zero.x[0]) and not np.signbit(zero.y)
    assert ledger.add(zero) == ledger.add(same)
    assert replace(zero, content_digest="other").canonical_digest == zero.canonical_digest
    for conflict in (
        replace(zero, content_digest="other"), replace(zero, x=zero.x.reshape(1, 1)),
        replace(zero, y=math.nextafter(0.0, 1.0)), replace(zero, proof_witness=""),
    ):
        with pytest.raises(ValueError, match="Conflicting duplicate"):
            ledger.add(conflict)


@pytest.mark.parametrize("representation", ["graph", "flat"])
def test_aldd_t32_atomic_online_scores_and_event_id_dedup(representation: str) -> None:
    graph = ALDDGraph((1,))
    child = graph.add_specialized_node(scope_id="A", sharing_mask={0})
    bank = FlatDynamicScopedBank((1,), ledger=graph.ledger, auth_store=graph.auth_store)
    bank.sync_entry_from_node(child)
    system = graph if representation == "graph" else bank
    rec = EvidenceRecord("online", "task", "A", "v1", np.ones(1), 0, 1.0)
    paid = replace(rec, evidence_id="paid", y=9.0)
    graph.ledger.add(paid)
    # Force a lazy refit during prediction and check that it too rolls back.
    child.evidence_ids.add("paid")
    bank.entries[child.birth_id]["evidence_ids"].add("paid")

    def snapshot():
        if representation == "graph":
            costs = (graph.struct_ops, graph.c_fit)
            fit = id(child.posterior_mu), child._fitted_dep_digest
        else:
            costs = (bank.flat_ops, bank.c_fit, bank.c_pred, bank.c_graph)
            entry = bank.entries[child.birth_id]
            fit = id(entry["mu"]), entry["_fitted_dep_digest"]
        return (deepcopy(vars(system.aggregator)), dict(system.ledger._records),
                set(system._observed_online_eids), costs, fit)

    def broken_loss(p, y):
        raise RuntimeError("loss callback failed")

    before = snapshot()
    with pytest.raises(RuntimeError, match="loss callback"):
        system.observe_and_update_causal(rec, 0, loss_fn=broken_loss)
    assert snapshot() == before
    for bad in (math.nan, math.inf):
        # Fail only on the last expert, after a valid aggregate and root loss.
        losses = iter((0.0, 0.0, bad))
        with pytest.raises(ValueError):
            system.observe_and_update_causal(rec, 0, loss_fn=lambda p, y: next(losses))
        assert snapshot() == before
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        system.observe_and_update_causal(replace(rec, evidence_id="paid"), 0)
    with pytest.raises(ValueError, match="Bernoulli"):
        system.observe_and_update_causal(replace(rec, y=1.01), 0)
    assert snapshot() == before

    system.observe_and_update_causal(rec, 0)
    after = snapshot()
    assert system.aggregator.current_step == 1 and system._observed_online_eids == {"online"}
    assert after[0]["log_weight"] != before[0]["log_weight"]
    with pytest.raises(ValueError, match="Duplicate online observation event"):
        system.observe_and_update_causal(replace(rec), 1)
    assert snapshot() == after
    # An archived record may be observed once online, including a refuted row.
    refuted = replace(paid, evidence_id="refuted", r=1)
    graph.ledger.add(refuted)
    system.observe_and_update_causal(refuted, 1)
    assert system.aggregator.log_weight == after[0]["log_weight"]
    with pytest.raises(ValueError, match="Duplicate online observation event"):
        system.observe_and_update_causal(refuted, 2)


def test_aldd_t26_rejected_observation_preserves_ledger_and_prediction() -> None:
    graph = ALDDGraph((1,))
    future = graph.add_specialized_node(scope_id="future", sharing_mask={0}, birth_time=1)
    rec = EvidenceRecord("future_label", "task", "scope", "v1", np.ones(1), 0, 100.0)
    before = graph.predict_awake_mixture(rec.x, 0)
    n = len(graph.ledger)
    for step, awake in ((1, None), (0, [future.node_id])):
        operations = graph.struct_ops
        with pytest.raises(ValueError):
            graph.observe_and_update_causal(rec, step, awake_node_ids=awake)
        assert graph.struct_ops == operations
        assert graph.aggregator.current_step == 0
        assert rec.evidence_id not in graph.ledger._records and len(graph.ledger) == n
        assert graph.predict_awake_mixture(rec.x, 0) == before


def test_aldd_t28_decimal_gaussian_relative_losses_and_mass() -> None:
    agg = BirthTimeSpecialistAggregator()
    other = agg.register_expert(0)
    for t, (a, b) in enumerate(((0., 1e8), (1e8, 0.), (0., 1e8))):
        agg.update_gaussian_mixture({0: (a, .5), other: (b, .5)}, 0., t)
        assert sum(map(math.exp, agg.log_weight.values())) == pytest.approx(.625, abs=1e-12, rel=0)
        expected = 0. if t == 1 else math.log(2.5)
        assert agg.active_regret(0) == pytest.approx(expected, abs=1e-12, rel=0)
        assert agg.active_regret(0) <= math.log(4)

    agg = BirthTimeSpecialistAggregator()
    other = agg.register_expert(0)
    true_regret = 0.
    for t in range(20):
        # Both variances are one. The exact log density ratio is 2*m*y.
        w0 = 1 / (1 + 1.5 * math.exp(-.2 * t))
        true_regret -= math.log(w0 + (1 - w0) * math.exp(-.2))
        _, _, weights = agg.update_gaussian_mixture({0: (1e8, 1.), other: (-1e8, 1.)}, 1e-9, t)
        assert weights[0] == pytest.approx(w0, abs=1e-12, rel=0)
        assert agg.active_regret(0) == pytest.approx(true_regret, abs=1e-12, rel=0)
    assert agg.awake_normalized_weights([0, other], 20)[0] > .97
    assert true_regret <= math.log(4)

    agg = BirthTimeSpecialistAggregator()
    other = agg.register_expert(0)
    agg.update_gaussian_mixture({0: (1e8, 1.), other: (2e8, 4.)}, 0., 0, eta=.5)
    gap = agg.active_regret(0) - agg.active_regret(other)
    assert gap == pytest.approx(math.log(2.), abs=1e-12, rel=0)
    assert agg.active_regret(0) == pytest.approx(-math.log(.4 + .6 / 2), abs=1e-12, rel=0)
    assert gaussian_nll(0., 1e-12, 0.) == pytest.approx(.5 * math.log(2 * math.pi * 1e-12), abs=1e-12)
    for y, mean, var, eta in ((math.nan, 0., 1., 1.), (0., math.inf, 1., 1.),
                              (0., 0., 0., 1.), (0., 0., -1., 1.), (0., 0., math.nan, 1.),
                              (0., 0., 1., math.inf), (0., 0., 1., 0.)):
        weights = dict(agg.log_weight)
        with pytest.raises(ValueError):
            agg.update_gaussian_mixture({0: (0., 1.), other: (mean, var)}, y, 1, eta=eta)
        assert agg.log_weight == weights and agg.current_step == 1
        if eta == 1.:
            with pytest.raises(ValueError):
                gaussian_nll(mean, var, y)
    capped = BirthTimeSpecialistAggregator()
    with pytest.raises(ValueError, match="budget"):
        capped.register_fixed_prior_expert(0, 1.0000000000001 - .25)
    capped.register_fixed_prior_expert(0, .75)
    with pytest.raises(ValueError, match="budget"):
        capped.register_fixed_prior_expert(0, math.ulp(0.))


@pytest.mark.parametrize("sigma2", (1e-10, 1e-12, 1e-20))
def test_aldd_t29_inconsistent_stiff_shared_posterior(sigma2: float) -> None:
    ledger = EvidenceLedger()
    eids = [ledger.add(EvidenceRecord(str(s), "A", "A", "v1", np.full(2, s), 0, 1., sigma2))
            for s in (1., 2.)]
    tau = .25
    # Likelihood measures z = beta_shared + xi_task with scalar Gram 1²+2².
    expected_mean = 3 / (10 + tau * sigma2)
    expected_var = (5 + tau * sigma2) / (tau * (10 + tau * sigma2))
    mu, cov, _, _ = fit_shared_private_lca_posterior(ledger, eids, frozenset({0}), (1, 1), tau)
    np.testing.assert_allclose(mu, [expected_mean, 0.], atol=1e-12, rtol=0)
    np.testing.assert_allclose(cov, np.diag([expected_var, 1/tau]), atol=1e-12, rtol=0)

    # Both coordinates are shared here. The tiny drift and the observed
    # eigenvalue must survive conditioning on a second conflicting measurement.
    target = ledger.add(EvidenceRecord("target", "B", "B", "v1", np.ones(2), 0, 2., sigma2))
    drift = 1e-25
    mu, cov, _, _, _ = fit_full_joint_node_posterior(
        ledger, [target], {0}, [([eids[0]], {0})], (2,), tau, shared_extra_var=drift)
    base_var = sigma2 / (1 + tau * sigma2 / 2)
    target_var = base_var + 2 * drift
    gain = target_var / (target_var + sigma2)
    sum_mean = (1 - gain) * base_var / sigma2 + gain * 2
    sum_var = (1 - gain) * target_var
    diff_var = 2 / tau + 2 * drift
    expected_cov = (sum_var + diff_var * np.array([[1., -1.], [-1., 1.]])) / 4
    np.testing.assert_allclose(mu, [sum_mean/2, sum_mean/2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(cov, expected_cov, atol=1e-12, rtol=0)


@pytest.mark.parametrize("sigma2", (1e-10, 1e-12, 1e-20))
def test_aldd_t33_coupled_triangular_qr(sigma2: float) -> None:
    d = 32
    b = np.eye(d) - 2 * np.diag(np.ones(d - 1), 1)
    x = np.vstack((b, b[:1]))
    y = np.append(b @ np.ones(d), 1.)
    ledger = EvidenceLedger()
    eids = [ledger.add(EvidenceRecord(str(i), "task", "A", "v1", row, 0, label, sigma2))
            for i, (row, label) in enumerate(zip(x, y))]
    mu, _, _, _, _ = fit_deduplicated_gaussian_posterior(ledger, eids, np.zeros(d), .25 * np.eye(d))

    # Independent 100-digit tridiagonal solve of (X'X + tau * sigma² I) m = X'y.
    gram = x.T @ x
    with localcontext() as ctx:
        ctx.prec = 100
        diag = [Decimal(v) + Decimal(".25") * Decimal.from_float(sigma2) for v in np.diag(gram)]
        off = [Decimal(v) for v in np.diag(gram, 1)]
        rhs = [Decimal(v) for v in x.T @ y]
        for i in range(1, d):
            factor = off[i - 1] / diag[i - 1]
            diag[i] -= factor * off[i - 1]
            rhs[i] -= factor * rhs[i - 1]
        rhs[-1] /= diag[-1]
        for i in reversed(range(d - 1)):
            rhs[i] = (rhs[i] - off[i] * rhs[i + 1]) / diag[i]
        np.testing.assert_allclose(mu, list(map(float, rhs)), rtol=0, atol=1e-10)


def test_aldd_t33_natural_parameter_cancellation_and_overflow() -> None:
    sigma2 = 1e-10
    for labels in ((1e200, 1., -1e200), (1e200, -1e200, 1.)):
        ledger = EvidenceLedger()
        eids = [ledger.add(EvidenceRecord(str(i), "task", "A", "v1", np.ones(2), 0, y, sigma2))
                for i, y in enumerate(labels)]
        mu, _, _, _, _ = fit_deduplicated_gaussian_posterior(ledger, eids, np.zeros(2), .25 * np.eye(2))
        np.testing.assert_allclose(mu, 1 / (6 + .25 * sigma2), rtol=0, atol=1e-12)

    # Well-conditioned design with large cancelling labels must also dispatch to high precision.
    x_well = np.array([[1., 1.], [1., 1.], [1., 1.], [1., -1.]])
    for labels in ((1e200, 1., -1e200, 0.), (1e200, -1e200, 1., 0.)):
        ledger = EvidenceLedger()
        eids = [ledger.add(EvidenceRecord(str(i), "task", "A", "v1", row, 0, y, sigma2))
                for i, (row, y) in enumerate(zip(x_well, labels))]
        mu, _, _, _, _ = fit_deduplicated_gaussian_posterior(ledger, eids, np.zeros(2), .25 * np.eye(2))
        np.testing.assert_allclose(mu, 1 / (6 + .25 * sigma2), rtol=0, atol=1e-12)

    # Componentwise cancellation when another coordinate remains huge must still dispatch to high precision.
    x_comp = np.array([[1., 0.], [1., 0.], [1., 0.], [0., 1.]])
    y_comp = (1e200, 1., -1e200, 1e200)
    ledger = EvidenceLedger()
    eids = [ledger.add(EvidenceRecord(str(i), "task", "A", "v1", row, 0, y, sigma2))
            for i, (row, y) in enumerate(zip(x_comp, y_comp))]
    mu, _, _, _, _ = fit_deduplicated_gaussian_posterior(ledger, eids, np.zeros(2), .25 * np.eye(2))
    assert mu[0] == pytest.approx(1 / (3 + .25 * sigma2), abs=1e-12, rel=0)

    # Triangular back-substitution cancellation must also dispatch to high precision.
    M = float(2 ** 100)
    x_tri = np.array([[1., 1.], [1., 0.], [0., 1.]])
    y_tri = (M, 1.0, 1.25 * M)
    ledger_tri = EvidenceLedger()
    eids_tri = [ledger_tri.add(EvidenceRecord(str(i), "task", "A", "v1", row, 0, y, 1.0))
                for i, (row, y) in enumerate(zip(x_tri, y_tri))]
    mu_tri, _, _, _, _ = fit_deduplicated_gaussian_posterior(ledger_tri, eids_tri, np.zeros(2), .25 * np.eye(2))
    assert mu_tri[0] == pytest.approx(0.5538461538461539, abs=1e-12, rel=0)

    # Large finite labels must succeed cleanly on the binary64 QR path without internal overflow fallback.
    ledger_big = EvidenceLedger()
    eids_big = [ledger_big.add(EvidenceRecord(str(i), "task", "A", "v1", row, 0, y, 1.0))
                for i, (row, y) in enumerate(zip(np.eye(2), (1e307, -8e306)))]
    import hegel_machine.cognition.aldd_v2_kernel as _ak
    orig_stiff = _ak._fit_stiff_gaussian
    stiff_calls = []
    def _track_stiff(*a, **kw):
        stiff_calls.append(True)
        return orig_stiff(*a, **kw)
    _ak._fit_stiff_gaussian = _track_stiff
    try:
        with np.errstate(over="raise", invalid="raise"):
            mu_big, _, _, _, _ = fit_deduplicated_gaussian_posterior(ledger_big, eids_big, np.zeros(2), .25 * np.eye(2))
    finally:
        _ak._fit_stiff_gaussian = orig_stiff
    assert not stiff_calls
    np.testing.assert_allclose(mu_big, [1e307 / 1.25, -8e306 / 1.25], rtol=1e-12, atol=0)

    assert gaussian_mixture_nll([.5, .5], [1e308, -1e308], [1., 1.], 0.) == math.inf
    assert gaussian_mixture_nll([.5, .5], [1e308, 0.], [1., 1.], 0.) == pytest.approx(
        gaussian_nll(0., 1., 0.) + math.log(2))
    agg = BirthTimeSpecialistAggregator()
    slot = agg.register_fixed_prior_expert(0, math.ulp(0.))
    assert agg.theoretical_regret_bound(slot, 1.) == -math.log(math.ulp(0.))


def test_aldd_t34_unicode_codepoints_and_forged_digest() -> None:
    ledger = EvidenceLedger()
    rec = EvidenceRecord("id", "task-\U0001f600", "A", "v1", np.ones(1), 0, 1.)
    ledger.add(rec)
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        ledger.add(replace(rec, task_id="task-\ud83d\ude00"))
    for field in ("scope_id", "contract_version", "proof_witness"):
        one = replace(rec, **{field: "\U0001f600"})
        two = replace(rec, **{field: "\ud83d\ude00"})
        assert one.canonical_digest != two.canonical_digest

    class ForgedRecord(EvidenceRecord):
        def __post_init__(self):
            object.__setattr__(self, "canonical_digest", rec.canonical_digest)

    for eid in (rec.evidence_id, "new"):
        forged = ForgedRecord(eid, "changed", "A", "v1", np.ones(1), 0, 1.)
        for check in (ledger.validate_can_add, ledger.add):
            with pytest.raises(ValueError, match="canonical_digest"):
                check(forged)
            with pytest.raises(TypeError):
                check(SimpleNamespace(**vars(forged)))
    getter_called = []

    class SubRecord(EvidenceRecord):
        @property
        def task_id(self):
            getter_called.append(True)
            return "side_effect"

    sub_inst = SubRecord.__new__(SubRecord)
    with pytest.raises(ValueError, match="exact EvidenceRecord"):
        ledger.add(sub_inst)

    class ClassImpostor:
        @property
        def __class__(self):
            getter_called.append("__class__")
            ledger.add(EvidenceRecord("impostor_side_effect", "t", "A", "v1", np.ones(1), 0, 1.0))
            return EvidenceRecord

    with pytest.raises(TypeError, match="EvidenceRecord"):
        ledger.add(ClassImpostor())
    graph = ALDDGraph((1,), ledger=ledger)
    bank = FlatDynamicScopedBank((1,), ledger=ledger, auth_store=graph.auth_store)
    for owner in (graph, bank):
        with pytest.raises(TypeError, match="EvidenceRecord"):
            owner.observe_and_update_causal(ClassImpostor(), 0)
    assert not getter_called
    assert len(ledger) == 1 and ledger.get("id") is rec


@pytest.mark.parametrize("representation", ("graph", "flat"))
@pytest.mark.parametrize("callback_loss", (0.0, math.nan))
def test_aldd_t35_reentrant_birth_rolls_back(representation: str, callback_loss: float) -> None:
    graph = ALDDGraph((1,))
    bank = FlatDynamicScopedBank((1,), ledger=graph.ledger, auth_store=graph.auth_store)
    system = graph if representation == "graph" else bank
    agg = system.aggregator
    rec = EvidenceRecord("step", "task", "scope", "v1", np.ones(1), 0, 1.)

    def birth_for(rep: str):
        if rep == "graph":
            graph.add_specialized_node(scope_id="new", sharing_mask=frozenset({0}))
        else:
            bank.on_node_birth(node_id="new", birth_id=1, birth_time=0, scope_id="new",
                               sharing_mask={0}, parent_node_ids={"u0_root"}, evidence_ids=())

    other_rep = "flat" if representation == "graph" else "graph"
    other_owner = bank if representation == "graph" else graph

    def snapshot():
        return (deepcopy(vars(graph.aggregator)), deepcopy(vars(bank.aggregator)),
                set(graph.nodes), dict(graph.birth_to_node),
                set(graph.nodes["u0_root"].children), graph._node_counter, graph.struct_ops, graph.c_fit,
                set(bank.entries), dict(bank.node_id_to_bid), bank.flat_ops, bank.c_graph, bank.c_fit, bank.c_pred,
                dict(system.ledger._records), system.ledger._observe_depth, system.ledger._observe_tainted,
                set(graph._observed_online_eids), set(bank._observed_online_eids),
                graph._in_observe, bank._in_observe,
                dict(k for k in vars(graph).items() if k[0].startswith("_observe")),
                dict(k for k in vars(bank).items() if k[0].startswith("_observe")))

    other_rec = EvidenceRecord("reentrant_other", "task", "scope", "v1", np.ones(1), 0, 0.)
    before = snapshot()
    for mutate in (
        lambda: birth_for(representation),
        lambda: birth_for(other_rep),
        lambda: agg.register_expert(0),
        lambda: other_owner.aggregator.register_expert(0),
        lambda: system.observe_and_update_causal(rec, 0),
        lambda: system.ledger.add(other_rec),
        lambda: other_owner.observe_and_update_causal(other_rec, 0),
    ):
        def loss(p, y):
            mutate()
            return callback_loss

        with pytest.raises(RuntimeError, match="Reentrant .* forbidden during observe_and_update_causal"):
            system.observe_and_update_causal(rec, 0, loss_fn=loss)
        assert snapshot() == before

        # Even if the callback catches the inner RuntimeError and returns 0.0 or NaN, commit must abort cleanly!
        for ret_val in (0.0, math.nan):
            def swallow_loss(p, y, _rv=ret_val, _m=mutate):
                try:
                    _m()
                except RuntimeError:
                    pass
                return _rv

            with pytest.raises((RuntimeError, ValueError)):
                system.observe_and_update_causal(rec, 0, loss_fn=swallow_loss)
            assert snapshot() == before
    system.observe_and_update_causal(rec, 0)
    assert system.ledger.get("step") is rec and system._observed_online_eids == {"step"}
    assert agg.current_step == agg._mutation_seq == 1 and agg.next_birth_id == 1

    # Deepcopy and pickle round trips must preserve shared-ledger sibling aggregator rollback!
    import pickle
    base_g = ALDDGraph((1,))
    base_b = FlatDynamicScopedBank((1,), ledger=base_g.ledger, auth_store=base_g.auth_store)
    for g_copy, b_copy in (
        deepcopy((base_g, base_b)),
        pickle.loads(pickle.dumps((base_g, base_b))),
    ):
        assert g_copy.ledger is b_copy.ledger
        act = g_copy if representation == "graph" else b_copy
        sib = b_copy if representation == "graph" else g_copy
        before_bytes = pickle.dumps((g_copy, b_copy))
        for sib_mut in (
            lambda: sib.aggregator.register_expert(0),
            lambda: sib.aggregator.register_fixed_prior_expert(0, 0.1),
            lambda: sib.aggregator.step_abstain_all(0),
            lambda: sib.aggregator.update({0: 0.5}, 1.0, 0),
        ):
            for ret_val in (0.0, math.nan):
                def _cb(p, y, _m=sib_mut, _rv=ret_val):
                    try:
                        _m()
                    except RuntimeError:
                        pass
                    return _rv

                with pytest.raises((RuntimeError, ValueError)):
                    act.observe_and_update_causal(rec, 0, loss_fn=_cb)
                assert pickle.dumps((g_copy, b_copy)) == before_bytes
                assert len(g_copy.ledger) == 0 and g_copy.aggregator.current_step == 0 and b_copy.aggregator.current_step == 0
