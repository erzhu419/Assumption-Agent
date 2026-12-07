"""Gate 0.5: Ten Mandatory Mathematical Invariant Tests (`ALDD-T1..T10`).

Verifies every frozen specification contract in `Hegel Machine/ALDD_V2_SPEC.md` §4:
  - ALDD-T1: Compositional abstraction mapping & poset monotonicity (F_low, F_high, width W)
  - ALDD-T2: Bidirectional envelope discipline (positive->F_high=1; negative->F_low=0 ONLY)
  - ALDD-T3: Exact Gaussian groupwise BF vs numerical Gauss-Hermite quadrature <= 1e-10
             + exact Selective-Sharing Pythagoras Risk Identity <= 1e-12
  - ALDD-T4: Birth-time mass conservation across M=100 node births (Root mass undiluted)
  - ALDD-T5: Causal prequential specialist regret bound + hard future-label leakage guard
  - ALDD-T6: Gaussian mixture covariance preserves between-component disagreement (+m vs -m)
  - ALDD-T7: Unique evidence_id deduplication -> exact 0.0 double-counting across graph
  - ALDD-T8: Representation parity vs FlatDynamicScopedBank (K2): max |p_struct - p_flat| <= 1e-10
  - ALDD-T9: Proof-carrying scope transport, MinimalLaminarCover exactness & O(h) updates,
             forbidden empirical promotion, and SoundnessViolationError halt
  - ALDD-T10: Exhaustive small-world 0 false certified prunings + exact 0.0 R=1 grad/Fisher
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from hegel_machine.cognition.aldd_v2_kernel import (
    ALDDGraph,
    BirthTimeSpecialistAggregator,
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
    exact_gaussian_group_bf,
    exact_predictive_group_bf,
    fit_deduplicated_gaussian_posterior,
    fit_full_joint_node_posterior,
    fit_shared_private_lca_posterior,
    gaussian_mixture_moments,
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
    k2.on_reparent(nA.node_id, nA.parents, refit=False)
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
        max_mean_diff = max(max_mean_diff, abs(mg - mk))
        max_nll_diff = max(max_nll_diff, abs(nll_g - nll_k))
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
    nB.posterior_mu[:] = np.nan
    mk_clean, vk_clean = k2.node_linear_predictive(nB.node_id, x_probe, obs_sigma2=sigma2)
    assert math.isfinite(mk_clean) and math.isfinite(vk_clean)
    # 2) Corrupting K2's own stored posterior MUST immediately yield NaN in K2 predictions!
    k2.entries[nB.birth_id]["mu"][:] = np.nan
    mk_corrupt, _ = k2.node_linear_predictive(nB.node_id, x_probe, obs_sigma2=sigma2)
    assert math.isnan(mk_corrupt)
