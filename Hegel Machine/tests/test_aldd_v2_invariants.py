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
    """ALDD-T4: Registering M=100 new nodes preserves sum==1.0 and NEVER dilutes Root mass."""
    agg = BirthTimeSpecialistAggregator(rho_root=0.30, root_birth_time=0)
    assert agg.prior_mass[0] == pytest.approx(0.30, abs=1e-15)
    for k in range(1, 101):
        bid = agg.register_expert(birth_time=k)
        assert bid == k
        assert agg.prior_mass[0] == pytest.approx(0.30, abs=1e-15)
        assert abs(agg.total_initial_mass_check() - 1.0) <= 1e-14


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
        bank = FlatDynamicScopedBank((1, 1, 1, 1), rho_root=0.25, ledger=ledger, auth_store=auth)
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


def test_aldd_t11_cavity_lca_exact_predictive_bf_and_dag_multiparent() -> None:
    """ALDD-T11: Exact Schur-complement LCA, cavity non-deletion, any-t predictive BF, and DAG multi-parent."""
    rng = np.random.default_rng(2026)
    group_dims = (2, 2, 2)
    tau_0 = 0.25
    sigma2 = 0.1
    ledger = EvidenceLedger()

    # Two tasks sharing group 0 (+2.0, -1.5) while having EXACT OPPOSITE private groups {1, 2}
    beta_a = np.array([2.0, -1.5, 3.0, 3.0, -2.5, 2.5])
    beta_b = np.array([2.0, -1.5, -3.0, -3.0, 2.5, -2.5])
    eids_a, eids_b = [], []
    for i in range(18):
        xa = rng.normal(0.0, 1.0, size=6)
        ya = float(xa @ beta_a + rng.normal(0.0, math.sqrt(sigma2)))
        eids_a.append(ledger.add(EvidenceRecord(f"t11_a_{i}", "task_A", "A", "v1", xa, 0, ya, sigma2=sigma2)))
        xb = rng.normal(0.0, 1.0, size=6)
        yb = float(xb @ beta_b + rng.normal(0.0, math.sqrt(sigma2)))
        eids_b.append(ledger.add(EvidenceRecord(f"t11_b_{i}", "task_B", "B", "v1", xb, 0, yb, sigma2=sigma2)))
    # Add an R=1 certified refuted row to verify 0.0 direct grad & Fisher inside LCA fit!
    r1_id = ledger.add(EvidenceRecord("t11_ref", "task_A", "A", "v1", np.ones(6), 1, 999.0, sigma2=sigma2))

    mu_lca, cov_lca, g_ref, f_ref = fit_shared_private_lca_posterior(
        ledger, eids_a + eids_b + [r1_id], frozenset({0}), group_dims, tau_0
    )
    assert g_ref == 0.0 and f_ref == 0.0
    # Shared group 0 must recover [2.0, -1.5] accurately despite opposite private groups {1, 2}!
    assert np.allclose(mu_lca[:2], np.array([2.0, -1.5]), atol=0.25)
    # Stripped groups {1, 2} stay strictly diffuse (0, tau_0^-1 I)!
    assert np.allclose(mu_lca[2:], 0.0, atol=1e-12)
    assert np.allclose(cov_lca[2:, 2:], (1.0 / tau_0) * np.eye(4), atol=1e-12)

    # Verify exact any-t predictive group BF top-down from diffuse Root at t=4 < d=6!
    xs_sub = np.vstack([ledger.get(eid).x for eid in eids_b[:4]])
    ys_sub = np.asarray([ledger.get(eid).y for eid in eids_b[:4]])
    mu_a, cov_a, _, _, _ = fit_deduplicated_gaussian_posterior(ledger, eids_a, np.zeros(6), tau_0 * np.eye(6))
    mu_g0 = np.zeros(6)
    cov_g0 = (1.0 / tau_0) * np.eye(6)
    mu_g0[:2] = mu_a[:2]
    cov_g0[:2, :2] = cov_a[:2, :2]
    mu_g1 = np.zeros(6)
    cov_g1 = (1.0 / tau_0) * np.eye(6)
    mu_g1[2:4] = mu_a[2:4]
    cov_g1[2:4, 2:4] = cov_a[2:4, 2:4]
    bf_sh = exact_predictive_group_bf(mu_g0, cov_g0, xs_sub, ys_sub, slice(0, 2), tau_0=tau_0, sigma2=sigma2)
    bf_pr = exact_predictive_group_bf(mu_g1, cov_g1, xs_sub, ys_sub, slice(2, 4), tau_0=tau_0, sigma2=sigma2)
    assert bf_pr.log_bf_local_over_share > bf_sh.log_bf_local_over_share
    stripped, _, _ = sequential_group_strip_bf(
        mu_a, cov_a, {0, 1, 2}, (slice(0, 2), slice(2, 4), slice(4, 6)),
        np.vstack([ledger.get(eid).x for eid in eids_b[:8]]),
        np.asarray([ledger.get(eid).y for eid in eids_b[:8]]),
        tau_0=tau_0, sigma2=sigma2, gamma=0.75,
    )
    assert stripped == frozenset({1, 2})

    # Verify DAG multi-parent secondary docking vs Tree strict single-parent enforcement + cavity retention!
    g_dag = ALDDGraph(group_dims, topology="dag", tau_0=tau_0, ledger=ledger)
    nA = g_dag.add_specialized_node(scope_id="A", sharing_mask=frozenset({0, 1, 2}), evidence_ids=eids_a)
    nB = g_dag.add_specialized_node(scope_id="B", sharing_mask=frozenset({0, 1, 2}), evidence_ids=eids_b)
    # Domain C shares group 0 with A and group 2 with B!
    beta_c = np.array([2.0, -1.5, 0.0, 0.0, 2.5, -2.5])
    eids_c = [
        ledger.add(EvidenceRecord(f"t11_c_{i}", "task_C", "C", "v1", x := rng.normal(size=6), 0, float(x @ beta_c + rng.normal(0.0, 0.2)), sigma2=sigma2))
        for i in range(6)
    ]
    _, nC = g_dag.lift_strip_and_split(
        source_node_id=nA.node_id,
        stripped_groups=frozenset({1, 2}),
        new_scope_id="C",
        new_evidence_ids=eids_c,
        secondary_parents=[(nB.node_id, frozenset({2}))],
    )
    assert len(nC.parents) == 2
    # Cavity prior must preserve nC's own data AND combine group 0 from A + group 2 from B!
    assert np.allclose(nC.posterior_mu[:2], np.array([2.0, -1.5]), atol=0.35)
    assert np.allclose(nC.posterior_mu[4:6], np.array([2.5, -2.5]), atol=0.35)

    # Strict laminar Tree MUST forbid multi-parent secondary docking!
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
