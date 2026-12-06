"""Gate 0 (G0-1..G0-8) & Gate 0.5 (W1..W6) Verification Suite for DPDT v2."""

from __future__ import annotations

import itertools
import math
import random
from typing import Dict, FrozenSet, List, Sequence, Tuple

from hegel_machine.cognition.certified_refutation_screen import CertifiedRefutationScreener
from hegel_machine.cognition.dpdt_v2_kernel import (
    EvidenceRecord,
    ExactConjunctionVersionSpace,
    ExecutableProbeGraph,
    FlatEquivalentEngine,
    HierarchicalCrossTaskSharingModel,
    Hypothesis,
    IntContractSoundProofProvider,
    IntContractSpec,
    IntProgramCandidate,
    JointCommitteeBelief,
    ProofPreservationFirewall,
    ScopedTransportGraph,
    TransportRelation,
    check_contract_transport_implication,
)


def _mk_rec(
    eid: str,
    scope: str,
    preds: Dict[str, bool | None],
    y: int,
    *,
    target: str = "candidate_exists_success",
    kind: str | None = None,
) -> EvidenceRecord:
    if kind is None:
        kind = "positive_execution_witness" if y == 1 else "exhaustive_candidate_failure"
    x_key = tuple(preds[k] for k in sorted(preds))
    return EvidenceRecord(
        evidence_id=eid,
        source_group_id=f"grp:{scope}",
        scope_key=scope,
        contract_digest=f"c:{scope}:v1",
        observation_digest=f"o:{scope}:v1",
        basis_version=1,
        learning_target=target,  # type: ignore[arg-type]
        evidence_kind=kind,  # type: ignore[arg-type]
        x_key=x_key,
        predicate_values=tuple(sorted(preds.items())),
        observed_result=y,
    )


# ---------------------------------------------------------------------------
# Gate 0: Mathematical & Architectural Invariants (G0-1 .. G0-8)
# ---------------------------------------------------------------------------

def test_g0_1_exact_joint_conjunction_version_space() -> None:
    """G0-1: Exhaustive brute-force identity S_t^{DPDT} == S_t^{exact}, G_t^{DPDT} == G_t^{exact}."""
    # 1. Explicit 6 Pro counterexample: (1,1) -> 1, (0,0) -> 0
    vs2 = ExactConjunctionVersionSpace(("a", "b"))
    vs2.observe(_mk_rec("e1", "s", {"a": True, "b": True}, 1))
    vs2.observe(_mk_rec("e2", "s", {"a": False, "b": False}, 0))
    assert vs2.contradiction_state == "OK"
    derived = vs2.derived_predicate_status()
    assert derived["locked"] == frozenset()
    assert derived["unpivoted"] == frozenset({"a", "b"})
    # Crucial: (0,0) MUST be excluded by G_t even though locked == empty!
    assert vs2.in_inner_core_S({"a": True, "b": True}) is True
    assert vs2.in_inner_core_S({"a": True, "b": False}) is False
    assert vs2.in_outer_envelope_G({"a": False, "b": False}) is False
    assert vs2.in_outer_envelope_G({"a": True, "b": False}) is True
    assert vs2.in_outer_envelope_G({"a": False, "b": True}) is True
    # Partial UNKNOWN observation check
    assert vs2.in_outer_envelope_G({"a": False, "b": None}) is None
    assert vs2.in_outer_envelope_G({"a": True, "b": None}) is True

    # 2. Exhaustive randomized check across d=4 (16 vertices, 16 conjunctions)
    preds = ("p0", "p1", "p2", "p3")
    all_x = [{p: bool(b) for p, b in zip(preds, bits)} for bits in itertools.product((0, 1), repeat=4)]
    all_R = [frozenset(p for p, b in zip(preds, bits) if b) for bits in itertools.product((0, 1), repeat=4)]
    rng = random.Random(20261207)

    for trial in range(40):
        true_R = rng.choice(all_R)
        vs = ExactConjunctionVersionSpace(preds)
        obs: List[Tuple[Dict[str, bool], int]] = []
        # Ensure at least one positive anchor plus random multibit negatives/positives
        pos_pool = [x for x in all_x if all(x[p] for p in true_R)]
        anchor = rng.choice(pos_pool)
        obs.append((anchor, 1))
        vs.observe(_mk_rec(f"t{trial}_0", "s", anchor, 1))
        for step in range(1, 7):
            x = rng.choice(all_x)
            y = 1 if all(x[p] for p in true_R) else 0
            obs.append((x, y))
            vs.observe(_mk_rec(f"t{trial}_{step}", "s", x, y))

        exact_vs = [
            R for R in all_R
            if all((1 if all(x[p] for p in R) else 0) == y for x, y in obs)
        ]
        assert set(vs.enumerate_version_space()) == set(exact_vs)
        for x in all_x:
            s_exact = all(all(x[p] for p in R) for R in exact_vs)
            g_exact = any(all(x[p] for p in R) for R in exact_vs)
            assert vs.in_inner_core_S(x) is s_exact
            assert vs.in_outer_envelope_G(x) is g_exact


def test_g0_2_label_quantifier_isolation() -> None:
    """G0-2: Single failed execution NEVER upgrades to all-theta candidate infeasibility."""
    vs = ExactConjunctionVersionSpace(("a", "b"))
    vs.observe(_mk_rec("p1", "s", {"a": True, "b": True}, 1))

    # Single failed execution at theta_0 for candidate_exists_success MUST be ignored for F=0!
    bad_neg = _mk_rec(
        "n_exec",
        "s",
        {"a": False, "b": True},
        0,
        target="candidate_exists_success",
        kind="negative_execution_witness",
    )
    assert not bad_neg.is_valid_candidate_feasibility_label()
    assert vs.observe(bad_neg) is False
    assert vs.negative_joint_clauses == []

    # Exhaustive candidate failure or checked universal refutation IS valid
    valid_neg = _mk_rec(
        "n_cert",
        "s",
        {"a": False, "b": True},
        0,
        target="candidate_exists_success",
        kind="checked_universal_refutation",
    )
    assert valid_neg.is_valid_candidate_feasibility_label()
    assert vs.observe(valid_neg) is True
    assert vs.derived_predicate_status()["locked"] == frozenset({"a"})


def test_g0_3_directional_transport_enforcement() -> None:
    """G0-3: Positive Transport and Negative Transport update & refute independently."""
    rel = TransportRelation(
        relation_id="rel_s_to_t",
        source_scope="s",
        target_scope="t",
        semantic_map_name="id",
        applicability_scope="all",
        transitive_dependencies=(("s", 1), ("t", 1)),
    )
    # (1, 1): supports positive ONLY, leaves negative UNVERIFIED
    eff = rel.observe_transport_pivot(y_source=1, y_target=1, witness_ref="w1")
    assert eff == {"positive": "supported", "negative": "unchanged"}
    assert rel.positive_transport_status == "EMPIRICALLY_SUPPORTED"
    assert rel.negative_transport_status == "UNVERIFIED"

    # (0, 1): refutes negative ONLY, leaves positive untouched!
    eff2 = rel.observe_transport_pivot(y_source=0, y_target=1, witness_ref="w2")
    assert eff2 == {"positive": "unchanged", "negative": "refuted"}
    assert rel.positive_transport_status == "EMPIRICALLY_SUPPORTED"
    assert rel.negative_transport_status == "REFUTED"

    # (1, 0): refutes positive!
    eff3 = rel.observe_transport_pivot(y_source=1, y_target=0, witness_ref="w3")
    assert eff3["positive"] == "refuted"
    assert rel.positive_transport_status == "REFUTED"


def test_g0_4_empty_version_space_and_proposed_guards() -> None:
    """G0-4: Contradiction triggers MODEL_INADEQUATE; proposed guards never auto-lock."""
    vs = ExactConjunctionVersionSpace(("raw_meat",))
    vs.observe(_mk_rec("arctic_ok", "s", {"raw_meat": True}, 1))
    vs.observe(_mk_rec("tropical_lethal", "s", {"raw_meat": True}, 0))
    assert vs.contradiction_state == "MODEL_INADEQUATE"
    assert vs.in_inner_core_S({"raw_meat": True}) is None
    assert vs.in_outer_envelope_G({"raw_meat": True}) is None

    prop = vs.propose_guard("no_tropical_parasite", "regime_ii_representation_pivot", "tropical_lethal")
    assert prop["locked"] is False
    assert prop["status"] == "PROPOSED_UNVALIDATED"
    assert vs.model_epoch == 2
    assert vs.derived_predicate_status()["locked"] == frozenset()


def test_g0_5_global_evidence_deduplication() -> None:
    """G0-5: Citing same evidence_id multiple times yields identical posterior to 1 observation."""
    hyps = [
        Hypothesis("h_a", "a", lambda x: 1 if x["a"] else 0),
        Hypothesis("h_b", "b", lambda x: 1 if x["b"] else 0),
        Hypothesis("h_ab", "a&b", lambda x: 1 if (x["a"] and x["b"]) else 0),
    ]
    b1 = JointCommitteeBelief(hyps, noise_eta=0.1)
    b5 = JointCommitteeBelief(hyps, noise_eta=0.1)

    rec = _mk_rec("shared_ev_001", "s", {"a": True, "b": False}, 1)
    b1.observe(rec)
    for _ in range(5):
        b5.observe(rec)

    for hid in b1.weights:
        assert math.isclose(b1.weights[hid], b5.weights[hid], abs_tol=1e-15)


def test_g0_6_and_g0_7_firewall_and_transitive_invalidation() -> None:
    """G0-6 & G0-7: Empirical stripping != verified discard; firewall preserves C0 under drift."""
    # G0-7a: 6 Pro counterexample y = a OR b -> stripping `a` must NEVER set verified_scale_discards!
    vs = ExactConjunctionVersionSpace(("a", "b"))
    vs.observe(_mk_rec("p1", "s", {"a": True, "b": True}, 1))
    vs.observe(_mk_rec("p2", "s", {"a": False, "b": True}, 1))
    assert "a" in vs.empirical_relaxations
    assert vs.verified_scale_discards == set()

    # G0-7b & G0-6: ProofPreservationFirewall backed by real CertifiedRefutationScreener
    screener = CertifiedRefutationScreener((IntContractSoundProofProvider(),))
    fw = ProofPreservationFirewall(screener)
    c_even_v1 = IntContractSpec("c_even", "v1", input_domain=(0, 1, 2), require_even=True)
    odd_cand = IntProgramCandidate("odd_2x_plus_1", coeff_a=2, offset_b=1, theta_min=0, theta_max=0)
    even_cand = IntProgramCandidate("even_2x", coeff_a=2, offset_b=0, theta_min=0, theta_max=0)

    # Sound refutation succeeds on truly odd candidate
    ok, judg, _ = fw.authorize_certified_skip(
        state=None,
        contract=c_even_v1,
        candidate=odd_cand,
        candidate_digest=odd_cand.cand_id,
        contract_version="v1",
        parameter_domain_digest="th:[0,0]",
        transitive_dep_ids=("upstream_scope_A",),
    )
    assert ok is True and judg is not None
    assert fw.is_judgment_still_valid(judg, current_contract_digest="v1") is True

    # Valid candidate is NEVER certified-skipped (0 false exclusions!)
    ok_valid, judg_valid, _ = fw.authorize_certified_skip(
        state=None,
        contract=c_even_v1,
        candidate=even_cand,
        candidate_digest=even_cand.cand_id,
        contract_version="v1",
        parameter_domain_digest="th:[0,0]",
        transitive_dep_ids=("upstream_scope_A",),
    )
    assert ok_valid is False and judg_valid is None

    # Transitive dependency bump immediately invalidates issued CertifiedJudgment (G0-6)!
    fw.bump_dependency("upstream_scope_A")
    assert fw.is_judgment_still_valid(judg, current_contract_digest="v1") is False

    # Non-starving exploration under extreme spike prior (p_z = 0.999)
    spike_model = HierarchicalCrossTaskSharingModel(
        ("well",),
        ("home_well", "clear"),
        p_share=0.0,
        p_z=0.999,
        p_u=0.999,
        enable_sharing=False,
    )
    spike_model.observe(_mk_rec("home_ok", "well", {"home_well": True, "clear": True}, 1))
    use_dom = {
        "well": [
            ({"home_well": True, "clear": True}, 0.5),
            ({"home_well": False, "clear": True}, 0.5),
        ]
    }
    probe = spike_model.select_probe_3mode(
        "well",
        [
            (("other_well",), {"home_well": False, "clear": True}, 1.0),
        ],
        scope_weights={"well": 1.0},
        use_domains=use_dom,
        certified_refuted_keys=set(),
        mode="utility",
        force_challenge=True,
    )
    # Even though q(other_well) = 0.001 << delta=0.05, probe MUST NOT be starved!
    assert probe is not None
    assert probe.probe_key == ("other_well",)
    assert probe.mode == "challenge"


def test_g0_8_tree_vs_flat_equivalent_replay_identity() -> None:
    """G0-8: Tree (ScopedTransportGraph) and FlatEquivalentEngine match bit-for-bit on replay."""
    scopes = ("A", "B", "C", "D")
    shared = ("s0", "s1", "s2")
    priv = ("p0",)
    tree = ScopedTransportGraph(scopes, shared, priv, p_share=0.85, enable_sharing=True)
    flat = FlatEquivalentEngine(scopes, shared, priv, p_share=0.85, enable_sharing=True)

    all_preds = shared + priv
    all_x = [{p: bool(b) for p, b in zip(all_preds, bits)} for bits in itertools.product((0, 1), repeat=4)]
    use_domains = {s: [(x, 1.0 / len(all_x)) for x in all_x] for s in scopes}
    weights = {s: 0.25 for s in scopes}
    candidates = [(tuple(x[p] for p in all_preds), x, 1.0) for x in all_x]

    stream = [
        _mk_rec("ev1", "A", {"s0": True, "s1": True, "s2": True, "p0": True}, 1),
        _mk_rec("ev2", "A", {"s0": True, "s1": False, "s2": True, "p0": True}, 1),
        _mk_rec("ev3", "A", {"s0": False, "s1": True, "s2": True, "p0": True}, 0),
        _mk_rec("ev4", "B", {"s0": True, "s1": False, "s2": False, "p0": True}, 1),
        _mk_rec("ev5", "D", {"s0": True, "s1": True, "s2": False, "p0": False}, 0),
    ]
    for rec in stream:
        tree.ingest_evidence(rec)
        flat.ingest_evidence(rec)
        for s in scopes:
            for x in all_x:
                assert math.isclose(tree.predict(s, x), flat.predict(s, x), abs_tol=1e-12)
            pt = tree.select_probe(s, candidates, scope_weights=weights, use_domains=use_domains, certified_refuted_keys=set())
            pf = flat.select_probe(s, candidates, scope_weights=weights, use_domains=use_domains, certified_refuted_keys=set())
            assert pt is not None and pf is not None
            assert pt.probe_key == pf.probe_key

    # Tree caching reduces redundant posterior recomputations vs Flat global recompute
    assert tree.incremental_recompute_scopes < flat.global_recompute_scopes


# ---------------------------------------------------------------------------
# Gate 0.5: Six Minimal Mechanism Kill-Screens (W1 .. W6)
# ---------------------------------------------------------------------------

def _run_target_D_active_loop(
    *,
    true_D: Dict[str, bool],
    enable_sharing: bool,
    mode: str,
    challenge_every: int = 0,
) -> Tuple[int, float, HierarchicalCrossTaskSharingModel]:
    """Run active probing on task D after source tasks A, B, C learned Z = {s0, s1}."""
    scopes = ("A", "B", "C", "D")
    shared = ("s0", "s1", "s2", "s3")
    priv = ("p0",)
    all_preds = shared + priv
    all_x = [{p: bool(b) for p, b in zip(all_preds, bits)} for bits in itertools.product((0, 1), repeat=len(all_preds))]
    use_domains = {s: [(x, 1.0 / len(all_x)) for x in all_x] for s in scopes}
    weights = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 1.0}

    model = HierarchicalCrossTaskSharingModel(
        scopes, shared, priv, p_share=0.88, enable_sharing=enable_sharing
    )

    # Identical source history across A, B, C (true Z = {s0=1, s1=1, s2=0, s3=0})
    true_Z = {"s0": True, "s1": True, "s2": False, "s3": False}
    ev_idx = 0
    for src in ("A", "B", "C"):
        src_truth = {**true_Z, "p0": (src == "A")}
        # Provide anchor + 4 discriminating observations in each source task
        for x in [
            {"s0": True, "s1": True, "s2": True, "s3": True, "p0": True},
            {"s0": True, "s1": True, "s2": False, "s3": False, "p0": True},
            {"s0": False, "s1": True, "s2": True, "s3": True, "p0": True},
            {"s0": True, "s1": False, "s2": True, "s3": True, "p0": True},
            {"s0": True, "s1": True, "s2": True, "s3": True, "p0": False},
        ]:
            y = 1 if all(x[p] for p, req in src_truth.items() if req) else 0
            model.observe(_mk_rec(f"src_{ev_idx}", src, x, y))
            ev_idx += 1

    # Target task D starts with 1 positive anchor (all-True)
    anchor_D = {p: True for p in all_preds}
    model.observe(_mk_rec("d_anchor", "D", anchor_D, 1))

    # Measure probes needed on D to reach 100% holdout accuracy on all 32 points in D
    def acc_on_D() -> float:
        ok = 0
        for x in all_x:
            y_true = 1 if all(x[p] for p, req in true_D.items() if req) else 0
            y_hat = 1 if model.predict_clean_prob("D", x) >= 0.5 else 0
            if y_hat == y_true:
                ok += 1
        return ok / len(all_x)

    candidates = [(tuple(x[p] for p in all_preds), x, 1.0) for x in all_x if x != anchor_D]
    probed: Set[Tuple[bool, ...]] = set()
    probes_used = 0
    for step in range(10):
        if acc_on_D() >= 1.0:
            break
        rem = [c for c in candidates if c[0] not in probed]
        do_chal = (challenge_every > 0) and ((step + 1) % challenge_every == 0)
        ob = model.select_probe_3mode(
            "D",
            rem,
            scope_weights=weights,
            use_domains=use_domains,
            certified_refuted_keys=set(),
            mode=mode,  # type: ignore[arg-type]
            force_challenge=do_chal,
        )
        assert ob is not None
        x_chosen = dict(zip(all_preds, ob.probe_key))
        y_true = 1 if all(x_chosen[p] for p, req in true_D.items() if req) else 0
        model.observe(_mk_rec(f"d_probe_{step}", "D", x_chosen, y_true))
        probed.add(ob.probe_key)  # type: ignore[arg-type]
        probes_used += 1

    # Verify source tasks A, B, C accuracy stays 100% uncorrupted!
    src_acc_A = sum(
        (1 if model.predict_clean_prob("A", x) >= 0.5 else 0)
        == (1 if (x["s0"] and x["s1"] and x["p0"]) else 0)
        for x in all_x
    ) / len(all_x)
    assert src_acc_A == 1.0
    return probes_used, acc_on_D(), model


def test_w1_w2_true_vs_false_sharing_paired_veto() -> None:
    """W1 (True Sharing) & W2 (False Sharing / Local Exception Veto Test)."""
    # W1: True sharing — D follows Z = {s0, s1} plus private p0=True
    true_D_w1 = {"s0": True, "s1": True, "s2": False, "s3": False, "p0": True}
    probes_ind_w1, acc_ind_w1, _ = _run_target_D_active_loop(true_D=true_D_w1, enable_sharing=False, mode="utility")
    probes_tr_w1, acc_tr_w1, _ = _run_target_D_active_loop(true_D=true_D_w1, enable_sharing=True, mode="utility")
    assert acc_ind_w1 == 1.0 and acc_tr_w1 == 1.0
    # Transfer solves D in far fewer probes than independent learning!
    assert probes_tr_w1 <= 2 and probes_tr_w1 < probes_ind_w1

    # W2: False sharing veto — D breaks sharing on s2 (local exception: s2 IS required in D!)
    true_D_w2 = {"s0": True, "s1": True, "s2": True, "s3": False, "p0": True}
    probes_ind_w2, acc_ind_w2, _ = _run_target_D_active_loop(true_D=true_D_w2, enable_sharing=False, mode="utility")
    probes_tr_w2, acc_tr_w2, model_w2 = _run_target_D_active_loop(
        true_D=true_D_w2, enable_sharing=True, mode="utility", challenge_every=3
    )
    assert acc_ind_w2 == 1.0 and acc_tr_w2 == 1.0
    # Local exception on s2 (index 2) MUST be isolated cleanly: P(M_{D, s2} = 1) drops sharply!
    assert model_w2.posterior_sharing_prob("D", 2) < 0.20
    # Shared Z_s2 remains near 0 (source tasks A, B, C are NOT corrupted by D's exception!)
    assert model_w2.posterior_z_marginals()["s2"] < 0.05
    # Even under false sharing, Transfer still beats or matches independent learning!
    assert probes_tr_w2 <= probes_ind_w2


def test_w3_missing_corner_cream_interaction() -> None:
    """W3: Missing corner (paste=1, edible=1, white=0) distinguishes h1=P from h2=P&(¬E|W)."""
    hyps = [
        Hypothesis("h1_paste_only", "P", lambda x: 1 if x["P"] else 0),
        Hypothesis("h2_missing_corner", "P & (~E | W)", lambda x: 1 if (x["P"] and ((not x["E"]) or x["W"])) else 0),
        Hypothesis("h3_strict_ice_cream", "P & E & W", lambda x: 1 if (x["P"] and x["E"] and x["W"]) else 0),
    ]
    belief = JointCommitteeBelief(hyps, noise_eta=0.0)
    # Observe the 3 positive creams: ice cream (1,1,1), sun cream (1,0,1), shoe cream (1,0,0)
    belief.observe(_mk_rec("ice_cream", "cream", {"P": True, "E": True, "W": True}, 1))
    belief.observe(_mk_rec("sun_cream", "cream", {"P": True, "E": False, "W": True}, 1))
    belief.observe(_mk_rec("shoe_cream", "cream", {"P": True, "E": False, "W": False}, 1))

    # Both h1 and h2 MUST survive (h3 eliminated!)
    surv_ids = {h.hyp_id for h in belief.surviving_hypotheses()}
    assert surv_ids == {"h1_paste_only", "h2_missing_corner"}

    all_x = [{"P": bool(p), "E": bool(e), "W": bool(w)} for p, e, w in itertools.product((0, 1), repeat=3)]
    use_dom = [(x, 1.0 / len(all_x)) for x in all_x]
    assert math.isclose(belief.decision_ambiguity(use_dom), 1.0 / 8.0, abs_tol=1e-12)

    # Missing corner (P=1, E=1, W=0) uniquely maximizes BOTH BALD and Usage-Risk Reduction!
    best_x = max(all_x, key=lambda x: belief.expected_usage_risk_reduction(x, use_dom))
    assert best_x == {"P": True, "E": True, "W": False}
    assert math.isclose(belief.bald_mi(best_x), 1.0, abs_tol=1e-12)

    # Upon observing corner -> 0, h1 is refuted, h2 survives, all 3 positives remain valid, A_v -> 0!
    belief.observe(_mk_rec("corner_neg", "cream", best_x, 0))
    assert {h.hyp_id for h in belief.surviving_hypotheses()} == {"h2_missing_corner"}
    assert belief.decision_ambiguity(use_dom) == 0.0
    assert belief.predict_clean_prob({"P": True, "E": True, "W": True}) == 1.0
    assert belief.predict_clean_prob({"P": True, "E": False, "W": True}) == 1.0
    assert belief.predict_clean_prob({"P": True, "E": False, "W": False}) == 1.0
    assert belief.predict_clean_prob(best_x) == 0.0


def test_w4_sparse_group_testing_three_probe_regimes() -> None:
    """W4: d=16 sparse necessity across unrestricted, local-only, and costed probe graphs."""
    d = 16
    preds = tuple(f"a{i}" for i in range(d))
    hyps = [Hypothesis(f"only_{i}", f"a{i}", lambda x, idx=i: 1 if x[f"a{idx}"] else 0) for i in range(d)]
    true_idx = 11  # hidden necessary attribute

    # Regime A: Unrestricted pool (all probes cost 1.0) -> exact binary search in log2(16) = 4 queries!
    belief_a = JointCommitteeBelief(hyps, noise_eta=0.0)
    queries_a = 0
    while len(belief_a.surviving_hypotheses()) > 1:
        surv_idxs = [int(h.hyp_id.split("_")[1]) for h in belief_a.surviving_hypotheses()]
        half = set(surv_idxs[: len(surv_idxs) // 2])
        # Build pooled probe (sets half of surviving bits to False) + singleton probe
        x_pool = {f"a{i}": (i not in half) for i in range(d)}
        x_single = {f"a{i}": (i != surv_idxs[0]) for i in range(d)}
        # Cost-sensitive BALD MUST strictly prefer pooled query over singleton whenever >2 hypotheses remain!
        if len(surv_idxs) > 2:
            assert belief_a.bald_mi(x_pool) > belief_a.bald_mi(x_single)
        else:
            assert math.isclose(belief_a.bald_mi(x_pool), belief_a.bald_mi(x_single), abs_tol=1e-12)
        y = 1 if x_pool[f"a{true_idx}"] else 0
        belief_a.observe(_mk_rec(f"ga_{queries_a}", "w4", x_pool, y))
        queries_a += 1
    assert queries_a == 4
    assert belief_a.surviving_hypotheses()[0].hyp_id == f"only_{true_idx}"

    # Regime B & C: ExecutableProbeGraph with expensive multibit edit paths vs cheap local 1-flip
    g = ExecutableProbeGraph()
    anchor = (1,) * d
    local_node = tuple(0 if i == 0 else 1 for i in range(d))
    pool_node = tuple(0 if i < 8 else 1 for i in range(d))
    g.add_edge(anchor, local_node, cost=1.0)
    g.add_edge(anchor, pool_node, cost=25.0)  # expensive multi-attribute intervention
    dists = g.shortest_path_costs(anchor)

    belief_c = JointCommitteeBelief(hyps, noise_eta=0.0)
    x_local = {f"a{i}": bool(local_node[i]) for i in range(d)}
    x_pool = {f"a{i}": bool(pool_node[i]) for i in range(d)}
    score_local = belief_c.bald_mi(x_local) / dists[local_node]
    score_pool = belief_c.bald_mi(x_pool) / dists[pool_node]
    # Cost-sensitive acquisition shifts cleanly to local probe strictly via real graph cost C(a)!
    assert score_local > score_pool


def test_w5_unidentifiable_under_current_access() -> None:
    """W5: Q={(0,0),(1,1)}, h1=x1, h2=x2, use=(1,0) -> UNIDENTIFIABLE_UNDER_CURRENT_ACCESS."""
    hyps = [
        Hypothesis("h1_x1", "x1", lambda x: 1 if x["x1"] else 0),
        Hypothesis("h2_x2", "x2", lambda x: 1 if x["x2"] else 0),
    ]
    belief = JointCommitteeBelief(hyps, noise_eta=0.0)
    use_dom = [({"x1": True, "x2": False}, 1.0)]
    q_limited = [{"x1": False, "x2": False}, {"x1": True, "x2": True}]

    # Observe all reachable probes in Q_limited
    belief.observe(_mk_rec("q0", "w5", {"x1": False, "x2": False}, 0))
    belief.observe(_mk_rec("q1", "w5", {"x1": True, "x2": True}, 1))

    diag = belief.check_access_identifiability(q_limited, use_dom)
    assert diag["status"] == "UNIDENTIFIABLE_UNDER_CURRENT_ACCESS"
    assert diag["ambiguous_pairs"] == [("h1_x1", "h2_x2")]
    assert diag["decision_ambiguity"] == 1.0

    # Once access expands to include (1,0), system becomes IDENTIFIABLE and resolves to A_v = 0!
    q_expanded = [*q_limited, {"x1": True, "x2": False}]
    diag2 = belief.check_access_identifiability(q_expanded, use_dom)
    assert diag2["status"] == "IDENTIFIABLE_UNDER_CURRENT_ACCESS"
    belief.observe(_mk_rec("q2", "w5", {"x1": True, "x2": False}, 1))
    assert belief.decision_ambiguity(use_dom) == 0.0
    assert {h.hyp_id for h in belief.surviving_hypotheses()} == {"h1_x1"}


def test_w6_prog_directional_transport_and_drift() -> None:
    """W6: Real `prog`-style parity/nonneg contracts, AST rewrite x->x+2k, C0 soundness & drift."""
    c_weak = IntContractSpec("weak_even", "v1", input_domain=(0, 1, 2), require_even=True, require_nonneg=False)
    c_strict = IntContractSpec("strict_even_nonneg", "v1", input_domain=(0, 1, 2), require_even=True, require_nonneg=True)

    # 1. Directional implication checks:
    # strict -> weak (shift=0): Positive Transport CERTIFIED, Negative Transport FALSE!
    imp_sw = check_contract_transport_implication(c_strict, c_weak, shift_even_2k=0)
    assert imp_sw == {"positive_certified": True, "negative_certified": False}

    # weak -> strict (shift=0): Negative Transport CERTIFIED, Positive Transport FALSE!
    imp_ws = check_contract_transport_implication(c_weak, c_strict, shift_even_2k=0)
    assert imp_ws == {"positive_certified": False, "negative_certified": True}

    # AST rewrite f -> f + 2k with 2k = -4: preserves parity (weak), breaks nonneg (strict)!
    imp_shift_neg = check_contract_transport_implication(c_strict, c_strict, shift_even_2k=-4)
    assert imp_shift_neg["positive_certified"] is False
    imp_shift_to_weak = check_contract_transport_implication(c_strict, c_weak, shift_even_2k=-4)
    assert imp_shift_to_weak["positive_certified"] is True

    # 2. Exhaustive C0 zero-false-exclusion check across 60 affine candidates on both contracts
    screener = CertifiedRefutationScreener((IntContractSoundProofProvider(),))
    fw = ProofPreservationFirewall(screener)
    cands = [
        IntProgramCandidate(f"c_{a}_{b}_{tm}", coeff_a=a, offset_b=b, theta_min=0, theta_max=tm)
        for a in (-2, 0, 1, 2)
        for b in (-4, -1, 0, 1, 2)
        for tm in (0, 1, 2)
    ]
    conflicts = 0
    for contract in (c_weak, c_strict):
        for cand in cands:
            skipped, judg, _ = fw.authorize_certified_skip(
                state=None,
                contract=contract,
                candidate=cand,
                candidate_digest=cand.cand_id,
                contract_version=contract.contract_version,
                parameter_domain_digest=f"th:[{cand.theta_min},{cand.theta_max}]",
                transitive_dep_ids=(contract.contract_id,),
            )
            if skipped:
                assert judg is not None
                if contract.exists_valid_theta(cand):
                    conflicts += 1
    assert conflicts == 0

    # 3. Mid-stream contract drift immediately invalidates transport relation & certified cache!
    rel = TransportRelation(
        relation_id="strict_to_weak",
        source_scope="strict_even_nonneg",
        target_scope="weak_even",
        semantic_map_name="identity",
        applicability_scope="dom:(0,1,2)",
        positive_transport_status="CERTIFIED",
        negative_transport_status="UNVERIFIED",
        checked_positive_implication_ref="implication:strict_to_weak:v1",
        transitive_dependencies=(("strict_even_nonneg", 1), ("weak_even", 1)),
    )
    # Drift weak_even -> v2 (now requires min_output=10!)
    c_weak_v2 = IntContractSpec("weak_even", "v2", input_domain=(0, 1, 2), require_even=True, min_output=10)
    staled = rel.mark_stale_if_dependency_changed({"strict_even_nonneg": 1, "weak_even": 2})
    assert staled is True
    assert rel.positive_transport_status == "STALE"
    assert rel.checked_positive_implication_ref is None
    # Re-checking implication under drifted c_weak_v2 correctly rejects positive transport!
    assert check_contract_transport_implication(c_strict, c_weak_v2, shift_even_2k=0)["positive_certified"] is False
