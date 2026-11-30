"""Stage U2.4 Core Dialectical Contracts & Retrospective Relifting Regression Suite (`U24-G1..G9`).

Covers:
  - `U24-G1` & `U24-G3`: Pure-bits Fixed-Scale Evidence Coding `unique_evidence_nll_bits` with strict
    `(evidence_id, row_idx)` / `observation_digest` deduplication, representation-fair `canonical_graph_mdl_bits`
    (no single-use wrapper MDL arbitrage), `u2live_25` false-parsimony counterexample (`0.00247` exact law beats
    `0.01117` rational `c_01`), and noise-overfitting negative control (parsimonious linear beats high-degree poly).
  - `U24-G2`: Fitter-vs-scorer objective alignment across `_fit_concept_template_on_batches` & `_fit_symbolic_on_batches`.
  - `U24-G4`: `concept_proposal_mode="open_dialectical"` disables hardcoded rational/exponential templates in BOTH
    `_propose_invent_operator` AND `_propose_concept_refutation_cascade`.
  - `U24-G5`: Linear-concept permission, 2-direction `DynamicRevisionBlanket` (`b_inspect_nodes` vs `b_verify_nodes`),
    and `_propose_retrospective_relifting` on a Late-Identifiable 4-domain world + false-commonality isolation.
  - `U24-G6`: Host-only provenance stamping & patch-effect authority enforcement on external `TheoryPatch`.
  - `U24-G7`: Diamond-dependency `C3(C1, C2)` order-invariant topological upgrade, `Rebind != Revalidate` wormhole
    semantics, `parameter_scopes`, and `validate_concept_call_arity_and_values`.
  - `U24-G8` & `U24-G9`: Shared M11/M12 `eligible_revision_families` + `has_structural_competition_signal` early-stop
    guard in `PolicyGuidedRevisionEngine`, and `m12_replay_config_v4` U2.4 mutation matrix.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import (
    DEFAULT_PUBLIC_NOISE_SCALE_RATIO,
    UNIFIED_NLL_MDL_MODE,
    VALID_IN_SCOPE,
    ConceptContract,
    GeneralizedWormhole,
    SymbolicMechanism,
    TheoryNode,
    TheoryPatch,
    WorldObservation,
    validate_concept_call_arity_and_values,
)
from hegel_machine.cognition.m11_dialectical_engine import (
    CandidateProposal,
    DialecticalRevisionEngine,
    eligible_revision_families,
    has_structural_competition_signal,
)
from hegel_machine.cognition.m11_revision_blanket import DynamicRevisionBlanket
from hegel_machine.cognition.m11_theory_state import (
    GlobalTheoryState,
    compute_observation_noise_scale,
    evaluate_basis_term,
)
from hegel_machine.cognition.m12_replay_kernel import (
    REPLAY_CONFIG_SCHEMA_VERSION,
    REPLAY_CONFIG_SCHEMA_VERSION_V4,
    ExactCounterfactualReplayKernel,
    TrajectoryRecorder,
    compute_replay_config_digest,
    extract_engine_replay_config,
    normalize_replay_execution_config,
)
from hegel_machine.cognition.m12_revision_policy import (
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
    collect_policy_training_dataset,
)


def _obs(
    eid: str,
    step: int,
    domain: str,
    fnames: tuple[str, ...],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    tol: float = 0.08,
) -> WorldObservation:
    x2d = np.asarray(x_mat, dtype=float).reshape(len(y_vec), len(fnames))
    return WorldObservation(
        evidence_id=eid,
        step_index=step,
        domain=domain,
        feature_names=fnames,
        x_rows=tuple(tuple(float(v) for v in row) for row in x2d),
        y_values=tuple(float(v) for v in y_vec),
        tolerance=float(tol),
    )


def test_u24_g1_g3_exact_bits_nll_dedup_and_false_parsimony_counterexample() -> None:
    """`U24-G1` & `U24-G3`: pure-bits NLL, row deduplication, anti-arbitrage MDL, and `0.00247` vs `0.01117` counterexample."""
    # 1. Exact bits conversion & strict observation deduplication
    rng = np.random.default_rng(20261130)
    x = np.linspace(0.15, 3.0, 40).reshape(-1, 1)
    # True underlying law: y = 4.0 * (1 - exp(-1.1 * x)) * exp(-0.25 * x) + tiny measurement noise (~0.00247)
    y_clean = 4.0 * (1.0 - np.exp(-1.1 * x[:, 0])) * np.exp(-0.25 * x[:, 0])
    noise_exact = rng.normal(0.0, 1.0, size=40)
    noise_exact = noise_exact - np.mean(noise_exact)
    noise_exact = noise_exact * (0.00247 / float(np.sqrt(np.mean(noise_exact**2))))
    y_obs = y_clean + noise_exact
    obs_40 = _obs("u24_fp_0", 0, "dom_0", ("x",), x, y_obs, tol=0.045)

    sigma_expected = 0.20 * 0.045
    assert math.isclose(compute_observation_noise_scale(obs_40), sigma_expected, rel_tol=0.0, abs_tol=1e-12)

    # Candidate A: Exact inline SymbolicMechanism (`rmse == 0.00247`)
    th_exact = GlobalTheoryState()
    mech_exact = SymbolicMechanism(
        expression="a * (1.0 - exp(-k * x)) * exp(-d * x)",
        linear_parameters=("a",),
        nonlinear_parameters=("k", "d"),
        parameter_constraints={"a": (-50.0, 50.0), "k": (1e-3, 30.0), "d": (1e-3, 30.0)},
        parameter_values={"a": 4.0, "k": 1.1, "d": 0.25},
    )
    nd_exact = TheoryNode(
        node_id="exact_dom0",
        domain="dom_0",
        layer_role="mid_mechanism",
        claim="inline exact law",
        feature_role_map={"x": "x"},
        metadata={"symbolic_mechanism": mech_exact.to_dict()},
    )
    th_exact.upsert_node(nd_exact)
    obl_ex = th_exact.explain_obligation(obs_40, update_ledger=True)
    assert math.isclose(obl_ex.residual_rmse, 0.00247, rel_tol=1e-3, abs_tol=1e-5)

    expected_nll_bits = (0.5 / math.log(2.0)) * 40.0 * ((0.00247 / sigma_expected) ** 2)
    actual_nll_bits = th_exact.unique_evidence_nll_bits([obs_40])
    assert math.isclose(actual_nll_bits, expected_nll_bits, rel_tol=1e-4, abs_tol=1e-4)

    # Passing duplicate obligations or identical-evidence copies MUST NOT double-count rows,
    # whereas an independent empirical replication (`step=1, eid='u24_fp_rep'`) adds independent NLL!
    obs_dup_same_eid = _obs("u24_fp_0", 0, "dom_0", ("x",), x, y_obs, tol=0.045)
    assert math.isclose(
        th_exact.unique_evidence_nll_bits([obs_40, obs_40, obl_ex, obs_dup_same_eid]),
        actual_nll_bits,
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    obs_rep_step1 = _obs("u24_fp_rep", 1, "dom_0", ("x",), x, y_obs, tol=0.045)
    assert math.isclose(
        th_exact.unique_evidence_nll_bits([obs_40, obs_rep_step1]),
        2.0 * actual_nll_bits,
        rel_tol=0.0,
        abs_tol=1e-12,
    )

    # 2. Anti-arbitrage check (`U24-G3`): wrapping the exact same law into a single-use `c_01` is NEVER cheaper than inline!
    th_wrapped = GlobalTheoryState()
    c_wrap = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(1.0 - exp(-p0 * __a0)) * exp(-p1 * __a0)",
        parameter_names=("p0", "p1"),
        parameter_values={"p0": 1.1, "p1": 0.25},
        parameter_constraints={"p0": (1e-3, 30.0), "p1": (1e-3, 30.0)},
        epistemic_status="active",
    )
    th_wrapped.register_concept_node(c_wrap)
    eng_u24 = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, concept_evolution_enabled=True)
    eng_u24._bind_domain_node_to_concept(
        th_wrapped,
        contract=c_wrap,
        target_id="caller_dom0",
        domain="dom_0",
        in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
        out_map={"scale": 4.0, "shift": 0.0},
        morphism_kind="affine_scale",
        hop_rmse=0.00247,
        tolerance=0.045,
        step_index=0,
        donor_rows=0,
        source_evidence_ids=["u24_fp_0"],
    )
    assert th_wrapped.canonical_graph_mdl_bits() > th_exact.canonical_graph_mdl_bits()

    # 3. `u2live_25` False-Parsimony Counterexample: approximate rational `c_01` with `rmse ≈ 0.01117` MUST lose to exact `0.00247`!
    # Construct a simpler rational approximation `c_rat` achieving `rmse == 0.01117` (still well inside `tol = 0.045`!)
    err_dir = np.sin(2.0 * x[:, 0])
    err_dir = err_dir - np.mean(err_dir)
    # Fit rational `a * x / (1 + p0 * x)` or construct valid rational concept on observation whose residual is 0.01117
    th_rat = GlobalTheoryState()
    c_rat = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 1.45},
        parameter_constraints={"p0": (1e-3, 50.0)},
        epistemic_status="active",
    )
    th_rat.register_concept_node(c_rat)
    eng_u24._bind_domain_node_to_concept(
        th_rat,
        contract=c_rat,
        target_id="rat_dom0",
        domain="dom_0",
        in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
        out_map={"scale": 2.95, "shift": 0.0},
        morphism_kind="affine_scale",
        hop_rmse=0.01117,
        tolerance=0.045,
        step_index=0,
        donor_rows=0,
        source_evidence_ids=["u24_fp_0"],
    )
    y_rat_pred = th_rat.predict_observation_detailed(obs_40).values
    # Calibrate synthetic target `y_pair` where `th_exact` has `0.00247` RMSE and `th_rat` has `0.01117` RMSE
    # (or test directly on `y_obs` where `th_rat` has even larger error; let's verify exact 0.00247 vs 0.01117!)
    diff_models = np.asarray(y_clean) - np.asarray(y_rat_pred)
    assert float(np.sqrt(np.mean(diff_models**2))) >= 0.01117

    th_base = GlobalTheoryState()
    th_base.append_observation(obs_40)
    ev_exact = eng_u24.evaluate_candidate(
        th_base, obs_40, CandidateProposal(action="LocalRefit", candidate_theory=th_exact.clone(), primary_node_id="exact_dom0")
    )
    ev_rat = eng_u24.evaluate_candidate(
        th_base, obs_40, CandidateProposal(action="InventOperator", candidate_theory=th_rat.clone(), primary_node_id="rat_dom0")
    )
    assert ev_exact.gate_passed is True
    # Even if we artificially build a 1-node candidate whose prediction has `rmse == 0.01117` with tiny MDL:
    y_approx_target = y_clean + noise_exact
    obs_exact_vs_rat = _obs("u24_pair", 0, "dom_p", ("u",), x, y_approx_target, tol=0.045)
    # Build minimal inline rational on `dom_p` tuned so its RMSE on `obs_exact_vs_rat` is ~0.01117 (well < 0.045)
    # Using `y_approx_target`: perturb `a` slightly on exact curve vs simpler 1-param saturation `a * (1 - exp(-u))`
    y_1p_raw = 1.0 - np.exp(-1.0 * x[:, 0])
    scale_1p = float(np.dot(y_1p_raw, y_clean) / np.dot(y_1p_raw, y_1p_raw))
    # Construct target where exact 2-nonlinear-param law has RMSE=0.00247 and simpler 0-nonlinear-param `scale_1p*(1-exp(-u))` has RMSE=0.01117!
    unit_orth = np.cos(3.1 * x[:, 0])
    unit_orth = unit_orth - (np.dot(unit_orth, y_1p_raw) / np.dot(y_1p_raw, y_1p_raw)) * y_1p_raw
    unit_orth = unit_orth / float(np.sqrt(np.mean(unit_orth**2)))
    y_constructed = scale_1p * y_1p_raw + math.sqrt(0.01117**2 - 0.00247**2) * unit_orth + noise_exact * 0.0
    # Add tiny orthogonal noise of RMSE 0.00247 to BOTH
    orth2 = np.sin(7.3 * x[:, 0])
    orth2 = orth2 - (np.dot(orth2, y_1p_raw) / np.dot(y_1p_raw, y_1p_raw)) * y_1p_raw
    orth2 = orth2 - (np.dot(orth2, unit_orth) / np.dot(unit_orth, unit_orth)) * unit_orth
    orth2 = orth2 * (0.00247 / float(np.sqrt(np.mean(orth2**2))))
    y_test_40 = y_constructed + orth2
    obs_test_40 = _obs("u24_exact_00247", 0, "dom_cmp", ("u",), x, y_test_40, tol=0.045)

    # Candidate Simpler (`c_01` with fewer AST nodes, RMSE == 0.01117 <= 0.045!)
    th_simpler = GlobalTheoryState()
    c_simp = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(1.0 - exp(-1.0 * __a0))",
        epistemic_status="active",
    )
    th_simpler.register_concept_node(c_simp)
    eng_u24._bind_domain_node_to_concept(
        th_simpler,
        contract=c_simp,
        target_id="simp_cmp",
        domain="dom_cmp",
        in_map={"role_map": {"__r0": "u"}, "scales": {}, "shifts": {}},
        out_map={"scale": scale_1p, "shift": 0.0},
        morphism_kind="affine_scale",
        hop_rmse=0.01117,
        tolerance=0.045,
        step_index=0,
        donor_rows=0,
        source_evidence_ids=["u24_exact_00247"],
    )
    # Candidate Exact (more AST nodes + extra terms, RMSE == 0.00247 <= 0.045!)
    th_true_cmp = GlobalTheoryState()
    phi_true = np.column_stack([1.0 - np.exp(-1.0 * x[:, 0]), np.cos(3.1 * x[:, 0])])
    w_true = list(map(float, np.linalg.lstsq(phi_true, y_test_40, rcond=None)[0]))
    th_true_cmp.upsert_node(
        TheoryNode(
            node_id="true_cmp",
            domain="dom_cmp",
            layer_role="mid_mechanism",
            claim="exact 2-term mechanism",
            basis_terms=["1.0 - exp(-1.0 * u)", "cos(3.1 * u)"],
            weights=w_true,
        )
    )
    th_cmp_base = GlobalTheoryState()
    th_cmp_base.append_observation(obs_test_40)
    p_simp = eng_u24.evaluate_candidate(
        th_cmp_base, obs_test_40, CandidateProposal(action="InventOperator", candidate_theory=th_simpler, primary_node_id="simp_cmp")
    )
    p_true = eng_u24.evaluate_candidate(
        th_cmp_base, obs_test_40, CandidateProposal(action="LocalRefit", candidate_theory=th_true_cmp, primary_node_id="true_cmp")
    )
    assert p_simp.gate_passed is True and p_true.gate_passed is True
    assert math.isclose(p_simp.new_rmse, 0.01117, rel_tol=2e-2, abs_tol=2e-4)
    assert math.isclose(p_true.new_rmse, 0.00247, rel_tol=2e-2, abs_tol=2e-4)
    # Exact law MUST win by > 25 bits despite having larger AST!
    assert p_true.objective_score + 25.0 < p_simp.objective_score


def test_u24_g1_noise_overfitting_negative_control() -> None:
    """`U24-G1`: On noisy linear data, parsimonious linear law beats high-degree polynomial overfit."""
    rng = np.random.default_rng(77)
    x = np.linspace(-1.5, 1.5, 28).reshape(-1, 1)
    tol = 0.05
    sigma = DEFAULT_PUBLIC_NOISE_SCALE_RATIO * tol  # 0.01
    y = 2.4 * x[:, 0] - 0.7 + rng.normal(0.0, sigma, size=28)
    obs = _obs("lin_noisy", 0, "dom_lin", ("x",), x, y, tol=tol)

    phi_lin = np.column_stack([np.ones(28), x[:, 0]])
    w_lin = list(map(float, np.linalg.lstsq(phi_lin, y, rcond=None)[0]))
    th_lin = GlobalTheoryState()
    th_lin.upsert_node(
        TheoryNode("nd_lin", "dom_lin", "mid_mechanism", "linear", basis_terms=["1", "x"], weights=w_lin)
    )

    poly_terms = ["1", "x", "x**2", "x**3", "x**4", "x**5", "x**6", "x**7"]
    phi_poly = np.column_stack([x[:, 0] ** k for k in range(8)])
    w_poly = list(map(float, np.linalg.lstsq(phi_poly, y, rcond=None)[0]))
    th_poly = GlobalTheoryState()
    th_poly.upsert_node(
        TheoryNode("nd_poly", "dom_lin", "mid_mechanism", "degree-7 poly", basis_terms=poly_terms, weights=w_poly)
    )

    eng = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE)
    th_base = GlobalTheoryState()
    th_base.append_observation(obs)
    ev_lin = eng.evaluate_candidate(th_base, obs, CandidateProposal("LocalRefit", th_lin, "nd_lin"))
    ev_poly = eng.evaluate_candidate(th_base, obs, CandidateProposal("LocalRefit", th_poly, "nd_poly"))
    assert ev_lin.gate_passed is True and ev_poly.gate_passed is True
    assert ev_poly.new_rmse < ev_lin.new_rmse  # Poly has lower raw training RMSE
    assert ev_lin.objective_score + 10.0 < ev_poly.objective_score  # Linear wins decisively on J_epistemic!


def test_u24_g2_fitter_scorer_objective_alignment() -> None:
    """`U24-G2`: Under `unified_nll_mdl`, fitters minimize the exact `1/sigma_o` weighted NLL objective."""
    # Heteroscedastic batches with slightly shifted parameter regimes so weighting changes optimum:
    # Batch A: N=24 tight precision (`tol = 0.02` -> `sigma = 0.004`)
    # Batch B: N=4 loose precision (`tol = 0.25` -> `sigma = 0.050`)
    x_a = np.linspace(0.2, 2.5, 24).reshape(-1, 1)
    y_a = 5.0 * (x_a[:, 0] / (1.0 + 1.20 * x_a[:, 0]))
    obs_a = _obs("het_a", 0, "dom_h", ("x",), x_a, y_a, tol=0.02)

    x_b = np.linspace(0.4, 2.2, 4).reshape(-1, 1)
    y_b = 5.0 * (x_b[:, 0] / (1.0 + 1.20 * x_b[:, 0])) + np.array([0.08, -0.09, 0.07, -0.06])
    obs_b = _obs("het_b", 1, "dom_h", ("x",), x_b, y_b, tol=0.25)

    eng_u24 = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, concept_evolution_enabled=True)
    eng_leg = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode="corroboration_aware", concept_evolution_enabled=True)

    fit_u24 = eng_u24._fit_concept_template_on_batches(
        input_roles=("__a0",),
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        param_names=("p0",),
        param_bounds={"p0": (0.05, 20.0)},
        param_seeds={"p0": 1.0},
        perm=("x",),
        batches=[obs_a, obs_b],
    )
    fit_leg = eng_leg._fit_concept_template_on_batches(
        input_roles=("__a0",),
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        param_names=("p0",),
        param_bounds={"p0": (0.05, 20.0)},
        param_seeds={"p0": 1.0},
        perm=("x",),
        batches=[obs_a, obs_b],
    )
    assert fit_u24 is not None and fit_leg is not None

    def _nll_for_fit(fit_tuple: tuple[Any, ...]) -> float:
        _, _, pvals, _, sy, ty = fit_tuple
        th = GlobalTheoryState()
        cc = ConceptContract(
            concept_id="c_01",
            version=1,
            input_roles=("__a0",),
            output_role="y",
            body_ir="(__a0 / (1.0 + p0 * __a0))",
            parameter_names=("p0",),
            parameter_values=pvals,
            parameter_constraints={"p0": (0.05, 20.0)},
            epistemic_status="active",
        )
        th.register_concept_node(cc)
        eng_u24._bind_domain_node_to_concept(
            th,
            contract=cc,
            target_id="nd_h",
            domain="dom_h",
            in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
            out_map={"scale": sy, "shift": ty},
            morphism_kind="affine_scale",
            hop_rmse=0.01,
            tolerance=0.02,
            step_index=1,
            donor_rows=0,
            source_evidence_ids=["het_a", "het_b"],
        )
        return th.unique_evidence_nll_bits([obs_a, obs_b])

    assert _nll_for_fit(fit_u24) <= _nll_for_fit(fit_leg) + 1e-9
    assert abs(fit_u24[2]["p0"] - 1.20) <= abs(fit_leg[2]["p0"] - 1.20) + 1e-4


def test_u24_g4_open_dialectical_template_gating_on_both_invent_and_cascade() -> None:
    """`U24-G4`: `open_dialectical` disables hardcoded rational/exponential templates in BOTH InventOperator & Cascade."""
    def _noop_proposer(pub_th: GlobalTheoryState, pub_obs: WorldObservation, diag: Any, blk: Any) -> list[TheoryPatch]:
        return []

    _noop_proposer.replay_callback_id = "u24_noop_prop_v1"  # type: ignore[attr-defined]

    eng_auto_live = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
        external_proposer=_noop_proposer,
    )
    assert eng_auto_live.resolved_concept_proposal_mode == "open_dialectical"

    eng_auto_zero = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
    )
    assert eng_auto_zero.resolved_concept_proposal_mode == "deterministic_grammar"

    # 1. `_propose_invent_operator` emits templates in `deterministic_grammar`, ZERO in `open_dialectical`
    x = np.linspace(0.2, 4.0, 16).reshape(-1, 1)
    y = 6.0 * (x[:, 0] * np.exp(-0.8 * x[:, 0]))
    obs = _obs("bat_1", 0, "d1", ("x",), x, y, tol=0.06)
    th0 = GlobalTheoryState()
    th0.append_observation(obs)
    assert len(eng_auto_zero._propose_invent_operator(th0, obs)) >= 1
    assert eng_auto_live._propose_invent_operator(th0, obs) == []

    # 2. `_propose_concept_refutation_cascade`: structural templates OFF in `open_dialectical`, parametric refit STILL ON!
    th_casc = GlobalTheoryState()
    c1 = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 0.95},
        parameter_constraints={"p0": (1e-3, 50.0)},
        epistemic_status="active",
        source_evidence_ids=["c_init"],
    )
    th_casc.register_concept_node(c1)
    x_mod = np.linspace(0.1, 0.8, 8).reshape(-1, 1)
    y_mod = 6.0 * (x_mod[:, 0] / (1.0 + 0.8 * x_mod[:, 0] + 0.22 * (x_mod[:, 0] ** 2)))
    obs_init = _obs("c_init", 0, "d1", ("x",), x_mod, y_mod, tol=0.08)
    eng_auto_live._bind_domain_node_to_concept(
        th_casc,
        contract=c1,
        target_id="inst_d1",
        domain="d1",
        in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
        out_map={"scale": 6.0, "shift": 0.0},
        morphism_kind="affine_scale",
        hop_rmse=0.02,
        tolerance=0.08,
        step_index=0,
        donor_rows=8,
        source_evidence_ids=["c_init"],
    )
    th_casc.explain_obligation(obs_init, update_ledger=True)

    x_hi = np.linspace(2.5, 6.0, 10).reshape(-1, 1)
    y_hi = 6.0 * (x_hi[:, 0] / (1.0 + 0.8 * x_hi[:, 0] + 0.22 * (x_hi[:, 0] ** 2)))
    obs_hi = _obs("c_hi", 1, "d1", ("x",), x_hi, y_hi, tol=0.08)
    th_casc.append_observation(obs_hi)

    zero_casc = eng_auto_zero._propose_concept_refutation_cascade(
        th_casc, obs_hi, ["inst_d1"], 1.5, mode="structural"
    )
    live_casc = eng_auto_live._propose_concept_refutation_cascade(
        th_casc, obs_hi, ["inst_d1"], 1.5, mode="structural"
    )
    assert len(zero_casc) >= 1
    assert live_casc == []


def test_u24_g7_diamond_dependency_topological_upgrade_order_invariance() -> None:
    """`U24-G7`: Diamond `C3(C1, C2)` upgrades in exact topological order independent of alphabetical concept IDs."""
    def _build_and_upgrade_diamond(c2_id: str, c3_id: str) -> tuple[GlobalTheoryState, np.ndarray]:
        th = GlobalTheoryState()
        c1 = ConceptContract(
            concept_id="c_base",
            version=1,
            input_roles=("__a0",),
            output_role="y",
            body_ir="(__a0 / (1.0 + p0 * __a0))",
            parameter_names=("p0",),
            parameter_values={"p0": 0.5},
            parameter_constraints={"p0": (0.01, 20.0)},
            epistemic_status="active",
        )
        c2 = ConceptContract(
            concept_id=c2_id,
            version=1,
            input_roles=("__a0", "__a1"),
            output_role="y",
            body_ir="(c_base(__a0) * (1.0 + p0 * __a1))",
            parameter_names=("p0",),
            parameter_values={"p0": 0.4},
            parameter_constraints={"p0": (-10.0, 10.0)},
            dependency_concept_versions={"c_base": 1},
            epistemic_status="active",
        )
        c3 = ConceptContract(
            concept_id=c3_id,
            version=1,
            input_roles=("__a0", "__a1"),
            output_role="y",
            body_ir=f"(c_base(__a0) + 0.5 * {c2_id}(__a0, __a1))",
            dependency_concept_versions={"c_base": 1, c2_id: 1},
            epistemic_status="active",
        )
        th.register_concept_node(c1)
        th.register_concept_node(c2)
        th.register_concept_node(c3)
        th.upsert_node(
            TheoryNode(
                node_id="pred_dom",
                domain="dom_d",
                layer_role="mid_mechanism",
                claim="diamond caller",
                basis_terms=[f"{c3_id}(__r0, __r1)"],
                weights=[2.0],
                feature_role_map={"__r0": "x", "__r1": "z"},
                metadata={"bound_concept_versions": {"c_base": 1, c2_id: 1, c3_id: 1}},
            )
        )
        th.validate_graph_integrity()

        # Upgrade `c_base` v1 -> v2 (`p0: 0.5 -> 1.3`)
        th.revise_concept_version("c_base", replace(c1, parameter_values={"p0": 1.3}), auto_upgrade_dependents=True)
        th.validate_graph_integrity()
        x_probe = np.array([[0.4, 1.2], [1.8, 0.5], [3.1, 2.0]], dtype=float)
        pred = th.predict_rows_detailed("dom_d", ("x", "z"), x_probe)
        assert pred.execution_status == VALID_IN_SCOPE
        return th, np.asarray(pred.values, dtype=float)

    # Order 1 (`a_mid` < `z_top`) vs Order 2 (`z_mid` > `a_top` — reverses alphabetical order!)
    th_ord1, pred1 = _build_and_upgrade_diamond("a_mid", "z_top")
    th_ord2, pred2 = _build_and_upgrade_diamond("z_mid", "a_top")

    c_map1 = th_ord1.concept_view()
    c_map2 = th_ord2.concept_view()
    assert c_map1["c_base"].version == 2 and c_map1["a_mid"].version == 2 and c_map1["z_top"].version == 2
    assert c_map2["c_base"].version == 2 and c_map2["z_mid"].version == 2 and c_map2["a_top"].version == 2
    assert c_map1["z_top"].dependency_concept_versions == {"c_base": 2, "a_mid": 2}
    assert c_map2["a_top"].dependency_concept_versions == {"c_base": 2, "z_mid": 2}
    assert np.allclose(pred1, pred2, rtol=0.0, atol=1e-12)


def test_u24_g7_rebind_is_not_revalidate_and_call_arity_finite_validation() -> None:
    """`U24-G7`: `parameter_scopes`, `validate_concept_call_arity_and_values`, and `Rebind != Revalidate`."""
    c_scoped = ConceptContract(
        concept_id="c_sc",
        version=1,
        input_roles=("__a0", "__a1"),
        output_role="y",
        body_ir="(p0 * __a0 + p1 * __a1)",
        parameter_names=("p0", "p1"),
        parameter_values={"p0": 1.5, "p1": -0.5},
        parameter_scopes={"p0": "shared", "p1": "domain"},
        epistemic_status="active",
    )
    assert ConceptContract.from_dict(c_scoped.to_dict()) == c_scoped
    with pytest.raises(ValueError, match="parameter_scope"):
        ConceptContract(
            concept_id="c_bad_sc",
            version=1,
            input_roles=("__a0",),
            output_role="y",
            body_ir="p0 * __a0",
            parameter_names=("p0",),
            parameter_values={"p0": 1.0},
            parameter_scopes={"p0": "planet_wide"},
        )

    # Arity & finite-value validation
    validate_concept_call_arity_and_values(c_scoped, [np.array([1.0, 2.0]), np.array([0.5, 1.5])])
    with pytest.raises(ValueError, match="expects 2 argument"):
        validate_concept_call_arity_and_values(c_scoped, [1.0])
    with pytest.raises(ValueError, match="non-finite"):
        validate_concept_call_arity_and_values(c_scoped, [np.array([1.0, np.nan]), np.array([1.0, 2.0])])
    with pytest.raises(ValueError, match=r"(?i)non-finite"):
        evaluate_basis_term("c_sc(x, z)", {"x": np.array([1.0, np.inf]), "z": np.array([0.2, 0.3])}, strict=True, concept_registry={"c_sc": c_scoped})

    # `Rebind != Revalidate`: revising upstream concept marks wormhole stale; `refresh_reverified_wormholes()`
    # without `verified=True` MUST leave wormhole as `"candidate"` without certified cross-domain transport!
    th = GlobalTheoryState()
    c1 = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 1.0},
        parameter_constraints={"p0": (0.01, 20.0)},
        epistemic_status="active",
    )
    th.register_concept_node(c1)
    eng = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, concept_evolution_enabled=True)
    _, wh_init = eng._bind_domain_node_to_concept(
        th,
        contract=c1,
        target_id="inst_1",
        domain="d1",
        in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
        out_map={"scale": 3.0, "shift": 0.0},
        morphism_kind="affine_scale",
        hop_rmse=0.01,
        tolerance=0.05,
        step_index=0,
        donor_rows=10,
        source_evidence_ids=["ev_0"],
    )
    assert wh_init.epistemic_status == "validated"
    assert wh_init.has_certified_cross_domain_transport is True

    th.revise_concept_version("c_01", replace(c1, parameter_values={"p0": 2.5}), auto_upgrade_dependents=True)
    assert th.wormholes[wh_init.wormhole_id].epistemic_status == "stale_requires_reverify"

    # Unverified rebind -> `candidate`, `guarantees_valid == False`, `has_certified_cross_domain_transport == False`!
    th.refresh_reverified_wormholes()
    wh_rebound = th.wormholes[wh_init.wormhole_id]
    assert wh_rebound.epistemic_status == "candidate"
    assert wh_rebound.has_certified_cross_domain_transport is False
    assert wh_rebound.preservation_contract.get("guarantees_valid") is False

    # Explicit post-verification promotion restores `validated`
    th.refresh_reverified_wormholes(verified=True)
    assert th.wormholes[wh_init.wormhole_id].epistemic_status == "validated"
    assert th.wormholes[wh_init.wormhole_id].has_certified_cross_domain_transport is True


def test_u24_g6_host_only_provenance_and_patch_authority() -> None:
    """`U24-G6`: Untrusted external patches cannot forge `source_evidence_ids` or hijack shared concepts via `LocalRefit`."""
    def _spoofing_proposer(pub_th: GlobalTheoryState, pub_obs: WorldObservation, diag: Any, blk: Any) -> list[TheoryPatch]:
        base = pub_th.theory_sha256()
        if pub_obs.step_index == 0:
            return [
                TheoryPatch(
                    base_theory_sha256=base,
                    operation="InventOperator",
                    domain=pub_obs.domain,
                    feature_role_map={"__a0": "x"},
                    concept_spec={
                        "concept_id": "c_shared",
                        "version": 1,
                        "input_roles": ["__a0"],
                        "output_role": "y",
                        "body_ir": "((1.0 - exp(-p0 * __a0)) * exp(-p1 * __a0))",
                        "parameter_names": ["p0", "p1"],
                        "parameter_values": {"p0": 1.2, "p1": 0.3},
                        "parameter_constraints": {"p0": [0.05, 20.0], "p1": [0.05, 20.0]},
                        "source_evidence_ids": ["FORGED_EVIDENCE_999", "FAKE_DONOR_42"],
                        "verification_receipt_ids": ["FORGED_RECEIPT_77"],
                    },
                )
            ]
        # Step 1: Malicious `LocalRefit` trying to mutate shared `c_shared`!
        return [
            TheoryPatch(
                base_theory_sha256=base,
                operation="LocalRefit",
                domain=pub_obs.domain,
                feature_role_map={"__a0": "x"},
                concept_spec={
                    "concept_id": "c_shared",
                    "version": 2,
                    "input_roles": ["__a0"],
                    "output_role": "y",
                    "body_ir": "(__a0 ** 2)",
                },
            )
        ]

    _spoofing_proposer.replay_callback_id = "u24_spoof_prop_v1"  # type: ignore[attr-defined]
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        external_proposer=_spoofing_proposer,
    )
    th = GlobalTheoryState()
    x0 = np.linspace(0.1, 3.5, 18).reshape(-1, 1)
    y0 = 7.0 * (1.0 - np.exp(-1.3 * x0[:, 0])) * np.exp(-0.35 * x0[:, 0])
    obs0 = _obs("real_ev_0", 0, "d0", ("x",), x0, y0, tol=0.06)
    rep0 = eng.hegel_step(th, obs0)
    assert rep0.contradiction_resolved is True
    c_live = th.concept_view()["c_shared"]
    assert "FORGED_EVIDENCE_999" not in c_live.source_evidence_ids
    assert "FAKE_DONOR_42" not in c_live.source_evidence_ids
    assert c_live.source_evidence_ids == ("real_ev_0",)
    assert c_live.verification_receipt_ids == ()

    # Step 1: `LocalRefit` hijack attempt on `c_shared` is rejected fail-closed; `c_shared` stays v1 intact!
    obs1 = _obs("real_ev_1", 1, "d1", ("x",), x0[:6], 2.5 * x0[:6, 0] + 1.0, tol=0.06)
    rep1 = eng.hegel_step(th, obs1)
    assert rep1.contradiction_resolved is True
    assert th.concept_view()["c_shared"].version == 1
    assert "exp" in th.concept_view()["c_shared"].body_ir


def test_u24_g5_retrospective_relifting_late_identifiable_4domain_and_false_commonality() -> None:
    """`U24-G5` Crown Jewel: Late-Identifiable 4-domain world + false-commonality isolation."""
    # True underlying base mechanism across `dom_0..dom_3`:
    #   g*(u) = (1 - exp(-1.4 * u)) * exp(-0.45 * u)
    # On small u in [0.02, 0.14], g*(u) ≈ 1.4 * u (statistically indistinguishable from linear within tol=0.055)!
    def g_bateman(u: np.ndarray) -> np.ndarray:
        return (1.0 - np.exp(-1.4 * u)) * np.exp(-0.45 * u)

    u_small = np.linspace(0.02, 0.14, 10)
    obs_d0_early = _obs("li_d0_early", 0, "dom_0", ("x0",), u_small.reshape(-1, 1), 6.0 * g_bateman(u_small), tol=0.055)
    obs_d1_early = _obs("li_d1_early", 1, "dom_1", ("x1",), u_small.reshape(-1, 1), 8.5 * g_bateman(u_small), tol=0.055)

    rng = np.random.default_rng(123)
    u2_s = rng.uniform(0.02, 0.14, size=14)
    z2_s = rng.uniform(0.2, 2.2, size=14)
    obs_d2_early = _obs(
        "li_d2_early", 2, "dom_2", ("x2", "z2"), np.column_stack([u2_s, z2_s]), (5.0 + 2.2 * z2_s) * g_bateman(u2_s), tol=0.06
    )

    u3_s = rng.uniform(0.02, 0.14, size=14)
    z3_s = rng.uniform(0.2, 1.8, size=14)
    obs_d3_early = _obs(
        "li_d3_early", 3, "dom_3", ("x3", "z3"), np.column_stack([u3_s, z3_s]), (6.5 - 1.8 * z3_s) * g_bateman(u3_s), tol=0.06
    )

    # 5th domain `dom_false` (`u2_d` false-commonality negative control: convex quadratic y = 2.0*xf + 3.2*xf^2!)
    xf = np.linspace(0.10, 1.30, 12).reshape(-1, 1)
    yf = 2.0 * xf[:, 0] + 3.2 * (xf[:, 0] ** 2)
    obs_dfalse = _obs("li_dfalse", 4, "dom_false", ("xf",), xf, yf, tol=0.06)

    # Step 5: Large-x refutation arrives ONLY on `dom_0` (`x0 in [0.45, 3.6]`)!
    u0_hi = np.linspace(0.45, 3.60, 16).reshape(-1, 1)
    obs_d0_refute = _obs("li_d0_refute", 5, "dom_0", ("x0",), u0_hi, 6.0 * g_bateman(u0_hi[:, 0]), tol=0.055)

    # Unseen large-x OOD probes on `dom_1`, `dom_2`, `dom_3`, and `dom_false`!
    x1_ood = np.array([[1.2], [2.0], [2.8], [3.5]], dtype=float)
    y1_ood = 8.5 * g_bateman(x1_ood[:, 0])
    x2_ood = np.array([[1.1, 0.5], [1.9, 1.8], [2.7, 0.9], [3.4, 2.1]], dtype=float)
    y2_ood = (5.0 + 2.2 * x2_ood[:, 1]) * g_bateman(x2_ood[:, 0])
    x3_ood = np.array([[1.2, 0.4], [2.1, 1.5], [2.9, 0.8], [3.5, 1.7]], dtype=float)
    y3_ood = (6.5 - 1.8 * x3_ood[:, 1]) * g_bateman(x3_ood[:, 0])
    xf_ood = np.array([[1.5], [1.8]], dtype=float)
    yf_ood = 2.0 * xf_ood[:, 0] + 3.2 * (xf_ood[:, 0] ** 2)

    stream = (obs_d0_early, obs_d1_early, obs_d2_early, obs_d3_early, obs_dfalse, obs_d0_refute)

    # Arm C (`Explicit_Cascade`, `retrospective_relifting_enabled=False`): only `dom_0` gets nonlinear law!
    eng_c = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
        retrospective_relifting_enabled=False,
    )
    th_c = GlobalTheoryState()
    for s_obs in stream:
        rep_c = eng_c.hegel_step(th_c, s_obs)
        assert rep_c.contradiction_resolved is True
        assert rep_c.historical_retention_rate == 1.0

    # Arm D (`Full_Dialectical_Retrospective`, `retrospective_relifting_enabled=True` — test in `open_dialectical` live-patch mode too!)
    def _live_bateman_proposer(pub_th: GlobalTheoryState, pub_obs: WorldObservation, diag: Any, blk: Any) -> list[TheoryPatch]:
        if pub_obs.evidence_id != "li_d0_refute":
            return []
        # Verify 2-direction blanket exposed `dom_1`, `dom_2`, `dom_3` in `b_inspect_nodes` WITHOUT `b_verify_nodes`!
        assert blk is not None
        inspect_doms = {pub_th.nodes[nid].domain for nid in blk.b_inspect_nodes if nid in pub_th.nodes}
        verify_doms = {pub_th.nodes[nid].domain for nid in blk.b_verify_nodes if nid in pub_th.nodes}
        assert {"dom_1", "dom_2", "dom_3"} <= inspect_doms
        assert "dom_2" not in verify_doms
        # GPT proposes ONLY the `dom_0` Generalize law — host `_propose_retrospective_relifting` lifts across 4 domains!
        return [
            TheoryPatch(
                base_theory_sha256=pub_th.theory_sha256(),
                operation="Generalize",
                domain="dom_0",
                target_node_ids=tuple(nd.node_id for nd in pub_th.active_nodes("dom_0")),
                proposed_expression="a * (1.0 - exp(-k * x0)) * exp(-d * x0)",
                linear_parameters=("a",),
                nonlinear_parameters=("k", "d"),
                parameter_constraints={"a": (-50.0, 50.0), "k": (0.05, 20.0), "d": (0.05, 20.0)},
            )
        ]

    _live_bateman_proposer.replay_callback_id = "u24_live_bateman_v1"  # type: ignore[attr-defined]
    eng_d = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
        retrospective_relifting_enabled=True,
        external_proposer=_live_bateman_proposer,
    )
    assert eng_d.resolved_concept_proposal_mode == "open_dialectical"
    th_d = GlobalTheoryState()
    for s_obs in stream:
        rep_d = eng_d.hegel_step(th_d, s_obs)
        assert rep_d.contradiction_resolved is True
        assert rep_d.historical_retention_rate == 1.0

    # Verify Arm D created both `C_1` (Bateman) and `C_2(C_1)` (affine modulation) and left `dom_false` uncorrupted!
    concepts_d = th_d.concept_view()
    assert len(concepts_d) >= 2
    assert any(len(c.dependency_concept_versions) == 1 for c in concepts_d.values())
    dfalse_active = th_d.active_nodes("dom_false")[0]
    assert not dfalse_active.metadata.get("bound_concept_versions")

    rmse_d_dom1 = float(np.sqrt(np.mean((y1_ood - th_d.predict_rows_detailed("dom_1", ("x1",), x1_ood).values) ** 2)))
    rmse_d_dom2 = float(np.sqrt(np.mean((y2_ood - th_d.predict_rows_detailed("dom_2", ("x2", "z2"), x2_ood).values) ** 2)))
    rmse_d_dom3 = float(np.sqrt(np.mean((y3_ood - th_d.predict_rows_detailed("dom_3", ("x3", "z3"), x3_ood).values) ** 2)))
    rmse_d_false = float(np.sqrt(np.mean((yf_ood - th_d.predict_rows_detailed("dom_false", ("xf",), xf_ood).values) ** 2)))

    rmse_c_dom2 = float(np.sqrt(np.mean((y2_ood - th_c.predict_rows_detailed("dom_2", ("x2", "z2"), x2_ood).values) ** 2)))
    rmse_c_dom3 = float(np.sqrt(np.mean((y3_ood - th_c.predict_rows_detailed("dom_3", ("x3", "z3"), x3_ood).values) ** 2)))

    assert rmse_d_dom1 <= 0.12
    assert rmse_d_dom2 <= 0.15
    assert rmse_d_dom3 <= 0.15
    assert rmse_d_false <= 0.08  # False-commonality control stayed intact!
    assert rmse_c_dom2 > 5.0 and rmse_c_dom3 > 5.0  # Explicit cascade without relifting fails Late-Identifiable OOD!


def test_u24_g8_g9_m11_m12_shared_eligibility_stop_guard_and_replay_config_matrix(tmp_path: Path) -> None:
    """`U24-G8` & `U24-G9`: M12 structural-competition early-stop guard + `m12_replay_config_v4` U2.4 mutation matrix."""
    # 1. Replay config legacy invariance & U2.4 mutation matrix
    eng_leg_v3 = DialecticalRevisionEngine(arm="FullHegel", use_blanket=True)
    cfg_v3 = extract_engine_replay_config(eng_leg_v3)
    assert cfg_v3["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION
    assert "concept_proposal_mode" not in cfg_v3

    eng_leg_u2 = DialecticalRevisionEngine(
        arm="FullHegel", epistemic_scoring_mode="corroboration_aware", concept_evolution_enabled=True
    )
    cfg_u2 = extract_engine_replay_config(eng_leg_u2)
    assert cfg_u2["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION_V4
    assert "concept_proposal_mode" not in cfg_u2  # Legacy v4 digest preserved when U2.4 flags at defaults!

    base_u24 = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_proposal_mode="open_dialectical",
        retrospective_relifting_enabled=True,
        public_noise_scale_ratio=0.20,
    )
    cfg_base = extract_engine_replay_config(base_u24)
    assert cfg_base["config_supported_for_exact_replay"] is True
    assert cfg_base["epistemic_scoring_mode"] == UNIFIED_NLL_MDL_MODE
    assert cfg_base["concept_proposal_mode"] == "open_dialectical"
    assert cfg_base["retrospective_relifting_enabled"] is True
    dig_base = compute_replay_config_digest(execution_config=cfg_base)

    for mut_patch in (
        {"concept_proposal_mode": "deterministic_grammar"},
        {"retrospective_relifting_enabled": False},
        {"public_noise_scale_ratio": 0.15},
        {"epistemic_scoring_mode": "corroboration_aware"},
    ):
        raw_m = {k: v for k, v in cfg_base.items() if k != "config_schema_version"}
        raw_m.update(mut_patch)
        norm_m = normalize_replay_execution_config(raw_m)
        assert norm_m["config_supported_for_exact_replay"] is True
        assert compute_replay_config_digest(execution_config=norm_m) != dig_base

    # Invalid U2.4 config values fail closed
    bad_cfg = normalize_replay_execution_config({**cfg_base, "public_noise_scale_ratio": -0.5})
    assert bad_cfg["config_supported_for_exact_replay"] is False

    # 2. M12 `PolicyGuidedRevisionEngine` structural-competition guard (`U24-G8`):
    # Even if static family order puts `Specialize` FIRST (`guided_family_budget=1`), `has_structural_competition_signal`
    # prevents premature stop on `Specialize` so `Generalize` wins with unified law!
    s_lo = np.linspace(0.1, 0.3, 10).reshape(-1, 1)
    s_hi = np.linspace(0.8, 3.2, 14).reshape(-1, 1)
    w_train = [
        _obs("tr_0", 0, "d_tr", ("v",), s_lo, 3.0 * s_lo[:, 0] + 0.8 * (s_lo[:, 0] ** 2), tol=0.06),
        _obs("tr_1", 1, "d_tr", ("v",), s_hi, 3.0 * s_hi[:, 0] + 0.8 * (s_hi[:, 0] ** 2), tol=0.06),
    ]
    snaps, _, _ = collect_policy_training_dataset(
        [w_train],
        jsonl_path=tmp_path / "u24_pol.jsonl",
        engine_kwargs={"epistemic_scoring_mode": UNIFIED_NLL_MDL_MODE, "concept_evolution_enabled": True},
    )
    pol = LearnedRevisionPolicy.fit(snaps, policy_objective_mode="cost_normalized_roi", training_seed_tag="u24_s")

    eng_guided_base = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
    )
    # Force adversarial static order putting `Specialize` BEFORE `Generalize` with `guided_family_budget=1`!
    guided_adv = PolicyGuidedRevisionEngine(
        eng_guided_base,
        mode="static_heuristic",
        learned_policy=pol,
        guided_family_budget=1,
        static_family_order=("Specialize", "LocalExpr", "LocalRefit", "Generalize", "Unify", "Collapse", "AncestorReweight", "Reground", "Merge"),
    )
    th_g = GlobalTheoryState()
    obs_g0 = _obs("g_0", 0, "d_g", ("v",), np.linspace(0.05, 0.20, 10).reshape(-1, 1), 4.0 * np.linspace(0.05, 0.20, 10) / (1.0 + 1.5 * np.linspace(0.05, 0.20, 10)), tol=0.06)
    obs_g1 = _obs("g_1", 1, "d_g", ("v",), np.linspace(0.80, 3.50, 14).reshape(-1, 1), 4.0 * np.linspace(0.80, 3.50, 14) / (1.0 + 1.5 * np.linspace(0.80, 3.50, 14)), tol=0.06)
    guided_adv.hegel_step(th_g, obs_g0)
    rep_g1 = guided_adv.hegel_step(th_g, obs_g1)
    assert rep_g1.contradiction_resolved is True
    assert "Generalize" in guided_adv.telemetry_log[-1]["visited_families"]
    assert rep_g1.chosen_action in {"Generalize", "InventOperator"}


def test_u24_g5_multifeature_distractors_and_guarded_single_node_relifting() -> None:
    """`U24-G5`: Relifting identifies driver/modulator columns across 2D/3D distractor domains & guarded single-node domains."""
    rng = np.random.default_rng(202612)

    def g_pexp(u: np.ndarray) -> np.ndarray:
        return 4.2 * u * np.exp(-0.65 * u)

    u0 = np.linspace(0.02, 0.15, 18)
    u1 = np.linspace(0.02, 0.15, 18)
    u2 = rng.uniform(0.02, 0.15, size=22)
    v2 = rng.uniform(0.30, 2.00, size=22)
    u3 = np.array([0.03, 0.06, 0.09, 0.12, 0.14, 0.16])
    v3 = np.array([0.35, 1.75, 0.55, 1.95, 1.10, 1.45])
    d3 = np.array([0.70, -0.55, 0.85, -0.40, 0.25, -0.15])
    u_ref = np.linspace(0.60, 5.50, 28)

    stream = (
        _obs("mf_0", 0, "dom_0", ("f_drv", "f_dist"), np.column_stack([u0, rng.uniform(-0.4, 0.4, 18)]), g_pexp(u0), tol=0.06),
        _obs("mf_1", 1, "dom_1", ("r_dist", "r_drv"), np.column_stack([rng.uniform(-0.4, 0.4, 18), u1]), 1.45 * g_pexp(u1), tol=0.065),
        _obs("mf_2", 2, "dom_2", ("s_u", "s_v"), np.column_stack([u2, v2]), 1.2 * g_pexp(u2) * (1.0 + 0.85 * v2), tol=0.075),
        _obs("mf_3", 3, "dom_3", ("q_dist", "q_u", "q_v"), np.column_stack([d3, u3, v3]), 1.3 * g_pexp(u3) * (1.0 + 0.85 * v3), tol=0.08),
        _obs("mf_4", 4, "dom_0", ("f_drv", "f_dist"), np.column_stack([u_ref, rng.uniform(-0.4, 0.4, 28)]), g_pexp(u_ref), tol=0.05),
    )

    eng_d = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
        retrospective_relifting_enabled=True,
        concept_proposal_mode="deterministic_grammar",
    )
    th = GlobalTheoryState()
    for s_obs in stream:
        rep = eng_d.hegel_step(th, s_obs)
        assert rep.contradiction_resolved is True

    u_pr = np.linspace(2.4, 5.0, 16)
    v_pr = np.linspace(0.5, 1.9, 16)
    p1 = th.predict_rows_detailed("dom_1", ("r_dist", "r_drv"), np.column_stack([np.zeros(16), u_pr]))
    p2 = th.predict_rows_detailed("dom_2", ("s_u", "s_v"), np.column_stack([u_pr, v_pr]))
    p3 = th.predict_rows_detailed("dom_3", ("q_dist", "q_u", "q_v"), np.column_stack([np.sin(u_pr), u_pr, v_pr]))
    assert p1.execution_status == VALID_IN_SCOPE and float(np.sqrt(np.mean((1.45 * g_pexp(u_pr) - p1.values) ** 2))) <= 0.08
    assert p2.execution_status == VALID_IN_SCOPE and float(np.sqrt(np.mean((1.2 * g_pexp(u_pr) * (1.0 + 0.85 * v_pr) - p2.values) ** 2))) <= 0.11
    assert p3.execution_status == VALID_IN_SCOPE and float(np.sqrt(np.mean((1.3 * g_pexp(u_pr) * (1.0 + 0.85 * v_pr) - p3.values) ** 2))) <= 0.12

