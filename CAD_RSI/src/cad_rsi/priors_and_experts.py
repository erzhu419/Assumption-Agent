"""Human scientific priors and Layer-1 / Layer-2 expert assets for CAD-RSI Kill-Gate.

Provides:
  - PriorContract construction (with Gate A formula stripping)
  - Layer 1 ExpertGrammar (inverse structural grammar, Gate A invariant, never embeds Gate C unseen triples)
  - Layer 2 HistoryTransition trajectories (textbook history preserved under Gate B counterfactuals;
    includes survivorship-biased historical entries)
  - Compositional grammar scoring and trajectory-guided revision proposal
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from cad_rsi.types import (
    ExpertGrammar,
    FittedHypothesis,
    GateMode,
    HistoryTransition,
    MechanismSpec,
    PriorContract,
    PriorQuality,
    RevisionOperator,
)
from cad_rsi.worlds import Microworld


# =============================================================================
# Prior Contracts
# =============================================================================

_BASE_PRIOR_META: dict[str, dict[str, Any]] = {
    "world_a_dynamics": {
        "normal_mech": "a_base_harmonic",
        "normal_name": "Damped Harmonic Oscillator Law",
        "normal_text": "a = -k*x - gamma*v",
        "wrong_mech": "a_wrong_positive_spring",
        "wrong_name": "Self-Amplifying Linear Spring Law",
        "wrong_text": "a = +k*x - gamma*v",
        "abstract_base": {
            "domain_type": "second_order_kinematics",
            "input_roles": ("displacement", "velocity", "time"),
            "output_role": "acceleration",
            "symmetry": "odd_in_state",
            "order": 1,
        },
    },
    "world_b_eos": {
        "normal_mech": "b_ideal_gas",
        "normal_name": "Ideal Gas Equation of State",
        "normal_text": "P = n*R*T/V",
        "wrong_mech": "b_wrong_linear_v",
        "wrong_name": "Linear-Volume Thermal Pressure Law",
        "wrong_text": "P = k1*V + k2*T",
        "abstract_base": {
            "domain_type": "thermodynamic_eos",
            "input_roles": ("molar_volume", "temperature"),
            "output_role": "pressure",
            "monotonicity": "inverse_volume_linear_temp",
            "order": 1,
        },
    },
    "world_c_growth": {
        "normal_mech": "c_base_logistic",
        "normal_name": "Verhulst Logistic Growth Law",
        "normal_text": "dx/dt = r*x*(1 - x/K)",
        "wrong_mech": "c_wrong_exponential",
        "wrong_name": "Malthusian Exponential Growth Law",
        "wrong_text": "dx/dt = r*x",
        "abstract_base": {
            "domain_type": "population_dynamics",
            "input_roles": ("density", "time"),
            "output_role": "growth_rate",
            "equilibrium": "quadratic_carrying_capacity",
            "order": 2,
        },
    },
}


def build_prior_contracts(
    world: Microworld,
    prior_quality: PriorQuality,
    gate_mode: GateMode,
) -> list[PriorContract]:
    """Build scoped human PriorContract(s) for a microworld and prior quality.

    Under GATE_A_FORMULA_STRIPPED, formula_name and formula_text are strictly stripped to "".
    """
    meta = _BASE_PRIOR_META[world.world_id]
    _, _, true_valid_scopes = world.ground_truth_spec(prior_quality, gate_mode)
    claimed_scopes = tuple(s.scope_id for s in world.scopes)

    if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
        mech_id = meta["wrong_mech"]
        formula_name = meta["wrong_name"]
        formula_text = meta["wrong_text"]
        constraint_kind = "sign_bound"
        tolerance = 0.25
        is_hard_axiom = False
    elif prior_quality == PriorQuality.OUTDATED:
        mech_id = meta["normal_mech"]
        formula_name = meta["normal_name"]
        formula_text = meta["normal_text"]
        constraint_kind = "formula_lock"
        tolerance = 0.20
        is_hard_axiom = False
    else:
        mech_id = meta["normal_mech"]
        formula_name = meta["normal_name"]
        formula_text = meta["normal_text"]
        constraint_kind = "linear_limit"
        tolerance = 0.25
        is_hard_axiom = False

    spec = world.get_mechanism_spec(mech_id)

    if gate_mode == GateMode.GATE_A_FORMULA_STRIPPED:
        formula_name = ""
        formula_text = ""

    abstract_sig = dict(meta["abstract_base"])
    abstract_sig.update(
        {
            "constraint_kind": constraint_kind,
            "n_primitives": len(spec.primitives),
            "abstract_roles": spec.abstract_roles,
            "n_claimed_scopes": len(claimed_scopes),
        }
    )

    contract = PriorContract(
        prior_id=f"{world.world_id}_prior_0",
        world_id=world.world_id,
        quality=prior_quality,
        base_mech_id=mech_id,
        target_primitives=spec.primitives,
        claimed_scopes=claimed_scopes,
        true_valid_scopes=true_valid_scopes,
        constraint_kind=constraint_kind,
        tolerance=tolerance,
        is_hard_axiom=is_hard_axiom,
        formula_name=formula_name,
        formula_text=formula_text,
        abstract_signature=abstract_sig,
        mapping_corrupted=False,
    )
    return [contract]


# =============================================================================
# Layer 1: Expert Inverse Theory Grammar
# =============================================================================


def build_expert_grammar(world: Microworld, gate_mode: GateMode) -> ExpertGrammar:
    """Construct Layer 1 structural grammar over domain primitives.

    Guarantees:
      - stripped_of_formulas=True under GATE_A_FORMULA_STRIPPED
      - score_candidate_with_grammar() is bitwise identical under STANDARD and Gate A
      - NEVER embeds Gate C 3-primitive unseen composites as templates or pair cliques
    """
    stripped = gate_mode == GateMode.GATE_A_FORMULA_STRIPPED

    if world.world_id == "world_a_dynamics":
        primitive_weights = {
            "linear_restoring": 0.95,
            "linear_damping": 0.90,
            "cubic_restoring": 0.88,
            "quadratic_drag": 0.88,
            "harmonic_drive": 0.85,
            "velocity_threshold_damping": 0.82,
            "counterfactual_softening": 0.78,
            "positive_restoring": 0.12,
            "constant_drag": 0.18,
        }
        # Only textbook 2-primitive pairs; ZERO pairs among Gate C unseen triples.
        pair_cooccurrence = {
            ("linear_restoring", "linear_damping"): 0.95,
            ("linear_restoring", "cubic_restoring"): 0.85,
            ("linear_damping", "quadratic_drag"): 0.85,
            ("linear_restoring", "harmonic_drive"): 0.75,
            ("linear_damping", "velocity_threshold_damping"): 0.70,
            ("linear_restoring", "counterfactual_softening"): 0.65,
        }
        role_templates = (
            {
                "template_id": "a_damped_balance",
                "required_roles": ("state_restoring", "rate_damping"),
                "bonus": 0.18,
            },
            {
                "template_id": "a_physical_extensions",
                "any_roles": (
                    "cubic_nonlinearity",
                    "quadratic_dissipation",
                    "periodic_forcing",
                    "threshold_dissipation",
                    "softening_nonlinearity",
                ),
                "forbidden_roles": ("destabilizing_feedback", "constant_friction"),
                "bonus": 0.22,
            },
        )
    elif world.world_id == "world_b_eos":
        primitive_weights = {
            "ideal_pv": 0.95,
            "excluded_volume": 0.92,
            "vdw_attraction": 0.88,
            "virial_cubic": 0.86,
            "counterfactual_repulsion": 0.82,
            "linear_v_pressure": 0.12,
            "inverse_t_pressure": 0.15,
        }
        # Only textbook pairs; NEVER (excluded_volume, virial_cubic), (vdw_attraction, virial_cubic),
        # or (counterfactual_repulsion, virial_cubic).
        pair_cooccurrence = {
            ("ideal_pv", "vdw_attraction"): 0.80,
            ("excluded_volume", "vdw_attraction"): 0.92,
            ("ideal_pv", "virial_cubic"): 0.82,
            ("ideal_pv", "counterfactual_repulsion"): 0.70,
            ("excluded_volume", "counterfactual_repulsion"): 0.72,
        }
        role_templates = (
            {
                "template_id": "b_compressibility_base",
                "any_roles": ("ideal_gas_scaling", "hard_core_exclusion"),
                "forbidden_roles": ("unphysical_volume_growth", "unphysical_thermal_inversion"),
                "bonus": 0.18,
            },
            {
                "template_id": "b_intermolecular_corrections",
                "any_roles": ("attractive_cohesion", "cubic_virial_term", "repulsive_anomaly"),
                "forbidden_roles": ("unphysical_volume_growth", "unphysical_thermal_inversion"),
                "bonus": 0.22,
            },
        )
    elif world.world_id == "world_c_growth":
        primitive_weights = {
            "linear_growth": 0.95,
            "logistic_saturation": 0.90,
            "allee_threshold": 0.88,
            "power_saturation": 0.88,
            "seasonal_capacity": 0.85,
            "harvest_shock": 0.84,
            "exponential_only": 0.15,
            "constant_rate": 0.12,
        }
        # Only textbook pairs; ZERO pairs among {allee_threshold, power_saturation, seasonal_capacity, harvest_shock}.
        pair_cooccurrence = {
            ("linear_growth", "logistic_saturation"): 0.95,
            ("linear_growth", "allee_threshold"): 0.85,
            ("linear_growth", "power_saturation"): 0.85,
            ("logistic_saturation", "seasonal_capacity"): 0.75,
            ("logistic_saturation", "harvest_shock"): 0.75,
        }
        role_templates = (
            {
                "template_id": "c_bounded_growth",
                "required_roles": ("intrinsic_growth", "quadratic_saturation"),
                "bonus": 0.18,
            },
            {
                "template_id": "c_ecological_feedbacks",
                "any_roles": (
                    "critical_threshold",
                    "power_law_saturation",
                    "seasonal_forcing",
                    "external_extraction",
                ),
                "forbidden_roles": ("unbounded_growth", "density_independent_drift"),
                "bonus": 0.22,
            },
        )
    else:
        raise KeyError(f"Unsupported world_id '{world.world_id}'")

    return ExpertGrammar(
        world_id=world.world_id,
        primitive_weights=primitive_weights,
        pair_cooccurrence=pair_cooccurrence,
        role_templates=role_templates,
        stripped_of_formulas=stripped,
    )


def score_candidate_with_grammar(spec: MechanismSpec, grammar: ExpertGrammar) -> float:
    """Compute strictly positive compositional grammar score for a MechanismSpec.

    Invariant to Gate A formula stripping: depends strictly on primitives,
    pair co-occurrence, and abstract roles (never formula names or descriptions).
    """
    prims = spec.primitives
    if not prims:
        return 1e-4

    # 1. Compositional primitive quality (geometric mean -> rewards all-valid composites,
    #    including Gate C unseen 3-primitive compositions!)
    weights = [max(float(grammar.primitive_weights.get(p, 0.25)), 1e-4) for p in prims]
    base_score = float(np.exp(np.mean(np.log(weights))))

    # 2. Pairwise co-occurrence bonus (modest, never swamps compositional base_score)
    pair_bonus = 0.0
    if len(prims) >= 2:
        pairs = list(combinations(prims, 2))
        pair_vals = [
            float(
                grammar.pair_cooccurrence.get(
                    (a, b), grammar.pair_cooccurrence.get((b, a), 0.0)
                )
            )
            for a, b in pairs
        ]
        pair_bonus = 0.20 * float(np.mean(pair_vals))

    # 3. Abstract role-template compatibility & forbidden-role penalty
    role_set = set(spec.abstract_roles)
    role_bonus = 0.0
    penalty_mult = 1.0
    for tpl in grammar.role_templates:
        forbidden = set(tpl.get("forbidden_roles", ()))
        if forbidden and (role_set & forbidden):
            penalty_mult *= 0.35
            continue
        req = set(tpl.get("required_roles", ()))
        if req and req.issubset(role_set):
            role_bonus += float(tpl.get("bonus", 0.1))
        any_r = set(tpl.get("any_roles", ()))
        if any_r:
            overlap = len(role_set & any_r)
            if overlap > 0:
                role_bonus += float(tpl.get("bonus", 0.1)) * (
                    overlap / max(len(role_set), 1)
                )

    total = (base_score + pair_bonus + role_bonus) * penalty_mult
    return float(max(total, 1e-4))


# =============================================================================
# Layer 2: Scientific History Dialectical Revision Trajectories
# =============================================================================


def build_history_trajectories(
    world: Microworld, gate_mode: GateMode
) -> list[HistoryTransition]:
    """Build Layer 2 textbook scientific-history revision trajectories.

    NOTE (Anti-Memorization Gate B):
    Under GATE_B_COUNTERFACTUAL_HISTORY, historical trajectories remain strictly
    textbook history (NOT leaked counterfactual ground truth), testing whether
    adaptive arms override textbook history when empirical evidence contradicts it.
    Includes explicit is_survivorship_biased=True entries.
    """
    _ = gate_mode  # Deliberately NOT conditioned on Gate B counterfactual truth!

    if world.world_id == "world_a_dynamics":
        return [
            HistoryTransition(
                traj_id="hist_a_quad_drag",
                world_id=world.world_id,
                from_primitives=("linear_restoring", "linear_damping"),
                anomaly_signature="high_scope_residual",
                scope_pattern="high_regime_only",
                operator=RevisionOperator.APPROXIMATION_ELEVATION,
                added_primitives=("quadratic_drag",),
                removed_primitives=(),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_a_cubic_duffing",
                world_id=world.world_id,
                from_primitives=("linear_restoring", "linear_damping"),
                anomaly_signature="nonlinear_growth",
                scope_pattern="boundary_only",
                operator=RevisionOperator.STRUCTURAL_COMPOSITION,
                added_primitives=("cubic_restoring",),
                removed_primitives=(),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_a_harmonic_drive",
                world_id=world.world_id,
                from_primitives=("linear_restoring", "linear_damping"),
                anomaly_signature="periodic_residual",
                scope_pattern="boundary_only",
                operator=RevisionOperator.LATENT_VAR_INTRO,
                added_primitives=("harmonic_drive",),
                removed_primitives=(),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_a_replace_wrong_spring",
                world_id=world.world_id,
                from_primitives=("positive_restoring", "linear_damping"),
                anomaly_signature="sign_flip",
                scope_pattern="global",
                operator=RevisionOperator.MECHANISM_REPLACEMENT,
                added_primitives=("linear_restoring",),
                removed_primitives=("positive_restoring",),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_a_survivorship_duffing",
                world_id=world.world_id,
                from_primitives=("linear_restoring", "linear_damping"),
                anomaly_signature="high_scope_residual",
                scope_pattern="global",
                operator=RevisionOperator.STRUCTURAL_COMPOSITION,
                added_primitives=("cubic_restoring",),
                removed_primitives=(),
                is_counterfactual=False,
                is_survivorship_biased=True,
            ),
        ]

    if world.world_id == "world_b_eos":
        return [
            HistoryTransition(
                traj_id="hist_b_vdw_elevation",
                world_id=world.world_id,
                from_primitives=("ideal_pv",),
                anomaly_signature="high_scope_residual",
                scope_pattern="high_regime_only",
                operator=RevisionOperator.APPROXIMATION_ELEVATION,
                added_primitives=("excluded_volume", "vdw_attraction"),
                removed_primitives=("ideal_pv",),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_b_virial_expansion",
                world_id=world.world_id,
                from_primitives=("ideal_pv",),
                anomaly_signature="nonlinear_growth",
                scope_pattern="boundary_only",
                operator=RevisionOperator.STRUCTURAL_COMPOSITION,
                added_primitives=("virial_cubic",),
                removed_primitives=(),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_b_scope_restrict_excl",
                world_id=world.world_id,
                from_primitives=("ideal_pv",),
                anomaly_signature="saturation_mismatch",
                scope_pattern="boundary_only",
                operator=RevisionOperator.SCOPE_RESTRICTION,
                added_primitives=("excluded_volume",),
                removed_primitives=("ideal_pv",),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_b_replace_linear_v",
                world_id=world.world_id,
                from_primitives=("linear_v_pressure",),
                anomaly_signature="sign_flip",
                scope_pattern="global",
                operator=RevisionOperator.MECHANISM_REPLACEMENT,
                added_primitives=("ideal_pv",),
                removed_primitives=("linear_v_pressure",),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_b_survivorship_attraction",
                world_id=world.world_id,
                from_primitives=("ideal_pv",),
                anomaly_signature="high_scope_residual",
                scope_pattern="global",
                operator=RevisionOperator.APPROXIMATION_ELEVATION,
                added_primitives=("vdw_attraction",),
                removed_primitives=(),
                is_counterfactual=False,
                is_survivorship_biased=True,
            ),
        ]

    if world.world_id == "world_c_growth":
        return [
            HistoryTransition(
                traj_id="hist_c_allee_threshold",
                world_id=world.world_id,
                from_primitives=("linear_growth", "logistic_saturation"),
                anomaly_signature="low_scope_residual",
                scope_pattern="low_regime_only",
                operator=RevisionOperator.SYMMETRY_BREAKING,
                added_primitives=("allee_threshold",),
                removed_primitives=(),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_c_power_saturation",
                world_id=world.world_id,
                from_primitives=("linear_growth", "logistic_saturation"),
                anomaly_signature="saturation_mismatch",
                scope_pattern="high_regime_only",
                operator=RevisionOperator.APPROXIMATION_ELEVATION,
                added_primitives=("power_saturation",),
                removed_primitives=("logistic_saturation",),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_c_harvest_intro",
                world_id=world.world_id,
                from_primitives=("linear_growth", "logistic_saturation"),
                anomaly_signature="high_scope_residual",
                scope_pattern="boundary_only",
                operator=RevisionOperator.LATENT_VAR_INTRO,
                added_primitives=("harvest_shock",),
                removed_primitives=(),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_c_replace_exponential",
                world_id=world.world_id,
                from_primitives=("exponential_only",),
                anomaly_signature="nonlinear_growth",
                scope_pattern="global",
                operator=RevisionOperator.MECHANISM_REPLACEMENT,
                added_primitives=("linear_growth", "logistic_saturation"),
                removed_primitives=("exponential_only",),
                is_counterfactual=False,
                is_survivorship_biased=False,
            ),
            HistoryTransition(
                traj_id="hist_c_survivorship_allee",
                world_id=world.world_id,
                from_primitives=("linear_growth", "logistic_saturation"),
                anomaly_signature="high_scope_residual",
                scope_pattern="global",
                operator=RevisionOperator.SYMMETRY_BREAKING,
                added_primitives=("allee_threshold",),
                removed_primitives=(),
                is_counterfactual=False,
                is_survivorship_biased=True,
            ),
        ]

    raise KeyError(f"Unsupported world_id '{world.world_id}'")


def propose_trajectory_revisions(
    current_hyp: FittedHypothesis,
    anomaly_signature: str,
    scope_pattern: str,
    trajectories: list[HistoryTransition],
    candidates: list[MechanismSpec],
) -> list[tuple[MechanismSpec, RevisionOperator, float]]:
    """Rank candidate mechanisms by dialectical revision alignment with history trajectories."""
    if not candidates:
        return []

    cur_prims = set(current_hyp.primitives)
    best_by_mech: dict[str, tuple[MechanismSpec, RevisionOperator, float]] = {}

    for traj in trajectories:
        # 1. Context match score between current anomaly/state and historical transition
        from_set = set(traj.from_primitives)
        from_union = max(len(cur_prims | from_set), 1)
        from_sim = len(cur_prims & from_set) / from_union

        anom_match = 1.0 if traj.anomaly_signature == anomaly_signature else 0.25
        scope_match = 1.0 if traj.scope_pattern == scope_pattern else 0.35
        bias_factor = 0.80 if traj.is_survivorship_biased else 1.0

        traj_weight = (0.35 + 0.65 * from_sim) * anom_match * scope_match * bias_factor

        target_prims = (cur_prims - set(traj.removed_primitives)) | set(traj.added_primitives)
        added_set = set(traj.added_primitives)
        removed_set = set(traj.removed_primitives)

        for spec in candidates:
            if spec.mech_id == current_hyp.mech_id and len(candidates) > 1:
                continue
            cand_prims = set(spec.primitives)
            t_union = max(len(cand_prims | target_prims), 1)
            target_jaccard = len(cand_prims & target_prims) / t_union
            added_cov = (
                len(cand_prims & added_set) / max(len(added_set), 1)
                if added_set
                else 0.0
            )
            removed_clean = 1.0 if not (cand_prims & removed_set) else 0.35

            cand_score = traj_weight * (0.10 + 0.55 * target_jaccard + 0.35 * added_cov) * removed_clean
            cand_score = float(max(cand_score, 1e-4))

            prev = best_by_mech.get(spec.mech_id)
            if prev is None or cand_score > prev[2]:
                best_by_mech[spec.mech_id] = (spec, traj.operator, cand_score)

    if not best_by_mech:
        # Fallback if trajectories list is empty
        return [
            (spec, RevisionOperator.STRUCTURAL_COMPOSITION, 1e-3)
            for spec in candidates
            if spec.mech_id != current_hyp.mech_id or len(candidates) == 1
        ]

    ranked = sorted(best_by_mech.values(), key=lambda item: (-item[2], item[0].mech_id))
    return ranked
