"""Human scientific priors and Layer-1 / Layer-2 expert assets for CAD-RSI Kill-Gate.

Round 2 Hardening:
  - build_prior_contracts() returns STRICTLY learner-facing PriorContract instances
    with quality=None, true_valid_scopes=(), mapping_corrupted=False (zero oracle leak).
  - Evaluator-only build_prior_ground_truth() separates ground truth into PriorGroundTruth.
  - Real frozen lexical RAG corpus (build_rag_corpus / retrieve_from_rag_corpus) that
    cleanly returns [] when query_text is empty under Gate A.
  - Observable residual/scope anomaly classifier (classify_observable_anomaly) covering
    100% of declared HistoryTransition vocabulary + ("no_anomaly", "none").
"""

from __future__ import annotations

import re
from dataclasses import replace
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
    PriorGroundTruth,
    PriorQuality,
    RevisionOperator,
)
from cad_rsi.worlds import Microworld, structural_token

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset({"the", "of", "and", "or", "in", "to", "a", "an", "law", "with", "for"})


# =============================================================================
# Learner-Facing Prior Contracts & Evaluator-Only PriorGroundTruth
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
            "input_roles": ("state_0", "state_1", "index_t"),
            "output_role": "response",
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
            "domain_type": "state_equation",
            "input_roles": ("extensive_0", "intensive_1"),
            "output_role": "response",
            "monotonicity": "inverse_first_linear_second",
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
            "domain_type": "rate_dynamics",
            "input_roles": ("density_0", "index_t"),
            "output_role": "rate_response",
            "equilibrium": "quadratic_saturation",
            "order": 2,
        },
    },
}


def build_prior_contracts(
    world: Microworld,
    prior_quality: PriorQuality,
    gate_mode: GateMode,
) -> list[PriorContract]:
    """Build strictly learner-facing PriorContract(s) with ZERO oracle truth fields.

    Guarantees:
      - quality is ALWAYS None
      - true_valid_scopes is ALWAYS ()
      - mapping_corrupted is ALWAYS False
      - Under GATE_A_FORMULA_STRIPPED, formula_name="" and formula_text="", and
        abstract_signature contains ONLY anonymous structural metadata.
    """
    meta = _BASE_PRIOR_META[world.world_id]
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

    spec = world.get_mechanism_spec(mech_id, gate_mode)

    if gate_mode == GateMode.GATE_A_FORMULA_STRIPPED:
        formula_name = ""
        formula_text = ""
        abstract_sig: dict[str, Any] = {
            "input_dim": len(world.feature_names),
            "constraint_kind": constraint_kind,
            "n_primitives": len(spec.primitives),
            "abstract_roles": spec.abstract_roles,
            "n_claimed_scopes": len(claimed_scopes),
        }
    else:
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
        prior_id=f"{spec.world_id}_prior_0",
        world_id=spec.world_id,
        base_mech_id=spec.mech_id,
        target_primitives=spec.primitives,
        claimed_scopes=claimed_scopes,
        constraint_kind=constraint_kind,
        tolerance=tolerance,
        is_hard_axiom=is_hard_axiom,
        formula_name=formula_name,
        formula_text=formula_text,
        abstract_signature=abstract_sig,
        quality=None,
        true_valid_scopes=(),
        mapping_corrupted=False,
    )
    return [contract]


def build_prior_ground_truth(
    world: Microworld,
    prior_quality: PriorQuality,
    gate_mode: GateMode,
    inject_mapping_corruption: bool = False,
) -> dict[str, PriorGroundTruth]:
    """Evaluator-only ground truth map {prior_id -> PriorGroundTruth} (NEVER passed to learners)."""
    _, _, true_valid_scopes = world.ground_truth_spec(prior_quality, gate_mode)
    prior_id = f"{world.learner_world_id(gate_mode)}_prior_0"
    d = len(world.feature_names)
    perm = tuple((i + 1) % d for i in range(d)) if inject_mapping_corruption else ()
    return {
        prior_id: PriorGroundTruth(
            prior_id=prior_id,
            world_id=world.world_id,
            quality=prior_quality,
            true_valid_scopes=true_valid_scopes,
            mapping_corrupted=inject_mapping_corruption,
            feature_permutation=perm,
        )
    }


# =============================================================================
# Frozen Surface Textbook RAG Corpus (for Arm B_FORMULA_RAG)
# =============================================================================


def _tokenize(text: str) -> tuple[str, ...]:
    raw = _TOKEN_RE.findall(text.lower())
    return tuple(tok for tok in raw if len(tok) >= 2 and tok not in _STOPWORDS)


_RAG_CORPUS_ENTRIES: dict[str, tuple[dict[str, str], ...]] = {
    "world_a_dynamics": (
        {
            "doc_id": "rag_a_harmonic",
            "mech_id": "a_base_harmonic",
            "title": "Damped Harmonic Oscillator Law",
            "text": "damped harmonic oscillator linear restoring damping spring a -k*x -gamma*v",
        },
        {
            "doc_id": "rag_a_undamped",
            "mech_id": "a_undamped_harmonic",
            "title": "Simple Harmonic Oscillator",
            "text": "undamped simple harmonic oscillator hooke spring restoring a -k*x",
        },
        {
            "doc_id": "rag_a_duffing",
            "mech_id": "a_cubic_duffing",
            "title": "Duffing Nonlinear Oscillator",
            "text": "duffing hardening cubic restoring damped harmonic oscillator -k*x -gamma*v -alpha*x^3",
        },
        {
            "doc_id": "rag_a_quad_drag",
            "mech_id": "a_quad_drag",
            "title": "Quadratic Fluid Drag Oscillator",
            "text": "quadratic aerodynamic drag damped harmonic oscillator -k*x -gamma*v -beta*v*|v|",
        },
        {
            "doc_id": "rag_a_driven",
            "mech_id": "a_driven_oscillator",
            "title": "Forced Harmonic Oscillator",
            "text": "driven forced harmonic oscillator periodic cosine excitation -k*x -gamma*v cos",
        },
        {
            "doc_id": "rag_a_wrong_pos",
            "mech_id": "a_wrong_positive_spring",
            "title": "Self-Amplifying Linear Spring Law",
            "text": "self amplifying positive linear spring law instability +k*x -gamma*v",
        },
    ),
    "world_b_eos": (
        {
            "doc_id": "rag_b_ideal",
            "mech_id": "b_ideal_gas",
            "title": "Ideal Gas Equation of State",
            "text": "ideal gas equation state boyle charles pressure volume temperature P n*R*T/V",
        },
        {
            "doc_id": "rag_b_vdw",
            "mech_id": "b_vdw_full",
            "title": "Van der Waals Equation of State",
            "text": "van der waals equation state excluded volume cohesion attraction pressure R*T/(V-b) a/V^2",
        },
        {
            "doc_id": "rag_b_excl",
            "mech_id": "b_excluded_vol",
            "title": "Hard-Sphere Excluded Volume Gas",
            "text": "excluded volume hard sphere ideal gas equation state pressure R*T/(V-b)",
        },
        {
            "doc_id": "rag_b_virial",
            "mech_id": "b_virial_cubic",
            "title": "Third-Order Virial Equation of State",
            "text": "virial expansion cubic density equation state ideal gas pressure R*T/V c*T/V^3",
        },
        {
            "doc_id": "rag_b_wrong_lin",
            "mech_id": "b_wrong_linear_v",
            "title": "Linear-Volume Thermal Pressure Law",
            "text": "linear volume thermal pressure law k1*V k2*T",
        },
    ),
    "world_c_growth": (
        {
            "doc_id": "rag_c_logistic",
            "mech_id": "c_base_logistic",
            "title": "Verhulst Logistic Growth Law",
            "text": "verhulst logistic population growth carrying capacity saturation dx/dt r*x*(1-x/K)",
        },
        {
            "doc_id": "rag_c_allee",
            "mech_id": "c_allee_logistic",
            "title": "Allee Threshold Logistic Growth",
            "text": "allee effect critical threshold verhulst logistic growth dx/dt r*x*(1-x/K)*(x/A-1)",
        },
        {
            "doc_id": "rag_c_power",
            "mech_id": "c_power_saturation",
            "title": "Theta-Logistic Power Saturation",
            "text": "theta logistic nonlinear power saturation growth carrying capacity dx/dt r*x*(1-(x/K)^theta)",
        },
        {
            "doc_id": "rag_c_harvest",
            "mech_id": "c_harvest_logistic",
            "title": "Harvested Logistic Growth",
            "text": "harvesting holling extraction shock logistic growth dx/dt r*x - s*x^2",
        },
        {
            "doc_id": "rag_c_wrong_exp",
            "mech_id": "c_wrong_exponential",
            "title": "Malthusian Exponential Growth Law",
            "text": "malthusian exponential unbounded growth law dx/dt r*x",
        },
    ),
}


def build_rag_corpus(world: Microworld) -> list[dict[str, Any]]:
    """Return frozen surface lexical corpus over textbook formulas (excludes Gate C targets)."""
    entries = _RAG_CORPUS_ENTRIES[world.world_id]
    corpus: list[dict[str, Any]] = []
    for entry in entries:
        toks = _tokenize(f"{entry['title']} {entry['text']}")
        corpus.append(
            {
                "doc_id": entry["doc_id"],
                "mech_id": entry["mech_id"],
                "title": entry["title"],
                "text": entry["text"],
                "tokens": toks,
            }
        )
    return corpus


def retrieve_from_rag_corpus(
    query_text: str,
    corpus: list[dict[str, Any]],
    base_specs: list[MechanismSpec],
) -> list[str]:
    """Retrieve ranked textbook mechanism IDs by lexical overlap against frozen RAG corpus.

    Returns [] immediately when query_text is empty (e.g., under Gate A formula stripping).
    """
    if not query_text or not query_text.strip() or not corpus or not base_specs:
        return []
    q_tokens = set(_tokenize(query_text))
    if not q_tokens:
        return []

    allowed_ids = {s.mech_id for s in base_specs}
    # Compute inverse document frequency over frozen corpus
    n_docs = len(corpus)
    df: dict[str, int] = {}
    for doc in corpus:
        for tok in set(doc.get("tokens", ())):
            df[tok] = df.get(tok, 0) + 1

    scored: list[tuple[float, str]] = []
    for doc in corpus:
        mid = str(doc["mech_id"])
        if mid not in allowed_ids:
            continue
        d_tokens = set(doc.get("tokens", ()))
        overlap = q_tokens & d_tokens
        if not overlap:
            continue
        idf_sum = sum(float(np.log((n_docs + 1.0) / (df.get(t, 0) + 1.0)) + 1.0) for t in overlap)
        title_tokens = set(_tokenize(str(doc.get("title", ""))))
        title_overlap = len(q_tokens & title_tokens) / max(len(q_tokens | title_tokens), 1)
        score = idf_sum / max(np.sqrt(len(d_tokens)), 1.0) + 1.5 * title_overlap
        scored.append((float(score), mid))

    scored.sort(key=lambda item: (-item[0], item[1]))
    seen: set[str] = set()
    ranked: list[str] = []
    for _, mid in scored:
        if mid not in seen:
            seen.add(mid)
            ranked.append(mid)
    return ranked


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

    if stripped:
        primitive_weights = {structural_token(p): w for p, w in primitive_weights.items()}
        pair_cooccurrence = {
            (structural_token(a), structural_token(b)): w for (a, b), w in pair_cooccurrence.items()
        }
        role_templates = tuple(
            {
                **tpl, "template_id": f"template_{i}",
                **{k: tuple(map(structural_token, v)) for k, v in tpl.items() if k.endswith("_roles")},
            }
            for i, tpl in enumerate(role_templates)
        )
    return ExpertGrammar(
        world_id=world.learner_world_id(gate_mode),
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
    prims = tuple(map(structural_token, spec.primitives)) if grammar.stripped_of_formulas else spec.primitives
    if not prims:
        return 1e-4

    weights = [max(float(grammar.primitive_weights.get(p, 0.25)), 1e-4) for p in prims]
    base_score = float(np.exp(np.mean(np.log(weights))))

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

    role_set = set(map(structural_token, spec.abstract_roles)) if grammar.stripped_of_formulas else set(spec.abstract_roles)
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
# Layer 2: Scientific History Dialectical Revision Trajectories & Anomaly Classifier
# =============================================================================


def build_history_trajectories(
    world: Microworld, gate_mode: GateMode
) -> list[HistoryTransition]:
    """Build Layer 2 textbook scientific-history revision trajectories.

    Textbook history remains fixed under GATE_B_COUNTERFACTUAL_HISTORY.
    Includes explicit is_survivorship_biased=True entries.
    """
    history = _textbook_history(world)
    if gate_mode != GateMode.GATE_A_FORMULA_STRIPPED:
        return history
    return [
        replace(
            transition, traj_id=f"history_{i}", world_id=world.learner_world_id(gate_mode),
            from_primitives=tuple(map(structural_token, transition.from_primitives)),
            added_primitives=tuple(map(structural_token, transition.added_primitives)),
            removed_primitives=tuple(map(structural_token, transition.removed_primitives)),
        )
        for i, transition in enumerate(history)
    ]


def _textbook_history(world: Microworld) -> list[HistoryTransition]:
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


def _r2_linear_projection(y: np.ndarray, cols: list[np.ndarray]) -> float:
    """Pure least-squares R^2 of y on design columns (observable diagnostic, NOT fit_mechanism)."""
    if y.size < 4:
        return 0.0
    yc = y - float(np.mean(y))
    ss_tot = float(np.sum(yc * yc))
    if ss_tot <= 1e-12:
        return 0.0
    D = np.column_stack([np.ones_like(y), *cols])
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    pred = D @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    return float(max(0.0, 1.0 - ss_res / ss_tot))


def classify_observable_anomaly(
    world: Microworld,
    scope_residuals: dict[str, np.ndarray],
    scope_X: dict[str, np.ndarray],
    noise_floor: float,
) -> tuple[str, str]:
    """Classify observable (anomaly_signature, scope_pattern) purely from empirical residuals.

    Every declared HistoryTransition anomaly signature and scope pattern is reachable:
      - anomaly_signature in {
          "no_anomaly", "high_scope_residual", "low_scope_residual",
          "periodic_residual", "sign_flip", "nonlinear_growth", "saturation_mismatch"
        }
      - scope_pattern in {
          "none", "global", "low_regime_only", "high_regime_only", "boundary_only"
        }
    """
    thresh = max(2.2 * max(float(noise_floor), 0.0), 0.18)
    failing_scopes: list[str] = []
    for scope in world.scopes:
        sid = scope.scope_id
        if sid not in scope_residuals:
            continue
        r = np.asarray(scope_residuals[sid], dtype=float).reshape(-1)
        if r.size == 0:
            continue
        rms = float(np.sqrt(np.mean(r * r)))
        if rms > thresh:
            failing_scopes.append(sid)

    if not failing_scopes:
        return ("no_anomaly", "none")

    # Classify scope pattern strictly via observable scope bounds (never omega_0 shortcut!)
    roles = {sid: world.scope_regime_role(sid) for sid in failing_scopes}
    role_set = set(roles.values())

    if len(failing_scopes) >= len(world.scopes):
        scope_pattern = "global"
    elif role_set == {"low_regime"}:
        scope_pattern = "low_regime_only"
    elif role_set == {"high_regime"}:
        scope_pattern = "high_regime_only"
    else:
        scope_pattern = "boundary_only"

    # Gather observable (r, X) on failing tiles
    r_parts: list[np.ndarray] = []
    x_parts: list[np.ndarray] = []
    for sid in failing_scopes:
        r = np.asarray(scope_residuals[sid], dtype=float).reshape(-1)
        if sid in scope_X:
            X_s = np.asarray(scope_X[sid], dtype=float)
            if X_s.ndim == 1 and X_s.size == len(world.feature_names):
                X_s = X_s.reshape(1, len(world.feature_names))
            if X_s.shape[0] == r.size:
                r_parts.append(r)
                x_parts.append(X_s)

    if not r_parts:
        if scope_pattern == "low_regime_only":
            return ("low_scope_residual", scope_pattern)
        return ("high_scope_residual", scope_pattern)

    r_fail = np.concatenate(r_parts)
    X_fail = np.vstack(x_parts)

    # 1. Periodic time-correlated residual (World A & C have feature 't')
    if "t" in world.feature_names and r_fail.size >= 5:
        t_idx = world.feature_names.index("t")
        t = X_fail[:, t_idx]
        r2_per = _r2_linear_projection(
            r_fail, [np.cos(t), np.sin(t), np.cos(2.0 * t), np.sin(2.0 * t)]
        )
        if r2_per >= 0.45:
            return ("periodic_residual", scope_pattern)

    # 2. Low-regime localized residual (e.g., World C Allee threshold on low-density tile)
    if scope_pattern == "low_regime_only":
        return ("low_scope_residual", scope_pattern)

    # Primary coordinate u = X_fail[:, 0]
    u = X_fail[:, 0]
    if r_fail.size >= 4 and float(np.std(u)) > 1e-6:
        r2_lin = _r2_linear_projection(r_fail, [u])
        r2_poly = _r2_linear_projection(r_fail, [u, u * u, u * u * u])
        poly_gain = max(0.0, r2_poly - r2_lin)

        # 3. Global linear sign-flip residual (e.g., wrong-sign restoring or linear-V prior)
        if scope_pattern == "global" and r2_lin >= 0.45 and poly_gain < 0.20:
            return ("sign_flip", scope_pattern)

        # 4. Saturation mismatch vs nonlinear growth
        corr_ru = float(np.corrcoef(u, r_fail)[0, 1]) if float(np.std(r_fail)) > 1e-8 else 0.0
        mean_r = float(np.mean(r_fail))

        if r2_poly >= 0.45:
            if corr_ru <= -0.35 and mean_r <= -0.15:
                return ("saturation_mismatch", scope_pattern)
            if poly_gain >= 0.08 or abs(corr_ru) >= 0.45:
                return ("nonlinear_growth", scope_pattern)

    # 5. Default high/boundary scope residual
    return ("high_scope_residual", scope_pattern)


def propose_trajectory_revisions(
    current_hyp: FittedHypothesis,
    anomaly_signature: str,
    scope_pattern: str,
    trajectories: list[HistoryTransition],
    candidates: list[MechanismSpec],
) -> list[tuple[MechanismSpec, RevisionOperator, float]]:
    """Rank candidate mechanisms by dialectical revision alignment with history trajectories."""
    if not candidates or anomaly_signature == "no_anomaly" or scope_pattern == "none":
        return []

    cur_prims = set(current_hyp.primitives)
    best_by_mech: dict[str, tuple[MechanismSpec, RevisionOperator, float]] = {}

    for traj in trajectories:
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

            cand_score = (
                traj_weight
                * (0.10 + 0.55 * target_jaccard + 0.35 * added_cov)
                * removed_clean
            )
            cand_score = float(max(cand_score, 1e-4))

            prev = best_by_mech.get(spec.mech_id)
            if prev is None or cand_score > prev[2]:
                best_by_mech[spec.mech_id] = (spec, traj.operator, cand_score)

    if not best_by_mech:
        return [
            (spec, RevisionOperator.STRUCTURAL_COMPOSITION, 1e-3)
            for spec in candidates
            if spec.mech_id != current_hyp.mech_id or len(candidates) == 1
        ]

    ranked = sorted(best_by_mech.values(), key=lambda item: (-item[2], item[0].mech_id))
    return ranked
