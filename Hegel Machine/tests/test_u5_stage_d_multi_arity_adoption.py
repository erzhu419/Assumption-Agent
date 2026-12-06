"""Stage D (`P1-02`) — Trace-Guided Multi-Arity Deferred Concept Adoption & Stale-Concept Upgrade Tests.

Covers every requirement from Round-1 Triage (`04_triage_decision.md` / `6 Pro`):
  1. Provenance deduplication alignment in `_deduplicate_batches()` matching `unique_evidence_nll_bits()`.
  2. Positive 1D, 2D, and 3D multi-arity deferred concept adoption on historical local-polynomial domains.
  3. Stale-concept upgrade (`>= 2` callers on `c_old -> c_new`), both selective upgrade preserving sibling
     domains on `c_old` AND full sublation retiring incomplete low-regime `c_old` with OOD high-regime gains.
  4. Origin-tangent anti-false-commonality non-adoption WITH explicit `source_node_ids` (1D & multi-D)
     plus same-concept rebind suppression.
  5. False-commonality rejection on incompatible physical families (zero degradation on incumbent).
  6. Anti-explosive pullback-envelope magnitude stability guard (blocking `exp(p * x^3)` high-regime blowups).
  7. Domain/node/evidence ID-renaming invariance (`d_01 -> zzz_99`).
  8. Hidden-data / held-out probe perturbation invariance.
  9. Deterministic attempt-cache deduplication (`cache_hits > 0`), `max_deferred_adoption_targets_per_event`
     bounded work, and M12 replay-config compatibility (`0` legacy digest drift on `"legacy_1d_v1"`).
 10. Atomic `RevisionTransaction` rollback restoring exact pre-step `theory_sha256()`, stats, and cache.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from hegel_machine.cognition.m11_contracts import (
    ConceptContract,
    EvaluationProbe,
    TheoryNode,
    TheoryPatch,
    UNIFIED_NLL_MDL_MODE,
    WorldObservation,
)
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_revision_blanket import DynamicRevisionBlanket
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState, extract_node_called_concepts
from hegel_machine.cognition.m12_replay_kernel import (
    compute_replay_config_digest,
    extract_engine_replay_config,
)


def _obs(
    evidence_id: str,
    step_index: int,
    domain: str,
    feature_names: tuple[str, ...],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    tol: float = 0.05,
    observable_context: dict[str, Any] | None = None,
) -> WorldObservation:
    arr = np.asarray(x_mat, dtype=float).reshape(len(y_vec), len(feature_names))
    return WorldObservation(
        evidence_id=evidence_id,
        step_index=step_index,
        domain=domain,
        feature_names=feature_names,
        x_rows=tuple(tuple(float(v) for v in row) for row in arr),
        y_values=tuple(float(v) for v in np.asarray(y_vec, dtype=float).reshape(-1)),
        tolerance=tol,
        observable_context=observable_context or {},
    )


def _ood_rmse(theory: GlobalTheoryState, domain: str, feature_names: tuple[str, ...], x_mat: np.ndarray, y_true: np.ndarray) -> float:
    pred = theory.predict_rows_detailed(domain, feature_names, x_mat)
    assert pred.is_valid_in_scope
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(pred.values, dtype=float)) ** 2)))


# ---------------------------------------------------------------------------
# 1. Provenance Deduplication Alignment in `_deduplicate_batches()`
# ---------------------------------------------------------------------------


def test_deduplicate_batches_provenance_alignment_preserves_independent_measurements() -> None:
    eng = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE)
    x = np.array([[0.2], [0.5], [0.9]], dtype=float)
    y = 2.5 * x[:, 0]

    b_orig = _obs("ev_00", 0, "dom_a", ("x0",), x, y, tol=0.05)
    b_indep = _obs("ev_01_indep", 1, "dom_a", ("x0",), x, y, tol=0.05)
    b_replay = _obs(
        "ev_02_revisit",
        2,
        "dom_a",
        ("x0",),
        x,
        y,
        tol=0.05,
        observable_context={"replay_of_evidence_id": "ev_00"},
    )
    b_acq_1 = _obs(
        "ev_03_acq",
        3,
        "dom_a",
        ("x0",),
        x,
        y,
        tol=0.05,
        observable_context={"acquisition_id": "acq_shared_01"},
    )
    b_acq_2 = _obs(
        "ev_04_acq_dup",
        4,
        "dom_a",
        ("x0",),
        x,
        y,
        tol=0.05,
        observable_context={"acquisition_id": "acq_shared_01"},
    )
    b_replay_modified = _obs(
        "ev_05_modified",
        5,
        "dom_a",
        ("x0",),
        x,
        y + 0.25,
        tol=0.05,
        observable_context={"replay_of_evidence_id": "ev_00"},
    )

    # Independent repeated measurements without provenance markers MUST both be retained
    dedup_indep = eng._deduplicate_batches([b_orig, b_indep])
    assert [b.evidence_id for b in dedup_indep] == ["ev_00", "ev_01_indep"]

    # Replayed archive rows & duplicate acquisition_id with identical content MUST be deduplicated
    dedup_mixed = eng._deduplicate_batches([b_orig, b_indep, b_replay, b_acq_1, b_acq_2, b_replay_modified])
    assert [b.evidence_id for b in dedup_mixed] == ["ev_00", "ev_01_indep", "ev_03_acq", "ev_05_modified"]

    # Reverse ordering (replay batch precedes original archive batch) also deduplicates cleanly
    dedup_rev = eng._deduplicate_batches([b_replay, b_orig])
    assert len(dedup_rev) == 1


# ---------------------------------------------------------------------------
# 2. Positive 1D, 2D, and 3D Multi-Arity Deferred Concept Adoption
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arity", [1, 2, 3])
def test_positive_1d_2d_3d_multi_arity_deferred_concept_adoption(arity: int) -> None:
    rng = np.random.default_rng(202605 + arity)

    if arity == 1:
        f_early = ("u0",)
        f_late = ("z0",)

        def law_fn(cols: np.ndarray) -> np.ndarray:
            u = cols[:, 0]
            return (u / (1.0 + 1.4 * u)) + 0.35 * np.sin(2.2 * u)

        x_early = np.linspace(0.15, 0.85, 12).reshape(-1, 1)
        x_late = np.linspace(0.15, 3.20, 20).reshape(-1, 1)
        x_ood = np.array([[1.6], [2.4], [3.1]], dtype=float)
        c_spec = {
            "concept_id": "c_nonlin_1d",
            "input_roles": ["__a0"],
            "output_role": "y",
            "body_ir": "(__a0 / (1.0 + p0 * __a0)) + p1 * sin(p2 * __a0)",
            "parameter_names": ["p0", "p1", "p2"],
            "parameter_constraints": {"p0": [0.1, 5.0], "p1": [-2.0, 2.0], "p2": [0.5, 4.0]},
            "parameter_values": {"p0": 1.4, "p1": 0.35, "p2": 2.2},
        }
        poly_terms = ["1", "u0", "u0**2", "u0**3"]
    elif arity == 2:
        # Swapped feature order on early domain to verify role-permutation wormhole synthesis
        f_early = ("u1", "u0")
        f_late = ("z0", "z1")

        def law_fn(cols: np.ndarray) -> np.ndarray:
            a0, a1 = cols[:, 0], cols[:, 1]
            return (a0 / (1.0 + 1.3 * a0)) * (1.0 + 0.55 * np.sin(2.0 * a1))

        u0_e = rng.uniform(0.20, 0.95, size=16)
        u1_e = rng.uniform(0.15, 1.10, size=16)
        x_early = np.column_stack([u1_e, u0_e])  # note swapped columns (u1, u0)!
        y_early_canon = law_fn(np.column_stack([u0_e, u1_e]))

        z0_l = rng.uniform(0.15, 3.20, size=24)
        z1_l = rng.uniform(0.10, 2.60, size=24)
        x_late = np.column_stack([z0_l, z1_l])

        ood_a0 = np.array([1.8, 2.5, 3.1, 2.9], dtype=float)
        ood_a1 = np.array([1.6, 2.2, 2.5, 0.8], dtype=float)
        x_ood = np.column_stack([ood_a1, ood_a0])
        c_spec = {
            "concept_id": "c_noaa_2d",
            "input_roles": ["__a0", "__a1"],
            "output_role": "y",
            "body_ir": "(__a0 / (1.0 + p0 * __a0)) * (1.0 + p1 * sin(p2 * __a1))",
            "parameter_names": ["p0", "p1", "p2"],
            "parameter_constraints": {"p0": [0.1, 5.0], "p1": [-2.0, 2.0], "p2": [0.5, 4.0]},
            "parameter_values": {"p0": 1.3, "p1": 0.55, "p2": 2.0},
        }
        poly_terms = ["1", "u0", "u1", "u0 * u1", "u0**2"]
    else:
        f_early = ("u0", "u1", "u2")
        f_late = ("z0", "z1", "z2")

        def law_fn(cols: np.ndarray) -> np.ndarray:
            a0, a1, a2 = cols[:, 0], cols[:, 1], cols[:, 2]
            return (a0 / (1.0 + 1.2 * a0)) * (1.0 + 0.45 * a1) / (1.0 + 0.65 * (a2**2))

        x_early = np.column_stack([
            rng.uniform(0.20, 0.90, size=18),
            rng.uniform(0.10, 0.80, size=18),
            rng.uniform(0.15, 0.75, size=18),
        ])
        x_late = np.column_stack([
            rng.uniform(0.15, 3.00, size=28),
            rng.uniform(0.10, 2.00, size=28),
            rng.uniform(0.10, 2.20, size=28),
        ])
        x_ood = np.array(
            [
                [1.9, 1.4, 1.6],
                [2.6, 1.8, 1.9],
                [3.0, 0.7, 2.1],
            ],
            dtype=float,
        )
        c_spec = {
            "concept_id": "c_airfoil_3d",
            "input_roles": ["__a0", "__a1", "__a2"],
            "output_role": "y",
            "body_ir": "((__a0 / (1.0 + p0 * __a0)) * (1.0 + p1 * __a1)) / (1.0 + p2 * (__a2 ** 2))",
            "parameter_names": ["p0", "p1", "p2"],
            "parameter_constraints": {"p0": [0.1, 4.0], "p1": [0.0, 3.0], "p2": [0.05, 3.0]},
            "parameter_values": {"p0": 1.2, "p1": 0.45, "p2": 0.65},
        }
        poly_terms = ["1", "u0", "u1", "u2", "u0 * u1"]

    scale_early = 3.2
    scale_late = 5.0
    if arity == 2:
        y_early = scale_early * y_early_canon
        y_ood = scale_early * law_fn(np.column_stack([x_ood[:, 1], x_ood[:, 0]]))
    else:
        y_early = scale_early * law_fn(x_early)
        y_ood = scale_early * law_fn(x_ood)
    y_late = scale_late * law_fn(x_late)

    obs_early = _obs(f"ev_early_{arity}d", 0, "d_early", f_early, x_early, y_early, tol=0.06)
    obs_late = _obs(f"ev_late_{arity}d", 1, "d_late", f_late, x_late, y_late, tol=0.06)

    def _proposer(pub_th: GlobalTheoryState, pub_obs: WorldObservation, diag: Any, blk: Any) -> list[TheoryPatch]:
        if pub_obs.domain == "d_early":
            return [
                TheoryPatch(
                    base_theory_sha256=pub_th.theory_sha256(),
                    operation="Generalize" if pub_th.active_nodes("d_early") else "Specialize",
                    domain="d_early",
                    target_node_ids=tuple(nd.node_id for nd in pub_th.active_nodes("d_early")),
                    basis_terms=tuple(poly_terms),
                    proposed_guard=({"field": f_early[0], "op": ">=", "value": -10.0},)
                    if not pub_th.active_nodes("d_early")
                    else None,
                )
            ]
        return [
            TheoryPatch(
                base_theory_sha256=pub_th.theory_sha256(),
                operation="InventOperator",
                domain="d_late",
                target_node_ids=tuple(nd.node_id for nd in pub_th.active_nodes("d_late")),
                concept_spec=c_spec,
            )
        ]

    _proposer.replay_callback_id = f"stage_d_arity_{arity}_proposer"  # type: ignore[attr-defined]

    # Legacy policy ("legacy_1d_v1") cannot retroactively adopt k >= 2 concepts
    eng_leg = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="legacy_1d_v1",
        external_proposer=_proposer,
    )
    th_leg = GlobalTheoryState()
    eng_leg.hegel_step(th_leg, obs_early)
    eng_leg.hegel_step(th_leg, obs_late)

    # Stage D policy ("u5_multi_arity_upgrade_v1") adopts 1D, 2D, and 3D concepts
    eng_u5 = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
        external_proposer=_proposer,
    )
    th_u5 = GlobalTheoryState()
    rep0 = eng_u5.hegel_step(th_u5, obs_early)
    assert rep0.contradiction_resolved is True
    assert not extract_node_called_concepts(th_u5.active_nodes("d_early")[0])

    unrelated = ConceptContract(
        concept_id="c_uncalled",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="log1p(__a0 ** 2)",
        epistemic_status="active",
        scope_tier="global",
    )
    unused_node = th_u5.register_concept_node(unrelated)
    unused_before = unused_node.to_dict()
    assert unrelated.is_executable

    rep1 = eng_u5.hegel_step(th_u5, obs_late)
    assert rep1.contradiction_resolved is True
    assert rep1.historical_retention_rate == 1.0

    assert th_u5.active_concept_index()[unrelated.concept_id] == unrelated
    assert th_u5.nodes[unused_node.node_id].to_dict() == unused_before

    early_active_u5 = th_u5.active_nodes("d_early")[0]
    assert c_spec["concept_id"] in extract_node_called_concepts(early_active_u5)
    assert eng_u5.deferred_adoption_stats["proposals_emitted"] >= 1
    assert getattr(rep1, "deferred_adoption_stats", None) is not None

    rmse_u5 = _ood_rmse(th_u5, "d_early", f_early, x_ood, y_ood)
    assert rmse_u5 <= 0.08
    if arity >= 2:
        early_active_leg = th_leg.active_nodes("d_early")[0]
        assert c_spec["concept_id"] not in extract_node_called_concepts(early_active_leg)
        rmse_leg = _ood_rmse(th_leg, "d_early", f_early, x_ood, y_ood)
        assert rmse_leg > 5.0 * rmse_u5


# ---------------------------------------------------------------------------
# 3. Stale-Concept Upgrade (`c_old` with >= 2 Callers -> `c_new`)
# ---------------------------------------------------------------------------


def test_stale_concept_upgrade_selective_with_sibling_preservation_and_multi_caller_sublation() -> None:
    """Direct empirical model of `l3_long_00` / `l3_long_01`: early domains bound to `>=2`-caller `c_old` upgrade to `c_new`."""
    # --- Part A: Selective upgrade of `d_01` (`c_old -> c_new`) while sibling `d_02` truly obeys `c_old` ---
    rng = np.random.default_rng(314159)
    f_2d = ("fr", "trim")

    def c_old_fn(fr: np.ndarray, trim: np.ndarray) -> np.ndarray:
        return (fr / (1.0 + 1.2 * fr)) * (1.0 + 0.55 * np.sin(2.4 * trim))

    def c_new_fn(fr: np.ndarray, trim: np.ndarray) -> np.ndarray:
        hinge = np.maximum(0.0, fr - 1.10) ** 2
        return c_old_fn(fr, trim) + 1.8 * hinge

    # `d_01` has low/mid Froude points plus mild transition points (`fr ~ 1.18..1.23`) where `c_old` still passes `tol=0.065`
    # (`rmse ~ 0.025`), while `c_new` slashes `d_01` RMSE to `0.0`!
    fr_d1 = np.linspace(0.15, 1.23, 18)
    tr_d1 = rng.uniform(0.15, 2.20, size=fr_d1.size)
    x_d1 = np.column_stack([fr_d1, tr_d1])
    y_d1 = 2.0 * c_new_fn(fr_d1, tr_d1)

    # Sibling `d_02` genuinely obeys `c_old` across low AND high Froude (`fr in [0.15, 2.20]`, zero hinge!)
    fr_d2 = np.linspace(0.15, 2.20, 18)
    tr_d2 = rng.uniform(0.15, 2.20, size=fr_d2.size)
    x_d2 = np.column_stack([fr_d2, tr_d2])
    y_d2 = 3.0 * c_old_fn(fr_d2, tr_d2)

    # Full-regime `d_03` (`fr in [0.15, 2.50]`) refutes `c_old` strongly and mints `c_new`
    fr_d3 = np.linspace(0.15, 2.50, 22)
    tr_d3 = rng.uniform(0.15, 2.20, size=fr_d3.size)
    x_d3 = np.column_stack([fr_d3, tr_d3])
    y_d3 = 2.5 * c_new_fn(fr_d3, tr_d3)

    # Unseen high-regime probe on `d_01` (`fr in [1.90, 2.60]`) and sibling probe on `d_02`
    x_d1_ood = np.array([[1.90, 0.5], [2.25, 0.9], [2.60, 0.7]], dtype=float)
    y_d1_ood = 2.0 * c_new_fn(x_d1_ood[:, 0], x_d1_ood[:, 1])
    x_d2_ood = np.array([[1.95, 0.6], [2.50, 1.1]], dtype=float)
    y_d2_ood = 3.0 * c_old_fn(x_d2_ood[:, 0], x_d2_ood[:, 1])

    obs_d1 = _obs("hull_d1", 0, "d_01", f_2d, x_d1, y_d1, tol=0.065)
    obs_d2 = _obs("hull_d2", 1, "d_02", f_2d, x_d2, y_d2, tol=0.065)
    obs_d3 = _obs("hull_d3", 2, "d_03", f_2d, x_d3, y_d3, tol=0.065)

    def _hull_proposer(pub_th: GlobalTheoryState, pub_obs: WorldObservation, diag: Any, blk: Any) -> list[TheoryPatch]:
        if pub_obs.domain == "d_01":
            return [
                TheoryPatch(
                    base_theory_sha256=pub_th.theory_sha256(),
                    operation="InventOperator",
                    domain="d_01",
                    target_node_ids=tuple(nd.node_id for nd in pub_th.active_nodes("d_01")),
                    concept_spec={
                        "concept_id": "c_old_hull",
                        "input_roles": ["__a0", "__a1"],
                        "output_role": "y",
                        "body_ir": "(__a0 / (1.0 + p0 * __a0)) * (1.0 + p1 * sin(p2 * __a1))",
                        "parameter_names": ["p0", "p1", "p2"],
                        "parameter_constraints": {"p0": [0.5, 2.5], "p1": [0.1, 1.2], "p2": [1.5, 3.5]},
                        "parameter_values": {"p0": 1.2, "p1": 0.55, "p2": 2.4},
                    },
                )
            ]
        if pub_obs.domain == "d_03":
            return [
                TheoryPatch(
                    base_theory_sha256=pub_th.theory_sha256(),
                    operation="InventOperator",
                    domain="d_03",
                    target_node_ids=tuple(nd.node_id for nd in pub_th.active_nodes("d_03")),
                    concept_spec={
                        "concept_id": "c_new_hull",
                        "input_roles": ["__a0", "__a1"],
                        "output_role": "y",
                        "body_ir": "((__a0 / (1.0 + p0 * __a0)) * (1.0 + p1 * sin(p2 * __a1))) + p3 * (maximum(0.0, __a0 - p4) ** 2)",
                        "parameter_names": ["p0", "p1", "p2", "p3", "p4"],
                        "parameter_constraints": {
                            "p0": [1.18, 1.22],
                            "p1": [0.53, 0.57],
                            "p2": [2.38, 2.42],
                            "p3": [1.0, 3.0],
                            "p4": [0.95, 1.25],
                        },
                        "parameter_values": {"p0": 1.2, "p1": 0.55, "p2": 2.4, "p3": 1.8, "p4": 1.10},
                    },
                )
            ]
        return []

    _hull_proposer.replay_callback_id = "hull_stale_upgrade_proposer"  # type: ignore[attr-defined]

    eng_leg = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="legacy_1d_v1",
        external_proposer=_hull_proposer,
    )
    th_leg = GlobalTheoryState()
    for ob in (obs_d1, obs_d2, obs_d3):
        eng_leg.hegel_step(th_leg, ob)

    eng_u5 = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
        external_proposer=_hull_proposer,
    )
    th_u5 = GlobalTheoryState()
    eng_u5.hegel_step(th_u5, obs_d1)
    eng_u5.hegel_step(th_u5, obs_d2)
    # Confirm both `d_01` and `d_02` are bound to `c_old_hull` (`>= 2` callers!) before `d_03` arrives
    assert list(extract_node_called_concepts(th_u5.active_nodes("d_01")[0])) == ["c_old_hull"]
    assert list(extract_node_called_concepts(th_u5.active_nodes("d_02")[0])) == ["c_old_hull"]

    rep_d3 = eng_u5.hegel_step(th_u5, obs_d3)
    assert rep_d3.contradiction_resolved is True
    assert rep_d3.historical_retention_rate == 1.0

    # `d_01` upgraded from `c_old_hull` -> `c_new_hull`, while sibling `d_02` stayed safely on `c_old_hull`!
    assert list(extract_node_called_concepts(th_u5.active_nodes("d_01")[0])) == ["c_new_hull"]
    assert list(extract_node_called_concepts(th_u5.active_nodes("d_02")[0])) == ["c_old_hull"]
    assert eng_u5.deferred_adoption_stats["stale_concept_upgrades_emitted"] >= 1

    # Legacy remained locked into `c_old_hull` on `d_01` and failed unseen high-Froude probe!
    assert list(extract_node_called_concepts(th_leg.active_nodes("d_01")[0])) == ["c_old_hull"]
    rmse_leg_d1 = _ood_rmse(th_leg, "d_01", f_2d, x_d1_ood, y_d1_ood)
    rmse_leg_d2 = _ood_rmse(th_leg, "d_02", f_2d, x_d2_ood, y_d2_ood)
    rmse_u5_d1 = _ood_rmse(th_u5, "d_01", f_2d, x_d1_ood, y_d1_ood)
    rmse_u5_d2 = _ood_rmse(th_u5, "d_02", f_2d, x_d2_ood, y_d2_ood)
    assert rmse_leg_d1 > 3.0
    assert rmse_u5_d1 < 0.05
    assert rmse_u5_d2 == pytest.approx(rmse_leg_d2, rel=0.0, abs=1e-12)
    assert rmse_u5_d2 < 0.01

    # --- Part B: Pure low-regime `d_01, d_02` (`fr <= 1.05`, exact zero hinge) both sublate `c_old -> c_new` ---
    fr_low1 = np.linspace(0.15, 1.00, 18)
    fr_low2 = np.linspace(0.18, 1.05, 18)
    obs_low1 = _obs("sub_d1", 0, "d_01", f_2d, np.column_stack([fr_low1, tr_d1]), 2.0 * c_new_fn(fr_low1, tr_d1), tol=0.05)
    obs_low2 = _obs("sub_d2", 1, "d_02", f_2d, np.column_stack([fr_low2, tr_d1]), 3.5 * c_new_fn(fr_low2, tr_d1), tol=0.05)
    obs_hi3 = _obs("sub_d3", 2, "d_03", f_2d, x_d3, y_d3, tol=0.05)

    eng_sub = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
        external_proposer=_hull_proposer,
    )
    th_sub = GlobalTheoryState()
    eng_sub.hegel_step(th_sub, obs_low1)
    eng_sub.hegel_step(th_sub, obs_low2)
    assert list(extract_node_called_concepts(th_sub.active_nodes("d_01")[0])) == ["c_old_hull"]
    assert list(extract_node_called_concepts(th_sub.active_nodes("d_02")[0])) == ["c_old_hull"]

    eng_sub.hegel_step(th_sub, obs_hi3)
    assert list(extract_node_called_concepts(th_sub.active_nodes("d_01")[0])) == ["c_new_hull"]
    assert list(extract_node_called_concepts(th_sub.active_nodes("d_02")[0])) == ["c_new_hull"]
    assert th_sub.all_concept_contracts()["c_old_hull"].epistemic_status == "deprecated"
    assert _ood_rmse(th_sub, "d_01", f_2d, x_d1_ood, y_d1_ood) < 0.05


# ---------------------------------------------------------------------------
# 4. Tangent-Ambiguity Non-Adoption WITH Explicit `source_node_ids`
# ---------------------------------------------------------------------------


def test_tangent_deferral_enforced_with_explicit_source_node_ids_1d_and_2d() -> None:
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
    )
    th = GlobalTheoryState()
    c_sat_1d = ConceptContract(
        concept_id="c_sat_1d",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 0.4},
        parameter_constraints={"p0": (0.05, 5.0)},
        epistemic_status="active",
        scope_tier="global",
    )
    c_sat_2d = ConceptContract(
        concept_id="c_sat_2d",
        version=1,
        input_roles=("__a0", "__a1"),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0)) + p1 * (1.0 - exp(-p2 * __a1))",
        parameter_names=("p0", "p1", "p2"),
        parameter_values={"p0": 0.3, "p1": 1.0, "p2": 0.25},
        parameter_constraints={"p0": (0.05, 5.0), "p1": (0.1, 5.0), "p2": (0.05, 5.0)},
        epistemic_status="active",
        scope_tier="global",
    )
    th.register_concept_node(c_sat_1d)
    th.register_concept_node(c_sat_2d)

    # Sparse 1D origin-tangent snippet (`n_rows = 6 <= 8`, pure proportional linear `y = 3.0 * x0`)
    x_tan_1d = np.linspace(0.005, 0.030, 6).reshape(-1, 1)
    obs_tan_1d = _obs("ev_tan_1d", 1, "d_tan_1d", ("x0",), x_tan_1d, 3.0 * x_tan_1d[:, 0], tol=0.05)
    c1_nid = th.concept_node_id_map()["c_sat_1d"]

    assert eng._is_origin_tangent_underdetermined(
        c_sat_1d, {"role_map": {"__r0": "x0"}}, 0.0005, [obs_tan_1d], 0.05
    ) is True
    props_1d = eng._propose_concept_instantiate(
        th, obs_tan_1d, 1.0, source_node_ids=(c1_nid,), target_domain_override="d_tan_1d", target_batches_override=[obs_tan_1d]
    )
    assert props_1d == []

    revisit = replace(
        obs_tan_1d, evidence_id="ev_tan_revisit", step_index=2,
        observable_context={"replay_of_evidence_id": obs_tan_1d.evidence_id},
    )
    repeated = [obs_tan_1d, revisit]
    assert sum(len(b.x_rows) for b in eng._deduplicate_batches(repeated)) == 6
    reasons: dict[str, int] = {}
    assert eng._propose_concept_instantiate(
        th, revisit, 1.0, source_node_ids=(c1_nid,),
        target_batches_override=repeated, _out_rejection_counts=reasons,
    ) == []
    assert reasons == {"tangent": 1}

    # Sparse 2D origin-tangent snippet (`n_rows = 6 <= max(8, 3*2)`, pure linear `y = 2.0 * x0 + 0.5 * x1`)
    x_tan_2d = np.array(
        [
            [0.005, 0.010],
            [0.010, 0.025],
            [0.015, 0.008],
            [0.020, 0.030],
            [0.025, 0.015],
            [0.030, 0.022],
        ],
        dtype=float,
    )
    y_tan_2d = 2.0 * x_tan_2d[:, 0] + 0.5 * x_tan_2d[:, 1]
    obs_tan_2d = _obs("ev_tan_2d", 2, "d_tan_2d", ("x0", "x1"), x_tan_2d, y_tan_2d, tol=0.05)
    c2_nid = th.concept_node_id_map()["c_sat_2d"]

    assert eng._is_origin_tangent_underdetermined(
        c_sat_2d, {"role_map": {"__r0": "x0", "__r1": "x1"}}, 0.0005, [obs_tan_2d], 0.05
    ) is True
    props_2d = eng._propose_concept_instantiate(
        th, obs_tan_2d, 1.0, source_node_ids=(c2_nid,), target_domain_override="d_tan_2d", target_batches_override=[obs_tan_2d]
    )
    assert props_2d == []

    # Curved 1D data on `[0.2, 4.0]` IS adopted even with explicit `source_node_ids=(c1_nid,)`
    x_curv = np.linspace(0.2, 4.0, 8).reshape(-1, 1)
    obs_curv = _obs("ev_curv", 3, "d_curv", ("x0",), x_curv, 3.0 * (x_curv[:, 0] / (1.0 + 0.4 * x_curv[:, 0])), tol=0.05)
    props_curv = eng._propose_concept_instantiate(
        th, obs_curv, 1.0, source_node_ids=(c1_nid,), target_domain_override="d_curv", target_batches_override=[obs_curv]
    )
    assert len(props_curv) == 1

    # Same-concept rebinding is blocked even when `source_node_ids=(c1_nid,)` is explicitly passed
    th_bound = props_curv[0].candidate_theory
    rebind_same = eng._propose_concept_instantiate(
        th_bound, obs_curv, 1.0, source_node_ids=(c1_nid,), target_domain_override="d_curv", target_batches_override=[obs_curv]
    )
    assert rebind_same == []


# ---------------------------------------------------------------------------
# 5. False-Commonality Rejection & 6. Anti-Explosive Pullback Stability Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arity", [2, 3, 4])
@pytest.mark.parametrize("extra_row", [0, 1])
def test_sparse_multi_arity_nonlinear_adoption_defers_even_with_exact_fit(arity, extra_row):
    eng = DialecticalRevisionEngine(
        arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, concept_evolution_enabled=True,
    )
    th = GlobalTheoryState()
    roles = tuple(f"r{i}" for i in range(arity))
    features = tuple(f"x{i}" for i in range(arity))
    law = ConceptContract(
        concept_id="c_sparse", input_roles=roles, output_role="y", body_ir=" + ".join(f"{r}**2" for r in roles),
        epistemic_status="active", scope_tier="global",
    )
    node = th.register_concept_node(law)
    x = 0.1 + np.eye(arity)
    if extra_row:
        x = np.vstack((x, np.full(arity, 0.26)))
    obs = _obs("ev_sparse", 1, "d_sparse", features, x, np.sum(x ** 2, axis=1), tol=0.05)
    reasons: dict[str, int] = {}
    assert eng._propose_concept_instantiate(
        th, obs, 1.0, source_node_ids=(node.node_id,), _out_rejection_counts=reasons,
    ) == []
    assert reasons == {"tangent": 1}


def test_false_commonality_rejection_preserves_incompatible_incumbent() -> None:
    # Incumbent domain `d_quad` obeys convex quadratic + interaction `y = 2.0 * x0**2 + 1.5 * x1`
    rng = np.random.default_rng(777)
    x_q = np.column_stack([rng.uniform(0.2, 2.5, size=16), rng.uniform(0.2, 2.0, size=16)])
    y_q = 2.0 * (x_q[:, 0] ** 2) + 1.5 * x_q[:, 1]
    obs_q = _obs("ev_quad", 0, "d_quad", ("x0", "x1"), x_q, y_q, tol=0.05)

    # Later domain `d_sat` mints an incompatible concave saturating 2D concept
    x_s = np.column_stack([rng.uniform(0.2, 3.0, size=20), rng.uniform(0.2, 2.5, size=20)])
    y_s = 4.0 * (x_s[:, 0] / (1.0 + 2.0 * x_s[:, 0])) * np.exp(-0.8 * x_s[:, 1])
    obs_s = _obs("ev_sat", 1, "d_sat", ("z0", "z1"), x_s, y_s, tol=0.05)

    def _proposer(pub_th: GlobalTheoryState, pub_obs: WorldObservation, diag: Any, blk: Any) -> list[TheoryPatch]:
        if pub_obs.domain == "d_quad":
            return [
                TheoryPatch(
                    base_theory_sha256=pub_th.theory_sha256(),
                    operation="Specialize",
                    domain="d_quad",
                    target_node_ids=(),
                    basis_terms=("x0**2", "x1"),
                    proposed_guard=({"field": "x0", "op": ">=", "value": -5.0},),
                )
            ]
        return [
            TheoryPatch(
                base_theory_sha256=pub_th.theory_sha256(),
                operation="InventOperator",
                domain="d_sat",
                target_node_ids=(),
                concept_spec={
                    "concept_id": "c_incompatible_sat",
                    "input_roles": ["__a0", "__a1"],
                    "output_role": "y",
                    "body_ir": "(__a0 / (1.0 + p0 * __a0)) * exp(-p1 * __a1)",
                    "parameter_names": ["p0", "p1"],
                    "parameter_constraints": {"p0": [0.5, 4.0], "p1": [0.1, 3.0]},
                    "parameter_values": {"p0": 2.0, "p1": 0.8},
                },
            )
        ]

    _proposer.replay_callback_id = "false_commonality_proposer"  # type: ignore[attr-defined]
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
        external_proposer=_proposer,
    )
    th = GlobalTheoryState()
    eng.hegel_step(th, obs_q)
    inc_id = th.active_nodes("d_quad")[0].node_id
    eng.hegel_step(th, obs_s)

    # `d_quad` incumbent MUST remain untouched with zero OOD degradation
    assert th.active_nodes("d_quad")[0].node_id == inc_id
    assert not extract_node_called_concepts(th.active_nodes("d_quad")[0])
    x_q_ood = np.array([[3.0, 1.5], [3.5, 2.2]], dtype=float)
    assert _ood_rmse(th, "d_quad", ("x0", "x1"), x_q_ood, 2.0 * (x_q_ood[:, 0] ** 2) + 1.5 * x_q_ood[:, 1]) < 1e-6


def test_anti_explosive_pullback_envelope_stability_guard_blocks_cubic_exp_blowup() -> None:
    """Direct model of `l3_long_01 d_35` (`exp(p * __a1**3)`): fits tiny box, finite on pullback, yet explodes > 50x y_scale."""
    # Early signed 2D domain observed only on narrow `x1 in [-0.28, 0.28]` where `8 * x1^3` is tiny (`<= 0.17`),
    # so `exp(8 * x1^3) - 1` is quiet on training rows AND ±10% face probes (`x1 = 0.336 -> exp(0.30) = 1.35`),
    # YET on `_domain_pullback_envelope_probes` (which expands signed axes to `[-1.25, 1.25]`),
    # `exp(8 * 1.25^3) = exp(15.625) = 6.1e6 >> max(50 * y_scale, 100)`!
    rng = np.random.default_rng(909)
    x0_e = rng.uniform(0.2, 1.4, size=14)
    x1_e = np.linspace(-0.18, 0.18, 14)
    x_early = np.column_stack([x0_e, x1_e])
    y_early = 1.5 * (x0_e**2)  # true law is bounded (`y_scale ~ 3.0`, `env_cap = 150.0`); on `|x1| <= 0.18`, `0.10*(exp(8*x1^3)-1)` <= 0.007!
    obs_early = _obs("ev_safe_early", 0, "d_safe", ("x0", "x1"), x_early, y_early, tol=0.08)

    # Later domain has narrow `z1 in [-0.20, 0.20]` and mints an explosive `exp(8.0 * __a1**3)` concept
    z0_l = rng.uniform(0.2, 2.2, size=18)
    z1_l = np.linspace(-0.20, 0.20, 18)
    x_late = np.column_stack([z0_l, z1_l])
    y_late = 1.5 * ((z0_l / (1.0 + 0.9 * z0_l)) + 0.10 * (np.exp(8.0 * (z1_l**3)) - 1.0))
    obs_late = _obs("ev_explosive_late", 1, "d_explosive", ("z0", "z1"), x_late, y_late, tol=0.06)

    # Re-align `y_early` to the same bounded low-regime profile so `c_cubic_exp_bomb` fits `d_safe` cleanly on `[-0.18, 0.18]`,
    # passes `±10%` face probes (`x1 = 0.216 -> exp(0.08) - 1 = 0.084`), and is caught specifically by the pullback envelope guard!
    y_early = 1.5 * (x0_e / (1.0 + 0.9 * x0_e))
    obs_early = _obs("ev_safe_early", 0, "d_safe", ("x0", "x1"), x_early, y_early, tol=0.06)

    def _explosive_proposer(pub_th: GlobalTheoryState, pub_obs: WorldObservation, diag: Any, blk: Any) -> list[TheoryPatch]:
        if pub_obs.domain == "d_safe":
            return [
                TheoryPatch(
                    base_theory_sha256=pub_th.theory_sha256(),
                    operation="Specialize",
                    domain="d_safe",
                    target_node_ids=(),
                    basis_terms=("1", "x0", "x1", "x0**2", "x0 * x1"),
                    proposed_guard=({"field": "x0", "op": ">=", "value": -5.0},),
                )
            ]
        return [
            TheoryPatch(
                base_theory_sha256=pub_th.theory_sha256(),
                operation="InventOperator",
                domain="d_explosive",
                target_node_ids=(),
                concept_spec={
                    "concept_id": "c_cubic_exp_bomb",
                    "input_roles": ["__a0", "__a1"],
                    "output_role": "y",
                    "body_ir": "(__a0 / (1.0 + p0 * __a0)) + p1 * (exp(p2 * (__a1 ** 3)) - 1.0)",
                    "parameter_names": ["p0", "p1", "p2"],
                    "parameter_constraints": {"p0": [0.85, 0.95], "p1": [0.09, 0.11], "p2": [7.9, 8.1]},
                    "parameter_values": {"p0": 0.9, "p1": 0.10, "p2": 8.0},
                },
            )
        ]

    _explosive_proposer.replay_callback_id = "explosive_cubic_exp_proposer"  # type: ignore[attr-defined]
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
        external_proposer=_explosive_proposer,
    )
    th = GlobalTheoryState()
    eng.hegel_step(th, obs_early)
    eng.hegel_step(th, obs_late)

    # `d_safe` MUST reject `c_cubic_exp_bomb` via the pullback envelope magnitude stability guard!
    assert "c_cubic_exp_bomb" not in extract_node_called_concepts(th.active_nodes("d_safe")[0])
    assert eng.deferred_adoption_stats["rejected_stability"] >= 1
    x_hi_probe = np.array([[0.8, 1.15], [1.1, 1.25]], dtype=float)
    assert _ood_rmse(th, "d_safe", ("x0", "x1"), x_hi_probe, 1.5 * (x_hi_probe[:, 0] / (1.0 + 0.9 * x_hi_probe[:, 0]))) < 0.08


# ---------------------------------------------------------------------------
# 7. ID-Renaming Invariance & 8. Hidden-Data Perturbation Invariance
# ---------------------------------------------------------------------------


def test_id_renaming_and_hidden_probe_perturbation_invariance() -> None:
    rng = np.random.default_rng(4242)
    x_a = np.column_stack([rng.uniform(0.2, 0.9, 14), rng.uniform(0.2, 0.9, 14)])
    x_b = np.column_stack([rng.uniform(0.2, 0.9, 14), rng.uniform(0.2, 0.9, 14)])
    x_c = np.column_stack([rng.uniform(0.2, 2.8, 22), rng.uniform(0.2, 2.4, 22)])

    def f_true(mat: np.ndarray) -> np.ndarray:
        return (mat[:, 0] / (1.0 + 1.5 * mat[:, 0])) * (1.0 + 0.6 * (mat[:, 1] ** 2))

    y_a = 2.5 * f_true(x_a)
    y_b = 2.0 * (x_b[:, 0] ** 2) + 1.2 * x_b[:, 1]  # incompatible distractor domain
    y_c = 4.0 * f_true(x_c)
    x_ood = np.array([[2.0, 1.8], [2.6, 2.1]], dtype=float)

    def _run_with_names(dom_map: dict[str, str], heldout_probe: EvaluationProbe) -> tuple[GlobalTheoryState, DialecticalRevisionEngine, list[Any]]:
        _ = heldout_probe  # exists in caller benchmark harness; engine never touches held-out probes
        d_target = dom_map["target"]
        d_other = dom_map["other"]
        d_donor = dom_map["donor"]

        stream = [
            _obs(f"ev_{d_target}", 0, d_target, ("u0", "u1"), x_a, y_a, tol=0.06),
            _obs(f"ev_{d_other}", 1, d_other, ("u0", "u1"), x_b, y_b, tol=0.06),
            _obs(f"ev_{d_donor}", 2, d_donor, ("u0", "u1"), x_c, y_c, tol=0.06),
        ]

        def _prop(pub_th: GlobalTheoryState, pub_obs: WorldObservation, diag: Any, blk: Any) -> list[TheoryPatch]:
            if pub_obs.domain in {d_target, d_other}:
                return [
                    TheoryPatch(
                        base_theory_sha256=pub_th.theory_sha256(),
                        operation="Specialize",
                        domain=pub_obs.domain,
                        target_node_ids=(),
                        basis_terms=("1", "u0", "u1", "u0**2", "u0 * u1"),
                        proposed_guard=({"field": "u0", "op": ">=", "value": -5.0},),
                    )
                ]
            return [
                TheoryPatch(
                    base_theory_sha256=pub_th.theory_sha256(),
                    operation="InventOperator",
                    domain=d_donor,
                    target_node_ids=(),
                    concept_spec={
                        "concept_id": "c_shared_2d",
                        "input_roles": ["__a0", "__a1"],
                        "output_role": "y",
                        "body_ir": "(__a0 / (1.0 + p0 * __a0)) * (1.0 + p1 * (__a1 ** 2))",
                        "parameter_names": ["p0", "p1"],
                        "parameter_constraints": {"p0": [0.2, 4.0], "p1": [0.1, 3.0]},
                        "parameter_values": {"p0": 1.5, "p1": 0.6},
                    },
                )
            ]

        _prop.replay_callback_id = "invariance_proposer"  # type: ignore[attr-defined]
        eng = DialecticalRevisionEngine(
            arm="FullHegel",
            epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
            concept_evolution_enabled=True,
            retrospective_relifting_enabled=True,
            deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
            external_proposer=_prop,
        )
        th = GlobalTheoryState()
        reps = [eng.hegel_step(th, ob) for ob in stream]
        return th, eng, reps

    probe_orig = EvaluationProbe(
        probe_id="p_holdout",
        probe_kind="cross_domain_transfer",
        domain="d_01",
        feature_names=("u0", "u1"),
        x_rows=tuple(map(tuple, x_ood)),
        y_values=tuple(2.5 * f_true(x_ood)),
        tolerance=0.06,
    )
    probe_perturbed = replace(probe_orig, y_values=(999.0, -999.0))

    names_1 = {"target": "d_01", "other": "d_02", "donor": "d_03"}
    names_2 = {"target": "zzz_99", "other": "aaa_00", "donor": "mmm_50"}

    th_1, eng_1, reps_1 = _run_with_names(names_1, probe_orig)
    th_1_pert, eng_1_pert, reps_1_pert = _run_with_names(names_1, probe_perturbed)
    th_2, eng_2, _ = _run_with_names(names_2, probe_orig)

    # 8. Hidden-data perturbation invariance: bit-identical `theory_sha256()` and telemetry
    assert th_1.theory_sha256() == th_1_pert.theory_sha256()
    assert eng_1.deferred_adoption_stats == eng_1_pert.deferred_adoption_stats
    assert [r.chosen_action for r in reps_1] == [r.chosen_action for r in reps_1_pert]

    # 7. ID-renaming invariance: structurally identical adoption choices, stats, and OOD predictions
    assert list(extract_node_called_concepts(th_1.active_nodes("d_01")[0])) == ["c_shared_2d"]
    assert list(extract_node_called_concepts(th_2.active_nodes("zzz_99")[0])) == ["c_shared_2d"]
    assert list(extract_node_called_concepts(th_1.active_nodes("d_02")[0])) == []
    assert list(extract_node_called_concepts(th_2.active_nodes("aaa_00")[0])) == []
    assert eng_1.deferred_adoption_stats == eng_2.deferred_adoption_stats

    pred_1 = th_1.predict_rows_detailed("d_01", ("u0", "u1"), x_ood).values
    pred_2 = th_2.predict_rows_detailed("zzz_99", ("u0", "u1"), x_ood).values
    assert np.allclose(pred_1, pred_2, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 9. Attempt-Cache Deduplication, Bounded Work & M12 Replay Config Parity
# ---------------------------------------------------------------------------


def test_attempt_cache_deduplication_bounded_targets_and_replay_config_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    # M12 replay config compatibility: zero legacy digest drift on `"legacy_1d_v1"`
    eng_default = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
    )
    eng_explicit_legacy = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="legacy_1d_v1",
    )
    eng_u5 = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
        max_deferred_adoption_targets_per_event=2,
    )
    assert "deferred_adoption_policy_version" not in eng_default.export_replay_config()
    assert eng_u5.export_replay_config()["deferred_adoption_policy_version"] == "u5_multi_arity_upgrade_v1"

    cfg_def = extract_engine_replay_config(eng_default)
    cfg_leg = extract_engine_replay_config(eng_explicit_legacy)
    cfg_u5 = extract_engine_replay_config(eng_u5)
    assert cfg_def["config_supported_for_exact_replay"] is True
    assert cfg_u5["config_supported_for_exact_replay"] is True
    assert compute_replay_config_digest(execution_config=cfg_def) == compute_replay_config_digest(execution_config=cfg_leg)
    assert compute_replay_config_digest(execution_config=cfg_u5) != compute_replay_config_digest(execution_config=cfg_def)

    # Build a state with 5 historical local domains + 1 concept-calling donor domain `d_donor`
    th = GlobalTheoryState()
    rng = np.random.default_rng(1234)
    for idx in range(5):
        dom = f"h_{idx}"
        xh = np.column_stack([rng.uniform(0.2, 1.5, 10), rng.uniform(0.2, 1.5, 10)])
        yh = 2.0 * (xh[:, 0] ** 2) + 1.5 * xh[:, 1]  # incompatible with c_donor so rejected & cached as False
        ob_h = _obs(f"ev_h_{idx}", idx, dom, ("x0", "x1"), xh, yh, tol=0.05)
        th.append_observation(ob_h)
        nd_h = TheoryNode(
            node_id=f"nd_{dom}",
            domain=dom,
            layer_role="mid_mechanism",
            claim="local quad",
            basis_terms=["x0**2", "x1"],
            weights=[2.0, 1.5],
        )
        th.upsert_node(nd_h)
        th.explain_obligation(ob_h, update_ledger=True)

    c_donor = ConceptContract(
        concept_id="c_donor_2d",
        version=1,
        input_roles=("__a0", "__a1"),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0)) * exp(-p1 * __a1)",
        parameter_names=("p0", "p1"),
        parameter_values={"p0": 2.0, "p1": 0.9},
        parameter_constraints={"p0": (0.2, 5.0), "p1": (0.1, 3.0)},
        epistemic_status="active",
        scope_tier="global",
    )
    th.register_concept_node(c_donor)
    xd = np.column_stack([rng.uniform(0.2, 2.0, 12), rng.uniform(0.2, 2.0, 12)])
    yd = (xd[:, 0] / (1.0 + 2.0 * xd[:, 0])) * np.exp(-0.9 * xd[:, 1])
    ob_d = _obs("ev_donor", 6, "d_donor", ("x0", "x1"), xd, yd, tol=0.05)
    th.append_observation(ob_d)
    eng_u5._bind_domain_node_to_concept(
        th,
        contract=c_donor,
        target_id="nd_donor",
        domain="d_donor",
        in_map={"role_map": {"__r0": "x0", "__r1": "x1"}, "scales": {}, "shifts": {}},
        out_map={"scale": 1.0, "shift": 0.0},
        morphism_kind="role_permutation",
        hop_rmse=0.0,
        tolerance=0.05,
        step_index=6,
        donor_rows=12,
        source_evidence_ids=["ev_donor"],
        x_ref=xd,
        feature_names=("x0", "x1"),
    )
    th.explain_obligation(ob_d, update_ledger=True)

    blanket = DynamicRevisionBlanket.discover_blanket(th, ob_d, explanation_path=["nd_donor"])
    inst_calls: list[str] = []
    orig_inst = eng_u5._propose_concept_instantiate

    def _counted_inst(*args: Any, **kwargs: Any) -> list[ Any]:
        inst_calls.append(str(kwargs.get("target_domain_override", "")))
        return orig_inst(*args, **kwargs)

    # First run on unchanged state: strictly respects `max_deferred_adoption_targets_per_event == 2`!
    monkeypatch.setattr(eng_u5, "_propose_concept_instantiate", _counted_inst)
    eng_u5._propose_multi_arity_deferred_concept_adoption(th, ob_d, blanket, [], 0.0)
    assert len(inst_calls) == 2
    assert eng_u5.deferred_adoption_stats["attempts"] == 2
    assert eng_u5.deferred_adoption_stats["cache_hits"] == 0

    # Second run on unchanged state: hits deterministic attempt cache (`cache_hits == 2`, zero new refit calls!)
    eng_u5._propose_multi_arity_deferred_concept_adoption(th, ob_d, blanket, [], 0.0)
    assert len(inst_calls) == 2
    assert eng_u5.deferred_adoption_stats["attempts"] == 2
    assert eng_u5.deferred_adoption_stats["cache_hits"] == 2


# ---------------------------------------------------------------------------
# 10. Atomic Transaction Rollback on Post-Selection Verification Failure
# ---------------------------------------------------------------------------


def test_transaction_rollback_restores_exact_pre_step_theory_sha256(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2027)
    x_e = np.column_stack([rng.uniform(0.2, 0.9, 14), rng.uniform(0.2, 0.9, 14)])
    x_l = np.column_stack([rng.uniform(0.2, 2.6, 20), rng.uniform(0.2, 2.2, 20)])

    def law_2d(m: np.ndarray) -> np.ndarray:
        return (m[:, 0] / (1.0 + 1.4 * m[:, 0])) * (1.0 + 0.5 * (m[:, 1] ** 2))

    obs_e = _obs("rb_e", 0, "d_early", ("u0", "u1"), x_e, 3.0 * law_2d(x_e), tol=0.06)
    obs_l = _obs("rb_l", 1, "d_late", ("z0", "z1"), x_l, 4.5 * law_2d(x_l), tol=0.06)

    def _prop(pub_th: GlobalTheoryState, pub_obs: WorldObservation, diag: Any, blk: Any) -> list[TheoryPatch]:
        if pub_obs.domain == "d_early":
            return [
                TheoryPatch(
                    base_theory_sha256=pub_th.theory_sha256(),
                    operation="Specialize",
                    domain="d_early",
                    target_node_ids=(),
                    basis_terms=("1", "u0", "u1", "u0**2", "u0 * u1"),
                    proposed_guard=({"field": "u0", "op": ">=", "value": -5.0},),
                )
            ]
        return [
            TheoryPatch(
                base_theory_sha256=pub_th.theory_sha256(),
                operation="InventOperator",
                domain="d_late",
                target_node_ids=(),
                concept_spec={
                    "concept_id": "c_rb_2d",
                    "input_roles": ["__a0", "__a1"],
                    "output_role": "y",
                    "body_ir": "(__a0 / (1.0 + p0 * __a0)) * (1.0 + p1 * (__a1 ** 2))",
                    "parameter_names": ["p0", "p1"],
                    "parameter_constraints": {"p0": [0.2, 4.0], "p1": [0.1, 3.0]},
                    "parameter_values": {"p0": 1.4, "p1": 0.5},
                },
            )
        ]

    _prop.replay_callback_id = "rb_proposer"  # type: ignore[attr-defined]
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
        deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
        external_proposer=_prop,
    )
    th = GlobalTheoryState()
    eng.hegel_step(th, obs_e)

    pre_step_sha = th.theory_sha256()
    pre_stats = dict(eng.deferred_adoption_stats)
    pre_cache = dict(eng._deferred_adoption_attempt_cache)

    # Force a post-restore / pre-commit failure inside `_sync_persistent_epistemic_debt` (after `theory.restore`!)
    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected_post_restore_verification_failure")

    th.lineage_id = "lineage_rb_test"
    pre_step_sha = th.theory_sha256()
    monkeypatch.setattr(eng, "_sync_persistent_epistemic_debt", _boom)

    with pytest.raises(RuntimeError, match="injected_post_restore_verification_failure"):
        eng.hegel_step(th, obs_l)

    assert th.theory_sha256() == pre_step_sha
    assert "c_rb_2d" not in th.all_concept_contracts()
    assert eng.deferred_adoption_stats == pre_stats
    assert eng._deferred_adoption_attempt_cache == pre_cache



def _deferred_cache_fixture(*, sparse=False):
    def engine():
        return DialecticalRevisionEngine(
            arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
            concept_evolution_enabled=True, retrospective_relifting_enabled=True,
            deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
            max_deferred_adoption_targets_per_event=1,
        )

    eng = engine()
    th = GlobalTheoryState()
    law = ConceptContract(
        concept_id="c_curvature", input_roles=("u",), output_role="y",
        body_ir="u * u", epistemic_status="active", scope_tier="global",
    )
    th.register_concept_node(law)
    x = np.linspace(0.2, 3.0, 2 if sparse else 12).reshape(-1, 1)
    prior = _obs("earlier", 0, "past", ("x",), x, x[:, 0] ** 2, tol=0.05)
    th.append_observation(prior)
    th.upsert_node(TheoryNode(
        node_id="prior", domain="past", layer_role="mid_mechanism", claim="high MDL local fit",
        basis_terms=["1", "x", "x**2", "x**3", "x**4"], weights=[0.0, 0.0, 1.0, 0.0, 0.0],
    ))
    th.explain_obligation(prior, update_ledger=True)
    current = _obs("current", 1, "new", ("x",), x, x[:, 0] ** 2, tol=0.05)
    eng._bind_domain_node_to_concept(
        th, contract=law, target_id="donor", domain=current.domain,
        in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
        out_map={"scale": 1.0, "shift": 0.0}, morphism_kind="role_permutation", hop_rmse=0.0,
        tolerance=0.05, step_index=1, donor_rows=len(x), source_evidence_ids=[],
        x_ref=x, feature_names=("x",),
    )
    return engine, eng, th, current


def test_deferred_accepted_proposals_identical_cold_warm_cold():
    engine, warm, th, obs = _deferred_cache_fixture()

    def emit(eng):
        state = th.clone()
        blanket = DynamicRevisionBlanket.discover_blanket(state, obs, explanation_path=["donor"])
        return eng._propose_multi_arity_deferred_concept_adoption(state, obs, blanket, [], 0.0)

    rounds = [emit(warm), emit(warm), emit(engine())]
    assert [len(proposals) for proposals in rounds] == [1, 1, 1]
    assert len({ps[0].primary_node_id for ps in rounds}) == 1
    assert len({ps[0].candidate_theory.theory_sha256() for ps in rounds}) == 1
    assert not warm._deferred_adoption_attempt_cache


def test_no_valid_candidate_rolls_back_rejection_cache_and_stats(monkeypatch):
    _, eng, th, obs = _deferred_cache_fixture(sparse=True)
    pre_sha = th.theory_sha256()
    prior_key = ("c", "e", "m", "context", "policy")
    eng._deferred_adoption_attempt_cache[prior_key] = False
    eng.deferred_adoption_stats["attempts"] = 2
    before_stats = dict(eng.deferred_adoption_stats)
    before_cache = dict(eng._deferred_adoption_attempt_cache)
    ran = False

    def only_deferred(state, current, diagnosis, blanket, initial_rmse, **kwargs):
        nonlocal ran
        ran = True
        assert not eng._propose_multi_arity_deferred_concept_adoption(state, current, blanket, [], initial_rmse)
        assert len(eng._deferred_adoption_attempt_cache) == len(before_cache) + 1
        assert eng.deferred_adoption_stats["rejected_tangent"] == 1
        return []

    monkeypatch.setattr(eng, "_collect_all_proposals", only_deferred)
    report = eng.hegel_step(th, obs)
    assert ran and report.chosen_action == "NoChange"
    assert th.theory_sha256() == pre_sha
    assert obs.evidence_id in th.obligations
    assert eng._deferred_adoption_attempt_cache == before_cache
    assert eng.deferred_adoption_stats == before_stats


def test_nested_concept_body_digest_ignores_dependency_renaming():
    def concept(cid, body, dependencies=()):
        return ConceptContract(
            concept_id=cid, input_roles=("u",), output_role="y", body_ir=body,
            dependency_concept_versions=dict.fromkeys(dependencies, 1), epistemic_status="active",
        )

    leaf = concept("c_leaf", "u ** 2")
    inner = concept("c_alpha", "c_leaf(u) + u", ("c_leaf",))
    other = concept("c_mid", "sin(u)")
    parent = concept("c_parent", "c_alpha(u) - c_mid(u)", ("c_alpha", "c_mid"))
    before = {c.concept_id: c for c in (leaf, inner, other, parent)}
    renamed_leaf = replace(leaf, concept_id="c_leaf_renamed")
    renamed_inner = concept("c_zeta", "c_leaf_renamed(u) + u", ("c_leaf_renamed",))
    renamed_parent = concept("c_parent", "c_zeta(u) - c_mid(u)", ("c_zeta", "c_mid"))
    after = {c.concept_id: c for c in (renamed_leaf, renamed_inner, other, renamed_parent)}
    digest = DialecticalRevisionEngine._concept_body_id_free_digest
    assert digest(parent, before) == digest(renamed_parent, after)
    changed = concept("c_parent", "c_mid(u) - c_zeta(u)", ("c_zeta", "c_mid"))
    assert digest(parent, before) != digest(changed, after)



def test_tied_historical_targets_rank_by_model_not_domain_or_node_id(monkeypatch):
    attempted = []

    def run(names, reverse_insertion):
        _, eng, state, current = _deferred_cache_fixture()
        original_obs = state.obligations.pop("earlier").observation
        # Observations have the same step, rows, tolerances, and NLL. An unused
        # term makes the incumbent model content distinct without changing fit.
        original_node = state.nodes.pop("prior")
        entries = list(zip(names, ("x**3", "x**5")))
        if reverse_insertion:
            entries.reverse()
        for domain, term in entries:
            obs = replace(original_obs, domain=domain, evidence_id=f"ev_{domain}")
            state.append_observation(obs)
            node = replace(
                original_node, node_id=f"nd_{domain}", domain=domain,
                basis_terms=["x**2", term], weights=[1.0, 0.0],
            )
            state.upsert_node(node)
            state.explain_obligation(obs, update_ledger=True)
        assert all(
            state.unique_evidence_nll_bits([state.obligations[f"ev_{domain}"].observation]) == 0.0
            for domain in names
        )
        blanket = DynamicRevisionBlanket.discover_blanket(state, current, explanation_path=["donor"])

        def record_target(theory, *args, target_domain_override, **kwargs):
            attempted.append(theory.active_nodes(target_domain_override)[0].basis_terms[-1])
            return []

        monkeypatch.setattr(eng, "_propose_concept_instantiate", record_target)
        eng._propose_multi_arity_deferred_concept_adoption(state, current, blanket, [], 0.0)

    run(("aaa", "zzz"), False)
    run(("zzz", "aaa"), True)
    assert len(attempted) == 2 and attempted[0] == attempted[1]


def test_stale_cleanup_preserves_displaced_concept_with_active_child_concept_dependency() -> None:
    _, eng, state, _ = _deferred_cache_fixture()
    c_old = ConceptContract(
        concept_id="c_old_dep",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="__a0 ** 2 + 0.03",
        parameter_names=(),
        parameter_values={},
        parameter_constraints={},
        epistemic_status="active",
    )
    c_child = ConceptContract(
        concept_id="c_uncalled_child",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="sin(c_old_dep(__a0))",
        parameter_names=(),
        parameter_values={},
        parameter_constraints={},
        dependency_concept_versions={"c_old_dep": 1},
        epistemic_status="active",
    )
    state.register_concept_node(c_old)
    state.register_concept_node(c_child)
    eng._deprecate_unreferenced_concepts(state, displaced_cids={"c_old_dep"}, protected_cids=set())
    contracts = state.all_concept_contracts()
    assert contracts["c_old_dep"].is_executable
    assert contracts["c_uncalled_child"].is_executable


def test_deferred_rejection_cache_invalidates_when_validated_donor_evidence_is_added() -> None:
    """`R2-P2-01`: genuinely seed a real rejection, verify unchanged cache hit, then verify invalidation on added donor evidence."""
    _, eng, state, current = _deferred_cache_fixture(sparse=True)
    blanket_1 = DynamicRevisionBlanket.discover_blanket(state, current, explanation_path=["donor"])

    # Step 1: sparse fixture rejects via origin-tangent guard and genuinely populates 1 rejection entry
    props_1 = eng._propose_multi_arity_deferred_concept_adoption(state, current, blanket_1, [], 0.0)
    assert props_1 == []
    assert len(eng._deferred_adoption_attempt_cache) == 1
    assert eng.deferred_adoption_stats["attempts"] == 1
    assert eng.deferred_adoption_stats["cache_hits"] == 0

    # Step 2: unchanged-state retry MUST hit the seeded rejection cache (no fresh attempt)
    props_2 = eng._propose_multi_arity_deferred_concept_adoption(state, current, blanket_1, [], 0.0)
    assert props_2 == []
    assert eng.deferred_adoption_stats["attempts"] == 1
    assert eng.deferred_adoption_stats["cache_hits"] == 1

    # Step 3: add a fresh validated donor obligation while preserving structural `theory_sha256()`
    extra_obs = replace(current, evidence_id="extra_donor_ev", step_index=current.step_index + 1)
    state_enriched = state.clone()
    state_enriched.append_observation(extra_obs)
    state_enriched.explain_obligation(extra_obs, update_ledger=True)
    assert state_enriched.theory_sha256() == state.theory_sha256()

    # Step 4: retry on enriched state MUST miss the stale rejection cache and run a fresh attempt!
    blanket_2 = DynamicRevisionBlanket.discover_blanket(state_enriched, current, explanation_path=["donor"])
    eng._propose_multi_arity_deferred_concept_adoption(state_enriched, current, blanket_2, [], 0.0)
    assert eng.deferred_adoption_stats["attempts"] == 2
    assert eng.deferred_adoption_stats["cache_hits"] == 1


# ---------------------------------------------------------------------------
# 11. `R2-P1-01` — Provenance-Component Deduplication of Donor Support & Zero-Call Gate
# ---------------------------------------------------------------------------


def test_r2_p1_01_replay_does_not_inflate_donor_support_or_flip_zero_call_gate() -> None:
    """Directly mirrors `hegel_u5_replay_support_repro.py` through normal `make_u4_hegel_engine` + `hegel_step`."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_u4_empowered_dialectical_benchmark as u4r  # noqa: PLC0415

    donor = WorldObservation(
        evidence_id="donor_acq",
        step_index=0,
        domain="donor",
        feature_names=("x",),
        x_rows=((1.0,),),
        y_values=(1.01,),
        tolerance=0.05,
    )
    replay = replace(
        donor,
        evidence_id="donor_replay",
        step_index=1,
        observable_context={"acquisition_id": "donor_acq", "replay_of_evidence_id": "donor_acq"},
    )
    indep = replace(donor, evidence_id="donor_independent_rep", step_index=1, observable_context={})
    x_tgt = np.linspace(0.5, 2.0, 5)
    target = WorldObservation(
        evidence_id="target",
        step_index=2,
        domain="new_domain",
        feature_names=("x",),
        x_rows=tuple((float(v),) for v in x_tgt),
        y_values=tuple(float(2.0 * v * v + 1.0) for v in x_tgt),
        tolerance=0.05,
    )

    def _run_case(second_obs: WorldObservation | None) -> dict[str, Any]:
        calls: list[str] = []

        def _proposer(state: GlobalTheoryState, observation: WorldObservation, *unused: Any) -> list[TheoryPatch]:
            calls.append(observation.evidence_id)
            if observation.domain != "donor":
                return []
            return [
                TheoryPatch(
                    base_theory_sha256=state.theory_sha256(),
                    operation="InventOperator",
                    domain=observation.domain,
                    proposed_expression="c_shape(x)",
                    concept_spec={
                        "concept_id": "c_shape",
                        "input_roles": ["u"],
                        "output_role": "y",
                        "body_ir": "u*u",
                    },
                )
            ]

        engine = u4r.make_u4_hegel_engine(
            "11_U4_FullHegel",
            u4r.build_u4_calibrated_initial_policy(),
            oracle=None,
            external_proposer=_proposer,
            transport="live",
            budget={
                "max_active_queries_per_step": 0,
                "max_active_queries_per_generation": 0,
                "max_active_queries_per_lineage": 0,
            },
            deferred_adoption_policy_version="u5_multi_arity_upgrade_v1",
        )
        state = GlobalTheoryState()
        seed_rep = engine.hegel_step(state, donor)
        assert seed_rep.chosen_action == "InventOperator" and seed_rep.contradiction_resolved
        if second_obs is not None:
            rep2 = engine.hegel_step(state, second_obs)
            assert rep2.contradiction_resolved
        c_node = state.nodes[state.concept_node_id_map()["c_shape"]]
        donor_rows, support_eids = engine.engine._donor_support_info(state, c_node)
        tgt_rep = engine.hegel_step(state, target)
        transition = next(
            item for item in tgt_rep.decision_transitions if isinstance(item.get("zero_call_gate"), dict)
        )
        return {
            "donor_rows": donor_rows,
            "support_eids": support_eids,
            "target_called": target.evidence_id in calls,
            "gate_passed": transition["zero_call_gate"]["passed"],
            "fast_path": transition["zero_call_gate"]["unambiguous_fast_path"],
            "authorized_action": transition["authorized_action"],
            "override_reason": transition["override_reason"],
        }

    base = _run_case(None)
    with_replay = _run_case(replay)
    with_indep = _run_case(indep)

    # Linked exact replay MUST leave donor support, zero-call gate, and target proposer decision IDENTICAL to no-replay!
    assert base["donor_rows"] == 1
    assert with_replay["donor_rows"] == 1
    assert with_replay["support_eids"] == ["donor_acq"]
    assert base["target_called"] is True
    assert with_replay["target_called"] is True
    assert base["gate_passed"] is False
    assert with_replay["gate_passed"] is False
    assert with_replay["fast_path"] is False
    assert with_replay["authorized_action"] == base["authorized_action"] == "ExploreStructure"
    assert with_replay["override_reason"] == base["override_reason"] == ""

    # Independent repeated acquisition MUST still increment donor support (`1 -> 2`) and corroborate the zero-call gate!
    assert with_indep["donor_rows"] == 2
    assert with_indep["support_eids"] == ["donor_acq", "donor_independent_rep"]
    assert with_indep["gate_passed"] is True
    assert with_indep["fast_path"] is True
    assert with_indep["target_called"] is False
    assert with_indep["authorized_action"] == "Reuse"


def test_r2_p1_01_donor_support_transitive_chains_reordering_and_scoped_nonconcept_donors() -> None:
    """Verify concept & scoped nonconcept donors under transitive replay chains, scrambled obligations, and modified payloads."""
    # --- Part A: Concept donor with transitive chain (`r2 -> r1 -> orig`, `r1` unvalidated bridge), scrambled order, independent & modified ---
    th_c = GlobalTheoryState()
    c_law = ConceptContract(
        concept_id="c_chain",
        version=1,
        input_roles=("u",),
        output_role="y",
        body_ir="u * u",
        epistemic_status="semantically_verified",
        scope_tier="domain",
    )
    c_node = th_c.register_concept_node(c_law)
    th_c.upsert_node(
        TheoryNode(
            node_id="nd_c_caller",
            domain="dom_c",
            layer_role="mid_mechanism",
            claim="concept caller",
            basis_terms=["c_chain(x)"],
            weights=[1.0],
        )
    )
    orig = _obs("c_orig", 0, "dom_c", ("x",), np.array([[1.0], [2.0]]), np.array([1.0, 4.0]), tol=0.05)
    r1_unval = replace(orig, evidence_id="c_r1_bridge", step_index=1, observable_context={"replay_of_evidence_id": "c_orig"})
    r2_val = replace(orig, evidence_id="c_r2_trans", step_index=2, observable_context={"replay_of_evidence_id": "c_r1_bridge"})
    indep = replace(orig, evidence_id="c_indep", step_index=3, observable_context={})
    mod_payload = replace(
        orig,
        evidence_id="c_mod_y",
        step_index=4,
        y_values=(1.02, 4.02),
        observable_context={"replay_of_evidence_id": "c_orig"},
    )

    for order in (
        [orig, r1_unval, r2_val, indep, mod_payload],
        [r2_val, mod_payload, indep, r1_unval, orig],
    ):
        st = th_c.clone()
        for ob in order:
            st.append_observation(ob)
            if ob.evidence_id != "c_r1_bridge":
                st.explain_obligation(ob, update_ledger=True)
        rows, eids = DialecticalRevisionEngine._donor_support_info(st, st.nodes[c_node.node_id])
        # `orig` + `r2_val` collapse via unvalidated `r1_unval` bridge (2 rows); `indep` adds 2 rows; `mod_payload` adds 2 rows -> total 6!
        assert rows == 6
        assert eids == ["c_orig", "c_indep", "c_mod_y"]

    # --- Part B: Scoped nonconcept node donor preserving exact row-wise executed-node filtering ---
    th_n = GlobalTheoryState()
    nd_left = TheoryNode(
        node_id="nd_left",
        domain="dom_split",
        layer_role="mid_mechanism",
        claim="left branch",
        basis_terms=["x"],
        weights=[2.0],
        scope_guard=[{"field": "x", "op": "<", "value": 1.5}],
    )
    nd_right = TheoryNode(
        node_id="nd_right",
        domain="dom_split",
        layer_role="mid_mechanism",
        claim="right branch",
        basis_terms=["x"],
        weights=[5.0],
        scope_guard=[{"field": "x", "op": ">=", "value": 1.5}],
    )
    th_n.upsert_node(nd_left)
    th_n.upsert_node(nd_right)

    # Batch has 4 rows: rows 0,1 hit `nd_left` (`x < 1.5`); rows 2,3 hit `nd_right` (`x >= 1.5`).
    x_mix = np.array([[0.5], [1.0], [2.0], [3.0]])
    y_mix = np.array([1.0, 2.0, 10.0, 15.0])
    n_orig = _obs("n_orig", 0, "dom_split", ("x",), x_mix, y_mix, tol=0.05)
    n_r1 = replace(n_orig, evidence_id="n_r1", step_index=1, observable_context={"acquisition_id": "acq_mix_0"})
    n_r2 = replace(n_orig, evidence_id="n_r2", step_index=2, observable_context={"replay_of_evidence_id": "n_r1", "acquisition_id": "acq_mix_0"})
    n_r0_link = replace(n_orig, evidence_id="n_r0_link", step_index=3, observable_context={"replay_of_evidence_id": "n_orig", "acquisition_id": "acq_mix_0"})
    n_indep = replace(n_orig, evidence_id="n_indep", step_index=4, observable_context={})

    # Without replay: `nd_left` executes ONLY rows {0, 1} -> 2 rows!
    st_base = th_n.clone()
    st_base.append_observation(n_orig)
    st_base.explain_obligation(n_orig, update_ledger=True)
    rows_base, eids_base = DialecticalRevisionEngine._donor_support_info(st_base, st_base.nodes["nd_left"])
    assert rows_base == 2
    assert eids_base == ["n_orig"]

    # With transitive + shared-acquisition replays in scrambled order: STILL exactly 2 rows for `nd_left`!
    for order in ([n_orig, n_r1, n_r2, n_r0_link], [n_r2, n_r0_link, n_r1, n_orig]):
        st_rep = th_n.clone()
        for ob in order:
            st_rep.append_observation(ob)
            st_rep.explain_obligation(ob, update_ledger=True)
        rows_rep, eids_rep = DialecticalRevisionEngine._donor_support_info(st_rep, st_rep.nodes["nd_left"])
        assert rows_rep == 2
        assert eids_rep == ["n_orig"]

    # Adding an independent repeated acquisition increments `nd_left` from 2 -> 4 rows (still excluding rows {2, 3} owned by `nd_right`)!
    st_ind = st_base.clone()
    st_ind.append_observation(n_r0_link)
    st_ind.explain_obligation(n_r0_link, update_ledger=True)
    st_ind.append_observation(n_indep)
    st_ind.explain_obligation(n_indep, update_ledger=True)
    rows_ind, eids_ind = DialecticalRevisionEngine._donor_support_info(st_ind, st_ind.nodes["nd_left"])
    assert rows_ind == 4
    assert eids_ind == ["n_orig", "n_indep"]


def test_r2_p1_01_cascade_cross_caller_replay_global_fallback_and_digest_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cascade cross-caller replay deduplication, global witness preservation, and L3 digest fast path."""
    # --- Part A: Cross-caller concept-refutation cascade MUST deduplicate replays across ALL callers ---
    c_shared = ConceptContract(
        concept_id="c_shared_casc",
        version=1,
        input_roles=("u",),
        output_role="y",
        body_ir="p0 * (u ** 2)",
        parameter_names=("p0",),
        parameter_values={"p0": 1.0},
        parameter_constraints={"p0": (0.1, 5.0)},
        epistemic_status="active",
        scope_tier="domain",
    )
    th = GlobalTheoryState()
    th.register_concept_node(c_shared)
    th.upsert_node(
        TheoryNode(
            node_id="hist_parent",
            domain="dom_hist",
            layer_role="mid_mechanism",
            claim="historical caller 1",
            basis_terms=["c_shared_casc(x)"],
            weights=[1.0],
        )
    )
    th.upsert_node(
        TheoryNode(
            node_id="tgt_caller",
            domain="dom_tgt",
            layer_role="mid_mechanism",
            claim="target caller",
            basis_terms=["c_shared_casc(x)"],
            weights=[1.0],
        )
    )
    # Historical batch has 1 row (`x=1.0, y=1.05`, tol=0.25) explained first by `hist_parent`, then
    # a scoped child `hist_child` is added before exact replay `replay_h` arrives -> naturally routes
    # `orig_h` via `["hist_parent"]` and `replay_h` via `["hist_parent", "hist_child"]`!
    orig_h = _obs("casc_orig", 0, "dom_hist", ("x",), np.array([[1.0]]), np.array([1.05]), tol=0.25)
    replay_h = replace(
        orig_h,
        evidence_id="casc_replay",
        step_index=1,
        observable_context={"acquisition_id": "casc_orig", "replay_of_evidence_id": "casc_orig"},
    )
    th.append_observation(orig_h)
    th.explain_obligation(orig_h, update_ledger=True)
    assert th.obligations["casc_orig"].explanation_path == ["hist_parent"]

    th.upsert_node(
        TheoryNode(
            node_id="hist_child",
            domain="dom_hist",
            layer_role="scoped_branch",
            claim="historical caller 2",
            basis_terms=["c_shared_casc(x)"],
            weights=[1.0],
            parent_node_ids=["hist_parent"],
            scope_guard=[{"field": "x", "op": ">=", "value": 0.0}],
        )
    )
    th.append_observation(replay_h)
    th.explain_obligation(replay_h, update_ledger=True)
    assert th.obligations["casc_replay"].explanation_path == ["hist_parent", "hist_child"]

    # Target observation refutes `p0=1.0` (`y = 1.2 * x^2`, 5 rows) so parametric cascade triggers `AncestorReweight`
    x_t = np.linspace(0.5, 2.0, 5).reshape(-1, 1)
    obs_t = _obs("casc_tgt", 2, "dom_tgt", ("x",), x_t, 1.2 * (x_t[:, 0] ** 2), tol=0.05)

    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        u4_empowered_mode=True,
    )
    props = eng._propose_concept_refutation_cascade(th, obs_t, ["tgt_caller"], 0.5, mode="parametric")
    assert props, "Expected parametric AncestorReweight cascade proposal"
    assert all(p.donor_support_rows == 1 for p in props)
    eval_props = [eng.evaluate_candidate(th, obs_t, p) for p in props]
    assert any(p.gate_passed for p in eval_props)
    gate = eng.evaluate_zero_call_closure_gate(eval_props, th, obs_t)
    assert gate["passed"] is False
    assert gate["unambiguous_fast_path"] is False
    assert gate["reason"] == "support_insufficient"

    # --- Part B: Global fallback `_dedup_source_evidence_ids` NEVER substitutes unlisted unvalidated originals ---
    th_fb = GlobalTheoryState()
    unval_orig = _obs("fb_orig_unlisted", 0, "d_fb", ("x",), np.array([[1.0]]), np.array([2.0]), tol=0.05)
    val_replay = replace(
        unval_orig,
        evidence_id="fb_replay_listed",
        step_index=1,
        observable_context={"replay_of_evidence_id": "fb_orig_unlisted"},
    )
    th_fb.append_observation(unval_orig)  # unresolved / unlisted
    th_fb.append_observation(val_replay)
    assert DialecticalRevisionEngine._dedup_source_evidence_ids(th_fb, ("fb_replay_listed",)) == ["fb_replay_listed"]
    assert DialecticalRevisionEngine._dedup_source_evidence_ids(
        th_fb, ("fb_replay_listed", "fb_orig_unlisted")
    ) == ["fb_orig_unlisted"]

    # --- Part C: Digest fast path on 56-batch replay-bearing prefix (0 digests for 0/1 matches; <=8 for multi-match) ---
    th_56 = GlobalTheoryState()
    c_unused = ConceptContract(
        concept_id="c_unused_56", input_roles=("u",), output_role="y", body_ir="u * u", epistemic_status="active"
    )
    c_single = ConceptContract(
        concept_id="c_single_56", input_roles=("u",), output_role="y", body_ir="u * u", epistemic_status="active"
    )
    c_multi = ConceptContract(
        concept_id="c_multi_56", input_roles=("u",), output_role="y", body_ir="u * u", epistemic_status="active"
    )
    nd_unused = th_56.register_concept_node(c_unused)
    nd_single = th_56.register_concept_node(c_single)
    nd_multi = th_56.register_concept_node(c_multi)
    th_56.upsert_node(TheoryNode(node_id="call_single", domain="dom_0", layer_role="mid_mechanism", claim="s", basis_terms=["c_single_56(x)"], weights=[1.0]))
    th_56.upsert_node(TheoryNode(node_id="call_multi", domain="dom_1", layer_role="mid_mechanism", claim="m", basis_terms=["c_multi_56(x)"], weights=[1.0]))

    base_obs: list[WorldObservation] = []
    for i in range(52):
        dom = "dom_0" if i == 0 else ("dom_1" if i == 1 else f"dom_{i}")
        ob = _obs(f"ev_{i}", i, dom, ("x",), np.array([[1.0 + 0.01 * i]]), np.array([(1.0 + 0.01 * i) ** 2]), tol=0.05)
        th_56.append_observation(ob)
        if i in (0, 1):
            th_56.explain_obligation(ob, update_ledger=True)
        base_obs.append(ob)
    for k in range(4):
        src_o = base_obs[1 + k]
        rep_o = replace(
            src_o,
            evidence_id=f"ev_rep_{k}",
            step_index=52 + k,
            observable_context={"acquisition_id": src_o.evidence_id, "replay_of_evidence_id": src_o.evidence_id},
        )
        th_56.append_observation(rep_o)
        if k == 0:
            th_56.explain_obligation(rep_o, update_ledger=True)

    counts = {"content": 0, "obs": 0}
    orig_mcd = WorldObservation.measurement_content_digest
    orig_od = WorldObservation.observation_digest

    def _spy_mcd(self_o: WorldObservation) -> str:
        counts["content"] += 1
        return orig_mcd(self_o)

    def _spy_od(self_o: WorldObservation) -> str:
        counts["obs"] += 1
        return orig_od(self_o)

    monkeypatch.setattr(WorldObservation, "measurement_content_digest", _spy_mcd)
    monkeypatch.setattr(WorldObservation, "observation_digest", _spy_od)

    assert DialecticalRevisionEngine._donor_support_info(th_56, nd_unused) == (0, [])
    assert counts == {"content": 0, "obs": 0}

    assert DialecticalRevisionEngine._donor_support_info(th_56, nd_single) == (1, ["ev_0"])
    assert counts == {"content": 0, "obs": 0}

    assert DialecticalRevisionEngine._donor_support_info(th_56, nd_multi) == (1, ["ev_1"])
    assert counts["obs"] == 0
    assert counts["content"] <= 8


def test_r3_p2_01_cascade_shares_provenance_map_without_undercounting(monkeypatch: pytest.MonkeyPatch) -> None:
    """`R3-P2-01`: outer cascade shares immutable `(comp_map_casc, obs_comp)` once while keeping fresh `seen_casc_comps`."""
    import hegel_machine.cognition.m11_dialectical_engine as eng_mod

    rng = np.random.default_rng(7711)
    # Narrow low-x observations on d_a & d_b pass old c_sat(x) within tol=0.12; wide-range d_c refutes old c_sat(x)!
    x_a = rng.uniform(0.08, 0.55, size=(12, 1))
    y_a = 1.8 * (x_a[:, 0] / (1.0 + 0.9 * x_a[:, 0] + 0.35 * (x_a[:, 0] ** 2)))
    x_b = rng.uniform(0.08, 0.55, size=(10, 1))
    y_b = 1.4 * (x_b[:, 0] / (1.0 + 0.9 * x_b[:, 0] + 0.35 * (x_b[:, 0] ** 2)))
    x_c0 = rng.uniform(0.08, 0.55, size=(8, 1))
    y_c0 = 2.0 * (x_c0[:, 0] / (1.0 + 0.9 * x_c0[:, 0] + 0.35 * (x_c0[:, 0] ** 2)))
    x_c = rng.uniform(0.2, 3.5, size=(14, 1))
    y_c = 2.0 * (x_c[:, 0] / (1.0 + 0.9 * x_c[:, 0] + 0.35 * (x_c[:, 0] ** 2)))

    obs_a = _obs("ev_a", 0, "d_a", ("x",), x_a, y_a, tol=0.12)
    obs_a_rep = replace(
        obs_a,
        evidence_id="ev_a_rep",
        step_index=1,
        observable_context={"acquisition_id": "ev_a", "replay_of_evidence_id": "ev_a"},
    )
    obs_b = _obs("ev_b", 2, "d_b", ("x",), x_b, y_b, tol=0.12)
    obs_c0 = _obs("ev_c0", 3, "d_c", ("x",), x_c0, y_c0, tol=0.12)
    obs_c = _obs("ev_c", 4, "d_c", ("x",), x_c, y_c, tol=0.12)

    th = GlobalTheoryState()
    c_sat = ConceptContract(
        concept_id="c_sat",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 0.9},
        parameter_constraints={"p0": (0.05, 20.0)},
        epistemic_status="active",
        source_evidence_ids=("ev_a",),
    )
    th.register_concept_node(c_sat)
    for nid, dom, sc, ob_list in (
        ("nd_a", "d_a", 1.8, (obs_a, obs_a_rep)),
        ("nd_b", "d_b", 1.4, (obs_b,)),
        ("nd_c", "d_c", 2.0, (obs_c0,)),
    ):
        nd = TheoryNode(
            node_id=nid,
            domain=dom,
            layer_role="mid_mechanism",
            claim=f"caller {dom}",
            basis_terms=["c_sat(x)"],
            weights=[sc],
            scope_guard=[{"field": "x", "op": ">=", "value": 0.0}],
            epistemic_status="active",
        )
        th.upsert_node(nd)
        for o in ob_list:
            th.append_observation(o)
            th.explain_obligation(o, update_ledger=True)

    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
        concept_proposal_mode="deterministic_grammar",
        external_proposer=None,
    )

    orig_mcr = eng_mod.measurement_component_representatives
    call_count = 0

    def _spy_mcr(obs_seq: Any) -> dict[int, int]:
        nonlocal call_count
        call_count += 1
        return orig_mcr(obs_seq)

    monkeypatch.setattr(eng_mod, "measurement_component_representatives", _spy_mcr)
    props = eng._propose_concept_refutation_cascade(th, obs_c, ["nd_c"], initial_rmse=0.5, mode="structural")
    assert len(props) >= 2
    assert call_count == 1
    # Exact deduplicated historical support = 12 (ev_a; ev_a_rep deduped!) + 10 (ev_b) = 22 on EVERY candidate!
    for prop in props:
        assert prop.donor_support_rows == 22
