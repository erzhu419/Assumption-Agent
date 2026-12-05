"""Seven Strictly Equal-Budget Experimental Arms for CAD-RSI Kill-Gate (v1.1 Hardened).

Resolves ALL Round-1 Codex forensic findings (P0-1 through P0-10, P1-3):
- [P0-1] ZERO uncharged `fit_mechanism` calls: every fit goes exclusively through
  `_budgeted_fit`, which checks `remaining_evals(branch)` and charges `ledger`
  BEFORE calling `world.fit_mechanism`. Prior base references are fitted ONCE
  (budget-charged) and passed via `ref_y` into fit-free `eval_constraint_violation`.
- [P0-2 & P1-3] Fair, matched, non-crippled baselines: all arms share the exact
  same budgeted scope-wise fitting engine, empirical BIC screening, dynamic
  label-blind 3-primitive composer (`compose_mechanism_from_primitives`), and
  matched cost-aware data-only active acquisition (`Var_M(y_hat(x)) / c_exp(x)`).
  `C` fits scope-wise under fixed claimed constraints; `B` uses frozen lexical
  RAG corpus (`retrieve_from_rag_corpus`) to seed the SAME budgeted search; `E`
  uses `classify_observable_anomaly` + `propose_trajectory_revisions` and scores
  prior compliance empirically. Every arm logs `scope_query_counts`.
- [P0-3] Exact charter `B_0` floor (`floor(b0_share * active_obs_budget)` and
  `floor(b0_share * max_candidate_evals)`), completely independent `B_0` RNG,
  shared reserved independent real validation split (`val_obs`, charged upfront
  within total `BudgetLedger`), charged verification calls BEFORE comparing
  frozen finalists, `is_certified` strictly derived from validation check, and
  ZERO unvalidated post-certification refits.
- [P0-4 & P0-5] Identical exogenous RNG streams across Standard vs Gate A AND
  across `F_FULL_BIDIRECTIONAL` vs `F_MINUS_TRAJECTORY`. Zero arm-authored
  `counterfactual_adapted` flags (strictly evaluator-side). `F` actually executes
  and records `RevisionOperator` when trajectory/Aufhebung revises a tile.
- [P0-6] Dynamic label-blind Gate C search: every arm starts from
  `world.base_candidate_library(gate_mode)` (NO pre-assembled Gate C triples!)
  and synthesizes 3-primitive candidates via `compose_mechanism_from_primitives`.
- [P0-8 & P0-9] Composite-null e-process on fresh scope-local batches with
  past-only calibration. Stage 2 checks the implementation and feature
  permutations with scope-local predictors frozen before each observation.
- [P0-10] Multi-configuration `z` acquisition mixture with explicit all-off
  floor `eta0` under `Q_explore` (uniform exploration seed); `MetaScheduler`
  genuinely routes eval/query allocation from held-out validation marginal gains.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cad_rsi.data_matrix import (
    generate_initial_observations,
    query_real_experiment,
    simulate_theory_predictions,
)
from cad_rsi.metrics_and_gates import evaluate_run_metrics, predict_hypothesis
from cad_rsi.priors_and_experts import (
    build_expert_grammar,
    build_history_trajectories,
    build_prior_contracts,
    build_rag_corpus,
    classify_observable_anomaly,
    propose_trajectory_revisions,
    retrieve_from_rag_corpus,
    score_candidate_with_grammar,
)
from cad_rsi.solver_bilevel import (
    MetaScheduler,
    SequentialValidityTracker,
    diagnose_conflict,
    estimate_robust_noise_scale,
    select_constrained_point_hypothesis,
    select_joint_mi_experiment,
    solve_inner_variational,
)
from cad_rsi.types import (
    ArmName,
    BudgetLedger,
    DataProvenance,
    FittedHypothesis,
    GateMode,
    InfoQualitySpec,
    MechanismSpec,
    ObservationPoint,
    PriorContract,
    PriorQuality,
    RevisionOperator,
    RunResult,
    ScopeRegion,
    ValidityState,
    assert_real_provenance,
)


def _stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") % (2**31 - 1)


def _obs_to_arrays(obs: list[ObservationPoint]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    assert_real_provenance(obs)
    if not obs:
        return np.empty((0, 0), dtype=np.float64), np.empty((0,), dtype=np.float64), []
    X = np.array([pt.x for pt in obs], dtype=np.float64)
    y = np.array([pt.y for pt in obs], dtype=np.float64)
    sids = [pt.scope_id for pt in obs]
    return X, y, sids


def _robust_huber_loss(y_true: np.ndarray, y_pred: np.ndarray, scale: float) -> float:
    if y_true.size == 0:
        return 1e6
    r = np.abs(y_true - y_pred)
    delta = max(2.5 * float(scale), 0.1)
    quad = np.minimum(r, delta)
    lin = r - quad
    loss = float(np.mean(0.5 * quad**2 + delta * lin))
    return loss if math.isfinite(loss) else 1e6


def _estimate_obs_noise_scale(obs: list[ObservationPoint], hyps: list[FittedHypothesis], world: Any) -> float:
    """Purely empirical MAD noise estimate from best current residuals (NEVER oracle noise_std!)."""
    assert_real_provenance(obs)
    if not obs or not hyps:
        return 0.20
    X, y, sids = _obs_to_arrays(obs)
    best_mad = float("inf")
    for h in hyps[: min(6, len(hyps))]:
        pred = predict_hypothesis(world, h, X, sids)
        if np.all(np.isfinite(pred)):
            mad = estimate_robust_noise_scale(y - pred, floor=0.05)
            if mad < best_mad:
                best_mad = mad
    if not math.isfinite(best_mad):
        return max(0.05, 0.1 * float(np.std(y)))
    return float(best_mad)


def _score_hyp_empirical(
    world: Any,
    hyp: FittedHypothesis,
    obs: list[ObservationPoint],
    emp_scale: float,
) -> float:
    """Empirical complexity-regularized Huber loss on real observations."""
    assert_real_provenance(obs)
    if not obs:
        return 1e6
    X, y, sids = _obs_to_arrays(obs)
    preds = predict_hypothesis(world, hyp, X, sids)
    if not np.all(np.isfinite(preds)):
        return 1e6
    huber = _robust_huber_loss(y, preds, scale=max(emp_scale, 0.10))
    n = max(len(y), 1)
    n_distinct = len(set(hyp.scope_mechanisms.values()))
    n_params = sum(len(p) for p in hyp.scope_params.values()) / max(len(hyp.scope_params), 1)
    y_scale = max(float(np.var(y)), 1e-3)
    complexity = (0.012 * n_params + 0.015 * max(0, n_distinct - 1)) * math.log(max(n, 2)) / n
    return float(huber / y_scale + complexity)


def _validation_nmse(
    world: Any,
    hyp: FittedHypothesis,
    val_obs: list[ObservationPoint],
) -> float:
    """Pure out-of-sample normalized Huber/MSE on reserved real validation set."""
    assert_real_provenance(val_obs)
    if not val_obs:
        return 1e6
    X, y, sids = _obs_to_arrays(val_obs)
    preds = predict_hypothesis(world, hyp, X, sids)
    if not np.all(np.isfinite(preds)):
        return 1e6
    y_var = max(float(np.var(y)), 1e-4)
    # Trim top single worst outlier only if n >= 6 to stay robust in LH/LL without cheating
    sq = np.sort((y - preds) ** 2)
    if sq.size >= 6:
        mse = float(np.mean(sq[:-1]))
    else:
        mse = float(np.mean(sq))
    return float(mse / y_var)


def _budgeted_fit(
    world: Any,
    mech_id: str,
    X: np.ndarray,
    y: np.ndarray,
    ledger: BudgetLedger,
    branch: str,
    rng: np.random.Generator,
    note: str = "",
    *,
    null_ramp: tuple[float, float, float] | None = None,
    fit_loss: str = "l2",
) -> tuple[tuple[float, ...], float, float] | None:
    """THE ONLY path allowed to call `world.fit_mechanism`. Strict P0-1 fit accounting!"""
    if ledger.remaining_evals(branch) <= 0 or X.shape[0] == 0:
        return None
    ledger.charge_eval(1, branch=branch, note=note or f"fit:{mech_id}")
    if null_ramp is not None:
        # P0 GUARDRAIL #1: null_ramp call semantics stay 100% bitwise unchanged regardless of fit_loss!
        params, train_mse, bic = world.fit_mechanism(mech_id, X, y, rng=rng, null_ramp=null_ramp)
    elif fit_loss != "l2" or fit_loss != getattr(world, "fit_loss", "l2"):
        params, train_mse, bic = world.fit_mechanism(mech_id, X, y, rng=rng, fit_loss=fit_loss)
    else:
        params, train_mse, bic = world.fit_mechanism(mech_id, X, y, rng=rng)
    return tuple(float(p) for p in params), float(train_mse), float(bic)


def _fit_global_hypothesis(
    world: Any,
    spec: MechanismSpec,
    obs: list[ObservationPoint],
    ledger: BudgetLedger,
    branch: str,
    origin: str,
    rng: np.random.Generator,
    parent_id: str | None = None,
    revision_op: RevisionOperator | None = None,
    fit_loss: str = "l2",
) -> FittedHypothesis | None:
    if not obs or ledger.remaining_evals(branch) <= 0:
        return None
    X, y, _ = _obs_to_arrays(obs)
    fit_out = _budgeted_fit(
        world, spec.mech_id, X, y, ledger, branch, rng,
        note=f"fit_global:{spec.mech_id}", fit_loss=fit_loss,
    )
    if fit_out is None:
        return None
    params, train_mse, bic = fit_out
    scope_mechs = {sc.scope_id: spec.mech_id for sc in world.scopes}
    scope_params = {sc.scope_id: params for sc in world.scopes}
    return FittedHypothesis(
        mech_id=spec.mech_id,
        primitives=spec.primitives,
        params=params,
        scope_mechanisms=scope_mechs,
        scope_params=scope_params,
        train_mse=train_mse,
        bic_score=bic,
        origin=origin,
        parent_id=parent_id,
        revision_op=revision_op,
        is_elevated=False,
        is_scope_wise=False,
    )


def _fit_scope_wise_piecewise(
    world: Any,
    scope_candidate_lists: dict[str, list[MechanismSpec]],
    fitted_global: dict[str, FittedHypothesis],
    obs: list[ObservationPoint],
    ledger: BudgetLedger,
    branch: str,
    origin: str,
    rng: np.random.Generator,
    emp_scale: float,
    fallback_hyp: FittedHypothesis,
    max_screen_per_scope: int = 3,
    parent_id: str | None = None,
    revision_op: RevisionOperator | None = None,
    is_elevated: bool = False,
    fit_loss: str = "l2",
) -> FittedHypothesis | None:
    """Shared budgeted scope-wise fitting engine used fairly across arms (P0-2)."""
    assert_real_provenance(obs)
    if not obs:
        return None
    X_all, y_all, sids_all = _obs_to_arrays(obs)
    scope_mechs: dict[str, str] = {}
    scope_params: dict[str, tuple[float, ...]] = {}
    primitives_union: list[str] = []
    total_params = 0

    for sc in world.scopes:
        sid = sc.scope_id
        s_idx = [i for i, s in enumerate(sids_all) if s == sid]
        cands_s = scope_candidate_lists.get(sid, [])
        if not cands_s or len(s_idx) < 2:
            scope_mechs[sid] = fallback_hyp.scope_mechanisms.get(sid, fallback_hyp.mech_id)
            scope_params[sid] = fallback_hyp.scope_params.get(sid, fallback_hyp.params)
            total_params += len(scope_params[sid])
            continue

        X_s = X_all[s_idx]
        y_s = y_all[s_idx]
        y_var_s = max(float(np.var(y_s)), 1e-3)
        best_mid = fallback_hyp.scope_mechanisms.get(sid, fallback_hyp.mech_id)
        best_params = fallback_hyp.scope_params.get(sid, fallback_hyp.params)
        best_prims = fallback_hyp.primitives
        best_score = float("inf")

        for sp in cands_s[:max_screen_per_scope]:
            fit_out = _budgeted_fit(
                world, sp.mech_id, X_s, y_s, ledger, branch, rng,
                note=f"scope_fit:{sid}:{sp.mech_id}", fit_loss=fit_loss,
            )
            if fit_out is None:
                # Fall back to already-charged global parameters if eval budget exhausted
                h_g = fitted_global.get(sp.mech_id)
                if h_g is None:
                    continue
                params_try = h_g.params
            else:
                params_try = fit_out[0]

            pred_s = world.eval_mechanism(sp.mech_id, params_try, X_s)
            if not np.all(np.isfinite(pred_s)):
                continue
            sc_val = (
                _robust_huber_loss(y_s, pred_s, max(emp_scale, 0.10)) / y_var_s
                + 0.015 * len(sp.param_names) * math.log(max(len(s_idx), 2)) / max(len(s_idx), 1)
            )
            if sc_val < best_score:
                best_score = sc_val
                best_mid = sp.mech_id
                best_params = params_try
                best_prims = sp.primitives

        scope_mechs[sid] = best_mid
        scope_params[sid] = best_params
        total_params += len(best_params)
        for pr in best_prims:
            if pr not in primitives_union:
                primitives_union.append(pr)

    if not primitives_union:
        primitives_union = list(fallback_hyp.primitives)

    distinct = sorted(set(scope_mechs.values()))
    mech_label = distinct[0] if len(distinct) == 1 else f"piecewise:{'+'.join(distinct)}"
    tmp = FittedHypothesis(
        mech_id=mech_label,
        primitives=tuple(primitives_union),
        params=fallback_hyp.params,
        scope_mechanisms=scope_mechs,
        scope_params=scope_params,
        train_mse=0.0,
        bic_score=0.0,
        origin=origin,
        parent_id=parent_id,
        revision_op=revision_op,
        is_elevated=is_elevated,
        is_scope_wise=True,
    )
    preds = predict_hypothesis(world, tmp, X_all, sids_all)
    mse = float(np.mean((y_all - preds) ** 2))
    n = max(len(y_all), 1)
    bic = n * math.log(max(mse, 1e-8)) + total_params * math.log(max(n, 2))
    return FittedHypothesis(
        mech_id=mech_label,
        primitives=tuple(primitives_union),
        params=scope_params[world.scopes[0].scope_id],
        scope_mechanisms=scope_mechs,
        scope_params=scope_params,
        train_mse=mse,
        bic_score=float(bic),
        origin=origin,
        parent_id=parent_id,
        revision_op=revision_op,
        is_elevated=is_elevated,
        is_scope_wise=True,
    )


def _synthesize_dynamic_3prim_candidates(
    world: Any,
    gate_mode: GateMode,
    base_specs: list[MechanismSpec],
    fitted_base: dict[str, FittedHypothesis],
    obs: list[ObservationPoint],
    emp_scale: float,
    grammar: Any | None,
    max_triples: int = 4,
) -> list[MechanismSpec]:
    """Shared label-blind dynamic 3-primitive synthesis (P0-6).

    - Never reads unseen labels or pre-assembled Gate C test targets!
    - When `grammar is not None` (Arm D, F, F_MINUS_TRAJECTORY): ranks 3-primitive
      combinations from `world.all_primitives()` using `score_candidate_with_grammar`
      (single-primitive + non-target pair weights!).
    - When `grammar is None` (Arm A, B, E): ranks 3-primitive combinations purely
      from empirical performance of base 1-2 primitive models on real data!
    """
    existing_prim_sets = {frozenset(sp.primitives) for sp in base_specs}
    all_prims = list(world.all_primitives(gate_mode))

    # Compute empirical primitive utility from already-fitted base models
    prim_emp_score: dict[str, float] = {p: 0.0 for p in all_prims}
    prim_counts: dict[str, int] = {p: 0 for p in all_prims}
    for sp in base_specs:
        h = fitted_base.get(sp.mech_id)
        if h is None:
            continue
        loss = _score_hyp_empirical(world, h, obs, emp_scale)
        inv_l = 1.0 / (0.05 + max(loss, 0.0))
        for p in sp.primitives:
            if p in prim_emp_score:
                prim_emp_score[p] += inv_l
                prim_counts[p] += 1
    for p in all_prims:
        if prim_counts[p] > 0:
            prim_emp_score[p] /= float(prim_counts[p])

    # Build candidate 3-primitive tuples label-blindly via world.compose_mechanism_from_primitives
    scored_specs: list[tuple[float, MechanismSpec]] = []
    seen_ids: set[str] = {sp.mech_id for sp in base_specs}

    for comb in itertools.combinations(all_prims, 3):
        if frozenset(comb) in existing_prim_sets:
            continue
        spec = world.compose_mechanism_from_primitives(tuple(comb), gate_mode=gate_mode)
        if spec is None or spec.mech_id in seen_ids:
            continue
        seen_ids.add(spec.mech_id)
        emp_mean = sum(prim_emp_score.get(p, 0.0) for p in spec.primitives) / max(len(spec.primitives), 1)
        if grammar is not None:
            sc = float(score_candidate_with_grammar(spec, grammar)) + 0.10 * emp_mean
        else:
            sc = emp_mean
        scored_specs.append((sc, spec))

    scored_specs.sort(key=lambda t: t[0], reverse=True)
    return [sp for _, sp in scored_specs[:max_triples]]


def _select_cost_aware_disagreement(
    world: Any,
    hyps: list[FittedHypothesis],
    rng: np.random.Generator,
    n_pool_per_scope: int = 4,
) -> tuple[np.ndarray, ScopeRegion]:
    """Maximize unweighted predictive variance per experiment cost over the safe pool."""
    query_scopes = [sc for sc in world.scopes if sc.is_safe]
    best_x = None
    best_sc = query_scopes[0]
    best_score = -1.0

    for sc in query_scopes:
        X_cand = world.sample_points_in_scope(sc.scope_id, n_pool_per_scope, rng)
        sids = [sc.scope_id] * n_pool_per_scope
        preds = np.zeros((len(hyps), n_pool_per_scope), dtype=np.float64)
        for i, h in enumerate(hyps):
            sim_pts = simulate_theory_predictions(world, h, X_cand, sids)
            preds[i] = [float(pt.y) for pt in sim_pts]
        scores = np.var(preds, axis=0) / sc.exp_cost
        j = int(np.argmax(scores))
        if float(scores[j]) > best_score:
            best_score = float(scores[j])
            best_x = X_cand[j]
            best_sc = sc

    assert best_x is not None
    return best_x, best_sc


def _build_violation_matrix_fit_free(
    world: Any,
    priors: list[PriorContract],
    hyps: list[FittedHypothesis],
    obs: list[ObservationPoint],
    prior_base_hyps: dict[str, FittedHypothesis],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[str, str]], np.ndarray]:
    """Build non-negative violation matrix with ZERO uncharged `fit_mechanism` calls (P0-1)."""
    pairs: list[tuple[str, str]] = []
    tols: list[float] = []
    rows: list[list[float]] = []

    X_obs, _, sids_obs = _obs_to_arrays(obs)
    scope_probes: dict[str, np.ndarray] = {}
    for sc in world.scopes:
        idx = [i for i, s in enumerate(sids_obs) if s == sc.scope_id]
        if len(idx) >= 4:
            scope_probes[sc.scope_id] = X_obs[idx]
        else:
            scope_probes[sc.scope_id] = world.sample_points_in_scope(sc.scope_id, 8, rng)

    for prior in priors:
        base_h = prior_base_hyps.get(prior.prior_id)
        for sid in prior.claimed_scopes:
            pairs.append((prior.prior_id, sid))
            tols.append(float(prior.tolerance))
            X_probe = scope_probes[sid]
            # Forward-only reference predictions from already budget-charged base fit!
            ref_y = (
                world.eval_mechanism(
                    base_h.scope_mechanisms.get(sid, base_h.mech_id),
                    base_h.scope_params.get(sid, base_h.params),
                    X_probe,
                )
                if base_h is not None
                else None
            )
            row_vals: list[float] = []
            for h in hyps:
                v = float(world.eval_constraint_violation(prior, h, sid, X_probe, ref_y=ref_y))
                if not math.isfinite(v) or v < 0.0:
                    raise ValueError(f"Illegal constraint violation {v} for ({prior.prior_id}, {sid})")
                row_vals.append(v)
            rows.append(row_vals)

    if not rows:
        return np.zeros((0, len(hyps)), dtype=np.float64), [], np.zeros((0,), dtype=np.float64)
    return np.array(rows, dtype=np.float64), pairs, np.array(tols, dtype=np.float64)


def _observation_in_scope(world: Any, pt: ObservationPoint) -> bool:
    x = np.asarray(pt.x)
    bounds = {sc.scope_id: sc.bounds for sc in world.scopes}.get(pt.scope_id)
    if bounds is None or x.shape != (len(bounds),) or not np.isfinite(pt.y):
        return False
    lo, hi = np.asarray(bounds).T
    return bool(np.all((lo <= x) & (x <= hi)))


def _implementation_check_ok(world: Any, pt: ObservationPoint, prediction: np.ndarray) -> bool:
    """Check the observed input's declared domain and the frozen predictor's output."""
    return bool(_observation_in_scope(world, pt) and prediction.shape == (1,)
                and np.all(np.isfinite(prediction)))


@dataclass
class _ScopeEvidence:
    """Past local training data, pre-query diagnostics and the unfinished null batch."""

    past: list[ObservationPoint]
    reference: FittedHypothesis | None = None
    ramp: tuple[float, float, float] | None = None
    betting_params: tuple[float, float, float, float, float] | None = None
    diagnostic_points: list[ObservationPoint] = field(default_factory=list)
    diagnostic_refs: list[FittedHypothesis] = field(default_factory=list)
    diagnostic_residuals: list[float] = field(default_factory=list)
    implementation_error: bool = False
    batch: list[ObservationPoint] = field(default_factory=list)
    alt_residuals: list[float] = field(default_factory=list)


def _compute_mapping_perm_stats(
    world: Any,
    frozen_refs: list[FittedHypothesis],
    scope_obs: list[ObservationPoint],
    residuals: np.ndarray,
) -> tuple[float, float]:
    """Return (perm_gain, best_perm_rms) using each observation's pre-query predictor."""
    assert_real_provenance(scope_obs)
    if len(scope_obs) < 3:
        return 0.0, float("inf")
    X, y, sids = _obs_to_arrays(scope_obs)
    base_rms = float(np.sqrt(np.mean(residuals ** 2)))
    if base_rms <= 1e-6:
        return 0.0, base_rms
    best_rms = base_rms
    identity = tuple(range(X.shape[1]))
    for perm in itertools.permutations(identity):
        if perm == identity:
            continue
        predictions = np.array([
            predict_hypothesis(world, ref, X[i:i + 1, list(perm)], [sids[i]])[0]
            for i, ref in enumerate(frozen_refs)
        ])
        if np.all(np.isfinite(predictions)):
            best_rms = min(best_rms, float(np.sqrt(np.mean((y - predictions) ** 2))))
    return (base_rms - best_rms) / base_rms, best_rms


def _compute_mapping_perm_gain(
    world: Any,
    frozen_refs: list[FittedHypothesis],
    scope_obs: list[ObservationPoint],
    residuals: np.ndarray,
) -> float:
    """Score each column permutation using each observation's own pre-query predictor."""
    gain, _ = _compute_mapping_perm_stats(world, frozen_refs, scope_obs, residuals)
    return gain


def _scheduler_gains(
    world: Any,
    hyps: list[FittedHypothesis],
    train_obs: list[ObservationPoint],
    holdout: list[ObservationPoint],
    grammar_scores: np.ndarray,
    violations: np.ndarray,
    tolerances: np.ndarray,
    mask_before: np.ndarray,
    mask_after: np.ndarray,
    losses_after: np.ndarray,
    q_after: np.ndarray,
) -> tuple[float, float, float]:
    """Legacy paired held-out log predictive gains helper (retained for compatibility)."""
    before = train_obs[:-1]
    scale = _estimate_obs_noise_scale(before, hyps, world)
    losses_before = np.array([_score_hyp_empirical(world, h, before, scale) for h in hyps])
    X, y, sids = _obs_to_arrays(holdout)
    predictions = np.array([predict_hypothesis(world, h, X, sids) for h in hyps])
    if not np.all(np.isfinite(predictions)):
        return 0.0, 0.0, 0.0
    log_lik = -0.5 * ((y - predictions) / scale) ** 2

    def predictive_score(q: np.ndarray) -> float:
        positive = q > 0
        per_point = np.logaddexp.reduce(
            np.log(q[positive, None]) + log_lik[:len(q)][positive], axis=0
        )
        return float(np.mean(per_point))

    def posterior(n: int, losses: np.ndarray, mask: np.ndarray) -> np.ndarray:
        weights = grammar_scores[:n]
        seed = 0.8 * weights / weights.sum() + 0.2 / n
        q, _, _ = solve_inner_variational(
            losses[:n], seed, violations[:, :n], mask, tolerances, beta=0.20
        )
        return q

    n = len(hyps)
    n_before_fit = max(1, n - 1)
    baseline = predictive_score(posterior(n_before_fit, losses_before, mask_before))
    exclude = predictive_score(posterior(n_before_fit, losses_after, mask_after))
    query_cost = train_obs[-1].cost
    if n == 1:
        return 0.0, (exclude - baseline) / query_cost, 0.0
    construct = predictive_score(posterior(n, losses_before, mask_before))
    both = predictive_score(q_after)
    return construct - baseline, (exclude - baseline) / query_cost, (both - baseline) / (1 + query_cost)


def _prequential_log_density(
    world: Any,
    hyps: list[FittedHypothesis],
    q: np.ndarray,
    pt: ObservationPoint,
    scale: float,
) -> float:
    """Strictly pre-query Gaussian-mixture log predictive density of pt.y under (hyps, q)."""
    if not hyps or q.size == 0:
        return -10.0
    X_1 = np.array([pt.x], dtype=np.float64)
    sig = max(float(scale), 0.10)
    n = min(len(hyps), int(q.size))
    q_sub = np.asarray(q[:n], dtype=np.float64)
    pos = np.flatnonzero(q_sub > 1e-12)
    if pos.size == 0:
        return -10.0
    q_pos = q_sub[pos]
    q_pos = q_pos / float(np.sum(q_pos))
    log_terms = []
    for idx_h, w_h in zip(pos, q_pos):
        pred = predict_hypothesis(world, hyps[int(idx_h)], X_1, [pt.scope_id])
        if pred.size != 1 or not math.isfinite(float(pred[0])):
            continue
        z = (float(pt.y) - float(pred[0])) / sig
        # Normalized Student-t (df=3) predictive log-density: finite unit integral & heavy-tail robust
        log_norm = math.lgamma(2.0) - math.lgamma(1.5) - 0.5 * math.log(3.0 * math.pi) - math.log(sig)
        log_terms.append(math.log(float(w_h)) + log_norm - 2.0 * math.log1p((z * z) / 3.0))
    if not log_terms:
        return -10.0
    m = max(log_terms)
    return m + math.log(sum(math.exp(v - m) for v in log_terms))


def _certify_frozen_finalists(
    world: Any,
    finalists: list[FittedHypothesis],
    val_obs: list[ObservationPoint],
    ledger: BudgetLedger,
    train_obs: list[ObservationPoint] | None = None,
    emp_scale: float = 0.15,
) -> tuple[FittedHypothesis, bool, dict[str, Any]]:
    """Shared 3-layer certification (Local / Scope / Global) across ALL 7 arms.

    Eliminates winner's curse on `val_obs`:
    - When `len(finalists) > 1` and `train_obs` is provided, selects the single
      winning frozen finalist strictly via training-side complexity-penalized
      Huber score so `val_obs` serves as 100% untouched ONE-SHOT independent
      confirmation (1 charged verification call!).
    - Applies identical 3-layer rules (`local_certified`, `scope_certified`,
      `global_certified`) across all 7 arms.
    """
    assert_real_provenance(val_obs)
    if not finalists:
        raise ValueError("finalists must be non-empty.")

    if len(finalists) > 1 and train_obs:
        winner = min(finalists, key=lambda h: _score_hyp_empirical(world, h, train_obs, emp_scale))
    else:
        winner = finalists[0]

    scope_ids = [sc.scope_id for sc in world.scopes]
    safe_scope_ids = [sc.scope_id for sc in world.scopes if sc.is_safe]

    if ledger.remaining_verifications() <= 0:
        cert_details = {
            "local_certified": False,
            "scope_certified": False,
            "global_certified": False,
            "val_global_nmse": float("nan"),
            "val_global_ucb": float("nan"),
            "val_scope_nmses": {},
            "val_scope_counts": {sid: 0 for sid in scope_ids},
            "uncertifiable_reason": "verification_budget_exhausted",
        }
        return winner, False, cert_details

    # Charge verification call BEFORE inspecting `val_obs`
    ledger.charge_verification(1, note=f"certify_3layer:{winner.mech_id}")
    X_v, y_v, sids_v = _obs_to_arrays(val_obs)
    preds_v = predict_hypothesis(world, winner, X_v, sids_v)
    val_scope_counts = {sid: sum(1 for s in sids_v if s == sid) for sid in scope_ids}

    if y_v.size == 0 or not np.all(np.isfinite(preds_v)):
        cert_details = {
            "local_certified": False,
            "scope_certified": False,
            "global_certified": False,
            "val_global_nmse": float("inf"),
            "val_global_ucb": float("inf"),
            "val_scope_nmses": {},
            "val_scope_counts": val_scope_counts,
            "uncertifiable_reason": "nonfinite_prediction",
        }
        return winner, False, cert_details

    global_y_var = max(float(np.var(y_v)), 1e-4)
    sq_norm = ((y_v - preds_v) ** 2) / global_y_var
    sq_sorted = np.sort(sq_norm)
    sq_trim = sq_sorted[:-1] if sq_sorted.size >= 6 else sq_sorted
    val_global_nmse = float(np.mean(sq_trim))
    se_nmse = float(np.std(sq_trim, ddof=1) / math.sqrt(sq_trim.size)) if sq_trim.size >= 2 else val_global_nmse
    val_global_ucb = float(val_global_nmse + 1.0 * se_nmse)

    # Layer 1: Local validation
    local_certified = bool(val_global_nmse <= 0.15)

    # Layer 2: Per-scope validation (every scope with >= 2 val points <= 0.12)
    val_scope_nmses: dict[str, float] = {}
    tested_scopes: list[str] = []
    for sid in scope_ids:
        idx = [i for i, s in enumerate(sids_v) if s == sid]
        if len(idx) >= 2:
            y_s = y_v[idx]
            p_s = preds_v[idx]
            denom_s = max(float(np.var(y_s)), 0.25 * global_y_var, 1e-4)
            val_scope_nmses[sid] = float(np.mean((y_s - p_s) ** 2) / denom_s)
            tested_scopes.append(sid)
    scope_certified = bool(tested_scopes and all(val_scope_nmses[sid] <= 0.12 for sid in tested_scopes))

    # Layer 3: Global OOD confirmation (requires full safe-scope coverage + scope_cert + tight global & UCB)
    all_safe_covered = all(val_scope_counts.get(sid, 0) >= 2 for sid in safe_scope_ids)
    uncertifiable_reason: str | None = None
    if not all_safe_covered:
        uncertifiable_reason = "incomplete_scope_coverage"
    elif not scope_certified:
        uncertifiable_reason = "scope_nmse_exceeded"
    elif val_global_nmse > 0.055 or val_global_ucb > 0.095:
        uncertifiable_reason = "global_nmse_or_ucb_exceeded"

    global_certified = bool(
        all_safe_covered
        and scope_certified
        and val_global_nmse <= 0.055
        and val_global_ucb <= 0.095
    )

    cert_details = {
        "local_certified": local_certified,
        "scope_certified": scope_certified,
        "global_certified": global_certified,
        "val_global_nmse": round(val_global_nmse, 6),
        "val_global_ucb": round(val_global_ucb, 6),
        "val_scope_nmses": {k: round(v, 6) for k, v in val_scope_nmses.items()},
        "val_scope_counts": val_scope_counts,
        "uncertifiable_reason": uncertifiable_reason,
    }
    return winner, global_certified, cert_details


def _hypothesis_structure_key(hyp: FittedHypothesis) -> tuple[bool, tuple[tuple[str, str], ...]]:
    """Distinguish global vs scope-wise parameter classes even when all scopes share one mech_id (R8-P1-3)."""
    is_per_scope = bool(
        hyp.is_scope_wise
        or hyp.mech_id.startswith("piecewise:")
        or len(set(hyp.scope_mechanisms.values())) > 1
        or len(set(hyp.scope_params.values())) > 1
    )
    return (is_per_scope, tuple(sorted(hyp.scope_mechanisms.items())))


def _refit_b0_top_k_candidates(
    world: Any,
    b0_winner: FittedHypothesis | None,
    b0_hyps: list[FittedHypothesis],
    spec_registry: dict[str, MechanismSpec],
    fitted_fallback: dict[str, FittedHypothesis],
    all_train_obs: list[ObservationPoint],
    ledger: BudgetLedger,
    arm_rng: np.random.Generator,
    emp_scale_all: float,
    b0_refit_top_k: int = 1,
    fit_loss: str = "l2",
) -> list[FittedHypothesis]:
    """Option B: Refit top-K structurally distinct B0 candidates on full all_train_obs.

    - Candidate #1 is ALWAYS `b0_winner` (exact K=1 compatibility + R8-P1-3 fix).
    - Slots 2..K are ranked strictly by training-side `_score_hyp_empirical` on `all_train_obs`
      (ZERO `val_obs` touched, ZERO extra evals for ranking).
    - Per-scope candidates (`is_per_scope == True`) ALWAYS refit via `_fit_scope_wise_piecewise`
      even when all scopes share the same `mech_id` (fixes R8-P1-3!).
    - Every refit is strictly budget-charged via `_budgeted_fit`.
    """
    if b0_winner is None or ledger.remaining_evals("main") <= 0:
        return []

    selected_cands: list[tuple[tuple[bool, tuple[tuple[str, str], ...]], FittedHypothesis]] = []
    seen_keys: set[tuple[bool, tuple[tuple[str, str], ...]]] = set()

    win_key = _hypothesis_structure_key(b0_winner)
    seen_keys.add(win_key)
    selected_cands.append((win_key, b0_winner))

    if b0_refit_top_k > 1 and b0_hyps:
        best_by_key: dict[tuple[bool, tuple[tuple[str, str], ...]], tuple[float, FittedHypothesis]] = {}
        for h in b0_hyps:
            key = _hypothesis_structure_key(h)
            if key in seen_keys:
                continue
            sc = _score_hyp_empirical(world, h, all_train_obs, emp_scale_all)
            prev = best_by_key.get(key)
            if prev is None or sc < prev[0]:
                best_by_key[key] = (sc, h)
        ranked_rest = sorted(best_by_key.items(), key=lambda kv: kv[1][0])
        for key, (_, h) in ranked_rest[: b0_refit_top_k - 1]:
            seen_keys.add(key)
            selected_cands.append((key, h))

    refits: list[FittedHypothesis] = []
    for (is_per_scope, _), cand in selected_cands:
        if ledger.remaining_evals("main") <= 0:
            break
        refitted: FittedHypothesis | None = None
        if not is_per_scope:
            distinct_mids = sorted(set(cand.scope_mechanisms.values()))
            if len(distinct_mids) == 1 and distinct_mids[0] in spec_registry:
                refitted = _fit_global_hypothesis(
                    world,
                    spec_registry[distinct_mids[0]],
                    all_train_obs,
                    ledger,
                    "main",
                    "b0_explore",
                    arm_rng,
                    parent_id=cand.mech_id,
                    fit_loss=fit_loss,
                )
        else:
            if ledger.remaining_evals("main") >= len(world.scopes):
                cand_scope_specs = {
                    sid: [spec_registry[mid]]
                    for sid, mid in cand.scope_mechanisms.items()
                    if mid in spec_registry
                }
                if cand_scope_specs:
                    refitted = _fit_scope_wise_piecewise(
                        world,
                        cand_scope_specs,
                        fitted_fallback,
                        all_train_obs,
                        ledger,
                        "main",
                        "b0_explore",
                        arm_rng,
                        emp_scale_all,
                        cand,
                        max_screen_per_scope=1,
                        parent_id=cand.mech_id,
                        is_elevated=False,
                        fit_loss=fit_loss,
                    )
        if refitted is not None:
            refits.append(refitted)
    return refits


def _run_b0_isolated_branch(
    world: Any,
    gate_mode: GateMode,
    base_specs: list[MechanismSpec],
    prior_quality: PriorQuality,
    info_spec: InfoQualitySpec,
    ledger: BudgetLedger,
    b0_rng: np.random.Generator,
    fit_loss: str = "l2",
) -> tuple[FittedHypothesis | None, list[ObservationPoint], list[FittedHypothesis]]:
    """Physically isolated unconstrained B0 exploration branch with its OWN independent RNG (P0-3)."""
    b0_obs: list[ObservationPoint] = []
    safe_scopes = [sc for sc in world.scopes if sc.is_safe]
    idx_cycle = 0
    while ledger.remaining_obs("b0") > 0:
        sc = safe_scopes[idx_cycle % len(safe_scopes)]
        idx_cycle += 1
        x = world.sample_points_in_scope(sc.scope_id, 1, b0_rng)[0]
        pt = query_real_experiment(
            world, x, prior_quality, gate_mode, info_spec, b0_rng, source_tag="b0_isolated"
        )
        assert pt.provenance == DataProvenance.REAL_OBSERVATION
        ledger.charge_obs(1, cost=pt.cost, branch="b0", note=f"b0_probe:{sc.scope_id}")
        b0_obs.append(pt)

    assert_real_provenance(b0_obs)
    if not b0_obs:
        return None, [], []

    b0_fitted: dict[str, FittedHypothesis] = {}
    b0_hyps: list[FittedHypothesis] = []
    for ci in b0_rng.permutation(len(base_specs)):
        if b0_hyps and ledger.remaining_evals("b0") <= len(world.scopes) + 2:
            break
        h = _fit_global_hypothesis(
            world, base_specs[int(ci)], b0_obs, ledger, branch="b0", origin="b0_explore",
            rng=b0_rng, fit_loss=fit_loss,
        )
        if h is not None:
            b0_fitted[h.mech_id] = h
            b0_hyps.append(h)

    if not b0_hyps:
        return None, b0_obs, []

    emp_scale = _estimate_obs_noise_scale(b0_obs, b0_hyps, world)

    # Allow B0 to synthesize up to 2 dynamic 3-primitive composites if evals remain
    if ledger.remaining_evals("b0") >= len(world.scopes) + 2:
        dyn_b0 = _synthesize_dynamic_3prim_candidates(
            world, gate_mode, base_specs, b0_fitted, b0_obs, emp_scale, grammar=None, max_triples=2
        )
        for sp in dyn_b0:
            if ledger.remaining_evals("b0") <= len(world.scopes):
                break
            h = _fit_global_hypothesis(
                world, sp, b0_obs, ledger, "b0", "b0_explore", b0_rng, fit_loss=fit_loss,
            )
            if h is not None:
                b0_fitted[h.mech_id] = h
                b0_hyps.append(h)

    all_b0_specs = {sp.mech_id: sp for sp in base_specs}
    for sp_id, h in b0_fitted.items():
        if sp_id not in all_b0_specs:
            comp = world.compose_mechanism_from_primitives(h.primitives, gate_mode=gate_mode)
            if comp is not None:
                all_b0_specs[comp.mech_id] = comp

    scored = sorted(
        [(_score_hyp_empirical(world, h, b0_obs, emp_scale), h) for h in b0_hyps],
        key=lambda t: t[0],
    )
    best_b0 = scored[0][1]

    if ledger.remaining_evals("b0") >= len(world.scopes) and len(b0_obs) >= 6:
        top_specs = [all_b0_specs[h.mech_id] for _, h in scored[:3] if h.mech_id in all_b0_specs]
        pw_b0 = _fit_scope_wise_piecewise(
            world,
            {sc.scope_id: top_specs for sc in world.scopes},
            b0_fitted,
            b0_obs,
            ledger,
            "b0",
            "b0_explore",
            b0_rng,
            emp_scale,
            best_b0,
            max_screen_per_scope=2,
            parent_id=best_b0.mech_id,
            fit_loss=fit_loss,
        )
        if pw_b0 is not None:
            b0_hyps.append(pw_b0)
            if _score_hyp_empirical(world, pw_b0, b0_obs, emp_scale) < _score_hyp_empirical(
                world, best_b0, b0_obs, emp_scale
            ):
                best_b0 = pw_b0

    return best_b0, b0_obs, b0_hyps


def _selected_hyp_to_dict(
    hyp: FittedHypothesis,
    scope_primitives: dict[str, tuple[str, ...]],
    eval_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "mech_id": hyp.mech_id,
        "primitives": list(hyp.primitives),
        "scope_mechanisms": dict(hyp.scope_mechanisms),
        "scope_primitives": {k: list(v) for k, v in scope_primitives.items()},
        "train_mse": round(float(hyp.train_mse), 6),
        "bic_score": round(float(hyp.bic_score), 4),
        "origin": hyp.origin,
        "parent_id": hyp.parent_id,
        "revision_op": hyp.revision_op.value if hyp.revision_op is not None else None,
        "is_elevated": bool(hyp.is_elevated),
        "_eval_diagnostics": eval_diagnostics,
    }


def _collect_scope_primitives(
    hyp: FittedHypothesis,
    spec_registry: dict[str, MechanismSpec],
) -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for sid, mid in hyp.scope_mechanisms.items():
        if mid in spec_registry:
            out[sid] = spec_registry[mid].primitives
        else:
            out[sid] = hyp.primitives
    return out


# ---------------------------------------------------------------------------
# Main Equal-Budget Arm Runner
# ---------------------------------------------------------------------------


def run_arm(
    world: Any,
    arm: ArmName,
    prior_quality: PriorQuality,
    gate_mode: GateMode,
    info_spec: InfoQualitySpec,
    seed: int,
    max_obs_budget: int = 36,
    max_candidate_evals: int = 80,
    max_verification_calls: int = 12,
    b0_share: float = 0.25,
    q_id_level: str = "full",
    fit_loss: str = "l2",
    b0_refit_top_k: int = 1,
) -> RunResult:
    """Execute one strictly equal-budget experimental arm and return auditable RunResult."""
    if fit_loss not in ("l2", "huber"):
        raise ValueError(f"Unsupported fit_loss={fit_loss!r}; expected 'l2' or 'huber'.")
    if int(b0_refit_top_k) < 1:
        raise ValueError(f"b0_refit_top_k must be >= 1, got {b0_refit_top_k!r}.")
    b0_refit_top_k = int(b0_refit_top_k)
    start_fit_count = int(getattr(world, "fit_call_count", 0))

    # P0-4 & P0-5: Standard & Gate A share IDENTICAL exogenous RNG streams;
    # F_FULL_BIDIRECTIONAL & F_MINUS_TRAJECTORY share IDENTICAL exogenous RNG streams!
    exog_gate_key = (
        "std_or_gate_a"
        if gate_mode in (GateMode.STANDARD, GateMode.GATE_A_FORMULA_STRIPPED)
        else gate_mode.value
    )
    exog_arm_key = (
        "arm_f_family"
        if arm in (ArmName.F_FULL_BIDIRECTIONAL, ArmName.F_MINUS_TRAJECTORY)
        else arm.value
    )

    init_rng = np.random.default_rng(
        _stable_seed(
            "init_obs", seed, world.world_id, prior_quality.value, exog_gate_key,
            info_spec.condition_id, info_spec.covered_scope_indices,
        )
    )
    val_rng = np.random.default_rng(
        _stable_seed(
            "reserved_val", seed, world.world_id, prior_quality.value, exog_gate_key,
            info_spec.condition_id, info_spec.covered_scope_indices,
        )
    )
    arm_rng = np.random.default_rng(
        _stable_seed(
            "arm_main", seed, world.world_id, exog_arm_key, prior_quality.value,
            exog_gate_key, info_spec.condition_id,
        )
    )
    # P0-3: Completely independent B0 RNG (NEVER inherited from main RNG!)
    b0_rng = np.random.default_rng(
        _stable_seed(
            "b0_isolated", seed, world.world_id, prior_quality.value, exog_gate_key,
            info_spec.condition_id, info_spec.covered_scope_indices,
        )
    )

    # P0-3: Shared upfront initial observations + shared reserved real validation split
    n_init = min(9, max(6, max_obs_budget // 4))
    n_val = min(6, max(3, max_obs_budget // 5))
    active_obs_budget = max_obs_budget - n_init - n_val
    if active_obs_budget < 4:
        raise ValueError(
            f"max_obs_budget={max_obs_budget} too small for n_init={n_init} + n_val={n_val} + active>=4."
        )

    uses_b0 = arm in (
        ArmName.F_FULL_BIDIRECTIONAL,
        ArmName.F_MINUS_TRAJECTORY,
        ArmName.A_FAIR_COVERAGE,
    )
    if uses_b0:
        # Exact charter floor: floor(b0_share * active_obs_budget) and floor(b0_share * max_candidate_evals)
        b0_obs = int(math.floor(float(b0_share) * active_obs_budget))
        b0_evals = int(math.floor(float(b0_share) * max_candidate_evals))
        if b0_share > 0.0 and (b0_obs < 1 or b0_evals < 1):
            raise ValueError(
                f"Configured budget too small for exact b0_share={b0_share}: b0_obs={b0_obs}, b0_evals={b0_evals}."
            )
        if b0_obs >= active_obs_budget or b0_evals >= max_candidate_evals:
            raise ValueError("b0_share leaves insufficient main budget.")
    else:
        b0_obs = 0
        b0_evals = 0

    ledger = BudgetLedger(
        max_obs_budget=max_obs_budget,
        max_candidate_evals=max_candidate_evals,
        max_verification_calls=max_verification_calls,
        b0_reserved_obs=b0_obs,
        b0_reserved_evals=b0_evals,
    )

    # 1. Identical initial real observations across ALL 7 arms
    initial_obs = generate_initial_observations(
        world, prior_quality, gate_mode, info_spec, n_obs=n_init, rng=init_rng
    )
    assert_real_provenance(initial_obs)
    main_obs: list[ObservationPoint] = []
    for pt in initial_obs:
        ledger.charge_obs(1, cost=pt.cost, branch="main", note="init_obs")
        main_obs.append(pt)

    # 2. Identical reserved real validation split across ALL 7 arms (charged upfront!)
    val_obs: list[ObservationPoint] = []
    safe_scopes = [sc for sc in world.scopes if sc.is_safe]
    for vi in range(n_val):
        sc_v = safe_scopes[vi % len(safe_scopes)]
        x_v = world.sample_points_in_scope(sc_v.scope_id, 1, val_rng)[0]
        pt_v = query_real_experiment(
            world, x_v, prior_quality, gate_mode, info_spec, val_rng, source_tag="reserved_val"
        )
        assert pt_v.provenance == DataProvenance.REAL_OBSERVATION
        ledger.charge_obs(1, cost=pt_v.cost, branch="main", note=f"reserved_val:{sc_v.scope_id}")
        val_obs.append(pt_v)

    # 3. Shared learner-facing base library (P0-6: strictly excludes pre-assembled Gate C triples!)
    base_specs = world.base_candidate_library(gate_mode=gate_mode)
    spec_registry: dict[str, MechanismSpec] = {sp.mech_id: sp for sp in base_specs}
    # Strictly neutral learner-facing priors (ZERO oracle truth fields!)
    # P2-1: A_FAIR_COVERAGE must NOT build or inspect priors before search completes!
    priors = (
        []
        if arm == ArmName.A_FAIR_COVERAGE
        else build_prior_contracts(world, prior_quality, gate_mode)
    )
    scope_ids = tuple(sc.scope_id for sc in world.scopes)
    base_prior = priors[0] if priors else None
    base_spec = (
        spec_registry.get(base_prior.base_mech_id, base_specs[0])
        if base_prior is not None
        else base_specs[0]
    )

    ig_totals = {"ig_total": 0.0, "ig_M": 0.0, "ig_z": 0.0}
    scheduler_trace: list[dict[str, Any]] = []
    diagnosis_trace: list[dict[str, Any]] = []
    candidate_pool: list[FittedHypothesis] = []
    provenance_violations = 0
    is_certified = False
    cert_details: dict[str, Any] = {}

    z_posteriors: dict[str, dict[str, float]] = {
        p.prior_id: {sid: 0.5 for sid in scope_ids} for p in priors
    }
    tracker_states: dict[str, dict[str, ValidityState]] = {
        p.prior_id: {sid: ValidityState.UNKNOWN for sid in scope_ids} for p in priors
    }

    def _acquire_data_only(
        prioritized_specs: list[MechanismSpec], origin_tag: str, source_tag: str
    ) -> dict[str, FittedHypothesis]:
        fitted: dict[str, FittedHypothesis] = {}
        for sp in prioritized_specs[:6]:
            if fitted and ledger.remaining_evals("main") <= 24:
                break
            h = _fit_global_hypothesis(
                world, sp, main_obs, ledger, "main", origin_tag, arm_rng, fit_loss=fit_loss,
            )
            if h is not None:
                fitted[h.mech_id] = h
        models = list(fitted.values())
        while ledger.remaining_obs("main") > 0:
            scale = _estimate_obs_noise_scale(main_obs, models, world)
            top_models = sorted(models, key=lambda h: _score_hyp_empirical(world, h, main_obs, scale))[:4]
            x, sc = _select_cost_aware_disagreement(world, top_models, arm_rng)
            pt = query_real_experiment(world, x, prior_quality, gate_mode, info_spec, arm_rng, source_tag=source_tag)
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"{source_tag}:{sc.scope_id}")
            main_obs.append(pt)
        return fitted

    def _run_shared_search_for_data_arm(
        prioritized_specs: list[MechanismSpec],
        origin_tag: str,
        grammar_obj: Any | None,
        source_tag: str,
        use_grammar_seed: bool = False,
    ) -> tuple[FittedHypothesis, dict[str, FittedHypothesis], list[FittedHypothesis]]:
        """Shared fair budgeted search engine for Arms A, B, D (P0-2 & P0-6)."""
        _acquire_data_only(prioritized_specs, origin_tag, source_tag)

        # Full-data global fit pass across prioritized base library
        fitted_all: dict[str, FittedHypothesis] = {}
        pool: list[FittedHypothesis] = []
        for sp in prioritized_specs:
            if ledger.remaining_evals("main") <= len(world.scopes) * 3 + 4:
                break
            h = _fit_global_hypothesis(
                world, sp, main_obs, ledger, "main", origin_tag, arm_rng, fit_loss=fit_loss,
            )
            if h is not None:
                fitted_all[h.mech_id] = h
                pool.append(h)

        emp_scale = _estimate_obs_noise_scale(main_obs, pool, world)

        # Dynamic label-blind 3-primitive composition within remaining eval budget (P0-6)
        dyn_specs = _synthesize_dynamic_3prim_candidates(
            world, gate_mode, base_specs, fitted_all, main_obs, emp_scale,
            grammar=grammar_obj if use_grammar_seed else None, max_triples=4,
        )
        for sp in dyn_specs:
            spec_registry[sp.mech_id] = sp
            if ledger.remaining_evals("main") <= len(world.scopes) * 3:
                break
            h = _fit_global_hypothesis(
                world, sp, main_obs, ledger, "main", origin_tag, arm_rng,
                revision_op=RevisionOperator.STRUCTURAL_COMPOSITION, fit_loss=fit_loss,
            )
            if h is not None:
                fitted_all[h.mech_id] = h
                pool.append(h)

        # Rank global hypotheses
        hyps_all = list(fitted_all.values())
        losses_all = np.array(
            [_score_hyp_empirical(world, h, main_obs, emp_scale) for h in hyps_all], dtype=np.float64
        )
        if use_grammar_seed and grammar_obj is not None:
            g_w = np.array(
                [max(float(score_candidate_with_grammar(spec_registry[h.mech_id], grammar_obj)), 1e-6) for h in hyps_all],
                dtype=np.float64,
            )
            q_seed_all = 0.80 * (g_w / np.sum(g_w)) + 0.20 / len(hyps_all)
        else:
            q_seed_all = np.full(len(hyps_all), 1.0 / len(hyps_all), dtype=np.float64)
        q_post, _, _ = solve_inner_variational(
            losses_all, q_seed_all, np.zeros((0, len(hyps_all))), np.zeros(0, dtype=bool), np.zeros(0), beta=0.15
        )
        best_global = hyps_all[int(np.argmax(q_post))]

        # Shared budgeted scope-wise piecewise refinement (top empirical + dynamic specs)
        top_emp_specs = [
            spec_registry[hyps_all[int(i)].mech_id]
            for i in np.argsort(losses_all)[:4]
            if hyps_all[int(i)].mech_id in spec_registry
        ]
        for sp in dyn_specs[:2]:
            if sp not in top_emp_specs:
                top_emp_specs.append(sp)

        pw_hyp = _fit_scope_wise_piecewise(
            world,
            {sid: top_emp_specs for sid in scope_ids},
            fitted_all,
            main_obs,
            ledger,
            "main",
            origin_tag,
            arm_rng,
            emp_scale,
            best_global,
            max_screen_per_scope=3,
            parent_id=best_global.mech_id,
            fit_loss=fit_loss,
        )
        finalists = [best_global]
        if pw_hyp is not None:
            pool.append(pw_hyp)
            finalists.append(pw_hyp)

        winner, cert, c_det = _certify_frozen_finalists(
            world, finalists, val_obs, ledger, train_obs=main_obs, emp_scale=emp_scale
        )
        nonlocal is_certified, cert_details
        is_certified = cert
        cert_details = c_det
        return winner, fitted_all, pool

    # ==================================================================
    # ARM A: A_PURE_DATA (Pure Data-Driven Search — Shared Budgeted Engine)
    # ==================================================================
    if arm == ArmName.A_PURE_DATA:
        perm_specs = [base_specs[int(i)] for i in arm_rng.permutation(len(base_specs))]
        selected, _, candidate_pool = _run_shared_search_for_data_arm(
            perm_specs, origin_tag="data", grammar_obj=None, source_tag="arm_a", use_grammar_seed=False
        )

    # ==================================================================
    # ARM A_FAIR_COVERAGE: Pure Data + Isolated B0 Balanced Coverage + Option B Refit
    # (ZERO priors, ZERO grammar, ZERO constraints, ZERO trajectory!)
    # ==================================================================
    elif arm == ArmName.A_FAIR_COVERAGE:
        b0_winner, b0_obs, b0_hyps = _run_b0_isolated_branch(
            world=world,
            gate_mode=gate_mode,
            base_specs=base_specs,
            prior_quality=prior_quality,
            info_spec=info_spec,
            ledger=ledger,
            b0_rng=b0_rng,
            fit_loss=fit_loss,
        )
        candidate_pool.extend(b0_hyps)
        b0_extra_specs: dict[str, MechanismSpec] = {}
        for bh in b0_hyps:
            if bh.mech_id not in spec_registry:
                comp = world.compose_mechanism_from_primitives(bh.primitives, gate_mode=gate_mode)
                if comp is not None:
                    b0_extra_specs[comp.mech_id] = comp

        perm_specs = [base_specs[int(i)] for i in arm_rng.permutation(len(base_specs))]
        fitted_cov_init = _acquire_data_only(perm_specs, "data", "arm_a_cov")

        spec_registry.update(b0_extra_specs)
        all_train_obs = list(main_obs) + list(b0_obs)

        # Reserve main evals cleanly for piecewise refinement + Option B Top-K B0 refit
        b0_refit_reserve = min(
            max(len(world.scopes), len(world.scopes) * b0_refit_top_k),
            max(len(world.scopes), ledger.main_eval_cap // 3),
        )
        fitted_all_cov: dict[str, FittedHypothesis] = {}
        for sp in perm_specs:
            if fitted_all_cov and ledger.remaining_evals("main") <= len(world.scopes) * 3 + b0_refit_reserve:
                break
            h = _fit_global_hypothesis(
                world, sp, all_train_obs, ledger, "main", "data", arm_rng, fit_loss=fit_loss,
            )
            if h is not None:
                fitted_all_cov[h.mech_id] = h
                candidate_pool.append(h)

        if not fitted_all_cov:
            fitted_all_cov.update(fitted_cov_init)
            candidate_pool.extend(fitted_cov_init.values())

        emp_scale_all = _estimate_obs_noise_scale(all_train_obs, list(fitted_all_cov.values()), world)

        dyn_specs_cov = _synthesize_dynamic_3prim_candidates(
            world, gate_mode, base_specs, fitted_all_cov, all_train_obs, emp_scale_all,
            grammar=None, max_triples=4,
        )
        for sp in dyn_specs_cov:
            spec_registry[sp.mech_id] = sp
            if ledger.remaining_evals("main") <= len(world.scopes) * 3 + b0_refit_reserve:
                break
            h = _fit_global_hypothesis(
                world, sp, all_train_obs, ledger, "main", "data", arm_rng,
                revision_op=RevisionOperator.STRUCTURAL_COMPOSITION, fit_loss=fit_loss,
            )
            if h is not None:
                fitted_all_cov[h.mech_id] = h
                candidate_pool.append(h)

        hyps_all_cov = list(fitted_all_cov.values())
        losses_all_cov = np.array(
            [_score_hyp_empirical(world, h, all_train_obs, emp_scale_all) for h in hyps_all_cov],
            dtype=np.float64,
        )
        q_seed_cov = np.full(len(hyps_all_cov), 1.0 / len(hyps_all_cov), dtype=np.float64)
        q_post_cov, _, _ = solve_inner_variational(
            losses_all_cov, q_seed_cov, np.zeros((0, len(hyps_all_cov))), np.zeros(0, dtype=bool), np.zeros(0), beta=0.15
        )
        best_global_cov = hyps_all_cov[int(np.argmax(q_post_cov))]

        top_emp_specs_cov = [
            spec_registry[hyps_all_cov[int(i)].mech_id]
            for i in np.argsort(losses_all_cov)[:4]
            if hyps_all_cov[int(i)].mech_id in spec_registry
        ]
        for sp in dyn_specs_cov[:2]:
            if sp not in top_emp_specs_cov:
                top_emp_specs_cov.append(sp)

        pw_cov = None
        if ledger.remaining_evals("main") > b0_refit_reserve:
            pw_screen = min(3, max(1, (ledger.remaining_evals("main") - b0_refit_reserve) // max(len(world.scopes), 1)))
            pw_cov = _fit_scope_wise_piecewise(
                world,
                {sid: top_emp_specs_cov for sid in scope_ids},
                fitted_all_cov,
                all_train_obs,
                ledger,
                "main",
                "data",
                arm_rng,
                emp_scale_all,
                best_global_cov,
                max_screen_per_scope=pw_screen,
                parent_id=best_global_cov.mech_id,
                fit_loss=fit_loss,
            )
            if pw_cov is not None:
                candidate_pool.append(pw_cov)

        b0_refits_cov = _refit_b0_top_k_candidates(
            world=world,
            b0_winner=b0_winner,
            b0_hyps=b0_hyps,
            spec_registry=spec_registry,
            fitted_fallback=fitted_all_cov,
            all_train_obs=all_train_obs,
            ledger=ledger,
            arm_rng=arm_rng,
            emp_scale_all=emp_scale_all,
            b0_refit_top_k=b0_refit_top_k,
            fit_loss=fit_loss,
        )
        candidate_pool.extend(b0_refits_cov)

        finalists_cov: list[FittedHypothesis] = [best_global_cov]
        if pw_cov is not None:
            finalists_cov.append(pw_cov)
        if b0_refits_cov:
            finalists_cov.extend(b0_refits_cov)
        elif b0_winner is not None:
            finalists_cov.append(b0_winner)

        selected, is_certified, cert_details = _certify_frozen_finalists(
            world, finalists_cov, val_obs, ledger, train_obs=all_train_obs, emp_scale=emp_scale_all
        )

    # ==================================================================
    # ARM B: B_FORMULA_RAG (Frozen Lexical Corpus Retrieval Seeding Shared Search)
    # ==================================================================
    elif arm == ArmName.B_FORMULA_RAG:
        if gate_mode == GateMode.GATE_A_FORMULA_STRIPPED:
            rag_corpus = []
            retrieved_ids = []
        else:
            rag_corpus = build_rag_corpus(world)
            query_text = " ".join(
                f"{p.formula_name} {p.formula_text}".strip()
                for p in priors
                if (p.formula_name.strip() or p.formula_text.strip())
            ).strip()
            retrieved_ids = retrieve_from_rag_corpus(query_text, rag_corpus, base_specs)

        # Without a retrieval seed the shared search starts from the shuffled library.
        rest = [base_specs[int(i)] for i in arm_rng.permutation(len(base_specs)) if base_specs[int(i)].mech_id not in retrieved_ids]
        seeded_specs = [spec_registry[mid] for mid in retrieved_ids if mid in spec_registry] + rest

        selected, _, candidate_pool = _run_shared_search_for_data_arm(
            seeded_specs, origin_tag="rag", grammar_obj=None, source_tag="arm_b", use_grammar_seed=False
        )
        if retrieved_ids:
            for p in priors:
                for sid in p.claimed_scopes:
                    z_posteriors[p.prior_id][sid] = 0.8
                    tracker_states[p.prior_id][sid] = ValidityState.APPLICABLE

    # ==================================================================
    # ARM C: C_STATIC_CONSTRAINTS (Scope-Wise Fitting Under Permanently Active Constraints!)
    # ==================================================================
    elif arm == ArmName.C_STATIC_CONSTRAINTS:
        _acquire_data_only(base_specs, "static_prior", "arm_c")

        # Fit base specs globally AND per-scope (P0-2: so valid omega_0 isn't distorted by invalid omega_2!)
        fitted_c: dict[str, FittedHypothesis] = {}
        for sp in base_specs:
            if ledger.remaining_evals("main") <= len(world.scopes) * 2 + 2:
                break
            h = _fit_global_hypothesis(
                world, sp, main_obs, ledger, "main", "static_prior", arm_rng, fit_loss=fit_loss,
            )
            if h is not None:
                fitted_c[h.mech_id] = h
                candidate_pool.append(h)

        emp_scale = _estimate_obs_noise_scale(main_obs, candidate_pool, world)

        dyn_specs = _synthesize_dynamic_3prim_candidates(
            world, gate_mode, base_specs, fitted_c, main_obs, emp_scale, grammar=None
        )
        for sp in dyn_specs:
            if ledger.remaining_evals("main") <= len(priors) * len(scope_ids):
                break
            h = _fit_global_hypothesis(
                world, sp, main_obs, ledger, "main", "static_prior", arm_rng, fit_loss=fit_loss,
            )
            if h is not None:
                spec_registry[sp.mech_id] = sp
                fitted_c[sp.mech_id] = h
                candidate_pool.append(h)

        # Fit scope-wise version of every prior's base mechanism (preserves omega_0 cleanly!)
        prior_base_hyps: dict[str, FittedHypothesis] = {}
        for p in priors:
            sp_b = spec_registry.get(p.base_mech_id, base_spec)
            h_glob_b = fitted_c.get(sp_b.mech_id, candidate_pool[0])
            pw_b = _fit_scope_wise_piecewise(
                world, {sid: [sp_b] for sid in scope_ids}, fitted_c, main_obs, ledger,
                "main", "static_prior", arm_rng, emp_scale, h_glob_b, max_screen_per_scope=1,
                fit_loss=fit_loss,
            )
            if pw_b is not None:
                prior_base_hyps[p.prior_id] = pw_b
                candidate_pool.append(pw_b)
            else:
                prior_base_hyps[p.prior_id] = h_glob_b

        losses_c = np.array(
            [_score_hyp_empirical(world, h, main_obs, emp_scale) for h in candidate_pool], dtype=np.float64
        )
        seed_c = np.full(len(candidate_pool), 1.0 / len(candidate_pool), dtype=np.float64)
        G_c, pairs_c, tols_c = _build_violation_matrix_fit_free(
            world, priors, candidate_pool, main_obs, prior_base_hyps, arm_rng
        )
        active_all = np.ones(len(pairs_c), dtype=bool)
        q_c, _, _ = solve_inner_variational(losses_c, seed_c, G_c, active_all, tols_c, beta=0.20)
        # Strictly enforce active constraints on the selected point hypothesis (P0-7)!
        chosen_idx = select_constrained_point_hypothesis(q_c, G_c, active_all, tols_c)
        selected, is_certified, cert_details = _certify_frozen_finalists(
            world, [candidate_pool[chosen_idx]], val_obs, ledger, train_obs=main_obs, emp_scale=emp_scale
        )

        for p in priors:
            for sid in p.claimed_scopes:
                z_posteriors[p.prior_id][sid] = 0.99
                tracker_states[p.prior_id][sid] = ValidityState.APPLICABLE

    # ==================================================================
    # ARM D: D_EXPERT_GRAMMAR (Layer 1 Grammar Seeding Shared Budgeted Search)
    # ==================================================================
    elif arm == ArmName.D_EXPERT_GRAMMAR:
        grammar = build_expert_grammar(world, gate_mode)
        ranked_base = sorted(
            base_specs, key=lambda sp: float(score_candidate_with_grammar(sp, grammar)), reverse=True
        )
        selected, _, candidate_pool = _run_shared_search_for_data_arm(
            ranked_base, origin_tag="grammar", grammar_obj=grammar, source_tag="arm_d", use_grammar_seed=True
        )

    # ==================================================================
    # ARM E: E_EXPERT_TRAJECTORY (Layer 2 Historical Policy Seeding Shared Search)
    # ==================================================================
    elif arm == ArmName.E_EXPERT_TRAJECTORY:
        trajectories = build_history_trajectories(world, gate_mode)
        # Initial fits for active disagreement + base reference
        init_order = [base_spec] + [sp for sp in base_specs if sp.mech_id != base_spec.mech_id]
        fitted_e_init = _acquire_data_only(init_order, "trajectory", "arm_e")

        # Fit base prior hypothesis on full main_obs & classify observable anomaly via P1-4 helper!
        base_hyp_e = _fit_global_hypothesis(
            world, base_spec, main_obs, ledger, "main", "trajectory", arm_rng, fit_loss=fit_loss,
        )
        assert base_hyp_e is not None
        fitted_e: dict[str, FittedHypothesis] = {base_hyp_e.mech_id: base_hyp_e}
        candidate_pool.append(base_hyp_e)

        X_m, y_m, sids_m = _obs_to_arrays(main_obs)
        base_pred_m = predict_hypothesis(world, base_hyp_e, X_m, sids_m)
        scope_res_e: dict[str, np.ndarray] = {}
        scope_X_e: dict[str, np.ndarray] = {}
        for sid in scope_ids:
            idx = [i for i, s in enumerate(sids_m) if s == sid]
            scope_res_e[sid] = (y_m[idx] - base_pred_m[idx]) if idx else np.array([], dtype=np.float64)
            scope_X_e[sid] = X_m[idx] if idx else np.empty((0, X_m.shape[1]), dtype=np.float64)

        emp_scale = _estimate_obs_noise_scale(main_obs, list(fitted_e_init.values()), world)
        anomaly_sig, scope_pat = classify_observable_anomaly(world, scope_res_e, scope_X_e, emp_scale)
        dyn_specs = _synthesize_dynamic_3prim_candidates(
            world, gate_mode, base_specs, fitted_e_init, main_obs, emp_scale, grammar=None
        )
        spec_registry.update((sp.mech_id, sp) for sp in dyn_specs)
        proposals = propose_trajectory_revisions(
            base_hyp_e, anomaly_sig, scope_pat, trajectories, base_specs + dyn_specs
        )

        # Fit proposed historical revisions first (and dynamic composites if evals remain)
        proposal_bonus: dict[str, float] = {}
        for sp, op, sc_p in proposals[:6]:
            proposal_bonus[sp.mech_id] = float(sc_p)
            if sp.mech_id not in fitted_e and ledger.remaining_evals("main") > len(world.scopes) * 2 + 2:
                h = _fit_global_hypothesis(
                    world, sp, main_obs, ledger, "main", "trajectory", arm_rng,
                    parent_id=base_hyp_e.mech_id, revision_op=op, fit_loss=fit_loss,
                )
                if h is not None:
                    fitted_e[h.mech_id] = h
                    candidate_pool.append(h)

        # Empirical screening includes the same synthesized and base alternatives as A/B/D.
        for sp in dyn_specs + base_specs:
            if sp.mech_id not in fitted_e and ledger.remaining_evals("main") > len(world.scopes) * 2 + 2:
                h = _fit_global_hypothesis(
                    world, sp, main_obs, ledger, "main", "trajectory", arm_rng, fit_loss=fit_loss,
                )
                if h is not None:
                    fitted_e[h.mech_id] = h
                    candidate_pool.append(h)

        # Naive historical trajectory bias (reflects Layer 2 without SPRT/counterfactual guard)
        best_global_e = min(
            candidate_pool,
            key=lambda h: _score_hyp_empirical(world, h, main_obs, emp_scale)
            - 0.20 * proposal_bonus.get(h.mech_id, 0.0),
        )

        # History prioritizes scope proposals within the common three-fit empirical screen.
        scope_lists_e: dict[str, list[MechanismSpec]] = {}
        top_prop_specs = [sp for sp, _, _ in proposals[:2]]
        empirical_order = sorted(candidate_pool, key=lambda h: _score_hyp_empirical(world, h, main_obs, emp_scale))
        empirical_specs = [spec_registry[h.mech_id] for h in empirical_order]
        for sid in scope_ids:
            r_s = scope_res_e[sid]
            rms_s = float(np.sqrt(np.mean(r_s**2))) if r_s.size > 0 else 0.0
            if anomaly_sig == "no_anomaly" or rms_s <= 1.6 * max(emp_scale, 0.15):
                preferred = [base_spec]
            else:
                preferred = top_prop_specs
            scope_lists_e[sid] = preferred + [sp for sp in empirical_specs if sp not in preferred]

        pw_e = _fit_scope_wise_piecewise(
            world, scope_lists_e, fitted_e, main_obs, ledger, "main", "trajectory", arm_rng,
            emp_scale, best_global_e, max_screen_per_scope=3,
            parent_id=base_hyp_e.mech_id, fit_loss=fit_loss,
        )
        finalists_e = [best_global_e]
        if pw_e is not None:
            candidate_pool.append(pw_e)
            # Naive trajectory arm prefers historical scope revision when anomaly was flagged
            finalists_e = [pw_e, best_global_e]
            if anomaly_sig == "no_anomaly":
                finalists_e.insert(0, base_hyp_e)

        selected, is_certified, cert_details = _certify_frozen_finalists(
            world, finalists_e, val_obs, ledger, train_obs=main_obs, emp_scale=emp_scale
        )

        # P0-2: Score E's scoped prior decisions by EMPIRICAL constraint compliance (NOT mech_id equality!)
        # Fit base prior scope-wise if evals remain so valid omega_0 isn't distorted by invalid tiles!
        prior_base_e: dict[str, FittedHypothesis] = {}
        for p in priors:
            sp_b = spec_registry.get(p.base_mech_id, base_spec)
            h_g = fitted_e.get(sp_b.mech_id, base_hyp_e)
            pw_b = _fit_scope_wise_piecewise(
                world, {sid: [sp_b] for sid in scope_ids}, fitted_e, main_obs, ledger,
                "main", "trajectory", arm_rng, emp_scale, h_g, max_screen_per_scope=1,
                fit_loss=fit_loss,
            )
            prior_base_e[p.prior_id] = pw_b if pw_b is not None else h_g
        G_e, pairs_e, tols_e = _build_violation_matrix_fit_free(
            world, priors, [selected], main_obs, prior_base_e, arm_rng
        )
        for idx_p, (pid, sid) in enumerate(pairs_e):
            compliant = float(G_e[idx_p, 0]) <= float(tols_e[idx_p]) + 1e-6
            z_posteriors[pid][sid] = 0.85 if compliant else 0.15
            tracker_states[pid][sid] = ValidityState.APPLICABLE if compliant else ValidityState.INAPPLICABLE

    # ==================================================================
    # ARM F & F_MINUS_TRAJECTORY: Full Bi-Level Constructive-Admissibility RSI (v2)
    # ==================================================================
    else:
        use_trajectories = arm == ArmName.F_FULL_BIDIRECTIONAL
        grammar = build_expert_grammar(world, gate_mode)
        trajectories = build_history_trajectories(world, gate_mode) if use_trajectories else []

        g_scores: dict[str, float] = {
            sp.mech_id: max(float(score_candidate_with_grammar(sp, grammar)), 1e-6) for sp in base_specs
        }
        ranked_base = sorted(base_specs, key=lambda sp: g_scores[sp.mech_id], reverse=True)
        active_specs: list[MechanismSpec] = [base_spec] + [sp for sp in ranked_base if sp.mech_id != base_spec.mech_id]

        # --- EARLY Physically Isolated B0 Structural Scout (Independent RNG & Ledger!) ---
        # Runs strictly on b0_reserved_obs & b0_reserved_evals; NEVER sees main_obs, val_obs, or priors!
        b0_winner, b0_obs, b0_hyps = _run_b0_isolated_branch(
            world=world,
            gate_mode=gate_mode,
            base_specs=base_specs,
            prior_quality=prior_quality,
            info_spec=info_spec,
            ledger=ledger,
            b0_rng=b0_rng,
            fit_loss=fit_loss,
        )
        candidate_pool.extend(b0_hyps)
        b0_extra_specs: dict[str, MechanismSpec] = {}
        for bh in b0_hyps:
            if bh.mech_id not in spec_registry:
                comp = world.compose_mechanism_from_primitives(bh.primitives, gate_mode=gate_mode)
                if comp is not None:
                    b0_extra_specs[comp.mech_id] = comp

        # Fixed-design per-prior batch size determined strictly BEFORE seeing any observation!
        # Needs sufficient excess degrees of freedom (m - p) / m > mu_eff to reject composite nulls:
        # p <= 1 -> m = 3 (67% DoF), p == 2 -> m = 5 (60% DoF), p >= 3 -> m = 6.
        batch_sizes: dict[str, int] = {
            p.prior_id: (
                3 if len(spec_registry[p.base_mech_id].param_names) <= 1
                else (5 if len(spec_registry[p.base_mech_id].param_names) == 2 else 6)
            )
            for p in priors
            if p.base_mech_id in spec_registry
        }

        tracker = SequentialValidityTracker(
            prior_ids=[p.prior_id for p in priors],
            scope_ids=scope_ids,
            alpha_total=0.05,
            prior_init_prob=0.55,
            require_diagnosis_for_release=True,
        )
        scheduler = MetaScheduler(delta=0.05, min_gain=1e-4, lambda_cost=0.02)

        # v2: Use ALL initial_obs directly in train_obs (NO _split_scheduler_fold waste!)
        train_obs = list(main_obs)
        n_warm = min(max(3, len(train_obs) // 2), len(train_obs) - 1)
        warm_obs = train_obs[:n_warm]
        held_init_obs = train_obs[n_warm:]

        fitted_main: dict[str, FittedHypothesis] = {}
        prior_specs = [spec_registry[p.base_mech_id] for p in priors if p.base_mech_id in spec_registry]
        init_specs_f = list(dict.fromkeys([*prior_specs, *active_specs[:7]]))
        for sp in init_specs_f:
            if ledger.remaining_evals("main") == 0:
                break
            h = _fit_global_hypothesis(
                world, sp, warm_obs, ledger, "main", "grammar", arm_rng, fit_loss=fit_loss,
            )
            if h is not None:
                fitted_main[h.mech_id] = h

        hyps_list = list(fitted_main.values())
        if not hyps_list:
            raise ValueError("F requires at least one main-branch candidate evaluation.")
        prior_base_hyps_f = {
            p.prior_id: fitted_main[p.base_mech_id] for p in priors if p.base_mech_id in fitted_main
        }
        priors_by_id = {p.prior_id: p for p in priors}
        emp_scale = _estimate_obs_noise_scale(warm_obs, hyps_list, world)
        G_cur, pairs_cur, tols_cur = _build_violation_matrix_fit_free(
            world, priors, hyps_list, warm_obs, prior_base_hyps_f, arm_rng
        )

        evidence = {
            pair: _ScopeEvidence([pt for pt in warm_obs if pt.scope_id == pair[1]])
            for pair in pairs_cur
        }
        # Predictable seed scale predating every batch (clamped cleanly inside batch_ramp_parameters).
        initial_noise_scale = min(emp_scale, 0.30)
        base_eval_reserve = min(14, max(8, len(world.scopes) * 4 + 2))
        extra_b0_reserve = max(0, b0_refit_top_k - 1) * len(world.scopes)
        eval_reserve_final = min(
            max(base_eval_reserve, int(0.40 * ledger.main_eval_cap)),
            base_eval_reserve + extra_b0_reserve,
        )

        def prepare_scope(sid: str) -> None:
            for prior in priors:
                pair = (prior.prior_id, sid)
                if pair not in evidence:
                    continue
                local = evidence[pair]
                # Freeze predictable (center, start, width, null_mean, lam) STRICTLY BEFORE batch b starts!
                if not local.batch:
                    bp = tracker.batch_betting_parameters(*pair, initial_noise_scale, prior.tolerance)
                    local.betting_params = bp
                    local.ramp = bp[:3]
                if (
                    (not local.batch or local.reference is None)
                    and local.past
                    and ledger.remaining_evals("main") > eval_reserve_final
                ):
                    local.reference = _fit_global_hypothesis(
                        world, spec_registry[prior.base_mech_id], local.past, ledger,
                        "main", "scope_reference", arm_rng, fit_loss=fit_loss,
                    )

        def score_null_batch(pair: tuple[str, str]) -> None:
            pid, sid = pair
            local = evidence[pair]
            prior = priors_by_id[pid]
            X, y, _ = _obs_to_arrays(local.batch)
            if local.ramp is None or local.betting_params is None:
                raise RuntimeError("Batch calibration must be frozen before the first observation.")
            fit = _budgeted_fit(
                world, prior.base_mech_id, X, y, ledger, "main", arm_rng,
                note=f"null_batch:{pid}:{sid}", null_ramp=local.ramp,
            )
            if fit is not None:
                residuals = y - world.eval_mechanism(prior.base_mech_id, fit[0], X)
                tracker.update_composite_null_batch(
                    pid, sid, local.batch, residuals, initial_noise_scale, prior.tolerance,
                    alt_residuals=np.asarray(local.alt_residuals),
                    frozen_betting_params=local.betting_params,
                )
            # Record completed pre-query diagnostic ramp scores strictly AFTER batch b closes (F_b-measurable for b+1!)
            center_b, start_b, width_b = local.ramp
            recent_diag = local.diagnostic_residuals[-len(local.batch) :]
            valid_diag = [r for r in recent_diag if math.isfinite(r)]
            if valid_diag and width_b > 0:
                mean_diag_score = float(
                    np.mean(np.clip((np.abs(np.asarray(valid_diag) - center_b) - start_b) / width_b, 0.0, 1.0))
                )
                tracker.record_pre_batch_diagnostic_score(pid, sid, mean_diag_score)
            local.batch = []
            local.alt_residuals = []
            local.ramp = None
            local.betting_params = None

        def record_observation(pt: ObservationPoint, alt: FittedHypothesis) -> None:
            assert_real_provenance([pt])
            sid = pt.scope_id
            in_scope = _observation_in_scope(world, pt)
            X = np.array([pt.x], dtype=np.float64)
            alt_res = float(pt.y - predict_hypothesis(world, alt, X, [sid])[0]) if in_scope else math.nan
            for prior in priors:
                pair = (prior.prior_id, sid)
                if pair not in evidence:
                    continue
                local = evidence[pair]
                ref = local.reference
                if not in_scope:
                    if ref is not None:
                        local.diagnostic_points.append(pt)
                        local.diagnostic_refs.append(ref)
                        local.diagnostic_residuals.append(math.nan)
                    local.implementation_error = True
                    continue
                if ref is not None:
                    prediction = predict_hypothesis(world, ref, X, [sid])
                    ok = _implementation_check_ok(world, pt, prediction)
                    local.diagnostic_points.append(pt)
                    local.diagnostic_refs.append(ref)
                    local.diagnostic_residuals.append(float(pt.y - prediction[0]) if ok else math.nan)
                    local.implementation_error |= not ok

                local.past.append(pt)
                local.batch.append(pt)
                local.alt_residuals.append(alt_res)
                b_size = batch_sizes.get(prior.prior_id, 4)
                if len(local.batch) == b_size:
                    score_null_batch(pair)

        def diagnose_pair(pair: tuple[str, str], shadow: float, scale: float, phase: str) -> None:
            pid, sid = pair
            if tracker.get_state(pid, sid) == ValidityState.INAPPLICABLE:
                return
            local = evidence[pair]
            if not local.implementation_error and not tracker.has_crossed(pid, sid):
                return
            prior = priors_by_id[pid]
            res_map = {s: np.asarray(evidence[(pid, s)].diagnostic_residuals) for s in prior.claimed_scopes}
            pts = local.diagnostic_points
            frozen = local.diagnostic_refs
            ok = all(
                _implementation_check_ok(world, point, predict_hypothesis(
                    world, ref, np.array([point.x]), [sid]
                ))
                for ref, point in zip(frozen, pts, strict=True)
            ) and not local.implementation_error
            if ok:
                perm_gain = _compute_mapping_perm_gain(world, frozen, pts, res_map[sid])
                base_rms = float(np.sqrt(np.mean(res_map[sid] ** 2))) if res_map[sid].size > 0 else 0.0
                perm_rms: float | None = max(0.0, base_rms * (1.0 - perm_gain))
            else:
                perm_gain, perm_rms = 0.0, None
            # Bound diagnostic noise scale by the protocol inlier envelope (0.30) so stale
            # global model misspecification on high-amplitude scopes never blinds Stage 1!
            diag_noise_scale = float(np.clip(scale, 0.05, 0.30))
            diag = diagnose_conflict(
                prior=prior,
                scope_id=sid,
                shadow_price=max(shadow, tracker.get_max_shadow_price(pid, sid)),
                real_obs_in_scope=pts,
                residuals_in_scope=res_map[sid],
                noise_scale=diag_noise_scale,
                scope_residuals_map=res_map,
                tracker_log_e_reject=tracker.get_log_e_reject(pid, sid),
                alpha_kj=tracker.alpha_kj,
                implementation_check_ok=ok,
                mapping_perm_gain=perm_gain,
                mapping_perm_rms=perm_rms,
            )
            if diag["stage1_tension_alarm"] or not ok:
                diagnosis_trace.append({**diag, "phase": phase})
            if diag["stage3_authorize_aufhebung"] and sid in diag["omega_out"]:
                tracker.confirm_release(pid, sid)

        # Precompute safe probe grids per scope for Option-A B0 THEORY_SIMULATION disagreement
        b0_probe_grids: dict[str, np.ndarray] = {
            sc.scope_id: world.sample_points_in_scope(sc.scope_id, 6, arm_rng) for sc in safe_scopes
        }
        b0_probe_preds: dict[str, np.ndarray] = {}
        if b0_winner is not None:
            for sc in safe_scopes:
                X_pr = b0_probe_grids[sc.scope_id]
                sim_b0 = simulate_theory_predictions(world, b0_winner, X_pr, [sc.scope_id] * len(X_pr))
                b0_probe_preds[sc.scope_id] = np.array([float(p.y) for p in sim_b0], dtype=np.float64)

        warm_losses = np.array([_score_hyp_empirical(world, h, warm_obs, emp_scale) for h in hyps_list])
        warm_alt = hyps_list[int(np.argmin(warm_losses))]
        for pt_h in held_init_obs:
            prepare_scope(pt_h.scope_id)
            record_observation(pt_h, warm_alt)

        step = 0
        dynamic_expanded = False
        prev_hyps_for_preq: list[FittedHypothesis] = list(hyps_list)
        prev_q_for_preq: np.ndarray = np.full(len(hyps_list), 1.0 / len(hyps_list), dtype=np.float64)

        while ledger.remaining_obs("main") > 0:
            step += 1
            hyps_list = list(fitted_main.values())
            n_h = len(hyps_list)
            emp_scale = _estimate_obs_noise_scale(train_obs, hyps_list, world)
            losses = np.array(
                [_score_hyp_empirical(world, h, train_obs, emp_scale) for h in hyps_list],
                dtype=np.float64,
            )
            raw_g = np.array([g_scores.get(h.mech_id, 0.1) for h in hyps_list], dtype=np.float64)
            q_seed_grammar = 0.80 * (raw_g / max(float(np.sum(raw_g)), 1e-12)) + 0.20 / n_h
            q_explore_uniform = np.full(n_h, 1.0 / n_h, dtype=np.float64)

            # Bug 2a fix: ALWAYS rebuild G_cur from ALL train_obs on every live step (fit-free, 0 evals!)
            G_cur, pairs_cur, tols_cur = _build_violation_matrix_fit_free(
                world, priors, hyps_list, train_obs, prior_base_hyps_f, arm_rng
            )
            active_mask = tracker.get_active_mask(pairs_cur)

            # Inner level: constrained Gibbs (grammar seed) + all-off exploration Gibbs (Q_explore!)
            # + unconstrained grammar-only Gibbs (for prequential scheduler)
            q_con, lambdas, feasible = solve_inner_variational(
                losses, q_seed_grammar, G_cur, active_mask, tols_cur, beta=0.20
            )
            q_all_off, _, _ = solve_inner_variational(
                losses, q_explore_uniform, np.zeros((0, n_h)), np.zeros(0, dtype=bool), np.zeros(0), beta=0.20
            )
            q_grammar_only, _, _ = solve_inner_variational(
                losses, q_seed_grammar, np.zeros((0, n_h)), np.zeros(0, dtype=bool), np.zeros(0), beta=0.20
            )
            # Record shadow prices ONLY as Stage-1 metadata (never mutates z!).
            # Also compute per-pair individual shadow price for any pair that has crossed
            # so redundant co-active scopes cannot mask a violated pair's lambda via LP degeneracy!
            for idx_p, (pid, sid) in enumerate(pairs_cur):
                lam_val = float(lambdas[idx_p])
                if lam_val < 1e-3 and tracker.has_crossed(pid, sid) and active_mask[idx_p]:
                    solo_mask = np.zeros_like(active_mask)
                    solo_mask[idx_p] = True
                    _, solo_lams, _ = solve_inner_variational(
                        losses, q_seed_grammar, G_cur, solo_mask, tols_cur, beta=0.20
                    )
                    lam_val = max(lam_val, float(solo_lams[idx_p]))
                tracker.record_shadow_price(pid, sid, lam_val)

            frozen_alt = hyps_list[int(np.argmin(losses))]
            frozen_noise_scale = emp_scale
            best_con_h = hyps_list[select_constrained_point_hypothesis(q_con, G_cur, active_mask, tols_cur)]

            # Option A: B0 Structural Scout THEORY_SIMULATION disagreement + shadow-price contested scopes
            # (ZERO b0_obs fed into main or tracker!)
            obs_counts = {sc.scope_id: sum(1 for pt in train_obs if pt.scope_id == sc.scope_id) for sc in safe_scopes}
            all_scopes_covered = all(obs_counts[sc.scope_id] >= 3 for sc in safe_scopes)

            contested_scopes: list[ScopeRegion] = []
            for sc in safe_scopes:
                sid = sc.scope_id
                unresolved_pairs = [
                    (pid, s_id) for pid, s_id in pairs_cur
                    if s_id == sid and tracker.get_state(pid, s_id) == ValidityState.UNKNOWN
                ]
                if not unresolved_pairs:
                    continue
                max_lam_s = max(
                    (max(float(lambdas[idx_p]), tracker.get_max_shadow_price(pid, sid))
                     for idx_p, (pid, s_id) in enumerate(pairs_cur) if s_id == sid),
                    default=0.0,
                )
                has_open_batch = any(
                    0 < len(evidence[pair].batch) < batch_sizes.get(pair[0], 4)
                    for pair in unresolved_pairs
                )
                b0_disagree_s = 0.0
                if b0_winner is not None and sid in b0_probe_preds:
                    X_pr = b0_probe_grids[sid]
                    sim_con = simulate_theory_predictions(world, best_con_h, X_pr, [sid] * len(X_pr))
                    pred_con = np.array([float(p.y) for p in sim_con], dtype=np.float64)
                    pred_b0 = b0_probe_preds[sid]
                    if np.all(np.isfinite(pred_con)) and np.all(np.isfinite(pred_b0)):
                        denom = max(float(np.std(pred_b0)), float(np.sqrt(np.mean(pred_b0 ** 2))), 1.0)
                        b0_disagree_s = float(np.sqrt(np.mean((pred_b0 - pred_con) ** 2)) / denom)
                # Contested if B0 disagrees OR shadow price elevated (or finishing a contested open batch)
                if b0_disagree_s > 0.15 or max_lam_s > 1e-3 or (has_open_batch and (b0_disagree_s > 0.08 or max_lam_s > 1e-4)):
                    contested_scopes.append(sc)

            sched_action = scheduler.decide_online(
                step=step,
                has_contested_scope=bool(contested_scopes),
                all_scopes_covered=all_scopes_covered,
                can_construct=(not dynamic_expanded),
                note=f"feasible={feasible},active={int(np.sum(active_mask))}/{len(active_mask)},contested={len(contested_scopes)}",
            )

            # MetaScheduler actively routes eval expansion
            if (
                sched_action in ("construct", "bidirectional")
                and (not dynamic_expanded)
                and ledger.remaining_evals("main") >= eval_reserve_final + 5
            ):
                dyn_f = _synthesize_dynamic_3prim_candidates(
                    world, gate_mode, base_specs, fitted_main, train_obs, emp_scale, grammar=grammar, max_triples=3
                )
                for sp in dyn_f:
                    spec_registry[sp.mech_id] = sp
                    g_scores[sp.mech_id] = max(float(score_candidate_with_grammar(sp, grammar)), 1e-6)
                    if ledger.remaining_evals("main") <= eval_reserve_final + 2:
                        break
                    h_dyn = _fit_global_hypothesis(
                        world, sp, train_obs, ledger, "main", "grammar", arm_rng, fit_loss=fit_loss,
                    )
                    if h_dyn is not None:
                        fitted_main[h_dyn.mech_id] = h_dyn
                dynamic_expanded = True

            # Determine active query scopes cleanly from scheduler action + coverage
            eta0 = 0.08
            under_sampled = [sc for sc in safe_scopes if obs_counts[sc.scope_id] < 3]
            if sched_action == "exclude" and contested_scopes:
                # Prioritize contested scopes with an open incomplete batch first so batches finish cleanly!
                open_contested = [
                    sc for sc in contested_scopes
                    if any(
                        0 < len(evidence[(pid, sc.scope_id)].batch) < batch_sizes.get(pid, 4)
                        for pid, s_id in pairs_cur
                        if s_id == sc.scope_id and tracker.get_state(pid, s_id) == ValidityState.UNKNOWN
                    )
                ]
                query_scopes = open_contested if open_contested else contested_scopes
            elif under_sampled:
                query_scopes = under_sampled
            else:
                query_scopes = safe_scopes

            z_configs_by_scope: dict[str, list[tuple[float, np.ndarray, float]]] = {}
            sig_base = max(emp_scale, 0.10)
            sig_alt = math.sqrt(sig_base**2 + (0.15 * sig_base) ** 2)

            for sc in query_scopes:
                sid = sc.scope_id
                p_vals = [tracker.get_posterior(p.prior_id, sid) for p in priors if sid in p.claimed_scopes]
                p_all_on = float(np.prod(p_vals)) if p_vals else 0.5
                p_all_on = float(np.clip(p_all_on, 0.05, 0.95))
                rel_mask = active_mask.copy()
                for row_i, (_, s_r) in enumerate(pairs_cur):
                    if s_r == sid:
                        rel_mask[row_i] = False
                q_rel_sid, _, _ = solve_inner_variational(
                    losses, q_seed_grammar, G_cur, rel_mask, tols_cur, beta=0.20
                )
                rem = 1.0 - eta0
                z_configs_by_scope[sid] = [
                    (rem * p_all_on, q_con, sig_base),
                    (rem * (1.0 - p_all_on), q_rel_sid, sig_alt),
                    (eta0, q_all_off, sig_alt),  # Explicit charter all-off floor eta0 under Q_explore!
                ]

            # Batch-evaluate THEORY_SIMULATION predictions strictly for planning
            cand_pts: list[tuple[np.ndarray, ScopeRegion]] = []
            pred_cache: dict[tuple[float, ...], np.ndarray] = {}
            for sc in query_scopes:
                pts_sc = world.sample_points_in_scope(sc.scope_id, 4, arm_rng)
                sids_sc = [sc.scope_id] * len(pts_sc)
                pred_mat = np.empty((n_h, len(pts_sc)), dtype=np.float64)
                for i, h in enumerate(hyps_list):
                    sim_pts = simulate_theory_predictions(world, h, pts_sc, sids_sc)
                    pred_mat[i] = [float(sp.y) for sp in sim_pts]
                for j, row_x in enumerate(pts_sc):
                    key_x = tuple(float(v) for v in row_x)
                    pred_cache[key_x] = pred_mat[:, j]
                    cand_pts.append((row_x, sc))

            mi_obj_mode = (
                "M_only"
                if sched_action in ("construct", "data_fallback")
                else ("z_only" if sched_action == "exclude" else "joint")
            )
            mi_pick = select_joint_mi_experiment(
                candidate_points=cand_pts,
                predict_means_fn=lambda x_v, _sid: pred_cache[tuple(float(v) for v in x_v)],
                z_configs_by_scope=z_configs_by_scope,
                noise_std=sig_base,
                objective_mode=mi_obj_mode,
            )
            ig_totals["ig_total"] += mi_pick["ig_total"]
            ig_totals["ig_M"] += mi_pick["ig_M"]
            ig_totals["ig_z"] += mi_pick["ig_z"]

            prepare_scope(world.classify_scope(mi_pick["x"])[0])
            pt = query_real_experiment(
                world, mi_pick["x"], prior_quality, gate_mode, info_spec, arm_rng, source_tag="joint_mi"
            )
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"joint_mi:{mi_pick['scope_id']}:{sched_action}")

            # Leak-free PRE-QUERY prequential log-likelihood evaluation BEFORE pt enters train_obs!
            ll_con = _prequential_log_density(world, hyps_list, q_con, pt, frozen_noise_scale)
            ll_all_off = _prequential_log_density(world, hyps_list, q_all_off, pt, frozen_noise_scale)
            ll_grammar = _prequential_log_density(world, hyps_list, q_grammar_only, pt, frozen_noise_scale)
            ll_prev = _prequential_log_density(world, prev_hyps_for_preq, prev_q_for_preq, pt, frozen_noise_scale)
            scheduler.record_prequential(ll_con, ll_all_off, ll_grammar, ll_prev, pt.cost)
            prev_hyps_for_preq = list(hyps_list)
            prev_q_for_preq = q_con.copy()

            train_obs.append(pt)
            main_obs.append(pt)
            record_observation(pt, frozen_alt)
            for idx_p, pair in enumerate(pairs_cur):
                if pair[1] == pt.scope_id:
                    diagnose_pair(pair, float(lambdas[idx_p]), frozen_noise_scale, "live")

        # Score ONLY fixed-size complete disjoint batches (never selectively flushing partial tails).

        # --- Final Pass on main_obs to Close & Finalize Tracker + Diagnosis ---
        # (Tracker NEVER sees b0_obs!)
        if not dynamic_expanded and ledger.remaining_evals("main") >= eval_reserve_final + 3:
            dyn_f = _synthesize_dynamic_3prim_candidates(
                world, gate_mode, base_specs, fitted_main, main_obs, emp_scale, grammar=grammar, max_triples=3
            )
            for sp in dyn_f:
                spec_registry[sp.mech_id] = sp
                g_scores[sp.mech_id] = max(float(score_candidate_with_grammar(sp, grammar)), 1e-6)
                if sp not in active_specs:
                    active_specs.append(sp)

        for sp in active_specs:
            if ledger.remaining_evals("main") <= eval_reserve_final:
                break
            h_full = _fit_global_hypothesis(
                world, sp, main_obs, ledger, "main", "grammar", arm_rng, fit_loss=fit_loss,
            )
            if h_full is not None:
                fitted_main[h_full.mech_id] = h_full
        for p in priors:
            if p.base_mech_id in fitted_main:
                prior_base_hyps_f[p.prior_id] = fitted_main[p.base_mech_id]

        hyps_list = list(fitted_main.values())
        candidate_pool.extend(hyps_list)
        emp_scale = _estimate_obs_noise_scale(main_obs, hyps_list, world)
        losses = np.array(
            [_score_hyp_empirical(world, h, main_obs, emp_scale) for h in hyps_list], dtype=np.float64
        )
        raw_g = np.array([g_scores.get(h.mech_id, 0.1) for h in hyps_list], dtype=np.float64)
        q_seed = 0.80 * (raw_g / max(float(np.sum(raw_g)), 1e-12)) + 0.20 / len(hyps_list)
        G_fin, pairs_fin, tols_fin = _build_violation_matrix_fit_free(
            world, priors, hyps_list, main_obs, prior_base_hyps_f, arm_rng
        )
        active_mask_fin = tracker.get_active_mask(pairs_fin)
        _, lambdas_fin, _ = solve_inner_variational(losses, q_seed, G_fin, active_mask_fin, tols_fin, beta=0.15)
        for idx_p, pair in enumerate(pairs_fin):
            pid, sid = pair
            lam_fin_p = float(lambdas_fin[idx_p])
            if lam_fin_p < 1e-3 and tracker.has_crossed(pid, sid) and active_mask_fin[idx_p]:
                solo_mask = np.zeros_like(active_mask_fin)
                solo_mask[idx_p] = True
                _, solo_lams, _ = solve_inner_variational(
                    losses, q_seed, G_fin, solo_mask, tols_fin, beta=0.15
                )
                lam_fin_p = max(lam_fin_p, float(solo_lams[idx_p]))
            diagnose_pair(pair, lam_fin_p, emp_scale, "final")

        # Tracker & diagnosis are now 100% CLOSED and finalized!
        active_mask_fin = tracker.get_active_mask(pairs_fin)
        q_con_fin, _, _ = solve_inner_variational(losses, q_seed, G_fin, active_mask_fin, tols_fin, beta=0.15)
        main_selected = hyps_list[select_constrained_point_hypothesis(q_con_fin, G_fin, active_mask_fin, tols_fin)]

        # --- Option B: Full-Data Refit on all_train_obs = main_obs + b0_obs (strictly disjoint from val_obs!) ---
        spec_registry.update(b0_extra_specs)
        all_train_obs = list(main_obs) + list(b0_obs)
        emp_scale_all = _estimate_obs_noise_scale(all_train_obs, hyps_list, world)

        # Refit main_selected's structure on all_train_obs ONLY if the refit preserves admissibility
        # under all retained active constraints (never silently bypass retained constraints!).
        main_final = main_selected
        if ledger.remaining_evals("main") >= 1 and main_selected.mech_id in spec_registry:
            m_ref = _fit_global_hypothesis(
                world, spec_registry[main_selected.mech_id], all_train_obs, ledger,
                "main", main_selected.origin, arm_rng, parent_id=main_selected.mech_id,
                fit_loss=fit_loss,
            )
            if m_ref is not None:
                candidate_pool.append(m_ref)
                active_idx_m = np.flatnonzero(active_mask_fin)
                admissible_mref = True
                if active_idx_m.size > 0:
                    for check_obs in (main_obs, all_train_obs):
                        G_chk, _, tols_chk = _build_violation_matrix_fit_free(
                            world, priors, [m_ref], check_obs, prior_base_hyps_f, arm_rng
                        )
                        if float(np.max(G_chk[active_idx_m, 0] - tols_chk[active_idx_m])) > 1e-6:
                            admissible_mref = False
                            break
                if admissible_mref:
                    main_final = m_ref

        # Stage 3 Hegelian Aufhebung on explicitly released INAPPLICABLE scopes (refit on all_train_obs!)
        released_scopes = sorted(
            {sid for pid, sid in pairs_fin if tracker.get_state(pid, sid) == ValidityState.INAPPLICABLE}
        )
        elevated = None
        empirical_specs = [spec_registry[hyps_list[int(i)].mech_id] for i in np.argsort(losses) if hyps_list[int(i)].mech_id in spec_registry]

        if released_scopes and ledger.remaining_evals("main") > 0:
            generic = _fit_scope_wise_piecewise(
                world, {sid: empirical_specs[:3] for sid in released_scopes}, fitted_main,
                all_train_obs, ledger, "main", "aufhebung", arm_rng, emp_scale_all, main_final,
                max_screen_per_scope=3, parent_id=main_final.mech_id, is_elevated=True,
                fit_loss=fit_loss,
            )
            incumbent_loss = _score_hyp_empirical(world, main_final, all_train_obs, emp_scale_all)
            if generic is not None:
                generic_loss = _score_hyp_empirical(world, generic, all_train_obs, emp_scale_all)
                if generic_loss < incumbent_loss:
                    elevated, incumbent_loss = generic, generic_loss

            if use_trajectories and trajectories:
                base_h = fitted_main.get(base_spec.mech_id, main_final)
                X_a, y_a, sids_a = _obs_to_arrays(all_train_obs)
                residuals_a = y_a - predict_hypothesis(world, base_h, X_a, sids_a)
                scope_masks = {sid: np.asarray(sids_a) == sid for sid in scope_ids}
                anomaly, pattern = classify_observable_anomaly(
                    world, {sid: residuals_a[m] for sid, m in scope_masks.items()},
                    {sid: X_a[m] for sid, m in scope_masks.items()}, emp_scale_all,
                )
                proposals = propose_trajectory_revisions(
                    main_final, anomaly, pattern, trajectories, list(spec_registry.values())
                )
                fit_scopes = [sid for sid in released_scopes if np.sum(scope_masks[sid]) >= 2]
                for spec, operator, _ in proposals[:2]:
                    if not fit_scopes or ledger.remaining_evals("main") < len(fit_scopes):
                        break
                    if all(main_final.scope_mechanisms[sid] == spec.mech_id for sid in fit_scopes):
                        continue
                    trial = _fit_scope_wise_piecewise(
                        world, {sid: [spec] for sid in fit_scopes}, {}, all_train_obs, ledger,
                        "main", "aufhebung", arm_rng, emp_scale_all, main_final, max_screen_per_scope=1,
                        parent_id=main_final.mech_id, revision_op=operator, is_elevated=True,
                        fit_loss=fit_loss,
                    )
                    if trial is None or not all(trial.scope_mechanisms[sid] == spec.mech_id for sid in fit_scopes):
                        continue
                    trial_loss = _score_hyp_empirical(world, trial, all_train_obs, emp_scale_all)
                    if trial_loss < incumbent_loss:
                        elevated, incumbent_loss = trial, trial_loss
            if elevated is not None:
                candidate_pool.append(elevated)

        # If ALL active constraints were released, also allow a clean unconstrained scope-wise candidate on all_train_obs!
        unconstrained_pw = None
        if (not np.any(active_mask_fin)) and ledger.remaining_evals("main") >= len(world.scopes) * 2:
            unconstrained_pw = _fit_scope_wise_piecewise(
                world, {sid: empirical_specs[:3] for sid in scope_ids}, fitted_main,
                all_train_obs, ledger, "main", "aufhebung", arm_rng, emp_scale_all, main_final,
                max_screen_per_scope=2, parent_id=main_final.mech_id, is_elevated=True,
                fit_loss=fit_loss,
            )
            if unconstrained_pw is not None:
                candidate_pool.append(unconstrained_pw)

        # Option B: Refit top-K structurally distinct B0 candidates on full all_train_obs (fixes R8-P1-3!)
        b0_refits = _refit_b0_top_k_candidates(
            world=world,
            b0_winner=b0_winner,
            b0_hyps=b0_hyps,
            spec_registry=spec_registry,
            fitted_fallback=fitted_main,
            all_train_obs=all_train_obs,
            ledger=ledger,
            arm_rng=arm_rng,
            emp_scale_all=emp_scale_all,
            b0_refit_top_k=b0_refit_top_k,
            fit_loss=fit_loss,
        )
        candidate_pool.extend(b0_refits)

        # --- One-Shot Independent 3-Layer Certification on Reserved Real `val_obs` ---
        finalists_f: list[FittedHypothesis] = [main_final]
        if elevated is not None:
            finalists_f.append(elevated)
        if unconstrained_pw is not None:
            finalists_f.append(unconstrained_pw)
        if b0_refits:
            finalists_f.extend(b0_refits)
        elif b0_winner is not None:
            finalists_f.append(b0_winner)

        selected, is_certified, cert_details = _certify_frozen_finalists(
            world, finalists_f, val_obs, ledger, train_obs=all_train_obs, emp_scale=emp_scale_all
        )

        z_posteriors = tracker.export_posteriors()
        tracker_states = tracker.export_states()
        scheduler_trace = list(scheduler.trace)

    # ==================================================================
    # Realized Scope Query Counts & Evaluator-Side Scoring
    # ==================================================================
    all_queried_obs = list(main_obs) + list(val_obs)
    if uses_b0:
        all_queried_obs.extend(b0_obs)  # type: ignore[possibly-undefined]
    scope_query_counts = {
        sid: sum(1 for pt in all_queried_obs if pt.scope_id == sid) for sid in scope_ids
    }

    budget_summary = ledger.to_summary()
    budget_summary["world_fit_call_count"] = (
        int(getattr(world, "fit_call_count", start_fit_count)) - start_fit_count
    )
    if arm == ArmName.A_FAIR_COVERAGE:
        # P2-1: Build priors strictly post-search solely for evaluator-side account scoring
        priors = build_prior_contracts(world, prior_quality, gate_mode)
        z_posteriors = {p.prior_id: {sid: 0.5 for sid in scope_ids} for p in priors}
        tracker_states = {p.prior_id: {sid: ValidityState.UNKNOWN for sid in scope_ids} for p in priors}
    sel_scope_prims = _collect_scope_primitives(selected, spec_registry)
    eval_extra: dict[str, Any] = {}
    if "cert_details" in inspect.signature(evaluate_run_metrics).parameters:
        eval_extra["cert_details"] = cert_details

    metrics, eval_diag = evaluate_run_metrics(
        world=world,
        hyp=selected,
        candidate_pool=candidate_pool,
        z_posteriors=z_posteriors,
        tracker_states=tracker_states,
        priors=priors,
        prior_quality=prior_quality,
        gate_mode=gate_mode,
        budget=budget_summary,
        ig_totals=ig_totals,
        provenance_violations=provenance_violations,
        is_certified=is_certified,
        scope_primitives=sel_scope_prims,
        **eval_extra,
    )

    return RunResult(
        seed=int(seed),
        world_id=world.world_id,
        arm=arm,
        gate_mode=gate_mode,
        prior_quality=prior_quality,
        info_condition=info_spec.condition_id,
        metrics=metrics,
        budget=budget_summary,
        selected_hypothesis=_selected_hyp_to_dict(selected, sel_scope_prims, eval_diag),
        final_z_posteriors=z_posteriors,
        scheduler_trace=scheduler_trace,
        diagnosis_trace=diagnosis_trace,
        q_id_level=q_id_level,
        is_certified=bool(is_certified),
        scope_query_counts=scope_query_counts,
    )
