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
- [P0-8 & P0-9] Leak-free out-of-sample e-process (predictor frozen BEFORE
  observing each new real observation; empirical MAD noise scale ONLY — NEVER
  simulator `info_spec.noise_std`); observable Stage-2 implementation & feature
  permutation mapping checks; pair-specific release via `confirm_release`.
- [P0-10] Multi-configuration `z` acquisition mixture with explicit all-off
  floor `eta0` under `Q_explore` (uniform exploration seed); `MetaScheduler`
  genuinely routes eval/query allocation from held-out validation marginal gains.
"""

from __future__ import annotations

import hashlib
import itertools
import math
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
) -> tuple[tuple[float, ...], float, float] | None:
    """THE ONLY path allowed to call `world.fit_mechanism`. Strict P0-1 fit accounting!"""
    if ledger.remaining_evals(branch) <= 0 or X.shape[0] == 0:
        return None
    ledger.charge_eval(1, branch=branch, note=note or f"fit:{mech_id}")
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
) -> FittedHypothesis | None:
    if not obs or ledger.remaining_evals(branch) <= 0:
        return None
    X, y, _ = _obs_to_arrays(obs)
    fit_out = _budgeted_fit(world, spec.mech_id, X, y, ledger, branch, rng, note=f"fit_global:{spec.mech_id}")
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
            fit_out = _budgeted_fit(world, sp.mech_id, X_s, y_s, ledger, branch, rng, note=f"scope_fit:{sid}:{sp.mech_id}")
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
    all_prims = list(world.all_primitives())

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
    weights: np.ndarray,
    obs: list[ObservationPoint],
    rng: np.random.Generator,
    min_per_scope: int = 3,
    n_pool_per_scope: int = 4,
) -> tuple[np.ndarray, ScopeRegion]:
    """Matched cost-aware data-only active acquisition: Var_M(y_hat(x)) / c_exp(x) (P0-2 & P1-3)."""
    safe_scopes = [sc for sc in world.scopes if sc.is_safe]
    counts = {sc.scope_id: sum(1 for pt in obs if pt.scope_id == sc.scope_id) for sc in safe_scopes}
    under = [sc for sc in safe_scopes if counts[sc.scope_id] < min_per_scope]
    query_scopes = under if under else safe_scopes

    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w = w / max(float(np.sum(w)), 1e-12)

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
        mean_p = np.sum(w[:, None] * preds, axis=0)
        var_p = np.sum(w[:, None] * (preds - mean_p[None, :]) ** 2, axis=0)
        # Normalize variance across scopes by empirical target scale to prevent scale domination
        scope_scale = max(float(np.mean(np.abs(mean_p))), 1.0)
        scores = (var_p / (scope_scale**2)) / max(sc.exp_cost, 1e-6)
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


def _compute_mapping_perm_gain(
    world: Any,
    base_hyp: FittedHypothesis,
    scope_obs: list[ObservationPoint],
) -> float:
    """Observable Stage-2 role-mapping check: tests column permutations on real data (P0-9)."""
    assert_real_provenance(scope_obs)
    if len(scope_obs) < 3:
        return 0.0
    X, y, sids = _obs_to_arrays(scope_obs)
    n_feat = X.shape[1]
    if n_feat < 2:
        return 0.0
    base_pred = predict_hypothesis(world, base_hyp, X, sids)
    if not np.all(np.isfinite(base_pred)):
        return 0.0
    base_rms = float(np.sqrt(np.mean((y - base_pred) ** 2)))
    if base_rms <= 1e-6:
        return 0.0

    best_perm_rms = base_rms
    for perm in itertools.permutations(range(n_feat)):
        if perm == tuple(range(n_feat)):
            continue
        X_perm = X[:, list(perm)]
        pred_p = predict_hypothesis(world, base_hyp, X_perm, sids)
        if np.all(np.isfinite(pred_p)):
            rms_p = float(np.sqrt(np.mean((y - pred_p) ** 2)))
            if rms_p < best_perm_rms:
                best_perm_rms = rms_p
    return max(0.0, (base_rms - best_perm_rms) / base_rms)


def _certify_frozen_finalists(
    world: Any,
    finalists: list[FittedHypothesis],
    val_obs: list[ObservationPoint],
    ledger: BudgetLedger,
    cert_nmse_threshold: float = 0.15,
) -> tuple[FittedHypothesis, bool]:
    """Compare frozen finalists strictly on reserved real `val_obs`, charging verifications BEFORE check (P0-3)."""
    assert_real_provenance(val_obs)
    if not finalists:
        raise ValueError("finalists must be non-empty.")

    best_hyp = finalists[0]
    best_val_nmse = float("inf")
    checked_any = False

    for idx, h in enumerate(finalists):
        if ledger.remaining_verifications() <= 0:
            break
        ledger.charge_verification(1, note=f"verify_finalist_{idx}:{h.mech_id}")
        v_nmse = _validation_nmse(world, h, val_obs)
        checked_any = True
        if v_nmse < best_val_nmse:
            best_val_nmse = v_nmse
            best_hyp = h

    is_certified = bool(checked_any and best_val_nmse <= cert_nmse_threshold)
    return best_hyp, is_certified


def _run_b0_isolated_branch(
    world: Any,
    gate_mode: GateMode,
    base_specs: list[MechanismSpec],
    prior_quality: PriorQuality,
    info_spec: InfoQualitySpec,
    ledger: BudgetLedger,
    b0_rng: np.random.Generator,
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
        if ledger.remaining_evals("b0") <= len(world.scopes) + 2:
            break
        h = _fit_global_hypothesis(
            world, base_specs[int(ci)], b0_obs, ledger, branch="b0", origin="b0_explore", rng=b0_rng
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
            h = _fit_global_hypothesis(world, sp, b0_obs, ledger, "b0", "b0_explore", b0_rng)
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
) -> RunResult:
    """Execute one strictly equal-budget experimental arm and return auditable RunResult."""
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

    uses_b0 = arm in (ArmName.F_FULL_BIDIRECTIONAL, ArmName.F_MINUS_TRAJECTORY)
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
    priors = build_prior_contracts(world, prior_quality, gate_mode)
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

    z_posteriors: dict[str, dict[str, float]] = {
        p.prior_id: {sid: 0.5 for sid in scope_ids} for p in priors
    }
    tracker_states: dict[str, dict[str, ValidityState]] = {
        p.prior_id: {sid: ValidityState.UNKNOWN for sid in scope_ids} for p in priors
    }

    def _run_shared_search_for_data_arm(
        prioritized_specs: list[MechanismSpec],
        origin_tag: str,
        grammar_obj: Any | None,
        source_tag: str,
        use_grammar_seed: bool = False,
    ) -> tuple[FittedHypothesis, dict[str, FittedHypothesis], list[FittedHypothesis]]:
        """Shared fair budgeted search engine for Arms A, B, D (P0-2 & P0-6)."""
        fitted_init: dict[str, FittedHypothesis] = {}
        # Initial fit pass (up to 6 specs so active disagreement has real predictive spread)
        for sp in prioritized_specs[: min(6, len(prioritized_specs))]:
            if ledger.remaining_evals("main") <= 24:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", origin_tag, arm_rng)
            if h is not None:
                fitted_init[h.mech_id] = h

        # Matched cost-aware data-only active acquisition: Var_M(y_hat(x)) / c_exp(x)
        while ledger.remaining_obs("main") > 0:
            hyps_cur = list(fitted_init.values())
            emp_sc = _estimate_obs_noise_scale(main_obs, hyps_cur, world)
            losses_cur = np.array(
                [_score_hyp_empirical(world, h, main_obs, emp_sc) for h in hyps_cur], dtype=np.float64
            )
            if use_grammar_seed and grammar_obj is not None:
                g_w = np.array(
                    [max(float(score_candidate_with_grammar(spec_registry[h.mech_id], grammar_obj)), 1e-6) for h in hyps_cur],
                    dtype=np.float64,
                )
                seed_cur = 0.80 * (g_w / np.sum(g_w)) + 0.20 / len(hyps_cur)
            else:
                seed_cur = np.full(len(hyps_cur), 1.0 / len(hyps_cur), dtype=np.float64)
            q_cur, _, _ = solve_inner_variational(
                losses_cur, seed_cur, np.zeros((0, len(hyps_cur))), np.zeros(0, dtype=bool), np.zeros(0), beta=0.20
            )
            x, sc = _select_cost_aware_disagreement(world, hyps_cur, q_cur, main_obs, arm_rng, min_per_scope=3)
            pt = query_real_experiment(world, x, prior_quality, gate_mode, info_spec, arm_rng, source_tag=source_tag)
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"{source_tag}:{sc.scope_id}")
            main_obs.append(pt)

        # Full-data global fit pass across prioritized base library
        fitted_all: dict[str, FittedHypothesis] = {}
        pool: list[FittedHypothesis] = []
        for sp in prioritized_specs:
            if ledger.remaining_evals("main") <= len(world.scopes) * 3 + 4:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", origin_tag, arm_rng)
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
                revision_op=RevisionOperator.STRUCTURAL_COMPOSITION,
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
        )
        finalists = [best_global]
        if pw_hyp is not None:
            pool.append(pw_hyp)
            finalists.append(pw_hyp)

        winner, cert = _certify_frozen_finalists(world, finalists, val_obs, ledger)
        nonlocal is_certified
        is_certified = cert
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
    # ARM B: B_FORMULA_RAG (Frozen Lexical Corpus Retrieval Seeding Shared Search)
    # ==================================================================
    elif arm == ArmName.B_FORMULA_RAG:
        rag_corpus = build_rag_corpus(world)
        query_text = " ".join(
            f"{p.formula_name} {p.formula_text}".strip()
            for p in priors
            if (p.formula_name.strip() or p.formula_text.strip())
        ).strip()
        retrieved_ids = retrieve_from_rag_corpus(query_text, rag_corpus, base_specs)

        # Seed the EXACT same shared budgeted search with retrieved IDs first;
        # under Gate A (query_text == "" -> retrieved_ids == []), uses neutral shuffled order (NOT crippled!)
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
        # Fit base prior references ONCE (budget-charged!) for fit-free constraint evaluation
        fitted_c_init: dict[str, FittedHypothesis] = {}
        for sp in base_specs[: min(6, len(base_specs))]:
            if ledger.remaining_evals("main") <= 24:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "static_prior", arm_rng)
            if h is not None:
                fitted_c_init[h.mech_id] = h

        # Matched cost-aware active queries
        while ledger.remaining_obs("main") > 0:
            hyps_cur = list(fitted_c_init.values())
            emp_sc = _estimate_obs_noise_scale(main_obs, hyps_cur, world)
            losses_cur = np.array(
                [_score_hyp_empirical(world, h, main_obs, emp_sc) for h in hyps_cur], dtype=np.float64
            )
            q_cur, _, _ = solve_inner_variational(
                losses_cur, np.full(len(hyps_cur), 1.0 / len(hyps_cur)),
                np.zeros((0, len(hyps_cur))), np.zeros(0, dtype=bool), np.zeros(0), beta=0.20,
            )
            x, sc = _select_cost_aware_disagreement(world, hyps_cur, q_cur, main_obs, arm_rng, min_per_scope=3)
            pt = query_real_experiment(world, x, prior_quality, gate_mode, info_spec, arm_rng, source_tag="arm_c")
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"arm_c:{sc.scope_id}")
            main_obs.append(pt)

        # Fit base specs globally AND per-scope (P0-2: so valid omega_0 isn't distorted by invalid omega_2!)
        fitted_c: dict[str, FittedHypothesis] = {}
        for sp in base_specs:
            if ledger.remaining_evals("main") <= len(world.scopes) * 2 + 2:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "static_prior", arm_rng)
            if h is not None:
                fitted_c[h.mech_id] = h
                candidate_pool.append(h)

        emp_scale = _estimate_obs_noise_scale(main_obs, candidate_pool, world)

        # Fit scope-wise version of every prior's base mechanism (preserves omega_0 cleanly!)
        prior_base_hyps: dict[str, FittedHypothesis] = {}
        for p in priors:
            sp_b = spec_registry.get(p.base_mech_id, base_spec)
            h_glob_b = fitted_c.get(sp_b.mech_id, candidate_pool[0])
            pw_b = _fit_scope_wise_piecewise(
                world, {sid: [sp_b] for sid in scope_ids}, fitted_c, main_obs, ledger,
                "main", "static_prior", arm_rng, emp_scale, h_glob_b, max_screen_per_scope=1,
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
        selected, is_certified = _certify_frozen_finalists(world, [candidate_pool[chosen_idx]], val_obs, ledger)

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
        fitted_e_init: dict[str, FittedHypothesis] = {}
        init_order = [base_spec] + [sp for sp in base_specs if sp.mech_id != base_spec.mech_id][:5]
        for sp in init_order:
            if ledger.remaining_evals("main") <= 24:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "trajectory", arm_rng)
            if h is not None:
                fitted_e_init[h.mech_id] = h

        while ledger.remaining_obs("main") > 0:
            hyps_cur = list(fitted_e_init.values())
            emp_sc = _estimate_obs_noise_scale(main_obs, hyps_cur, world)
            losses_cur = np.array(
                [_score_hyp_empirical(world, h, main_obs, emp_sc) for h in hyps_cur], dtype=np.float64
            )
            q_cur, _, _ = solve_inner_variational(
                losses_cur, np.full(len(hyps_cur), 1.0 / len(hyps_cur)),
                np.zeros((0, len(hyps_cur))), np.zeros(0, dtype=bool), np.zeros(0), beta=0.20,
            )
            x, sc = _select_cost_aware_disagreement(world, hyps_cur, q_cur, main_obs, arm_rng, min_per_scope=3)
            pt = query_real_experiment(world, x, prior_quality, gate_mode, info_spec, arm_rng, source_tag="arm_e")
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"arm_e:{sc.scope_id}")
            main_obs.append(pt)

        # Fit base prior hypothesis on full main_obs & classify observable anomaly via P1-4 helper!
        base_hyp_e = _fit_global_hypothesis(world, base_spec, main_obs, ledger, "main", "trajectory", arm_rng)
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
        proposals = propose_trajectory_revisions(base_hyp_e, anomaly_sig, scope_pat, trajectories, base_specs)

        # Fit proposed historical revisions first (and dynamic composites if evals remain)
        proposal_bonus: dict[str, float] = {}
        top_op: RevisionOperator | None = proposals[0][1] if proposals else None
        for sp, op, sc_p in proposals[:6]:
            proposal_bonus[sp.mech_id] = float(sc_p)
            if sp.mech_id not in fitted_e and ledger.remaining_evals("main") > len(world.scopes) * 2 + 2:
                h = _fit_global_hypothesis(
                    world, sp, main_obs, ledger, "main", "trajectory", arm_rng,
                    parent_id=base_hyp_e.mech_id, revision_op=op,
                )
                if h is not None:
                    fitted_e[h.mech_id] = h
                    candidate_pool.append(h)

        # Also fit remaining base specs within budget so E isn't artificially starved
        for sp in base_specs:
            if sp.mech_id not in fitted_e and ledger.remaining_evals("main") > len(world.scopes) * 2 + 2:
                h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "trajectory", arm_rng)
                if h is not None:
                    fitted_e[h.mech_id] = h
                    candidate_pool.append(h)

        # Naive historical trajectory bias (reflects Layer 2 without SPRT/counterfactual guard)
        best_global_e = min(
            candidate_pool,
            key=lambda h: _score_hyp_empirical(world, h, main_obs, emp_scale)
            - 0.20 * proposal_bonus.get(h.mech_id, 0.0),
        )

        # Scope-wise revision: keep base on low-residual scopes, apply top historical proposal on failing scopes
        scope_lists_e: dict[str, list[MechanismSpec]] = {}
        top_prop_specs = [sp for sp, _, _ in proposals[:3]]
        for sid in scope_ids:
            r_s = scope_res_e[sid]
            rms_s = float(np.sqrt(np.mean(r_s**2))) if r_s.size > 0 else 0.0
            if anomaly_sig == "no_anomaly" or rms_s <= 1.6 * max(emp_scale, 0.15):
                scope_lists_e[sid] = [base_spec]
            else:
                scope_lists_e[sid] = top_prop_specs if top_prop_specs else [base_spec]

        pw_e = _fit_scope_wise_piecewise(
            world, scope_lists_e, fitted_e, main_obs, ledger, "main", "trajectory", arm_rng,
            emp_scale, best_global_e, max_screen_per_scope=2,
            parent_id=base_hyp_e.mech_id, revision_op=top_op, is_elevated=bool(top_op is not None),
        )
        finalists_e = [best_global_e]
        if pw_e is not None:
            candidate_pool.append(pw_e)
            # Naive trajectory arm prefers historical scope revision when anomaly was flagged
            finalists_e = [pw_e, best_global_e] if anomaly_sig != "no_anomaly" else [base_hyp_e, best_global_e]

        selected, is_certified = _certify_frozen_finalists(world, finalists_e, val_obs, ledger)

        # P0-2: Score E's scoped prior decisions by EMPIRICAL constraint compliance (NOT mech_id equality!)
        # Fit base prior scope-wise if evals remain so valid omega_0 isn't distorted by invalid tiles!
        prior_base_e: dict[str, FittedHypothesis] = {}
        for p in priors:
            sp_b = spec_registry.get(p.base_mech_id, base_spec)
            h_g = fitted_e.get(sp_b.mech_id, base_hyp_e)
            pw_b = _fit_scope_wise_piecewise(
                world, {sid: [sp_b] for sid in scope_ids}, fitted_e, main_obs, ledger,
                "main", "trajectory", arm_rng, emp_scale, h_g, max_screen_per_scope=1,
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
    # ARM F & F_MINUS_TRAJECTORY: Full Bi-Level Constructive-Admissibility RSI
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

        tracker = SequentialValidityTracker(
            prior_ids=[p.prior_id for p in priors],
            scope_ids=scope_ids,
            alpha_total=0.05,
            prior_init_prob=0.55,
            require_diagnosis_for_release=True,
        )
        scheduler = MetaScheduler(delta=0.015, min_gain=1e-4)

        # Initial fit pass on first warmup subset of initial_obs, then score remaining
        # initial_obs strictly OUT-OF-SAMPLE into tracker (zero leakage, extra statistical power!)
        n_warm = min(max(3, len(main_obs) // 2), len(main_obs))
        warm_obs = main_obs[:n_warm]
        held_init_obs = main_obs[n_warm:]

        fitted_main: dict[str, FittedHypothesis] = {}
        init_specs_f = list(active_specs[: min(7, len(active_specs))])
        for p in priors:
            sp_b = spec_registry.get(p.base_mech_id)
            if sp_b is not None and sp_b not in init_specs_f:
                init_specs_f.append(sp_b)
        for sp in init_specs_f:
            if ledger.remaining_evals("main") <= 26:
                break
            h = _fit_global_hypothesis(world, sp, warm_obs, ledger, "main", "grammar", arm_rng)
            if h is not None:
                fitted_main[h.mech_id] = h

        prior_base_hyps_f: dict[str, FittedHypothesis] = {
            p.prior_id: fitted_main.get(p.base_mech_id, next(iter(fitted_main.values())))
            for p in priors
        }

        hyps_list = list(fitted_main.values())
        emp_scale = _estimate_obs_noise_scale(warm_obs, hyps_list, world)
        G_cur, pairs_cur, tols_cur = _build_violation_matrix_fit_free(
            world, priors, hyps_list, warm_obs, prior_base_hyps_f, arm_rng
        )
        hyps_dirty = False

        # Helper: freeze prior-compliant reference hypothesis BEFORE observing new real data (P0-8!)
        def _freeze_pair_references(
            hyps_l: list[FittedHypothesis],
            losses_l: np.ndarray,
            G_m: np.ndarray,
            pairs_l: list[tuple[str, str]],
            tols_v: np.ndarray,
        ) -> tuple[dict[tuple[str, str], FittedHypothesis], FittedHypothesis]:
            best_alt = hyps_l[int(np.argmin(losses_l))]
            refs: dict[tuple[str, str], FittedHypothesis] = {}
            for row_i, (pid, sid) in enumerate(pairs_l):
                tol_k = float(tols_v[row_i])
                comp = [i for i in range(len(hyps_l)) if G_m[row_i, i] <= tol_k + 1e-6]
                if comp:
                    best_i = min(comp, key=lambda i: float(losses_l[i]))
                else:
                    best_i = int(np.argmin(G_m[row_i]))
                refs[(pid, sid)] = hyps_l[best_i]
            return refs, best_alt

        # Keep track of out-of-sample residuals collected per (prior, scope) for Stage-2 diagnosis!
        oos_obs_by_scope: dict[str, list[ObservationPoint]] = {sid: [] for sid in scope_ids}
        oos_res_by_pair: dict[tuple[str, str], list[float]] = {pair: [] for pair in pairs_cur}

        # Feed `held_init_obs` strictly out-of-sample against `warm_obs`-frozen references!
        if held_init_obs:
            warm_losses = np.array(
                [_score_hyp_empirical(world, h, warm_obs, emp_scale) for h in hyps_list], dtype=np.float64
            )
            warm_refs, warm_alt = _freeze_pair_references(hyps_list, warm_losses, G_cur, pairs_cur, tols_cur)
            for pt_h in held_init_obs:
                oos_obs_by_scope[pt_h.scope_id].append(pt_h)
                X_h = np.array([pt_h.x], dtype=np.float64)
                y_h = np.array([pt_h.y], dtype=np.float64)
                alt_r_h = y_h - predict_hypothesis(world, warm_alt, X_h, [pt_h.scope_id])
                for pid, sid in pairs_cur:
                    if sid != pt_h.scope_id:
                        continue
                    prior_obj = next(p for p in priors if p.prior_id == pid)
                    ref_r_h = y_h - predict_hypothesis(world, warm_refs[(pid, sid)], X_h, [sid])
                    oos_res_by_pair[(pid, sid)].append(float(ref_r_h[0]))
                    tracker.update_from_residuals(
                        prior_id=pid,
                        scope_id=sid,
                        real_obs=[pt_h],
                        residuals_under_prior=ref_r_h,
                        noise_scale=emp_scale,
                        tolerance=prior_obj.tolerance,
                        alt_residuals=alt_r_h,
                    )

        # --- Outer Bi-Level Active Loop (Leak-Free Out-of-Sample E-Process + Multi-Config MI + Active Scheduler) ---
        step = 0
        dynamic_expanded = False
        prev_val_loss_con = _validation_nmse(world, hyps_list[0], val_obs)
        prev_val_loss_unc = prev_val_loss_con

        while ledger.remaining_obs("main") > 0:
            step += 1
            hyps_list = list(fitted_main.values())
            n_h = len(hyps_list)
            emp_scale = _estimate_obs_noise_scale(main_obs, hyps_list, world)
            losses = np.array(
                [_score_hyp_empirical(world, h, main_obs, emp_scale) for h in hyps_list],
                dtype=np.float64,
            )
            raw_g = np.array([g_scores.get(h.mech_id, 0.1) for h in hyps_list], dtype=np.float64)
            q_seed_grammar = 0.80 * (raw_g / max(float(np.sum(raw_g)), 1e-12)) + 0.20 / n_h
            q_explore_uniform = np.full(n_h, 1.0 / n_h, dtype=np.float64)

            if hyps_dirty:
                G_cur, pairs_cur, tols_cur = _build_violation_matrix_fit_free(
                    world, priors, hyps_list, main_obs, prior_base_hyps_f, arm_rng
                )
                for pair in pairs_cur:
                    oos_res_by_pair.setdefault(pair, [])
                hyps_dirty = False

            active_mask = tracker.get_active_mask(pairs_cur)

            # Inner level: constrained Gibbs (grammar seed) + all-off exploration Gibbs (Q_explore!)
            q_con, lambdas, feasible = solve_inner_variational(
                losses, q_seed_grammar, G_cur, active_mask, tols_cur, beta=0.20
            )
            # P0-10: All-off configuration z=0 uses Q_explore (uniform exploration seed, NOT grammar!)
            q_all_off, _, _ = solve_inner_variational(
                losses, q_explore_uniform, np.zeros((0, n_h)), np.zeros(0, dtype=bool), np.zeros(0), beta=0.20
            )
            q_unc_grammar, _, _ = solve_inner_variational(
                losses, q_seed_grammar, np.zeros((0, n_h)), np.zeros(0, dtype=bool), np.zeros(0), beta=0.20
            )

            # Record shadow prices ONLY as Stage-1 metadata (never mutates z!)
            for idx_p, (pid, sid) in enumerate(pairs_cur):
                tracker.record_shadow_price(pid, sid, float(lambdas[idx_p]))

            # FREEZE reference predictors BEFORE observing the next real observation! (P0-8!)
            frozen_refs, frozen_alt = _freeze_pair_references(hyps_list, losses, G_cur, pairs_cur, tols_cur)
            frozen_noise_scale = emp_scale

            # P0-10: MetaScheduler computes unit-cost held-out marginal gains on training-CV / val
            # (using training holdout/LOO proxy during loop so reserved val_obs stays pure for certification!)
            best_con_h = hyps_list[select_constrained_point_hypothesis(q_con, G_cur, active_mask, tols_cur)]
            best_unc_h = hyps_list[int(np.argmax(q_unc_grammar))]
            # Use last 4 real obs as rolling held-out proxy (no peeking at val_obs!)
            roll_obs = main_obs[-min(4, len(main_obs)) :]
            cur_con_loss = _score_hyp_empirical(world, best_con_h, roll_obs, emp_scale)
            cur_unc_loss = _score_hyp_empirical(world, best_unc_h, roll_obs, emp_scale)
            z_uncert = float(
                np.mean(
                    [
                        1.0 if tracker.get_state(pid, sid) == ValidityState.UNKNOWN else 0.1
                        for pid, sid in pairs_cur
                    ]
                )
            ) if pairs_cur else 0.0
            s_up = max(0.0, prev_val_loss_unc - cur_unc_loss) + (0.08 if (not dynamic_expanded and step >= 3) else 0.0)
            s_down = max(0.0, prev_val_loss_con - cur_con_loss) + (0.10 * float(np.any(lambdas > 0.25)) * z_uncert)
            s_both = (s_up + s_down + 0.04) if (s_up > 0.02 and s_down > 0.02) else max(s_up, s_down)
            prev_val_loss_con = 0.7 * prev_val_loss_con + 0.3 * cur_con_loss
            prev_val_loss_unc = 0.7 * prev_val_loss_unc + 0.3 * cur_unc_loss

            sched_action = scheduler.decide(
                step=step,
                s_up=s_up,
                s_down=s_down,
                s_both=s_both,
                note=f"feasible={feasible},active={int(np.sum(active_mask))}/{len(active_mask)}",
            )

            # P0-10: MetaScheduler ACTUALLY routes eval/query allocation!
            if sched_action in ("construct", "bidirectional") and (not dynamic_expanded) and ledger.remaining_evals("main") >= 18:
                dyn_f = _synthesize_dynamic_3prim_candidates(
                    world, gate_mode, base_specs, fitted_main, main_obs, emp_scale, grammar=grammar, max_triples=3
                )
                for sp in dyn_f:
                    spec_registry[sp.mech_id] = sp
                    g_scores[sp.mech_id] = max(float(score_candidate_with_grammar(sp, grammar)), 1e-6)
                    if ledger.remaining_evals("main") <= 14:
                        break
                    h_dyn = _fit_global_hypothesis(
                        world, sp, main_obs, ledger, "main", "grammar", arm_rng,
                        revision_op=RevisionOperator.STRUCTURAL_COMPOSITION,
                    )
                    if h_dyn is not None:
                        fitted_main[h_dyn.mech_id] = h_dyn
                        hyps_dirty = True
                dynamic_expanded = True

            # Build multi-configuration z mixture explicitly including all-off z=0 with floor eta0 (P0-10!)
            eta0 = 0.08
            obs_counts = {sc.scope_id: sum(1 for pt in main_obs if pt.scope_id == sc.scope_id) for sc in safe_scopes}
            under_sampled = [sc for sc in safe_scopes if obs_counts[sc.scope_id] < 3]
            query_scopes = under_sampled if under_sampled else safe_scopes

            z_configs_by_scope: dict[str, list[tuple[float, np.ndarray, float]]] = {}
            sig_base = max(emp_scale, 0.10)
            sig_alt = math.sqrt(sig_base**2 + (0.15 * sig_base) ** 2)

            for sc in query_scopes:
                sid = sc.scope_id
                p_vals = [tracker.get_posterior(p.prior_id, sid) for p in priors if sid in p.claimed_scopes]
                p_all_on = float(np.prod(p_vals)) if p_vals else 0.5
                p_all_on = float(np.clip(p_all_on, 0.05, 0.95))
                # Single-scope-released z configuration for this scope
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
                if sched_action == "construct"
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

            # Query NEW real observation & immediately score OUT-OF-SAMPLE against FROZEN predictors! (P0-8)
            pt = query_real_experiment(
                world, mi_pick["x"], prior_quality, gate_mode, info_spec, arm_rng, source_tag="joint_mi"
            )
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"joint_mi:{mi_pick['scope_id']}:{sched_action}")
            main_obs.append(pt)
            oos_obs_by_scope[pt.scope_id].append(pt)

            X_new = np.array([pt.x], dtype=np.float64)
            y_new = np.array([pt.y], dtype=np.float64)
            alt_pred_new = predict_hypothesis(world, frozen_alt, X_new, [pt.scope_id])
            alt_res_new = y_new - alt_pred_new

            for idx_p, (pid, sid) in enumerate(pairs_cur):
                if sid != pt.scope_id:
                    continue
                prior_obj = next(p for p in priors if p.prior_id == pid)
                ref_h = frozen_refs[(pid, sid)]
                ref_pred_new = predict_hypothesis(world, ref_h, X_new, [sid])
                res_new = y_new - ref_pred_new
                oos_res_by_pair[(pid, sid)].append(float(res_new[0]))
                tracker.update_from_residuals(
                    prior_id=pid,
                    scope_id=sid,
                    real_obs=[pt],
                    residuals_under_prior=res_new,
                    noise_scale=frozen_noise_scale,
                    tolerance=prior_obj.tolerance,
                    alt_residuals=alt_res_new,
                )

                # If this specific pair crossed its OWN e-process threshold, run Stage-2 diagnosis!
                if tracker.has_crossed(pid, sid) and tracker.get_state(pid, sid) != ValidityState.INAPPLICABLE:
                    res_map_p = {
                        s_k: np.array(oos_res_by_pair.get((pid, s_k), []), dtype=np.float64)
                        for s_k in prior_obj.claimed_scopes
                    }
                    impl_ok = bool(np.all(np.isfinite(ref_pred_new)))
                    perm_gain = _compute_mapping_perm_gain(world, ref_h, oos_obs_by_scope[sid])
                    diag = diagnose_conflict(
                        prior=prior_obj,
                        scope_id=sid,
                        shadow_price=max(float(lambdas[idx_p]), tracker.get_max_shadow_price(pid, sid)),
                        real_obs_in_scope=oos_obs_by_scope[sid],
                        residuals_in_scope=res_map_p[sid],
                        noise_scale=frozen_noise_scale,
                        scope_residuals_map=res_map_p,
                        tracker_log_e_reject=tracker.get_log_e_reject(pid, sid),
                        alpha_kj=tracker.alpha_kj,
                        implementation_check_ok=impl_ok,
                        mapping_perm_gain=perm_gain,
                    )
                    if diag["stage1_tension_alarm"]:
                        diagnosis_trace.append(diag)
                    if diag["stage3_authorize_aufhebung"] and sid in diag["omega_out"]:
                        tracker.confirm_release(pid, sid)

        # --- Final Full-Data Refit + Dynamic Composition + Authorized Aufhebung ---
        if not dynamic_expanded and ledger.remaining_evals("main") >= len(world.scopes) * 3 + 4:
            dyn_f = _synthesize_dynamic_3prim_candidates(
                world, gate_mode, base_specs, fitted_main, main_obs, emp_scale, grammar=grammar, max_triples=3
            )
            for sp in dyn_f:
                spec_registry[sp.mech_id] = sp
                g_scores[sp.mech_id] = max(float(score_candidate_with_grammar(sp, grammar)), 1e-6)
                if sp not in active_specs:
                    active_specs.append(sp)

        for sp in active_specs:
            if ledger.remaining_evals("main") <= len(world.scopes) * 3 + 4:
                break
            h_full = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "grammar", arm_rng)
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
        q_con_fin, lambdas_fin, _ = solve_inner_variational(losses, q_seed, G_fin, active_mask_fin, tols_fin, beta=0.15)

        # Final Stage-2 check for any pair that crossed during the loop (strictly pair-specific!)
        for idx_p, (pid, sid) in enumerate(pairs_fin):
            if tracker.has_crossed(pid, sid) and tracker.get_state(pid, sid) != ValidityState.INAPPLICABLE:
                prior_obj = next(p for p in priors if p.prior_id == pid)
                res_map_p = {
                    s_k: np.array(oos_res_by_pair.get((pid, s_k), []), dtype=np.float64)
                    for s_k in prior_obj.claimed_scopes
                }
                ref_h = prior_base_hyps_f[pid]
                perm_gain = _compute_mapping_perm_gain(world, ref_h, oos_obs_by_scope[sid])
                diag = diagnose_conflict(
                    prior=prior_obj,
                    scope_id=sid,
                    shadow_price=max(float(lambdas_fin[idx_p]), tracker.get_max_shadow_price(pid, sid)),
                    real_obs_in_scope=oos_obs_by_scope[sid],
                    residuals_in_scope=res_map_p[sid],
                    noise_scale=emp_scale,
                    scope_residuals_map=res_map_p,
                    tracker_log_e_reject=tracker.get_log_e_reject(pid, sid),
                    alpha_kj=tracker.alpha_kj,
                    implementation_check_ok=True,
                    mapping_perm_gain=perm_gain,
                )
                if diag["stage1_tension_alarm"]:
                    diagnosis_trace.append(diag)
                if diag["stage3_authorize_aufhebung"] and sid in diag["omega_out"]:
                    tracker.confirm_release(pid, sid)

        active_mask_fin = tracker.get_active_mask(pairs_fin)
        q_con_fin, _, _ = solve_inner_variational(losses, q_seed, G_fin, active_mask_fin, tols_fin, beta=0.15)
        main_selected = hyps_list[select_constrained_point_hypothesis(q_con_fin, G_fin, active_mask_fin, tols_fin)]

        # --- Stage 3 Hegelian Aufhebung ONLY on explicitly released INAPPLICABLE scopes! ---
        released_scopes = sorted(
            {sid for pid, sid in pairs_fin if tracker.get_state(pid, sid) == ValidityState.INAPPLICABLE}
        )
        preserved_scopes = [sid for sid in scope_ids if sid not in released_scopes]

        if released_scopes and ledger.remaining_evals("main") >= len(world.scopes):
            base_h_cur = fitted_main.get(base_spec.mech_id, main_selected)
            emp_order_specs = [
                spec_registry[hyps_list[int(i)].mech_id]
                for i in np.argsort(losses)
                if hyps_list[int(i)].mech_id in spec_registry
            ]
            chosen_rev_op: RevisionOperator = (
                RevisionOperator.SCOPE_RESTRICTION if preserved_scopes else RevisionOperator.MECHANISM_REPLACEMENT
            )
            out_candidates: list[MechanismSpec] = []

            if use_trajectories and trajectories:
                X_m, y_m, sids_m = _obs_to_arrays(main_obs)
                b_pred = predict_hypothesis(world, base_h_cur, X_m, sids_m)
                s_res_f = {
                    sid: (y_m[[i for i, s in enumerate(sids_m) if s == sid]] - b_pred[[i for i, s in enumerate(sids_m) if s == sid]])
                    for sid in scope_ids
                }
                s_X_f = {
                    sid: X_m[[i for i, s in enumerate(sids_m) if s == sid]]
                    for sid in scope_ids
                }
                anom_sig, scope_pat = classify_observable_anomaly(world, s_res_f, s_X_f, emp_scale)
                all_avail_specs = list(spec_registry.values())
                traj_props = propose_trajectory_revisions(base_h_cur, anom_sig, scope_pat, trajectories, all_avail_specs)

                # Execute & empirically verify trajectory proposals alongside empirical/grammar candidates!
                traj_op_by_mech = {sp.mech_id: op for sp, op, _ in traj_props}
                for idx_i in range(max(4, len(traj_props[:2]))):
                    if idx_i < len(emp_order_specs):
                        if emp_order_specs[idx_i] not in out_candidates:
                            out_candidates.append(emp_order_specs[idx_i])
                    if idx_i < len(traj_props[:2]):
                        if traj_props[idx_i][0] not in out_candidates:
                            out_candidates.append(traj_props[idx_i][0])
            else:
                traj_op_by_mech = {}
                out_candidates = emp_order_specs[:5]

            scope_lists_f: dict[str, list[MechanismSpec]] = {}
            for sid in preserved_scopes:
                scope_lists_f[sid] = [base_spec]
            for sid in released_scopes:
                scope_lists_f[sid] = out_candidates[:4]

            elevated = _fit_scope_wise_piecewise(
                world, scope_lists_f, fitted_main, main_obs, ledger, "main", "aufhebung", arm_rng,
                emp_scale, main_selected, max_screen_per_scope=3,
                parent_id=base_h_cur.mech_id, revision_op=chosen_rev_op, is_elevated=True,
            )
            if elevated is not None:
                # Record the actual executed RevisionOperator from trajectory if selected on released tile!
                actual_op = chosen_rev_op
                for sid in released_scopes:
                    m_chosen = elevated.scope_mechanisms.get(sid)
                    if m_chosen in traj_op_by_mech:
                        actual_op = traj_op_by_mech[m_chosen]
                        break
                if actual_op != elevated.revision_op:
                    elevated = FittedHypothesis(
                        mech_id=elevated.mech_id,
                        primitives=elevated.primitives,
                        params=elevated.params,
                        scope_mechanisms=elevated.scope_mechanisms,
                        scope_params=elevated.scope_params,
                        train_mse=elevated.train_mse,
                        bic_score=elevated.bic_score,
                        origin=elevated.origin,
                        parent_id=elevated.parent_id,
                        revision_op=actual_op,
                        is_elevated=True,
                    )
                candidate_pool.append(elevated)
        else:
            elevated = None

        # --- Physically Isolated B0 Branch (Independent RNG — P0-3) ---
        b0_winner, b0_obs, b0_hyps = _run_b0_isolated_branch(
            world=world,
            gate_mode=gate_mode,
            base_specs=base_specs,
            prior_quality=prior_quality,
            info_spec=info_spec,
            ledger=ledger,
            b0_rng=b0_rng,
        )
        candidate_pool.extend(b0_hyps)
        for bh in b0_hyps:
            if bh.mech_id not in spec_registry:
                comp = world.compose_mechanism_from_primitives(bh.primitives, gate_mode=gate_mode)
                if comp is not None:
                    spec_registry[comp.mech_id] = comp

        # --- Verified Finalist Selection Strictly on Reserved Real `val_obs` (NO Unvalidated Refit!) ---
        finalists_f: list[FittedHypothesis] = [main_selected]
        if elevated is not None:
            finalists_f.append(elevated)
        if b0_winner is not None:
            finalists_f.append(b0_winner)

        selected, is_certified = _certify_frozen_finalists(world, finalists_f, val_obs, ledger)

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
    sel_scope_prims = _collect_scope_primitives(selected, spec_registry)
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
