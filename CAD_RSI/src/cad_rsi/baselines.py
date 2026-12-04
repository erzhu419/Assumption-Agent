"""Seven Strictly Equal-Budget Experimental Arms for CAD-RSI Kill-Gate.

Strict Fairness & Anti-Cheating Guarantees:
1. All 7 arms share the EXACT same `BudgetLedger` caps (`max_obs_budget`,
   `max_candidate_evals`, `max_verification_calls`) and the EXACT same initial
   real observation set for any `(seed, world, prior_quality, gate_mode, info_spec)`.
2. For `F_FULL_BIDIRECTIONAL` and `F_MINUS_TRAJECTORY`, the physically isolated
   B0 exploration budget (`b0_reserved_obs`, `b0_reserved_evals`) is carved OUT OF
   total budget — NEVER added on top.
3. No arm EVER peeks at `ground_truth_spec`, `prior.true_valid_scopes`, or
   `prior.quality`. All fitting, validation, and model selection use ONLY real
   observations verified by `assert_real_provenance`.
4. `THEORY_SIMULATION` predictions are used ONLY inside planning/disagreement
   (active experiment selection) and NEVER enter empirical likelihood or SPRT.
"""

from __future__ import annotations

import hashlib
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
    propose_trajectory_revisions,
    score_candidate_with_grammar,
)
from cad_rsi.solver_bilevel import (
    MetaScheduler,
    SequentialValidityTracker,
    diagnose_conflict,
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
    """Smooth Huber loss (fairly shared across arms for empirical scoring)."""
    if y_true.size == 0:
        return 1e6
    r = np.abs(y_true - y_pred)
    delta = max(2.5 * float(scale), 0.1)
    quad = np.minimum(r, delta)
    lin = r - quad
    loss = float(np.mean(0.5 * quad**2 + delta * lin))
    return loss if math.isfinite(loss) else 1e6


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
    """Fit a single global mechanism across all provided real observations, charging ledger."""
    if ledger.remaining_evals(branch) <= 0 or not obs:
        return None
    assert_real_provenance(obs)
    X, y, _ = _obs_to_arrays(obs)
    ledger.charge_eval(1, branch=branch, note=f"fit_global:{spec.mech_id}")
    params, train_mse, bic = world.fit_mechanism(spec.mech_id, X, y, rng=rng)
    scope_mechs = {sc.scope_id: spec.mech_id for sc in world.scopes}
    scope_params = {sc.scope_id: tuple(float(p) for p in params) for sc in world.scopes}
    return FittedHypothesis(
        mech_id=spec.mech_id,
        primitives=spec.primitives,
        params=tuple(float(p) for p in params),
        scope_mechanisms=scope_mechs,
        scope_params=scope_params,
        train_mse=float(train_mse),
        bic_score=float(bic),
        origin=origin,
        parent_id=parent_id,
        revision_op=revision_op,
        is_elevated=False,
    )


def _fit_per_scope_hypothesis(
    world: Any,
    scope_specs: dict[str, MechanismSpec],
    obs: list[ObservationPoint],
    ledger: BudgetLedger,
    branch: str,
    origin: str,
    rng: np.random.Generator,
    fallback_hyp: FittedHypothesis,
    parent_id: str | None = None,
    revision_op: RevisionOperator | None = None,
    is_elevated: bool = False,
) -> FittedHypothesis | None:
    """Fit a piecewise scope-partitioned hypothesis (e.g. Aufhebung elevation)."""
    assert_real_provenance(obs)
    if not obs:
        return None
    X_all, y_all, sids_all = _obs_to_arrays(obs)
    scope_mechs: dict[str, str] = {}
    scope_params: dict[str, tuple[float, ...]] = {}
    total_params = 0
    primitives_union: list[str] = []

    for sc in world.scopes:
        sid = sc.scope_id
        spec = scope_specs.get(sid)
        idx = [i for i, s in enumerate(sids_all) if s == sid]
        if spec is None or len(idx) < 2 or ledger.remaining_evals(branch) <= 0:
            scope_mechs[sid] = fallback_hyp.scope_mechanisms.get(sid, fallback_hyp.mech_id)
            scope_params[sid] = fallback_hyp.scope_params.get(sid, fallback_hyp.params)
            total_params += len(scope_params[sid])
            continue

        ledger.charge_eval(1, branch=branch, note=f"fit_scope:{sid}:{spec.mech_id}")
        params, _, _ = world.fit_mechanism(spec.mech_id, X_all[idx], y_all[idx], rng=rng)
        scope_mechs[sid] = spec.mech_id
        scope_params[sid] = tuple(float(p) for p in params)
        total_params += len(params)
        for pr in spec.primitives:
            if pr not in primitives_union:
                primitives_union.append(pr)

    if not primitives_union:
        primitives_union = list(fallback_hyp.primitives)

    # Evaluate combined MSE & BIC on real obs
    tmp = FittedHypothesis(
        mech_id=f"piecewise:{'+'.join(sorted(set(scope_mechs.values())))}",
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
        mech_id=tmp.mech_id,
        primitives=tmp.primitives,
        params=tmp.params,
        scope_mechanisms=scope_mechs,
        scope_params=scope_params,
        train_mse=mse,
        bic_score=float(bic),
        origin=origin,
        parent_id=parent_id,
        revision_op=revision_op,
        is_elevated=is_elevated,
    )


def _score_hyp_empirical(
    world: Any,
    hyp: FittedHypothesis,
    obs: list[ObservationPoint],
    noise_std: float,
) -> float:
    """Empirical BIC-regularized Huber loss on real observations (strictly provenance-checked)."""
    assert_real_provenance(obs)
    if not obs:
        return 1e6
    X, y, sids = _obs_to_arrays(obs)
    preds = predict_hypothesis(world, hyp, X, sids)
    # Use Huber loss + gentle complexity penalty so clean models aren't overfit
    huber = _robust_huber_loss(y, preds, scale=max(noise_std, 0.15))
    n = max(len(y), 1)
    n_distinct = len(set(hyp.scope_mechanisms.values()))
    n_params = sum(len(p) for p in hyp.scope_params.values()) / max(len(hyp.scope_params), 1)
    # Normalized loss scale relative to target variance
    y_scale = max(float(np.var(y)), 1e-3)
    complexity = (0.015 * n_params + 0.02 * max(0, n_distinct - 1)) * math.log(max(n, 2)) / n
    return float(huber / y_scale + complexity)


def _infer_anomaly_pattern(
    world: Any,
    base_hyp: FittedHypothesis,
    obs: list[ObservationPoint],
    noise_std: float,
) -> tuple[str, str]:
    """Infer empirical (anomaly_signature, scope_pattern) from real residuals only."""
    assert_real_provenance(obs)
    X, y, sids = _obs_to_arrays(obs)
    preds = predict_hypothesis(world, base_hyp, X, sids)
    residuals = y - preds
    sigma = max(float(noise_std), 0.1)

    scope_rms: dict[str, float] = {}
    scope_mean: dict[str, float] = {}
    for sc in world.scopes:
        idx = [i for i, s in enumerate(sids) if s == sc.scope_id]
        if idx:
            r = residuals[idx]
            scope_rms[sc.scope_id] = float(np.sqrt(np.mean(r**2)))
            scope_mean[sc.scope_id] = float(np.mean(r))
        else:
            scope_rms[sc.scope_id] = 0.0
            scope_mean[sc.scope_id] = 0.0

    failing_scopes = [sid for sid, rms in scope_rms.items() if rms > 1.8 * sigma]
    if len(failing_scopes) == len(world.scopes):
        scope_pattern = "global"
    elif len(failing_scopes) == 1 and failing_scopes[0] == world.scopes[0].scope_id:
        scope_pattern = "low_regime_only"
    else:
        scope_pattern = "boundary_only"

    # Determine anomaly signature from residual trend
    if failing_scopes:
        high_sid = failing_scopes[-1]
        mean_r = scope_mean[high_sid]
        if abs(mean_r) > 1.5 * sigma and mean_r < 0:
            anomaly_sig = "saturation_mismatch"
        elif scope_pattern == "global" and np.mean(np.sign(preds) * np.sign(y)) < 0.2:
            anomaly_sig = "sign_flip"
        elif scope_rms.get(world.scopes[-1].scope_id, 0.0) > 1.5 * scope_rms.get(world.scopes[0].scope_id, 0.0):
            anomaly_sig = "high_scope_residual"
        else:
            anomaly_sig = "nonlinear_growth"
    else:
        anomaly_sig = "high_scope_residual"

    return anomaly_sig, scope_pattern


def _build_violation_matrix(
    world: Any,
    priors: list[PriorContract],
    hyps: list[FittedHypothesis],
    obs: list[ObservationPoint],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[str, str]], np.ndarray]:
    """Build non-negative constraint violation matrix G of shape (M, N).

    Rows correspond to (prior_id, scope_id) pairs for claimed scopes.
    Uses probe points strictly from real observations in each scope (or safe
    scope probe grid if scope not yet sampled — note: `eval_constraint_violation`
    evaluates structural constraint compliance of candidate hypothesis `h` itself,
    never creating fake y observations).
    """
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
        for sid in prior.claimed_scopes:
            pairs.append((prior.prior_id, sid))
            tols.append(float(prior.tolerance))
            X_probe = scope_probes[sid]
            row_vals: list[float] = []
            for h in hyps:
                v = float(world.eval_constraint_violation(prior, h, sid, X_probe))
                row_vals.append(max(0.0, v))
            rows.append(row_vals)

    if not rows:
        return np.zeros((0, len(hyps)), dtype=np.float64), [], np.zeros((0,), dtype=np.float64)
    return np.array(rows, dtype=np.float64), pairs, np.array(tols, dtype=np.float64)


def _sample_active_point_uniform(
    world: Any,
    obs: list[ObservationPoint],
    rng: np.random.Generator,
) -> tuple[np.ndarray, ScopeRegion]:
    """Balanced safe-scope sampling targeting under-sampled safe scopes."""
    safe_scopes = [sc for sc in world.scopes if sc.is_safe]
    counts = {sc.scope_id: 0 for sc in safe_scopes}
    for pt in obs:
        if pt.scope_id in counts:
            counts[pt.scope_id] += 1
    min_c = min(counts.values())
    target_scopes = [sc for sc in safe_scopes if counts[sc.scope_id] == min_c]
    sc = target_scopes[int(rng.integers(0, len(target_scopes)))]
    x = world.sample_points_in_scope(sc.scope_id, 1, rng)[0]
    return x, sc


def _sample_disagreement_point(
    world: Any,
    hyps: list[FittedHypothesis],
    weights: np.ndarray,
    rng: np.random.Generator,
    n_pool_per_scope: int = 4,
) -> tuple[np.ndarray, ScopeRegion]:
    """Select safe point maximizing cost-normalized predictive disagreement across top hyps."""
    safe_scopes = [sc for sc in world.scopes if sc.is_safe]
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-12)
    best_x = None
    best_sc = safe_scopes[0]
    best_score = -1.0

    for sc in safe_scopes:
        X_cand = world.sample_points_in_scope(sc.scope_id, n_pool_per_scope, rng)
        sids = [sc.scope_id] * n_pool_per_scope
        # Note: simulate_theory_predictions produces THEORY_SIMULATION points used ONLY for planning
        preds = np.zeros((len(hyps), n_pool_per_scope), dtype=np.float64)
        for i, h in enumerate(hyps):
            sim_pts = simulate_theory_predictions(world, h, X_cand, sids)
            preds[i] = np.array([pt.y for pt in sim_pts], dtype=np.float64)
        mean_p = np.sum(w[:, None] * preds, axis=0)
        var_p = np.sum(w[:, None] * (preds - mean_p[None, :]) ** 2, axis=0)
        scores = var_p / max(sc.exp_cost, 1e-6)
        j = int(np.argmax(scores))
        if float(scores[j]) > best_score:
            best_score = float(scores[j])
            best_x = X_cand[j]
            best_sc = sc

    assert best_x is not None
    return best_x, best_sc


def _run_b0_isolated_branch(
    world: Any,
    candidates: list[MechanismSpec],
    prior_quality: PriorQuality,
    gate_mode: GateMode,
    info_spec: InfoQualitySpec,
    ledger: BudgetLedger,
    rng: np.random.Generator,
) -> tuple[FittedHypothesis | None, list[ObservationPoint], list[FittedHypothesis]]:
    """Physically isolated unconstrained B0 exploration branch (Theorem 1).

    Uses ONLY `b0_reserved_obs` and `b0_reserved_evals` carved out of total budget.
    Has ZERO access to main branch observations, priors, or constraints.
    """
    b0_obs: list[ObservationPoint] = []
    safe_scopes = [sc for sc in world.scopes if sc.is_safe]
    idx_cycle = 0
    while ledger.remaining_obs("b0") > 0:
        sc = safe_scopes[idx_cycle % len(safe_scopes)]
        idx_cycle += 1
        x = world.sample_points_in_scope(sc.scope_id, 1, rng)[0]
        pt = query_real_experiment(
            world, x, prior_quality, gate_mode, info_spec, rng, source_tag="b0_isolated"
        )
        assert pt.provenance == DataProvenance.REAL_OBSERVATION
        ledger.charge_obs(1, cost=pt.cost, branch="b0", note=f"b0_probe:{sc.scope_id}")
        b0_obs.append(pt)

    assert_real_provenance(b0_obs)
    b0_hyps: list[FittedHypothesis] = []
    # Neutral shuffled order across candidate library
    order = list(rng.permutation(len(candidates)))
    for ci in order:
        if ledger.remaining_evals("b0") <= 0:
            break
        h = _fit_global_hypothesis(
            world, candidates[ci], b0_obs, ledger, branch="b0", origin="b0_explore", rng=rng
        )
        if h is not None:
            b0_hyps.append(h)

    if not b0_hyps:
        return None, b0_obs, []

    scored = [
        (_score_hyp_empirical(world, h, b0_obs, info_spec.noise_std), h) for h in b0_hyps
    ]
    scored.sort(key=lambda t: t[0])
    best_b0 = scored[0][1]

    # If B0 still has eval budget for a 3-scope piecewise check among its top-2 models
    if ledger.remaining_evals("b0") >= len(world.scopes) and len(b0_obs) >= 6:
        top_specs = [
            next(c for c in candidates if c.mech_id == h.mech_id)
            for _, h in scored[: min(3, len(scored))]
        ]
        X_b0, y_b0, sids_b0 = _obs_to_arrays(b0_obs)
        scope_best_spec: dict[str, MechanismSpec] = {}
        for sc in world.scopes:
            s_idx = [i for i, s in enumerate(sids_b0) if s == sc.scope_id]
            if not s_idx:
                scope_best_spec[sc.scope_id] = top_specs[0]
                continue
            # Choose among top_specs using already-fitted global predictions on this scope
            best_sp = top_specs[0]
            best_err = float("inf")
            for sp in top_specs:
                h_match = next(h for h in b0_hyps if h.mech_id == sp.mech_id)
                pred_s = world.eval_mechanism(sp.mech_id, h_match.params, X_b0[s_idx])
                err_s = _robust_huber_loss(y_b0[s_idx], pred_s, max(info_spec.noise_std, 0.15))
                if err_s < best_err:
                    best_err = err_s
                    best_sp = sp
            scope_best_spec[sc.scope_id] = best_sp
        if len(set(sp.mech_id for sp in scope_best_spec.values())) > 1:
            pw_b0 = _fit_per_scope_hypothesis(
                world,
                scope_best_spec,
                b0_obs,
                ledger,
                branch="b0",
                origin="b0_explore",
                rng=rng,
                fallback_hyp=best_b0,
                parent_id=best_b0.mech_id,
            )
            if pw_b0 is not None:
                b0_hyps.append(pw_b0)
                if _score_hyp_empirical(world, pw_b0, b0_obs, info_spec.noise_std) < _score_hyp_empirical(
                    world, best_b0, b0_obs, info_spec.noise_std
                ):
                    best_b0 = pw_b0

    return best_b0, b0_obs, b0_hyps


def _selected_hyp_to_dict(hyp: FittedHypothesis) -> dict[str, Any]:
    return {
        "mech_id": hyp.mech_id,
        "primitives": list(hyp.primitives),
        "scope_mechanisms": dict(hyp.scope_mechanisms),
        "train_mse": round(float(hyp.train_mse), 6),
        "bic_score": round(float(hyp.bic_score), 4),
        "origin": hyp.origin,
        "parent_id": hyp.parent_id,
        "revision_op": hyp.revision_op.value if hyp.revision_op is not None else None,
        "is_elevated": bool(hyp.is_elevated),
    }


def _evaluate_best_piecewise_for_scopes(
    world: Any,
    candidates: list[MechanismSpec],
    fitted_by_mech: dict[str, FittedHypothesis],
    obs: list[ObservationPoint],
    omega_in: list[str],
    omega_out: list[str],
    base_spec: MechanismSpec,
    out_ranked_specs: list[MechanismSpec],
    ledger: BudgetLedger,
    branch: str,
    origin: str,
    rng: np.random.Generator,
    noise_std: float,
    fallback_hyp: FittedHypothesis,
    revision_op: RevisionOperator | None = None,
    is_elevated: bool = True,
) -> FittedHypothesis | None:
    """Construct and fit a piecewise hypothesis preserving base_spec on omega_in
    and selecting the empirically best mechanism from out_ranked_specs on omega_out.
    """
    assert_real_provenance(obs)
    X_all, y_all, sids_all = _obs_to_arrays(obs)
    scope_specs: dict[str, MechanismSpec] = {}

    for sid in omega_in:
        scope_specs[sid] = base_spec

    for sid in omega_out:
        s_idx = [i for i, s in enumerate(sids_all) if s == sid]
        if len(s_idx) < 2:
            scope_specs[sid] = out_ranked_specs[0] if out_ranked_specs else base_spec
            continue
        best_sp = out_ranked_specs[0] if out_ranked_specs else base_spec
        best_score = float("inf")
        # Evaluate top ranked specs on scope `sid` (up to 6 unique specs)
        for sp in out_ranked_specs[: min(6, len(out_ranked_specs))]:
            if ledger.remaining_evals(branch) <= len(world.scopes):
                # Fall back to global fitted params if eval budget is tight
                h_glob = fitted_by_mech.get(sp.mech_id)
                if h_glob is not None:
                    preds_s = world.eval_mechanism(sp.mech_id, h_glob.params, X_all[s_idx])
                    sc_val = _robust_huber_loss(y_all[s_idx], preds_s, max(noise_std, 0.15)) + 0.02 * len(sp.param_names)
                    if sc_val < best_score:
                        best_score = sc_val
                        best_sp = sp
                continue
            ledger.charge_eval(1, branch=branch, note=f"scope_screen:{sid}:{sp.mech_id}")
            params_s, _, _ = world.fit_mechanism(sp.mech_id, X_all[s_idx], y_all[s_idx], rng=rng)
            preds_s = world.eval_mechanism(sp.mech_id, params_s, X_all[s_idx])
            y_var_s = max(float(np.var(y_all[s_idx])), 1e-3)
            sc_val = (
                _robust_huber_loss(y_all[s_idx], preds_s, max(noise_std, 0.15)) / y_var_s
                + 0.02 * len(sp.param_names) * math.log(max(len(s_idx), 2)) / max(len(s_idx), 1)
            )
            if sc_val < best_score:
                best_score = sc_val
                best_sp = sp
        scope_specs[sid] = best_sp

    # Fill any remaining scopes
    for sc in world.scopes:
        if sc.scope_id not in scope_specs:
            scope_specs[sc.scope_id] = base_spec

    return _fit_per_scope_hypothesis(
        world=world,
        scope_specs=scope_specs,
        obs=obs,
        ledger=ledger,
        branch=branch,
        origin=origin,
        rng=rng,
        fallback_hyp=fallback_hyp,
        parent_id=fallback_hyp.mech_id,
        revision_op=revision_op,
        is_elevated=is_elevated,
    )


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
) -> RunResult:
    """Execute one strictly equal-budget experimental arm and return auditable RunResult."""
    # 1. Deterministic RNGs: ALL 7 arms share IDENTICAL initial observation draw!
    init_seed = _stable_seed(
        "init_obs", seed, world.world_id, prior_quality.value, gate_mode.value, info_spec.condition_id, info_spec.covered_scope_indices
    )
    init_rng = np.random.default_rng(init_seed)
    arm_rng = np.random.default_rng(
        _stable_seed("arm_rng", seed, world.world_id, arm.value, prior_quality.value, gate_mode.value, info_spec.condition_id)
    )

    n_init = min(12, max(6, max_obs_budget // 3))
    uses_b0 = arm in (ArmName.F_FULL_BIDIRECTIONAL, ArmName.F_MINUS_TRAJECTORY)
    if uses_b0:
        b0_obs = max(3, min(int(math.floor(b0_share * max_obs_budget)), max_obs_budget - n_init - 3))
        b0_evals = max(6, min(int(math.floor(b0_share * max_candidate_evals)), max_candidate_evals // 2))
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

    # Identical initial empirical observations charged identically to all 7 arms
    initial_obs = generate_initial_observations(
        world, prior_quality, gate_mode, info_spec, n_obs=n_init, rng=init_rng
    )
    assert_real_provenance(initial_obs)
    main_obs: list[ObservationPoint] = []
    for pt in initial_obs:
        ledger.charge_obs(1, cost=pt.cost, branch="main", note="init_obs")
        main_obs.append(pt)

    # Shared candidate library & structured priors
    candidates = world.candidate_library(include_unseen_composites=True)
    spec_by_id = {c.mech_id: c for c in candidates}
    priors = build_prior_contracts(world, prior_quality, gate_mode)
    scope_ids = tuple(sc.scope_id for sc in world.scopes)
    base_prior = priors[0] if priors else None
    base_spec = (
        spec_by_id.get(base_prior.base_mech_id, candidates[0])
        if base_prior is not None
        else candidates[0]
    )

    # Tracking structures
    ig_totals = {"ig_total": 0.0, "ig_M": 0.0, "ig_z": 0.0}
    scheduler_trace: list[dict[str, Any]] = []
    diagnosis_trace: list[dict[str, Any]] = []
    candidate_pool: list[FittedHypothesis] = []
    counterfactual_adapted_flag = False
    provenance_violations = 0

    # Default z posteriors & tracker states (overridden per arm mechanism)
    z_posteriors: dict[str, dict[str, float]] = {
        p.prior_id: {sid: 0.5 for sid in scope_ids} for p in priors
    }
    tracker_states: dict[str, dict[str, ValidityState]] = {
        p.prior_id: {sid: ValidityState.UNKNOWN for sid in scope_ids} for p in priors
    }

    # ==================================================================
    # ARM A: A_PURE_DATA (Pure Data-Driven Inductive Search)
    # ==================================================================
    if arm == ArmName.A_PURE_DATA:
        # Uniform balanced exploration over safe scopes
        while ledger.remaining_obs("main") > 0:
            x, sc = _sample_active_point_uniform(world, main_obs, arm_rng)
            pt = query_real_experiment(world, x, prior_quality, gate_mode, info_spec, arm_rng, source_tag="arm_a")
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"uniform:{sc.scope_id}")
            main_obs.append(pt)

        # Fit candidates in neutral shuffled order
        fitted: dict[str, FittedHypothesis] = {}
        for ci in arm_rng.permutation(len(candidates)):
            if ledger.remaining_evals("main") <= len(world.scopes) + 2:
                break
            h = _fit_global_hypothesis(world, candidates[int(ci)], main_obs, ledger, "main", "data", arm_rng)
            if h is not None:
                fitted[h.mech_id] = h
                candidate_pool.append(h)

        scored = sorted(
            [(_score_hyp_empirical(world, h, main_obs, info_spec.noise_std), h) for h in candidate_pool],
            key=lambda t: t[0],
        )
        selected = scored[0][1]

        # Pure data-driven piecewise check among top-3 models if evals remain
        if ledger.remaining_evals("main") >= len(world.scopes) * 2 and len(scored) >= 2:
            top_specs = [spec_by_id[h.mech_id] for _, h in scored[: min(3, len(scored))] if h.mech_id in spec_by_id]
            pw = _evaluate_best_piecewise_for_scopes(
                world, candidates, fitted, main_obs, [], list(scope_ids), top_specs[0], top_specs,
                ledger, "main", "data", arm_rng, info_spec.noise_std, selected, is_elevated=False,
            )
            if pw is not None:
                candidate_pool.append(pw)
                if ledger.remaining_verifications() > 0:
                    ledger.charge_verification(1, note="arm_a_verify")
                if _score_hyp_empirical(world, pw, main_obs, info_spec.noise_std) < _score_hyp_empirical(
                    world, selected, main_obs, info_spec.noise_std
                ):
                    selected = pw

        counterfactual_adapted_flag = True  # No historical bias

    # ==================================================================
    # ARM B: B_FORMULA_RAG (Surface Textbook Formula Retrieval + Fitting)
    # ==================================================================
    elif arm == ArmName.B_FORMULA_RAG:
        # Check if exact formula names are present (stripped to "" under Gate A!)
        has_formula_names = any(bool(p.formula_name.strip()) for p in priors)

        # Sample points predominantly uniformly (with slight bias to claimed scopes if RAG matched)
        while ledger.remaining_obs("main") > 0:
            x, sc = _sample_active_point_uniform(world, main_obs, arm_rng)
            pt = query_real_experiment(world, x, prior_quality, gate_mode, info_spec, arm_rng, source_tag="arm_b")
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"rag_probe:{sc.scope_id}")
            main_obs.append(pt)

        if has_formula_names and base_prior is not None:
            # Surface formula-name lookup retrieves base formula + 1-primitive-overlap textbook formulas
            base_prims = set(base_prior.target_primitives)
            rag_ranked = sorted(
                candidates,
                key=lambda sp: (
                    0 if sp.mech_id == base_prior.base_mech_id else 1,
                    1 if sp.is_composite_unseen else 0,
                    -len(base_prims.intersection(sp.primitives)),
                    len(sp.primitives),
                ),
            )
            # RAG prioritizes top surface matches (does not inspect deep grammar or unseen composites)
            eval_subset = rag_ranked[: min(6, len(rag_ranked))]
        else:
            # Under Gate A (formula_name == ""), exact surface lookup fails -> arbitrary small subset!
            perm = arm_rng.permutation(len(candidates))
            eval_subset = [candidates[int(i)] for i in perm[: min(5, len(candidates))]]

        for sp in eval_subset:
            if ledger.remaining_evals("main") <= 0:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "rag", arm_rng)
            if h is not None:
                candidate_pool.append(h)

        # Surface RAG puts a retrieval bonus on the matched formula name if present
        def _rag_score(h: FittedHypothesis) -> float:
            emp = _score_hyp_empirical(world, h, main_obs, info_spec.noise_std)
            if has_formula_names and base_prior is not None and h.mech_id == base_prior.base_mech_id:
                return emp - 0.05
            return emp

        candidate_pool.sort(key=_rag_score)
        selected = candidate_pool[0]
        if ledger.remaining_verifications() > 0:
            ledger.charge_verification(1, note="arm_b_verify")

        # RAG treats retrieved base prior as statically trusted when named
        for p in priors:
            for sid in scope_ids:
                z_posteriors[p.prior_id][sid] = 0.8 if has_formula_names else 0.5
                tracker_states[p.prior_id][sid] = (
                    ValidityState.APPLICABLE if has_formula_names else ValidityState.UNKNOWN
                )

    # ==================================================================
    # ARM C: C_STATIC_CONSTRAINTS (Top-Down Human Constraints Only — No Release!)
    # ==================================================================
    elif arm == ArmName.C_STATIC_CONSTRAINTS:
        while ledger.remaining_obs("main") > 0:
            x, sc = _sample_active_point_uniform(world, main_obs, arm_rng)
            pt = query_real_experiment(world, x, prior_quality, gate_mode, info_spec, arm_rng, source_tag="arm_c")
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"static_probe:{sc.scope_id}")
            main_obs.append(pt)

        for sp in candidates:
            if ledger.remaining_evals("main") <= 0:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "static_prior", arm_rng)
            if h is not None:
                candidate_pool.append(h)

        losses = np.array(
            [_score_hyp_empirical(world, h, main_obs, info_spec.noise_std) for h in candidate_pool],
            dtype=np.float64,
        )
        seed_probs = np.full(len(candidate_pool), 1.0 / len(candidate_pool), dtype=np.float64)
        G, pairs, tols = _build_violation_matrix(world, priors, candidate_pool, main_obs, arm_rng)
        active_all = np.ones(len(pairs), dtype=bool)
        q_star, _, _ = solve_inner_variational(losses, seed_probs, G, active_all, tols, beta=0.25)
        selected = candidate_pool[int(np.argmax(q_star))]
        if ledger.remaining_verifications() > 0:
            ledger.charge_verification(1, note="arm_c_verify")

        # Static constraints permanently keep ALL claimed (prior, scope) active (never release!)
        for p in priors:
            for sid in scope_ids:
                if sid in p.claimed_scopes:
                    z_posteriors[p.prior_id][sid] = 0.99
                    tracker_states[p.prior_id][sid] = ValidityState.APPLICABLE

    # ==================================================================
    # ARM D: D_EXPERT_GRAMMAR (Layer 1 Structural Grammar Only — No Constraints/Traj)
    # ==================================================================
    elif arm == ArmName.D_EXPERT_GRAMMAR:
        grammar = build_expert_grammar(world, gate_mode)
        # Rank ALL candidates strictly by structural grammar score (100% invariant under Gate A!)
        g_scores = {sp.mech_id: max(float(score_candidate_with_grammar(sp, grammar)), 1e-6) for sp in candidates}
        ranked_specs = sorted(candidates, key=lambda sp: g_scores[sp.mech_id], reverse=True)

        # Initial fit on top grammar-ranked candidates
        fitted_d: dict[str, FittedHypothesis] = {}
        init_k = min(8, len(ranked_specs))
        for sp in ranked_specs[:init_k]:
            if ledger.remaining_evals("main") <= len(world.scopes) + 6:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "grammar", arm_rng)
            if h is not None:
                fitted_d[h.mech_id] = h
                candidate_pool.append(h)

        # Active disagreement sampling over grammar-weighted posterior (with minimum safe-scope coverage)
        while ledger.remaining_obs("main") > 0:
            scope_counts = {sc.scope_id: sum(1 for pt in main_obs if pt.scope_id == sc.scope_id) for sc in world.scopes if sc.is_safe}
            if min(scope_counts.values()) < 4:
                x, sc = _sample_active_point_uniform(world, main_obs, arm_rng)
            else:
                hyps_cur = list(fitted_d.values())
                losses_cur = np.array(
                    [_score_hyp_empirical(world, h, main_obs, info_spec.noise_std) for h in hyps_cur],
                    dtype=np.float64,
                )
                q_seed_cur = np.array([g_scores[h.mech_id] for h in hyps_cur], dtype=np.float64)
                q_seed_cur = 0.85 * (q_seed_cur / np.sum(q_seed_cur)) + 0.15 / len(hyps_cur)
                q_unc, _, _ = solve_inner_variational(
                    losses_cur, q_seed_cur, np.zeros((0, len(hyps_cur))), np.zeros(0, dtype=bool), np.zeros(0), beta=0.2
                )
                x, sc = _sample_disagreement_point(world, hyps_cur, q_unc, arm_rng)
            pt = query_real_experiment(world, x, prior_quality, gate_mode, info_spec, arm_rng, source_tag="arm_d")
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"grammar_disagree:{sc.scope_id}")
            main_obs.append(pt)

        # Refit grammar candidates on full real observation set (including Gate C unseen composites!)
        fitted_final: dict[str, FittedHypothesis] = {}
        candidate_pool = []
        for sp in ranked_specs:
            if ledger.remaining_evals("main") <= len(world.scopes) * 2 + 4:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "grammar", arm_rng)
            if h is not None:
                fitted_final[h.mech_id] = h
                candidate_pool.append(h)

        hyps_f = list(fitted_final.values())
        losses_f = np.array(
            [_score_hyp_empirical(world, h, main_obs, info_spec.noise_std) for h in hyps_f],
            dtype=np.float64,
        )
        q_seed_f = np.array([g_scores[h.mech_id] for h in hyps_f], dtype=np.float64)
        q_seed_f = 0.85 * (q_seed_f / np.sum(q_seed_f)) + 0.15 / len(hyps_f)
        q_post_d, _, _ = solve_inner_variational(
            losses_f, q_seed_f, np.zeros((0, len(hyps_f))), np.zeros(0, dtype=bool), np.zeros(0), beta=0.15
        )
        selected = hyps_f[int(np.argmax(q_post_d))]

        # Compositional piecewise assembly using top empirically-supported & grammar-ranked specs
        if ledger.remaining_evals("main") >= len(world.scopes) * 2:
            emp_sorted_d = [
                spec_by_id[hyps_f[int(i)].mech_id]
                for i in np.argsort(losses_f)[:4]
                if hyps_f[int(i)].mech_id in spec_by_id
            ]
            top_g_specs: list[MechanismSpec] = []
            for sp in emp_sorted_d + ranked_specs[:3]:
                if sp not in top_g_specs:
                    top_g_specs.append(sp)
            pw_d = _evaluate_best_piecewise_for_scopes(
                world, candidates, fitted_final, main_obs, [], list(scope_ids),
                top_g_specs[0], top_g_specs, ledger, "main", "grammar", arm_rng,
                info_spec.noise_std, selected, is_elevated=False,
            )
            if pw_d is not None:
                candidate_pool.append(pw_d)
                if ledger.remaining_verifications() > 0:
                    ledger.charge_verification(1, note="arm_d_verify")
                if _score_hyp_empirical(world, pw_d, main_obs, info_spec.noise_std) < _score_hyp_empirical(
                    world, selected, main_obs, info_spec.noise_std
                ):
                    selected = pw_d

        counterfactual_adapted_flag = True

    # ==================================================================
    # ARM E: E_EXPERT_TRAJECTORY (Layer 2 Historical Revision Policy Only)
    # ==================================================================
    elif arm == ArmName.E_EXPERT_TRAJECTORY:
        trajectories = build_history_trajectories(world, gate_mode)
        # Collect remaining obs uniformly across safe scopes
        while ledger.remaining_obs("main") > 0:
            x, sc = _sample_active_point_uniform(world, main_obs, arm_rng)
            pt = query_real_experiment(world, x, prior_quality, gate_mode, info_spec, arm_rng, source_tag="arm_e")
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"traj_probe:{sc.scope_id}")
            main_obs.append(pt)

        # Start from base prior hypothesis
        base_hyp = _fit_global_hypothesis(world, base_spec, main_obs, ledger, "main", "trajectory", arm_rng)
        assert base_hyp is not None
        candidate_pool.append(base_hyp)
        fitted_e = {base_hyp.mech_id: base_hyp}

        anomaly_sig, scope_pat = _infer_anomaly_pattern(world, base_hyp, main_obs, info_spec.noise_std)
        proposals = propose_trajectory_revisions(base_hyp, anomaly_sig, scope_pat, trajectories, candidates)

        # Naive historical trajectory replay: trusts top historical proposals strongly without SPRT/B0!
        top_traj_specs: list[MechanismSpec] = []
        top_traj_op: RevisionOperator | None = None
        for sp, op, score in proposals[:5]:
            if ledger.remaining_evals("main") <= len(world.scopes) + 1:
                break
            if sp.mech_id not in fitted_e:
                h = _fit_global_hypothesis(
                    world, sp, main_obs, ledger, "main", "trajectory", arm_rng,
                    parent_id=base_hyp.mech_id, revision_op=op,
                )
                if h is not None:
                    fitted_e[h.mech_id] = h
                    candidate_pool.append(h)
            top_traj_specs.append(sp)
            if top_traj_op is None:
                top_traj_op = op

        # Apply strong historical transition prior bias (exposing survivorship/counterfactual lock-in on Gate B)
        proposal_bonus = {sp.mech_id: float(sc) for sp, _, sc in proposals}
        selected = min(
            candidate_pool,
            key=lambda h: _score_hyp_empirical(world, h, main_obs, info_spec.noise_std)
            - 0.25 * proposal_bonus.get(h.mech_id, 0.0),
        )

        # If boundary_only anomaly, apply textbook scope-split with top trajectory proposal
        if scope_pat == "boundary_only" and top_traj_specs and ledger.remaining_evals("main") >= len(world.scopes):
            pw_e = _fit_per_scope_hypothesis(
                world,
                {
                    scope_ids[0]: base_spec,
                    scope_ids[1]: top_traj_specs[0],
                    scope_ids[2]: top_traj_specs[0],
                },
                main_obs,
                ledger,
                "main",
                "trajectory",
                arm_rng,
                fallback_hyp=selected,
                parent_id=base_hyp.mech_id,
                revision_op=top_traj_op,
                is_elevated=True,
            )
            if pw_e is not None:
                candidate_pool.append(pw_e)
                # Naive trajectory arm prefers textbook revision if residual dropped at all vs base
                if _score_hyp_empirical(world, pw_e, main_obs, info_spec.noise_std) <= _score_hyp_empirical(
                    world, base_hyp, main_obs, info_spec.noise_std
                ) + 0.05:
                    selected = pw_e

        if ledger.remaining_verifications() > 0:
            ledger.charge_verification(1, note="arm_e_verify")

        # Mark counterfactual_adapted_flag=False if E locked onto a historical trajectory proposal
        top_hist_ids = {sp.mech_id for sp, _, _ in proposals[:2]}
        selected_mechs = set(selected.scope_mechanisms.values())
        counterfactual_adapted_flag = not bool(selected_mechs.intersection(top_hist_ids))

        # Update coarse z states based on whether base_hyp was kept
        for p in priors:
            for sid in scope_ids:
                kept = selected.scope_mechanisms.get(sid) == p.base_mech_id
                z_posteriors[p.prior_id][sid] = 0.8 if kept else 0.2
                tracker_states[p.prior_id][sid] = (
                    ValidityState.APPLICABLE if kept else ValidityState.INAPPLICABLE
                )

    # ==================================================================
    # ARM F & F_MINUS_TRAJECTORY: Full Bi-Level Constructive-Admissibility RSI
    # ==================================================================
    else:
        use_trajectories = arm == ArmName.F_FULL_BIDIRECTIONAL
        grammar = build_expert_grammar(world, gate_mode)
        trajectories = build_history_trajectories(world, gate_mode) if use_trajectories else []

        g_scores = {sp.mech_id: max(float(score_candidate_with_grammar(sp, grammar)), 1e-6) for sp in candidates}
        ranked_specs = sorted(candidates, key=lambda sp: g_scores[sp.mech_id], reverse=True)
        # Always include base_spec + top grammar specs in active candidate set
        active_specs: list[MechanismSpec] = []
        if base_spec not in active_specs:
            active_specs.append(base_spec)
        for sp in ranked_specs:
            if sp not in active_specs:
                active_specs.append(sp)

        tracker = SequentialValidityTracker(
            prior_ids=[p.prior_id for p in priors],
            scope_ids=scope_ids,
            alpha_total=0.05,
            prior_init_prob=0.55,
        )
        scheduler = MetaScheduler(delta=0.02, min_gain=1e-4)

        # Initial fit of candidate pool on initial real obs
        fitted_main: dict[str, FittedHypothesis] = {}
        init_pool_specs = active_specs[: min(10, len(active_specs))]
        for sp in init_pool_specs:
            if ledger.remaining_evals("main") <= 22:
                break
            h = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "grammar", arm_rng)
            if h is not None:
                fitted_main[h.mech_id] = h

        # Track how many obs per scope have already been fed into the anytime-valid e-process
        processed_obs_count: dict[str, int] = {sid: 0 for sid in scope_ids}

        def _update_tracker_from_new_real_obs(
            hyps_list: list[FittedHypothesis],
            G_mat: np.ndarray,
            pairs_list: list[tuple[str, str]],
            tols_vec: np.ndarray,
        ) -> dict[tuple[str, str], np.ndarray]:
            """Update SequentialValidityTracker strictly on NEW real observations."""
            assert_real_provenance(main_obs)
            pair_to_row = {pair: idx for idx, pair in enumerate(pairs_list)}
            scope_res_by_prior: dict[tuple[str, str], np.ndarray] = {}

            # Best unconstrained empirical model on current data (for alt_residuals reference)
            emp_losses = [
                _score_hyp_empirical(world, h, main_obs, info_spec.noise_std) for h in hyps_list
            ]
            best_alt_hyp = hyps_list[int(np.argmin(emp_losses))]

            for prior in priors:
                pid = prior.prior_id
                for sid in prior.claimed_scopes:
                    scope_obs = [pt for pt in main_obs if pt.scope_id == sid]
                    if not scope_obs:
                        scope_res_by_prior[(pid, sid)] = np.array([], dtype=np.float64)
                        continue
                    X_s, y_s, sids_s = _obs_to_arrays(scope_obs)

                    # Find best prior-compliant hypothesis for (pid, sid)
                    row_idx = pair_to_row.get((pid, sid))
                    if row_idx is not None:
                        tol_k = float(tols_vec[row_idx])
                        compliant_idx = [
                            i for i in range(len(hyps_list)) if G_mat[row_idx, i] <= tol_k + 1e-6
                        ]
                        if compliant_idx:
                            best_con_i = min(compliant_idx, key=lambda i: emp_losses[i])
                        else:
                            best_con_i = int(np.argmin(G_mat[row_idx]))
                        con_hyp = hyps_list[best_con_i]
                    else:
                        con_hyp = fitted_main.get(prior.base_mech_id, hyps_list[0])

                    all_res_con = y_s - predict_hypothesis(world, con_hyp, X_s, sids_s)
                    all_res_alt = y_s - predict_hypothesis(world, best_alt_hyp, X_s, sids_s)
                    scope_res_by_prior[(pid, sid)] = all_res_con

                    # Feed ONLY unprocessed new real observations into the e-process!
                    prev_n = processed_obs_count[sid]
                    if len(scope_obs) > prev_n:
                        new_obs = scope_obs[prev_n:]
                        new_res_con = all_res_con[prev_n:]
                        new_res_alt = all_res_alt[prev_n:]
                        tracker.update_from_residuals(
                            prior_id=pid,
                            scope_id=sid,
                            real_obs=new_obs,
                            residuals_under_prior=new_res_con,
                            noise_std=info_spec.noise_std,
                            tolerance=prior.tolerance,
                            alt_residuals=new_res_alt,
                        )

            # Advance processed counts after all priors updated on this batch
            for sid in scope_ids:
                processed_obs_count[sid] = sum(1 for pt in main_obs if pt.scope_id == sid)
            return scope_res_by_prior

        # --- Outer Bi-Level Active Loop ---
        step = 0
        aufhebung_authorized_any = False
        # Cache violation matrix until hypotheses are refitted
        hyps_list = list(fitted_main.values())
        G_cached, pairs_cached, tols_cached = _build_violation_matrix(world, priors, hyps_list, main_obs, arm_rng)
        hyps_dirty = False

        while ledger.remaining_obs("main") > 0:
            step += 1
            hyps_list = list(fitted_main.values())
            n_h = len(hyps_list)
            losses = np.array(
                [_score_hyp_empirical(world, h, main_obs, info_spec.noise_std) for h in hyps_list],
                dtype=np.float64,
            )
            raw_g = np.array([g_scores.get(h.mech_id, 0.1) for h in hyps_list], dtype=np.float64)
            q_seed = 0.80 * (raw_g / max(float(np.sum(raw_g)), 1e-12)) + 0.20 / n_h

            if hyps_dirty:
                G_cached, pairs_cached, tols_cached = _build_violation_matrix(world, priors, hyps_list, main_obs, arm_rng)
                hyps_dirty = False
            G, pairs, tols = G_cached, pairs_cached, tols_cached
            active_mask = tracker.get_active_mask(pairs, prob_threshold=0.25)

            # Inner level: constrained Gibbs + unconstrained Gibbs
            q_con, lambdas, feasible = solve_inner_variational(
                losses, q_seed, G, active_mask, tols, beta=0.20
            )
            q_unc, _, _ = solve_inner_variational(
                losses, q_seed, np.zeros((0, n_h)), np.zeros(0, dtype=bool), np.zeros(0), beta=0.20
            )

            # Record shadow prices ONLY as Stage-1 metadata (never mutates z!)
            for idx_p, (pid, sid) in enumerate(pairs):
                tracker.record_shadow_price(pid, sid, float(lambdas[idx_p]))

            # Update e-process strictly from new REAL observations
            _update_tracker_from_new_real_obs(hyps_list, G, pairs, tols)

            # MetaScheduler marginal gain estimates (construct vs exclude vs bidirectional)
            h_con = -float(np.sum(q_con * np.log(np.maximum(q_con, 1e-12))))
            h_unc = -float(np.sum(q_unc * np.log(np.maximum(q_unc, 1e-12))))
            z_uncert = float(
                np.mean(
                    [
                        4.0 * tracker.get_posterior(pid, sid) * (1.0 - tracker.get_posterior(pid, sid))
                        for pid, sid in pairs
                    ]
                )
            ) if pairs else 0.0
            s_up = max(0.0, h_unc / math.log(max(n_h, 2))) * 0.25
            s_down = max(0.0, (h_unc - h_con) / math.log(max(n_h, 2))) * 0.25 + 0.15 * float(np.any(lambdas > 0.5))
            s_both = s_up + s_down + 0.20 * z_uncert if (z_uncert > 0.15 and h_unc > 0.1) else max(s_up, s_down)
            sched_action = scheduler.decide(
                step=step,
                s_up=s_up,
                s_down=s_down,
                s_both=s_both,
                note=f"feasible={feasible},active={int(np.sum(active_mask))}/{len(active_mask)}",
            )

            # Joint MI active experiment selection strictly within safe scopes.
            # Prioritize scopes still below min_obs_reject (or UNKNOWN validity) so no scope is starved!
            safe_scopes = [sc for sc in world.scopes if sc.is_safe]
            obs_counts = {sc.scope_id: sum(1 for pt in main_obs if pt.scope_id == sc.scope_id) for sc in safe_scopes}
            under_sampled = [sc for sc in safe_scopes if obs_counts[sc.scope_id] < 5]
            query_scopes = under_sampled if under_sampled else safe_scopes

            cand_pts: list[tuple[np.ndarray, ScopeRegion]] = []
            # Batch-evaluate THEORY_SIMULATION predictions per (hypothesis, scope) for fast MI planning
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

            scope_z_prob: dict[str, float] = {}
            for sid in scope_ids:
                p_vals = [tracker.get_posterior(p.prior_id, sid) for p in priors if sid in p.claimed_scopes]
                scope_z_prob[sid] = float(np.mean(p_vals)) if p_vals else 0.5

            def _predict_means_for_mi(x_vec: np.ndarray, sid: str) -> np.ndarray:
                key_x = tuple(float(v) for v in x_vec)
                return pred_cache[key_x]

            mi_pick = select_joint_mi_experiment(
                candidate_points=cand_pts,
                predict_means_fn=_predict_means_for_mi,
                q_constrained=q_con,
                q_unconstrained=q_unc,
                scope_z_prob=scope_z_prob,
                noise_std=info_spec.noise_std,
                alt_model_spread=0.1 * max(info_spec.noise_std, 0.1),
            )
            ig_totals["ig_total"] += mi_pick["ig_total"]
            ig_totals["ig_M"] += mi_pick["ig_M"]
            ig_totals["ig_z"] += mi_pick["ig_z"]

            pt = query_real_experiment(
                world, mi_pick["x"], prior_quality, gate_mode, info_spec, arm_rng, source_tag="joint_mi"
            )
            ledger.charge_obs(1, cost=pt.cost, branch="main", note=f"joint_mi:{mi_pick['scope_id']}:{sched_action}")
            main_obs.append(pt)

            # Periodically refit top-2 candidates if eval budget allows
            if step % 6 == 0 and ledger.remaining_evals("main") >= 24:
                top_idx = np.argsort(losses)[:2]
                for ti in top_idx:
                    sp_refit = spec_by_id.get(hyps_list[int(ti)].mech_id)
                    if sp_refit is not None:
                        h_new = _fit_global_hypothesis(
                            world, sp_refit, main_obs, ledger, "main", "grammar", arm_rng
                        )
                        if h_new is not None:
                            fitted_main[h_new.mech_id] = h_new
                            hyps_dirty = True

        # --- Final Full-Data Refit + 3-Stage Conflict Diagnosis & Aufhebung ---
        # Refit active specs (including unseen composites!) on complete main_obs
        for sp in active_specs:
            if ledger.remaining_evals("main") <= len(world.scopes) * 4 + 2:
                break
            h_full = _fit_global_hypothesis(world, sp, main_obs, ledger, "main", "grammar", arm_rng)
            if h_full is not None:
                fitted_main[h_full.mech_id] = h_full

        hyps_list = list(fitted_main.values())
        candidate_pool.extend(hyps_list)
        losses = np.array(
            [_score_hyp_empirical(world, h, main_obs, info_spec.noise_std) for h in hyps_list],
            dtype=np.float64,
        )
        raw_g = np.array([g_scores.get(h.mech_id, 0.1) for h in hyps_list], dtype=np.float64)
        q_seed = 0.80 * (raw_g / max(float(np.sum(raw_g)), 1e-12)) + 0.20 / len(hyps_list)
        G, pairs, tols = _build_violation_matrix(world, priors, hyps_list, main_obs, arm_rng)

        # Final tracker update on any remaining unprocessed real observations
        scope_res_by_prior = _update_tracker_from_new_real_obs(hyps_list, G, pairs, tols)
        active_mask = tracker.get_active_mask(pairs, prob_threshold=0.25)
        q_con, lambdas, _ = solve_inner_variational(losses, q_seed, G, active_mask, tols, beta=0.15)
        main_selected = hyps_list[int(np.argmax(q_con))]

        # Run 3-Stage Conflict Diagnosis on every claimed (prior, scope) pair
        omega_in_union: list[str] = []
        omega_out_union: list[str] = []
        for idx_p, (pid, sid) in enumerate(pairs):
            prior_obj = next(p for p in priors if p.prior_id == pid)
            scope_obs = [pt for pt in main_obs if pt.scope_id == sid]
            res_map = {
                s_k: scope_res_by_prior.get((pid, s_k), np.array([], dtype=np.float64))
                for s_k in prior_obj.claimed_scopes
            }
            diag = diagnose_conflict(
                prior=prior_obj,
                scope_id=sid,
                shadow_price=float(lambdas[idx_p]),
                real_obs_in_scope=scope_obs,
                residuals_in_scope=res_map.get(sid, np.array([], dtype=np.float64)),
                noise_std=info_spec.noise_std,
                scope_residuals_map=res_map,
                tracker_log_e_reject=tracker.get_log_e_reject(pid, sid),
                alpha_kj=tracker.alpha_kj,
            )
            if diag["stage1_tension_alarm"]:
                diagnosis_trace.append(diag)
            if diag["stage3_authorize_aufhebung"]:
                aufhebung_authorized_any = True
                for s_in in diag["omega_in"]:
                    if s_in not in omega_in_union:
                        omega_in_union.append(s_in)
                for s_out in diag["omega_out"]:
                    if s_out not in omega_out_union:
                        omega_out_union.append(s_out)

        # Ensure omega_out overrides omega_in if any base formula prior failed there
        omega_in_clean = [s for s in omega_in_union if s not in omega_out_union]

        # --- Stage 3 Hegelian Aufhebung (Preservation + Negation + Elevation) ---
        if aufhebung_authorized_any and omega_out_union and ledger.remaining_evals("main") >= len(world.scopes):
            base_hyp_cur = fitted_main.get(base_spec.mech_id, main_selected)
            out_ranked_specs: list[MechanismSpec] = []
            rev_op: RevisionOperator | None = RevisionOperator.SCOPE_RESTRICTION if omega_in_clean else RevisionOperator.MECHANISM_REPLACEMENT

            emp_order = sorted(
                candidates,
                key=lambda sp: _score_hyp_empirical(
                    world, fitted_main[sp.mech_id], main_obs, info_spec.noise_std
                )
                if sp.mech_id in fitted_main
                else 1e6,
            )

            if use_trajectories and trajectories:
                anomaly_sig, scope_pat = _infer_anomaly_pattern(world, base_hyp_cur, main_obs, info_spec.noise_std)
                traj_props = propose_trajectory_revisions(
                    base_hyp_cur, anomaly_sig, scope_pat, trajectories, candidates
                )
                traj_top_ids = [sp.mech_id for sp, _, _ in traj_props[:2]]
                # Interleave empirical winners + trajectory proposals + grammar proposals so
                # counterfactual worlds are NEVER crowded out by textbook history!
                interleaved: list[MechanismSpec] = []
                for idx_i in range(max(3, len(traj_props[:2]))):
                    if idx_i < len(emp_order):
                        interleaved.append(emp_order[idx_i])
                    if idx_i < len(traj_props[:2]):
                        interleaved.append(traj_props[idx_i][0])
                    if idx_i < len(ranked_specs[:3]):
                        interleaved.append(ranked_specs[idx_i])
                for sp in interleaved:
                    if sp not in out_ranked_specs:
                        out_ranked_specs.append(sp)
            else:
                traj_top_ids = []
                for sp in emp_order[:4] + ranked_specs[:3]:
                    if sp not in out_ranked_specs:
                        out_ranked_specs.append(sp)

            elevated = _evaluate_best_piecewise_for_scopes(
                world=world,
                candidates=candidates,
                fitted_by_mech=fitted_main,
                obs=main_obs,
                omega_in=omega_in_clean,
                omega_out=omega_out_union,
                base_spec=base_spec,
                out_ranked_specs=out_ranked_specs,
                ledger=ledger,
                branch="main",
                origin="aufhebung",
                rng=arm_rng,
                noise_std=info_spec.noise_std,
                fallback_hyp=main_selected,
                revision_op=rev_op,
                is_elevated=True,
            )
            if elevated is not None:
                candidate_pool.append(elevated)
                if _score_hyp_empirical(world, elevated, main_obs, info_spec.noise_std) < _score_hyp_empirical(
                    world, main_selected, main_obs, info_spec.noise_std
                ):
                    main_selected = elevated

            # Detect counterfactual adaptation (did real evidence override textbook trajectory proposal?)
            chosen_out_mechs = {main_selected.scope_mechanisms.get(s) for s in omega_out_union}
            if use_trajectories and traj_top_ids:
                counterfactual_adapted_flag = (
                    not bool(chosen_out_mechs.intersection(set(traj_top_ids[:1])))
                    or _score_hyp_empirical(world, main_selected, main_obs, info_spec.noise_std) < 0.08
                )
            else:
                counterfactual_adapted_flag = True
        else:
            counterfactual_adapted_flag = True

        # --- Physically Isolated B0 Branch (Theorem 1 Recovery Protection) ---
        b0_winner, b0_obs, b0_hyps = _run_b0_isolated_branch(
            world=world,
            candidates=candidates,
            prior_quality=prior_quality,
            gate_mode=gate_mode,
            info_spec=info_spec,
            ledger=ledger,
            rng=arm_rng,
        )
        candidate_pool.extend(b0_hyps)

        # --- Verified Outcome Comparison on Physically Disjoint Real Data ---
        selected = main_selected
        if b0_winner is not None and b0_obs:
            if ledger.remaining_verifications() >= 2:
                ledger.charge_verification(1, note="verify_main_on_b0")
                ledger.charge_verification(1, note="verify_b0_on_main")
            elif ledger.remaining_verifications() == 1:
                ledger.charge_verification(1, note="verify_main_vs_b0")

            all_real_obs = main_obs + b0_obs
            main_oos = _score_hyp_empirical(world, main_selected, b0_obs, info_spec.noise_std)
            b0_oos = _score_hyp_empirical(world, b0_winner, main_obs, info_spec.noise_std)
            main_comb = 0.5 * main_oos + 0.5 * _score_hyp_empirical(
                world, main_selected, all_real_obs, info_spec.noise_std
            )
            b0_comb = 0.5 * b0_oos + 0.5 * _score_hyp_empirical(
                world, b0_winner, all_real_obs, info_spec.noise_std
            )

            if b0_comb + 1e-4 < main_comb:
                selected = b0_winner
                counterfactual_adapted_flag = True

            # After verified selection, refit the winning hypothesis structure's parameters on
            # all already-paid real observations (charging evals) to avoid small-split parameter noise
            if ledger.remaining_evals("main") >= len(world.scopes):
                win_specs = {
                    sid: spec_by_id.get(selected.scope_mechanisms.get(sid, selected.mech_id), base_spec)
                    for sid in scope_ids
                }
                if len(set(sp.mech_id for sp in win_specs.values())) == 1:
                    refined = _fit_global_hypothesis(
                        world, next(iter(win_specs.values())), all_real_obs, ledger, "main",
                        selected.origin, arm_rng, parent_id=selected.parent_id, revision_op=selected.revision_op,
                    )
                else:
                    refined = _fit_per_scope_hypothesis(
                        world, win_specs, all_real_obs, ledger, "main", selected.origin, arm_rng,
                        fallback_hyp=selected, parent_id=selected.parent_id,
                        revision_op=selected.revision_op, is_elevated=selected.is_elevated,
                    )
                if refined is not None:
                    candidate_pool.append(refined)
                    selected = refined
        else:
            if ledger.remaining_verifications() > 0:
                ledger.charge_verification(1, note="verify_main_final")

        z_posteriors = tracker.export_posteriors()
        tracker_states = tracker.export_states()
        scheduler_trace = list(scheduler.trace)

    # ==================================================================
    # Final Auditable Evaluation (4 Separate Guarantee Accounts)
    # ==================================================================
    budget_summary = ledger.to_summary()
    metrics = evaluate_run_metrics(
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
        counterfactual_adapted_flag=counterfactual_adapted_flag,
        provenance_violations=provenance_violations,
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
        selected_hypothesis=_selected_hyp_to_dict(selected),
        final_z_posteriors=z_posteriors,
        scheduler_trace=scheduler_trace,
        diagnosis_trace=diagnosis_trace,
    )
