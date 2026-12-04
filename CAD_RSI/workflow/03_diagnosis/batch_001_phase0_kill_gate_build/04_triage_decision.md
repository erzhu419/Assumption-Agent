# Round 1 Triage Decision (`batch_001_phase0_kill_gate_build`)

- **Audited Commit**: `9695119e339dc6c7ab322788a455d4689e569316` (`paper2/constructive-admissibility-rsi`)
- **Codex Tier-1 Forensic Verdict**: `BLOCK` (`P0=11`, `P1=4`, `P2=1`)
- **Neon Triage Verdict**: **ACCEPT ALL 11 P0s + 4 P1s + 1 P2** (zero pedantry; every finding caught a genuine fairness, leakage, accounting, or mathematical defect that would invalidate Kill-Gate evidence).

## Approved Remediation Plan (Round 2: `batch_002_p0_fairness_and_math_remediation`)

### Shared Interface Hardening (`src/cad_rsi/types.py`, Neon direct edit)
- Add evaluator-only `PriorGroundTruth` dataclass; strip oracle fields (`true_valid_scopes`, `quality`, `mapping_corrupted`) from learner-facing `PriorContract` instances returned to arms.
- Add `q_id_level: str`, `is_certified: bool`, `scope_query_counts: dict[str, int]` fields (with safe defaults) to `RunResult`.

### Track 1 (`worlds-experts` — `worlds.py`, `data_matrix.py`, `priors_and_experts.py`, `test_worlds_and_data.py`)
- **[P0-1]**: Remove ALL `fit_mechanism` calls from `eval_constraint_violation` (use pure forward evaluation / analytic invariant checks / caller-provided reference predictions); add `Microworld.fit_call_count` counter + `reset_fit_counter()`.
- **[P0-4]**: Make learner-facing `MechanismSpec` IDs/descriptions opaque/anonymous under Gate A; add frozen surface text corpus for `B_FORMULA_RAG`; move `true_valid_scopes`, `prior.quality`, `mapping_corrupted`, and `is_composite_unseen` strictly to evaluator-side helpers (`world.get_prior_ground_truth(...)`, `world.is_unseen_composite(...)`).
- **[P0-6]**: Remove pre-assembled Gate C 3-primitive test targets from `base_candidate_library()`; expose shared label-blind dynamic composition helper `compose_mechanism_from_primitives(primitives)` usable by ALL arms within budget; keep Gate C target triples & full pair cliques absent from `ExpertGrammar`.
- **[P1-4]**: Align World C low-density scope metadata and make all declared `HistoryTransition` anomaly/scope signatures reachable from observable residual features.

### Track 2 (`bilevel-harness` — `solver_bilevel.py`, `baselines.py`, `metrics_and_gates.py`, `runner.py`, `run_kill_gate_smoke.py`, tests)
- **[P0-1]**: Charge EVERY `fit_mechanism` call through `BudgetLedger.charge_eval` (no uncharged constraint projections); verify `world.fit_call_count <= ledger.max_candidate_evals` in unit tests across all 7 arms.
- **[P0-2 & P1-3]**: Share budgeted scope-wise fitting, empirical screening, and cost-aware data-only active acquisition (`Var_M(y_hat(x)) / c_exp(x)`) across `A`, `B`, `D`, `E` (and scoped fitting under fixed constraints for `C`); score `E`'s scoped prior decisions by empirical compliance; log realized `scope_query_counts`.
- **[P0-3]**: Enforce exact `floor(b0_share * active_obs)` reservation, independent `B_0` RNG, reserved charged real validation split for finalist comparison & certification (`is_certified` derived strictly from validation check; no unvalidated post-refit).
- **[P0-4 & P0-5]**: Share identical exogenous RNG streams across Standard vs Gate A and across `F` vs `F_MINUS_TRAJECTORY`; remove all arm-authored `counterfactual_adapted` flags in favor of ONE uniform evaluator-side Gate B rule on changed tiles; actually execute & record trajectory operators in `F`.
- **[P0-7]**: Strict input validation (`<0` or nonfinite raises `ValueError`), explicit KKT primal+slackness check, verified constrained primal fallback for stiff boundaries, and constraint enforcement on point predictions.
- **[P0-8]**: Freeze predictive models BEFORE observing new real data (out-of-sample e-process), replace oracle `noise_std` with robust MAD empirical noise estimate + bounded Huberized e-factor valid under `LH`/`LL` outliers/bias, forbid releasing `UNKNOWN` before pair-specific crossing + diagnosis, keep `UNKNOWN` distinct from rejection.
- **[P0-9]**: Observable Stage-2 implementation & feature-permutation mapping checks (zero reading of `mapping_corrupted`), Stage-1 conjunction (`shadow_price AND residual > noise_floor`), pair-specific crossings only (never release untested tiles).
- **[P0-10]**: Multi-configuration acquisition mixture with explicit all-off floor $\eta_0$ using `Q_explore` (not grammar seed); wire `MetaScheduler` actions to genuinely route eval/query allocations using held-out validation unit-cost marginal gains.
- **[P0-11, P1-1, P1-2, P2]**: Error-controlled MI quadrature verifying raw inequalities before roundoff clip; strict unique-cell validation & exact small-$n$ sign-flip test; Holm-adjusted p-values driving gate statuses; Overall `GO` strictly requires Integrity `PASS` + all 4 Kill Gates `GO`; explicit `[SMOKE CHECK]` banner & full KG3/KG4 contrast tables.

## Next Step
Record Round 1 -> Open Round 2 -> Dispatch both warm Neon workers in parallel -> Re-run full tests + smoke -> Commit & Push -> Re-audit with Codex `read-only` -> Gate `check-pre-experiment` -> Run full multi-seed Kill-Gate Phase Diagram -> Send to ChatGPT `6 Pro` (`hegel-next-gen-gpt`).
