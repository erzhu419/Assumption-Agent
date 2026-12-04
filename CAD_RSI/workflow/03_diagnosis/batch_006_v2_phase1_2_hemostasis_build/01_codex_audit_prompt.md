# Round 6 Forensic Code & Math Audit (Read-Only) — CAD-RSI Option 2 (`fa529ff98`)

Inspect the git diff `eeac4cc87..fa529ff98` inside `/home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI` (`CAD_RSI/src/cad_rsi/{solver_bilevel.py,baselines.py,metrics_and_gates.py,runner.py}` and `CAD_RSI/tests/{test_bilevel_math.py,test_equal_budget_and_gates.py}`).

**Scope Strictly Restricted to Concrete Code/Math/Fairness/Leakage Facts (DO NOT opine on big-picture paper strategy or invent off-roadmap thresholds).**

Verify these 6 concrete invariants directly against code, `git diff eeac4cc87..fa529ff98`, and fresh Python/pytest probes:

1. **Predictable Betting Composite-Null E-Process (`solver_bilevel.py`, `baselines.py`)**:
   - Are `(center, start, width, null_mean, lambda_b)` in `batch_betting_parameters` and `update_composite_null_batch` strictly $\mathcal{F}_{b-1}$-measurable (frozen BEFORE batch $b$'s first observation; ZERO peeking at batch $b$'s points/residuals, ZERO leaking of `b0_obs` or `THEORY_SIMULATION`)?
   - Does `E_{theta*}[E_B(lambda_b) | F_{b-1}] <= 1.0` hold strictly across `LH`, `LL`, and the worst-case protocol envelope (`bias=0.30, sd=0.30, outlier=0.18`) for all shipped fixed-design batch sizes (`m=3, 5, 6`)? Is there any subtle stopping-time or partial-tail flush violation?
   - Does `record_pre_batch_diagnostic_score` ever leak points from the currently open batch into that same batch's `lambda_b`?
2. **`B_0` Structural Scout Isolation, Accounting & Zero Baseline Weakening (`baselines.py`)**:
   - Does `_run_b0_isolated_branch` stay 100% isolated during exploration (own `b0_rng`, `b0_obs`, `b0_evals` carved strictly out of equal `max_obs_budget` and `max_candidate_evals`, zero $\mathcal{G}_t^\downarrow$ influence)?
   - Does Option A diagnostic routing strictly avoid feeding `b0_obs` into `tracker`?
   - Does Option B refitting on `all_train_obs = main_obs + b0_obs` run ONLY AFTER `tracker` closes, NEVER touch `val_obs`, and reconcile `world.fit_call_count == ledger.used_evals <= max_candidate_evals` 100% across all 7 arms and multiple `(N, evals, b0_share)` settings (`N=48/72`, `b0=25%/15%`)?
   - Compare `git diff eeac4cc87..fa529ff98 -- CAD_RSI/src/cad_rsi/baselines.py` for Arms `A, B, C, D, E`: confirm **ZERO weakening** of any single-sided baseline!
3. **3-Layer Certification & Zero Winner's Curse (`baselines.py`, `metrics_and_gates.py`)**:
   - Do all 7 arms share the exact same `_certify_frozen_finalists` logic? Is `val_obs` strictly untouched during training & finalist selection, charged cleanly via `ledger.charge_verification`, with ZERO post-certification refitting?
   - Verify `FAR_local`, `FAR_scope`, `FAR_global`, `uncertifiable`, `cert_precision`, and split Gate B metrics (`counterfactual_model_adaptation` vs `dialectical_revision_adaptation`) are mathematically exact and leak-free.
4. **Online Prequential `MetaScheduler` & Stage-1/2 Conflict Diagnosis (`solver_bilevel.py`, `baselines.py`)**:
   - Are prequential log predictive scores strictly computed BEFORE the newly queried observation `pt` enters `train_obs` or updates any model/mask?
   - Check the new `mapping_perm_rms` guard, `is_additive_bias` cross-scope guard, Stage-1 `diag_noise_scale` clamp `[0.05, 0.30]`, and solo-pair shadow price calculation: any oracle leakage, edge-case bug, or violation of charter Stage-1/2/3 contracts?
5. **Nested-Best-Single Cluster Bootstrap (`metrics_and_gates.py`)**:
   - Verify `compute_nested_cluster_regime_summary` genuinely re-selects the best single arm INSIDE each bootstrap replicate, handles exact $2^k$ sign-flip ($k \le 12$) accurately, and matches deterministic math.
6. **Full Regression Test Verification**:
   - Run `python3 -m pytest tests/ -v` and targeted adversarial probes.

End with a concise factual table of verified `P0` (blocking bug/leak/math invalidity/fairness violation), `P1` (important), `P2` (minor) items with exact `file:line` citations, and a final `PASS` or `BLOCK` verdict.
