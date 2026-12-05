# CAD-RSI Paper 2 Research Roadmap (North Star)

> **Owner**: Gemini Neon (Coordinator / Hub)  
> **Active Branch**: `paper2/constructive-admissibility-rsi` (`.worktrees/cad-rsi-paper2/CAD_RSI`)  
> **Web Audit Thread**: `hegel-next-gen-gpt` (ChatGPT Web `6 Pro` Max)  
> **Strict Scope Guard**: NEVER modify `Hegel Machine` U4 (`exp/hegel-u4-perf-t2400`) or parent-repo legacy files. All work lives exclusively under `CAD_RSI/`.

---

## North-Star Goal

Determine rigorously — via a **1-Week Minimal Falsifiable Kill-Gate** — **when, why, and under what information/prior regimes** bidirectional Constructive–Admissibility evolution $\mathfrak{G}_t = (\mathcal{G}_t^\downarrow, \mathcal{G}_t^\uparrow, \pi_t)$ beats the strongest single-sided baselines (`A..E`) without memorization cheating, while provably retaining recovery under bad priors ($B_0$, Theorem 1) and controlling false revision on valid scopes (SPRT/e-process Aufhebung, Theorem 2).

## Phase Plan (True While-Loop Execution)

### Phase 0: Charter, Frozen Interface & Core Kill-Gate Build (CURRENT — Entry: `PLAN_READY`)
- [x] Solidify `00_research_charter_and_kill_gate.md` & `src/cad_rsi/types.py` frozen API contract (Neon).
- [ ] Build 3 deterministic microworlds (World A/B/C + Gate C unseen compositions), 3D orthogonal info-quality data matrix $(q_{\mathrm{fid}}, q_{\mathrm{sel}}, q_{\mathrm{id}})$, 5 prior qualities, and 3 expert asset layers (Formula RAG, Gate A Formula-Stripped Grammar, Gate B Normal + Counterfactual Dialectical Trajectories) + unit tests (**Carbon Worker 1: `carbon-worlds-experts`**).
- [ ] Build Bi-Level variational Gibbs solver, dual-layer $B_0$ protection, 3-state scope-conditioned $z_k(\Omega)$, 3-stage conflict diagnosis + SPRT/e-process Aufhebung, joint $(M,z)$ MI active acquisition, 3-way meta-scheduler $\pi_t$, 7 strictly equal-budget arms (`A..F` + `F_minus_traj`), 4 guarantee accounts + 4 hard Kill-Gate evaluators, runner, smoke script & unit tests (**Carbon Worker 2: `carbon-bilevel-harness`**).
- [ ] Integrate, verify 100% pytest pass + fast smoke run (<15s).

### Phase 1: Mandatory Post-Build Forensic Audit Gate (BEFORE Running Full Kill-Gate Matrix!)
- [ ] Commit & push `paper2/constructive-admissibility-rsi`.
- [ ] Run **Codex `read-only` local forensic audit** checking: equal-budget integrity, zero provenance leakage (`THEORY_SIMULATION` isolated from real likelihood/SPRT), exact Gibbs/SPRT/MI math, Gate A/B/C zero leakage, no synthetic advantage for Arm F.
- [ ] Triage & fix any P0/P1 defects cleanly, re-verify tests, pass `loop_controller.py check-pre-experiment --experiment-tier pilot`.

### Phase 2: Bounded Multi-Seed Kill-Gate Phase Diagram Sweep & Dual-Model Verdict [COMPLETED — v1 FROZEN AS `KILL`]
- [x] Built, hardened across 4 Codex forensic audit rounds (`eeac4cc87`, `91/91` pytest, `2,612/2,612` fits ledger-reconciled), and passed `check-pre-experiment --experiment-tier pilot`.
- [x] Ran full 10,080-run pre-registered v1 Phase Diagram (`229cf69ea`, `GLOBAL_INTEGRITY_GATE = PASS`, `0` provenance violations).
- [x] Recorded honest v1 verdict **`Overall = KILL`** (`KG1..KG4` all `KILL`), while uncovering a cross-world **Phase Reversal along `q_fid`**: in `LOW q_fid` (`LH+LL`), `F` beat every single-sided baseline in **all 3/3 worlds** (`+22.1%`, `+39.8%`, `+34.3%`; nested 9-cluster 95% CI `[+0.00059, +0.00133]`, exact $2^9$ max-$p = 0.0078$), whereas in `HIGH q_fid` (`HH+HL`), `F` suffered negative return (`-11.8%` overall, `-33.7%` World A, `-23.8%` World C) due to `MetaScheduler` 83.5% `abstain`, `m=4` e-process sample starvation (`RejRecall=7.05%`), stale `G_cur` & `ROLE_MAPPING_ERROR` false blocks, and 8-point `B_0` fragmentation (`67.4%` of `F` runs).
- [x] ChatGPT Web `6 Pro` (`353e76628`) ruled **`REGIME PIVOT`** (`strategic_fork`: freeze v1 `KILL`, authorize conditional v2).

---

### Phase 2.5 [COMPLETED — `Conditional Fix / needs_targeted_fix`, Phase 3 NOT Authorized]
- [x] **Build & Audits (`1d0ea9737`, `103/103` pytest)**: Implemented Predictable Betting Composite-Null E-Process (`max E[E_B | F_{b-1}] <= 0.627` LH/LL, `<= 0.972` envelope across 210 settings), live `G_cur` + solo-pair shadow price, `B_0` structural scout (Option A diagnostic + Option B refit with active-constraint admissibility check), scale-invariant Student-t ($\nu=3$) `MetaScheduler`, 3-layer untouched `val_obs` certification, split Gate B metrics, and nested cluster orthogonal summaries. Passed 2 rounds of Codex read-only audits (`2,841/2,841` fits reconciled).
- [x] **15,120-Run Equal-Budget Hemostasis Ablation (`c14e6f480`, `GLOBAL_INTEGRITY_GATE = PASS`)**:
  - 3-layer certification slashed `FAR_global` ~30× (`30.6%–33.3% -> 0.56%–1.2%`) equally across all 7 arms (shared infrastructure win).
  - Self-falsified v1's `+51%` `LOW_q_fid` win (dropped to `-9.2% / -13.7%` upon Option B full-data refit; raw cell `world_a|outdated|LH|low|seed=2` jumped `heldout_mse_all: 0.0945 -> 12.4943` on identical global mechanism under non-robust L2 OLS).
  - `v2_A (N=48, b0=25%)` remained `KILL` (4/4); `v2_B (N=72, b0=25%, STANDARD)` ranked `F` tied #1 on D/C (`+5.95%`, CI crossing 0, `HIGH_q_fid +11.1%` CI crossing 0, `LOW_q_id +18.2%`, `LOW_q_sel +15.3%`, `F vs F_minus = 0.0000`).
- [x] **Round 8 Dual-Model Ruling (`bb7d6a19c`)**: ChatGPT Web `6 Pro` ruled **`Option 2 = Conditional Fix / needs_targeted_fix`** (caught 40-regime multiplicity bug `R8-P1-1`, `KG2` 70% retention-vs-recall clarification `R8-P1-2`, Option B parameter-sharing collapse `R8-P1-3`), authorizing **ONE final capped diagnostic + confirmation test (Option A)** before hard archive.

---

### Phase 2.6 (ACTIVE — ROADMAP_UPDATE: Option A Capped Final `2×2` Diagnostic + Fair Coverage Control + Fresh-Seed Confirmation Gate)
> **Human PI Directive**: Approved **Option A** (GPT-6 Pro's final capped diagnostic + independent confirmation test). If the independent fresh-seed confirmation gate fails ANY pre-registered criterion below, immediately stop patching and archive Paper 2!

**Pre-Registered Engineering & Diagnostic Scope (Frozen BEFORE Implementation):**
1. **Shared Fair Robust Huber Fitter (`worlds.py`, ALL arms identically)**:
   - Add `fit_loss: str = "l2" | "huber"` to linear and nonlinear prediction fitters using unified bounds, non-oracle MAD-based scale rule (`delta = 1.345 * sigma_hat`), unified small-sample ridge guard, and identical budget accounting across ALL arms.
   - **P0 GUARDRAIL**: `minimize_null_ramp` (`null_ramp is not None`) MUST remain 100% UNCHANGED regardless of `fit_loss`!
2. **Fix Option B Parameter-Sharing Collapse (`R8-P1-3`) & `Top-K` Refit (`baselines.py`, `K = 1` vs `K = 3`)**:
   - Explicitly preserve per-scope-parameter vs shared-parameter hypothesis class (`is_scope_wise` flag + `_hypothesis_structure_key`); never collapse a same-formula per-scope-parameter model into `_fit_global_hypothesis`.
   - Allow `b0_refit_top_k: int = 1 | 3` ranked strictly on training data (`b0_winner` + top `(K-1)` structurally distinct `b0_hyps` scored on `all_train_obs`, **ZERO `val_obs` touched**, every refit strictly budget-charged).
3. **Mandatory Fair Coverage Control (`ArmName.A_FAIR_COVERAGE`)**:
   - Pure data-only arm (ZERO priors, ZERO grammar, ZERO constraints, ZERO trajectory) receiving the EXACT SAME `b0_share` (`25%`), identical `_run_b0_isolated_branch` balanced scope exploration, identical `all_train_obs` fitting + Option B `Top-K` refit, and identical untouched `val_obs` 3-layer certification under identical total budget caps.
   - Directly tests whether `F`'s gain is genuinely bidirectional or merely generic scope coverage + refit.
4. **Fix 40-Regime Multiplicity Bug (`R8-P1-1`, `metrics_and_gates.py`)**:
   - Apply true Holm-Bonferroni correction across ALL present regimes (`p_holm_all_regimes`) and separately across the pre-specified complementary family (`p_holm_complementary`); require `p_holm_all_regimes < alpha_holm` before marking any regime `YES` or triggering `REGIME_CONDITIONAL`. Include `A_FAIR_COVERAGE` in `active_single_arms` whenever present AND report explicit `F_vs_A_fair_coverage` and `F_vs_best_charter_A_to_E` contrasts.
5. **Development `2×2` Diagnostic + Matched-Input Forensics (Dev Seeds `0, 1, 2`, `STANDARD`, `N=48` & `N=72, b0=25%`)**:
   - Matched-input paired causal check (`L2` vs `Huber` on identical training inputs & structural class, evaluated on clean holdout) + World B 3-step `Ret-vs-Disc` decomposition (Step 1 ranking -> Step 2 refit -> Step 3 final selection).
   - Full `2×2` (`L2 vs Huber` × `Top-1 vs Top-3`) across ALL 8 arms (`A..F`, `F_minus`, `A_fair_coverage`) at both `N=48, evals=100, b0=25%` and `N=72, evals=120, b0=25%`.
6. **ONE Pre-Registered Fresh-Seed Independent Confirmation Gate (Unseen Seeds `[100, 101, 102, 103, 104]` — Fixed Upfront, NO Adding Seeds!)**:
   - Select ONE winning `(fit_loss, b0_refit_top_k)` from the dev `2×2` (ONLY if dev `2×2` justifies confirmation; if dev `2×2` clearly fails -> route directly to GPT-6 Pro for hard stop/archive without wasting confirmation runs!).
   - Freeze code & pass Codex read-only audit (`0 P0`) BEFORE running confirmation.
   - **Hard Pre-Registered Continuation Criteria (ALL 5 required on fresh seeds `100..104`; otherwise STOP & ARCHIVE Paper 2)**:
     1. **Primary Endpoint (`N=72, b0=25%, STANDARD`, overall `F` vs best fair single-sided `max(A..E, A_fair_coverage)`)**: relative D/C gain **`>= +10%`** with nested cluster 95% CI lower bound **`> 0`**.
     2. **Non-Inferiority on Discovery**: `N=48` overall Discovery AND `N=72` `HIGH_q_fid` & `LOW_q_fid` Discovery satisfy non-inferiority (`CI_low >= -0.05` vs `A_pure_data`).
     3. **`KG2` Per-Bad-Prior Floor (`N=72, b0=25%`)**: ALL 3 bad priors (`correct_out_of_scope`, `outdated`, `wrong_plausible`) achieve `Retention >= 0.70` AND `Recovery >= 0.50`, with `FalseRev <= 0.05`.
     4. **Residual Bidirectional Gain over Fair Coverage Control**: `F` beats `A_fair_coverage` on `N=72` D/C with nested cluster 95% CI lower bound **`> 0`**.
     5. **Zero Integrity/Certification Regression**: `GLOBAL_INTEGRITY_GATE = PASS`, `world.fit_call_count == used_evals <= max_evals` 100%, `FAR_global <= 0.03`, `minimize_null_ramp` untouched, `val_obs` strictly untouched during selection.

- [ ] **Worker `worlds-experts`**: Implement fair `fit_loss="l2"|"huber"` linear & nonlinear fitters in `worlds.py` (with `minimize_null_ramp` bitwise-unchanged P0 guard), expose `is_scope_wise` / `A_FAIR_COVERAGE` in `types.py`, and add mathematical/robustness/null-ramp invariance unit tests in `tests/test_bilevel_math.py`.
- [ ] **Worker `bilevel-harness`**: Fix `R8-P1-3` Option B parameter-sharing collapse + implement training-side `b0_refit_top_k` (`1|3`) + implement `ArmName.A_FAIR_COVERAGE` in `baselines.py`; fix `R8-P1-1` 40-regime Holm + `A_FAIR_COVERAGE` contrasts in `metrics_and_gates.py`; thread `fit_loss` & `b0_refit_top_k` in `runner.py`; add full regression & equal-budget/invariance tests in `tests/test_equal_budget_and_gates.py`.
- [ ] **Codex Read-Only Audit -> Dev `2×2` + Matched Forensics -> (Conditional) Fresh-Seed Confirmation (`100..104`) -> GPT-6 Pro Final Stop/Go Verdict**.

### Phase 3 (Strictly Conditional on Passing ALL 5 Criteria of Phase 2.6 Fresh-Seed Confirmation Gate)
- Expand label-blind combinatorial primitive space (`80–150` candidates, equal `max_evals=48`, strong residual-driven `A`), redesign `KG4` trajectory-causal ablation (`F` vs `F_minus`), add independent unseen microworlds & continuous `q_fid/q_sel` regimes, then scale to `NewtonBench` / `SciLaws-Bench`.

## Hard Guardrails (Never Violate)
1. **No Synthetic Self-Confirmation**: `DataProvenance.THEORY_SIMULATION` must raise an error if passed into empirical loss, likelihood, or SPRT/e-process validity updates.
2. **Strict Equal Budget**: Every arm shares identical `BudgetLedger` caps; `B_0` budget is carved *out of* Arm F's total budget, NEVER added on top!
3. **No Cheating Toward Arm F**: All arms must share the exact same candidate primitive universe, optimizer tolerances, and evaluation oracle; differences come strictly from each arm's declared mechanism.
4. **Honest Kill Discipline**: If any Kill Gate fails, report it transparently rather than tuning hyperparameters on test worlds to fake a win.
