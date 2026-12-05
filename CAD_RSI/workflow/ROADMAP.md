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

### Phase 2.6 [COMPLETED — `HARD STOP & ARCHIVE` OF ORIGINAL PAPER 2 BIDIRECTIONAL SUPERIORITY CLAIM]
> **Final Dual-Model Ruling (`milestone_passed`, `goal_achieved: yes`, `disagreement_status: aligned`)**: Frozen audited build (`b2718ffa1`, `115/115` pytest, 3 Codex read-only audits `0 P0`, zero algorithm drift) completed both the **15,840-run dev `2×2`** (`seeds = 0..2`) and the **9,600-run unseen fresh-seed confirmation** (`seeds = [100..104]`, `600 paired cells / 15 clusters` per budget, `0d4a3bda9`).
> - **Pre-Registered Stop Trigger Fired**: `all_5_strict_passed = false`, `all_5_charter_plus_residual_passed = false` (C2/C3/C5 PASS; **C1 FAIL** `+0.452%` CI `[-0.000193, +0.000271]` IU $p=0.793$; **C4 FAIL** `+0.452%` CI `[-0.000202, +0.000272]` $p=0.793$). Pure data `A_fair_coverage` reproduced ~97.8% of `F`'s observed mean D/C increment over Huber `A_pure_data` (`+25.42%`) while attaining higher Discovery (`85.7%` vs `83.0%` at `N=72`; `77.3%` vs `74.0%` at `N=48`) and fewer evals (`51.1` vs `68.1`), and `F` vs `F_minus_trajectory` showed no positive gain (`498/600` vs `498/600` at `N=72`; `444/600` vs `445/600` at `N=48`).
> - **Disposition**: Stop patching immediately, archive original Paper 2's overall bidirectional superiority & trajectory-module claims cleanly on `paper2/constructive-admissibility-rsi`, and preserve all 6 verified methodological/diagnostic artifacts (fair coverage control confound detection, L2-vs-Huber estimator sensitivity forensics, parameter-sharing structural identity, untouched `val_obs` certification auditing, conditional predictable-betting e-process validity, and full negative/nuanced confirmation archive).

- [x] **Worker `worlds-experts`**: Implemented fair non-oracle `fit_loss="l2"|"huber"` linear & nonlinear fitters (`worlds.py`, `minimize_null_ramp` 432/432 bitwise unchanged) + unit/speed tests (`tests/test_bilevel_math.py`).
- [x] **Worker `bilevel-harness`**: Fixed `R8-P1-3` Option B parameter-sharing collapse, implemented training-side `b0_refit_top_k`, implemented zero-prior `ArmName.A_FAIR_COVERAGE`, fixed `R8-P1-1` / `R9-P1-1` within-regime IU + 40-regime Holm, hardened `R9-P1-2` integrity checks, and froze `R9-P1-3` 5-criterion confirmation evaluator (`baselines.py`, `metrics_and_gates.py`, `runner.py`, `tests/test_equal_budget_and_gates.py`).
- [x] **Codex Audits (Rounds 9–11) -> 15,840-Run Dev `2×2` + Forensics -> 9,600-Run Unseen Fresh-Seed Confirmation (`100..104`) -> GPT-6 Pro Final `HARD STOP & ARCHIVE` Convergence (`milestone_passed`)**.

### Phase 3 [NOT AUTHORIZED — ARCHIVED PER PRE-REGISTERED PHASE 2.6 STOP RULE]
- Expand label-blind combinatorial primitive space (`80–150` candidates, equal `max_evals=48`, strong residual-driven `A`), redesign `KG4` trajectory-causal ablation (`F` vs `F_minus`), add independent unseen microworlds & continuous `q_fid/q_sel` regimes, then scale to `NewtonBench` / `SciLaws-Bench`.

## Hard Guardrails (Never Violate)
1. **No Synthetic Self-Confirmation**: `DataProvenance.THEORY_SIMULATION` must raise an error if passed into empirical loss, likelihood, or SPRT/e-process validity updates.
2. **Strict Equal Budget**: Every arm shares identical `BudgetLedger` caps; `B_0` budget is carved *out of* Arm F's total budget, NEVER added on top!
3. **No Cheating Toward Arm F**: All arms must share the exact same candidate primitive universe, optimizer tolerances, and evaluation oracle; differences come strictly from each arm's declared mechanism.
4. **Honest Kill Discipline**: If any Kill Gate fails, report it transparently rather than tuning hyperparameters on test worlds to fake a win.
