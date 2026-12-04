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

### Phase 2.5 (ACTIVE — ROADMAP_UPDATE: Option 2 `v2 Phase 1–2` Safe Non-Degradation & Hemostasis Gate)
> **Human PI Directive**: Before scaling to full v2 Phase 3 (80–150 combinatorial search space + unseen worlds), FIRST execute **Option 2 (v2 Phase 1–2)** on the existing 3 microworlds to prove that the `HIGH q_fid` negative-return tax, `KG2` rejection starvation, and `31%` Certification FAR can be cleanly eliminated **without** weakening any single-sided baseline or compromising anytime validity / provenance isolation.
> **Core Thesis Update**: *Regime-Conditioned Constructive–Admissibility Evolution* — a scientific RSI should achieve **Safe Non-Degradation** in clean high-fidelity regimes (`HH+HL` ≈ 0 negative return vs pure data `A`) while preserving/amplifying net gain in noisy/contaminated/low-identifiability regimes (`LH+LL`), with provably anytime-valid bad-prior release and honest 3-layer certification.

**Pre-Registered Option 2 Hemostasis Pass/Fail Gate (Frozen BEFORE Implementation):**
1. **`GLOBAL_INTEGRITY_GATE = PASS`**: `0` provenance violations, `world.fit_call_count == ledger.used_evals <= max_candidate_evals`, `B_0` strictly carved out of `F`'s equal budget, zero weakening of `A..E`.
2. **Safe Non-Degradation (`HIGH q_fid` Hemostasis)**: Eliminate the bulk of `F`'s `-11.8%` `HIGH q_fid (HH+HL)` deficit (target: within `[-3%, +∞)` parity vs best single arm on D/C, and World A/C deficits cut dramatically), **while preserving the cross-world `LOW q_fid (LH+LL)` win (`>= +15%` D/C, nested cluster 95% CI `> 0`, 3/3 worlds positive)**.
3. **Anytime-Valid `KG2` Power**: Upgrade `SequentialValidityTracker` to **Predictable Betting Composite-Null E-Process** ($\lambda_b \in \mathcal{F}_{b-1}$, fixed `m=3` for `<=2`-param priors and `m=4` for `>=3`-param priors, zero partial-tail flush, exact `E[E_B | F_{b-1}] <= 1.0` verified analytically & via MC under `LH/LL/envelope`), fix stale `G_cur` & false `ROLE_MAPPING_ERROR` blocks -> target **`RejRecall >= 70%`** (at `N=72`, major jump even at `N=48`) with **`FalseRev <= 5%`** and `Recovery >= A_pure_data`.
4. **3-Layer Certification (`Local / Scope / Global`)**: Shared equally across ALL 7 arms; separate selection from independent confirmation (`val_obs`), require multi-scope coverage + per-scope NMSE + UCB check -> slash **`FAR_global`** from `~31%` down to `<= 10–12%` with honest `uncertifiable` reporting.
5. **Equal-Budget Sensitivity Ablation**: Run pre-registered ablation across `(N=48, b0=25%)`, `(N=72, b0=25%)`, and `(N=72, b0=15%)` (equal across ALL 7 arms), audit via Codex `read-only`, then route to GPT-6 Pro (`hegel-next-gen-gpt`) for the Phase 3 Go/No-Go decision.

- [ ] **Worker `bilevel-harness`**: Implement Predictable Betting Composite-Null E-Process (`solver_bilevel.py`), fix `G_cur` staleness + `ROLE_MAPPING_ERROR` false blocks + scale-invariant online prequential `MetaScheduler` + `B_0` structural scout (Option A diagnostic routing + Option B full-data refit) + 3-layer `_certify_frozen_finalists` (`baselines.py`) + mathematical validity/power tests (`tests/test_bilevel_math.py`).
- [ ] **Worker `worlds-experts`**: Implement 3-layer certification diagnostics (`FAR_local`, `FAR_scope`, `FAR_global`, `uncertifiable`), split Gate B metrics (`counterfactual_model_adaptation` vs `dialectical_revision_adaptation`), strict nested-best-single cluster bootstrap + per-world orthogonal regime summary (`metrics_and_gates.py`), updated Markdown report (`runner.py`), and regression tests (`tests/test_equal_budget_and_gates.py`).
- [ ] **Codex Forensic Audit -> Hemostasis Ablation Sweep -> GPT-6 Pro Verdict -> User Phase 3 Go/No-Go Checkpoint**.

### Phase 3 (Conditional on Passing Phase 2.5 Option 2 Hemostasis Gate)
- Expand label-blind combinatorial primitive space (`80–150` candidates, equal `max_evals=48`, strong residual-driven `A`), redesign `KG4` trajectory-causal ablation (`F` vs `F_minus`), add independent unseen microworlds & continuous `q_fid/q_sel` regimes, then scale to `NewtonBench` / `SciLaws-Bench`.

## Hard Guardrails (Never Violate)
1. **No Synthetic Self-Confirmation**: `DataProvenance.THEORY_SIMULATION` must raise an error if passed into empirical loss, likelihood, or SPRT/e-process validity updates.
2. **Strict Equal Budget**: Every arm shares identical `BudgetLedger` caps; `B_0` budget is carved *out of* Arm F's total budget, NEVER added on top!
3. **No Cheating Toward Arm F**: All arms must share the exact same candidate primitive universe, optimizer tolerances, and evaluation oracle; differences come strictly from each arm's declared mechanism.
4. **Honest Kill Discipline**: If any Kill Gate fails, report it transparently rather than tuning hyperparameters on test worlds to fake a win.
