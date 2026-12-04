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

### Phase 2: Bounded Multi-Seed Kill-Gate Phase Diagram Sweep & Dual-Model Verdict
- [ ] Run full pre-registered Phase Diagram across 3 Worlds × 4 Info-Quality conditions (`HH/HL/LH/LL`) × Identifiability sweep × 5 Prior Qualities × 7 equal-budget arms × Gate A/B/C across multiple deterministic seeds, sealing raw JSON/CSV ledger + SHA256 manifest.
- [ ] Evaluate all 4 hard Kill Gates honestly (paired bootstrap CIs + Holm correction).
- [ ] Commit & push results, send compact self-contained Go/Kill evidence package + pushed commit SHA back to **ChatGPT Web `6 Pro` (`hegel-next-gen-gpt`)** for post-build & results evaluation.
- [ ] Neon triage + Go/Pivot/Kill decision report to the user.

### Phase 3 (Conditional on Passing Kill Gates)
- Scale to deeper theorem proofs (non-trivial adaptive information-cost phase theorem beyond static $\kappa/\rho$), real scientific benchmarks (`NewtonBench` / `SciLaws-Bench`), and U4 lineage extension.

## Hard Guardrails (Never Violate)
1. **No Synthetic Self-Confirmation**: `DataProvenance.THEORY_SIMULATION` must raise an error if passed into empirical loss, likelihood, or SPRT/e-process validity updates.
2. **Strict Equal Budget**: Every arm shares identical `BudgetLedger` caps; `B_0` budget is carved *out of* Arm F's total budget, NEVER added on top!
3. **No Cheating Toward Arm F**: All arms must share the exact same candidate primitive universe, optimizer tolerances, and evaluation oracle; differences come strictly from each arm's declared mechanism.
4. **Honest Kill Discipline**: If any Kill Gate fails, report it transparently rather than tuning hyperparameters on test worlds to fake a win.
