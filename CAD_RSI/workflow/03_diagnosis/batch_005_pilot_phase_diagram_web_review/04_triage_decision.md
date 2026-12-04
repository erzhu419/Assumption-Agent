# Round 5 Triage Decision — CAD-RSI v1 Freeze (`KILL`) & Conditional `Regime-Pivot v2` Strategic Fork

- **Date (UTC)**: `2026-12-04`
- **Frozen v1 Code Commit**: `eeac4cc877d7f1130bae29451e4cdb684ecff4cf` (`91/91` pytest passing, `2,612/2,612` fits ledger-reconciled)
- **Sealed v1 10,080-Run Results Commit**: `229cf69eaa5f8d1e577b45a95cd4ce7da11cb7a4` (`GLOBAL_INTEGRITY_GATE = PASS`, `Overall = KILL`)
- **Tier-2 Reviewer**: ChatGPT Web `6 Pro` (`hegel-next-gen-gpt`, `elapsed=311.6s`, `24,109 chars`, `model_downgrade_suspected=false`)
- **Tier-2 Verdict**: `strategic_fork` (`Overall v1 = KILL`, `Strategic = REGIME PIVOT`, `v2_research_authorized = true`, `v1_paper_ready = false`)
- **PI (Neon) Decision**: **ACCEPT `strategic_fork` -> Freeze v1 `KILL` permanently & Pause for User Authorization of `Regime-Pivot v2`**

---

## 1. Immediate Execution of GPT-6 Pro's Priority #1 Audit (Cluster-Level Statistical Verification)

Before finalizing triage, Neon immediately verified GPT-6 Pro's **Statistical P0** (whether the `LOW q_sel` `+51.0%` phase reversal was a pseudo-replication or single-world artifact across `n=720` pooled cells) using strict **per-world heterogeneity**, **nested best-single-arm selection inside every bootstrap replicate**, and **exact $2^9 = 512$ cluster sign-flip tests** on local `results.jsonl`:

### 1A. Per-World Heterogeneity (`LOW q_sel` vs `HIGH q_sel`)
`F_full_bidirectional` beats EVERY single-sided baseline (`A, B, C, D, E`) in **all 3 out of 3 worlds** under `LOW q_sel (LH + LL)`:

| World (`n=240` cells/world) | `LOW q_sel`: `F` D/C (Disc, Ret) | `LOW q_sel`: Best Single (Disc, Ret) | `LOW q_sel` Rel Gain | `HIGH q_sel` Rel Gain |
| :--- | :--- | :--- | ---: | ---: |
| `world_a_dynamics` | **0.00360** (0.258, 0.454) | `A_pure_data`: 0.00295 (0.217, 0.250) | **+22.1%** (Ret **+81.6%**) | -33.7% |
| `world_b_eos` | **0.00424** (0.300, 0.508) | `B_formula_rag`: 0.00304 (0.242, 0.279) | **+39.8%** (Ret **+82.1%**) | **+11.5%** |
| `world_c_growth` | **0.00173** (0.125, 0.271) | `D_expert_grammar`: 0.00129 (0.104, 0.175) | **+34.3%** (Ret **+54.9%**) | -23.8% |

### 1B. Strict Nested-Best-Single Cluster Bootstrap & Exact $2^9$ Sign-Flip (`LOW q_sel`)
- **9 `(world, seed)` clusters** (`F > in-cluster best single` on `7/9` clusters):
  - Nested-Best-Single 95% CI (re-selecting `max(A,B,C,D,E)` inside each of 5,000 bootstrap draws): **`[+0.00059, +0.00133]`** (observed `+0.00108`, strictly `> 0`).
  - Exact $2^9 = 512$ sign-flip $p$-values vs EVERY single-sided arm:
    - vs `A_pure_data`: **`p = 0.0078`**
    - vs `B_formula_rag`: **`p = 0.0039`**
    - vs `C_static_constraints`: **`p = 0.0039`**
    - vs `D_expert_grammar`: **`p = 0.0078`**
    - vs `E_expert_trajectory`: **`p = 0.0078`**
    - Intersection-union max-$p$ across all 5 baselines: **`p = 0.0078 < 0.01`**.
- **60 `(world, gate, prior)` clusters** Nested-Best-Single 95% CI: **`[+0.00028, +0.00167]`** (strictly `> 0`).
- **Conversely, `HIGH q_sel (HH + HL)`**: 60-cluster Nested-Best-Single 95% CI is **`[-0.00237, -0.00018]`** (strictly `< 0`, driven by Worlds A & C `-33.7%` and `-23.8%` where `F`'s 7%-recall e-process + 8-point `B_0` bottleneck severely underfit!).

**Priority #1 Conclusion**: The `LOW q_sel` phase reversal is **statistically genuine and cross-world consistent (3/3 worlds, exact cluster max-$p = 0.0078$)**, NOT a single-world or pseudo-replication artifact — **AND** GPT-6 Pro is still right that 3 deterministic microworlds are exploratory; true confirmation requires unseen worlds and continuous `q_sel` regimes in v2.

---

## 2. Point-by-Point Neon Triage of GPT-6 Pro's Findings (`3 P0, 6 P1, 4 P2`)

| ID | Severity | GPT-6 Pro Finding | Neon Triage Verdict & Concrete v2 Action |
| :--- | :---: | :--- | :--- |
| `V1-P0-1` | **P0** | All 4 pre-registered v1 Kill Gates triggered `KILL`; v1 universal superiority claim is falsified and cannot enter paper stage. | **ACCEPT.** Freeze `eeac4cc87` + `229cf69ea` permanently as v1 `KILL`. Pivot thesis to **Regime-Conditioned CAD-RSI** (learn *when* to construct, exclude, coordinate both, explore via `B_0`, or revert to pure data). |
| `V1-P0-2` | **P0** | `n=720` pooled cells != 720 independent units; need cluster-level + nested-best-single verification and new unseen-world confirmation. | **PARTIALLY CLOSED / KEEP OPEN FOR V2.** Priority #1 verified 3/3 worlds (`+22%` to `+40%`) & exact $2^9$ max-$p = 0.0078$. Keep open to add nested cluster inference into `metrics_and_gates.py` + unseen worlds & continuous `q_sel` in v2 Phase 4. |
| `V1-P0-3` | **P0** | `Certification FAR ~30–33%` across all 7 arms due to `val_obs` inheriting `LH/LL` selection bias. | **ACCEPT.** Split validation into 3 explicit layers (`Local Validation`, `Scope Validation`, `Global OOD Confirmation`) and report `FAR_local`, `FAR_scope`, `FAR_global` + explicit `uncertifiable` state when coverage is insufficient. |
| `V1-P1-1` | **P1** | `MetaScheduler` chose `abstain` 83.5% of steps (`bidirectional = 0.03%`) due to unnormalized cross-action scales and fixed `delta=0.015`. | **ACCEPT.** Refactor to 4 decoupled control layers (`Information Diagnosis -> Dual Growth Operators -> Sequential Conflict Resolution -> Regime-Aware Meta-Control`) with scale-invariant normalized gains $S_a = \widehat{\Delta L}_a / (\widehat{\sigma}_{\mathrm{paired}} + \varepsilon) - \lambda_c \hat{c}_a$ and principled fallback routing. |
| `V1-P1-2` | **P1** | Composite-null e-process severely underpowered at `N=48` (`RejRecall = 7.05%`, `FalseRev = 0.0%`). | **ACCEPT.** Implement **predictable betting composite-null e-process** ($\lambda_b \in \mathcal{F}_{b-1}$, preserving Ville's anytime validity), test `m=2,3,4` under worst-case contamination proof/simulation, and run equal-budget sensitivity sweep (`N=48` vs `N=72`, `b0_share=25%` vs `15%` across ALL 7 arms). |
| `V1-P1-3` | **P1** | `B_0` forced to fit 3-scope nonlinear law on 8 points (`2.7/scope`) and directly compete for final selection (`67.4%` of `F` runs). | **ACCEPT.** Re-architect `B_0` as a **Structural Novelty & Disagreement Scout**: Option A (mandatory) routes `B_0`-vs-`main` disagreement as targeted scope diagnostic triggers for `main`; Option B (conditional) enters `m_b0` structure into `main` candidate registry for full-data refit + independent confirmation (never reusing `val_obs` as final confirmation). |
| `V1-P1-4` | **P1** | Small ~13-spec library exhausted in `27.6/100` evals by `A_pure_data`, degenerating `KG3`. | **ACCEPT.** Expand label-blind combinatorial primitive space to $|\mathcal{H}| \approx 80\text{–}150$ (with scaling sweep `{13, 48, 96, 192}`) under shared `max_evals = 48` (strictly including `B_0` inside `F`'s 48), while **strengthening `A_pure_data`** with residual-driven stepwise primitive search (hard ban on weakening `A`). |
| `V1-P1-5` | **P1** | `F` vs `F_minus_trajectory` differed on only `6/1,440` cells (`0.0000` on `KG4`) because pre-trajectory generic screen solved the small library first. | **ACCEPT.** Redesign `KG4` as a true **Trajectory-Causal Ablation** where `F` uses historical revision operators and `F_minus` uses residual-driven generic revision under identical library/budget, with explicit operator execution & lineage logging and zero formula leakage. |
| `V1-P1-6` | **P1** | `metrics_and_gates.py:264` zeroed `counterfactual_adapted` for `origin == "b0_explore"`, conflating model adaptation with dialectical revision. | **ACCEPT.** Split cleanly into `counterfactual_model_adaptation` and `dialectical_revision_adaptation`. |
| `V1-P2-1..4` | **P2** | Independent unseen worlds, continuous `q_sel` regime generalization (anti-lookup-table gate), `FAR_local/scope/global` breakdown, search scaling efficiency curves. | **ACCEPT for v2 Phases 3–4.** |

---

## 3. Strategic Fork Presented to Human PI (User)

Round 5 hits **BOTH** a genuine **`strategic_fork`** (v1 `KILL` -> `Regime-Pivot v2`) **AND** the configured **>4-round human check-in** (`rounds_since_human_ack = 5 > 4`). Per `research-relay-workflow`, we cleanly record Round 5, preserve v1 immutable on `paper2/constructive-admissibility-rsi`, and pause for the user's explicit authorization among:
1. **Option 1 (Recommended — Authorize `Regime-Pivot v2`)**: Update `workflow/ROADMAP.md` to **Regime-Conditioned CAD-RSI v2** and execute GPT-6 Pro's 3-phase surgical sequence (Phase 1: Nested cluster stats + 3-layer certification; Phase 2: Predictable betting e-process + decoupled `MetaScheduler` + `B_0` structural scout + `N=48/72` equal-budget ablation; Phase 3: Label-blind `80–150` combinatorial space + strong residual-guided `A` + trajectory-causal `KG4`), with Codex forensic audit before running v2 confirmation.
2. **Option 2 (Scope-Slimmed v2 — Focus First on `KG1 + KG2 + B_0` Only)**: Run ONLY v2 Phases 1–2 (`N=48` vs `72`, predictable betting e-process, `B_0` structural scout, 3-layer certification) on the existing 3 worlds first to prove `RejRecall >= 70%`, `FalseRev <= 5%`, `FAR_global` controlled, and `HH/HL` parity + `LH/LL` win before expanding the combinatorial space for `KG3/KG4`.
3. **Option 3 (Hard Kill / Archive Paper 2)**: Accept v1 `KILL` + `LOW q_sel` exploratory finding as an internal research memo and stop Paper 2 investment here.
