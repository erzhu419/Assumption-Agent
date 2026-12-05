# Hegel Machine U5 — Research Roadmap (North Star)

- **Project**: **Hegel Machine U5 — Tree-Level Stalactite–Stalagmite Bidirectional Duality (`Tree-as-a-Hypothesis` $\mathcal{H}_t$)**
- **Repo & Branch**: `git@github.com:erzhu419/Assumption-Agent.git` · branch `paper2/hegel-u5-tree-duality` (isolated worktree `.worktrees/hegel-u5-tree-duality`, branched cleanly from sealed Paper 1 `exp/hegel-u4-perf-t2400` at `48a8a5bf5`)
- **Hard Isolation Boundaries**:
  - Paper 1 (`exp/hegel-u4-perf-t2400` at `48a8a5bf5`) is **100% FROZEN / UNTOUCHED**.
  - Archived Paper 2 (`paper2/constructive-admissibility-rsi` at `45a6e9333`) is **100% FROZEN / UNTOUCHED**.
  - Route B (`Probe 3D` Dual-Channel High-Dim Constrained BO) is handed off cleanly to the separate `KG_op` project.

---

## 1. Core Scientific Thesis (First Principles — Layer-3 Architectural Law)

Our archived Paper 2 (`CAD_RSI`, 50,640 runs) and 3-domain / 4-layer ablation probes established a decisive architectural law:

> **Bidirectional Stalactite–Stalagmite Evolution fails when coupled at Layer 0 (raw state-action/coordinate points) or Layer 1 (flat single-task equations), because both channels collide head-on in the same parameter/sample space (causing negative transfer or trivial saturation by single-channel coverage). True orthogonal synergy emerges at Layer 3 — the Living Theory Tree $\mathcal{H}_t = (V_t, E_t, \mathcal{C}_t, \mathcal{W}_t, \mathcal{D}_t)$ of the Hegel Machine.**

In **Hegel Machine U5**, high-purity top-down human theoretical heritage (**Stalagmite**) and abundant low-purity continual empirical streams (**Stalactite**) meet strictly at the **living theory graph layer**:

1. **Stalagmite (Top-Down High-Purity Abstract Prior Tree $\mathcal{H}^{\text{prior}}$)**:
   - Supplies **abstract structural heritage** at $t=0$: unparameterized Concept Contract skeletons ($\mathcal{C}^{\text{prior}}$), limiting-case structural forms, and candidate Generalized Wormhole skeletons ($\mathcal{W}^{\text{prior}}$).
   - Strictly tagged `lifecycle_state="provisional_prior"` — **ZERO target-world numeric parameters, ZERO oracle family labels, ZERO ground-truth scope guards, ZERO blind execution trust**.
2. **Stalactite (Bottom-Up Abundant Low-Purity Continual Stream $\mathcal{D}_{\text{low}}$)**:
   - Operates on the **living tree topology** (never flat point-weight smashing!) through four dialectical operators:
     1. **Empirical-Bayes Prior-Trust Gating ($\rho_C \in [0, 1]$)** over MAP pooling prior precision $R_C$ and candidate concept/wormhole activation:
        $$\min_{\theta,\,\{\eta_d\}} \sum_{d \in \mathcal{S}_C} \sum_{i} \ell_{\text{Huber}}\!\left(\frac{\tilde{y}_{d,i} - f_d(\tilde{x}_{d,i};\,\theta,\eta_d)}{\tilde{\sigma}_{d,i}}\right) + \rho_C \bigl\|R_C(\theta - \mu_C)\bigr\|_2^2$$
        Automatically promotes valid priors ($\rho_C \to 1$) while shrinking/retiring adversarial or misspecified priors ($\rho_C \to 0$) for **provable Zero Negative Transfer**.
     2. **Robust Scope Carving & Limiting-Case Sublation**: Huber / trimmed-residual MDL screening carves explicit applicability guards $g_v(x)$ on over-broad classical priors under noisy + 10–15% heavy-tail outlier data, spawning high-field nonlinear child branches while **preserving the human prior intact as a zero-call limiting-case ancestor**.
     3. **Prior-Wormhole Revocation & Dynamic Revision Blanket Isolation**: False cross-domain analogies injected in $\mathcal{W}^{\text{prior}}$ are falsified and revoked inside the fault-audited `DynamicRevisionBlanket` with zero collateral forgetting on valid families.
     4. **Bidirectional Tree Synthesis**: Novel bottom-up families outside $\mathcal{H}^{\text{prior}}$ (`novel_wave`, `novel_surge`, anomalous exceptions) are lifted into new Concept Contracts and grafted cleanly alongside empirically verified human priors inside one unified living tree $\mathcal{H}_t$.

---

## 2. Anti-Cheating Equal-Prior-Information Benchmark Contract

To eliminate every confound discovered in Paper 1 & Paper 2:
- **6 Equal-Power Arms** (ALL external prior-enabled arms receive the **EXACT SAME** serialized $\mathcal{H}^{\text{prior}}$ heritage and identical canonical regularized numerical optimizer!):
  1. `U4_BottomUp_Empty` — Sealed Paper 1 `11_U4_FullHegel` starting from $\mathcal{H}_0 = \emptyset$ (unilateral bottom-up).
  2. `U5_RigidTopDown_Tree` — Prior tree trusted rigidly without Stalactite scope carving, wormhole revocation, or $\rho_C$ gating (unilateral top-down).
  3. `BarePrefix_WithPrior` — Equal human prior heritage serialized into prompt prefix.
  4. `FlatArchive_WithPrior` — Equal human prior contracts pre-loaded into flat per-domain archive (Layer 1 vs Layer 3 test!).
  5. `SelfRefine_WithPrior` — Equal human prior + 2-pass flat critique without genealogical tree.
  6. **`U5_BiDual_HegelTree`** — Full Layer-3 Stalactite–Stalagmite Living Tree ($\mathcal{H}_0 = \mathcal{H}^{\text{prior}}_{\text{provisional}}$ + $\rho_C$ gating + robust scope carving + wormhole revocation + blanket isolation + bottom-up concept lift).
- **4 Prior-Quality × Data-Purity Stress Regimes** (disjoint U5 seed range `20500100+`, zero overlap with sealed U4 seeds `20400100–20480100`):
  - `P1_ValidAbstractPrior`: valid abstract concept skeletons (no numeric params, no scope guards) + cold-start scarce (4-shot) episodes + returning limiting cases.
  - `P2_OutdatedPartialPrior`: classical limiting-case priors missing high-field breakdowns + 1 false cross-domain analogy wormhole.
  - `P3_AdversarialGarbagePrior`: 100% wrong/poisoned prior tree (**Hard Zero-Negative-Transfer Gate** vs `U4_BottomUp_Empty`!).
  - `P4_LowPurity_Outliers`: `P2_OutdatedPartialPrior` + 12% heavy-tail observation outliers (**Stalactite Robustness Gate**!).

---

## 3. Hard Falsifiable Kill-Gates & Milestone Sequence

- **Phase 0 (Current — Round 1 Blueprint Collision)**: Align mathematical formulation, equal-prior fairness contract, U4 engine hook points, and exact quantitative pass/fail gates with **ChatGPT Web `6 Pro` Max** (`hegel-next-gen-gpt`) BEFORE writing production U5 code.
- **Phase 1 (Offline / Zero-Token + Mock U5 Engine Build & Kill-Gate Sweep)**:
  - Implement clean modular U5 layer on top of real `m11_*` / `m12_*` engine (keeping all 63 existing U4 contract tests 100% green!).
  - Post-build forensic audit (`Codex read-only` + `6 Pro` review on pushed commit).
  - Run deterministic/mock 24-lineage × 6-arm × 4-regime kill-gate sweep:
    - **Gate G1 (`P1_ValidAbstractPrior`)**: `U5_BiDual_HegelTree` beats BOTH `U4_BottomUp_Empty` AND `FlatArchive_WithPrior` on cold-start/4-shot utility & zero-call closure (95% paired bootstrap CI strictly positive).
    - **Gate G2 (`P2_OutdatedPartialPrior`)**: `U5_BiDual_HegelTree` beats `U4_BottomUp_Empty`, `FlatArchive_WithPrior`, AND crushes `U5_RigidTopDown_Tree` (strictly positive CI, false wormhole revocation ≥ 90%, zero collateral forgetting on valid families).
    - **Gate G3 (`P3_AdversarialGarbagePrior` — Zero Negative Transfer)**: `U5_BiDual_HegelTree` matches `U4_BottomUp_Empty` within tight non-inferiority margin (≤ 1.0 pp degradation, CI crossing 0, prior retirement rate ≥ 95%), while `U5_RigidTopDown_Tree` and `FlatArchive_WithPrior` degrade sharply.
    - **Gate G4 (`P4_LowPurity_Outliers`)**: Under 12% heavy-tail outliers, Huber/trimmed-MDL U5 maintains high utility & scope-carving accuracy while non-robust U4/L2 baselines degrade significantly.
- **Phase 2 (Live Multi-Tier LLM Validation)**:
  - Only AFTER Phase 1 passes ALL 4 gates + Codex & `6 Pro` `check-pre-experiment` sign-off, run paired live LLM validation (`GPT-6-Luna` / `GPT-6.2-Sol` / `GPT-6.2-Astra`) using U4's isolated proposer bridge.
- **Phase 3 (Paper Handoff)**: Hand off to `paper-writing-relay` upon `code_stage_complete`.
