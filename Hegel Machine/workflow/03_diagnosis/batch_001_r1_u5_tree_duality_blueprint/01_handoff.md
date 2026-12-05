# Round 1 Architectural & Mathematical Blueprint Collision: Hegel Machine U5 (Layer-3 Tree-Level Stalactite–Stalagmite Duality)

- **Repo**: `https://github.com/erzhu419/Assumption-Agent` (SSH: `git@github.com:erzhu419/Assumption-Agent.git`)
- **Active Branch**: `paper2/hegel-u5-tree-duality` (branched directly from sealed Paper 1 `exp/hegel-u4-perf-t2400` at `48a8a5bf5`; Paper 1 and archived `CAD_RSI` at `45a6e9333` remain 100% untouched)
- **Target Goal**: Stress-test the exact mathematical formulation, equal-prior-information fairness contract, U4 engine integration points, and Phase-1 falsifiable Kill-Gates **BEFORE** writing U5 production code.

---

## 1. Why We Pivoted Here: Empirical 4-Layer Coupling Law

After cleanly archiving `CAD_RSI` (`45a6e9333`, where `A_fair_coverage` reproduced `97.78%` of `F`'s D/C increment on a small ~10-template space), we ran a controlled 10-seed cross-domain & cross-layer diagnostic ladder to identify **where** Stalactite (abundant low-purity data → constraints/admissibility) + Stalagmite (scarce high-purity expert priors/demos → structural objectives) genuinely produces non-trivial, confound-free gains:

| Coupling Layer | Tested Experiment | Result vs Strongest Fair Baseline | Diagnosis |
|---|---|---|---|
| **Layer 0** (raw points/actions/50D coords) | Offline Safe IRL (`SafePointNav`, MuJoCo `Reacher-v5`); 50D Isotropic KRR BO | **Failed / Negative Transfer**: `0.0%` safe success in R2 outdated expert; `-79.8%` in 50D isotropic BO | Both channels collide pointwise in raw coordinate/action space |
| **Layer 1** (flat single-task equations) | `CAD_RSI` (archived); Strict-OOD Gray-Box SR (`AeroDrag`/`Enzyme`/`DuffingVdP`) | **Saturated / Fragile**: `+0.45%` vs `A_fair_coverage`; linear-in-basis misspecification cancelled by simple `HardLock` | Flat single-task fitting lacks genealogical scope/abstraction separation |
| **Layer 1.5** (sparse constraint manifold) | 50D Non-Convex Ring (`vol=0.007%`) + Non-Poly Trig (`vol=1.68%`) with Empirical-Bayes gated Co-Kriging *(handed off to separate `KG_op` project)* | **Strong Pass**: **`+148.8%`** vs feature-parity `HighFiOnly_SparseQuad_TR`, **`6.55×`** vs `HardFilter` under R2 shifted bias (`9/10` seeds), **`ρ=0.000` zero negative transfer** under R3 garbage low-fi | Lifting out of raw coordinates + empirical-Bayes shrinkage unlocks genuine sample-complexity separation |
| **Layer 2** (abstract world model + invariant goal) | Exact same `SafePointNav` data lifted to learned safe world model + terminal goal invariance vs identical-WM Layer-0 path imitation | **Strong Lift on PointNav**: R1 `16.4% → 91.25%` (`+58.75 pp`, `10/10`); R2 outdated unsafe expert **`0.0% → 54.37%` at `cost=0.000`** (`10/10`) *(Reacher-v5 exposed trivial resting-velocity `qvel=0` invariance trap)* | Decoupling abstract intent from low-level trajectory eliminates pointwise conflict |
| **Layer 3** (**Hegel Machine U4 Living Theory Tree $\mathcal{H}_t$**) | Confound-free 12-episode non-stationary continual stream (blind to family labels; fair unilateral `Layer3_BottomUp_U4_Split` with identical scope carving) | **Strong Pass in BOTH Regimes**: R1 **`1.64×`** lower NMSE vs `Layer1_FlatPrior` (`0.0675` vs `0.1110`, `9/10`, CI `[+0.017,+0.072]`) & **`1.95×`** vs unilateral U4 (`0.1316`); R2 misspecified prior **`2.09×`** lower NMSE vs unilateral U4 (`0.0630` vs `0.1316`, `8/10`, CI `[+0.012,+0.125]`), **`5.05×`** vs `Layer1_FlatPrior` (`0.3183`), `4.0×` better 5-shot cold-start, `25.6×` better limiting-case return! | **True structural home for Hegel Machine U5** |

**Strategic Decision**: Build **Hegel Machine U5** directly atop our sealed, battle-tested **Paper 1 Hegel Machine U4 engine** (`63/63` baseline contract & benchmark tests currently green in the new worktree), instead of creating another toy synthetic sandbox.

---

## 2. Exact U4 Engine Hook Points Already Present in Repo (`48a8a5bf5`)

Rather than rewriting a living-tree engine, U5 extends the exact sealed U4 modules in `Hegel Machine/`:
- `src/hegel_machine/cognition/m11_contracts.py` (2,513 lines): `ConceptContract` (already carries `concept_id`, `body_ir`, `parameter_names/values/constraints`, `applicability_guard`, `preservation_contract`, `epistemic_status`, `scope_tier`, `lifecycle_state`, `minted_by`, `metadata`), `GeneralizedWormhole` (`morphism_kind`, `input_mapping`, `output_mapping`, `applicability_guard`, `permission_tier`, `epistemic_status`), `TheoryNode` (`layer_role`, `scope_guard`, `parent_node_ids`, `child_node_ids`, `limiting_case_of`, `epistemic_level`).
- `src/hegel_machine/cognition/m11_theory_state.py` (7,697 lines): `GlobalTheoryState` (`register_concept_node`, `revise_concept_version`, `revoke_wormhole`, `fit_symbolic_regularized`, `fit_joint_shared_mechanism`, MAP pooling with prior precision $R_C$, Schur-complement identifiability screening, bit-calibrated MDL).
- `src/hegel_machine/cognition/m11_revision_blanket.py` (2,084 lines): `DynamicRevisionBlanket` + `audit_blanket_with_fault_injection`.
- `src/hegel_machine/cognition/m11_dialectical_engine.py` (11,782 lines): `DialecticalRevisionEngine` (`evaluate_zero_call_closure_gate`, `evaluate_candidate`, `hegel_step`).
- `scripts/u4_benchmark_worlds.py`, `scripts/u4_external_baselines.py`, `scripts/run_u4_empowered_dialectical_benchmark.py`.

---

## 3. Proposed Hegel Machine U5 Architecture (Layer-3 Bidirectional Tree Duality)

### 3.1 Conceptual Separation (What Paper 1 U4 Lacks vs What U5 Adds)
- **Sealed Paper 1 (`U4`)**: Unilateral **bottom-up** living tree starting from $\mathcal{H}_0 = \emptyset$ on clean/moderate-Gaussian streams. Pays a steep cold-start / scarce-shot tax before enough abundant domains accumulate to elevate Concept Contracts and Wormholes.
- **Hegel Machine U5 (`BiDual Tree`)**: Couples a **Top-Down High-Purity Human Abstract Prior Tree** ($\mathcal{H}^{\text{prior}}$, **Stalagmite**) with a **Bottom-Up Abundant Low-Purity Empirical Stream** ($\mathcal{D}_{\text{low}}$, **Stalactite**) strictly at the living-graph level $\mathcal{H}_t$:

1. **M1 — Provisional Top-Down Prior Heritage ($\mathcal{H}^{\text{prior}}$)**:
   - Seeded into $\mathcal{H}_0$ with `minted_by="human_prior_tree"`, `lifecycle_state="provisional_prior"`, `permission_tier="trial_only"` (NEVER auto-trusted for blind zero-call execution until empirically grounded!).
   - Contains ONLY **abstract structural heritage**: unparameterized Concept Contract IR skeletons ($\mathcal{C}^{\text{prior}}$) + candidate structural morphism/wormhole hypotheses ($\mathcal{W}^{\text{prior}}$).
   - **Strict Anti-Leakage Rule**: ZERO target-world numerical parameter values, ZERO hidden family IDs, ZERO ground-truth scope cutoffs $u_c / z_c$.
2. **M2 — Empirical-Bayes Prior-Trust Gating ($\rho_C \in [0, 1]$) & Retirement (Zero Negative Transfer)**:
   - Extend MAP pooling (Paper 1 Eq. 1) with an empirical-Bayes trust scalar $\rho_C \in [0, 1]$ per provisional prior contract/wormhole:
     $$\min_{\theta,\,\{\eta_d\}} \sum_{d \in \mathcal{S}_C} \sum_{i} \ell_{\text{rob}}\!\left(\frac{\tilde{y}_{d,i} - f_d(\tilde{x}_{d,i};\,\theta,\eta_d)}{\tilde{\sigma}_{d,i}}\right) + \rho_C \bigl\|R_C(\theta - \mu_C)\bigr\|_2^2$$
   - Online evidence gates lifecycle transitions:
     - `provisional_prior → verified_active` ($\rho_C \to 1$) when held-out/within-batch bit-calibrated NLL-MDL strictly beats scratch alternatives;
     - `provisional_prior → retired_prior` ($\rho_C \to 0$) when residuals/MDL falsify the prior across episodes — **guaranteeing Zero Negative Transfer under 100% adversarial/garbage priors**.
3. **M3 — Robust Low-Purity Stalactite Scope Carving & Limiting-Case Preservation**:
   - Low-purity passive batches contain **10–15% heavy-tail outliers** (chaotic/corrupted telemetry).
   - Replace fragile L2-only residual screening with **Huber / trimmed-NLL-MDL** (explicitly matched on an equal-robustness `U4_BottomUp_Robust` control so we never confound Huber loss with Layer-3 tree duality!).
   - When abundant low-purity data exposes an out-of-scope high-field breakdown (e.g., $u > u_c$ quadratic hinge or $z > z_c$ local exception) on an over-broad classical prior law, Stalactite **carves the explicit scope guard $g_v(x)$**, spawns the high-field child branch, and **keeps the classical prior alive as a zero-call `limiting-case` ancestor**.
4. **M4 — False-Wormhole Revocation, Blanket Isolation & Bottom-Up Concept Graft**:
   - False top-down analogy wormholes in $\mathcal{W}^{\text{prior}}$ are audited and revoked inside `DynamicRevisionBlanket` (`revoke_wormhole`) with zero collateral forgetting on valid sibling families.
   - Novel mechanisms outside $\mathcal{H}^{\text{prior}}$ (`novel_wave`, `novel_surge`, `temporal_drift`) are elevated bottom-up into new Concept Contracts and grafted cleanly alongside verified human priors in $\mathcal{H}_t$.

---

## 4. Proposed Anti-Cheating Benchmark Matrix & Falsifiable Kill-Gates

### 4.1 Equal-Prior-Information Arms (ZERO Hidden Information Advantage!)
All external prior-enabled baselines receive the **EXACT SAME serialized $\mathcal{H}^{\text{prior}}$ heritage** and share the **identical canonical numerical optimizer** (and identical Huber robustness in `P4`!):
1. `U4_BottomUp_Empty` — Sealed Paper 1 `11_U4_FullHegel` ($\mathcal{H}_0 = \emptyset$)
2. `U4_BottomUp_Robust` — Same unilateral bottom-up U4 ($\mathcal{H}_0 = \emptyset$) + **identical Huber/trimmed-MDL loss** (eliminates Huber-vs-L2 confound in `P4`!)
3. `U5_RigidTopDown_Tree` — Same $\mathcal{H}^{\text{prior}}$ trusted rigidly without Stalactite scope carving, wormhole revocation, or $\rho_C$ retirement
4. `BarePrefix_WithPrior` — Equal $\mathcal{H}^{\text{prior}}$ serialized into prompt prefix
5. `FlatArchive_WithPrior` — Equal $\mathcal{H}^{\text{prior}}$ pre-loaded into flat per-domain archive (Layer 1 vs Layer 3 test!)
6. `SelfRefine_WithPrior` — Equal $\mathcal{H}^{\text{prior}}$ + 2-pass flat critique
7. **`U5_BiDual_HegelTree`** — Full Layer-3 Stalactite–Stalagmite Living Tree

### 4.2 Four Prior-Quality × Data-Purity Regimes (Disjoint Seed Range `20500100+`)
- **`P1_ValidAbstractPrior`**: Valid abstract limiting/structural concept skeletons (no numeric params, no scope cutoffs) + early cold-start scarce (4-shot) episodes + cross-domain gauge-shifted siblings + returning limiting cases.
- **`P2_OutdatedPartialPrior`**: Classical limiting-case priors (over-broad, missing high-field $u > u_c$ breakdown and $z > z_c$ local exception) + **1 false cross-domain analogy wormhole** linking an unrelated novel family to `fam_a`.
- **`P3_AdversarialGarbagePrior`**: 100% wrong/poisoned prior contracts and false wormholes (**Strict Zero-Negative-Transfer Test** vs `U4_BottomUp_Empty` / `U4_BottomUp_Robust`!).
- **`P4_LowPurity_Outliers`**: `P2_OutdatedPartialPrior` + **12% heavy-tail observation outliers** in passive batches (tests Stalactite robust scope carving & false-branch immunity!).

### 4.3 Proposed Phase-1 Quantitative Kill-Gates (24 Lineages, Deterministic/Zero-Token First)
- **G1 (`P1`)**: `U5_BiDual_HegelTree` beats BOTH `U4_BottomUp_Robust` AND `FlatArchive_WithPrior` on overall & 4-shot cold-start utility + zero-call closure (95% paired bootstrap CI strictly positive).
- **G2 (`P2`)**: `U5_BiDual_HegelTree` beats `U4_BottomUp_Robust`, `FlatArchive_WithPrior`, AND crushes `U5_RigidTopDown_Tree` (95% CI strictly positive; false wormhole revocation ≥ 90%; zero collateral degradation on valid families).
- **G3 (`P3` Zero Negative Transfer)**: `U5_BiDual_HegelTree` matches `U4_BottomUp_Robust` within ≤ 1.0 pp non-inferiority margin (95% CI includes 0; adversarial prior retirement ≥ 95%), while `U5_RigidTopDown_Tree` and `FlatArchive_WithPrior` degrade sharply.
- **G4 (`P4` Low-Purity Outliers)**: `U5_BiDual_HegelTree` beats `U4_BottomUp_Empty` (L2), `U4_BottomUp_Robust` (Huber, no prior), `FlatArchive_WithPrior`, and `U5_RigidTopDown_Tree` under 12% heavy-tail outliers.

---

## 5. Five Hard Questions for ChatGPT Web `6 Pro` Max (Be Ruthless!)

1. **Hidden Fairness / Engineering Confounds**: Beyond adding `U4_BottomUp_Robust` (equal Huber loss) and giving `FlatArchive_WithPrior` / `BarePrefix_WithPrior` the exact same serialized $\mathcal{H}^{\text{prior}}$, what **subtle unfair advantage** could `U5_BiDual_HegelTree` still accidentally hold over `FlatArchive_WithPrior` or `U4_BottomUp_Robust`? (Remember how `A_fair_coverage` broke `CAD_RSI`!)
2. **Exact Bit-Calibrated MDL + $\rho_C$ Math**: In `m11_theory_state.py`, `GlobalTheoryState` uses bit-calibrated NLL-MDL + Schur-complement identifiability. How should we formulate the exact MDL accounting and Empirical-Bayes shrinkage $\rho_C \in [0, 1]$ for `provisional_prior` contracts/wormholes so that:
   - (a) ungrounded prior templates don't distort `effective_graph_mdl_bits` (avoiding artificial MDL tax under `P3_AdversarialGarbagePrior`!),
   - (b) promotion `provisional_prior → verified_active` and retirement `provisional_prior → retired_prior` are provably sound (no p-hacking / threshold gaming), and
   - (c) we have a crisp, publishable **Proposition/Theorem** (e.g., *Conditional Zero-Negative-Transfer & Scope-Preserving Sublation Bound* at the Living-Tree level)?
3. **Genuine Layer-3 Separation on U4 Worlds**: Looking at U4's real physics (`fam_a`, `fam_b`, `fam_a_exc`, `fam_a_superseded`, `novel_wave`, `novel_surge`, `temporal_drift`), what **exact episode schedule / scarce-shot cold-start / OOD probe structure** should `u5_benchmark_worlds.py` use so that `FlatArchive_WithPrior` (Layer 1) genuinely cannot match `U5_BiDual_HegelTree` (Layer 3) — without artificially crippling `FlatArchive_WithPrior`?
4. **Offline Deterministic/Mock Phase 1 vs Live LLM Phase 2**: Look at `make_u4_mock_response_fn` in `run_u4_empowered_dialectical_benchmark.py`: in Phase 1 (before spending live LLM tokens), how should we design the deterministic/zero-token proposer (`deterministic_grammar` / bounded symbolic candidate generator) so that Phase 1 is an **honest, non-leaky kill-gate** (ZERO hand-coded prior-answer heuristics in mock proposer!) before we escalate to live `GPT-6.2-Sol` / `Astra`?
5. **Top-Venue Positioning & Scope Cut Check**: Is **Hegel Machine U5** (Layer-3 Tree-Level Stalactite–Stalagmite Bidirectional Duality with Zero-Negative-Transfer Prior Sublation) cleanly differentiated from **Paper 1 (Hegel Machine U4)** as a standalone top-venue paper (NeurIPS / ICML / Nature MI)? Please flag any **P0 design flaws**, **P1 missing baselines/theory**, and give an explicit **GO / REVISE_BLUEPRINT** verdict on whether to proceed immediately to Phase 1 implementation!
