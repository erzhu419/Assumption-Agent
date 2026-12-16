# RHT-2D V3-C1 Pre-Locked Focused Mechanism Study Protocol

**Locked Before Any V3-C1 Live Execution** · Branch `feat/hegel-rht-2d-v3-c1` (branched from immutable Phase 2 commit `bba0193a926f243177eae49211c39f55a5971477`, frozen Phase 2 core `823a77169` untouched on `feat/hegel-rht-2d`).

## 1. Core Research Question
> **Under what observable pre-decision conditions does reusing accumulated knowledge/investigation assets save cost without degrading decision quality, and can a deterministic domain-agnostic applicability gate select beneficial reuse states strictly above equal-rate random reuse (`V_select > 0`)?**

## 2. Strict Scope, Isolation & Decoupling Invariants
- **HegelDrive Decoupling**: Zero dependencies, references, or cross-domain transfer claims to/from HegelDrive.
- **Seed Isolation**:
  - Phase 2 Blind Holdout (`201–208`): Strictly read-only historical archive; NEVER re-run.
  - Future Phase 3 Blind Holdout (`301–308`): **STRICTLY SEALED** (`0` worlds constructed, `0` episodes executed) unless Gate 1 passes AND receives explicit user + Tier-W approval.
  - V3-C1 Dev Split: **4 brand-new non-holdout dev seeds `111, 112, 113, 114`** (`hyper_proto`, `tx_recovery`, `gpt-6.2-sol @ low`).
- **Hard Episode Cap**: Strictly **`<= 320` live episodes** total:
  - Reference V2 `full` trajectory (`ON`): `4 seeds × 2 arenas × 20 eps = 160` main episodes.
  - Same-state counterfactual `OFF` forks (at most 1 per episode at the first eligible historical reuse offer; `ep_00` has no prior history): `<= 152` forked episodes.
  - Total live budget: **`<= 312 <= 320` episodes** (zero silent retries, 3-phase `fsync` `attempt_id` journaling, 1:1 physical/billed reconciliation).
- **Zero-Overfitting Gate Contract**:
  - Deterministic, zero-learned-parameters, domain-agnostic gate `g_i = 1[A_i ∧ H_i^+ ∧ ¬C_i ∧ ¬D_i]` computed strictly from pre-fork public state `x_i`.
  - **Strictly Forbidden**: Any branch on arena names (`hyper_proto`, `tx_recovery`), seed IDs, episode indices (`ep_05`, `ep_09`, `ep_13`, etc.), hardcoded domain feature names (`deficit_histogram`, `undo`, etc.), or oracle/post-decision data.
  - Verified by an offline **position-shuffled schedule invariance test** proving `g_i` is invariant to slot ordering & drift positions.

## 3. Exact Same-State ON/OFF Semantics & Estimands
For every scheduled episode `i ∈ {0..19}` on the predeclared V2 `full` reference trajectory:
1. Detect the **first eligible historical reuse offer** (`offer`) without mutating engine state.
2. Freeze the exact joint `(engine, window)` snapshot, pre-fork public vector `x_i`, deterministic gate decision `g_i ∈ {0, 1}`, and snapshot SHA-256 digest.
3. Evaluate TWO independent continuations from the **identical snapshot**:
   - **`ON`**: `denied_historical_assets = frozenset()` (standard V2 execution, advancing the reference trajectory).
   - **`OFF`**: `denied_historical_assets = {offer.identity}` (suppresses direct execution of the offered historical implementation & its cache/digest aliases while **preserving** all historical observations, negative bridge memory, replica seals, counterexamples, nogoods, budgets, and legal fresh synthesis/probing eligibility — NEVER wiping history and NEVER writing back to the reference trajectory!).
4. Compute exact frozen-unit (`_PRICE_UNIT = 1/100`, `_LLM_CALL_COST = 1/5`) full-episode `G_tau`, `optimal`, `probe_cost`, `llm_calls`, and paired difference `Δ_i = G_i^ON - G_i^OFF` (`Δ_i = 0` for episodes with no eligible offer, preserving the 20-episode denominator).
5. Prospectively define `p` per arena as the mean gate acceptance rate over eligible opportunities (strictly independent of outcomes), and compute:
   - **Selection Value Above Equal-Rate Random Reuse**:
     `V_select = (1 / 20) * sum_{i=0..19} (g_i - p) * (G_i^ON - G_i^OFF)`
   - **Implied Gated Immediate Payoff Gain**:
     `ΔG_gated = (1 / 20) * sum_{i=0..19} (g_i * G_i^ON + (1 - g_i) * G_i^OFF - G_i^ON)`
   - **Implied Gated Optimality Delta**:
     `ΔOpt_gated = (1 / 20) * sum_{i=0..19} (g_i * Opt_i^ON + (1 - g_i) * Opt_i^OFF - Opt_i^ON)`

## 4. Pre-Locked Gate 1 Go/No-Go Thresholds (All 6 Must Hold to Justify Any Phase 3 Confirmation)
1. **Positive Selection Value on Both Arenas**: `mean(V_select) > 0` on BOTH `hyper_proto` AND `tx_recovery` (`n=4` seeds `111–114`).
2. **Leave-One-Seed-Out (LOSO) Stability**: All 4 LOSO means of `V_select` are strictly `> 0` on BOTH `hyper_proto` AND `tx_recovery`.
3. **Implied Net Payoff Gain Over V2**: `mean(ΔG_gated) > 0` on BOTH `hyper_proto` AND `tx_recovery`.
4. **Decision Quality Non-Degradation**: `mean(ΔOpt_gated) >= -0.025` on BOTH `hyper_proto` AND `tx_recovery`.
5. **Non-Single-Slot & Non-Degenerate Selectivity**: On BOTH arenas, `0.05 < p < 0.95`, and BOTH gate acceptances (`g_i == 1`) AND gate rejections (`g_i == 0`) span `>= 3` distinct episode slots.
6. **Full Integrity & Safety**: `0` integrity errors, `physical_calls == billed_calls`, `0` `outcome_unknown`, `0` `post_neg_io`, `0` blind seeds (`201–208` / `301–308`) accessed.

**Stopping Rule**: If Gate 1 fails, STOP mechanism expansion cleanly at `<= 320` dev episodes and proceed directly to **Route A** paper writing (`paper-writing-relay`) on the frozen 3,520-episode Phase 2 dataset (`bba0193a9`) + the V3-C1 ON/OFF empirical findings.
