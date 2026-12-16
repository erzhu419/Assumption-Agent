# RHT-2D V3-C1b Pre-Locked Two-Regime Applicability Gate Study Protocol

**Locked Before Any V3-C1b Live Execution** · Branch `feat/hegel-rht-2d-v3-c1` (branched from immutable Phase 2 commit `bba0193a926f243177eae49211c39f55a5971477`; frozen Phase 2 core `823a77169` untouched on `feat/hegel-rht-2d`; V3-C1 single-regime dev run `1ee2dc09d` / `fb29fc384` on seeds `111–114` preserved as historical baseline).

## 1. Scientific Diagnosis from V3-C1 (`s111–114`, `312` Live Episodes) & Core Hypothesis
The V3-C1 single-regime study (`fb29fc384`, `312` live episodes on `seeds 111–114`) uncovered a sharp **double dissociation** between two reuse regimes:
- **Regime A — Non-Self-Certifying Reuse (`hyper_proto`, partial-utility heuristic ranking)**: Unconditional reuse is net harmful (`ON − OFF = −0.108/ep`, `21/76` harmful offers, `−31.1 pp` optimality drop under structural shift `D_i`). Single-regime gating succeeded on `4/4` seeds and `6/6` Gate 1 criteria (`V_select = +0.0689/ep`, `ΔG_gated = +0.1329/ep`, `ΔOpt_gated = +17.50 pp`).
- **Regime B — Self-Certifying Active Verification (`tx_recovery`, direct live replica verification)**: Unconditional active reuse is overwhelmingly beneficial (`72/76 = 94.7%` pairs have `G^ON >= G^OFF`, `ON − OFF = +0.145/ep`), because the cached active probe directly verifies the chosen action on the live replica (`replica_predicted_utility is not None`, zero coverage/selector loss). Single-regime gating over-rejected (`p = 0.289`) due to (i) an `evidence_mode="passive"` mis-tagging bug on active-only methods, (ii) stale superseded-law counterexamples poisoning `method` offers, and (iii) applying structural shift `D_i` blindly to self-certifying active verifiers — imposing a `−0.121/ep` tax that cancelled `hyper_proto`'s `+0.133/ep` gain (`pooled ΔG_gated = +0.0058/ep`).

**V3-C1b Core Hypothesis**:
> **A 100% domain-agnostic, zero-learned-parameter Two-Regime Applicability Gate that distinguishes empirically self-certifying active verifiers from non-self-certifying heuristic/passive reuse preserves full selective gains in the risky heuristic regime while automatically eliminating the single-regime over-rejection tax in the self-certifying active regime — yielding strictly positive net pooled gain across both arenas without degrading either arena.**

## 2. Exact Domain-Agnostic Two-Regime Gate Law (Zero Learned Parameters, Zero Domain Literals)
Computed strictly from pre-decision public state `x_i` and prior settled `ON` execution receipts in `ApplicabilityLedger`:
1. **Active-Only Method Mode Reconciliation**: When `role == "method"` and not sealed, if the offered method implementation has prior `"active"` support and NO prior `"passive"` support in `ApplicabilityLedger`, its offered `evidence_mode` is `"active"` (preventing spurious `"passive"` mismatch when public log coverage exists but the cached predicate never ran passively).
2. **Superseded-Law Conflict Scoping**: For `role == "method"`, an active non-bridge counterexample whose `conflict_assumptions` only implicate `LAW` nodes (not the predicate/probe itself) triggers `C_i = True` only when no healthy (non-blocked) matching law with positive guard (`KleeneValue.TRUE`) currently covers the public state. Sealed bridges, scope-matched pending bridge rechecks (preserving V3-C1's `_bridge_conflict_scopes` interface scoping), and predicate/probe conflicts always keep `C_i = True`.
3. **Empirical Self-Certification Status (`is_self_certifying_active`)**:
   - Defined purely from prior committed receipts and live decision losses (zero domain/arena/utility-scale constants):
     - A passing active commit (`evidence_mode == "active"`) is `replica_certified` iff `decision_proof.replica_predicted_utility is not None` AND `decision_loss.coverage_loss == 0.0` AND `decision_loss.selector_loss == 0.0`.
     - Monotonic fail-closed revocation: any passing active commit with `not replica_certified`, OR any bridge-consistent (`bridge_consistent is not False`) non-passing episode with `coverage_loss > 0` or `selector_loss > 0`, permanently marks `active_uncertified_seen = True` for that support entry and deployment.
     - `is_self_certifying_active = (active_certified_count > 0) and (not active_uncertified_seen)`.
   - **Regime B (`offer.evidence_mode == "active"` and `is_self_certifying_active`)**: Structural shift `D_i` is **exempt** (decision rule `g_i = 1[A_i ∧ H_i^+ ∧ ¬C_i]`). Cross-family active `diagonal` transfers may satisfy `H_i^+` via same-deployment `is_deploy_self_certifying_active(deploy_mode)`.
   - **Regime A (all non-self-certifying active offers and all passive/sealed offers)**: Full strict shift gate `g_i = 1[A_i ∧ H_i^+ ∧ ¬C_i ∧ ¬D_i]`.
4. **Multi-Sample Confirmation Guard for Zero-Probe Passive Shortcuts**: `role == "promoted_passive"` requires `>= 2` independent prior passive confirmations (`passive_success_count >= 2`) to satisfy `H_i^+`, preventing destructive single-sample passive promotion.

**Strictly Forbidden**: Any branch, table, or threshold referencing arena names (`hyper_proto`, `tx_recovery`), seed IDs, episode indices, hardcoded domain feature names (`deficit_histogram`, `single_action_unlocks`, `edits`, `undo`, etc.), deployment mode names (`shared_bus`, `isolated`, `journal`), utility scale constants, or post-decision oracle fields.

## 3. Strict Scope, Seed Isolation & Hard Budget Cap
- **HegelDrive Decoupling**: Zero dependencies, references, or transfer claims to/from HegelDrive.
- **Seed Isolation**:
  - Phase 2 Blind Holdout (`201–208`): Read-only historical archive; NEVER re-run.
  - Future Phase 3 Blind Holdout (`301–308`): **STRICTLY SEALED** (`0` worlds, `0` runs) unless V3-C1b Gate 1b passes AND receives explicit user + Tier-W approval.
  - V3-C1 Dev Split (`111–114`): Frozen diagnostic split used to uncover the two-regime law; NOT reused to evaluate V3-C1b!
  - **V3-C1b Brand-New Dev Evaluation Split**: **4 untouched dev seeds `115, 116, 117, 118`** (`hyper_proto`, `tx_recovery`, `gpt-6.2-sol @ low`).
- **Hard Episode Cap**: Strictly **`<= 320` live episodes** (`160 ON + <= 152 OFF <= 312 <= 320`), 3-phase `fsync` `attempt_id` journaling, 1:1 physical/billed reconciliation, zero silent retries.

## 4. Exact Estimands & Pre-Locked V3-C1b Gate 1b Go/No-Go Criteria (All 8 Must Hold)
All effects use exact frozen-unit rational arithmetic (`_PRICE_UNIT = 1/100`, `_LLM_CALL_COST = 1/5`) and 20-episode stream denominators on brand-new dev seeds `115, 116, 117, 118`:
1. **Regime A Selection Value (`hyper_proto`)**: `mean(V_select) > 0` AND all 4 LOSO means `> 0`.
2. **Regime A Net Payoff & Quality (`hyper_proto`)**: `mean(ΔG_gated) > 0` AND `mean(ΔOpt_gated) >= 0`.
3. **Regime A Non-Degenerate Selectivity (`hyper_proto`)**: `0.05 < p < 0.95` AND `min(distinct_slots_g0, distinct_slots_g1) >= 3`.
4. **Automatic Two-Regime Separation**: `p(tx_recovery) - p(hyper_proto) > 0.20` (emergent separation purely from empirical self-certification with zero arena identifiers).
5. **Regime B Non-Degradation (`tx_recovery`)**: `mean(ΔG_gated) >= -0.025/ep` AND `mean(ΔOpt_gated) >= -0.015`.
6. **Paired Head-to-Head Gain Over Single-Regime V3-C1 (`tx_recovery`)**: Replaying single-regime V3-C1 on the exact same `115–118` counterfactual pairs, `mean(ΔG_gated(V3-C1b) - ΔG_gated(V3-C1)) > +0.05/ep` with `4/4` seeds positive.
7. **Pooled Two-Arena Net Value (`hyper_proto + tx_recovery`)**: Pooled `mean(ΔG_gated) > +0.03/ep` (`+0.60/stream`), all `4/4` paired seeds strictly `> 0`, AND pooled `mean(ΔOpt_gated) > 0`.
8. **Full Integrity, Zero-Overfitting & Holdout Safety**: `0` integrity errors, `physical_calls == billed_calls`, `0` `outcome_unknown`, `0` `post_neg_io`, `0` blind seeds (`201–208` / `301–308`) accessed, `0` forbidden literals, offline shuffled-schedule invariance test PASS.

*(Legacy 6-criterion `gate_1` is also computed and reported alongside `gate_1b` for full transparency.)*

**Stopping Rule**:
- If **Gate 1b PASSES (`GO`)**: Present V3-C1b (`s115–118`) evidence for pre-confirmation review before deciding whether to unlock a focused `640–960` ep confirmation on sealed `301–308`.
- If **Gate 1b FAILS (`NO-GO`)**: Stop mechanism iteration cleanly after this `<= 312`-episode run and enter `paper-writing-relay` with the full `3,520 + 312 + 312 = 4,144`-episode empirical asset.
