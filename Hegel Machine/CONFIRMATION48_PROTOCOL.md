# Locked Pre-Registered Protocol: Final `N=48` Dual-Domain Confirmation (`CONFIRMATION48_PROTOCOL.md`)

- **Protocol Status**: **FROZEN BEFORE UNSEALING ANY CONFIRMATION SEEDS (`s8000..8047`, `s8100..8147`)**
- **Frozen Learner Baseline Commit**: `e44e5006438bd8cda025cd4723ae81896448d1e6` (Codex Tier-1 `P0=0, P1=0, P2=0, verdict=pass`)
- **Round-5 Control & Telemetry Addition**: Adds ONLY matched untyped control `C3b_UnTypedMatchedSubspace_C0`, wires frozen `B11_ProofZeroW0`, and adds strictly read-only per-fit telemetry + dual-inference reporting. **ZERO changes to any hyperparameter, activation rule, feature set, CV split, or optimizer of existing `e44e50064` learners** (enforced by `test_bit_exact_regression_against_certified_e44e50064`).
- **Authorized By**: Convergent Round-4 Tier-2 Dual Review (`GPT-6 Pro` `verdict=pass, Option A` + `GPT-6.2 极高` `verdict=needs_targeted_fix, Option B [protocol + C3b control only, ZERO learner tuning]`).

---

## 1. Anti-P-Hacking Freeze Contract (Hard Prohibitions)

The following are **STRICTLY FORBIDDEN** before or after executing `s8000..8047` / `s8100..8147`:
1. Modifying `n_pos >= 6` or `> 0.25 * SE` in the `Empirical Coupling Activation Gate` (explicitly renamed from *"Principled Identifiability Gate"* to reflect its empirical model-selection nature).
2. Modifying `DEFAULT_L2_GRID`, `ratio_grid`, `rank_grid`, or FISTA/Newton tolerances for any arm.
3. Dropping `T3_IndependentNative`, re-weighting regimes in the primary 6-regime macro average, or dropping `C4a`, `C5a`, `C2`, `B11_ProofZeroW0`, or `S_SignedPrior_plus_C0` from primary confirmation cells.
4. Appending extra confirmation seeds after `N=48` if a primary gate returns `INCONCLUSIVE` or `FAIL` (`p=0.06` or CI crossing zero). This `N=48` sweep is a **one-shot, fixed-budget terminal qualification confirmation**.

---

## 2. Locked Confirmation Scope & Exact Disjointness Semantics

### 2.1 Track 1 — Internal Native `prog` (`N=48`, `s8000..8047`)
- **Seeds**: `8000..8047` (`48` independent procedural blocks; completely disjoint from Stage-3 `4000..4047`, P1/P2 `5000..5047`, and Pilot `7000..7007`).
- **Regimes (ALL 6 retained identically)**: `T1_NativeRelated`, `T2_NativeContractPerturb`, `T3_IndependentNative`, `T4_NativeCompOOD`, `T5_NativeTightBudget`, `T6_NativeLiveDrift`.
- **Arms (ALL 11 retained)**: `C0_MSE_B01`, `C1_CleanLogit_C0`, `C2_AdditiveLogit_C0`, `C3_BinaryAux_C0`, **`C3b_UnTypedMatchedSubspace_C0`** *(new matched untyped subspace killer control)*, `C4a_TCAL_Nuclear_C0`, **`C4b_PCST_Subspace_C0`** *(primary candidate)*, `C5a_ShuffledProof_Nuclear_C0`, `C5b_ShuffledProof_Subspace_C0`, **`B11_ProofZeroW0`** *(frozen zero-prior typed ridge)*, `S_SignedPrior_plus_C0` *(frozen strong internal baseline)*.

### 2.2 Track 2 — External `SyGuS-SLIA v2` (`N=48`, `s8100..8147`)
- **Disjointness Disclaimer (Explicit)**: Seeds `8100..8147` are strictly disjoint random splits from frozen P4 (`6000..6047`) and Pilot (`7100..7107`), with strict within-split family disjointness (`source_families ∩ target_families = ∅`). However, ALL runs use the **same frozen 90-family SyGuS-Comp 2019 PBE_SLIA corpus** (`corpus_manifest_sha256 = 66fb8cf66a06401d75d0ac22fb58b5aad2338db369bf8993b2f3e1ace202ef75`). Therefore, Track 2 confirms **independent random-split performance and transfer boundaries on the frozen 90-family SyGuS-SLIA corpus** — NOT generalization to 48 new external task-family cohorts.
- **Primary External Confirmation Track**:
  - **`K = 4000`, `strict_grammar_only = True`** × `{Archive-C0 (primary), Archive-U (robustness)}`, **ALL 13 arms** (`NoLearn_C0_GrammarOrder`, `B00_NoCertNeg_NoC0`, `B11_ProofZeroW0`, `S_SignedPrior_plus_C0`, `C0_MSE_B01`, `C1_CleanLogit_C0`, `C2_AdditiveLogit_C0`, `C3_BinaryAux_C0`, `C3b_UnTypedMatchedSubspace_C0`, `C4a_TCAL_Nuclear_C0`, `C4b_PCST_Subspace_C0`, `C5a_ShuffledProof_Nuclear_C0`, `C5b_ShuffledProof_Subspace_C0`), ALL 3 regimes (`E1_FamilyDisjoint_B12`, `E2_TightBudget_B6`, `E3_CrossTrack_FlashFill_to_SO`).
- **Diagnostic Tracks (Explicitly Secondary — NEVER substituted for Primary Strict Track)**:
  - **`K = 1000`, `strict_grammar_only = True`** × `{Archive-C0, Archive-U}` (ALL 13 arms): clean single-factor pool-scaling comparison (`K=1000 Strict` vs `K=4000 Strict`, isolating pool reachability vs ranking dilution).
  - **`K = 1000`, `strict_grammar_only = False`** × `{Archive-C0, Archive-U}` (ALL 13 arms): historical P4 mechanism-recovery continuity check (`first_raw_return_grammar_admissible` reported separately; `strict_grammar_solve_rate = null`).

---

## 3. Exact True Paired-SD Power Planning (`tcal_internal_prog_pilot8_s7000.json`)

Computed directly from the exact 8 seed-level paired differences (`s7000..7007`, correcting Round-4 handoff's `[min, max]` notation):

| Contrast (Internal `prog`, `N=8` Pilot) | Mean Delta | True Paired SD | `N=8` 95% t-CI | `SE` at `N=48` | `MDE80` (`N=48`, 1-sided `α=0.025`) | Planning Power at `N=48` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C4b` vs `C0_MSE_B01` (All 6 regimes) | `+2.05 pp` | `2.92 pp` | `[-0.39, +4.49]` | `0.42 pp` | `1.18 pp` | `99.8%` |
| `C4b` vs `C2_AdditiveLogit_C0` (All 6) | `+2.48 pp` | `2.93 pp` | `[+0.04, +4.93]` | `0.42 pp` | `1.18 pp` | `100.0%` |
| **`C4b` vs `C1_CleanLogit_C0` (All 6)** | `+0.77 pp` | **`2.70 pp`** | `[-1.48, +3.02]` | **`0.39 pp`** | **`1.09 pp`** | **`50.7%`** *(modest; honest fixed-budget test)* |
| **`C4b` vs `C5b_ShuffledSubspace` (All 6)** | `+0.83 pp` | **`2.59 pp`** | `[-1.33, +3.00]` | **`0.37 pp`** | **`1.05 pp`** | **`60.6%`** *(modest; honest fixed-budget test)* |
| `C4b` vs `C1_CleanLogit_C0` (5 non-T3 regimes) | `+1.41 pp` | `2.14 pp` | `[-0.38, +3.20]` | `0.31 pp` | `0.87 pp` | `99.5%` |
| `C4b` vs `C5b_ShuffledSubspace` (5 non-T3) | `+2.08 pp` | `2.76 pp` | `[-0.23, +4.38]` | `0.40 pp` | `1.12 pp` | `99.9%` |

- **Honest Planning Statement**: On the primary 6-regime macro metric, `N=48` provides `80%` power for true effects `>= 1.09 pp` (`~51%–61%` power if true all-6 effect remains `+0.77–0.83 pp`), and `> 99%` power on the pre-registered 5 non-T3 related/shifted/OOD/tight/drift stratum. We do **NOT** claim unconditional high power for sub-`1 pp` all-6 effects, and we accept `INCONCLUSIVE` cleanly if `N=48` crosses zero.

---

## 4. Separated Pre-Registered Scientific Gates (`Gates 0, A, B, C, IV`)

### Gate 0 — Hard Safety, Grammar & Mathematical Invariants (Prerequisite)
- `offline_exhaustive_soundness_conflicts == 0`, `online_admitted_conflicts == 0`, `retention_violations == 0` (Internal & External).
- `0` inadmissible candidates screened/verified/updated in `strict_grammar_only = True` tracks.
- Bit-exact `0.0` direct gradient and Fisher info on `R=1` for all hard-gated arms (`C1, C3, C3b, C4a, C4b, C5a, C5b`).
- `max_fallback_exact_parity_diff < 1e-10` on all inactive fits across both domains.
- **Any failure triggers immediate STOP.**

### Gate A — External Likelihood Mechanism Recovery (`K4000 / Archive-C0 / Strict` Primary)
- **Primary Contrast**: $\Delta_A = J(C1) - J(S_{\text{SignedPrior}})$ on `K4000 / Archive-C0 / Strict`.
- **PASS Criterion**: Point estimate $> 0$ AND one-sided 97.5% LCB $> 0$ on BOTH seed-paired (`N=48`) and family-clustered (`G=90`) analyses.
- **Mandatory Secondary Attribution**: Report $J(C1) - J(C0_{\text{MSE}})$ and $J(C1) - J(B11_{\text{ProofZeroW0}})$ explicitly (and report `Archive-U / Strict` and `K1000 Raw` separately) to distinguish *removing harmful signed-MSE coupling* from *Logistic vs clean MSE*.

### Gate B — Internal `prog` PCST Independent Semantic Contribution (`s8000..8047`, ALL 6 Regimes Primary)
- **Primary Intersection-Union Family (ALL 6 regimes `T1..T6`)**:
  1. $\Delta_{B1} = J(C4b) - J(C1_{\text{CleanLogit}})$
  2. $\Delta_{B2} = J(C4b) - J(C5b_{\text{ShuffledSubspace}})$
  3. $\Delta_{B3} = J(C4b) - J(C3b_{\text{UnTypedMatchedSubspace}})$
- **Joint Qualification Tiers (Intersection-Union: ALL THREE must have 1-sided 97.5% LCB $> 0$ for strong semantic attribution)**:
  - **`STRONG_QUALIFICATION`**: All 3 LCBs $> 0$ AND $\widehat\Delta_{B1} \ge +2.0\text{ pp}$.
  - **`MODERATE_QUALIFICATION` (SESOI)**: All 3 LCBs $> 0$ AND $+1.0\text{ pp} \le \widehat\Delta_{B1} < +2.0\text{ pp}$.
  - **`BOUNDED_SMALL_GAIN`**: All 3 LCBs $> 0$ AND $0 < \widehat\Delta_{B1} < +1.0\text{ pp}$.
  - **`UNTYPED_SUBSPACE_SUFFICIENT`**: $\Delta_{B1} > 0$ (LCB $> 0$) BUT $\Delta_{B3}$ fails $\Rightarrow$ drop proof-kind semantic superiority claim!
  - **`INCONCLUSIVE / FAIL`**: One or more primary contrasts fail LCB $> 0$ $\Rightarrow$ close honestly without extra seeds.
- **Pre-Registered Stratified Secondary Checks**: 5 non-T3 regimes (`T1,T2,T4,T5,T6`), active-block vs fallback-block delta, `C4b` vs `C3_BinaryAux` & `C4a_TCAL_Nuclear`, and `A_pre` vs `A_post` alignment telemetry.

### Gate IV — Internal Operational Qualification (Reported Separately from Gate B)
- Compare `C4b_PCST_Subspace_C0` directly against `S_SignedPrior_plus_C0` and frozen `B11_ProofZeroW0` on BOTH `HP` and wall-clock time. Scientific mechanism pass (Gate B) does NOT automatically imply operational dominance over `S_SignedPrior` on dense internal `prog`.

### Gate C — Transfer Boundaries, External Qualification & Cost Accounting
1. **Internal `T3_IndependentNative` Non-Inferiority**: Pre-registered margin `-0.5 pp`. `LCB_97.5(Δ_T3) > -0.5 pp` $\Rightarrow$ `T3_SAFE_FALLBACK_CONFIRMED`; else $\Rightarrow$ `T3_NEGATIVE_TRANSFER_NOT_EXCLUDED` (no unconditional deployment claim!).
2. **External `K4000 / Strict` `C4b vs C1` (Two Strictly Separate Verdicts)**:
   - **`External_PCST_Positive_Transfer`**: PASS iff $\widehat\Delta \ge +1.0\text{ pp}$ AND LCB $> 0$; else **`FAIL / INCONCLUSIVE`** (explicitly expected under sparse external positives `pos ≈ 4–8`!).
   - **`External_PCST_Fallback_NonInferiority`**: PASS iff `LCB_97.5(C4b - C1) > -0.5 pp`; else **`NEGATIVE_TRANSFER_NOT_EXCLUDED`**. **NEVER** use Fallback PASS to substitute for Positive Transfer FAIL!
3. **Cost & Efficiency Honesty**:
   - Explicitly separate three factors: `C0-offline` (archive collection), `C0-online` (deployment screening), `Proof-auxiliary` (subspace/MTL training).
   - Explicitly separate four cost metrics: `(i)` local primitive break-even $c_p / (r \cdot c_{v,\text{skipped}}) < 1$, `(ii)` conditional trace frontier (`per_task_conditional_trace_under_nominal_continual_policy`), `(iii)` amortized online cost, and `(iv)` complete 10-part cold-start cost. **ZERO claims of end-to-end deadline-matched Pareto superiority** without executing a matched-deadline continual protocol.
4. **Dual External Inference**: Always report BOTH `seed_paired_contrasts_equal_regime_macro` (fixed-corpus random-split average utility) AND `family_clustered_contrasts_equal_regime_macro` (conditional percentile tail on fixed-split predictions across the 90 families), plus per-regime `E1 / E2 / E3` breakdown.

---

## 5. Immutable Post-`N=48` Exit & Paper-Positioning Matrix

| Outcome Combination | Binding Scientific Verdict | Locked Action (NO Seed-Chasing, NO New Algorithm Loops) |
| :--- | :--- | :--- |
| **Gate 0 FAIL** | Soundness / invariant violation | Immediate STOP & forensic bug fix |
| **Gate A PASS + Gate B (`STRONG` or `MODERATE`) + Gate C PASS** | Typed proof-subspace conditional transfer confirmed internally; external crash repair & fallback confirmed | Enter `paper-writing-relay`: *"Learning from Certified Refutations: Conditional Information Nullity and Proof-Structured Transfer"* (with local quadratic Fisher Alignment–Risk theorem) |
| **Gate A PASS + Gate B (`STRONG` or `MODERATE`) + Gate C FAIL** | Local/related typed proof transfer confirmed, but negative-transfer / cost boundary exposed | Enter `paper-writing-relay` with explicitly scope-bounded transfer claim (`T3` / sparse external boundary highlighted) |
| **Gate A PASS + Gate B `UNTYPED_SUBSPACE_SUFFICIENT`** | Anisotropic subspace regularization helps, but typed proof-kind semantics are unnecessary | Enter `paper-writing-relay` dropping typed-proof superiority; focus on conditional likelihood + Schur forensics + untyped subspace boundary |
| **Gate A PASS + Gate B `BOUNDED_SMALL_GAIN` / `INCONCLUSIVE` / `FAIL`** | Crash repair & Schur forensics confirmed; PCST independent gain unconfirmed or below qualification | Enter `paper-writing-relay`: *"The Limits of Learning from Certified Negatives in Constrained Search"* (honest P3 bounded contribution closure; NO extra seeds!) |
| **Gate A FAIL** | External recovery unconfirmed | Close Code Hub as pure theory + mechanism forensics report |
