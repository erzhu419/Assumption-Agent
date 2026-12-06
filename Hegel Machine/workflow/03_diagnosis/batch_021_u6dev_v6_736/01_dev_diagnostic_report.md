# Hegel Machine U6 Prospective V6 — `u6_v6_development` (`736` Runs) Forensic Diagnostic Report

**Date**: 2026-12-06  
**Branch**: `paper2/hegel-u6-budgeted-aufhebung`  
**Authorized Execution Scope**: Single frozen `u6_v6_development` diagnostic sweep (`672` primary runs across 7 conditions × 16 lineages × 6 arms + `64` dev-only `GraphDisabled_Diag` causal-ablation runs on `DH_P1`/`DH_P2` = **`736` runs total**).  
**Confirmation Lock Status**: `u6_v6_confirmation_track_a` (`2,016` runs) and `u6_v6_confirmation_track_b` (`576` runs) remain **HARD-LOCKED (`None / None`) and UNTOUCHED (0 runs executed)**.

---

## 1. Exact Provenance & Mandatory 5-Point Preflight Verification

All 5 launch assertions mandated by `04_web_go_dev_verdict.md` §4 passed byte-for-byte prior to launch, with zero source or spec modifications (and independently confirmed clean with `0 P0 / 0 P1 / 0 P2` on ledger & execution by Tier-1 Codex `read-only` audit `02_codex_dev_audit.md`):

| Field | Exact Verified Value |
| --- | --- |
| `CODE_PIN` (`HEAD^`) | `a54d70de96205326f0cb170a4f0e7e8bb403e568` |
| `RECEIPT_PIN` (`HEAD` at launch) | `1dc5d32f6b31804f8cbabb8f51c24bca9c3837f6` |
| `u6_v6_g0_receipts.json` SHA-256 | `899fcb8dbe48f6b0bd9f6616032441d6dddd998dd1b409653168e709b9abea7b` |
| `u6_src_tree_sha256` | `b9c267151b00639d3f33f12b9e05d9b0e1396941117f0f7022dba5b4799f9413` |
| `manifest_sha256()` | `a299d21f3a42d00d6efc6363663b95ea596cc600f8599dd978efe8205cbc58b6` |
| `scripts/run_u6_sweep.py` SHA-256 | `fcb8bc363f3799c077cb4be7267abddf2ef1c07d5270cdcf76879fff9bc2a19e` |
| `U6_FROZEN_SPEC_v6.md` SHA-256 | `790605dea4d6c45b3e34790bdbb282b95c98789e9cfe1df7e735a4b41f649e5c` |
| `verify_g0_receipts` | `passed=True`, `reason="ok"`, `g0_code_sha=a54d70de96205326f0cb170a4f0e7e8bb403e568` |
| Confirmation freeze locks | `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN=None`, `APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST=None` |
| Execution Config | `--mode dev --workers 8`, `OPENBLAS_NUM_THREADS=1`, full `4096`-draw formal $p_{\text{in}}$ MC audit |
| Runtime | `137.41s` per runner & `dev_summary.json` (`time.perf_counter()`; `736 / 736` unique runs completed in one clean pass, zero crash/resume; the launch-log shell `date +%s` footer separately recorded `130 seconds`) |
| `dev_summary.json` SHA-256 | `9529c5fd62f2f52fcdb6dff40e46dc0f3b4ef110bc187e2f8339e902a746c846` |
| `dev_runs_checkpoint.jsonl` SHA-256 (archived locally, `29.68 MB`) | `f7eb082ccab6f616557159f18505cfacc283557fa8fdbbb223ebaf7ae31479b8` |

---

## 2. Primary Registered Verdict & Gate Breakdown (`gate_evaluation`)

**Registered 4-Outcome Verdict**: **`FAIL`**

### 2.1 Hard Safety & Integrity Gates (4/5 PASS, 1 Coverage-Floor Miss on `DH_P4`)

All cutoffs below reflect the exact frozen V6 specification (`U6_FROZEN_SPEC_v6.md` §4.3):

| Gate | Status | Exact Frozen V6 Cutoff & Raw Evidence |
| --- | --- | --- |
| `G0_OK` | **PASS (`true`)** | `16/16` pinned G0 receipts verified; **`0` contract errors across all `736` runs** (`672` primary + `64` diag) and all `22,304` event rows. |
| `G2_REVOCATION_OK` | **PASS (`true`)** | `DH_P2`: **`32/32` (`100.0%`)** false relations revoked, **`0/80` (`0.0%`)** valid priors destroyed, **`0`** B1 violations. `DH_P4`: **`32/32` (`100.0%`)** false relations revoked, **`0/80` (`0.0%`)** valid priors destroyed, **`0`** B1 violations (all archived B1 shared-matrix prediction deltas `= 0.0`). |
| `G3_ROBUST_OK` | **PASS (`true`)** | Frozen cutoffs: solves ratio `<= 1.15`, evals ratio `<= 1.15`, `DH_P3_noninf_U_all` 95% CI lower bound `> -0.010`, `DH_P3` `U6_Tree_WithPrior` operational error `<= 3%`. Observed: solves ratio = **`5365/5158 = 1.0401 <= 1.15`**, candidate-evals ratio = **`16335/15821 = 1.0325 <= 1.15`**, `DH_P3_noninf_U_all` = **`-0.003146`** (`95% CI [-0.007680, +0.001387]`, `ci_low > -0.010`), operational cert error = **`2/165 = 1.21% <= 3%`**. |
| `FULL_STREAM_NONREG_OK` | **PASS (`true`)** | **9/9** inequalities passed (all lower bounds `> -0.005`): all 6 `Tree - MatchedRevision` contrasts = `0.000000`; the 3 `Tree_WP - Flat_WP` contrasts have 95% CI lower bounds `DH_P1 = -0.000454` (`mean +0.000653`), `DH_P2 = -0.000860` (`mean +0.000409`), `DH_P4 = -0.001304` (`mean +0.001066`). |
| `CERT_SAFE_ALL_CELLS` | **FAIL (`false`)** | Frozen dev gate cutoffs (`U6_FROZEN_SPEC_v6.md` §4.3): operational cert error **`<= 3%`** for `U6_Tree_WithPrior`, max affected runs **`<= 1`** per dev cell across all 42 cells, and `U6_Tree_WithPrior` coverage **`>= 0.65`** (clean `P1/P2/P3`) / **`>= 0.45`** (`P4`). Observed: `U6_Tree_WithPrior` max operational error = **`2/71 = 2.817% <= 3%`**, max affected runs = **`1 <= 1`** in every cell, and all `P1/P2/P3` cells achieved `0.9375–0.9659 >= 0.65`. *(Supplementary audit telemetry outside the gate cutoff: **`0 / 4,086`** formally false MC-audited $p_{\text{in}}$ receipts across all 42 cells; **`28 / 6,426` (`0.4357%`)** primary operational cert errors plus `6` in dev-only `GraphDisabled_Diag`, **all** `28 + 6` clustering solely on `L15 N1` at `E10` and `E14`.)* **Sole gate trigger**: `DH_P4__U6_Tree_WithPrior` had **`certificate_coverage = 71/176 = 0.403409 < 0.45`** (all 3 `WithPrior` arms covered `71/176 = 0.4034` and all 3 `NoPrior` arms covered `70/176 = 0.3977`). |

Exact `fail_reasons` from `dev_summary.json`:
1. `CERT_SAFE_ALL_CELLS_FAILED(cells=[],twp=['DH_P4__U6_Tree_WithPrior:cov=0.4034090909090909<0.45'])`
2. `F1_HARD_FAIL:DH_P1_delta_rev_vs_flat(mean=0.0252,ci=[-0.0142,0.0646],floor=0.04)`
3. `F1_HARD_FAIL:DH_P2_delta_rev_vs_flat(mean=0.0252,ci=[-0.0142,0.0646],floor=0.04)`

---

### 2.2 Family 1 (Prior Transfer & Retroactive Revision vs Ordinary Flat — 6 Holm Contrasts)

| Contrast | Mean | SE | 95% CI | Floor | Holm Adj-p | Status |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| `DH_P1_delta_prior_core` | **`+0.054569`** | `0.010489` | `[+0.032212, +0.076927]` | `0.025` | **`0.000644`** | **`PASS_CONTRAST`** |
| `DH_P1_delta_prior_cold_start` | `+0.125698` | `0.046489` | `[+0.026608, +0.224788]` | — | `0.070793` | `UNCERTAIN_CONTRAST` (unadj `p=0.0163`) |
| `DH_P2_delta_prior_core` | `+0.015513` | `0.007354` | `[-0.000162, +0.031189]` | — | `0.156373` | `UNCERTAIN_CONTRAST` (unadj `p=0.0521`) |
| `DH_P4_delta_prior_core` | `+0.031571` | `0.011377` | `[+0.007321, +0.055821]` | — | `0.070793` | `UNCERTAIN_CONTRAST` (unadj `p=0.0142`) |
| `DH_P1_delta_rev_vs_flat` | `+0.025207` | `0.018483` | `[-0.014189, +0.064603]` | `0.040` | `0.385497` | **`HARD_FAIL_CONTRAST`** |
| `DH_P2_delta_rev_vs_flat` | `+0.025207` | `0.018483` | `[-0.014189, +0.064603]` | `0.040` | `0.385497` | **`HARD_FAIL_CONTRAST`** |

### 2.3 Family 2 (Hierarchy Advantage: `U6_Tree` vs `AdaptiveFlat_MatchedRevision` on `U_rev` — 4 Holm Contrasts)

| Contrast | Mean | SE | 95% CI | Floor | Holm Adj-p | Status |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| `DH_P1_delta_hier_WP` | **`+0.000000`** | `0.000000` | `[+0.000000, +0.000000]` | `0.025` | `1.0` | **`HARD_FAIL_CONTRAST`** |
| `DH_P1_delta_hier_NoP` | **`+0.000000`** | `0.000000` | `[+0.000000, +0.000000]` | `0.025` | `1.0` | **`HARD_FAIL_CONTRAST`** |
| `DH_P2_delta_hier_WP` | **`+0.000000`** | `0.000000` | `[+0.000000, +0.000000]` | `0.025` | `1.0` | **`HARD_FAIL_CONTRAST`** |
| `DH_P4_delta_hier_WP` | **`+0.000000`** | `0.000000` | `[+0.000000, +0.000000]` | — | `1.0` | `UNCERTAIN_CONTRAST` |

### 2.4 Family 3 (`Gamma_hier`), Descriptive Boundary Contrasts, E13 Ancestor Diagnostics, and 64-Run `GraphDisabled_Diag`

- **Family 3 (`Gamma_hier` on `DH_P1..P4`)**: ALL 4 = **`0.000000`** in every paired difference (`SE = 0.000000`, `p = 1.0`).
- **Descriptive 2×2 Boundary Contrasts (`Boundary_Load_WP`, `Boundary_Load_NoP`, `Boundary_EarlyOracle_WP`, `Boundary_Vs_EL_WP`)**: ALL 4 = **`0.000000`** (`SE = 0.000000`, `p = 1.0`), because `Tree - MatchedRevision == 0.000000` in every condition (`DH_P1`, `DL_P1`, `EH_P1`, `EL_P1`).
- **Dev-Only 64-Run `GraphDisabled_Diag` Causal Ablation (`DH_P1`, `DH_P2`; `0` contract errors)**:
  - `Tree vs GraphDisabled` on `U_rev` (`DH_P1/DH_P2 × {NoPrior, WithPrior}`): ALL 4 = **`0.000000`** (`SE = 0.000000`).
  - `GraphDisabled vs MatchedRevision` on `U_rev` (`DH_P1/DH_P2 × {NoPrior, WithPrior}`): ALL 4 = **`0.000000`** (`SE = 0.000000`); post-E25 wire bytes matched `MatchedRevision` on **`48/48`** sibling deployments under both `NoPrior` and `WithPrior`.
- **Registered E13 Ancestor Return Diagnostics (`ancestor_e13_diagnostics`)**:
  - All **`14 / 14`** `U6_Tree - MatchedRevision` contrasts (`7` conditions × `{NoPrior, WithPrior}`) are **`0.000000`** (`delta_L_pf_bits = 0.000`, `delta_solves = 0.000`).
  - Across the **`14`** `U6_Tree - OrdinaryFlat` comparisons, `U6_Tree`'s mean E13 utility was slightly lower than ordinary `Flat` in **`12 / 14`** comparisons (e.g., `DH_P1 Tree_WP vs Flat_WP = -0.001495`, `95% CI [-0.004312, +0.001322]`, `delta_solves = +1.000`; `DH_P1 Tree_NoP vs Flat_NoP = -0.002677`, `95% CI [-0.005825, +0.000471]`, `delta_solves = +1.125`), and slightly positive only in `DL_P1` and `EL_P1` `NoPrior` (`+0.000183`, `CI [-0.002868, +0.003234]`); **all `14` CIs cross zero**.

---

## 3. Complete Condition × Arm Means & 5-Channel Compute Ledger

### 3.1 Mean `U_all` / `U_core` / `U_rev` Across All 7 Track-A Dev Conditions

| Cond | `Tree_WP` (`U_all / U_core / U_rev`) | `MatchedRev_WP` | `Flat_WP` | `Tree_NoP` | `MatchedRev_NoP` | `Flat_NoP` |
| --- | --- | --- | --- | --- | --- | --- |
| `DH_P1` | `0.9302 / 0.9449 / 0.9600` | `0.9302 / 0.9449 / 0.9600` | `0.9296 / 0.9431 / 0.9348` | `0.9099 / 0.8903 / 0.9596` | `0.9099 / 0.8903 / 0.9596` | `0.9068 / 0.8819 / 0.9348` |
| `DH_P2` | `0.9157 / 0.9058 / 0.9600` | `0.9157 / 0.9058 / 0.9600` | `0.9153 / 0.9047 / 0.9348` | `0.9099 / 0.8903 / 0.9596` | `0.9099 / 0.8903 / 0.9596` | `0.9068 / 0.8819 / 0.9348` |
| `DH_P3` | `0.9068 / 0.8819 / 0.9596` | `0.9068 / 0.8819 / 0.9596` | `0.9064 / 0.8809 / 0.9348` | `0.9099 / 0.8903 / 0.9596` | `0.9099 / 0.8903 / 0.9596` | `0.9068 / 0.8819 / 0.9348` |
| `DH_P4` | `0.7868 / 0.8190 / 0.8493` | `0.7868 / 0.8190 / 0.8493` | `0.7858 / 0.8161 / 0.8486` | `0.7751 / 0.7874 / 0.8504` | `0.7751 / 0.7874 / 0.8504` | `0.7751 / 0.7875 / 0.8486` |
| `DL_P1` | `0.9421 / 0.9485 / 0.9176` | `0.9421 / 0.9485 / 0.9176` | `0.9395 / 0.9451 / 0.9102` | `0.9069 / 0.9025 / 0.9139` | `0.9069 / 0.9025 / 0.9139` | `0.9069 / 0.9025 / 0.9102` |
| `EL_P1` | `0.9425 / 0.9485 / 0.9176` | `0.9425 / 0.9485 / 0.9176` | `0.9402 / 0.9454 / 0.9176` | `0.9069 / 0.9025 / 0.9139` | `0.9069 / 0.9025 / 0.9139` | `0.9069 / 0.9025 / 0.9102` |
| `EH_P1` | `0.9324 / 0.9450 / 0.9608` | `0.9324 / 0.9450 / 0.9608` | `0.9325 / 0.9452 / 0.9618` | `0.9099 / 0.8903 / 0.9596` | `0.9099 / 0.8903 / 0.9596` | `0.9068 / 0.8819 / 0.9348` |

### 3.2 5-Channel Compute Ledger (`DH_P1`, `DH_P3`, `DH_P4` — 16-lineage totals)

| Cond / Arm | Solves | Cand Evals | Screen Evals | Aux Evals (`main / retro`) | Surrogate `f,g` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DH_P1` `Tree_WP` | `5,153` | `15,919` | `76,883` | `1,827` (`363 / 1,464`) | `231,180` |
| `DH_P1` `MatchedRev_WP` | `5,153` | `15,913` | `76,883` | `1,620` (`160 / 1,460`) | `230,976` |
| `DH_P1` `Flat_WP` | `4,802` | `13,873` | `76,883` | `160` (`160 / 0`) | `214,883` |
| `DH_P3` `Tree_WP` | `5,365` | `16,335` | `77,306` | `1,805` (`381 / 1,424`) | `236,732` |
| `DH_P3` `MatchedRev_WP` | `5,365` | `16,329` | `77,306` | `1,585` (`176 / 1,409`) | `236,560` |
| `DH_P4` `Tree_WP` | `8,271` | `22,643` | `77,717` | `801` (`245 / 556`) | `364,402` |
| `DH_P4` `MatchedRev_WP` | `8,271` | `22,643` | `77,717` | `675` (`160 / 515`) | `364,394` |

`U6_Tree` consistently consumes **more** auxiliary operations (`+12.8%` in `DH_P1`: `1,827` vs `1,620`; `+18.7%` in `DH_P4`: `801` vs `675`) and equal-or-slightly-more candidate/surrogate evaluations than `AdaptiveFlat_MatchedRevision`, for **zero (`0.000000`)** predictive improvement on `U_rev`, `U_core`, `U_all`, and `E13`.

---

## 4. Exact Mechanistic Root-Cause Analysis (Spec-Conforming Structural Findings, Zero Bugs)

Independent focused replays of all three mechanisms by both Neon and Tier-1 Codex (`02_codex_dev_audit.md`) confirm that **every mechanism followed the frozen V6/V5 specification faithfully**; none of the three failures stem from implementation bugs:

1. **Why `Family 2 (U6_Tree vs MatchedRevision) == 0.000000` and `GraphDisabled_Diag == Tree == MatchedRevision` (`0.000000`)**:
   - In V6 `DH_P1`, there are `|U_open| = 12` open domains (`11` pool domains `P00..P10` + `C1`) at `E25`, which lies strictly within Stage A's screening cap (`U6_RETRO_MAX_SCREEN_DOMAINS = 16`) and the reserved retroactive auxiliary budget (`U6_RETRO_RESERVE_AUX_EVALS = 32`).
   - Consequently, in `DH_P1` `WithPrior`, `AdaptiveFlat_MatchedRevision` screened all `12` targets in all `16` lineages via Stage-A 0-solve compatibility scoring and retrieved **`47/48` (`97.9%`)** siblings in its top 4.
   - By comparison, `U6_Tree`'s Phase-I derivation-DAG blanket contained **`46/48`** siblings, its Phase-I top 4 contained **`43/48`**, and its first 4 admitted targets **including Phase-II fallback** contained **`44/48` (`91.7%`)**; both arms ultimately checked all `12` targets per lineage.
   - After `E25`, `U6_Tree` and `MatchedRevision` matched exact wire bytes on **`43/48`** `WithPrior` and **`46/48`** `NoPrior` sibling deployments (while `GraphDisabled_Diag` matched `MatchedRevision` on **`48/48`** in each prior setting), and produced **identical scored `U_rev` utilities (`0.000000` paired difference in every lineage and condition)** on the development benchmark.
   - **Scoped scientific conclusion**: Within this registered V6 development regime (`|U_open| = 12`, within Stage A's `16`-target cap and Stage B's execution budget), flat Stage-A compatibility screening already matches `U6_Tree` on every scored utility endpoint while achieving higher top-4 sibling recall (`47/48` vs `44/48`) and lower auxiliary compute (`1,620` vs `1,827` in `DH_P1`). *(Because Stage A has a `16`-target cap and Stage B has fixed execution caps, this establishes parity in the registered `|U_open| = 12` regime rather than a universal `|U_open| <= 32` law.)*

2. **Why `DH_P1_delta_rev_vs_flat = +0.025207` and `DH_P2_delta_rev_vs_flat = +0.025207` (`< +0.04` floor)**:
   - Under `P1` Gaussian noise (`sigma = 0.024`) and the frozen `23`-type catalog (`type_id 0..22`), `AdaptiveFlat_WithPrior` already achieved **`0.936136`** on siblings at `E03B` and **`0.934773`** on the registered `E25/terminal` `U_rev` endpoint (of `48` `E03B` sibling winners, `47` were `fresh` and `1` was `active_refit`; only `1` event used all `36` solves).
   - Retroactive revision produced **`10` positive paired differences** (led by a dramatic rescue on `L02`, where fresh searches skipped true `type_id = 20` on two siblings, lifting `U_rev` from `0.678007` to `0.978014`, `+0.300007`, plus `9` smaller gains including `L12 = +0.0342` and `L09 = +0.0195`), **`5` exact ties (`0.0000`)**, and **`1` slight regression on `L15` (`-0.004393`)**, yielding mean `+0.025207` (`SE = 0.018483`), below the pre-registered `+0.04` floor.
   - *(On `L07 P08`, where all 6 primary arms scored `U = 0.0000`: Codex confirmed the ridge initializer for linear `type_id = 9` had nonzero gradient and continuous L-BFGS-B improved, but grid-snapping worsened the wire-decoded objective from `0.116020982684` to `0.116086882048` (`+6.59e-5 > 1e-9`), cleanly triggering spec-mandated `OPT_FAILED` under inherited V5 Appendix B.4 across all 6 primary arms at `E23` and all 4 revision-capable arms at `E25`, while ordinary Flat ran 0 `E25` retro fits.)*

3. **Why `DH_P4__U6_Tree_WithPrior` had `cov = 71/176 = 0.403409 < 0.45`**:
   - `P4` combines Gaussian base noise with **`12%` signed uniform shocks of magnitude `0.48–0.96`**. Certification uses **exact Clopper-Pearson binomial lower confidence bound (LCB) + trimmed RMS** (`u6_coding_and_eb.py:1066`).
   - All 6 arms issued `112` assessment receipts each (`WithPrior` arms covered `71/176 = 0.4034`; `NoPrior` arms covered `70/176 = 0.3977`). For `U6_Tree_WithPrior`, of `68` rejected receipts, **`45` failed Clopper-Pearson alone** and **`23` failed both screens**, with shocks visibly present in **`66/68`** rejected holdouts.
   - Across all 6 arms on `P4`, **`0 / 261`** MC-audited certified receipts were formally false (`0 / 44` for `Tree_WP`), and both `Tree_WP` and `MatchedRevision_WP` had `2/71` (`2.82% <= 3%`) operational excursions (both on `L15 N1` at clean RMSE `0.149660` and `0.143536` vs `tol = 0.12`). The coverage miss is genuine, conservative certificate withholding under `P4` shocks.

---

## 5. Open Deferred Items & Strategic Decision Request

All 6 deferred items from `04_web_go_dev_verdict.md` remain explicitly open and untouched for the single bounded post-dev closure:
- **Deferred P1**: `P1-3` (validated next-event transition contract rejecting repeated/skipped/negative/boolean/rewound indices before state mutation), `P1-5` (exact repo-relative path check + externally anchored confirmation freeze authorization record).
- **Deferred Harness Guard**: Unconditional pre-execution refusal for invalid G0 in `--mode dev`.
- **Deferred P2**: `P2-1` (independent probe-only `#8` mutation assertion + `load_tag` consistency), `P2-5` (`AnnAssign`/tuple-unpacking in `#10` static AST check), `P2-6` (unconditional checkpoint parent-dir `fsync` on open).

**Core Strategic Question for Tier-2 Audit (`6 Pro` Max) & PI Adjudication**:
Given this verified, un-hacked `736`-run diagnostic outcome (strictly preserving all frozen V6 floors, conditions, endpoints, and comparators — **ZERO** threshold weakening or comparator nerfing):
1. **Option A — Bounded Closure + Frozen One-Shot V6 Confirmation (`Track A 2,016` + `Track B 576`)**: Close the 6 deferred correctness/enforcement items cleanly, freeze on external 32-byte OS CSPRNG secrets, and execute the one-shot Track-A + Track-B confirmation to lock in a **zero-leakage, pre-registered confirmatory study** establishing both positive guarantees (0 formal false certs, 100%/0% MDL relation revocation, delayed-release prior transfer) and the **sharply controlled negative/boundary hierarchy law** (plus unseen Track-B evidence).
2. **Option B — Hold Confirmation & Escalate Strategic Fork to PI**: Do NOT spend V6 confirmation yet; present the complete sealed V5 + V6-dev empirical boundary evidence to the PI to choose between executing Option A as-is vs. opening a distinct prospective scaling study (where `|U_open|` exceeds flat Stage-A screening capacity and scarce fresh budgets cannot exhaustively solve coupled families before Aufhebung).
