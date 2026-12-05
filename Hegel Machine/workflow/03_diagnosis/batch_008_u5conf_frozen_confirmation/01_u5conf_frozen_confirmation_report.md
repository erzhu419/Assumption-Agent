# Round 8 (`batch_008_u5conf_frozen_confirmation`) — Locked 512-Run `u5conf` Confirmation Report

## 0. Executive Summary & Honest Frozen Outcome

- **Preregistered Primary Gate Verdict (`n = 32` paired lineages, `mode_b_online_search`)**: **`FAIL`**
  - **`G0` (Protocol, Isolation & Contract Integrity)**: **PASS** (`0` engine contract errors across all 512 runs / 6,144 event ledgers).
  - **`G1` (`P1_ValidAbstractPrior`)**: **FAIL** (`hard_failure_reasons`: `G1_effect_floor_not_met`). The preregistered `+0.02` effect floor applies to **both** `P1` contrasts (`u5_gate_evaluator.py:377-385`): `delta_prior_overall = +0.00673` (`95% CI = [-0.00064, +0.01409]`, `p = 0.0719`) failed both `LCB > 0` and the `+0.02` floor; `delta_arch_overall = +0.01471` (`95% CI = [+0.00576, +0.02366]`, `p = 0.00213`, Holm-adjusted `p = 0.0149`) passed `LCB > 0` and Holm-Bonferroni rejection, **but also fell below the binding `+0.02` `G1` effect floor**.
  - **`G2` (`P2_OutdatedPartialPrior`)**: **FAIL** (`hard_failure_reasons`: `G2_false_wormhole_revocation_rate_below_floor` [`24/32 = 75.0% < 90%`, Clopper-Pearson `95% LCB = 59.39%`]; `uncertain_reasons`: `G2_lcb_straddles_zero` on `delta_prior_overall = +0.00642` [`LCB = -0.000088`, `p = 0.0530`] and `delta_prior_event4_sibling = +0.05746` [`LCB = -0.01159`, `p = 0.0997`]). Meanwhile, all remaining `G2` gate criteria passed: `delta_arch_overall = +0.00979` (`p = 0.00269`, Holm `p = 0.0161`), `delta_arch_event4_sibling = +0.25817` (`p = 1.63e-8`, Holm `p = 1.30e-7`), `sibling_b_noninterference_violations = 0`, and observed `valid_prior_destruction_rate = 1/96 = 1.04% <= 5%` (diagnostic Clopper-Pearson `95% UCB = 4.85%`).
  - **`G3` (`P3_AdversarialGarbagePrior`)**: **PASS** (non-inferiority within the preregistered `-0.01` margin: `delta_cum_vs_tree_noprior = -0.000283`, paired-t `95% LCB = -0.000860 > -0.01`; `solves_ratio = 1.051x <= 1.15x`; `evals_ratio = 1.061x <= 1.15x`).
  - **`G4` (`P4_PairedContamination`)**: **NOT PASSED (UNCERTAIN)** (`uncertain_reasons`: `G4_lcb_straddles_zero`). `G4` gates on the two paired-t contrast lower bounds (`u5_gate_evaluator.py:503-518`): `delta_prior_p4 = +0.00941` (`95% CI = [-0.00075, +0.01957]`, `p = 0.0684`) straddled zero, while `delta_arch_p4 = +0.00709` (`95% CI = [+0.00118, +0.01300]`, `p = 0.02035`, Holm `p = 0.1017`) passed `LCB > 0`. Reported `P4` diagnostics (`Tree_WP`): false-relation revocation = `29/32 = 90.63%`, valid-prior destruction = `3/96 = 3.13%`, `scope_errors = 2`, `incorrect_closure = 2`, `E05` exception recovery = `17/32 = 53.1%`.
  - **2×2 Superadditive Interaction $\Gamma = (U_{\text{Tree,WP}} - U_{\text{Tree,NoP}}) - (U_{\text{Flat,WP}} - U_{\text{Flat,NoP}})$**:
    - **`P1_ValidAbstractPrior`**: **$\Gamma = +0.01235$** (`95% CI = [+0.00366, +0.02104]`, `raw p = 0.00683`, **Holm-adjusted `p = 0.02731` — REJECTED at $\alpha = 0.05$**).
    - **`P2_OutdatedPartialPrior`**: $\Gamma = +0.00743$ (`95% CI = [+0.00109, +0.01378]`, `raw p = 0.02316`, Holm `p = 0.06949`).
    - **`P4_PairedContamination`**: $\Gamma = +0.00495$ (`95% CI = [-0.00085, +0.01074]`, `raw p = 0.09173`, Holm `p = 0.18346`).
    - **`P3_AdversarialGarbagePrior` (negative control)**: $\Gamma = +0.00042$ (`95% CI = [-0.00040, +0.00123]`, `raw p = 0.30356`, Holm `p = 0.30356`).

Per the locked confirmation protocol (`GO_U5CONF` Section 3C), **zero source modifications, zero seed extensions, zero dev+conf pooling, and zero post-hoc re-runs** were performed. This single frozen cohort outcome is reported verbatim.

---

## 1. Exact Provenance & Execution Integrity

| Provenance Field | Verified Value |
|---|---|
| Exact Audited Code Pin (`git_head`) | `a10cff195830a464a765a4b0b71aeb2a0f438d2d` (sparse detached checkout; `git_u5_dirty = false`, `git_driver_dirty = false`) |
| Pre-Run Artifact Archive Commit | `5a3b5e91e67441cc6bbe202aa2a6a651179503c7` (`0` code/script/test diff vs `a10cff195`) |
| `audit_status` | `tier1_audited_exact_pin` (Tier-1 Codex `PASS`, Tier-2 ChatGPT `6 Pro` Max `GO_U5CONF`) |
| Execution Entry Point | Unmodified `hegel_machine.u5.u5_runner.run_u5_suite("confirmation", g0_passed=True, eval_mode="mode_b_online_search", record_traces=True)` |
| Execution Mode & Wall Time | Sequential single-threaded BLAS (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), `3052.5s` (`50.9 min`) |
| Cohort Dimensions | `32` lineages (`0..31`, seeds `20650000 + 1009 * lineage_idx`) × `4` regimes × `4` primary arms = **`512` runs** |
| Statistical Unit | **`32` paired lineages** (frozen two-sided 95% paired-t LCB convention, `t_crit_95 = 2.039513`) |
| `manifest_sha256` | `53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3` |
| Byte-Identical `g0_receipt_sha256` | `9d879779173e60e85b7907d80d0c452e15bb950cc5a40e457ccbbc5c8649f545` (exact match to Batch 007) |
| `driver_sha256` (`run_u5_dev_sweep.py`) | `85579269d7e12d4483dd4f4d727c7eebb3798c70c12aa9c5bd8f651f2da479e5` |
| `launcher_sha256` (`run_u5_conf_launcher.py`) | `62f47f5a0b5a17a5cc81c1065cda17e430aedc0b13d2d0c8d511ff4163dce7fa` |
| `full_results_sha256` (`u5conf_results_full.json`) | `7b49ffc37afd54cde24a86adfbc0c797405d80b6950aeeef0887f8873d2ebc77` (12 MB local raw ledger, 512 runs + full traces) |
| Runtime Environment | Python `3.10.12`, NumPy `2.2.6`, SciPy `1.15.3` |

---

## 2. Complete Regime × Arm Performance Table (`n = 32` Lineages per Cell)

| Regime | `Tree_WP` Overall | `Flat_WP` Overall | `Tree_NoP` Overall | `Flat_NoP` Overall | `delta_arch` (`Tree_WP - Flat_WP`) | `delta_prior` (`Tree_WP - Tree_NoP`) | `delta_arch_E4_sib` | `Tree_WP` Scarce / `Flat_WP` Scarce |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1_ValidAbstractPrior` | `0.9108` | `0.8961` | `0.9041` | `0.9018` | **`+0.0147`** (`24/3/5`, `p=0.0021`, Holm `0.0149`) | `+0.0067` (`19/0/13`, `p=0.0719`) | `+0.2364` (`27/3/2`) | `0.8444` / `0.8585` |
| `P2_OutdatedPartialPrior` | `0.9105` | `0.9007` | `0.9041` | `0.9018` | **`+0.0098`** (`26/2/4`, `p=0.0027`, Holm `0.0161`) | `+0.0064` (`17/0/15`, `p=0.0530`) | **`+0.2582`** (`28/2/2`, `p=1.63e-8`, Holm `1.30e-7`) | `0.8434` / `0.8555` |
| `P3_AdversarialGarbagePrior` | `0.9038` | `0.9011` | `0.9041` | `0.9018` | `+0.0028` (`17/4/11`) | **`-0.0003`** (`0/31/1`, `p=0.3251`) | `+0.1589` (`23/4/5`) | `0.8305` / `0.8367` |
| `P4_PairedContamination` | `0.8865` | `0.8794` | `0.8771` | `0.8749` | `+0.0071` (`17/8/7`, `p=0.0203`, Holm `0.1017`) | `+0.0094` (`16/7/9`, `p=0.0684`) | `+0.2029` (`22/8/2`) | `0.8378` / `0.8483` |

---

## 3. Preregistered Gates (`G0–G4`), Standalone Holm-Bonferroni & 2×2 Interaction $\Gamma$

### 3.1 Gate-by-Gate Breakdown (`n = 32`, Frozen Paired-t 95% CIs)
| Gate | Status | Key Metric(s) | Paired-t 95% CI `[LCB, UCB]` | Two-Sided `p` | Gate Outcome Reason |
|---|---|---|---|---:|---|
| **`G0`** | **PASS** | `13/13` receipt checks, `0/512` contract errors | — | — | Exact pin & contract invariants satisfied |
| **`G1`** (`P1`) | **FAIL** | `delta_prior_overall = +0.00673` | `[-0.00064, +0.01409]` | `0.07190` | **Hard fail**: fails `LCB > 0` and `< 0.02` `G1` effect floor (strong `Tree_NoPrior = 0.9041`) |
| **`G1`** (`P1`) | **FAIL** *(LCB/Holm pass, floor fail)* | `delta_arch_overall = +0.01471` | `[+0.00576, +0.02366]` | `0.00213` | Positive & Holm-significant (`adj_p = 0.0149`), **but `< 0.02` binding `G1` effect floor** |
| **`G2`** (`P2`) | **FAIL** | `false_wormhole_revoked = 24/32 (75.0%)` | Clopper-Pearson `95% LCB = 59.39%` | — | **Hard fail**: `< 90%` revocation floor (missed lineages `[1, 7, 9, 14, 16, 19, 28, 29]`) |
| **`G2`** (`P2`) | *(uncertain)* | `delta_prior_overall = +0.00642` | `[-0.000088, +0.01292]` | `0.05299` | Straddles zero by `8.8e-5` (`G2` gates on `LCB > 0`, no `+0.02` floor) |
| **`G2`** (`P2`) | *(uncertain)* | `delta_prior_event4_sibling = +0.05746` | `[-0.01159, +0.12651]` | `0.09966` | Straddles zero |
| **`G2`** (`P2`) | *(gate sub-criteria pass)* | `delta_arch_overall = +0.00979`; `delta_arch_E4_sib = +0.25817`; `B-viol = 0`; `valid_prior_destruction_rate = 1/96 = 1.04% <= 5%` *(diagnostic 95% UCB = `4.85%`)* | `[+0.00367, +0.01592]`; `[+0.18847, +0.32788]` | `0.00269`; `1.63e-8` | Both Holm-significant (`0.0161`, `1.30e-7`); zero B-violations & observed destruction rate `<= 5%` gate pass |
| **`G3`** (`P3`) | **PASS** | `delta_cum = -0.000283`; `solves_ratio = 1.051x`; `evals_ratio = 1.061x` | `[-0.000860, +0.000294]` | `0.32505` | Non-inferiority (`LCB > -0.01`) & `<= 1.15x` compute ratios passed cleanly |
| **`G4`** (`P4`) | **NOT PASSED** | `delta_prior_p4 = +0.00941` | `[-0.00075, +0.01957]` | `0.06841` | Uncertain (`LCB` straddles zero; `G4` gates strictly on the two `P4` contrast LCBs) |
| **`G4`** (`P4`) | *(contrast pass + diagnostics)* | `delta_arch_p4 = +0.00709` *(gate criterion)*; diagnostics: `rev = 29/32 (90.63%)`, `dest = 3/96 (3.13%)`, `scope_err = 2`, `inc_cl = 2`, `E05 rec = 17/32 (53.1%)` | `[+0.00118, +0.01300]` | `0.02035` | `delta_arch_p4` passes `LCB > 0` (nominal `p = 0.0203`, Holm `0.1017`); revocation/destruction/E05 reported as diagnostics |

### 3.2 Standalone Holm-Bonferroni Family (8 Contrasts, $\alpha = 0.05$)
| Rank | Contrast | Mean | Paired-t 95% CI | Raw `p` | Holm-Adjusted `p` | Reject ($\alpha=0.05$) |
|---:|---|---:|---|---:|---:|:---:|
| 1 | `P2_event4_arch` | `+0.25817` | `[+0.18847, +0.32788]` | `1.63e-8` | **`1.30e-7`** | **TRUE** |
| 2 | `P1_delta_arch` | `+0.01471` | `[+0.00576, +0.02366]` | `0.00213` | **`0.01492`** | **TRUE** |
| 3 | `P2_delta_arch` | `+0.00979` | `[+0.00367, +0.01592]` | `0.00269` | **`0.01613`** | **TRUE** |
| 4 | `P4_delta_arch` | `+0.00709` | `[+0.00118, +0.01300]` | `0.02035` | `0.10175` | `false` |
| 5 | `P2_delta_prior` | `+0.00642` | `[-0.00009, +0.01292]` | `0.05299` | `0.21196` | `false` |
| 6 | `P4_delta_prior` | `+0.00941` | `[-0.00075, +0.01957]` | `0.06841` | `0.21196` | `false` |
| 7 | `P1_delta_prior` | `+0.00673` | `[-0.00064, +0.01409]` | `0.07190` | `0.21196` | `false` |
| 8 | `P2_event4_prior` | `+0.05746` | `[-0.01159, +0.12651]` | `0.09966` | `0.21196` | `false` |

### 3.3 4-Regime 2×2 Interaction $\Gamma$ Family ($\alpha = 0.05$)
| Rank | Regime | $\Gamma$ Mean | Paired-t 95% CI | Raw `p` | Holm-Adjusted `p` | Reject ($\alpha=0.05$) |
|---:|---|---:|---|---:|---:|:---:|
| 1 | `P1_ValidAbstractPrior` | **`+0.01235`** | `[+0.00366, +0.02104]` | `0.00683` | **`0.02731`** | **TRUE** |
| 2 | `P2_OutdatedPartialPrior` | `+0.00743` | `[+0.00109, +0.01378]` | `0.02316` | `0.06949` | `false` |
| 3 | `P4_PairedContamination` | `+0.00495` | `[-0.00085, +0.01074]` | `0.09173` | `0.18346` | `false` |
| 4 | `P3_AdversarialGarbagePrior` | `+0.00042` | `[-0.00040, +0.00123]` | `0.30356` | `0.30356` | `false` |

---

## 4. Global Safety Totals & Truncation Telemetry Across All 512 Runs

| Global Counter (All 512 Runs = 32 Lineages × 4 Regimes × 4 Arms) | Observed Total | Forensic Breakdown |
|---|---:|---|
| `engine_contract_errors_sum` | **`0`** | `0` across all 512 runs / 6,144 events |
| `sibling_b_noninterference_violations_sum` | **`0`** | `0` across all 512 runs (every arm, every regime) |
| `incorrect_closure_count_sum` (`affected_runs`) | **`32`** (`32` runs) | Exactly `2` in each of the 16 `(regime, arm)` cells, **all 32 occurring at `E12_return_terminal` on `B1_protected_full`** (`0` at `E10`). Affected lineage sets: `P1 WithPrior` arms `{16, 31}` vs `P1 NoPrior` arms `{30, 31}` (showing prior exposure shifted which lineage triggered closure error in `P1`, so equal cell counts do not establish non-prior causality); `P2`/`P3` all arms `{30, 31}`; `P4` all arms `{11, 23}`. |
| `scope_errors_sum` | **`12`** | Strictly in `P4_PairedContamination` lineages `{9, 10}` (`Tree_WP = 2`, `Flat_WP = 2`, `Tree_NoP = 4`, `Flat_NoP = 4`) |
| `false_branch_count_sum` | `3,007` | Full unfavorable accuracy diagnostic retained |
| `budget_exhausted_batches` / `search_truncated_batches` | `865` / `865` | Out of `6,656` total batches (`855 updated`, `10 incumbent_keep`, `0 abstain`, `5,475` unvisited skeletons, `0` cap overruns across `6,144` event ledgers) |

---

## 5. Honest Scientific Synthesis & Paper-2 Claim Boundaries

1. **What IS Cleanly Established on Frozen Confirmation (`n = 32`)**:
   - **Adversarial-Prior Non-Inferiority & Compute Parity (`G3 PASS`)**: Under 100% adversarial garbage priors (`P3`), provenance-gated quarantine satisfies preregistered non-inferiority within the `-0.01` margin (`delta_cum = -0.000283`, paired-t `95% LCB = -0.000860 > -0.01`; `31` ties and `1` small loss across 32 lineages) at `1.051x` solves and `1.061x` candidate evaluations (`<= 1.15x` ceiling).
   - **Living-Tree Architectural Advantage & `P1` 2×2 Superadditive Synergy**: Against an equally budgeted strong `AdaptiveFlat_WithPrior` baseline sharing the exact same proposer, prefix code, and quarantine registry, `U5_Tree_WithPrior` delivers Holm-Bonferroni significant gains on `P2` Event-4 retroactive sibling consolidation (`+0.2582`, `adj_p = 1.30e-7`), `P1` overall (`+0.0147`, `adj_p = 0.0149`), `P2` overall (`+0.0098`, `adj_p = 0.0161`), and a Holm-significant positive 2×2 superadditive interaction $\Gamma = +0.01235$ in `P1` (`adj_p = 0.0273`), alongside `0/512` protected-B noninterference violations and observed `valid_prior_destruction_rate = 1/96 = 1.04% <= 5%` in `P2` (diagnostic `95% UCB = 4.85%`).
   - **Honest Trade-Off Exposed**: On immediate scarce-shot episodes (`P1` scarce-shot diagnostic), `AdaptiveFlat_WithPrior` outperforms `U5_Tree_WithPrior` (`0.8585 vs 0.8444`, `delta_arch = -0.0141`, `p = 0.0047`), whereas `U5_Tree_WithPrior` delivers large Event-4 retroactive sibling consolidation gains across all four regimes (`+0.1589` in `P3`, `+0.2029` in `P4`, `+0.2364` in `P1`, `+0.2582` in `P2`) and positive overall architectural point estimates in all four regimes (Holm-significant in `P1` and `P2`, nominal `p = 0.0203` in `P4`, non-significant in `P3`).
2. **What IS NOT Established (Must Be Reported Honestly as Negative / Inconclusive)**:
   - **Preregistered `G1` `+0.02` Effect Floor (`G1 FAIL`)**: In `P1`, **both** `delta_prior_overall` (`+0.00673` over the strong `0.9041` `Tree_NoPrior` control, `p = 0.0719`) AND `delta_arch_overall` (`+0.01471`, Holm `p = 0.0149`) fell below the binding `+0.02` `G1` effect floor. Across `P1`/`P2`/`P4` (where `Tree_NoPrior` baselines are `0.9041` in `P1`/`P2` and `0.8771` in `P4`), incremental prior lifts (`+0.0067`, `+0.0064`, `+0.0094`) are positive in point estimate but all straddle `0` on two-sided paired-t 95% LCBs (`p = 0.053–0.072`).
   - **False-Relation Revocation Floor in `P2` (`G2 FAIL`)**: Clean-regime false-wormhole revocation reached `24/32 = 75.0%` (`LCB = 59.39%`), below the `90%` floor (even though diagnostic `P4` revocation reached `29/32 = 90.63%`).
   - **Composite Dual-Superiority Gate (`verdict = FAIL`)**: The strict preregistered conjunction `G0 ∧ G1 ∧ G2 ∧ G3 ∧ G4` fails; Paper 2 must NOT claim full preregistered dual-superiority pass and must frame empirical evidence transparently around the passed gates (`G0`, `G3`), the Holm-significant architectural & `P1` $\Gamma$ interaction findings (`P2_event4_arch`, `P1_delta_arch`, `P2_delta_arch`, `P1` $\Gamma$), and the documented `G1`/`G2`/`G4` failures and limitations (including the `32` `E12_return_terminal` `B1_protected_full` incorrect closures and `12` `P4` scope errors).
