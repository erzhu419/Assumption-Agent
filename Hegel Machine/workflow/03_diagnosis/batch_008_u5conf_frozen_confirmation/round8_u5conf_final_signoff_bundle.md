# Hegel Machine U5 — Round 8 Locked 512-Run `u5conf` Confirmation Dossier (Final Code-Hub Sign-Off Request)
- **Public Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `paper2/hegel-u5-tree-duality`
- **Exact Audited Frozen Code Commit**: `a10cff195830a464a765a4b0b71aeb2a0f438d2d` (`0` code/script/test diff)
- **Independent Tier-1 Codex `read-only` Audit (Pass 2 on 512-Run Ledger & Report)**: **`VERDICT: PASS` (`P0_COUNT: 0`, `P1_COUNT: 0`, `P2_COUNT: 0`)**
- **Honest Frozen Primary Gate Verdict (`n = 32` paired lineages)**: **`FAIL`** (`G0 PASS`, `G3 PASS`, `G1 FAIL`, `G2 FAIL`, `G4 NOT PASSED`; Holm-significant architectural wins on `P2_event4_arch` [`adj_p=1.30e-7`], `P1_delta_arch` [`adj_p=0.0149`], `P2_delta_arch` [`adj_p=0.0161`], and Holm-significant positive 2x2 interaction `Gamma` in `P1` [`+0.01235`, `adj_p=0.0273`])

---

## Section 1 — `01_u5conf_frozen_confirmation_report.md`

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


---

## Section 2 — Independent Tier-1 Codex `read-only` Audit (Pass 2 — Verbatim `02_codex_audit.md`, `0/0/0 PASS`)

**Pass 2 audit passes.** All four Pass 1 findings are resolved. The frozen experiment verdict remains **`FAIL`**. The pinned evaluator reproduced the gate results in both JSON files from the 512 saved records. No files were changed and no experiment was rerun.

1. **Provenance.** The diff from `a10cff195830a464a765a4b0b71aeb2a0f438d2d` to `HEAD` and the porcelain status were both empty for `src/`, `scripts/`, and `tests/`. The SHA-256 digests for `g0_receipts.json` (`9d879779…649f545`) and `u5conf_results_full.json` (`7b49ffc3…2ebc77`) matched the full Pass 1 values.
2. **Incorrect closures.** Report line 96 matches all 32 trace-derived closures at `E12_return_terminal` on `B1_protected_full`, with zero at `E10`. The affected lineages are `{16, 31}` for P1 WithPrior, `{30, 31}` for P1 NoPrior and all P2/P3 arms, and `{11, 23}` for all P4 arms. The report explicitly says equal cell counts do not establish non-prior causality.
3. **G1 floor.** Both P1 contrasts fail the binding `+0.02` floor (`+0.00673` prior and `+0.01471` architecture). The floor does not apply to P2 or P4.
4. **Gate criteria versus diagnostics.** G2 gates on the observed destruction rate of `1/96 = 1.04% ≤ 5%`, with the `4.85%` UCB labeled diagnostic. G4 gates only on the two contrast lower bounds. Revocation, destruction, and E05 recovery are diagnostics.
5. **Synthesis scope.** G3 establishes non-inferiority within the `−0.01` margin, not zero negative transfer. E04 architecture effects span `+0.1589` to `+0.2582` across all four regimes. Overall architecture is Holm-significant in P1/P2, nominally significant only in P4 (`p = 0.0203`), and non-significant in P3. The `Tree_NoPrior` baselines are `0.9041` in P1/P2 and `0.8771` in P4.

```text
VERDICT: PASS
P0_COUNT: 0
P1_COUNT: 0
P2_COUNT: 0
```

---

## Section 3 — Archived Tier-1 Codex `read-only` Audit (Pass 1 — Verbatim `02_codex_audit_pass1.md`, Full 512-Run Ledger Verification)

## Round 8 independent read-only audit

**Audit FAIL on two material report inaccuracies.** The pinned code, saved provenance, 512-run ledger, and statistical evaluator reconciled. The frozen scientific verdict remains `FAIL`: G0 and G3 passed, G1 and G2 failed, and G4 did not pass because its prior contrast was uncertain. No files were changed and no confirmation scoring was rerun.

### Verified

- **Code and isolation.** HEAD `5a3b5e91e67441cc6bbe202aa2a6a651179503c7` has zero diff lines against `a10cff195830a464a765a4b0b71aeb2a0f438d2d` and zero porcelain entries under `src/`, `scripts/`, and `tests/`. The Paper-1 base diff touches zero sealed U4 files. `/tmp/u5conf_pin_a10cff195` is absent from disk and Git’s worktree registry.
- **Hashes and launch.** The Batch 007 and 008 G0 receipts are byte-identical. The independently computed receipt, full-results, launcher, driver, and manifest SHA-256 values match all supplied or recorded values. All nine module hashes match the receipt, saved provenance, and audited Git blobs. Both saved provenance objects record the exact pin, both dirty flags `false`, and `tier1_audited_exact_pin`. The launcher has one call to the unchanged confirmation suite in Mode B with traces enabled, no cohort override, and no `TEST_ONLY` path.
- **Ledger and evaluator.** The ledger contains the exact `32 × 4 × 4` cohort with the required seeds and 12 events per run. All 6,144 event and 512 lineage `assert_invariants` checks passed with zero cap overruns. Independent totals were **0** contract errors, **0** sibling-B violations, **32** incorrect closures in **32** runs with exactly **2 per cell**, **12** scope errors, and **3,007** false branches. Of 6,656 batches, the same 865 were exhausted and truncated, with 855 updates, 10 incumbent keeps, zero abstentions, and 5,475 unvisited skeletons. Evaluating only the saved score records reproduced the `gates` bytes in both JSON files exactly. Reported numerical estimates, intervals, p-values, Holm results, interaction estimates, revocation and destruction counts, and aggregate totals matched at displayed precision.

### Report findings

- **P1 — Incorrect closure attribution, line 96.** Both P1 WithPrior arms had incorrect closures on lineages `{16,31}`, while both NoPrior arms had them on `{30,31}`. All 32 incorrect closures occurred at `E12_return_terminal` on `B1_protected_full`, none at E10. Equal cell counts do not establish the report’s causal claim that the errors were not prior-induced. A direct counterexample is in `u5conf_results_full.json:184279–184295` and `184911–184928`.
- **P1 — Misstated preregistered floor, lines 59 and 110.** P1’s architecture contrast was Holm-significant, but its mean `+0.01471` failed the binding `+0.02` floor. The floor applies to **both** P1 contrasts, not to P2 or P4. The overall gate verdicts are unchanged. See `u5_gate_evaluator.py:377–385`, `420–441`, and `503–518`.
- **P2 — Diagnostics presented as gate criteria, lines 63 and 66.** G2 gates on the observed destruction rate `≤5%`, not the reported upper confidence bound. G4 gates on two contrast lower bounds, not revocation, destruction, or E05 recovery.
- **P2 — Synthesis overstates scope, lines 106–110.** G3 established non-inferiority within a `−0.01` margin, not zero negative transfer. The quoted E04 range covers P1/P2 only. Across all four regimes it was `+0.1589` to `+0.2582`, and the overall architecture gains were not statistically established in all four. The P4 Tree_NoPrior baseline was `0.8771`, not `0.9041`.

```text
VERDICT: FAIL
P0_COUNT: 0
P1_COUNT: 2
P2_COUNT: 2
```

---

## Section 4 — External Fail-Closed Confirmation Launcher (`run_u5_conf_launcher.py`)
```python
#!/usr/bin/env python3
"""Fail-Closed External Launcher for the Locked 512-Run U5 Confirmation Cohort (`suite="confirmation"`).

Follows ChatGPT Web 6 Pro Max Round-7 GO_U5CONF Section 3A-3C strictly:
  - Runs against an immutable detached checkout pinned at exact audited commit
    `a10cff195830a464a765a4b0b71aeb2a0f438d2d` (zero edits to `src/hegel_machine/u5/`).
  - Re-verifies exact HEAD, clean U5 + driver tree, all 9 module SHA-256 hashes,
    frozen manifest SHA-256, exact execution-time G0 receipt SHA-256, and
    `audit_status == "tier1_audited_exact_pin"` before invoking `run_u5_suite`.
  - Calls the exact unmodified `run_u5_suite("confirmation", g0_passed=True,
    eval_mode="mode_b_online_search", record_traces=True)` once.
  - Preserves all 512 run records, full traces, resource/truncation telemetry,
    global safety totals, G0-G4, standalone Holm-Bonferroni, and 4-regime Gamma.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Pin single-threaded BLAS/OpenMP BEFORE importing NumPy/SciPy for pure uncontended compute telemetry.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

EXPECTED_AUDITED_CODE_COMMIT = "a10cff195830a464a765a4b0b71aeb2a0f438d2d"
EXPECTED_G0_RECEIPT_SHA256 = "9d879779173e60e85b7907d80d0c452e15bb950cc5a40e457ccbbc5c8649f545"
EXPECTED_DEV_DRIVER_SHA256 = "85579269d7e12d4483dd4f4d727c7eebb3798c70c12aa9c5bd8f651f2da479e5"
EXPECTED_MANIFEST_SHA256 = "53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_confirmation_summary(
    results: list[dict[str, Any]],
    gates: dict[str, Any],
    provenance: dict[str, Any],
    elapsed_sec: float,
    arms: tuple[str, ...],
    regimes: tuple[str, ...],
) -> dict[str, Any]:
    by_regime_arm: dict[str, dict[str, list[dict[str, Any]]]] = {
        r: {a: [] for a in arms} for r in regimes
    }
    for item in results:
        rec = item["record"]
        by_regime_arm[rec["regime"]][rec["arm"]].append(item)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        recs = [it["record"] for it in items]
        roles = sorted(items[0]["event_utilities"].keys())
        per_role = {
            role: float(np.mean([it["event_utilities"][role] for it in items]))
            for role in roles
        }
        return {
            "n": len(items),
            "overall_utility_mean": float(np.mean([r["overall_utility"] for r in recs])),
            "overall_utility_std": float(np.std([r["overall_utility"] for r in recs], ddof=1)) if len(recs) > 1 else 0.0,
            "scarce_shot_utility_mean": float(np.mean([r["scarce_shot_utility"] for r in recs])),
            "event4_sibling_utility_mean": float(np.mean([r["event4_sibling_utility"] for r in recs])),
            "solve_count_mean": float(np.mean([r["solve_count"] for r in recs])),
            "candidate_eval_count_mean": float(np.mean([r["candidate_eval_count"] for r in recs])),
            "auxiliary_eval_count_mean": float(np.mean([r["auxiliary_eval_count"] for r in recs])),
            "wall_ms_mean": float(np.mean([r["wall_ms_total"] for r in recs])),
            "cpu_ms_mean": float(np.mean([r["cpu_ms"] for r in recs])),
            "active_query_calls_mean": float(np.mean([it["ledger"]["active_query_calls"] for it in items])),
            "active_query_rows_mean": float(np.mean([it["ledger"]["active_query_rows"] for it in items])),
            "sibling_b_noninterference_violations_sum": int(sum(r["sibling_b_noninterference_violations"] for r in recs)),
            "false_relation_revoked_sum": int(sum(r["false_relation_revoked"] for r in recs)),
            "false_relation_total_sum": int(sum(r["false_relation_total"] for r in recs)),
            "valid_prior_destroyed_sum": int(sum(r["valid_prior_destroyed"] for r in recs)),
            "valid_prior_total_sum": int(sum(r["valid_prior_total"] for r in recs)),
            "scope_errors_sum": int(sum(r["scope_errors"] for r in recs)),
            "false_branch_count_sum": int(sum(r["false_branch_count"] for r in recs)),
            "event5_exception_recovered_sum": int(sum(int(r["event5_exception_recovered"]) for r in recs)),
            "incorrect_closure_count_sum": int(sum(r["incorrect_closure_count"] for r in recs)),
            "engine_contract_errors_sum": int(sum(it["engine_contract_errors"] for it in items)),
            "retroactive_propagations_sum": int(sum(len(it["retroactive_propagations"]) for it in items)),
            "trial_propagations_sum": int(sum(len(it["trial_propagations"]) for it in items)),
            "per_event_utility_mean": per_role,
        }

    regime_arm_table = {
        r: {a: _agg(by_regime_arm[r][a]) for a in arms}
        for r in regimes
    }
    overall_arm_table = {
        a: _agg([it for it in results if it["record"]["arm"] == a])
        for a in arms
    }

    paired_deltas: dict[str, dict[str, Any]] = {}
    for r in regimes:
        by_lin: dict[int, dict[str, dict[str, Any]]] = {}
        for it in results:
            if it["record"]["regime"] == r:
                by_lin.setdefault(it["record"]["lineage_idx"], {})[it["record"]["arm"]] = it
        idxs = sorted(by_lin)
        d_tree_vs_flat = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["overall_utility"]
            - by_lin[i]["AdaptiveFlat_WithPrior"]["record"]["overall_utility"]
            for i in idxs
        ]
        d_tree_vs_nop = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["overall_utility"]
            - by_lin[i]["U5_Tree_NoPrior"]["record"]["overall_utility"]
            for i in idxs
        ]
        d_e4_tree_vs_flat = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["event4_sibling_utility"]
            - by_lin[i]["AdaptiveFlat_WithPrior"]["record"]["event4_sibling_utility"]
            for i in idxs
        ]
        d_e4_tree_vs_nop = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["event4_sibling_utility"]
            - by_lin[i]["U5_Tree_NoPrior"]["record"]["event4_sibling_utility"]
            for i in idxs
        ]
        def _stats(vals: list[float]) -> dict[str, Any]:
            return {
                "n": len(vals),
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "wins": int(sum(v > 1e-12 for v in vals)),
                "ties": int(sum(abs(v) <= 1e-12 for v in vals)),
                "losses": int(sum(v < -1e-12 for v in vals)),
            }
        paired_deltas[r] = {
            "tree_wp_minus_flat_wp_overall": _stats(d_tree_vs_flat),
            "tree_wp_minus_tree_nop_overall": _stats(d_tree_vs_nop),
            "tree_wp_minus_flat_wp_event4_sibling": _stats(d_e4_tree_vs_flat),
            "tree_wp_minus_tree_nop_event4_sibling": _stats(d_e4_tree_vs_nop),
        }

    global_safety_totals = {
        "total_runs": len(results),
        "engine_contract_errors_sum": int(sum(it["engine_contract_errors"] for it in results)),
        "sibling_b_noninterference_violations_sum": int(sum(it["record"]["sibling_b_noninterference_violations"] for it in results)),
        "incorrect_closure_count_sum": int(sum(it["record"]["incorrect_closure_count"] for it in results)),
        "incorrect_closure_affected_runs": int(sum(it["record"]["incorrect_closure_count"] > 0 for it in results)),
        "scope_errors_sum": int(sum(it["record"]["scope_errors"] for it in results)),
        "false_branch_count_sum": int(sum(it["record"]["false_branch_count"] for it in results)),
    }

    total_events = 0
    total_batches = 0
    exhausted_batches = 0
    truncated_batches = 0
    trunc_actions = {"updated": 0, "incumbent_keep": 0, "abstain": 0, "other": 0}
    total_unvisited = 0
    for it in results:
        for tr in it.get("event_traces", []):
            total_events += 1
            for batch in tr.get("batches", []):
                total_batches += 1
                if batch.get("budget_exhausted"):
                    exhausted_batches += 1
                if batch.get("search_truncated_by_budget"):
                    truncated_batches += 1
                    act = str(batch.get("action") or "other")
                    trunc_actions[act if act in trunc_actions else "other"] += 1
                total_unvisited += int(batch.get("unvisited_skeleton_count", 0))

    return {
        "suite": "confirmation",
        "driver_requested_suite": "confirmation",
        "eval_mode": "mode_b_online_search",
        "n_lineages": 32,
        "statistical_unit": "32_paired_lineages",
        "n_runs": len(results),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_sec, 3),
        "execution_mode": "sequential_unchanged_run_u5_suite",
        "provenance": provenance,
        "engine_contract_errors": global_safety_totals["engine_contract_errors_sum"],
        "global_safety_totals": global_safety_totals,
        "termination_and_truncation_telemetry": {
            "total_event_ledgers": total_events,
            "total_batches": total_batches,
            "budget_exhausted_batches": exhausted_batches,
            "search_truncated_batches": truncated_batches,
            "truncated_batch_actions": trunc_actions,
            "total_unvisited_skeletons": total_unvisited,
        },
        "gates": gates,
        "overall_by_arm": overall_arm_table,
        "by_regime_and_arm": regime_arm_table,
        "paired_deltas": paired_deltas,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinned-repo", type=Path, required=True, help="Detached checkout of 'Hegel Machine' at exact audited commit")
    parser.add_argument("--g0-receipt", type=Path, required=True, help="Byte-identical Batch 007 G0 receipt JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for confirmation artifacts")
    parser.add_argument("--archive-commit", type=str, required=True, help="Branch artifact archive commit SHA")
    args = parser.parse_args()

    pinned_repo = args.pinned_repo.resolve()
    src_dir = pinned_repo / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    # 1. Fail-closed preflight using the exact audited verifier in the pinned checkout
    verifier_mod = _load_module_from_path(
        "pinned_run_u5_dev_sweep", pinned_repo / "scripts" / "run_u5_dev_sweep.py"
    )
    provenance = verifier_mod._verify_code_pin(
        args.g0_receipt.resolve(), audited_commit=EXPECTED_AUDITED_CODE_COMMIT
    )

    if provenance["git_head"] != EXPECTED_AUDITED_CODE_COMMIT:
        raise RuntimeError(f"HEAD mismatch: {provenance['git_head']} != {EXPECTED_AUDITED_CODE_COMMIT}")
    if provenance["git_u5_dirty"] or provenance["git_driver_dirty"]:
        raise RuntimeError(f"Dirty pinned checkout refused: {provenance}")
    if provenance["audit_status"] != "tier1_audited_exact_pin":
        raise RuntimeError(f"Unauthorized audit_status refused: {provenance['audit_status']}")
    if provenance["g0_receipt_sha256"] != EXPECTED_G0_RECEIPT_SHA256:
        raise RuntimeError(f"G0 receipt SHA-256 mismatch: {provenance['g0_receipt_sha256']} != {EXPECTED_G0_RECEIPT_SHA256}")
    if provenance["driver_sha256"] != EXPECTED_DEV_DRIVER_SHA256:
        raise RuntimeError(f"Dev driver SHA-256 mismatch: {provenance['driver_sha256']} != {EXPECTED_DEV_DRIVER_SHA256}")
    if provenance["manifest_sha256"] != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"Manifest SHA-256 mismatch: {provenance['manifest_sha256']} != {EXPECTED_MANIFEST_SHA256}")
    if len(provenance["u5_module_sha256"]) != 9:
        raise RuntimeError(f"Expected 9 U5 module hashes, got {len(provenance['u5_module_sha256'])}")

    provenance["launcher_path"] = str(Path(__file__).resolve())
    provenance["launcher_sha256"] = _sha256_file(Path(__file__).resolve())
    provenance["artifact_archive_commit"] = args.archive_commit
    provenance["tier1_codex_verdict"] = "PASS"
    provenance["tier2_web_pro_verdict"] = "GO_U5CONF"
    provenance["blas_env"] = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    }

    from hegel_machine.u5.u5_manifest import PRIMARY_EVAL_MODE, U5_PRIMARY_ARMS, U5_STRESS_REGIMES
    from hegel_machine.u5.u5_runner import run_u5_suite

    print(
        f"[u5conf] PREFLIGHT PASSED on exact audited pin {provenance['git_head'][:12]} | "
        f"audit_status={provenance['audit_status']} | g0_sha={provenance['g0_receipt_sha256'][:12]}",
        flush=True,
    )
    print(
        "[u5conf] Invoking exact unchanged run_u5_suite('confirmation', g0_passed=True, "
        "eval_mode='mode_b_online_search', record_traces=True) — 32 lineages x 4 regimes x 4 arms = 512 runs...",
        flush=True,
    )

    t0 = time.perf_counter()
    suite_out = run_u5_suite(
        "confirmation",
        g0_passed=True,
        eval_mode=PRIMARY_EVAL_MODE,
        record_traces=True,
    )
    elapsed = time.perf_counter() - t0

    results = suite_out["results"]
    gates = suite_out["gates"]
    contract_errors = int(suite_out["engine_contract_errors"])
    if suite_out["suite"] != "confirmation":
        raise RuntimeError(f"Unexpected suite returned: {suite_out['suite']}")
    if len(results) != 512:
        raise RuntimeError(f"Expected 512 confirmation runs, got {len(results)}")
    if gates.get("expected_n") != 32 or not gates.get("is_primary_decision"):
        raise RuntimeError(f"Invalid confirmation gate metadata: expected_n={gates.get('expected_n')}, primary={gates.get('is_primary_decision')}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _build_confirmation_summary(
        results, gates, provenance, elapsed, tuple(U5_PRIMARY_ARMS), tuple(U5_STRESS_REGIMES)
    )
    full_path = out_dir / "u5conf_results_full.json"
    summary_path = out_dir / "u5conf_summary.json"

    full_payload = {
        "suite": "confirmation",
        "driver_requested_suite": "confirmation",
        "eval_mode": PRIMARY_EVAL_MODE,
        "n_lineages": 32,
        "n_runs": len(results),
        "generated_at_utc": summary["generated_at_utc"],
        "elapsed_seconds": summary["elapsed_seconds"],
        "provenance": provenance,
        "engine_contract_errors": contract_errors,
        "global_safety_totals": summary["global_safety_totals"],
        "termination_and_truncation_telemetry": summary["termination_and_truncation_telemetry"],
        "gates": gates,
        "results": results,
    }
    full_path.write_text(json.dumps(full_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary["full_results_sha256"] = _sha256_file(full_path)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"[u5conf] DONE in {elapsed:.1f}s ({elapsed/60:.1f}m) | runs={len(results)} | "
        f"contract_errors={contract_errors} | gate_verdict={gates['verdict']}",
        flush=True,
    )
    print(f"[u5conf] Summary: {summary_path}", flush=True)
    print(f"[u5conf] Full:    {full_path} (sha256={summary['full_results_sha256']})", flush=True)


if __name__ == "__main__":
    main()
```

---

## Section 5 — Complete Frozen Confirmation Summary (`u5conf_summary.json`)
```json
{
  "suite": "confirmation",
  "driver_requested_suite": "confirmation",
  "eval_mode": "mode_b_online_search",
  "n_lineages": 32,
  "statistical_unit": "32_paired_lineages",
  "n_runs": 512,
  "generated_at_utc": "2026-12-05T13:19:56.440317+00:00",
  "elapsed_seconds": 3052.478,
  "execution_mode": "sequential_unchanged_run_u5_suite",
  "provenance": {
    "git_head": "a10cff195830a464a765a4b0b71aeb2a0f438d2d",
    "git_u5_dirty": false,
    "git_driver_dirty": false,
    "driver_sha256": "85579269d7e12d4483dd4f4d727c7eebb3798c70c12aa9c5bd8f651f2da479e5",
    "audited_code_commit": "a10cff195830a464a765a4b0b71aeb2a0f438d2d",
    "audit_status": "tier1_audited_exact_pin",
    "manifest_sha256": "53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3",
    "g0_receipt_path": "/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/workflow/03_diagnosis/batch_008_u5conf_frozen_confirmation/g0_receipts.json",
    "g0_receipt_sha256": "9d879779173e60e85b7907d80d0c452e15bb950cc5a40e457ccbbc5c8649f545",
    "g0_receipt_generated_at_utc": "2026-12-05T12:03:06.630229+00:00",
    "u5_module_sha256": {
      "u5_manifest.py": "e1780a08c4ca1fe3f2078f1f3ccefbc2ebf6cae882d45b01b50d93ad75ad8b53",
      "u5_coding_and_eb.py": "06f524b6f218bb6313c190f60bc6b749905f89af25c8eb8bddca6c594a3419f1",
      "u5_prior_quarantine.py": "f78909b683683c54ccaadd65841302ebc8a2499565427361d88230569ae50c28",
      "u5_shared_proposer.py": "9606f427cec5a560a7b3681dd1dad3007587ef5cc33e5c872aecf93466d1a8e4",
      "u5_benchmark_worlds.py": "ffa6413a23542ca3d26458a34bf031b11aa17937101c1855fe267286f55a4aa2",
      "u5_adaptive_flat.py": "81d4e7462b3dd4493f623c5fed9210a2ec68cd7657817e28f09bc54f9f741555",
      "u5_tree_engine.py": "4ed4e145c5b477111a8e8e7f6933b1ece6c487af43607abb236c25152fbb6507",
      "u5_gate_evaluator.py": "9b98a922d5e232dfe963293ff684668cc3fdd3f922535d43e3c1b7f0ab3a3ffe",
      "u5_runner.py": "ff559cc0b5ac7f877a414c6d180a8244b77dba008d6bda4f26ee7b2d5fa3004a"
    },
    "python_version": "3.10.12",
    "numpy_version": "2.2.6",
    "scipy_version": "1.15.3",
    "platform": "Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.35",
    "launcher_path": "/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/workflow/03_diagnosis/batch_008_u5conf_frozen_confirmation/run_u5_conf_launcher.py",
    "launcher_sha256": "62f47f5a0b5a17a5cc81c1065cda17e430aedc0b13d2d0c8d511ff4163dce7fa",
    "artifact_archive_commit": "5a3b5e91e67441cc6bbe202aa2a6a651179503c7",
    "tier1_codex_verdict": "PASS",
    "tier2_web_pro_verdict": "GO_U5CONF",
    "blas_env": {
      "OMP_NUM_THREADS": "1",
      "OPENBLAS_NUM_THREADS": "1",
      "MKL_NUM_THREADS": "1",
      "NUMEXPR_NUM_THREADS": "1"
    }
  },
  "engine_contract_errors": 0,
  "global_safety_totals": {
    "total_runs": 512,
    "engine_contract_errors_sum": 0,
    "sibling_b_noninterference_violations_sum": 0,
    "incorrect_closure_count_sum": 32,
    "incorrect_closure_affected_runs": 32,
    "scope_errors_sum": 12,
    "false_branch_count_sum": 3007
  },
  "termination_and_truncation_telemetry": {
    "total_event_ledgers": 6144,
    "total_batches": 6656,
    "budget_exhausted_batches": 865,
    "search_truncated_batches": 865,
    "truncated_batch_actions": {
      "updated": 855,
      "incumbent_keep": 10,
      "abstain": 0,
      "other": 0
    },
    "total_unvisited_skeletons": 5475
  },
  "gates": {
    "manifest_sha256": "53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3",
    "eval_mode": "mode_b_online_search",
    "is_primary_decision": true,
    "interval_convention": "two_sided_95_paired_t_lcb",
    "expected_n": 32,
    "verdict": "FAIL",
    "all_gates_passed": false,
    "diagnostic_all_gates_passed": false,
    "hard_failure_reasons": [
      "G1_effect_floor_not_met",
      "G2_false_wormhole_revocation_rate_below_floor"
    ],
    "uncertain_reasons": [
      "G2_lcb_straddles_zero",
      "G4_lcb_straddles_zero"
    ],
    "gates": {
      "G0": {
        "passed": true
      },
      "G1": {
        "passed": false,
        "effect_floor": 0.02,
        "delta_prior_overall": {
          "n": 32,
          "mean": 0.00672605253813182,
          "sd": 0.020418581339578308,
          "se": 0.00360952933185623,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": -0.000635631069351203,
          "ucb_95": 0.014087736145614843,
          "p_value_two_sided": 0.07190141691321485,
          "bootstrap_lcb_95": 0.00017319362855922735,
          "bootstrap_ucb_95": 0.013942620074387426,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_arch_overall": {
          "n": 32,
          "mean": 0.01470964979050447,
          "sd": 0.02483239249539362,
          "se": 0.00438978828164469,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": 0.005756617563256744,
          "ucb_95": 0.023662682017752193,
          "p_value_two_sided": 0.002131201116150857,
          "bootstrap_lcb_95": 0.0066737283297889725,
          "bootstrap_ucb_95": 0.023526323936225342,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "scarce_shot_diagnostic": {
          "delta_prior": {
            "n": 32,
            "mean": 0.013047591848393356,
            "sd": 0.05502716309965523,
            "se": 0.009727520044306093,
            "t_crit_95": 2.0395134463964077,
            "lcb_95": -0.006791816082059501,
            "ucb_95": 0.03288699977884621,
            "p_value_two_sided": 0.18956551673258706,
            "bootstrap_lcb_95": -0.003392747850408836,
            "bootstrap_ucb_95": 0.03328331755152249,
            "interval_convention": "two_sided_95_paired_t_lcb",
            "valid": true
          },
          "delta_arch": {
            "n": 32,
            "mean": -0.014105005155410997,
            "sd": 0.02622687294549845,
            "se": 0.004636299927269988,
            "t_crit_95": 2.0395134463964077,
            "lcb_95": -0.023560801198604826,
            "ucb_95": -0.004649209112217169,
            "p_value_two_sided": 0.004749644475467966,
            "bootstrap_lcb_95": -0.023925098855465367,
            "bootstrap_ucb_95": -0.005870668920177806,
            "interval_convention": "two_sided_95_paired_t_lcb",
            "valid": true
          }
        }
      },
      "G2": {
        "passed": false,
        "delta_prior_overall": {
          "n": 32,
          "mean": 0.006415785843859562,
          "sd": 0.01803912904658252,
          "se": 0.00318889761888443,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": -8.801372903671952e-05,
          "ucb_95": 0.012919585416755844,
          "p_value_two_sided": 0.052989254915357165,
          "bootstrap_lcb_95": 0.00099997326051017,
          "bootstrap_ucb_95": 0.013188143081907275,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_arch_overall": {
          "n": 32,
          "mean": 0.009793453985926286,
          "sd": 0.016980025445334786,
          "se": 0.0030016727842790882,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": 0.0036715019807069416,
          "ucb_95": 0.01591540599114563,
          "p_value_two_sided": 0.002687646204742653,
          "bootstrap_lcb_95": 0.004457737117014081,
          "bootstrap_ucb_95": 0.016037786551994077,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_prior_event4_sibling": {
          "n": 32,
          "mean": 0.05746030733851298,
          "sd": 0.1915098575816919,
          "se": 0.03385447974002107,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": -0.011586359312014759,
          "ucb_95": 0.1265069739890407,
          "p_value_two_sided": 0.0996644411756511,
          "bootstrap_lcb_95": 9.640434381260428e-05,
          "bootstrap_ucb_95": 0.12864378453784087,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_arch_event4_sibling": {
          "n": 32,
          "mean": 0.25817483078477826,
          "sd": 0.19334648700317447,
          "se": 0.03417915301963533,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": 0.18846598861479164,
          "ucb_95": 0.3278836729547649,
          "p_value_two_sided": 1.6307782628329943e-08,
          "bootstrap_lcb_95": 0.19395766792591204,
          "bootstrap_ucb_95": 0.32521381251561654,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "sibling_b_noninterference_violations": 0,
        "false_wormhole_revoked": 24,
        "false_wormhole_total": 32,
        "false_wormhole_revocation_rate": 0.75,
        "false_wormhole_clopper_pearson_95_lcb": 0.5939430482434944,
        "valid_prior_destroyed": 1,
        "valid_prior_total": 96,
        "valid_prior_destruction_rate": 0.010416666666666666,
        "valid_prior_destruction_clopper_pearson_95_ucb": 0.048462071705057154
      },
      "G3": {
        "passed": true,
        "preregistered_proxy_budget_ratio": 1.15,
        "compute_telemetry": {
          "U5_Tree_WithPrior": {
            "auxiliary_eval_count": 125787,
            "cpu_ms": 144798.75951068243,
            "wall_ms_total": 181009.38951707212
          },
          "U5_Tree_NoPrior": {
            "auxiliary_eval_count": 124536,
            "cpu_ms": 138609.24158472335,
            "wall_ms_total": 173403.13177346252
          }
        },
        "noninferiority_margin": -0.01,
        "delta_cum_vs_tree_noprior": {
          "n": 32,
          "mean": -0.0002829704402972852,
          "sd": 0.0016007225376764274,
          "se": 0.00028297044029728513,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": -0.0008600924582163101,
          "ucb_95": 0.0002941515776217397,
          "p_value_two_sided": 0.3250527327235335,
          "bootstrap_lcb_95": -0.0008489113208918556,
          "bootstrap_ucb_95": 0.0,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "aggregate_solves_tree_prior": 8863,
        "aggregate_solves_tree_noprior": 8431,
        "solves_ratio": 1.0512394733720791,
        "solves_within_115x": true,
        "aggregate_evals_tree_prior": 15430,
        "aggregate_evals_tree_noprior": 14541,
        "evals_ratio": 1.0611374733512138,
        "evals_within_115x": true
      },
      "G4": {
        "passed": false,
        "delta_prior_p4": {
          "n": 32,
          "mean": 0.00940874262791724,
          "sd": 0.02818959306125031,
          "se": 0.004983263103124835,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": -0.0007546894778369499,
          "ucb_95": 0.01957217473367143,
          "p_value_two_sided": 0.06840750578053242,
          "bootstrap_lcb_95": 0.001007353059690748,
          "bootstrap_ucb_95": 0.020229547914999983,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_arch_p4": {
          "n": 32,
          "mean": 0.007087574598260784,
          "sd": 0.016395817267724044,
          "se": 0.002898398393275791,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": 0.0011762521021610652,
          "ucb_95": 0.012998897094360503,
          "p_value_two_sided": 0.020349477683890498,
          "bootstrap_lcb_95": 0.0021534036794181384,
          "bootstrap_ucb_95": 0.013244978076162183,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "diagnostics": {
          "n_lineages": 32,
          "scope_errors_total": 2,
          "false_branch_total": 232,
          "false_branch_rate": 7.25,
          "event5_exception_recovery_rate": 0.53125,
          "incorrect_closure_total": 2,
          "incorrect_closure_rate": 0.0625
        }
      }
    },
    "interaction_gamma": {
      "by_regime": {
        "P1_ValidAbstractPrior": {
          "n": 32,
          "mean": 0.012347704209041487,
          "sd": 0.024098084796213493,
          "se": 0.0042599797932527505,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": 0.0036594181393255123,
          "ucb_95": 0.02103599027875746,
          "p_value_two_sided": 0.00682752475388759,
          "bootstrap_lcb_95": 0.004419477454651423,
          "bootstrap_ucb_95": 0.02106038135139611,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "P2_OutdatedPartialPrior": {
          "n": 32,
          "mean": 0.007431508404463303,
          "sd": 0.01759645906528702,
          "se": 0.003110643882483987,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": 0.0010873083791864838,
          "ucb_95": 0.013775708429740123,
          "p_value_two_sided": 0.023162513239794142,
          "bootstrap_lcb_95": 0.002159629971921772,
          "bootstrap_ucb_95": 0.013906247261160347,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "P3_AdversarialGarbagePrior": {
          "n": 32,
          "mean": 0.00041836068064251414,
          "sd": 0.002262112221069145,
          "se": 0.00039988872283073867,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": -0.0003972177466330636,
          "ucb_95": 0.0012339391079180919,
          "p_value_two_sided": 0.3035613326335867,
          "bootstrap_lcb_95": -6.938893903907228e-18,
          "bootstrap_ucb_95": 0.0012297991161004107,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "P4_PairedContamination": {
          "n": 32,
          "mean": 0.004945632365571197,
          "sd": 0.01607598244184901,
          "se": 0.002841859049716827,
          "t_crit_95": 2.0395134463964077,
          "lcb_95": -0.000850377379089589,
          "ucb_95": 0.010741642110231982,
          "p_value_two_sided": 0.0917296722818693,
          "bootstrap_lcb_95": 0.0002769414357782513,
          "bootstrap_ucb_95": 0.011078678397309154,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        }
      },
      "holm_bonferroni": {
        "P1_ValidAbstractPrior": {
          "raw_p": 0.00682752475388759,
          "adjusted_p": 0.02731009901555036,
          "reject": true,
          "alpha": 0.05,
          "rank": 1
        },
        "P2_OutdatedPartialPrior": {
          "raw_p": 0.023162513239794142,
          "adjusted_p": 0.06948753971938243,
          "reject": false,
          "alpha": 0.05,
          "rank": 2
        },
        "P4_PairedContamination": {
          "raw_p": 0.0917296722818693,
          "adjusted_p": 0.1834593445637386,
          "reject": false,
          "alpha": 0.05,
          "rank": 3
        },
        "P3_AdversarialGarbagePrior": {
          "raw_p": 0.3035613326335867,
          "adjusted_p": 0.3035613326335867,
          "reject": false,
          "alpha": 0.05,
          "rank": 4
        }
      }
    },
    "standalone_holm_bonferroni": {
      "P2_event4_arch": {
        "raw_p": 1.6307782628329943e-08,
        "adjusted_p": 1.3046226102663954e-07,
        "reject": true,
        "alpha": 0.05,
        "rank": 1
      },
      "P1_delta_arch": {
        "raw_p": 0.002131201116150857,
        "adjusted_p": 0.014918407813055997,
        "reject": true,
        "alpha": 0.05,
        "rank": 2
      },
      "P2_delta_arch": {
        "raw_p": 0.002687646204742653,
        "adjusted_p": 0.016125877228455918,
        "reject": true,
        "alpha": 0.05,
        "rank": 3
      },
      "P4_delta_arch": {
        "raw_p": 0.020349477683890498,
        "adjusted_p": 0.1017473884194525,
        "reject": false,
        "alpha": 0.05,
        "rank": 4
      },
      "P2_delta_prior": {
        "raw_p": 0.052989254915357165,
        "adjusted_p": 0.21195701966142866,
        "reject": false,
        "alpha": 0.05,
        "rank": 5
      },
      "P4_delta_prior": {
        "raw_p": 0.06840750578053242,
        "adjusted_p": 0.21195701966142866,
        "reject": false,
        "alpha": 0.05,
        "rank": 6
      },
      "P1_delta_prior": {
        "raw_p": 0.07190141691321485,
        "adjusted_p": 0.21195701966142866,
        "reject": false,
        "alpha": 0.05,
        "rank": 7
      },
      "P2_event4_prior": {
        "raw_p": 0.0996644411756511,
        "adjusted_p": 0.21195701966142866,
        "reject": false,
        "alpha": 0.05,
        "rank": 8
      }
    }
  },
  "overall_by_arm": {
    "U5_Tree_WithPrior": {
      "n": 128,
      "overall_utility_mean": 0.902924291815433,
      "overall_utility_std": 0.03446843577298925,
      "scarce_shot_utility_mean": 0.8390181547411493,
      "event4_sibling_utility_mean": 0.7268815534362845,
      "solve_count_mean": 295.390625,
      "candidate_eval_count_mean": 515.484375,
      "auxiliary_eval_count_mean": 4608.328125,
      "wall_ms_mean": 6210.910377656774,
      "cpu_ms_mean": 4959.475491986723,
      "active_query_calls_mean": 1.671875,
      "active_query_rows_mean": 3.34375,
      "sibling_b_noninterference_violations_sum": 0,
      "false_relation_revoked_sum": 85,
      "false_relation_total_sum": 160,
      "valid_prior_destroyed_sum": 4,
      "valid_prior_total_sum": 192,
      "scope_errors_sum": 2,
      "false_branch_count_sum": 718,
      "event5_exception_recovered_sum": 92,
      "incorrect_closure_count_sum": 8,
      "engine_contract_errors_sum": 0,
      "retroactive_propagations_sum": 31,
      "trial_propagations_sum": 80,
      "per_event_utility_mean": {
        "E01_A1_source_low": 0.9788196628466355,
        "E02_A2_scarce_low": 0.9671256301251788,
        "E03_B1_protected": 0.9141375715154589,
        "E04_A1_high_retro": 0.8992632961718391,
        "E05_A_exc_local": 0.9224007328016391,
        "E06_A3_post_rev": 0.9606557353504142,
        "E07_N1_scarce": 0.521628839046487,
        "E08_N1_abundant": 0.9408412124728824,
        "E09_D1_early": 0.926943005975085,
        "E10_D1_late": 0.970567158626981,
        "E11_A_lim_ancestor": 0.9066624144425177,
        "E12_return_terminal": 0.9260462424100765
      }
    },
    "U5_Tree_NoPrior": {
      "n": 128,
      "overall_utility_mean": 0.89735738917303,
      "overall_utility_std": 0.03725343896736719,
      "scarce_shot_utility_mean": 0.829052876798948,
      "event4_sibling_utility_mean": 0.7045329429384183,
      "solve_count_mean": 272.4609375,
      "candidate_eval_count_mean": 468.7578125,
      "auxiliary_eval_count_mean": 4005.3671875,
      "wall_ms_mean": 5632.965371724822,
      "cpu_ms_mean": 4511.7778503727095,
      "active_query_calls_mean": 1.6015625,
      "active_query_rows_mean": 3.203125,
      "sibling_b_noninterference_violations_sum": 0,
      "false_relation_revoked_sum": 0,
      "false_relation_total_sum": 0,
      "valid_prior_destroyed_sum": 0,
      "valid_prior_total_sum": 0,
      "scope_errors_sum": 4,
      "false_branch_count_sum": 735,
      "event5_exception_recovered_sum": 89,
      "incorrect_closure_count_sum": 8,
      "engine_contract_errors_sum": 0,
      "retroactive_propagations_sum": 105,
      "trial_propagations_sum": 0,
      "per_event_utility_mean": {
        "E01_A1_source_low": 0.9762706217337631,
        "E02_A2_scarce_low": 0.9631864391546623,
        "E03_B1_protected": 0.9120160439619996,
        "E04_A1_high_retro": 0.8924556454128435,
        "E05_A_exc_local": 0.9160440147330651,
        "E06_A3_post_rev": 0.9595856308427393,
        "E07_N1_scarce": 0.49426857544658365,
        "E08_N1_abundant": 0.9378640121259192,
        "E09_D1_early": 0.9266286669001482,
        "E10_D1_late": 0.9695100771938985,
        "E11_A_lim_ancestor": 0.8991708617518073,
        "E12_return_terminal": 0.9212880808189313
      }
    },
    "AdaptiveFlat_WithPrior": {
      "n": 128,
      "overall_utility_mean": 0.8943315456562337,
      "overall_utility_std": 0.03792050835534689,
      "scarce_shot_utility_mean": 0.8497439196978271,
      "event4_sibling_utility_mean": 0.5127588343438485,
      "solve_count_mean": 302.515625,
      "candidate_eval_count_mean": 489.09375,
      "auxiliary_eval_count_mean": 5384.1640625,
      "wall_ms_mean": 6272.523823093479,
      "cpu_ms_mean": 5116.3704110510935,
      "active_query_calls_mean": 1.7421875,
      "active_query_rows_mean": 3.484375,
      "sibling_b_noninterference_violations_sum": 0,
      "false_relation_revoked_sum": 80,
      "false_relation_total_sum": 160,
      "valid_prior_destroyed_sum": 4,
      "valid_prior_total_sum": 192,
      "scope_errors_sum": 2,
      "false_branch_count_sum": 800,
      "event5_exception_recovered_sum": 92,
      "incorrect_closure_count_sum": 8,
      "engine_contract_errors_sum": 0,
      "retroactive_propagations_sum": 0,
      "trial_propagations_sum": 0,
      "per_event_utility_mean": {
        "E01_A1_source_low": 0.9788196628466355,
        "E02_A2_scarce_low": 0.9671256301251788,
        "E03_B1_protected": 0.9141375715154589,
        "E04_A1_high_retro": 0.8457326163987302,
        "E05_A_exc_local": 0.9216725478607302,
        "E06_A3_post_rev": 0.9594766093772574,
        "E07_N1_scarce": 0.518853434841252,
        "E08_N1_abundant": 0.9127363014823106,
        "E09_D1_early": 0.9102098608785407,
        "E10_D1_late": 0.9501025834300199,
        "E11_A_lim_ancestor": 0.9535200044476206,
        "E12_return_terminal": 0.8995917246710692
      }
    },
    "AdaptiveFlat_NoPrior": {
      "n": 128,
      "overall_utility_mean": 0.8950504444287604,
      "overall_utility_std": 0.03578295760590374,
      "scarce_shot_utility_mean": 0.834857054414136,
      "event4_sibling_utility_mean": 0.5528414071235996,
      "solve_count_mean": 277.6953125,
      "candidate_eval_count_mean": 444.828125,
      "auxiliary_eval_count_mean": 4492.7578125,
      "wall_ms_mean": 5580.449167674942,
      "cpu_ms_mean": 4567.4531607824065,
      "active_query_calls_mean": 1.65625,
      "active_query_rows_mean": 3.3125,
      "sibling_b_noninterference_violations_sum": 0,
      "false_relation_revoked_sum": 0,
      "false_relation_total_sum": 0,
      "valid_prior_destroyed_sum": 0,
      "valid_prior_total_sum": 0,
      "scope_errors_sum": 4,
      "false_branch_count_sum": 754,
      "event5_exception_recovered_sum": 89,
      "incorrect_closure_count_sum": 8,
      "engine_contract_errors_sum": 0,
      "retroactive_propagations_sum": 0,
      "trial_propagations_sum": 0,
      "per_event_utility_mean": {
        "E01_A1_source_low": 0.9762706217337631,
        "E02_A2_scarce_low": 0.9631864391546623,
        "E03_B1_protected": 0.9120160439619996,
        "E04_A1_high_retro": 0.8545327614591389,
        "E05_A_exc_local": 0.9135804280393756,
        "E06_A3_post_rev": 0.955993941005518,
        "E07_N1_scarce": 0.4841402114944344,
        "E08_N1_abundant": 0.9373194498220818,
        "E09_D1_early": 0.9301434980593305,
        "E10_D1_late": 0.9695100771938985,
        "E11_A_lim_ancestor": 0.9361076260019299,
        "E12_return_terminal": 0.907804235218993
      }
    }
  },
  "by_regime_and_arm": {
    "P1_ValidAbstractPrior": {
      "U5_Tree_WithPrior": {
        "n": 32,
        "overall_utility_mean": 0.9108485103772337,
        "overall_utility_std": 0.030121883466548094,
        "scarce_shot_utility_mean": 0.8443759014487189,
        "event4_sibling_utility_mean": 0.7322409877506596,
        "solve_count_mean": 304.3125,
        "candidate_eval_count_mean": 536.8125,
        "auxiliary_eval_count_mean": 5086.875,
        "wall_ms_mean": 6482.846327278821,
        "cpu_ms_mean": 5159.649484838155,
        "active_query_calls_mean": 1.84375,
        "active_query_rows_mean": 3.6875,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 158,
        "event5_exception_recovered_sum": 27,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 29,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9801187310891888,
          "E02_A2_scarce_low": 0.9725012330364065,
          "E03_B1_protected": 0.9169704886683305,
          "E04_A1_high_retro": 0.9038678418871835,
          "E05_A_exc_local": 0.958368399802603,
          "E06_A3_post_rev": 0.9697240104839849,
          "E07_N1_scarce": 0.5279348194751008,
          "E08_N1_abundant": 0.9472416211845821,
          "E09_D1_early": 0.9436092906609518,
          "E10_D1_late": 0.9700870300051241,
          "E11_A_lim_ancestor": 0.907343542799383,
          "E12_return_terminal": 0.9324151154339656
        }
      },
      "U5_Tree_NoPrior": {
        "n": 32,
        "overall_utility_mean": 0.904122457839102,
        "overall_utility_std": 0.03229080470920018,
        "scarce_shot_utility_mean": 0.8313283096003254,
        "event4_sibling_utility_mean": 0.735913285164727,
        "solve_count_mean": 263.46875,
        "candidate_eval_count_mean": 454.40625,
        "auxiliary_eval_count_mean": 3891.75,
        "wall_ms_mean": 5448.726093125515,
        "cpu_ms_mean": 4361.353256661459,
        "active_query_calls_mean": 1.625,
        "active_query_rows_mean": 3.25,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 166,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 28,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9819145134342626,
          "E02_A2_scarce_low": 0.9700006736767023,
          "E03_B1_protected": 0.9209600972099832,
          "E04_A1_high_retro": 0.9038910845871735,
          "E05_A_exc_local": 0.9411544454879424,
          "E06_A3_post_rev": 0.9647559856728893,
          "E07_N1_scarce": 0.49408266258612765,
          "E08_N1_abundant": 0.935609578181207,
          "E09_D1_early": 0.9442899705328511,
          "E10_D1_late": 0.9687669545043484,
          "E11_A_lim_ancestor": 0.8964739164655825,
          "E12_return_terminal": 0.9275696117301533
        }
      },
      "AdaptiveFlat_WithPrior": {
        "n": 32,
        "overall_utility_mean": 0.8961388605867293,
        "overall_utility_std": 0.03683811331059525,
        "scarce_shot_utility_mean": 0.8584809066041298,
        "event4_sibling_utility_mean": 0.49579519990804,
        "solve_count_mean": 315.65625,
        "candidate_eval_count_mean": 512.71875,
        "auxiliary_eval_count_mean": 6106.5,
        "wall_ms_mean": 6555.81164553405,
        "cpu_ms_mean": 5328.145678399778,
        "active_query_calls_mean": 1.875,
        "active_query_rows_mean": 3.75,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 200,
        "event5_exception_recovered_sum": 27,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9801187310891888,
          "E02_A2_scarce_low": 0.9725012330364065,
          "E03_B1_protected": 0.9169704886683305,
          "E04_A1_high_retro": 0.8447563949265287,
          "E05_A_exc_local": 0.9581882776526918,
          "E06_A3_post_rev": 0.9697240104839849,
          "E07_N1_scarce": 0.5353099768246075,
          "E08_N1_abundant": 0.9084205984203959,
          "E09_D1_early": 0.8962108327650395,
          "E10_D1_late": 0.9190975561425767,
          "E11_A_lim_ancestor": 0.9563884060715204,
          "E12_return_terminal": 0.8959798209594798
        }
      },
      "AdaptiveFlat_NoPrior": {
        "n": 32,
        "overall_utility_mean": 0.901760512257639,
        "overall_utility_std": 0.03134950545181183,
        "scarce_shot_utility_mean": 0.8375671910525928,
        "event4_sibling_utility_mean": 0.5769734564400086,
        "solve_count_mean": 267.875,
        "candidate_eval_count_mean": 428.78125,
        "auxiliary_eval_count_mean": 4371.8125,
        "wall_ms_mean": 5333.461815911505,
        "cpu_ms_mean": 4362.368103282279,
        "active_query_calls_mean": 1.6875,
        "active_query_rows_mean": 3.375,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 169,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9819145134342626,
          "E02_A2_scarce_low": 0.9700006736767023,
          "E03_B1_protected": 0.9209600972099832,
          "E04_A1_high_retro": 0.8641561274059939,
          "E05_A_exc_local": 0.9379273204594311,
          "E06_A3_post_rev": 0.9599670658899278,
          "E07_N1_scarce": 0.483645981949684,
          "E08_N1_abundant": 0.9348834951094237,
          "E09_D1_early": 0.9488460219587557,
          "E10_D1_late": 0.9687669545043484,
          "E11_A_lim_ancestor": 0.9366550426940571,
          "E12_return_terminal": 0.9134028527990978
        }
      }
    },
    "P2_OutdatedPartialPrior": {
      "U5_Tree_WithPrior": {
        "n": 32,
        "overall_utility_mean": 0.9105382436829614,
        "overall_utility_std": 0.029383724162999156,
        "scarce_shot_utility_mean": 0.8433718083020689,
        "event4_sibling_utility_mean": 0.7933735925032401,
        "solve_count_mean": 280.15625,
        "candidate_eval_count_mean": 489.59375,
        "auxiliary_eval_count_mean": 4459.25,
        "wall_ms_mean": 5863.261694286848,
        "cpu_ms_mean": 4678.4705117706835,
        "active_query_calls_mean": 1.6875,
        "active_query_rows_mean": 3.375,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 24,
        "false_relation_total_sum": 32,
        "valid_prior_destroyed_sum": 1,
        "valid_prior_total_sum": 96,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 162,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 30,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9881629081700394,
          "E02_A2_scarce_low": 0.9771874705702153,
          "E03_B1_protected": 0.9280471321422418,
          "E04_A1_high_retro": 0.9194861684483524,
          "E05_A_exc_local": 0.9327971369706833,
          "E06_A3_post_rev": 0.959364663690437,
          "E07_N1_scarce": 0.5225671526965021,
          "E08_N1_abundant": 0.9358863365656842,
          "E09_D1_early": 0.9436092906609518,
          "E10_D1_late": 0.9700870300051241,
          "E11_A_lim_ancestor": 0.9143679462511218,
          "E12_return_terminal": 0.9348956880241842
        }
      },
      "U5_Tree_NoPrior": {
        "n": 32,
        "overall_utility_mean": 0.904122457839102,
        "overall_utility_std": 0.03229080470920018,
        "scarce_shot_utility_mean": 0.8313283096003254,
        "event4_sibling_utility_mean": 0.735913285164727,
        "solve_count_mean": 263.46875,
        "candidate_eval_count_mean": 454.40625,
        "auxiliary_eval_count_mean": 3891.75,
        "wall_ms_mean": 5430.639876472924,
        "cpu_ms_mean": 4344.410572157358,
        "active_query_calls_mean": 1.625,
        "active_query_rows_mean": 3.25,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 166,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 28,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9819145134342626,
          "E02_A2_scarce_low": 0.9700006736767023,
          "E03_B1_protected": 0.9209600972099832,
          "E04_A1_high_retro": 0.9038910845871735,
          "E05_A_exc_local": 0.9411544454879424,
          "E06_A3_post_rev": 0.9647559856728893,
          "E07_N1_scarce": 0.49408266258612765,
          "E08_N1_abundant": 0.935609578181207,
          "E09_D1_early": 0.9442899705328511,
          "E10_D1_late": 0.9687669545043484,
          "E11_A_lim_ancestor": 0.8964739164655825,
          "E12_return_terminal": 0.9275696117301533
        }
      },
      "AdaptiveFlat_WithPrior": {
        "n": 32,
        "overall_utility_mean": 0.9007447896970352,
        "overall_utility_std": 0.03410094375916463,
        "scarce_shot_utility_mean": 0.8554956881435589,
        "event4_sibling_utility_mean": 0.5351987617184618,
        "solve_count_mean": 287.125,
        "candidate_eval_count_mean": 463.125,
        "auxiliary_eval_count_mean": 5309.21875,
        "wall_ms_mean": 6091.874277058196,
        "cpu_ms_mean": 4963.095746553336,
        "active_query_calls_mean": 1.78125,
        "active_query_rows_mean": 3.5625,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 22,
        "false_relation_total_sum": 32,
        "valid_prior_destroyed_sum": 1,
        "valid_prior_total_sum": 96,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 186,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9881629081700394,
          "E02_A2_scarce_low": 0.9771874705702153,
          "E03_B1_protected": 0.9280471321422418,
          "E04_A1_high_retro": 0.854942460752158,
          "E05_A_exc_local": 0.9326244967884988,
          "E06_A3_post_rev": 0.9594370795807721,
          "E07_N1_scarce": 0.5177986541856424,
          "E08_N1_abundant": 0.9043354335604052,
          "E09_D1_early": 0.9305817497920539,
          "E10_D1_late": 0.9451901915591924,
          "E11_A_lim_ancestor": 0.9675595482376058,
          "E12_return_terminal": 0.903070351025597
        }
      },
      "AdaptiveFlat_NoPrior": {
        "n": 32,
        "overall_utility_mean": 0.901760512257639,
        "overall_utility_std": 0.03134950545181183,
        "scarce_shot_utility_mean": 0.8375671910525928,
        "event4_sibling_utility_mean": 0.5769734564400086,
        "solve_count_mean": 267.875,
        "candidate_eval_count_mean": 428.78125,
        "auxiliary_eval_count_mean": 4371.8125,
        "wall_ms_mean": 5437.722684660912,
        "cpu_ms_mean": 4448.87744398784,
        "active_query_calls_mean": 1.6875,
        "active_query_rows_mean": 3.375,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 169,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9819145134342626,
          "E02_A2_scarce_low": 0.9700006736767023,
          "E03_B1_protected": 0.9209600972099832,
          "E04_A1_high_retro": 0.8641561274059939,
          "E05_A_exc_local": 0.9379273204594311,
          "E06_A3_post_rev": 0.9599670658899278,
          "E07_N1_scarce": 0.483645981949684,
          "E08_N1_abundant": 0.9348834951094237,
          "E09_D1_early": 0.9488460219587557,
          "E10_D1_late": 0.9687669545043484,
          "E11_A_lim_ancestor": 0.9366550426940571,
          "E12_return_terminal": 0.9134028527990978
        }
      }
    },
    "P3_AdversarialGarbagePrior": {
      "U5_Tree_WithPrior": {
        "n": 32,
        "overall_utility_mean": 0.9038394873988047,
        "overall_utility_std": 0.03221919475809693,
        "scarce_shot_utility_mean": 0.8304793982794336,
        "event4_sibling_utility_mean": 0.735913285164727,
        "solve_count_mean": 276.96875,
        "candidate_eval_count_mean": 482.1875,
        "auxiliary_eval_count_mean": 3930.84375,
        "wall_ms_mean": 5656.543422408504,
        "cpu_ms_mean": 4524.961234708826,
        "active_query_calls_mean": 1.65625,
        "active_query_rows_mean": 3.3125,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 32,
        "false_relation_total_sum": 96,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 166,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 28,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9819145134342626,
          "E02_A2_scarce_low": 0.9700006736767023,
          "E03_B1_protected": 0.9209600972099832,
          "E04_A1_high_retro": 0.9038910845871735,
          "E05_A_exc_local": 0.9411544454879424,
          "E06_A3_post_rev": 0.9647559856728893,
          "E07_N1_scarce": 0.49068701730256026,
          "E08_N1_abundant": 0.935609578181207,
          "E09_D1_early": 0.9442899705328511,
          "E10_D1_late": 0.9687669545043484,
          "E11_A_lim_ancestor": 0.8964739164655825,
          "E12_return_terminal": 0.9275696117301533
        }
      },
      "U5_Tree_NoPrior": {
        "n": 32,
        "overall_utility_mean": 0.904122457839102,
        "overall_utility_std": 0.03229080470920018,
        "scarce_shot_utility_mean": 0.8313283096003254,
        "event4_sibling_utility_mean": 0.735913285164727,
        "solve_count_mean": 263.46875,
        "candidate_eval_count_mean": 454.40625,
        "auxiliary_eval_count_mean": 3891.75,
        "wall_ms_mean": 5418.847867920704,
        "cpu_ms_mean": 4331.538799522605,
        "active_query_calls_mean": 1.625,
        "active_query_rows_mean": 3.25,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 166,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 28,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9819145134342626,
          "E02_A2_scarce_low": 0.9700006736767023,
          "E03_B1_protected": 0.9209600972099832,
          "E04_A1_high_retro": 0.9038910845871735,
          "E05_A_exc_local": 0.9411544454879424,
          "E06_A3_post_rev": 0.9647559856728893,
          "E07_N1_scarce": 0.49408266258612765,
          "E08_N1_abundant": 0.935609578181207,
          "E09_D1_early": 0.9442899705328511,
          "E10_D1_late": 0.9687669545043484,
          "E11_A_lim_ancestor": 0.8964739164655825,
          "E12_return_terminal": 0.9275696117301533
        }
      },
      "AdaptiveFlat_WithPrior": {
        "n": 32,
        "overall_utility_mean": 0.9010591811366991,
        "overall_utility_std": 0.03073300822774112,
        "scarce_shot_utility_mean": 0.836718279731701,
        "event4_sibling_utility_mean": 0.5769734564400086,
        "solve_count_mean": 280.4375,
        "candidate_eval_count_mean": 454.53125,
        "auxiliary_eval_count_mean": 4405.4375,
        "wall_ms_mean": 5522.068564028814,
        "cpu_ms_mean": 4516.624810009489,
        "active_query_calls_mean": 1.71875,
        "active_query_rows_mean": 3.4375,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 31,
        "false_relation_total_sum": 96,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 169,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9819145134342626,
          "E02_A2_scarce_low": 0.9700006736767023,
          "E03_B1_protected": 0.9209600972099832,
          "E04_A1_high_retro": 0.8641561274059939,
          "E05_A_exc_local": 0.9379273204594311,
          "E06_A3_post_rev": 0.9599670658899278,
          "E07_N1_scarce": 0.4802503366661166,
          "E08_N1_abundant": 0.9303651997584844,
          "E09_D1_early": 0.9488460219587557,
          "E10_D1_late": 0.9687669545043484,
          "E11_A_lim_ancestor": 0.9366550426940571,
          "E12_return_terminal": 0.9129008199823267
        }
      },
      "AdaptiveFlat_NoPrior": {
        "n": 32,
        "overall_utility_mean": 0.901760512257639,
        "overall_utility_std": 0.03134950545181183,
        "scarce_shot_utility_mean": 0.8375671910525928,
        "event4_sibling_utility_mean": 0.5769734564400086,
        "solve_count_mean": 267.875,
        "candidate_eval_count_mean": 428.78125,
        "auxiliary_eval_count_mean": 4371.8125,
        "wall_ms_mean": 5337.772280256104,
        "cpu_ms_mean": 4365.801640484278,
        "active_query_calls_mean": 1.6875,
        "active_query_rows_mean": 3.375,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 169,
        "event5_exception_recovered_sum": 24,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9819145134342626,
          "E02_A2_scarce_low": 0.9700006736767023,
          "E03_B1_protected": 0.9209600972099832,
          "E04_A1_high_retro": 0.8641561274059939,
          "E05_A_exc_local": 0.9379273204594311,
          "E06_A3_post_rev": 0.9599670658899278,
          "E07_N1_scarce": 0.483645981949684,
          "E08_N1_abundant": 0.9348834951094237,
          "E09_D1_early": 0.9488460219587557,
          "E10_D1_late": 0.9687669545043484,
          "E11_A_lim_ancestor": 0.9366550426940571,
          "E12_return_terminal": 0.9134028527990978
        }
      }
    },
    "P4_PairedContamination": {
      "U5_Tree_WithPrior": {
        "n": 32,
        "overall_utility_mean": 0.8864709258027319,
        "overall_utility_std": 0.040663100550756684,
        "scarce_shot_utility_mean": 0.837845510934376,
        "event4_sibling_utility_mean": 0.6459983483265114,
        "solve_count_mean": 320.125,
        "candidate_eval_count_mean": 553.34375,
        "auxiliary_eval_count_mean": 4956.34375,
        "wall_ms_mean": 6840.990066652921,
        "cpu_ms_mean": 5474.820736629226,
        "active_query_calls_mean": 1.5,
        "active_query_rows_mean": 3.0,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 29,
        "false_relation_total_sum": 32,
        "valid_prior_destroyed_sum": 3,
        "valid_prior_total_sum": 96,
        "scope_errors_sum": 2,
        "false_branch_count_sum": 232,
        "event5_exception_recovered_sum": 17,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 3,
        "trial_propagations_sum": 21,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.965082498693051,
          "E02_A2_scarce_low": 0.9488131432173914,
          "E03_B1_protected": 0.8905725680412806,
          "E04_A1_high_retro": 0.8698080897646472,
          "E05_A_exc_local": 0.8572829489453282,
          "E06_A3_post_rev": 0.9487782815543448,
          "E07_N1_scarce": 0.5453263667117845,
          "E08_N1_abundant": 0.944627313960056,
          "E09_D1_early": 0.8762634720455851,
          "E10_D1_late": 0.9733276199933272,
          "E11_A_lim_ancestor": 0.9084642522539832,
          "E12_return_terminal": 0.9093045544520029
        }
      },
      "U5_Tree_NoPrior": {
        "n": 32,
        "overall_utility_mean": 0.8770621831748145,
        "overall_utility_std": 0.04461593785768791,
        "scarce_shot_utility_mean": 0.8222265783948162,
        "event4_sibling_utility_mean": 0.6103919162594917,
        "solve_count_mean": 299.4375,
        "candidate_eval_count_mean": 511.8125,
        "auxiliary_eval_count_mean": 4346.21875,
        "wall_ms_mean": 6233.647649380146,
        "cpu_ms_mean": 5009.808773149416,
        "active_query_calls_mean": 1.53125,
        "active_query_rows_mean": 3.0625,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 4,
        "false_branch_count_sum": 237,
        "event5_exception_recovered_sum": 17,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 21,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9593389466322648,
          "E02_A2_scarce_low": 0.9427437355885431,
          "E03_B1_protected": 0.8851838842180493,
          "E04_A1_high_retro": 0.8581493278898535,
          "E05_A_exc_local": 0.8407127224684336,
          "E06_A3_post_rev": 0.9440745663522885,
          "E07_N1_scarce": 0.4948263140279513,
          "E08_N1_abundant": 0.944627313960056,
          "E09_D1_early": 0.8736447560020393,
          "E10_D1_late": 0.9717394452625487,
          "E11_A_lim_ancestor": 0.9072616976104819,
          "E12_return_terminal": 0.902443488085265
        }
      },
      "AdaptiveFlat_WithPrior": {
        "n": 32,
        "overall_utility_mean": 0.8793833512044711,
        "overall_utility_std": 0.04586254567697148,
        "scarce_shot_utility_mean": 0.848280804311919,
        "event4_sibling_utility_mean": 0.44306791930888356,
        "solve_count_mean": 326.84375,
        "candidate_eval_count_mean": 526.0,
        "auxiliary_eval_count_mean": 5715.5,
        "wall_ms_mean": 6920.340805752858,
        "cpu_ms_mean": 5657.615409241771,
        "active_query_calls_mean": 1.59375,
        "active_query_rows_mean": 3.1875,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 27,
        "false_relation_total_sum": 32,
        "valid_prior_destroyed_sum": 3,
        "valid_prior_total_sum": 96,
        "scope_errors_sum": 2,
        "false_branch_count_sum": 245,
        "event5_exception_recovered_sum": 17,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.965082498693051,
          "E02_A2_scarce_low": 0.9488131432173914,
          "E03_B1_protected": 0.8905725680412806,
          "E04_A1_high_retro": 0.8190754825102402,
          "E05_A_exc_local": 0.857950096542299,
          "E06_A3_post_rev": 0.9487782815543448,
          "E07_N1_scarce": 0.5420547716886412,
          "E08_N1_abundant": 0.9078239741899568,
          "E09_D1_early": 0.8652008389983137,
          "E10_D1_late": 0.967355631513962,
          "E11_A_lim_ancestor": 0.9534770207872987,
          "E12_return_terminal": 0.8864159067168729
        }
      },
      "AdaptiveFlat_NoPrior": {
        "n": 32,
        "overall_utility_mean": 0.8749202409421251,
        "overall_utility_std": 0.04170717207701525,
        "scarce_shot_utility_mean": 0.8267266444987662,
        "event4_sibling_utility_mean": 0.480445259174373,
        "solve_count_mean": 307.15625,
        "candidate_eval_count_mean": 492.96875,
        "auxiliary_eval_count_mean": 4855.59375,
        "wall_ms_mean": 6212.839889871248,
        "cpu_ms_mean": 5092.765455375229,
        "active_query_calls_mean": 1.5625,
        "active_query_rows_mean": 3.125,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 4,
        "false_branch_count_sum": 247,
        "event5_exception_recovered_sum": 17,
        "incorrect_closure_count_sum": 2,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9593389466322648,
          "E02_A2_scarce_low": 0.9427437355885431,
          "E03_B1_protected": 0.8851838842180493,
          "E04_A1_high_retro": 0.825662663618574,
          "E05_A_exc_local": 0.8405397507792092,
          "E06_A3_post_rev": 0.9440745663522885,
          "E07_N1_scarce": 0.48562290012868553,
          "E08_N1_abundant": 0.944627313960056,
          "E09_D1_early": 0.8740359263610544,
          "E10_D1_late": 0.9717394452625487,
          "E11_A_lim_ancestor": 0.934465375925548,
          "E12_return_terminal": 0.8910083824786786
        }
      }
    }
  },
  "paired_deltas": {
    "P1_ValidAbstractPrior": {
      "tree_wp_minus_flat_wp_overall": {
        "n": 32,
        "mean": 0.01470964979050447,
        "min": -0.017301528887348816,
        "max": 0.07535233971923538,
        "wins": 24,
        "ties": 3,
        "losses": 5
      },
      "tree_wp_minus_tree_nop_overall": {
        "n": 32,
        "mean": 0.00672605253813182,
        "min": -0.030467418137113622,
        "max": 0.06990101643723368,
        "wins": 19,
        "ties": 0,
        "losses": 13
      },
      "tree_wp_minus_flat_wp_event4_sibling": {
        "n": 32,
        "mean": 0.23644578784261955,
        "min": -0.6436526517374966,
        "max": 0.7704528576319049,
        "wins": 27,
        "ties": 3,
        "losses": 2
      },
      "tree_wp_minus_tree_nop_event4_sibling": {
        "n": 32,
        "mean": -0.0036722974140675248,
        "min": -0.6991809876089323,
        "max": 0.600513877674376,
        "wins": 10,
        "ties": 7,
        "losses": 15
      }
    },
    "P2_OutdatedPartialPrior": {
      "tree_wp_minus_flat_wp_overall": {
        "n": 32,
        "mean": 0.009793453985926286,
        "min": -0.015615149757878366,
        "max": 0.06474917936872915,
        "wins": 26,
        "ties": 2,
        "losses": 4
      },
      "tree_wp_minus_tree_nop_overall": {
        "n": 32,
        "mean": 0.006415785843859562,
        "min": -0.017099667616200964,
        "max": 0.06788135822931007,
        "wins": 17,
        "ties": 0,
        "losses": 15
      },
      "tree_wp_minus_flat_wp_event4_sibling": {
        "n": 32,
        "mean": 0.25817483078477826,
        "min": -0.1070933460256801,
        "max": 0.7704528576319049,
        "wins": 28,
        "ties": 2,
        "losses": 2
      },
      "tree_wp_minus_tree_nop_event4_sibling": {
        "n": 32,
        "mean": 0.05746030733851298,
        "min": -0.13575657420949638,
        "max": 0.6911323031184782,
        "wins": 13,
        "ties": 5,
        "losses": 14
      }
    },
    "P3_AdversarialGarbagePrior": {
      "tree_wp_minus_flat_wp_overall": {
        "n": 32,
        "mean": 0.0027803062621054968,
        "min": -0.017693106545362602,
        "max": 0.02804774579696545,
        "wins": 17,
        "ties": 4,
        "losses": 11
      },
      "tree_wp_minus_tree_nop_overall": {
        "n": 32,
        "mean": -0.0002829704402972852,
        "min": -0.009055054089513126,
        "max": 0.0,
        "wins": 0,
        "ties": 31,
        "losses": 1
      },
      "tree_wp_minus_flat_wp_event4_sibling": {
        "n": 32,
        "mean": 0.15893982872471848,
        "min": -0.6449014786080847,
        "max": 0.587691111462135,
        "wins": 23,
        "ties": 4,
        "losses": 5
      },
      "tree_wp_minus_tree_nop_event4_sibling": {
        "n": 32,
        "mean": 0.0,
        "min": 0.0,
        "max": 0.0,
        "wins": 0,
        "ties": 32,
        "losses": 0
      }
    },
    "P4_PairedContamination": {
      "tree_wp_minus_flat_wp_overall": {
        "n": 32,
        "mean": 0.007087574598260784,
        "min": -0.013157311364157653,
        "max": 0.07227446790534542,
        "wins": 17,
        "ties": 8,
        "losses": 7
      },
      "tree_wp_minus_tree_nop_overall": {
        "n": 32,
        "mean": 0.00940874262791724,
        "min": -0.03051559667244641,
        "max": 0.11394523230234765,
        "wins": 16,
        "ties": 7,
        "losses": 9
      },
      "tree_wp_minus_flat_wp_event4_sibling": {
        "n": 32,
        "mean": 0.20293042901762776,
        "min": -0.12475318451437656,
        "max": 0.7732950048147191,
        "wins": 22,
        "ties": 8,
        "losses": 2
      },
      "tree_wp_minus_tree_nop_event4_sibling": {
        "n": 32,
        "mean": 0.03560643206701954,
        "min": -0.6826598617636835,
        "max": 0.7072790607831508,
        "wins": 10,
        "ties": 13,
        "losses": 9
      }
    }
  },
  "full_results_sha256": "7b49ffc37afd54cde24a86adfbc0c797405d80b6950aeeef0887f8873d2ebc77"
}
```
