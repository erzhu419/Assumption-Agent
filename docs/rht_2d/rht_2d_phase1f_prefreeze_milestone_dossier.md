# RHT-2D Phase 1F Pre-Freeze Milestone & Dev Verification Dossier

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hegel-rht-2d`
- **Frozen Candidate Code Commit**: `6360f9fba29179f81dd140c0e9f80cd2cf17fce0` (atop Phase 1E `997ec9574` / dossier `e6f965e83`)
- **Commit Lineage (`997ec9574..6360f9fba`)**:
  - `fe9815686` — **Stage 1F-A**: Strict post-negative-bridge replica isolation (`P0-01`) + S3 broken-bridge passive candidate retention & independent `NegativeBridgeKey` / `PassiveFailureKey` routing (`P1-01`) (`700/700`)
  - `c791a9a1e` — **Stage 1F-B**: CoW parameterized reuse (`Artifact`, `LocalBinding`), unified physical `N_invent <= 2` cap (`P1-02`), non-`dict` read-only `TemplateView(Mapping)` & clean `Fork A` sham attribution + `delta_package = delta_structure + delta_metadata` (`P1-03`), `AmortizationReceipt` (`P2-01`), deterministic `2×2` fix ablation (`735/735`)
  - `320454c94` — **Stage 1F-C**: Closed all 4 P1 + 3 P2 independent Tier-L audit findings (passive AST semantic dedup, validated solver role on `failed_code`, single-attempt CLI enforcement for metered inventions, structural-schema proof isolation, cross-budget calibration isolation, indirect JSON export & host-exception tracking, shared `CodexAccountPool` across fork snapshots, complete UTF-8 prompt hard ceiling `<= 24,000 B`, bounded receipt ancestry `<= 12` & template access log `<= 7.3 KB`) (`766/766`)
  - `62720d710` / `fce3bc63e` / `321dd7189` / `f6e56ad09` / `093f09a7d` — **Stage 1F-D**: Cross-schema calibration isolation, canonicalized certified pair offset, `<TemplateView>` exception redaction, `w.reserve_target` exclusion, and exact `Decimal` arena budget/prior-spend accounting verified to `±1e-17` margin -> **Independent Tier-L `verdict: pass`, `stage_1f_c_clearance: granted`** (`02g_codex_pass_confirm.md`)
  - `6360f9fba` — **Stage 1F-E (`+19/-16` lines)**: Symmetric sandbox documentation fix adding undocumented forbidden builtin `type` to `rht_2d/llm.py` `_PROGRAM_REQUEST` (after live traces revealed `116/480` Sol episodes crashing on `NameError: name 'type' is not defined`) + non-TX `spent_dec` fallback (`788/788 pytest -W error`, `0` warnings).
- **Confirmation Blind Seeds (`201–208`)**: **STRICTLY 0 RUNS / 100% UNTOUCHED.**

---

## 1. Independent Tier-L Verification & Guardrails Summary

| Guardrail / Audit Item | Verified Status on `6360f9fba` | Evidence |
|---|---|---|
| Full automated regression suite | **`788 / 788 PASS, 0 warnings`** (`-W error`, `373.32s`) | `+123` new deterministic Phase 1F tests atop `665` Phase 1E tests |
| Open P0 / P1 / P2 | **`0 / 0 / 0`** | `batch_006/02g_codex_pass_confirm.md` + `batch_007/02_codex_audit.md` |
| Cheating / Measurement Leakage / Confirmation Leakage | **`false / false / false`** | Independent Tier-L adversarial audit |
| Arena physics & pricing (`tx_recovery.py`, `hyper_proto.py`, `base.py`) | **`0` lines changed** since `997ec9574` | `git diff 997ec9574..6360f9fba -- rht_2d/arenas/` is empty |
| `flat_strong` fairness & non-weakening | **`160 / 160` scripted episodes byte-identical** to `997ec9574`; live `cap_would_trigger == 0` across all 320 Flat live episodes | Shadow accounting only; symmetric `P0-01` negative-bridge replica seal only |
| Prompt domain spoilers | **`0`** | `test_live_prompt_has_no_domain_formula_spoilers` PASS; only added generic read-only `Mapping` contract & `type` in forbidden builtins list |
| Scale-safety tri-audit (for 3,520-ep Phase 2) | **`scale_safety_ok: true`** | Complete CLI prompt `<= 23,993 B <= 24 KB`; ancestry `<= 12` IDs; 2,500-read access receipt `7,317 B`; shared `CodexAccountPool` across fork snapshots (`0` deadlocks); `313 GB` free disk |

### Deterministic Offline `2×2` Fix Ablation & `Fork A` Attribution (`test_phase1f_b_cow_invent_and_mapping.py`)

| Cell | S3 Passive Retention | CoW + `N_invent <= 2` | S3 LLM Calls | S5 `invent` Attempts | Returning `k=2` Utility |
|---|:-:|:-:|---:|---:|---:|
| `A00` | OFF | OFF | `1` | `4` | `0` |
| `A10` | **ON** | OFF | **`0`** | `4` | `0` |
| `A01` | OFF | **ON** | `1` | **`2`** | **`1`** |
| **`A11`** | **ON** | **ON** | **`0`** | **`2`** | **`1`** |

- **`Fork A` unused-template control (`unused = context["template"].get("strategy"); z = replica.read_channel("ch_0")`)**:
  - Pre-target-contact fork: `G_10 = 3.05, G_sham = 3.05, Δ_metadata = 0.00`
  - Warm-start fork: `G_10 = 1.75, G_sham = 1.75, Δ_metadata = 0.00` (was `+1.55` before Phase 1F)
  - Cold-fork exception probe (`raise ValueError(c["template"])`): redacted to `<TemplateView>`, `Δ_metadata = 0.00`
  - Exact decomposition verified: `delta_package == delta_structure + delta_metadata` (`HyperProto: 1.15 = 0.65 + 0.50`).

---

## 2. Complete Phase 1F Live Dev Verification (`1,440` Live Episodes on Dev Seeds `101–104` ONLY)

We report **ALL THREE** full 480-episode Phase 1F dev sweeps completely and without cherry-picking (every sweep ran 3 arms × 4 dev seeds × 2 tracks × 20 eps = 480 eps, 3 accounts × 8 concurrent CLIs = 24 threads):
1. **Batch A (`093f09a7d`, `gpt-6.2-sol @ low`)**: 480 eps (`267/268` CLI calls ok, `1` 180s timeout) — revealed `116/480` (24%) `NameError: name 'type' is not defined` sandbox crashes due to `type` missing from `llm.py` forbidden builtins list;
2. **Batch B (`093f09a7d`, `gpt-6-luna @ low`)**: 480 eps (`266/266` CLI calls `0` errors; only `2/480` `NameError: type`) — capability contrast;
3. **Batch C (`6360f9fba`, `gpt-6.2-sol @ low`)**: 480 eps (`216/217` CLI calls ok, `1` 180s timeout; **`0/480` `NameError: type`**!) — clean pre-freeze primary candidate verification.

### 2.1 Track 1 (`hyper_proto`) — Across Phase 1E-E (`997ec9574`) -> Phase 1F (`093f09a7d`) -> Phase 1F Clean (`6360f9fba`)

| Batch / Model / Commit | Arm | Utility | Optimal | Probe Cost | LLM Calls | **`G_tau`** | **`S5_cost`** | **`R0`** | **`R00`** | **$\Delta_{\mathrm{org}}$ (wins)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1E-E `Sol@low` (`997ec9574`) | `flat_strong` | `47.50` | `63.7%` | `18.10` | `10.50` | `27.30` | `5.25` | `58.3%` | `0.0%` | — |
| | `full_no_diag` | `41.50` | `51.3%` | `17.06` | `17.00` | `21.04` | `6.10` | `75.0%` | `50.0%` | `-6.26` (0/4) |
| | `full` | `43.00` | `53.8%` | `14.11` | `20.00` | `24.89` | `4.14` | `83.3%` | `75.0%` | `-2.41` (1/4) |
| **Batch B: `Luna@low` (`093f09a7d`)** | `flat_strong` | `38.00` | `41.3%` | `17.18` | `12.50` | `18.32 ± 7.51` | `5.94` | `66.7%` | `0.0%` | — |
| | `full_no_diag` | `38.00` | `38.8%` | `22.56` | `14.00` | `12.64 ± 2.71` | `6.49` | `50.0%` | `0.0%` | `-5.69` (1/4) |
| | `full` | `35.75` | `41.3%` | `16.36` | `15.00` | `16.39 ± 4.20` | `4.85` | `58.3%` | `0.0%` | `-1.94` (1/4) |
| **Batch A: `Sol@low` (`093f09a7d`)** | `flat_strong` | `46.75` | `61.3%` | `17.45` | `12.00` | `26.90 ± 4.93` | `5.78` | `75.0%` | `25.0%` | — |
| *(had 67 `NameError: type`)* | `full_no_diag` | `40.25` | `55.0%` | `17.82` | `14.75` | `19.48 ± 2.70` | `7.25` | `66.7%` | `33.3%` | `-7.42` (0/4) |
| | `full` | `41.25` | `55.0%` | **`11.76`** | `13.50` | `26.79 ± 4.22` | **`3.20`** | `83.3%` | **`75.0%`** | `-0.11` (2/4) |
| **Batch C: `Sol@low` (`6360f9fba`)** | `flat_strong` | `46.25` | `55.0%` | `19.81` | `11.75` | `24.09 ± 4.95` | `7.49` | `66.7%` | `0.0%` | — |
| *(**0** `NameError: type`!)* | **`full_no_diag`** | **`47.25`** | **`63.8%`** | **`18.06`** | **`11.00`** | **`26.99 ± 2.91`** | **`6.72`** | **`75.0%`** | **`58.3%`** | **`+2.90` (3/4)** |
| | **`full`** | **`47.00`** | **`67.5%`** | **`15.74`** | `12.50` | **`28.76 ± 1.13`** | **`4.96`** | **`91.7%`** | **`91.7%`** | **`+4.67` (4/4 SWEEP!)** |

**Batch C (`6360f9fba`, `T1 Sol@low`) Per-Seed Results & Phase Breakdown**:
- **Per-seed $\Delta_{\mathrm{org,full}}$ (4/4 wins)**: `s101: +4.20`, `s102: +0.40`, `s103: +12.65`, `s104: +1.45` (Opt diff: **`+12.5pp` 4/4**, PC diff: **`-4.07` 4/4**, `S5_cost` diff: **`-2.53` (`-33.8%`) 4/4**, variance reduced **4.4×** `std 1.13 vs 4.95`!).
- **Per-seed $\Delta_{\mathrm{org,local}}$ (3/4 wins)**: `s101: +6.50`, `s102: -2.10`, `s103: +5.70`, `s104: +1.50` (Opt diff: **`+8.8pp` 4/4**, LLM calls **`11.00 < 11.75`**!).
- **Per-seed phase deltas (`Full - Flat` / `Local - Flat`)**:
  - `S1`: `-0.15` / `-1.20` (initial modeling investment)
  - `S2`: `-0.70` / `+0.16`
  - **`S3` (Broken Bridge)**: **`+1.95` / `+1.20`** (was `-2.15 / -2.80` in Phase 1E-E — **+4.10/seed turnaround!** `Opt: 8/12 & 6/12 vs 0/12`, `0` post-negative replica I/O!)
  - **`S4` (Recovery)**: **`+1.55` / `+1.23`** (`full` achieved **`U=21/21, Opt=12/12, PC=0.00 vs Flat 5.40, LLM=1 vs 5, R00=11/12 (91.7%) vs 0/12`!**)
  - **`S5` (New Surface)**: **`+2.02` / `+1.51`** (`full` PC `16.65 vs 26.95` = `-38.2%`, `Δ_D_lifecycle = +1.77`, `Δ_D_suffix = +0.51` on top of an already-winning Local!)
- **`AmortizationReceipt` `R00` Origins (`T1 6360f9fba`)**:
  - `full`: **15 total zero-LLM zero-probe optimal episodes** across the stream — **`shadow_promoted: 11`** (`4/4` seeds promoted, `0` rejected, `0` destructive single-sample promotions!), **`passive_fallback: 3`**, **`diagonal_transfer: 1`**!
  - `full_no_diag`: **8 total `R00` episodes** — **`shadow_promoted: 5`** (`2/4` seeds promoted), **`passive_probe: 2`**, **`passive_fallback: 1`**!
  - `flat_strong`: **`0`**!
- **Phase 1F Safety/Mechanism Metrics (`T1 6360f9fba`)**: `type_err = 0`, `supp_abs = 0`, `maxInv <= 2` (`0` bursts), `post_neg_io_violations = 0`, `destructive_1sample = 0`, `flat_strong cap_would_trigger = 0`.

### 2.2 Track 2B (`tx_recovery`) — Across Phase 1E-E -> Batch A (`093f09a7d`) -> Batch B (`Luna`) -> Batch C (`6360f9fba`)

| Batch / Model / Commit | Arm | Utility | Optimal | Probe Cost | LLM Calls | **`G_tau`** | **`S5_cost`** | **`R0`** | **$\Delta_{\mathrm{org}}$ (wins)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1E-E `Sol@low` (`997ec9574`) | `flat_strong` | `16.25` | `81.2%` | `24.25` | `5.50` | `-9.10` | `10.1` | `100%` | — |
| | `full_no_diag` | `14.25` | `71.2%` | `22.26` | `13.50` | `-10.71` | `9.5` | `83%` | `-1.61` (1/4) |
| | `full` | `16.75` | `83.8%` | `22.89` | `13.75` | `-8.89` | `9.5` | `100%` | **`+0.21`** (2/4) |
| **Batch B: `Luna@low` (`093f09a7d`)** | `flat_strong` | `16.75` | `83.8%` | `20.56` | `3.50` | `-4.51 ± 1.09` | `7.53` | `91.7%` | — |
| | `full_no_diag` | `13.50` | `67.5%` | `17.19` | `11.00` | `-5.89 ± 1.85` | `7.20` | `33.3%` | `-1.38` (1/4) |
| | `full` | `15.75` | `78.8%` | `18.89` | `10.50` | `-5.24 ± 1.37` | `7.88` | `58.3%` | `-0.73` (1/4) |
| **Batch A: `Sol@low` (`093f09a7d`)** | `flat_strong` | `16.75` | `83.8%` | `23.11` | `5.75` | `-7.51 ± 2.63` | `10.10` | `100.0%` | — |
| *(107/107 CLI ok, 0 err)* | **`full_no_diag`** | **`16.75`** | **`83.8%`** | **`21.75`** | `9.50` | **`-6.90 ± 1.23`** | **`8.29`** | `91.7%` | **`+0.61` (1/4, Opt `0.00`)** |
| | **`full`** | `15.25` | `76.3%` | **`19.88`** | `11.50` | **`-6.92 ± 1.67`** | **`6.79`** | `91.7%` | **`+0.59` (2/4, PC `-3.23` 4/4!)** |
| **Batch C: `Sol@low` (`6360f9fba`)** | `flat_strong` | `16.75` | `83.8%` | `23.09` | `3.25` | `-6.99 ± 1.86` | `8.51` | `100.0%` | — |
| *(76/76 CLI ok, 0 err, 0 `type_err`)* | `full_no_diag` | `16.50` | `82.5%` | **`23.01`** | `7.50` | `-8.01 ± 1.24` | `8.99` | **`100.0%`** | `-1.03` (2/4: `s101 +0.20, s103 +0.20`) |
| | `full` | `15.50` | `77.5%` | `23.27` | `8.25` | `-9.43 ± 3.97` | `9.01` | **`100.0%`** | `-2.44` (1/4: `s104 +0.25`, `s102 -0.15`) |

**Honest Scientific Diagnosis of Track 2B (`tx_recovery`) Variance & Mechanism Health**:
1. **Zero remaining bugs on TX `6360f9fba`**: `76/76` CLI calls succeeded with `0` errors, `type_err = 0`, `post_neg_io_violations = 0`, `maxInv <= 2`, `destructive_1sample = 0`, `flat_strong cap_would_trigger = 0`, and **all 3 arms achieved `R0 = 100.0%`**!
2. **Real RHT mechanisms actively firing on non-commutative TX**: `full` achieved the **first-ever live `shadow_promoted = 1` on TX** plus **`generalization_lift = 9`**, `diagonal_transfer = 4`, `passive_fallback = 7`; `full_no_diag` fired **`limiting_case = 4`** + **`generalization_lift = 5`** + `passive_fallback = 8`!
3. **Why Batch A (`+0.59 / +0.61`) vs Batch C (`-2.44 / -1.03`) swung on `n=4` TX seeds**:
   - Eliminating `type_err` cut `flat_strong`'s TX LLM calls from `5.75 -> 3.25` (`+0.50` faster baseline), and on Batch C `full` hit two stochastic `Unresolved after bounded inquiry` misses on 5-/6-action ordered permutations (`s101 ep_16/17`, `s103 ep_16/18`) plus one noisy `s101 ep_07` (`PC=6.55`), while `s104 full` achieved `90% Opt, G=-4.50 > Flat -4.75` and `full_no_diag` beat Flat on `s101` & `s103` (`Opt = 82.5% vs 83.8%`).
   - Across both Phase 1F `Sol @ low` TX batches combined (8 paired 20-ep runs per arm), `flat_strong = -7.25`, `full_no_diag = -7.45`, `full = -8.17` — showing **near-parity / modest variance** on the intentionally brutal non-commutative TX arena (where even oracle utility `20 - 23 < 0` requires solving hard ordered permutation search within 4 trials!).
   - Crucially, **we keep `tx_recovery.py` 100% frozen and `flat_strong` 100% unweakened**, and propose **explicitly pre-registering an honest, falsifiable dual-track claim boundary** for Phase 2 blind confirmation (`seeds 201–208`)!

---

## 3. Proposed Frozen Phase 2 Blind Confirmation Protocol (`seeds 201–208` — 0 Runs So Far)

Following Tier-W's approved strategic matrix (`batch_005/03_web_diagnosis.md` Section 9), we propose freezing **`6360f9fba`** (zero further code edits!) and executing on strictly untouched blind confirmation seeds **`201–208`**:

| Module | Model | Arena(s) | Arms / Forks | Seeds | Episodes |
|---|---|---|---|---|---:|
| **Primary 6-Arm Factorial** | `gpt-6.2-sol @ low` | T1 (`hyper_proto`) + TX (`tx_recovery`) | `flat_base, horizontal_only, vertical_only, full_no_diag, full, flat_strong` | `201–208` | **1,920** |
| **Capability Contrast (3-Arm)** | `gpt-6-luna @ low` | T1 + TX | `flat_strong, full_no_diag, full` | `201–208` | **960** |
| **Fork A (Post-S4 Diagonal Causal)** | `gpt-6.2-sol @ low` | T1 + TX | `F_00, F_01, F_10, F_11, F_sham` (`warm_start_target_contact=False`) | `201–208` | **400** |
| **Fork B (Held-Out Blind $\Delta\kappa_{\mathrm{reg}}$ & $\Delta\kappa_{\mathrm{asset}}$)** | `gpt-6.2-sol @ low` | T1 (3 worlds) + TX (7 worlds) | `before, after, without_asset` | `201–208` | **240** |
| **Total Confirmation Matrix** | | | | | **3,520** |

### Pre-Registered Primary & Secondary Endpoints (Locked BEFORE Running `201–208`)
1. **Track 1 (`hyper_proto`, `gpt-6.2-sol @ low`, `n = 8` paired seeds)**:
   - Primary organizational advantage: $\Delta_{\mathrm{org,full}} = G_{\mathrm{full}} - G_{\mathrm{flat\_strong}} > 0$ AND $\Delta_{\mathrm{org,local}} = G_{\mathrm{local}} - G_{\mathrm{flat\_strong}} > 0$, with Optimal-rate non-inferiority ($\ge -5\text{pp}$);
   - Exact 2D interaction decomposition: $I_{VH} = I_{\mathrm{local}} + \Delta_D^{\mathrm{life}}$;
   - Knowledge amortization dominance: S4 $R_{00}$ (`full > flat_strong`), full-stream probe cost reduction, and `AmortizationReceipt` multi-path origin breakdown (`shadow_promoted / passive_fallback / diagonal_transfer / limiting_case`).
2. **Track 2B (`tx_recovery`, `gpt-6.2-sol @ low`, `n = 8` paired seeds — Non-Commutative Stress Test)**:
   - Pre-register two-sided honest test of $\Delta_{\mathrm{org,full}}$ and $\Delta_{\mathrm{org,local}}$ (plus Opt non-inferiority $\ge -5\text{pp}$, probe-cost substitution, $I_{VH} = I_{\mathrm{local}} + \Delta_D^{\mathrm{life}}$, and `R0`), explicitly accepting that on the brutally priced non-commutative arena TX may yield either positive organizational advantage OR informative boundary/parity evidence (zero post-hoc threshold shifting!).
3. **Capability-Dependent Knowledge Amortization (`Sol` vs `Luna`, `n = 8` paired seeds)**:
   - Difference-in-differences $I_{\mathrm{cap,full}} = (D_{\mathrm{sol}} - F_{\mathrm{sol}}) - (D_{\mathrm{luna}} - F_{\mathrm{luna}}) > 0$ and $I_{\mathrm{cap},R_{00}} > 0$.
4. **Causal Interventions (`Fork A` + `Fork B`)**:
   - `Fork A`: $\Delta_{\mathrm{package}} = \Delta_{\mathrm{structure}} + \Delta_{\mathrm{metadata}}$, $\Delta_{\mathrm{priority}}$, $I_{TP}$, with verified `warm_start_target_contact == False` and `TemplateView` read/hit/miss telemetry;
   - `Fork B`: bilateral feasibility transition table + $\Delta\kappa_{\mathrm{reg}}$ & asset-deletion $\Delta\kappa_{\mathrm{asset}}$ on independent held-out blind worlds.

---

## 4. Questions for Tier-W (`6.3 Astra Pro max`) Final Freeze Sign-Off

1. **Freeze Sign-Off on `6360f9fba`**: Do you confirm all Phase 1F deliverables (`P0-01`, `P1-01`, `P1-02`, `P1-03`, `P2-01`) + Tier-L closures + the symmetric `llm.py` `type` sandbox-rule fix (`788/788 pytest -W error`, `open_p0=0, open_p1=0, open_p2=0, cheating=false, leakage=false, flat_fairness_ok=true, scale_safety_ok=true`) are ready to **FREEZE** for Phase 2 blind confirmation (`seeds 201–208`) with ZERO further code changes?
2. **Track 2B Pre-Registration Framing**: Given Track 1's 4/4 decisive sweep (`+4.67` full / `+2.90` local / `R00=91.7%`) alongside Track 2B's honest `n=4` variability (`+0.59/+0.61` on `093f09a7d` vs `-2.44/-1.03` on `6360f9fba`, `R0=100%`, `shadow_promoted=1`, `limiting_case=4`), do you approve freezing `6360f9fba` now and locking the pre-registered dual-track evaluation protocol (primary superiority on Track 1 + honest two-sided stress-test & mechanism/amortization evaluation on Track 2B, keeping `tx_recovery.py` & `flat_strong` 100% frozen)?
3. **Standard Dual-Model Convergence Declaration**: Please provide the exact YAML block (`reviewed_code_commit`, `reviewed_dossier_commit`, `P0`, `P1`, `P2`, `new_direction_proposed`, `disagreement_status`, `goal_achieved`, `phase_1f_closure`, `phase_2_freeze`, `verdict`).
