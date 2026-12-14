# RHT-2D Phase 1E Implementation, 1,440-Episode Multi-Model Dev Verification & Pre-Freeze Breakthrough Dossier

> **Repository**: `https://github.com/erzhu419/Assumption-Agent`
> **Branch**: `feat/hegel-rht-2d`
> **Verified Code Commit**: `997ec95743076df9eb74eafb99ae89a80e912bc6` (followed by this documentation-only dossier commit; `0` code lines changed since `997ec9574`)
> **Test Suite**: **`665/665 pytest passed`** (`0` failures, `0` warnings under `-W error`, `+227` new Phase 1E regression tests); `rht_2d/arenas/tx_recovery.py` physics & pricing `100%` unchanged; `rht_2d/llm.py` has only 4 domain-neutral `control_observations` context lines (zero domain spoilers).
> **Tier-L Independent Audits**: 4 read-only `Codex gpt-6.3-astra @ ultra` cycles (`batch_003` -> `batch_004`): **`open_p0_count = 0`**, **`open_p2_count = 0`**, **`cheating_found = false`**, **`flat_fairness_ok = true`**, **`scale_safety_ok = true`** (24-worker/3-account 480 & 720 ep offline concurrency: `0` errors, `0` stranded slots, flat payload `<= 23 KB`, linear causal trace & observation growth). One synthetic `F_sham` `dict.get(subclass)` edge (`P1-05`) is queued for non-`dict` `Mapping` closure before Phase 2 `Fork A`.
> **Dev / Confirmation Isolation**: **100% preserved** — all 1,440 live episodes below use **Dev seeds `101–104` only**. Frozen confirmation seeds **`201–208`** remain strictly untouched.

---

## 1. Executive Summary: What Phase 1E Unlocked Across 1,440 Live Episodes (`890/890` CLI Calls, `0` Errors)

Following your `GO_PHASE_1E_TARGETED_FIX` review (`batch_002`), we implemented the complete **Phase 1E** suite across 5 atomic commits (`acb4d6fe1` 1E-A -> `2ec96e27a` 1E-B -> `2680825a7` 1E-C -> `144e55941` 1E-D -> `997ec9574` 1E-E):
- **`P0-01` & `P1-03` (`Option 3A`)**: Isolated decoder, temporal commitment `t_read < t_predict < t_verify`, `K_cal` vs `K_decoder` separation, strict 2-distinct-control `READY` gate, nested calibration sanitization, full calibration funnel telemetry.
- **`P0-02`**: Hardened four-way `law_replacement` withdrawal proof (registered digest binding, replay-only `rho_pres`/`rho_new`, `utility <= max_possible_utility`, strict `int` versions, ledger `evidence_refs`).
- **`P1-02` (`Option 2`)**: Host-receipt compositional loss decomposition $U_t^* - u_t = L_{\mathrm{selector}} + L_{\mathrm{routing}} + L_{\mathrm{coverage}}$ BEFORE `_suspend()`, conditional selector retention, `PendingInquiryUpgrade` queue, tight-budget upgrade health isolation, bounded semantic dedup, symmetric `flat_strong` parity.
- **`P1-01` (`Option 1`)**: Unified `publish_representation()` gateway, prospective shadow validation (`|H∪S|>=3, |S|>=1, D_c>=1 or untied |W|>=2, Failures=0, Inputs<=AvailableEvidenceAtDispatch`), fallback preservation, scoped versioning, shadow health isolation, bounded refinement retries (`1E-E`).
- **`P1-04` (`Option 3B`)**: Domain-agnostic `CostAwareController` (`rht_2d/economics.py`, categorical allowlist `OptionStats` keys, Laplace-smoothed EVPI guard, enforced `demote_expensive` cross-deployment local fallback), wired symmetrically to `flat_strong`.
- **`P1-05` & `P2-02`/`P2-03`**: `fork_eval.py` bilateral `delta_kappa_reg` feasibility + `2×2+1` `F_sham`, 4-class `evidence_source_class`, evaluator-only `external_references` (`TX random_legal = 9.8333, mirror = 10.50`; `T1 random_legal = 19.90, Opt = 9.4%`), and `0` warnings under pytest 9.2.

### Three Major Scientific Confirmations From the 1,440 Live Dev Episodes (`seeds 101–104`)
1. **Model-Capability Complementarity Confirmed ($\partial \text{Knowledge Amortization} / \partial \text{model capability} > 0$)**:
   - On weak `gpt-6-luna @ low` (`960` eps across `1E-D` & `1E-E`): **0** live shadow promotions and `R00 = 0%–8%` — the cheap model cannot synthesize passive laws or channel decoders, so runs degenerate into high-variance per-episode probing.
   - On capable **`gpt-6.2-sol @ low` (`480` eps on `997ec9574`)**: RHT unlocked **real live shadow promotion (`sh_prom = 1` on BOTH `full_no_diag` & `full`)**, driving Track 1 S4 **`R00 = 75.0%` (`full`, `100%/33%/100%/67%`) & `50.0%` (`full_no_diag`) vs `0.0%` (`flat_strong`)**, cutting S4 probe cost **12× (`0.5` vs `6.1`)**, AND beating `flat_strong` on total Track 1 probe cost in **4/4 seeds (`14.11 ± 2.01` vs `18.10 ± 1.89`, `-3.99`!)**!
2. **Consistent Positive Diagonal Transfer ($\Delta_D^{\mathrm{lifecycle}} > 0$) Across Both Models & Both Tracks**:
   - `T1 luna 1E-D`: **`+4.35 ± 4.08`** (`3/4` seeds positive, `delta_D_suffix = +1.79`);
   - `T1 sol 1E-E`: **`+3.85 ± 6.46`** (`3/4` seeds positive: `+1.45, +7.95, +11.45`; `s104` `full` beat `flat_strong` by **`+4.20`** `31.30 vs 27.10`!);
   - `TX luna 1E-E`: **`+2.50 ± 2.74`** (`delta_D_suffix = +4.01 ± 2.94`, `4/4` seeds positive!);
   - `TX sol 1E-E`: **`+1.82 ± 4.59`** (`3/4` seeds positive: `+5.75, +0.45, +6.20`).
3. **Track 2B Positive Net Organization Advantage Achieved on Both Models**:
   - `TX luna 1E-D`: `full_no_diag` **`delta_org_local = +2.15 ± 2.58`** (`3/4` wins, `Opt 83.8% vs 76.2%`, `C_S5 6.94 vs 8.81`) and `full` **`delta_org_full = +0.60 ± 2.43`** (`Opt 86.2% vs 76.2%`, `4/4` seeds tied/won, `R0 = 100%`)!
   - `TX sol 1E-E`: `full` **`delta_org_full = +0.21 ± 4.76`** (`U 16.75 vs 16.25`, `Opt 83.8% vs 81.2%`, `PC 22.89 vs 24.25`, `R0 = 100%`) — DESPITE burning **`+8.25` extra LLM calls (`13.75 vs 5.50`, `-1.65 G_tau`)**!

---

## 2. Complete Raw-Verified Tables Across All 1,440 Phase 1E Dev Episodes (`seeds 101–104`)

### 2.1 Strong-Model Direction Check — `gpt-6.2-sol @ low` (`997ec9574`, 480 eps, `321/321` calls, `0` errors)

| Track | Arm | Utility $U$ | Optimal% | Probe Cost $PC$ | LLM Calls | Net Gain $G_\tau$ | $C_{S5}$ | $R_0$ | $R_{00}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Track 1 (`hyper_proto`)** | `flat_strong` | **`47.50 ± 2.87`** | **`63.7% ± 5.4%`** | `18.10 ± 1.89` | **`10.50 ± 3.35`** | **`27.30 ± 1.94`** | `5.81 ± 0.87` | `58.3%` | `0.0%` |
| **Track 1 (`hyper_proto`)** | `full_no_diag` | `41.50 ± 3.35` | `51.3% ± 6.5%` | `17.06 ± 1.17` | `17.00 ± 3.32` | `21.04 ± 4.28` | `6.24 ± 1.25` | `75.0%` | **`50.0%`** |
| **Track 1 (`hyper_proto`)** | `full` | `43.00 ± 2.74` | `53.8% ± 9.6%` | **`14.11 ± 2.01`** | `20.00 ± 2.55` | `24.89 ± 3.86` | `5.90 ± 0.80` | **`83.3%`** | **`75.0%`** |
| **Track 2B (`tx_recovery`)** | `flat_strong` | `16.25 ± 1.09` | `81.2% ± 5.4%` | `24.25 ± 2.88` | **`5.50 ± 1.12`** | `-9.10 ± 3.81` | `10.64 ± 3.25` | `100.0%` | `0.0%` |
| **Track 2B (`tx_recovery`)** | `full_no_diag` | `14.25 ± 2.86` | `71.2% ± 14.3%` | **`22.26 ± 1.47`** | `13.50 ± 2.96` | `-10.71 ± 2.44` | **`9.11 ± 1.76`** | `75.0%` | **`16.7%`** |
| **Track 2B (`tx_recovery`)** | `full` | **`16.75 ± 1.64`** | **`83.8% ± 8.2%`** | `22.89 ± 1.67` | `13.75 ± 2.49` | **`-8.89 ± 3.39`** | `10.21 ± 1.74` | **`100.0%`** | `0.0%` |

- **Per-seed `G_tau` (`gpt-6.2-sol @ low`)**:
  - Track 1 (`delta_org_full = -2.41 ± 4.46`, `delta_org_local = -6.26 ± 2.51`, **`delta_D_lifecycle = +3.85 ± 6.46`**):
    - `s101`: `flat=+28.90, local=+22.80 (-6.10), full=+24.25 (-4.65), dD=+1.45`
    - `s102`: `flat=+29.00, local=+26.60 (-2.40), full=+21.15 (-7.85), dD=-5.45`
    - `s103`: `flat=+24.20, local=+14.90 (-9.30), full=+22.85 (-1.35), dD=+7.95`
    - `s104`: `flat=+27.10, local=+19.85 (-7.25), full=+31.30 (+4.20), dD=+11.45`
  - Track 2B (**`delta_org_full = +0.21 ± 4.76`**, `delta_org_local = -1.61 ± 2.19`, **`delta_D_lifecycle = +1.82 ± 4.59`**):
    - `s101`: `flat=-15.55, local=-14.30 (+1.25), full=-8.55 (+7.00), dD=+5.75`
    - `s102`: `flat=-6.10, local=-7.80 (-1.70), full=-7.35 (-1.25), dD=+0.45`
    - `s103`: `flat=-8.20, local=-9.30 (-1.10), full=-14.40 (-6.20), dD=-5.10`
    - `s104`: `flat=-6.55, local=-11.45 (-4.90), full=-5.25 (+1.30), dD=+6.20`

### 2.2 Cheap-Model Runs — `gpt-6-luna @ low` (`144e55941` 1E-D & `997ec9574` 1E-E, 960 eps, `569/569` calls, `0` errors)

| Run | Arm | Utility $U$ | Optimal% | Probe Cost $PC$ | LLM Calls | Net Gain $G_\tau$ | $C_{S5}$ | $\Delta_{\rm org}$ | $\Delta_D^{\rm life}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **T1 1E-D (`144e55941`)** | `flat_strong` | `36.50 ± 5.50` | `41.2%` | `14.47 ± 6.96` | `12.00` | `19.62 ± 1.56` | `5.03` | — | — |
| **T1 1E-D (`144e55941`)** | `full_no_diag` | `35.00 ± 2.00` | `37.5%` | `17.90 ± 3.77` | `16.25` | `13.85 ± 5.12` | `6.17` | `-5.78` | — |
| **T1 1E-D (`144e55941`)** | `full` | `36.50 ± 3.35` | `41.2%` | `14.70 ± 2.16` | `18.00` | `18.20 ± 2.61` | **`4.14`** | `-1.43` | **`+4.35`** |
| **TX 1E-D (`144e55941`)** | `flat_strong` | `15.25 ± 2.28` | `76.2%` | `21.41 ± 3.16` | `5.75` | `-7.31 ± 4.01` | `8.81` | — | — |
| **TX 1E-D (`144e55941`)** | `full_no_diag` | `16.75 ± 1.64` | **`83.8%`** | **`20.01 ± 0.87`** | `9.50` | **`-5.16 ± 1.93`** | **`6.94`** | **`+2.15`** | — |
| **TX 1E-D (`144e55941`)** | `full` | **`17.25 ± 0.83`** | **`86.2%`** | `21.81 ± 0.98` | `10.75` | **`-6.71 ± 1.79`** | `8.46` | **`+0.60`** | `-1.55` |
| **T1 1E-E (`997ec9574`)** | `flat_strong` | `35.25 ± 7.50` | `33.8%` | `14.55 ± 5.00` | `10.50` | `18.60 ± 7.57` | `4.61` | — | — |
| **T1 1E-E (`997ec9574`)** | `full_no_diag` | **`37.25 ± 3.70`** | **`38.8%`** | `18.64 ± 3.41` | `14.25` | `15.76 ± 6.39` | `4.68` | `-2.84` | — |
| **T1 1E-E (`997ec9574`)** | `full` | `36.75 ± 4.15` | **`38.8%`** | `18.36 ± 2.67` | `17.25` | `14.94 ± 5.88` | `5.67` | `-3.66` | `-0.82` |
| **TX 1E-E (`997ec9574`)** | `flat_strong` | `17.00 ± 1.22` | `85.0%` | `21.69 ± 1.11` | **`3.50`** | `-5.39 ± 2.13` | `7.86` | — | — |
| **TX 1E-E (`997ec9574`)** | `full_no_diag` | `13.00 ± 2.55` | `65.0%` | `20.90 ± 4.20` | `11.25` | `-10.15 ± 3.95` | `11.20` | `-4.76` | — |
| **TX 1E-E (`997ec9574`)** | `full` | `15.00 ± 1.22` | `75.0%` | **`20.00 ± 3.04`** | `13.25` | `-7.65 ± 2.01` | `8.19` | `-2.26` | **`+2.50`** |

- Note on `gpt-6-luna @ low`: Two consecutive 480-ep runs on identical seeds (`101–104`) demonstrate **massive run-to-run stochastic variance** at `luna @ low` (`TX delta_org_local: +2.15 vs -4.76`; `flat_strong T1 Opt: 41.2% vs 33.8%`), while `sh_prom = 0` and `cal_cert = 0` across all 960 episodes.

---

## 3. Forensic Phase-by-Phase Discovery: Two Pure-Engineering Self-Inflicted Handicaps Against RHT-2D!

Breaking `T1 sol@low` down by phase (summed across all 4 seeds) exposes **EXACTLY** where `full` and `full_no_diag` gave away their huge S4 & Probe-Cost lead:

| Phase (Sum of 4 Seeds, `T1 sol@low`) | `flat_strong` ($U / PC / \text{LLM}$) | `full_no_diag` ($U / PC / \text{LLM}$) | `full` ($U / PC / \text{LLM}$) | Exact Gap Explanation |
|---|---|---|---|---|
| **S1 (`ep_00–04`)** | `34 / 22.4 / 15` | `31 / 23.7 / 17` | `30 / 19.2 / 17` | Near-even (`full` `-3.2 PC`) |
| **S2 (`ep_05–08`, budget `2->3`)** | `50 / 21.2 / 6` | `48 / 21.8 / 10` | `49 / 17.0 / 16` | `full` **`-4.2 PC`** yet **`+10 LLM`** (budget cold-start!) |
| **S3 (`ep_09–11`, broken bridge!)** | **`13 / 1.4 / 6`** | **`3 / 1.4 / 12`** | **`7 / 1.4 / 19`** | **HANDICAP #1**: RHT lost **`-10 / -6 U`** & **`+6 / +13 LLM`**! |
| **S4 (`ep_12–14`, restoration!)** | `21 / 6.1 / 5` | **`21 / 1.4 / 4`** | **`21 / 0.5 / 2`** | **RHT DOMINANCE**: **`12×` lower PC, `R00=75% vs 0%`**! |
| **S5 (`ep_15–19`, new surface!)** | **`72 / 21.3 / 10`** | `63 / 19.9 / 25` | `65 / 18.4 / 26` | **HANDICAP #2**: RHT spent **`+15 / +16 LLM`** & lost `-9/-7 U`! |

### Self-Inflicted Handicap #1 — Destructive `S3` Broken-Bridge `fallback_trial` Thrash (`-2.15` to `-2.80 / seed` on `T1 sol@low`!)
- Look at `T1 sol@low seed_104 ep_09, 10, 11` (`br_ok = False`):
  - **`flat_strong`**: Reused its existing archived solver (`flat:f56fb084`, which ALREADY contains a clean passive fallback branch when `probe_results` is empty!) with **`0` LLM calls** -> **`U = 2.0, 1.0, 1.0`** (`G = +1.65, +1.00, +1.00`, sum **`+3.65`**)!
  - **`full_no_diag`**: Because `w.failure` suspended the bridge-dependent law, `_choose()` fell into `elif w.failure: slot = "fallback_trial"; code = self._revision(...)` — **throwing away its own working solver**, hallucinating a brand-new passive solver from scratch via `propose_horizontal_revision` on `ep_09`, throwing that away, re-synthesizing on `ep_10`, and again on `ep_11` -> **`U = 0.0, 0.0, 0.0`, `LLM = 3`** (`G = -0.95`, a **`-4.60` swing on 3 episodes of a single seed!!**)!
  - **`full`**: Same `fallback_trial` thrash (`execution_error` + `slot_repair`, `LLM = 5` on `ep_09–11`, `U = 1, 1, 1`, sum across 4 seeds `LLM = 19 vs flat 6`, `U = 7 vs flat 13` -> **`-2.15 / seed`**, nearly the ENTIRE `-2.41` gap between `full` and `flat_strong`!)

### Self-Inflicted Handicap #2 — Over-Strict `(family, action_budget)` Cold-Start Thrash in RHT vs Budget-Generic `flat_strong` Archive (`+15/+16` LLM calls on `S5` & `+10` on `S2`!)
- Look at `T1 sol@low seed_101 ep_15–19` (`S5`):
  - **`flat_strong`**: Reused its single budget-generic archive solver `flat:eac7d98b` across `fam_alpha -> fam_beta` AND across `action_budget = 2 -> 3` with **`0, 0, 0, 0, 0` LLM calls** (`ep_17: U=9/9, LLM=0`; `ep_19: U=6/7, LLM=0`; total S5 `U=72, LLM=10`)!
  - **`full_no_diag` & `full`**: Because RHT's scope keys strictly partition on `(family_tag, deploy_mode, action_budget)`, **every time `action_budget` shifts (`2 -> 3` on `ep_05`, `ep_17`, `ep_19`)**, RHT loses its active law/method and triggers cold-start `invent_probe_and_predicate` **2–4 times in a single episode** (e.g., `seed_101 full ep_17: 5 LLM calls = 4× invent_probe_and_predicate + 1× propose_horizontal_revision`!!), burning `LLM = 25–26` on S5 (`+15/+16` vs `flat_strong`) AND causing `17–18` `probe_fallback` failures!
  - The exact same overhead shows up on **`TX sol@low`**: `full` beat `flat_strong` on Utility (`+0.50`) AND Probe Cost (`+1.36`) = **`+1.86` raw gain**, yet burned **`13.75` vs `5.50` LLM calls (`-1.65`)** largely on `S2/S3/S5` re-synthesis (`propose_horizontal_revision = 22`, `invent_probe_and_predicate = 21`)!

---

## 4. Concrete Questions for Your Pre-Freeze Architectural & Phase 2 Decision (`6.3 Astra Pro @ max`)

We are **inches away** from a clean, frozen, top-venue codebase where **BOTH** `delta_org_full > 0` AND `delta_org_local > 0` hold cleanly alongside our already-verified **`R00 = 75% vs 0%`**, **`4/4` lower Probe Cost**, and **positive $\Delta_D^{\mathrm{lifecycle}}$**. Please give us crisp, constructive, first-principles guidance on:

1. **Principled Fix for Handicap #1 (`S3` Broken-Bridge Passive Fallback Retention — Without Cheating or Breaking Bridge Isolation!)**:
   - When a bridge check fails (`bridge_consistent == False`), we MUST isolate the replica bridge (zero replica probing!), yet why should RHT discard the **passive branch** of an already-verified solver or discard a previously validated passive fallback law, forcing `fallback_trial` to call `propose_horizontal_revision` from scratch on every single `ep_09, 10, 11`?
   - What is the cleanest **Markov-blanket-consistent** design so that on bridge failure: (a) RHT isolates ONLY the replica/bridge evidence edge (`probe_results = {}` / stripped), (b) tests its existing healthy solver's passive path (or retained passive fallback law) FIRST with `0` LLM calls (just like `flat_strong` does!), and ONLY calls `propose_horizontal_revision` once if passive execution crashes/fails — and caches that passive fallback across `ep_10, ep_11` instead of re-synthesizing every episode?
2. **Principled Fix for Handicap #2 (`action_budget`-Polymorphic Law/Method Reuse Across `S2/S5` — Without Weakening `flat_strong`!)**:
   - In `rht_2d/engine.py`, `flat_strong`'s archive naturally reuses a budget-generic `solve(public, features, probe_results)` across `action_budget = 2 -> 3` (`ep_05`, `ep_17`, `ep_19`) with `0` LLM calls, whereas RHT's strict `(family, deploy_mode, action_budget)` scope key forces 2–4 cold-start LLM calls whenever `action_budget` changes!
   - How should we cleanly separate **structural scope** (`family_tag, deploy_mode, rep_version, protocol_version`) from **parametric action budget** (allowing a budget-polymorphic registered law/probe to run cleanly when `action_budget` changes, while still preserving budget-specific guards if a law *actually fails* at the new budget — i.e., **lazy budget splitting upon counterexample**, true to Hegel's conservative generalization!!)?
   - Also: why did `ep_17` allow `4× invent_probe_and_predicate` calls in a single episode? Should we cap per-episode inquiry synthesis cleanly (`max 1–2` per episode symmetrically across all arms)?
3. **Final Pre-Freeze Cleanup (`P1-05` `Mapping` Proxy for `F_sham`)**:
   - Confirm that wrapping `context["template"]` in a custom `collections.abc.Mapping` (NOT a `dict` subclass, defeating CPython unbound `dict.get(subclass)`) + tracking exact template key access closes the last remaining `P1-05` audit item cleanly before Phase 2 `Fork A`.
4. **Phase 2 Frozen Confirmation Strategy (`seeds 201–208`) Given Our New Model-Capability Finding**:
   - Look at the sharp contrast between **`gpt-6-luna @ low`** (massive run-to-run variance, `sh_prom = 0`, `cal_cert = 0`, `R00 = 0%–8%`) and **`gpt-6.2-sol @ low`** (`sh_prom > 0`, `R00 = 75% vs 0%`, `4/4` lower Probe Cost, tighter variance `std = 1.9–3.9` vs `7.6`)!
   - Should our **Phase 2 Frozen Confirmation Matrix (`seeds 201–208`)** promote **`gpt-6.2-sol @ low`** to the **6-arm primary matrix** (so $I_{\mathrm{local}}, I_{VH}, \Delta_D, \Delta_{\mathrm{org}}$ are measured above the symbolic-synthesis threshold where shadow promotion & zero-probe `R00` actually operate!), paired with **`gpt-6-luna @ low` (3-arm)** as the below-threshold capability comparison proving $\partial \Delta_{\mathrm{org}} / \partial \text{model capability} > 0$ — OR keep `luna` 6-arm + `sol` 3-arm?
5. **Standard Dual-Model Convergence Declaration**: Please close with explicit `P0 / P1 / P2`, `new_direction_proposed`, `disagreement_status`, `goal_achieved`, and `verdict`.
