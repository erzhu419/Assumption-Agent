# Hegel Machine M11–M12 — Round 3 Final Closure Errata (`C5`)

- **Frozen Scientific Evidence Commit**: `6984ddb7d93eb9d36e39590fe52808c77d6a6431` (executed on locked code `3489e85fae606b0e24ebe2768db854a252812e7e`)
- **Final Corrected Implementation Commit (`C1–C5`)**: `29d1acd8f16c6317e739848ad75badba29928ea4`
- **Sealed Artifact Integrity Verification**: `11/11` directories verified intact before & after generation (`0` sealed files modified).

## 1. Original Pre-Registered Three-Track Primary Endpoints (Preserved Verbatim)

| Track | Primary Comparator | Pre-Registered Endpoint | Unadjusted Result | 95% CI | Sign / Wilcoxon `p` | Final Verdict |
| --- | --- | --- | :---: | :---: | :---: | --- |
| `M11.3B` (`N=32`) | `Live_Strong_WormholeDAG` | `Delta_11.3` normalized loss | `+1.19465277` | `[+0.16749009, +2.19781025]` | `sign=0.557197` (`15W/11L/6T`), `Wilcoxon=0.257823` | Positive mean; familywise overall confirmation **not achieved** |
| `M11.4B` (`N=32`) | `Live_Ordinary_Shared_IR_Selector` | `Delta_11.4` frozen `P4` loss | `Full 32/32` vs `Ordinary v1 8/32` | — | — | **UNDETERMINED** (Protocol v1 null-predicate & `prior_ir` defect) |
| `M12.2` (`N=24`) | `Random_Order_Budgeted` (5-seed world mean) | `Delta_12` relative `V` saving | `-0.147201` | `[-0.245954, -0.060309]` | `sign=0.063915` (`7W/17L/0T`), `Wilcoxon=0.002479` | **NOT confirmed** (observed `V` delta in opposite direction) |

## 2. Post-Hoc Cross-Track Multiplicity & Bonferroni CI Sensitivity (`POST-HOC SENSITIVITY`)

- **Protocol Gap Disclosed**: Manifest v1 specified 3-track Holm-Bonferroni alongside bootstrap 95% CIs, exact sign tests, and Wilcoxon signed-rank tests without designating a single canonical primary p-value rule per track or emitting a cross-track Holm table. Joint 3-track superiority is NOT confirmed.
- **`M11.3B` 3-Endpoint Bonferroni `98.333%` Stratified Bootstrap CI**: `[-0.08812251, +2.41339109]`.

| Unified Post-Hoc Test Family | `M11.3B` Holm `p` | `M11.4B` (Undetermined Placeholder) | `M12.2` Holm `p` | Direction Note |
| --- | :---: | :---: | :---: | --- |
| `exact_sign` | `1.000000` | `1.000000*` | `0.191744` | None significant |
| `signed_rank` (Wilcoxon) | `0.515645` | `1.000000*` | `0.007437` | `M12.2` is **opposite** to cost-reduction hypothesis |

## 3. `M11.3B` Timing, Timeout Revision, Raw RMSE Contrast & Cost Partition

- **In-Run Amendment Timing (`128/128` Primary Episodes)**: `128/128` primary episodes completed per-episode evaluation before `amendment_v1_1.recorded_at_utc` (`2026-11-30 07:33:04.481 +08:00`); last primary episode was `c3b_w23 / Live_FullHegel` at `2026-11-30 07:24:34.793 +08:00` (`10` donor-control episodes completed afterward).
- **Corrected Attestation**: *"In-run amendment recorded while donor controls were still executing; 128/128 primary episodes had already completed per-episode evaluation before the amendment timestamp. Locked source code, seeds, and primary endpoint formulas were unchanged; human inspection history cannot be independently proven from artifact timestamps alone."*
- **Operational Timeout Revision**: External subprocess wait timeout was revised operationally during execution/resume from 120s -> 300s (primary & initial controls) -> 600s (remaining donor controls); classified explicitly as an operational execution configuration revision, with all timeout attempts retained in m11_3b_call_receipts.jsonl as unknown usage (+ U).
- **Raw RMSE vs Normalized Capped Loss**: `Live_FullHegel` normalized loss `1.847395` vs `Live_Strong_WormholeDAG` `3.042048`, whereas unclipped finite **raw RMSE** is `1.732892` vs `0.388873` (opposite direction).
- **Separate Cost Accounting**:
  - **Primary `32` Worlds**: `419` logical calls, `420` attempts, `71` unknown (`16.9%`); `FullHegel = 2,014,819.2 + U_F (33 unknown attempts)` vs `Wormhole = 1,942,343.4 + U_W (12 unknown attempts)`; difference `C_F - C_W = +72,475.8 + U_F - U_W` (known portion `+3.73%`).
  - **Donor Controls**: `63/64` completed (`1` paused at `600s` timeout); `145` logical calls / `146` attempts / `75` unknown. **Grand Total**: `564` logical calls / `566` attempts / `146` unknown.

## 4. `M11.4B` Baseline Defect, Fitter Mechanics & Attribution Errata (`C4`)

- **Verbatim `v1` Pass Counts**: `Live_FullHegel = 32/32`, `ZeroToken_Shared_Selector = 28/32` (`4` discordant pairs, exact two-sided binary paired `p = 0.125`), `Live_Ordinary_Shared_IR_Selector (v1 flawed) = 8/32` (`32/32` `update_shared_model=false`), `Frozen_T0_Control = 8/32`.
- **Two-Stage Fitter & Withdrawn Attribution**: fit_single_calibration_ir_family estimates (D, b) first and optimizes nonlinear (M, q) with (D, b) held fixed rather than performing unconstrained joint optimization over (D, b, M, q). Withdraws the claim that ZeroToken's 4 nonlinear_warp failures (w20-w23) prove unique dialectical graph or LLM escape from a joint optimization local minimum; reusing validated T0 prior parameters in the ordinary fitter resolves w20-w23 (0/4 -> 4/4) with zero LLM calls.
- **Zero-Token `w20–w23` Prior Ablation Bundle**: Ingested (`sha256=44a49ba0b66dc63f17db24c92b40eb5887b8a2123b92e681520ffac28df4144d`).
- **Mediator Clarification**: `24W/0L` (`p = 1.2e-7`) vs `Frozen_T0_Control` is a shared-theory version propagation ablation, NOT fair Ordinary superiority.

## 5. `M12.2` Verbatim `N=24`, Post-Hoc `N=22`, Comparator Split & Amortization

- **Dev Smoke Exposure Disclosure**: `['m12_conf24_s2_deep_same_00', 'm12_conf24_s4_deep_holdout_00']` were evaluated with `Exhaustive_FullHegel` during `--split dev --dry-run-n24-check` (`LearnedPolicy` weights identical `ee5bbeb30616f759d4b9fe5dcda8d8b1035af817a88e18e0a497305b297f3fed`).

| Metric | Original Pre-Registered `N = 24` | Post-Hoc Sensitivity `N = 22` |
| --- | :---: | :---: |
| `Delta_12` (world-weighted relative `V` saving) | `-0.147201` (`[-0.245954, -0.060309]`) | `-0.155257` (`[-0.259722, -0.061568]`) |
| OOD Pass Diff vs `Random_Order_Budgeted` | `+0.084722` (`[+0.045833, +0.127813]`) | `+0.072727` (`[+0.036364, +0.115151]`) |
| Non-Inferiority One-Sided 95% LB (`>= -0.05`) | `+0.051389` (`PASS`) | `+0.039394` (`PASS`) |

- **Separate Comparator Accounting (`N = 24`)**:
  - **`Learned` vs `Random_Order_Budgeted`**: OOD `0.934028` vs `0.849306` (`+8.47pp`, NI LB `+0.051389` PASS); mean `V` `90.625` vs `83.467` (ratio-of-means `+8.576%`, world-weighted `Delta_12 = -14.720%`); rejected work `-66.18%`; online wall-clock diff `-16.28 ms` (`95% CI [-78.445582, 40.903156]`, Wilcoxon `p = 0.83337343`, non-significant).
  - **`Learned` vs `Exhaustive_FullHegel`**: OOD `0.934028` vs `0.986111` (`-5.21pp`, NI LB `-0.083333` **FAIL**); mean `V` `90.625` vs `144.000` (ratio-of-means `-37.066%`); online wall-clock `674.22` vs `1138.93 ms`.
- **Training Amortization & Logged Support**: Offline training `V = 3,129` yields `221.0 V/world` at `N=24` (`> Exhaustive 144.0`; `58.62` worlds break-even is algebraic extrapolation; `None` vs `Random`). Logged-support check hit `18/92` train steps (`6/6` truncated on unknown branches) and `0` hits on unseen test worlds (`not_evaluated`).

## 6. Authoritative `M11.2.1` Baseline & Scope Boundaries

- **Authoritative `M11.2.1` Bundle (`docs/evidence/m11_2_1_integrity_ablation_20261129`)**: Candidate parity `294/294` (`[28, 38, 52, 74, 102]`), `n=12` domains `explain_obligation` `429 vs 3988` (`-89.2%`, `1.50x` wall-clock), out-of-template `N=4` `FullHegel OOD = 0.062` vs `EqualExprLocal = 0.250`.
