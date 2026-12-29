# Turn 14 Dossier — Bounded `V5.2-R8` Stage-2 Canary Post-Mortem (Hard Stop, No Automatic R9), Exact `O2` Causal-Feasibility Frontier (`L(K) / U_bank(K) / U_controller(K)`), Prospective Protocol `v4` Engineering & Offline 12-Town `Selection-v4` Geometry Census

**Repository**: `https://github.com/erzhu419/Assumption-Agent`
**Active Branch**: `feat/hazard-contingency-v5` (branched off Turn-11 pinned `8a4a1c23f9db8218a64c396218a8dabc12526527`; `feat/hazard-contingency-carla` remains `100%` untouched at `8a4a1c23f`)
**Executable & Protocol Commits Since Turn 13 (`b3fbc12a8` / `624efc1ae`)**:
- `d0db1011afdf697648bb920236e0d42bd583ff59` — Option A / Turn-13 Stage 1: Bounded `V5.2-R8` (`enable_v52_certified_recovery`, `enable_v52_obligation_monitor`, Turn-13 P0-01 observation-age containment, Turn-13 P0-02 low-speed strong-brake rear envelope & per-continuation reveal switches)
- `7ff7abdd9` (from `tmp/optb-proto-v4` `188c9ff96`) — Option B / Stream C1: Prospective Protocol `v4` Core (`DirectEdgeEvidenceV4`, applied-gear 5-class divergence, canonical `reference_motion_from_final_row` & `C_completion`, Turn-12 P0-01 separated rescue sets, `overlay_v4.py`, `certification.py` v4 fail-closed gating; `OVERLAY_PROTOCOL_V3_DIGEST` bit-identical at `ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051`)
- `0d7abef3e` (from `tmp/optb-o2-frontier` `313a6c022`) — Option B / Stream C2: Exact `O2` Causal-Feasibility Frontier (`causal_frontier_o2.py`, `compute_o2_causal_frontier.py`, 161-action discrete bank + relaxation lower bound + strict livelock certificates + 84-row paired `N` ledger)
- `e2349dc82` (from `tmp/optb-selection-v4` `50dfa89e8`) — Option B / Stream D: Outcome-Blind `Selection-v4` (`selection_v4.py`, `census_selection_v4_offline.py`, pure-Python OpenDRIVE `.xodr` parser, 5-source 222-corridor exclusion proof, `0` rollouts)
- `ecf3dc706` — Tier-L Audit Closure (`P1-01` pre-read firewall hardening for `sealed_T`/`Track N`/`Bench2Drive 220`, `P1-02` `overlay_v4.py` full sealed `Selection-v4` geometry validation rejecting `dry_run=True` drafts, `P2-01` canonical SHA-256 + OpenDRIVE pins on `carla.Map` census receipt, `P2-02` `run_carla_dev12_matrix.py` CLI `v4` auto-detection & dispatch; `153` mandatory tests + `179` compat tests PASS)

**Evaluation Firewall (`100%` INTACT — ZERO ACCESS)**:
`replication_sealed`, `Unopened Confirmation-48`, sealed `T`, `cert-cohort-unopened/1` (`120` primaries + `11` reserves), Bench2Drive 220 outcomes, Track N, and Halos-366 remain **100% UNOPENED**. Retired `Selection-16` and `Fresh Selection-24` remain permanently retired (`eligible_for_promotion = false`, `eligible_for_reselection = false`). Both offline `Selection-v4` geometry censuses ran purely on static `.xodr` XMLs and design manifests with **`simulator_rollouts_executed = 0`** and **`borrowed_cert_reserves = 0`**.

---

## Executive Summary of Turn-13 Execution & Core Scientific Findings

Following your Turn-13 binding ruling (`ACCEPT_R7_SHARED_PROFILE`, `APPROVE_ONE_BOUNDED_R8_DEV_ITERATION`, `REQUIRE_CAUSAL_CLOCK_CONTAINMENT`, `REQUIRE_REAR_STRONG_BRAKE_COVERAGE`, `APPROVE_OWNED_VERIFIED_PROGRESS_RECOVERY`, `APPROVE_OBLIGATION_BASED_PATH_B`, `KEEP_EPS_N_0.050`, `CONDITIONAL_FULL_DEV_DISPATCH`, `HOLD_ALL_UNOPENED_COHORTS`, **NO automatic R9**), we executed Modified Route 1 strictly in sequence:

1. **Stage 0 (Offline Burden-Recoverability Screen + Path B Attribution Ablation — GREEN LIGHT)**:
   - On archived 84-root `DEV-Criticality-21` (`V5_full` `a7c6ba6`, sum = `4.25219`, `c_n = 0.050621` vs budget `4.20000` / `0.050000`), locked burden strictly prior to the earliest post-braking tick $t_i^*$ was `1.60119` (`0.019062`), and the strict two-regime stop-safe speed-ceiling suffix achieved `3.92039` (`0.046671`, `+0.33179` recoverable across 21 responsive `gear=1` roots, giving `R7_A`-adjusted `~0.048040 << 0.050000`).
   - Path B attribution proved `vy ∈ {1.5, 2.8, 3.2} m/s` had identical `1-tick+STOP` margins (`r4/N t=118`: `+0.05 m`, `t=119`: `-0.65 m`), while `vy = 1.5 m/s` produced the worst indefinite-hold margin (`-47.91 m` vs `-15.74 m`), confirming Turn-13 §8's diagnosis that `_executable_front_margins` indefinite-hold vetoes drove `R7_AB`'s `+0.045` burden tax.
2. **Stage 1 (`V5.2-R8` Implemented at `d0db1011a`)**:
   - Passed `check_freeze.py`, `Turn13_R8_Recourse_Check.py`, `23/23` R8 unit tests, `538/538` V5/V5.2 tests on both Python and strict C99 backends, `6/6` `_LEGACY` goldens, `4/4` pinned `R7` worker replays, P0-01 age containment (`714/714` ticks across `0, 0.15, 0.30 s` delays), and warmed strict C99 latency (`p95 = 19.72 ms, p99 = 20.39 ms, max = 20.47 ms` active recovery + dual followers; well below `35/45/50 ms`).
3. **Stage 2 (352-Episode 11-Arm Factorial Live CARLA Canary on `d0db1011a` — HARD STOP TRIGGERED, NO AUTOMATIC R9!)**:
   - All 352 episodes ran under `100%` strict `c99_lattice_v1:strict_fail_closed` (Slurm `23094_[2,12]` @ `node001`, `23095_[8,98]` @ `node004`).
   - While `V5_full` (`E=8/8, ER=4/8, c_n=0.11211, incH=0`) and `R7_A` (`E=8/8, ER=4/8, c_n=0.12057, incH=0`) reproduced cleanly, **`R8_full` FAILED Stage-2 safety & completion gates (`E=3/8, ER=2/8, incH=5, extH=6, lostV5=5`)** (`R8_AC`: `E=5/8, ER=2/8`; `R8_AB_star`: `E=3/8, ER=2/8`).
   - **Per Turn-13 §14, §15 & §19, we IMMEDIATELY STOPPED controller tuning (NO Stage-3/4 dispatch, NO automatic R9!)** and isolated all 4 exact defects (Section 1 below), including a **provable empty-road livelock** and an **`S2` `0.30 s` age-containment initiation collapse**.
4. **Stage 5 / Option B Completed Immediately Upon R8 Stop Criterion**:
   - **Exact `O2` Causal-Feasibility Frontier on Real 84-Root `DEV-Criticality-21`** (Section 2):
     - Under **`r7_a_honest_physics`**: ALL `84/84` roots are causally feasible (`livelock = 0`), relaxation lower bound is `L(81) = 0.006691` (`L(84) = 0.008688`), 30-cheapest `M_fail` roots in the 161-action bank cost only `0.036213` without ER (`0.038235` with ER; all 33 `M_fail` = `0.042087 / 0.045710`), and full conservative 84-root bank `U_bank = 0.065237` without ER (`0.093295` with ER, including `0.023150 / 0.047585` model-conservative charge on `20/51` `M_safe` roots without CARLA's `26.6 m/s²` low-speed ABS) -> **`decision_at_K81 = UNRESOLVED_RELAXATION_VS_BANK`** (`0.006691 <= 0.050 < 0.065237`), with `V5_full` honestly placed at `(K=81, c_n=0.050621, bank_le_controller=False)`.
     - Under **`r8_ab_strict_no_empty_road_negative`** (exact `d0db101` rule requiring a stationary vehicle beyond `x_far` for informative negative): **`livelock_roots_count = 63 / 84`** -> **`status = infeasible, max_bank_K = 0, decision_at_K81 = INFEASIBLE_AT_K81`**! Directly proves mathematically why `R8` dead-stopped at `v = 0.00 m/s` until timeout on `r4/N, r4/E, r5/N, r5/E, r64/E`!
     - Under **`r8_ab_ray_clearance`** (even granting ideal empty-road visibility-ray clearance!): `78 / 84` roots are feasible, while **EXACTLY `6 / 84` high-speed `S2` roots (`20, 21, 23, 92, 93, 95`) fail the persistent `0.30 s`-age-shifted `stop_before` reserve** (`max_bank_K = 0` under mandatory 84-root admissibility, `78/84 < 81` -> **`INFEASIBLE_AT_K81`**) — independently explaining `R8`'s live CARLA zero-activation crash on `r20/21`!
     - **84-Row Paired `N` Ledger** (Turn-12 §3.1): reconciles `V5_full - V4.2` to `abs_err = 3.3e-16` (`+0.562503` across exactly 3 roots `20, 23, 21` minus `-0.006769` across 3 roots `12, 13, 15` = `+0.555734 == 84 * (0.050621 - 0.044005)`).
   - **Prospective Protocol `v4` Core** (Section 3): All Turn-12 P0-01 & §4.1–§4.5 requirements implemented and verified (`1,901` tests & `2,459` subtests passed, `0` skipped, Python 3.8.20 worker compatibility verified, `OVERLAY_PROTOCOL_V3_DIGEST` bit-identical). Confirmed Turn-12 P0-01 on Stress (`|G_Stress,V4.2| <= 1`, `64/E` classified under `restored_emergency_safe_families` with exclusions `["m_already_safe_restoration_only", "parent_zero_contact_timeout"]`).
   - **Offline 12-Town `Selection-v4` Geometry Census (`simulator_rollouts_executed = 0`)** (Section 4):
     - Across ALL 12 CARLA 0.9.15 towns (`Town01..Town10HD, Town11, Town12, Town13, Town15`), excluding ALL 5 prior manifests (`222` unique corridors, `0` borrowed certification reserves, `>= 150 m` clearance, `>= 40 m` full-41-point-approach traffic-light clearance with `0 / 2,880` coordinate diffs vs `selection_v3`):
       - **Pure-Python single-road `.xodr` census**: **`15` independent families** (`Town11: 7, Town12: 2, Town13: 6`; all other 9 towns = `0`) -> **`STAGE_1B_15_FALLBACK`**.
       - **Offline linked-road `carla.Map` (`_v2_candidates`) census (`0` server, `0` rollouts)**: **`17` independent families** (`Town11: 7, Town12: 2, Town13: 8`) -> still `< 24` -> **proves geometrically that `Stage 1A (24)` is unachievable without borrowing reserves, while `Stage 1B (15 multi-town families across Town11+Town12+Town13, 5/stratum)` IS geometrically achievable today!** *(Also reconciles Turn-10's `town11_spare_corridor_census` `15` figure: `688` `Town11` candidates clear 222-corridor + official firewall, and full-41-point `>= 40 m` traffic-light enforcement filters those to `7` independent `Town11` families.)*

---

## 1. Stage-2 `V5.2-R8 (d0db1011a)` Live CARLA Canary Results & 4-Defect Post-Mortem

Receipt: `Hegel Machine/docs/hegel_contingency/turn14_receipts/t14_v52_r8_d0db101_stage2_canary_receipt.json` (`72,411` B, `sha256: 19747e776ce8c5a015f77b1c2ed573156ce5f862d0abe2051046e9253d5ee427`, `352/352` episodes, `352/352` `c99_lattice_v1:strict_fail_closed`).

### 1.1 Complete 11-Arm Factorial Canary Summary (`crit 4,5,20,21,28,29` + `stress 64,65`)

| Arm | `E` Safe | `E_R` Safe | `mean_c_n` (8 roots) | `mean_c_r` | `incH / extH / lostT1 / lostV5` | `N_to / E_to` | `N_rec / N_unres / E_unres` |
|---|---:|---:|---:|---:|---|---:|---|
| `B0` | 3/8 | 3/8 | `0.00000` | `0.00000` | `0 / 2 / 3 / 5` | `0 / 0` | `0 / 0 / 0` |
| `B0_emg` | 4/8 | 4/8 | `0.00000` | `0.00000` | `0 / 0 / 2 / 4` | `0 / 0` | `0 / 0 / 0` |
| `B5` | 2/8 | 3/8 | `0.10482` | `0.00919` | `3 / 4 / 3 / 6` | `0 / 0` | `0 / 0 / 0` |
| `empty_v3_T1` | 5/8 | 4/8 | `0.04546` | `0.00000` | `1 / 1 / 0 / 3` | `0 / 0` | `0 / 0 / 0` |
| `V4.2` | 6/8 | 4/8 | `0.06577` | `0.00000` | `1 / 1 / 0 / 2` | `0 / 1` | `0 / 0 / 0` |
| `V5_full` (`a7c6ba6`) | **8/8** | **4/8** | `0.11211` | `0.00000` | **`0 / 0 / 0 / 0`** | `0 / 0` | `0 / 0 / 0` |
| `R7_A` (`b3fbc12`) | **8/8** | **4/8** | `0.12057` | `0.00000` | **`0 / 0 / 0 / 0`** | `0 / 0` | `0 / 0 / 0` |
| `R7_AB` (`b3fbc12`) | **8/8** | **4/8** | `0.16560` | `0.00000` | **`0 / 0 / 0 / 0`** | `0 / 0` | `0 / 0 / 0` |
| `R8_AC` (`d0db101`) | 5/8 | 2/8 | `0.18753` | `0.00000` | `4 / 5 / 2 / 3` | `2 / 2` | `452 / 158 / 212` |
| `R8_AB_star` (`d0db101`) | 3/8 | 2/8 | `0.08166` | `0.00000` | `4 / 5 / 2 / 5` | `1 / 4` | `0 / 206 / 535` |
| **`R8_full` (`d0db101`)** | **3/8** | **2/8** | `0.11348` | `0.00000` | **`5 / 6 / 2 / 5`** | `2 / 4` | `68 / 180 / 535` |

### 1.2 Four Isolated Root Causes (Verified Tick-by-Tick From Live CARLA Traces)

1. **Defect 1 — Empty-Road Persistent-Obligation Zero-Speed Livelock (`r4/N`, `r4/E`, `r5/N`, `r5/E`, `r64/E`: `0` collisions, `timeout = True`)**:
   - **Positive scientific witness first**: On live CARLA `r4/N`, `R8_full`'s `CAPPED_RECOVERY` *did* activate and improve progress on ticks `t = 82..91, 94..95`, raising ego speed from `9.32 m/s` to `10.79 m/s` with verified positive suffix margins (`+0.42 .. +1.97 m`).
   - **Then the livelock struck**: Once `t >= guard_deadline_ns` (`5.45 s`, tick `110`), `CAPPED_RECOVERY`'s terminal backup braked to a full stop (`v = 0.00 m/s` at `occ = 4.0 m`, `+10.39 m` margin before the crossing face). From `t = 121..310`, the car remained permanently parked at `v = 0.00 m/s` with `brake = 1.00` (or `0.25` in `R8_AB_star` on `r4/E` even *after* the pedestrian crossed and vanished at `t = 147`!).
   - **Code & mathematical mechanism**: `_contained_advance` (`locus_arrival.py:348-379`) only retires `occlusion_cleared` when `box.s_far + _MAX_REACH_M < rear` (rear bumper past the crossing) OR `_informative_negative` observes a stationary vehicle *beyond* `x_far` (never present on an empty road!). Meanwhile, `_obligation_margins` (`contingency_arms.py:3447-3455`) locks commands to `brake = 1.00` once `obs.decision_ns >= guard_deadline_ns` and rejects any positive throttle via indefinite-hold (`margin_held_m = -12.81 m`). A car stopped `4 m` before an empty-road van cannot advance without violating `stop_before`, and cannot retire the obligation without advancing past the van — a **provable mathematical livelock** (confirmed independently across `63/84` `DEV-Crit` roots in `causal_frontier_o2.py`!).
2. **Defect 2 — `r21/E` & `r20/N` Zero-Activation Crash (`c = 14` on `r21/E`)**:
   - `R8` unconditionally disabled initial `allow_hidden_rolling` (`contingency_arms.py:2369`) AND applied `0.30 s` measurement-age containment (`4.86 m` closer van edge at `16.2 m/s`). On `r21/E`, while `R7_A` activated `dv5.5/y0/yield` at `t = 59` (`safe=True, col=0`), all three R8 arms degraded to `dv8/y0/yield` at `t=58..59` (`j_imm = 0.451 < j_base = 0.618`, waiting via `delayed_option_superior`) and then hit **`no_immediate_contract` from `t = 60..95`**, never intervening and colliding with the emerging vehicle at `t = 120` (`c = 14`).
3. **Defect 3 — `r28/E` Catastrophic Early Abort (`PHYSICAL_FALLBACK` at `t = 76` -> `c = 2, to = 1`)**:
   - At `t = 75`, `R8_full` was `COMMITTED cid=dv2/y0/early` with `margin_pulse_stop_m = +8.87 m`. At `t = 76`, weak-brake latching (`3.65 m/s²`) dropped `margin_pulse_stop_m` to `-3.24 m`, causing `_obligation_margins` to return `None` (`unresolved_conflict = True`), which set `physically_feasible = False`, triggered `PHYSICAL_FALLBACK` -> `RECOVERING` -> `BASE` (`mitigation = visible_safety, selected_mode = base, throttle = 0.51..0.95`), accelerating back to `13.78 m/s` straight into the pedestrian (`c = 2, to = 1`). *(This abort also explains `R8_AB_star`/`R8_full`'s illusory `c_n = 0.02511` on `r28/N, r29/N` — it dropped protection!)*
4. **Defect 4 — `r5/E_R` & `r29/E_R` Uncommitted `BASE` Rear-End Crash (`c = 37`, `c = 13`) Where `R7_A` Was `safe = True`**:
   - Up through `t = 131` on `r5/E_R`, `R8_full` and `R7_A` were bit-identical (`v = 4.29, br = 0.25`, `ob = BASE_UNCOMMITTED`). At `t = 132`, `R7_A`'s prefilter returned `pass` (`th = 1.00`, accelerating away safely), whereas `R8_full`'s `stored_solids` (`contingency_arms.py:3518`) bypassed the prefilter even in `BASE_UNCOMMITTED`, and with `strong_brake = True` kept selecting `yield1` (`br = 0.25`) down to `v = 0.00 m/s` at `t = 135..145`, getting rear-ended at `t = 150` (`a = +85.86 m/s²`, `37` collisions).

---

## 2. Exact `O2` Causal-Feasibility Frontier (`DEV-Criticality-21`, 84 Roots) & 84-Row Paired `N` Ledger

Full witness-backed receipt: `Hegel Machine/docs/hegel_contingency/turn14_receipts/t14_o2_causal_frontier_dev_crit_receipt.json` (`6,443,546` B, `sha256: 8606797e700f5246ca89d0da48200a27204c6e8adfdf2cef11798cbb4ef6d6bb`).
Compact summary receipt (attached): `Hegel Machine/docs/hegel_contingency/turn14_receipts/t14_o2_causal_frontier_summary.json` (`19,443` B, `sha256: 64b4f5772cdb429384734f1424dc47b60eef6771e771b7fbd98372975eafb8ea`).
84-row paired `N` ledger: `Hegel Machine/docs/hegel_contingency/turn14_receipts/t14_dev_crit_84row_paired_n_ledger.json` (`209,123` B, `sha256: 1447718a77e1b5585d134ccadff98d4f55a6bf5087b7c1fd56363c8c8df6d8a1`).

### 2.1 Exact Nested Curves Across $K \in \{79, 80, 81, 82, 83, 84\}$ (`161`-Action Causal Bank + Continuous Relaxation Lower Bound)

| Regime | Rear Constraint | `Feasible Roots` | `Livelock Roots` | `L(79)` | `L(81)` | `L(84)` | `U_bank(81)` | `U_bank(84)` | `Decision @ K=81` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`r7_a_honest_physics`** | `without_ER` | **84/84** | **0** | `0.005818` | **`0.006691`** | `0.008688` | `0.065237` (`achieved_K=84`) | `0.065237` | `UNRESOLVED_RELAXATION_VS_BANK` |
| **`r7_a_honest_physics`** | `with_ER` | **84/84** | **0** | `0.005818` | **`0.006691`** | `0.008688` | `0.093295` (`achieved_K=84`) | `0.093295` | `UNRESOLVED_RELAXATION_VS_BANK` |
| **`r8_ab_ray_clearance`** | `without_ER` / `with_ER` | **78/84** (`6` `S2` infeasible) | 0 | `0.005818` | `0.006691` | `0.008688` | `infeasible` | `infeasible` | **`INFEASIBLE_AT_K81`** |
| **`r8_ab_strict_no_empty_road_negative`** | `without_ER` / `with_ER` | **0/84** | **63/84** | `None` | `None` | `None` | `infeasible` | `infeasible` | **`INFEASIBLE_AT_K81` (model)** |

**Measured Closed-Loop `O3` Controllers (`U_controller`, `v5_dev_ablation_a7c6ba6/crit_v1`, 84 roots)**:
- `B0`: `K=34, ER=34, c_n=0.00000` (`H_M=17`)
- `B0_emg (M)`: `K=51, ER=43, c_n=0.00009`
- `empty_v3_T1`: `K=77, ER=43, c_n=0.03956` (`full_n=0.05207`, `0` col-free misses = `6`)
- `V4.2`: `K=79, ER=43, c_n=0.04401` (`full_n=0.06635`, `E_zero_col=82/84`)
- `V5_full (a7c6ba6)`: **`K=81, ER=44 (+1), E_zero_col=84/84, c_n=0.050621`** (`full_n=0.080490`, `bank_le_controller=False` transparently disclosed because `U_bank` enforces `6.0 m/s²` without CARLA's `26.6 m/s²` low-speed ABS spike!).

### 2.2 Key Structural Decomposition Inside the `O2` Frontier

1. **Why `U_bank = 0.065237` Exceeds `V5_full = 0.050621` Under `r7_a_honest_physics` (Honest Model-vs-Plant Attribution)**:
   - Because `causal_frontier_o2.py` enforces conservative `6.0 m/s²` low-speed braking (omitting CARLA's unmodeled `26.6 m/s²` low-speed ABS spike) AND `84/84` zero-collision admissibility, `20/51` `M_safe` roots fail `NO_INTERVENTION` in the conservative longitudinal model, adding `0.023150` (`without_ER`) / `0.047585` (`with_ER`) of precautionary bank cost on `M_safe` roots.
   - Isolating the **`33` actual `M_fail` roots** where `B0_emg` crashed in CARLA:
     - All `33/33` `M_fail` roots together cost only **`0.042087`** (`without_ER`) / **`0.045710`** (`with_ER`) — **BOTH strictly `< 0.050000`!**
     - The `30` cheapest `M_fail` roots (`K = 81`) cost only **`0.036213`** (`without_ER`) / **`0.038235`** (`with_ER`)!
     - `CAPPED_RECOVERY` strictly won the optimal bank action on `6/84` roots (`without_ER`).
   - Thus, Turn-12's heuristic `0.0677` is formally withdrawn as a physical causal floor (`L(81) = 0.006691`), and `0.050000` at `K >= 81` is **physically attainable** under `R7_A` physics (`M_fail`-only `0.0362..0.0457 < 0.050`), whereas `R8`'s strict persistent-obligation + `0.30 s` age-containment model is **provably infeasible at `K=81`** (`63/84` livelocks without ray clearance; `6/84` `S2` roots `20, 21, 23, 92, 93, 95` reserve-infeasible even *with* ideal empty-road ray clearance!).
2. **Exact 84-Row Paired `N` Ledger Reconciliation (`V5_full` vs `V4.2`, Turn-12 §3.1)**:
   - `sum(delta_legacy_burden) = +0.5557336172816970` vs `84 * (0.050621262900 - 0.044005386504) = +0.5557336172816973` (`abs_err = 3.3e-16`!).
   - **ONLY 6 of 84 roots changed legacy `N` burden between `V4.2` and `V5_full`**:
     - `3` positive-delta `S2 gear=0` roots (total `+0.562503`): `r20 (+0.20143, M_safe)`, `r23 (+0.19172, rescued vs V4.2/T1/M)`, `r21 (+0.16935, rescued vs V4.2/T1/M)`.
     - `3` negative-delta `S0 gear=1` roots (total `-0.006769`): `r12 (-0.00226)`, `r13 (-0.00226)`, `r15 (-0.00226)`.
   - Notice the sharp surgical implication: **`r20/N` alone (`+0.20143`, where `B0`, `M`, `T1`, and `V4.2` were ALL safe in `E`!) accounts for `3.86×` the entire `0.052164` budget overrun (`84 * 0.000621`), and `r20/21/23` are the ONLY 3 roots where `V5_full` spent more `N` burden than `V4.2`!**

---

## 3. Prospective Protocol `v4` Engineering Closure (Turn-12 P0-01 & §4.1–§4.5)

Implemented on `feat/hazard-contingency-v5` (`7ff7abdd9`, 9 whitelisted files, `check_freeze.py: PASS`, **`1,901` tests & `2,459` subtests passed, `0` skipped**, Python 3.8.20 worker compatibility smoke test PASS, `OVERLAY_PROTOCOL_V3_DIGEST` bit-identical at `ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051`; `OVERLAY_PROTOCOL_V4_DIGEST` published in `tree_promotion.py`).

- **Defect B Endpoint-Specific Coupling (`receipts.py`, `overlay_screen.py`, `run_carla_dev12_matrix.py`)**: Implemented immutable `DirectEdgeEvidenceV4` (`STRICT_CAUSAL`, `COMMON_PRIMARY_ONLY`, `UNRESOLVED`) enforcing all 9 `COMMON_PRIMARY_ONLY` criteria and all 6 prohibitions (`rescue_credit_allowed=False`, `retention_credit_allowed=False`, `exposure_verified=False`, never `no_divergence`), plus `_couple_v4` from raw clocked traces and populated `git_shas` in rollout summaries.
- **Applied-Gear 5-Class Divergence (`tree_telemetry.py`)**: Added `control_diverged_v4` and `classify_trace_divergence_v4` separating policy, physical applied, autonomous transmission (`gear`), observation, and post-contact numerical divergence (gear-only drift before policy divergence maps to `UNRESOLVED` and never credits intervention), preserving historical `control_diverged` for v3 parity.
- **Canonical `C_completion` & Paired Observed-Horizon Diagnostics (`tree_telemetry.py`)**: Added `reference_motion_from_final_row(row)` validating strict `bool` fields, `completed == (geometric_completed and follower_tracking_ok)`, `not (completed and timeout)`, duplicate-field agreement, and `paired_observed_horizon_burden_diagnostics(...)`.
- **Contact Censoring & Conservative Containment (`contact_adjudication.py`, `tree_promotion.py`, `certification.py`)**: Added `contact_censoring_metadata(...)`, `evaluate_inherited_harm_containment_v4` ($\overline{H}_{B0}(V) \subseteq \underline{H}_{B0}(M)$), and `certify_incremental_overlay_policy_v4` fail-closed uncertainty gating.
- **Turn-12 P0-01 Separated Rescue Sets (`tree_promotion.py`, `overlay_v4.py`)**: Implemented `classify_family_rescue_decomposition_v4` separating `parent_improvement_families`, `restored_emergency_safe_families`, and `verified_dual_reference_rescue_families` with exact exclusion reasons, plus signed `overlay_v4.py` supporting Stage 1A (`24`) and Stage 1B (`15`) with strict verdict precedence (`STOP_INVALID_PANEL > STOP_NO_WINNER > INCONCLUSIVE_PARENT_HEADROOM > PASSED_SELECTION_V4`).
- Verified directly on Stress (`turn14_receipts/t14_v4_p0_01_rescue_decomposition_check.json`, `sha256: 64c1d20a3d2b...`): `vs_V42` separates `parent_improvement_families = [family-8f562e5, family-aa42d7f]`, `restored_emergency_safe_families = [family-8f562e5]` (`stress:64/E` excluded with `["m_already_safe_restoration_only", "parent_zero_contact_timeout"]`), confirming `|G_Stress,V4.2| <= 1` and `|G_Stress,T1| <= 3`.

---

## 4. Offline 12-Town `Selection-v4` Geometry Census (`simulator_rollouts_executed = 0`)

Receipts:
- Pure-Python `.xodr`: `Hegel Machine/docs/hegel_contingency/turn14_receipts/t14_selection_v4_offline_geometry_census_receipt.json` (`36,747` B, `sha256: 26f6723c3171f1847a99707ebe0085a27091a38d496c47ae8668dded249ff689`)
- Offline `carla.Map` (`_v2_candidates`, zero server): `Hegel Machine/docs/hegel_contingency/turn14_receipts/t14_selection_v4_carla_map_offline_census_receipt.json` (`37,787` B, `sha256: 0f8672b990ac812e7880bdb261b3aa0101b527cfdc26a300fa81f9875639cb82`, canonical seal `ba3105a0a156...`)

Both censuses enforce ALL 5 historical exclusion manifests (`dev_manifest_v2` [29], `dev_criticality_v1` [36], `cert_cohort_n120_v1` [131 incl. all 11 reserves], `town11_noncert_bb67939` [2], retired `fresh_selection_v3` [24] = **`222` unique excluded corridors**, **`borrowed_cert_reserves = 0`**), official Bench2Drive XML firewall (`bench2drive220.xml` + `bench2drive_0.0.4_val.xml`, `>= 150 m`), `S2` 15-point upstream launch extension, and full 41-point `>= 40 m` OpenDRIVE traffic-light clearance (independently verified `0 / 2,880` coordinate diffs vs `selection_v3._xodr_inventory`!).

| Town | Pure-Python `.xodr` Windows | Pure-Python Independent Families | Offline `carla.Map` `_v2_candidates` | Offline `carla.Map` Independent Families | Primary Binding Filter |
|---|---:|---:|---:|---:|---|
| `Town01` | 118 | 0 | — | — | Official Bench2Drive firewall (`118/118`) |
| `Town02/03/04/05/07/10HD` | 0 | 0 | — | — | No `200 m` straight `S2` corridors |
| `Town06` | 440 | 0 | — | — | Official Bench2Drive firewall (`440/440`) |
| `Town15` | 83 | 0 | — | — | Official firewall (37) + shared road (32) + excl (14) |
| **`Town11`** | 17,919 | **7** | 21,546 | **7** | Shared road + firewall (`688` pass excl+fw -> `7` after 41-pt `40 m` light check) |
| **`Town12`** | 20,419 | **2** | 59,122 | **2** | Shared road + official firewall + 150 m excl |
| **`Town13`** | 29,832 | **6** | 60,617 | **8** | Shared road + official firewall + light check |
| **TOTAL (All 12 Towns)** | **68,811** | **15 (`STAGE_1B_15_FALLBACK`)** | **141,285** | **17 (`< 24` -> `STAGE_1B_15_FALLBACK`)** | **`0` borrowed cert reserves; `0` rollouts** |

**Geometric Conclusion**: A fresh 24-family `Stage 1A` screen is **geometrically unachievable** across all 12 CARLA 0.9.15 towns without borrowing sealed/certification reserves (`17` max linked-road / `15` single-road `< 24`). However, a **15-family MULTI-TOWN `Stage 1B` screen (`5` per stratum across `Town11 + Town12 + Town13`, `60` roots, `240` episodes/arm, `1,200` 5-arm cells)** IS geometrically ready with `0` borrowed reserves and full pure-Python `.xodr` replay provenance!

---

## 5. Turn-14 Concrete Decision Requests (`Q1–Q4`, Strictly in English)

Please review the committed code, Turn-14 receipts, and this dossier, and issue binding rulings on **Q1–Q4** (with **≥ 2 concrete paths** where applicable):

1. **Q1 — Controller Path After R8 Hard Stop & `O2` Frontier Proof (Choose One Concrete Path)**:
   - **Path 1 (Targeted Surgical R8-Repair Under `R7_A` / Ray-Clearance Information Model — ONE Bounded DEV-Crit Verification)**: Now that both live CARLA traces and the independent `O2` frontier have proven the exact 4 defects of `d0db101` (specifically: (i) empty-road `stop_before` livelock affects `63/84` roots without ray clearance; (ii) stacking unreduced `0.30 s` age containment + `allow_hidden_rolling=False` makes `6/84` `S2` roots `20, 21, 23, 92, 93, 95` infeasible even with ray clearance; (iii) `UNRESOLVED -> PHYSICAL_FALLBACK` aborts `dv2` on `r28/E`; (iv) `stored_solids` bypasses prefilter in `BASE_UNCOMMITTED` on `r5/E_R`), should we authorize **ONE tightly scoped surgical repair** combining `R7_A` honest physics (`E=8/8, incH=0` on canary) + owned `CAPPED_RECOVERY` (with explicit non-livelock release / ray-clearance retirement instead of indefinite zero-speed lock) + keeping `r20/21/23` within `<= 0.050000` (remember `O2` proved `M_fail`-only 30-root bank burden is `0.036213` without ER / `0.038235` with ER, and `V5_full` only needs `-0.000621` = `-0.052` summed across 84 roots!)?
   - **Path 2 (Freeze `R7_A` / `V5_full` + Elevate the `O2` Causal-Feasibility & Empty-Road Livelock Boundary as Core Scientific Result)**: Stop controller tuning permanently, qualify `R7_A` (`b3fbc12`, honest two-regime braking) on the full 5-arm DEV qualification panel (including `B5` & `v4` receipts), and frame the paper around the **exact three-regime causal frontier** (`r7_a_honest_physics` vs `r8_ab_ray_clearance` vs `r8_ab_strict_no_empty_road_negative` livelock theorem) alongside `Stage 1B` prospective evaluation?
   - *(Or propose a third concrete alternative if neither Path 1 nor Path 2 is optimal.)*
2. **Q2 — `O2` Frontier & Paper Theorem Framing**: Does our witness-backed `causal_frontier_o2.py` receipt (`L(K) / U_bank(K) / U_controller(K)` across `K=79..84`, `63/84` empty-road livelock theorem, `6/84` `S2` `0.30 s`-age reserve infeasibility, exact `1e-16` 84-row paired `N` ledger) satisfy Turn-12 P0-02 and Turn-13 §17, or should we additionally add a CARLA-calibrated low-speed ABS branch (`20.4–26.7 m/s²` below `6 m/s`) into `causal_frontier_o2.py` to close the `M_safe` conservative-model gap (`U_bank` `0.0652 -> ~0.042`)?
3. **Q3 — Prospective Protocol `v4` Acceptance**: Confirm whether our implemented Protocol `v4` (`DirectEdgeEvidenceV4`, applied-gear 5-class divergence, canonical `reference_motion_from_final_row`, Turn-12 P0-01 separated rescue sets, `overlay_v4.py`, `certification.py` v4) is accepted as ready for the next prospective registration (pending a fresh 5-arm DEV qualification panel containing `B5` and populated `git_shas`).
4. **Q4 — Prospective `Stage 1B` Multi-Town 15-Family Design (`Town11: 7 + Town12: 2 + Town13: 6` [`.xodr`] vs `15` Selected From `17` [`carla.Map`])**: Given the geometric impossibility of `Stage 1A (24)` across all 12 CARLA towns (`17` max linked-road / `15` single-road `< 24`), approve **Multi-Town `Stage 1B (15 families = 5/stratum)`** as the prospective engineering screen (still **HOLD** on any rollout until DEV qualification + prospective lock sign-off!), and specify whether you prefer the **100% pure-Python `.xodr` 15-family manifest** (`Town11: 7, Town12: 2, Town13: 6`, zero CARLA dependency for replay) or **15 families drawn from the 17 offline `carla.Map` families** (`Town11 + Town12 + Town13`).
