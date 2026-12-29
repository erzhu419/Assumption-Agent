# Turn 14 Plan-Fidelity & Integrity Audit (`feat/hazard-contingency-v5`, `b3fbc12a8..ecf3dc706`)

**Audit Date**: 2026-12-29
**Repository**: `https://github.com/erzhu419/Assumption-Agent`
**Branch**: `feat/hazard-contingency-v5` (frozen executable & protocol `HEAD = ecf3dc706`; Turn-11 branch `feat/hazard-contingency-carla` untouched at `8a4a1c23f`)
**Tier-L Independent Auditor**: Clean-session `read-only` Codex `gpt-6.3-astra @ ultra` -> **`TIER_L_AUDIT_PASS (P0=0)`**, followed by surgical closure of all `2` P1 + `2` P2 findings at `ecf3dc706` (`P0=0, P1=0, P2=0`).

---

## 1. Turn-13 Binding Ruling Fidelity Matrix (`EXACT` / `MODIFIED_OR_COMPROMISED` / `DROPPED_OR_DEFERRED`)

| Turn-13 Ruling Item | Status | Concrete Evidence & Honesty Notes |
|---|---|---|
| Stage 0: Archived 84-root `DEV-Crit` locked-vs-recoverable screen + Path B attribution | **`EXACT`** | Completed on HPC (`v5_dev_ablation_a7c6ba6/crit_v1` & `v52_dev_b3fbc12`): locked burden `1.60119` (`0.019062`), stop-safe ceiling `3.92039` (`0.046671`), Path B proved `vy=1.5` dominates indefinite-hold veto (`-47.91 m`). |
| Stage 1: ONE bounded `V5.2-R8` commit (`enable_v52_certified_recovery`, `enable_v52_obligation_monitor`, P0-01 age containment, P0-02 rear strong-brake) | **`EXACT`** | Committed & pushed at `d0db1011a`. Passed `check_freeze.py`, `Turn13_R8_Recourse_Check.py`, `23/23` R8 tests, `538/538` V5/V5.2 tests, `714/714` age-containment ticks, strict C99 `p95=19.72 ms / p99=20.39 ms / max=20.47 ms`. |
| Stage 2: 4-shard matched live CARLA canary (`352` episodes, 11 arms, `100%` strict C99) | **`EXACT`** | Completed (`Slurm 23094_[2,12], 23095_[8,98]`, `352/352` `c99_lattice_v1:strict_fail_closed`). `R8_full` FAILED safety/completion (`E=3/8, ER=2/8, incH=5, extH=6, lostV5=5`). |
| Stage 2 Hard Stop Rule (NO automatic R9, NO Stage-3/4 dispatch upon failure) | **`EXACT`** | Strictly obeyed! Zero Stage-3/4 shards submitted; zero R9 patches attempted; pivoted immediately to Option B (`O2` frontier + `v4` protocol + offline `Selection-v4` census). |
| Stage 5 / Option B: Exact `O2` causal-feasibility frontier (`L(K) <= C_N*(K) <= U_bank(K) <= U_controller(K)` for `K=79..84` under `R7_A` & `R8 A+B`) + 84-row paired `N` ledger | **`EXACT`** | Implemented at `0d7abef3e` (+ `P1-01` hardened at `ecf3dc706`), executed on real 84-root `DEV-Crit` archive (`v5_dev_ablation_a7c6ba6/crit_v1`). All `170/170` feasible points satisfy `L(K) <= U_bank(K)`; ledger reconciles to `3.33e-16`; `r8_ab_strict` proves `63/84` empty-road livelocks; `r8_ab_ray` proves `6/84` S2 roots (`20,21,23,92,93,95`) reserve-infeasible. **Honest disclosure**: `r7_a` conservative `6.0 m/s²` model omits CARLA's `26.6 m/s²` ABS spike, so `U_bank = 0.065237 > V5_full = 0.050621` (`bank_le_controller = False`, reported transparently rather than coerced). |
| Turn-12 Q3 & P0-01: Prospective Protocol `v4` Core (`DirectEdgeEvidenceV4`, gear 5-class divergence, canonical `C_completion`, separated rescue sets, `overlay_v4.py`, `certification.py` v4) | **`EXACT`** | Implemented at `7ff7abdd9` (+ `P1-02`/`P2-02` hardened at `ecf3dc706`). `OVERLAY_PROTOCOL_V3_DIGEST` bit-identical (`ffb7421f3d4f...`). `1,901` tests & `2,459` subtests passed (`0` skipped), Python 3.8.20 worker smoke PASS. Stress `64/E` verified in `restored_emergency_safe_families` (`|G_Stress,V4.2| <= 1`). |
| Turn-12 Q4: Outcome-Blind 12-Town `Selection-v4` Geometry Census (`Stage 1A 24` vs `Stage 1B 15`) | **`EXACT`** | Implemented at `e2349dc82` (+ `P2-01` sealed at `ecf3dc706`). Ran both pure-Python `.xodr` (`15` families: `Town11:7, Town12:2, Town13:6`) and offline `carla.Map` (`17` families: `Town11:7, Town12:2, Town13:8`), `0` rollouts, `0` borrowed cert reserves, `222` excluded corridors verified. Proves `Stage 1A (24)` geometrically infeasible and `Stage 1B (15 multi-town)` feasible. |
| Stage 3 (`DEV-Crit` R8 census) & Stage 4 (102-shard R8 qualification) | **`DROPPED_OR_DEFERRED`** | Intentionally skipped per Turn-13 §14/§15/§19 stop rule after `R8_full` failed Stage-2 canary. |
| Fresh 5-arm DEV qualification panel containing `B5` + populated `git_shas` for next registration | **`DROPPED_OR_DEFERRED`** | Deferred pending Turn-14 Q1 ruling on whether the next candidate is a surgical `R8`-fix under `R7_A`/ray-clearance or frozen `R7_A`/`V5_full`. |

---

## 2. Mechanism Activation & Raw Trace Evidence

- **`R8_full` live CARLA `CAPPED_RECOVERY` activation proof (not dead code!)**:
  - Raw live trace `crit_v1/r4/N/R8_full` (`Slurm 23094_2`, `d0db1011a`): `recovery_applied = True` on `34` ticks (`t = 82..91`, `t = 94..117`), raising ego speed from `9.32 m/s` (`t=87`) to `10.79 m/s` (`t=95`) with positive `margin_certified_suffix_m` (`+0.42 .. +1.97 m`), before `guard_deadline_ns` (`5.45 s`) triggered terminal braking to `v = 0.00 m/s` at `occ = 4.0 m` (`t = 121..310`, `margin_held_m = -12.81 m`, `margin_pulse_stop_m = +10.39 m`, empty-road livelock timeout).
  - Aggregate live activations across 8 canary `N` roots: `R8_AC = 452`, `R8_full = 68` (`R8_AB_star = 0` as expected with recovery disabled).
- **Full-Baseline Dominance Check (`DEV-Crit` `O3` + Stage-2 Canary)**:
  - `R8_full` does **NOT** beat `V5_full` or `R7_A` on Stage-2 Canary (`3/8` vs `8/8`) — explicitly rejected as a candidate (`HARD_STOP_STAGE2_FAILED_NO_AUTOMATIC_R9`); ZERO promotion requested.
  - On archived `DEV-Crit` (84 roots), `V5_full` (`81/84`, `84/84` 0-col, `ER=44/84`, `c_n=0.050621`) strictly dominates `B0 (34)`, `B0_emg (51)`, `T1 (77)`, and `V4.2 (79)` on safety, with its `+0.000621` `c_n` overrun fully accounted for by `r20/21/23`.

---

## 3. Tier-L Read-Only Codex Audit & Closure Log

- **Initial Independent Tier-L Audit (`read-only` Codex `gpt-6.3-astra @ ultra` on `e2349dc82`)**:
  - Verdict: **`TIER_L_AUDIT_PASS (P0=0)`** (`P0=0, P1=2, P2=2`).
  - Independently replayed all `510` `O2` frontier curve points (`170/170` feasible satisfy `L(K) <= U_bank(K)`), reconciled 84-row ledger (`3.33e-16`), verified `29+36+131+2+24 = 222` exclusions, `0` borrowed reserves, `0` rollouts, `352/352` canary episodes, and `OVERLAY_PROTOCOL_V3_DIGEST` bit-identity.
- **Closure Commit (`ecf3dc706`, Codex `gpt-6.3-astra @ ultra`)**:
  - **`P1-01` CLOSED**: Hardened `compute_o2_causal_frontier.py` pre-read `FORBIDDEN` regex & metadata checks to reject `sealed_T`, `Track N`, `Bench2Drive 220`, `Halos`, and regime `"T"` prior to reading; added regression tests.
  - **`P1-02` CLOSED**: Hardened `overlay_v4.py` registration construction & validation to reject `dry_run=True` drafts and incomplete manifests via full `selection_v4.verify_selection_v4_manifest` enforcement; added regression tests.
  - **`P2-01` CLOSED**: Added `opendrive_sha256_by_town`, `official_xml_sha256`, `excluded_manifests`, and canonical `sha256` seal (`ba3105a0a156...`, file SHA-256 `0f8672b990ac...`) to `t14_selection_v4_carla_map_offline_census_receipt.json` with zero change to counts (`17` families) or corridor UIDs.
  - **`P2-02` CLOSED**: Wired `"v4"` CLI choices, auto-detection, preflight, coupling, and aggregation into `run_carla_dev12_matrix.py`; added regression tests.
  - Re-verified `check_freeze.py: PASS`, `153` mandatory tests (`219` subtests) + `179` compat tests (`864` subtests) PASS, `OVERLAY_PROTOCOL_V3_DIGEST` unchanged (`ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051`).

---

## 4. Complete Turn-14 Committed Receipt Inventory (SHA-256)

All 7 files under `Hegel Machine/docs/hegel_contingency/turn14_receipts/`:
1. `t14_v52_r8_d0db101_stage2_canary_receipt.json` (`72,411` B) — `sha256: 19747e776ce8c5a015f77b1c2ed573156ce5f862d0abe2051046e9253d5ee427`
2. `t14_o2_causal_frontier_summary.json` (`19,443` B) — `sha256: 64b4f5772cdb429384734f1424dc47b60eef6771e771b7fbd98372975eafb8ea`
3. `t14_o2_causal_frontier_dev_crit_receipt.json` (`6,443,546` B) — `sha256: 8606797e700f5246ca89d0da48200a27204c6e8adfdf2cef11798cbb4ef6d6bb`
4. `t14_dev_crit_84row_paired_n_ledger.json` (`209,123` B) — `sha256: 1447718a77e1b5585d134ccadff98d4f55a6bf5087b7c1fd56363c8c8df6d8a1`
5. `t14_v4_p0_01_rescue_decomposition_check.json` (`7,301` B) — `sha256: 64c1d20a3d2bfba2c52edb2898ab5f0bb8b4eb8e897fab89f5ed1ac2f99a1b53`
6. `t14_selection_v4_offline_geometry_census_receipt.json` (`36,747` B) — `sha256: 26f6723c3171f1847a99707ebe0085a27091a38d496c47ae8668dded249ff689`
7. `t14_selection_v4_carla_map_offline_census_receipt.json` (`37,787` B) — `sha256: 0f8672b990ac812e7880bdb261b3aa0101b527cfdc26a300fa81f9875639cb82`

**Evaluation Firewall Declaration**: `replication_sealed`, `Unopened Confirmation-48`, sealed `T`, `cert-cohort-unopened/1`, Bench2Drive 220 outcomes, Track N, and Halos-366 remain **100% UNOPENED**.
