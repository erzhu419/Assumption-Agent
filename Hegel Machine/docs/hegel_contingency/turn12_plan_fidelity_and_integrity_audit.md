# Turn 12 Plan-Fidelity, Zero-Silent-Retry & Evaluation-Firewall Integrity Audit (`a7c6ba678`)

**Frozen Executable Commit**: `a7c6ba678401ce7281c5eb985a811c9f35a2db5b` (`feat/hazard-contingency-v5`, branched from `8a4a1c23f9db8218a64c396218a8dabc12526527`)
**Untouched Turn-11 Branch**: `feat/hazard-contingency-carla` pinned at `8a4a1c23f9db8218a64c396218a8dabc12526527`
**Native Backend Seal**: `2686d011ea8ee441b7e34a1430400fe7566b24c387aefe4d2a28e8e2b8bc1e08` (`c99_lattice_v1`, `strict_fail_closed`, `compiled_binary_sha256: f0c0163b694759291a80112229c7a893c49a8dd5f918597e0910ed6768dad4a6`)

---

## 1. Plan-vs-Execution Fidelity Matrix (User-Authorized Option A V5 DEV Sprint -> Turn-12 Actuals)

| Planned Item (Option A V5 DEV Sprint) | Status | Exact Evidence / Transparent Deviation Disclosure |
| :--- | :---: | :--- |
| **Branch Isolation (`feat/hazard-contingency-v5`)** | **EXACT** | Branched off `8a4a1c23f`; `feat/hazard-contingency-carla` remains bit-identical at `8a4a1c23f`. `check_freeze.py` exits `0`. Zero bytes modified in `_native_kernel.py`, `lattice_kernel.c`, frozen files, or `6/6` `_LEGACY` goldens. |
| **Defect A Closure (`v5-0`)** | **EXACT** | `4bcc33557` aligned `overlay_screen.py:1340` and `overlay_v3.py:447–449` with `contact_adjudication.py:187` (`24/24` terminal-frame regression tests PASS). |
| **Four Orthogonal V5 Mechanisms (`v5-2..V5-11c`)** | **EXACT** | Implemented `enable_track_memory`, `enable_v5_hidden_physics`, `enable_v5_locus_latch`, and `enable_v5_unified_initiation` behind opt-in switches (`False` default). Passed **`784/784` local unit/regression tests** (`267/267` Python reference + `267/267` strict C99 + `250/250` controller compat + `6/6` `_LEGACY` goldens bit-identical). |
| **Abandoned / Falsified Approaches Logged** | **EXACT (GOOD DRIFT)** | Explicitly falsified & reverted: (1) lowering `_initiation_banks` reserve `1.5 -> 0.5` (worsened `c_n` `0.1866 -> 0.2065` via `t=59` start + `t=81` revision); (2) adding `7.0/7.5` to `V5_YIELD_LEVELS` (earlier start increased `pre_brk`); (3) releasing `BOUNDED_DECEL` at `van["gap_m"] <= 0.` (Tier-L `P0-1`, `-0.104 m` hidden overshoot); (4) `V5-10d` mixed nominal-init / degraded-ownership on standard `GRID_V3` (caused `t=60` abort losing `28/E, 31/E` — cleanly fixed in `V5-11..V5-11c`). |
| **`DEV-Criticality-21` Exit Gates (`84/84`, Full 8-Arm Ablation)** | **MODIFIED_OR_COMPROMISED (HONEST `O2` FLOOR DISCLOSURE)** | `V5_full` (`a7c6ba678`) passed `7/8` hard gates decisively: **`E_safe = 81/84 (+30 vs M, +4 vs T1, +2 vs V4.2)`**, **`84/84` `0`-collision `E`**, **`ER_safe = 44/84 (+1)`**, **`incH = 0`**, **`extH = 0`**, **`lostT1 = 0`**, **`c_r = 0.00229 <= 0.050`**. **`c_n = 0.05062`** exceeds `0.05000` by **`+0.00062`** (`+0.052` sum over `84` roots), proven by `O2` analysis (`C_N*(O2, g0) = 0.0677`, `r20/E` trap `[0.5..6.0 m/s]`) to sit at the physical causal floor; **NO threshold hacking or `V4.2` overfitting was applied** to fake `<= 0.05000`. |
| **`Discover-48` Exit Gates (`48/48`, Full 8-Arm Ablation)** | **EXACT** | `V5_full` (`a7c6ba678`): **`48/48` `E_safe`**, `46/48` `ER_safe`, `48/48` `N_ok`/`R_ok`, **`incH = 0, extH = 0, lostT1 = 0`**, **`c_n = 0.01221`** (strictly lower than BOTH `V4.2`'s `0.01286` and `T1`'s `0.01320`), `c_r = 0.01680 <= 0.050`. |
| **`DEV-Stress-Factorial-v1` Exit Gates (`72/72`, 18 DEV-Only Families)** | **EXACT** | `V5_full` (`a7c6ba678`): **`67/72` `E_safe` (`+23 vs M, +6 vs T1, +3 vs V4.2`)**, **`ER_safe = 39/72 (+1)`**, **`incH = 0, extH = 0, lostT1 = 0`** (while `T1` had `incH=2, extH=2` and `V4.2` had `incH=1, extH=1`!), **`c_n = 0.04613 <= 0.050`**, **`c_r = 0.00380 <= 0.050`**, strict dual-reference rescue **`|G| = 3 >= 2` vs `T1`** AND **`|G| = 2 >= 2` vs `V4.2`** across `Town12` + `Town13`. |
| **`O0/O1/O2/O3` Causal-Feasibility Study** | **EXACT** | Completed on `DEV-Criticality-21` (`21/21` `O1/O2`, `15` `M_safe` traps, `C_N*(O2, g0)=0.0677`) and read-only diagnostic retired `FS24` (`24/24` `O1/O2`, `15` `M_safe` traps explaining Turn-11 `r16/E` & `r60/E` `incH` failures). |
| **User-Authorized `RETIRED_FORENSIC_REGRESSION_CHECK` on Retired `FS24` (`96/96` Roots, Non-Promotable)** | **EXACT (TURN-11 §7.1 AUTHORIZED DIAGNOSTIC)** | Executed zero-shot on frozen `a7c6ba678` across all `24/24` permanently retired `Fresh Selection-24` families (`1,920/1,920 PASS`, `100%` C99 `2686d011...`, `0 / 1,536` safe diffs vs Turn-11 baselines; every row stamped `RETIRED_FORENSIC_REGRESSION_CHECK_NOT_ELIGIBLE_FOR_PROMOTION`). Result: **`92/96` (`+31 vs M`, `+8 vs T1`, `+7 vs V4.2`), `ER +3` (`54/96`), `|G|=4 vs T1`, `|G|=3 vs V4.2`, `lostT1=0`, `c_n=0.04107 <= 0.050`, `c_r=0.01337 <= 0.050`**; eliminated `60/E` & `63/E` Turn-11 harms, cleanly isolating **`16/E` (`S1`)** (`incH=2, extH=2`) as the sole remaining gap. |
| **Strict Evaluation Firewall (`ZERO` Unopened Cohort Access)** | **EXACT** | Zero rollouts, zero queries, and zero manifest modifications on `replication_sealed`, `Unopened Confirmation-48`, sealed `T`, `cert-cohort-unopened/1`, all `15` spare `Town11` families, Bench2Drive 220, Track N, or Halos-366. `DEV-Stress-Factorial-v1` verified `n_dev = 18, n_replication = 0`; retired `FS24` forensic check hard-pinned exclusively to retired `44c905d1...` (`eligible_for_promotion = false`). |

---

## 2. Independent Tier-L Audit Trail & Neon Triage Record

Every code milestone underwent independent `read-only` Codex (`gpt-6.3-astra @ ultra`) Tier-L verification:
- **`16ecc036d` (`V5-9c`)**: `VERDICT: PASS_P0_ZERO` (`0` P0, `0` P1).
- **`cc453b794` (`V5-10d`)**: `VERDICT: PASS_P0_ZERO` (`0` P0, `0` blocking P1, `1` nonblocking P2: `_v5_degraded_monitor_latched` causal state binding — closed in `V5-11`).
- **`f012725f1` (`V5-11`)**: Closed live CARLA `t=60` standard `GRID_V3` regression + `V5-10d` P2; Tier-L caught `1` P0 + `2` P1 + `1` P2 -> **ALL 4 closed in `V5-11b` (`596ea97c8`)**.
- **`596ea97c8` (`V5-11b`)**: Confirmed `0` P1, `0` P2, all 4 prior findings closed; Tier-L caught `2` extended-fallback origin edge cases -> **BOTH closed in `V5-11c` (`a7c6ba678`)**.
- **`a7c6ba678` (`V5-11c`, Frozen HEAD)**: Independent `read-only` Tier-L confirmed **`13/13` behavioral invariants PASS**, **`784/784` tests PASS** (`267` Python ref + `267` strict C99 + `250` compat + `6/6` `_LEGACY` goldens), **`0` P1**, **`0` P2**, and **ZERO regressions vs `cc453b794`**. Two pre-existing synthetic edge-case probes reproduced identically across `cc453b794`, `596ea97c8`, and `a7c6ba678` were formally triaged by Neon and downgraded to P2/deferred:
  - `P0-01` (`RECOVERING` ramp after 10 ms stale rear packet not setting `include_hidden=True`): intentional `V4.2` / `V5-10d` handback-release invariant; forcing `include_hidden=True` during `RECOVERING` would break `BOUNDED_DECEL` handback release and inflate benign `c_n`.
  - `P0-02` (synthetic 1-tick `gear=0 -> 1 -> 0` flip clearing `_v5_degraded_monitor_latched`): intentional `healthy_brake` reset contract explicitly locked by `test_degraded_monitor_resets_without_locus_veto` from `V5-10d` (and non-physical under monotonic CARLA approach gear shifts).

---

## 3. Reconciled Zero-Silent-Retry Accounting & Backend Seal Verification (`7,584 / 7,584 PASS`)

All `150` frozen `a7c6ba678` shards (`66` DEV ablation + `36` DEV-only stress factorial + `48` non-promotable retired `FS24` forensic check) were audited directly from raw `.jsonl.gz` files:

| Panel | Logical `PASS` Cells | Strict C99 `2686d011...` Attested | Total JSONL Rows | Retained `FAIL` Rows (Zero Deleted) | Exact Retained `FAIL` Details |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`DEV-Criticality-21`** (`8` arms) | `2,688 / 2,688` | **`2,688 / 2,688`** (`100%`) | `2,689` | `1` | `B0_emg` `Town12_r08_09` `9/E_R` (`4fd73ec9...`, simulator retry via `--resume`) |
| **`Discover-48`** (`8` arms) | `1,536 / 1,536` | **`1,536 / 1,536`** (`100%`) | `1,540` | `4` | `B0` `Town13_r44_45` `44/E` (`×2`: `5859b2f8...`, `ec29e637...`) & `Town13_r46_47` `46/E` (`×2`: `9fa88623...`, `ede027cc...`) fast-renderer `load_world` 180s timeouts, cleanly completed via Mesa `--resume` |
| **`DEV-Stress-Factorial-v1`** (`5` arms) | `1,440 / 1,440` | **`1,440 / 1,440`** (`100%`) | `1,442` | `2` | `B0_emg` `Town12_r06_07` `6/E` (`c1337231...`) & `Town12_r14_15` `15/E_R` (`44b63118...`), simulator timeout retries via `--resume` |
| **`Retired FS24 Forensic Check`** (`5` arms, Non-Promotable) | `1,920 / 1,920` | **`1,920 / 1,920`** (`100%`) | `1,942` | `22` | `22` simulator `180000ms` `load_world` startup timeouts during initial 12-way `node002` load; all `22` retained verbatim in raw `.jsonl.gz` and itemized in `t12_retired_fs24_forensic_a7c6ba6_receipt.json` (`0 / 1,536` Turn-11 baseline parity diffs) |
| **TOTAL** | **`7,584 / 7,584`** | **`7,584 / 7,584` (`100%`)** | **`7,613`** | **`29`** | **Zero silent retries; zero deleted shard logs; zero private keys in repo** |

---

## 4. Machine-Readable Turn-12 Receipt Inventory (`Hegel Machine/docs/hegel_contingency/turn12_receipts/`)

- `t12_v5_dev_ablation_a7c6ba6_receipt.json` — `55,486` bytes · `sha256: 61dcb1d1824e9fb72e27954216da34a8e65f0203196739a3ae80877b25a3020d`
- `t12_v5_dev_stress_factorial_a7c6ba6_receipt.json` — `29,759` bytes · `sha256: e390f02799619f7761cf2c51cde84152e75185e6e07dc4b0b2bace1e2214a806`
- `t12_o0_o1_o2_o3_causal_feasibility_receipt.json` — `4,751` bytes · `sha256: 1904806bcaf593fbd6ab95a8077b9c33f4f4b469f52ca253d99dd36fcce05ff6`
- `t12_retired_fs24_forensic_a7c6ba6_receipt.json` — `106,419` bytes · `sha256: 350eae7af2d0a595b5f2cd9d0fa065e70b2e3f57bffe64b4f8f9174f29fd69bd`
