# Turn 13 Stage-2 Architectural Escalation Dossier — `V5.2-R7` (`b3fbc12a8`) Live CARLA Canary Results & the Path A / Path B / Path C vs. `c_n <= 0.050` Trade-Off

**Date**: 2026-12-29  
**Repository**: `https://github.com/erzhu419/Assumption-Agent`  
**Active Branch**: `feat/hazard-contingency-v5` (frozen Turn-11 branch `feat/hazard-contingency-carla` remains `100%` untouched at `8a4a1c23f9db8218a64c396218a8dabc12526527`; Turn-12 frozen comparator `V5-11c` remains at `a7c6ba678401ce7281c5eb985a811c9f35a2db5b`)  
**Frozen `V5.2-R7` Executable Commit**: `b3fbc12a88e9c1990a1e396cd4207c56b7a77a2a`  
**Native C99 Backend Seal**: `2686d011ea8ee441b7e34a1430400fe7566b24c387aefe4d2a28e8e2b8bc1e08` (`c99_lattice_v1`, `strict_fail_closed`, `0` bytes modified in `native/lattice_kernel.c`, `_native_kernel.py`, or any frozen file; `check_freeze.py`: **PASS**)  
**Evaluation Firewall**: **`100%` INTACT (ZERO ACCESS)** — `replication_sealed`, `Unopened Confirmation-48`, sealed `T`, `cert-cohort-unopened/1`, all `15` spare `Town11` families, Bench2Drive 220, Track N, and Halos-366 remain `100%` unopened. Retired `Selection-16` and `Fresh Selection-24` remain permanently retired (`eligible_for_promotion = false`).

---

## 1. Executive Summary — Why We Triggered a Stage-2 Architectural Escalation Instead of Blindly Launching 102 Shards

Following your Turn-12 ruling (`APPROVE_ONE_BOUNDED_V5.2_DEV_ITERATION`, `KEEP_EPS_N_0.050`, `HOLD_ALL_UNOPENED_COHORTS`), we built and iterated `V5.2` (`R1..R7`, strictly opt-in behind `enable_v52_shared_profile`, `enable_v52_arrival_window`, and `enable_v52_early_handback`, modifying only the 7 contingency files) and validated `R5`, `R6`, and `R7` in **live CARLA 0.9.15** on an 8-root hard DEV canary (`288` episodes per round across `crit_v1` roots `4, 5, 20, 21, 28, 29` and `stress_v1` roots `64, 65`, `100%` strict C99).

**What `V5.2-R7` (`b3fbc12a8`) already proved & closed**:
1. **Analytical-vs-executable consistency is 100% closed**: Turn-12's `1.583505 m` quintic/trapezoid discrepancy is reduced to **`< 1e-14 m`**; Turn-12's `36 m` false-safe fixture is rejected at **`36.81743421052632 m`** with `0.0 m` forward/backward error.
2. **All `761/761` Python reference AND `761/761` strict C99 tests PASS** (`699` subtests, `6/6` `_LEGACY` goldens bit-identical, `check_freeze.py` PASS).
3. **Real-time latency is 3x below `50 ms`**: Warmed strict C99 `V5.2_full` hits **`p50 = 15.451 ms`, `p99 = 17.468 ms`, `max = 17.682 ms`** (Path C release `p99 = 9.693 ms`, 2-follower `23.487 ms`).
4. **Live CARLA safety & rear-burden are `100%` GREEN across all three `V5.2` arms**: `V5.2_A`, `V5.2_AB`, and `V5.2_full` ALL achieve **`E = 8/8`**, **`E_R = 4/8`** (exact parity with `V5_full`), **`c_r = 0.00000`**, and **0 deadlocks**.
5. **Path A (`V5.2_A`) brings 8-root `mean_c_n` down to `0.12060`** vs `V5_full = 0.11214` (actually **beating** `V5_full` on `r20/N` [`0.20208 < 0.20262`] and `r21/N` [`0.15329 < 0.17054`], matching `r4/N, r5/N` identically [`0.10167`], and only `+0.025` / `+0.018` higher on `r28/29/64/65` because `V5_full` silently assumed optimistic `6.0 m/s²` braking on `gear=0` `dv2 -> dv6.5` whereas `V5.2_A` enforces honest `3.65 m/s²` + conservative `6.0 m/s -> 6.0 m/s²` low-speed tail!).

**Why we STOPPED before burning 102 shards (~600 CPU-h) and escalated to you**:
Our live CARLA `R5 -> R6 -> R7` ablation exposed **three coupled mathematical/architectural contradictions** among Turn-12's simultaneous requirements:
1. **Path A's honest `3.65 m/s²` on `gear=0` `S1` roots (`r28/29/31, r76/77/79`) inherently adds `~+0.024` `c_n` per root over `V5_full`'s optimistic `6.0 m/s²` shortcut**, projecting `DEV-Criticality-21 c_n(V5.2_A) ≈ 0.0520 > 0.050000` (compared to `V5_full = 0.050621`).
2. **Path B (`enable_v52_arrival_window`) adds a massive `+0.04504` (`+37.3%`) `c_n` tax over Path A (`0.16564` vs `0.12060`)** because enforcing `forbid_hidden_pass_before=True` on `3.2 m/s` persistent hidden sweeps through `SHARED_MONITOR` and `phase=BASE` forces emergency `b=1.00` braking while driving right past the van (`vg = 3.7 m -> 0.0 m`) on every benign twin — even on plain `gear=1` roots (`r4/N: 0.10167 -> 0.11810`, `r5/N: 0.10167 -> 0.12437`) and `gear=0` `phase=BASE` (`r28/N: 0.08520 -> 0.14714`, `r64/N: 0.11783 -> 0.18724`)!
3. **Path C (`V52-04` binary `BASE th=1.0` early handback) fired `0` times on ALL 8 live canary roots under BOTH `V5.2_full (A+B+C)` AND `V5.2_AC (A+C without B)`**, because any causally verified release back to unconstrained `BASE` (`th = 1.0 -> 13.7 m/s`, `19.7 m` stopping distance) mathematically violates reveal-time STOP clearance whenever `vg < 13.2 m`!

Rather than blindly micro-patching in circles or relaxing safety silently, we request a decisive architectural ruling on **E1–E3** below.

---

## 2. Empirical CARLA PhysX `gear=0` Physics Findings & `R5 -> R6 -> R7` Live Canary Evidence

### 2.1 Empirically Measured CARLA `gear=0` Braking Regimes (`Town12` & `Town13`)
Live tick measurements across `crit_v1 r20/E, r28/E` (`Town12`) and `stress_v1 r64/E` (`Town13`) established two universal PhysX `gear=0` properties:
1. **Two-Regime Low-Speed Transition (Turn-12 §2.2 A2)**:
   - High speed (`v > 6.1 m/s`): effective braking is `~3.69 m/s²` (conservatively modeled as `3.65 m/s²`, floor `3.2 m/s²`).
   - Low speed (`v <= 6.0 m/s`): braking jumps to **`20.44–26.68 m/s²`** (`r20/E`: `8.25 -> 26.55 -> 26.68`; `r28/E`: `20.44`; `r64/E`: `11.92 -> 26.68`).
   - Modeling a conservative two-regime STOP tail (`V52_LOW_SPEED_BRAKE_THRESHOLD_MPS = 6.0`, `b_lo = 6.0 m/s²` — `3.4x–4.4x` more conservative than CARLA's `20.4–26.7 m/s²`) recovers `+1.931507 m` of phantom stopping distance at `v = 10 m/s` (`13.6986 -> 11.7671 m`) while keeping single-regime analytical fixtures (including Turn-12's `36 m` counterexample) strictly unchanged.
2. **10 Hz Alternating Acceleration Oscillation Under Sustained `gear=0` Braking**:
   - At 20 Hz, CARLA PhysX outputs alternating deceleration ticks (`r28/N`: `-5.16, -2.65, -5.48, -2.20, -5.85`; `r64/N`: `-4.18, -2.47, -5.58`, true 2-tick average `~3.85 m/s²`). In `R6`, single-tick `-dv_dt / brake` spiked `_measured_brake_decel` to `3.20` for 1 tick (`5.51 -> 3.20 -> 4.53`), destroying certified `dv8` trajectories. `R7` fixed this cleanly with a `<= 4`-tick (`0.20 s`) causal sustained-brake average (`-sum(dv) / sum(dt * brake)`).

### 2.2 Complete Live CARLA 8-Root Canary Table (`R5 -> R6 -> R7`, `288` Episodes Each, Strict C99 `2686d011...`)

All runs used the identical 4 DEV shards (`crit_v1` shards `2` [`r4,5`], `8` [`r20,21`], `12` [`r28,29`]; `stress_v1` shard `98` [`r64,65`]) and the official fixed-horizon `c_n` / `c_r` formula (`compute_legacy_profile_burden(..., horizon_ticks=87)` against native `B0`, `H = (prehistory_ticks + 87) * 0.05`).

| Arm / Commit | `E` | `E_R` | `mean c_r` | `r4/N` (`g=1`) | `r5/N` (`g=1`) | `r20/N` (`g=0`) | `r21/N` (`g=0`) | `r28/N` (`g=0`) | `r29/N` (`g=0`) | `r64/N` (`g=0`) | `r65/N` (`g=0`) | **8-Root Mean `c_n`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` | 3/8 | 3/8 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `B0_emg` (`M`) | 4/8 | 4/8 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `V4.2` | 6/8 | 4/8 | 0.00000 | 0.10167 | 0.10167 | 0.00119 | 0.00119 | 0.05822 | 0.06165 | 0.09994 | 0.10084 | 0.06580 |
| **`V5_full` (`a7c6ba6`)** | **8/8** | **4/8** | **0.00000** | **0.10167** | **0.10167** | **0.20262** | **0.17054** | **0.05822** | **0.06165** | **0.09994** | **0.10084** | **0.11214** |
| `V5.2_A` (`R5 a0ac50f`) | 7/8 (`64/E`) | 4/8 | 0.00000 | 0.10155 | 0.10167 | 0.12919 | 0.12919 | 0.153 | — | — | — | 0.11783 |
| `V5.2_A` (`R6 b767c63`) | 8/8 | 4/8 | 0.00000 | 0.10155 | 0.10167 | 0.20251 | 0.15374 | 0.14343 | 0.09724 | 0.20107 | 0.15447 | 0.14446 |
| `V5.2_AB/full` (`R6`) | 8/8 | 4/8 | 0.00000 | 0.17636 | 0.14012 | 0.20739 | 0.20739 | 0.15130 | 0.15388 | 0.20582 | 0.20402 | 0.18078 |
| **`V5.2_A` (`R7 b3fbc12`)** | **8/8** | **4/8** | **0.00000** | **0.10167** | **0.10167** | **0.20208** | **0.15329** | **0.08520** | **0.08520** | **0.11783** | **0.11783** | **0.12060** |
| **`V5.2_AB` (`R7 b3fbc12`)** | **8/8** | **4/8** | **0.00000** | **0.11810** | **0.12437** | **0.20695** | **0.20695** | **0.14714** | **0.14714** | **0.18724** | **0.18724** | **0.16564** |
| **`V5.2_full` (`R7 b3fbc12`)** | **8/8** | **4/8** | **0.00000** | **0.11810** | **0.12437** | **0.20695** | **0.20695** | **0.14714** | **0.14714** | **0.18724** | **0.18724** | **0.16564** |

Key observations from `R7 (b3fbc12)`:
- **`V5.2_A` (`R7`) selected the exact least-burden contracts on every root**:
  - `r4, r5`: `dv2/y0/early -> dv3/y0.15/full` (`c_n = 0.10167`, identical to `V5_full`).
  - `r20, r21`: `dv5.5/y0/yield -> dv8/y0.15/yield` (**strictly lower `c_n` than `V5_full`**: `0.20208 vs 0.20262`, `0.15329 vs 0.17054`).
  - `r28, r29`: `dv2/y0/early -> dv6.5/y-0.15/yield` (identical contract sequence to `V5_full`; `c_n` cut from `0.14343 -> 0.08520`!).
  - `r64, r65`: `dv2/y0/early -> dv6.5/y0.15/yield` (identical contract sequence to `V5_full`; `c_n` cut from `0.20107 -> 0.11783`!).
- **All 9 `S0` `gear=0` roots in `DEV-Criticality-21` (`r24,25,27,48,49,51,84,85,87`) remain `100% SAME` as `V5_full`**.

### 2.3 Where `DEV-Criticality-21`'s `c_n = 0.050621` Actually Lives (Full 84-Root `V5_full` Audit)
From the full 84-root `DEV-Criticality-21` `V5_full` ledger (`sum = 4.25219`, `mean = 0.050621`, `gap to 0.050000 = 0.05219` = `1.23%`):
- **3 `S2` `gear=0` roots** (`r20=0.20262, r23=0.19291, r21=0.17054`): account for `100%` of the `+0.5625` increase over `V4.2` (`0.044005`).
- **21 `gear=1` standard-grid roots** (`r4,5,7` [`0.1016`], `r88,89,91` [`0.0997`], `r40,41,43` [`0.082–0.094`], `r64,65,67` [`0.0925`], `r68,69,71` [`0.0913`], `r56,57,59` [`0.0892`], `r32,33,35` [`0.0870`]): collectively spend **`~1.95`** of the `4.25` total `c_n` sum! On every one of these roots (e.g., `r4/N`), ego finishes braking by `t=93` (`v=8.99 m/s, vg=15.5 m`) and then sits **throttling sluggishly (`th = 0.10..0.66` vs `BASE th = 1.00`) for `25` ticks (`t=93..118`)** down to `vg = 3.70 m` (`def = 11.96 m`).

---

## 3. Exact Tick-by-Tick Proof of the Three Mathematical/Architectural Contradictions

### Contradiction 1 — Path A's Honest `3.65 m/s²` vs. `V5_full`'s `6.0 m/s²` Shortcut on `gear=0` `S1` (`r28/N, r29/N, r64/N, r65/N`)
On `crit_v1 r28/N` (`gear=0`, `dv2/y0/early -> dv6.5/y-0.15/yield`):
- **`V5_full` (`c_n = 0.05822`)**: Because `_owned_front_stop_decel` returned `None` (`6.0 m/s²`) for any preparation starting with `dv <= 3.0`, `V5_full` evaluated `dv6.5` under `6.0 m/s²`, entered mild `BOUNDED_DECEL (b=0.63 -> 0.49)` at `t=102..105`, and exited to `BASE (th=1.00)` at `t=106` (`v=10.12 m/s, vg=2.88 m`).
- **`V5.2_A` (`c_n = 0.08520`, `+0.02698`)**: Under honest `3.65 m/s²` (`+ 6.0 m/s²` below `6.0 m/s`), `dv6.5` already decelerates ego faster to `v=9.31 m/s` by `t=102` (`vg=5.90 m`), then triggers `SHARED_MONITOR (b=1.00)` on `t=102, 104, 106` before exiting cleanly to `BASE (th=1.00)` at `t=107` (`v=8.37 m/s, vg=3.58 m`).
- That `+0.025` delta on `r28/29/31` and `r76/77/79` (6 `gear=0` `S1` roots) is the **direct physical cost of closing Turn-12's §2.1/§2.2 A1 mixed-physics loophole**, which is **larger** than the `-0.017` savings on `r21/N`.

### Contradiction 2 — Path B's `+0.045` `c_n` Tax from Persistent `3.2 m/s` Hidden Sweeps in `SHARED_MONITOR` & `phase=BASE`
Inspecting `contingency_arms.py:4178-4215` on `R7` live CARLA traces:
- **`crit_v1 r4/N` (`gear=1`, `V5.2_A = 0.10167` vs `V5.2_AB = 0.11810`)**:
  - At `t=119` (`v=8.79 m/s, vg=3.70 m`), `dv3/y0.15/full` ends (`th=0.64 -> PHYSICAL_FALLBACK`). `V5.2_A` hands directly to `BASE (th=1.00)`.
  - `V5.2_AB` passes `include_hidden=True` into `_shared_predictive_monitor` with `3.2 m/s` `hidden_sweeps`, which immediately overrides `t=119` to **`mon=emergency (b=1.00)`**, forcing a braking recovery ramp (`t=120: b=0.62, t=121: b=0.25`) past the van!
- **`crit_v1 r28/N` (`gear=0`, `V5.2_A = 0.08520` vs `V5.2_AB = 0.14714`, `+72.7%`!)**:
  - At `t=107` (`v=8.37 m/s, vg=3.58 m`), `V5.2_A` is in `phase=BASE (th=1.00)` and stays `BASE` all the way past the van (`t=107..116`).
  - `V5.2_AB` is ALSO in `phase=BASE` at `t=107`, yet `reserve_required` (`contingency_arms.py:4178-4181`) keeps `include_hidden=True` with `forbid_hidden_pass_before=True` on `3.2 m/s` sweeps EVEN IN `phase=BASE` while `features["occluder"]` is visible! Consequently, `V5.2_AB` hammers **`mon=emergency (b=1.00)` on ticks `108, 109, 110, 112, 113, 114, 116` (`vg=3.14 m -> 0.00 m`)**, braking down to `v=7.21 m/s` right alongside the parked van!
- **Fundamental geometric reason**: With `forbid_hidden_pass_before=True` (`lattice.py:1871`: `clearance = faces[0] - departure`), once ego is within `< 10 m` of a `3.2 m/s` hidden crossing (entering ego's lane in `0.31 s`), stopping before `faces[0]` is physically impossible — so any post-ownership or `phase=BASE` hidden monitor with `forbid_hidden_pass_before=True` is forced to slam `b=1.00` all the way past `vg = 0.00 m` on every benign van pass.

### Contradiction 3 — Why Binary `BASE (th=1.0)` Early Handback (Path C, `V52-04`) Fired `0` Times on Real CARLA Approaches
In `R7`, we implemented Turn-12 §3.2's exact causal early handback (`_preview_early_handback` + `_release_switches` + `_release_stop` in `contingency_arms.py:828, 3047`), which verified:
1. Owned braking is complete (`owned_command.brake == 0, throttle > 0`),
2. Recovery ramp -> `BASE (th=1.0, capped at speed_limit)` through worst-case sightline reveal `t_reveal` + `sigma + rho`, followed by emergency STOP at `gain` (with two-regime low-speed tail), clears visible tracks, hidden crossings, rear followers, lane, and side.

On synthetic benign fixtures (`v=10 m/s`), this cut 87-tick `c_n` by `-45.7%` (`0.1349 -> 0.0733`).  
**On real CARLA `crit_v1 r4/N` (`t=90..125`), `_preview_early_handback` fired `0` times under BOTH `V5.2_full (A+B+C)` AND `V5.2_AC (A+C without B)`!**
- **Exact mathematical reason**: On `r4/N`, `v_cruise = 13.7 m/s` (`gear=1, b=6.0 m/s²`), so `BASE` (`th=1.0 -> 13.7 m/s`) has stopping distance `0.30*13.7 + 13.7^2/12 = 19.75 m`. The crossing is at `vg + 6.5 m`. Therefore, for EVERY tick with `vg < 13.25 m` (`t=98..119`), handing back to unconstrained `BASE (th=1.0)` cannot certify a reveal-time STOP before the hidden crossing — while for `t < 98` (`vg = 15.5 -> 13.3 m`), `BASE` accelerating at `+3.0 m/s²` up to `t_reveal + 0.30 s` ALSO reaches `~13.5 m/s` and fails the STOP margin!
- **Takeaway**: Because `BASE` is an aggressive full-throttle PID (`th = 1.0`) back to `13.7–16.2 m/s`, **binary handback (`prep` vs. unconstrained `BASE`) has an EMPTY causally-safe early-release window while approaching an occluder!**

---

## 4. Constructive Stage-2 Architectural Escalation Questions (`E1–E3` — Please Propose Breakthrough Solutions, Strictly in English)

Our goal is to **break through** this exact trade-off with zero shortcuts, zero firewall violations, and zero safety regressions (`E >= 81/84`, `84/84` zero-col, `Stress >= 67/72`, `ER` parity, `c_r <= 0.050`, `incH=0, extH=0, lostT1=0`). Please give explicit rulings and concrete mechanisms on **E1–E3**:

1. **`E1` (Path C Redesign — Causally Verified Safe-Speed-Ceiling Recovery vs. Binary `BASE` Handback)**:
   - On the 21 `gear=1` roots (`r4,5,7, 88..91, 40..43, 64..71, 56..59, 32..35`) that account for `~1.95` of `DEV-Crit`'s `4.25` `c_n` sum, binary handback to unconstrained `BASE (th=1.0 -> 13.7 m/s)` cannot certify reveal-time STOP clearance — YET the owned contract (`dv3/y0.15/full`, holding `v ≈ 8.5–9.0 m/s` from `t=93..118`) is **`2–3 m/s` slower than the actual causally-safe STOP speed `v_safe(vg)`**!
   - **Proposed Breakthrough Mechanism (E1a — Speed-Capped Safe Recourse Release)**: Instead of binary `prep (8.5 m/s)` vs `BASE (13.7 m/s)`, once the owned braking phase is complete (`owned_command.brake == 0`), allow the controller to track **`min(v_base, v_safe_stop(vg))`** — the maximum speed (or capped throttle `th <= th_safe`) whose 1-tick command + `t_reveal + sigma + rho` emergency STOP still passes visible, hidden, rear, lane, and side certificates! On `r4/N` at `vg=15 -> 8 m`, `v_safe_stop` smoothly tracks `12.0 -> 10.0 m/s` instead of sitting at `8.5 m/s` (`+2.0–3.0 m/s` higher benign speed -> `~3–5 m` less deficit per root across `21` roots = **`~0.4–0.6` total `c_n` recovery, 8x–12x more than the `0.052` needed!**), while on `r4/E` the emergency STOP at reveal remains `100%` certified!
   - Do you approve **E1a** (and what exact causal/rear/monotonicity invariants must it satisfy so it does not create a new `16/E` slowdown-coincidence trap or rear-follower violation), OR do you recommend an alternative breakthrough mechanism **E1b**?

2. **`E2` (Path B Scope — Disconnected-Trap Initiation/Revision Admissibility ONLY vs. Post-Pass / `phase=BASE` `SHARED_MONITOR`)**:
   - Our `R7` live canary proved that Path B's `+0.045` (`+37%`) `c_n` tax comes almost entirely from keeping `forbid_hidden_pass_before=True` + `3.2 m/s` hidden sweeps active in `_shared_predictive_monitor` during **unowned `phase=BASE` and post-ownership van-pass ticks (`vg = 3.7 m -> 0.0 m`)**, AFTER `V5.2_A` already achieved `8/8 E` and `4/8 E_R`!
   - Should we scope Path B (`enable_v52_arrival_window`) cleanly to **(i) persistent solid-occluder memory (against dropout) AND (ii) initiation & revision admissibility (rejecting disconnected slowdown-coincidence traps per Turn-12 §2.3 B2/B3)**, while removing its post-pass / `phase=BASE` `SHARED_MONITOR` `forbid_hidden_pass_before` brake lock — OR should we keep `3.2 m/s` sweeps in `SHARED_MONITOR` only when `emergency (b=1.0)` can actually still stop before `faces[0]` (and never when `vg <= 4 m` past the point of no return)?

3. **`E3` (Execution Ordering — `V5.2-R8` First vs. Option B `O2` Causal Frontier `K -> C_N*(K)` First)**:
   - Given that **`V5.2_A` (`b3fbc12a8`) already closes Turn-12's `1.58 m` profile bug cleanly (`8/8 E, 4/8 E_R, 0.000 c_r, p99 = 17.47 ms`)**, which sequence gives the highest scientific return right now:
     - **Route 1 (`V5.2-R8` -> Full 102-Shard DEV Qualification -> Option B)**: Implement your approved **E1 + E2** in ONE final surgical `V5.2-R8` commit, verify on the 4-shard canary (`E=8/8, c_n < V5_full`), then run the full 102-shard DEV qualification (`DEV-Crit`, `Discover-48`, `Stress`), followed by Option B (`v4` protocol + `O2` frontier + offline outcome-blind `Selection-v4` census); OR
     - **Route 2 (`O2` Causal Frontier First -> Then Decide `V5.2-R8` vs. Budget)**: First implement Option B's exact `O2` causal-feasibility frontier `K -> C_N*(K)` (Turn-12 §3.3) under honest Path A (`3.65 / 6.0` two-regime) and Path A+B (`3.2 m/s`) physics on `DEV-Criticality-21` to certify the true mathematical lower bound `C_N^LB(81)` BEFORE doing another controller iteration?
