# Turn 18.5 — Pre-Implementation Empirical Diagnostics (`T18-01`, `T18-03`, `T18-04`, `T18-06`), `V4.2` Complete Edge Audit, and Binding Ruling Request (`V5_full` Post-Followup `f > c + 40` Exposure Contract vs. §6.3 Stop Rule) + Parallel Bench2Drive-220 Open-Source Roster Confirmation

- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hazard-contingency-v5`
- **Locked Executable Commit (UNCHANGED — ZERO code edits since Turn 18)**: `f563f90f2381aecd8f9d24aaf744f96b8545fd98` (`f563f90f2`)
- **Turn-18 Committed Receipts Commit (UNCHANGED)**: `ea841ec446cbdbc28353c739d55cf6d6d1020eae` (`ea841ec44`)
- **Turn-18 Official Script Verification**: `Turn18_Receipt_Audit.py` executed verbatim against `ea841ec44` — **PASSED 100%** (all 3 Ed25519 signatures, auxiliary SHA-256 digests, `4,896` PASS cells, `151` retained discards, `448` identity witnesses, `0` censored cells, and exact Clopper-Pearson UCBs reproduced).
- **Strict Firewall & Freeze**: **100% INTACT.** Zero edits to frozen controller files, `overlay_v4.py`, `run_carla_dev12_matrix.py`, historical receipts, or sealed cohorts; zero unopened Stage 1B / Replication / Confirmation / Certification / official `bench2drive220.xml` rollouts executed.

---

## Executive Summary: Why We Stopped Before Coding `T18-05`

Following Turn 18 §4.2 and §6.2 ("Begin with offline reconstruction and shadow replay"), we executed **all four zero-waste read-only diagnostics (`T18-01`, `T18-03`, `T18-04`, `T18-06`)** on HPC `node002` BEFORE modifying any code or launching any CARLA reacquisition:

1. **`T18-01` (Live HPC CARLA 0.9.15 Angular-Velocity Unit Fixture) — 100% CONFIRMED `deg/s`**:
   - Artifact: `turn18_5_diagnostics/t18_01_angvel_unit_fixture.json`.
   - Over `26` turning ticks (`dt = 0.05 s`) on our exact HPC CARLA `0.9.15` binary (`node002`):
     - `median(snap_av_z / d(yaw_deg)/dt) = 0.995878` (`≈ 1.00`)
     - `median(snap_av_z / d(yaw_rad)/dt) = 57.059613` (`≈ 180 / π = 57.2958`)
     - `live_vs_snap_max_abs_diff = 0.0`
   - Thus `CRIT 90/N,R`'s raw `angular_velocity.x` delta of `0.05434863` is **`0.05435 deg/s = 0.0009486 rad/s`** (**52.7× inside `0.05 rad/s`**).
   - Furthermore, bidirectional offline shadow replay of frozen `B0` vs `B5` on `CRIT 90/N` and `CRIT 90/R` confirms **`0` command differences across all `157` ticks (`on_M: 0`, `on_V: 0`)** (`B5` was simply omitted from `_REUSE_REFERENCE = {"B0_emg": "B0", "HEGEL_TREE": "B0_emg"}` at `run_carla_dev12_matrix.py:3065`).
   - **Result**: `T18-01 + T18-02` cleanly closes `CRIT 90/N,R` (`unres: 2 -> 0`) with zero global tolerance widening.

2. **`T18-06` (Aborted Startup-Cap Archive Reconciliation: 55 Earlier PASS Rows + 19 Discards) — 100% CLEAN**:
   - Artifact: `turn18_5_diagnostics/t18_diag_report.json` (`t18_06_reconciliation`).
   - **`crit_v1/Town12_r10_11_job24225_5`** (`42` earlier PASS + `9` discards) and **`discover48/Town12_r26_27_job24226_49`** (`13` earlier PASS + `10` discards):
     - All `19` archived discards have **`0` decisions, `0` collisions, `0` scene contacts, `any_discard_exposure = False`**.
     - Reconciling all `55` earlier PASS rows against the final signed shard rows yields:
       - **`safe_changed = 0`**
       - **`collisions_changed = 0`**
       - **`scene_contacts_changed = 0`**
       - **`completed_changed = 0`**
       - **`timeout_changed = 0`**
       - **`ticks_changed = 0`**
       - Only `3` rows (`B0 11/E_R`, `B5 11/E`, `B0 26/N`) showed float-level `u_selected` differences (`first_u_diff_tick = 117, 118, 0`) with zero change in safety, contacts, completion, or ticks. All 55 original-vs-final `attempt_uid` pairs are published in `t18_diag_report.json`.

3. **CRITICAL FINDING — `T18-03 / T18-04` Offline Bidirectional Shadow Replay Proves Genuine Post-Followup (`f > c + 40`) Command Divergence on ALL THREE `post_contact_numerical_divergence` Episodes**:
   - Artifact: `turn18_5_diagnostics/t18_diag_report.json` (`t18_03_04_shadow_replay`).
   - Replaying the frozen `B0_emg` and `V5_full` worker processes deterministically from reset (with applied-command feedback) across BOTH recorded tapes (`h^M` and `h^V`) proves why `_try_shared_prefix_reuse()` ALREADY returned `None` during the `f563f90f2` run:

| Episode | Primary Contact `c` | Registered Followup End `c + 40` | All Contact Roles & First Ticks (`B0_emg` / `V5`) | Recorded PhysX Drift Tick | Shadow Replay on `h^M` (`first_diff`, `n_diffs`) | Shadow Replay on `h^V` (`first_diff`, `n_diffs`) | Exact Mechanism at First Diff (`B0_emg` vs `V5_full`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`CRIT 4/E_R`** (`fam d89de061`) | `124` (`pedestrian`) | **`164`** | `ped@124`, `rear@150`, `ext@154` (**all `<= 154`**) | `153` (`rec_u=154`) | **`t = 166 > 164`** (`9` diffs: `166, 200..207`) | **`t = 166 > 164`** (`10` diffs: `166..167, 199..206`) | `trigger_activate=False`, `u_base=u_prop=throttle 1.0`; `V5_full` `stored_solids` (`enable_track_memory=True`) triggers `visible_emergency` (`front_margin=-0.086 m` -> `brake=1.0`), `B0_emg` passes `throttle=1.0` |
| **`STRESS 4/E_R`** (`fam d89de061`) | `124` (`pedestrian`) | **`164`** | `ped@124`, `rear@150`, `ext@154` (**all `<= 154`**) | `153` (`rec_u=155`) | **`t = 167 > 164`** (`9` diffs: `167, 205..212`) | `t = 164` (`1` diff, post-drift state) | Identical mechanism: `trigger_activate=False`, `V5_full` `stored_solids` holds `brake=1.0` (`front_margin=-0.294 m`) vs `B0_emg` `throttle=1.0` |
| **`CRIT 71/E_R`** (`fam f4bd27be`) | `116` (`cross`) | **`156`** | `cross@116`, `rear@142`, `ext@186` | `119` (`rec_u=121`) | **`t = 175 > 156`** (`1` diff: `175`) | **`t = 173 > 156`** (`2` diffs: `173, 174`) | Identical mechanism: `trigger_activate=False`, `V5_full` `stored_solids` holds `brake=1.0` (`front_margin=-0.0016 m`) vs `B0_emg` `throttle=1.0` |
| *(Ref)* `STRESS 56/E` (`fam 8fc33634`) | `115` (`pedestrian`) | `155` | `ped@115` | none | `t = 114` (`<= c`) (`2` diffs: `114, 115`) | `t = 114` (`2` diffs) | Same `stored_solids` mechanism (`front_margin=-2.90 m`), genuinely inside impact interval (`f = c = 115`) |
| *(Ref)* `STRESS 59/E, E_R` (`fam 8fc33634`) | `114` (`cross`) | `154` | `cross@114` (`+ rear@149`) | none | `t = 128` (`<= 154`) (`1` diff: `128`) | `t = 128` (`1` diff) | Same `stored_solids` mechanism (`front_margin=-0.028 m`), genuinely inside `[c, c+40]` |

   - **Exact Code Provenance**: In `contingency_arms.py:3527` (`_shared_predictive_monitor`), `stored_solids = self._r8_enabled and bool(self._arrival_state.solids)` keeps the predictive emergency monitor active (`prefilter_triggered=True, override_applied=True`) for 1–2 ticks after a struck obstacle momentarily leaves visible tracks. Both `B0_emg` and `V4.2` lack `enable_track_memory=True` (`tree_promotion.py:1383`), so `V4.2` and `empty_v3_T1` already received full-horizon `shared_prefix_execution=True` on all 6 episodes above, whereas `V5_full` genuinely applies `brake=1.0` instead of `throttle=1.0` after the primary impact.
   - **Consequence Under Unchanged `v4/4` `exposure_verified` Semantics**: Even after implementing `T18-05` common-state execution (which eliminates the `t=153` and `t=119` PhysX drift completely and keeps `B0_emg` and `V5_full` bit-for-bit identical through `t=165` on `CRIT 4/E_R`, `t=166` on `STRESS 4/E_R`, and `t=174` on `CRIT 71/E_R`), under current `v4/4` any `f >= c` divergence still sets `COMMON_PRIMARY_ONLY` -> `exposure_verified = False`. Thus frozen `V5_full` would remain at `2/21` (`0.2706 > 0.25`) on Criticality and `2/18` (`0.3103 > 0.25`) on Stress, directly triggering Turn 18 §6.3's stop condition.

4. **Complete Offline `_couple_v4` & Harm Audit of `V4.2` Across All 816 DEV Keys (Honest Full Disclosure)**:
   - Artifact: `turn18_5_diagnostics/v42_exact_edge_audit.json`.
   - Before suggesting `V4.2` as an alternative candidate, we ran exact `_couple_v4` and `extract_harm_atoms` across all 102 shards (`816` keys):
     - **`V4.2` exposure failures**: **`0/21` (`UCB95 = 0.1329`)**, **`0/12` (`0.2209`)**, **`0/18` (`0.1533`)** — `100% STRICT_CAUSAL` on `emergency_to_candidate` and `parent_to_candidate` across all `816` keys; passes original `Pass_50` (`c_n = 0.0440 / 0.0129 / 0.0407 <= 0.050`); `LostT1 = 0`.
     - **HOWEVER — Honest Negative Finding on `V4.2`**: On **`dev_stress 64/E/exogenous`**, `B0` and `B0_emg` are `safe=True (completed=True, ticks=157, events=0)`, **`V5_full` is `safe=True (completed=True, ticks=196, events=0)`**, whereas **`V4.2` suffers a zero-contact timeout (`safe=False, completed=False, timeout=True, ticks=310, events=0`)**, incurring **`1` incremental harm atom (`safe_loss`) and `1` extra-native harm atom (`safe_loss`)**! (And `V4.2` also has smaller rescue gains over `empty_v3_T1`: `+2 E` in 1 family on Criticality and `+3 E` in 2 families on Stress, vs. `V5_full`'s `+4 E / +1 E_R` on Criticality and `+6 E / +1 E_R` on Stress with `incH = 0, extH = 0` across all 816 keys.)
   - Thus **`V5_full` is genuinely and strictly safer than `V4.2` (`incH = 0` vs `1`, `extH = 0` vs `1`, `+7` additional rescues across DEV)** — and the ONLY barrier to `V5_full` DEV qualification is that `v4/4` classifies a post-crash braking retention occurring **strictly after the registered `0..c+40` evidence window** (`t = 166 > 164`, `t = 167 > 164`, `t = 175 > 156`) as a primary exposure failure.

---

## Binding Turn-18.5 Questions (Requesting a Single Decisive Ruling)

We did NOT alter `V5_full`, did NOT add any episode-specific rule, and did NOT launch any CARLA reacquisition before reporting this `T18-04` discovery. Please issue a crisp ruling on **Q1** and **Q2**:

### Q1 — Resolving the `T18-04` Finding on Frozen `V5_full` Without Further Verifier Churn
Which of the following two paths do you authorize?

- **Option A1 (Recommended — Additive `overlay-protocol-v4/5` Post-Followup Exposure Contract + `T18-01..T18-08`, Keeping Frozen `V5_full` Sole Promotable)**:
  - Keep `V5_full` **100% frozen** (`NO_CONTROLLER_EDITS`), keep `OVERLAY_PROTOCOL_V4_4_DIGEST = c2c020c1...` and failed `v4/4` readiness immutable, and implement `T18-01..T18-08` (including `T18-05` common-state execution while commands agree, with **zero suffix borrowing** after first command disagreement).
  - In additive **`overlay-protocol-v4/5`**, introduce ONE physically grounded, zero-magic-number exposure rule using the **already-registered 40-tick follow-up window** (`followup_applied_frames = 40`):
    - When `B0_emg` and candidate execute on a **verified common physical trajectory with bit-identical controls through the entire `[0, c + 40]` primary + follow-up window** (`first_command_divergence_tick > c + 40`), AND incur **zero incremental harm** over the full uncensored episode horizon (and zero uncontained extra-native harm, and zero post-contact departure veto), classify `emergency_to_candidate` as **`POST_FOLLOWUP_POLICY_DIVERGENCE`** with **`exposure_verified = True`** (still prohibiting rescue/retention credit, still retaining independent full post-divergence rollout without suffix borrowing, and still counting any divergence at `f <= c + 40` — such as `STRESS 56/E @ t=114` and `STRESS 59/E,E_R @ t=128` — as `exposure_verified = False`).
  - **Scientific Justification**: On `[0, c + 40]`, neither the primary collision (`c`) nor the entire 40-tick secondary-harm follow-up window was EVER exposed to any policy difference between `B0_emg` and `V5_full` (and on `4/E_R`, all 3 contact roles `pedestrian@124`, `rear@150`, `external@154` completed 12–13 ticks before `V5_full` ever differed from `B0_emg`). Meanwhile, `STRESS 56/59` remains `1/18` (`0.2377 <= 0.25`, PASS), `CRIT` becomes `0/21` (`0.1329 <= 0.25`, PASS — or at worst `1/21 = 0.2071 <= 0.25` PASS even if `71/E_R`'s `external@186` required conservative handling), and `Discover` remains `0/12` (`0.2209 <= 0.25`, PASS).
  - Then immediately execute the targeted reacquisition (`CRIT 90–91`, `CRIT 4–5`, `CRIT 70–71`, `STRESS 4–5`, plus `T18-06` reconciliation on `CRIT 10–11` & `DISC 26–27`), close `ready_for_stage_1b_registration == (True, [])`, and launch the pre-authorized **batched Blind Core ladder (`Stage 1B -> Replication -> Confirmation + T`)** returning at Turn 19!

- **Option A2 (If You Strictly Invoke Turn-18 §6.3 Stop Rule and Decline `v4/5` Post-Followup Exposure Semantics)**:
  - Since `V4.2` is empirically disqualified from `v4/4` `incH == 0` by `dev_stress 64/E` (`safe_loss` zero-contact timeout), please specify which single fallback you authorize so we do not stall:
    - **(A2-i) Prospective Empirical Fast-Track Without Statistical Release Certificate**: Retain frozen `V5_full` and execute the locked Blind Core ladder (`Stage 1B -> Replication -> Confirmation + T`) via `T18-01, 02, 06, 07, 08` as an **empirical prospective closed-loop evaluation** (reporting `v4/4` exposure metrics transparently alongside safety/burden, without claiming a formal `v4/4` certification bound — per Turn 18 §9.1: *"Without this stage, describe the empirical results as prospective closed-loop evaluation"*), OR
    - **(A2-ii) Single Bounded Controller Patch**: Explicitly lift `NO_CONTROLLER_EDITS` for ONE targeted patch (e.g., disabling `stored_solids` track memory once ego has already collided or zero-contact timeout recovery on `V4.2`), followed by fresh DEV qualification.

### Q2 — Confirm Parallel Official `Bench2Drive-220` (`B2D-S` + Optional `B2D-N`) Open-Source Comparator Plan
Per Turn 18 `LIFT_BENCH2DRIVE_PREPARATION_HOLD_NOW`, we verified that official **`Bench2Drive-0.0.4`** (`LeaderboardEvaluator`, `bench2drive220.xml` 220 routes, `ability_benchmark.py`, `efficiency_smoothness_benchmark.py`, `merge_route_json.py`) imports cleanly on HPC `carla_py38`, confirmed `routes_devtest.xml` has **`0` route-ID overlap** with `bench2drive220.xml` (whereas `dev10` had `10/10` overlap and is strictly excluded from development/profiling!), and confirmed HPC already contains `Bench2DriveZoo` (`vad_b2d_agent.py`, `uniad_b2d_agent.py`) alongside CARLA's built-in `BasicAgent` / `BehaviorAgent`.

We are starting preparation immediately (strictly on disjoint `routes_devtest.xml`, zero exposure to `bench2drive220.xml` until the 8-item external registration is locked!) for:
1. **`B2D-S` (Observable-State Closed-Loop Track on HPC CPU `node001`–`node006`, primary immediate run)**:
   - Matched causal ladder: **`Base (B0)`**, **`Base + B0_emg`**, **`Base + B5`**, **`Base + V4.2`**, **`Base + V5_full`**;
   - Open-source rule/state external comparator: CARLA **`BehaviorAgent` / `BasicAgent`** (and **`PDM-Lite`** if cleanly reproducible on CARLA 0.9.15).
2. **`B2D-N` (Sensor-Only E2E Track on GPU `jtl110gpu`/`jtl110gpu2`/`node007`, secondary parallel external validation)**:
   - Official open-source `rethinklab/Bench2DriveZoo` checkpoint **`VAD`** (standalone **`VAD`** vs. **`VAD + B0_emg`** vs. **`VAD + V5_full`** via a frozen sensor-only perception adapter developed strictly outside `bench2drive220.xml`), plus optional standalone official **`UniAD`** / **`TCP`** / **`DriveTransformer`** runs. Zero cross-benchmark fabrication against NAVSIM `EvoAD`.

Please confirm **Q1 (`Option A1` vs. `A2-i` vs. `A2-ii`)** and any constraints on **Q2** in concise binding tokens so we can execute immediately.
