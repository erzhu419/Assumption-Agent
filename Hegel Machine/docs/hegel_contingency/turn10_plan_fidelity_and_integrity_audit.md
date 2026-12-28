# Turn 10 Plan-Fidelity, Anti-Cheating & Full-Baseline Integrity Audit (`8fad8bcb5`)

- **Repository / Branch**: `https://github.com/erzhu419/Assumption-Agent` | `feat/hazard-contingency-carla`
- **Pinned Executable `HEAD`**: `8fad8bcb5d9cd87bed0cc9e72a0293a2a98236d1` (zero executable changes in this Turn-10 documentation update)
- **Governing Plan Contract**: Turn-9 Binding Verdict (`ACCEPT_STAGE_0 | ACCEPT_SELECTION_STOP | APPROVE_V4.2_DEV | HOLD_STAGE_3`).

---

## 1. Plan-vs-Implementation Fidelity Table

| Turn-9 Requirement | Status | Concrete Receipt-Backed Evidence & Scope Notes |
| :--- | :--- | :--- |
| Preserve `Selection-16` `STOP_NO_WINNER` (`693b47c`) intact | **EXACT** | `OVERLAY_PROTOCOL_V2_DIGEST` (`a30ce729...`) and historical `693b47c` `runtime_dependency_digest` (`c63dd563...`, `34/34` runtime files) verified verbatim; zero re-opening or tuning on `Selection-16`. |
| Stream F: Non-cert `Town11 4/T B5` documented recovery | **EXACT** | Original timeout archived (`3ff9295f...`), recovery replay completed with execution `status="PASS"` (`safe=false`, `n_collisions=3`, `197/197` explicit `geometry_valid=True`, first divergence at tick `37`, `10299519...`), combined `B5` execution coverage `40/40` (`turn10_receipts/town11_4T_B5_recovery_receipt.json`). |
| Stream C (`PERF-01`): Strict IEEE-754 C99 kernel + native seal + `0` diffs + `node006` `E_R p95 <= 35 ms` | **EXACT** | `ba6e1f77c`: `0/14,451,787` row diffs across `10` DEV datasets / `2,640` eps / `460,503` ticks (`perf01_final_full_dev_zero_diff_receipt.json`); `test_v3_latency p95 = 7.518 ms` (`perf01_final_node006_latency_receipt.json`). Final `8fad8bcb5` `C11_p2` on `node006` (`2,153` `E_R` ticks): `p50=15.46 ms`, `p95=20.62 ms`, `p99=22.19 ms`, `max=23.60 ms`, `gt_25ms=0`, `gt_50ms=0`, `0/10,756` C99-vs-Python tick diffs (`48` arm-eps), `193/193` unit tests per backend (`ctrl03b_8fad8bc_node006_latency_and_parity_receipt.json`). |
| Stream A: Exp C2 $2\times2$ + Pivot-2 + matched `8.333 m/s` posted-speed sensitivity | **EXACT** | `exp_c2_v42e_09a9b75_receipt.json` (5 arm summaries + 36 `E` witness records): `C10_v3` falsified (`0/6`, `incH=2`), Pivot-2 `C11_p2` rescued `28/E, 31/E` and reached `0` collisions on `76/E, 79/E`. `posted_speed_09a9b75_receipt.json` (`32` cells): `Town12 28/31` `16/16` `safe=True, completed=True, ncols=0, red_ticks=0, revs=[]`; `Town13 76/79` `16/16` pooled across all 4 arms (`4/4` per arm including bare `B0` `2/2` nominal) `ncols=0, revs=[], red_ticks=143..159, timeout=True, safe=False`. |
| Stream B: Dual-Panel DEV qualification (`>= 28/84`, `48/48`, `0` lost `T1`, `incH=0, extH=0`, `c_n/c_r <= 0.05`, Option B, contact-severity review) | **EXACT (with full-horizon & sentinel-scope disclosure)** | Final `8fad8bcb5` (`day2_dual_panel_8fad8bc_receipt.json`, `3,648/3,648` logical arm-cells, `missing=0`, `prior_fail_rows=[]`): `DEV-Criticality-v1` **`79/84 (+28)`**, `26/26` `T1` preserved, `incH=0, extH=0`, `c_n=0.04401`, `c_r=0.00065`, `Option B PASS (25/31)`; `Discover-48` **`48/48 (+2)`**, `incH=0, extH=0`, `c_n=0.01286`, `fh_n=0.02181`, `c_r=0.00073`, `Option B & A PASS (16/16)`. Full-horizon `c_n` on `DEV-Criticality` is `0.06635` (vs `T1` `0.05207`), disclosed explicitly. Empirical 40-tick contact-severity table (2 paired-contact controls, 4 contact eliminations, 1 unchanged non-contact) shows `0` regressions across all 7 non-safe `E` episodes (`21/E` `I_max -8.6%, I_sum -14.5%, occ 16->13`; `23/E` impulse reduced, `occ 3->3`); formal repeated-control calibration per `contact_severity.py:240–286` remains available for prospective stages. Intermediate DEV runs (`09a9b7544` and `987a8d4d1`) are archived in `turn10_receipts/`. |
| Stream D: `incremental-overlay-v3` + outcome-blind `Fresh Selection-24` (`8/8/8`, `>=150m`, `>=40m` TL, `0` borrowed cert reserves) | **EXACT** | `4c5d4ce94..9a698b4d8` implements `OVERLAY_PROTOCOL_V3_DIGEST` (`ffb7421f...`), binding Option B on `replication_sealed`/`unopened_confirmation`/`certification` (descriptive on `selection_v3`). Sealed `Fresh Selection-24` (`4a9bd967...`, `fresh_selection_v3_9a698b4_summary.json`): `198` unique exclusions, `borrowed_cert_reserves=0`, `shared_road_ids=[]`, `156.281 m` / `42.459 m` clearances, `24` `Town11` families (`S0:8/S1:8/S2:8`), `status = SEALED_UNOPENED_AWAITING_TURN10_SIGNOFF`. |
| Stream E: V4.2 attribution & `PASS_same_stack` | **EXACT** | `09a9b7544` (`day2_stream_e_09a9b75_receipt.json`) established `PASS_same_stack_raw == B0_emg` on both panels and full `2x4` `C00+V42` coverage on `DEV-Criticality-v1` (with `2` overlay arms on `Discover-48`). On final `8fad8bcb5` (`day2_dual_panel_8fad8bc_receipt.json`), `empty_v3_V42_C11` (`79/84, +28`) beats `video_v3_cand0_V42` (`77/84, +26`), `permuted_v3_T1_V42` (`77/84, +26`), and `text_only_v3_cand0_V42` (`71/84, REJECTED`) on `E` efficacy (with `video`/`permuted` slightly lower on `DEV-Criticality` `c_n`: `0.04349` vs `0.04401`), and `video == permuted` (`0` `safe_diffs`, `c_n=0.043488`, `fh_n=0.057710`, `4` late ticks `t=123..151` across `57,655` matched ticks). |
| Turn-9 §6.4 Optional outside-frame `Town11` DEV transfer probe | **DEFERRED PENDING Q3** | Static OpenDRIVE census (`town11_spare_corridor_census_8fad8bc.json`, `0` rollouts) confirmed `15` mutually disjoint spare `Town11` families outside all `222` excluded/sealed corridors; kept untouched pending Turn-10 Q3 ruling (proceed directly to `Fresh Selection-24` vs run a `6`-family probe first). |
| Turn-9 §10 Optional 2-phase causal `E_R` controller | **DEFERRED** | Kept decoupled from the first `V4.2` headline registration per Turn-9 §10 guidance so `Fresh Selection-24` is not delayed. |

---

## 2. Full-Baseline Dominance Verification on Frozen `HEAD = 8fad8bcb5`

Every comparator and competing V4.2 initializer was evaluated on frozen `8fad8bcb5` (`day2_dual_panel_8fad8bc_receipt.json`, `3,648/3,648` logical arm-cells, `missing=0`, `prior_fail_rows=[]`, `100% c99_lattice_v1 strict 2686d011...`):
- **Primary Efficacy Metric (`DEV-Criticality-v1` `netE` vs `B0_emg`)**:
  - `empty_v3_V42_C11`: **`+28 / 84` (`79/84`)** > parent `empty_v3_T1_C00` (`+26 / 84`, `77/84`) = `video_v3_cand0_V42` (`+26 / 84`) = `permuted_v3_T1_V42` (`+26 / 84`) > `text_only_v3_cand0_V42` (`+20 / 84`, `REJECTED`) > `B0_emg` (`0`, `51/84`) > `B5` (`-2`, `49/84`) > `B0` (`-17`, `34/84`).
- **Burden Qualification**: On `DEV-Criticality-v1`, `empty_v3_V42_C11` satisfies legacy `c_n = 0.04401 <= 0.050` (slightly higher than `T1` `0.03956` and `video`/`permuted` `0.04349`), while on `Discover-48` `empty_v3_V42_C11` matches `48/48 (+2)` and `16/16` Option B & A retention at a lower nominal burden than `T1` (`c_n = 0.01286` vs `0.01320`; `fh_n = 0.02181` vs `0.02223`).

---

## 3. Core Mechanism Activation & Anti-Cheating Verification

- **Genuine Mechanism Activations on `8fad8bcb5` (`DEV-Criticality-v1`, `empty_v3_V42_C11`, `day2_dual_panel_8fad8bc_receipt.json`)**:
  - `total_owned_revisions = 60` (`30` in `E` episodes + `30` in `N` episodes; non-zero across `28/E, 31/E, 76/E, 79/E`, with executed `dv6.5/yield` revisions on those four target episodes recorded in `exp_c2_v42e_09a9b75_receipt.json`),
  - `total_protective_handoffs = 75` (`57 BOUNDED_DECEL + 18 SHARED_MONITOR` across the panel; specifically **exclusively `BOUNDED_DECEL`** [`0` other modes] on the four target episodes: `28/E` [`3`, `safe=True`], `31/E` [`4`, `safe=True`], `76/E` [`3`, `0`-collision `timeout=True`], `79/E` [`6`, `0`-collision `timeout=True`]),
  - `total_cooldown_ticks = 24` (continuous-guard re-arm latch actively suppressing sustained-occlusion sawtooth re-entry).
- **Freeze & Code Integrity**: `check_freeze.py` exits `0`; zero executable code edits relative to `HEAD = 8fad8bcb5`; `0` `.so`/`.o` files in repository; historical `V2`, `V3`, and `693b47c` digests intact.
- **Scoped Evaluation Firewall**: Within all audited repository files, prepared receipts, and operational HPC directory inventories, `Fresh Selection-24` (`4a9bd967...`), `replication_sealed`, `Unopened Confirmation-48`, sealed `T`, `cert-cohort-unopened/1`, Bench2Drive 220, Track N, and Halos-366 remain unopened with zero executed policy rollouts.
