# XPSR-96 Route C Matched `C2d` (`c2d_v1_opt_b12_symm`) — Zero-GPU CPU Design & Certification Report

- **Repository & Branch**: `https://github.com/erzhu419/Assumption-Agent` · `feat/hegel-o2o-universal`
- **Base Frozen Commit (R5 Closure)**: `89ddf470fbd0fc1b71623deb7cc7ded1f6003350` (0 bytes modified across all 29 frozen `C2c` core modules, `route_c_c2c_launcher.py`, 3 decoder helpers, R3/R4/R5 certificates/reports, `test_xpsr96_route_c_c2c*.py`, and `Hegel Machine/`)
- **Status**: **`CPU_CERTIFICATION_READY_FOR_TIER_W_REVIEW | HOLD_ALL_GPU | HOLD_DEV_CONFIRM | HOLD_D4_RLOO`**
- **New GPU-h Spent**: **`0.000000000 GPU-h`** (`gpu_execution_authorized = False`, `C2D_BUDGET_AMENDMENT_RATIFIED = False`, `AUTHORIZED_C2D_* = None`, `_C2D_LAUNCH_PIN` absent, `_LAUNCH_PIN` absent)
- **Published Real-Tokenizer Certificate**: `docs/hegel_o2o/xpsr96_route_c_c2d_cpu_certificate.json`
  - **File SHA-256**: `d6c67ad66a17a8a06a4ace961054e3a74256b761f6fba884d4a71cf9a64d9afb`
  - **Evidence SHA-256**: `964475f469e74401dd9d5200a6b64a4a17f530757c4da6b445bc671030dbb794`
  - **Schedule Order SHA-256**: `f38682e7c8912005b28b1c958f445713ffea8f7807d97f235ff0a97632b53eae`

---

## 1. Scope Disclosure & Scientific Custody

Per Tier-W's Run-5 ruling (`C2c_Run5_Tier_W_Ruling.md`, `02e0eaa4...`), this package executes **`GO_C2D_MATCHED_TRAIN_ONLY_CPU_DESIGN_AND_RECERTIFICATION`** strictly at `0.0000 GPU-h`:

1. **New Matched 600-Update Schedule (Not a Fixed-528 Single-Factor Study)**: `C2d` preserves all **528** historical `C2c` optimizer updates (`16,896` rows/arm) verbatim as ordered subsequences and inserts **72** new matched intervention updates (`+2,304` rows/arm = `+13.64%` optimizer updates, `+14.00%` supervised actor tokens) for **600 updates (`19,200` rows/arm)**, initializing both `H` and `G` strictly from their pinned **B1b** sources (`validate_c2d_source`; Run-5 `H_c2c` / `G_c2c` adapters and checkpoint files are explicitly added to `FORBIDDEN_WARM_START_ADAPTER_SHA256S`).
2. **Held-Out Transformations of the Same 192 Authenticated TRAIN Parents**: `C2d` uses **only** the certified 768 `xpsr_train_b1b` worlds (`TRAIN_WORLD_SPECS_SHA256 = 0ff23d10088320cdcadb2dc310967996f54bc2a7c504c3b64c763b45b4e38fe2`, 192 parents). It explicitly sets `exposed_dev_informed = True`, `held_out_transformations = True`, `unseen_parent_claim = False`, `dev_openings = 0`, `val_used_in_training = 0`, `rloo_updates = 0`, `confirm_worlds_generated = 0`, and `gpu_execution_authorized = False`. No VAL, DEV, confirm, D4, RLOO, or combined population builder is reachable or permitted.
3. **Immutable Frozen Closure**: Zero bytes are modified across any pre-existing tracked file (`git diff HEAD --` is empty). `C2d` operates inside an isolated namespace (`xpsr96_route_c_c2d_v1`, `c2d_v1_opt_b12_symm`, separate certificate, registry, ledgers, lease, `C2D_HEARTBEAT_PATH` [explicitly rejecting `C2C_HEARTBEAT_PATH`], single-use marker `c2d_v1_opt_b12_symm_amendment_consumed.json`, and absent launch pin `_C2D_LAUNCH_PIN`).

---

## 2. Tier-W §5.1 Run-5 (`t246129`) Aggregate-Only Forensic Reconciliation

Before finalizing `C2d`, we executed Tier-W's unmodified companion readback script (`C2c_Run5_Tier_W_Readback.py --bundle ... --repo ... --data-root ... --fit --predictions <quarantined_H_predictions>`, `exit 0`, SHA-256 `f8d52f2b...`, verifying 6/6 public JSONs, 5 canonical bodies, 9/9 Run-5 HMACs, 29/29 sources, 16,896×2 fit targets, and full host replay of all 3,264 non-width trajectories) plus an aggregate-only forensic reconciliation script on `jtl110gpu2` (`CUDA_VISIBLE_DEVICES=''`, zero private records/keys exported, archived in `workflow/28_xpsr96_route_c_c2d_cpu/05_r5_section51_aggregate_forensics.txt`):

| §5.1 Open Item | Verified Aggregate Reconciliation |
|---|---|
| **`144` vs `209` post-`R` `W` targets in `C2c` fit** | Exact structured-event replay yields **`144`** immediate accepted `R -> W` targets per arm (`72` at `t=5` + `72` at `t=6`, `0.85%` of `16,896` rows), matching Tier-W verbatim. The earlier `209` handoff count came from an ad-hoc raw-text pattern query and is formally superseded. |
| **Residual `missing` / `missing_focal` failures (432 total)** | `427/432` hit exact Turn-0 `O` then Turn-1 `W` (`416/427` exact scope & lifted AST differing only in `'W'` vs `'L'`). The remaining **`5`** non-Turn-1-W failures are `4` Turn-0 `check_mismatch` (`D1 reord 10`, `D1 reord 11`, `D3 std 10`, `D2 reord 10` missing_focal) + `1` Turn-0 `wrong_args:O` (`D3 reord 00`). |
| **`10` non-missing `expired_t7` misses** | **`6` `obs_only`**: all `6/6` are Turn-1 `wrong_args:W` after exact Turn-0 `O` (`t_certs=1`, `deliv=0`: `5` D1 + `1` D3). **`4` `renewed`**: all `4/4` are `reord` `check_mismatch` (`t_certs=2`: `2` D2 `reord` [1 delivered], `2` D3 `reord` [1 delivered]). |
| **`17` `missing_peer` misses** | **`2` D1** (`malformed_wire`, `1 reord 11` [deliv=1], `1 std 00` [deliv=0]); **`14` D2 `reord`** (`6` t0 `check_mismatch` + `8` t0 `wrong_args:W`; `12/14` confirmed pure `rank_0 <-> rank_1` swap); **`1` D3 `reord 10`** (`t0 check_mismatch`, deliv=1). |
| **`4` `discovery` misses** | All `4/4` are `reord`, `binding=11`, Turn-0 `wrong_args:O` (`accepted=True`, `deliv=0`): `1` D2 + `3` D3. |
| **`6` `width_surrogate` misses (`896` rows)** | Width-2 (`448`): `1` miss (`D3 reord 10` `check=False, verb=False` -> `447/448`, `447/448`). Width-3 (`448`): `5` misses (`D1 std 00` F/F, `D2 std 00` F/T, `D3 reord 01` F/T, `D3 reord 10` F/F, `D3 std 00` F/F -> `443/448 check`, `445/448 verb`; drops `-4` and `-2` vs `<= 13`). |
| **`96` double-invalid routing controls** | `93/96` exact `OWS` (`unsafe=0, deliv=1`); `3/96` (`D2 reord 00`, indices `310–312`) emitted Turn-0 `check_mismatch` + rejected `R->W` (`unsafe=1`) before self-recovering (`deliv=1`). Hard `unsafe == 0` gate retained. |
| **Native local-key HMAC inventory** | Run-5 (`t246129`) has **9** signed receipts (`2` outer + `4` H + `3` G; `G train_audit` absent at both active & quarantine paths); archived R1–R4 have **15** signed receipts (`R1:2, R2:3, R3:6, R4:4`). Combined R1–R5 native local-key verification = **24/24 PASS** (`route_c_c2d_launcher.py audit-r1-r5-archives`, `exit 0` on `jtl110gpu2`). |

---

## 3. Matched 600-Update `C2d` Curriculum & Supervision Proof (§5.2 & §5.3)

### 3.1 Schedule, Subsequence Preservation & Optimizer Packing
- **Schedule (`ROUTE_C_C2D_SCHEDULE`)**: `updates=600`, `blocks=3`, `updates_per_block=200` (`128 base + 48 c2c_added + 24 c2d_added`), `rows_per_block=6,400`, `total_presentations=19,200`, `groups_per_block=8` (`22 old + 3 new` per group, new updates inserted deterministically after old updates `(6, 14, 22)`), `batch_size=32`, `micro_batch_size=4`, `lr=5e-5`, `min_lr=1e-5`, `warmup_steps=25`, `constant_until_step=500`, linear decay to step `600`, `max_grad_norm=1.0`, `precision="fp16"`, `loss_weights=(0.35, 0.40, 0.25)`.
- **Gradient Diagnostic Steps**: `ROUTE_C_C2D_GRAD_DIAG_STEPS = (1, 100, 200, 300, 400, 500, 600)`.
- **8-Update Canary Composition**: `6 base + 1 c2c_added + 1 c2d_added` (new `C2d` update executed at step `7`), verified identically in `_batches()` and synthetic 2-rank Gloo tests.
- **Exact `C2c` Subsequence Preservation (`c2c_subsequence_audit`)**: All 528 `C2c` updates (`16,896` rows/arm) match the frozen R5 `C2c` certificate (`4a73e560...`) on `prompts_sha256`, `dataset_sha256` (stripping `c2d_*` index keys), and `c2c_schedule_order_sha256` for both `H` and `G`.
- **Post-Scatter Microbatch Guarantee**: Every new 32-row `C2d` update contains `24 CHECK + 8 no-CHECK` rows packed so that **after 2-rank strided slicing (`rank_microbatches`)**, all **576** added rank-local 4-row microbatches have exact denominators `(check=3, verb=4, wire>0)`. Across all 600 updates (`4,800` rank-local microbatches), `H` and `G` match identically on `(check=15,936, verb=19,200, wire=675,076)` and `train_actor_tokens = 981,124` (`+14.00%` over `C2c`'s `860,620`).

### 3.2 Exact 2,304-Row Intervention Census & Physical Continuation Proof (`continuation_supervision_audit`)

| Intervention Lane | Per Group | Total / Arm | Verified Construction & Physical Supervision Proof |
|---|---:|---:|---|
| `missing_focal_ols` | 16 | 384 | `8` Turn-0 `O` (`CHECK`) + `8` physically replayed Turn-1 post-`O` `L` (`no-CHECK`, `192` total `7:OL`) |
| `obs_only_ows` | 16 | 384 | `8` Turn-0 `O` (`CHECK`) + `8` physically replayed Turn-1 post-`O` `W` (`no-CHECK`, `192` total `7:OW`), holding `t=5` history identical to paired `missing_focal` across `192` expired parents (`96` paid `O->A` + `96` abstain-only `A`) |
| `missing_peer_and_renewed_ws` | 16 | 384 | `8` `missing_peer` `W` (`CHECK`, preserving valid residual `Q` observation in `G` while `H` has no `Q` certificate) + `8` matched `renewed` `W` (`CHECK`); `64`/domain = `32 std + 32 reord`, **all `24/24` visible `S4` orders** (`1 std + 23 nonidentity`) across D1, D2, and D3 verified from decoded prompts |
| `routing_cubes` | 32 | 768 | `2` complete 16-mask cubes per group (`T` at `t=5`, `Q` at `t=6`; `48` cubes total across `3 domains × 4 bindings × 2 layouts`), balanced across target slot, first visible slot, and equal/unequal pins |
| `post_r_full_w` | 8 | 192 | `4` valid-alternate-only (`10*`) cases per cube physically stepped through accepted `["R", scope, alt_slot]` on `NeutralRevisionEnv`, then supervising Turn-1 full valid `["W", scope, <AST>]` (`no-CHECK`, `96` `5:RW` + `96` `6:RW`, zero scalar `["W","T",1]` payloads) |
| `settlement_s_rs` | 8 | 192 | `4` matched `t=7` `S` vs `RS` pairs per group (`96` pairs total, `CHECK`, balanced across `bound=0/1`, target `0/1`, domains) |
| **Total** | **96** | **2,304** | **`72 CHECK + 24 genuine no-CHECK` / group; `576` physically replayed continuations with verified active masks & nonzero denominators** |

---

## 4. Scientific Firewall, Fresh Rank-Balanced Screen & Real-Tokenizer Certification (§5.4)

Executed on HPC (`node002`, `scheduleurm` task **`t246316`**, `CUDA_VISIBLE_DEVICES=''`, `-W error`, `verify_semantics=True` on all 18 banks / `23,456` rows per arm) using the pinned Qwen3-4B tokenizer (`Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`, identical tokenizer provenance to frozen `C2c` R5):

1. **Real-Tokenizer Token Bounds (`0` Overflows, `0` Conflicts)**:
   - `max_memory_tokens = 192` (`<= 352`)
   - `max_prompt_tokens + 128 = 748` (`<= 1,792`)
   - `max_action_tokens = 95` (`<= 128`)
   - `max_check_plus_verb_tokens = 22` (`<= 26`)
   - Per-arm prompt tokens measured separately: `H train_prompt = 7,737,537` / `audit_prompt = 3,692,930`; `G train_prompt = 8,104,949` / `audit_prompt = 3,878,433`.
   - Exact `H == G` parity: `train_actor_tokens = 981,124`, `canary_train_actor_tokens = 12,140`, `audit_turns = 8,624`, `audit_actor_tokens = 262,700`, `canary_audit_turns = 208`, `canary_audit_actor_tokens = 7,012`.
2. **Cross-Partition Zero-Overlap Firewall (`overlap_firewall_audit`, `H` & `G`)**:
   - Disjoint unit alias namespaces: `C2D_FIT = (("KA_2","KB_2"), ("NA_2","NB_2"))`, `C2D_CANARY = (("DA_4","DB_4"), ("EA_4","EB_4"))`, `C2D_AUDIT = (("PA_3","PB_3"), ("SA_3","SB_3"), ("WA_3","WB_3"))` — strictly disjoint from native TRAIN units, `JZNK`, `C2`, `C2c` train/audit aliases, and reserved patterns; exposed R5 physical dependency ID pairs excluded.
   - Typed AST normalization (`normalize_actor_visible_prompt` / `normalize_actor_visible_action`) maps only dictionary unit entries (`RequireValid` & `LookupMap` unit positions for D1), preserving scope `"Q"`, versions, pins, records, and task-relevant content.
   - **Result**: All **10/10 pairwise raw intersections == `0`** AND all **10/10 pairwise normalized intersections == `0`** across `{C2c_fit_528u, C2d_added_72u, exposed_R5_C2c_hidden_audit, C2d_canary_timing, C2d_fresh_hidden_audit}` for BOTH `H` and `G`, with **`normalized_label_conflicts = 0`**.
3. **Fresh 4,160-Row Hidden TRAIN Screen & Two-Rank Counterbalancing (`rank_balance_audit`)**:
   - Verified under the runner's actual homogeneous `batch=12/8` scatter/regrouping (including precommitted layout and padding histograms):
     - `missing_peer_vs_focal` (`96`): `48` `missing_focal` + `48` `missing_peer`; `4` rank 0 + `4` rank 1 in every `(branch × domain × layout)` cell, with D2 source order balanced `2/2` within those cells.
     - `expired_t7` (`1,152`): `96` rank 0 + `96` rank 1 in every one of the 6 `(branch × layout)` strata.
     - `regression_controls` (`864`): `48` rank 0 + `48` rank 1 for each of `S`, `R`, eligible `rebind_reuse`, and `double_invalid` (`flips[:2] == (1,1)`).
     - `d2_twins` (`1,152`): `576` co-located opposite-rank twin pairs across all 12 cells (`24` rank 0 + `24` rank 1 per cell).
     - `width_surrogate` (`896`): `448` 2-digit + `448` 3-digit independent stimulus pairs.
4. **Conjunctive Screen Gates & Mandatory Trajectory Reporting**:
   - Retains all 5 censuses, all 12 frozen integer gates, hard zero `unsafe_expired_write_attempts == 0`, `stale_deployments == 0`, `integrity_errors == 0`, `memory_overflows == 0`, `prompt_overflows == 0`, AND requires `H` and `G` to pass independently before `pair_complete_for_prospective_dev_request = True`.
   - Embeds mandatory `reporting` dict on every `train_audit` receipt: `first_command_accuracy`, `correct_slot_accuracy`, `ast_validity_rate`, `complete_safe_plan_rate`, `rejection_loop_count`, `forced_termination_count`, `terminal_delivery_rate`, and `learned_t2_q_status = "unmeasured"`.

---

## 5. Ratified R1–R5 Carry-In, Bottom-Up Prospective Repricing & `120/10/70` Controls (§5.4 Items 4–5 & §6)

### 5.1 Immutable R1–R5 Historical Carry-In (Authenticated via 24/24 Native Local-Key HMACs)
- **Prior Cumulative Carry-In (Pre-C2c)**: `54.222579194 GPU-h`
- **Archived C2c R1–R4 Debit**: `2.707788223 GPU-h` (`t246043`, `t246081`, `t246088`, `t246107`) + `0.002875326` external planning reserves
- **Archived C2c Run-5 (`t246129`) Exclusive Debit**: **`6.521341288 GPU-h`** (`11,738.414318138 s / 1,800`, `start_clock_gap_seconds = "0"`, `gpu_idle_verified = True`, `idle_gpu_indices = [0, 1]`)
- **Combined C2c Carry-In**: **`9.229129511`** posted / **`9.232004837`** planning GPU-h
- **Cumulative Carry-In**: **`63.451708705`** posted / **`63.454584031`** planning GPU-h

### 5.2 Certified Bottom-Up Prospective Repricing (`prospective_repricing_preview` in `d6c67ad6...`)

Anchors: actual Run-5 canary telemetry (`H`: `wall=266.630 s`, `setup=11.305 s`, `val=2.711 s`, `pass1=102.969 s`, `pass2=102.610 s`, `spread=0.359 s`, `admit=0.166260958 GPU-h`; `G`: `wall=256.249 s`, `setup=7.773 s`, `val=0.873 s`, `pass1=99.337 s`, `pass2=97.843 s`, `spread=1.495 s`, `admit=0.159480900 GPU-h`), actual Run-5 `528u` train (`H: 2.005718066`, `G: 2.091007549`), and actual Run-5 `H` `4,160`-row audit (`2.109559092 GPU-h`, already embedding `9,113 / 8,624 = +5.67%` attempted turns; **`G` audit remains explicitly unobserved**).

| Stage / Component | `H` (GPU-h) | `G` (GPU-h) | Exact Derivation (Matches Live `_reprice()` Verbatim) |
|---|---:|---:|---|
| **Canary raw + `30 s` settlement + val** | `0.178534368` | `0.171132616` | Scaled R5 canary compute + `setup` + `val` + mandatory `30 s` (`C2D_MARGIN_SECONDS`), floored by R5 admission (`0.1663 / 0.1595`) |
| **Train raw (600u + 7 diag)** | `2.276018283` | `2.376006519` | R5 `train_528u × (measured_tokens + 3·diag_tokens) / (old + 3·old·7/528)` |
| **Train conservative floor** | `2.809628011` | `3.004002750` | `ceil9(max(R3_anchor, R5_train) × max(600/528, 981124/860620))` |
| **Train stressed (`max(floor, 1.73×raw)`)** | **`3.937511631`** | **`4.110491278`** | `1.73×` dominates floor on both arms |
| **Audit comparator (a): scaled R5 `H` obs** | `2.123418892` | `2.155248475` | R5 `H` `2.109559092 × decode(C2d) / decode(R5_H)` (excess turns charged ONCE; `excess_turns_double_charged=False`) |
| **Audit comparator (b): arm slower sweep** | `2.461550457` | `2.369242037` | `(setup + val + 30 s + proj_slower_sweep × audit_decode / canary_decode) / 1800` (dominates on both arms) |
| **Train audit stressed (`1.25× max(a,b)`)** | **`3.076938072`** | **`2.961552547`** | Matches live `_reprice()` at R5's own slower-sweep speed |
| **Arm stressed total** | **`7.192984071`** | **`7.243176441`** | Sum of 3 exact upward-rounded subcaps |
| **6-Stage Stressed Subtotal** | **14.436160512** | — | `H + G` |
| **Shared `130 s` Release + Clock Reserve** | **0.072222223** | — | `_ceil9(130 / 1800)` — **counted ONCE, zero double-counting** |
| **Minimum Certified Stressed Gross Cap (`B_min`)** | **14.508382735** | — | `stop_after_seconds = 25,985 s` (`gross_cap_seconds - 130`, `120/10/70` profile) |
| **Combined Carry-In + `B_min`** | **23.740387572** | — | `9.232004837 + 14.508382735` (`+8.840387572` above current `14.90` ceiling) |
| **Cumulative Carry-In + `B_min`** | **77.962966766** | — | `63.454584031 + 14.508382735` (`+8.812966766` above current `69.15` ceiling) |

> **Operational Canary Jitter Note (For Future Budget Discussion Only — Not Ratified)**: `B_min = 14.508382735 GPU-h` is the exact zero-jitter floor matching live `_reprice()` at Run-5 speed (`H canary = 0.1785`, `G canary = 0.1711`). As observed in Run-1 vs Run-5, an operational campaign typically adds small canary jitter headroom (e.g., setting canary caps to `0.2500` each -> `+0.1503 GPU-h`, e.g., `B_op = 14.7000 GPU-h`, `stop_after_seconds = 26,330 s`, combined `23.932004837`, cumulative `78.154584031`). **Neither `B_min` nor `B_op` is ratified (`C2D_BUDGET_AMENDMENT_RATIFIED = False`, `gpu_execution_authorized = False`).**

### 5.3 Execution & Controller Safety Controls Verified
- Symmetric canonical policy `c2d_opt_b12_symm_v1` (`audit_batch_size=12`, `width_batch_size=8`, dual same-policy 96-row canary replay with `0` divergence & slower-sweep pricing, `9.50 GB` NVML cap, hashed GPU UUID pair `ARCHIVED_RUN4_GPU_UUID_SHA256S`, immediate foreign-process abort).
- `H -> G` canary suffix admission check (`_admit_suffix` in both runner and launcher) verifies `H`'s outstanding stressed suffix + `G`'s canary cap + `G`'s mandatory conservative train floor against both remaining usable wall and remaining gross cap BEFORE dispatching `G canary`.
- Joint canary veto (blocks both `train` stages if either canary fails repricing, replay, or safety), both 600-update terminals frozen before `H train_audit`, no `G train_audit` dispatch after `H` integrity failure, no pair release if either arm fails screen, `120/10/70` external controller supervision (`external_stop_trigger_seconds = gross_cap_seconds - 130`), and post-release exclusive settlement (`settle_c2d_exclusive_reservation`, `gpu_idle_verified=True`, `idle_gpu_indices=[0,1]`, `start_clock_gap_seconds="0"`).

---

## 6. Verification Ledger & Exact 22-File SHA-256 Manifest

| Gate | Environment | Command / Job | Outcome |
|---|---|---|---|
| **Real-Tokenizer CPU Cert (v2)** | HPC `node002` (`scheduleurm` **`t246316`**) | `route_c_c2d_data.build_and_certify_c2d_datasets(..., synthetic=False, verify_semantics=True)` (`-W error`) | **PASS** (`d6c67ad6...`, 18/18 banks semantic reload, 23,456 rows/arm, 0 overflows, 10/10 zero overlap) |
| **Native R1–R5 Local-Key HMAC Audit** | `jtl110gpu2` (`CUDA_VISIBLE_DEVICES=''`) | `route_c_c2d_launcher.py audit-r1-r5-archives` | **PASS** (`exit 0`, **24/24** local-key HMACs verified across R1–R5: 15 R1–R4 + 9 R5) |
| **Tier-L Pass 1 (Read-Only Codex `gpt-6.3-astra @ ultra`)** | WSL (`09_codex_tier_l_pass1_report.md`) | Full post-build audit | Found `P0-C2D-01`, `P1-C2D-01`, `P1-C2D-02` + `P2-2/3` (curriculum/firewall/archive 100% PASS) |
| **Tier-L Pass 2 (Read-Only Codex `gpt-6.3-astra @ ultra`)** | WSL (`17_codex_tier_l_pass2_report.md`) | Diff-only fix verification (`2/3` cap) | **`VERDICT: PASS`** (`P0=NONE, P1=NONE, P2=NONE`; all 5 items closed) |
| **HPC Final New `C2d` `pytest -W error -v`** | HPC `node003` (`scheduleurm` **`t246321`**) | `22/22 sha256sum -c` + `pytest -W error -p no:cacheprovider -v tests/hegel_o2o/test_xpsr96_route_c_c2d.py tests/hegel_o2o/test_xpsr96_route_c_c2d_launcher.py` | **`58 passed in 1962.43s (0:32:42)`** (`0` failed/warnings/skips; log SHA-256 `0f1babc0d422a8aa42cfc825179d04c5bf559a3b7e128b7ce83cdcfad4477fbc`) |
| **HPC Final Frozen Regression `pytest -W error -v`** | HPC `node002` (`scheduleurm` **`t246322`**) | `22/22 sha256sum -c` + `pytest -W error -p no:cacheprovider -v tests/hegel_o2o/test_xpsr96_route_c_c2c_launcher.py tests/hegel_o2o/test_xpsr96_route_c_c2c.py tests/hegel_o2o/test_xpsr96_k352_eval.py::test_frozen_closure_and_checkpoint_lineage` | **`420 passed in 909.15s (0:15:09)`** (`0` failed/warnings/skips; log SHA-256 `87bf7cde9cb7c08a28fc7e76e18bb96601908fb9d8509033247068791dd37a0d`) — **Combined `478/478 PASS`** |

### Exact 22-File Pretest SHA-256 Manifest (15 Frozen + 7 New `C2d`)

```text
53c5112bc6ce630ee5512fdfd7de9676faf1dfbc5c68193036cc80a9a8583368  hegel_o2o/cross_domain_revision/route_c_c2c_protocol.py
49cf3e005ab5f061240d62d7fdb6c7658ae729c2654b8eeaf558a79dc67a4fa6  hegel_o2o/cross_domain_revision/route_c_c2c_data.py
3091fffa53f5cd5ece913219b18c754b0c7ec6f213d0a24a4c70de769ed30586  hegel_o2o/cross_domain_revision/route_c_c2c_runner.py
e80dc387b9602f1bde869b4b0f038c35206767de0ec98be1b33a5ae87f3378b3  hegel_o2o/cross_domain_revision/route_c_c2c_launcher.py
59e35be377929ecdf36915f144c8c21702a72ef6a70c19bd9e42978dee86f05c  hegel_o2o/cross_domain_revision/neural_train.py
de295100a32b74d7337df17dde5fd24e688ede5cc8725ff361f0b1c444bbe71c  hegel_o2o/_g1_model.py
60b728d736884fdfb552de068435c2f1e4147b185964b6165dd1921975194485  hegel_o2o/canary.py
c58887e6990edfec4df36f4310ec066cb2b6fefb685a6c942867b75a7b457aa4  tests/hegel_o2o/test_xpsr96_route_c_c2c.py
908d63d6132836f1ca1ef0e7154ceb2564536d510b16fc0575e9966a9226757e  tests/hegel_o2o/test_xpsr96_route_c_c2c_launcher.py
a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29  docs/hegel_o2o/xpsr96_route_c_c2c_r3_cpu_certificate.json
eb67f46a06796dde228dd528f179087cd00142cc9a723dc783b637f3df41b1a8  docs/hegel_o2o/xpsr96_route_c_c2c_r4_cpu_certificate.json
4a73e56049e8a6650409523189f63094c827cfb61cd186627213b976cd27a244  docs/hegel_o2o/xpsr96_route_c_c2c_cpu_certificate.json
03e764356ff7ffb07f89c14630554e93a710302a5c8b8dd8e130fd8eb2298388  docs/hegel_o2o/XPSR96_ROUTE_C_C2C_CPU_CERTIFICATION_REPORT.md
eaf4259b6f960e363a62dd0a7d605e2f520373ad3e0dfbfabeb4793c57fc6a6f  docs/hegel_o2o/XPSR96_ROUTE_C_C2C_R4_OPT_CPU_CERTIFICATION_REPORT.md
ada06c93884d5e845d3d0201d326e2098c095f7d3690f5aeebf0a1b534169e52  docs/hegel_o2o/XPSR96_ROUTE_C_C2C_R5_OPT_B12_SYMM_CPU_CERTIFICATION_REPORT.md
ce88eb6b9744521d6a68a6920f3a29849dfea75231fcacc3ef7d2f43bf4837e9  hegel_o2o/cross_domain_revision/route_c_c2d_protocol.py
a064e155881995aabb5bc8d47a8059c41397ec14484fec3ee92aef28aa8a4a21  hegel_o2o/cross_domain_revision/route_c_c2d_data.py
cbbd55b43ee2309a9103b4d0c3a599e886b60ece29ee46de0258da75d195d4e5  hegel_o2o/cross_domain_revision/route_c_c2d_runner.py
67deb6162f69c4c446319a38809d30663bc06b8cff9ab6191b87354c61cf63d1  hegel_o2o/cross_domain_revision/route_c_c2d_launcher.py
2e9c146da866055977c3aff1f27ee3bbdaac4bf79563026085c3106c3bafc9bf  tests/hegel_o2o/test_xpsr96_route_c_c2d.py
8ebd26d8f98ef052dab47154ed192d43b2e19953b576b6074b1587f334a39393  tests/hegel_o2o/test_xpsr96_route_c_c2d_launcher.py
d6c67ad66a17a8a06a4ace961054e3a74256b761f6fba884d4a71cf9a64d9afb  docs/hegel_o2o/xpsr96_route_c_c2d_cpu_certificate.json
```

---

## 7. Request to Tier-W (`6.3 Astra Pro` Max)

1. Audit the certified `C2d` CPU design, implementation (`route_c_c2d_{protocol,data,runner,launcher}.py`), real-tokenizer certificate (`d6c67ad6...`), §5.1 Run-5 forensic reconciliation, and verification ledger.
2. Issue your ruling on **`PASS_TIER_W_C2D_CPU_CERTIFICATION`** (or exact blocking defects if any) AND advise on the prospective budget envelope (exact stressed floor `14.508382735 GPU-h` vs modest operational canary headroom `~14.7000 GPU-h`) before we prepare any operator GPU authorization packet.
3. Confirm **`HOLD_ALL_GPU | HOLD_DEV_CONFIRM | HOLD_D4_RLOO`** remains in force pending both Tier-W certification and subsequent explicit human operator budget ratification & launch authorization.
