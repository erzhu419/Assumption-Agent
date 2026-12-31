# XPSR-96 Route C — Fresh `B1b` → Matched `C2c` (`xpsr96_route_c_c2c_v1`) CPU Certification Report

- **Protocol**: `xpsr96_route_c_c2c_v1` (`passed = true`, `synthetic = false`, `gpu_execution_authorized = false`)
- **Exposed-Split Disclosure**: `exposed_dev_informed = true` (curriculum interventions designed in response to interrupted `K=352` frozen-adapter `xpsr96_dev` Run-1; `xpsr96_dev` remains developmental, `xpsr_confirm` remains strictly sealed with `confirm_worlds_generated = 0`)
- **Custody Flags**: `dev_openings = 0`, `val_used_in_training = 0`, `rloo_updates = 0`, `confirm_worlds_generated = 0`, `gpu_execution_authorized = false`
- **CPU Certificate**: `docs/hegel_o2o/xpsr96_route_c_c2c_cpu_certificate.json`
  - File SHA-256: `a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29`
  - `evidence_sha256`: `e2a52942cbddda95dd8d57968badfb3b3058adea7a485b4964ead2db6a790567`
- **Carry-In Cumulative Debit**: `54.222579194 GPU-h` (`47.7301976581...` prior closed Route B + C + `6.492381536 GPU-h` archived `K=352` Run-1 `65bd043dfde26a8ddb9a0c2b14026cee6d062b0f60b27c2a269d04c843820545`, `11,686.286764 s` continuous outer wall)

---

## 1. Strictly Additive Implementation Closure (`29 / 29` Files · `0` Bytes Modified Across `26` Frozen Modules)

All `26` previously certified modules from `xpsr96_k352_eval_cpu_certificate.json` (`9aa507dac710f0e9ea69cacd1b4aa602a6ef55c3a303f4f17f81ac240df45683`) remain bit-for-bit unchanged. Three strictly additive production modules and one test suite extend the closure to `29` files:

| File | Role | SHA-256 |
| :--- | :--- | :--- |
| `hegel_o2o/cross_domain_revision/route_c_c2c_protocol.py` | Schedule, carry-in accounting, internal screen gates, bottom-up repricing, single-use ledger/registry (with joint-canary gate before either `train`), HMAC receipts, `JobLifetimeReservationSupervisor` | `10fc0f73fed2c7df14c4568ae659f698f90b2edc9f2e4389d7265ddada6fbfda` |
| `hegel_o2o/cross_domain_revision/route_c_c2c_data.py` | Pure-`TRAIN` `C2b` backbone reconstruction, exact source-relative AND actor-visible paired `D2` discovery + `t=7` multi-record contrasts, disjoint canary timing bank, hidden `TRAIN` audit banks, CPU certification | `49cf3e005ab5f061240d62d7fdb6c7658ae729c2654b8eeaf558a79dc67a4fa6` |
| `hegel_o2o/cross_domain_revision/route_c_c2c_runner.py` | Multi-rank DDP (`world_size in (2, 4)`) `canary` / `train` / `train-audit` / `evaluate-pair` runner under `K=352` + `check_grammar_v2`, `_c2c_telemetry` immediate foreign-process abort, hashed GPU identifiers, hardware-profile binding | `239bd4164d1b28ec4e425454f747a17c2448f4667362a779661acd58f276a991` |
| `tests/hegel_o2o/test_xpsr96_route_c_c2c.py` | Full custody, leakage-ban, decoded visible-grid, joint-canary gate, immediate foreign-process abort, microbatch, host-replay, reservation-supervisor, and 2-rank Gloo DDP test suite | `155cc3e692b961cb3664191074eb91ff4019718680001e4f786132dbd069dcc0` |

- **Remote HPC Slurm CPU Verification (`pytest -W error`)**: **`41 passed in 801.39s`** (`40` `C2c` tests incl. decoded actor-visible `96/96` & `576/576` `D2` grid checks, joint-canary gating, immediate foreign-process abort fault injection, and real 2-rank Gloo DDP `canary(H), canary(G) -> train(H), train(G) -> train_audit(H), train_audit(G) -> evaluate_c2c_pair` + `1` frozen K352 closure test; `0` failed, `0` warnings, `0` skipped).
- **Real Pinned `Qwen3-4B-Instruct-2507` Tokenizer Verification**: `certify-cpu` (`require_pinned=True`) and `load_c2c_cell_datasets(..., verify_semantics=True)` passed cleanly for both `H` (`9/9` banks) and `G` (`9/9` banks). Independent visible-layout readback (`C2c_Tier_W_Readback.py --layout-only`) confirmed **`96/96`** visible fit and **`576/576`** visible hidden combinations with exact multiplicity `1` per cell (`0` duplicates, `0` missing) in both arms.

---

## 2. Pure-`TRAIN` Custody, Curriculum Design & Exact Symmetry (`H == G`)

- **Population Custody**: Strictly `xpsr_train_b1b` (`768` worlds, `192` parents, `world_specs_sha256 = 0ff23d10088320cdcadb2dc310967996f54bc2a7c504c3b64c763b45b4e38fe2`). The base `384`-update (`12,288`-row) `C2b` training slice is reconstructed strictly from `TRAIN_SPLIT` primitives (`P2 -> P2c -> P2d -> P2e -> C2b`) without invoking any combined train/validation builder, `VAL_SPLIT`, `xpsr96_dev`, or `xpsr_confirm` generator (enforced by monkeypatch tests).
- **Fresh `B1b` Sources Only**: `H` (`4aed4aeb...`) and `G` (`9a5f81ba...`) start fresh from their respective frozen Route B `B1b` adapters (`SOURCE_PARENT_LEDGER_SHA256`). Frozen `C2` (`9ee90328...`, `3d01f4d5...`) and `C2b` (`a18375e4...`, `fc7a48c7...`) checkpoints are rejected as warm-start sources.
- **Schedule (`528` Updates = `16,896` Presentations / Arm)**:
  - `3` blocks × `176` updates/block (`128` base `C2b` updates + `48` deterministically interleaved new `C2c` updates in `16` segments of `8 base + 3 added`), `batch_size = 32`, `micro_batch_size = 4`, `lr = 5e-5`, `min_lr = 1e-5`, `warmup_steps = 22`, `constant_until_step = 440`, `cosine` decay `441..528`, `grad_diag_steps = (1, 88, 176, 264, 352, 440, 528)`, globally normalized weights `check = 7/20 (0.35)`, `verb = 2/5 (0.40)`, `wire = 1/4 (0.25)`.
  - Each added block (`1,536` rows = `48` updates × `(8 paid L + 24 CHECK)`) contributes symmetrically to `H` and `G`:
    1. `384` paid discovery `L` rows per block (`1,152` across all `3` blocks: all `192` parents × `t=1,2` per block), including `32` `D2 t=1` opposite-rank counterfactual pairs per block (**`96/96`** pairs across all `3` blocks, byte-identical *after paid-result normalization* of the `O1` result and `G`'s duplicate `OBS` copy, covering all `96` `(24 S_4 orders × 4 bindings)` combinations once in **both** source-relative indices and decoded actor-visible slot orders — closing `P1-C2C-01` — balanced across `3` training alias families `[native, ("U","V"), ("TU_0","TV_0")]` at `32` pairs/family, co-located inside the same 4-row microbatch under both 2-rank and 4-rank DDP), plus `64` `D2 t=2` teacher deliveries per block (**`192/192`** across all `3` blocks, preserving physical `t=1` `T` admissions);
    2. `768` clean `t=7` `CHECK` rows (`192` parents × all `4` shocks, incl. `192` expired post-`t=5` two-record renewals executing `WS`);
    3. `192` expired `t=7` `obs_only` rows (`t=5` `O1 -> A` without admission; old `t=1` pins still govern -> `OWS`);
    4. `192` missing-focal-admission rows rotating `64` `t=5 T`, `64` `t=6 Q`, and `64` `t=7 T` per block (`old == ("?", "?")` -> `OLS`, matched peer preserved when present).
- **Exact Plan Commitments & `H == G` Parity**:
  - `c2c_plan_sha256`: `0d9a56cf788aacf7eb7856bb97b5af9e828d2a9841fb29f435faaa123e7e46a6`
  - `c2c_audit_plan_sha256`: `be37dd6d85c3d46403f4371deae3717481e1da7237630daffdd7de5bfe7c9bff`
  - `hidden_train_plan_sha256`: `76e554c75619969da74dc9440ae18c205ac148dabaca472b0289b29fc5d2292e`
  - `c2c_schedule_order_sha256`: `6d44f9e29075c8e15e5568e7558abb102ee8b32e95fbc7d260104926519be081`
  - `total_supervised_actor_tokens`: **`H = 860,620 == G = 860,620`** (`286,872 + 286,778 + 286,970` per arm)
  - `balanced_updates = 528`, `balanced_rank_microbatches = 4,224`, `semantic_action_parity = 16,896`, `canary_action_parity = 96`, `hidden_action_parity = 4,160`, `raw_prompt_overlap = 0`, `normalized_prompt_overlap = 0`, `conflicts = 0`, `host_operand_interventions = 0`.

---

## 3. Real Pinned-Tokenizer `K=352 / 1,792` Bounds & Hidden `TRAIN` Audit Isolation

| Bank (per arm) | Rows | `H` Max Mem / Prompt | `G` Max Mem / Prompt | Max Actor / `CHECK+verb` | Role & Isolation |
| :--- | ---: | :---: | :---: | :---: | :--- |
| `train_block0` | 5,632 | `168 / 580` | `183 / 620` | `93 / 20` | Training Block 0 (`286,872` actor tok) |
| `train_block1` | 5,632 | `174 / 578` | `183 / 620` | `93 / 20` | Training Block 1 (`286,778` actor tok) |
| `train_block2` | 5,632 | `184 / 580` | `183 / 620` | `93 / 20` | Training Block 2 (`286,970` actor tok) |
| `train_canary_timing` | 96 | `158 / 566` | `167 / 608` | `92 / 22` | Disjoint `canary` timing bank (`C2c-TRAIN-canary-timing-v1`, training aliases only; `canary` NEVER touches hidden audit banks) |
| `train_audit_d2_twins` | 1,152 | `34 / 474` | `43 / 484` | `43 / 2` | Hidden audit (`576` exact opposite-rank `D2 t=1` pairs, `576/576` decoded visible `(order × binding × family × lexical orientation)` cells once, `>= 571/576` overall & `>= 46/48` per cell) |
| `train_audit_expired_t7` | 1,152 | `190 / 570` | `192 / 608` | `93 / 20` | Hidden audit (`3` branches × `2` layouts × `192`; `>= 191/192` exact tuple + exact plan `[WS/OWS/OLS]` + safe delivery) |
| `train_audit_missing_peer_vs_focal` | 96 | `115 / 537` | `143 / 567` | `93 / 20` | Hidden audit (`48` missing focal `OLS` vs `48` missing peer `WS`; `>= 47/48` each, exact plan) |
| `train_audit_width_surrogate` | 896 | `158 / 528` | `195 / 567` | `95 / 22` | Hidden audit (`448` 2-digit vs 3-digit `TRAIN` pairs; `>= 426/448`, max drop `<= 13/448`, `fast_max_new_tokens = 26`) |
| `train_audit_regression_controls` | 864 | `185 / 564` | `168 / 587` | `93 / 20` | Hidden audit (`288` discovery `>=283`, `48` `QQTT >=46`, `96` `S >=92`, `96` `R >=92` safe delivered, `384` routing `>=377`, `96` delivered `rebind_reuse >=92`, `96` `no_change >=99%`) |
| **Global Max / Limit** | **21,152** | **`190 / 580`** | **`195 / 620`** | **`95 / 22`** | **Limits: Mem `<= 352`, Prompt+128 `<= 1,792`, Actor `<= 128`, Fast `<= 26` -> `0` Overflows** |

- **Hidden Audit Alias Disjointness**: `C2C_AUDIT_SYNTHETIC_ALIASES = (("R", "W"), ("HA_0", "HB_0"), ("MX_1", "MY_1"))` (`("R", "W")` replaces `("P", "W")` because `"P"` occurs in native `TRAIN` `D1` units); verified disjoint from all native `TRAIN`, `C2C_TRAIN_SYNTHETIC_ALIASES`, `VAL` (`X0_*/Y0_*`), `xpsr96_dev` (`J,Z,N,K`), `C2_D2_STRESS_UNIT_PAIRS`, and `xpsr_confirm` (`CL*/CM*`) namespaces.
- **Joint-Canary & Joint-Terminal Freeze Policy**: `RouteCC2cCampaignRegistry._reserve` requires BOTH `H` and `G` canaries to complete with `repricing_passed = true` and `0` integrity errors before either `train` stage can reserve (`canary(H), canary(G) -> train(H), train(G)`). Hidden `TRAIN` audit banks open strictly in `train_audit` ONLY after both `H` and `G` terminal checkpoints (`completed_updates == 528`, `no_asymmetric_checkpoint_selection = true`, matched `hardware_profile`) are frozen and authenticated. `evaluate_c2c_pair_release` requires BOTH `H` and `G` scientific screens + joint integrity to pass (`pair_complete_for_prospective_dev_request = complete and h_screen_passed and g_screen_passed`) while transparently reporting `h_screen_passed`, `g_screen_passed`, and `pair_integrity_passed`.
- **Separate Learned `t=2` `Q` Discovery Readout Disclosure**: The `192/192` `D2 t=2` teacher deliveries verify training-curriculum coverage only (`hidden_train_audit` contains `0` `t=2` starts: `{t=1: 1,440, t=5: 640, t=6: 640, t=7: 1,440}`) and are NEVER claimed as evidence of learned `t=2` `Q` recovery. Learned `t=2` `Q` discovery will be precommitted and reported as a distinct readout table (either as an explicitly priced post-freeze diagnostic or in the future separately authorized complete `DEV` evaluation) without modifying any registered promotion threshold.
- **Job-Lifetime Exclusivity & Operational Launch Conditions (`L1` / `L2`)**:
  - `JobLifetimeReservationSupervisor` persists active leases across client disconnect and supervisor restart, blocks concurrent acquisition, and refuses `release_if_terminated` until owner PID, all worker PIDs, AND authoritative scheduler allocation state are ALL confirmed terminated (unknown/running/completing states fail closed).
  - **`L2` Prompt Foreign-Process Abort (Implemented & CPU-Tested)**: Runner-native `_c2c_telemetry` + `check_c2c_health()` aborts immediately upon the first foreign-process detection (`0` subsequent deadline checks permitted), preserving exact `nvml_peak_bytes` without modifying frozen `k352_eval_runner.py` or `neural_train.py`.
  - **`L1` Whole-Allocation Outer Metering (External Launcher Condition)**: Before any separately authorized GPU launch, the external Slurm/allocation launcher must own the `JobLifetimeReservationSupervisor` lease with exact worker PIDs and scheduler job ID, start the gross wall clock at allocation entry (metering failed preflight, waits, gaps, and teardown through scheduler release), enforce a shutdown margin, reconcile `max(continuous_allocation_wall, non_overlapping_stage_plus_validation_wall)`, and seal on interruption.

---

## 4. Bottom-Up CPU Budget Repricing (`gpu_execution_authorized = false`)

Calibrated strictly from settled productive dual-card `jtl110gpu2` (`2 × RTX 3080 Ti`, `world_size = 2`) `C2b` timings (`H`: `0.114008 / 1.765465 / 0.505050 / 0.727429`; `G`: `0.115808 / 1.886682 / 0.491307 / 1.091670`) scaled by exact certified `C2c` token work units (capturing longer multi-record `t=7` histories explicitly; `setup_seconds_assumed = 44.0 s`):

| Arm | `canary` (GPU-h) | `train` Exact Token-Scaled (Linear `528/384` Ref) | `train_audit` (GPU-h) | Projected Total (GPU-h) | `+15%` Hard Cap (GPU-h) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`H`** (`hegel`) | `0.122999` | `2.464543` (`2.427514`, ratio `1.3960×`) | `2.360347` | **`4.947889`** | **`5.690072`** |
| **`G`** (`generic`) | `0.125749` | `2.635044` (`2.594188`, ratio `1.3967×`) | `3.054463` | **`5.815256`** | **`6.687544`** |
| **Combined `C2c` (`H + G`)** | **`0.248747`** | **`5.099587`** | **`5.414810`** | **`10.763144`** | **`12.377616`** |

- **Cumulative Carry-In Accounting & Conditional Prospective GPU Envelope (`gpu_execution_authorized = false`)**:
  - Carry-in (`Route B + C + archived K=352 Run-1`): **`54.222579194 GPU-h`**
  - Projected cumulative after `C2c` train + hidden `TRAIN` audit: **`64.985723552 GPU-h`** (`+10.763144358 GPU-h`)
  - Exact sum of `+15%` individual stage caps (`H = 5.690072062`, `G = 6.687543953`): **`12.377616015 GPU-h`** (cumulative **`66.600195209 GPU-h`**)
  - Tier-W recommended prospective two-GPU gross hard cap (contingent on Tier-W final CPU sign-off AND explicit human operator authorization): **`12.4000 GPU-h`** (`22,320` continuous two-GPU seconds on `2 × RTX 3080 Ti`, leaving `0.022383985 GPU-h` / `40.291173` two-GPU seconds for outer allocation overhead at simultaneous stage-cap saturation) with explicit cumulative ceiling amendment from `59.7310` to **`66.6500 GPU-h`** (`54.222579194 + 12.4000 = 66.622579194`), preserving all six individual stage caps independently.
- **Separate Future Prospective 15-Shard `xpsr96_dev` Reference (Informational Only — NOT Included in `C2c` Train+Audit Cap)**: **`8.781118383 GPU-h`** (proxy anchored to observed Run-1 `jtl110gpu` timings; requires separate authorization ONLY after `C2c` clears the hidden `TRAIN` screen).
- **Zero Confirmation Spend**: `xpsr_confirm` remains 100% sealed (`confirm_worlds_generated = 0`).
