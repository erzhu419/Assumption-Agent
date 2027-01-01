# XPSR-96 Route C Matched C2c — Option `R5-OPT-B12-SYMM` CPU Certification Report

**Status**: `CPU_CERTIFIED_PENDING_TIER_W_CLOSURE | HOLD_ALL_GPU | HOLD_DEV_CONFIRM`  
**Branch**: `feat/hegel-o2o-universal` · **Base**: `885e2a8a2bb6a643fe629720e8d5a0dbcc044f69`  
**GPU Spent for R5 Certification**: `0.000000000 GPU-h` · **Launch Pin**: ABSENT (`gpu_execution_authorized = false`)  
**Protected Splits**: `dev_openings = 0`, `val_used_in_training = 0`, `rloo_updates = 0`, `confirm_worlds_generated = 0`

---

## 1. Executive Summary & Prospective Policy Definition (`R5-OPT-B12-SYMM`)

Following Tier-W's Run-4 ruling (`RATIFY_RUN4_EXCLUSIVE_DEBIT_AND_ARCHIVE | FAIL_R4_EXACT_EQUIVALENCE_AND_STRESSED_ADMISSION | GO_R5_OPT_B12_SYMM_TRAIN_ONLY_CPU_RECERTIFICATION | HOLD_ALL_GPU | HOLD_DEV_CONFIRM`) and explicit operator approval to prepare Option 1 (`R5-OPT-B12-SYMM`) on CPU first, this release implements and certifies a separately versioned prospective symmetric `12/8` inference policy while preserving 100% of the frozen training curriculum, 18 dataset banks, 26 frozen K352 modules, 3 decoder helpers, and historical R3/R4 artifacts.

### 1.1 Pinned R5 Policy, Grouping, and Replay Identifiers
Pinned identically across `C2C_INFERENCE_CONFIG`, launch manifest, campaign registry, per-cell ledgers, stage receipts, pair-release checks, and outer launcher:

| Field | Pinned Value |
|---|---|
| `amendment_id` | `c2c_v1_r5_opt_b12_symm` |
| `policy_version` | `r5_opt_b12_symm_v1` |
| `grouping_policy_version` | `homogeneous_kind_stable_order_no_length_sort_v1` |
| `canary_replay_version` | `dual_same_policy_12_8_replay_v1` |
| `train_micro_batch_size` | `4` (unchanged `_MICRO = 4`, `528` updates, `16,896` presentations/arm) |
| `audit_batch_size` / `width_batch_size` | `12` / `8` (per rank, symmetric for `H` and `G`) |
| `homogeneous_control_grouping` | `true` (`discovery`: 288 -> 12x24, `settlement`: 192 -> 8x24, `routing`: 384 -> 16x24) |
| `sort_by_prompt_length` | `false` (strictly preserves original bank index order; restores by exact `(bank, index)`) |
| `cross_batch_b4_equivalence_enabled` | `false` (legacy R4 equivalence keys strictly rejected on R5) |
| `canary_replay_passes` | `2` (fresh host/KV reset, adapter SHA-256 verified before/between/after, 96/96 exact agreement, 0 integrity errors, 0 full-command truncations; 26-token width rules preserved separately) |
| `pricing_sweep_rule` | `slower_of_two_canonical_sweeps` (both sweeps charged to canary; full audit extrapolated from `max(pass1_seconds, pass2_seconds)` using certified work denominator) |
| `train_stress_multiplier` / `audit_stress_multiplier` | `1.73` (floored by R3 CPU anchor `H=2.464542768`, `G=2.635043936`) / `1.25` |
| `C2C_NVML_LIMIT_BYTES` / `C2C_MARGIN_SECONDS` | `9,500,000,000` bytes / `30.0` s |

---

## 2. Exact Accounting, External Planning Reserves & External Controller Stop Bounds

All signed historical charges remain immutable (zero double-counting). Both external planning holds are carried in explicit, separate `external_planning_reserves` fields alongside the posted signed balances, and enforced down to `±0.000000001 GPU-h`:

| Accounting Quantity | Exact Decimal (`GPU-h`) | Notes |
|---|---:|---|
| Ratified pre-C2c carry-in (`K352` closed) | `54.222579194` | Unchanged |
| Archived R1–R3 task debits (`t246043`, `t246081`, `t246088`) | `2.288757569` | `0.126520904 + 0.127348746 + 2.034887919` |
| Archived R1–R3 idle holds adjustment | `0.206694000` | Pinned once (`t246043/t246081/t246088`) |
| Archived Run-4 exclusive debit (`t246107`, `382.205976274 s`) | `0.212336654` | Ratified permanent debit |
| **Posted immutable prior C2c / effective carry-in** | **`2.707788223` / `56.930367417`** | Signed Run-4 post-release basis |
| External reserve 1: R1–R3 pre-gate hold | `0.002808000` | Separate explicit reserve |
| External reserve 2: Run-4 start clock gap (`0.121186199 s`) | `0.000067326` | Separate explicit reserve |
| **Total external planning reserves** | **`0.002875326`** | Never double-booked into signed Run-4 |
| **Planning prior C2c / planning carry-in** | **`2.710663549` / `56.933242743`** | Conservative planning basis |
| Prospective R5 amendment (`+1.5000` ceiling increase) | `14.900000000` / `69.150000000` | Combined C2c / cumulative ceiling |
| **R5 active gross hard cap** | **`12.180000000`** | `21,924.000000000 s` dual-GPU wall |
| **Max planned combined / cumulative at gross cap** | **`14.890663549` / `69.113242743`** | Strict headroom under `14.9000 / 69.1500` |
| `H` caps (`canary / train / train_audit / total`) | `0.25 / 2.75 / 3.20 / 5.95` | Arm total always binds; no cross-arm borrowing |
| `G` caps (`canary / train / train_audit / total`) | `0.25 / 2.85 / 3.20 / 6.10` | `H + G = 12.05 GPU-h = 21,690 s < 21,824 s` |
| External release & poll/clock reserve | `90.0 s + 10.0 s = 100.0 s` | Includes `35.0 s` internal watchdog reserve |
| **Latest external stop trigger (`2 GPUs`)** | **`21,824.000000000 s`** | Enforced in launcher watchdog, admission (`H->G` incl. `G` floor `2.635043936` + dual canary), and independent `supervise_c2c_scheduler_allocation` controller |

---

## 3. Real-Tokenizer CPU Certification & 18-Bank Identity Proof (`HPC t246109`)

Executed on `zhengliang-hpc` (`node002`, `CUDA_VISIBLE_DEVICES=""`, `scheduleurm` task `t246109`, `exit 0`) against the pinned local `Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` tokenizer (`require_pinned=True, allow_synthetic_tokenizer=False`):

- **Published R5 Certificate**: `docs/hegel_o2o/xpsr96_route_c_c2c_cpu_certificate.json`
  - File SHA-256: `4a73e56049e8a6650409523189f63094c827cfb61cd186627213b976cd27a244` (pinned in `route_c_c2c_launcher.py:PUBLISHED_C2C_R5_CERTIFICATE_SHA256`)
  - `evidence_sha256`: `5c88c52c411df0b733a380b76ae23bd69d796f5aedb0c3f6adcc5f5a28910f31`
  - `passed = true`, `synthetic = false`, `tokenizer.pinned = true`, `gpu_execution_authorized = false`
- **Historical Preservation**:
  - Preserved R3 certificate `docs/hegel_o2o/xpsr96_route_c_c2c_r3_cpu_certificate.json`: `a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29` (byte-identical)
  - Preserved R4 certificate `docs/hegel_o2o/xpsr96_route_c_c2c_r4_cpu_certificate.json`: `eb67f46a06796dde228dd528f179087cd00142cc9a723dc783b637f3df41b1a8` (byte-identical, committed)
  - Preserved R3 & R4 certification reports (`03e76435...`, `eaf4259b...`): byte-identical
- **18/18 Bank Digest & Invariant Equality vs BOTH R3 and R4**:
  - `18/18` banks (`9 H + 9 G`, `21,152` rows/arm), `protocol`, `schedule`, `tokenizer`, `c2c_schedule_order_sha256`, `per_cell_stats`, `matching_audit`, `budget_repricing`, and `cells` are **100% bit-identical** to both R3 and R4.
  - Only `route_c_c2c_protocol.py` and `route_c_c2c_runner.py` changed within the 29-module `implementation_files_sha256` closure (`27/29` unchanged, including `route_c_c2c_data.py` and all `26` frozen K352 modules).
- **Full Semantic Reloads (`verify_semantics=True`)**:
  - `H`: **PASS** (`9` banks, `21,152` rows)
  - `G`: **PASS** (`9` banks, `21,152` rows)

---

## 4. Verification Summary (Full HPC `pytest`, Native `jtl110gpu2` Archive HMAC Chain & Bounded Tier-L Audit)

### 4.1 Final HPC Full Regression Suite (`t246114`, `node002`, `pytest -W error -v`)
- Verified `11/11` exact SHA-256 checksums before execution.
- Command: `pytest -W error -p no:cacheprovider -v tests/hegel_o2o/test_xpsr96_route_c_c2c_launcher.py tests/hegel_o2o/test_xpsr96_route_c_c2c.py tests/hegel_o2o/test_xpsr96_k352_eval.py::test_frozen_closure_and_checkpoint_lineage`
- Result: **`411 passed in 803.18s (0:13:23)`** (`0` warnings, `0` skipped, `0` failed).
- New R5 coverage includes:
  - Uneven/shrinking active groups, mixed lengths, left padding, attention masks, `position_ids`, EOS & KV cache selection (`_select_cache`), constrained turns, width boundaries (`26` vs `128`), homogeneous interleaved `regression_controls` partitioning (`12/8/16` groups of `24`), 12-per-rank control fixtures, output scatter + duplicate/missing/swapped-row rejection, and controlled-logit contrast across alone/homogeneous/padded/mixed batches.
  - Dual same-policy replay mismatch injection (`discovery[5]` delivery change), adapter mutation before/between/after, shape-histogram drift, full-command truncation vs valid 26-token width stop, missing/Boolean/negative counters, strict rejection of legacy R4 equivalence flags on R5, stale receipts, `±0.000000001` posted & planning budget boundaries, `H->G` mandatory `G` training floor (`2.635043936`) + fresh pre-dispatch elapsed check.
  - 4-attempt R1–R4 archive chain & 21-way Run-4 tampering suite preserving Run-4's failed witness, quarantined H canary, distinct inner completed H ledger vs outer `stage_failed`, absent G ledger & terminals, released lease, consumed R4-OPT marker, and release evidence.
  - Single common earliest exclusive start (`reservation_start_epoch <= allocation_start_epoch`, including `created_at`/`submitted_at` preceding `ready_gate`), authoritative release (`>= alloc_end_epoch`), failed production R5 preflight 2-GPU `[0, 1]` idle verification, `.owner.json` crash recovery, and independent controller `supervise_c2c_scheduler_allocation` / `supervise-allocation` (live sleeping child canceled at `21,824 s`, released within `21,924 s`, plus delayed/timeout `show` cancellation tests).
  - Real 2-rank Gloo end-to-end R5 success (`H/G canary -> train -> train_audit -> evaluate_c2c_pair -> release`) and failure (`token_diff` quarantine + zero SIGKILL/unreaped + release) campaigns.

### 4.2 Native `jtl110gpu2` Read-Only R1–R4 Local-Key HMAC Chain Verification
- Executed read-only (`CUDA_VISIBLE_DEVICES=""`, zero disk mutation, throwaway `/tmp` staging immediately cleaned) on `erzhu419-Super-Server` (`jtl110gpu2`) using the final `route_c_c2c_launcher.py` (`44da7a4d...`) against live private `.hex` keys:
  - `ARCHIVED_ATTEMPTS=t246043,t246081,t246088,t246107`
  - `R5_CERT_SHA256=4a73e56049e8a6650409523189f63094c827cfb61cd186627213b976cd27a244`
  - `R5_MARKER_ABSENT=True`, `R4_MODELS_ABSENT=True`
  - `JTL110GPU2_NATIVE_R1_TO_R4_LOCAL_KEY_HMAC_CHAIN_VERIFIED=PASS`

### 4.3 Bounded Tier-L Audit Closure (3 / 3 Passes, `P0 = NONE · P1 = NONE`)
- **Pass 1**: Passed Items 2 & 3 (`protocol.py`, `runner.py`, homogeneous grouping, dual replay, pricing, R5 cert); flagged `P0-1` (`_reservation_start` `elif` with `ready_gate`), `P1-1` (preflight failure 2-GPU verification), `P1-2` (`H->G` `G` floor & pre-dispatch recheck), `P1-3` (independent controller supervisor rehearsal), and `P1-4` (commit R4 cert).
- **Pass 2 (diff-only)**: `P0 = NONE`; closed `P0-1`, `P1-1`, `P1-2`, `P2-watchdog`, `Closure Integrity`; narrowed `P1-3` to pre-cancel blocking `show` and `P1-4` to staging full R4 cert blob.
- **Pass 3/3 (FINAL narrow closure)**: `P0 = NONE`; closed `P1-4` (`253,441` bytes staged matching `eb67f46a...`) and `Closure Integrity` (`26/26` frozen K352 modules, `3/3` decoder helpers, `protocol/runner/data`, R3/R4/R5 certs, `_LAUNCH_PIN` absent).
- **Transparent `P2` Disclosure (`P2-R5-SHOW-FLOOR`)**: `route_c_c2c_launcher.py:3003` enforces `timeout_seconds=max(.1, min(10., float(budget)))` on the default `_scheduleurm("show", ...)` call, meaning a poll starting within the final `0.10 s` before `21,824.00 s` can delay timeout-triggered cancellation by at most `0.05–0.10 s` (`100×` smaller than the `10.0 s` `clock_poll_uncertainty_seconds` reserve inside `21,924 - 21,824 = 100 s`). Disclosed transparently as non-blocking `P2`.

---

## 5. Final Release SHA-256 Hash Manifest

| File | SHA-256 | Status |
|---|---|---|
| `hegel_o2o/cross_domain_revision/route_c_c2c_protocol.py` | `53c5112bc6ce630ee5512fdfd7de9676faf1dfbc5c68193036cc80a9a8583368` | Updated (R5) |
| `hegel_o2o/cross_domain_revision/route_c_c2c_data.py` | `49cf3e005ab5f061240d62d7fdb6c7658ae729c2654b8eeaf558a79dc67a4fa6` | Unchanged (0 B diff) |
| `hegel_o2o/cross_domain_revision/route_c_c2c_runner.py` | `3091fffa53f5cd5ece913219b18c754b0c7ec6f213d0a24a4c70de769ed30586` | Updated (R5) |
| `hegel_o2o/cross_domain_revision/route_c_c2c_launcher.py` | `44da7a4dadc68a3c86d7b9b5216009ecd41df8da67a059d315bbd111d2dff1f4` | Updated (R5) |
| `hegel_o2o/cross_domain_revision/neural_train.py` | `59e35be377929ecdf36915f144c8c21702a72ef6a70c19bd9e42978dee86f05c` | Unchanged (0 B diff) |
| `hegel_o2o/_g1_model.py` | `de295100a32b74d7337df17dde5fd24e688ede5cc8725ff361f0b1c444bbe71c` | Unchanged (0 B diff) |
| `hegel_o2o/canary.py` | `60b728d736884fdfb552de068435c2f1e4147b185964b6165dd1921975194485` | Unchanged (0 B diff) |
| `tests/hegel_o2o/test_xpsr96_route_c_c2c.py` | `c58887e6990edfec4df36f4310ec066cb2b6fefb685a6c942867b75a7b457aa4` | Updated (R5) |
| `tests/hegel_o2o/test_xpsr96_route_c_c2c_launcher.py` | `63a014aa37bd7f3c8ec4ac9aed44a2ea607417329000818cfe032d28fbf91f9b` | Updated (R5) |
| `docs/hegel_o2o/xpsr96_route_c_c2c_r3_cpu_certificate.json` | `a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29` | Preserved (0 B diff) |
| `docs/hegel_o2o/xpsr96_route_c_c2c_r4_cpu_certificate.json` | `eb67f46a06796dde228dd528f179087cd00142cc9a723dc783b637f3df41b1a8` | Preserved (archived) |
| `docs/hegel_o2o/xpsr96_route_c_c2c_cpu_certificate.json` | `4a73e56049e8a6650409523189f63094c827cfb61cd186627213b976cd27a244` | Published (R5) |
| `docs/hegel_o2o/XPSR96_ROUTE_C_C2C_CPU_CERTIFICATION_REPORT.md` | `03e764356ff7ffb07f89c14630554e93a710302a5c8b8dd8e130fd8eb2298388` | Preserved (0 B diff) |
| `docs/hegel_o2o/XPSR96_ROUTE_C_C2C_R4_OPT_CPU_CERTIFICATION_REPORT.md` | `eaf4259b6f960e363a62dd0a7d605e2f520373ad3e0dfbfabeb4793c57fc6a6f` | Preserved (0 B diff) |

---

## 6. Strict Hold Statement
This CPU certification grants **ZERO** GPU execution authority. No production dry run, no launch pin, and no GPU submission have been executed. Production Run-5 remains strictly **`HOLD_ALL_GPU | HOLD_DEV_CONFIRM`** pending independent Tier-W CPU closure AND explicit final operator authorization of the exact commit, amendment (`c2c_v1_r5_opt_b12_symm`), host (`jtl110gpu2`, verified physical UUID digests matching Run-4), active cap (`12.1800 GPU-h`, external stop `<= 21,824 s`), and single-use marker.
