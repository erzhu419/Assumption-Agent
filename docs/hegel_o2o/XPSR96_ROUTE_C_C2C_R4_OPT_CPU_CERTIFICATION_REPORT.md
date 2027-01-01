# XPSR-96 Route C — Matched `C2c` `R4-OPT` (`c2c_v1_r4_opt_audit_batch12`) CPU Recertification Report

- **Protocol & Amendment**: `xpsr96_route_c_c2c_v1` / `c2c_v1_r4_opt_audit_batch12` (`0.0000 GPU-h` spent on CPU recertification; **`gpu_execution_authorized = false`**, **`HOLD_ALL_GPU`**, **`HOLD_DEV_CONFIRM`**)
- **Custody & Provenance**: `exposed_dev_informed = true`, `dev_openings = 0`, `val_used_in_training = 0`, `rloo_updates = 0`, `confirm_worlds_generated = 0`, `gpu_execution_authorized = false`, `_LAUNCH_PIN` (`docs/hegel_o2o/xpsr96_route_c_c2c_launch_manifest.sha256`) strictly **absent**
- **Published Real-Tokenizer R4 CPU Certificate**: `docs/hegel_o2o/xpsr96_route_c_c2c_cpu_certificate.json`
  - File SHA-256: `eb67f46a06796dde228dd528f179087cd00142cc9a723dc783b637f3df41b1a8` (pinned in `route_c_c2c_launcher.py:PUBLISHED_C2C_R4_CERTIFICATE_SHA256`)
  - `evidence_sha256`: `d925b7b6db9861f18633aefe8abd9c45802113bf9c4b375a4e5bdd05ee01ae76`
  - Real Pinned `Qwen3-4B-Instruct-2507` Tokenizer (`tokenizer_kind = "hf"`, `pinned = true`, `assets_verified = true`, `provenance_verified = true`, `snapshot_sha256 = dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9`, `tokenizer_sha256 = a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794`)
- **Preserved Historical R3 CPU Certificate & Report (Untouched)**:
  - `docs/hegel_o2o/xpsr96_route_c_c2c_r3_cpu_certificate.json`: `a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29` (byte-identical copy of R3 certificate)
  - `docs/hegel_o2o/XPSR96_ROUTE_C_C2C_CPU_CERTIFICATION_REPORT.md`: `03e764356ff7ffb07f89c14630554e93a710302a5c8b8dd8e130fd8eb2298388` (untouched)
- **Dataset Identity (`R4 == R3`)**: Verified on remote HPC CPU (`scheduleurm` task `t246096`, `node001`, `CUDA_VISIBLE_DEVICES=""`) that **18 / 18** serialized dataset banks (`9 H + 9 G`, `21,152` rows/arm), `cells`, `per_cell_stats`, `budget_repricing`, `c2c_plan_sha256` (`0d9a56cf...`), `c2c_audit_plan_sha256` (`be37dd6d...`), and `c2c_schedule_order_sha256` (`6d44f9e2...`) are **100% bit-for-bit identical** to R3 (`a7c0c22f...`), with full `load_c2c_cell_datasets(..., verify_semantics=True)` semantic reload passing on both `H` (`9/9`) and `G` (`9/9`).

---

## 1. File Closure & Exact SHA-256 Ledger (`0` Bytes Changed in `26` Frozen Modules + `route_c_c2c_data.py` + Decoder Helpers)

Within the 29-file `C2c` implementation closure (`current_c2c_implementation_files_sha256()`), **only 2 files** changed relative to R3 (`route_c_c2c_protocol.py` and `route_c_c2c_runner.py`); all `26` frozen `K=352` ancestor modules, `route_c_c2c_data.py`, and all three frozen decoder helpers (`neural_train.py`, `_g1_model.py`, `canary.py`) remain **100% byte-identical**.

| File | Role | Final Verified SHA-256 |
| :--- | :--- | :--- |
| `hegel_o2o/cross_domain_revision/route_c_c2c_protocol.py` | R4-OPT inference config (`_AUDIT_BATCH=12`, `_WIDTH_BATCH=8`, `1.73x` train / `1.25x` audit stress multipliers, `C2C_R3_CPU_TRAIN_ANCHOR_GPU_H`), stressed repricing & canary equivalence fields | `80c4e1ce1a909d8cb7f3790c7c7c07b4ff68116c9b777de3ba48a8720b498c23` |
| `hegel_o2o/cross_domain_revision/route_c_c2c_runner.py` | Unchanged `_MICRO=4` training; decoupled `_AUDIT_BATCH=12` / `_WIDTH_BATCH=8` inference; batch-4 vs batch-12/8 canary equivalence check; atomic per-update progress + 16-update NVML thermal telemetry | `0b2bda9fd26e975a93e791a8be50bba3cce1b5845cd3d2d75a27eb876e01369b` |
| `hegel_o2o/cross_domain_revision/route_c_c2c_launcher.py` | Single-use `option_r4_opt` amendment, 3-attempt archive chain (`t246043`, `t246081`, `t246088`), `0.206694000` idle reserve, pinned `PUBLISHED_C2C_R4_CERTIFICATE_SHA256`, cross-host `release-scheduler-reservation` / `release-lease` split, hashed GPU UUID binding | `3ed69ff7c46529bb109c5429e8c1f9db4d10c9d76c7d92926d89e84199815549` |
| `tests/hegel_o2o/test_xpsr96_route_c_c2c.py` | Protocol, runner, equivalence, stressed repricing, thermal telemetry, and 2-rank Gloo DDP suite (`57` tests) | `9cec05cea066abd22a5b151855a506e4586191a0246113215ec15af9731b1bdf` |
| `tests/hegel_o2o/test_xpsr96_route_c_c2c_launcher.py` | Launcher, R4-OPT archive/budget/boundary, R4 cert pin, dual-canary gate, and cross-host release suite (`273` tests) | `b7119c08d9d9fe97fc3cfb4db33ebdc23c9eb4d7514dd8f36e9afe23d901936c` |
| `docs/hegel_o2o/xpsr96_route_c_c2c_cpu_certificate.json` | Published real-tokenizer R4 CPU certificate (`t246096`, 29/29 exact impl match, 18/18 identical datasets to R3) | `eb67f46a06796dde228dd528f179087cd00142cc9a723dc783b637f3df41b1a8` |
| `docs/hegel_o2o/xpsr96_route_c_c2c_r3_cpu_certificate.json` | Historical R3 CPU certificate preserved verbatim | `a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29` |
| `docs/hegel_o2o/XPSR96_ROUTE_C_C2C_CPU_CERTIFICATION_REPORT.md` | Historical R3 report (untouched) | `03e764356ff7ffb07f89c14630554e93a710302a5c8b8dd8e130fd8eb2298388` |

---

## 2. Scientific & Engineering Scope of `R4-OPT` (Per Tier-W Run-3 Ruling)

1. **Zero Training-Dynamics Perturbation (`_MICRO = 4` Unchanged)**:
   - Training schedule (`528` updates, `16,896` presentations/arm, `batch_size = 32`, `micro_batch_size = 4`, `lr = 5e-5 -> 1e-5`, `warmup = 22`, `constant_until = 440`, `fp16`, `0.35 / 0.40 / 0.25` weights, `seed = 1001`) and optimizer/RNG trajectories remain **100% invariant**.
   - Adds rank-0 atomic per-update progress logging (`completed_updates`) and 16-update NVML thermal/clock/power/throttle telemetry (`C2C_TRAIN_PROGRESS_INTERVAL = 16`) without writing mid-train checkpoints or changing RNG/optimizer state.
2. **Inference-Only Audit Batch Decoupling + Built-In Canary Equivalence Proof**:
   - Decouples inference-only closed-loop audit batching (`C2C_AUDIT_BATCH_SIZE = 12`) and width-surrogate batching (`C2C_WIDTH_BATCH_SIZE = 8`) from `_MICRO = 4` without modifying frozen decoder helpers (`neural_train.py`, `_g1_model.py`, `canary.py` — hashes verified and bound into the R4-OPT manifest).
   - Inside both `H` and `G` `canary` stages, replays the timing audit slice under both reference batch-4 (`C2C_REFERENCE_AUDIT_BATCH_SIZE = 4`) and optimized batch-12/8, enforcing exact greedy token/action/integrity parity (`canary_equivalence_passed == True`, `canary_equivalence_mismatch_count == 0`, `canary_audit_integrity_errors == 0`, `reference_audit_integrity_errors == 0`, `overflow_skips == 0`) before training can be admitted.
3. **Thermal-Stressed Repricing Admission Gate (`1.73x` Train / `1.25x` Audit)**:
   - Replaces raw cold-canary linear extrapolation (which caused Run-3 `H train` thermal timeout) with stressed admission repricing:
     - `train_stressed_proj_gpu_h = max(train_proj_gpu_h * 1.73, C2C_R3_CPU_TRAIN_ANCHOR_GPU_H[cell])` (`H >= 2.464542768`, `G >= 2.635043936`)
     - `train_audit_stressed_proj_gpu_h = train_audit_proj_gpu_h * 1.25`
   - Dual-canary launcher gate independently recomputes both stressed projections from HMAC-authenticated receipts, verifies all integer-zero integrity/equivalence counters, and requires the remaining wall clock before the gross watchdog deadline (`gross_cap - 35 s`) to exceed the combined stressed projection for `H + G` before admitting either `train` stage.
4. **Cross-Host `scheduleurm` Release Split & Hashed Device Identity**:
   - Decouples controller-side reservation release (`release-scheduler-reservation`, requiring zero worker `.hex` keys and emitting SHA-256-authenticated `release_evidence`) from worker-side lease retirement & local HMAC sealing (`release-lease --out-dir --release-evidence`).
   - Enforces hashed physical GPU UUID binding (`expected_gpu_uuid_sha256s`, zero raw GPU UUID literals anywhere in tracked code, manifests, certificates, or reports) and `RTX 3080 Ti` model verification.

---

## 3. Exact `0.0000` Extra GPU-h Accounting & R1–R3 Idle Capacity Reserve

All prior debits are verified against archived post-release reconciliations and `scheduleurm` queue logs with **zero double-counting**:

| Budget Component | Exact GPU-h | Basis / Cryptographic Binding |
| :--- | ---: | :--- |
| Original protocol carry-in (`Route B + C + K352 Run-1`) | `54.222579194` | `PRIOR_CUMULATIVE_CARRY_IN_GPU_H` |
| Archived Run-1 (`t246043`, lease `04aff4e6...`) | `0.126520904` | Post-release file SHA-256 `4addd374...` |
| Archived Run-2 (`t246081`, lease `33add743...`) | `0.127348746` | Post-release file SHA-256 `be7038ed...` |
| Archived Run-3 (`t246088`, lease `7d81cb20...`) | `2.034887919` | Post-release file SHA-256 `9bcac091...` (`receipt 51df10e4...`) |
| **Subtotal — Archived Sealed Task Debits (`R1+R2+R3`)** | **`2.288757569`** | All 3 archived attempts verified in `archived_prior_attempts` |
| Verified R1–R3 non-overlapping idle reservation holds | `0.206694000` | `R1 82.096347 s (0.045609082) + R2 93.600290 s (0.052000162) + R3 196.350792 s (0.109083774) = 372.047429 s = 0.206693017 -> 6dp ceil 0.206694000` |
| **Total Archived Prior Debit (`Tasks + Idle Reserve`)** | **`2.495451569`** | `AMENDED_OPTION_R4_OPT_ARCHIVED_PRIOR_DEBIT_GPU_H` |
| **Effective Carry-In (`54.222579194 + 2.495451569`)** | **`56.718030763`** | `AMENDED_OPTION_R4_OPT_EFFECTIVE_CARRY_IN_GPU_H` |
| Combined C2c Gross Hard Cap (unchanged from Option B2) | `13.400000000` | **`0.0000 GPU-h` extra authorization requested** |
| Combined Cumulative Ceiling (unchanged from Option B2) | `67.650000000` | `54.222579194 + 13.400000000 = 67.622579194 <= 67.650000000` |
| **Active Run-4 Gross Hard Cap (`13.4000 - 2.495451569`)** | **`10.904548431`** | `19,628.187176 s` dual-GPU wall (watchdog `19,593.187176 s` w/ `30 s + 5 s` reserve) |
| Non-additive Arm Caps (`H` / `G`) | `5.35` / `5.45` | `H: 0.25 / 2.75 / 2.40 / 5.35`, `G: 0.25 / 2.85 / 2.40 / 5.45` (`sum = 10.800000000`, leaving **`153.1871758 s`** pre-watchdog slack) |

---

## 4. Verification Record (Remote HPC CPU `pytest -W error` + Tier-L Pass 1–3 & Transparent Disclosure)

1. **Real-Tokenizer R4 CPU Certification (`scheduleurm` `t246096`, `node001`, `0.0000 GPU-h`)**:
   - Executed `certify-cpu` (`require_pinned=True`, `CUDA_VISIBLE_DEVICES=""`) against exact `route_c_c2c_protocol.py` (`80c4e1ce...`) and `route_c_c2c_runner.py` (`0b2bda9f...`).
   - Verified `eb67f46a...`, `18/18` bit-identical dataset banks vs R3 (`a7c0c22f...`), and `load_c2c_cell_datasets(..., verify_semantics=True)` PASS for `H` (`9/9`, `21,152` rows) and `G` (`9/9`, `21,152` rows).
2. **Final Full Remote HPC CPU `pytest -W error` (`scheduleurm` `t246102`, `node002`, `0.0000 GPU-h`)**:
   - Cryptographically verified all `8/8` file SHA-256s via `sha256sum -c -` inside the task before test execution.
   - Command: `pytest -W error -p no:cacheprovider -q tests/hegel_o2o/test_xpsr96_route_c_c2c_launcher.py tests/hegel_o2o/test_xpsr96_route_c_c2c.py tests/hegel_o2o/test_xpsr96_k352_eval.py::test_frozen_closure_and_checkpoint_lineage`.
   - Result: **`331 passed in 778.18s (0:12:58)`** (`0` failed, `0` warnings, `0` skipped).
3. **Independent Local Forensic Audit (`Tier-L` Read-Only Codex `gpt-6.3-astra @ ultra`, 3-Pass Hard Milestone Cap Reached)**:
   - **Pass 1/3** (`50_codex_r4_opt_audit_p1_report.md`): Passed all scientific/inference/repricing/custody checks; flagged `4 P0, 3 P1, 1 P2` -> Fix Cycle 1 (`t246095`: `318 passed`).
   - **Pass 2/3** (`54_codex_r4_opt_audit_p2_report.md`): **`route_c_c2c_protocol.py` (`80c4e1ce...`), `route_c_c2c_runner.py` (`0b2bda9f...`), `P0-2`, `P1-2`, `P1-3`, and `P2-1` ALL CLOSED**; 4 launcher-only items (`P0-1`, `P0-3`, `P0-4`, `P1-1`) -> Fix Cycle 2 (`t246099`: `273 passed`, zero edits to `protocol`/`runner`/`test_c2c`).
   - **Pass 3/3 FINAL** (`58_codex_r4_opt_audit_p3_report.md`): Verified **`8/8` SHA-256s**, `P0-1` **CLOSED**, `P0-4` **CLOSED**, `R4-CERT-PIN` **CLOSED**, R4 cert integrity (`29/29` impl, `18/18` banks), absent `_LAUNCH_PIN`, and zero raw GPU UUIDs. Two narrow controller-CLI edge items remained open in `route_c_c2c_launcher.py` and are **disclosed verbatim below** (with full Pass-3 report and Neon triage `59_neon_r4_opt_pass3_triage.md` attached for Tier-W ruling):
     - **Disclosed Item `P0-3` (Controller CLI Flag Omission Edge)**: `release-scheduler-reservation` permits omitting `--gpu-indices` (recording `gpu_idle_verified=False`) or passing a subset (`--gpu-indices 0` for a 2-GPU allocation), and worker `release-lease --out-dir --release-evidence` does not re-probe all `outer["gpu_indices"]` when leased. *Mitigation / Threat-Model Note*: Zero effect on training, inference, repricing, custody, or budget math (`run_c2c_campaign` reaps workers prior to exit and `release_c2c_lease` verifies all `owner_pid`/`worker_pids` dead via `_posix_alive`); mandatory Run-4 controller release CLI explicitly passes `--gpu-indices 0 1 --owner-pid <opid> --worker-pids <w0> <w1>`, verifying both GPUs via remote `nvidia-smi -i 0,1`.
     - **Disclosed Item `P1-1` (Out-of-Band Reservation Multi-Fault Recovery Edge)**: `release-scheduler-reservation` reads `--reserve-until-file` from CLI or `task["reserve_until_file"]` without falling back to `owned["until_file"]`; only if a reservation was created out-of-band without `task["reserve_until_file"]` AND `--reserve-until-file` is omitted AND the controller crashes in the sub-millisecond window between `release-node` and atomic `_publish_once` AND a successor reservation arrives immediately would timestamp recovery lack the marker. *Mitigation*: Run-4 always submits with `scheduler.py submit --reserve-node jtl110gpu2 --reserve-until-file <marker>` (populating `task["reserve_until_file"]`) AND explicitly passes `--reserve-until-file <marker>` to `release-scheduler-reservation`.
   - **Zero GPU Execution Claimed**: All GPU execution (`Run-4`, `xpsr96_dev`, `xpsr_confirm`, `D4`, `RLOO`) remains strictly **HELD** pending Tier-W R4 CPU certification sign-off (including explicit guidance on whether operational controller CLI flags suffice or a tiny launcher-only guard is required for `P0-3`/`P1-1`) AND explicit human operator authorization.
