# Universal Hegel Machine (`Hegel-O2O`, Route A) — Gate G0 Verification & Qualification Report (Round 2 Closeout)

> **Branch**: `feat/hegel-o2o-universal` | **Blueprint**: [HEGEL_O2O_UNIVERSAL_BLUEPRINT.md](./HEGEL_O2O_UNIVERSAL_BLUEPRINT.md) (v1.1)  
> **Gate G0 Status**: **FULLY QUALIFIED (`8/8` DISTINCT PHYSICAL GPUs + `2/2` 64-CORE CPU NODES + `450/450` TESTS + `0` D3 DEFECTS + `P0=0, P1=0`)**  
> **Raw Hardware Evidence**: All 10 qualifying raw JSON reports (`8` GPU + `2` CPU) are archived directly in [`docs/hegel_o2o/g0_hardware_reports/`](./g0_hardware_reports/) so `canary.cluster_g0_qualified(cards, cpus, expected_digests=...)` is 100% reproducible directly from `HEAD`.

---

## 1. Software Substrate, Tier-1 & Tier-2 Closure Summary

All production code and tests live strictly inside `hegel_o2o/` (15 modules) and `tests/hegel_o2o/` (14 test modules + `pytest.ini`), with **0 bytes modified** outside those directories and `docs/hegel_o2o/` (`0` bytes in frozen `Hegel Machine/` or any sibling worktree; D4 strictly sealed).

### 1.1 Automated Verification Summary (Round 2 Closeout)
- **`PYTHONDONTWRITEBYTECODE=1 pytest -W error tests/hegel_o2o/`**: **`450 passed, 0 warnings, 0 skipped`** (`13.37s`; expanded `116 -> 256 -> 368 -> 391 -> 450`).
- **Tier-2 Reproducer (`Hegel_O2O_G0_Tier2_Probes.py --require-d3-fixes`)**: **Exit code `0`** (`D3 issues reproduced []`, `rebuild True` everywhere).
- **Companion Reference Oracles (`Hegel_O2O_G0_Oracles.py`)**: **`14/14 passed`** (`0.33s`).
- **Round 2 Clean `read-only` Codex `gpt-6.3-astra @ ultra` Verification Audit**: **`Verdict: PASS` (`P0: 0`)**, followed by immediate closure of all 3 minor P1 boundary polish items (`P0: 0, P1: 0`).

### 1.2 Tier-2 Blocker Closure (`G0-R1`, `G0-R2`, `G0-R3`) & Canary Hardening
1. **`G0-R1` — Immediate Single-Probe Joint Quarantine & Selective Recovery** (`hegel_o2o/kernel.py`, `hegel_o2o/domains/d3_dynamics.py`):
   - Added journaled temporary suspension `HegelKernel.suspend(target_id, reason)` with monotonic negative-finding precedence (`suspension < revocation < refutation`), reproduced identically by `_replay()` and `full_rebuild_verify()`.
   - Every paid D3 probe is immediately compared against the installed composite `predict(law) + sensor`. On discrepancy before 2 distinct lags (including final budget `1/10`), `joint.readout` is immediately suspended (leaving `joint.readout`, `forecast`, and `controller` ungrounded and `SUSPECT`) ONLY when `joint.readout`'s proof bindings match the active `(law, sensor)` versions (`P1-01` rollback guard). Candidate roots (`sensor.zero`, `law.memoryless`) remain unresolved until localized, unaffected alternate support (`law.zero_lag`, `fallback`, `fallback.client`) stays grounded, and the paid-trial buffer is preserved across temporary suspension.
   - In `confounded` shifts, completing all 3 probes upgrades `"suspension"` -> `"refutation"` (`NodeStatus.REFUTED`). In `mechanism` shifts, verified lift of `law.memoryless` advances temporarily suspended `joint.readout` -> `v2` (and `forecast`/`controller` -> `v2`), while independently refuted or revoked nodes remain permanently excluded from renewal.
2. **`G0-R2` — Unified Exact D3 Certification Property & Complete Mandatory Suite Replay** (`hegel_o2o/schema_lift.py`, `hegel_o2o/domains/d3_dynamics.py`):
   - Unified `d3_schema_fixture(tau: Fraction = Fraction(0))` to default exact equality (`tau = 0`), matching the live D3 verifier (`y == t.observed`), while keeping explicit nonnegative `tau` configurable for standalone tolerance-margin tests.
   - `D3Dynamics._verify_lift` now validates `isinstance(program, SchemaAST)`, runs exact `schema_fixture().verify_live(...)`, replays the **complete mandatory live intervention suite** (`minus`, `plus`, AND `baseline`) with exact agreement `predict(program, t) + sensor == t.observed`, verifies all non-sentinel clients, and runs multi-step history rollouts across `mandatory + trials + paid` BEFORE certifying `v2` or renewing dependents. The zero-lag `1/8`-biased candidate is cleanly rejected (`accepted False, version 1, controller grounded False`); the unbiased stateful AST passes and immediately yields `env.verify() -> BOUNDED_PASS`.
3. **`G0-R3` — Uniform Pre-Charge Public Validation & Uniform Billing** (`hegel_o2o/domains/d3_dynamics.py`):
   - `D3Dynamics.decode_witness` checks ONLY public target membership, key set, tuple arity, scalar types, and 64-bit bounds (never consulting hidden `_fixed_lag` / `_intervention`).
   - Hidden intervention scope is validated inside `_check_witness` AFTER `HegelKernel.refute` reserves and bills `"verify"` (`1/20`) once, returning uniform `False` and identical `Fraction(1, 20)` spend across `mechanism` and `confounded` regimes. Verified D1 and D2 `decode_witness` also never read hidden instance state.
4. **Canary Validation Hardening** (`hegel_o2o/canary.py`):
   - `_check_checkpoint`: Restored state is checked bit-exact (`rtol=0, atol=0`). Post-step comparison checks `optimizer["param_groups"]`, `scaler`, integer/boolean/string metadata, Adam `"step"` tensors, and any non-moment tensors strictly (`rtol=0, atol=0`), restricting `rtol=1e-4, atol=1e-6` strictly to floating-point `adapter` weights and AdamW moment buffers (`exp_avg`, `exp_avg_sq`, `max_exp_avg_sq`).
   - `_snapshot`: Excludes ONLY HuggingFace download metadata (`.cache/huggingface/download` and `.cache/huggingface/.gitignore`), validates presence of required loader-consumed files (`config.json`, tokenizer file, and either `model.safetensors`/`pytorch_model.bin` or `model.safetensors.index.json` + all referenced shards — always validating `model.safetensors.index.json` whenever present), and preserves the exact `dadfa946b81c...` digest on valid snapshots.
   - `_measurements_ok` / `_g0_qualified` / `cluster_g0_qualified`: Enforces valid & uniform `decode_batch_size` across all 8 cards, requires `100%` successful updates & `0` skips on BF16 (`>= 80%` on FP16, rejecting `1/10`), and supports explicit `expected_digests` release pinning.

---

## 2. Real Cluster Hardware Qualification Evidence (`8/8` GPUs + `2/2` CPUs)

### 2.1 Locked Model & Software Stack Digests (Byte-Identical Across All 8 Physical GPUs)
- **Backbone**: `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` (`3.4 GB` NF4, double-quant, `3` attention + `7` MLP skipped blocks preserved in target 16-bit dtype)
- **`snapshot_sha256`**: `dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9`
- **`tokenizer_sha256`**: `a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794`
- **`chat_template_sha256`**: `40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541`
- **Locked Python Stack (`hegel-o2o-py310`)**: Python `3.10.14`, `torch 2.5.1+cu121`, `transformers 4.57.6`, `peft 0.17.1`, `bitsandbytes 0.47.0`, `accelerate 1.10.1`, `sympy 1.13.1`, `pytest 9.2.0`
- **LoRA Configuration**: `r=16, alpha=32` on `q/k/v/o/gate/up/down` -> **`33,030,144` trainable FP32 parameters**, `embeddings_tied=True`, `0` unintended FP32 base weight upcasts (`990,772,736` skipped/embedding params cleanly kept in 16-bit).
- **Workload Profile**: `1,536` total tokens (`1,152` prefix + `384` actor), `G=4` batched decode (`--decode-batch-size 4`, KV freed before ref/backward), `chunk_size=64` actor-only output head, `1` warmup + `10` measured updates, strict peak ceiling **`< 9.500 GB` (`9,500,000,000` bytes/card)**.

### 2.2 Complete 8-Card Physical GPU Cohort (`cluster_g0_qualified(..., expected_digests=PINNED) == True`)
| Logical Node | Card / Physical UUID | Precision / Scaler | NVML Peak (Proc Peak) | CUDA Alloc / Reserved | Updates / Skips | Real-Model Grad Diff | Ckpt / Next-Step Diff | Measured `r_d / r_b / r_f` (tok/s) | Est. 1-Card / Node Arm Hours | `g0_qualified` |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `node007` GPU0 | RTX 2080 Ti (`7.5`) `GPU-554fefa8...` | `fp16` / `GradScaler=True` | **8.288 GB** (8.020 GB) | 7.437 / 7.810 GB | 10/10 · 0 | `0.0` | `0.0 / 0.0` | `26.3 / 588 / 1,788` | 22.0h / **~5.3h (4-card)** | **PASS** |
| `node007` GPU1 | RTX 2080 Ti (`7.5`) `GPU-f1f9f2a9...` | `fp16` / `GradScaler=True` | **8.288 GB** (8.020 GB) | 7.437 / 7.810 GB | 10/10 · 0 | `0.0` | `0.0 / 0.0` | `28.1 / 585 / 1,779` | 21.0h / **~5.3h (4-card)** | **PASS** |
| `node007` GPU2 | RTX 2080 Ti (`7.5`) `GPU-31a0d7b1...` | `fp16` / `GradScaler=True` | **8.288 GB** (8.020 GB) | 7.437 / 7.810 GB | 10/10 · 0 | `0.0` | `0.0 / 0.0` | `28.2 / 575 / 1,746` | 21.1h / **~5.3h (4-card)** | **PASS** |
| `node007` GPU3 | RTX 2080 Ti (`7.5`) `GPU-a443c9c4...` | `fp16` / `GradScaler=True` | **8.288 GB** (8.020 GB) | 7.437 / 7.810 GB | 10/10 · 0 | `0.0` | `0.0 / 0.0` | `28.6 / 569 / 1,731` | 20.9h / **~5.3h (4-card)** | **PASS** |
| `jtl110gpu` GPU0 | RTX 3080 Ti (`8.6`) `GPU-35e219d6...` | `bf16` / `GradScaler=False` | **7.197 GB** (6.933 GB) | 5.275 / 5.679 GB | 10/10 · 0 | `2.61e-8` | `0.0 / 1.31e-5` | `19.9 / 1,466 / 4,656` | 24.1h / **~12.1h (2-card)** | **PASS** |
| `jtl110gpu` GPU1 | RTX 3080 Ti (`8.6`) `GPU-b81f7046...` | `bf16` / `GradScaler=False` | **7.326 GB** (6.933 GB) | 5.275 / 5.679 GB | 10/10 · 0 | `6.52e-8` | `0.0 / 1.79e-5` | `19.7 / 1,462 / 4,594` | 24.3h / **~12.1h (2-card)** | **PASS** |
| `jtl110gpu2` GPU1 | RTX 3080 Ti (`8.6`) `GPU-1c5814e9...` | `bf16` / `GradScaler=False` | **6.291 GB** (6.010 GB) | 5.275 / 5.679 GB | 10/10 · 0 | `5.96e-7` | `0.0 / 2.50e-5` | `28.1 / 1,307 / 4,637` | 17.9h / **~8.9h (2-card)** | **PASS** |
| `jtl110gpu2` GPU0 | RTX 3080 Ti (`8.6`) `GPU-844c419a...` | `bf16` / `GradScaler=False` | **6.507 GB** (6.010 GB) | 5.275 / 5.679 GB | 10/10 · 0 | `2.98e-8` | `0.0 / 1.37e-5` | `28.0 / 1,512 / 4,663` | 17.7h / **~8.9h (2-card)** | **PASS** |

*Note*: `jtl110gpu2:GPU0` (`GPU-844c419a-4a57-b9c6-4f8f-aebde336eb88`) was cleanly executed on an exclusive idle lease (`0` co-tenants) using the Round-2 hardened `canary.py` (`_snapshot` metadata-only skip + loader inventory check, strict discrete/config/step post-step checkpoint comparison), producing the exact same pinned `snapshot_sha256`, `tokenizer_sha256`, and `chat_template_sha256` digests as all other 7 cards.

### 2.3 Dual-Node 64-Lane Linux CPU Verifier Benchmarks
| Host | Workers × Tasks/Domain | D1 Throughput (`p50 / p99`) | D2 Throughput (`p50 / p99`) | D3 Throughput (`p50 / p99`) | Timeouts | Full-Rebuild Parity | `g0_qualified` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `node004` | `64 × 64` | `1,111.4` calls/s (`22.0 / 29.7 ms`) | `1,721.6` calls/s (`12.1 / 19.8 ms`) | `1,496.6` calls/s (`13.7 / 24.2 ms`) | `0.0%` | `100%` | **PASS** |
| `node005` | `64 × 64` | `1,006.9` calls/s (`20.2 / 33.2 ms`) | `1,748.8` calls/s (`9.9 / 19.6 ms`) | `1,802.6` calls/s (`11.1 / 20.0 ms`) | `0.0%` | `100%` | **PASS** |

---

## 3. Gate G1a Locked Design Commitments (From Tier-2 Audit)
All scientific and mathematical safeguards identified in the Tier-2 review are explicitly locked into the Gate G1a implementation plan (`hegel_o2o/g1_data.py`, `hegel_o2o/train_sft.py`, `hegel_o2o/train_rloo.py`):
1. **Variable-Length RLOO Objective (No Per-Trajectory Mean Normalization)**: Production `train_rloo.py` NEVER reuses `canary.trajectory_loss`. It sums policy scores over actor tokens per trajectory with fixed constant $L_0 = 384$, resets detached reverse-cumulative KL at trajectory boundaries, preserves all-tied groups without canary resampling or synthetic tie-breakers, freezes Lagrangian dual multipliers per batch (updating from globally aggregated training-only violations after successful optimizer steps), and derives rewards exclusively from sealed host execution outcomes.
2. **Top-Level Release Manifest & Anti-Pseudoreplication**: Build genuine parametric semantic parent family generators across D1–D3 (distinct causal mechanisms, real tree-spine `parent_id`s, client structures, intervention compositions, and break-even regimes on both sides of $\lambda_C^* = 20/27$) and freeze canonical lineage splits (`1,024` train / `256` dev / `256` locked pilot) BEFORE aliasing/twins, asserting zero canonical overlap.
3. **Public-Only Solvability & Comparable Live Scheduler**: Expose public historical roles, acquisition semantics, client questions, and handle bindings inside the `<= 384`-token frontier; verify a public-only reference solver through the real Qwen3-4B tokenizer (`<= 1,536` total / `<= 384` actor), pager, and parser (with name/order re-randomization equivalence); provide an equally informed live `DeterministicScheduler` alongside preserved blind finite controls; extend Design B with immediate stop-and-predict and real repair branches under a global 256-pair ceiling.
4. **DDP Smoke + Cross-Hardware Precision Bridge**: Run a real 4-rank DDP smoke + full-state restart test on `node007` and a lean 32–64-prefix FP16 vs BF16 numerical/training bridge; score all finalists on ONE common inference profile; in G1b train `H-A` on the strongest learned rival's exact hardware/precision profile for the primary contrast.
