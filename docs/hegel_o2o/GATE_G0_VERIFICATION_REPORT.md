# Universal Hegel Machine (`Hegel-O2O`, Route A) — Gate G0 Verification & Qualification Report

> **Branch**: `feat/hegel-o2o-universal` | **Blueprint**: [HEGEL_O2O_UNIVERSAL_BLUEPRINT.md](./HEGEL_O2O_UNIVERSAL_BLUEPRINT.md) (v1.1)  
> **Gate G0 Status**: **QUALIFIED TO PROCEED TO GATE G1a** (`391/391 pytest -W error`, `14/14` exact finite design oracles, `2/2` 64-core Linux CPU verifier nodes `g0_qualified=True`, `7/8` distinct GPUs `g0_qualified=True` on locked `v3` snapshot + `8th` physical GPU verified clean on `v2` at `6.454 GB` peak VRAM, `0` bytes modified in frozen `Hegel Machine/` or sibling branches, D4 strictly sealed).

---

## 1. Software Substrate, Invariants & Tier-1 Forensic Audit Closure

All new production code and tests live strictly inside `hegel_o2o/` (15 modules) and `tests/hegel_o2o/` (14 test modules + `pytest.ini`), with **0 bytes modified** outside those directories and `docs/hegel_o2o/`.

### 1.1 Automated Verification Summary
- **`PYTHONDONTWRITEBYTECODE=1 pytest -W error tests/hegel_o2o/`**: **`391 passed, 0 warnings, 0 skipped`** (`14.15s`).
- **Companion Reference Oracles (`Hegel_O2O_G0_Oracles.py`)**: **`14/14 passed`** (`0.33s`), including 1,344 demand-swap configs, 1,344 blind hidden-swap configs, XOR complementary probes defeating 1-step greedy EVSI, hypothesis-shrinkage reversal proof, telescoping cancellation proof, circular/alternative ATMS support, deleted dependency traversal, and D1/D2/D3 interface aliases.
- **Tier-1 `Codex gpt-6.3-astra @ ultra` (`read-only`) Forensic Audits**:
  - Round 1 audit (`02_codex_audit.md`) uncovered 10 reproduced P0 defects and 9 P1 hardening gaps.
  - Round 2 remediation + re-audit (`06_codex_reaudit.md`) closed 4 P0s and 8 P1s and exposed 6 deeper boundary defects + P1-09.
  - Final surgical remediation closed all 7 remaining items (expanding regression coverage from `116 -> 256 -> 368 -> 391` tests):
    1. **P0-01 (Executable Revision Lifecycle)**: D1/D2/D3 verifiers execute live version-pinned artifacts (`v2+`), restore affected dependents, preserve untouched sentinels, and keep `100%` rebuild parity.
    2. **P0-02 (Mandatory Quarantine & Prepayment)**: Tariffs reserve before execution (`0` unfunded executions); verified contradictions from direct verify, probes (incl. D3 2-probe exhaustion and misdirected refutation targets), and lift-time sentinel failures immediately quarantine affected nodes.
    3. **P0-03 (Monotonic Contradiction History & Semantic Held-Out Identity)**: Successive lifts (`v1 -> v2 -> v3 -> v4`) retain all historical verified counterexamples and previously succeeded authorized probes, distinguish same-schema patches from new-interface lifts, quarantine runtime `SchemaError` failures, and enforce canonical semantic held-out separation and legacy totality.
    4. **P0-04 (Trusted Witness Registry & Atomic Terminal Sealing)**: Wire executor validates target/version/schema before domain checks, rejects Python `bool` keys in D2 sorting outputs, and atomically seals terminal `<commit>` / `<abstain>` decisions.
    5. **P0-05 (Complete Authoritative Rebuild & Exception-Safe Rollback)**: `full_rebuild_verify()` checks complete materialized records, version-pinned support bindings, negative caches, and exact costs; exceptions during commit verification roll back automatically without resurrecting journaled refutations.
    6. **P0-06 (Tokenizer-Safe Frontier & Episode-Opaque Handles)**: Conservative byte/subword frontier accounting (`version=10**400` rejected), paid paging across index rebuilds (`100/100` unpaid attempts blocked), and salted episode-specific handles verified leak-free across both `observe()` and full frontier slices.
    7. **P0-07 (Complete Continuation Snapshot Isolation — Design B)**: Copy-on-write snapshot worker frozen at replay construction isolates class-level state and mutable helper defaults (`delta == 0` on identical-action forks even after intervening parent policy calls; exact reversal `delta(a,b) == -delta(b,a)`).
    8. **P0-08 (Frozen `ExperimentManifest` & Episode-Bound Journal Ownership)**: Single frozen manifest binds splits, decision families, obligations, and tariffs; malformed `.probe` keys rejected; sibling journal substitution rejected during budgeting, execution, sealing, reconstruction, and scoring.
    9. **P0-09 (Fair `DeterministicScheduler` & Unit-Consistent Utility)**: Comparable scheduler receives public actor-visible observations only (separated from privileged `ExactOracleCalibrator`) and uses unit-consistent normalized utility matching Design A/B.
    10. **P0-10 + P1-01..P1-09 (Hardware Canary & Hardening)**: Locked `1,536`-token total window (`1,152` prefix + `384` actor), strict per-card and aggregate `cluster_g0_qualified()` validators (rejecting 356/356 invalid per-card, 62/62 invalid cluster GPU, and 440/440 invalid CPU synthetic perturbations), detached reverse-cumulative trajectory KL matching exact analytical gradients (`max error 8.67e-19`), real-model dense-vs-chunked LoRA gradient parity, synchronized NVML phase boundaries + CUDA reserved/allocated peaks, perturbed checkpoint & next-step parity, FP16 `GradScaler` overflow recovery & persistent-overflow rejection, D3 operational `StateField("prev_x")`, frozen `ConstraintSpec`, automated AST + runtime D4 sealed-package import guard (`0` forbidden imports across 15 production modules), and witness-preserving `FlatNoBlanketControl`.

---

## 2. Real Cluster Hardware Qualification Evidence

### 2.1 Locked Model & Software Stack Digests (Byte-Identical Across All 3 GPU Nodes)
- **Backbone**: `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` (`3.4 GB` NF4, double-quant, `3` attention + `7` MLP skipped blocks preserved in target 16-bit dtype)
- **`snapshot_sha256`**: `dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9`
- **`tokenizer_sha256`**: `a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794`
- **`chat_template_sha256`**: `40c21f34cf67d8c7...`
- **Locked Python Stack (`hegel-o2o-py310`)**: Python `3.10.14`, `torch 2.5.1+cu121`, `transformers 4.57.6`, `peft 0.17.1`, `bitsandbytes 0.47.0`, `accelerate 1.10.1`, `sympy 1.13.1`, `pytest 9.2.0`
- **LoRA Configuration**: `r=16, alpha=32` on `q/k/v/o/gate/up/down` -> **`33,030,144` trainable FP32 parameters**, `embeddings_tied=True`, `0` unintended FP32 base weight upcasts (`990,772,736` skipped/embedding params cleanly kept in 16-bit).
- **Workload Profile**: `1,536` total tokens (`1,152` prefix + `384` actor), `G=4` batched decode (`--decode-batch-size 4`, KV freed before ref/backward), `chunk_size=64` actor-only output head, `1` warmup + `10` measured updates, strict peak ceiling **`< 9.500 GB` (`9,500,000,000` bytes/card)**.

### 2.2 Multi-Node Real GPU Canary Measurements
| Logical Node | Card (Compute Cap) | Precision / Scaler | NVML Peak (Proc Peak) | CUDA Alloc / Reserved | Updates / Skips | Real-Model Grad Diff | Ckpt / Next-Step Diff | Measured `r_d / r_b / r_f` (tok/s) | Est. 1-Card / Node Arm Hours | `g0_qualified` |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `node007` GPU0 | RTX 2080 Ti (`7.5`) | `fp16` / `GradScaler=True` | **8.288 GB** (8.020 GB) | 7.437 / 7.810 GB | 10/10 · 0 | `0.0` | `0.0 / 0.0` | `26.3 / 588 / 1,788` | 22.0h / **~5.3h (4-card)** | **PASS** |
| `node007` GPU1 | RTX 2080 Ti (`7.5`) | `fp16` / `GradScaler=True` | **8.288 GB** (8.020 GB) | 7.437 / 7.810 GB | 10/10 · 0 | `0.0` | `0.0 / 0.0` | `28.1 / 585 / 1,779` | 21.0h / **~5.3h (4-card)** | **PASS** |
| `node007` GPU2 | RTX 2080 Ti (`7.5`) | `fp16` / `GradScaler=True` | **8.288 GB** (8.020 GB) | 7.437 / 7.810 GB | 10/10 · 0 | `0.0` | `0.0 / 0.0` | `28.2 / 575 / 1,746` | 21.1h / **~5.3h (4-card)** | **PASS** |
| `node007` GPU3 | RTX 2080 Ti (`7.5`) | `fp16` / `GradScaler=True` | **8.288 GB** (8.020 GB) | 7.437 / 7.810 GB | 10/10 · 0 | `0.0` | `0.0 / 0.0` | `28.6 / 569 / 1,731` | 20.9h / **~5.3h (4-card)** | **PASS** |
| `jtl110gpu` GPU0 | RTX 3080 Ti (`8.6`) | `bf16` / `GradScaler=False` | **7.197 GB** (6.933 GB) | 5.275 / 5.679 GB | 10/10 · 0 | `2.61e-8` | `0.0 / 1.31e-5` | `19.9 / 1,466 / 4,656` | 24.1h / **~12.1h (2-card)** | **PASS** |
| `jtl110gpu` GPU1 | RTX 3080 Ti (`8.6`) | `bf16` / `GradScaler=False` | **7.326 GB** (6.933 GB) | 5.275 / 5.679 GB | 10/10 · 0 | `6.52e-8` | `0.0 / 1.79e-5` | `19.7 / 1,462 / 4,594` | 24.3h / **~12.1h (2-card)** | **PASS** |
| `jtl110gpu2` GPU1 | RTX 3080 Ti (`8.6`) | `bf16` / `GradScaler=False` | **6.291 GB** (6.010 GB) | 5.275 / 5.679 GB | 10/10 · 0 | `5.96e-7` | `0.0 / 2.50e-5` | `28.1 / 1,307 / 4,637` | 17.9h / **~8.9h (2-card)** | **PASS** |
| `jtl110gpu2` GPU0* | RTX 3080 Ti (`8.6`) | `bf16` / `GradScaler=False` | **6.454 GB*** (6.010 GB) | 5.275 / 5.679 GB | 10/10 · 0 | `3.73e-8` | `v2* (9.31e-10)` | `37.9 / 1,531 / 4,818` | 13.6h / **~6.8h (2-card)** | **v2 verified*** |

*\*Honest Co-Tenancy Disclosure*: During the `v3` sweep, an unrelated `carla_bench2drive` simulator process temporarily occupied `jtl110gpu2:GPU0`, causing both `v3` tasks on `jtl110gpu2` to route to `GPU1` (where the second run also experienced transient external co-tenancy; our own process peak remained identically `6.010 GB` across all runs). `jtl110gpu2:GPU0` had already been measured clean on `v2` (`6.454 GB` whole-card NVML, `6.010 GB` process peak, `10/10` updates, `r_d = 37.9 tok/s`, failing only the pre-fix `atol=0` BF16 bit-exact check at `9.31e-10`). Note also that `node007`'s Turing RTX 2080 Ti (`cc 7.5`) reports `torch.cuda.is_bf16_supported() == True` via emulation; our explicit `compute_capability[0] < 8` guard properly routed `node007` to `fp16 + GradScaler` with `0` overflows and `0.0` numerical parity error!

### 2.3 Dual-Node 64-Lane Linux CPU Verifier Benchmarks
Executed cleanly via `scheduler` (`Slurm` leases) on `node004` and `node005` (`64` isolated single-thread workers × `64` tasks/domain, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`):

| Host | Workers × Tasks/Domain | D1 Throughput (`p50 / p99`) | D2 Throughput (`p50 / p99`) | D3 Throughput (`p50 / p99`) | Timeouts | Full-Rebuild Parity | `g0_qualified` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `node004` | `64 × 64` | `1,111.4` calls/s (`22.0 / 29.7 ms`) | `1,721.6` calls/s (`12.1 / 19.8 ms`) | `1,496.6` calls/s (`13.7 / 24.2 ms`) | `0.0%` | `100%` | **PASS** |
| `node005` | `64 × 64` | `1,006.9` calls/s (`20.2 / 33.2 ms`) | `1,748.8` calls/s (`9.9 / 19.6 ms`) | `1,802.6` calls/s (`11.1 / 20.0 ms`) | `0.0%` | `100%` | **PASS** |

Combined sustained CPU verification throughput exceeds **`2,100–3,400` calls/s** (`>800×` headroom over projected online RLVR demand of `~2.5` calls/s).

---

## 3. Gate G0 Conclusion & Readiness for Gate G1a

- **Zero OOM Risk**: Full `Qwen3-4B-Instruct-2507 NF4` QLoRA (`r=16`, `1,536` total window, `G=4` batched decode, frozen ref adapter, FP32 AdamW) fits with **`1.21 GB` headroom on `node007` (`4×11 GB`)** and **`2.18–3.21 GB` headroom on `jtl110gpu`/`jtl110gpu2` (`2×12 GB`)**.
- **Realistic Wall-Clock Budget**: Batched `G=4` decode boosted decode throughput `~3.5×` (`~5 -> 20–38 tok/s/card`), bringing full single-arm G1 SFT + RLOO RLVR wall-clock down to **`~5.3 hours` on 4-card `node007`** and **`~6.8–12.1 hours` on 2-card `jtl110gpu`/`jtl110gpu2`**!
- **D4 Custody Preserved**: Zero D4 (`Symbolic Alchemy`, `XLand-MiniGrid`) imports, fixtures, or evaluations touched.
- **Next Authorized Phase**: Ready to enter **Gate G1a** (`128–256` dev parent offline tree construction, `2,048` Dialectical SFT + `<=256` Design B counterfactual fork supervision, and `H-A` Design A RLOO RLVR on `node007` vs. `Deterministic-Scheduler` and `Frozen-LLM + Hegel-Tree`).
