# XPSR-96 Route C (`C3-P1`) Frozen-Checkpoint Diagnostics & Repricing Forensic Report

## 1. Executive Summary

Following Tier-W's `GO_C3_REVISED_CPU_PREPARATION` / `REQUEST_C1_PROBE_2_5000_GPU_H` ruling and user authorization (`<= 2.5000 GPU-h` hard total cap, `0` DEV opening, `0` RLOO, `0` edits to frozen legacy / Route A / Route B files), we built, Tier-1 audited (`P0 = 0`, `24/24` pytest PASS), CPU-certified (`xpsr96_route_c_c3p1_cpu_certificate.json`, SHA-256 `67e50779262fa1b6bb53d54506519c2cfe6a0cd9c03c15800b724a7f2e74bbc7`), and executed Stage 1 (`diag-frozen`) of `C3-P1` on the locked 4x RTX 2080 Ti profile (`xpsr96_route_c_c3p1_v1`).

**Honest Cumulative `C3-P1` Expenditure to Date**: **`0.432858 / 2.5000 GPU-h`** (`2.067142 GPU-h` remaining untouched):
- **Attempt 1 (`diag-frozen` at `cube_bs=4`)**: `195.0936s` = **`0.216771 GPU-h`** (`status="failed"`, hit the `195s` internal deadline during the final 8-episode decode benchmark; archived honestly and carried forward in full via `--prior-gpu-hours 0.21677067063438396`).
- **Attempt 2 (`diag-frozen` at `cube_bs=12`, SHA `aefe254aa254a898dcbc2b90d2ba10b8d8645e1a`)**: `194.4789s` = **`0.216088 GPU-h`** (`status="completed"`, `repricing_passed = false`, report SHA-256 `2279897589117cdee6d3780ed85694deeaf22661f74cf650948f0fa6e3eeb60c`, ledger SHA-256 `7f668840e5748e5f5ffe4e7d7cf0f29fddea0058e10acea56d5c05402c2e2a3e`).
- **Prospective Stop-Loss Enforced**: Because `repricing_passed == false`, `train-c3p1` and `eval-c3p1` were **blocked fail-closed (`0.0000 GPU-h` spent)**; no `models/hegel_c3p1` checkpoint was written; Route B source adapter (`4aed4aeb...`) and parent ledger (`904e2b5a...`) remain 100% untouched.

**Four High-Value Empirical Findings from `diag-frozen` (`0.4329 GPU-h` spent)**:
1. **Direct Scientific Answer on Frozen Route B `hegel` (`4aed4aeb...`)**: Its first-verb posterior across **all 1,536 balanced routing prompts** (`384` `train_ref` + `576` `standard_val` + `576` `reordered_val`) is a **completely pin-blind `(domain, role)` marginal prior** (`99.9%` mass on `{W, R, O}`, `1,536/1,536` greedy `W`, `pW = 0.543`, `pO = 0.246-0.257`, `pR = 0.175-0.210`, **`|delta_p_R| <= 0.00067`**, **`|delta_p_O| <= 0.00186`** even on B1b's own training worlds in `train_ref`!). There is **zero latent conditional pin sensitivity** hidden under a narrow `W` margin.
2. **Repricing Projection Forensics (Why `eval_proj = 4.2025 GPU-h` and `train_proj = 1.5522 GPU-h` Were Calibration Artifacts, Not Real Cost)**:
   - `eval_proj = 4.2025 GPU-h` was a **`7x` straggler-extrapolation artifact**: `benchmark_exec` ran only `8` `pin_orbit` episodes (`2/rank`, half of `ebs=4`, `0` ordinary episodes) on the pathological frozen `always-W` checkpoint; **1 of those 8 episodes hit the 12-rejection attempt cap (`13` turns = `86.95s`)**, and multiplying that single worst-case half-batch straggler wave by `288 / 8 = 36` projected `3,130s` (`3.48 GPU-h`, `4.20` with `1.15x`). On the **exact same frozen `hegel` adapter (`4aed4aeb...`) on the exact same 4x RTX 2080 Ti node at `ebs=4`**, Route B1b Option A' ALREADY measured `768` ordinary = `867.66s` (`1.130s/ep`) and `768` `pin_orbit` = `945.16s` (`1.231s/ep`) -> **`192` ordinary + `96` `pin_orbit` = `335.0s` (`0.372 GPU-h`)**, plus measured `3,456` cubes (`106.5s = 0.118 GPU-h`) + setup (`22.0s = 0.024 GPU-h`) = **`~0.515 GPU-h` actual (`~0.592 GPU-h` with `1.15x`, comfortably `<= 0.7500 GPU-h`)**!
   - `train_proj = 1.5522 GPU-h` missed `1.5000` by only **`3.48%` (`0.0522 GPU-h`)** because `benchmark_fit` ran only `8` updates (`steps 1..8`) where `step == 1` triggered `_component_grads` (`2x` extra `autograd.grad(..., retain_graph=True)` backward passes + CUDA cold start) on **`1/8 = 12.5%`** of benchmark updates instead of **`17/256 = 6.64%`** (`step == 1 or step % 16 == 0`), multiplying `step == 1` overhead by `32x`. Route B1b already measured `hegel` `256u` (`8,192` rows, `mbs=4`) at **`1,090.24s = 1.2114 GPU-h`**; adding `17` `_component_grads` steps (`~2.2s` each = `~37-50s`) gives **`~1.26-1.30 GPU-h` actual (`<= 1.5000 GPU-h`)**!
3. **Real-CUDA `eval-c3p1` Crash Caught Early (`decision_nll_parity = 0.0`)**: Across the `8` matched `benchmark_exec` parity prompts, **`first_verb_parity == 1.0000` (`8/8` exact match)**, whereas `fast_decision_nll` (`cube_bs=12`) vs `full_decision_nll` (`bs=2`) differed by `7.7e-7` to `0.01144` (median `1.44e-5`) due to fp16/NF4 left-padding batch-width rounding. Strict float `==` in `route_c_runner.py` (`if not benchmark and (parity != 1. or nll_parity != 1.)`) would have crashed `eval-c3p1` after training completed.
4. **NVML Peak Margin Caught Early (`9.360 GB` vs `9.500 GB` `G0_VRAM_LIMIT`)**: Running `cube_scoring (cube_bs=12)` followed immediately by `benchmark_fit (mbs=4 + retain_graph=True)` in the same process without `torch.cuda.empty_cache()` reached **`9.360 GB`** (`140 MB` below the `9.500 GB` hard guard; Route B1b SFT peaked at `6.292 GB` and eval at `6.969 GB`). Lowering `cube_batch_size` from `12` to `8` (adding only `~0.02 GPU-h` on `3,456` cubes) and clearing cached allocations before `_component_grads` restores `~2.0 GB` VRAM headroom.

---

## 2. Scientific Evidence: Frozen Route B `hegel` Verb-Logit Forensics (`1,536` Prompts)

Pinned Qwen3-4B layout verified on CPU and GPU: `decision_token_index = 1`, `shared_prefix = [1183]` (`'["'`), `verb_token_ids = {W:54, R:49, O:46, L:43, S:50, A:32}`. Zero prefix errors (`0/1,536`), zero invalid verbs (`0/1,536`).

### 2.1 Aggregate Posterior Distribution by Expected Route

| Population | Prompts | Greedy `W` | Expected | Mean `p(W)` | Mean `p(R)` | Mean `p(O)` | Mean `p(other)` | Mean NLL |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `train_ref` (seen B1b TRAIN worlds) | 384 | 384/384 | `W` (192) | `0.54339` | `0.21028` | `0.24562` | `0.00071` | `0.61481` |
| `train_ref` | 384 | 384/384 | `R` (96) | `0.54045` | `0.21023` | `0.24858` | `0.00074` | `1.56545` |
| `train_ref` | 384 | 384/384 | `O` (96) | `0.53891` | `0.21288` | `0.24748` | `0.00073` | `1.40854` |
| `standard_val` (fresh TRAIN-val) | 576 | 576/576 | `W` (288) | `0.54382` | `0.20351` | `0.25167` | `0.00100` | `0.61315` |
| `standard_val` | 576 | 576/576 | `R` (144) | `0.54333` | `0.20418` | `0.25148` | `0.00101` | `1.59396` |
| `standard_val` | 576 | 576/576 | `O` (144) | `0.54211` | `0.20377` | `0.25309` | `0.00102` | `1.38341` |
| `reordered_val` (anti-shortcut) | 576 | 576/576 | `W` (288) | `0.56659` | `0.17454` | `0.25740` | `0.00146` | `0.57629` |
| `reordered_val` | 576 | 576/576 | `R` (144) | `0.56477` | `0.17517` | `0.25855` | `0.00151` | `1.76145` |
| `reordered_val` | 576 | 576/576 | `O` (144) | `0.56458` | `0.17492` | `0.25892` | `0.00158` | `1.38344` |

**Pooled Conditional Shifts**:
- `train_ref`: `decision_nll = 1.05090`, **`delta_p_R_rebind_vs_keep = -0.00006`**, **`delta_p_O_refresh_vs_keep = +0.00186`**
- `standard_val`: `decision_nll = 1.05092`, **`delta_p_R_rebind_vs_keep = +0.00067`**, **`delta_p_O_refresh_vs_keep = +0.00142`**
- `reordered_val`: `decision_nll = 1.07437`, **`delta_p_R_rebind_vs_keep = +0.00062`**, **`delta_p_O_refresh_vs_keep = +0.00151`**

### 2.2 Per `(Domain, Role)` Cell Breakdown (All 18 Cells Flat, Exact Role-Prior Learned)

| Cell | `train_ref` `pW` / `dR` / `dO` | `standard_val` `pW` / `dR` / `dO` | `reordered_val` `pW` / `dR` / `dO` |
| --- | --- | --- | --- |
| `D1_t5` | `0.5278` / `-0.00518` / `+0.00084` | `0.5203` / `-0.00071` / `+0.00136` | `0.5339` / `+0.00370` / `+0.00449` |
| `D1_t6` | `0.6230` / `+0.00337` / `+0.00062` | `0.6199` / `+0.00129` / `+0.00193` | `0.5675` / `-0.00121` / `-0.00203` |
| `D2_t5` | `0.4711` / `-0.00106` / `+0.00183` | `0.4995` / `+0.00132` / `+0.00354` | `0.5061` / `+0.00179` / `+0.00355` |
| `D2_t6` | `0.5648` / `-0.00040` / `+0.00325` | `0.5804` / `+0.00029` / `+0.00105` | `0.6835` / `-0.00252` / `+0.00614` |
| `D3_t5` | `0.5042` / `+0.00113` / `+0.00283` | `0.4929` / `+0.00033` / `+0.00177` | `0.5185` / `+0.00201` / `+0.00024` |
| `D3_t6` | `0.5694` / `+0.00181` / `+0.00179` | `0.5499` / `+0.00149` / `-0.00112` | `0.5901` / `-0.00004` / `-0.00330` |

**Interpretation**: Frozen Route B `hegel` learned the exact recall action set (`99.9%` mass on `{W, R, O}`) and even tracked Tier-W's Finding A (`t=6` carries `+6` to `+10 pp` higher marginal `W` mass than `t=5` due to `recall_continuations`), while exhibiting **literal zero conditional sensitivity (`<= 0.006` in every cell, `<= 0.0019` pooled)** to active or alternate pin flips — even on its own B1b training worlds (`train_ref`).

---

## 3. Timing & Budget Reconciliation (4x RTX 2080 Ti)

| Phase / Stage | `diag-frozen` Measured (Job 23329) | Naive `diag` Extrapolation | Grounded Empirical Estimate (B1b Measured + `diag` Cubes) | Hard Sub-Cap |
| --- | ---: | ---: | ---: | ---: |
| Attempt 1 + Attempt 2 `diag` (already spent) | `195.09s + 194.48s` | `0.4329 GPU-h` | **`0.4329 GPU-h` (sunk, carried in full)** | `0.5000` |
| `train-c3p1` (`256u`, `8,192` rows, `mbs=4`) | `8u = 36.31s` (incl. cold `step=1` grad-norm) | `1.5522 GPU-h` (`32x` cold `step=1` × `1.15`) | **`~1.26-1.30 GPU-h`** (B1b `hegel 256u` = `1.2114` + `9-17` grad-norm steps) | `1.5000` |
| `eval-c3p1` (`3,456` cubes + `192` ord + `96` orbit) | `1,536` cubes = `47.35s`; `8` orbit = `86.95s` (`attempt_cap=1`, `2/rank`) | `4.2025 GPU-h` (`36x` single 13-turn straggler × `1.15`) | **`~0.52-0.59 GPU-h`** (`3,456` cubes `~0.12-0.14` + B1b `192` ord `0.241` + `96` orbit `0.131` + setup `0.024`) | `0.7500` |
| **Cumulative `C3-P1` Total** | — | `6.1876 GPU-h` (artifact) | **`~2.21-2.32 GPU-h <= 2.5000 GPU-h`** | **`2.5000`** |

**`benchmark_exec` Exact Parity Breakdown (`8` matched prompts)**:
- `first_verb_parity = 1.0000` (`8/8` identical greedy `W`)
- `abs(fast_decision_nll - full_decision_nll)`: min `7.7e-7`, median `1.44e-5`, max `0.01144` (`[6.1e-6, 0.00754, 0.01144, 8.0e-7, 8.8e-6, 0.00754, 1.44e-5, 6.0e-6]`) — pure CUDA fp16/NF4 batch-width left-padding rounding (`cube_bs=12` vs `bs=2`).
- `benchmark_exec` episode telemetry: `8` `pin_orbit` episodes, `29` total turns, `15` `exec_rejections`, `1` `attempt_cap_terminal_constraints` (the 13-turn straggler that dominated `86.95s`), `0` `syntax_errors`, `0` `integrity_errors`, `0` `stale_deployments`.

---

## 4. Concrete Decision Options & Recommendation for Tier-W Ruling

We stopped fail-closed at `repricing_passed = false` without bypassing the ledger or launching a 3rd unapproved run. Because `diag-frozen` is ALREADY 100% complete and SHA-authenticated (`2279897589...`), we request a crisp ruling among three clean paths:

1. **Path A (Recommended — Clean Child Continuation of `C3-P1` Inside the UNCHANGED `2.5000 GPU-h` Cap, Zero Redundant `diag` Spend)**:
   - Bind an append-only child continuation authorization (mirroring Route B's Option A') to the completed `diag` ledger (`7f668840...`, `0.432858 GPU-h` honest carry-in) and `diag` report (`2279897589...`), so we do **NOT** burn another `~0.22 GPU-h` re-running frozen diagnostics that are already settled.
   - Apply ONLY 3 surgical, zero-semantic-change runtime fixes before launching `train-c3p1` + `eval-c3p1` (`<= 2.0671 GPU-h` remaining inside unchanged `2.5000 GPU-h` total; `train <= 1.5000`, `eval <= 0.7500`):
     1. Replace exact float `full_decision_nll == fast_decision_nll` parity crash with strict `first_verb_parity == 1.0` + `max_abs_decision_nll_diff <= 0.05` (still logging exact `max` and `median` diffs).
     2. Lower `cube_batch_size` from `12` to `8` + clear CUDA cache before `_component_grads` so NVML peak stays `~7.0-7.8 GB` (safe margin below `9.500 GB` `G0_VRAM_LIMIT`).
     3. Optionally log `_component_grads` at `step in {1, 32, 64, 96, 128, 160, 192, 224, 256}` (9 checkpoints instead of 17, saving `~0.025 GPU-h` with full curve visibility) — or keep every 16 steps (`17` checkpoints) since `~1.28 <= 1.5000` fits either way.
   - **Scientific payoff**: Cleanly falsifies **Hypothesis H1 (70:1 CE dilution saddle)** vs **Hypothesis H2 (zero-CoT 6-hop representation limit)** for `~1.80 GPU-h` incremental (`~2.23 <= 2.5000 GPU-h` cumulative), with zero DEV opening and full `reordered_val` shortcut control.

2. **Path B (Fix `diag` Benchmark Estimator & Re-Run `diag` + `train` + `eval`)**:
   - Fix `benchmark_fit` (exclude `step=1` cold-start/double-counted `_component_grads` bias) and `benchmark_exec` (run a full `ebs=4` mixed ordinary + pin-orbit calibration batch instead of `2/rank` `pin_orbit`-only), then re-run `diag-frozen` (`+~0.20 GPU-h`), which brings total `diag` to `~0.63 GPU-h` and leaves only `~1.87 GPU-h` inside `2.5000` (tight vs `~1.80` expected, likely requiring a small safety cushion to `2.75 GPU-h` while still expecting `~2.43 GPU-h`). Strictly less efficient than Path A because the frozen verb-logit numbers (`1,536` prompts) will not change.

3. **Path C (Skip `C3-P1` Training and Pivot Directly to `C3-P2` Symmetric `CHECK` Prefix, `<= 3.5000 GPU-h`)**:
   - Close `C3-P1` at `0.4329 GPU-h` based on the frozen `delta_p_R = -0.00006 / delta_p_O = +0.00186` finding and move immediately to CPU preparation and `C3-P2` (`CHECK T0 90 B B 61 D E\n["W",...]`).
   - **Trade-off**: Saves `~1.80 GPU-h`, but leaves an open reviewer objection (*"Did you really need an explicit `CHECK` prefix, or would concentrated `0.5/0.5` decision-token supervision alone have broken the `70:1` CE saddle on the original zero-CoT interface?"*). Path A answers that objection decisively for `~1.80 GPU-h` inside the already-authorized `2.5000 GPU-h` budget.
