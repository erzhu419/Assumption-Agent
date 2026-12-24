# Hegel-Dual vNext · Frozen Feasibility Sheet v1: Disposable `20 × 15` JSSP Ceiling Pilot

**Branch:** `exp/vnext-jssp-ceiling-pilot` (branched from archived `feat/hegel-dual-rsi @ d0c3b34c191ec8e1b264216b0f13ca98d43e91e0`)  
**Authority:** User-authorized Exit-1 disposable ceiling pilot per Tier-2 Turn 22 (`Hegel_Dual_T22_Independent_Ruling.md`, §3.3)  
**Scope:** Exposed diagnostic ceiling test ONLY · Zero adaptive learner · Zero negative store · Zero Lean certification claim · Zero live LLM spend (`$0`) · Zero edits to frozen `feat/hegel-dual-rsi` files or 25 historical `PROTOCOL_PINS`

---

## 1. Scientific Purpose & Stopping Contract
Before investing any engineering effort in an Exit-1 adaptive learner or negative-evidence store (`Hegel-Dual vNext`), this explicitly disposable ceiling pilot measures whether **enough economic headroom exists** across five competent, maintained/compiled public scheduling policies on deadline-constrained `20 × 15` nonpreemptive integer-duration Job-Shop Scheduling (JSSP) instances to potentially amortize a modest per-block acquisition allowance `P0 = C`.

- **Explicitly hindsight-only oracles:** Both the per-client oracle and the block-constant oracle are hindsight upper bounds and are NEVER claimed as deployable policies.
- **Hard stop rule:** Failing ANY mandatory gate at EITHER `C = 2.0s` OR `C = 2.5s` ends the JSSP domain proposal cleanly with zero rescue-size retries, zero seed changes, and zero threshold adjustments. Every attempt (including misses, timeouts, and errors) is preserved verbatim.
- **Permanent exposure reservation:** All `96` roots generated under the master seed below are permanently reserved in an append-only exposure ledger (`eligible_for_future_evidence = false`) and may never enter any subsequent evaluation split.

---

## 2. Frozen Exposed Panel & Horizon Law

| Parameter | Locked Value |
|---|---|
| Namespace | `exposed_ceiling_pilot` |
| Schema version | `hegel_dual.vnext_jssp_pilot.v1` |
| Disclosed master seed | `hegel-dual-vnext-jssp-ceiling-pilot-v1-2026-12-24` |
| Substream derivation | `SHA-256` over length-framed UTF-8 `len(v):v` joined by `|` on `(namespace, version, block_id, slot, purpose, master_seed)` |
| Dimensions | `J = 20` jobs × `M = 15` machines (`300` operations/instance; each job visits each machine `0..14` exactly once) |
| Panel structure | `12` blocks × `8` instances = **`96` instances** (`3` routing laws × `2` duration laws × `2` replicates `rep in {0, 1}`) |
| Routing laws (3) | (1) `UNIFORM_PERM`: uniform permutation of `0..14` per job; (2) `STAGE_FORWARD`: three 5-machine stages `[0..4]`, `[5..9]`, `[10..14]` independently shuffled per job in forward order `0->1->2`; (3) `STAGE_BIDIR`: same three shuffled 5-machine stages with fair per-job coin flip (`0->1->2` vs `2->1->0`) |
| Duration laws (2) | (1) `UNIFORM_1_99`: i.i.d. uniform integers in `[1, 99]`; (2) `BOTTLENECK_2X`: i.i.d. uniform integers in `[1, 99]`, doubling (`* 2`) all operations on `3` distinct uniformly chosen block bottleneck machines (fixed per block across its 8 instances) |
| Blind solver input (`learner_view`) | ONLY `(instance_id, num_jobs=20, num_machines=15, horizon, jobs)` where `jobs[j]` is a 15-tuple of `(machine, duration)`. Generation metadata (`block_id`, routing law, duration law, replicate, bottleneck machines, `L`, `R`) is strictly hidden from all solvers. |
| Exact horizon law (`H`) | `L = max(max_j sum_k d_{j,k}, max_m sum_{(j,k):mach=m} d_{j,k})`. Construct reference feasible schedule `R` by repeatedly appending the eligible next operation with earliest possible completion time `max(job_ready[j], mach_ready[m]) + d_{j,k}`, breaking ties by `(job_index asc, op_index asc)`. Set **`H = (L + R) // 2`** before solving. Count ALL `96` instances (including infeasible horizons and `L == R`). Common construction time is disclosed separately; any solver recomputing a reference schedule pays inside its own CPU cap. |

---

## 3. Five Frozen Legal Public Policies (Single Worker, Deterministic)

All policies execute inside an isolated forked child process (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `num_search_workers=1`) on the exact same blind `learner_view`. Common runtime import (`python3`, `ortools 9.14.6206`, compiled `libjssp_native.so` built with `g++ 11.4.0 -O3 -std=c++17`) is disclosed separately as common installation cost; all per-instance model building, search, handoff, extraction, and independent schedule verification are charged inside CPU cap `C`.

1. **`cpsat_default`**: OR-Tools `9.14.6206` CP-SAT feasibility model (`0 <= start[j,k]`, `end[j,k] <= H`, job precedences, `AddNoOverlap` per machine, no objective so it halts on first feasible schedule `<= H`, `num_search_workers=1`, `random_seed=42`).
2. **`cpsat_mwkr_hint`**: Computes a deterministic MWKR (Most Work Remaining; ties: earliest start, job index, op index) schedule inside its own CPU budget. If `makespan <= H`, returns immediately; otherwise supplies domain-valid clamped start hints (`min(start, H - d)`) to the exact same 1-worker OR-Tools CP-SAT feasibility model (`random_seed=42`).
3. **`shifting_bottleneck`**: Compiled `-O3` C++ Adams-Balas-Zawack Shifting-Bottleneck Procedure with exact Carlier $1 \mid r_j, q_j \mid L_{\max}$ branch-and-bound single-machine solver + cycle-safe reoptimization, followed by deterministic seed-perturbed SBP restarts (halting immediately on `makespan <= H` or remaining CPU budget).
4. **`critical_block_tabu`**: Compiled `-O3` C++ multi-start Nowicki-Smutnicki N5 critical-block Tabu Search (initialized from deterministic MWKR/SPT/LPT/MOPNR + randomized active schedules on restarts, Taillard lower-bound move evaluation, tabu tenure + aspiration + intensification restarts, halting immediately on `makespan <= H` or remaining CPU budget).
5. **`shared_incumbent_portfolio`**: Spends at most `0.25 * C` CPU budget on Phase 1 (C++ Shifting-Bottleneck up to `0.05 * C` followed by Critical-Block Tabu Search up to `0.25 * C`, halting immediately if `makespan <= H`), then passes Phase 1's best incumbent schedule (domain-valid clamped start hints) to 1-worker OR-Tools CP-SAT (`random_seed=42`) for the remaining CPU budget (`C - elapsed_cpu`).

---

## 4. Resource Ceilings, Interleaving & Independent Checker

- **Budgets:** Primary `C = 2.0 s` and predeclared robustness pass `C = 2.5 s` (`96 × 5 × 2 = 960` bounded attempts, `<= 2,160` CPU-seconds ~ `36` CPU-minutes).
- **Hard ceilings per attempt:** `1` worker (strictly sequential, zero concurrent oversubscription), `2 GiB` (`2,147,483,648` B) aggregate live process-tree memory (monitored by parent supervisor over `/proc/<pid>` and live descendants), `3 * C` wall cap (`6.0 s` / `7.5 s`, hard `SIGKILL` on overrun), and `C` cold CPU cap covering solver execution through independent complete schedule verification.
- **Interleaving:** Within each budget pass (`2.0 s`, then `2.5 s`), iterate sequentially across all `96` roots; on root `idx`, run all `5` policies interleaved in rotated order `(idx + k) % 5` to eliminate thermal/cache order bias.
- **Independent Exact Integer Checker (`checker.py`):** Accepts `(machine_orders, starts)` (exact native `int`, rejecting `bool`, `float`, missing/duplicated/extra operations, negative starts). Reconstructs all `300` operations once, checks every job precedence, every adjacent machine interval in the declared machine order (`20` ops × `15` machines), and terminal `makespan <= H`. Fails closed on any defect.

---

## 5. Utility, Oracles & Mandatory Pass/Stop Gates

For instance `i` in 8-client block `b`, `y_i = 1` iff a valid schedule `<= H` passes the independent checker within `cpu_s <= C`, `wall_s <= 3C`, and `peak_tree_rss_bytes <= 2 GiB`; else `y_i = 0`. Capped work is `w_tilde_i = w_i` if `y_i == 1` else `C` (raw actual `w_i` is also recorded). With prefix allowance `P` (`P0 = C` for oracles, `0` for fixed methods):

$$U_b(P) = \frac{1}{8}\sum_{i \in b} y_i - \frac{P + \sum_{i \in b} \tilde{w}_i}{16 C}, \qquad P_{\max, b} = 2 C h_b - \Delta W_b$$

- **Per-client oracle:** Maximizes `(y_i, -w_tilde_i)` across the 5 policies per instance.
- **Block-constant oracle:** Picks one fixed policy per block maximizing `U_b(0)`.
- **Six Mandatory Pass Gates (MUST ALL HOLD AT BOTH `C = 2.0 s` AND `C = 2.5 s`):**
  1. `oracle_solved - best_fixed_solved >= 5` out of `96` (reported separately for per-client and block-constant oracles; best fixed includes `shared_incumbent_portfolio`).
  2. Strictly positive aggregate oracle utility after `P0 = C` against highest aggregate fixed-method utility.
  3. Strictly positive paid utility gain (after `P0 = C`) over the best aggregate fixed method in **`>= 6` of `12` blocks**.
  4. At least **`2` distinct strategies** uniquely best on distinct blocks by paid utility.
  5. Zero unresolved verification or resource-accounting errors across all `960` attempts.
  6. `p95` complete-check CPU time `<= 5%` of `C` (`<= 0.10 s` / `<= 0.125 s`) on valid returns (with non-empty coverage).
