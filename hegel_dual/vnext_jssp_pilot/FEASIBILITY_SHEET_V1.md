# Hegel-Dual vNext · Frozen Feasibility Sheet v1 · Disposable `20 × 15` JSSP Ceiling Pilot

| Item | Frozen scope |
|---|---|
| Branch | `exp/vnext-jssp-ceiling-pilot`, branched from archived `feat/hegel-dual-rsi @ d0c3b34c191ec8e1b264216b0f13ca98d43e91e0` |
| Authority | User-authorized Exit-1 disposable ceiling pilot under Tier-2 Turn 22 (`Hegel_Dual_T22_Independent_Ruling.md`, §3.3) |
| Exclusions | No adaptive learner, negative store, Lean certification claim, live LLM spend (`$0`), or edits to frozen `feat/hegel-dual-rsi` files or the 25 historical `PROTOCOL_PINS` |

## 1. Scientific purpose and stopping contract

This exposed diagnostic measures whether five public scheduling policies leave enough economic headroom to pay a per-block acquisition allowance `P0 = C`. The task is deadline-constrained, nonpreemptive job-shop scheduling with integer durations. The per-client and block-constant oracles are hindsight upper bounds only. Neither is a deployable policy.

Section 5 fixes the three possible verdicts. There are no rescue-size retries, seed changes or threshold adjustments. Before the first attempt, reserve all 96 roots permanently in `pilot_exposure_ledger.json` with `eligible_for_future_evidence = false`. Exclude them from all subsequent evaluation splits. Append every attempt to `attempts.jsonl`, including misses, timeouts and errors. Replay that log to produce `summary.json`. Never resume or overwrite a run.

## 2. Frozen exposed panel and horizon law

| Parameter | Locked value |
|---|---|
| Namespace | `exposed_ceiling_pilot` |
| Schema version | `hegel_dual.vnext_jssp_pilot.v1` |
| Disclosed master seed | `hegel-dual-vnext-jssp-ceiling-pilot-v1-2026-12-24` |
| Dimensions | `J = 20` jobs × `M = 15` machines. Each of the 20 jobs visits each machine `0..14` exactly once, for 300 operations. |
| Panel | The Cartesian product of the three routing laws, two duration laws and replicates `0, 1` in the order below, with replicate varying fastest. Each of the 12 blocks has 8 slots numbered `0..7`, giving 96 roots. |
| Routing | `UNIFORM_PERM` shuffles all machines per job. `STAGE_FORWARD` independently shuffles each stage `[0..4]`, `[5..9]`, `[10..14]` per job and visits stages in forward order. `STAGE_BIDIR` uses the same shuffles with a fair per-job coin for forward or reverse stage order. |
| Durations | `UNIFORM_1_99` draws independent uniform integers in `[1, 99]`. `BOTTLENECK_2X` doubles those draws on three distinct uniformly selected machines held fixed across the block. |
| Blind solver input | `learner_view` contains only `(instance_id, num_jobs, num_machines, horizon, jobs)`. Each job is a tuple of `(machine, duration)` pairs. The evaluator seals block identity, routing and duration laws, replicate, bottleneck machines, load bound `L` and reference makespan `R`. |

Derive each substream by hashing the UTF-8 fields `(namespace, version, block_id, slot, purpose, master_seed)` with SHA-256. Prefix each field with its decimal byte length and `:`, joining frames with `|`. Use `routing/duration/replicate` as the block ID, per-slot purposes `routing`, `duration`, `instance_id` and the block-wide pair `("block", "bottlenecks")`. The stream hashes the raw digest followed by an unsigned 8-byte big-endian counter starting at zero. Use rejection sampling for bounded draws and Fisher–Yates for shuffles. Prefix the first 16 hex digits of the instance ID digest with `jssp-`.

Set `L` to the maximum of the largest job duration sum and the largest machine load. To obtain `R`, repeatedly append the eligible next operation minimizing `(max(job_ready[j], machine_ready[m]) + duration, job, op)`. Its resulting schedule has makespan `R`. Freeze **`H = (L + R) // 2`** before solving. Count every root, including infeasible horizons and `L == R`. Record panel construction time separately. Solvers pay for any recomputation within their CPU cap.

## 3. Five frozen policies

The following table also fixes the tie order for scoring. All policies receive the same blind instance.

| Order | Policy | Search |
|---|---|---|
| 1 | `cpsat_default` | Run the unhinted CP-SAT feasibility model. |
| 2 | `cpsat_mwkr_hint` | Compute the active MWKR schedule. Return it immediately if feasible by `H`. Otherwise pass its starts and makespan to CP-SAT. |
| 3 | `shifting_bottleneck` | Run the native shifting-bottleneck procedure (SBP) with Carlier subproblems. |
| 4 | `critical_block_tabu` | Run the native multi-start N5 tabu search. |
| 5 | `shared_incumbent_portfolio` | Phase 1 runs SBP then tabu from the SBP machine orders when available. Stop on the first horizon-feasible schedule. Otherwise phase 2 passes the best complete incumbent's starts and makespan to CP-SAT, or uses an unhinted model if none exists. Retain the earlier incumbent on an equal makespan. |

### Dispatch, CP-SAT and hints

**Giffler-Thompson active MWKR** (most work remaining) is shared by the Python hint policy and native `dispatch(0)`. At each step consider only the next unscheduled operation of each unfinished job. Compute `s = max(job_ready[j], machine_ready[m])`. The lexicographic minimum of `(s + duration, machine, job, op)` gives the earliest completion `e_star` and machine `m_star`. Among eligible operations on `m_star` with `s < e_star`, minimize `(-remaining_job_work, s, job, op)`. Remaining work includes the current operation. Append the winner at `s`, update both ready times and subtract its duration.

**OR-Tools 9.14.6206 CP-SAT** uses integer starts in `[0, H - duration]`, fixed-size intervals, job precedence constraints and one `AddNoOverlap` per machine. An empty domain ends the phase. Use no objective, `num_search_workers=1`, `random_seed=42` and `stop_after_first_solution=True`.

Both hinted paths use **proportional scale-and-clip**. For each start `s` and incumbent makespan `B`, use `v = (int(s) * H) // int(B)` when `B` is known and `B > H`, otherwise `v = int(s)`. Add the hint `min(H - duration, max(0, v))`. Hints never constrain feasibility.

### Native algorithms and provenance

Both native searches are custom C++17 implementations in `jssp_native.cpp`. Each call seeds `std::mt19937_64` with `int(instance.canonical_digest()[:16], 16)`. The digest is SHA-256 of the compact UTF-8 JSON encoding of `(num_jobs, num_machines, horizon, jobs)`, excluding the instance ID. A topological traversal of job and machine arcs gives earliest starts, tails and makespan. Record only complete acyclic incumbents, keeping strict improvements. Stop at `makespan <= H` or process-CPU expiry. An over-horizon incumbent may inform another phase but cannot be submitted as a solution.

**Adams-Balas-Zawack SBP with exact Carlier branch and bound.** Start each pass with no fixed machines. For every unfixed machine, solve the relaxed single-machine problem minimizing `max(completion + tail)` with releases from graph heads and delivery times from tails. Use nonpreemptive Schrage for candidate orders, the preemptive relaxation for lower bounds, and Carlier branching on release and delivery times. A timeout aborts the search without claiming an unfinished subproblem as optimal.

- On pass zero, install the order of the machine with highest cost, breaking ties by lowest machine index. On restart `pass >= 1`, shuffle subproblem task order, then choose by `rng() % near.size()` from machines costing at least `high - slack`. Compute `slack = (int64_t(high) * (1 + pass % 5)) / 100` with integer floor division. Shuffle the previously fixed machines on restarts.
- If inserting an order creates a cycle, drain ready off-machine operations and repeatedly take the highest-ranked eligible operation in the proposed order. Reoptimize each previously fixed row once after each installation, recomputing heads and tails without that row. Keep changes only when the graph makespan does not increase.

**Nowicki-Smutnicki N5 critical-block tabu search.** Start with supplied orders at restart `-1` when available. Restarts `0..4` use active dispatch by most work remaining, shortest processing time, longest processing time, most operations remaining and earliest completion, respectively. Later odd restarts use random priorities. Even restarts from 6 intensify from the best incumbent with `3 + rng() % 8` perturbation steps (3–10).

- Trace one longest path, randomly breaking predecessor ties. Consider adjacent pairs at critical block boundaries, excluding the first pair in the first block and last pair in the last block. Emit a two-operation pair at most once. If empty or perturbing, use all critical adjacent machine arcs.
- Order moves by Taillard lower bound then seeded random tie value. Evaluate acyclic swaps exactly and take the best admissible makespan. Perturbation shuffles moves and takes the first admissible swap. Forbid restoring the removed directed arc for `5 + rng() % 7` moves (5–11), with aspiration only for strict global improvement. Restart after 300 consecutive steps without a local improvement or when no move is admissible. Clear tabu memory on restart.

## 4. Runtime, resource limits and independent checking

### Common installation and fork safety

Use Linux, Python 3, OR-Tools `9.14.6206` and `g++ 11.4.0`. Record versions and common installation CPU and wall time separately, including compiler subprocess CPU. Build only in `/tmp` with flags `-O3 -std=c++17 -shared -fPIC -Wall -Wextra -Werror`. The cache key is SHA-256 of the source bytes, first line of `g++ --version` and each ordered flag, separated by NUL bytes with text encoded as UTF-8. Publish the complete library atomically at `/tmp/hegel_dual_jssp_native_<key[:16]>.so`. Report compiler version, flags, source SHA-256, cache key, path, hit status and **`native_binary_sha256`** computed from the actual loaded file bytes, including on cache hits.

Set **`JE_ARROW_MALLOC_CONF=background_thread:false`** before importing OR-Tools or PyArrow to suppress the jemalloc background thread. Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` during common installation and in each child. Prepare the common runtime once in the parent. Immediately before **every** attempt fork, require `len(os.listdir("/proc/self/task")) == 1`. Fail closed if the count differs or cannot be read.

### Budgets and supervision

Run the primary pass `C = 2.0 s` then the robustness pass `C = 2.5 s`. Run sequentially, one worker in one isolated process per attempt. Rotate the five policies by `(root_index + k) % 5` for `k = 0..4` in each pass. The 960 attempts have a combined nominal allowance of 2,160 CPU-seconds. Charge all per-instance work including model construction, dispatch, handoffs, search, extraction and independent verification.

- **Absolute process-CPU deadlines.** Set `begin = time.process_time()`, `_VERIFY_RESERVE = 0.02` and `_HANDOFF_RESERVE = 0.001` seconds. The search deadline is `begin + C - _VERIFY_RESERVE`. Portfolio phase 1 uses `begin + 0.05 * C - _HANDOFF_RESERVE` for SBP and `begin + 0.25 * C - _HANDOFF_RESERVE` for tabu, both measured from the same origin and capped by the search deadline. Record actual elapsed process CPU at the end of phase 1 as `phase1_handoff_cpu_s`.
- **Remaining time.** Recompute the remaining allowance immediately before native calls and CP-SAT. Native code checks `CLOCK_PROCESS_CPUTIME_ID`. Skip exhausted native phases. Skip CP-SAT if its allowance on entry or after model construction is `<= 0.005 s`. Otherwise use the remaining seconds as the CP-SAT time limit.
- **Live CPU watchdog.** Poll every `POLL_S = 0.010 s` (10 ms). Traverse `/proc/<pid>/task/*/children` recursively, counting each PID once per poll. Sum `utime + stime` from `/proc/<pid>/stat` across the live tree, divide by `SC_CLK_TCK` and retain the maximum as `live_tree_cpu_peak_s`. Include descendant memory and CPU whenever sampled. Any observed descendant permanently sets `unexpected_descendant = True` and `resource_error = True`, precluding `SOLVED`. A descendant violation within limits yields `SOLVER_ERROR` unless verification failed.
- **Hard termination.** Send `SIGKILL` to the process group on live CPU above `C + 0.05 s`, wall time reaching `3 * C` (6.0 or 7.5 s), or tree memory above 2 GiB (2,147,483,648 bytes). The 50 ms CPU grace lets a child finish writing JSON. A measured limit kill is an accounted miss. Record live RSS and conservatively bound peak tree RSS using sampled per-process high-water marks, child `VmHWM` and `wait4` maximum RSS.
- **Strict scoring.** Use `effective_cpu_s = max(child_cpu_s or 0.0, child_rusage_cpu_s, live_tree_cpu_peak_s)`. Credit requires `effective_cpu_s <= C`, wall time `<= 3 * C` and peak tree RSS `<= 2 GiB`. Classify measured breaches in priority order as `MEMORY_LIMIT_EXCEEDED`, `WALL_TIMEOUT` or `OVER_CPU_CAP`. Even within the grace interval, a CPU overrun is a miss.

### Checker and replay

The independent checker revalidates the instance, including positive integer dimensions, nonnegative integer horizon, exact tuple structure and lengths, one visit per machine per job, and native integer durations of at least one. The schedule must be a dictionary with **exactly** `{"starts", "machine_orders"}`. Reject extra keys, including a claimed makespan. Require nonnegative starts and exact native integer indices and times, excluding booleans and floats. Check the shape, machine assignment and unique coverage of all 300 operations, every job precedence and adjacent machine interval, then recompute the makespan and require it to be at most `H`.

Decode complete child JSON even after abnormal termination. A completed rejection always yields `INVALID_SCHEDULE` and `verification_error = True`, including after a CPU, wall or memory breach. Rejection summaries retain attempt identifiers, `check_reason`, `check_cpu_s` and the computed `makespan` when available. Replay checks structural consistency without regenerating instances. It rejects a verified return without an `OK` reason, check time or structurally valid nonempty schedule. It also rejects either `child_vm_hwm_bytes` or `rusage_maxrss_bytes` above `peak_tree_rss_bytes`.

Report `submitted_candidate_count`, `valid_return_count` and `rejected_candidate_count` separately for each budget. Only valid returns enter `check_p95_cpu_s`. A completed, verified schedule counts as a valid return even when an accounted limit breach denies solve credit.

## 5. Utility, gates and dual-oracle verdict

For client `i`, let `y_i = 1` only for a verified schedule within every limit and with clean accounting. Otherwise set `y_i = 0`. Record actual work `w_i` on every attempt. Charge `w_tilde_i = w_i` for a success and `C` for a miss. Use integer nanoseconds and exact rational comparisons. Each block has eight clients. Charge prefix `P = C` once per block for each oracle and `P = 0` for fixed methods.

$$U_b(P) = \frac{1}{8}\sum_{i \in b} y_i - \frac{P + \sum_{i \in b} \tilde{w}_i}{16 C}, \qquad P_{\max, b} = 2 C h_b - \Delta W_b$$

Here `h_b` and `delta_work` are the oracle's extra solves and change in capped work against the aggregate fixed utility champion. The per-client oracle maximizes `(y_i, -w_tilde_i)` per client. The block-constant oracle chooses one policy maximizing `U_b(0)` for the block. Break ties by the policy order in Section 3. Include the portfolio in all fixed baselines.

Evaluate all six gates separately for each oracle at **both** budgets.

1. Solve at least five more of the 96 roots than the fixed policy with the most solves.
2. Achieve strictly positive mean paid utility gain over the fixed policy with the highest aggregate utility.
3. Achieve strictly positive paid utility gain in at least 6 of 12 blocks against that same aggregate utility champion.
4. Have at least two distinct policies each uniquely best on a different block by utility. A uniform per-block prefix charge leaves these rankings unchanged.
5. Require a complete, consistent attempt matrix and zero verification or resource-accounting errors.
6. Require a nonempty set of valid returns and nearest-rank p95 complete-check CPU time `<= 0.05 * C` (0.10 s or 0.125 s).

Report `per_client_passed_both_budgets` and `block_constant_passed_both_budgets` at the top level. Each flag requires all six gates at both budgets for the named oracle. Apply Turn 22 §3.3 as follows.

| Verdict | Required result |
|---|---|
| `PASS_TO_VNEXT_DESIGN_REVIEW` | Both oracles pass all six gates at both budgets. |
| `PASS_INSTANCE_CONDITIONED_ONLY` | The per-client oracle passes all six gates at both budgets. The block-constant oracle fails at one or both budgets. All integrity, verification and p95 gates pass. |
| `STOP_END_JSSP_DOMAIN_PROPOSAL` | The per-client oracle fails at either budget, or any integrity, verification, resource or p95 gate fails. |
