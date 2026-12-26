# Gate G2a Phase B Run 1 — Neural DEV-128 Diagnostic Report & Run 2 (`g2a_v2`) Remediation Plan

- **Branch & Audited Code Commit**: `feat/hegel-o2o-universal` @ `94b71c65c7a8d9d5ac2f2fb9dc5aa91931887090` (pushed before execution; zero edits to protected G1 files or certified Phase A CPU modules)
- **Hardware & Schedule**: 4× NVIDIA GeForce RTX 2080 Ti (11 GiB, FP16), pinned `Qwen3-4B-Instruct-2507` NF4 + FP16 LoRA (`r=16, alpha=32`), profile `scaled_8u` (`64` SFT + Design-B updates, `8` World-Aware RLOO updates per arm)
- **Custody Seals**: `LOCKED_PILOT` (`0` runs), `G2a SEALED_CONFIRM` (`0` runs), and unseen `D4` (`tests/hegel_o2o/test_d4_guard.py` 7/7 PASS) remain **100% sealed**.
- **Official Automated Verdict**: **`HOLD_CONFIRM_PROTOCOL`** (`B1 FAIL · B2 FAIL · B3 FAIL · B4 FAIL`, `official_certification_eligible = False`)
- **Independent Tier-1 Read-Only Audit (`gpt-6.3-astra @ ultra`)**: Confirmed Run 1 execution integrity (`0` protocol errors, `100%` syntax validity, exact digest & hash reproducibility), validated `HOLD_CONFIRM_PROTOCOL` as a severe **policy under-training & silent-rejection competence hold** (NOT an architectural falsification), and identified five P0 root causes — including a critical **P0-5 scientific identifiability finding** regarding `scope_blind` and the current teacher.
- **Primary Evidence Artifacts**:
  - Certified B0 Canary v3 Report: `docs/hegel_o2o/g2a_phase_b_reports/b0_canary_report.json`
  - Official DEV-128 Neural Report: `docs/hegel_o2o/g2a_phase_b_reports/g2a_neural_dev_report.md` & `.json`

---

## 1. Execution, Compute, & Integrity Summary

| Stage | Slurm State / Exit | Wall-Clock (4 GPUs) | GPU-Hours | Peak NVML VRAM | Protocol / Replay / Custody Errors |
|---|---|---:|---:|---:|---:|
| B0 Canary v3 (`hegel_o2o`) | `COMPLETED 0:0` | `00:11:27` | `0.76` | `7.164 GiB` (`<= 9.50`) | `0` (`B0_CANARY_PASS = true`, `scaled_8u`) |
| 4-Arm SFT (`64u`) + RLOO (`8u`) | `COMPLETED 0:0` | `02:46:06` | `11.07` | `8.639 GiB` (`<= 9.50`) | `0` overflow skips, `0` sibling leaks, max replay diff `0.189` (`p95 <= 0.0209`) |
| 11-Cell DEV-128 Eval (`11,264` eps) + Certify | `COMPLETED 0:0` | `02:22:03` | `9.47` | `< 7.5 GiB` | `0` across all 11 B1 error counters; `11/11` checkpoint digests verified |
| **Total Run 1 Compute** | **All Clean (`0` stderr)** | **`05:19:36`** | **`21.30`** | **`<= 8.64 GiB`** | **`0` protocol mismatches** |

- **Locked G0 Backbone Digests** (verified across B0 and all 8 SFT/RLOO reports):
  - `snapshot_sha256 = dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9`
  - `tokenizer_sha256 = a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794`
  - `chat_template_sha256 = 40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541`
- **Specification Discrepancy Noted by Tier-1 Audit**: `docs/hegel_o2o/G2A_PHASE_B_NEURAL_SPEC.md` originally stated `max_abs_diff < 0.01`, whereas `94b71c65c` calibrated the FP16+NF4 replay guard to `p95 <= 0.025, max <= 0.50` (`neural_protocol.py:36-51`, observed B0 `p50=0.00024, p95=0.0116, max=0.0854`, production worst `p95=0.0209, max=0.1894`). Run 2's spec (`g2a_v2`) will formally align the written spec to the calibrated FP16 tolerance (`p95 <= 0.025, max <= 0.50`), and will export evaluated adapter digests directly inside `g2a_neural_dev_report.json`.

---

## 2. Run 1 DEV-128 Quantitative Results (128 Worlds, 108 Clusters, 10,000 Stratified Paired Draws)

### 2.1 Primary 4-Arm Execution & Performance (`step_8`)

| Arm | Episodes | Syntax Valid | Exec-Valid Decisions | Valid Terminal | Accepted Lifts | Accepted Patches | Pooled Task B [95% CI] | Pooled Task A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hegel_o2o` | 1,024 | 100.00% | 60.89% (`2,310/3,794`) | **60.84%** (`623/1,024`) | 25 | **0** | `1.86416 [1.58078, 2.13535]` | `2.00088` |
| `graph_cache` | 1,024 | 100.00% | 61.90% (`2,125/3,433`) | **64.36%** (`659/1,024`) | 38 | **0** | `1.91887 [1.65455, 2.16973]` | `2.19934` |
| `flat_rl` | 1,024 | 100.00% | 58.52% (`2,319/3,963`) | **50.29%** (`515/1,024`) | 59 | **0** | `1.21248 [0.92059, 1.50521]` | `1.51219` |
| `r1_tool` | 1,024 | 100.00% | 69.30% (`4,936/7,123`) | **27.44%** (`281/1,024`) | **0** | **0** | `-0.04051 [-0.25051, 0.19240]` | `0.04738` |

- **Gate B1**: All 11 protocol/replay/budget/custody error counters were `0`, all 4 teacher audits passed, and syntax validity was `100.00%` across all `18,313` primary decisions. B1 failed **solely** because every arm missed `>= 95%` valid terminal completion (`50.73%` pooled).
- **Gate B2 & B3 (Hegel Block 0 / Block 1)**: Mean Task B `1.91496 / 1.81336` (target `>= 6.60`), solvable held-out `31.8% / 30.9%`, stale `0.00000 / 0.00000`, stationary Task B `4.95 / 4.08`, verified reuse `0.00781 / 0.00391` (`4 / 2` episodes), mechanism counts (`0` twin pairs, `0` OR preserved, `0` second shocks, `0` D3 solvable/unidentifiable, `4` spurious stationary lifts, `15 / 26` unsupported off-clamp deployments).

### 2.2 Paired Architectural Contrasts, `2×2` Crossover, & Controls (Descriptive Under Run 1)

| Contrast / Effect | Block 0 | Block 1 | Pooled Mean [95% CI] | Gate B4 Status |
|---|---:|---:|---:|---|
| `hegel_o2o - flat_rl` (Task B) | `+0.80566` | `+0.49770` | **`+0.65168 [+0.34018, +0.96377]`** | Positive on both blocks (`LCB > 0`) |
| `hegel_o2o - r1_tool` (Task B) | `+2.22449` | `+1.58484` | **`+1.90467 [+1.62102, +2.18146]`** | Positive on both blocks (`LCB > 0`) |
| `hegel_o2o - graph_cache` (`J_HH - J_GG`) | `-0.24520` | `+0.13578` | `-0.05471 [-0.27291, +0.15959]` | `LCB < -0.08` (`FAIL`) |
| Crossover Memory Main Effect (`delta_M`) | — | — | **`+0.21917 [+0.10655, +0.33045]`** | Strictly positive (descriptive; see caveat) |
| Crossover Weights Main Effect (`delta_theta`) | — | — | `-0.27388 [-0.47452, -0.07182]` | Negative (Graph gained `+0.763` vs Hegel `+0.340` in 8 RLOO steps) |
| Crossover Interaction (`delta_int`) | — | — | **`+0.47861 [+0.29672, +0.66717]`** | Strictly positive (asymmetric: `J_HH=1.864, J_HG=1.406, J_GH=1.899, J_GG=1.919`) |
| `hegel_o2o` RLOO Internalization (`step 8 - step 0`) | — | — | `+0.34049 [+0.19625, +0.48332]` | `1.5237 -> 1.8642` |
| `graph_cache` RLOO Internalization (`step 8 - step 0`) | — | — | `+0.76264 [+0.53191, +0.98547]` | `1.1562 -> 1.9189` |
| Control: `hegel_o2o - episode_reset` (112 worlds) | — | — | **`-0.61904 [-0.83033, -0.41299]`** | `FAIL` (`episode_reset` reached `72.0%` valid terminal vs `60.8%` native) |
| Control: `hegel_o2o - scope_blind` (16 worlds) | — | — | `-0.00469 [-0.01000, -0.00094]` | `FAIL` (see P0-5 identifiability discovery below!) |
| Control: `hegel_o2o - blanket_invalidation` (24 worlds) | — | — | `-0.06027 [-0.15476, +0.01875]` | `FAIL` |

**Honest Interpretation of Crossover**: While `delta_M = +0.219` and `delta_int = +0.479` are statistically crisp descriptive results on Run 1, the crossover is highly asymmetric (`J_HH - J_HG = +0.458`, losing `115` clean terminals on `M G`, whereas `J_GH - J_GG = -0.020`, losing only `2` clean terminals). Given severe under-training and `93.55%` header-normalized prompt identity between Hegel and Graph SFT banks, this cannot yet be claimed as proof of learned epistemic organization without competence recovery and header-vs-content controls.

---

## 3. Root-Cause Diagnosis (Backed by Per-Decision Error Trace & Tier-1 Codex Verification)

A 12-world batched DEV Block 0 per-decision trace (`hegel_o2o step_8`, `graph_cache step_8`, `hegel_o2o step_0`), full per-episode shard inspection, and independent CPU verification on `TRAIN_DIAG` (`block=8`) isolated **five P0 root causes**:

### P0-1 — Silent Pre-Execution Rejections Create a Deterministic Greedy Infinite Loop
In `neural_protocol.py:863-888`, commands rejected by `_check_episode()` or `_check_budget()` (`Unknown probe index`, `Insufficient budget including terminal reserve`) advance `model_decisions` and `consecutive_repeats` **without appending any error token to `E` or changing a single byte of `render_prompt()`**. Under deterministic greedy evaluation, one illegal command repeats 4 times verbatim and triggers `Repeated command limit -> force abstain`. This accounts for the majority of the `2,018/4,096` failed episodes across all 4 arms and explains `t=0` commissioning collapse (`9%` valid terminal for Hegel, `0%` for Graph, `5%` for Flat, `9%` for R1): actors buy `16–19` inspections until `free = 0`, emit one more `["I", ...]`, get silently rejected 4 times, and abort.

### P0-2 — Severe SFT Action/Token Imbalance, Under-Training, and Design-B `1/384` Scaling
- **Compressed SFT**: Only `64` updates (`1` epoch of `2,048` rows = `19.2%` of Hegel's `10,672` verified TRAIN decisions; `12.8%` of R1's `15,978`). Gradient norms exceeded clip `1.0` on `61–64/64` updates across all 4 arms; final losses remained `0.31–0.35`, with per-verb greedy exact match on DEV Block 0 below `16%` (`I: 8.8%`, `O: 3.8%`, `S: 11.8%`, `E: 0.0%`, `V: 0.0%`).
- **Action/Token Skew**: Of Hegel's `18,933` supervised actor tokens (incl. EOS), `L` (`27.99%`) and `I` (`27.03%`) dominate while first-episode `["S"]` gets **`0.95%`** (`180` tokens; only `14/177` `free=0` stopping examples!), `["E"]` gets **`0.36%`** (`10/504` rows!), and `["A"]` gets **`0.23%`** (`11` rows). At `t=0`, `I -> I` occurs `344` times vs `I -> S` only `39` times.
- **Design-B Scaling**: `train_sft.py:59-66` divides preference loss by `384`, making effective Design-B loss contribution `~0.00045` at zero margin despite nominal `design_b_weight = 0.25`.
- **Why `episode_reset` Beat Native Hegel by `+0.619`**: Broken `t=0` commissioning polluted `M H` with incomplete/unfamiliar dependency records that triggered invalid `O`/`R`/`I` repeat-loops; wiping `M H` at `t>=1` let the under-trained policy fall back to bare `["S"]` on pre-shift episodes (`t=1..2` hit `98%–100%` valid terminal). On `TRAIN_DIAG`, the competent Hegel teacher reverses this completely (`7.32930` native vs `4.81016` `episode_reset`).

### P0-3 — Shuffled Positional Probe Indexing (`["O", idx]`) Conflicts With Node-ID Verbs
Every verb except `O` addresses nodes by integer ID (`I, V, E, P, L, R`); only `O` used a shuffled menu index `0..15`, causing `Unknown probe index` to become the #1 failure mode (`105` in Hegel `step_0`, `63` in Hegel `step_8`, `36` in Graph `step_8`). Complete enumeration of all `4,096` TRAIN menus proved bare node-only `["O", node_id]` is ambiguous on `3,968/4,096` menus, whereas **`["O", node_id, "<query>"]`** is a **100% exact bijective relabeling** of the existing public probe menu with zero tariff or semantic change.

### P0-4 — Zero Accepted Patches & Zero-CoT Rational Arithmetic Bottleneck
Across `4,096` primary episodes, **zero local patches were accepted** across all 4 arms (`0` Hegel, `0` Graph, `0` Flat, `0` R1), and R1 had `0/617` accepted writes. In Hegel's SFT bank, `300/384` lifts and `94/128` patches require reduced rational strings without scratchpad tokens. Crucially, the Tier-1 audit demonstrated live on `TRAIN_DIAG` that **`g2a_v1`'s ALREADY-EXISTING neutral polynomial AST syntax** — e.g., `["L", 27, ["+", ["*", ["/", ["-", "253", "5"], "124"], "x"], "5"]]` (max `35` tokens, zero host inference, verified by the exact same `NeutralPersistentEnv`) — achieves **`237/237 (100%)` acceptance and `7.32930` Task B across all 4 arms**.

### P0-5 — Deepest Scientific Finding: `Hegel Teacher == Graph Teacher == Scope-Blind Hegel Teacher` Under Current `g2a`!
Independent regeneration of the TRAIN SFT banks and live `TRAIN_DIAG` (`block=8`) rollouts uncovered a fundamental identifiability constraint in the current `g2a_v1` benchmark + teacher design:
- After normalizing the `M H` / `M G` header, **`1,916 / 2,048` (`93.55%`)** of Hegel and Graph SFT prompts are **byte-identical** (`128` Hegel prompts contain `W[`, `4` Graph prompts contain `W[`, and **`0/2,048` prompts in either bank contain `X[`**!).
- On `TRAIN_DIAG` (`block=8`, 64 worlds, digest-matched Qwen tokenizer):
  - **Hegel teacher**: `Task B = 7.32930`, `100%` held-out, `32.99%` reuse (`B2 PASS, B3 PASS`)
  - **Graph teacher**: `Task B = 7.32930`, `100%` held-out, `32.99%` reuse (`B2 PASS, B3 PASS`)
  - **Scope-blind Hegel teacher** (`_ScopeBlindMemory`, stripping `W`/`X`): **`Task B = 7.32930` — IDENTICAL on all `1,329 / 1,329` commands!**
  - **Flat teacher**: `7.27492` (`99.95%` held-out, `32.55%` reuse)
  - **R1 teacher**: `7.14523` (`98.64%` held-out, `31.82%` reuse)
  - **Hegel `episode_reset` teacher**: `4.81016` (`75.36%` held-out, `9.28%` reuse, `FAIL`)
  - **Always `["S"]` baseline**: `3.71875` (`51.47%` held-out, `0%` reuse, `100%` clean terminals, `FAIL`)

**Why this matters critically BEFORE launching Run 2**:
1. In `neural_eval.py:914`, Gate B4 currently **hard-requires** `control_wins["scope_blind"]` (`Hegel - scope_blind` 95% LCB `> 0` on 16 anti-transfer worlds) **even for `GO_REQUEST_SEALED_CONFIRM_BOUNDED_THESIS`**.
2. Yet because `ArmTeacher` solves second shocks using **current-episode** observations in `E` rather than persistent `W`/`X` records in `M H` (since `g2a` never re-queries an earlier exception point or allows old-episode `W` to certify a new shock), **even a 100%-optimal neural policy produces `Hegel - scope_blind = 0.00000` and would mechanically FAIL B4!**
3. Furthermore, once `graph_cache` has equal paid witness access (per Tier-W's fairness requirement), `hegel_o2o` and `graph_cache` have **identical Bayes-optimal public ceiling (`7.32930`)** on `g2a`, meaning:
   - `hegel_o2o` vs `flat_rl`, `r1_tool`, `episode_reset`, and `blanket_invalidation` are all genuinely identifiable and strongly positive (`+2.52` vs `episode_reset`, massive vs `blanket_invalidation`, strong vs neural `flat_rl` / `r1_tool`).
   - Any `hegel_o2o` advantage over witness-capable `graph_cache` on `g2a` can ONLY arise from **representation-induced sample efficiency / learnability** (how well a 4B neural policy learns/internalizes the same task from `M H` vs `M G`), NOT from an information ceiling gap — unless either (a) `BOUNDED_THESIS` is the honest Phase B target on `g2a` (with `scope_blind` either fixed to test actual scoped-exception retention or converted to a diagnostic/non-blocking check under `BOUNDED_THESIS`), OR (b) `W`/`X` persistent scope records genuinely differentiate multi-episode trajectories without changing protected Phase A `env.py`/`generator.py`.

---

## 4. Proposed Phase B Run 2 (`g2a_v2`) Remediation Plan (Pending Tier-W Ruling)

All Phase A CPU modules, neutral tariffs, arm fairness, and sealed custody splits (`LOCKED_PILOT`, `SEALED_CONFIRM`, `D4`) remain **100% untouched**.

1. **Versioned Neutral Protocol `g2a_v2`** (identical across all 4 arms, zero host helpers):
   - **Bijective Probe Addressing**: Replace shuffled `["O", idx]` with `["O", node_id, "<query>"]` and render `Q 27@124 27@125 ...` (preserving original ordering and nonstandard `*25` costs).
   - **Neutral Tool-Error Feedback & Public Allowances**: Append compact current-episode rejection tokens (`!probe`, `!node`, `!budget`, `!dup`, `!eval`, `!write`, `!rebind`) to `E` and display remaining `calls=<c> turns=<k>` in the header (preserving exact tariffs, `exec_valid=False` accounting, and 4-repeat truncation).
   - **Reconciled FP16 Replay Tolerance & Provenance**: Align written spec to `p95 <= 0.025, max <= 0.50`; include evaluated adapter & reference digests + per-motif/per-`t` breakdowns inside `g2a_neural_dev_report.json`.
2. **Transition-Balanced 8,192-Row SFT + Recovery Curriculum (`256` updates/arm, ~38 min/arm)**:
   - `3,072` commissioning rows (all 512 TRAIN `t=0` trajectories + stopping/budget-exhaustion reinforcement; for R1, include legitimate pre-marker `E` reads).
   - `4,096` later-episode rows with balanced verb & transition coverage (`I:256, V:512, O:1024, E:400, L:512, P:128, R:128, S:1024, A:112`, preserving `E->O`, `O->S`, `O->L`, `O->witness->P/L`, `V->R`, `L/P->S`, `V->O->A`).
   - `1,024` neutral recovery rows cloned from TRAIN prefixes with one corrupted public call (`!budget`, `!probe`, `!node`, `!rebind`, `!write`, redundant acquisition) and the arm-observable teacher's valid recovery target.
   - Fix Design-B preference scaling (`2` pairs/update across all `256` updates, removing hidden `1/384` under-weighting so `design_b_weight = 0.25` is meaningful).
3. **Pre-Registered `TRAIN_DIAG` (`block=8`) Ablation on Neutral Polynomial AST (`L`)**:
   - Before 4-arm production, screen `hegel_o2o` and `r1_tool` at `128` SFT updates (`16` `TRAIN_DIAG` worlds) comparing direct reduced fractions vs actor-written canonical polynomial ASTs (`["L", id, ["+", ["*", ["/", ["-", y, b], x], "x"], b]]`), choosing one identical format for all 4 arms.
4. **Stratified World-Aware RLOO (`16` updates/arm if requalified within `48` GPU-hours, fallback `8u`)**:
   - Stratify the `16` full-world groups across ALL 6 motifs (including OR, stationary, and both D3 conditions — Run 1's 8 random full worlds had `0` OR, `0` stationary, and `0` solvable D3!), and equalize the `48` prefix groups across all 6 decision families (`8` each).
5. **Strict `TRAIN_DIAG` (`block=8`) Competence Gates BEFORE Reopening DEV-128**:
   - Gate Stage 1 (`128` SFT, Hegel+R1 on 16 worlds): `>= 80%` valid terminal, `>= 13/16` `t=0` clean, demonstrated accepted `L`/`P`, above always-`["S"]` (`3.72`).
   - Gate Stage 2 (`256` SFT, all 4 arms on 64 worlds): `>= 90%` valid terminal, `>= 58/64` `t=0` clean, `>= 95%` exec-valid, `Task B >= 5.50`, held-out `>= 75%`, `0` protocol errors.
   - Gate Stage 3 (Post-RLOO on 64 worlds): all 4 arms `>= 95%` valid terminal (`>= 487/512`), Hegel clears B2/B3 competence (`Task B >= 6.60`, reuse `>= 0.20`, mechanisms working), PLUS header-only vs content-only crossover controls on `TRAIN_DIAG`.
   - Only after Stage 3 PASS: freeze checkpoints and evaluate all 11 DEV-128 cells **once** (`40–44` GPU-hours planned, hard cap `48` GPU-hours).

---

## 5. Specific Questions for Tier-W (`6.3 Astra Pro` Max) Ruling

1. **Run 2 Engineering & `g2a_v2` Approval**: Do you approve **`GO_PHASE_B_RUN2_TRAIN_DIAG_ONLY`** with the `g2a_v2` protocol changes (`["O", node_id, query]`, neutral `!error` feedback + `calls/turns`, `8,192`-row transition/recovery SFT = `256` updates, fixed Design-B scaling, `TRAIN_DIAG` AST-vs-affine screen, stratified `16`-update RLOO, `48` GPU-hour budget, and reconciled FP16 replay tolerance `p95 <= 0.025, max <= 0.50`)?
2. **Resolution of P0-5 (`scope_blind` Control & `Hegel vs Graph` Identifiability)**: Given Codex's proof that `Hegel teacher == Graph teacher == scope_blind Hegel teacher == 7.32930` (`1,329/1,329` identical commands on `TRAIN_DIAG`), how should Gate B4 handle `scope_blind` for Run 2 (before running any Run 2 code/GPUs)?
   - **Option 1 (Clean Operational Fix to `scope_blind` Control)**: Make `scope_blind` test genuine **scope-blind persistence** (replacing `local_patch` with `schema_lift` or stripping exception-preservation semantics in `Hegel` memory/scope handling, OR testing a genuine multi-episode scope-recall regime) while keeping `BOUNDED_THESIS` (`Hegel` crushes `flat_rl`, `r1_tool`, `episode_reset`, `blanket_invalidation` and matches full witness-capable `graph_cache`) as a valid Phase B win on `g2a`.
   - **Option 2 (Decouple `scope_blind` from `BOUNDED_THESIS`)**: Keep `episode_reset` and `blanket_invalidation` as mandatory B4 controls for `BOUNDED_THESIS`, and make `scope_blind` + `J_HH > J_GG` (or `delta_M > 0, delta_int > 0` verified under header-normalized controls) the discriminator between `BOUNDED_THESIS` and `FULL_THESIS` — preserving Run 2's honesty if competent `Hegel` and `Graph` tie near `~7.2` on `g2a`.
   - **Option 3 (Target a True `Hegel > Graph` Separation)**: Would you advise fixing `g2a_v2` competence first under Option 2 (proving a 4B LLM can master persistent multi-episode epistemic revision at `~7.0+` Task B and crush `flat_rl`, `r1_tool`, `episode_reset`, `blanket_invalidation`), OR introducing a clean, neutral `g2a_v2` multi-episode scope-reuse task regime where persistent `W`/`X` records genuinely reduce future probe/repair cost?
3. **DEV-128 Reuse & Custody**: Confirm that because Run 1 DEV-128 (`g2a_v1`) already informed Run 2 remediation (`g2a_v2`), Run 2's single frozen DEV-128 evaluation will be explicitly labeled as iterative development certification, while `G2a SEALED_CONFIRM` (`0` runs), `LOCKED_PILOT` (`0` runs), and unseen `D4` (`0` runs) remain 100% untouched until a separate Tier-W + user sign-off after Run 2 DEV passes.
