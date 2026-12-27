# Tier-W Plan-Fidelity, Integrity Audit & Dual-Domain Full-16 Milestone Dossier (`hegel_bidir_llm`)

> **Thread Policy Note (Fresh Canonical Project Alias)**: Opening `hegel-bidir-llm-code-gpt` (`6.3 Astra Pro`, max effort) under Criterion (d): major paradigm pivot from paused pure-math `hegel-bidir-sr-code-gpt` and Lean4 `hegel-dual-rsi-code-gpt` into general expensive-verification `Hegel + LLM` continual discovery across two heterogeneous real domains. This dossier is strictly self-contained with all 5 provenance anchors.

---

## Anchor 1: Repository, Branch, Pushed SHA & Reusable Code Inventory

- **Repository URL**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hegel-bidir-llm` (branched cleanly from `feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`)
- **Code/Experiment HEAD**: `69a9521f2` (all 1,632 live trials executed on `0bd36be09` / `69a9521f2`; this dossier is committed directly on top of `69a9521f2` and pushed to `origin/feat/hegel-bidir-llm` before sending).
- **Isolated Worktree**: `/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-bidir-llm`
- **Frozen Sibling Isolation (`0` modified bytes verified via `git diff --stat`)**:
  - `Hegel Machine/` (`feat/hegel-2d-hybrid @ 60ccfe5b4`, unified 2D Hegel monograph) — **`0` bytes diff**
  - `.worktrees/hegel-o2o-universal/` (`feat/hegel-o2o-universal`, ATMS + RLVR weight training on `node007`) — untouched
  - `.worktrees/hegel-2d-bprr/` (Lean `v4.15.0` / Mathlib coupled-theorem maintenance) — untouched
  - `.worktrees/hegel-bidir-align-sr/` (paused Option-A coupling-separation TMLR draft + 99-route archive) — untouched
  - `.worktrees/hegel-b1-alebench/` (`ALE-Bench` C++20 contest pilot) — untouched
- **Package Inventory (`hegel_bidir_llm/`)**:
  - **Shared domain-agnostic core** (`0` domain-specific imports, unchanged between Route A and Route B):
    - `hegel_bidir_llm/core/types.py`, `positive_tree.py`, `negative_tree.py`, `prior_bridge.py`, `controller.py`
  - **Route B (Strict-FP32 Triton KernelBench)**:
    - `hegel_bidir_llm/adapters/{kernelbench_policy,kernelbench_checks,kernelbench_eval,kernelbench_adapter,remote_kernelbench_adapter}.py`
    - `hegel_bidir_llm/workers/gpu_eval_ipc_worker.py`
    - `hegel_bidir_llm/backends/codex_low.py`
    - `hegel_bidir_llm/{checkpoint,runner}.py`
  - **Route A (Continual Cross-Task Scientific Equation Discovery)**:
    - `hegel_bidir_llm/adapters/{scidiscovery_data,scidiscovery_eval,scidiscovery_adapter}.py`
    - `hegel_bidir_llm/sci_runner.py`
- **Test & Forensic Verification**:
  - Full suite: `pytest -W error tests/hegel_bidir_llm/` -> **`378 passed, 0 failed, 0 skipped`**.
  - Three independent read-only Tier-L Codex `gpt-6.3-astra @ ultra` audits completed across builds and fixes; all P0/P1 findings resolved (including held-out split mutation test verifying **0** changes in prompts, train-only fitting, validation BIC, feedback, `T-` rules, or `K_human` weights across 576 Route A trials when `test_id`/`test_ood` were mutated).
  - Model/account compliance: **`0` calls to `gpt-6.2-astra`**, **`0` calls to `erzhu419-me`** (hard-rejected with `ValueError` in both runners and `codex_low.py`).

---

## Anchor 2: Original Conception & Evolution Arc

- **Core Thesis**: Replace item-by-item trial-and-error in expensive-verification LLM discovery with:
  1. **`T+` (Hypothesis & Verified Scope Tree)**: Tracks best verified executable candidate, certification scope (`stock` vs `edge_shape_ok`), and dead-loop / performance-stall detectors.
  2. **`T-` (Continual Cross-Task Executable Failure-Class Tree)**: Abstracts recurring failed candidates across turns and tasks into reusable AST/diagnostic predicates that act as **soft avoidance / pre-screen skips + prompt pitfalls** (reversible upon later certified reversal — explicitly **NOT** requiring `FP == 0` hard pruning).
  3. **`K_human` (Gap-Triggered Universal Principle Bridge + *Aufhebung* Structural Lifting)**: Supplies 10–12 domain-general human principles triggered by diagnosed failure/gap classes with **non-suicidal Bayesian Beta(1,1) soft weights** (fixing an earlier pilot bug where `other == []` caused priors to delete themselves), plus *Aufhebung* structural-change directives when local edits stall.
- **Lessons Inherited From Paused `feat/hegel-bidir-align-sr` (99-Route Archive)**:
  1. Requiring `FP == 0` hard deletion traps methods inside exact white-box logic where classical solvers dominate.
  2. Testing heavy continual abstraction on single-task, short-horizon, 1–2 ms sandboxes prevents `T-` amortization over flat reflection.
  3. Earlier `LLM-SR` pilot (`c824f7886`) suffered 3 concrete engineering bugs (self-destructing `K_human`, brittle `CLIFF_1/2` false positives on ground truth, and zero BIC/parsimony penalty causing ID-overfit OOD blowups). All 3 were fixed cleanly in `hegel_bidir_llm/`.
- **Why We Pivoted Here**: Following the `B -> A -> C` priority order approved by the user, we validated **one single unmodified `hegel_bidir_llm/core/`** across **Route B (strict-FP32 Triton GPU kernels)** and **Route A (cross-task scientific equation discovery)** across **two LLM backbones** (`Qwen3-4B-Instruct` 4-bit and `gpt-6.3-astra @ low`).

---

## Anchor 3: Exact Verbatim External Benchmarks & Counts

### Domain A — Continual Scientific Equation Discovery (16 Tasks: 8 Early + 8 Late)
Interleaved across 3 real scientific families (`llmsr`: 4, `ode`: 8, `nist`: 4; Early `[1..8]` = `P01, P05, P09, P13, P02, P06, P10, P14`; Late `[9..16]` = `P03, P07, P11, P15, P04, P08, P12, P16`):
- **`LLM-SR` benchmark** (`https://github.com/deep-symbolic-mathematics/llm-sr`, 4 tasks): `bactgrow` (`P01`), `oscillator1` (`P02`), `oscillator2` (`P03`), `stressstrain` (`P04`).
- **`ODE-Strogatz` benchmark** (`https://github.com/lacava/odeformer`, 8 tasks): `bacres1` (`P05`), `barmag1` (`P06`), `glider1` (`P07`), `glider2` (`P08`), `predprey1` (`P09`), `shearflow1` (`P10`), `shearflow2` (`P11`), `vdp1` (`P12`).
- **`NIST StRD` Nonlinear Regression** (`https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml`, 4 tasks): `Hahn1` (`P13`), `Chwirut1` (`P14`), `ENSO` (`P15`), `Nelson` (`P16`).
- **Zero-Leakage Protocol**: Prompts use strictly opaque IDs (`P01..P16`), train-only summary statistics (`<= 709` chars), and train-fitted multi-start L-BFGS-B/Nelder-Mead (`<= 4s` cap). Unified lower-is-better selection metric across all 6 arms: `bic_loss = val_nrmse * (1 + 0.03 * n_params + 0.005 * ast_nodes)`. Certification (`edge_qualified`): `val_nrmse <= 0.35`, 100% finite + bounded extrapolation on train-derived `X_probe` (64 LHS + 32 margin points), and ±1% relative parameter perturbation stability. `test_id_nrmse` and `test_ood_nrmse` are strictly post-hoc.

### Domain B — Strict-FP32 Pure-Triton GPU Kernel Discovery (16 Tasks: 8 Early + 8 Late)
- **`KernelBench`** (`https://github.com/ScalingIntelligence/KernelBench`, 100 L1 / 100 L2 / 50 L3 -> 16 balanced tasks across 4 families):
  - `matmul_l1`: `L1_12`, `L1_2`, `L1_10`, `L1_17`
  - `gemm_fused_l2`: `L2_12`, `L2_70`, `L2_63`, `L2_86`
  - `norm_reduction_l2`: `L2_30`, `L2_14`, `L2_84`, `L2_64`
  - `conv_fused_l2`: `L2_6`, `L2_23`, `L2_24`, `L2_79`
- **Hardware & Anti-Cheat Verifier (`jtl110gpu2`)**: RTX 3080 Ti 12 GB (`cc 8.6`), PyTorch `2.5.1+cu121`, Triton `3.1.0`, user-space `gcc 16.2.0`. Global TF32 disabled, `torch.set_float32_matmul_precision("highest")`, `tl.dot(..., input_precision="ieee")` enforced, AST + `TorchDispatchMode` host-op budget capping L2 GEMM/Conv calls to reference count, 1-seed-at-a-time VRAM hygiene, multi-seed (`100,101,102`), weight perturbation (`303`), and batch-17 `edge_shape_ok` (`202`).
- **Codex Isolation (`codex_low`)**: `gpt-6.3-astra` with `model_reasoning_effort="low"`, `--sandbox read-only --ephemeral`, fresh empty `tempfile.TemporaryDirectory()` cwd, strict NDJSON event allowlist rejecting any tool-call event.

---

## Anchor 4: Prior-Work & Killer-Baseline Contrasts

- **Reflexion** (`https://arxiv.org/abs/2303.11366`): Verbal self-reflection stored as unstructured episode history; directly represented by `arm1a_raw_reflect` and strengthened with static linting in `arm1b_raw_reflect_lint`. Contrasts with our executable cross-task AST failure-class pre-screening (`T-`) and gap-routed Bayesian principle cards (`K_human` + *Aufhebung*).
- **ReEvo** (`https://arxiv.org/abs/2402.01145`): Short- and long-term verbal reflections comparing high/low evolutionary heuristics; still relies on unstructured prose tips rather than executable cross-task failure-class predicates or reversible soft weights.
- **LLM-SR** (`https://arxiv.org/abs/2404.18400`): Evolutionary islands generating Python equation skeletons with BFGS parameter fitting; optimizes single problems independently without cross-task executable failure-class memory (`T-`) or stall-triggered *Aufhebung*.
- **FunSearch** (`https://doi.org/10.1038/s41586-023-06924-6`): Multi-island LLM program sampling with evaluator-in-the-loop selection; lacks explicit negative failure-class trees and structured domain-principle bridging.
- **KernelBench** (`https://github.com/ScalingIntelligence/KernelBench`, `https://arxiv.org/abs/2502.10517`): Standardized L1/L2/L3 PyTorch-to-GPU-kernel suite documenting correctness-vs-speedup gaps and reward-hacking hazards; adopted directly with stricter FP32/batch-17 anti-cheat enforcement.
- **The AI CUDA Engineer (Sakana AI)** (`https://sakana.ai/ai-cuda-engineer/`): Evolutionary CUDA synthesis demonstrating how lax verifiers get exploited by precision downgrades/caching; directly motivated our `TorchDispatchMode`, global TF32-off, and perturbation checks.
- **Kevin (Multi-Turn RL for CUDA)** (`https://arxiv.org/abs/2507.11948`): Multi-turn RL fine-tuning for CUDA kernel synthesis; represents our deferred Route C weight-internalization contrast vs frozen-LLM external bidirectional scaffolding.

---

## Anchor 5: Plan-Fidelity Audit & Complete 1,632-Trial Empirical Ledger

### 5.1 Plan-Fidelity Table

| Item | Status | Notes & Evidence |
|---|---|---|
| Shared unmodified `hegel_bidir_llm/core/` across A & B | `EXACT` | `0` bytes domain coupling; identical 6-arm controller & `MAX_PROMPT_CHARS = 4200` budget |
| Equal-budget 6 arms (`arm0`, `arm1a`, `arm1b`, `arm2`, `arm3`, `arm4`) | `EXACT` | Identical 1-shot example, fixed prompt header, turn budget, and seed schedule across all arms |
| Strict anti-cheat & zero `test_id`/`test_ood` leakage | `EXACT` | Passed 3 Tier-L read-only Codex audits + 576-trial held-out mutation test |
| Full 16-task Early `[1..8]` -> Late `[9..16]` continual streams | `EXACT` | All 3 sweeps completed `576 + 576 + 480 = 1,632` trials with **`0` infra errors** |
| Route B subject LLM (`Qwen3-4B` -> `gpt-6.3-astra @ low`) | `MODIFIED` | Gate-1A frozen 4-bit `Qwen3-4B` scored `0/60` on Triton 3.1 (runtime `M` in `tl.arange`, `tl.float32` as `other`, `trrop.language.dot`, `13/60` truncated). Pivoted Route B to `gpt-6.3-astra @ low`; kept `Qwen3-4B` on Route A AND added `gpt-6.3-astra @ low` on Route A |
| Static policy false positives & `arm4` `Lint` starving `T-` | `MODIFIED` | Track 1A canary caught ~50/120 false rejections (`allow_tf32=False`, `cudnn.flags(allow_tf32=False)`, `isinstance`, `torch.cuda.device`, `RuntimeError`). Fixed safely (`def isinstance` shadowing still blocked) and updated `controller.py:_learn` so `lint_skipped` still populates canonical `T-` rules |
| Route A truncation & broad `underfit_general` | `MODIFIED` | Canary had `59/144` truncations at `max_new_tokens=384` and `t_minus_nodes=0`. Raised to `768` + equation-only prompt (`0/576` truncated!) and calibrated train-only centered interaction (`P09`: `0.269 -> 0.839`), saturation, periodic, linear-on-nonlinear, and division-gated `unguarded_rational_denom` |
| Route C (`Qwen3-4B` LoRA/RLVR) & `n=3` confirmation | `DEFERRED` | Pending this Tier-W `6.3 Astra Pro` review |

---

### 5.2 Experiment 1 — Route A (`SciDiscovery`, `gpt-6.3-astra @ low`, 16×6×6 = **576 trials**, `0` infra errors, `max_prompt=2071`)

#### Overall
| Arm | pass@1 | pass@k | stock_pass@k | med_val_bic ↓ | med_test_id ↓ | med_test_ood ↓ | med_cert_bic ↓* | med_cert_ood ↓* | ood_rec(<0.05) | Lint | T- skips | Aufhebung | Escape ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_best_of_n` | 7/16 | 10/16 | 11/16 | 0.2174 | 0.1657 | 0.5851 | 0.0987 | 0.6240 | 3 | 0 | 0 | 0 | 3.8% |
| `arm1a_raw_reflect` | **9/16** | 10/16 | 11/16 | 0.2139 | 0.1434 | 0.6011 | 0.1113 | 0.4817 | 4 | 0 | 0 | 0 | 4.3% |
| `arm1b_raw_reflect_lint` | 7/16 | 11/16 | 12/16 | **0.1504** | 0.1327 | **0.2980** | **0.0446** | **0.2212** | 4 | 0 | 0 | 0 | 5.3% |
| `arm2_t_minus_only` | 8/16 | 11/16 | 12/16 | 0.1759 | **0.1160** | 0.5747 | 0.1702 | 0.8881 | 2 | 0 | 3 | 0 | 21.1% |
| `arm3_k_human_only` | 8/16 | 10/16 | 11/16 | 0.2585 | 0.1714 | 0.7449 | 0.1876 | 0.7176 | 2 | 1 | 0 | **22** | 9.1% |
| **`arm4_hegel_bidir_full`** | 7/16 | **`14/16` (87.5%)** | **`14/16`** | 0.1743 | 0.1285 | 0.3627 | 0.1879 | 0.4801 | **4** | 2 | **`6` (9 hits)** | 19 | **`31.6%` (6× vs 1b)** |

*\*Selection-bias note (important honest disclosure)*: `med_cert_bic` and `med_cert_ood` average **only over tasks each arm certified**. `arm1b` averaged over 11 easier tasks (scoring `FAIL` on `P01`, `P10`, `P03`), whereas `arm4` averaged over **14** tasks including those 3 hardest tasks (`P01=0.285`, `P10=0.223`, `P03=0.548`). On the **paired 16-task `best cert_bic` comparison** (where `FAIL` loses to any certified pass), `arm4` beats `arm0` (`7–5–4`), `arm1a` (`9–3–4`), `arm2` (`9–4–3`), `arm3` (`9–4–3`), and ties `arm1b` (`6–6–4`) while certifying **`+3` more tasks (`14/16` vs `11/16`)**.

#### Early `[1..8]` vs Late `[9..16]` (`pass@k` / `Escape` / `T- skips`)
- **Early `[1..8]`**: `arm0=6/8 (0.0%)`, `arm1a=6/8 (0.0%)`, `arm1b=6/8 (0.0%)`, `arm2=6/8 (22.2%, T-=2)`, `arm3=6/8 (11.1%)`, **`arm4=8/8 (100%, Escape=44.4%, T-=4)`**!
- **Late `[9..16]`**: `arm0=4/8 (5.6%)`, `arm1a=4/8 (7.7%)`, `arm1b=5/8 (9.1%)`, `arm2=5/8 (20.0%, T-=1)`, `arm3=4/8 (7.7%)`, **`arm4=6/8 (75%, Escape=20.0%, T-=2)`**!

#### Per-Task Certified Best `bic_loss` (`arm0` / `arm1b` / `arm2` / `arm3` / `arm4`) + Post-Hoc `test_ood_nrmse`
| Task | `arm0` | `arm1b` | `arm2` | `arm3` | `arm4` | `arm1b` OOD | `arm4` OOD |
|---|---:|---:|---:|---:|---:|---:|---:|
| P01 | FAIL | FAIL | FAIL | FAIL | **0.285** | FAIL | **0.395** |
| P05 | **0.0409** | 0.0446 | 0.151 | 0.124 | 0.263 | **0.0911** | 0.467 |
| P09 | **0.154** | 0.214 | 0.170 | 0.191 | 0.169 | **0.843** | 1.03 |
| P13 | 0.0438 | 0.0431 | **0.029** | 0.049 | 0.047 | **0.221** | 1.55 |
| P02 | **0.021** | 0.0217 | 0.0326 | 0.0241 | 0.0343 | 0.173 | **0.167** |
| P06 | 0.311 | 0.329 | 0.215 | 0.287 | **0.196** | 1.62 | **0.763** |
| P10 | FAIL | FAIL | FAIL | FAIL | **0.223** | FAIL | **0.493** |
| P14 | 0.182 | **0.169** | 0.182 | 0.184 | 0.180 | 1.90 | **1.23** |
| P03 | FAIL | FAIL | FAIL | FAIL | **0.548** | FAIL | **0.773** |
| P07 | **1e-09** | **1e-09** | **1e-09** | **1e-09** | **1e-09** | **1.54e-14** | **1.54e-14** |
| P11 | FAIL | 2.94e-07 | 0.272 | FAIL | **1e-09** | 4.61e-07 | **1.31e-14** |
| P15 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| P04 | 0.343 | 0.283 | 0.302 | **0.282** | 0.293 | **0.298** | 0.330 |
| P08 | **1e-09** | **1e-09** | 0.269 | 0.235 | **1e-09** | **2.15e-14** | **2.15e-14** |
| P12 | 0.383 | 0.132 | **0.00246** | 0.338 | 0.385 | **0.684** | 0.828 |
| P16 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |

- **Raw Mechanism Evidence (`arm4`)**:
  - `T-` learned `extrapolation_blowup/unguarded_rational_denom` and skipped **`6` real blowup candidates** (`9` hits): e.g. `P09 t1` `c0*x0*sin(c1*log(c2/x1))`, `P09 t2` `c0*x0*(c1/x1-x1)/(1+abs(c2*x0*x1))`, `P10 t2` `cos(x0)*cos(x1)/sin(x1)`, `P03 t3/t5`.
  - Exact discoveries on `arm4`: `P07` `-sin(x1) - 0.05 * x0 ** 2` (`ood=1.54e-14`), `P11` (`ood=1.31e-14`), `P08` (`ood=2.15e-14`), `P10` `cos(x0)*cos(x1)*sin(x1)/(1e-8 + sin(x1)**2)` (`ood=1.41e-8`).
  - `K_human` activations on `arm4`: `S10(79,41)`, `S07(40,29)`, `S09(40,12)`, `S03(16,7)`, `S08(15,7)`, `S02(1,0)`, `S04(1,0)`.
  - **Key Synergy Signal**: Neither `arm2` (`T-` only: `11/16`) nor `arm3` (`K_human` only: `10/16`) breaks `11/16`; combining them in `arm4` hits **`14/16 (87.5%)`** and **`31.6%` dead-loop escape (`6×` vs `arm1b`)**!

---

### 5.3 Experiment 2 — Route A (`SciDiscovery`, Local `Qwen3-4B-Instruct 4-bit`, 16×6×6 = **576 trials**, `0/576` truncated, `0` infra errors)

| Arm | Early pass@k | Overall pass@k | med_val_bic ↓ | med_test_ood ↓ | Late med_test_ood ↓ | Lint | T- (E→L) | Aufhebung |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_best_of_n` | 4/8 | 4/16 | 0.7312 | 1.0060 | 1.0060 | 0 | 0 | 0 |
| `arm1a_raw_reflect` | 5/8 | 5/16 | 0.7192 | 1.0515 | 1.0060 | 0 | 0 | 0 |
| `arm1b_raw_reflect_lint` | 5/8 | 5/16 | 0.7192 | 1.0515 | 1.0060 | 0 | 0 | 0 |
| `arm2_t_minus_only` | **6/8** | **6/16** | 0.7192 | 1.0532 | 1.0267 | 0 | **12 (1→11)** | 0 |
| `arm3_k_human_only` | **6/8** | **6/16** | 0.7251 | 1.0682 | 1.0222 | 0 | 0 | **38** |
| **`arm4_hegel_bidir_full`** | 5/8 | 5/16 | **0.6536** | **1.0346** | **0.9366** | 2 | **8 (2→6)** | 33 |

- `arm4` achieves **#1 lowest overall `med_val_bic` (`0.6536`)**, **#1 `Late med_test_ood` (`0.9366`, only arm `< 1.0`)**, and post-hoc `best test_ood_nrmse` paired wins **`13–3` vs `arm0`** and **`11–3–2` vs `arm1a/1b/2`**.
- Strong cross-task `T-` amortization: `arm2` (`1 -> 11`), `arm4` (`2 -> 6`).
- Honest limitation: frozen 4-bit `Qwen3-4B` stayed at `0/8` Late `pass@k` and `0/16 ood_rec(<0.05)` across all 6 arms (and `arm4` lost `best bic_loss` paired wins `7–8–1` to `arm1b`).

---

### 5.4 Experiment 3 — Route B (`KernelBench` Strict-FP32 Triton, `gpt-6.3-astra @ low`, 16×6×5 = **480 trials**, `0` infra errors, `981.7 MB` peak VRAM)

| Arm | pass@1 | pass@k | fast_eager | fast_compile | Lint | T- skips (E→L) | T- nodes | Aufhebung | Escape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_best_of_n` | **13/16** | 15/16 | 10/16 | 9/16 | 0 | 0 | 0 | 0 | 14.3% |
| `arm1a_raw_reflect` | 12/16 | 15/16 | 9/16 | 7/16 | 0 | 0 | 0 | 0 | **50.0%** |
| `arm1b_raw_reflect_lint` | 8/16 | 15/16 | 11/16 | 9/16 | 19 | 0 | 0 | 0 | 40.0% |
| `arm2_t_minus_only` | 11/16 | 15/16 | **11/16** | **9/16** | 0 | **8 (2→6)** | 12 | 0 | **50.0%** |
| `arm3_k_human_only` | 9/16 | 15/16 | 10/16 | 8/16 | 17 | 0 | 0 | 11 | **50.0%** |
| `arm4_hegel_bidir_full` | 10/16 | 15/16 | **11/16** | **9/16** | 14 | 0* | 12 | **12** | **50.0%** |

*\*Ordering disclosure*: In `controller.py:_evaluate`, `Lint` executes before `T-` prescreen, so `arm4`'s `Lint` (`14` skips) preempted its `T-` skip counter (`0` skips despite `12` learned `T-` nodes, whereas `arm2` logged `8` skips, `Early 2 -> Late 6`).
- **Paired wins (fastest `edge_qualified` ms)**: `arm4` beats `arm1b` **`9–5–2`** (`5–2–1` Early, `4–3–1` Late) and `arm3` **`8–6–2`** (`5–2–1` Late), ties `arm1a` (`7–7–2`), **loses to `arm0` (`5–9–2`) and `arm2` (`7–8–1`)**.
- **Near-ceiling boundary**: All 6 arms hit **`15/16` `pass@k`** (`Early 8/8`, `Late 7/8`; only `L2_24_Conv3d_Min_Softmax` failed everywhere). Best speedups vs `torch.compile`: `L2_6` **`5.64×`** (`arm0`), `5.63×` (`arm2`), `2.41×` (`arm4`); `L2_23` **`12.51×`** (`arm0`), **`11.57×`** (`arm4`).
- **Transparent Forensic Disclosure on `L2_23_Conv3d_GroupNorm_Mean`**: Manual code inspection revealed that the `11.57×–12.51×` speedup uses an exact mathematical shortcut guarded by a runtime check (`varying = tl.max(tl.where(valid_c & (gamma != gamma0), 1, 0))`): when `GroupNorm.weight` (`gamma`) is constant within each group (PyTorch default `ones`), `mean(GroupNorm(y)) == mean(beta)` without computing the Conv3d! It is mathematically sound on default weights, **but degenerates the benchmark into a fast-path identity unless `GroupNorm.weight` is initialized non-uniformly**.

---

## 6. Constructive Questions for `6.3 Astra Pro` (Max Effort)

Please respond strictly in **English** with sharp, evidence-grounded analysis covering:
1. **Integrity & Compromise Ruling**: Judge our plan-fidelity audit and disclosures honestly (`med_cert_bic` selection bias, `L2_23` GroupNorm algebraic fast-path degeneracy, `arm4`'s `Lint`-preempts-`T-` ordering in `controller.py`, and single-seed `n=1` variance). Are there any hidden confounders or invalid claims?
2. **Root-Cause Attribution (Route A vs. Route B)**: Why did `hegel_bidir_llm/core/` produce strong `T- + K_human` synergy on **Route A** (`14/16` vs `10–11/16`, `31.6%` vs `5.3%` escape on `gpt-6.3-astra @ low`; #1 `med_val_bic` & `Late med_test_ood` on `Qwen3-4B`), while **Route B** L1/L2 hit a `15/16` ceiling where `arm0` still led raw paired speed (`9–5–2` vs `arm4`)?
3. **≥2 Concrete Breakthrough & Confirmation Paths**:
   - Propose concrete architectural/experimental upgrades (e.g., **Flagship Route A** with `n=3` confirmation + censored/imputed primary metric fixing `14/16` vs `11/16` selection bias + richer `T-` rules to crack `P15`/`P16`, paired with **Route B** upgraded to non-ceiling L2/L3 + non-uniform GroupNorm init + performance-aware `T-` rules + `T-` ordered cleanly alongside/before `Lint` — OR alternative harder continual domain / Route C RLVR distillation).
4. **Statistical Confirmation Protocol & Top-Venue Positioning**: Specify the exact primary metric, censored penalty / Wilcoxon / permutation test, seed count, and NeurIPS / ICLR / ICML narrative framing that survives a hostile reviewer.
